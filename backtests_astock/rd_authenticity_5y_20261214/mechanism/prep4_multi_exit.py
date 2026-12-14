#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Precompute multi-exit returns (80bps, limit-down deferred) & full passing candidate pools."""
from __future__ import annotations
import json, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = SIM / "backtests_astock/rd_authenticity_5y_20261214/mechanism"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

def sim_daily_exits(buy_open: float, dates: np.ndarray, opens: np.ndarray, closes: np.ndarray,
                    pre_closes: np.ndarray, is_zt: np.ndarray, is_dt: np.ndarray, ma5: np.ndarray,
                    idx0: int, fee: float = 0.0080) -> dict[str, float]:
    """Compute realized 80bps net returns from buy_date (idx0) open under 7 exit rules, limit-down deferred."""
    n = len(dates)
    if buy_open <= 0 or idx0 >= n:
        return {}
    def _sell_at(k: int) -> float:
        # Limit-down deferral: if close is limit-down (is_dt==1), defer to next non-dt day close
        j = min(k, n - 1)
        while j < n - 1 and is_dt[j] == 1:
            j += 1
        return float((closes[j] / buy_open) * (1.0 - fee) - 1.0)

    out = {}
    # Fixed horizon T+1, T+2, T+3, T+5 (idx0+1 = T+1, etc.)
    for h, nm in [(1, "t1_close"), (2, "t2_close"), (3, "t3_close"), (5, "t5_close")]:
        out[nm] = _sell_at(idx0 + h) if idx0 + h < n else _sell_at(n - 1)

    # Pure ZT-ride daily close (hold while closing ZT from T+0 onward, exit on first non-ZT day >= T+1)
    k = idx0 + 1
    while k < n - 1 and is_zt[k] == 1 and (k - idx0) < 15:
        k += 1
    out["zt_ride"] = _sell_at(k)

    # True-Yang hold (真阳留仓): hold if ZT OR (close > open and close > pre_close), max T+5
    k = idx0 + 1
    while k < n - 1 and (k - idx0) < 5:
        if is_zt[k] == 1 or (closes[k] > opens[k] and closes[k] > pre_closes[k]):
            k += 1
        else:
            break
    out["true_yang"] = _sell_at(k)

    # First-Yin tolerance (首阴反包/MA5留仓): allow 1 non-ZT day if close >= ma5, exit on 2nd non-ZT or break MA5, max T+10
    non_zt_cnt, k = 0, idx0 + 1
    while k < n - 1 and (k - idx0) < 10:
        if is_zt[k] == 1:
            k += 1
            continue
        non_zt_cnt += 1
        if non_zt_cnt == 1 and np.isfinite(ma5[k]) and closes[k] >= ma5[k] and is_dt[k] == 0:
            k += 1
        else:
            break
    out["first_yin_ma5"] = _sell_at(k)

    # MA5 trend trail (趋势MA5): hold from T+1 as long as close >= ma5, max T+15
    k = idx0 + 1
    while k < n - 1 and (k - idx0) < 15:
        if is_zt[k] == 1 or (np.isfinite(ma5[k]) and closes[k] >= ma5[k]):
            k += 1
        else:
            break
    out["ma5_trail"] = _sell_at(k)
    return out

def attach_multi_exits(df: pd.DataFrame) -> pd.DataFrame:
    codes = sorted(df["c6"].astype(str).str.zfill(6).unique())
    sfc = pq.read_table(SFC_PQ, columns=["date", "code6", "open", "close", "pre_close", "qfq_factor", "is_zt", "is_dt"],
                        filters=[("code6", "in", codes)]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"])
    sfc["ao"] = sfc["open"] * sfc["qfq_factor"]
    sfc["ac"] = sfc["close"] * sfc["qfq_factor"]
    sfc["apc"] = sfc["pre_close"] * sfc["qfq_factor"]
    sfc["ma5"] = sfc.groupby("code6")["ac"].transform(lambda s: s.rolling(5, min_periods=5).mean())

    by_c = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].to_numpy()
        by_c[c6] = (dts, {d: i for i, d in enumerate(dts)}, g["ao"].to_numpy(float), g["ac"].to_numpy(float),
                    g["apc"].to_numpy(float), g["is_zt"].fillna(0).to_numpy(int),
                    g["is_dt"].fillna(0).to_numpy(int), g["ma5"].to_numpy(float))

    recs = []
    for dt_s, c6 in zip(df["dt"].astype(str).str[:10], df["c6"].astype(str).str.zfill(6)):
        tup = by_c.get(c6)
        if tup is None or dt_s not in tup[1]:
            recs.append({})
            continue
        dts, d2i, ao, ac, apc, zt, dt_a, m5 = tup
        i0 = d2i[dt_s]
        recs.append(sim_daily_exits(float(ao[i0]), dts, ao, ac, apc, zt, dt_a, m5, i0, fee=0.0080))
    ex_df = pd.DataFrame(recs, index=df.index).add_prefix("ex80_")
    return pd.concat([df, ex_df], axis=1)

if __name__ == "__main__":
    ledgers = pickle.load(open(OUT / "baseline_ledgers.pkl", "rb"))
    out_ex = {}
    for st, df in ledgers.items():
        d2 = attach_multi_exits(df.copy())
        out_ex[st] = d2
        cols = [c for c in d2.columns if c.startswith("ex80_")]
        means = {c: round(float(d2[c].mean() * 100), 2) for c in cols}
        print(st, f"n={len(d2)} active={d2['net_ret_080'].mean()*100:.2f}%", means)
    pickle.dump(out_ex, open(OUT / "baseline_ledgers_with_exits.pkl", "wb"))

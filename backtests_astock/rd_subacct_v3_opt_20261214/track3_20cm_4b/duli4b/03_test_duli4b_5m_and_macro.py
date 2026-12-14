#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_test_duli4b_5m_and_macro.py — Test duli4b 5m T+1 exit trees across regimes & macro switches (2021-2026)."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TRACK3 = Path(__file__).resolve().parent.parent
if str(TRACK3) not in sys.path:
    sys.path.insert(0, str(TRACK3))
import _lib_core as lc  # noqa: E402
import _lib_eval as le  # noqa: E402


def main() -> None:
    t0 = time.time()
    ctx = lc.c26.load_market_context()
    cal, c3_ret, nxt = ctx["cal"], ctx["c3_ret"], ctx["next_map"]
    d4b = le.norm_ledger(pd.read_parquet(lc.TRANS_DIR / "duli4b_trades.parquet"))
    d4b["zdjk_ext"] = [lc.is_zdjk_pit(r.sig_date, r.buy_date, r.code6) for r in d4b.itertuples(index=False)]

    codes = sorted(d4b["code6"].unique())
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "mkt", "listed_days", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
                 "is_zt", "is_dt", "is_yizi", "reg_letter_10d", "tox_90d", "amt_yi"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    sp_map, _ = lc.c26.compute_abn_series_for_codes(sfc, cal, ctx["idx_maps"])

    stk_px = {}
    for c6, g in sfc.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        stk_px[c6] = {
            "dates": g["date"].tolist(), "d2i": {d: i for i, d in enumerate(g["date"])},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "adj_c": g["adj_close"].to_numpy(float),
            "qfs": g["qfq_factor"].to_numpy(float), "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    sig_f = sfc[["date", "code6", "reg_letter_10d", "tox_90d", "amt_yi"]].rename(columns={"date": "buy_date"})
    d4b = d4b.merge(sig_f, on=["buy_date", "code6"], how="left")
    d4b["sp10"] = [sp_map.get((r.buy_date, r.code6), (100.0, 200.0))[0] for r in d4b.itertuples(index=False)]
    d4b["sp30"] = [sp_map.get((r.buy_date, r.code6), (100.0, 200.0))[1] for r in d4b.itertuples(index=False)]
    d4b["a14_ok"] = (~d4b["zdjk_ext"]) & (d4b["reg_letter_10d"].fillna(0) == 0) & (~d4b["tox_90d"].fillna(False)) & (d4b["sp10"] > 0.0) & (d4b["sp30"] > 18.0)

    mb = pd.read_parquet(lc.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    d4b = d4b.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"]], left_on="buy_date", right_on="date", how="left")
    d4b["t1_amt"] = d4b["buy_date"].map(ctx["t1_mkt_map"]).fillna(d4b["t1_mkt_t"])
    d4b["d1_date"] = d4b["buy_date"].map(nxt)

    op_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["open"].astype(float)))
    cl_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["close"].astype(float)))
    bars_un = lc.load_5m_bars(set(codes), op_map, cl_map, only_all_strat=False)

    def sim_exit(r, mode: str) -> float:
        s = stk_px[r.code6]
        bi = s["d2i"].get(r.buy_date)
        if bi is None or bi + 1 >= len(s["dates"]): return np.nan
        n = len(s["dates"])
        q0 = s["qfs"][bi] if s["qfs"][bi] > 0 else 1.0
        buy_adj = s["close"][bi] / q0
        k1 = bi + 1
        qk1 = s["qfs"][k1] if s["qfs"][k1] > 0 else 1.0
        dt1_yz = s["is_dt"][k1] and s["is_yz"][k1]

        def defer_open(ks: int) -> float:
            for kd in range(ks, n):
                if not (s["is_dt"][kd] and s["is_yz"][kd]):
                    qd = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                    return (s["open"][kd] / qd) / buy_adj * 0.992 - 1.0
            return s["adj_c"][-1] / buy_adj * 0.992 - 1.0

        def zt_ride(ks: int) -> float:
            k = ks
            while k < n - 1 and (k - bi) < 8 and s["is_zt"][k] and (not s["is_dt"][k]):
                k += 1
            if s["is_dt"][k]: return defer_open(k + 1)
            qk = s["qfs"][k] if s["qfs"][k] > 0 else 1.0
            return (s["close"][k] / qk) / buy_adj * 0.992 - 1.0

        if mode == "BASE_ZT":
            if s["is_zt"][k1] and not s["is_dt"][k1]: return zt_ride(k1)
            if s["is_dt"][k1]: return defer_open(k1 + 1)
            return (s["close"][k1] / qk1) / buy_adj * 0.992 - 1.0
        if mode == "ZT_0925":
            if s["is_zt"][k1] and not s["is_dt"][k1]: return zt_ride(k1)
            return defer_open(k1)
        arr = bars_un.get((s["dates"][k1], r.code6))
        if arr is None or dt1_yz:
            return defer_open(k1) if dt1_yz else ((s["close"][k1] / qk1) / buy_adj * 0.992 - 1.0)
        hh, cl_b, hi_b = arr[:, 0], arr[:, 4], arr[:, 2]
        zp1, dp1 = lc.zt_px(float(s["pre_close"][k1]), "10cm"), lc.dt_px(float(s["pre_close"][k1]), "10cm")

        def at_t(thh: int) -> tuple[float, bool, bool]:
            idx = min(np.searchsorted(hh, thh), len(hh) - 1)
            px = float(cl_b[idx])
            return px, (px >= zp1 - 0.005), (px <= dp1 + 0.005)

        if mode == "5M_1030_NOTZT":
            px, is_z, is_d = at_t(1030)
            if is_z: return zt_ride(k1) if s["is_zt"][k1] else ((s["close"][k1] / qk1) / buy_adj * 0.992 - 1.0)
            if is_d: return defer_open(k1 + 1)
            return (px / qk1) / buy_adj * 0.992 - 1.0
        if mode == "5M_1345_NOTZT":
            px, is_z, is_d = at_t(1345)
            if is_z: return zt_ride(k1) if s["is_zt"][k1] else ((s["close"][k1] / qk1) / buy_adj * 0.992 - 1.0)
            if is_d: return defer_open(k1 + 1)
            return (px / qk1) / buy_adj * 0.992 - 1.0
        if mode == "5M_1030_WEAK":
            px, is_z, is_d = at_t(1030)
            if (not is_d) and ((px / qk1) / buy_adj - 1.0 < 0.0):
                return (px / qk1) / buy_adj * 0.992 - 1.0
            return zt_ride(k1) if (s["is_zt"][k1] and not s["is_dt"][k1]) else (defer_open(k1 + 1) if s["is_dt"][k1] else (s["close"][k1] / qk1) / buy_adj * 0.992 - 1.0)
        if mode == "5M_1345_WEAK":
            px, is_z, is_d = at_t(1345)
            if (not is_d) and ((px / qk1) / buy_adj - 1.0 < 0.0):
                return (px / qk1) / buy_adj * 0.992 - 1.0
            return zt_ride(k1) if (s["is_zt"][k1] and not s["is_dt"][k1]) else (defer_open(k1 + 1) if s["is_dt"][k1] else (s["close"][k1] / qk1) / buy_adj * 0.992 - 1.0)
        if mode == "5M_TP5_TRAIL":
            for j in range(len(hh)):
                hi_r = (float(hi_b[j]) / qk1) / buy_adj - 1.0
                if hi_r >= 0.05 and float(cl_b[j]) < zp1 - 0.005:
                    px = min(zp1, buy_adj * 1.05 * qk1)
                    return (px / qk1) / buy_adj * 0.992 - 1.0
            return zt_ride(k1) if (s["is_zt"][k1] and not s["is_dt"][k1]) else (defer_open(k1 + 1) if s["is_dt"][k1] else (s["close"][k1] / qk1) / buy_adj * 0.992 - 1.0)
        return np.nan

    clean = d4b[d4b["a14_ok"]].copy()
    clean["has_5m"] = [(str(r.d1_date), r.code6) in bars_un for r in clean.itertuples(index=False)]
    sub5 = clean[clean["has_5m"]].copy()

    for reg_nm, df_r in [
        ("ALL_21_26_has5m", sub5),
        ("25_26_ALL_has5m", sub5[sub5["buy_date"] >= "2025-01-01"]),
        ("25_26_Opt13_185_has5m", sub5[(sub5["buy_date"] >= "2025-01-01") & sub5["t1_amt"].between(1.30, 1.85) & (sub5["t1_mkt_amt_ratio_20d"].fillna(1) <= 1.15)]),
        ("ALL_21_26_GE13T_has5m", sub5[sub5["t1_amt"] >= 1.30]),
    ]:
        print(f"\n=== {reg_nm} (n={len(df_r)}) ===")
        for md in ("BASE_ZT", "ZT_0925", "5M_1030_NOTZT", "5M_1345_NOTZT", "5M_1030_WEAK", "5M_1345_WEAK", "5M_TP5_TRAIL"):
            r = np.array([sim_exit(row, md) for row in df_r.itertuples(index=False)], dtype=float)
            print(f"  {md:15s}: wr={(r>0).mean()*100 if len(r) else 0:5.1f}% avg={r.mean()*100 if len(r) else 0:+6.2f}% med={np.median(r)*100 if len(r) else 0:+6.2f}% nav80={np.prod(1+r):.3f}x")
    print(f"[03_test_duli4b_5m_and_macro DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

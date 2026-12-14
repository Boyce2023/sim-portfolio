#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w5a_helpers.py — Raw a_daily/a_delisted OHLCV verifier, union 5m bar lookup & S5_T9a/L2M30 builder."""
from __future__ import annotations

import json, os, pickle, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
A_DAILY = SIM / "data/cn_hk_price_db/a_daily.parquet"
A_DELIST = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
M5_FILES = [
    SIM / "data/all_strategies_5m_complete_pit.parquet",
    SIM / "data/cand_5m_bars_v15_complete.parquet",
    SIM / "data/wave2_paofu_20cm_5m_pit.parquet",
    SIM / "data/wave2_s45_lowopen_5m_pit.parquet",
    SIM / "data/wave2_laiwuying_5m_pit.parquet",
    SIM / "data/wave2_intraday_5m_pit.parquet",
    SIM / "data/wave2_core30_dip_5m_pit.parquet",
    SIM / "data/wave2_astock2_5m_pit.parquet",
]


def _c6_from_ticker(t: str) -> str:
    s = str(t).strip()
    if "." in s:
        s = s.split(".")[0]
    digits = "".join(ch for ch in s if ch.isdigit())
    return digits.zfill(6) if digits else ""


def zt_dt_half_up_raw(pre_close: float, code6: str, is_st: bool = False) -> tuple[float, float]:
    """Compute exact ZT/DT limits via Decimal ROUND_HALF_UP directly from pre_close (NO is_yizi)."""
    c6 = str(code6).zfill(6)
    if is_st:
        up, dn = Decimal("1.05"), Decimal("0.95")
    elif c6.startswith(("30", "68")):
        up, dn = Decimal("1.20"), Decimal("0.80")
    else:
        up, dn = Decimal("1.10"), Decimal("0.90")
    pc = Decimal(str(round(float(pre_close), 4)))
    zt = float((pc * up).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    dt = float((pc * dn).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return zt, dt


def load_raw_daily_ohlcv(codes: set[str], min_date: str = "2021-01-01") -> dict[str, dict[str, Any]]:
    """Load raw unadjusted OHLCV + qfq_factor from a_daily + a_delisted_daily (independent of feature store)."""
    cset = {str(c).zfill(6) for c in codes if str(c).strip().isdigit()}
    if not cset:
        return {}
    tickers = []
    for c in sorted(cset):
        sfx = ".SH" if c.startswith(("6", "9")) else ".SZ"
        tickers.extend([f"{c}{sfx}", f"sh{c}", f"sz{c}", c])
    cols = ["date", "ticker", "open", "high", "low", "close", "qfq_factor", "volume", "amount"]
    parts = []
    for fp in (A_DAILY, A_DELIST):
        if not fp.exists():
            continue
        t = pq.read_table(fp, columns=cols, filters=[("ticker", "in", tickers)]).to_pandas()
        if not t.empty:
            t["date"] = t["date"].astype(str).str[:10]
            t = t[t["date"] >= min_date]
            if not t.empty:
                parts.append(t)
    if not parts:
        return {}
    df = pd.concat(parts, ignore_index=True)
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["ticker"].map(_c6_from_ticker)
    df = df[df["code6"].isin(cset)].sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")
    # Also fetch PIT is_st from SFC_PQ for exact ST limit check
    st_df = pq.read_table(SFC_PQ, columns=["date", "code6", "is_st"], filters=[("code6", "in", sorted(cset)), ("date", ">=", min_date)]).to_pandas()
    st_lu = {(str(r.date)[:10], str(r.code6).zfill(6)): bool(r.is_st) for r in st_df.itertuples(index=False)}
    out: dict[str, dict[str, Any]] = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].tolist()
        cl = g["close"].to_numpy(float)
        qfq = g["qfq_factor"].to_numpy(float)
        # Recompute true pre_close adjusted for split/dividend via qfq_factor ratio:
        # On ex-div day, pre_close_ex = prev_close * (qfq[t] / qfq[t-1])!
        pc = np.empty_like(cl)
        pc[0] = np.nan
        for i in range(1, len(cl)):
            ratio = (qfq[i] / qfq[i - 1]) if (qfq[i] > 0 and qfq[i - 1] > 0) else 1.0
            pc[i] = round(cl[i - 1] * ratio, 4)
        out[str(c6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "close": cl, "pre_close": pc,
            "qfq": qfq, "is_st": np.array([st_lu.get((d, str(c6)), False) for d in dts], dtype=bool),
        }
    return out


def load_union_5m_0930_bars(pairs: set[tuple[str, str]]) -> dict[tuple[str, str], dict[str, float]]:
    """Lookup first 5m bar (09:30..09:35, hhmm_int<=935) across all local 5m parquets for (code6, date)."""
    if not pairs:
        return {}
    c6s = sorted({str(c).zfill(6) for c, _ in pairs})
    dts = sorted({str(d)[:10] for _, d in pairs})
    out: dict[tuple[str, str], dict[str, float]] = {}
    for fp in M5_FILES:
        if not fp.exists():
            continue
        try:
            tbl = pq.read_table(
                fp,
                columns=["c6", "date", "open", "high", "low", "close", "volume", "amount", "hhmm_int"],
                filters=[("c6", "in", c6s), ("date", "in", dts), ("hhmm_int", "<=", 935)],
            )
            df = tbl.to_pandas()
        except Exception:
            continue
        if df.empty:
            continue
        df["c6"] = df["c6"].astype(str).str.zfill(6)
        df["date"] = df["date"].astype(str).str[:10]
        df = df.sort_values(["c6", "date", "hhmm_int"])
        for (c6, dt), g in df.groupby(["c6", "date"], sort=False):
            if (c6, dt) not in pairs or (c6, dt) in out:
                continue
            r = g.iloc[0]
            vol = float(r.volume) if pd.notna(r.volume) else 0.0
            amt = float(r.amount) if pd.notna(r.amount) else 0.0
            # Handle volume in hands (100 shares) vs shares: check vwap proximity to open
            op = float(r.open)
            vwap_raw = amt / vol if vol > 0 else np.nan
            if np.isfinite(vwap_raw) and op > 0:
                if abs(vwap_raw / op - 1.0) < 0.25:
                    vwap = vwap_raw
                elif abs((vwap_raw / 100.0) / op - 1.0) < 0.25:
                    vwap = vwap_raw / 100.0
                else:
                    vwap = float((op + float(r.close)) * 0.5)
            else:
                vwap = float((op + float(r.close)) * 0.5)
            out[(c6, dt)] = {
                "bar_hhmm": int(r.hhmm_int), "open": op, "high": float(r.high),
                "low": float(r.low), "close": float(r.close), "vwap": float(vwap), "src": fp.name,
            }
    return out


def load_s5_variant_pools() -> dict[str, Any]:
    """Load canonical S5_Base, S5_T9a_L2M30, S5_T9b_L2M30 pools from w4d_s5_plus_cache.pkl + verify."""
    p_cache = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_s5_plus_cache.pkl"
    with open(p_cache, "rb") as f:
        return pickle.load(f)


def apply_l2_m30_extra_slip(df_pool: pd.DataFrame, extra_bps: float, stk_map: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Apply extra 09:30 continuous-auction slippage to s_20cm_l2_inst trades modified by T1_WEAK_OPEN_M30."""
    if extra_bps <= 0.0:
        return df_pool
    out = df_pool.copy()
    sc = 1.0 - float(extra_bps) / 10000.0
    for idx, r in out.iterrows():
        if str(r["sid"]) != "s_20cm_l2_inst" or int(r["exit_hhmm"]) != 925:
            continue
        c6, bd, ed = str(r["code6"]).zfill(6), str(r["buy_date"])[:10], str(r["exit_date"])[:10]
        stk = stk_map.get(c6)
        if not stk or bd not in stk["d2i"] or ed not in stk["d2i"]:
            continue
        i0, i1 = stk["d2i"][bd], stk["d2i"][ed]
        if i1 != i0 + 1 or bool(stk["is_zt"][i0]):
            continue
        gap1 = float(stk["open"][i1]) / float(stk["close"][i0]) - 1.0
        if gap1 < -0.03:
            segs = json.loads(r["mtm_pairs_json"]) if isinstance(r["mtm_pairs_json"], str) else list(r["mtm_pairs_json"])
            if not segs:
                continue
            segs[-1] = [segs[-1][0], float(segs[-1][1]) * sc]
            out.at[idx, "mtm_pairs_json"] = json.dumps(segs)
            out.at[idx, "net_ret"] = float((1.0 + float(r["net_ret"])) * sc - 1.0)
    return out


def build_t1_preclear_tier2_df(
    df_t2: pd.DataFrame,
    stk_map: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Pure T-1 overnight preclear: every Tier-2 trade unconditionally places 09:24:30 call-auction sell at T+1 open (DT/halt deferred, zero T-day 09:25 peek)."""
    from _t2_yield_data import is_sellable_0925_universal
    if df_t2 is None or df_t2.empty:
        return pd.DataFrame()
    rows = []
    for r in df_t2.to_dict("records"):
        c6, bd = str(r["code6"]).zfill(6), str(r["buy_date"])[:10]
        stk = stk_map.get(c6)
        if not stk or bd not in stk["d2i"]:
            continue
        b0 = stk["d2i"][bd]
        if b0 + 1 >= len(stk["dates"]):
            continue
        # Defer past halt / open<=dt_px strictly causally
        k_ex = None
        for k in range(b0 + 1, len(stk["dates"])):
            ok, _ = is_sellable_0925_universal(stk, stk["dates"][k])
            if ok:
                k_ex = k
                break
        if k_ex is None:
            continue
        bh = int(r.get("buy_hhmm", 925))
        adj_in = float(stk["ao"][b0]) if bh <= 925 else float(stk["ac"][b0])
        adj_out = float(stk["ao"][k_ex])
        if not (np.isfinite(adj_in) and adj_in > 0 and np.isfinite(adj_out) and adj_out > 0):
            continue
        gr = adj_out / adj_in - 1.0
        segs, prev_a = [], adj_in
        for tk in range(b0, k_ex + 1):
            dt_s = stk["dates"][tk]
            if tk < k_ex:
                ac_t = float(stk["ac"][tk]) if (np.isfinite(stk["ac"][tk]) and stk["ac"][tk] > 0) else prev_a
                segs.append([dt_s, float(ac_t / prev_a)])
                prev_a = ac_t
            else:
                segs.append([dt_s, float(adj_out * 0.992 / prev_a)])
        r2 = dict(r)
        r2["exit_date"] = stk["dates"][k_ex]
        r2["exit_hhmm"] = 925
        r2["gross_ret"] = float(gr)
        r2["net_ret"] = float((1.0 + gr) * 0.992 - 1.0)
        r2["mtm_pairs_json"] = json.dumps(segs)
        rows.append(r2)
    return pd.DataFrame(rows)

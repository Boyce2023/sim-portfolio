#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_duli20_reconcile_r2_and_prod.py — Reconcile Round 2 bug vs Production dual_core_temp_radar & test exit trees cleanly."""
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib
exp2 = importlib.import_module("02_explore_norm_and_exits")

OUT_DIR = TRACK3 / "duli20cm"
CACHE_DIR = OUT_DIR / "_cache"


def main() -> None:
    t0 = time.time()
    ctx = lc.c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    df_c = pd.read_parquet(CACHE_DIR / "duli20_norm020_cands.parquet")

    codes = sorted(df_c["code6"].unique())
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    stk_px = {}
    for c6, g in sfc.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        ac = g["adj_close"].to_numpy(float)
        stk_px[c6] = {
            "dates": g["date"].tolist(), "d2i": {d: i for i, d in enumerate(g["date"])},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "adj_c": ac,
            "ma5": pd.Series(ac).rolling(5, min_periods=5).mean().to_numpy(float),
            "qfs": g["qfq_factor"].to_numpy(float), "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    # Check True Production norm>=0.50 WITHOUT L6b vs WITH fixed L6b (computed on D4C) vs WITH recomputed L6b, with and without >=1.7T
    print("=== TRUE PRODUCTION (norm>=0.50) EXIT TREE COMPARISON (2-slot 120bps) ===")
    sub50 = df_c[df_c["inst_1d_mkt1t_norm"] >= 0.50].copy()
    base_d4 = exp2.sim_exits(sub50, stk_px, cal, d1w_thr=-0.04, cap_off=3, trail_trig=99.0, daily_cap=99)
    l6b_keys = set(base_d4.loc[base_d4["l6b_on"], ["buy_date", "code6"]].itertuples(index=False, name=None))

    for etag, kw in [
        ("D1W4_D4C_all", dict(d1w_thr=-0.04, cap_off=3, trail_trig=99.0, daily_cap=99)),
        ("Cap2_D1W4_D4C", dict(d1w_thr=-0.04, cap_off=3, trail_trig=99.0, daily_cap=2)),
        ("Cap2_TR8_D4C", dict(d1w_thr=-0.04, cap_off=3, trail_trig=0.08, trail_dd=0.06, daily_cap=2)),
        ("Cap2_TR8_D3C", dict(d1w_thr=-0.04, cap_off=2, trail_trig=0.08, trail_dd=0.06, daily_cap=2)),
        ("Cap2_D3C_NoTr", dict(d1w_thr=-0.04, cap_off=2, trail_trig=99.0, daily_cap=2)),
        ("Cap2_D2C_KeepZT", dict(d1w_thr=-0.04, cap_off=1, trail_trig=99.0, daily_cap=2)),
        ("Cap2_D1W3_D4C", dict(d1w_thr=-0.03, cap_off=3, trail_trig=99.0, daily_cap=2)),
        ("Cap2_D1MA5_D4C", dict(d1w_thr=-0.04, cap_off=3, trail_trig=99.0, daily_cap=2, use_ma5_d1=True)),
    ]:
        tr = exp2.sim_exits(sub50, stk_px, cal, **kw)
        tr["l6b_base"] = [(r.buy_date, r.code6) in l6b_keys for r in tr.itertuples(index=False)]
        for sw, tr_s in [("NoSw", tr), ("L6b+1.7T", tr[tr["l6b_on"] & (tr["t1_mkt_t"] >= 1.7)]), ("BaseL6b+1.7T", tr[tr["l6b_base"] & (tr["t1_mkt_t"] >= 1.7)])]:
            m_is = le.eval_window(tr_s, cal, c3_ret, "2021-01-01", "2023-12-31", 2)
            m_24 = le.eval_window(tr_s, cal, c3_ret, "2024-01-01", "2024-12-31", 2)
            m_25 = le.eval_window(tr_s, cal, c3_ret, "2025-01-01", "2025-12-31", 2)
            m_h1 = le.eval_window(tr_s, cal, c3_ret, "2026-01-01", "2026-06-30", 2)
            m_h2 = le.eval_window(tr_s, cal, c3_ret, "2026-07-01", "2026-12-14", 2)
            m_26 = le.eval_window(tr_s, cal, c3_ret, "2026-01-01", "2026-12-14", 2)
            print(f"  {etag:16s} {sw:12s} | IS:{m_is['nav_120x']:.2f} 24:{m_24['nav_120x']:.2f} | 25:{m_25['nav_120x']:.2f}(n={m_25['exec_n']:2d}) | 26:{m_26['nav_120x']:.2f}(H1:{m_h1['nav_120x']:.2f},H2:{m_h2['nav_120x']:.2f},nH2={m_h2['exec_n']:2d},wrH2={m_h2['wr%']:.0f}%)")

    # Also test entry filters on norm>=0.50 (NoSw and L6b) with D4C vs Cap2_TR8_D4C
    print("\n=== TRUE PRODUCTION (norm>=0.50) ENTRY FILTERS ON 2021-2026 (2-slot 120bps, NoSw vs L6b) ===")
    for ftag, mask in [
        ("Raw_n050", pd.Series(True, index=sub50.index)),
        ("gap>=-2", sub50["entry_gap_pct"] >= -2.0),
        ("gap<=8", sub50["entry_gap_pct"] <= 8.0),
        ("gap_[-2,8]", sub50["entry_gap_pct"].between(-2.0, 8.0)),
        ("dist_ma20<=0.35", sub50["dist_ma20"].fillna(0) <= 0.35),
        ("sc_6pt>=4", sub50["sc_6pt"] >= 4),
        ("zt20>=8", sub50["t1_zt20_cnt"].fillna(0) >= 8),
        ("zt20>=10", sub50["t1_zt20_cnt"].fillna(0) >= 10),
        ("n_neg==0", sub50["n_inst_neg"] == 0),
        ("amt>=10", sub50["amt_yi"] >= 10.0),
        ("gap>=-2 & zt20>=8", (sub50["entry_gap_pct"] >= -2.0) & (sub50["t1_zt20_cnt"].fillna(0) >= 8)),
        ("gap_[-2,8] & amt>=10", sub50["entry_gap_pct"].between(-2.0, 8.0) & (sub50["amt_yi"] >= 10.0)),
    ]:
        tr = exp2.sim_exits(sub50[mask], stk_px, cal, d1w_thr=-0.04, cap_off=3, trail_trig=0.08, trail_dd=0.06, daily_cap=2)
        for sw, tr_s in [("NoSw", tr), ("L6b", tr[tr["l6b_on"]])]:
            m_is = le.eval_window(tr_s, cal, c3_ret, "2021-01-01", "2023-12-31", 2)
            m_24 = le.eval_window(tr_s, cal, c3_ret, "2024-01-01", "2024-12-31", 2)
            m_25 = le.eval_window(tr_s, cal, c3_ret, "2025-01-01", "2025-12-31", 2)
            m_26 = le.eval_window(tr_s, cal, c3_ret, "2026-01-01", "2026-12-14", 2)
            m_h2 = le.eval_window(tr_s, cal, c3_ret, "2026-07-01", "2026-12-14", 2)
            print(f"  {ftag:22s} {sw:4s} | IS:{m_is['nav_120x']:.2f} 24:{m_24['nav_120x']:.2f} 25:{m_25['nav_120x']:.2f}(n={m_25['exec_n']:2d}) 26:{m_26['nav_120x']:.2f}(H2:{m_h2['nav_120x']:.2f},n={m_h2['exec_n']:2d})")
    print(f"[04_duli20_reconcile_r2_and_prod DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""05_sweep_duli20cm_v3.py — Clean V3.0 3-round convergence sweep on duli20cm (both norm>=0.50 & norm>=0.25)."""
from __future__ import annotations

import importlib, os, sys, time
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
        columns=["date", "code6", "open", "high", "close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi"],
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
            "adj_c": ac, "ma5": pd.Series(ac).rolling(5, min_periods=5).mean().to_numpy(float),
            "qfs": g["qfq_factor"].to_numpy(float), "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    # Check exact Round 2 subset vs norm>=0.20..0.50 WITHOUT recomputing L6b vs WITH L6b
    configs = [
        # (name, min_norm, entry_mask_fn, exit_kw, use_l6b, min_mkt_t)
        ("PROD_L5_BaseD4C", 0.50, lambda d: pd.Series(True, index=d.index), dict(d1w_thr=-0.04, cap_off=3, trail_trig=99.0, max_hold=7, daily_cap=99), False, 0.0),
        ("PROD_L6b_17T_Base", 0.50, lambda d: pd.Series(True, index=d.index), dict(d1w_thr=-0.04, cap_off=3, trail_trig=99.0, max_hold=7, daily_cap=99), True, 1.7),
        ("PROD_L5_Gap2_D1W3_D4C", 0.50, lambda d: d["entry_gap_pct"] >= -2.0, dict(d1w_thr=-0.03, cap_off=3, trail_trig=99.0, max_hold=7, daily_cap=2), False, 0.0),
        ("PROD_L5_Gap28_D1W3_D4C", 0.50, lambda d: d["entry_gap_pct"].between(-2.0, 8.0), dict(d1w_thr=-0.03, cap_off=3, trail_trig=99.0, max_hold=7, daily_cap=2), False, 0.0),
        ("PROD_L5_Gap28_D2CKZT", 0.50, lambda d: d["entry_gap_pct"].between(-2.0, 8.0), dict(d1w_thr=-0.04, cap_off=1, trail_trig=99.0, max_hold=7, daily_cap=2), False, 0.0),
        ("PROD_L6b_17T_D2CKZT", 0.50, lambda d: pd.Series(True, index=d.index), dict(d1w_thr=-0.04, cap_off=1, trail_trig=99.0, max_hold=7, daily_cap=2), True, 1.7),
        ("PROD_L6b_17T_Gap2_D2CKZT", 0.50, lambda d: d["entry_gap_pct"] >= -2.0, dict(d1w_thr=-0.04, cap_off=1, trail_trig=99.0, max_hold=7, daily_cap=2), True, 1.7),
        ("PROD_L5_ZT20ge10_D4C", 0.50, lambda d: d["t1_zt20_cnt"].fillna(0) >= 10, dict(d1w_thr=-0.04, cap_off=3, trail_trig=99.0, max_hold=7, daily_cap=2), False, 0.0),
        ("PROD_L5_ZT20ge10_D1W3", 0.50, lambda d: d["t1_zt20_cnt"].fillna(0) >= 10, dict(d1w_thr=-0.03, cap_off=3, trail_trig=99.0, max_hold=7, daily_cap=2), False, 0.0),
        ("PROD_L5_ZT20ge10_D2CKZT", 0.50, lambda d: d["t1_zt20_cnt"].fillna(0) >= 10, dict(d1w_thr=-0.04, cap_off=1, trail_trig=99.0, max_hold=7, daily_cap=2), False, 0.0),
        ("PROD_L5_ZT20ge10_TR8D3C", 0.50, lambda d: d["t1_zt20_cnt"].fillna(0) >= 10, dict(d1w_thr=-0.04, cap_off=2, trail_trig=0.08, trail_dd=0.06, max_hold=7, daily_cap=2), False, 0.0),
        ("PROD_L5_17T_ZT20ge10_D4C", 0.50, lambda d: d["t1_zt20_cnt"].fillna(0) >= 10, dict(d1w_thr=-0.04, cap_off=3, trail_trig=99.0, max_hold=7, daily_cap=2), False, 1.7),
        ("N030_L6b_17T_D4C", 0.30, lambda d: pd.Series(True, index=d.index), dict(d1w_thr=-0.04, cap_off=3, trail_trig=99.0, max_hold=7, daily_cap=2), True, 1.7),
        ("N030_L5_ZT20ge10_D4C", 0.30, lambda d: d["t1_zt20_cnt"].fillna(0) >= 10, dict(d1w_thr=-0.04, cap_off=3, trail_trig=99.0, max_hold=7, daily_cap=2), False, 0.0),
        ("N030_L6b_17T_TR8D3C", 0.30, lambda d: pd.Series(True, index=d.index), dict(d1w_thr=-0.04, cap_off=2, trail_trig=0.08, trail_dd=0.06, max_hold=7, daily_cap=2), True, 1.7),
    ]
    print("=== DULI20CM V3.0 CONFIG COMPARISON (2-slot & 1-slot 120bps) ===")
    for nm, mnorm, mfn, ekw, use_l6b, mkt_t in configs:
        sub = df_c[df_c["inst_1d_mkt1t_norm"] >= mnorm].copy()
        sub = sub[mfn(sub)].copy()
        tr = exp2.sim_exits(sub, stk_px, cal, **ekw)
        if use_l6b:
            tr = tr[tr["l6b_on"]].copy()
        if mkt_t > 0:
            tr = tr[tr["t1_mkt_t"] >= mkt_t].copy()
        m_is = le.eval_window(tr, cal, c3_ret, "2021-01-01", "2023-12-31", 2)
        m_24 = le.eval_window(tr, cal, c3_ret, "2024-01-01", "2024-12-31", 2)
        m_25 = le.eval_window(tr, cal, c3_ret, "2025-01-01", "2025-12-31", 2)
        m_26 = le.eval_window(tr, cal, c3_ret, "2026-01-01", "2026-12-14", 2)
        m_h2 = le.eval_window(tr, cal, c3_ret, "2026-07-01", "2026-12-14", 2)
        m_all = le.eval_window(tr, cal, c3_ret, "2021-01-01", "2026-12-14", 2)
        m_1s = le.eval_window(tr, cal, c3_ret, "2026-01-01", "2026-12-14", 1)
        print(f"  {nm:26s} | n={m_all['exec_n']:3d} ALL:{m_all['nav_120x']:.2f}x | IS:{m_is['nav_120x']:.2f} 24:{m_24['nav_120x']:.2f} 25:{m_25['nav_120x']:.2f}(n={m_25['exec_n']:2d}) | 26:{m_26['nav_120x']:.2f}(1s:{m_1s['nav_120x']:.2f}) | H2:{m_h2['nav_120x']:.2f}(n={m_h2['exec_n']:2d},wr={m_h2['wr%']:.0f}%)")
    print(f"[05_sweep_duli20cm_v3 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

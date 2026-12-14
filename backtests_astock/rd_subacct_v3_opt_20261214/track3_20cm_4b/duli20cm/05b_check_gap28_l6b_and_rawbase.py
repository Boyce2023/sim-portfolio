#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""05b_check_gap28_l6b_and_rawbase.py — Check Gap[-2,8]+D1W3+D4C with L6b/1.7T, plateau, and raw base pool OOS."""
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

    sub50 = df_c[df_c["inst_1d_mkt1t_norm"] >= 0.50].copy()
    print("=== CHECKING Gap[-2,8] + D1W3 + Cap2 + D4C WITH L6b / 1.7T / PLATEAU ===")
    for tag, glo, ghi, d1w, co, tr_t, tr_d, cap in [
        ("BASE_L5_D1W4_D4C", -99, 99, -0.04, 3, 99.0, 0.06, 99),
        ("OPT_Gap[-2,8]_D1W3_D4C", -2.0, 8.0, -0.03, 3, 99.0, 0.06, 2),
        ("OPT_Gap[-2,8]_D1W4_D4C", -2.0, 8.0, -0.04, 3, 99.0, 0.06, 2),
        ("OPT_Gap[-2,8]_D1W3_D3C", -2.0, 8.0, -0.03, 2, 99.0, 0.06, 2),
        ("OPT_Gap[-2,8]_D1W3_TR8D4C", -2.0, 8.0, -0.03, 3, 0.08, 0.06, 2),
        ("OPT_Gap[-2.5,8.5]_D1W3_D4C", -2.5, 8.5, -0.03, 3, 99.0, 0.06, 2),
        ("OPT_Gap[-1.5,7.5]_D1W3_D4C", -1.5, 7.5, -0.03, 3, 99.0, 0.06, 2),
        ("OPT_Gap[-2,8]_D1W25_D4C", -2.0, 8.0, -0.025, 3, 99.0, 0.06, 2),
        ("OPT_Gap[-2,8]_D1W35_D4C", -2.0, 8.0, -0.035, 3, 99.0, 0.06, 2),
        ("OPT_Gap[-2,99]_D1W3_D4C", -2.0, 99.0, -0.03, 3, 99.0, 0.06, 2),
        ("OPT_Gap[-99,8]_D1W3_D4C", -99.0, 8.0, -0.03, 3, 99.0, 0.06, 2),
    ]:
        s = sub50[sub50["entry_gap_pct"].between(glo, ghi)].copy()
        tr = exp2.sim_exits(s, stk_px, cal, d1w_thr=d1w, cap_off=co, trail_trig=tr_t, trail_dd=tr_d, max_hold=7, daily_cap=cap)
        for sw, tr_s in [("NoSw", tr), ("L6b", tr[tr["l6b_on"]]), ("L6b+1.7T", tr[tr["l6b_on"] & (tr["t1_mkt_t"] >= 1.7)])]:
            m_is = le.eval_window(tr_s, cal, c3_ret, "2021-01-01", "2023-12-31", 2)
            m_24 = le.eval_window(tr_s, cal, c3_ret, "2024-01-01", "2024-12-31", 2)
            m_25 = le.eval_window(tr_s, cal, c3_ret, "2025-01-01", "2025-12-31", 2)
            m_26 = le.eval_window(tr_s, cal, c3_ret, "2026-01-01", "2026-12-14", 2)
            m_h2 = le.eval_window(tr_s, cal, c3_ret, "2026-07-01", "2026-12-14", 2)
            m_e = le.eval_window(tr_s, cal, c3_ret, "2025-01-01", "2026-12-14", 2)
            print(f"  {tag:28s} {sw:8s} | IS:{m_is['nav_120x']:.2f} 24:{m_24['nav_120x']:.2f} 25:{m_25['nav_120x']:.2f}({m_25['mdd_120%']:.0f}%) 26:{m_26['nav_120x']:.2f}(H2:{m_h2['nav_120x']:.2f},nH2={m_h2['exec_n']:2d}) | E25_26:{m_e['nav_120x']:.2f}x")
    print(f"[05b DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

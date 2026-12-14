#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_test_5m_entry_and_exits.py — Strict same-sample 5m Entry_B & Exit_E2/E3 vs Exit_E1/E4 comparison (zero bias!)."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W2C_DIR = Path(__file__).resolve().parent
if str(W2C_DIR) not in sys.path:
    sys.path.insert(0, str(W2C_DIR))

import _w2c_common as w2c  # noqa: E402
import _w2c_sim as w2s  # noqa: E402
import _w2c_eval as w2e  # noqa: E402


def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    cand = pd.read_parquet(W2C_DIR / "washout_panel_pit.parquet")
    panel = w2s.load_panel_dict()

    # Core focus pool for 5m audit: A14, w_union (t1_ret<=-3% or fade>=6%), ds_zt in [1, 10], above_ma20, amt>=10
    cand["w_union"] = (cand["t1_ret"] <= -0.03) | ((cand["t1_high_ret"] - cand["t1_ret"] >= 0.06) & (cand["t1_ret"] < 0.0))
    pool = cand[cand["a14_pass"] & cand["w_union"] & cand["t1_ds_zt"].between(1, 10) & cand["above_ma20"] & (cand["t1_amt_yi"] >= 10.0) & cand["buyable_open"]].copy()

    # 1. Audit 5m selection bias on Entry_A [0%, +3.5%]
    pool_ea = pool[pool["open_ret"].between(0.0, 0.035)].copy()
    print(f"=== 5m SELECTION BIAS AUDIT (A14 + W_union + ds1..10 + MA20 + Amt>=10 + Open[0,3.5%]) ===")
    print(f"Total daily rows={len(pool_ea)}, has_5m(T0)={int(pool_ea['has_5m'].sum())} ({pool_ea['has_5m'].mean()*100:.1f}%)")
    for hv in (True, False):
        sub = pool_ea[pool_ea["has_5m"] == hv]
        rets = []
        for r in sub.itertuples(index=False):
            stk = panel.get(r.code6)
            if stk:
                res = w2s.sim_trade_daily(stk, r.date, float(r.open), "E1_ZT", 0.0080)
                if res["ok"]:
                    rets.append(res["net_ret_080"])
        arr = np.array(rets)
        c2o = (sub["close"] / sub["open"] - 1.0).mean() * 100.0
        print(f"  has_5m={str(hv):5s}: n={len(arr):4d} | t0_c2o={c2o:+.2f}% | E1_ZT wr={(arr>0).mean()*100:.1f}% avg={arr.mean()*100:+.2f}% med={np.median(arr)*100:+.2f}%")

    # Load 5m bars for T0 and T+1..T+5 of pool stocks
    need_pairs: set[tuple[str, str]] = set()
    op_map: dict[tuple[str, str], float] = {}
    cl_map: dict[tuple[str, str], float] = {}
    for r in pool.itertuples(index=False):
        stk = panel.get(r.code6)
        if not stk:
            continue
        b0 = stk["d2i"].get(r.date)
        if b0 is None:
            continue
        for off in range(0, 6):
            if b0 + off < len(stk["dates"]):
                dt_k = stk["dates"][b0 + off]
                need_pairs.add((r.code6, dt_k))
                op_map[(r.code6, dt_k)] = float(stk["open"][b0 + off])
                cl_map[(r.code6, dt_k)] = float(stk["close"][b0 + off])
    bars_5m = w2c.load_verified_5m_bars(need_pairs, op_map, cl_map)
    print(f"Loaded {len(bars_5m)} verified 48-bar 5m stock-days in {time.time()-t0:.1f}s")

    # 2. Compare Exit_E1_ZT vs E1b_ZT_T1O vs E2_Youzi5m vs E3_Fast5m vs E4_T3C on EXACT SAME T0+T1 5m-covered subset
    same_rows = {"E1_ZT": [], "E1b_ZT_T1O": [], "E2_Youzi5m": [], "E3_Fast5m": [], "E4_T3C": []}
    for r in pool_ea.itertuples(index=False):
        stk = panel.get(r.code6)
        if not stk:
            continue
        b0 = stk["d2i"].get(r.date)
        if b0 is None or b0 + 1 >= len(stk["dates"]):
            continue
        # Require 5m on exit decision day (b0+1, or first non-ZT day for ZT lock)
        k_ex = b0 + 1
        if stk["is_zt"][b0]:
            while k_ex < len(stk["dates"]) - 1 and (k_ex - b0) < 8 and stk["is_zt"][k_ex] and (not stk["close_at_dt"][k_ex]):
                k_ex += 1
        if (r.code6, stk["dates"][k_ex]) not in bars_5m:
            continue
        for exm in ("E1_ZT", "E1b_ZT_T1O", "E4_T3C"):
            res = w2s.sim_trade_daily(stk, r.date, float(r.open), exm, 0.0080)
            if res["ok"]:
                same_rows[exm].append({"code6": r.code6, "name": r.name, "buy_date": r.date, "buy_hhmm": 925, "score": float(r.t1_amt_yi), "t1_ds_zt": int(r.t1_ds_zt), **res})
        for exm in ("E2_Youzi5m", "E3_Fast5m"):
            res = w2s.sim_trade_5m(stk, bars_5m, r.code6, r.date, float(r.open), exm, 0.0080)
            if res["ok"]:
                same_rows[exm].append({"code6": r.code6, "name": r.name, "buy_date": r.date, "buy_hhmm": 925, "score": float(r.t1_amt_yi), "t1_ds_zt": int(r.t1_ds_zt), **res})

    print(f"\n=== SAME-SAMPLE EXIT COMPARISON (exact same T+k 5m subset, n={len(same_rows['E1_ZT'])}) ===")
    df_e1 = pd.DataFrame(same_rows["E1_ZT"])
    for exm in ("E1_ZT", "E1b_ZT_T1O", "E2_Youzi5m", "E3_Fast5m", "E4_T3C"):
        df_x = pd.DataFrame(same_rows[exm])
        st_5y = w2e.eval_window_2c(df_x, cal, c3_ret, "2021-11-01", "2026-12-11", 1, False)
        st_25 = w2e.eval_window_2c(df_x, cal, c3_ret, "2025-01-01", "2026-12-11", 1, False)
        delta_avg = (df_x["net_ret_080"].mean() - df_e1["net_ret_080"].mean()) * 100.0 if len(df_x) else 0.0
        print(f"  {exm:12s}: n={len(df_x):3d} | 5Y: wr={st_5y['wr%']:5.1f}% avg={st_5y['avg80%']:+5.2f}% (dE1={delta_avg:+5.2f}%) 120x={st_5y['nav_120x']:.3f} mdd={st_5y['mdd_80%']:6.2f}% | E25_26: n={st_25['exec_n']:2d} wr={st_25['wr%']:5.1f}% avg={st_25['avg80%']:+5.2f}% 120x={st_25['nav_120x']:.3f}")

    # 3. Entry_B (5m intraday 09:35..10:30 turn-strong breakout) vs Entry_A on SAME T0 has_5m subset
    pool_t0_5m = pool[pool["has_5m"]].copy()
    eb_rows = {"Entry_A_Open0_35_E1": [], "Entry_B1_TurnRed2pct_E1": [], "Entry_B2_BrkT1High_E1": [], "Entry_B1_TurnRed2pct_E2": []}
    for r in pool_t0_5m.itertuples(index=False):
        stk = panel.get(r.code6)
        bmat = bars_5m.get((r.code6, r.date))
        if stk is None or bmat is None:
            continue
        if 0.0 <= float(r.open_ret) <= 0.035:
            res = w2s.sim_trade_daily(stk, r.date, float(r.open), "E1_ZT", 0.0080)
            if res["ok"]:
                eb_rows["Entry_A_Open0_35_E1"].append({"code6": r.code6, "name": r.name, "buy_date": r.date, "buy_hhmm": 925, "score": float(r.t1_amt_yi), **res})

        zt_px = float(r.zt_px)
        t1_cl = float(r.t1_close)
        t1_hi = float(r.t1_high)
        # Scan bars 0..11 (09:35..10:30); enter at bar[j+1] open if < zt_px
        got_b1 = got_b2 = False
        for j in range(0, 12):
            px_c = float(bmat[j, 4])
            nx_op = float(bmat[j + 1, 1])
            nx_hh = int(bmat[j + 1, 0])
            if nx_op <= 0 or nx_op >= zt_px - 1e-6:
                continue
            if (not got_b1) and (-0.03 <= float(r.open_ret) <= 0.035) and (px_c >= t1_cl * 1.02):
                got_b1 = True
                res1 = w2s.sim_trade_daily(stk, r.date, nx_op, "E1_ZT", 0.0080)
                if res1["ok"]:
                    eb_rows["Entry_B1_TurnRed2pct_E1"].append({"code6": r.code6, "name": r.name, "buy_date": r.date, "buy_hhmm": nx_hh, "score": float(r.t1_amt_yi), **res1})
                res2 = w2s.sim_trade_5m(stk, bars_5m, r.code6, r.date, nx_op, "E2_Youzi5m", 0.0080)
                if res2["ok"]:
                    eb_rows["Entry_B1_TurnRed2pct_E2"].append({"code6": r.code6, "name": r.name, "buy_date": r.date, "buy_hhmm": nx_hh, "score": float(r.t1_amt_yi), **res2})
            if (not got_b2) and (float(r.open) <= t1_hi) and (px_c > t1_hi):
                got_b2 = True
                res3 = w2s.sim_trade_daily(stk, r.date, nx_op, "E1_ZT", 0.0080)
                if res3["ok"]:
                    eb_rows["Entry_B2_BrkT1High_E1"].append({"code6": r.code6, "name": r.name, "buy_date": r.date, "buy_hhmm": nx_hh, "score": float(r.t1_amt_yi), **res3})

    print(f"\n=== SAME-SAMPLE ENTRY_B (5m 09:35..10:30) vs ENTRY_A (09:25) ===")
    for k, lst in eb_rows.items():
        df_x = pd.DataFrame(lst)
        st_5y = w2e.eval_window_2c(df_x, cal, c3_ret, "2021-11-01", "2026-12-11", 1, False)
        st_25 = w2e.eval_window_2c(df_x, cal, c3_ret, "2025-01-01", "2026-12-11", 1, False)
        print(f"  {k:26s}: pool={len(df_x):3d} | 5Y: wr={st_5y['wr%']:5.1f}% avg={st_5y['avg80%']:+5.2f}% 120x={st_5y['nav_120x']:.3f} | E25_26: n={st_25['exec_n']:2d} wr={st_25['wr%']:5.1f}% avg={st_25['avg80%']:+5.2f}% 120x={st_25['nav_120x']:.3f}")

    print(f"\n[03_test_5m_entry_and_exits DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

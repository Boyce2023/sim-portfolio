#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02b_diag_highboard_slices.py — Strict high-board, high-turnover, high-amt slices & rank check."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True
import numpy as np, pandas as pd

W2C_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(W2C_DIR))
import _w2c_common as w2c
import _w2c_sim as w2s
import _w2c_eval as w2e

def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    cand = pd.read_parquet(W2C_DIR / "washout_panel_pit.parquet")
    sup = cand[cand["buyable_open"] & cand["open_ret"].between(-0.005, 0.055)].copy()
    panel = w2s.load_panel_dict()
    rows = []
    for r in sup.itertuples(index=False):
        stk = panel.get(r.code6)
        if not stk: continue
        res = w2s.sim_trade_daily(stk, r.date, float(r.open), "E1_ZT", 0.0080)
        if not res["ok"]: continue
        rows.append({
            "code6": r.code6, "name": r.name, "mkt": r.mkt, "signal_date": r.t1_date,
            "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
            "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
            "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"],
            "score": float(r.t1_real_turn if np.isfinite(r.t1_real_turn) else 0.0),
            "t1_max_stk": float(r.t1_max_stk_45d or 0), "t1_ds_zt": int(r.t1_ds_zt),
            "t1_ret": float(r.t1_ret), "t1_high_gap": float(r.t1_high_ret - r.t1_ret),
            "t0_open_ret": float(r.open_ret), "t1_amt_yi": float(r.t1_amt_yi or 0),
            "t1_real_turn": float(r.t1_real_turn or 0), "amt_vs_ma5": float(r.amt_vs_ma5 or 1),
            "t1_lasa": float(r.t1_lhb_1d_lasa_pct or 0), "t1_yz": bool(r.t1_yz_anchor_15d),
            "t1_mkt_t": float(r.t1_mkt_t) if np.isfinite(r.t1_mkt_t) else np.nan,
            "t1_zt_cnt": float(r.t1_zt_cnt or 0), "above_ma10": bool(r.above_ma10), "above_ma20": bool(r.above_ma20),
            "a14_pass": bool(r.a14_pass), "ov_shigh": bool(r.ov_univ_shigh_d1),
            "ov_abn": bool(r.ov_abn12 or r.ov_c3_a14 or r.ov_m5b_a14), "t1_consec_down": int(r.t1_consec_down or 0),
        })
    sdf = pd.DataFrame(rows)
    sdf["w3"] = sdf["t1_ret"] <= -0.03
    sdf["w_un"] = sdf["w3"] | ((sdf["t1_high_gap"] >= 0.06) & (sdf["t1_ret"] < 0.0))

    b_10 = lambda d: d["a14_pass"] & (d["mkt"] != "20cm") & d["w_un"] & d["t0_open_ret"].between(0.0, 0.045)
    slices = [
        ("10cm_Stk3_ds1_5", lambda d: b_10(d) & (d["t1_max_stk"] >= 3) & d["t1_ds_zt"].between(1, 5)),
        ("10cm_Stk4_ds1_5", lambda d: b_10(d) & (d["t1_max_stk"] >= 4) & d["t1_ds_zt"].between(1, 5)),
        ("10cm_Stk5_ds1_5", lambda d: b_10(d) & (d["t1_max_stk"] >= 5) & d["t1_ds_zt"].between(1, 5)),
        ("10cm_Stk3_ds1_5_Turn25", lambda d: b_10(d) & (d["t1_max_stk"] >= 3) & d["t1_ds_zt"].between(1, 5) & (d["t1_real_turn"] >= 25.0)),
        ("10cm_Stk3_ds1_5_Turn35", lambda d: b_10(d) & (d["t1_max_stk"] >= 3) & d["t1_ds_zt"].between(1, 5) & (d["t1_real_turn"] >= 35.0)),
        ("10cm_Stk4_ds1_5_Turn25", lambda d: b_10(d) & (d["t1_max_stk"] >= 4) & d["t1_ds_zt"].between(1, 5) & (d["t1_real_turn"] >= 25.0)),
        ("10cm_Stk4_ds1_5_Turn35", lambda d: b_10(d) & (d["t1_max_stk"] >= 4) & d["t1_ds_zt"].between(1, 5) & (d["t1_real_turn"] >= 35.0)),
        ("10cm_Stk3_ds1_5_Amt15_Turn25", lambda d: b_10(d) & (d["t1_max_stk"] >= 3) & d["t1_ds_zt"].between(1, 5) & (d["t1_amt_yi"] >= 15.0) & (d["t1_real_turn"] >= 25.0)),
        ("10cm_Stk4_ds1_5_Amt15_Turn25", lambda d: b_10(d) & (d["t1_max_stk"] >= 4) & d["t1_ds_zt"].between(1, 5) & (d["t1_amt_yi"] >= 15.0) & (d["t1_real_turn"] >= 25.0)),
        ("10cm_Stk4_ds1_3_Amt15_Turn30", lambda d: b_10(d) & (d["t1_max_stk"] >= 4) & d["t1_ds_zt"].between(1, 3) & (d["t1_amt_yi"] >= 15.0) & (d["t1_real_turn"] >= 30.0)),
        ("AllMkt_ds1_5_Amt15_Turn35_MA20", lambda d: d["a14_pass"] & d["w_un"] & d["above_ma20"] & d["t1_ds_zt"].between(1, 5) & (d["t1_amt_yi"] >= 15.0) & (d["t1_real_turn"] >= 35.0) & d["t0_open_ret"].between(0.0, 0.045)),
        ("AllMkt_ds1_5_Amt15_Turn35_Yz", lambda d: d["a14_pass"] & d["w_un"] & d["above_ma20"] & d["t1_ds_zt"].between(1, 5) & (d["t1_amt_yi"] >= 15.0) & (d["t1_real_turn"] >= 35.0) & d["t1_yz"] & d["t0_open_ret"].between(0.0, 0.045)),
        ("10cm_Stk3_ds1_5_Amt15_Op1_55", lambda d: d["a14_pass"] & (d["mkt"] != "20cm") & (d["t1_max_stk"] >= 3) & d["t1_ds_zt"].between(1, 5) & d["w_un"] & d["above_ma20"] & (d["t1_amt_yi"] >= 15.0) & d["t0_open_ret"].between(0.01, 0.055)),
        ("10cm_Stk4_ds1_5_Amt15_Op1_55", lambda d: d["a14_pass"] & (d["mkt"] != "20cm") & (d["t1_max_stk"] >= 4) & d["t1_ds_zt"].between(1, 5) & d["w_un"] & d["above_ma20"] & (d["t1_amt_yi"] >= 15.0) & d["t0_open_ret"].between(0.01, 0.055)),
        ("10cm_Stk3_ds2_5_Amt15_Turn25_ExSHigh", lambda d: b_10(d) & (d["t1_max_stk"] >= 3) & d["t1_ds_zt"].between(2, 5) & (d["t1_amt_yi"] >= 15.0) & (d["t1_real_turn"] >= 25.0) & (~d["ov_shigh"])),
    ]
    out = []
    for nm, fn in slices:
        sub = sdf[fn(sdf)].copy()
        rec = {"slice": nm, "ov_sh%": round(float(sub["ov_shigh"].mean()*100), 1) if len(sub) else 0.0}
        for wnm, lo, hi in [("5Y", "2021-11-01", "2026-12-11"), ("P1a", "2021-11-01", "2024-09-23"), ("P2", "2025-01-01", "2025-12-31"), ("P3", "2026-01-01", "2026-12-11"), ("P4", "2026-07-01", "2026-12-11"), ("E25_26", "2025-01-01", "2026-12-11")]:
            st = w2e.eval_window_2c(sub, cal, c3_ret, lo, hi, n_slots=1, run_rand=False)
            rec[f"{wnm}_n"] = st["pool_n"]; rec[f"{wnm}_dew80"] = st["dew80%"]; rec[f"{wnm}_120x"] = st["nav_120x"]
        out.append(rec)
    print("=== STRICT HIGH-BOARD & HIGH-TURNOVER SLICES (E1_ZT, 1-slot) ===")
    print(pd.DataFrame(out).to_string(index=False))
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

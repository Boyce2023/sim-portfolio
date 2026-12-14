#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02c_mine_focused_and_5m.py — Focused plateau check on high-board washout + same-sample 5m test."""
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
    # Focus superset: 10cm, max_stk>=3, ds_zt<=10, buyable_open, open_ret in [-0.01, 0.055]
    sup = cand[cand["buyable_open"] & (cand["mkt"] != "20cm") & (cand["t1_max_stk_45d"].fillna(0) >= 3) & cand["t1_ds_zt"].between(1, 10) & cand["open_ret"].between(-0.01, 0.055)].copy()
    panel = w2s.load_panel_dict()
    sim_by_ex = {}
    for exm in ("E1_ZT", "E1b_ZT_T1O", "E4_T3C", "E4_T5C"):
        rows = []
        for r in sup.itertuples(index=False):
            stk = panel.get(r.code6)
            if not stk: continue
            res = w2s.sim_trade_daily(stk, r.date, float(r.open), exm, 0.0080)
            if not res["ok"]: continue
            rows.append({
                "code6": r.code6, "name": r.name, "mkt": r.mkt, "signal_date": r.t1_date,
                "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
                "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
                "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"],
                "score": float(r.t1_amt_yi or 0.0), "t1_max_stk": float(r.t1_max_stk_45d or 0),
                "t1_ds_zt": int(r.t1_ds_zt), "t1_ret": float(r.t1_ret), "t1_high_gap": float(r.t1_high_ret - r.t1_ret),
                "t0_open_ret": float(r.open_ret), "t1_amt_yi": float(r.t1_amt_yi or 0),
                "t1_real_turn": float(r.t1_real_turn or 0), "amt_vs_ma5": float(r.amt_vs_ma5 or 1),
                "t1_lasa": float(r.t1_lhb_1d_lasa_pct or 0), "t1_yz": bool(r.t1_yz_anchor_15d),
                "t1_mkt_t": float(r.t1_mkt_t) if np.isfinite(r.t1_mkt_t) else np.nan,
                "above_ma20": bool(r.above_ma20), "a14_pass": bool(r.a14_pass),
                "ov_shigh": bool(r.ov_univ_shigh_d1), "ov_abn": bool(r.ov_abn12 or r.ov_c3_a14 or r.ov_m5b_a14),
                "has_5m": bool(r.has_5m),
            })
        df_s = pd.DataFrame(rows)
        df_s["w3"] = df_s["t1_ret"] <= -0.03
        df_s["w4"] = df_s["t1_ret"] <= -0.04
        df_s["w_un"] = df_s["w3"] | ((df_s["t1_high_gap"] >= 0.06) & (df_s["t1_ret"] < 0.0))
        sim_by_ex[exm] = df_s

    grid = []
    for stk_min in (3, 4, 5):
        for amt_min in (10.0, 15.0, 20.0):
            for trn_min in (15.0, 25.0, 35.0):
                for ds_hi in (3, 5):
                    for olo, ohi, otag in [(0.0, 0.045, "0_45"), (0.005, 0.050, "05_50")]:
                        for exm in ("E1_ZT", "E1b_ZT_T1O", "E4_T3C"):
                            d = sim_by_ex[exm]
                            m = d["a14_pass"] & d["w_un"] & (d["t1_max_stk"] >= stk_min) & (d["t1_amt_yi"] >= amt_min) & (d["t1_real_turn"] >= trn_min) & d["t1_ds_zt"].between(1, ds_hi) & d["t0_open_ret"].between(olo, ohi)
                            sub = d[m]
                            rec = {"id": f"Stk{stk_min}_A{int(amt_min)}_T{int(trn_min)}_ds1_{ds_hi}_Op{otag}_{exm}"}
                            for wnm, lo, hi in [("5Y", "2021-11-01", "2026-12-11"), ("P1a", "2021-11-01", "2024-09-23"), ("P2", "2025-01-01", "2025-12-31"), ("P3", "2026-01-01", "2026-12-11"), ("P4", "2026-07-01", "2026-12-11"), ("E25_26", "2025-01-01", "2026-12-11")]:
                                st = w2e.eval_window_2c(sub, cal, c3_ret, lo, hi, n_slots=1, run_rand=False)
                                rec[f"{wnm}_n"] = st["pool_n"]; rec[f"{wnm}_dew80"] = st["dew80%"]; rec[f"{wnm}_120x"] = st["nav_120x"]
                            grid.append(rec)
    gdf = pd.DataFrame(grid)
    gdf.to_csv(W2C_DIR / "_cache_focused_plateau.csv", index=False)
    print("=== TOP 15 BY 5Y_120x (5Y_n>=40) ===")
    print(gdf[gdf["5Y_n"] >= 40].sort_values("5Y_120x", ascending=False).head(15)[["id", "5Y_n", "5Y_dew80", "5Y_120x", "P1a_dew80", "P1a_120x", "P2_120x", "P3_120x", "P4_120x", "E25_26_n", "E25_26_dew80", "E25_26_120x"]].to_string(index=False))
    print("\n=== TOP 15 BY E25_26_120x (E25_26_n>=30) ===")
    print(gdf[gdf["E25_26_n"] >= 30].sort_values("E25_26_120x", ascending=False).head(15)[["id", "5Y_n", "5Y_dew80", "5Y_120x", "P1a_dew80", "P1a_120x", "P2_120x", "P3_120x", "P4_120x", "E25_26_n", "E25_26_dew80", "E25_26_120x"]].to_string(index=False))
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_audit_and_deliver_y5_y6.py — Full D15 + 200x rand + exTop3(120/150) + overlaps & parquet deliverables."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
from typing import Any
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np, pandas as pd
from importlib import import_module

W3R_DIR = Path(__file__).resolve().parent
if str(W3R_DIR) not in sys.path:
    sys.path.insert(0, str(W3R_DIR))
import _y_common as yc
import _w2c_common as w2c
import _w3_sub_and_exits as w3s


def eval_specs(specs: list[tuple[str, str, str, int, Any, Any, Any, bool]], cal: list[str], c3_ret: dict[str, float]) -> pd.DataFrame:
    rows = []
    for sid, fam, exm, ns, df_src, sc, asc, rr in specs:
        sub = df_src.copy()
        n_s = max(len(sub), 1)
        rec: dict[str, Any] = {
            "strat_id": sid, "family": fam, "exit_mode": exm, "n_slots": ns,
            "ov_s5%": round(float(sub["ov_s5"].sum() / n_s * 100), 1),
            "ov_c30%": round(float(sub["ov_c30"].sum() / n_s * 100), 1),
            "ov_d20%": round(float(sub["ov_d20"].sum() / n_s * 100), 1),
            "ov_l52%": round(float(sub["ov_l52"].sum() / n_s * 100), 1),
            "ov_abn_all%": round(float((sub["ov_abn"] if "ov_abn" in sub.columns else sub["ov_m5b"]).sum() / n_s * 100), 1),
        }
        for wnm, lo, hi in yc.WINDOWS_5P:
            st = yc.eval_window_y(sub, cal, c3_ret, lo, hi, n_slots=ns, run_rand=(rr and wnm in ("ALL_5Y", "E25_26")), sort_cols=sc, asc=asc)
            for k, v in st.items():
                rec[f"{wnm}_{k}"] = v
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    m2 = import_module("02_mine_y5_c4_refine")
    m3 = import_module("03_mine_y6_zhongjun")

    y5_raw = pd.read_parquet(W3R_DIR / "_cache_y5_panel.parquet")
    p5 = yc.load_panel_y(yc.W2C_DIR / "_cache_daily_panel.parquet")
    df5 = m2.sim_y5(y5_raw, p5)

    y6_raw = pd.read_parquet(W3R_DIR / "_cache_y6_panel.parquet")
    p6 = yc.load_panel_y(W3R_DIR / "_cache_y6_daily_panel.parquet")
    d6_e1 = m3.pre_sim_y6(y6_raw, p6, "E1_ZT")
    d6_t1 = m3.pre_sim_y6(y6_raw, p6, "E_T1C")
    d6_m5 = m3.pre_sim_y6(y6_raw, p6, "E_MA5")

    c4_50 = df5["t1_ds_zt"].between(2, 5) & df5["t0_open_ret"].between(0.005, 0.050)
    c4_55 = df5["t1_ds_zt"].between(2, 5) & df5["t0_open_ret"].between(0.005, 0.055)
    y5_win = df5[c4_55 & (df5["amt_vs_ma5"] <= 1.0) & (df5["t1_lb_promo"] >= 20.0)].copy()

    b_y6 = (d6_e1["t1_amt20"] >= 15.0) & ((d6_e1["t1_zt20"] >= 1) | (d6_e1["t1_ret20"] >= 0.25)) & (d6_e1["t1_ret"] <= -0.03) & (d6_e1["t1_c_ma20"] >= 1.0) & d6_e1["t0_open_ret"].between(0.0, 0.04)
    y6_rep = d6_e1[b_y6 & (d6_e1["mkt"] != "20cm") & (d6_e1["t1_l_ma10"] <= 1.01)].copy()

    specs = [
        ("Y5_Base_C4_ds2_5_Op05_50_2s", "Y5", "E1_ZT", 2, df5[c4_50], None, None, True),
        ("Y5_Sh10_Op05_50_2s", "Y5", "E1_ZT", 2, df5[c4_50 & (df5["amt_vs_ma5"] <= 1.0)], None, None, True),
        ("Y5_Pr25_Op05_50_2s", "Y5", "E1_ZT", 2, df5[c4_50 & (df5["t1_lb_promo"] >= 25.0)], None, None, True),
        ("Y5_Sh10_Pr20_Op05_50_2s", "Y5", "E1_ZT", 2, df5[c4_50 & (df5["amt_vs_ma5"] <= 1.0) & (df5["t1_lb_promo"] >= 20.0)], None, None, True),
        ("Y5_Sh10_Pr20_Op05_55_2s", "Y5", "E1_ZT", 2, y5_win, None, None, True),
        ("Y5_Sh10_Pr20_Op05_55_1s", "Y5", "E1_ZT", 1, y5_win, None, None, True),
        ("Y5_Sh10_Pr25_Op05_55_2s", "Y5", "E1_ZT", 2, df5[c4_55 & (df5["amt_vs_ma5"] <= 1.0) & (df5["t1_lb_promo"] >= 25.0)], None, None, True),
        ("Y5_Sh10_Pr30_Op05_55_2s", "Y5", "E1_ZT", 2, df5[c4_55 & (df5["amt_vs_ma5"] <= 1.0) & (df5["t1_lb_promo"] >= 30.0)], None, None, True),
        ("Y5_ds2_4_Sh10_Pr20_Op05_55_2s", "Y5", "E1_ZT", 2, df5[df5["t1_ds_zt"].between(2, 4) & df5["t0_open_ret"].between(0.005, 0.055) & (df5["amt_vs_ma5"] <= 1.0) & (df5["t1_lb_promo"] >= 20.0)], None, None, True),
        ("Y5_Sh10_Op05_55_2s", "Y5", "E1_ZT", 2, df5[c4_55 & (df5["amt_vs_ma5"] <= 1.0)], None, None, True),
        ("Y5_Sh10_Pr20_Pure_ExAll", "Y5", "E1_ZT", 2, y5_win[~(y5_win["ov_s5"] | y5_win["ov_c30"] | y5_win["ov_l52"] | y5_win["ov_abn"])], None, None, True),
        ("Y5_Expand10_NegCtrl_2s", "Y5", "E1_ZT", 2, df5[c4_50 & (df5["amt_vs_ma5"] >= 1.0)], None, None, False),
        ("Y5_MaxLB5_Op05_50_2s", "Y5", "E1_ZT", 2, df5[c4_50 & (df5["t1_mkt_max_lb"] >= 5)], None, None, False),
        ("Y5_SortOpenDesc_Sh10_Pr20_2s", "Y5", "E1_ZT", 2, y5_win, ["buy_date", "buy_hhmm", "t0_open_ret", "code6"], [True, True, False, True], False),
        ("Y6_10cm_A15_TouchMA10_E1", "Y6", "E1_ZT", 1, y6_rep, None, None, True),
        ("Y6_10cm_A15_BelowMA5_E1", "Y6", "E1_ZT", 1, d6_e1[b_y6 & (d6_e1["mkt"] != "20cm") & (d6_e1["t1_c_ma5"] <= 1.0)], None, None, False),
        ("Y6_10cm_A20_TouchMA10_E1", "Y6", "E1_ZT", 1, d6_e1[b_y6 & (d6_e1["mkt"] != "20cm") & (d6_e1["t1_amt20"] >= 20.0) & (d6_e1["t1_l_ma10"] <= 1.01)], None, None, False),
        ("Y6_10cm_A15_ZT2_TouchMA10_E1", "Y6", "E1_ZT", 1, d6_e1[(d6_e1["mkt"] != "20cm") & (d6_e1["t1_amt20"] >= 15.0) & (d6_e1["t1_zt20"] >= 2) & (d6_e1["t1_ret"] <= -0.03) & (d6_e1["t1_c_ma20"] >= 1.0) & (d6_e1["t1_l_ma10"] <= 1.01) & d6_e1["t0_open_ret"].between(0.0, 0.04)], None, None, False),
        ("Y6_10cm_A15_TouchMA10_E_T1C", "Y6", "E_T1C", 1, d6_t1[(d6_t1["mkt"] != "20cm") & (d6_t1["t1_amt20"] >= 15.0) & ((d6_t1["t1_zt20"] >= 1) | (d6_t1["t1_ret20"] >= 0.25)) & (d6_t1["t1_ret"] <= -0.03) & (d6_t1["t1_c_ma20"] >= 1.0) & (d6_t1["t1_l_ma10"] <= 1.01) & d6_t1["t0_open_ret"].between(0.0, 0.04)], None, None, False),
        ("Y6_10cm_A15_TouchMA10_E_MA5", "Y6", "E_MA5", 1, d6_m5[(d6_m5["mkt"] != "20cm") & (d6_m5["t1_amt20"] >= 15.0) & ((d6_m5["t1_zt20"] >= 1) | (d6_m5["t1_ret20"] >= 0.25)) & (d6_m5["t1_ret"] <= -0.03) & (d6_m5["t1_c_ma20"] >= 1.0) & (d6_m5["t1_l_ma10"] <= 1.01) & d6_m5["t0_open_ret"].between(0.0, 0.04)], None, None, False),
        ("Y6_20cm_A15_TouchMA10_E1", "Y6", "E1_ZT", 1, d6_e1[b_y6 & (d6_e1["mkt"] == "20cm") & (d6_e1["t1_l_ma10"] <= 1.01)], None, None, True),
        ("Y6_20cm_A15_W4_Mkt17T_E_MA5", "Y6", "E_MA5", 2, d6_m5[(d6_m5["mkt"] == "20cm") & (d6_m5["t1_amt20"] >= 15.0) & ((d6_m5["t1_zt20"] >= 1) | (d6_m5["t1_ret20"] >= 0.25)) & (d6_m5["t1_ret"] <= -0.04) & (d6_m5["t1_c_ma20"] >= 1.0) & (d6_m5["t1_l_ma10"] <= 1.01) & (d6_m5["t1_mkt_t"] >= 1.7) & d6_m5["t0_open_ret"].between(0.0, 0.04)], None, None, False),
        ("Y6_10cm_A30_T20_TouchMA10_E1", "Y6", "E1_ZT", 1, d6_e1[(d6_e1["mkt"] != "20cm") & (d6_e1["t1_amt_yi"] >= 30.0) & (d6_e1["t1_real_turn"] >= 20.0) & (d6_e1["t1_c_ma20"] >= 1.0) & (d6_e1["t1_l_ma10"] <= 1.01) & d6_e1["t0_open_ret"].between(0.0, 0.045)], None, None, True),
        ("Y6_10cm_NegCtrl_Op_Neg7_m2", "Y6", "E1_ZT", 1, d6_e1[(d6_e1["mkt"] != "20cm") & (d6_e1["t1_amt20"] >= 15.0) & ((d6_e1["t1_zt20"] >= 1) | (d6_e1["t1_ret20"] >= 0.25)) & (d6_e1["t1_ret"] <= -0.03) & (d6_e1["t1_c_ma20"] >= 1.0) & (d6_e1["t1_l_ma10"] <= 1.01) & d6_e1["t0_open_ret"].between(-0.07, -0.02)], None, None, False),
    ]
    mat = eval_specs(specs, cal, c3_ret)
    mat.to_csv(W3R_DIR / "y5_y6_matrix.csv", index=False)

    # Save representative Y5 & Y6 trades parquet
    parts = []
    for fam, df_tr in [("Y5", y5_win), ("Y6", y6_rep)]:
        t = df_tr.copy().sort_values(["buy_date", "code6"])
        t["family"] = fam
        t["net_ret_120"] = (1.0 + t["gross_ret"]) * (1.0 - 0.0120) - 1.0
        t["net_ret_150"] = (1.0 + t["gross_ret"]) * (1.0 - 0.0150) - 1.0
        t["net_ret_200"] = (1.0 + t["gross_ret"]) * (1.0 - 0.0200) - 1.0
        pk1 = set(zip(w3s.pick_nslot_fifo(t, 1, True, sort_cols=["buy_date", "buy_hhmm", "score", "code6"], asc=[True, True, False, True])["buy_date"], w3s.pick_nslot_fifo(t, 1, True, sort_cols=["buy_date", "buy_hhmm", "score", "code6"], asc=[True, True, False, True])["code6"]))
        pk2 = set(zip(w3s.pick_nslot_fifo(t, 2, True, sort_cols=["buy_date", "buy_hhmm", "score", "code6"], asc=[True, True, False, True])["buy_date"], w3s.pick_nslot_fifo(t, 2, True, sort_cols=["buy_date", "buy_hhmm", "score", "code6"], asc=[True, True, False, True])["code6"]))
        t["slot_1_picked"] = [(b, c) in pk1 for b, c in zip(t["buy_date"], t["code6"])]
        t["slot_2_picked"] = [(b, c) in pk2 for b, c in zip(t["buy_date"], t["code6"])]
        parts.append(t)
    pd.concat(parts, ignore_index=True).to_parquet(W3R_DIR / "y5_y6_trades.parquet", index=False)

    scols = ["strat_id", "ALL_5Y_pool_n", "ALL_5Y_nav_120x", "ALL_5Y_rand200_150_p10", "P1a_Pre924_nav_120x", "P2_2025_nav_120x", "P3_2026_nav_120x", "P4_26H2_nav_120x", "E25_26_pool_n", "E25_26_nav_120x", "E25_26_nav_150x", "E25_26_nav_200x", "E25_26_ex300_120x", "E25_26_mdd_120%", "E25_26_exTop3_120x", "E25_26_exTop3_150x", "E25_26_rand200_150_p10", "E25_26_rand200_150_win%", "ov_s5%", "ov_c30%", "ov_l52%"]
    print("=== FULL Y5 & Y6 D15 AUDIT MATRIX ===")
    print(mat[scols].to_string(index=False))
    print(f"[04_audit_and_deliver_y5_y6 DONE in {time.time()-t0:.1f}s]")

if __name__ == "__main__":
    main()

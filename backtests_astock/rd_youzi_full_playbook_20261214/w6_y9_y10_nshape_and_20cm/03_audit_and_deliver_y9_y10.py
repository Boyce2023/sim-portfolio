#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_audit_and_deliver_y9_y10.py — Full D15 + 200x rand + overlaps & parquet deliverables for Round 4B."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
from typing import Any
from importlib import import_module
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True
import numpy as np, pandas as pd

W6_DIR = Path(__file__).resolve().parent
if str(W6_DIR) not in sys.path:
    sys.path.insert(0, str(W6_DIR))
import _y9_common as y9c
import _y_common as yc
import _w2c_common as w2c
import _w3_sub_and_exits as w3s


def eval_table(specs: list[tuple[str, str, str, int, pd.DataFrame, bool]], cal: list[str], c3_ret: dict[str, float]) -> pd.DataFrame:
    rows = []
    for sid, fam, exm, ns, sub, rr in specs:
        n_s = max(len(sub), 1)
        rec: dict[str, Any] = {
            "strat_id": sid, "family": fam, "exit_mode": exm, "n_slots": ns,
            "ov_s5%": round(float(sub["ov_s5"].sum() / n_s * 100), 1),
            "ov_s1to2%": round(float(sub["ov_s12"].sum() / n_s * 100), 1),
            "ov_s20cm%": round(float(sub["ov_s20"].sum() / n_s * 100), 1),
            "ov_duli20cm%": round(float(sub["ov_d20"].sum() / n_s * 100), 1),
            "ov_rc1%": round(float(sub["ov_rc1"].sum() / n_s * 100), 1),
            "ov_c30%": round(float(sub["ov_c30"].sum() / n_s * 100), 1),
            "ov_l52%": round(float(sub["ov_l52"].sum() / n_s * 100), 1),
        }
        for wnm, lo, hi in yc.WINDOWS_5P:
            st = yc.eval_window_y(sub, cal, c3_ret, lo, hi, n_slots=ns, run_rand=(rr and wnm in ("ALL_5Y", "E25_26")))
            for k, v in st.items():
                rec[f"{wnm}_{k}"] = v
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    panel = yc.load_panel_y(W6_DIR / "_cache_y9_y10_daily_panel.parquet")
    y9_raw = pd.read_parquet(W6_DIR / "_cache_y9_panel.parquet")
    y10_raw = pd.read_parquet(W6_DIR / "_cache_y10_panel.parquet")
    m2 = import_module("02_mine_y9_y10")
    d9 = m2.pre_sim(y9_raw, panel, "E1_ZT")
    d9t = m2.pre_sim(y9_raw, panel, "E_T1C")
    d10 = m2.pre_sim(y10_raw, panel, "E1_ZT")
    d10t = m2.pre_sim(y10_raw, panel, "E_T1C")

    y9_rep = d9t[d9t["a14_pass"] & (d9t["mkt"] != "20cm") & (d9t["t1_n_prev_stk"] >= 4) & d9t["t1_n_gap"].between(1, 2) & (d9t["t1_amt_yi"] >= 10) & d9t["t0_open_ret"].between(-0.01, 0.04)].copy()
    y10a_rep = d10[d10["a14_pass"] & (d10["t1_high_gap"] >= 0.12) & (d10["t1_ret"] < 0) & (d10["t1_amt_yi"] >= 10) & d10["t0_open_ret"].between(0.02, 0.08)].copy()
    y10b_rep = d10[d10["a14_pass"] & d10["t1_ds_zt"].between(1, 3) & (d10["t1_ret"] <= -0.03) & (d10["t1_amt_vs_ma5"] <= 1.0) & (d10["t1_amt_yi"] >= 10) & d10["t0_open_ret"].between(0.005, 0.06)].copy()

    specs = [
        ("Y9_P4_g1_2_A10_Opm1_4_T1C_2s", "Y9", "E_T1C", 2, y9_rep, True),
        ("Y9_P4_g1_2_A10_Opm1_4_T1C_1s", "Y9", "E_T1C", 1, y9_rep, True),
        ("Y9_P4_g1_2_PureExS5_T1C_2s", "Y9", "E_T1C", 2, y9_rep[~y9_rep["ov_s5"]], True),
        ("Y9_P4_g1_3_A10_Opm1_4_T1C_2s", "Y9", "E_T1C", 2, d9t[d9t["a14_pass"] & (d9t["mkt"] != "20cm") & (d9t["t1_n_prev_stk"] >= 4) & d9t["t1_n_gap"].between(1, 3) & (d9t["t1_amt_yi"] >= 10) & d9t["t0_open_ret"].between(-0.01, 0.04)], True),
        ("Y9_P3_g1_3_A5_Op1_6_E1_2s", "Y9", "E1_ZT", 2, d9[d9["a14_pass"] & (d9["mkt"] != "20cm") & (d9["t1_n_prev_stk"] >= 3) & d9["t1_n_gap"].between(1, 3) & (d9["t1_amt_yi"] >= 5) & d9["t0_open_ret"].between(0.01, 0.06)], True),
        ("Y9_P3_g1_3_ShrkBrk_E1_2s", "Y9", "E1_ZT", 2, d9[d9["a14_pass"] & (d9["mkt"] != "20cm") & (d9["t1_n_prev_stk"] >= 3) & d9["t1_n_gap"].between(1, 3) & d9["t1_n_brk_shrink"] & (d9["t1_amt_yi"] >= 5) & d9["t0_open_ret"].between(0.01, 0.06)], False),
        ("Y9_P2_g1_3_A10_Op1_6_PureExS5_2s", "Y9", "E1_ZT", 2, d9[d9["a14_pass"] & (d9["mkt"] != "20cm") & (d9["t1_n_prev_stk"] >= 2) & d9["t1_n_gap"].between(1, 3) & (d9["t1_amt_yi"] >= 10) & d9["t0_open_ret"].between(0.01, 0.06) & (~d9["ov_s5"])], False),
        ("Y9_P3_NegCtrl_OpNeg7_m2", "Y9", "E1_ZT", 2, d9[d9["a14_pass"] & (d9["mkt"] != "20cm") & (d9["t1_n_prev_stk"] >= 3) & d9["t1_n_gap"].between(1, 3) & (d9["t1_amt_yi"] >= 5) & d9["t0_open_ret"].between(-0.07, -0.02)], False),
        ("Y10a_ZBG_A10_Op1_8_E1_2s", "Y10a", "E1_ZT", 2, d10[d10["a14_pass"] & d10["t1_hit_zt"] & (~d10["t1_is_zt"]) & (d10["t1_ret"] < 0) & (d10["t1_amt_yi"] >= 10) & d10["t0_open_ret"].between(0.01, 0.08)], False),
        ("Y10a_Fade10_A10_Op1_8_E1_2s", "Y10a", "E1_ZT", 2, d10[d10["a14_pass"] & (d10["t1_high_gap"] >= 0.10) & (d10["t1_ret"] < 0) & (d10["t1_amt_yi"] >= 10) & d10["t0_open_ret"].between(0.01, 0.08)], True),
        ("Y10a_Fade12_A10_Op2_8_E1_1s", "Y10a", "E1_ZT", 1, y10a_rep, True),
        ("Y10a_Fade12_A10_Op2_8_E1_2s", "Y10a", "E1_ZT", 2, y10a_rep, True),
        ("Y10a_Fade12_A12_Op2_8_E1_1s", "Y10a", "E1_ZT", 1, d10[d10["a14_pass"] & (d10["t1_high_gap"] >= 0.12) & (d10["t1_ret"] < 0) & (d10["t1_amt_yi"] >= 12) & d10["t0_open_ret"].between(0.02, 0.08)], True),
        ("Y10a_Fade12_A8_Op2_8_E1_1s", "Y10a", "E1_ZT", 1, d10[d10["a14_pass"] & (d10["t1_high_gap"] >= 0.12) & (d10["t1_ret"] < 0) & (d10["t1_amt_yi"] >= 8) & d10["t0_open_ret"].between(0.02, 0.08)], True),
        ("Y10a_Fade12_A10_Op15_8_E1_1s", "Y10a", "E1_ZT", 1, d10[d10["a14_pass"] & (d10["t1_high_gap"] >= 0.12) & (d10["t1_ret"] < 0) & (d10["t1_amt_yi"] >= 10) & d10["t0_open_ret"].between(0.015, 0.08)], True),
        ("Y10b_ds1_3_Sh10_A10_Op05_6_E1_2s", "Y10b", "E1_ZT", 2, y10b_rep, True),
        ("Y10b_ds1_3_Sh10_A10_Op05_6_E1_1s", "Y10b", "E1_ZT", 1, y10b_rep, True),
        ("Y10b_ds1_5_Sh10_A10_Op05_6_E1_2s", "Y10b", "E1_ZT", 2, d10[d10["a14_pass"] & d10["t1_ds_zt"].between(1, 5) & (d10["t1_ret"] <= -0.03) & (d10["t1_amt_vs_ma5"] <= 1.0) & (d10["t1_amt_yi"] >= 10) & d10["t0_open_ret"].between(0.005, 0.06)], True),
        ("Y10b_ds1_5_Sh10_A10_Mkt17T_2s", "Y10b", "E1_ZT", 2, d10[d10["a14_pass"] & d10["t1_ds_zt"].between(1, 5) & (d10["t1_ret"] <= -0.03) & (d10["t1_amt_vs_ma5"] <= 1.0) & (d10["t1_amt_yi"] >= 10) & (d10["t1_mkt_t"] >= 1.7) & d10["t0_open_ret"].between(0.005, 0.06)], False),
        ("Y10b_NegCtrl_OpNeg8_m2", "Y10b", "E1_ZT", 2, d10[d10["a14_pass"] & d10["t1_ds_zt"].between(1, 3) & (d10["t1_ret"] <= -0.03) & (d10["t1_amt_vs_ma5"] <= 1.0) & (d10["t1_amt_yi"] >= 10) & d10["t0_open_ret"].between(-0.08, -0.02)], False),
    ]
    mat = eval_table(specs, cal, c3_ret)
    mat.to_csv(W6_DIR / "y9_y10_matrix.csv", index=False)

    parts = []
    for fam, df_tr in [("Y9", y9_rep), ("Y10a", y10a_rep), ("Y10b", y10b_rep)]:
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
    pd.concat(parts, ignore_index=True).to_parquet(W6_DIR / "y9_y10_trades.parquet", index=False)

    scols = ["strat_id", "ALL_5Y_pool_n", "ALL_5Y_nav_120x", "ALL_5Y_rand200_150_p10", "P1a_Pre924_nav_120x", "P2_2025_nav_120x", "P3_2026_nav_120x", "P4_26H2_nav_120x", "E25_26_pool_n", "E25_26_nav_120x", "E25_26_mdd_120%", "E25_26_exTop3_120x", "E25_26_rand200_150_p10", "E25_26_rand200_150_win%", "ov_s5%", "ov_duli20cm%", "ov_rc1%"]
    print("=== FULL Y9 & Y10 D15 AUDIT MATRIX ===")
    print(mat[scols].to_string(index=False))
    print(f"[03_audit_and_deliver_y9_y10 DONE in {time.time()-t0:.1f}s]")

if __name__ == "__main__":
    main()

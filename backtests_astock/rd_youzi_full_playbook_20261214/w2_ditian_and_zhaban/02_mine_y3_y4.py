#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_mine_y3_y4.py — 5Y strict PIT mining of Family Y3 (Ditian/DeepReversal) and Y4 (Zhaban/Lanban)."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W2B_DIR = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2b_long_life_waves")
Y_DIR = Path("sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w2_ditian_and_zhaban")
for d in (str(W2B_DIR), str(Y_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from _w2b_eval import eval_w2b_window  # noqa: E402
from _y3_y4_sim import WINDOWS_Y, load_cal_c300, load_panel_dict, sim_y_exit  # noqa: E402

POOL_PQ = Y_DIR / "y3_y4_pit_pool.parquet"


def build_specs(p: pd.DataFrame) -> list[tuple[str, str, pd.Series, pd.Series, list[str]]]:
    a14 = p["a14_pass"].fillna(False)
    is10 = p["mkt"] != "20cm"
    is20 = p["mkt"] == "20cm"
    amt10 = p["t1_amt_yi"] >= 10.0
    o_hi = p["t0_open_ret"].between(0.01, 0.06)
    o_fl = p["t0_open_ret"].between(-0.02, 0.02)
    o_lo = p["t0_open_ret"].between(-0.06, -0.02)
    o_fr = p["t0_open_ret"].between(0.0, 0.045)
    o_zb = p["t0_open_ret"].between(0.005, 0.055)
    o_neg = p["t0_open_ret"].between(-0.06, -0.02)

    y3a = p["cand_y3a"].fillna(False) & a14
    y3b = p["cand_y3b"].fillna(False) & a14
    y4a = p["cand_y4a"].fillna(False) & a14
    y4b = p["cand_y4b"].fillna(False) & a14

    zb_red = (is10 & p["t1_ret"].between(0.01, 0.08)) | (is20 & p["t1_ret"].between(0.02, 0.16))
    lb_div = (p["t1_reopen_cnt"].fillna(0) >= 1) | (p["t1_amp"] >= 0.10)
    sc = p["t1_amt_yi"]

    return [
        # Family Y3a
        ("Y3a_All_HighOpen", "Y3a", y3a & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y3a_All_FlatOpen", "Y3a", y3a & o_fl, sc, ["E1_ZT", "T1_C"]),
        ("Y3a_All_LowOpen", "Y3a", y3a & o_lo, sc, ["E1_ZT", "T1_C"]),
        ("Y3a_Deep8_HighOpen", "Y3a", y3a & (p["t1_low_ret"] <= -0.08) & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y3a_Deep8_FlatOpen", "Y3a", y3a & (p["t1_low_ret"] <= -0.08) & o_fl, sc, ["E1_ZT", "T1_C"]),
        ("Y3a_TouchDT_All", "Y3a", y3a & p["t1_hit_dt_intra"].fillna(False) & p["t0_open_ret"].between(-0.03, 0.06), sc, ["E1_ZT", "T1_C"]),
        ("Y3a_TouchDT_HighOpen", "Y3a", y3a & p["t1_hit_dt_intra"].fillna(False) & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y3a_10cm_LB1_HighOpen", "Y3a", y3a & is10 & (p["t1_streak"] == 1) & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y3a_10cm_MultiB_HighOpen", "Y3a", y3a & is10 & (p["t1_streak"] >= 2) & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y3a_10cm_MultiB_FlatOpen", "Y3a", y3a & is10 & (p["t1_streak"] >= 2) & o_fl, sc, ["E1_ZT", "T1_C"]),
        ("Y3a_20cm_All", "Y3a", y3a & is20 & p["t0_open_ret"].between(-0.03, 0.07), sc, ["E1_ZT", "T1_C", "T3_C"]),
        ("Y3a_BigAmt10_HighOpen", "Y3a", y3a & amt10 & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y3a_BigAmt10_FlatOpen", "Y3a", y3a & amt10 & o_fl, sc, ["E1_ZT", "T1_C"]),
        # Family Y3b
        ("Y3b_All_FlatRed", "Y3b", y3b & o_fr, sc, ["T1_C", "T3_C", "E1_ZT"]),
        ("Y3b_Deep8_FlatRed", "Y3b", y3b & (p["t1_low_ret"] <= -0.08) & o_fr, sc, ["T1_C", "T3_C"]),
        ("Y3b_10cm_Amt10_FlatRed", "Y3b", y3b & is10 & amt10 & o_fr, sc, ["T1_C", "T3_C"]),
        ("Y3b_20cm_FlatRed", "Y3b", y3b & is20 & o_fr, sc, ["T1_C", "T3_C"]),
        ("Y3b_HighGene_FlatRed", "Y3b", y3b & (p["t1_max_streak_20d"] >= 2) & o_fr, sc, ["T1_C", "T3_C"]),
        # Family Y4a (Zhaban)
        ("Y4a_RedZB_All", "Y4a", y4a & zb_red & o_zb, sc, ["E1_ZT", "T1_C"]),
        ("Y4a_RedZB_HighGene", "Y4a", y4a & zb_red & (p["t1_max_streak_20d"] >= 2) & o_zb, sc, ["E1_ZT", "T1_C"]),
        ("Y4a_RedZB_DuanBan", "Y4a", y4a & zb_red & (p["t1_prev_streak"] >= 2) & o_zb, sc, ["E1_ZT", "T1_C"]),
        ("Y4a_RedZB_1B_Amt10_T20", "Y4a", y4a & zb_red & (p["t1_prev_streak"] == 0) & amt10 & (p["t1_real_turn"] >= 20.0) & o_zb, sc, ["E1_ZT", "T1_C"]),
        ("Y4a_GreenZB_HighGene", "Y4a", y4a & (p["t1_ret"] < 0) & (p["t1_max_streak_20d"] >= 2) & o_zb, sc, ["E1_ZT", "T1_C"]),
        ("Y4a_GreenZB_Amt10", "Y4a", y4a & (p["t1_ret"] < 0) & amt10 & o_zb, sc, ["E1_ZT", "T1_C"]),
        ("Y4a_ZB_Amt10_Turn20", "Y4a", y4a & amt10 & (p["t1_real_turn"] >= 20.0) & o_zb, sc, ["E1_ZT", "T1_C"]),
        ("Y4a_ZB_NegCtrl_LowOpen", "Y4a", y4a & (p["t1_max_streak_20d"] >= 2) & o_neg, sc, ["E1_ZT", "T1_C"]),
        # Family Y4b (Lanban by LB ladder)
        ("Y4b_10cm_LB1_Div_HighO", "Y4b", y4b & is10 & (p["t1_streak"] == 1) & lb_div & (p["t1_real_turn"] >= 25.0) & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y4b_10cm_LB2_Div_HighO", "Y4b", y4b & is10 & (p["t1_streak"] == 2) & lb_div & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y4b_10cm_LB3_Div_HighO", "Y4b", y4b & is10 & (p["t1_streak"] == 3) & lb_div & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y4b_10cm_LB4p_Div_HighO", "Y4b", y4b & is10 & (p["t1_streak"] >= 4) & lb_div & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y4b_10cm_LB2_Turn30_HighO", "Y4b", y4b & is10 & (p["t1_streak"] == 2) & (p["t1_real_turn"] >= 30.0) & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y4b_10cm_LB1_Turn40_HighO", "Y4b", y4b & is10 & (p["t1_streak"] == 1) & (p["t1_real_turn"] >= 40.0) & o_hi, sc, ["E1_ZT", "T1_C"]),
        ("Y4b_20cm_LanBan_HighO", "Y4b", y4b & is20 & ((p["t1_reopen_cnt"].fillna(0) >= 1) | (p["t1_amp"] >= 0.15) | (p["t1_real_turn"] >= 30.0)) & o_hi, sc, ["E1_ZT", "T1_C"]),
    ]


def main() -> None:
    t0 = time.time()
    p = pd.read_parquet(POOL_PQ)
    panel = load_panel_dict()
    cal, c3 = load_cal_c300()
    specs = build_specs(p)

    need: set[tuple[str, str, str]] = set()
    spec_idx = []
    for sid, fam, m, sc, exits in specs:
        idx = np.where(m.fillna(False).to_numpy(bool))[0]
        spec_idx.append((sid, fam, idx, sc.fillna(0.0).to_numpy(float), exits))
        for i in idx:
            bd, c6 = str(p["date"].iat[i]), str(p["code6"].iat[i])
            for ex in exits:
                need.add((bd, c6, ex))
    print(f"Specs={len(specs)}, unique (buy_date, code6, exit)={len(need)}")

    sim_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    for bd, c6, ex in need:
        stk = panel.get(c6)
        if stk is None:
            continue
        res = sim_y_exit(stk, bd, ex, 0.0080)
        if res.get("ok"):
            sim_cache[(bd, c6, ex)] = res
    print(f"Simulated {len(sim_cache)} outcomes in {time.time()-t0:.1f}s")

    dts = p["date"].astype(str).to_numpy()
    c6s = p["code6"].astype(str).to_numpy()
    nms = p["name"].astype(str).to_numpy()
    ov_cols = ["ov_s5_all", "ov_s1to2", "ov_s2to3", "ov_s3to4", "ov_s4to5", "ov_shigh", "ov_s20cm", "ov_sabn12", "ov_c3", "ov_m5b", "ov_duli4b", "ov_duli20cm", "ov_core30", "ov_l52"]
    ovs = {k: p[k].fillna(False).to_numpy(bool) for k in ov_cols}
    any_act = ovs["ov_s5_all"] | ovs["ov_sabn12"] | ovs["ov_c3"] | ovs["ov_m5b"]

    rows = []
    for sid, fam, idx, sc_arr, exits in spec_idx:
        for ex in exits:
            recs = []
            for i in idx:
                res = sim_cache.get((dts[i], c6s[i], ex))
                if res is None:
                    continue
                row_d = {
                    "buy_date": dts[i], "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
                    "code6": c6s[i], "name": nms[i], "score": float(sc_arr[i]), "gross_ret": res["gross_ret"],
                    "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"], "any_act": bool(any_act[i]),
                }
                for ok_c in ov_cols:
                    row_d[ok_c] = bool(ovs[ok_c][i])
                recs.append(row_d)
            tdf = pd.DataFrame(recs)
            if tdf.empty:
                continue
            for mode_lbl, sub_df in [("FULL", tdf), ("EX_ACTIVE", tdf[~tdf["any_act"]])]:
                if len(sub_df) < 10 and mode_lbl == "EX_ACTIVE":
                    continue
                for n_sl in (1, 2):
                    rec: dict[str, Any] = {"strategy_id": sid, "family": fam, "exit_mode": ex, "dedup_mode": mode_lbl, "slots": n_sl, "raw_n": len(sub_df)}
                    for ok_c in ("ov_s5_all", "ov_s1to2", "ov_s2to3", "ov_s3to4", "ov_shigh", "ov_sabn12", "ov_c3", "ov_m5b", "ov_l52"):
                        rec[f"{ok_c}%"] = round(float(sub_df[ok_c].mean() * 100.0), 1)
                    for wn, lo, hi in WINDOWS_Y:
                        m = eval_w2b_window(sub_df, cal, c3, lo, hi, n_slots=n_sl)
                        for mk in ("exec_n", "wr%", "dew80%", "avg80%", "plr", "nav80", "nav120", "nav150", "nav200", "ex300_120", "mdd80%", "exTop1", "exTop3", "exTop5", "exTopStk"):
                            rec[f"{wn}_{mk}"] = m[mk]
                    rows.append(rec)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(Y_DIR / "_cache_y3_y4_scan.csv", index=False)
    print(f"Saved _cache_y3_y4_scan.csv ({len(res_df)} rows) in {time.time()-t0:.1f}s")
    s1 = res_df[(res_df["slots"] == 1) & (res_df["dedup_mode"] == "EX_ACTIVE")]
    cols = ["strategy_id", "family", "exit_mode", "ALL_5Y_exec_n", "ALL_5Y_nav120", "P1a_Pre924_nav80", "P1b_924_nav80", "P2_2025_nav80", "P3_2026_nav80", "P4_26H2_nav80", "E25_26_exec_n", "E25_26_wr%", "E25_26_nav120", "E25_26_exTop3", "E25_26_exTopStk"]
    print("\n=== Top 15 EX_ACTIVE by ALL_5Y_nav120 (1-slot) ===")
    print(s1.sort_values("ALL_5Y_nav120", ascending=False).head(15)[cols].to_string(index=False))
    print("\n=== Top 15 EX_ACTIVE by E25_26_nav120 (1-slot) ===")
    print(s1.sort_values("E25_26_nav120", ascending=False).head(15)[cols].to_string(index=False))


if __name__ == "__main__":
    main()

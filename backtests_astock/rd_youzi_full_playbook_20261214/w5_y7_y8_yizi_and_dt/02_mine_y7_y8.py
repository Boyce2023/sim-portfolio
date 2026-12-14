#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_mine_y7_y8.py — 5Y strict PIT mining of Family Y7 (Yizi First-Reopen) and Y8 (Limit-Down Reversal)."""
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
W5_DIR = Path("sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w5_y7_y8_yizi_and_dt")
for d in (str(W2B_DIR), str(W5_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from _w2b_eval import eval_w2b_window  # noqa: E402
from _y7_y8_sim import WINDOWS_Y, load_cal_c300, load_panel_dict, sim_y_exit  # noqa: E402

POOL_PQ = W5_DIR / "y7_y8_pit_pool.parquet"


def build_specs(p: pd.DataFrame) -> list[tuple[str, str, pd.Series, pd.Series, list[str]]]:
    a14 = p["a14_pass"].fillna(False)
    is10 = p["mkt"] != "20cm"
    is20 = p["mkt"] == "20cm"
    amt5 = p["t1_amt_yi"] >= 5.0
    amt10 = p["t1_amt_yi"] >= 10.0
    gene2 = p["t1_max_streak_20d"] >= 2
    gene1 = p["t1_max_streak_10d"] >= 1
    nogene = p["t1_max_streak_20d"] == 0

    o_m1_6 = p["t0_open_ret"].between(-0.01, 0.06)
    o_0_5 = p["t0_open_ret"].between(0.0, 0.05)
    o_05_6 = p["t0_open_ret"].between(0.005, 0.06)
    o_1_6 = p["t0_open_ret"].between(0.01, 0.06)
    o_1_7 = p["t0_open_ret"].between(0.01, 0.07)
    o_fl = p["t0_open_ret"].between(-0.02, 0.02)
    o_m1_4 = p["t0_open_ret"].between(-0.01, 0.04)
    o_neg = p["t0_open_ret"].between(-0.07, -0.02)

    y8 = p["cand_y8"].fillna(False) & a14 & (~p["t1_hit_zt_intra"].fillna(False))
    sdt = y8 & p["t1_close_at_dt"].fillna(False)
    tdt7 = y8 & p["t1_hit_dt_intra"].fillna(False) & (p["t1_ret"] <= -0.07)
    dr8 = y8 & (p["t1_ret"] <= -0.08)
    dr9 = y8 & (p["t1_ret"] <= -0.09)

    y7 = p["cand_y7"].fillna(False) & a14
    y7a = y7 & p["t1_is_zt"].fillna(False)
    y7b = y7 & (~p["t1_is_zt"].fillna(False))
    sc = p["t1_amt_yi"]

    return [
        # Family Y8: Sealed DT
        ("Y8_SDT_All_M1_6", "Y8", sdt & o_m1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_All_0_5", "Y8", sdt & o_0_5, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_All_05_6", "Y8", sdt & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_All_1_6", "Y8", sdt & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_Amt5_05_6", "Y8", sdt & amt5 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_Amt5_1_6", "Y8", sdt & amt5 & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_Amt10_05_6", "Y8", sdt & amt10 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_Amt10_1_6", "Y8", sdt & amt10 & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_Gene2_05_6", "Y8", sdt & gene2 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_Gene2_Amt5_1_6", "Y8", sdt & gene2 & amt5 & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_NoGene_Amt5_05_6", "Y8", sdt & nogene & amt5 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_SDT_NegCtrl", "Y8", sdt & amt5 & o_neg, sc, ["E1_ZT", "T1_C"]),
        # Family Y8: Touch DT + <= -7% & Drop8/9
        ("Y8_TDT7_All_05_6", "Y8", tdt7 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_TDT7_Amt5_05_6", "Y8", tdt7 & amt5 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_TDT7_Amt10_05_6", "Y8", tdt7 & amt10 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_TDT7_Amt10_1_6", "Y8", tdt7 & amt10 & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_TDT7_Gene2_Amt5_05_6", "Y8", tdt7 & gene2 & amt5 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_TDT7_Gene2_Amt10_1_6", "Y8", tdt7 & gene2 & amt10 & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_Dr8_10cm_Amt10_0_5", "Y8", dr8 & is10 & amt10 & o_0_5, sc, ["E1_ZT", "T1_C"]),
        ("Y8_Dr8_10cm_Amt10_05_6", "Y8", dr8 & is10 & amt10 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_Dr8_10cm_Amt10_1_6", "Y8", dr8 & is10 & amt10 & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_Dr8_10cm_Gene1_Amt10_1_6", "Y8", dr8 & is10 & gene1 & amt10 & o_1_6, sc, ["E1_ZT", "T1_C", "T3_C"]),
        ("Y8_Dr8_10cm_Gene2_Amt10_1_6", "Y8", dr8 & is10 & gene2 & amt10 & o_1_6, sc, ["E1_ZT", "T1_C", "T3_C"]),
        ("Y8_Dr8_10cm_Amt10_NegCtrl", "Y8", dr8 & is10 & amt10 & o_neg, sc, ["E1_ZT", "T1_C"]),
        ("Y8_Dr9_10cm_Amt5_05_6", "Y8", dr9 & is10 & amt5 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_Dr9_10cm_Amt10_1_6", "Y8", dr9 & is10 & amt10 & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y8_20cm_Dr14_Amt10_1_7", "Y8", y8 & is20 & (p["t1_ret"] <= -0.14) & amt10 & o_1_7, sc, ["E1_ZT", "T1_C"]),
        # Family Y7a: Consecutive Yizi (>=2) + T-1 T-board ZT
        ("Y7a_10cm_YZ2p_T20_1_6", "Y7a", y7a & is10 & (p["t1_real_turn"] >= 20.0) & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y7a_10cm_YZ2p_T30_1_6", "Y7a", y7a & is10 & (p["t1_real_turn"] >= 30.0) & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y7a_10cm_YZ2p_T20_M1_4", "Y7a", y7a & is10 & (p["t1_real_turn"] >= 20.0) & o_m1_4, sc, ["E1_ZT", "T1_C"]),
        ("Y7a_10cm_YZ3p_T20_1_6", "Y7a", y7a & is10 & (p["t2_yizi_streak"] >= 3) & (p["t1_real_turn"] >= 20.0) & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y7a_10cm_YZ2p_Amt10_1_6", "Y7a", y7a & is10 & amt10 & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y7a_20cm_YZ2p_1_7", "Y7a", y7a & is20 & o_1_7, sc, ["E1_ZT", "T1_C"]),
        # Family Y7b: Consecutive Yizi (>=2) + T-1 First-Open Zhaban
        ("Y7b_All_1_6", "Y7b", y7b & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y7b_All_M1_4", "Y7b", y7b & o_m1_4, sc, ["E1_ZT", "T1_C"]),
        ("Y7b_Green_05_6", "Y7b", y7b & (p["t1_ret"] < 0.0) & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y7b_Green_Amt10_05_6", "Y7b", y7b & (p["t1_ret"] < 0.0) & amt10 & o_05_6, sc, ["E1_ZT", "T1_C"]),
        ("Y7b_Red_1_6", "Y7b", y7b & (p["t1_ret"] >= 0.0) & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y7b_Amt10_1_6", "Y7b", y7b & amt10 & o_1_6, sc, ["E1_ZT", "T1_C"]),
        ("Y7b_T30_1_6", "Y7b", y7b & (p["t1_real_turn"] >= 30.0) & o_1_6, sc, ["E1_ZT", "T1_C"]),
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
        if stk is not None:
            res = sim_y_exit(stk, bd, ex, 0.0080)
            if res.get("ok"):
                sim_cache[(bd, c6, ex)] = res
    print(f"Simulated {len(sim_cache)} outcomes in {time.time()-t0:.1f}s")

    dts, c6s, nms = p["date"].astype(str).to_numpy(), p["code6"].astype(str).to_numpy(), p["name"].astype(str).to_numpy()
    ov_cols = ["ov_s5_all", "ov_s1to2", "ov_s2to3", "ov_s3to4", "ov_s4to5", "ov_shigh", "ov_s20cm", "ov_sabn12", "ov_c3", "ov_m5b", "ov_duli4b", "ov_duli20cm", "ov_core30", "ov_l52", "ov_y4a", "ov_y5"]
    ovs = {k: p[k].fillna(False).to_numpy(bool) for k in ov_cols}
    any_act = ovs["ov_s5_all"] | ovs["ov_sabn12"] | ovs["ov_c3"] | ovs["ov_m5b"] | ovs["ov_y4a"] | ovs["ov_y5"]

    rows = []
    for sid, fam, idx, sc_arr, exits in spec_idx:
        for ex in exits:
            recs = []
            for i in idx:
                res = sim_cache.get((dts[i], c6s[i], ex))
                if res is None:
                    continue
                rd = {"buy_date": dts[i], "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
                      "code6": c6s[i], "name": nms[i], "score": float(sc_arr[i]), "gross_ret": res["gross_ret"],
                      "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"], "any_act": bool(any_act[i])}
                for ok_c in ov_cols:
                    rd[ok_c] = bool(ovs[ok_c][i])
                recs.append(rd)
            tdf = pd.DataFrame(recs)
            if tdf.empty:
                continue
            for mode_lbl, sub_df in [("FULL", tdf), ("EX_ACTIVE", tdf[~tdf["any_act"]])]:
                if len(sub_df) < 5 and mode_lbl == "EX_ACTIVE":
                    continue
                for n_sl in (1, 2):
                    rec: dict[str, Any] = {"strategy_id": sid, "family": fam, "exit_mode": ex, "dedup_mode": mode_lbl, "slots": n_sl, "raw_n": len(sub_df)}
                    for ok_c in ov_cols:
                        rec[f"{ok_c}%"] = round(float(sub_df[ok_c].mean() * 100.0), 1)
                    for wn, lo, hi in WINDOWS_Y:
                        mw = eval_w2b_window(sub_df, cal, c3, lo, hi, n_slots=n_sl)
                        for mk in ("exec_n", "wr%", "dew80%", "avg80%", "plr", "nav80", "nav120", "nav150", "nav200", "ex300_120", "mdd80%", "exTop1", "exTop3", "exTop5", "exTopStk"):
                            rec[f"{wn}_{mk}"] = mw[mk]
                    rows.append(rec)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(W5_DIR / "_cache_y7_y8_scan.csv", index=False)
    print(f"Saved _cache_y7_y8_scan.csv ({len(res_df)} rows) in {time.time()-t0:.1f}s")
    s1 = res_df[(res_df["slots"] == 1) & (res_df["dedup_mode"] == "EX_ACTIVE")]
    cols = ["strategy_id", "family", "exit_mode", "ALL_5Y_exec_n", "ALL_5Y_nav120", "P1a_Pre924_nav120", "P1b_924_nav120", "P2_2025_nav120", "P3_2026_nav120", "P4_26H2_nav120", "E25_26_exec_n", "E25_26_wr%", "E25_26_nav120", "E25_26_exTop3", "E25_26_exTopStk"]
    print("\n=== Top 15 EX_ACTIVE by ALL_5Y_nav120 (1-slot) ===")
    print(s1.sort_values("ALL_5Y_nav120", ascending=False).head(15)[cols].to_string(index=False))
    print("\n=== Top 15 EX_ACTIVE by E25_26_nav120 (1-slot) ===")
    print(s1.sort_values("E25_26_nav120", ascending=False).head(15)[cols].to_string(index=False))
    s2 = res_df[(res_df["slots"] == 2) & (res_df["dedup_mode"] == "EX_ACTIVE")]
    print("\n=== Top 12 EX_ACTIVE by ALL_5Y_nav120 (2-slot) ===")
    print(s2.sort_values("ALL_5Y_nav120", ascending=False).head(12)[cols].to_string(index=False))


if __name__ == "__main__":
    main()

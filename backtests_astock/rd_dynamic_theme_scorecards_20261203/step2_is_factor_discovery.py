#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_is_factor_discovery.py
Strictly IN-SAMPLE (<= 2024-12-31) exploration of all 4 Dynamic Money-First Theme Mechanisms:
  - Reads ONLY `pit_enriched_trunc2024.pkl` (physical impossibility of peeking at 2025-2026!).
  - Tests BOTH Positive and Contrarian directions, monotonic buckets, within-wave alpha,
    cross-strategy mutual reinforcement, and +/-20%..30% threshold perturbations.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
REP_DIR = OUT_DIR / "reports"
REP_DIR.mkdir(parents=True, exist_ok=True)


def stat_vec(rets: np.ndarray) -> dict[str, Any]:
    rets = rets[np.isfinite(rets)]
    n = len(rets)
    if n == 0:
        return {"n": 0, "wr": np.nan, "mean": np.nan, "med": np.nan, "plr": np.nan}
    wr = float((rets > 0).mean() * 100.0)
    mean = float(rets.mean() * 100.0)
    med = float(np.median(rets) * 100.0)
    w, l = rets[rets > 0], rets[rets <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
    return {"n": int(n), "wr": round(wr, 1), "mean": round(mean, 2), "med": round(med, 2), "plr": round(plr, 2)}


def eval_split(df: pd.DataFrame, ret_col: str, mask: pd.Series, name: str) -> dict[str, Any]:
    m = mask.fillna(False).to_numpy(bool)
    r_all = df[ret_col].to_numpy(float)
    r_hit = r_all[m]
    r_not = r_all[~m]
    s_all = stat_vec(r_all)
    s_hit = stat_vec(r_hit)
    s_not = stat_vec(r_not)
    delta = round(s_hit["mean"] - s_not["mean"], 2) if (s_hit["n"] > 0 and s_not["n"] > 0) else np.nan
    delta_vs_all = round(s_hit["mean"] - s_all["mean"], 2) if s_hit["n"] > 0 else np.nan
    wr_diff = round(s_hit["wr"] - s_not["wr"], 1) if (s_hit["n"] > 0 and s_not["n"] > 0) else np.nan
    # T-stat on hit vs non-hit
    t_stat = np.nan
    if len(r_hit) >= 5 and len(r_not) >= 5:
        s1, s0 = np.std(r_hit, ddof=1), np.std(r_not, ddof=1)
        se = np.sqrt(s1 * s1 / len(r_hit) + s0 * s0 / len(r_not))
        if se > 1e-12:
            t_stat = round(float((np.mean(r_hit) - np.mean(r_not)) / se), 2)
    return {
        "rule": name,
        "n_hit": s_hit["n"], "cov_pct": round(s_hit["n"] / max(1, len(df)) * 100.0, 1),
        "hit_wr": s_hit["wr"], "hit_mean": s_hit["mean"], "hit_med": s_hit["med"], "hit_plr": s_hit["plr"],
        "not_wr": s_not["wr"], "not_mean": s_not["mean"],
        "spread_mean": delta, "delta_vs_all": delta_vs_all, "wr_diff": wr_diff, "t_stat": t_stat,
    }


def build_candidate_rules(d: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    """Return list of (mech, rule_name, bool_mask) covering BOTH positive & contrarian + perturbations."""
    rules: list[tuple[str, str, pd.Series]] = []
    add = lambda m, nm, cond: rules.append((m, nm, cond.fillna(False)))

    # === M1: Money-First Pioneers ===
    for th in (2.0, 3.0, 4.5, 6.0, 9.0):
        add("M1", f"m1_pion_w1d_ge_{th}", d["m1_pion_w_1d"] >= th)
    add("M1", "m1_pion_w1d_eq_0", d["m1_pion_w_1d"] == 0)
    for sh in (0.08, 0.12, 0.18, 0.25):
        add("M1", f"m1_pion_sh1d_ge_{sh}", d["m1_pion_sh_1d"] >= sh)
    for th3 in (4.0, 6.0, 10.0, 15.0):
        add("M1", f"m1_pion_w3d_ge_{th3}", d["m1_pion_w_3d"] >= th3)
    for sh3 in (0.08, 0.15, 0.22):
        add("M1", f"m1_pion_sh3d_ge_{sh3}", d["m1_pion_sh_3d"] >= sh3)
    for et in (1, 2, 3):
        add("M1", f"m1_early_turn1d_ge_{et}", d["m1_early_turn_1d"] >= et)
    add("M1", "m1_early_turn1d_eq_0", d["m1_early_turn_1d"] == 0)
    for et3 in (2, 3, 5):
        add("M1", f"m1_early_turn3d_ge_{et3}", d["m1_early_turn_3d"] >= et3)
    add("M1", "m1_early35_1d_ge_1", d["m1_early35_1d"] >= 1)
    add("M1", "m1_big_yizi_1d_ge_1", d["m1_big_yizi_1d"] >= 1)
    add("M1", "m1_big_yizi_1d_ge_2", d["m1_big_yizi_1d"] >= 2)
    add("M1", "m1_hi_board_1d_ge_1", d["m1_hi_board_1d"] >= 1)
    add("M1", "m1_hi_board_1d_ge_2", d["m1_hi_board_1d"] >= 2)
    add("M1", "m1_max_board1d_eq_1", d["m1_max_board_1d"] == 1)
    add("M1", "m1_max_board1d_ge_3", d["m1_max_board_1d"] >= 3)
    add("M1", "m1_max_board1d_ge_4", d["m1_max_board_1d"] >= 4)
    for zt1 in (2, 3, 5, 8):
        add("M1", f"m1_zt_1d_ge_{zt1}", d["m1_zt_1d"] >= zt1)
    add("M1", "m1_zt_1d_le_1", d["m1_zt_1d"] <= 1)
    # Cross-strategy mutual reinforcement
    add("M1_X", "m1_x_20cm_1d_ge_1", d["m1_x_20cm_1d"] >= 1)
    add("M1_X", "m1_x_20cm_3d_ge_2", d["m1_x_20cm_3d"] >= 2)
    add("M1_X", "m1_x_lb3_1d_ge_1", d["m1_x_lb3_1d"] >= 1)
    add("M1_X", "m1_x_lb3_3d_ge_2", d["m1_x_lb3_3d"] >= 2)
    add("M1_X", "m1_x_lb2_1d_ge_1", d["m1_x_lb2_1d"] >= 1)

    # === M2: News-Without-Price Dead Narrative ===
    fa = d["m2_sw2_flash_avail"] == 1
    add("M2", "m2_sw2_flash_rk_ge_0.7", fa & (d["m2_sw2_flash_rk5"] >= 0.70))
    add("M2", "m2_sw2_ret5_le_0", d["m2_sw2_ew_ret5"] <= 0.0)
    add("M2", "m2_sw2_ret5_gt_0.02", d["m2_sw2_ew_ret5"] > 0.02)
    # Dead narrative grids (News high + price stagnant/negative + low ZT)
    for rk_cut in (0.65, 0.70, 0.75):
        for px_cut in (0.0, 0.01):
            add("M2", f"m2_dead_rk{rk_cut}_px{px_cut}", fa & (d["m2_sw2_flash_rk5"] >= rk_cut) & (d["m2_sw2_ew_ret5"] <= px_cut))
    for rk_cut in (0.65, 0.70):
        add("M2", f"m2_dead_rk{rk_cut}_px0_zt2", fa & (d["m2_sw2_flash_rk5"] >= rk_cut) & (d["m2_sw2_ew_ret5"] <= 0.005) & (d["m2_sw2_zt5"] <= 2))
    add("M2", "m2_dead_hz1_px0", fa & (d["m2_sw2_heat_z60"] >= 1.0) & (d["m2_sw2_ew_ret5"] <= 0.0))
    add("M2", "m2_dead_hz0.8_px01", fa & (d["m2_sw2_heat_z60"] >= 0.8) & (d["m2_sw2_ew_ret5"] <= 0.01))
    add("M2", "m2_news_minus_px_ge_0.30", fa & (d["m2_sw2_news_minus_px"] >= 0.30))
    add("M2", "m2_news_minus_px_ge_0.40", fa & (d["m2_sw2_news_minus_px"] >= 0.40))
    add("M2", "m2_news_minus_px_le_-0.30", fa & (d["m2_sw2_news_minus_px"] <= -0.30))
    add("M2", "m2_ir_dead_z1_px0", (d["m2_sw2_ir_z60"] >= 1.0) & (d["m2_sw2_ew_ret5"] <= 0.0))
    add("M2", "m2_retail_dead_rk0.7_px0", (d["m2_sw2_retail_rk"] >= 0.70) & (d["m2_sw2_ew_ret5"] <= 0.0))
    add("M2", "m2_sub_dead_rk0.7_px01", fa & (d["m2_sub_flash_rk5"] >= 0.70) & (d["m2_sub_ew_ret5"] <= 0.01))
    add("M2", "m2_sub_dead_rk0.65_px0", fa & (d["m2_sub_flash_rk5"] >= 0.65) & (d["m2_sub_ew_ret5"] <= 0.0))
    add("M2", "m2_stk_ret5_le_0", d["m2_stk_ret5"] <= 0.0)
    add("M2", "m2_stk_ret10_le_0", d["m2_stk_ret10"] <= 0.0)

    # === M3: Recent-Memory Mainline Awakening ===
    add("M3", "m3_awake_strict", d["m3_awake_strict"] == 1)
    add("M3", "m3_awake_loose", d["m3_awake_loose"] == 1)
    add("M3", "m3_climax_cont", d["m3_climax_cont"] == 1)
    add("M3", "m3_old_cold_gap_gt90", d["m3_best_ml_gap"] > 90)
    add("M3", "m3_gap_8_35_quiet_ge5", (d["m3_best_ml_gap"].between(8, 35)) & (d["m3_best_quiet_streak"] >= 5) & (d["m3_climax_cont"] == 0))
    add("M3", "m3_gap_8_60_quiet_ge6", (d["m3_best_ml_gap"].between(8, 60)) & (d["m3_best_quiet_streak"] >= 6) & (d["m3_climax_cont"] == 0))
    add("M3", "m3_gap_15_90_quiet_ge8", (d["m3_best_ml_gap"].between(15, 90)) & (d["m3_best_quiet_streak"] >= 8) & (d["m3_climax_cont"] == 0))
    add("M3", "m3_gap_1_7_hot", d["m3_best_ml_gap"].between(1, 7))
    add("M3", "m3_mem_20_90_zt8", d["m3_max_zt_20_90"] >= 8)

    # === M4: Auction Overheat & Yizi Exhaustion (T+1 09:25) ===
    add("M4", "m4_t0_yizi_ge_1", d["m4_t0_yizi_cnt"] >= 1)
    add("M4", "m4_t0_yizi_ge_2", d["m4_t0_yizi_cnt"] >= 2)
    add("M4", "m4_t0_yizi_eq_0", d["m4_t0_yizi_cnt"] == 0)
    add("M4", "m4_t1_peer_yizi_ge_1", d["m4_t1_peer_yizi_cnt"] >= 1)
    add("M4", "m4_t1_peer_yizi_ge_2", d["m4_t1_peer_yizi_cnt"] >= 2)
    add("M4", "m4_t1_all_yizi_ge_2", d["m4_all_peer_yizi_cnt"] >= 2)
    for op_cut in (0.03, 0.04, 0.05):
        add("M4", f"m4_t1_peer_open_gt_{op_cut}", d["m4_t1_peer_open_avg"] > op_cut)
        add("M4", f"m4_all_peer_open_gt_{op_cut}", d["m4_all_peer_open_avg"] > op_cut)
    add("M4", "m4_t1_peer_open_lt_-0.02", d["m4_t1_peer_open_avg"] < -0.02)
    add("M4", "m4_t1_peer_open_sweet_0_03", d["m4_t1_peer_open_avg"].between(0.0, 0.035))
    add("M4", "m4_t1_gt5_cnt_ge_2", d["m4_t1_peer_gt5_cnt"] >= 2)
    add("M4", "m4_t1_gt5_ratio_ge_0.5", d["m4_t1_peer_gt5_ratio"] >= 0.50)
    add("M4", "m4_t1_gt5_ratio_ge_0.33", d["m4_t1_peer_gt5_ratio"] >= 0.33)
    add("M4", "m4_t1_neg2_ratio_ge_0.5", d["m4_t1_peer_neg2_ratio"] >= 0.50)
    add("M4", "m4_overheat_combo", (d["m4_t0_yizi_cnt"] >= 2) | (d["m4_t1_peer_yizi_cnt"] >= 2) | (d["m4_t1_peer_open_avg"] > 0.045))
    add("M4", "m4_overheat_combo_loose", (d["m4_t0_yizi_cnt"] >= 1) | (d["m4_t1_peer_yizi_cnt"] >= 1) | (d["m4_t1_peer_open_avg"] > 0.035))
    return rules


def analyze_pool(name: str, df: pd.DataFrame, ret_col: str) -> pd.DataFrame:
    rules = build_candidate_rules(df)
    rows = []
    for mech, rname, cond in rules:
        res = eval_split(df, ret_col, cond, rname)
        res["pool"] = name
        res["mech"] = mech
        rows.append(res)
    return pd.DataFrame(rows)


def main() -> None:
    tr = pickle.load(open(CACHE_DIR / "pit_enriched_trunc2024.pkl", "rb"))
    pools = tr["pools"]

    all_tables = []

    # 1. 20cm (ALL n=569, S80 n=236, A76 n=345)
    d20 = pools["20cm"].copy()
    all_tables.append(analyze_pool("20cm_ALL", d20, "net_ret"))
    all_tables.append(analyze_pool("20cm_A76", d20[d20["score"] >= 76.0].reset_index(drop=True), "net_ret"))
    all_tables.append(analyze_pool("20cm_S80", d20[d20["score"] >= 80.0].reset_index(drop=True), "net_ret"))

    # 2. Fangong: tape17 (within-wave excess alpha AND raw ret_h5!)
    dfg = pools["fangong"].copy()
    fg17 = dfg[dfg["in_tape17"]].copy().reset_index(drop=True)
    fg17["ret_h5_exwave"] = fg17["ret_h5"] - fg17.groupby("t0_date")["ret_h5"].transform("mean")
    fg17["ret_h5_exm4top"] = fg17["ret_h5"] - fg17[fg17["M4_PureTape_Integer"] >= fg17.groupby("t0_date")["M4_PureTape_Integer"].transform(lambda s: s.nlargest(min(10, len(s))).min())].groupby("t0_date")["ret_h5"].transform("mean")
    all_tables.append(analyze_pool("fangong_tape17_raw", fg17, "ret_h5"))
    all_tables.append(analyze_pool("fangong_tape17_exwave", fg17, "ret_h5_exwave"))

    # Also M4 top-10 candidate pool within each wave (the actual decision boundary for Top 3!)
    fg17_top12 = fg17.sort_values(["t0_date", "M4_PureTape_Integer"], ascending=[True, False]).groupby("t0_date").head(12).reset_index(drop=True)
    fg17_top12["ret_h5_exwave"] = fg17_top12["ret_h5"] - fg17_top12.groupby("t0_date")["ret_h5"].transform("mean")
    all_tables.append(analyze_pool("fangong_top12_exwave", fg17_top12, "ret_h5_exwave"))

    # Union22 (n=1364 in trunc2024? Check exact count)
    fg22 = dfg[dfg["in_union22"]].copy().reset_index(drop=True)
    fg22["ret_h5_exwave"] = fg22["ret_h5"] - fg22.groupby("t0_date")["ret_h5"].transform("mean")
    all_tables.append(analyze_pool("fangong_union22_exwave", fg22, "ret_h5_exwave"))

    # 3. High (official high n=24 + high_sy_wide n=256 + prev>=4 subset)
    dh = pools["high"].copy()
    all_tables.append(analyze_pool("high_off_all", dh, "net_ret_030"))
    dhw = pools["high_sy_wide"].copy()
    all_tables.append(analyze_pool("high_sy_wide3", dhw, "net_ret"))
    all_tables.append(analyze_pool("high_sy_wide4", dhw[dhw["prev_streak"] >= 4].reset_index(drop=True), "net_ret"))
    all_tables.append(analyze_pool("high_sy_d2", dhw, "net_ret_d2"))

    # 4. Controls: 1to2, 2to3, 3to4, 4to5
    for sk in ("1to2", "2to3", "3to4", "4to5"):
        dk = pools[sk].copy()
        all_tables.append(analyze_pool(f"ctrl_{sk}_all", dk, "net_ret_030"))
        if "is_pass_official" in dk.columns:
            dk_p = dk[dk["is_pass_official"] == 1].reset_index(drop=True)
            all_tables.append(analyze_pool(f"ctrl_{sk}_pass", dk_p, "net_ret_030"))

    res_df = pd.concat(all_tables, ignore_index=True)
    res_df.to_csv(REP_DIR / "step2_is_factor_scan.csv", index=False)

    # Print crisp top findings per target pool (filtered for meaningful coverage >= 5% & <= 95% and n_hit >= 5)
    print("=== IN-SAMPLE (<=2024-12-31) TOP SIGNALS BY POOL (POSITIVE & CONTRARIAN) ===")
    for pname in ["20cm_ALL", "20cm_S80", "fangong_tape17_exwave", "fangong_top12_exwave", "high_sy_wide3", "high_off_all", "ctrl_1to2_all", "ctrl_2to3_all", "ctrl_3to4_all", "ctrl_4to5_all"]:
        sub = res_df[(res_df["pool"] == pname) & (res_df["n_hit"] >= 5) & (res_df["cov_pct"].between(5.0, 92.0))].copy()
        if sub.empty:
            continue
        sub["abs_t"] = sub["t_stat"].abs().fillna(0.0)
        # Best per mechanism (M1, M1_X, M2, M3, M4)
        print(f"\n--- {pname} (base n={len(sub.iloc[0:1])}) ---")
        for mc in ["M1", "M1_X", "M2", "M3", "M4"]:
            sm = sub[sub["mech"] == mc].sort_values("abs_t", ascending=False).head(3)
            for r in sm.itertuples(index=False):
                print(f"  [{mc:4s}] {r.rule:30s} | n={r.n_hit:3d}({r.cov_pct:4.1f}%) | hit={r.hit_mean:+6.2f}%({r.hit_wr:4.1f}%) vs not={r.not_mean:+6.2f}%({r.not_wr:4.1f}%) | sp={r.spread_mean:+6.2f}% t={r.t_stat}")


if __name__ == "__main__":
    main()

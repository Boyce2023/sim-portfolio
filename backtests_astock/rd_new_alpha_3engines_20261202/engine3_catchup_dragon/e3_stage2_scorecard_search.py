#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3_stage2_scorecard_search.py
Strictly IS-only (2021-2023) deep factor mining, <=6-factor integer scorecard locking,
exit tree comparison, and blind PRE(2018-2020) + OOS_ex924(2024-2026) verification.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_data_loader as dl  # noqa: E402
import e3_eval_lib as el  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def _eval_slice(sub: pd.DataFrame, ret_col: str, ex_col: str, rk_col: str, bps: int = 30, topk: int = 1) -> dict[str, Any]:
    s = sub[np.isfinite(sub[ret_col]) & (sub[ex_col] > sub["t1"])].copy()
    if s.empty:
        return {"n": 0, "ew_days": 0, "s1_n": 0, "wr": 0.0, "plr": 0.0, "mean": 0.0, "ew_mult": 1.0, "s1_mult": 1.0, "s1_ex3": 1.0, "s1_mdd": 0.0}
    cost = bps / 10000.0
    s["net"] = (1.0 + s[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0
    s = s.sort_values(["t1", rk_col], ascending=[True, False]).groupby("t1", sort=True).head(topk)
    ew_n = s.groupby("t1")["net"].mean().to_numpy(float)
    s1_n = []
    free_ti = -1
    for t1_i, grp in s.groupby("t1", sort=True):
        if int(t1_i) >= free_ti:
            r0 = grp.iloc[0]
            s1_n.append(float(r0["net"]))
            free_ti = int(r0[ex_col]) + 1
    s1_a = np.asarray(s1_n, dtype=float)
    s1_ex3 = float(np.prod(1.0 + np.sort(s1_a)[:-3])) if len(s1_a) > 3 else 1.0
    ew_ex3 = float(np.prod(1.0 + np.sort(ew_n)[:-3])) if len(ew_n) > 3 else 1.0
    return {
        "n": int(len(s)),
        "ew_days": int(len(ew_n)),
        "ew_wr": round(float((ew_n > 0).mean() * 100.0), 1),
        "ew_plr": el._plr(ew_n),
        "ew_mean": round(float(ew_n.mean() * 100.0), 2),
        "ew_mult": round(float(np.prod(1.0 + ew_n)), 3),
        "ew_ex3": round(ew_ex3, 3),
        "s1_n": int(len(s1_a)),
        "s1_wr": round(float((s1_a > 0).mean() * 100.0), 1) if len(s1_a) else 0.0,
        "s1_plr": el._plr(s1_a),
        "s1_mean": round(float(s1_a.mean() * 100.0), 2) if len(s1_a) else 0.0,
        "s1_mult": round(float(np.prod(1.0 + s1_a)), 3) if len(s1_a) else 1.0,
        "s1_ex3": round(s1_ex3, 3),
        "s1_mdd": round(el._calc_mdd(s1_a), 2),
    }


def deep_is_factor_screen(df: pd.DataFrame, pool: str, win_col: str | None, gap_lo: float, gap_hi: float, ret_col: str, ex_col: str) -> pd.DataFrame:
    """Screen 35+ strictly causal factors inside IS(2021-2023) ONLY for a target pool/window."""
    m = (df["pool"] == pool) & (df["veto_t1"] == 0) & (df["buyable_open_t1"] == 1) & (df["gap_t1_pct"].between(gap_lo, gap_hi))
    if win_col:
        m = m & (df[win_col] == 1)
    sub = df[m & np.isfinite(df[ret_col]) & (df[ex_col] > df["t1"])].copy()
    sub["net30"] = (1.0 + sub[ret_col]) * 0.997 - 1.0
    is_df = sub[(sub["buy_date"] >= "2021-01-01") & (sub["buy_date"] <= "2023-12-31")].copy()
    if len(is_df) < 30:
        return pd.DataFrame()

    specs = [
        ("ldr_streak_eq4", lambda x: x["ldr_streak"] == 4),
        ("ldr_streak_ge5", lambda x: x["ldr_streak"] >= 5),
        ("ldr_streak_ge6", lambda x: x["ldr_streak"] >= 6),
        ("W1_T_yizi", lambda x: x["W1_T_yizi"] == 1),
        ("W1_T1_yizi", lambda x: x["W1_T1_yizi"] == 1),
        ("W2_hr10_lt15", lambda x: x["ldr_hr10_pit"] < 15.0),
        ("W2_hr10_lt30", lambda x: x["ldr_hr10_pit"] < 30.0),
        ("W3_break", lambda x: x["W3_break"] == 1),
        ("W3_strict", lambda x: x["W3_strict"] == 1),
        ("W3_ldr_green", lambda x: (x["W3_break"] == 1) & (x["ldr_break_ret1"] >= 0.0)),
        ("W3_ldr_dt", lambda x: (x["W3_break"] == 1) & (x["ldr_break_is_dt"] == 1)),
        ("plate_zt_3_4", lambda x: x["plate_zt_cnt"].between(3, 4)),
        ("plate_zt_ge5", lambda x: x["plate_zt_cnt"] >= 5),
        ("plate_zt_ge8", lambda x: x["plate_zt_cnt"] >= 8),
        ("plate_rk1_eq1", lambda x: x["plate_rk1"] == 1),
        ("plate_tier_comp_ge3", lambda x: x["plate_tier_comp"] >= 3),
        ("plate_days5_ge3", lambda x: x["plate_days5"] >= 3),
        ("cand_not_ow_t", lambda x: x["cand_is_ow_t"] == 0),
        ("cand_rel_fmv_le05", lambda x: x["cand_rel_fmv_ldr"] <= 0.50),
        ("cand_rel_fmv_gt10", lambda x: x["cand_rel_fmv_ldr"] > 1.0),
        ("cand_fmv_le25", lambda x: x["cand_fmv_yi"] <= 25.0),
        ("cand_fmv_le40", lambda x: x["cand_fmv_yi"] <= 40.0),
        ("cand_pos60_le050", lambda x: x["cand_pos60"] <= 0.50),
        ("cand_pos60_le070", lambda x: x["cand_pos60"] <= 0.70),
        ("cand_pos60_gt085", lambda x: x["cand_pos60"] > 0.85),
        ("cand_pos20_le075", lambda x: x["cand_pos20"] <= 0.75),
        ("cand_r20_le20", lambda x: x["cand_r20_pct"] <= 20.0),
        ("cand_zt60d_ge2", lambda x: x["cand_zt60d"] >= 2),
        ("cand_zt20d_eq1", lambda x: x["cand_zt20d"] == 1),
        ("cand_early_1000", lambda x: (x["has_tape"] == 1) & (x["fst_sec"] <= 1800)),
        ("cand_early_1030", lambda x: (x["has_tape"] == 1) & (x["fst_sec"] <= 3600)),
        ("cand_pm_seal", lambda x: (x["has_tape"] == 1) & (x["fst_sec"] >= 12600)),
        ("cand_obc_eq0", lambda x: (x["has_tape"] == 1) & (x["open_board_cnt"] == 0)),
        ("cand_seal_lt005", lambda x: (x["has_tape"] == 1) & (x["seal_amt_ratio"] < 0.05)),
        ("single_kpl_pure", lambda x: (x["n_kpl_plates"] == 1) & (x["has_kpl_plus_tag"] == 0)),
        ("dual_concept_plus", lambda x: (x["n_kpl_plates"] >= 2) | (x["has_kpl_plus_tag"] == 1)),
        ("biz_rev_ge20", lambda x: x["biz_max_rev_pct"] >= 20.0),
        ("double_hot_trap", lambda x: x["double_hot_trap"] == 1),
        ("lhb_lhasa_ge2", lambda x: (x["has_lhb"] == 1) & (x["lhb_lhasa_cnt"] >= 2)),
        ("lhb_inst_pos", lambda x: (x["has_lhb"] == 1) & (x["lhb_inst_net_wan"] > 0.0)),
        ("gap_neg_5_0", lambda x: x["gap_t1_pct"].between(-5.0, 0.0)),
        ("gap_0_3", lambda x: x["gap_t1_pct"].between(0.0, 3.0)),
        ("gap_3_8", lambda x: x["gap_t1_pct"].between(3.0, 8.0)),
        ("vol_m20_15_40", lambda x: x["cand_vol_ma20_r"].between(1.5, 4.0)),
        ("turn_ge10", lambda x: x["cand_turn_pct"] >= 10.0),
        ("not_monday", lambda x: x["weekday_t1"] != 0),
        ("mkt_zt10_ge45", lambda x: x["mkt_zt10"] >= 45),
        ("mkt_zt10_lt45", lambda x: x["mkt_zt10"] < 45),
        ("csi300_r5_pos", lambda x: x["csi300_r5_pct"] >= 0.0),
    ]

    rows = []
    for fname, fn in specs:
        mask = fn(is_df).to_numpy(bool)
        n1, n0 = int(mask.sum()), int((~mask).sum())
        if n1 < 8 or n0 < 8:
            continue
        a1 = is_df.loc[mask, "net30"].to_numpy(float)
        a0 = is_df.loc[~mask, "net30"].to_numpy(float)
        m1, m0 = float(a1.mean() * 100.0), float(a0.mean() * 100.0)
        diff = m1 - m0
        se = math.sqrt(np.var(a1, ddof=1) / n1 + np.var(a0, ddof=1) / n0)
        t_val = diff / (se * 100.0) if se > 1e-9 else 0.0
        rows.append({
            "factor": fname, "n1": n1, "n0": n0,
            "m1_pct": round(m1, 2), "m0_pct": round(m0, 2),
            "diff_pp": round(diff, 2), "wr1_pct": round(float((a1 > 0).mean() * 100.0), 1),
            "is_t": round(t_val, 2),
        })
    return pd.DataFrame(rows).sort_values("is_t", key=lambda s: s.abs(), ascending=False)


def build_is_scorecards_and_test(df: pd.DataFrame) -> dict[str, Any]:
    """
    Construct <= 6-factor integer scorecards strictly from IS(2021-2023) findings,
    then evaluate across PRE / IS / OOS_ALL / OOS_ex924 / Y25_26 at 30 & 100 & 120 bps!
    """
    clean = df[df["veto_t1"] == 0].copy()

    # Define candidate strategy families (each <= 6 integer factors, strictly IS-motivated)
    configs = []

    # Family A: 20cm_1B W3_strict / W3_break (Total Dragon First Break -> Same-Mainline 20cm 1B Catch-Up)
    # IS findings on 20cm_1B: W3_break (+2.63pp), not_monday (+3.51pp), single_kpl_pure (+2.22pp),
    # cand_zt60d_ge2 (+1.64pp), gap_low / gap_mild vs high
    m_20_w3 = (clean["pool"] == "20cm_1B") & (clean["W3_strict"] == 1) & (clean["buyable_open_t1"] == 1) & (clean["gap_t1_pct"].between(-5.0, 8.0))
    d_a = clean[m_20_w3].copy()
    d_a["sc_A1"] = (
        np.where(d_a["weekday_t1"] != 0, 2, -2)
        + np.where((d_a["n_kpl_plates"] == 1) & (d_a["has_kpl_plus_tag"] == 0), 2, 0)
        + np.where(d_a["cand_zt60d"] >= 2, 1, 0)
        + np.where(d_a["cand_pos60"] <= 0.75, 1, 0)
        + np.where(d_a["gap_t1_pct"].between(-2.0, 6.0), 1, 0)
    )
    d_a["rk_A1"] = d_a["sc_A1"] - 0.001 * d_a["cand_amt_yi"].clip(0, 50)
    configs.append(("A1_20cm_W3Strict_Open[-5,+8]_sc>=3_20cmTree", d_a[d_a["sc_A1"] >= 3], "g_20cm", "ex_20cm", "rk_A1"))
    configs.append(("A2_20cm_W3Strict_Open[-5,+8]_sc>=3_T2C", d_a[d_a["sc_A1"] >= 3], "g_t2c", "ex_t2c", "rk_A1"))
    configs.append(("A3_20cm_W3Strict_Open[-5,+8]_raw_20cmTree", d_a, "g_20cm", "ex_20cm", "rk_A1"))
    configs.append(("A4_20cm_W3Strict_Open[0,+5]_raw_20cmTree", d_a[d_a["gap_t1_pct"].between(0.0, 5.0)], "g_20cm", "ex_20cm", "rk_A1"))

    # Family B: 20cm_1B W_ALL_HILO (Any W1/W2/W3) with IS-derived <=6-factor Scorecard
    m_20_all = (clean["pool"] == "20cm_1B") & ((clean["W1_any_yizi"] == 1) | (clean["W2_any"] == 1) | (clean["W3_break"] == 1)) & (clean["buyable_open_t1"] == 1) & (clean["gap_t1_pct"].between(-5.0, 8.0))
    d_b = clean[m_20_all].copy()
    d_b["sc_B1"] = (
        np.where(d_b["W3_break"] == 1, 2, 0)
        + np.where(d_b["weekday_t1"] != 0, 2, -2)
        + np.where((d_b["n_kpl_plates"] == 1) & (d_b["has_kpl_plus_tag"] == 0), 2, 0)
        + np.where(d_b["cand_zt60d"] >= 2, 1, 0)
        + np.where(d_b["cand_pos60"] <= 0.70, 1, 0)
        + np.where(d_b["plate_zt_cnt"] <= 6, 1, 0)
    )
    d_b["rk_B1"] = d_b["sc_B1"] - 0.001 * d_b["cand_amt_yi"].clip(0, 50)
    configs.append(("B1_20cm_AllWin_sc>=4_20cmTree", d_b[d_b["sc_B1"] >= 4], "g_20cm", "ex_20cm", "rk_B1"))
    configs.append(("B2_20cm_AllWin_sc>=5_20cmTree", d_b[d_b["sc_B1"] >= 5], "g_20cm", "ex_20cm", "rk_B1"))
    configs.append(("B3_20cm_AllWin_sc>=5_T2C", d_b[d_b["sc_B1"] >= 5], "g_t2c", "ex_t2c", "rk_B1"))

    # Family C: 10cm_1B IS-derived <=6-factor Scorecard
    # IS findings on 10cm_1B: gap_low [-5,0] (+0.70pp) / mild [0,+4] vs high [+4,+8] (-1.54pp),
    # pos60 <= 0.45 (+0.77pp) & pos60 <= 0.85 (+0.77pp), not W1_T1_yizi (+0.88pp),
    # not early_seal_1000 (+0.85pp), plate_days5 < 3 (+1.12pp), plate_tier_comp < 3 (+1.09pp)
    m_10_1b = (clean["pool"] == "10cm_1B") & ((clean["W1_any_yizi"] == 1) | (clean["W2_any"] == 1) | (clean["W3_break"] == 1)) & (clean["buyable_open_t1"] == 1) & (clean["gap_t1_pct"].between(-5.0, 4.0))
    d_c = clean[m_10_1b].copy()
    d_c["sc_C1"] = (
        np.where(d_c["gap_t1_pct"].between(-5.0, 0.0), 2, 1)
        + np.where(d_c["cand_pos60"] <= 0.45, 2, np.where(d_c["cand_pos60"] <= 0.85, 1, -1))
        + np.where(d_c["plate_tier_comp"] < 3, 2, 0)
        + np.where(d_c["ldr_streak"] == 4, 1, 0)
        + np.where(d_c["cand_is_ow_t"] == 0, 1, -2)
        + np.where(d_c["W1_T1_yizi"] == 0, 1, 0)
    )
    d_c["rk_C1"] = d_c["sc_C1"] - 0.001 * d_c["cand_amt_yi"].clip(0, 50)
    configs.append(("C1_10cm1B_sc>=6_ZTRide", d_c[d_c["sc_C1"] >= 6], "g_ztr", "ex_ztr", "rk_C1"))
    configs.append(("C2_10cm1B_sc>=7_ZTRide", d_c[d_c["sc_C1"] >= 7], "g_ztr", "ex_ztr", "rk_C1"))
    configs.append(("C3_10cm1B_sc>=7_LdrLink", d_c[d_c["sc_C1"] >= 7], "g_ll", "ex_ll", "rk_C1"))
    configs.append(("C4_10cm1B_W3_LowOpen[-5,0]_pos<=0.70_ZTRide", d_c[(d_c["W3_break"] == 1) & (d_c["gap_t1_pct"].between(-5.0, 0.0)) & (d_c["cand_pos60"] <= 0.70)], "g_ztr", "ex_ztr", "rk_C1"))

    # Family D: 10cm_2B IS-derived <=6-factor Scorecard
    # IS findings on 10cm_2B: gap [-5,+4] vs [+4,+8] (-3.47pp), plate_zt < 5 (+4.05pp),
    # lhb_lhasa < 2 (+2.36pp), seal_ratio < 0.10 (+2.84pp), plate_days5 >= 3 (+1.64pp), W3_ldr_green (+1.08pp)
    m_10_2b = (clean["pool"] == "10cm_2B") & ((clean["W1_any_yizi"] == 1) | (clean["W2_any"] == 1) | (clean["W3_break"] == 1)) & (clean["buyable_open_t1"] == 1) & (clean["gap_t1_pct"].between(-5.0, 4.0))
    d_d = clean[m_10_2b].copy()
    d_d["sc_D1"] = (
        np.where(d_d["gap_t1_pct"].between(-5.0, 0.0), 2, 1)
        + np.where(d_d["plate_zt_cnt"] <= 4, 2, 0)
        + np.where(d_d["cand_pos60"] <= 0.60, 2, 0)
        + np.where(d_d["cand_is_ow_t"] == 0, 1, -2)
        + np.where(d_d["plate_days5"] >= 3, 1, 0)
        + np.where((d_d["has_lhb"] == 1) & (d_d["lhb_lhasa_cnt"] >= 2), -2, 0)
    )
    d_d["rk_D1"] = d_d["sc_D1"] - 0.001 * d_d["cand_amt_yi"].clip(0, 50)
    configs.append(("D1_10cm2B_sc>=5_ZTRide", d_d[d_d["sc_D1"] >= 5], "g_ztr", "ex_ztr", "rk_D1"))
    configs.append(("D2_10cm2B_sc>=6_ZTRide", d_d[d_d["sc_D1"] >= 6], "g_ztr", "ex_ztr", "rk_D1"))
    configs.append(("D3_10cm2B_sc>=5_20cmTree", d_d[d_d["sc_D1"] >= 5], "g_20cm", "ex_20cm", "rk_D1"))

    results = []
    for cname, sub_df, rcol, ecol, rkcol in configs:
        row_out = {"config": cname, "raw_8y_n": int(len(sub_df))}
        for pn, lo, hi, ex9 in [
            ("PRE", "2018-04-03", "2020-12-31", False),
            ("IS", "2021-01-01", "2023-12-31", False),
            ("OOS_ALL", "2024-01-01", "2026-12-01", False),
            ("OOS_ex924", "2024-01-01", "2026-12-01", True),
            ("Y25_26", "2025-01-01", "2026-12-01", False),
        ]:
            w = sub_df[(sub_df["buy_date"] >= lo) & (sub_df["buy_date"] <= hi)]
            if ex9:
                w = w[~((w["buy_date"] >= "2024-09-24") & (w["buy_date"] <= "2024-11-15"))]
            st30 = _eval_slice(w, rcol, ecol, rkcol, bps=30, topk=1)
            st100 = _eval_slice(w, rcol, ecol, rkcol, bps=100, topk=1)
            st120 = _eval_slice(w, rcol, ecol, rkcol, bps=120, topk=1)
            row_out[f"{pn}_s1_n"] = st30["s1_n"]
            row_out[f"{pn}_wr30"] = st30["s1_wr"]
            row_out[f"{pn}_s1_m30"] = st30["s1_mean"]
            row_out[f"{pn}_s1_mult30"] = st30["s1_mult"]
            row_out[f"{pn}_s1_mult100"] = st100["s1_mult"]
            row_out[f"{pn}_s1_mult120"] = st120["s1_mult"]
            row_out[f"{pn}_s1_ex3_100"] = st100["s1_ex3"]
            row_out[f"{pn}_ew_mult100"] = st100["ew_mult"]
        results.append(row_out)

    return {"summary_df": pd.DataFrame(results), "frames": {c[0]: (c[1], c[2], c[3], c[4]) for c in configs}}


if __name__ == "__main__":
    d = dl.load_8y_pit_data(use_cache=True)
    df = pd.read_parquet(dl.CACHE_DIR / "e3_candidates_8y.parquet")

    for pool, win, rc, ec in [
        ("10cm_1B", None, "g_ztr", "ex_ztr"),
        ("10cm_2B", None, "g_ztr", "ex_ztr"),
        ("20cm_1B", None, "g_20cm", "ex_20cm"),
        ("20cm_1B", "W3_strict", "g_20cm", "ex_20cm"),
    ]:
        fs = deep_is_factor_screen(df, pool, win, -5.0, 8.0, rc, ec)
        print(f"\n=== IS-ONLY FACTOR SCREEN: {pool} (win={win or 'ALL'}) ===")
        print(fs.head(15).to_string(index=False))

    out = build_is_scorecards_and_test(df)
    sdf = out["summary_df"]
    sdf.to_csv(dl.CACHE_DIR / "stage2_scorecard_pk.csv", index=False)
    print("\n=== STAGE 2 SCORECARD PK (1-SLOT TOP1, 30 / 100 / 120 bps) ===")
    cols = [
        "config", "raw_8y_n",
        "PRE_s1_n", "PRE_s1_mult100",
        "IS_s1_n", "IS_wr30", "IS_s1_mult30", "IS_s1_mult100",
        "OOS_ALL_s1_mult100",
        "OOS_ex924_s1_n", "OOS_ex924_wr30", "OOS_ex924_s1_mult30", "OOS_ex924_s1_mult100", "OOS_ex924_s1_mult120", "OOS_ex924_s1_ex3_100",
        "Y25_26_s1_mult100",
    ]
    print(sdf[cols].to_string(index=False))

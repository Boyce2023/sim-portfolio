#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_whitelist_and_verify.py: Merge Wave 2B scoreboard, apply audit gate, select |corr|<0.50 multi-family whitelists, Q8 verify."""
from __future__ import annotations
import os, sys, glob, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import OUT_ROOT

def _pick_ortho(df_sorted, fn_to_idx, corr_5y, corr_full, max_k, max_corr=0.50,
                seed_rows=None, ex_idxs=None, cross_corr_limit=None):
    sel, sel_idx = [], []
    exs = list(ex_idxs or [])
    def _try_add(row):
        fn = row["factor"]; idx = fn_to_idx[fn]
        if idx in sel_idx or idx in exs: return False
        if sel_idx:
            c5 = float(np.max(np.abs(corr_5y[idx, sel_idx])))
            cf = float(np.max(np.abs(corr_full[idx, sel_idx])))
            if c5 >= max_corr or cf >= max_corr: return False
        else:
            c5, cf = 0.0, 0.0
        ca5 = float(np.max(np.abs(corr_5y[idx, exs]))) if exs else 0.0
        caf = float(np.max(np.abs(corr_full[idx, exs]))) if exs else 0.0
        if cross_corr_limit is not None and exs and (ca5 >= cross_corr_limit or caf >= cross_corr_limit):
            return False
        d = row.to_dict()
        d["max_corr_within_group_5y"] = round(c5, 4)
        d["max_corr_within_group_full"] = round(cf, 4)
        d["max_corr_to_groupA_5y"] = round(ca5, 4)
        d["max_corr_to_groupA_full"] = round(caf, 4)
        sel.append(d); sel_idx.append(idx)
        return True

    if seed_rows is not None:
        for _, row in seed_rows.iterrows():
            if len(sel) >= max_k: break
            _try_add(row)
    for _, row in df_sorted.iterrows():
        if len(sel) >= max_k: break
        _try_add(row)
    return sel, sel_idx

def main():
    edir = f"{OUT_ROOT}/_mmap/eval_cache"
    d1 = pd.read_csv(f"{OUT_ROOT}/dim1_dim2_noise.csv")
    d3r = pd.read_csv(f"{OUT_ROOT}/dim3_regime_heatmap.csv")
    d3s = pd.read_csv(f"{OUT_ROOT}/dim3_cap_board_slices.csv")
    c16 = pd.read_csv(f"{OUT_ROOT}/classic16_recall.csv")
    rst = pd.read_csv(f"{OUT_ROOT}/restatement_sensitivity.csv")

    r_ex = rst[rst["track"] == "excl_restated"][["factor", "track_H20_IC_5yB", "diff_H20", "track_H40_IC_5yB", "diff_H40"]].rename(
        columns={"track_H20_IC_5yB": "rst_excl_H20_IC_5yB", "diff_H20": "rst_excl_diff_H20", "track_H40_IC_5yB": "rst_excl_H40_IC_5yB", "diff_H40": "rst_excl_diff_H40"})
    r_lg = rst[rst["track"] == "lag5d"][["factor", "track_H20_IC_5yB", "diff_H20", "track_H40_IC_5yB", "diff_H40"]].rename(
        columns={"track_H20_IC_5yB": "lag5d_H20_IC_5yB", "diff_H20": "lag5d_diff_H20", "track_H40_IC_5yB": "lag5d_H40_IC_5yB", "diff_H40": "lag5d_diff_H40"})

    m = (d1.merge(d3r.drop(columns=["family"]), on="factor")
           .merge(d3s.drop(columns=["family"]), on="factor")
           .merge(c16, on="factor")
           .merge(r_ex, on="factor", how="left")
           .merge(r_lg, on="factor", how="left"))

    cz = np.load(f"{edir}/corr_matrices.npz")
    fn_to_idx = {str(fn): i for i, fn in enumerate(cz["fnames"])}
    corr_5y, corr_full = cz["corr_5y"], cz["corr_full"]

    statuses, reasons_all, scores, ng_list = [], [], [], []
    for _, r in m.iterrows():
        ics = [r[f"Main_H{H}_5y_Beta_IC_mean"] for H in (10, 20, 40, 60)]
        t5s = [r[f"Main_H{H}_5y_Beta_Top5ExEW"] for H in (10, 20, 40, 60)]
        best_ic = np.nanmax(ics) if np.any(np.isfinite(ics)) else np.nan
        best_t5 = np.nanmax(t5s) if np.any(np.isfinite(t5s)) else np.nan
        best_H = (10, 20, 40, 60)[int(np.nanargmax(ics))] if np.any(np.isfinite(ics)) else 20

        ic_is = np.nanmax([r[f"Main_H{H}_IS_21_24_Beta_IC_mean"] for H in (20, 40, 60)])
        ic_oos = np.nanmax([r[f"Main_H{H}_OOS_25_26_Beta_IC_mean"] for H in (20, 40, 60)])
        ic_15 = np.nanmax([r[f"Main_H{H}_15_20_Beta_IC_mean"] for H in (20, 40, 60)])
        wyr = np.nanmax([r[f"Main_H{H}_5y_Beta_worst_yr_IC"] for H in (20, 40, 60)])
        pyrs = np.nanmax([r[f"Main_H{H}_5y_Beta_pos_yrs_IC"] for H in (20, 40, 60)])
        yconc = np.nanmin([r[f"Main_H{H}_5y_Beta_yr_conc"] for H in (20, 40, 60)])
        negmo = np.nanmin([r[f"Main_H{H}_5y_Beta_max_consec_neg_mo"] for H in (20, 40, 60)])
        d20, d40 = r["H20_top5_decay_15pct_5y"], r["H40_top5_decay_15pct_5y"]
        ic_d = np.nanmin([r["H20_ic_decay_15pct_5y"], r["H40_ic_decay_15pct_5y"]])
        best_d = np.nanmin([d20, d40]) if np.any(np.isfinite([d20, d40])) else np.nan

        if not np.isfinite(best_d) or not np.isfinite(best_t5) or best_t5 < 0.0005: ng = "NO_CLEAN_TOP5_ALPHA"
        elif best_d < 0.20 and (not np.isfinite(ic_d) or ic_d < 0.25): ng = "STEEL_ROBUST"
        elif best_d <= 0.50: ng = "MODERATE_DECAY"
        else: ng = "FRAGILE_OVERFIT"
        ng_list.append(ng)

        rs = []
        if not np.isfinite(best_ic) or best_ic <= 0.008: rs.append("WEAK_OR_NEG_IC_5Y")
        if not np.isfinite(best_t5) or best_t5 <= 0.0005: rs.append("NO_POS_TOP5_EXCESS_5Y")
        if not np.isfinite(ic_oos) or ic_oos <= 0.002: rs.append("OOS_25_26_DECAY")
        if np.isfinite(ic_is) and np.isfinite(ic_oos) and ic_is > 0.015 and ic_oos < -0.005: rs.append("IS_OOS_SIGN_FLIP")
        if np.isfinite(ic_15) and ic_15 < -0.010: rs.append("GUARDRAIL_2015_2020_FLIP")
        if ng == "FRAGILE_OVERFIT": rs.append("NOISE_15PCT_DECAY_GT_50PCT")
        if np.isfinite(ic_d) and ic_d > 0.35: rs.append("IC_NOISE_DECAY_GT_35PCT")
        if np.isfinite(wyr) and wyr < -0.025: rs.append("WORST_YEAR_COLLAPSE")
        if np.isfinite(pyrs) and pyrs < 4: rs.append("LOW_POS_YEARS_5Y")
        if np.isfinite(yconc) and yconc > 0.70: rs.append("SINGLE_YEAR_CONCENTRATED")
        if np.isfinite(negmo) and negmo >= 10: rs.append("LONG_NEG_MONTH_STREAK")
        if np.isfinite(r["worst_drv_5y_IC"]) and r["worst_drv_5y_IC"] < -0.035 and np.isfinite(r["worst_pace_5y_IC"]) and r["worst_pace_5y_IC"] < -0.045:
            rs.append(f"REGIME_FLIP_{r['worst_drv_5y']}")
        if pd.notna(r.get("rst_excl_H20_IC_5yB")) and r["Main_H20_5y_Beta_IC_mean"] > 0.012 and (r["rst_excl_H20_IC_5yB"] <= 0.0 or (pd.notna(r.get("lag5d_H20_IC_5yB")) and r["lag5d_H20_IC_5yB"] <= 0.0)):
            rs.append("RESTATEMENT_OR_LAG5_DEPENDENT")

        icir_b = r[f"Main_H{best_H}_5y_Beta_ICIR"]
        t5_b = r[f"Main_H{best_H}_5y_Beta_Top5ExEW"]
        t5l_b = r[f"Main_H{best_H}_5y_Beta_Top5ExLargeEW"]
        sc = (0.50 * np.nan_to_num(icir_b, nan=-1.0) + 0.25 * np.nan_to_num(r["Main_H40_5y_Beta_ICIR"], nan=-1.0)
              + 14.0 * np.nan_to_num(t5_b, nan=-0.02) + 8.0 * np.nan_to_num(t5l_b, nan=-0.02)
              + 4.0 * np.nan_to_num(ic_oos, nan=0.0) + 2.0 * np.nan_to_num(wyr, nan=-0.05)
              + 0.30 * np.nan_to_num(r["c16_mean_peak11"], nan=0.0)
              - 0.35 * np.clip(np.nan_to_num(best_d, nan=0.5), 0.0, 1.0))
        statuses.append("PASS_CANDIDATE" if not rs else "ELIMINATED")
        reasons_all.append(";".join(rs) if rs else "PASS")
        scores.append(float(sc))

    m["noise_grade"] = ng_list; m["audit_status"] = statuses
    m["reject_reasons"] = reasons_all; m["steel_score"] = scores

    pass_df = m[m["audit_status"] == "PASS_CANDIDATE"].copy()
    cand_A = pass_df[pass_df["family"] != "F6_SmallBeta_SectorAgg"].sort_values("steel_score", ascending=False)
    seed_A = cand_A.groupby("family", sort=False).head(2).sort_values("steel_score", ascending=False)
    grp_A, idx_A = _pick_ortho(cand_A, fn_to_idx, corr_5y, corr_full, max_k=18, max_corr=0.50, seed_rows=seed_A)

    cand_B = pass_df[pass_df["family"] == "F6_SmallBeta_SectorAgg"].sort_values("steel_score", ascending=False)
    grp_B, idx_B = _pick_ortho(cand_B, fn_to_idx, corr_5y, corr_full, max_k=10, max_corr=0.50, ex_idxs=idx_A, cross_corr_limit=0.50)
    if len(grp_B) < 6:
        grp_B, idx_B = _pick_ortho(cand_B, fn_to_idx, corr_5y, corr_full, max_k=8, max_corr=0.50, ex_idxs=idx_A)

    set_A = {x["factor"] for x in grp_A}; set_B = {x["factor"] for x in grp_B}
    m["wave2b_group"] = [
        "GroupA_FundValMargin_Steel" if r["factor"] in set_A else
        ("GroupB_SmallBetaSector_Steel" if r["factor"] in set_B else
         ("PASS_Redundant_Reserve" if r["audit_status"] == "PASS_CANDIDATE" else "GroupC_Eliminated"))
        for _, r in m.iterrows()
    ]
    m.to_csv(f"{OUT_ROOT}/wave2b_factor_scoreboard.csv", index=False)

    def _card(d):
        ics = [d[f"Main_H{H}_5y_Beta_IC_mean"] for H in (10, 20, 40, 60)]
        bH = (10, 20, 40, 60)[int(np.nanargmax(ics))]
        return {
            "factor": d["factor"], "family": d["family"], "best_horizon": f"H{bH}", "steel_score": round(float(d["steel_score"]), 4),
            "Main_H10_IC_5yB": round(float(d["Main_H10_5y_Beta_IC_mean"]), 4), "Main_H20_IC_5yB": round(float(d["Main_H20_5y_Beta_IC_mean"]), 4),
            "Main_H40_IC_5yB": round(float(d["Main_H40_5y_Beta_IC_mean"]), 4), "Main_H60_IC_5yB": round(float(d["Main_H60_5y_Beta_IC_mean"]), 4),
            "Main_H20_ICIR_5yB": round(float(d["Main_H20_5y_Beta_ICIR"]), 3), "Main_H40_ICIR_5yB": round(float(d["Main_H40_5y_Beta_ICIR"]), 3),
            "IS_21_24_H40_IC": round(float(d["Main_H40_IS_21_24_Beta_IC_mean"]), 4),
            "OOS_25_26_H40_IC": round(float(d["Main_H40_OOS_25_26_Beta_IC_mean"]), 4),
            "Guardrail_15_20_H40_IC": round(float(d["Main_H40_15_20_Beta_IC_mean"]), 4),
            "AllBuy_H20_IC_5yB": round(float(d["AllBuy_H20_5y_Beta_IC_mean"]), 4),
            "Inst200_H20_IC_5yB": round(float(d["Inst200_H20_5y_Beta_IC_mean"]), 4),
            "Sweet200_700_H20_IC_5yB": round(float(d["Sweet200_700_H20_5y_Beta_IC_mean"]), 4),
            "Top5ExEW_bestH_5yB": round(float(d[f"Main_H{bH}_5y_Beta_Top5ExEW"]), 4),
            "Top5ExLargeEW_bestH_5yB": round(float(d[f"Main_H{bH}_5y_Beta_Top5ExLargeEW"]), 4),
            "Top5Ex300_bestH_5yB": round(float(d[f"Main_H{bH}_5y_Beta_Top5Ex300"]), 4),
            "worst_yr_5y": d[f"Main_H{bH}_5y_Beta_worst_yr"], "worst_yr_IC": round(float(d[f"Main_H{bH}_5y_Beta_worst_yr_IC"]), 4),
            "worst_yr_Top5Ex": round(float(d[f"Main_H{bH}_5y_Beta_worst_yr_Top5Ex"]), 4),
            "noise_grade": d["noise_grade"], "rank_autocorr_20d_5y": round(float(d["rank_autocorr_20d_5y"]), 3),
            "top5_turnover_20d_5y": round(float(d["top5_turnover_20d_5y"]), 3),
            "top5_decay_15pct_5y": round(float(np.nanmin([d["H20_top5_decay_15pct_5y"], d["H40_top5_decay_15pct_5y"]])), 4) if np.any(np.isfinite([d["H20_top5_decay_15pct_5y"], d["H40_top5_decay_15pct_5y"]])) else None,
            "best_drv_5y": d["best_drv_5y"], "best_cap_5yB": d["best_cap_5yB"], "best_dyncap_5yB": d["best_dyncap_5yB"], "best_board_5yB": d["best_board_5yB"],
            "c16_mean_Tm1": round(float(d["c16_mean_Tm1"]), 4), "c16_hit80_Tm1": int(d["c16_hit80_Tm1"]),
            "c16_mean_peak11": round(float(d["c16_mean_peak11"]), 4), "c16_hit90_peak11": int(d["c16_hit90_peak11"]),
            "max_corr_within_group_5y": d["max_corr_within_group_5y"], "max_corr_within_group_full": d["max_corr_within_group_full"],
            "max_corr_to_groupA_5y": d["max_corr_to_groupA_5y"],
        }

    elim = m[m["audit_status"] == "ELIMINATED"].sort_values("Main_H40_5y_Beta_IC_mean")
    neg_cons = m[(m["Main_H40_IS_21_24_Beta_IC_mean"] < -0.012) & (m["Main_H40_OOS_25_26_Beta_IC_mean"] < -0.010)].sort_values("Main_H40_5y_Beta_IC_mean")
    d2_sw = pd.read_csv(f"{OUT_ROOT}/dim2_param_sweep.csv")
    sw_sum = d2_sw.groupby("sweep_family").agg(n_grid=("val", "count"), H20_IC_mean=("H20_IC_5yB", "mean"),
        H20_IC_CV=("H20_IC_5yB", lambda s: float(s.std(ddof=1) / max(abs(s.mean()), 1e-5)) if len(s) > 1 else 0.0),
        H20_Top5Ex_CV=("H20_Top5Ex_5yB", lambda s: float(s.std(ddof=1) / max(abs(s.mean()), 1e-5)) if len(s) > 1 else 0.0),
        H40_IC_mean=("H40_IC_5yB", "mean")).reset_index().to_dict("records")
    rst_sum = rst.groupby("track").agg(n_factors=("factor", "count"), mean_abs_diff_H20=("diff_H20", lambda s: float(np.mean(np.abs(s)))),
        max_abs_diff_H20=("diff_H20", lambda s: float(np.max(np.abs(s)))), mean_abs_diff_H40=("diff_H40", lambda s: float(np.mean(np.abs(s))))).reset_index().to_dict("records")

    max_cA5 = float(np.max(np.abs(corr_5y[np.ix_(idx_A, idx_A)] - np.eye(len(idx_A))))) if len(idx_A) > 1 else 0.0
    max_cAf = float(np.max(np.abs(corr_full[np.ix_(idx_A, idx_A)] - np.eye(len(idx_A))))) if len(idx_A) > 1 else 0.0
    max_cB5 = float(np.max(np.abs(corr_5y[np.ix_(idx_B, idx_B)] - np.eye(len(idx_B))))) if len(idx_B) > 1 else 0.0
    max_cBf = float(np.max(np.abs(corr_full[np.ix_(idx_B, idx_B)] - np.eye(len(idx_B))))) if len(idx_B) > 1 else 0.0
    trunc = json.load(open(f"{OUT_ROOT}/trunc_20241231_proof.json", encoding="utf-8")) if os.path.exists(f"{OUT_ROOT}/trunc_20241231_proof.json") else {}

    wl = {
        "meta": {
            "total_factors_audited": int(len(m)), "passed_audit_gate": int(len(pass_df)), "eliminated_count": int(len(elim)),
            "pass_by_family": pass_df["family"].value_counts().to_dict(),
            "groupA_count": len(grp_A), "groupB_count": len(grp_B),
            "groupA_max_abs_corr_5y": round(max_cA5, 4), "groupA_max_abs_corr_full": round(max_cAf, 4),
            "groupB_max_abs_corr_5y": round(max_cB5, 4), "groupB_max_abs_corr_full": round(max_cBf, 4),
            "orthogonality_threshold": 0.50,
            "trunc_20241231_zero_leakage_pass": trunc.get("zero_leakage_pass"), "trunc_20241231_max_abs_diff": trunc.get("max_abs_diff"),
        },
        "groupA_fund_val_margin_steel_whitelist": [_card(x) for x in grp_A],
        "groupB_small_beta_sector_steel_whitelist": [_card(x) for x in grp_B],
        "groupC_eliminated_blacklist": elim[["factor", "family", "reject_reasons", "noise_grade", "Main_H20_5y_Beta_IC_mean", "Main_H40_5y_Beta_IC_mean", "Main_H40_OOS_25_26_Beta_IC_mean", "Main_H40_15_20_Beta_IC_mean"]].to_dict("records"),
        "consistent_negative_falsifications": neg_cons[["factor", "family", "Main_H20_5y_Beta_IC_mean", "Main_H40_IS_21_24_Beta_IC_mean", "Main_H40_OOS_25_26_Beta_IC_mean", "Main_H40_15_20_Beta_IC_mean"]].head(25).to_dict("records"),
        "dim2_param_sensitivity_summary": sw_sum, "restatement_dual_track_summary": rst_sum,
    }
    with open(f"{OUT_ROOT}/wave2b_steel_whitelist.json", "w", encoding="utf-8") as f:
        json.dump(wl, f, ensure_ascii=False, indent=2)

    for pyf in glob.glob(f"{OUT_ROOT}/*.py"):
        for line in open(pyf):
            s = line.strip()
            if s.startswith(("import ", "from ")):
                assert "yfinance" not in s and "akshare" not in s, f"FORBIDDEN IMPORT in {pyf}: {s}"
    assert max(max_cA5, max_cAf, max_cB5, max_cBf) < 0.50
    print(f"[Q8 PASS] Total={len(m)}, PASS={len(pass_df)}, GroupA={len(grp_A)} (corr5y={max_cA5:.3f}/full={max_cAf:.3f}), GroupB={len(grp_B)} (corr5y={max_cB5:.3f}/full={max_cBf:.3f}), Elim={len(elim)}", flush=True)

if __name__ == "__main__":
    main()

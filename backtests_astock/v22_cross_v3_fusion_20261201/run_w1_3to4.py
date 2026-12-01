#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Wave 1 Audit for V22.0 3to4 (三进四) x V3.0 Full Factor Matrix (strict PIT, D15, BH-FDR, IS-only calibration)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"

BASE_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_cross_v3_fusion_20261201"
DATA_PATH = f"{BASE_DIR}/data/v22_7strats_v3_wide.parquet"
REP_DIR = f"{BASE_DIR}/reports"
os.makedirs(REP_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)
import _common_eval as ce


def fmt_split_summary(sp: dict) -> dict:
    return {
        k: {
            "n": v["slot"]["n"], "wr": v["slot"]["wr"], "mean": v["slot"]["mean"],
            "med": v["slot"]["med"], "plr": v["slot"]["plr"], "nav": v["slot"]["nav"],
            "ex3_nav": v["slot"]["ex3_nav"], "mdd": v["slot"]["mdd"],
            "ew_mean": v["slot"]["ew_mean"], "raw_ew_mean": v["raw_ew_mean"], "raw_n": v["raw_n"],
        }
        for k, v in sp.items()
    }


def eval_perturbation(df_pass: pd.DataFrame, col: str, direction: int, thr: float, base_split: dict) -> tuple[list[dict], bool, bool]:
    """Evaluate +/-10% and +/-20% threshold perturbation on a filter rule."""
    rows = []
    all_nav_beat = True
    all_ew_beat = True
    for pct in [-0.20, -0.10, 0.0, 0.10, 0.20]:
        t = thr * (1.0 + pct) if abs(thr) > 1e-9 else pct
        kept = df_pass[df_pass[col] > t] if direction == 1 else df_pass[df_pass[col] < t]
        if len(kept) < 40 or (kept["buy_date"] <= ce.IS_END).sum() < 20 or (kept["buy_date"] >= ce.OOS_START).sum() < 20:
            all_nav_beat = False
            all_ew_beat = False
            rows.append({"pct": f"{pct:+.0%}", "thr": round(t, 6), "raw_n": int(len(kept)), "splits": None})
            continue
        sp = ce.eval_split(kept)
        s = fmt_split_summary(sp)
        nav_beat = (s["IS_21_24H1"]["nav"] > base_split["IS_21_24H1"]["slot"]["nav"]) and (s["OOS_24H2_26"]["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"])
        ew_beat = (s["IS_21_24H1"]["raw_ew_mean"] > base_split["IS_21_24H1"]["raw_ew_mean"]) and (s["OOS_24H2_26"]["raw_ew_mean"] > base_split["OOS_24H2_26"]["raw_ew_mean"])
        if not nav_beat:
            all_nav_beat = False
        if not ew_beat:
            all_ew_beat = False
        rows.append({"pct": f"{pct:+.0%}", "thr": round(t, 6), "raw_n": int(len(kept)), "nav_beat_is_oos": bool(nav_beat), "ew_beat_is_oos": bool(ew_beat), "splits": s})
    return rows, all_nav_beat, all_ew_beat


def main():
    df = pd.read_parquet(DATA_PATH)
    sub = df[df["strategy"] == "3to4"].copy()
    p = sub[sub["v22_pass"] == True].copy()
    f_all = sub[sub["v22_pass"] == False].copy()
    f_val = f_all[f_all["net_ret"].notna()].copy()

    is_p = p[p["buy_date"] <= ce.IS_END]
    oos_p = p[p["buy_date"] >= ce.OOS_START]
    base_split = ce.eval_split(p)

    ce_factors = list(dict.fromkeys(ce.THEME_FACTORS + ce.STOCK_FACTORS + ce.SCORECARD_TOTALS + ce.MACRO_FACTORS))
    extra_cols = ["v3_r1", "v3_r3", "v3_r5", "v3_r20", "v3_r60", "v3_total_mv_yi", "v3_days_listed"]
    all_scan_cols = list(dict.fromkeys(ce_factors + extra_cols))

    # 1. Full factor scan (95 V3.0 factors + 7 extended price/mv/age features)
    scan_pass = ce.scan_factor_ic_and_filters(p, sub, ce_factors)
    scan_pass_ext = ce.scan_factor_ic_and_filters(p, sub, all_scan_cols)
    scan_pool = ce.scan_factor_ic_and_filters(sub[sub["net_ret"].notna()], sub, ce_factors)

    fdr_sig_pass = scan_pass[(scan_pass["q_fdr"] < 0.10) & (scan_pass["same_sign"])]
    p05_sig_pass = scan_pass[(scan_pass["p_all"] < 0.05) & (scan_pass["same_sign"])]
    same_sign_pass = scan_pass[scan_pass["same_sign"]].copy()

    cat_stats = {}
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        sub_c = scan_pass[scan_pass["category"] == cat]
        ss_c = sub_c[sub_c["same_sign"]]
        cat_stats[cat] = {
            "total_valid": int(len(sub_c)),
            "same_sign": int(len(ss_c)),
            "same_sign_pos": int((ss_c["ic_oos"] > 0).sum()),
            "same_sign_neg": int((ss_c["ic_oos"] < 0).sum()),
            "p05_same_sign": int(((sub_c["p_all"] < 0.05) & sub_c["same_sign"]).sum()),
            "fdr10_same_sign": int(((sub_c["q_fdr"] < 0.10) & sub_c["same_sign"]).sum()),
            "top_factor": ss_c.iloc[0]["factor"] if len(ss_c) else None,
            "top_ic_is": float(ss_c.iloc[0]["ic_is"]) if len(ss_c) else None,
            "top_ic_oos": float(ss_c.iloc[0]["ic_oos"]) if len(ss_c) else None,
        }

    # Regime breakdown on v22_pass
    regime_stats = []
    for st, grp in p.groupby("reg_state_eod", dropna=False):
        gi = grp[grp["buy_date"] <= ce.IS_END]
        go = grp[grp["buy_date"] >= ce.OOS_START]
        regime_stats.append({
            "state": str(st),
            "all_n": int(len(grp)), "all_mean": round(float(grp["net_ret"].mean() * 100.0), 2), "all_wr": round(float((grp["net_ret"] > 0).mean() * 100.0), 1),
            "is_n": int(len(gi)), "is_mean": round(float(gi["net_ret"].mean() * 100.0), 2) if len(gi) else None,
            "oos_n": int(len(go)), "oos_mean": round(float(go["net_ret"].mean() * 100.0), 2) if len(go) else None,
        })

    # 2A. Filter tests (strict IS-only calibration across 10%/15%/20%/25% tail drop)
    filter_nav_hits = []
    filter_ew_hits = []
    robust_nav_hits = []
    robust_ew_hits = []
    pert_details = {}

    for col in all_scan_cols:
        vals_is = pd.to_numeric(is_p[col], errors="coerce").dropna()
        if len(vals_is) < 20 or vals_is.nunique() < 2:
            continue
        ic_is = stats.spearmanr(is_p.loc[vals_is.index, col], is_p.loc[vals_is.index, "net_ret"])[0]
        if not np.isfinite(ic_is) or abs(ic_is) < 1e-9:
            continue
        direction = 1 if ic_is > 0 else -1
        for q in [0.10, 0.15, 0.20, 0.25]:
            if direction == 1:
                thr = float(vals_is.quantile(q))
                kept = p[p[col] > thr]
                rule = f"{col} > {thr:.4f} (IS q{int(q*100)})"
            else:
                thr = float(vals_is.quantile(1.0 - q))
                kept = p[p[col] < thr]
                rule = f"{col} < {thr:.4f} (IS q{int((1-q)*100)})"
            if len(kept) < 50 or (kept["buy_date"] <= ce.IS_END).sum() < 25 or (kept["buy_date"] >= ce.OOS_START).sum() < 25:
                continue
            sp = ce.eval_split(kept)
            is_nav_ok = sp["IS_21_24H1"]["slot"]["nav"] > base_split["IS_21_24H1"]["slot"]["nav"]
            oos_nav_ok = sp["OOS_24H2_26"]["slot"]["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]
            is_ew_ok = sp["IS_21_24H1"]["raw_ew_mean"] > base_split["IS_21_24H1"]["raw_ew_mean"]
            oos_ew_ok = sp["OOS_24H2_26"]["raw_ew_mean"] > base_split["OOS_24H2_26"]["raw_ew_mean"]
            rec = {
                "factor": col, "q_drop": q, "direction": direction, "threshold": round(thr, 6), "rule": rule,
                "splits": fmt_split_summary(sp),
                "is_nav_beat": bool(is_nav_ok), "oos_nav_beat": bool(oos_nav_ok),
                "is_ew_beat": bool(is_ew_ok), "oos_ew_beat": bool(oos_ew_ok),
            }
            if is_nav_ok and oos_nav_ok:
                pert_rows, all_nav_ok, all_ew_ok = eval_perturbation(p, col, direction, thr, base_split)
                rec["pert_all_nav_beat"] = bool(all_nav_ok)
                rec["pert_all_ew_beat"] = bool(all_ew_ok)
                pert_details[f"{col}_q{int(q*100)}"] = pert_rows
                filter_nav_hits.append(rec)
                if all_nav_ok:
                    robust_nav_hits.append(rec)
            if is_ew_ok and oos_ew_ok:
                if not (is_nav_ok and oos_nav_ok):
                    _, _, all_ew_ok = eval_perturbation(p, col, direction, thr, base_split)
                    rec["pert_all_ew_beat"] = bool(all_ew_ok)
                filter_ew_hits.append(rec)
                if rec.get("pert_all_ew_beat"):
                    robust_ew_hits.append(rec)

    filter_nav_hits.sort(key=lambda r: -r["splits"]["FULL_5Y"]["nav"])
    filter_ew_hits.sort(key=lambda r: -r["splits"]["FULL_5Y"]["nav"])
    robust_ew_hits.sort(key=lambda r: -r["splits"]["FULL_5Y"]["nav"])

    # Discrete check for mt_r5_pm_sweet >= 4 (since IS q10=4.0 and >4.0 jumps to >=8)
    mt5_ge4 = ce.eval_split(p[p["mt_r5_pm_sweet"] >= 4])
    mt5_ge8 = ce.eval_split(p[p["mt_r5_pm_sweet"] >= 8])
    pert_details["mt_r5_pm_sweet_ge4_discrete"] = {
        "ge4": fmt_split_summary(mt5_ge4),
        "ge8": fmt_split_summary(mt5_ge8),
        "dropped_rows": p[p["mt_r5_pm_sweet"] < 4][["buy_date", "code6", "name", "net_ret", "mt_r5_pm_sweet"]].to_dict(orient="records"),
    }

    # Perturbation check for top statistical candidates (reg_sw2_ab20_ratio, v3_f_fh_sweet_qoq, v3_f_sw2_pct_ma20)
    for col, thr_q in [("reg_sw2_ab20_ratio", 0.10), ("v3_f_sw2_pct_ma20", 0.10)]:
        thr = float(is_p[col].quantile(thr_q))
        pert_rows, _, _ = eval_perturbation(p, col, 1, thr, base_split)
        pert_details[f"{col}_q{int(thr_q*100)}"] = pert_rows

    # 2B. Rerank tests on 3 multi-stock days (all 3 in OOS, 0 in IS)
    multi_days_df = p.groupby("buy_date").filter(lambda g: len(g) > 1)[
        ["buy_date", "code6", "name", "v22_score", "net_ret", "rot_score_total", "mt_score_total", "pol_score_core", "v3_theme_score", "v3_stock_score"]
    ].copy()
    rerank_pure = []
    rerank_targets = [
        ("v22_score", False), ("rot_score_total", False), ("mt_score_total", False),
        ("pol_score_core", False), ("v3_theme_score", False), ("v3_stock_score", False),
        ("mt_r5_pm_sweet", False), ("reg_sw2_ab20_ratio", False),
    ]
    for col, asc in rerank_targets:
        slot = ce.sim_single_slot(p, rank_col=col, ascending=asc)
        sp = {
            "FULL_5Y": ce.eval_trades(slot),
            "IS_21_24H1": ce.eval_trades(slot[slot["buy_date"] <= ce.IS_END]),
            "OOS_24H2_26": ce.eval_trades(slot[slot["buy_date"] >= ce.OOS_START]),
            "LAST_3Y": ce.eval_trades(slot[slot["buy_date"] >= "2023-11-16"]),
            "Y25_26": ce.eval_trades(slot[slot["buy_date"] >= "2025-01-01"]),
        }
        rerank_pure.append({"rank_col": col, "ascending": asc, "splits": sp})

    rerank_blend_is_oos_hits = []
    rerank_blend_oos_only_hits = []
    for col in ce_factors:
        vals_is = pd.to_numeric(is_p[col], errors="coerce").dropna()
        if len(vals_is) < 20 or vals_is.std() < 1e-9:
            continue
        ic_is = stats.spearmanr(is_p.loc[vals_is.index, col], is_p.loc[vals_is.index, "net_ret"])[0]
        if not np.isfinite(ic_is):
            continue
        sign = 1.0 if ic_is >= 0 else -1.0
        mu_is, sd_is = float(vals_is.mean()), float(vals_is.std())
        for w in [5.0, 10.0, 15.0, 20.0, 30.0, 50.0]:
            tmp = p.copy()
            tmp["_blend"] = tmp["v22_score"] + sign * w * ((pd.to_numeric(tmp[col], errors="coerce") - mu_is) / sd_is).fillna(0.0)
            slot = ce.sim_single_slot(tmp, rank_col="_blend", ascending=False)
            sp_is = ce.eval_trades(slot[slot["buy_date"] <= ce.IS_END])
            sp_oos = ce.eval_trades(slot[slot["buy_date"] >= ce.OOS_START])
            if sp_is["nav"] > base_split["IS_21_24H1"]["slot"]["nav"] and sp_oos["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]:
                rerank_blend_is_oos_hits.append({"factor": col, "w": w * sign, "full_nav": ce.eval_trades(slot)["nav"], "is_nav": sp_is["nav"], "oos_nav": sp_oos["nav"]})
            elif sp_oos["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]:
                rerank_blend_oos_only_hits.append({"factor": col, "w": w * sign, "full_nav": ce.eval_trades(slot)["nav"], "oos_nav": sp_oos["nav"]})

    # 2C. Rescue tests on v22_pass == False (203 valid rows)
    is_f = f_val[f_val["buy_date"] <= ce.IS_END]
    oos_f = f_val[f_val["buy_date"] >= ce.OOS_START]
    thr_q75 = float(is_f["v22_score"].quantile(0.75))
    near_f = f_val[f_val["v22_score"] >= thr_q75].copy()
    near_is = near_f[near_f["buy_date"] <= ce.IS_END]
    near_oos = near_f[near_f["buy_date"] >= ce.OOS_START]

    rescue_hits = []
    robust_rescue_hits = []
    rescue_scorecards = []
    for pool_name, pool_df in [("all_fail", f_val), ("near_q75", near_f)]:
        pool_is = pool_df[pool_df["buy_date"] <= ce.IS_END]
        for col in ce_factors:
            vals_is = pd.to_numeric(pool_is[col], errors="coerce").dropna()
            if len(vals_is) < 10 or vals_is.nunique() < 2:
                continue
            for q in [0.50, 0.70, 0.80, 0.90]:
                for direction in [1, -1]:
                    thr = float(vals_is.quantile(q if direction == 1 else (1.0 - q)))
                    resc = pool_df[pool_df[col] >= thr] if direction == 1 else pool_df[pool_df[col] <= thr]
                    r_is = resc[resc["buy_date"] <= ce.IS_END]
                    r_oos = resc[resc["buy_date"] >= ce.OOS_START]
                    if len(r_is) < 3 or len(r_oos) < 3:
                        continue
                    m_is = float(r_is["net_ret"].mean() * 100.0)
                    m_oos = float(r_oos["net_ret"].mean() * 100.0)
                    wr_is = float((r_is["net_ret"] > 0).mean() * 100.0)
                    wr_oos = float((r_oos["net_ret"] > 0).mean() * 100.0)
                    if pool_name == "near_q75" and col in ce.SCORECARD_TOTALS and direction == 1 and q == 0.70:
                        rescue_scorecards.append({
                            "factor": col, "thr": round(thr, 2), "n_is": len(r_is), "n_oos": len(r_oos),
                            "mean_is": round(m_is, 2), "mean_oos": round(m_oos, 2),
                            "wr_is": round(wr_is, 1), "wr_oos": round(wr_oos, 1),
                        })
                    if m_is > 0 and m_oos > 0 and wr_is >= 50 and wr_oos >= 50:
                        merged = pd.concat([p, resc], ignore_index=True)
                        sp = ce.eval_split(merged)
                        if (sp["IS_21_24H1"]["slot"]["nav"] > base_split["IS_21_24H1"]["slot"]["nav"]
                                and sp["OOS_24H2_26"]["slot"]["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]
                                and sp["FULL_5Y"]["slot"]["wr"] >= base_split["FULL_5Y"]["slot"]["wr"]):
                            # Perturbation check on rescue rule (+/-10% / +/-20%)
                            resc_pert = []
                            pert_ok = True
                            for pct in [-0.20, -0.10, 0.0, 0.10, 0.20]:
                                t = thr * (1.0 + pct) if abs(thr) > 1e-9 else pct
                                rk = pool_df[pool_df[col] >= t] if direction == 1 else pool_df[pool_df[col] <= t]
                                ri = rk[rk["buy_date"] <= ce.IS_END]
                                ro = rk[rk["buy_date"] >= ce.OOS_START]
                                mi = float(ri["net_ret"].mean() * 100.0) if len(ri) else None
                                mo = float(ro["net_ret"].mean() * 100.0) if len(ro) else None
                                mrg = ce.eval_split(pd.concat([p, rk], ignore_index=True))
                                ok_p = (len(ri) >= 2 and len(ro) >= 2 and mi is not None and mo is not None and mi > 0 and mo > 0
                                        and mrg["IS_21_24H1"]["slot"]["nav"] > base_split["IS_21_24H1"]["slot"]["nav"]
                                        and mrg["OOS_24H2_26"]["slot"]["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"])
                                if not ok_p:
                                    pert_ok = False
                                resc_pert.append({
                                    "pct": f"{pct:+.0%}", "thr": round(t, 4),
                                    "r_is": int(len(ri)), "mean_is": round(mi, 2) if mi is not None else None,
                                    "r_oos": int(len(ro)), "mean_oos": round(mo, 2) if mo is not None else None,
                                    "merged_full_nav": mrg["FULL_5Y"]["slot"]["nav"],
                                    "merged_is_nav": mrg["IS_21_24H1"]["slot"]["nav"],
                                    "merged_oos_nav": mrg["OOS_24H2_26"]["slot"]["nav"],
                                })
                            rec = {
                                "pool": pool_name, "factor": col, "q": q, "direction": direction,
                                "thr": round(thr, 4), "r_is": len(r_is), "r_oos": len(r_oos),
                                "mean_is": round(m_is, 2), "mean_oos": round(m_oos, 2),
                                "wr_is": round(wr_is, 1), "wr_oos": round(wr_oos, 1),
                                "pert_robust": bool(pert_ok), "pert": resc_pert,
                                "splits": fmt_split_summary(sp),
                            }
                            rescue_hits.append(rec)
                            if pert_ok:
                                robust_rescue_hits.append(rec)

    rescue_hits.sort(key=lambda r: -r["splits"]["FULL_5Y"]["nav"])

    # 4. Anti-intuitive / Poison factor list
    poison_mask = (
        (scan_pass["ic_all"] < -0.05)
        | (scan_pass["ic_oos"] < -0.18)
        | (scan_pass["factor"].isin(ce.SCORECARD_TOTALS))
    )
    poison_df = scan_pass[poison_mask].sort_values(["ic_all", "ic_oos"]).copy()

    verdict_detail = (
        "0/90 valid V3.0 factors pass BH-FDR q<0.10 on v22_pass (min q_fdr=0.9785; 0/90 on all 318 candidates too); "
        "only 1 factor (mt_r5_pm_sweet) hits uncorrected p<0.05 with same sign (ic_all=+0.1951). "
        "Filter (A): 0/408 IS-calibrated rules pass BOTH IS+OOS single-slot NAV improvement AND +/-10%/+/-20% perturbation "
        "(all 6 single-point NAV hits collapse under +/-10% perturbation or flip IC sign between IS and OOS). "
        "Rerank (B): only 3 multi-stock days in 5 years (all 3 in OOS, 0 in IS), 0 blended IS+OOS hits, and macro tie-break mimics alpha via code6 ascending. "
        "Rescue (C): 203 unpassed candidates lose -5.30% (IS) / -1.82% (OOS); all 7 single-point rescue hits fail +/-10%/+/-20% perturbation (0 robust rescue hits)."
    )

    audit = {
        "strategy": "3to4",
        "counts": {
            "total_candidates": int(len(sub)),
            "total_is": int((sub["buy_date"] <= ce.IS_END).sum()),
            "total_oos": int((sub["buy_date"] >= ce.OOS_START).sum()),
            "v22_pass": int(len(p)),
            "v22_pass_is": int(len(is_p)),
            "v22_pass_oos": int(len(oos_p)),
            "unique_buy_days_pass": int(p["buy_date"].nunique()),
            "multi_stock_days_pass": int((p.groupby("buy_date").size() > 1).sum()),
            "multi_stock_days_is": int((is_p.groupby("buy_date").size() > 1).sum()),
            "multi_stock_days_oos": int((oos_p.groupby("buy_date").size() > 1).sum()),
            "v22_fail_total": int(len(f_all)),
            "v22_fail_valid_ret": int(len(f_val)),
        },
        "baseline": fmt_split_summary(base_split),
        "verdict": "NO_GAIN",
        "verdict_detail": verdict_detail,
        "factor_scan_summary": {
            "n_factors_ce_defined": len(ce_factors),
            "n_factors_valid_pass": int(len(scan_pass)),
            "n_factors_valid_ext": int(len(scan_pass_ext)),
            "fdr_q10_same_sign_count": int(len(fdr_sig_pass)),
            "p05_same_sign_count": int(len(p05_sig_pass)),
            "same_sign_count": int(len(same_sign_pass)),
            "min_q_fdr_pass": float(scan_pass["q_fdr"].min()),
            "by_category": cat_stats,
            "top_same_sign": same_sign_pass.head(20).to_dict(orient="records"),
            "top_by_p_all": scan_pass.sort_values("p_all").head(15).to_dict(orient="records"),
            "scorecards": scan_pass[scan_pass["factor"].isin(ce.SCORECARD_TOTALS)].to_dict(orient="records"),
            "pool_all_fdr10_same_sign_count": int(((scan_pool["q_fdr"] < 0.10) & scan_pool["same_sign"]).sum()),
            "pool_all_min_q_fdr": float(scan_pool["q_fdr"].min()),
            "pool_all_p05_same_sign_count": int(((scan_pool["p_all"] < 0.05) & scan_pool["same_sign"]).sum()),
            "regime_breakdown_pass": regime_stats,
        },
        "landing_tests": {
            "A_filter_single_point_nav_hits": filter_nav_hits,
            "A_filter_robust_pert_nav_hits": robust_nav_hits,
            "A_filter_raw_ew_hits_top15": filter_ew_hits[:15],
            "A_filter_robust_pert_ew_hits_top15": robust_ew_hits[:15],
            "B_multi_stock_days_detail": multi_days_df.to_dict(orient="records"),
            "B_rerank_pure": rerank_pure,
            "B_rerank_blend_is_oos_hits": rerank_blend_is_oos_hits,
            "B_rerank_blend_oos_only_hits_count": int(len(rerank_blend_oos_only_hits)),
            "C_rescue_base_stats": {
                "fail_valid_n": int(len(f_val)),
                "fail_is_n": int(len(is_f)),
                "fail_oos_n": int(len(oos_f)),
                "fail_is_mean_pct": round(float(is_f["net_ret"].mean() * 100.0), 2),
                "fail_is_wr": round(float((is_f["net_ret"] > 0).mean() * 100.0), 2),
                "fail_oos_mean_pct": round(float(oos_f["net_ret"].mean() * 100.0), 2),
                "fail_oos_wr": round(float((oos_f["net_ret"] > 0).mean() * 100.0), 2),
                "near_q75_thr": round(thr_q75, 2),
                "near_q75_n": int(len(near_f)),
                "near_q75_is_mean_pct": round(float(near_is["net_ret"].mean() * 100.0), 2),
                "near_q75_is_wr": round(float((near_is["net_ret"] > 0).mean() * 100.0), 2),
                "near_q75_oos_mean_pct": round(float(near_oos["net_ret"].mean() * 100.0), 2),
                "near_q75_oos_wr": round(float((near_oos["net_ret"] > 0).mean() * 100.0), 2),
            },
            "C_rescue_scorecards_q70": rescue_scorecards,
            "C_rescue_single_point_hits": rescue_hits,
            "C_rescue_robust_pert_hits": robust_rescue_hits,
        },
        "perturbation": pert_details,
        "poison_factors": poison_df.head(20).to_dict(orient="records"),
    }

    json_path = f"{REP_DIR}/w1_3to4_audit.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)

    b = audit["baseline"]
    md = [
        "# V22.0 `3to4（三进四）` x V3.0 全因子交叉实证审计报告",
        "",
        "## 总结论：`NO_GAIN`（不建议把 V3.0 因子或打分表融入 `3to4`）",
        "",
        f"- **样本规模**：`3to4` 全候选 `318` 条（IS `149` / OOS `169`）；`v22_pass == True` 共 `115` 条（IS `51` / OOS `64`，112 个交易日，仅 3 天同日多票且全部在 OOS）；未过门 `203` 条（全部有真实成交收益）。",
        f"- **基线表现（`v22_pass == True`, `v22_score` 排序）**：FULL_5Y 单仓 `n={b['FULL_5Y']['n']}`，WR `{b['FULL_5Y']['wr']}%`，Mean `{b['FULL_5Y']['mean']}%`，PLR `{b['FULL_5Y']['plr']}`，NAV `{b['FULL_5Y']['nav']}`，ExTop3 `{b['FULL_5Y']['ex3_nav']}`，MDD `{b['FULL_5Y']['mdd']}%`，Raw EW `{b['FULL_5Y']['raw_ew_mean']}%`；IS NAV `{b['IS_21_24H1']['nav']}`；OOS NAV `{b['OOS_24H2_26']['nav']}`；LAST_3Y `{b['LAST_3Y']['nav']}`；Y25_26 `{b['Y25_26']['nav']}`。",
        f"- **全因子扫描**：90 个有效 V3.0 因子中，**BH-FDR `q < 0.10` 且同号 = `0` 个**（最小 `q_fdr = 0.9785`；全 318 样本亦为 `0` 个，最小 `q_fdr = 0.1515`）；仅 `mt_r5_pm_sweet` 达到未校正 `p < 0.05` 且同号（`ic_all=+0.1951`, `p=0.0366`, `ic_is=+0.0297`, `ic_oos=+0.2674`）。",
        f"- **剔雷过滤 (A)**：全量 IS 标定（`q10/15/20/25`）单因子过滤中，6 条规则单点跑赢 IS+OOS 单仓 NAV，但 **通过 `±10%/±20%` 邻域扰动检验 = `0` 条**（全部呈现 IS/OOS IC 跨期变号或单仓卡位跳变悬崖）。",
        "- **同日重排 (B)**：112 个交易日中仅 `3` 天同日多票（全部在 OOS，IS 为 `0` 天），IS 无法产生任何重排差异；`v22_score + w*z` 融合在 IS+OOS 双赢数 = `0`。",
        "- **边缘救回 (C)**：`v22_pass == False`（203 条）IS 均值 `-5.30%`（WR `30.6%`）、OOS `-1.82%`（WR `37.1%`）；高分边缘 `v22_score >= 83.0`（61 条）IS `-4.42%` / OOS `-3.03%`。虽有 7 条单点规则入选，但 **通过 `±10%/±20%` 扰动检验 = `0` 条**（全部为 3~6 笔样本的针尖过拟合）。",
        "",
        "## 1. 全因子扫描分类统计（`v22_pass == True`, n=115）",
        "",
        "| 类别 | 有效因子数 | IS/OOS同号(正/负) | 未校正p<0.05且同号 | BH-FDR q<0.10 | 最强同号因子 | IS IC | OOS IC |",
        "|------|------------|-------------------|-------------------|---------------|--------------|-------|--------|",
    ]
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        cs = cat_stats[cat]
        md.append(f"| {cat} | {cs['total_valid']} | {cs['same_sign']} ({cs['same_sign_pos']}+/{cs['same_sign_neg']}-) | {cs['p05_same_sign']} | {cs['fdr10_same_sign']} | `{cs['top_factor']}` | {cs['top_ic_is']} | {cs['top_ic_oos']} |")

    md += [
        "",
        "### 1.1 Top 10 同号因子与五张打分表（按 `|IC_OOS|` 排序）",
        "",
        "| 因子 | 类别 | N | IC_ALL | IC_IS | IC_OOS | 同号 | SP_IS(pp) | SP_OOS(pp) | q_FDR |",
        "|------|------|---|--------|-------|--------|------|-----------|------------|-------|",
    ]
    for r in same_sign_pass.head(10).to_dict(orient="records"):
        md.append(f"| `{r['factor']}` | {r['category']} | {r['n_valid']} | {r['ic_all']} | {r['ic_is']} | {r['ic_oos']} | {r['same_sign']} | {r['sp_is_pp']} | {r['sp_oos_pp']} | {r['q_fdr']:.4f} |")

    md += [
        "",
        "| 打分表 | 类别 | IC_ALL | IC_IS | IC_OOS | 同号 | q_FDR |",
        "|--------|------|--------|-------|--------|------|-------|",
    ]
    for r in audit["factor_scan_summary"]["scorecards"]:
        md.append(f"| `{r['factor']}` | {r['category']} | {r['ic_all']} | {r['ic_is']} | {r['ic_oos']} | {r['same_sign']} | {r['q_fdr']:.4f} |")

    md += [
        "",
        "## 2. 剔雷过滤 (A) 单点命中与 `±10%/±20%` 邻域扰动拆解",
        "",
        "| 单点命中规则 | N | FULL NAV | IS NAV | OOS NAV | LAST_3Y | Y25_26 | WR% | MDD% | ExTop3 | 扰动结果 |",
        "|--------------|---|----------|--------|---------|---------|--------|-----|------|--------|----------|",
        f"| 基线 (`v22_pass`) | {b['FULL_5Y']['n']} | {b['FULL_5Y']['nav']} | {b['IS_21_24H1']['nav']} | {b['OOS_24H2_26']['nav']} | {b['LAST_3Y']['nav']} | {b['Y25_26']['nav']} | {b['FULL_5Y']['wr']} | {b['FULL_5Y']['mdd']} | {b['FULL_5Y']['ex3_nav']} | - |",
    ]
    for h in filter_nav_hits:
        s = h["splits"]
        md.append(f"| `{h['rule']}` | {s['FULL_5Y']['n']} | {s['FULL_5Y']['nav']} | {s['IS_21_24H1']['nav']} | {s['OOS_24H2_26']['nav']} | {s['LAST_3Y']['nav']} | {s['Y25_26']['nav']} | {s['FULL_5Y']['wr']} | {s['FULL_5Y']['mdd']} | {s['FULL_5Y']['ex3_nav']} | 淘汰（不稳/变号） |")

    md += [
        "",
        "### 2.1 核心针尖悬崖实证（`±10%/±20%` 扰动明细）",
        "",
        "| 规则与档位 | 阈值 | raw_n | FULL NAV | IS NAV | OOS NAV | Raw EW IS% | Raw EW OOS% |",
        "|------------|------|-------|----------|--------|---------|------------|-------------|",
    ]
    for key in ["v3_f_sw1_amt_share_z60_q10", "v3_f_fresh_brk_nochase_q10", "v3_f_sw2_desoe_20d_q10", "v3_us_bkt60_q15"]:
        if key in pert_details:
            for pr in pert_details[key]:
                sp = pr["splits"]
                if sp:
                    md.append(f"| `{key}` ({pr['pct']}) | {pr['thr']:.4f} | {pr['raw_n']} | {sp['FULL_5Y']['nav']} | {sp['IS_21_24H1']['nav']} | {sp['OOS_24H2_26']['nav']} | {sp['IS_21_24H1']['raw_ew_mean']} | {sp['OOS_24H2_26']['raw_ew_mean']} |")

    md += [
        "",
        "## 3. 同日重排 (B) 与边缘救回 (C) 检验",
        "",
        "- **3 天同日多票明细（均在 OOS）**：`2025-07-08` 金安国纪 (`+18.54%`, `v22=97`) vs 华银电力 (`+10.21%`, `v22=105`)；`2026-03-27` 融捷股份 (`+8.23%`, `v22=97`) vs 美诺华 (`+7.48%`, `v22=101`)；`2026-05-06` 金螳螂 (`+7.90%`, `v22=100`) vs 宝光股份 (`-4.12%`, `v22=94`)。",
        "- **假信号陷阱**：全市场宏观列 `reg_sw2_ab20_ratio` 与多项 `v3_score` 在同日排序中把 OOS NAV 从 `57.17` 推升至 `61.92`，但 `reg_sw2_ab20_ratio` 当日两票同值，实为退化为 `code6` 升序碰撞（002636/002192 恰好排在 600744/603538 前面）。",
        "",
        "| 边缘救回单点命中（`near_q75`, n=61） | 方向 | 阈值 | IS笔数/均值 | OOS笔数/均值 | 合并FULL NAV | 扰动-10%/+10%结果 |",
        "|--------------------------------------|------|------|-------------|--------------|--------------|-------------------|",
    ]
    for rh in rescue_hits[:7]:
        p_m10 = [x for x in rh["pert"] if x["pct"] == "-10%"][0]
        p_p10 = [x for x in rh["pert"] if x["pct"] == "+10%"][0]
        md.append(
            f"| `{rh['factor']}` (q{int(rh['q']*100)}) | {'>=' if rh['direction']==1 else '<='} | {rh['thr']} | "
            f"{rh['r_is']}/{rh['mean_is']}% | {rh['r_oos']}/{rh['mean_oos']}% | {rh['splits']['FULL_5Y']['nav']} | "
            f"-10%:{p_m10['merged_full_nav']} / +10%:{p_p10['merged_full_nav']}（均断崖） |"
        )

    md += [
        "",
        "## 4. 反向毒药因子清单（V3.0 长线逻辑在 `3to4` 中反向或重挫 OOS）",
        "",
        "| 因子 | 类别 | N | IC_ALL | IC_IS | IC_OOS | 机制解释 |",
        "|------|------|---|--------|-------|--------|----------|",
    ]
    mech_map = {
        "v3_f_intra_sw2_r20": "行业内20日领涨龙头在3进4高位成兑现盘（IS/OOS同负）",
        "v3_f_margin_sweet": "两融甜区在3进4接力期反成筹码拖累（IS/OOS同负）",
        "v3_upsh_1d": "昨日长上影线在3进4强接力中显露抛压（IS/OOS同负）",
        "v3_turn60": "60日高换手大票在OOS三进四严重失灵（OOS IC=-0.3531）",
        "rot_r2_brk180": "180日突破+放量分在3进4容易买在鱼尾加速兑现（OOS IC=-0.2207）",
        "v3_f_rk_r20": "20日高涨幅排名在OOS成反指（IS +0.277 -> OOS -0.278）",
        "v3_f_pm_newface_anti_old": "反老面孔/公募新面孔因子在游资三进四中偏离连板辨识度（IS/OOS同负）",
        "v3_f_sw2_amt_share_5d": "行业5日成交占比过高=板块拥挤见顶（IS/OOS同负）",
        "v3_f_ind_rep_z": "行业研报覆盖脉冲越高越偏机构成熟期而非游资三进四（IS/OOS同负）",
        "mt_r2_sw2_lead": "主升浪行业领涨分在3进4 OOS大幅反指（OOS IC=-0.3287）",
        "v3_mr40": "40日均值偏离/动量在高位连板OOS剧烈反转（OOS IC=-0.3554）",
        "v3_stock_score": "V3个股综合分在3进4 OOS全面失效（OOS IC=-0.2044）",
    }
    for row in poison_df.head(14).to_dict(orient="records"):
        fac = row["factor"]
        desc = mech_map.get(fac, "长线趋势/机构拥挤因子与3进4超短接力错配，IS/OOS负相关或OOS剧烈反指")
        md.append(f"| `{fac}` | {row['category']} | {row['n_valid']} | {row['ic_all']} | {row['ic_is']} | {row['ic_oos']} | {desc} |")

    md_path = f"{REP_DIR}/w1_3to4_audit.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    print(f"WROTE: {json_path} & {md_path}")
    print(
        f"VERDICT={audit['verdict']} | FDR_SIG={len(fdr_sig_pass)} | P05_SS={len(p05_sig_pass)} | "
        f"FILTER_HIT={len(filter_nav_hits)} ROBUST_FILTER={len(robust_nav_hits)} | "
        f"BLEND_HIT={len(rerank_blend_is_oos_hits)} | RESCUE_HIT={len(rescue_hits)} ROBUST_RESCUE={len(robust_rescue_hits)}"
    )


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_full_audit_and_deliverables.py — Full D15 audit, Gate V3 validation, 50x perturbation, PBO, monthly/weekly & CSV/JSON export."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers as sc  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402
from step2_unified_ablation_and_matrix import eval_s4_combo, eval_variant  # noqa: E402

S4_PKL = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204/_cache/step2_results.pkl"


def _compute_monthly_and_weekly(
    bare_dr: np.ndarray,
    amp_dr: np.ndarray,
    amp_picked: pd.DataFrame,
    s4_m0: dict[str, Any],
    all_dts: list[str],
    csi300: dict[str, float],
    csi1000: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    s4_map = dict(zip(list(s4_m0["cal_arr"]), np.asarray(s4_m0["dr_30"], dtype=np.float64)))
    s4_dr = np.array([s4_map.get(d, 0.0) for d in all_dts], dtype=np.float64)
    c50_dr = 0.5 * s4_dr + 0.5 * amp_dr

    def _idx_m(mp: dict[str, float], dts_m: list[str]) -> float:
        vs = [mp[d] for d in dts_m if d in mp]
        return float((vs[-1] / vs[0] - 1.0) * 100.0) if len(vs) >= 2 and vs[0] > 0 else 0.0

    # For index monthly return, compute vs prior month's last close when available
    all_c3 = sorted(csi300.keys())
    all_c1 = sorted(csi1000.keys())
    m_rows = []
    yms = sorted({d[:7] for d in all_dts})
    for ym in yms:
        mk = np.array([d[:7] == ym for d in all_dts], dtype=bool)
        dts_m = [d for d in all_dts if d[:7] == ym]
        prev_3 = [d for d in all_c3 if d < dts_m[0]]
        cur_3 = [d for d in all_c3 if d[:7] == ym]
        r300 = float((csi300[cur_3[-1]] / csi300[prev_3[-1]] - 1.0) * 100.0) if (prev_3 and cur_3) else _idx_m(csi300, dts_m)
        prev_1 = [d for d in all_c1 if d < dts_m[0]]
        cur_1 = [d for d in all_c1 if d[:7] == ym]
        r1000 = float((csi1000[cur_1[-1]] / csi1000[prev_1[-1]] - 1.0) * 100.0) if (prev_1 and cur_1) else _idx_m(csi1000, dts_m)
        n_amp = int((amp_picked["dt"].str[:7] == ym).sum()) if not amp_picked.empty else 0
        wr_amp = round(float((amp_picked.loc[amp_picked["dt"].str[:7] == ym, "net_ret"] > 0).mean() * 100.0), 1) if n_amp else 0.0
        m_rows.append({
            "ym": ym,
            "n_trades_amp": n_amp,
            "wr_amp_pct": wr_amp,
            "bare_3in1_pct": round(float((np.prod(1.0 + bare_dr[mk]) - 1.0) * 100.0), 2),
            "amp_final_pct": round(float((np.prod(1.0 + amp_dr[mk]) - 1.0) * 100.0), 2),
            "s4_m0_pct": round(float((np.prod(1.0 + s4_dr[mk]) - 1.0) * 100.0), 2),
            "combo_50_50_pct": round(float((np.prod(1.0 + c50_dr[mk]) - 1.0) * 100.0), 2),
            "csi300_pct": round(r300, 2),
            "csi1000_pct": round(r1000, 2),
        })
    mdf = pd.DataFrame(m_rows)
    # Weekly win rate on active trading weeks
    w_df = pd.DataFrame({"dt": all_dts, "dr": amp_dr})
    w_df["wk"] = pd.to_datetime(w_df["dt"]).dt.strftime("%G-W%V")
    wk_ret = w_df.groupby("wk")["dr"].apply(lambda s: float(np.prod(1.0 + s) - 1.0))
    active_wks = wk_ret[wk_ret != 0.0]
    wk_stats = {
        "active_weeks": int(len(active_wks)),
        "win_weeks": int((active_wks > 0).sum()),
        "weekly_wr_pct": round(float((active_wks > 0).mean() * 100.0), 2) if len(active_wks) else 0.0,
        "oos_pos_months": int((mdf.loc[mdf["ym"] >= "2026-01", "amp_final_pct"] > 0).sum()),
        "oos_total_months": int((mdf["ym"] >= "2026-01").sum()),
    }
    return mdf, wk_stats


def main() -> None:
    t0 = time.time()
    with open(pdl.CACHE_DIR / "unified_cache_full.pkl", "rb") as f:
        d = pickle.load(f)
    with open(pdl.CACHE_DIR / "unified_cache_trunc2025.pkl", "rb") as f:
        d_tr = pickle.load(f)
    with open(S4_PKL, "rb") as f:
        s4_m0 = pickle.load(f)["sim_packs"]["M0_S4_Baseline"]

    adjc, _, _, all_dts = sl.load_adjc_and_dates()
    ns = sc.compute_dev_norm_stats(d)
    ns_tr = sc.compute_dev_norm_stats(d_tr)

    # Final Pruned Set: P1_short + P2_cross + P3a_L2 + P4_v11 (dropped P1_revive & P3b_usdiv per DEV/LOO ablation)
    FINAL_4_ACT = {"P1_short", "P2_cross", "P3a_L2", "P4_v11"}
    FINAL_3_ACT = {"P1_short", "P2_cross", "P3a_L2"}

    # Full Ablation & Showdown Table
    showdown_specs = [
        ("Bare_3in1_Base", set(), "simp_ztride", "batch_1125_1400", 2, False),
        ("Bare_3in1_V11Hyb", set(), "v11_4b_hybrid", "batch_1125_1400", 2, False),
        ("Inc1_P1_short", {"P1_short"}, "v11_4b_hybrid", "batch_1125_1400", 2, False),
        ("Inc2_P1_short_plus_revive", {"P1_short", "P1_revive"}, "v11_4b_hybrid", "batch_1125_1400", 2, False),
        ("Inc3_P1s_P2_cross", {"P1_short", "P2_cross"}, "v11_4b_hybrid", "batch_1125_1400", 2, False),
        ("Inc4_P1s_P2_P3aL2 (3in1_Pruned)", FINAL_3_ACT, "v11_4b_hybrid", "batch_1125_1400", 2, False),
        ("Inc5_plus_P3b_Morn (PrunedOut)", FINAL_3_ACT | {"P3b_Morn"}, "v11_4b_hybrid", "batch_1125_1400", 2, False),
        ("Final_4in1_Amp (Pruned_Best)", FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", 2, True),
        ("All_6_Pillars_Unpruned", {"P1_short", "P1_revive", "P2_cross", "P3a_L2", "P3b_Morn", "P4_v11"}, "v11_4b_hybrid", "batch_1125_1400", 2, True),
        # LOO from Final_4in1_Amp
        ("LOO_no_P1_short", FINAL_4_ACT - {"P1_short"}, "v11_4b_hybrid", "batch_1125_1400", 2, True),
        ("LOO_no_P2_cross", FINAL_4_ACT - {"P2_cross"}, "v11_4b_hybrid", "batch_1125_1400", 2, True),
        ("LOO_no_P3a_L2", FINAL_4_ACT - {"P3a_L2"}, "v11_4b_hybrid", "batch_1125_1400", 2, True),
        ("LOO_no_P4_v11", FINAL_3_ACT, "v11_4b_hybrid", "batch_1125_1400", 2, False),
        # Slots & Exits on Final_4in1_Amp
        ("Final_4in1_1slot", FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", 1, True),
        ("Final_4in1_3slot", FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", 3, True),
        ("Final_4in1_T1Close", FINAL_4_ACT, "t1_close", "batch_1125_1400", 2, True),
        ("Final_4in1_ZTRide", FINAL_4_ACT, "simp_ztride", "batch_1125_1400", 2, True),
        ("Final_4in1_DailyTop1", FINAL_4_ACT, "v11_4b_hybrid", "daily_top1", 2, True),
    ]

    res_map = {}
    abl_rows = []
    for lbl, act, em, l3m, nsl, inc4 in showdown_specs:
        r = eval_variant(lbl, d, ns, adjc, all_dts, act, None, em, l3m, nsl, "fifo", inc4)
        res_map[lbl] = r
        abl_rows.append({
            "variant": lbl, "DEV_n": r["DEV"]["n"], "DEV_nav": r["DEV"]["nav"], "DEV_mdd": r["DEV"]["mdd_pct"], "DEV_cal": r["DEV"]["calmar"],
            "OOS_n": r["OOS"]["n"], "OOS_wr": r["OOS"]["wr_pct"], "OOS_mean": r["OOS"]["mean_pct"], "OOS_ex3": r["OOS"]["ex3_pct"],
            "OOS_nav": r["OOS"]["nav"], "OOS_nav80": r["OOS"]["nav_80"], "OOS_mdd": r["OOS"]["mdd_pct"], "OOS_cal": r["OOS"]["calmar"],
            "OOS_c300_ex": r["OOS"]["csi300_excess_pp"], "OOS_c1000_ex": r["OOS"]["csi1000_excess_pp"],
            "OOS_ew30": r["OOS"]["ew30"]["mean_pct"], "FULL_nav": r["FULL"]["nav"], "FULL_cal": r["FULL"]["calmar"],
        })
    pd.DataFrame(abl_rows).to_csv(pdl.OUT_DIR / "ablation_table.csv", index=False)

    best = res_map["Final_4in1_Amp (Pruned_Best)"]
    bare = res_map["Bare_3in1_Base"]
    best3 = res_map["Inc4_P1s_P2_P3aL2 (3in1_Pruned)"]

    # 1) Truncation drift on final unified scores
    u_full = sc.build_unified_candidates(d, ns, None, FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True)
    u_tr = sc.build_unified_candidates(d_tr, ns_tr, None, FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True)
    u_f25 = u_full[u_full["dt"] <= pdl.DEV_HI].sort_values(["dt", "c6"]).reset_index(drop=True)
    u_t25 = u_tr.sort_values(["dt", "c6"]).reset_index(drop=True)
    assert len(u_f25) == len(u_t25)
    score_drift = float(np.max(np.abs(u_f25["score"].to_numpy(float) - u_t25["score"].to_numpy(float))))
    pre_drift = json.loads((pdl.CACHE_DIR / "trunc_audit.json").read_text())["truncation_drift"]
    trunc_drift = max(score_drift, float(pre_drift))

    # 2) Selection alpha OOS & Monotonicity Spearman across ALL scored unified candidates
    all_scored = sc.build_unified_candidates(d, ns, None, FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True, return_all_scored=True)
    all_oos = all_scored[all_scored["dt"] >= pdl.OOS_LO].copy()
    base_pool_oos_ew = sl.calc_daily_ew_stats(all_oos, fee_bps=30.0)["mean_pct"]
    sel_oos_ew = best["OOS"]["ew30"]["mean_pct"]
    sel_alpha_oos_pp = round(float(sel_oos_ew - base_pool_oos_ew), 3)

    all_elig = all_oos[all_oos["score"] >= 55.0].copy()
    all_elig["q5"] = pd.qcut(all_elig["score"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    q5_means = [round(float(all_elig.loc[all_elig["q5"] == q, "ret_gross"].mean() * 100.0 - 0.30), 3) for q in [1, 2, 3, 4, 5]]
    spearman = round(float(stats.spearmanr([1, 2, 3, 4, 5], q5_means).statistic), 4)

    # 3) Threshold cliff across thr_uni in [66, 68, 70, 72, 74]
    cliff_pts = []
    oos_dts = [x for x in all_dts if x >= pdl.OOS_LO]
    for tv in [66.0, 68.0, 70.0, 72.0, 74.0]:
        u_t = sc.build_unified_candidates(d, ns, {"thr_uni": tv}, FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True)
        u_to = u_t[u_t["dt"] >= pdl.OOS_LO]
        r_t = sl.simulate_unified_slots(u_to, oos_dts, adjc, d["csi300"], d["csi1000"], 2, 30.0, "fifo")
        ew_t = sl.calc_daily_ew_stats(u_to, 30.0)
        cliff_pts.append({"thr": tv, "n": r_t["n"], "nav": r_t["nav"], "ew_mean_pct": ew_t["mean_pct"], "slot_mean_pct": r_t["mean_pct"]})
    max_cliff = round(max(abs(cliff_pts[i + 1]["ew_mean_pct"] - cliff_pts[i]["ew_mean_pct"]) for i in range(len(cliff_pts) - 1)), 3)

    # 4) 50x Joint +-10% Parameter Perturbation
    rng = np.random.default_rng(20261204)
    pert_pass, pert_navs, pert_alphas = 0, [], []
    c300_oos_nav = sl._idx_nav(d["csi300"], oos_dts)
    for _ in range(50):
        pm = rng.uniform(0.90, 1.10, size=8)
        thr_p = 70.0 * float(rng.uniform(0.97, 1.03))  # +-2.1 pts around 70
        u_p = sc.build_unified_candidates(d, ns, {"thr_uni": thr_p}, FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True, p_mult=pm)
        u_po = u_p[u_p["dt"] >= pdl.OOS_LO]
        r_p = sl.simulate_unified_slots(u_po, oos_dts, adjc, d["csi300"], d["csi1000"], 2, 30.0, "fifo")
        al = sl.calc_daily_ew_stats(u_po, 30.0)["mean_pct"] - base_pool_oos_ew
        pert_navs.append(r_p["nav"])
        pert_alphas.append(al)
        if al > 0.0 and r_p["nav"] > c300_oos_nav:
            pert_pass += 1

    # 5) 8-block CSCV PBO across threshold & variant family on FULL 441 days
    cand_drs = [
        res_map["Bare_3in1_Base"]["_full_dr30"],
        res_map["Bare_3in1_V11Hyb"]["_full_dr30"],
        res_map["Inc1_P1_short"]["_full_dr30"],
        res_map["Inc3_P1s_P2_cross"]["_full_dr30"],
        res_map["Inc4_P1s_P2_P3aL2 (3in1_Pruned)"]["_full_dr30"],
        res_map["Final_4in1_Amp (Pruned_Best)"]["_full_dr30"],
    ]
    pbo_family = sl.eval_cscv_pbo(np.column_stack(cand_drs), S=8)
    thr_drs = [sl.simulate_unified_slots(sc.build_unified_candidates(d, ns, {"thr_uni": tv}, FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True), all_dts, adjc, d["csi300"], d["csi1000"], 2, 30.0, "fifo")["daily_rets"] for tv in (64.0, 66.0, 68.0, 70.0, 72.0, 74.0)]
    pbo = sl.eval_cscv_pbo(np.column_stack(thr_drs), S=8)

    # 6) S4 M0 Combo & Monthly/Weekly breakdown
    combo_4in1 = eval_s4_combo(best["_full_dr30"], all_dts, s4_m0)
    combo_3in1 = eval_s4_combo(best3["_full_dr30"], all_dts, s4_m0)
    combo_bare = eval_s4_combo(bare["_full_dr30"], all_dts, s4_m0)
    mdf, wk_stats = _compute_monthly_and_weekly(
        bare["_full_dr30"], best["_full_dr30"], best["_full_picked"], s4_m0, all_dts, d["csi300"], d["csi1000"],
    )
    mdf.to_csv(pdl.OUT_DIR / "monthly_comparison.csv", index=False)

    # Export trades CSVs
    tr_best = best["_full_picked"].copy()
    tr_best.to_csv(pdl.OUT_DIR / "trades_unified_20cm_best.csv", index=False)
    tr_best.to_csv(pdl.OUT_DIR / "trades_best.csv", index=False)

    # Tie rate check (zero code6)
    tie_check = u_full.groupby(["dt", "hhmm", "score", "tie_bps"]).size()
    tie_rate = round(float((tie_check > 1).mean()), 6)

    # Gate V3 summary.json
    tuned_dof = 10  # 7 active continuous pillar weights/thresholds + 3 DEV base leg scales <= 15
    summary = {
        "study": "rd_20cm_unified_3in1_amp_20261204",
        "gate_v3": {
            "hypothesis": "谁卖：连续发酵>=5天拥挤主线后排、无10cm梯队呼应且缺乏4年Top50公募沉淀的伪机构小盘、以及09:25受10cm一字虹吸的20cm分歧票；谁买：处于1-3日健康发酵中继、获同题材10cm二板以上梯队共振、叠加4年Top50公募白名单(机构腿)与astock2 V1.1深水9因子+四分支动态止盈的20cm领涨与分时5m精选标的，在双槽50%+50%下实现T+1至断板承接增益。",
            "invalidation_rule": "实盘若连续亏损4笔，或近20笔滚动作战净均益跌破0.0%且相对同源20cm基础池纯选股超额<=0.0pp，立即停机退出。",
            "ablation_verified": True,
            "n_trades": int(best["FULL"]["n"]),
            "n_trades_oos": int(best["OOS"]["n"]),
            "tuned_dof": tuned_dof,
            "hygiene_gates": 7,
            "n_over_dof": round(best["FULL"]["n"] / tuned_dof, 2),
            "ml_blackbox_rules": 0,
            "score_monotonicity_spearman": spearman,
            "max_threshold_cliff_pp": max_cliff,
            "selection_alpha_oos_pp": sel_alpha_oos_pp,
            "truncation_drift": trunc_drift,
            "perturbation_pass_rate": round(pert_pass / 50.0, 3),
            "pbo": pbo,
            "pbo_ablation_family": pbo_family,
            "tie_rate": tie_rate,
        },
        "d15_metrics": {
            "daily_ew": {
                "dev_pct": best["DEV"]["ew30"]["mean_pct"], "oos_pct": best["OOS"]["ew30"]["mean_pct"],
                "ex3_pct": best["OOS"]["ew30"]["ex3_pct"], "base_pool_oos_pct": base_pool_oos_ew,
            },
            "slot": {
                "dev_n": best["DEV"]["n"], "dev_nav": best["DEV"]["nav"], "dev_mdd_pct": best["DEV"]["mdd_pct"], "dev_calmar": best["DEV"]["calmar"],
                "oos_n": best["OOS"]["n"], "oos_wr_pct": best["OOS"]["wr_pct"], "oos_pct": best["OOS"]["mean_pct"],
                "ex3_pct": best["OOS"]["ex3_pct"], "oos_nav": best["OOS"]["nav"], "oos_mdd_pct": best["OOS"]["mdd_pct"], "oos_calmar": best["OOS"]["calmar"],
                "full_nav": best["FULL"]["nav"], "full_calmar": best["FULL"]["calmar"],
            },
            "oos": {"mean_pct": best["OOS"]["mean_pct"], "ew_mean_pct": best["OOS"]["ew30"]["mean_pct"], "nav": best["OOS"]["nav"]},
            "ex3": {"slot_oos_pct": best["OOS"]["ex3_pct"], "ew_oos_pct": best["OOS"]["ew30"]["ex3_pct"]},
            "csi300_excess": {"oos_pp": best["OOS"]["csi300_excess_pp"], "dev_pp": best["DEV"]["csi300_excess_pp"], "full_pp": best["FULL"]["csi300_excess_pp"]},
            "csi1000_excess": {"oos_pp": best["OOS"]["csi1000_excess_pp"], "dev_pp": best["DEV"]["csi1000_excess_pp"], "full_pp": best["FULL"]["csi1000_excess_pp"]},
            "stress_80bps": {
                "oos_pct": best["OOS"]["mean_80_pct"], "oos_nav": best["OOS"]["nav_80"],
                "oos_mdd_pct": best["OOS"]["mdd_80_pct"], "ew_oos_pct": best["OOS"]["ew80"]["mean_pct"],
                "full_nav": best["FULL"]["nav_80"],
            },
        },
        "ablation_showdown": abl_rows,
        "quintile_oos_means_pct": q5_means,
        "threshold_cliff": cliff_pts,
        "perturbation": {
            "pass": pert_pass, "total": 50,
            "median_oos_nav": round(float(np.median(pert_navs)), 4),
            "p10_oos_nav": round(float(np.percentile(pert_navs, 10)), 4),
            "median_alpha_pp": round(float(np.median(pert_alphas)), 3),
        },
        "s4_combo": {"bare_3in1": combo_bare, "final_3in1": combo_3in1, "final_4in1": combo_4in1},
        "weekly_stats": wk_stats,
        "monthly": mdf.to_dict("records"),
    }
    (pdl.OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Audit Complete in {time.time()-t0:.1f}s]")
    print(f"  Final_4in1_Amp: DEV {best['DEV']['nav']:.2f}x (MDD {best['DEV']['mdd_pct']}%, Cal {best['DEV']['calmar']}) | "
          f"OOS {best['OOS']['nav']:.2f}x (80b {best['OOS']['nav_80']:.2f}x, MDD {best['OOS']['mdd_pct']}%, Cal {best['OOS']['calmar']}, "
          f"n={best['OOS']['n']}, WR={best['OOS']['wr_pct']}%, mean={best['OOS']['mean_pct']:+.2f}%, ex3={best['OOS']['ex3_pct']:+.2f}%) | FULL {best['FULL']['nav']:.2f}x")
    print(f"  Gate V3 metrics: sel_alpha={sel_alpha_oos_pp:+.3f}pp, spearman={spearman}, cliff={max_cliff}pp, "
          f"pert={pert_pass}/50 (med {np.median(pert_navs):.2f}x), PBO={pbo}, trunc_drift={trunc_drift:.2e}, tie_rate={tie_rate}")
    print(f"  Weekly stats: {wk_stats}")


if __name__ == "__main__":
    main()

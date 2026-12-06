#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_blind_oos_and_gate.py — One-shot 2026 BLIND OOS unboxing, ablation_v2, 50x perturbation & CSCV PBO."""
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
BASE_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_20cm_unified_3in1_amp_20261204")
for _p in (str(OUT_DIR), str(BASE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers as sc_base  # noqa: E402
import _u31_scorers_v2 as sc2  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402
import _v2_pit_lib as v2p  # noqa: E402


def eval_v2_variant(
    label: str,
    d: dict[str, Any],
    ns: dict[str, tuple[float, float]],
    adjc: dict[tuple[str, str], float],
    all_dts: list[str],
    active_v2: set[str],
    cfg: dict[str, float] | None = None,
    exit_mode: str = "v11_4b_hybrid",
    l3_mode: str = "batch_1125_1400",
    n_slots: int = 2,
) -> dict[str, Any]:
    uni = sc2.build_v2_candidates(d, ns, cfg=cfg, active_v2=active_v2, exit_mode=exit_mode, l3_select_mode=l3_mode)
    res: dict[str, Any] = {"label": label}
    for ep, lo, hi in [("DEV", pdl.DEV_LO, pdl.DEV_HI), ("OOS", pdl.OOS_LO, pdl.OOS_HI), ("FULL", pdl.DEV_LO, pdl.OOS_HI)]:
        cal = [x for x in all_dts if lo <= x <= hi]
        sub = uni[(uni["dt"] >= lo) & (uni["dt"] <= hi)].copy()
        r30 = sl.simulate_unified_slots(sub, cal, adjc, d["csi300"], d["csi1000"], n_slots=n_slots, fee_bps=30.0, mode="fifo")
        r80 = sl.simulate_unified_slots(sub, cal, adjc, d["csi300"], d["csi1000"], n_slots=n_slots, fee_bps=80.0, mode="fifo")
        ew30 = sl.calc_daily_ew_stats(sub, fee_bps=30.0)
        ew80 = sl.calc_daily_ew_stats(sub, fee_bps=80.0)
        res[ep] = {
            "n": r30["n"], "wr_pct": r30["wr_pct"], "mean_pct": r30["mean_pct"], "ex3_pct": r30["ex3_pct"], "pf": r30["pf"],
            "nav": r30["nav"], "mdd_pct": r30["mdd_pct"], "calmar": r30["calmar"], "cagr_pct": r30["cagr_pct"],
            "nav_80": r80["nav"], "mean_80_pct": r80["mean_pct"], "mdd_80_pct": r80["mdd_pct"],
            "csi300_excess_pp": r30["csi300_excess_pp"], "csi1000_excess_pp": r30["csi1000_excess_pp"],
            "ew30": ew30, "ew80": ew80, "leg_counts": r30["leg_counts"],
        }
        if ep == "FULL":
            res["_full_dr30"] = r30["daily_rets"]
            res["_full_picked"] = r30["picked_df"]
            res["_full_cands"] = uni
    return res


def main() -> None:
    t0 = time.time()
    with open(v2p.CACHE_DIR / "v2_cache_full.pkl", "rb") as f:
        d = pickle.load(f)
    with open(v2p.CACHE_DIR / "v2_cache_trunc2025.pkl", "rb") as f:
        d_tr = pickle.load(f)
    adjc, _, _, all_dts = sl.load_adjc_and_dates()
    ns = sc_base.compute_dev_norm_stats(d)
    ns_tr = sc_base.compute_dev_norm_stats(d_tr)
    V2_ACT = sc2.V2_FINAL_ACT

    specs = [
        ("Base_4in1", set(), "v11_4b_hybrid", "batch_1125_1400", 2),
        ("Inc1_A1_mr_raw(L2+L3)", {"A1_mr"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("Inc2_A1_L2_bnd", {"A1_L2_bnd"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("Inc3_A2_dist", {"A2_dist"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("Inc4_A2_nd(L2+L3)", {"A2_nd"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("Inc5_A3_light_raw", {"A3_light"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("Inc6_A4_fake", {"A4_fake"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("Inc7_A2dist_plus_A4fake", {"A2_dist", "A4_fake"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("Inc8_A2both_plus_A4fake", {"A2_dist", "A2_nd", "A4_fake"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("V2_Final (DEV_Frozen)", V2_ACT, "v11_4b_hybrid", "batch_1125_1400", 2),
        # LOO from V2_Final
        ("LOO_no_A1_L2_bnd", V2_ACT - {"A1_L2_bnd"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("LOO_no_A2_dist", V2_ACT - {"A2_dist"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("LOO_no_A2_nd", V2_ACT - {"A2_nd"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        ("LOO_no_A4_fake", V2_ACT - {"A4_fake"}, "v11_4b_hybrid", "batch_1125_1400", 2),
        # Slot / Exit variants on V2_Final & Base_4in1
        ("Base_4in1_3slot", set(), "v11_4b_hybrid", "batch_1125_1400", 3),
        ("V2_Final_1slot", V2_ACT, "v11_4b_hybrid", "batch_1125_1400", 1),
        ("V2_Final_3slot", V2_ACT, "v11_4b_hybrid", "batch_1125_1400", 3),
        ("V2_Final_T1Close", V2_ACT, "t1_close", "batch_1125_1400", 2),
        ("V2_Final_ZTRide", V2_ACT, "simp_ztride", "batch_1125_1400", 2),
        ("V2_Final_DailyTop1", V2_ACT, "v11_4b_hybrid", "daily_top1", 2),
    ]

    res_map: dict[str, Any] = {}
    abl_rows = []
    for lbl, act, em, l3m, nsl in specs:
        r = eval_v2_variant(lbl, d, ns, adjc, all_dts, act, None, em, l3m, nsl)
        res_map[lbl] = r
        abl_rows.append({
            "variant": lbl,
            "DEV_n": r["DEV"]["n"], "DEV_wr": r["DEV"]["wr_pct"], "DEV_mean": r["DEV"]["mean_pct"],
            "DEV_nav": r["DEV"]["nav"], "DEV_mdd": r["DEV"]["mdd_pct"], "DEV_cal": r["DEV"]["calmar"],
            "OOS_n": r["OOS"]["n"], "OOS_wr": r["OOS"]["wr_pct"], "OOS_mean": r["OOS"]["mean_pct"], "OOS_ex3": r["OOS"]["ex3_pct"],
            "OOS_nav": r["OOS"]["nav"], "OOS_nav80": r["OOS"]["nav_80"], "OOS_mdd": r["OOS"]["mdd_pct"], "OOS_cal": r["OOS"]["calmar"],
            "OOS_c300_ex": r["OOS"]["csi300_excess_pp"], "OOS_c1000_ex": r["OOS"]["csi1000_excess_pp"],
            "OOS_ew30": r["OOS"]["ew30"]["mean_pct"], "FULL_nav": r["FULL"]["nav"], "FULL_nav80": r["FULL"]["nav_80"],
            "FULL_mdd": r["FULL"]["mdd_pct"], "FULL_cal": r["FULL"]["calmar"],
        })
    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(v2p.OUT_DIR / "ablation_v2.csv", index=False)
    print("\n=== FULL DEV -> BLIND OOS ABLATION & MATRIX ===")
    print(df_abl[["variant", "DEV_nav", "DEV_mdd", "DEV_cal", "OOS_n", "OOS_wr", "OOS_mean", "OOS_ex3", "OOS_nav", "OOS_nav80", "OOS_mdd", "OOS_cal", "FULL_nav"]].to_string(index=False))

    best = res_map["V2_Final (DEV_Frozen)"]
    base = res_map["Base_4in1"]

    # 1) Truncation drift on final unified scores
    u_full = sc2.build_v2_candidates(d, ns, None, V2_ACT, "v11_4b_hybrid", "batch_1125_1400")
    u_tr = sc2.build_v2_candidates(d_tr, ns_tr, None, V2_ACT, "v11_4b_hybrid", "batch_1125_1400")
    u_f25 = u_full[u_full["dt"] <= pdl.DEV_HI].sort_values(["dt", "c6"]).reset_index(drop=True)
    u_t25 = u_tr.sort_values(["dt", "c6"]).reset_index(drop=True)
    assert len(u_f25) == len(u_t25)
    sc_drift = float(np.max(np.abs(u_f25["score"].to_numpy(float) - u_t25["score"].to_numpy(float))))
    pre_drift = json.loads((v2p.CACHE_DIR / "trunc_audit_v2.json").read_text())["v2_enrich_trunc_drift"]
    trunc_drift = max(sc_drift, float(pre_drift))

    # 2) Selection alpha OOS & Spearman monotonicity
    all_sc = sc2.build_v2_candidates(d, ns, None, V2_ACT, "v11_4b_hybrid", "batch_1125_1400", return_all_scored=True)
    all_oos = all_sc[all_sc["dt"] >= pdl.OOS_LO].copy()
    base_pool_oos_ew = sl.calc_daily_ew_stats(all_oos, 30.0)["mean_pct"]
    sel_alpha_oos_pp = round(float(best["OOS"]["ew30"]["mean_pct"] - base_pool_oos_ew), 3)
    all_elig = all_oos[all_oos["score"] >= 55.0].copy()
    all_elig["q5"] = pd.qcut(all_elig["score"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    q5_means = [round(float(all_elig.loc[all_elig["q5"] == q, "ret_gross"].mean() * 100.0 - 0.30), 3) for q in [1, 2, 3, 4, 5]]
    spearman = round(float(stats.spearmanr([1, 2, 3, 4, 5], q5_means).statistic), 4)

    # 3) Threshold cliff 66..74
    oos_dts = [x for x in all_dts if x >= pdl.OOS_LO]
    cliff_pts = []
    for tv in [66.0, 68.0, 70.0, 72.0, 74.0]:
        u_t = sc2.build_v2_candidates(d, ns, {"thr_uni": tv}, V2_ACT, "v11_4b_hybrid", "batch_1125_1400")
        u_to = u_t[u_t["dt"] >= pdl.OOS_LO]
        r_t = sl.simulate_unified_slots(u_to, oos_dts, adjc, d["csi300"], d["csi1000"], 2, 30.0, "fifo")
        ew_t = sl.calc_daily_ew_stats(u_to, 30.0)
        cliff_pts.append({"thr": tv, "n": r_t["n"], "nav": r_t["nav"], "mdd_pct": r_t["mdd_pct"], "ew_mean_pct": ew_t["mean_pct"], "slot_mean_pct": r_t["mean_pct"]})
    max_cliff = round(max(abs(cliff_pts[i + 1]["ew_mean_pct"] - cliff_pts[i]["ew_mean_pct"]) for i in range(len(cliff_pts) - 1)), 3)

    # 4) 50x Joint +-10% Parameter Perturbation (all 14 p_mult + v2_mult + thr)
    rng = np.random.default_rng(20261204)
    pert_pass, pert_navs, pert_mdds, pert_alphas = 0, [], [], []
    c300_oos_nav = sl._idx_nav(d["csi300"], oos_dts)
    for _ in range(50):
        pm = rng.uniform(0.90, 1.10, size=8)
        vm = rng.uniform(0.90, 1.10, size=6)
        thr_p = 70.0 * float(rng.uniform(0.97, 1.03))
        u_p = sc2.build_v2_candidates(d, ns, {"thr_uni": thr_p}, V2_ACT, "v11_4b_hybrid", "batch_1125_1400", p_mult=pm, v2_mult=vm)
        u_po = u_p[u_p["dt"] >= pdl.OOS_LO]
        r_p = sl.simulate_unified_slots(u_po, oos_dts, adjc, d["csi300"], d["csi1000"], 2, 30.0, "fifo")
        al = sl.calc_daily_ew_stats(u_po, 30.0)["mean_pct"] - base_pool_oos_ew
        pert_navs.append(r_p["nav"]); pert_mdds.append(r_p["mdd_pct"]); pert_alphas.append(al)
        if al > 0.0 and r_p["nav"] > c300_oos_nav:
            pert_pass += 1

    # 5) 8-block CSCV PBO
    fam_drs = [
        res_map["Base_4in1"]["_full_dr30"],
        res_map["Inc2_A1_L2_bnd"]["_full_dr30"],
        res_map["Inc3_A2_dist"]["_full_dr30"],
        res_map["Inc4_A2_nd(L2+L3)"]["_full_dr30"],
        res_map["Inc6_A4_fake"]["_full_dr30"],
        res_map["V2_Final (DEV_Frozen)"]["_full_dr30"],
    ]
    pbo_family = sl.eval_cscv_pbo(np.column_stack(fam_drs), S=8)
    thr_drs = [sl.simulate_unified_slots(sc2.build_v2_candidates(d, ns, {"thr_uni": tv}, V2_ACT, "v11_4b_hybrid", "batch_1125_1400"), all_dts, adjc, d["csi300"], d["csi1000"], 2, 30.0, "fifo")["daily_rets"] for tv in (64.0, 66.0, 68.0, 70.0, 72.0, 74.0)]
    pbo = sl.eval_cscv_pbo(np.column_stack(thr_drs), S=8)

    # 6) Tie check & exports
    tie_rate = round(float((u_full.groupby(["dt", "hhmm", "score", "tie_bps"]).size() > 1).mean()), 6)
    tr_best = best["_full_picked"].copy()
    tr_best.to_csv(v2p.OUT_DIR / "trades_v2_best.csv", index=False)
    tr_best.to_csv(v2p.OUT_DIR / "trades_best.csv", index=False)

    # Worst 5 OOS trades comparison
    print("\n[V2_Final OOS Worst 5 Trades]:")
    print(tr_best[tr_best["dt"] >= pdl.OOS_LO].sort_values("net_ret").head(5).to_string(index=False))

    with open(v2p.CACHE_DIR / "step2_v2_results.pkl", "wb") as f:
        pickle.dump({
            "res_map": res_map, "abl_rows": abl_rows, "trunc_drift": trunc_drift,
            "base_pool_oos_ew": base_pool_oos_ew, "sel_alpha_oos_pp": sel_alpha_oos_pp,
            "q5_means": q5_means, "spearman": spearman, "cliff_pts": cliff_pts, "max_cliff": max_cliff,
            "pert": {"pass": pert_pass, "total": 50, "med_nav": float(np.median(pert_navs)), "p10_nav": float(np.percentile(pert_navs, 10)), "med_mdd": float(np.median(pert_mdds)), "med_alpha": float(np.median(pert_alphas))},
            "pbo": pbo, "pbo_family": pbo_family, "tie_rate": tie_rate,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\n[Step2 DONE in {time.time()-t0:.1f}s] V2_Final OOS={best['OOS']['nav']:.2f}x (80b {best['OOS']['nav_80']:.2f}x, MDD {best['OOS']['mdd_pct']}%, Cal {best['OOS']['calmar']}) | Base OOS={base['OOS']['nav']:.2f}x (MDD {base['OOS']['mdd_pct']}%) | drift={trunc_drift:.2e}, pert={pert_pass}/50, pbo={pbo}, spearman={spearman}, cliff={max_cliff}pp", flush=True)


if __name__ == "__main__":
    main()

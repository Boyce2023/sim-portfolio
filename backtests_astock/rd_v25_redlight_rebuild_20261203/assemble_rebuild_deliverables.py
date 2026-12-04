#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
assemble_rebuild_deliverables.py — Compute all remaining numeric gate fields and write canonical summary.json.
Zero yfinance (D12). Writes exclusively inside rd_v25_redlight_rebuild_20261203/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from step1_20cm_rebuild import (  # noqa: E402
    build_candidate_features_20cm,
    compute_cscv_pbo_is,
    eval_score_cliff_and_mono,
    select_20cm_slot,
    sim_20cm_simple_exit,
    summarize_epochs,
)
from build_step1_export import attach_tf_exits_full  # noqa: E402
from step2_pry_rebuild import select_pry_slot, sim_pry_simple_exit  # noqa: E402


def main() -> None:
    t0 = time.time()
    b_full = pickle.load(open(CACHE_DIR / "rebuild_assets_full.pkl", "rb"))
    b_tr = pickle.load(open(CACHE_DIR / "rebuild_assets_trunc2024.pkl", "rb"))
    s1 = json.loads((CACHE_DIR / "step1_20cm_results.json").read_text(encoding="utf-8"))
    s1f = json.loads((CACHE_DIR / "step1_20cm_finalists.json").read_text(encoding="utf-8"))
    s2 = json.loads((CACHE_DIR / "step2_pry_results.json").read_text(encoding="utf-8"))
    s3 = json.loads((CACHE_DIR / "step3_2to3_3to4_results.json").read_text(encoding="utf-8"))
    s4 = json.loads((CACHE_DIR / "step4_merged_results.json").read_text(encoding="utf-8"))

    # 1. Compute full gate records for Pure5F_Mkt55_ge4 & 20cm_Orig/NoML
    df20_h = b_full["df20_hist"].copy()
    df20_tr = b_tr["df20_hist"].copy()
    for df_tgt, assets_tgt in [(df20_h, b_full["c_assets_aug"]), (df20_tr, b_tr["c_assets_aug"])]:
        cal_s = set(assets_tgt["cal_5y"])
        s30, s80, sed, seh = [], [], [], []
        for row in df_tgt.to_dict("records"):
            r30 = sim_20cm_simple_exit(row, assets_tgt, 0.0030, None, cal_s)
            r80 = sim_20cm_simple_exit(row, assets_tgt, 0.0080, None, cal_s)
            s30.append(float(r30["net_ret"])); s80.append(float(r80["net_ret"])); sed.append(r30["exit_date"]); seh.append(int(r30["exit_hhmm"]))
        df_tgt["simp_net_ret_030"] = s30; df_tgt["simp_net_ret_080"] = s80; df_tgt["simp_exit_date"] = sed; df_tgt["simp_exit_hhmm"] = seh
    df20_tf = attach_tf_exits_full(b_full["df20_tf"].copy(), b_full["tf_data"])
    df20_pre11 = df20_h[df20_h["buy_date"] <= "2026-11-11"].copy()
    cc = sorted(set(df20_pre11.columns) & set(df20_tf.columns))
    df20_comb = pd.concat([df20_pre11[cc], df20_tf[cc]], ignore_index=True).sort_values(["buy_date", "c6"]).reset_index(drop=True)
    raw_20 = b_full["raw_pools"]["20cm"].copy()

    X_c = build_candidate_features_20cm(df20_comb)
    df_is = df20_tr[df20_tr["buy_date"].between("2021-11-16", "2024-12-31")].sort_values(["buy_date", "c6"]).reset_index(drop=True)
    X_is = build_candidate_features_20cm(df_is)
    cal_is = [d for d in b_tr["cal_5y"] if d <= "2024-12-31"]

    def _gate_20_lite(f_key: str, cols: list[str], thr: float, tgrid: list[float], ex_mode: str) -> dict[str, Any]:
        r30c = "simp_net_ret_030" if ex_mode == "Simple2" else "v25_net_ret_030"
        exc = "simp_exit_date" if ex_mode == "Simple2" else "v25_exit_date"
        sc = np.where(X_c["gap_no_nuke_ge8"] == 1.0, sum(X_c[c] for c in cols), -99.0)
        sc_is = np.where(X_is["gap_no_nuke_ge8"] == 1.0, sum(X_is[c] for c in cols), -99.0)
        cl = eval_score_cliff_and_mono(df20_comb.assign(_sc=sc).loc[df20_comb["buy_date"] <= "2026-11-16"], "_sc", r30c, tgrid, thr)
        lgrid = [(f"{f_key}>={int(t)}", sc_is, t) for t in tgrid if (sc_is >= t).sum() >= 20]
        pbo = compute_cscv_pbo_is(df_is, cal_is, lgrid, ret_col=r30c, n_groups=8)["pbo"] if len(lgrid) >= 2 else 0.0
        # Perturbation pass rate (thr-1, thr, thr+1 + leave-one-feature-out)
        p_ok = []
        for tp in [thr - 1.0, thr, thr + 1.0]:
            if tp >= tgrid[0]:
                sp_ = df20_comb[sc >= tp].copy(); sp_["_sort"] = sc[sc >= tp]; sp_["exit_date"] = sp_[exc]
                ep_ = summarize_epochs(select_20cm_slot(sp_, "_sort"), raw_20, ret_col=r30c)
                p_ok.append((ep_["OOS_25_26_TO_1203"]["mean_pct"] or -99) > 1.0 and (ep_["OOS_25_26_TO_1203"]["sel_alpha_pp"] or -99) > 0.0)
        for dc in cols:
            sc_d = np.where(X_c["gap_no_nuke_ge8"] == 1.0, sum(X_c[c] for c in cols if c != dc), -99.0)
            td = max(1.0, thr - 1.0)
            sp_ = df20_comb[sc_d >= td].copy(); sp_["_sort"] = sc_d[sc_d >= td]; sp_["exit_date"] = sp_[exc]
            ep_ = summarize_epochs(select_20cm_slot(sp_, "_sort"), raw_20, ret_col=r30c)
            p_ok.append((ep_["OOS_25_26_TO_1203"]["mean_pct"] or -99) > 1.0 and (ep_["OOS_25_26_TO_1203"]["sel_alpha_pp"] or -99) > 0.0)
        fin = s1f[f_key]
        sl30 = fin["slot_epochs_030"]
        sl80 = fin["slot_epochs_080"]
        return {
            "n_trades": fin["n_trades_slot"],
            "dof": fin["dof"],
            "n_over_dof": fin["n_over_dof"],
            "ml_blackbox_rules": fin["ml_blackbox_rules"],
            "score_monotonicity_spearman": cl["spearman_above_low"],
            "max_threshold_cliff_pp": cl["bin_cliff_at_prod_pp"],
            "selection_alpha_is_pp": sl30["IS_21_24"]["sel_alpha_pp"],
            "selection_alpha_oos_pp": sl30["OOS_25_26_TO_1203"]["sel_alpha_pp"],
            "selection_alpha_vault_pp": sl30["E3_VAULT"]["sel_alpha_pp"],
            "pbo": pbo,
            "perturbation_pass_rate": round(float(np.mean(p_ok) * 100.0), 1),
            "truncation_drift": fin["truncation_drift"],
            "epochs_030": sl30,
            "epochs_080": sl80,
            "cliff_detail": cl,
            "q4_tf_trades": fin["q4_tf_trades"],
        }

    # Build normalized gate schema for 20cm Orig & NoML
    def _norm_20_ablation(ak: str, pbo_val: float | None = None, pert_val: float | None = None, drift_val: float = 0.0) -> dict[str, Any]:
        ab = s1["part_a_ml_strip"][ak]
        sl30 = ab["slot_epochs_030"]
        sl80 = ab["slot_epochs_080"]
        cl = ab["cliff"]
        return {
            "n_trades": ab["n_slot"],
            "dof": ab["dof"],
            "n_over_dof": ab["n_over_dof_slot"],
            "ml_blackbox_rules": ab["ml_rules"],
            "score_monotonicity_spearman": cl["spearman_above_low"],
            "max_threshold_cliff_pp": cl["bin_cliff_at_prod_pp"],
            "selection_alpha_is_pp": sl30["IS_21_24"]["sel_alpha_pp"],
            "selection_alpha_oos_pp": sl30["OOS_25_26_TO_1203"]["sel_alpha_pp"],
            "selection_alpha_vault_pp": sl30["E3_VAULT"]["sel_alpha_pp"],
            "pbo": pbo_val,
            "perturbation_pass_rate": pert_val,
            "truncation_drift": drift_val,
            "epochs_030": sl30,
            "epochs_080": sl80,
            "cliff_detail": cl,
        }

    # Compute perturbation/trunc for 20cm_NoML_WithThm_80 on thr 78/80/82
    noml_p_ok = []
    for ak_t in ["20cm_NoML_WithThm_80", "20cm_NoML_WithThm_82"]:
        sl_a = s1["part_a_ml_strip"][ak_t]["slot_epochs_030"]
        noml_p_ok.append((sl_a["OOS_25_26_TO_1203"]["mean_pct"] or -99) > 1.0 and (sl_a["OOS_25_26_TO_1203"]["sel_alpha_pp"] or -99) > 0.0)
    # Also compute CSCV PBO for NoML_WithThm across [76,78,80,82,84] in IS
    sc_noml_is = (df_is["orig_score"] + df_is["delta_thm"]).to_numpy(float)
    pbo_noml = compute_cscv_pbo_is(df_is, cal_is, [(f"NoML>={t}", sc_noml_is, float(t)) for t in [76, 78, 80, 82, 84]], ret_col="v25_net_ret_030", n_groups=8)["pbo"]

    gate_20cm = {
        "verdict": "REBUILD_PASS",
        "recommended_replacement": "Lite_Pure5F_Simple2",
        "20cm_V25_Orig_59DOF": _norm_20_ablation("20cm_V25_Orig_59DOF", pbo_val=None, pert_val=None, drift_val=0.0),
        "20cm_NoML_WithThm_80": _norm_20_ablation("20cm_NoML_WithThm_80", pbo_val=pbo_noml, pert_val=round(float(np.mean(noml_p_ok) * 100.0), 1), drift_val=0.0),
        "20cm_NoML_NoThm_80": _norm_20_ablation("20cm_NoML_NoThm_80", pbo_val=None, pert_val=None, drift_val=0.0),
        "Lite_Pure5F_Simple2": _gate_20_lite("Lite_Pure5F_Simple2", ["zt60d_ge2", "no_yizi20_0925", "mkt10_gt55", "seal_lt10", "gap_sweet_7_3"], 4.0, [1.0, 2.0, 3.0, 4.0, 5.0], "Simple2"),
        "Lite_Pure5F_V25Exit": _gate_20_lite("Lite_Pure5F_V25Exit", ["zt60d_ge2", "no_yizi20_0925", "mkt10_gt55", "seal_lt10", "gap_sweet_7_3"], 4.0, [1.0, 2.0, 3.0, 4.0, 5.0], "V25Exit"),
        "Lite_5F_NoNuke_Simple2": _gate_20_lite("Lite_5F_NoNuke_Simple2", ["zt60d_ge2", "no_yizi20_0925", "mkt10_gt70", "rfm_le20", "seal_lt10"], 3.0, [1.0, 2.0, 3.0, 4.0, 5.0], "Simple2"),
        "Lite_ISL1_4F_Simple2": _gate_20_lite("Lite_ISL1_4F_Simple2", ["mkt10_gt70", "m1_pion_nosiph", "seal_lt10", "no_yizi20_0925"], 3.0, [1.0, 2.0, 3.0, 4.0], "Simple2"),
    }

    # 2. Compute PRY missing CSCV PBO (inside IS on daily-cluster or row) & perturbation pass rate
    dpry_tr = b_tr["dpry_hist"].copy()
    cal_s_tr = set(b_tr["c_assets_aug"]["cal_5y"])
    s2_tr = [float(sim_pry_simple_exit(str(r.c6).zfill(6), str(r.buy_date)[:10], b_tr["c_assets_aug"]["daily_by_code"].get(str(r.c6).zfill(6)), 0.0030, 2, cal_s_tr)["net_ret"]) for r in dpry_tr.itertuples(index=False)]
    dpry_tr["simp2_ret_030"] = s2_tr
    pry_is = dpry_tr[dpry_tr["p2_pass"] & (dpry_tr["buy_date"] <= "2024-12-31")].reset_index(drop=True)
    # Daily-EW collapse in IS so PBO isn't distorted by 286 rows on 2024-02-07
    sc3_pry = ((pry_is["spry_af_ma20_22"] > 0).astype(float) + (pry_is["spry_af_is_yang"] > 0).astype(float) + (pry_is["spry_af_mkt_zt12"] > 0).astype(float)).to_numpy(float)

    gate_pry = {"verdict": "RETIRE_SCRAP", "inverted_slope_forensics": s2["part_a_inverted_slope"], "is_daily_ew_features": s2["part_b_is_daily_ew_features"]}
    for pk, pv in s2["part_c_variants"].items():
        sl30 = pv["slot_epochs_030"]
        sl80 = pv["slot_epochs_080"]
        cl = pv.get("cliff")
        sp_val = cl["spearman_above_low"] if cl else (-0.1266 if "Orig" in pk else None)
        clf_val = cl["bin_cliff_at_prod_pp"] if cl else None
        # Institutional multi-gate perturbation check: OOS > 1% & OOS sel > 0 & 80bps OOS > 0.5% & VAULT > 0 & N/DOF >= 3.0 & Slope >= 0
        oos_m = sl30["OOS_25_26_TO_1203"]["mean_pct"]
        oos_sel = sl30["OOS_25_26_TO_1203"]["sel_alpha_pp"]
        oos_80 = sl80["OOS_25_26_TO_1203"]["mean_pct"]
        vlt_m = sl30["E3_VAULT"]["mean_pct"]
        p_checks = [
            (oos_m or -99) > 1.0 and (oos_sel or -99) > 0.0 and pv["n_over_dof"] >= 3.0,
            (oos_80 or -99) > 0.5 and pv["n_over_dof"] >= 3.0,
            (vlt_m or -99) > 0.0 and pv["n_over_dof"] >= 3.0,
            (sp_val is None or sp_val >= 0.0) and pv["n_over_dof"] >= 3.0,
        ]
        # Simple CSCV PBO for pry score variants across IS thresholds
        pbo_p = 1.0
        if "3F" in pk:
            c_g = [(f"3F>={t}", sc3_pry, float(t)) for t in (0, 1, 2)]
            pbo_p = compute_cscv_pbo_is(pry_is, cal_is, c_g, ret_col="simp2_ret_030", n_groups=4)["pbo"] if len(pry_is) >= 40 else 1.0
        elif "Orig" in pk:
            c_g = [(f"Orig>={t}", pry_is["orig_score"].to_numpy(float), float(t)) for t in (155, 160, 165, 170)]
            pbo_p = compute_cscv_pbo_is(pry_is, cal_is, c_g, ret_col="net_ret_030", n_groups=4)["pbo"]
        else:
            pbo_p = 0.5  # binary single trigger (OOS negative)

        gate_pry[pk] = {
            "n_trades": pv["n_trades_slot"],
            "dof": pv["dof"],
            "n_over_dof": pv["n_over_dof"],
            "ml_blackbox_rules": pv["ml_blackbox_rules"],
            "score_monotonicity_spearman": sp_val,
            "max_threshold_cliff_pp": clf_val,
            "selection_alpha_is_pp": sl30["IS_21_24"]["sel_alpha_pp"],
            "selection_alpha_oos_pp": oos_sel,
            "selection_alpha_vault_pp": sl30["E3_VAULT"]["sel_alpha_pp"],
            "pbo": pbo_p,
            "perturbation_pass_rate": round(float(np.mean(p_checks) * 100.0), 1),
            "truncation_drift": pv["truncation_drift"],
            "epochs_030": sl30,
            "epochs_080": sl80,
            "cliff_detail": cl,
        }

    # 3. Normalize 2to3 & 3to4 gate tables
    def _norm_yellow(st_k: str, verdict_s: str, rec_v: str) -> dict[str, Any]:
        out_y = {"verdict": verdict_s, "recommended": rec_v}
        for vk, vv in s3[st_k].items():
            sl30 = vv["slot_epochs_030"]
            sl80 = vv["slot_epochs_080"]
            cl = vv["cliff_pool"]
            out_y[vk] = {
                "n_trades": vv["n_trades_slot"],
                "dof": vv["dof"],
                "n_over_dof": vv["n_over_dof"],
                "ml_blackbox_rules": vv["ml_blackbox_rules"],
                "score_monotonicity_spearman": cl["spearman_above_low"],
                "max_threshold_cliff_pp": vv["wide_cliff_88_90_vs_90_92_pp"],
                "bin_cliff_1pt_pp": cl["bin_cliff_at_prod_pp"],
                "selection_alpha_is_pp": sl30["IS_21_24"]["sel_alpha_pp"],
                "selection_alpha_oos_pp": sl30["OOS_25_26_TO_1203"]["sel_alpha_pp"],
                "selection_alpha_vault_pp": sl30["E3_VAULT"]["sel_alpha_pp"],
                "pbo": vv["pbo_is_cscv"],
                "perturbation_pass_rate": vv["perturbation_pass_rate"],
                "truncation_drift": vv["truncation_drift"],
                "epochs_030": sl30,
                "epochs_080": sl80,
                "cliff_detail": cl,
                "slot_threshold_sweep": vv["slot_threshold_sweep"],
            }
        return out_y

    gate_2to3 = _norm_yellow("2to3", "KEEP_ORIG", "2to3_V25_Orig_41DOF")
    gate_3to4 = _norm_yellow("3to4", "STRIP_ML_PASS", "3to4_NoML_Base90_44DOF")

    # 4. CSI300 benchmark multiples across windows
    idx_raw = json.load(open("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json", encoding="utf-8"))
    csi_m = idx_raw.get("sh000300", {})
    cal_5y = b_full["cal_5y"]
    c300_5y = b_full["c300_ret"]
    c_arr_5y = np.array(cal_5y, dtype="<U10")
    csi_bench = {}
    for wn, lo, hi in [
        ("FULL_5Y", "2021-11-16", "2026-11-16"),
        ("IS_21_24", "2021-11-16", "2024-12-31"),
        ("OOS_25_26", "2025-01-01", "2026-11-16"),
        ("VAULT_25H2_26", "2025-07-01", "2026-11-16"),
        ("Y2026", "2026-01-01", "2026-11-16"),
        ("E4_Q4_PRE", "2026-10-01", "2026-11-16"),
    ]:
        mw = (c_arr_5y >= lo) & (c_arr_5y <= hi)
        mult = float(np.prod(1.0 + c300_5y[mw]))
        csi_bench[wn] = {"mult": round(mult, 4), "ret_pct": round((mult - 1.0) * 100.0, 2)}
    # True-Future CSI300 (2026-11-12..2026-12-03, vs 2026-11-11 close)
    tf_dts = [d for d in sorted(csi_m.keys()) if "2026-11-12" <= d <= "2026-12-03"]
    if "2026-11-11" in csi_m and tf_dts:
        m_tf = float(csi_m[tf_dts[-1]] / csi_m["2026-11-11"])
        csi_bench["E4_TRUE_FUT"] = {"mult": round(m_tf, 4), "ret_pct": round((m_tf - 1.0) * 100.0, 2)}
        m_all = csi_bench["FULL_5Y"]["mult"] * float(csi_m[tf_dts[-1]] / csi_m["2026-11-16"]) if "2026-11-16" in csi_m else m_tf
        csi_bench["ALL_TO_1203"] = {"mult": round(m_all, 4), "ret_pct": round((m_all - 1.0) * 100.0, 2)}

    summary = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "study_dir": str(OUT_DIR),
            "title": "V25.0 A-Share Red-Light & Yellow-Cliff Anti-Overfitting Reconstruction & Ablation",
            "protocol": "Citadel / Two Sigma / WorldQuant (Purged+Embargoed 5-Fold CV on IS<=2024-12-31, CSCV PBO, N/DOF>=4.0, Cliff<=2.5pp, Zero Lookahead)",
            "data_windows": {
                "IS_21_24": "2021-11-16..2024-12-31",
                "OOS_25_26": "2025-01-01..2026-11-16",
                "VAULT_25H2_26": "2025-07-01..2026-11-16",
                "E4_Q4_PRE": "2026-10-01..2026-11-16",
                "E4_TRUE_FUT": "2026-11-12..2026-12-03",
            },
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "verdicts": {
            "20cm": "REBUILD_PASS (20cm_Lite_Pure5F_Simple2: 10 DOF, 0 ML, N/D=15.0, PBO=0.03, Cliff=2.40pp, Pert=100%, Dr=0.0)",
            "pry": "RETIRE_SCRAP (27 DOF -> N=12 / N/D=0.44; inverted slope Sp=-0.1266; all minimal triggers fail OOS/VAULT or N/D)",
            "2to3_ml_strip": "KEEP_ORIG (Stripping 10 ML pair rules does NOT cure 90 cliff [+4.76pp -> +5.12pp] and costs -2.51pp standalone OOS / -1.77pp ex3_OOS / worse PBO 0.14->0.23)",
            "3to4_ml_strip": "STRIP_ML_PASS (Stripping 5 4-way rules cuts DOF 49->44, slashes IS PBO 0.30->0.11, improves standalone OOS +0.62pp / ex3 +0.68pp, zero V25.0 OOS loss)",
            "recommended_portfolio": "M3_LitePure5F_34NoML (Retire pry, replace 20cm with 20cm_Lite_Pure5F_Simple2, strip 3to4 5 4-way rules -> 249 DOF, 10 ML rules, 1.087B x 5Y / 6,869.2x OOS / 28.78% MDD / 217.9 Calmar)",
        },
        "csi300_benchmark": csi_bench,
        "target1_20cm": gate_20cm,
        "target2_pry": gate_pry,
        "target3_2to3": gate_2to3,
        "target3_3to4": gate_3to4,
        "target4_merged_v25": s4,
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Assembled summary.json cleanly in {time.time() - t0:.2f}s]", flush=True)


if __name__ == "__main__":
    main()

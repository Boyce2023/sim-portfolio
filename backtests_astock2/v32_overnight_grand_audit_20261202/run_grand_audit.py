#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
V3.2 Grand Overnight Audit Orchestrator:
Module 1 (Cross-Strategy Interactions & 6-Year Breakdown),
Module 2 (81-combo Holding Plateau & S4_V2 10-Module Ablation/Redundancy),
Module 3 (9 Short-Term Desk Ideas 100% Neutral Bidirectional Blind Test),
Module 4 (6 Promotion Gates + 4 Hard Audits).
Zero edits to v3_long_term_strategy/, v3_live_state.json, V22.0, or Feishu files.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _v32_sim_engine as vs  # noqa: E402
import _audit_suite as m4  # noqa: E402
import _mod1_mod2 as m12  # noqa: E402
import _mod3_short_term as m3  # noqa: E402
import _p6_common as p6  # noqa: E402
import _pit_features as pf  # noqa: E402
import _report_gen as rep  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402


def main() -> None:
    t0 = time.time()
    print("[Step 1/6] Loading V3.2 full 5Y context (with *ST fix & delisted)...", flush=True)
    ctx = vs.load_v32_context(r0.NF_FULL, Path("/tmp/v3_refine_bundle_full"), cutoff_str=None)

    base_b, base_ev_b = vs.sim_v32(
        ctx, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
        yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
    )
    base_a, base_ev_a = vs.sim_v32(
        ctx, strat_spec=vs.V32_SPEC, mode="PEAK_IN_WINDOW", arbiter_mode="IDLE_FILLER",
        yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
    )
    print(
        f"  V3.2_BASE Mode_B: IS={base_ev_b['IS']['mult']}x OOS={base_ev_b['OOS']['mult']}x "
        f"5Y={base_ev_b['5Y']['mult']}x MDD={base_ev_b['5Y']['mdd_pct']}% | "
        f"Mode_A 5Y={base_ev_a['5Y']['mult']}x | RSS={vs.peak_rss_mb()} MB",
        flush=True,
    )

    print("[Step 2/6] Building strictly PIT short-term & sector/notice features in isolated worker...", flush=True)
    feats = pf.build_pit_features_isolated(ctx, r0.NF_FULL, cutoff_str=None)
    print(f"  Features built. Main RSS={vs.peak_rss_mb()} MB | Worker RSS={feats['worker_rss_mb']} MB", flush=True)

    print("[Step 3/6] Running Module 1 (Cross-Strategy Interactions, 6Y Yearly, Cash-Day Protection, Corr)...", flush=True)
    m1_res = m12.run_module1(ctx, base_b, base_a)
    df_m1 = pd.DataFrame(m1_res["m1_rows"])
    df_yr = pd.DataFrame(m1_res["yearly_rows"])
    df_m1.to_csv(OUT_DIR / "module1_cross_strat.csv", index=False)
    df_yr.to_csv(OUT_DIR / "yearly_breakdown.csv", index=False)

    print("[Step 4/6] Running Module 2 (81-combo Holding Plateau & S4_V2 10-Module Ablation/Redundancy)...", flush=True)
    m2_res = m12.run_module2(ctx, base_b, base_a)
    df_m2 = pd.DataFrame(m2_res["m2_rows"])
    df_m2.to_csv(OUT_DIR / "module2_multifactor.csv", index=False)

    print("[Step 5/6] Running Module 3 (9 Short-Term Proposals 100% Neutral Bidirectional Blind Test)...", flush=True)
    m3_res = m3.run_module3(ctx, feats, base_b, base_a)
    df_m3 = pd.DataFrame(m3_res["m3_rows"])
    df_m3.to_csv(OUT_DIR / "module3_short_term_9ideas.csv", index=False)

    print("[Step 6/6] Running Module 4 (6 Promotion Gates, Stress, Truncation 0.0 Proof, K-Line, Static/Hygiene)...", flush=True)
    m4_res = m4.run_module4_gates_and_audits(
        ctx, feats, m1_res, m3_res, base_b, base_a, base_ev_b, base_ev_a, Path(__file__).resolve()
    )

    main_rss = vs.peak_rss_mb()
    assert main_rss < 1800.0 and feats["worker_rss_mb"] < 1800.0 and m4_res["truncation_20241231"]["trunc_worker_rss_mb"] < 1800.0, (
        f"RSS limit exceeded: main={main_rss}, feat={feats['worker_rss_mb']}, trunc={m4_res['truncation_20241231']['trunc_worker_rss_mb']}"
    )
    assert m4_res["truncation_20241231"]["passed"], f"Truncation audit failed: {m4_res['truncation_20241231']}"
    assert m4_res["kline_reconcile"]["ratio_passed"], f"K-line ratio reconcile failed: {m4_res['kline_reconcile']}"

    summary = {
        "meta": {"elapsed_sec": round(time.time() - t0, 1), "main_rss_mb": main_rss, "feat_worker_rss_mb": feats["worker_rss_mb"]},
        "baseline": {"Mode_B": base_ev_b, "Mode_A": base_ev_a},
        "module1": {
            "corr_b_full": m1_res["corr_b_full"],
            "corr_b_5y": m1_res["corr_b_5y"],
            "corr_a_5y": m1_res["corr_a_5y"],
            "active_overlap_5y": m1_res["active_overlap_5y"],
        },
        "module2": {
            "plateau_summary": m2_res["plateau_summary"],
            "s4_corr": m2_res["s4_corr"],
            "s4_high_corr_pairs": m2_res["s4_high_corr_pairs"],
            "s4_lofo": m2_res["s4_lofo"],
            "s4_pair_drop_top_improve": m2_res["s4_pair_drop_top_improve"],
            "s4_triple_drop": m2_res["s4_triple_drop"],
            "s4_inter_2x2": m2_res["s4_inter_2x2"],
        },
        "module3": {
            "cand_stats": m3_res["cand_stats"],
            "item4_event_study": m3_res["item4_event_study"],
            "counterfactuals_8_9": m3_res["counterfactuals_8_9"],
        },
        "module4": {
            "gate_table": m4_res["gate_table"],
            "friction_stress": m4_res["friction_stress"],
            "neighborhood": m4_res["neighborhood"],
            "robustness": m4_res["robustness"],
            "joint_g1": m4_res["joint_g1"],
        },
        "audits": {
            "main_rss_mb": main_rss,
            "feat_worker_rss_mb": feats["worker_rss_mb"],
            "truncation_20241231": m4_res["truncation_20241231"],
            "kline_reconcile": m4_res["kline_reconcile"],
        },
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(p6.clean_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    rep.write_report(OUT_DIR, summary, df_m1, df_m2, df_m3, df_yr)
    hyg = r0.verify_docs_hygiene(OUT_DIR)
    summary["audits"]["doc_hygiene"] = hyg
    sta = p6.run_static_audit(OUT_DIR)
    summary["audits"]["static_audit"] = sta
    (OUT_DIR / "summary.json").write_text(json.dumps(p6.clean_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"DONE in {summary['meta']['elapsed_sec']}s | RSS={main_rss}/{feats['worker_rss_mb']}/{m4_res['truncation_20241231']['trunc_worker_rss_mb']} MB | "
        f"trunc={m4_res['truncation_20241231']['passed']} (diff={m4_res['truncation_20241231']['max_daily_ret_abs_diff']}) | "
        f"kline={m4_res['kline_reconcile']['ratio_passed']} ({m4_res['kline_reconcile']['max_ret_ratio_diff_pct']}%) | "
        f"static={sta['forbidden_hits_count']} | hygiene={hyg['violations']}",
        flush=True,
    )


if __name__ == "__main__":
    if "--trunc-worker" in sys.argv:
        m4.run_trunc_worker()
    else:
        main()

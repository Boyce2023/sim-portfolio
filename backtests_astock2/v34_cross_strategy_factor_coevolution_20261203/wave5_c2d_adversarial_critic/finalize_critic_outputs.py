#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""finalize_critic_outputs.py — Assemble critic_summary.json and clean temporary caches."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

CRITIC_DIR = Path(__file__).resolve().parent
if str(CRITIC_DIR) not in sys.path:
    sys.path.insert(0, str(CRITIC_DIR))

import _critic_common as cc  # noqa: E402
from step1_gate1_gate2 import paired_isolation_full  # noqa: E402


def main() -> None:
    g12 = json.loads((CRITIC_DIR / "_tmp_g1_g2.json").read_text(encoding="utf-8"))
    g34 = json.loads((CRITIC_DIR / "_tmp_g3_g4.json").read_text(encoding="utf-8"))
    g5 = json.loads((CRITIC_DIR / "_tmp_g5.json").read_text(encoding="utf-8"))

    # Add 3x3 paired isolation on C2 trades
    hub, siphon, dfs, tags, slim_ctx = cc.load_critic_env("full")
    sc_c2 = cc.compute_scores(dfs, use_s3_ps4=True, use_s4_dm=True)
    r_c2 = cc.run_param_harv_sim(hub, siphon, cc.build_queues(dfs, hub, sc_c2), tags, slim_ctx, use_harv=False)
    paired_3x3 = []
    for pk in (0.12, 0.15, 0.18):
        for dd in (0.05, 0.06, 0.08):
            pr = paired_isolation_full(r_c2["trades"], hub, slim_ctx, pk_thr=pk, dd_thr=dd)
            paired_3x3.append({
                "pk_thr": pk, "dd_thr": dd,
                "is_ratio": pr["IS"]["ratio"], "is_trig": pr["IS"]["trig"],
                "val_ex_ratio": pr["VAL_EX924"]["ratio"], "val_ex_trig": pr["VAL_EX924"]["trig"],
                "vault_ratio": pr["VAULT"]["ratio"], "vault_trig": pr["VAULT"]["trig"],
                "full_ratio": pr["FULL"]["ratio"], "full_trig": pr["FULL"]["trig"],
            })

    summary = {
        "audit_target": "C2d_C2_HarvOnly",
        "baseline": "V3.4 P1 (P1_V34_Base)",
        "verdict": "REJECT",
        "verdict_cn": "REJECT（坚持维持现行生产基准 V3.4 P1，驳回 C2d_C2_HarvOnly 升级 V4.0）",
        "key_findings": {
            "causality_and_data_integrity": "CLEAN (0 fwd_* leaks, 0 yfinance, 0 same-day swaps, max raw px err 1.18e-7, ret err 1.81e-7, 2024-12-31 truncation diff 0.0)",
            "death_gate_1_harv_only": {
                "total_triggers_6y": len(g12["gate1_c2d_triggers"]),
                "effective_early_exits_6y": sum(1 for x in g12["gate1_c2d_triggers"] if x["exit_date"] != x["cf_exit_date"]),
                "triggers_by_split": {
                    "IS": sum(1 for x in g12["gate1_c2d_triggers"] if x["split"] == "IS"),
                    "VAL": sum(1 for x in g12["gate1_c2d_triggers"] if x["split"] == "VAL"),
                    "VAULT": sum(1 for x in g12["gate1_c2d_triggers"] if x["split"] == "VAULT"),
                },
                "val_ex924_regression": "5.6252x (C2) / 5.3918x (P1) -> 4.9296x (C2d), -12.37% vs C2",
                "vault_cont_impact": "0 triggers, 3.1583x == 3.1583x (zero alpha in continuous VAULT)",
                "paired_isolation_on_C2": {k: g12["gate1_paired_on_C2"][k] for k in ("IS", "VAL_EX924", "VAULT", "FULL")},
                "layer_a_only_full_mult": g12["parity"]["C2d_LayerA_Only"]["full"],
                "slot_domino_dependency": "2022 (+25.7%) and 2023 (+22.9%) IS surge driven by two directly losing harvest exits (002738 -0.78pp, 300418 -4.57pp) triggering favorable slot shifts; 07/15 anchor MDD drop (-47.33% -> -38.78%) rests on single 1-day shift from 301357 北方长龙.",
            },
            "death_gate_2_demining": {
                "s3_puresafe4_6y_diff_trades": len(g12["gate2_diff_P1_vs_C1"]),
                "s4_poison_6y_diff_trades_at_off0": len(g12["gate2_diff_C1_vs_C2"]),
                "s3_max_delta": g12["gate2_demine_intercepts"]["S3"]["max_delta"],
                "s4_max_delta": g12["gate2_demine_intercepts"]["S4"]["max_delta"],
            },
            "death_gate_3_12_monthly_anchors": g34["gate3_12_monthly_wtl"],
            "death_gate_4_all4_and_exit_cliff": {
                "all4_w5_style": {k: {kk: vv for kk, vv in v.items() if kk != "cells"} for k, v in g34["gate4_all4_w5_style"].items()},
                "all4_fullstack_2b_perturbed": {k: {kk: vv for kk, vv in v.items() if kk != "cells"} for k, v in g34["gate4_all4_fullstack_2b_perturbed"].items()},
                "exit_3x3_cells_beating_P1_15843": sum(1 for x in g34["gate4_exit_3x3_grid"] if x["full"] > 158.4283),
                "exit_3x3_cells_total": len(g34["gate4_exit_3x3_grid"]),
            },
        },
        "paired_3x3_on_C2": paired_3x3,
        "gate1_gate2": g12,
        "gate3_gate4": g34,
        "gate5": g5,
    }
    (CRITIC_DIR / "critic_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Clean up temporary directories and intermediate json blobs
    tmp_dir = CRITIC_DIR / "_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    for fn in ("_tmp_g1_g2.json", "_tmp_g3_g4.json", "_tmp_g5.json"):
        p = CRITIC_DIR / fn
        if p.exists():
            p.unlink()
    print("[Finalized] critic_summary.json written and _tmp cleaned.")


if __name__ == "__main__":
    main()

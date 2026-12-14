#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_run_export.py — Combine all verified tracks, attach F061/F075 Gate5 anchors, deduplicate, rank & export."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _build_deliverables_lib import classify_dim, classify_regime, robust_score
from _miner_common import OUT_DIR
from step3_build_ranked_deliverables import _from_g23_dict, _from_seg5_list


def _add_anchors(reg_json: dict[str, Any]) -> list[dict[str, Any]]:
    anchors: list[dict[str, Any]] = []
    # Anchor 1: G14_2to3_auth_nf_pen10 (F075 WATCH)
    g5d = {d["tag"]: d["diffs_5seg"] for d in reg_json.get("gate5_diffs", [])}
    a75 = g5d.get("G14_2to3_auth_nf_pen10", {})
    anchors.append({
        "source_track": "ANCHOR_F075_GATE5", "fid": "F075", "mechanism_dim": "D5_非财务正宗度",
        "target_strategy": "2to3 (FullPort)", "factor": "auth_tape_nonfin_score (G14_2to3_auth_nf_pen10)", "variant": "ALT_PEN_-10",
        "eval_metric": "G5_M3_dNAV%", "p1a_21_24q3": -34.8, "p1b_24q4": 0.0, "p2_2025": 1.69, "p3_2026oos": 9.21,
        "p4_26h2": 9.21, "st1_2025": 1.69, "st1_2026": 8.69,
        "amt_lt_13t": a75.get("AMT_LT_13T", {}).get("drop_avg"), "amt_ge_13t": a75.get("AMT_GE_13T", {}).get("drop_avg"),
        "chg_25_26": "4/2 (FullPort M3 +11.1%)", "regime_mechanism": "STRUCTURAL_2025_PLUS (21年误杀*ST皇庭+40.9%, 25-26零级联+11.1%)",
        "dual_year_robust_score": 45.0,
        "dead_reason_audit": "F075 WATCH: 21/12/31误杀*ST皇庭(+40.91%)拖累M2 -34.8%(39448->25721x); 25-26零级联+11.1%(M3 157868x/26OOS 547.2x)",
        "injector_action": "ANCHOR_13T_SWITCH_VERIFY",
    })
    # Anchor 2: L2_S34_inst5d_hard (F061_S2 FAIL by IS collapse)
    a61 = g5d.get("L2_S34_inst5d_hard", {})
    anchors.append({
        "source_track": "REGISTRY_F061_GATE5", "fid": "F061_S2", "mechanism_dim": "D3_两融与机构共振",
        "target_strategy": "3to4 (FullPort)", "factor": "t1_lhb_5d_inst_yi==0 (L2_S34_inst5d_hard)", "variant": "HardFilter",
        "eval_metric": "G5_M3_dNAV%", "p1a_21_24q3": -15.3, "p1b_24q4": 0.0, "p2_2025": 80.36, "p3_2026oos": 32.88,
        "p4_26h2": None, "st1_2025": 12.4, "st1_2026": 4.0,
        "amt_lt_13t": a61.get("AMT_LT_13T", {}).get("drop_avg"), "amt_ge_13t": a61.get("AMT_GE_13T", {}).get("drop_avg"),
        "chg_25_26": "M3 stCasc 136429x (base 121352x)", "regime_mechanism": "STRUCTURAL_2025_PLUS (24Q4曾砍爱施德+9.0%, 25-26大涨)",
        "dual_year_robust_score": 55.0,
        "dead_reason_audit": "F061 Stage2 FAIL(IS坍塌): M2跌15.3%(25295->21415x), 24Q4砍爱施德(+9.0%); 但M3 290843x(stCasc +12.4%), 26OOS 630.8x(stCasc 493.6x)",
        "injector_action": "INJECT_STRUCTURAL_25P",
    })
    return anchors


def main() -> None:
    dec = json.loads((OUT_DIR / "_verified_decay_5seg.json").read_text(encoding="utf-8"))
    ag1 = json.loads((OUT_DIR / "_verified_auth_g1_5seg.json").read_text(encoding="utf-8"))
    ag23 = json.loads((OUT_DIR / "_verified_auth_g23_5seg.json").read_text(encoding="utf-8"))
    reg = json.loads((OUT_DIR / "_verified_registry_5seg.json").read_text(encoding="utf-8"))
    f61 = json.loads((OUT_DIR / "_verified_f061_f066_5seg.json").read_text(encoding="utf-8"))

    all_cands: list[dict[str, Any]] = []
    all_cands.extend(_add_anchors(reg))
    all_cands.extend(_from_g23_dict(ag23, "AUTH_69_G23"))
    all_cands.extend(_from_g23_dict([r for r in reg["reg_plugins"] if "g23_5seg" in r], "REGISTRY_F004_F039_G23"))
    all_cands.extend(_from_seg5_list(dec, "ACTIVE_DECAY_188", "DIM_A_sp_pp", "dim_a_5seg"))
    all_cands.extend(_from_seg5_list(ag1, "AUTH_69_G1", "G1_DEW_sp_pp", "seg5"))
    all_cands.extend(_from_seg5_list([r for r in reg["reg_plugins"] if "seg5" in r], "REGISTRY_F004_F039_G1", "G1_DEW_sp_pp", "seg5"))
    all_cands.extend(_from_seg5_list(f61["f061_pool"], "F061_ATOMIC_POOL", "POOL_DEW_sp_pp", "seg5"))

    df = pd.DataFrame(all_cands)
    df = df.sort_values(["eval_metric", "dual_year_robust_score"], ascending=[True, False]).reset_index(drop=True)
    # Sort globally putting actionable G5/G23/Pool first, ordered by dual_year_robust_score
    prio = {"G5_M3_dNAV%": 0, "G23_dNAV%": 1, "DIM_A_sp_pp": 2, "POOL_DEW_sp_pp": 2, "G1_DEW_sp_pp": 3}
    df["_prio"] = df["eval_metric"].map(prio).fillna(9)
    df = df.sort_values(["_prio", "dual_year_robust_score"], ascending=[True, False]).drop(columns=["_prio"]).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))

    df.to_csv(OUT_DIR / "era_mined_ranked.csv", index=False)
    summary = {
        "total_candidates": len(df),
        "by_source": df["source_track"].value_counts().to_dict(),
        "by_regime_mechanism": df["regime_mechanism"].value_counts().to_dict(),
        "by_dim": df["mechanism_dim"].value_counts().to_dict(),
        "candidates": df.to_dict("records"),
    }
    (OUT_DIR / "era_mined_candidates.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {len(df)} ranked candidates to era_mined_ranked.csv & era_mined_candidates.json")
    print("By source:", summary["by_source"])
    print("By regime:", summary["by_regime_mechanism"])


if __name__ == "__main__":
    main()

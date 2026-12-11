#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_track3_summary.py — Merge complete IS+VAL swap table & generate track3_summary.json."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from step0_verify_baseline_and_nf_gate0 import CACHE_DIR, OUT_DIR


def main() -> None:
    s1 = pd.read_csv(OUT_DIR / "track3_swaps_isval.csv")
    s2 = pd.read_csv(CACHE_DIR / "track3_swaps_supp_isval.csv")
    base = json.loads((CACHE_DIR / "dev25_baseline.json").read_text())
    for c in ("dEW_TR", "dEW_VL", "dEW_FU", "d2S_TR", "d2S_VL", "d2S_FU", "dAct_TR", "dAct_VL", "dAct_FU"):
        base_col = c.replace("dEW", "EW").replace("d2S", "2S").replace("dAct", "Act1S")
        s2[c] = (s2[base_col] - base[base_col]).round(2)
    s2["simplify_eq"] = (s2["pair_base"] == "S6c2_PBDMA20_NF06") & (s2["w"].isin([14.4, 15.0, 16.5]))
    s2["plateau_strict"] = False
    s2["plateau_soft"] = False
    s2["score_rank"] = (s2["EW_FU"] / base["EW_FU"]) * (s2["2S_FU"] / base["2S_FU"]) * (s2["Act1S_FU"] / base["Act1S_FU"])
    merged = pd.concat([s1, s2], ignore_index=True).drop_duplicates(subset=["swap_id"], keep="last")
    merged.to_csv(OUT_DIR / "track3_swaps_isval.csv", index=False)

    loo = pd.read_csv(OUT_DIR / "l51_loo_weak_atoms_map.csv")
    oos = pd.read_csv(OUT_DIR / "track3_oos26_winners.csv")
    col = pd.read_csv(CACHE_DIR / "collinearity_13new_vs_l51_atoms_isval.csv")
    for_j = json.loads((CACHE_DIR / "part3_forensics.json").read_text())
    diff_df = pd.read_csv(CACHE_DIR / "oos26_diff_days.csv")
    spot_df = pd.read_csv(CACHE_DIR / "raw_adaily_5trade_spot.csv")

    summary = {
        "track": "Track 3 (1-for-1 Replacement, Delta DOF <= 0)",
        "verdict": "0 STRICT PASS | 1 WATCH (S6c2_PBDMA20_NF06_w15: EW-only +14.0% & DOF-simplifying, tie on 2Slot/Act1S/OOS26)",
        "baseline_full_parity": {
            "nD": int(oos.loc[0, "nD_FU"]), "EW_FU": float(oos.loc[0, "EW_FU"]),
            "EW80_FU": float(oos.loc[0, "EW80_FU"]), "EW120_FU": float(oos.loc[0, "EW120_FU"]),
            "2S_FU": float(oos.loc[0, "2S_FU"]), "Act1S_FU": float(oos.loc[0, "Act1S_FU"]),
            "Ex3_FU": float(oos.loc[0, "Act1S_Ex3_FU"]), "OOS26_1S": float(oos.loc[0, "Act1S_26"]),
            "P5Med_FU": float(oos.loc[0, "P5Med_FU"]), "P5P10_FU": float(oos.loc[0, "P5P10_FU"]),
        },
        "baseline_isval": base,
        "loo_counts": loo["verdict"].value_counts().to_dict(),
        "total_swaps_tested_isval": int(len(merged)),
        "total_pair_families": int(merged["pair_base"].nunique()),
        "strict_isval_pass_count": int(merged["strict_isval"].sum()),
        "soft_isval_pass_count": int(merged["soft_isval"].sum()),
        "watch_candidate": oos[oos["name"] == "WATCH_S6c2_PBDMA20_NF06_w15"].iloc[0].to_dict(),
        "prune_dead_m1_control": oos[oos["name"] == "PRUNE_S7a_DEAD_M1"].iloc[0].to_dict(),
        "forensics": for_j,
        "diff_days_watch_and_prune": diff_df.to_dict(orient="records"),
        "raw_spot_5_trades": spot_df.to_dict(orient="records"),
        "gate0_collinearity_top": col[["nf", "nan_pct", "s12_spread", "top_corr_atom", "top_corr_r"]].to_dict(orient="records"),
    }
    (OUT_DIR / "track3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Merged swaps rows={len(merged)} pairs={merged['pair_base'].nunique()} strict={merged['strict_isval'].sum()} soft={merged['soft_isval'].sum()}")
    print("=== FULL OOS CSV ===")
    print(oos.to_string(index=False))


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_track3_swaps_isval.py — Part 2: Strict 1-for-1 Track 3 Swaps S1..S7 on IS+VAL ONLY."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from track3_common import ref, rext, s4a, eval_dev25
from step0_verify_baseline_and_nf_gate0 import CACHE_DIR, OUT_DIR, build_and_cache_step0
from l51_layer_builder import build_l51_modular
from layer_c_atoms import compute_layer_c_atoms
from swap_specs import build_swap_registry


def main() -> None:
    df, feat = build_and_cache_step0(force=False)
    m_dev = df["date"].astype(str).to_numpy() <= "2025-12-31"
    df_dev = df.loc[m_dev].reset_index(drop=True)
    feat_dev = feat.loc[m_dev].reset_index(drop=True)
    px_dev = ref._get_px("2025-12-31")
    bun_dev = s4a.build_pit_bundle(df_dev, px_dev, "2025-12-31", s4a.build_m2_seesaw_pit(px_dev, "2025-12-31"), s4a.build_m3_resid_pit(px_dev, "2025-12-31"))

    sp_b = build_l51_modular(df_dev, feat_dev, bun_dev)
    i1 = int(np.searchsorted(px_dev["dates"], "2025-12-31", side="right")) - 1
    top1_b, pool_b, sig_ti_b, _, _, hd_b, jj_b = ref._pick_and_sort_pool(df_dev, sp_b["sc"], sp_b["hd"], None, None, -2.0, 4.5, 95.0, sp_b["tr"], sp_b["tie"], None, i1)
    _, _, tr30_b, _, _, _ = rext._build_ew_and_traces(px_dev, df_dev, top1_b, pool_b, sig_ti_b, jj_b, hd_b, None, None, i1)
    base = json.loads((CACHE_DIR / "dev25_baseline.json").read_text())

    lc = compute_layer_c_atoms(df_dev, feat_dev)
    specs = build_swap_registry(df_dev, feat_dev, lc)
    print(f"Testing {len(specs)} Track 3 swaps/prunes strictly on IS+VAL (<= 2025-12-31)...")

    rows = []
    for sid, fam, old_a, new_nf, w, old_act, om, o8, d_sc0_fn, d_post_fn, c6_fn in specs:
        d_sc0 = d_sc0_fn() if d_sc0_fn is not None else None
        d_post = d_post_fn() if d_post_fn is not None else None
        ge95_only = not sid.startswith("S6i_")
        sp = build_l51_modular(df_dev, feat_dev, bun_dev, off_mods=om, off_l48=o8, sc0_delta=d_sc0, post_l5_delta=d_post, post_ge95_only=ge95_only)
        r = eval_dev25(df_dev, px_dev, sp["sc"], sp["hd"], sp["tr"], sp["tie"], None, top1_b, tr30_b, run_mc=False, run_80=False)
        strict_isval = (
            (r["EW_TR"] > base["EW_TR"]) and (r["EW_VL"] > base["EW_VL"])
            and (r["2S_TR"] > base["2S_TR"]) and (r["2S_VL"] > base["2S_VL"])
            and (r["Act1S_TR"] > base["Act1S_TR"]) and (r["Act1S_VL"] > base["Act1S_VL"])
            and (r["diff_exTop1"] > 0.0)
        )
        soft_isval = (
            (r["EW_FU"] > base["EW_FU"]) and (r["2S_FU"] > base["2S_FU"])
            and (r["Act1S_FU"] > base["Act1S_FU"]) and (r["EW_VL"] >= base["EW_VL"])
            and (r["2S_VL"] >= base["2S_VL"] * 0.99) and (r["diff_exTop1"] > 0.0)
        )
        simplify_eq = (new_nf == "NONE" or (fam == "S2_FUND" and "NF01" in new_nf)) and (
            r["EW_FU"] >= base["EW_FU"] * 0.99 and r["2S_FU"] >= base["2S_FU"] * 0.99 and r["Act1S_FU"] >= base["Act1S_FU"] * 0.99
        )
        r.update({
            "swap_id": sid, "pair_base": sid.rsplit("_w", 1)[0], "family": fam,
            "old_atom": old_a, "new_nf": new_nf, "w": w, "old_active_isval": old_act,
            "strict_isval": strict_isval, "soft_isval": soft_isval, "simplify_eq": simplify_eq,
            "dEW_TR": round(r["EW_TR"] - base["EW_TR"], 2), "dEW_VL": round(r["EW_VL"] - base["EW_VL"], 2), "dEW_FU": round(r["EW_FU"] - base["EW_FU"], 2),
            "d2S_TR": round(r["2S_TR"] - base["2S_TR"], 2), "d2S_VL": round(r["2S_VL"] - base["2S_VL"], 2), "d2S_FU": round(r["2S_FU"] - base["2S_FU"], 2),
            "dAct_TR": round(r["Act1S_TR"] - base["Act1S_TR"], 2), "dAct_VL": round(r["Act1S_VL"] - base["Act1S_VL"], 2), "dAct_FU": round(r["Act1S_FU"] - base["Act1S_FU"], 2),
        })
        rows.append(r)

    sw_df = pd.DataFrame(rows)
    # Plateau check (>= 2 contiguous weights passing strict_isval or soft_isval)
    plat_strict, plat_soft = set(), set()
    for pb, grp in sw_df.groupby("pair_base"):
        g = grp.sort_values("w")
        s_arr, f_arr = g["strict_isval"].to_numpy(), g["soft_isval"].to_numpy()
        if any(s_arr[i] and s_arr[i + 1] for i in range(len(s_arr) - 1)):
            plat_strict.add(pb)
        if any(f_arr[i] and f_arr[i + 1] for i in range(len(f_arr) - 1)):
            plat_soft.add(pb)
    sw_df["plateau_strict"] = sw_df["pair_base"].isin(plat_strict)
    sw_df["plateau_soft"] = sw_df["pair_base"].isin(plat_soft)

    # Full MC50 + 80bps verification on strict/soft winners, simplify_eq, S7 prunes, & top 10 FU composite
    sw_df["score_rank"] = (sw_df["EW_FU"] / base["EW_FU"]) * (sw_df["2S_FU"] / base["2S_FU"]) * (sw_df["Act1S_FU"] / base["Act1S_FU"])
    top_ids = set(sw_df.nlargest(12, "score_rank")["swap_id"]) | set(sw_df.loc[sw_df["strict_isval"] | sw_df["soft_isval"] | sw_df["simplify_eq"] | (sw_df["family"] == "S7_PRUNE"), "swap_id"])
    mc_map = {}
    spec_by_id = {x[0]: x for x in specs}
    for sid in sorted(top_ids):
        _, _, _, _, _, _, om, o8, d_sc0_fn, d_post_fn, _ = spec_by_id[sid]
        d_sc0 = d_sc0_fn() if d_sc0_fn is not None else None
        d_post = d_post_fn() if d_post_fn is not None else None
        sp = build_l51_modular(df_dev, feat_dev, bun_dev, off_mods=om, off_l48=o8, sc0_delta=d_sc0, post_l5_delta=d_post, post_ge95_only=not sid.startswith("S6i_"))
        mc_map[sid] = eval_dev25(df_dev, px_dev, sp["sc"], sp["hd"], sp["tr"], sp["tie"], None, top1_b, tr30_b, run_mc=True, run_80=True)
    for col in ("P5Med_FU", "P5P10_FU", "P5P10_VL", "EW80_FU", "2S80_FU", "Act1S80_FU", "Act1S120_FU"):
        sw_df[col] = sw_df["swap_id"].map(lambda s: mc_map[s][col] if s in mc_map else np.nan)

    sw_df.to_csv(OUT_DIR / "track3_swaps_isval.csv", index=False)
    print(f"BASE IS+VAL: EW={base['EW_TR']}/{base['EW_VL']}->{base['EW_FU']} | 2S={base['2S_TR']}/{base['2S_VL']}->{base['2S_FU']} | Act1S={base['Act1S_TR']}/{base['Act1S_VL']}->{base['Act1S_FU']} | P5P10={base['P5P10_FU']}")
    print("plateau_strict:", sorted(plat_strict), "| plateau_soft:", sorted(plat_soft))
    show = ["swap_id", "old_active_isval", "EW_TR", "EW_VL", "EW_FU", "2S_TR", "2S_VL", "2S_FU", "Act1S_FU", "P5P10_FU", "diff_days", "diff_exTop1", "strict_isval", "soft_isval"]
    print("\n=== TOP 20 BY COMPOSITE IS+VAL + ALL STRICT/SOFT/S7 ===")
    sub = sw_df[sw_df["swap_id"].isin(top_ids)].sort_values(["strict_isval", "soft_isval", "score_rank"], ascending=[False, False, False])
    print(sub[show].to_string(index=False))


if __name__ == "__main__":
    main()

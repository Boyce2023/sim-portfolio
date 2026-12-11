#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_supplemental_isval.py — Test NF factors replacing zero-LOO M1_GT180_PEN3 & PB DMA20 centered plateau on IS+VAL."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from track3_common import ref, rext, s4a, eval_dev25
from step0_verify_baseline_and_nf_gate0 import CACHE_DIR, OUT_DIR, build_and_cache_step0
from l51_layer_builder import build_l51_modular
from layer_c_atoms import compute_layer_c_atoms


def main() -> None:
    df, feat = build_and_cache_step0(force=False)
    m_dev = df["date"].astype(str).to_numpy() <= "2025-12-31"
    df_dev, feat_dev = df.loc[m_dev].reset_index(drop=True), feat.loc[m_dev].reset_index(drop=True)
    px_dev = ref._get_px("2025-12-31")
    bun_dev = s4a.build_pit_bundle(df_dev, px_dev, "2025-12-31", s4a.build_m2_seesaw_pit(px_dev, "2025-12-31"), s4a.build_m3_resid_pit(px_dev, "2025-12-31"))
    sp_b = build_l51_modular(df_dev, feat_dev, bun_dev)
    i1 = int(np.searchsorted(px_dev["dates"], "2025-12-31", side="right")) - 1
    top1_b, pool_b, sig_ti_b, _, _, hd_b, jj_b = ref._pick_and_sort_pool(df_dev, sp_b["sc"], sp_b["hd"], None, None, -2.0, 4.5, 95.0, sp_b["tr"], sp_b["tie"], None, i1)
    _, _, tr30_b, _, _, _ = rext._build_ew_and_traces(px_dev, df_dev, top1_b, pool_b, sig_ti_b, jj_b, hd_b, None, None, i1)
    base = json.loads((CACHE_DIR / "dev25_baseline.json").read_text())

    br = feat_dev["br0_f5a"].fillna(df_dev["br_l48"]).to_numpy()
    is_pb, is_pol = br == "PB", br == "POL"
    lc = compute_layer_c_atoms(df_dev, feat_dev)
    nf = {c: feat_dev[c].to_numpy(np.float64) for c in feat_dev.columns if c.startswith("NF")}

    specs = []
    # Check C_PB_DMA20 -> NF06 / NF06c centered around PB DMA20 mean (~14-16)
    for w in [13.5, 15.0, 16.5]:
        specs.append((f"S6c2_PBDMA20_NF06_w{w:g}", "S6c2_PBDMA20_NF06", "S6_WEAKLOO", "C_PB_DMA20_PWL", "NF06_NEAR_MA20_BAND", w, 1, set(), set(), -lc["C_PB_DMA20_PWL"] + np.where(is_pb, w * nf["NF06_NEAR_MA20_BAND"], 0.0), None))
        specs.append((f"S6c3_PBDMA20_NF06c_w{w:g}", "S6c3_PBDMA20_NF06c", "S6_WEAKLOO", "C_PB_DMA20_PWL", "NF06c_MA20_PROX", w, 1, set(), set(), -lc["C_PB_DMA20_PWL"] + np.where(is_pb, 4.0 + w * nf["NF06c_MA20_PROX"], 0.0), None))

    # Replace zero-LOO M1_GT180_PEN3 with each remaining NF (explicitly flagged old_active_isval=0)
    z_specs = [
        ("S6z_M1_NF01RK", "NF01_FC_STRICT_PCT_RK", [2.4, 3.0, 3.6], lambda w: w * (nf["NF01_FC_STRICT_PCT_RK"] - 0.5)),
        ("S6z_M1_NF02PM50", "NF02_TOP50_PM_CNT", [1.2, 1.5, 1.8], lambda w: w * np.clip(nf["NF02_TOP50_PM_CNT"], 0.0, 3.0)),
        ("S6z_M1_NF05RK", "NF05_T2_TRACK4_PCT_RK", [3.2, 4.0, 4.8], lambda w: w * (nf["NF05_T2_TRACK4_PCT_RK"] - 0.5)),
        ("S6z_M1_NF06MA20", "NF06_NEAR_MA20_BAND", [2.4, 3.0, 3.6], lambda w: w * (nf["NF06_NEAR_MA20_BAND"] - 0.5)),
        ("S6z_M1_NF08LASA", "NF08_LOW_LASA", [4.0, 5.0, 6.0], lambda w: -w * (1.0 - nf["NF08_LOW_LASA"])),
        ("S6z_M1_NF09LHB", "NF09_INST_LHB_NET", [2.4, 3.0, 3.6], lambda w: w * nf["NF09_INST_LHB_NET"]),
        ("S6z_M1_NF10VOL", "NF10_CONT_VOL_CONFIRM", [2.4, 3.0, 3.6], lambda w: w * nf["NF10_CONT_VOL_CONFIRM"]),
        ("S6z_M1_NF11GAP", "NF11_OPEN_GAP_DISCIPLINE", [2.4, 3.0, 3.6], lambda w: w * (nf["NF11_OPEN_GAP_DISCIPLINE"] - 0.5)),
        ("S6z_M1_NF12ES20", "NF12_EARLY_SEAL_GENE_20D", [1.6, 2.0, 2.4], lambda w: w * np.clip(nf["NF12_EARLY_SEAL_GENE_20D"], 0.0, 3.0)),
        ("S6z_M1_NF13BRD", "NF13_LOW_BREADTH_INVERSE", [3.2, 4.0, 4.8], lambda w: np.where(~is_pol, w * nf["NF13_LOW_BREADTH_INVERSE"], 0.0)),
    ]
    for pbase, nfn, ws, fn in z_specs:
        for w in ws:
            specs.append((f"{pbase}_w{w:g}", pbase, "S6_ZERO_LOO", "M1_GT180_PEN3", nfn, w, 0, {"M1_GT180_PEN3"}, set(), None, fn(w)))

    rows = []
    for sid, pbase, fam, old_a, nfn, w, act, om, o8, d_sc0, d_post in specs:
        sp = build_l51_modular(df_dev, feat_dev, bun_dev, off_mods=om, off_l48=o8, sc0_delta=d_sc0, post_l5_delta=d_post, post_ge95_only=True)
        r = eval_dev25(df_dev, px_dev, sp["sc"], sp["hd"], sp["tr"], sp["tie"], None, top1_b, tr30_b, run_mc=True, run_80=False)
        strict_isval = (r["EW_TR"] > base["EW_TR"]) and (r["EW_VL"] > base["EW_VL"]) and (r["2S_TR"] > base["2S_TR"]) and (r["2S_VL"] > base["2S_VL"]) and (r["Act1S_TR"] > base["Act1S_TR"]) and (r["Act1S_VL"] > base["Act1S_VL"]) and (r["diff_exTop1"] > 0.0)
        soft_isval = (r["EW_FU"] > base["EW_FU"]) and (r["2S_FU"] > base["2S_FU"]) and (r["Act1S_FU"] > base["Act1S_FU"]) and (r["EW_VL"] >= base["EW_VL"]) and (r["2S_VL"] >= base["2S_VL"] * 0.99) and (r["diff_exTop1"] > 0.0)
        r.update({"swap_id": sid, "pair_base": pbase, "family": fam, "old_atom": old_a, "new_nf": nfn, "w": w, "old_active_isval": act, "strict_isval": strict_isval, "soft_isval": soft_isval})
        rows.append(r)

    sdf = pd.DataFrame(rows)
    sdf.to_csv(OUT_DIR / "_cache/track3_swaps_supp_isval.csv", index=False)
    cols = ["swap_id", "EW_TR", "EW_VL", "EW_FU", "2S_TR", "2S_VL", "2S_FU", "Act1S_TR", "Act1S_VL", "Act1S_FU", "P5P10_FU", "diff_days", "diff_exTop1", "strict_isval", "soft_isval"]
    print(sdf.sort_values(["strict_isval", "soft_isval", "EW_FU"], ascending=[False, False, False])[cols].to_string(index=False))


if __name__ == "__main__":
    main()

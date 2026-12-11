#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_loo_ablation_isval.py — Part 1: Full Layer A/B/C LOO ablation on IS+VAL ONLY."""
from __future__ import annotations

import numpy as np
import pandas as pd

from track3_common import ref, rext, s4a, eval_dev25
from step0_verify_baseline_and_nf_gate0 import OUT_DIR, build_and_cache_step0
from l51_layer_builder import build_l51_modular
from layer_c_atoms import compute_layer_c_atoms


def _s12(mo: pd.Series, cond: np.ndarray) -> float:
    s = pd.Series(cond.astype(float)).groupby(mo.values).mean()
    return round(float(s.max() - s.min()), 4) if len(s) == 12 else 9.99


def _classify(r: dict, base: dict, s12: float) -> str:
    d_ew_tr = r["EW_TR"] - base["EW_TR"]
    d_ew_vl = r["EW_VL"] - base["EW_VL"]
    d_2s_tr = r["2S_TR"] - base["2S_TR"]
    d_2s_vl = r["2S_VL"] - base["2S_VL"]
    d_a_fu = r["Act1S_FU"] - base["Act1S_FU"]
    if r["diff_days"] == 0 or (d_ew_tr >= 0 and d_ew_vl >= 0 and d_2s_tr >= 0 and d_2s_vl >= 0 and d_a_fu >= 0):
        return "PRUNE_ZERO_OR_BETTER"
    if (d_ew_tr < 0 and d_ew_vl < 0) or (r["EW_FU"] < base["EW_FU"] * 0.90 and r["2S_FU"] < base["2S_FU"] * 0.90 and r["diff_exTop1"] < 0):
        return "SEASONAL_CORE" if (np.isfinite(s12) and s12 > 0.35) else "IRON_SOLID"
    return "MIXED_OR_SEASONAL" if (np.isfinite(s12) and s12 > 0.35) else "MIXED_MARGINAL"


def main() -> None:
    df, feat = build_and_cache_step0(force=False)
    m_dev = df["date"].astype(str).to_numpy() <= "2025-12-31"
    df_dev = df.loc[m_dev].reset_index(drop=True)
    feat_dev = feat.loc[m_dev].reset_index(drop=True)
    px_dev = ref._get_px("2025-12-31")
    bun_dev = s4a.build_pit_bundle(df_dev, px_dev, "2025-12-31", s4a.build_m2_seesaw_pit(px_dev, "2025-12-31"), s4a.build_m3_resid_pit(px_dev, "2025-12-31"))

    sp_base = build_l51_modular(df_dev, feat_dev, bun_dev)
    i1 = int(np.searchsorted(px_dev["dates"], "2025-12-31", side="right")) - 1
    top1_b, pool_b, sig_ti_b, _, _, hd_b, jj_b = ref._pick_and_sort_pool(df_dev, sp_base["sc"], sp_base["hd"], None, None, -2.0, 4.5, 95.0, sp_base["tr"], sp_base["tie"], None, i1)
    _, _, tr30_b, _, _, _ = rext._build_ew_and_traces(px_dev, df_dev, top1_b, pool_b, sig_ti_b, jj_b, hd_b, None, None, i1)
    base = eval_dev25(df_dev, px_dev, sp_base["sc"], sp_base["hd"], sp_base["tr"], sp_base["tie"], None, top1_b, tr30_b, run_mc=True, run_80=True)

    d_s = df_dev["date"].astype(str)
    pm = (~((d_s >= "2024-09-24") & (d_s <= "2024-10-10"))).to_numpy() & (feat_dev["sc0"].fillna(-1e9).to_numpy() >= 80.0) & (feat_dev["br0_f5a"].fillna("") != "ROT").to_numpy()
    mo = d_s.str[5:7].loc[pm]
    zs_w = d_s.to_numpy() >= "2025-05-15"
    s12_map = {
        "M1a_POL_STRICT_KICK": _s12(mo, (df_dev.loc[pm, "abps"] < 3.5).to_numpy()),
        "M1_GT180_PEN3": _s12(mo, (df_dev.loc[pm, "amt_yi"] > 180.0).to_numpy()),
        "M4a_US_SV30_PLUS4": _s12(mo, ((bun_dev["sv_org_30d"][pm] >= 20) | (bun_dev["sv_cnt_30d"][pm] >= 2))),
        "M4b_POL_BT3_RFM60": _s12(mo, (bun_dev["bt_inst_rfm_pct_60d"][pm] > 0.5)),
        "M5a_ZSXQ_C25": _s12(mo, (zs_w[pm] & (df_dev.loc[pm, "zsxq_cnt30"].to_numpy() > 25))),
        "C6_NONPOL_V1D": _s12(mo, ((feat_dev.loc[pm, "_prev_avm"] < 1.5) & (feat_dev.loc[pm, "_avm"] >= 1.8)).to_numpy()),
        "L48_CR350": _s12(mo, (df_dev.loc[pm, "fund_full_cnt"] >= 350).to_numpy()),
        "L48_PM_NH": _s12(mo, (df_dev.loc[pm, "pm_nh"] >= 1).to_numpy()),
        "L48_POL_B0": _s12(mo, (df_dev.loc[pm, "brok_cnt_90d"] == 0).to_numpy()),
        "C_POL_FC_PWL": _s12(mo, (df_dev.loc[pm, "fund_cnt"] >= 30).to_numpy()),
        "C_SG_T4_PWL": _s12(mo, (df_dev.loc[pm, "t2_dual_t4"] >= 60).to_numpy()),
        "C_PB_T4_PWL": _s12(mo, (df_dev.loc[pm, "t2_dual_t4"] >= 60).to_numpy()),
        "C_PB_ABPS_PWL": _s12(mo, (df_dev.loc[pm, "abps"] >= 10).to_numpy()),
    }

    lc = compute_layer_c_atoms(df_dev, feat_dev)
    specs = [("BASE", "L51_BASELINE", {}, {}, None)]
    for k in ("M1a_POL_STRICT_KICK", "M1_GT180_PEN3", "M4a_US_SV30_PLUS4", "M4b_POL_BT3_RFM60", "M5a_ZSXQ_C25", "M5a_HOT_C25", "M5a_SIL_M2", "POL_LONE_WOLF_N1", "C6_NONPOL_V1D", "L5_UNCLAMP"):
        specs.append(("LayerA_L5", f"NO_{k}", {k}, {}, None))
    for k in ("L48_ZSXQ_SIL", "L48_POL_B0", "L48_SG_BROK", "L48_PB_LHBI", "L48_PB_BROK", "L48_PB_B0", "L48_US_BROK", "L48_US_B0", "L48_CR350", "L48_PM_NH", "L48_HN_VETO"):
        specs.append(("LayerB_L48", f"NO_{k}", {}, {k}, None))
    specs.append(("LayerB_L48", "NO_L48_ALL_BROK", {}, {"L48_POL_B0", "L48_SG_BROK", "L48_PB_BROK", "L48_PB_B0", "L48_US_BROK", "L48_US_B0"}, None))
    specs.append(("LayerB_L48", "NO_L48_ALL_ATTN", {}, {"L48_ZSXQ_SIL", "L48_POL_B0", "L48_SG_BROK", "L48_PB_LHBI", "L48_PB_BROK", "L48_PB_B0", "L48_US_BROK", "L48_US_B0", "L48_CR350", "L48_PM_NH", "L48_HN_VETO"}, None))
    for k, vec in lc.items():
        specs.append(("LayerC_L46", f"NO_{k}", {}, {}, -vec))

    rows = []
    for layer, aid, off_m, off_8, d_sc0 in specs:
        sp = build_l51_modular(df_dev, feat_dev, bun_dev, off_mods=off_m, off_l48=off_8, sc0_delta=d_sc0)
        r = eval_dev25(df_dev, px_dev, sp["sc"], sp["hd"], sp["tr"], sp["tie"], None, top1_b, tr30_b, run_mc=True, run_80=True)
        raw_k = aid.removeprefix("NO_")
        s12 = s12_map.get(raw_k, np.nan)
        r.update({
            "layer": layer, "atom_id": aid, "s12_spread": s12,
            "dEW_TR": round(r["EW_TR"] - base["EW_TR"], 2), "dEW_VL": round(r["EW_VL"] - base["EW_VL"], 2), "dEW_FU": round(r["EW_FU"] - base["EW_FU"], 2),
            "d2S_TR": round(r["2S_TR"] - base["2S_TR"], 2), "d2S_VL": round(r["2S_VL"] - base["2S_VL"], 2), "d2S_FU": round(r["2S_FU"] - base["2S_FU"], 2),
            "dAct_TR": round(r["Act1S_TR"] - base["Act1S_TR"], 2), "dAct_VL": round(r["Act1S_VL"] - base["Act1S_VL"], 2), "dAct_FU": round(r["Act1S_FU"] - base["Act1S_FU"], 2),
            "dEx3_FU": round(r["Ex3_FU"] - base["Ex3_FU"], 2), "dP5P10": round(r["P5P10_FU"] - base["P5P10_FU"], 2),
            "verdict": "BASELINE" if layer == "BASE" else _classify(r, base, s12),
        })
        rows.append(r)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "l51_loo_weak_atoms_map.csv", index=False)
    cols = ["layer", "atom_id", "EW_TR", "EW_VL", "EW_FU", "2S_FU", "Act1S_FU", "Ex3_FU", "P5P10_FU", "diff_days", "diff_exTop1", "s12_spread", "verdict"]
    print(out_df.sort_values(["layer", "dEW_FU"], ascending=[True, False])[cols].to_string(index=False))


if __name__ == "__main__":
    main()

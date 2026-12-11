#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""swap_specs.py — Parameterized 1-for-1 Track 3 swap & pure-prune registry (Delta DOF <= 0)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_swap_registry(df: pd.DataFrame, feat: pd.DataFrame, lc: dict[str, np.ndarray]) -> list[tuple]:
    """Return (swap_id, family, old_atom, new_nf, w, old_active_isval, off_m, off_8, d_sc0_fn, d_post_fn, c6_fn)."""
    br = feat["br0_f5a"].fillna(df["br_l48"]).to_numpy()
    is_pol, is_sg, is_pb, is_us = br == "POL", br == "SG", br == "PB", br == "US"
    is_off = is_sg | is_pb | is_us
    avm, pavm = feat["_avm"].to_numpy(np.float64), feat["_prev_avm"].to_numpy(np.float64)
    sc0 = feat["sc0"].fillna(-1e9).to_numpy(np.float64)

    nf = {c: feat[c].to_numpy(np.float64) for c in feat.columns if c.startswith("NF")}
    specs: list[tuple] = []

    def add_post(sid, fam, old_a, new_nf, ws, act, om, o8, vec_fn):
        for w in ws:
            specs.append((f"{sid}_w{w:g}", fam, old_a, new_nf, w, act, om, o8, None, (lambda w_=w, f_=vec_fn: f_(w_)), None))

    def add_sc0(sid, fam, old_a, new_nf, ws, act, vec_fn):
        for w in ws:
            specs.append((f"{sid}_w{w:g}", fam, old_a, new_nf, w, act, set(), set(), (lambda w_=w, f_=vec_fn: f_(w_)), None, None))

    # S1: Liquidity / Mega-cap / Turnover
    add_post("S1a_M1GT180_NF04CAP", "S1_LIQ", "M1_GT180_PEN3", "NF04_AMT_PCT_RK", [4.0, 5.0, 6.0], 0, {"M1_GT180_PEN3"}, set(), lambda w: np.where(is_pol, -w * np.maximum(0.0, nf["NF04_AMT_PCT_RK"] - 0.90) / 0.10, 0.0))
    add_post("S1b_M1GT180_NF04BELL", "S1_LIQ", "M1_GT180_PEN3", "NF04_AMT_PCT_RK", [3.2, 4.0, 4.8], 0, {"M1_GT180_PEN3"}, set(), lambda w: w * (0.5 - np.abs(nf["NF04_AMT_PCT_RK"] - 0.72)))
    add_sc0("S1c_PBABPS_NF04", "S1_LIQ", "C_PB_ABPS_PWL", "NF04_AMT_PCT_RK", [6.4, 8.0, 9.6], 1, lambda w: -lc["C_PB_ABPS_PWL"] + np.where(is_pb, 8.0 + w * (1.0 - 2.0 * np.abs(nf["NF04_AMT_PCT_RK"] - 0.70)), 0.0))
    add_post("S1d_M1a_NF07MOD", "S1_LIQ", "M1a_POL_STRICT_KICK", "NF07_MOD_TURNOVER", [2.4, 3.0, 3.6], 0, {"M1a_POL_STRICT_KICK"}, set(), lambda w: w * (nf["NF07_MOD_TURNOVER"] - 0.5))
    add_sc0("S1e_RTURN_NF07MOD", "S1_LIQ", "C_RTURN_PWL", "NF07_MOD_TURNOVER", [8.0, 10.0, 12.0], 1, lambda w: -lc["C_RTURN_PWL"] + (-4.0 + w * nf["NF07_MOD_TURNOVER"]))
    add_post("S1f_M1a_NF07b1535", "S1_LIQ", "M1a_POL_STRICT_KICK", "NF07b_RTURN_15_35", [2.4, 3.0, 3.6], 0, {"M1a_POL_STRICT_KICK"}, set(), lambda w: w * (nf["NF07b_RTURN_15_35"] - 0.3))

    # S2: Fund Coverage & Top50 PM Consensus
    add_sc0("S2a_POLFC_NF01RK", "S2_FUND", "C_POL_FC_PWL", "NF01_FC_STRICT_PCT_RK", [9.6, 12.0, 14.4], 1, lambda w: -lc["C_POL_FC_PWL"] + np.where(is_pol, 5.0 + w * nf["NF01_FC_STRICT_PCT_RK"], 0.0))
    add_post("S2b_CR350_NF01RK", "S2_FUND", "L48_CR350", "NF01_FC_STRICT_PCT_RK", [3.2, 4.0, 4.8], 1, set(), {"L48_CR350"}, lambda w: w * (nf["NF01_FC_STRICT_PCT_RK"] - 0.6))
    add_post("S2c_PMNH_NF02PM50", "S2_FUND", "L48_PM_NH", "NF02_TOP50_PM_CNT", [1.6, 2.0, 2.4], 1, set(), {"L48_PM_NH"}, lambda w: np.where(is_off, w * np.where(nf["NF02_TOP50_PM_CNT"] >= 2.0, 2.0, np.where(nf["NF02_TOP50_PM_CNT"] >= 1.0, 1.25, 0.0)), 0.0))
    add_sc0("S2d_POLFC_NF02PM50", "S2_FUND", "C_POL_FC_PWL", "NF02_TOP50_PM_CNT", [2.4, 3.0, 3.6], 1, lambda w: -lc["C_POL_FC_PWL"] + np.where(is_pol, 6.0 + w * np.clip(nf["NF02_TOP50_PM_CNT"], 0.0, 4.0), 0.0))
    add_post("S2e_CR350_NF02PM50", "S2_FUND", "L48_CR350", "NF02_TOP50_PM_CNT", [1.2, 1.5, 1.8], 1, set(), {"L48_CR350"}, lambda w: w * (np.clip(nf["NF02_TOP50_PM_CNT"], 0.0, 3.0) - 1.0))

    # S3: Theme Track4 & Inst LHB Net (ZERO fwd_*)
    add_sc0("S3a_PBT4_NF05RK", "S3_T4INST", "C_PB_T4_PWL", "NF05_T2_TRACK4_PCT_RK", [20.8, 26.0, 31.2], 1, lambda w: -lc["C_PB_T4_PWL"] + np.where(is_pb, -10.0 + w * nf["NF05_T2_TRACK4_PCT_RK"], 0.0))
    add_sc0("S3b_SGT4_NF05RK", "S3_T4INST", "C_SG_T4_PWL", "NF05_T2_TRACK4_PCT_RK", [19.2, 24.0, 28.8], 1, lambda w: -lc["C_SG_T4_PWL"] + np.where(is_sg, -8.0 + w * nf["NF05_T2_TRACK4_PCT_RK"], 0.0))
    add_post("S3c_M4b_NF05RK", "S3_T4INST", "M4b_POL_BT3_RFM60", "NF05_T2_TRACK4_PCT_RK", [4.0, 5.0, 6.0], 1, {"M4b_POL_BT3_RFM60"}, set(), lambda w: np.where(is_pol, w * (nf["NF05_T2_TRACK4_PCT_RK"] - 0.5), 0.0))
    add_post("S3d_M4b_NF09LHB", "S3_T4INST", "M4b_POL_BT3_RFM60", "NF09_INST_LHB_NET", [2.4, 3.0, 3.6], 1, {"M4b_POL_BT3_RFM60"}, set(), lambda w: np.where(is_pol, w * nf["NF09_INST_LHB_NET"], 0.0))
    add_post("S3e_PBLHBI_NF09LHB", "S3_T4INST", "L48_PB_LHBI", "NF09_INST_LHB_NET", [2.4, 3.0, 3.6], 1, set(), {"L48_PB_LHBI"}, lambda w: np.where(is_pb, w * nf["NF09_INST_LHB_NET"], 0.0))
    add_sc0("S3f_INST_NF09LHB", "S3_T4INST", "C_INST_BONUS", "NF09_INST_LHB_NET", [4.0, 5.0, 6.0], 1, lambda w: -lc["C_INST_BONUS"] + w * np.maximum(nf["NF09_INST_LHB_NET"], 0.0))
    add_sc0("S3g_PBT4_NF05bDUAL", "S3_T4INST", "C_PB_T4_PWL", "NF05b_DUAL_T4_PCT_RK", [20.8, 26.0, 31.2], 1, lambda w: -lc["C_PB_T4_PWL"] + np.where(is_pb, -10.0 + w * nf["NF05b_DUAL_T4_PCT_RK"], 0.0))

    # S4: Lasa & Early-Seal Gene
    add_post("S4a_PBLHBI_NF08LASA", "S4_GENE", "L48_PB_LHBI", "NF08_LOW_LASA", [3.2, 4.0, 4.8], 1, set(), {"L48_PB_LHBI"}, lambda w: -w * (1.0 - nf["NF08_LOW_LASA"]))
    add_post("S4b_USBROK_NF08LASA", "S4_GENE", "L48_US_BROK", "NF08_LOW_LASA", [4.0, 5.0, 6.0], 1, set(), {"L48_US_BROK"}, lambda w: -w * (1.0 - nf["NF08_LOW_LASA"]))
    add_sc0("S4c_EXTZT_NF12ES20", "S4_GENE", "C_SG_PB_EXTZT", "NF12_EARLY_SEAL_GENE_20D", [2.4, 3.0, 3.6], 1, lambda w: -lc["C_SG_PB_EXTZT"] + np.where(is_sg | is_pb, w * nf["NF12_EARLY_SEAL_GENE_20D"], 0.0))
    add_post("S4d_M5aC25_NF12ES20", "S4_GENE", "M5a_ZSXQ_C25", "NF12_EARLY_SEAL_GENE_20D", [1.6, 2.0, 2.4], 1, {"M5a_ZSXQ_C25"}, set(), lambda w: w * np.clip(nf["NF12_EARLY_SEAL_GENE_20D"], 0.0, 3.0))
    add_post("S4e_USBROK_NF12ES20", "S4_GENE", "L48_US_BROK", "NF12_EARLY_SEAL_GENE_20D", [1.6, 2.0, 2.4], 1, set(), {"L48_US_BROK"}, lambda w: w * np.clip(nf["NF12_EARLY_SEAL_GENE_20D"], 0.0, 3.0))

    # S5: C6_NONPOL_V1D vs NF10_CONT_VOL_CONFIRM head-to-head + M4a/USBROK swaps
    add_post("S5a_C6_NF10BON", "S5_VOL", "C6_NONPOL_V1D", "NF10_CONT_VOL_CONFIRM", [3.2, 4.0, 4.8], 1, {"C6_NONPOL_V1D"}, set(), lambda w: np.where(~is_pol, w * nf["NF10_CONT_VOL_CONFIRM"], 0.0))
    add_post("S5b_C6_NF10SOFT", "S5_VOL", "C6_NONPOL_V1D", "NF10_CONT_VOL_CONFIRM", [4.0, 6.0, 8.0], 1, {"C6_NONPOL_V1D"}, set(), lambda w: np.where((~is_pol) & (avm >= 1.5) & (nf["NF10_CONT_VOL_CONFIRM"] == 0.0), -w, 0.0))
    add_post("S5c_M4a_NF10BON", "S5_VOL", "M4a_US_SV30_PLUS4", "NF10_CONT_VOL_CONFIRM", [3.2, 4.0, 4.8], 1, {"M4a_US_SV30_PLUS4"}, set(), lambda w: w * nf["NF10_CONT_VOL_CONFIRM"])
    add_post("S5d_USBROK_NF10BON", "S5_VOL", "L48_US_BROK", "NF10_CONT_VOL_CONFIRM", [2.4, 3.0, 3.6], 1, set(), {"L48_US_BROK"}, lambda w: w * nf["NF10_CONT_VOL_CONFIRM"])

    # S6: Remaining NF03/NF06/NF11/NF13 & top NF into weak LOO modules (L48_US_BROK, M1_GT180, L48_HN_VETO, C_PB_DMA20)
    add_post("S6a_USBROK_NF03MRG", "S6_WEAKLOO", "L48_US_BROK", "NF03_MARGIN_ELIG", [2.4, 3.0, 3.6], 1, set(), {"L48_US_BROK"}, lambda w: w * (nf["NF03_MARGIN_ELIG"] - 0.5))
    add_post("S6b_M1_NF03MRG", "S6_WEAKLOO", "M1_GT180_PEN3", "NF03_MARGIN_ELIG", [2.4, 3.0, 3.6], 0, {"M1_GT180_PEN3"}, set(), lambda w: w * (nf["NF03_MARGIN_ELIG"] - 0.5))
    add_sc0("S6c_PBDMA20_NF06", "S6_WEAKLOO", "C_PB_DMA20_PWL", "NF06_NEAR_MA20_BAND", [9.6, 12.0, 14.4], 1, lambda w: -lc["C_PB_DMA20_PWL"] + np.where(is_pb, w * nf["NF06_NEAR_MA20_BAND"], 0.0))
    add_post("S6d_USBROK_NF06", "S6_WEAKLOO", "L48_US_BROK", "NF06_NEAR_MA20_BAND", [2.4, 3.0, 3.6], 1, set(), {"L48_US_BROK"}, lambda w: w * (nf["NF06_NEAR_MA20_BAND"] - 0.5))
    add_post("S6e_USBROK_NF06c", "S6_WEAKLOO", "L48_US_BROK", "NF06c_MA20_PROX", [3.2, 4.0, 4.8], 1, set(), {"L48_US_BROK"}, lambda w: w * (nf["NF06c_MA20_PROX"] - 0.5))
    add_post("S6f_USBROK_NF11GAP", "S6_WEAKLOO", "L48_US_BROK", "NF11_OPEN_GAP_DISCIPLINE", [2.4, 3.0, 3.6], 1, set(), {"L48_US_BROK"}, lambda w: w * (nf["NF11_OPEN_GAP_DISCIPLINE"] - 0.5))
    add_post("S6g_HNVETO_NF11GAP", "S6_WEAKLOO", "L48_HN_VETO", "NF11_OPEN_GAP_DISCIPLINE", [2.4, 3.0, 3.6], 1, set(), {"L48_HN_VETO"}, lambda w: w * (nf["NF11_OPEN_GAP_DISCIPLINE"] - 0.5))
    add_post("S6h_USBROK_NF13BRD", "S6_WEAKLOO", "L48_US_BROK", "NF13_LOW_BREADTH_INVERSE", [3.2, 4.0, 4.8], 1, set(), {"L48_US_BROK"}, lambda w: np.where(~is_pol, w * nf["NF13_LOW_BREADTH_INVERSE"], 0.0))
    add_post("S6i_M4a_NF13BRD", "S6_WEAKLOO", "M4a_US_SV30_PLUS4", "NF13_LOW_BREADTH_INVERSE", [4.0, 5.0, 6.0], 1, {"M4a_US_SV30_PLUS4"}, set(), lambda w: np.where((~is_pol) & (sc0 >= 91.0), w * nf["NF13_LOW_BREADTH_INVERSE"], 0.0))
    add_post("S6j_USBROK_NF01RK", "S6_WEAKLOO", "L48_US_BROK", "NF01_FC_STRICT_PCT_RK", [2.4, 3.0, 3.6], 1, set(), {"L48_US_BROK"}, lambda w: w * (nf["NF01_FC_STRICT_PCT_RK"] - 0.5))
    add_post("S6k_USBROK_NF02PM50", "S6_WEAKLOO", "L48_US_BROK", "NF02_TOP50_PM_CNT", [1.2, 1.5, 1.8], 1, set(), {"L48_US_BROK"}, lambda w: w * np.clip(nf["NF02_TOP50_PM_CNT"], 0.0, 3.0))
    add_post("S6l_USBROK_NF05RK", "S6_WEAKLOO", "L48_US_BROK", "NF05_T2_TRACK4_PCT_RK", [3.2, 4.0, 4.8], 1, set(), {"L48_US_BROK"}, lambda w: w * (nf["NF05_T2_TRACK4_PCT_RK"] - 0.5))

    # S7: Pure ablation pruning controls (Delta DOF < 0)
    for sid, old_a, om, o8 in [
        ("S7a_PRUNE_DEAD_M1", "M1a+M1_GT180", {"M1a_POL_STRICT_KICK", "M1_GT180_PEN3"}, set()),
        ("S7b_PRUNE_US_BROK", "L48_US_BROK", set(), {"L48_US_BROK"}),
        ("S7c_PRUNE_HN_VETO", "L48_HN_VETO", set(), {"L48_HN_VETO"}),
        ("S7d_PRUNE_M4a", "M4a_US_SV30_PLUS4", {"M4a_US_SV30_PLUS4"}, set()),
        ("S7e_PRUNE_NPOL2", "POL_LONE_WOLF_N1", {"POL_LONE_WOLF_N1"}, set()),
    ]:
        specs.append((sid, "S7_PRUNE", old_a, "NONE", 0.0, 1, om, o8, None, None, None))
    return specs

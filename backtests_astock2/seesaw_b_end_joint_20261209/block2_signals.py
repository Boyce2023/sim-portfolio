"""Block 2 strictly causal signal builder for Green Wipeout + NT/Broad-Base Bottoms."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def build_b2_signals(pan: pd.DataFrame) -> dict[str, np.ndarray]:
    gs = ((pan["cand34_cnt"] >= 3) & (pan["promo34_cnt"] == 0) & (pan["c3_ret"] <= 0)).to_numpy(bool)
    gr = ((pan["cand34_cnt"] >= 3) & (pan["promo34_rate"] <= 0.25) & (pan["c3_ret"] <= 0)).to_numpy(bool)

    nt_f20 = (pan["etf_nt_weighted_flow_yi"] >= 20.0).fillna(False).to_numpy(bool)
    nt_f30 = (pan["etf_nt_weighted_flow_yi"] >= 30.0).fillna(False).to_numpy(bool)
    spk12 = (pan["etf_spk_max"] >= 1.2).fillna(False).to_numpy(bool)
    spk13 = (pan["etf_spk_max"] >= 1.3).fillna(False).to_numpy(bool)
    v3_45 = (pan["v3_score_eod"] >= 45.0).fillna(False).to_numpy(bool)
    v3_60 = (pan["v3_score_eod"] >= 60.0).fillna(False).to_numpy(bool)
    p2_5d = (pan["p2_5td"] == 1).to_numpy(bool)
    nt_union = nt_f30 | spk13 | v3_45 | p2_5d

    c3_lt_ma20 = (pan["c3_close"] < pan["c3_ma20"]).fillna(False).to_numpy(bool)
    c3_dd5 = (pan["bench_dd_60d"] <= -0.05).fillna(False).to_numpy(bool)
    c1k_dd8 = (pan["c1k_dd60"] <= -0.08).fillna(False).to_numpy(bool)
    shrink_weak = ((pan["amount_ratio_20d"] <= 0.90) & (pan["c3_close"] < pan["c3_ma20"])).fillna(False).to_numpy(bool)
    c3_weak_spk = c3_lt_ma20 & spk12
    ice_up25 = (pan["up_ratio"] <= 0.25).fillna(False).to_numpy(bool)

    pf7b_gate = (
        p2_5d
        | (pan["c3_ret"] >= 0.015).fillna(False).to_numpy(bool)
        | (pan["up_ratio"] >= 0.80).fillna(False).to_numpy(bool)
        | (pan["ew_dd20_dp"] <= -0.12).fillna(False).to_numpy(bool)
    )

    sigs: dict[str, np.ndarray] = {}
    for bnm, bm in [("GS", gs), ("GR", gr)]:
        sigs[f"{bnm}_ONLY"] = bm
        sigs[f"{bnm}_NT_FLOW20"] = bm & nt_f20
        sigs[f"{bnm}_NT_FLOW30"] = bm & nt_f30
        sigs[f"{bnm}_ETF_SPK12"] = bm & spk12
        sigs[f"{bnm}_V3_45"] = bm & v3_45
        sigs[f"{bnm}_P2_5D"] = bm & p2_5d
        sigs[f"{bnm}_NT_UNION"] = bm & nt_union
        sigs[f"{bnm}_SHRINK_WEAK"] = bm & shrink_weak
        sigs[f"{bnm}_C3_LT_MA20"] = bm & c3_lt_ma20
        sigs[f"{bnm}_DD60_5"] = bm & c3_dd5
        sigs[f"{bnm}_C1K_DD60_8"] = bm & c1k_dd8
        sigs[f"{bnm}_C3_WEAK_SPK"] = bm & c3_weak_spk
        sigs[f"{bnm}_ICE_UP25"] = bm & ice_up25

    sigs["BENCH_V3_60"] = v3_60
    sigs["BENCH_PF7B_GATE"] = pf7b_gate
    return sigs

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l51_layer_builder.py — Exact modular L4.7->L4.8->L5.0->L5.1 builder for Layer A/B/C LOO & 1-for-1 swaps."""
from __future__ import annotations

import numpy as np
import pandas as pd

from track3_common import s4a


def _clamp95(sc: np.ndarray, mask: np.ndarray, delta: np.ndarray | float) -> None:
    m = mask & (sc >= 95.0)
    d = delta[m] if np.ndim(delta) > 0 else delta
    sc[m] = np.maximum(sc[m] + d, 95.01)


def _npol_ge2(dates_s: pd.Series, sc: np.ndarray, br: np.ndarray) -> np.ndarray:
    m_p = (br == "POL") & (sc >= 95.0)
    dc = dates_s[m_p].value_counts()
    keep = dates_s.isin(dc[dc >= 2].index).to_numpy()
    return np.where(m_p & (~keep), -1e9, sc).copy()


def build_l51_modular(
    df: pd.DataFrame, feat: pd.DataFrame, bun: dict[str, np.ndarray],
    off_mods: set[str] | None = None, off_l48: set[str] | None = None,
    sc0_delta: np.ndarray | None = None, post_l48_delta: np.ndarray | None = None,
    post_l5_delta: np.ndarray | None = None, c6_override: np.ndarray | None = None,
    post_ge95_only: bool = True,
) -> dict[str, Any]:
    """Reconstruct exact L5.1 or ablated/swapped variant from L4.7 sc0 upward."""
    off_m = off_mods or set()
    off_8 = off_l48 or set()
    dates = df["date"].astype(str).to_numpy()
    dates_s = df["date"].astype(str)

    sc = feat["sc0"].fillna(-1e9).to_numpy(np.float64).copy()
    br = feat["br0_f5a"].fillna(df["br_l48"]).to_numpy().copy()
    tr = feat["tr0_f5a"].fillna(df["tr_l48"]).to_numpy(np.int32).copy()
    hd = feat["hd0_f5a"].fillna(df["hd_l48"]).to_numpy(np.int16).copy()
    tie = df["tie_l48"].to_numpy(np.float64).copy()
    nonrot = (sc > -1e8) & (br != "ROT")
    if sc0_delta is not None:
        sc[nonrot] += sc0_delta[nonrot]

    # Layer B: L4.8 S5_BRANCH_ABCDE_C (p_hot=0.0 matches sc_l48 with 0 mismatches)
    zwin = pd.Series(feat["zsxq_win"]).astype("boolean").fillna(False).to_numpy(bool)
    sil = zwin & ((feat["gap_any"].fillna(999.0).to_numpy(np.float64) > 14.0) | (feat["cnt30_any"].fillna(0.0).to_numpy(np.float64) < 3.0))
    lhbi = feat["lhb_inst_cnt60"].fillna(0.0).to_numpy(np.float64) >= 1.0
    b30 = feat["brok_gap"].fillna(999.0).to_numpy(np.float64) <= 30.0
    bo2 = feat["brok_n_orgs_90d"].fillna(0.0).to_numpy(np.float64) >= 2.0
    b0 = feat["brok_cnt90"].fillna(0.0).to_numpy(np.float64) == 0.0
    fc_full = feat["fc_full_f5a"].fillna(df["fund_full_cnt"]).to_numpy(np.float64)
    pm_nh = feat["pm_nh_f5a"].fillna(df["pm_nh"]).to_numpy(np.float64)
    is_pol, is_sg, is_pb, is_us = br == "POL", br == "SG", br == "PB", br == "US"
    is_off = is_sg | is_pb | is_us
    elig0 = sc >= 95.0
    cr_pen = np.clip((fc_full - 350.0) / 200.0, 0.0, 1.0) * (~is_pb) * (pm_nh == 0.0)
    pm_bon = np.where(pm_nh >= 2.0, 4.0, np.where(pm_nh >= 1.0, 2.5, 0.0))

    if "L48_ZSXQ_SIL" not in off_8:
        _clamp95(sc, sil, -5.0)
    if "L48_POL_B0" not in off_8:
        _clamp95(sc, is_pol & b0, -3.0)
    if "L48_SG_BROK" not in off_8:
        _clamp95(sc, is_sg & (b30 | bo2), 3.0)
    if "L48_PB_LHBI" not in off_8:
        _clamp95(sc, is_pb & lhbi, 3.0)
    if "L48_PB_BROK" not in off_8:
        _clamp95(sc, is_pb & (b30 | bo2), 3.0)
    if "L48_PB_B0" not in off_8:
        _clamp95(sc, is_pb & b0, -3.0)
    if "L48_US_BROK" not in off_8:
        _clamp95(sc, is_us & (b30 | bo2), 3.0)
    if "L48_US_B0" not in off_8:
        _clamp95(sc, is_us & b0, -3.0)
    if "L48_CR350" not in off_8:
        _clamp95(sc, elig0, -3.5 * cr_pen)
    if "L48_PM_NH" not in off_8:
        _clamp95(sc, is_off, pm_bon)
    if "L48_HN_VETO" not in off_8:
        hn_v = is_pb & elig0 & (df["hn_clean"].fillna(0.0).to_numpy(np.float64) >= 10.0)
        sc = np.where(hn_v, -1e9, sc)
    if post_l48_delta is not None:
        sc[nonrot] += post_l48_delta[nonrot]

    sc = np.where(br == "ROT", -1e9, sc)
    if "POL_LONE_WOLF_N1" not in off_m:
        sc = _npol_ge2(dates_s, sc, br)
    wc_ori = np.abs(sc - 95.01) < 1e-3
    df_b0 = df["brok_cnt_90d"].to_numpy(np.float64) == 0.0
    zs_df = dates >= "2025-05-15"
    sil_df = zs_df & ((df["zsxq_gap"].to_numpy(np.float64) > 14.0) | (df["zsxq_cnt30"].to_numpy(np.float64) < 3.0))
    cr_df = np.clip((df["fund_full_cnt"].to_numpy(np.float64) - 350.0) / 200.0, 0.0, 1.0) * (~is_pb) * (df["pm_nh"].to_numpy(np.float64) == 0.0)
    if "L5_UNCLAMP" not in off_m:
        if "L48_ZSXQ_SIL" not in off_8:
            sc[wc_ori & sil_df] -= 3.0
        for tag, brm in (("L48_POL_B0", is_pol), ("L48_PB_B0", is_pb), ("L48_US_B0", is_us)):
            if tag not in off_8:
                sc[wc_ori & brm & df_b0] -= 3.0
        if "L48_CR350" not in off_8:
            sc[wc_ori & (cr_df > 0.3)] -= 3.5 * cr_df[wc_ori & (cr_df > 0.3)]

    amt_yi, abps = df["amt_yi"].to_numpy(np.float64), df["abps"].to_numpy(np.float64)
    z_c30 = df["zsxq_cnt30"].to_numpy(np.float64)
    strict_kick = (abps < 3.5) & (((df_b0) & (df["fund_full_cnt"].to_numpy(np.float64) < 30.0)) | sil_df)
    if "M1a_POL_STRICT_KICK" not in off_m:
        sc = np.where(is_pol & strict_kick, -1e9, sc)
    if "M1_GT180_PEN3" not in off_m:
        sc[is_pol & (sc >= 95.0) & (amt_yi > 180.0)] -= 3.0
    if "M4a_US_SV30_PLUS4" not in off_m:
        sv30 = (bun["sv_org_30d"] >= 20) | (bun["sv_cnt_30d"] >= 2)
        sc[is_us & (sc >= 88.0) & sv30] += 4.0
    if "M4b_POL_BT3_RFM60" not in off_m:
        sc[is_pol & (sc >= 95.0) & (bun["bt_inst_rfm_pct_60d"] > 0.5)] += 3.0
    if "M5a_ZSXQ_C25" not in off_m:
        if "M5a_SIL_M2" not in off_m and "L48_ZSXQ_SIL" not in off_8:
            sc[wc_ori & sil_df & (sc > -1e8)] -= 2.0
        if "M5a_HOT_C25" not in off_m:
            sc[zs_df & (sc >= 95.0) & (z_c30 > 25.0)] += 2.0
    if post_l5_delta is not None:
        pm_ok = (sc >= 95.0) if post_ge95_only else (sc > -1e8)
        sc[pm_ok] += post_l5_delta[pm_ok]
    if "POL_LONE_WOLF_N1" not in off_m:
        sc = _npol_ge2(dates_s, sc, br)
    c6 = c6_override if c6_override is not None else ((~is_pol) & (feat["_prev_avm"].to_numpy(np.float64) < 1.5) & (feat["_avm"].to_numpy(np.float64) >= 1.8))
    if "C6_NONPOL_V1D" not in off_m:
        sc = np.where(c6, -1e9, sc)
    return {"sc": sc, "br": br, "tr": tr, "hd": hd, "tie": tie, "veto": None}

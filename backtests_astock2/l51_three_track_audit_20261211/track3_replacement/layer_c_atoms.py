#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""layer_c_atoms.py — Additive Layer C (L4.1..L4.7) PWL atom contributions on non-ROT pool."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.interp(x, xp, fp).astype(np.float64)


def compute_layer_c_atoms(df: pd.DataFrame, feat: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return exact additive score contributions inside sc0 for Layer C LOO & 1-for-1 swaps."""
    br = feat["br0_f5a"].fillna(df["br_l48"]).to_numpy()
    is_pol, is_us, is_sg, is_pb = br == "POL", br == "US", br == "SG", br == "PB"
    fc = df["fund_cnt"].fillna(0.0).to_numpy(np.float64)
    t4 = df["t2_dual_t4"].fillna(40.0).to_numpy(np.float64)
    abps = df["abps"].fillna(0.0).to_numpy(np.float64)
    inst1 = df["lhb_inst_1d"].fillna(0.0).to_numpy(np.float64)
    inst10 = df["lhb_inst_10d"].fillna(0.0).to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].fillna(0.0).to_numpy(np.float64)
    lasa5 = df["lhb_lasa_5d"].fillna(0.0).to_numpy(np.float64)
    rturn = df["real_turn"].fillna(0.0).to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].fillna(1.0).to_numpy(np.float64)
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    ext_zt = df["t2_bsub_ext_zt_sh"].fillna(0.0).to_numpy(np.float64)
    fbuw = df["fine_sub_buw"].fillna(0.5).to_numpy(np.float64)
    b2bad = df["b2_bad"].fillna(0).to_numpy(np.float64) > 0

    pol_fc = np.where(is_pol, _pwl(fc, [8.0, 30.0, 90.0], [5.0, 11.0, 17.0]), 0.0)
    sg_t4 = np.where(is_sg, _pwl(t4, [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0]), 0.0)
    pb_t4 = np.where(is_pb, _pwl(t4, [15.0, 40.0, 60.0, 80.0], [-10.0, 2.0, 10.0, 16.0]), 0.0)
    pb_abps = np.where(is_pb, _pwl(abps, [4.2, 9.0, 18.0, 30.0], [8.0, 16.0, 14.0, 6.0]), 0.0)
    inst_raw = _pwl(inst1, [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0]) + _pwl(inst10, [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])
    inst_bon = np.where(is_sg, 0.6 * inst_raw, np.where(is_pol | is_us | is_pb, 0.5 * inst_raw, 0.0))
    lasa_demine = np.where(is_pol | is_us | is_sg | is_pb, _pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0]) + _pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0]), 0.0)
    rt_pwl = (
        np.where(is_pol, _pwl(rturn, [3.0, 10.0, 18.0], [4.0, 0.0, -6.0]), 0.0)
        + np.where(is_us, _pwl(rturn, [3.0, 10.0, 22.0], [6.0, 0.0, -8.0]), 0.0)
        + np.where(is_sg, _pwl(rturn, [4.0, 10.0, 17.0, 25.0], [10.0, 10.0, 0.0, -10.0]), 0.0)
        + np.where(is_pb, _pwl(rturn, [3.0, 10.0, 18.0, 24.0], [8.0, 4.0, -4.0, -10.0]), 0.0)
    )
    pb_avm = np.where(is_pb, _pwl(avm20, [0.45, 0.72, 1.00, 1.15], [18.0, 14.0, 6.0, 0.0]), 0.0)
    pb_dma20 = np.where(is_pb, _pwl(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0]), 0.0)
    sg_pb_extzt = np.where(is_sg, _pwl(ext_zt, [0.0, 0.04, 0.10], [0.0, 8.0, 15.0]), 0.0) + np.where(is_pb, _pwl(ext_zt, [0.0, 0.04, 0.10], [0.0, 8.0, 14.0]), 0.0)
    adj_f = np.where(is_pol | is_us | is_sg | is_pb, 10.0 * (fbuw - 0.5) * 2.0, 0.0)
    w4a_adj = np.where(feat["sc0"].fillna(-1e9).to_numpy() >= 95.0, np.where(b2bad, np.minimum(adj_f, 0.0), adj_f), 0.0)

    return {
        "C_POL_FC_PWL": pol_fc, "C_SG_T4_PWL": sg_t4, "C_PB_T4_PWL": pb_t4,
        "C_ALL_T4_PWL": sg_t4 + pb_t4, "C_PB_ABPS_PWL": pb_abps, "C_INST_BONUS": inst_bon,
        "C_DEMINE_LASA": lasa_demine, "C_RTURN_PWL": rt_pwl, "C_PB_AVM_PWL": pb_avm,
        "C_PB_DMA20_PWL": pb_dma20, "C_SG_PB_EXTZT": sg_pb_extzt, "C_W4A_BUW": w4a_adj,
    }

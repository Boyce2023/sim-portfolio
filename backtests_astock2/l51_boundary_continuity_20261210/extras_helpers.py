#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Helpers for Layer-1 supplemental boundary continuity audits (B01/B04/B06/B07/B08/B09/B10/B11)."""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l51_boundary_continuity_20261210"
for _p in (str(L50_DIR), str(OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee_ext as rext  # noqa: E402
from stage4_l50_modules import _pwl, _safe_mask  # noqa: E402
from audit_layer1_decision_boundaries import compute_true_avm_pair, eval_bins, run_referee, slice_stats  # noqa: E402


def apply_npol_ge2(df: pd.DataFrame, sc: np.ndarray, br: np.ndarray, thr: float = 95.0) -> np.ndarray:
    m_p = (br == "POL") & (sc >= thr)
    if not m_p.any():
        return sc
    dc = df.loc[m_p, "date"].value_counts()
    keep_d = df["date"].isin(dc[dc >= 2].index).to_numpy()
    return np.where(m_p & (~keep_d), -1e9, sc)


def reconstruct_l51_components(df: pd.DataFrame, bun: dict[str, Any], m3: dict[str, Any], px: dict[str, Any]) -> dict[str, Any]:
    """Expose pre-veto PB HN, pre-gate M1/PF7b, pre-res_gate, and raw L5.1 components cleanly."""
    n = len(df)
    dates = df["date"].astype(str).to_numpy()
    sig_ti, jj = df["sig_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)
    m_safe = _safe_mask(df)
    abps = df["abps"].to_numpy(np.float64)
    fc, fc_full = df["fund_cnt"].to_numpy(np.float64), df["fund_full_cnt"].to_numpy(np.float64)
    lasa, lasa5 = df["lhb_lasa_1d"].to_numpy(np.float64), df["lhb_lasa_5d"].to_numpy(np.float64)
    inst1, inst10 = df["lhb_inst_1d"].to_numpy(np.float64), df["lhb_inst_10d"].to_numpy(np.float64)
    fyl, b180, t4 = df["fund_yoy_log"].to_numpy(np.float64), df["brk_180d"].to_numpy(np.float64), df["t2_dual_t4"].to_numpy(np.float64)
    sw_r20, sw2_r20 = df["sw2_pct_r20"].to_numpy(np.float64), df["sw2_r20"].to_numpy(np.float64)
    pm1_cnt, pm_nh = df["pm1_cnt"].to_numpy(np.float64), df["pm_nh"].to_numpy(np.float64)
    ew_dd20, pol_liq5, pol_res10 = df["ew_dd20"].to_numpy(np.float64), df["pol_liq_5d"].to_numpy(np.float64), df["pol_rescue_10d"].to_numpy(np.float64)
    hn_v = df["hn_clean"].to_numpy(np.float64)
    b_cnt, b_orgs, b_gap = df["brok_cnt_90d"].to_numpy(np.float64), df["brok_orgs_90d"].to_numpy(np.float64), df["brok_gap"].to_numpy(np.float64)
    lhb_cnt60 = df["lhb_inst_cnt60"].to_numpy(np.float64)
    z_win, z_gap, z_c30 = dates >= "2025-05-15", df["zsxq_gap"].to_numpy(np.float64), df["zsxq_cnt30"].to_numpy(np.float64)
    fine_sub, b2_bad = df["fine_sub_buw"].to_numpy(np.float64), df["b2_bad"].to_numpy(np.float64)
    amt_yi = df["amt_yi"].to_numpy(np.float64)

    # Raw 4-branch pre-resonance scores via l48_rec logic (reusing safe_l48 + lasa relaxed check)
    safe_l48 = m_safe & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = _pwl(lasa, [0, 7, 14, 24, 40], [0, 0, -5, -15, -26]) + _pwl(lasa5, [0, 12, 22, 35], [0, 0, -3, -8]) + df["climax_mine"].to_numpy(np.float64) * -9.0 + df["t2_any_brk"].to_numpy(np.float64) * -3.5 + _pwl(df["pol_crack_5d"].to_numpy(np.float64), [0, 1, 3], [0, -3, -7])
    inst_b = _pwl(inst1, [0, 0.02, 0.06, 0.12], [0, 4, 9, 14]) + _pwl(inst10, [0, 0.05, 0.15, 0.30], [0, 3, 6, 9])

    # Extract exact PB pre-HN score (no hn>=10 veto!)
    r20, r60, ret = df["ret20"].to_numpy(np.float64), df["ret60"].to_numpy(np.float64), df["ret1"].to_numpy(np.float64)
    dma20, dd20, hr30 = df["dist_ma20"].to_numpy(np.float64), df["dd20"].to_numpy(np.float64), df["hr30"].to_numpy(np.float64)
    avm20, rturn, is20 = df["amt_vs_ma20"].to_numpy(np.float64), df["real_turn"].to_numpy(np.float64), df["is_20cm"].to_numpy(np.float64)
    ext_zt = df["t2_bsub_ext_zt_sh"].to_numpy(np.float64)
    pb_elig = safe_l48 & (abps >= 4.2) & (df["ma20_gt_ma60"].to_numpy(np.float64) == 1) & (df["intra_sw2_rk_r20"].to_numpy(np.float64) >= 0.88) & (hr30 >= 1.50) & (r60 >= 0.45) & (r20 >= 0.08) & (sw2_r20 >= 0.025) & (ret <= 0.045) & (ret >= -0.05) & (df["is_zt"].to_numpy(np.float64) == 0) & (dma20 >= -0.015) & (dma20 <= 0.20) & (avm20 >= 0.45) & (avm20 <= 1.15) & (rturn <= 24.0) & (fc >= 5.0)
    sc_pb_raw = np.where(pb_elig, _pwl(abps, [4.2, 9, 18, 30], [8, 16, 14, 6]) + _pwl(avm20, [0.45, 0.72, 1.0, 1.15], [18, 14, 6, 0]) + _pwl(sw2_r20, [0.025, 0.10, 0.22], [6, 15, 20]) + _pwl(rturn, [3, 10, 18, 24], [8, 4, -4, -10]) + _pwl(dma20, [-0.015, 0.04, 0.12, 0.20], [14, 16, 8, 0]) + _pwl(-dd20, [0.05, 0.14, 0.24], [8, 15, 18]) + _pwl(ext_zt, [0, 0.04, 0.10], [0, 8, 14]) + _pwl(t4, [15, 40, 60, 80], [-10, 2, 10, 16]) + is20 * 16 + inst_b * 0.5 + demine - 12.0, -1e9)
    avm_c, avm_p = compute_true_avm_pair(df, px)
    return {
        "safe_l48": safe_l48, "m_safe": m_safe, "demine": demine, "inst_b": inst_b,
        "sc_pb_raw": sc_pb_raw, "avm_c": avm_c, "avm_p": avm_p,
        "z_win": z_win, "z_gap": z_gap, "z_c30": z_c30, "hn_v": hn_v,
        "b_cnt": b_cnt, "b_orgs": b_orgs, "b_gap": b_gap, "lhb_cnt60": lhb_cnt60,
        "pm_nh": pm_nh, "pm1_cnt": pm1_cnt, "fc_full": fc_full, "abps": abps, "amt_yi": amt_yi,
        "fine_sub": fine_sub, "b2_bad": b2_bad, "lasa": lasa, "fc": fc, "ew_dd20": ew_dd20,
        "pol_liq5": pol_liq5, "pol_res10": pol_res10, "sw_r20": sw_r20, "t4": t4, "b180": b180,
    }

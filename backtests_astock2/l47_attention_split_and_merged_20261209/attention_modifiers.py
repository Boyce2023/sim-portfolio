"""Atomic & combined capital-attention score modifiers for Stage 1 & Stage 2."""
from __future__ import annotations

import numpy as np


def _apply_delta(
    sc0: np.ndarray, elig_mode: str, delta: np.ndarray, clamp_95: bool,
) -> np.ndarray:
    sc = sc0.astype(np.float64, copy=True)
    if elig_mode == "pass95":
        m = sc >= 95.0
    else:
        m = sc > -1e8
    if clamp_95:
        m95 = sc >= 95.0
        sc[m95] = np.maximum(sc[m95] + delta[m95], 95.01)
    else:
        sc[m] = sc[m] + delta[m]
    return sc


def apply_stage1_variant(vid: str, sc0: np.ndarray, bun: dict[str, np.ndarray]) -> np.ndarray:
    """Apply single-factor attention variant uniformly across rows."""
    if vid == "V0_BASE":
        return sc0.astype(np.float64, copy=True)

    n = len(sc0)
    zwin = bun["zsxq_win"]
    sil = zwin & ((bun["gap_any"] > 14) | (bun["cnt30_any"] < 3))
    hot = zwin & (bun["gap_any"] <= 7) & (bun["cnt30_any"] >= 5)
    lhb1 = bun["lhb_cnt60"] >= 1
    lhbi = bun["lhb_inst_cnt60"] >= 1
    zt1 = bun["zt_cnt_60d"] >= 1
    ztsw = (bun["zt_cnt_60d"] >= 1) & (bun["zt_cnt_60d"] <= 5)
    zthi = bun["zt_cnt_60d"] >= 6
    b30 = bun["brok_gap"] <= 30
    bo2 = bun["brok_n_orgs_90d"] >= 2
    b0 = bun["brok_cnt90"] == 0
    cr_pen = np.clip((bun["fc_full"] - 350.0) / 200.0, 0.0, 1.0) * (bun["pm_nh"] == 0)
    pm_bon = np.where(bun["pm_nh"] >= 2.0, 4.0, np.where(bun["pm_nh"] >= 1.0, 2.5, 0.0))

    if vid == "A5_SIL_VETO":
        return np.where(sil, -1e9, sc0.astype(np.float64))

    d = np.zeros(n, dtype=np.float64)
    clamp = vid.endswith("_C") or vid == "A1_SIL_YIELD"
    elig = "pass95" if clamp else "all"

    if vid == "A1_SIL_YIELD":
        d = np.where(sil, -5.0, 0.0)
    elif vid == "A2_SIL_PEN3_U":
        d = np.where(sil, -3.0, 0.0)
    elif vid == "A3_SIL_PEN5_U":
        d = np.where(sil, -5.0, 0.0)
    elif vid == "A4_SIL_PEN8_U":
        d = np.where(sil, -8.0, 0.0)
    elif vid in ("A6_HOT_ADD3_C", "A7_HOT_ADD3_U"):
        d = np.where(hot, 3.0, 0.0)
    elif vid == "A8_HOT_ADD5_U":
        d = np.where(hot, 5.0, 0.0)
    elif vid in ("A9_HOT3_SIL5_C", "A10_HOT3_SIL5_U"):
        d = np.where(hot, 3.0, np.where(sil, -5.0, 0.0))
    elif vid == "B1_LHB60_ADD2_C":
        d = np.where(lhb1, 2.0, 0.0)
    elif vid in ("B2_LHB60_ADD3_C", "B3_LHB60_ADD3_U"):
        d = np.where(lhb1, 3.0, 0.0)
    elif vid == "B4_LHB60_ADD5_U":
        d = np.where(lhb1, 5.0, 0.0)
    elif vid in ("B5_LHB_INST_ADD3_C", "B6_LHB_INST_ADD3_U"):
        d = np.where(lhbi, 3.0, 0.0)
    elif vid == "B7_LHB0_PEN3_U":
        d = np.where(~lhb1, -3.0, 0.0)
    elif vid == "C1_ZT60_ADD2_C":
        d = np.where(zt1, 2.0, 0.0)
    elif vid in ("C2_ZT60_ADD3_C", "C3_ZT60_ADD3_U"):
        d = np.where(zt1, 3.0, 0.0)
    elif vid == "C4_ZT60_ADD5_U":
        d = np.where(zt1, 5.0, 0.0)
    elif vid in ("C5_ZT60_SWEET_C", "C6_ZT60_SWEET_U"):
        d = np.where(ztsw, 3.0, np.where(zthi, -3.0, 0.0))
    elif vid == "C7_ZT0_PEN3_U":
        d = np.where(~zt1, -3.0, 0.0)
    elif vid in ("D1_BROK30_ADD3_C", "D2_BROK30_ADD3_U"):
        d = np.where(b30, 3.0, 0.0)
    elif vid in ("D3_BROK_ORG2_ADD3_C", "D4_BROK_ORG2_ADD3_U"):
        d = np.where(bo2, 3.0, 0.0)
    elif vid == "D5_BROK0_PEN3_U":
        d = np.where(b0, -3.0, 0.0)
    elif vid == "D6_BROK0_PEN5_U":
        d = np.where(b0, -5.0, 0.0)
    elif vid == "D7_BROK_COMBO_C":
        d = np.where(b30 | bo2, 3.0, np.where(b0, -3.0, 0.0))
    elif vid in ("E1_CROWD350_C", "E2_CROWD350_U"):
        d = -3.5 * cr_pen
    elif vid in ("E3_PM_NH_ADD_C", "E4_PM_NH_ADD_U"):
        d = pm_bon
    elif vid == "E5_CROWD_PMNH_C":
        d = -3.5 * cr_pen + pm_bon
    else:
        raise ValueError(vid)
    return _apply_delta(sc0, elig, d, clamp)

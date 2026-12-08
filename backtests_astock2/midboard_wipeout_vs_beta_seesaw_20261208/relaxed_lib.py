"""Strict-PIT Relaxed Mid-Board Wipeout (promo<=1 & rate<=25%) feature builder & L4.7 score modifiers."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SEESAW_PQ = ROOT / "sim-portfolio/backtests_astock2/midboard_wipeout_vs_beta_seesaw_20261208/daily_seesaw_panel.parquet"

RELAX_VARIANTS = [
    "V0_BASE",
    "R1_LE1_REDVOL_1D_B3",
    "R2_LE1_REDVOL_3D_B3",
    "R3_LE1_REDVOL_5D_B3",
    "R4_LE1_REDVOL_5D_B2",
    "R5_LE1_REDVOL_5D_B5",
    "R6_LE1_REDONLY_5D_B3",
    "R7_LE1_GRNFREEZE_1D_P5",
    "R8_LE1_GRNFREEZE_3D_P5",
    "R9_LE1_GRNFREEZE_5D_P5",
    "R10_LE1_COMBO_5D_B3_P5",
    "R11_RATE25_REDVOL_5D_B3",
    "R12_RATE25_GRNFREEZE_5D_P5",
    "R13_RATE25_COMBO_5D_B3_P5",
]


def build_relaxed_daily_flags(cutoff: str) -> pd.DataFrame:
    pan = pd.read_parquet(SEESAW_PQ)
    pan = pan[pan.index <= cutoff].copy()
    pan["t50_q75"] = pan["top50_amt_sh"].rolling(120, min_periods=40).quantile(0.75)
    big_vol = pan["top50_amt_sh"] >= pan["t50_q75"]
    red_or_vol = (pan["c3_ret"] > 0) | big_vol
    grn_freeze = (pan["c3_ret"] <= 0) & (~big_vol)

    le1 = (pan["cand34_cnt"] >= 3) & (pan["promo34_cnt"] <= 1)
    r25 = (pan["cand34_cnt"] >= 3) & (pan["promo34_rate"] <= 0.25)

    for tag, cond in [
        ("le1_rv", le1 & red_or_vol),
        ("le1_ro", le1 & (pan["c3_ret"] > 0)),
        ("le1_gf", le1 & grn_freeze),
        ("r25_rv", r25 & red_or_vol),
        ("r25_gf", r25 & grn_freeze),
    ]:
        s = cond.astype(int)
        pan[f"{tag}_1d"] = s
        pan[f"{tag}_3d"] = s.rolling(3, min_periods=1).max().fillna(0).astype(int)
        pan[f"{tag}_5d"] = s.rolling(5, min_periods=1).max().fillna(0).astype(int)
    return pan


def align_relaxed_to_ctx(ctx: dict, cutoff: str) -> dict[str, np.ndarray]:
    pan = build_relaxed_daily_flags(cutoff)
    dates = list(ctx["b"]["px"]["dates"])
    ti = ctx["b"]["df"]["sig_ti"].to_numpy(np.int32)
    dt_arr = [str(dates[i])[:10] for i in ti]
    cols = [c for c in pan.columns if c.startswith(("le1_", "r25_"))]
    out = {}
    for c in cols:
        mp = pan[c].to_dict()
        out[c] = np.array([mp.get(d, 0) for d in dt_arr], dtype=np.int8)
    return out


def apply_relaxed_variant(vid: str, sc0: np.ndarray, br: np.ndarray, flg: dict[str, np.ndarray]) -> np.ndarray:
    sc = sc0.astype(np.float64).copy()
    np_m = (br != "POL") & (sc > -1e8)
    if vid == "V0_BASE":
        return sc
    rules = {
        "R1_LE1_REDVOL_1D_B3": [("le1_rv_1d", +3.0)],
        "R2_LE1_REDVOL_3D_B3": [("le1_rv_3d", +3.0)],
        "R3_LE1_REDVOL_5D_B3": [("le1_rv_5d", +3.0)],
        "R4_LE1_REDVOL_5D_B2": [("le1_rv_5d", +2.0)],
        "R5_LE1_REDVOL_5D_B5": [("le1_rv_5d", +5.0)],
        "R6_LE1_REDONLY_5D_B3": [("le1_ro_5d", +3.0)],
        "R7_LE1_GRNFREEZE_1D_P5": [("le1_gf_1d", -5.0)],
        "R8_LE1_GRNFREEZE_3D_P5": [("le1_gf_3d", -5.0)],
        "R9_LE1_GRNFREEZE_5D_P5": [("le1_gf_5d", -5.0)],
        "R10_LE1_COMBO_5D_B3_P5": [("le1_rv_5d", +3.0), ("le1_gf_5d", -5.0)],
        "R11_RATE25_REDVOL_5D_B3": [("r25_rv_5d", +3.0)],
        "R12_RATE25_GRNFREEZE_5D_P5": [("r25_gf_5d", -5.0)],
        "R13_RATE25_COMBO_5D_B3_P5": [("r25_rv_5d", +3.0), ("r25_gf_5d", -5.0)],
    }
    for col, delta in rules[vid]:
        sc[np_m & (flg[col] == 1)] += delta
    return sc

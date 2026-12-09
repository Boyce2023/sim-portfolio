"""Block 1 helper library: strict/relaxed red wipeout rules, L4.7 modifiers, Daily-EW & D15 metrics."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
JOINT_PQ = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209/joint_daily_panel.parquet"

for p in (
    "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207",
    "sim-portfolio/backtests_astock2/l47_us_chain_split_20261207",
    "sim-portfolio/backtests_astock2/l47_concept_correlation_20261207",
    "sim-portfolio/backtests_astock2/l47_missed_wave2_sub_zsxq_5m_20261204",
    "sim-portfolio/backtests_astock2/l46_pol_rerank_and_t2_branch_entry_20261204",
):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
from l43_sim_engine import _eval_exit_l43  # noqa: E402


def build_wipeout_flags(cutoff: str) -> pd.DataFrame:
    pan = pd.read_parquet(JOINT_PQ)
    pan = pan[pan.index <= cutoff].copy()
    t50_q75 = pan["top50_amt_sh"].rolling(120, min_periods=40).quantile(0.75)
    big_vol = (pan["top50_amt_sh"] >= t50_q75).fillna(False)
    red_only = pan["c3_ret"] > 0
    red_or_vol = red_only | big_vol

    s0 = (pan["cand34_cnt"] >= 3) & (pan["promo34_cnt"] == 0)
    le1 = (pan["cand34_cnt"] >= 3) & (pan["promo34_cnt"] <= 1)
    r25 = (pan["cand34_cnt"] >= 3) & (pan["promo34_rate"] <= 0.25)

    for tag, cond in [
        ("s0_ro", s0 & red_only),
        ("s0_rv", s0 & red_or_vol),
        ("le1_ro", le1 & red_only),
        ("le1_rv", le1 & red_or_vol),
        ("r25_ro", r25 & red_only),
        ("r25_rv", r25 & red_or_vol),
    ]:
        s = cond.astype(int)
        pan[f"{tag}_1d"] = s
        pan[f"{tag}_3d"] = s.rolling(3, min_periods=1).max().fillna(0).astype(int)
        pan[f"{tag}_5d"] = s.rolling(5, min_periods=1).max().fillna(0).astype(int)
    return pan


def align_flags_to_ctx(ctx: dict[str, Any], cutoff: str) -> dict[str, np.ndarray]:
    pan = build_wipeout_flags(cutoff)
    dates = list(ctx["b"]["px"]["dates"])
    ti = ctx["b"]["df"]["sig_ti"].to_numpy(np.int32)
    cols = [c for c in pan.columns if c.startswith(("s0_", "le1_", "r25_"))]
    out = {}
    for c in cols:
        mp = pan[c].to_dict()
        day_arr = np.array([mp.get(str(d)[:10], 0) for d in dates], dtype=np.int8)
        out[c] = day_arr[ti]
    return out


def build_variant_specs() -> list[tuple[str, str, float, str]]:
    """Return list of (variant_id, flag_col, delta, mode). mode in {'all_np','rank95','empty92','tier1'}."""
    return [
        ("V0_BASE", "", 0.0, "base"),
        # 1. Strict promo34==0 & c3_ret>0
        ("S_RED_1D_B3", "s0_ro_1d", 3.0, "all_np"),
        ("S_RED_3D_B3", "s0_ro_3d", 3.0, "all_np"),
        ("S_RED_5D_B1", "s0_ro_5d", 1.0, "all_np"),
        ("S_RED_5D_B2", "s0_ro_5d", 2.0, "all_np"),
        ("S_RED_5D_B3", "s0_ro_5d", 3.0, "all_np"),
        ("S_RED_5D_B4", "s0_ro_5d", 4.0, "all_np"),
        ("S_RED_5D_B5", "s0_ro_5d", 5.0, "all_np"),
        ("S_RED_5D_RANK95_B3", "s0_ro_5d", 3.0, "rank95"),
        ("S_RED_5D_EMPTY92_B3", "s0_ro_5d", 3.0, "empty92"),
        ("S_RED_5D_TIER1", "s0_ro_5d", 1.0, "tier1"),
        ("S_REDVOL_5D_B3", "s0_rv_5d", 3.0, "all_np"),
        # 2. Yesterday promo34<=1 (R1..R6 + cliff)
        ("R1_LE1_REDVOL_1D_B3", "le1_rv_1d", 3.0, "all_np"),
        ("R2_LE1_REDVOL_3D_B3", "le1_rv_3d", 3.0, "all_np"),
        ("R3_LE1_REDVOL_5D_B3", "le1_rv_5d", 3.0, "all_np"),
        ("R4_LE1_REDVOL_5D_B2", "le1_rv_5d", 2.0, "all_np"),
        ("R5_LE1_REDVOL_5D_B5", "le1_rv_5d", 5.0, "all_np"),
        ("R6_LE1_REDONLY_5D_B2", "le1_ro_5d", 2.0, "all_np"),
        ("R6_LE1_REDONLY_5D_B3", "le1_ro_5d", 3.0, "all_np"),
        ("R6_LE1_REDONLY_5D_B5", "le1_ro_5d", 5.0, "all_np"),
        ("R6_LE1_REDONLY_5D_RANK95_B3", "le1_ro_5d", 3.0, "rank95"),
        # 3. Relaxed promo34_rate<=25% (R11 + pure red cliff)
        ("R11_R25_REDVOL_5D_B2", "r25_rv_5d", 2.0, "all_np"),
        ("R11_R25_REDVOL_5D_B3", "r25_rv_5d", 3.0, "all_np"),
        ("R11_R25_REDVOL_5D_B5", "r25_rv_5d", 5.0, "all_np"),
        ("R14_R25_REDONLY_1D_B3", "r25_ro_1d", 3.0, "all_np"),
        ("R15_R25_REDONLY_3D_B3", "r25_ro_3d", 3.0, "all_np"),
        ("R16_R25_REDONLY_5D_B1", "r25_ro_5d", 1.0, "all_np"),
        ("R17_R25_REDONLY_5D_B2", "r25_ro_5d", 2.0, "all_np"),
        ("R18_R25_REDONLY_5D_B3", "r25_ro_5d", 3.0, "all_np"),
        ("R19_R25_REDONLY_5D_B4", "r25_ro_5d", 4.0, "all_np"),
        ("R20_R25_REDONLY_5D_B5", "r25_ro_5d", 5.0, "all_np"),
        ("R18_R25_REDONLY_5D_RANK95_B3", "r25_ro_5d", 3.0, "rank95"),
        ("R18_R25_REDONLY_5D_EMPTY92_B3", "r25_ro_5d", 3.0, "empty92"),
    ]


def apply_modifier(
    sc0: np.ndarray, br: np.ndarray, tr0: np.ndarray, sig_ti: np.ndarray, T: int,
    flg: dict[str, np.ndarray], flag_col: str, delta: float, mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    sc = sc0.astype(np.float64).copy()
    tr = tr0.copy()
    if mode == "base":
        return sc, tr
    hit = flg[flag_col] == 1
    np_m = (br != "POL") & (sc > -1e8)
    if mode == "all_np":
        sc[np_m & hit] += delta
    elif mode == "rank95":
        sc[np_m & hit & (sc >= 95.0)] += delta
    elif mode == "empty92":
        has_day = np.zeros(T, dtype=bool)
        m95 = sc >= 95.0
        if m95.any():
            has_day[sig_ti[m95]] = True
        empty_m = np_m & hit & (~has_day[sig_ti]) & (sc >= 92.0) & (sc < 95.0)
        sc[empty_m] += delta
    elif mode == "tier1":
        tr[np_m & hit & (sc >= 95.0)] += int(delta)
    else:
        raise ValueError(mode)
    return sc, tr

"""Physically Isolated Readout Head for Strategy 5: 缩量二波 (ERBO).

Strict physical isolation:
  - Uses ONLY W2A_Inst_T1O base scorecard (`sc_inst_t1o`), Table 2 (`mainline_reflexivity_pit.parquet`
    excluding all 7 `fwd_*` future columns), and whitelisted Table 1 (`stock_flow_chip_pit.parquet`,
    non-financial/non-valuation columns only).
  - Zero `yfinance`. Zero future columns. Zero shared scoring state with CM20 or V3.
  - All frozen parameters come strictly from R1..R9 IS+VAL_EX924 + 15-cell smoothness validation.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4B_DIR = Path(__file__).resolve().parent
COEV_DIR = W4B_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
for _p in (str(W4B_DIR), str(COEV_DIR), str(W2_DIR), str(W2_DIR / "track_erbo_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scorecards_erbo_thermo import compute_erbo_thermo_scorecards  # noqa: E402
from run_erbo_r1_to_r9 import gate_erbo, E2_EXITS  # noqa: E402

ERBO_FROZEN_SPEC: dict[str, Any] = {
    "strategy": "缩量二波 (ERBO)",
    "primary_score_col": "sc_w4b_erbo_base",
    "primary_thr": 89.5,
    "neighbor_thr": 89.0,
    "exit_mode": "W2A_BASE (E2_EXITS['BASE'])",
    "openh7_score_col": "sc_w4b_erbo_oh7",
    "openh7_thr": 88.0,
    "tie_col": "tie_thermo",
    "weights": {
        "w_q1_to_q34_decay_veto": 0.85,
        "w_sfc_dist_ma20": 0.55,
        "w_sfc_lhb_inst_net_yi": 0.50,
        "w_bsub_q1_streak": 0.40,
    },
}


def _pwl(arr: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(arr, dtype=np.float64), xp, fp), 1)


def _gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(np.float64)


def compute_erbo_readouts(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physically isolated ERBO Wave 4B scorecards on a pool with attached Table 1 & Table 2."""
    out = pd.DataFrame(index=df.index)
    if "sc_inst_t1o" not in df.columns or "tie_thermo" not in df.columns:
        sc_w2 = compute_erbo_thermo_scorecards(df, 0.80, 0.80)
        for c in sc_w2.columns:
            out[c] = sc_w2[c].to_numpy()
        base_sc = sc_w2["sc_inst_t1o"].to_numpy(np.float64)
    else:
        out["sc_inst_t1o"] = df["sc_inst_t1o"].to_numpy(np.float64)
        out["tie_thermo"] = df["tie_thermo"].to_numpy(np.float64)
        base_sc = out["sc_inst_t1o"].to_numpy(np.float64)

    # Atomic sub-engine signals (continuous 0.1-pt PWL)
    q1_decay = np.where(_gcol(df, "mr_bsub_tr_q1_to_q34") > 0.5, -4.0, 0.0)
    ma20 = _pwl(_gcol(df, "sfc_dist_ma20", 0.0), [-0.08, 0.0, 0.12, 0.30], [-2.0, 0.0, 1.4, 2.4])
    inst = _pwl(_gcol(df, "sfc_lhb_inst_net_yi", 0.0), [-0.3, 0.0, 0.3, 0.8], [-1.2, 0.0, 1.5, 3.0])
    q1_stk = _pwl(_gcol(df, "mr_bsub_q1_streak", 0.0), [0.0, 1.0, 3.0, 6.0, 9.0], [0.0, 1.8, 1.8, 0.0, -1.5])
    bsub_t2 = _pwl(_gcol(df, "mr_bsub_score_track2_money", 35.0), [20.0, 40.0, 60.0, 80.0], [-1.5, 0.0, 1.2, 2.0])
    el20 = _pwl(_gcol(df, "mr_max_el20_2d", 0.0), [0.0, 1.0, 3.0, 6.0], [-0.5, 0.3, 1.4, 2.2])

    # Primary R9-locked readout (ER3): Table 2 state transitions + Table 1 stock trend & LHB inst
    delta_primary = np.round(0.85 * q1_decay + 0.55 * ma20 + 0.50 * inst + 0.40 * q1_stk, 1)
    # Pure Table 2 readout (no Table 1)
    delta_puremr = np.round(0.90 * q1_decay + 0.50 * q1_stk + 0.45 * bsub_t2 + 0.35 * el20, 1)
    # Causal OpenH7 readout (Q2->Q1 ignition + 20cm>=0.5yi beacon + sector LHB inst count)
    q2_q1 = np.where(_gcol(df, "mr_any_q2q1") > 0.5, 3.5, 0.0)
    bcn05 = _pwl(_gcol(df, "mr_max_b05_2d", 0.0), [0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 3.5, 4.5])
    lhb_cnt = _pwl(_gcol(df, "mr_dual_F_lhb_inst_cnt_2d", 0.0), [0.0, 1.0, 3.0, 6.0], [-1.0, 0.5, 2.0, 3.5])
    delta_oh7 = np.round(0.50 * q2_q1 + 0.40 * bcn05 + 0.40 * lhb_cnt, 1)

    # Diagnostic reference: parent's a-priori Q1/Q2 + score_track4_reflex + No_SpiralBreak + bcn08
    t4_s = _pwl(_gcol(df, "mr_dual_score_track4_reflex", 32.0), [15.0, 32.0, 50.0, 72.0], [-2.5, -0.3, 1.5, 3.0])
    q12 = np.where((_gcol(df, "mr_any_q1") > 0.5) | (_gcol(df, "mr_any_q2") > 0.5), 1.5, -1.0)
    nobrk = np.where(_gcol(df, "mr_any_brk") > 0.5, -3.5, 0.3)
    bcn08 = _pwl(_gcol(df, "mr_max_b08_2d", 0.0), [0.0, 1.0, 2.0], [0.0, 2.2, 4.0])
    delta_h_parent = np.round(0.50 * t4_s + 0.50 * q12 + 0.50 * nobrk + 0.50 * bcn08, 1)

    out["delta_erbo_primary"] = delta_primary
    out["delta_erbo_puremr"] = delta_puremr
    out["delta_erbo_oh7"] = delta_oh7
    out["delta_erbo_parent_h"] = delta_h_parent

    out["sc_w4b_erbo_base"] = np.round(np.clip(base_sc + delta_primary, 0.0, 100.0), 1)
    out["sc_w4b_erbo_puremr"] = np.round(np.clip(base_sc + delta_puremr, 0.0, 100.0), 1)
    out["sc_w4b_erbo_oh7"] = np.round(np.clip(base_sc + delta_oh7, 0.0, 100.0), 1)
    out["sc_w4b_erbo_parent_h"] = np.round(np.clip(base_sc + delta_h_parent, 0.0, 100.0), 1)
    return out


def compute_erbo_with_weight(df: pd.DataFrame, base_col: str, delta_col: str, weight_mult: float) -> np.ndarray:
    base_v = pd.to_numeric(df[base_col], errors="coerce").to_numpy(np.float64)
    delta_v = pd.to_numeric(df[delta_col], errors="coerce").fillna(0.0).to_numpy(np.float64)
    return np.round(np.clip(base_v + float(weight_mult) * delta_v, 0.0, 100.0), 1)


def get_erbo_gate(df: pd.DataFrame) -> np.ndarray:
    return np.asarray(gate_erbo(df, 0.50, 1e9), dtype=bool)

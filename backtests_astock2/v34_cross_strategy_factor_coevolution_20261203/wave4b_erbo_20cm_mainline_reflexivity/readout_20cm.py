"""Physically Isolated Readout Head for Strategy 6: 20cm补涨 (CM20).

Strict naming & isolation rules:
  - This module is exclusively for Strategy 6 「20cm补涨」 (NOT 「独立20cm」 and NOT 「20cm错杀」).
  - Uses ONLY W2A CM20 base scorecards (`sc_inst_t1o`, `sc_final_eod`, `sc_inst_eod`), Table 2
    (`mainline_reflexivity_pit.parquet` excluding all 7 `fwd_*` future columns), and whitelisted
    Table 1 (`stock_flow_chip_pit.parquet`, non-financial/non-valuation columns only).
  - `F_beacon_20cm_08_*` and `F_beacon_20cm_05_*` are used strictly as sector-level institutional
    beacon context features from Table 2.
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
for _p in (str(W4B_DIR), str(COEV_DIR), str(W2_DIR), str(W2_DIR / "track_20cm_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scorecards_20cm_thermo import compute_20cm_thermo_scorecards  # noqa: E402
from run_20cm_r1_to_r9 import gate_20cm, E3_EXITS  # noqa: E402

CM20_FROZEN_SPEC: dict[str, Any] = {
    "strategy": "20cm补涨 (CM20)",
    "primary_score_col": "sc_w4b_cm20_h4_c5",
    "primary_thr": 84.0,
    "alt_no_fmv_col": "sc_w4b_cm20_h4_c4",
    "alt_pure_mr_col": "sc_w4b_cm20_h4_puremr",
    "primary_hold_days": 4,
    "entry_mode": "T+1 09:25 OPEN",
    "exit_mode": "T+5 09:25 OPEN (H=4 + LDT deferral)",
    "eod_trio_col": "sc_w4b_cm20_eod_trio",
    "eod_trio_thr": 82.0,
    "tie_col": "tie_thermo",
    "c5_weights": {
        "w_mr_max_el20_2d": 0.45,
        "w_mr_max_b05_2d": 0.40,
        "w_mr_max_b08_2d": 0.35,
        "w_mr_any_brk_rec": 0.40,
        "w_mr_sw2_us_decouple": 0.35,
        "w_mr_dual_big_core_dn": 0.35,
        "w_mr_dual_other_top1_r1": 0.35,
        "w_sfc_zt_cnt_20d": 0.45,
        "w_sfc_lhb_lasa_anti": 0.40,
        "w_sfc_lhb_inst_net_yi": 0.40,
        "w_sfc_dd20_room": 0.35,
        "w_d1_fmv_pwl": 0.60,
    },
}


def _pwl(arr: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(arr, dtype=np.float64), xp, fp), 1)


def _gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(np.float64)


def compute_cm20_readouts(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physically isolated 20cm补涨 (CM20) Wave 4B scorecards."""
    out = pd.DataFrame(index=df.index)
    need_w2 = any(c not in df.columns for c in ("sc_final_eod", "sc_inst_eod", "sc_inst_t1o", "tie_thermo"))
    if need_w2:
        sc_w2 = compute_20cm_thermo_scorecards(df, 0.85, 0.85)
        for c in sc_w2.columns:
            out[c] = sc_w2[c].to_numpy()
    else:
        for c in ("sc_final_eod", "sc_inst_eod", "sc_inst_t1o", "tie_thermo"):
            out[c] = df[c].to_numpy(np.float64)

    base_t1o = out["sc_inst_t1o"].to_numpy(np.float64)
    base_peod = out["sc_final_eod"].to_numpy(np.float64)
    base_ieod = out["sc_inst_eod"].to_numpy(np.float64)

    # Table 2 physical sub-engines (0.1-pt PWL)
    el20 = _pwl(_gcol(df, "mr_max_el20_2d", 0.0), [0.0, 1.0, 3.0, 6.0], [-1.5, 0.5, 2.0, 3.5])
    bcn05 = _pwl(_gcol(df, "mr_max_b05_2d", 0.0), [0.0, 1.0, 2.0, 3.0], [0.0, 1.8, 3.0, 3.8])
    bcn08 = _pwl(_gcol(df, "mr_max_b08_2d", 0.0), [0.0, 1.0, 2.0], [0.0, 2.2, 3.8])
    brk_rec = np.where(_gcol(df, "mr_any_brk_rec") > 0.5, 2.5, 0.0)
    flash_anti = _pwl(_gcol(df, "mr_sw2_F_flash_1d_z60", 0.0), [0.0, 1.0, 2.5], [0.5, -0.8, -2.5])
    us_dec = np.where(_gcol(df, "mr_sw2_F_us_decouple_signal") > 0.5, 2.0, 0.0)
    bc_dn = _pwl(_gcol(df, "mr_dual_F_big_core_dn", 0.0), [0.0, 1.5, 4.0], [0.5, -1.0, -3.0])
    top1 = _pwl(_gcol(df, "mr_dual_other_top1_r1", 0.03), [0.01, 0.03, 0.06, 0.10], [-1.8, 0.0, 1.4, 2.6])
    scis_r5 = _pwl(_gcol(df, "mr_scis_rel5", 0.0), [-0.04, 0.0, 0.03, 0.08], [-1.2, 0.0, 1.3, 2.4])
    rel_sp = _pwl(_gcol(df, "mr_dual_F_rel_spread_ratio_2d", 0.0), [-0.25, 0.0, 0.25, 0.55], [-2.0, 0.0, 1.3, 2.5])

    # Table 1 stock-level microstructure + cap slope
    zt20 = _pwl(_gcol(df, "sfc_zt_cnt_20d", 0.0), [0.0, 1.0, 3.0, 6.0], [-1.0, 0.5, 1.8, 2.8])
    lasa = _pwl(_gcol(df, "sfc_lhb_lasa_buy_pct", 0.0), [0.0, 10.0, 25.0], [0.5, -1.0, -3.2])
    stk_inst = _pwl(_gcol(df, "sfc_lhb_inst_net_yi", 0.0), [-0.3, 0.0, 0.3, 0.8], [-1.2, 0.0, 1.6, 3.2])
    dd20 = _pwl(_gcol(df, "sfc_dd_from_20d_high", -0.05), [-0.25, -0.10, -0.02, 0.0], [2.2, 1.0, -0.6, -2.0])
    fmv_pwl = _pwl(_gcol(df, "d1_fmv_yi", 50.0), [15.0, 35.0, 65.0, 110.0], [1.6, 0.8, -0.8, -2.8])

    # C5: Primary frozen R9 winner (passed 15/15 grid beats in IS+VAL!)
    delta_c5 = np.round(
        0.45 * el20 + 0.40 * bcn05 + 0.35 * bcn08 + 0.40 * brk_rec + 0.35 * us_dec
        + 0.35 * bc_dn + 0.35 * top1 + 0.45 * zt20 + 0.40 * lasa + 0.40 * stk_inst
        + 0.35 * dd20 + 0.60 * fmv_pwl,
        1,
    )
    # C4: Without FMV slope (passed 14/15 grid beats in IS+VAL, highest Comb)
    delta_c4 = np.round(
        0.50 * el20 + 0.45 * bcn05 + 0.40 * bcn08 + 0.45 * brk_rec + 0.40 * us_dec
        + 0.40 * bc_dn + 0.40 * top1 + 0.50 * zt20 + 0.45 * lasa + 0.45 * stk_inst
        + 0.40 * dd20,
        1,
    )
    # C7: Pure Table 2 ONLY (passed 14/15 grid beats in IS+VAL without Table 1)
    delta_puremr = np.round(
        0.55 * el20 + 0.50 * bcn05 + 0.40 * bcn08 + 0.50 * brk_rec + 0.45 * us_dec
        + 0.45 * bc_dn + 0.45 * top1 + 0.40 * scis_r5 + 0.40 * rel_sp + 0.35 * flash_anti,
        1,
    )
    # EOD-aligned gentle trio (diagnostic benchmark over W2A_Pure_EOD / W2A_Inst_EOD)
    delta_eod_trio = np.round(0.45 * brk_rec + 0.45 * flash_anti + 0.45 * bcn05, 1)

    # Parent hypothesis reference: Q1/Q2 + score_track4_reflex + No_SpiralBreak + bcn08
    t4_s = _pwl(_gcol(df, "mr_dual_score_track4_reflex", 32.0), [15.0, 32.0, 50.0, 72.0], [-2.5, -0.3, 1.5, 3.0])
    q12 = np.where((_gcol(df, "mr_any_q1") > 0.5) | (_gcol(df, "mr_any_q2") > 0.5), 1.5, -1.0)
    nobrk = np.where(_gcol(df, "mr_any_brk") > 0.5, -3.5, 0.3)
    delta_parent_h = np.round(0.50 * t4_s + 0.50 * q12 + 0.50 * nobrk + 0.50 * bcn08, 1)

    out["delta_cm20_c5"] = delta_c5
    out["delta_cm20_c4"] = delta_c4
    out["delta_cm20_puremr"] = delta_puremr
    out["delta_cm20_eod_trio"] = delta_eod_trio
    out["delta_cm20_parent_h"] = delta_parent_h

    out["sc_w4b_cm20_h4_c5"] = np.round(np.clip(base_t1o + delta_c5, 0.0, 100.0), 1)
    out["sc_w4b_cm20_h4_c4"] = np.round(np.clip(base_t1o + delta_c4, 0.0, 100.0), 1)
    out["sc_w4b_cm20_h4_puremr"] = np.round(np.clip(base_t1o + delta_puremr, 0.0, 100.0), 1)
    out["sc_w4b_cm20_parent_h"] = np.round(np.clip(base_t1o + delta_parent_h, 0.0, 100.0), 1)
    out["sc_w4b_cm20_eod_trio"] = np.round(np.clip(base_peod + delta_eod_trio, 0.0, 100.0), 1)
    out["sc_w4b_cm20_ieod_trio"] = np.round(np.clip(base_ieod + delta_eod_trio, 0.0, 100.0), 1)
    out["sc_w4b_cm20_eod_parent_h"] = np.round(np.clip(base_peod + delta_parent_h, 0.0, 100.0), 1)
    return out


def compute_cm20_with_weight(df: pd.DataFrame, base_col: str, delta_col: str, weight_mult: float) -> np.ndarray:
    base_v = pd.to_numeric(df[base_col], errors="coerce").to_numpy(np.float64)
    delta_v = pd.to_numeric(df[delta_col], errors="coerce").fillna(0.0).to_numpy(np.float64)
    return np.round(np.clip(base_v + float(weight_mult) * delta_v, 0.0, 100.0), 1)


def get_cm20_gate(df: pd.DataFrame) -> np.ndarray:
    return np.asarray(gate_20cm(df, 0.35, 150.0), dtype=bool)

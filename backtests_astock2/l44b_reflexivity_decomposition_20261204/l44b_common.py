#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44b_common.py — Read-only adapter & strictly causal Table-2 5-dim atomic builder for L4.4-B."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L44B_DIR = Path(__file__).resolve().parent
L44B_CACHE = L44B_DIR / "_cache"
L44B_CACHE.mkdir(parents=True, exist_ok=True)

L43_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l43_resonance_climax_and_clock_switches_20261204")
L41_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l41_spiral_resonance_sorting_exits_20261203")
W10_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203")
W8_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild")

for _p in (str(L43_DIR), str(L41_DIR), str(W10_DIR), str(W8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l41_common import (  # noqa: E402
    ANCHORS_12, CUTOFF_924_HI, CUTOFF_924_LO, FORBIDDEN_FWD_COLS,
    FORBIDDEN_OLD_SHELLS, IS_HI, IS_LO, MAINLINE_PQ, RES_CACHE,
    VAL_HI, VAL_LO, VLT_HI, VLT_LO, calc_fee_rates, compute_cscv_pbo,
    load_l41_fwd, load_l41_mkt_ew, load_l41_pool, load_px_hub, pwl,
    rss_mb, slice_d15_metrics,
)
from l41_sim_engine import build_l41_queue, run_l41_sim  # noqa: E402
from l43_common import B1_SPEC, EX_C6, load_gap_pct_only  # noqa: E402
from step2_freeze_l41_iv import prepare_l41_extras, score_l41_scheme  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

T2_ATOM_COLS = [
    "trade_date", "theme_layer", "theme_id", "theme_name", "n_const",
    "amt_share", "amt_surge_20d", "F_amt_share_2d_chg",
    "F_rel_spread_ratio_2d", "F_big_core_net", "F_big_core_up_2d",
    "F_lhb_inst_cnt_2d", "F_lhb_inst_net_2d_yi",
    "F_diffusion_new_5d", "F_diffusion_relay_5d", "F_20cm_elastic_cnt_2d",
    "F_beacon_20cm_08_cnt_2d", "F_early_seal_ratio_2d", "F_zt_breadth_2d",
    "quadrant", "F_catalyst_waves_10d", "F_news_to_flow_spiral",
    "F_news_delta_7d", "F_ir_z60", "F_us_decouple_signal",
    "F_spiral_break_alert", "F_reg_suppression_5d", "F_rotation_velocity",
    "other_top1_zt_amt_share", "ex_10d_prior",
    "score_track1_info", "score_track2_money", "score_track4_reflex",
]
assert FORBIDDEN_FWD_COLS.isdisjoint(set(T2_ATOM_COLS))
assert not any(str(c).startswith("fwd_") for c in T2_ATOM_COLS)
assert "fund_cnt_qoq" not in T2_ATOM_COLS


def _col_np(df: pd.DataFrame, col: str, dv: float = 0.0) -> np.ndarray:
    return np.nan_to_num(pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32), nan=dv)


def compute_theme_atomic_cols(mr: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute pure causal Table-2 atomic sub-dimensions on theme-day rows."""
    p_bc = 0.5 * np.clip(_col_np(mr, "F_big_core_up_2d") / 4.0, 0.0, 1.0) + 0.5 * np.clip(_col_np(mr, "F_big_core_net") / 3.0, 0.0, 1.0)
    p_rsp = np.clip(_col_np(mr, "F_rel_spread_ratio_2d") / 0.50, 0.0, 1.0)
    p_lhb = 0.5 * np.clip(_col_np(mr, "F_lhb_inst_cnt_2d") / 4.0, 0.0, 1.0) + 0.5 * np.clip(_col_np(mr, "F_lhb_inst_net_2d_yi") / 2.0, 0.0, 1.0)
    p_ash = np.clip(_col_np(mr, "F_amt_share_2d_chg") / 0.004, 0.0, 1.0)
    d1_inst = (25.0 * (p_bc + p_rsp + p_lhb + p_ash)).astype(np.float32)

    p_dif = 0.5 * np.clip(_col_np(mr, "F_diffusion_relay_5d") / 0.35, 0.0, 1.0) + 0.5 * np.clip(_col_np(mr, "F_diffusion_new_5d") / 20.0, 0.0, 1.0)
    p_el20 = np.clip(_col_np(mr, "F_20cm_elastic_cnt_2d") / 4.0, 0.0, 1.0)
    p_bcn = np.clip(_col_np(mr, "F_beacon_20cm_08_cnt_2d") / 2.0, 0.0, 1.0)
    p_es = np.clip(_col_np(mr, "F_early_seal_ratio_2d") / 0.50, 0.0, 1.0)
    d2_breadth = (25.0 * (p_dif + p_el20 + p_bcn + p_es)).astype(np.float32)

    cw = np.clip(np.maximum(_col_np(mr, "F_catalyst_waves_10d") - 1.0, 0.0) / 3.0, 0.0, 1.0)
    sp = np.clip(_col_np(mr, "F_news_to_flow_spiral") / 2.5, 0.0, 1.0)
    d3_waves = (50.0 * cw + 50.0 * sp).astype(np.float32)

    qd = mr["quadrant"].astype(str).to_numpy()
    is_q1 = (qd == "Q1_Resonance").astype(np.float32)
    is_q2 = (qd == "Q2_StealthFlow").astype(np.float32)
    is_q3 = (qd == "Q3_EmptyNoise").astype(np.float32)
    is_q4 = (qd == "Q4_BleedSource").astype(np.float32)

    brk_f = (_col_np(mr, "F_spiral_break_alert") > 0.5).astype(np.float32)
    reg_f = np.clip(_col_np(mr, "F_reg_suppression_5d") / 2.0, 0.0, 1.0)
    rot_vel = _col_np(mr, "F_rotation_velocity")
    rot_out_f = np.clip(-rot_vel / 0.30, 0.0, 1.0)
    drain_v = _col_np(mr, "other_top1_zt_amt_share")
    drain_f = np.clip((drain_v - 0.010) / 0.020, 0.0, 1.0)
    ovh_f = ((_col_np(mr, "ex_10d_prior") >= 0.10) & (_col_np(mr, "amt_surge_20d", 1.0) >= 2.0)).astype(np.float32)
    d4_risk = (30.0 * brk_f + 25.0 * is_q4 + 15.0 * reg_f + 10.0 * rot_out_f + 10.0 * drain_f + 10.0 * ovh_f).astype(np.float32)

    return {
        "n_const": _col_np(mr, "n_const"),
        "d1_inst": d1_inst, "d2_breadth": d2_breadth, "d3_waves": d3_waves,
        "is_q1": is_q1, "is_q2": is_q2, "is_q3": is_q3, "is_q4": is_q4,
        "d4_risk": d4_risk, "brk_f": brk_f, "reg_f": reg_f,
        "rot_vel": rot_vel, "drain_v": drain_v, "ovh_f": ovh_f,
        "ex10": _col_np(mr, "ex_10d_prior"), "amts": _col_np(mr, "amt_surge_20d", 1.0),
        "news7": _col_np(mr, "F_news_delta_7d"), "irz": _col_np(mr, "F_ir_z60"),
        "us_dec": (_col_np(mr, "F_us_decouple_signal") > 0.5).astype(np.float32),
        "t1_info": _col_np(mr, "score_track1_info"),
        "t2_money": _col_np(mr, "score_track2_money"),
        "t4_reflex": _col_np(mr, "score_track4_reflex"),
    }


def build_t2_theme_mats(px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly causal (<= cutoff) SW2 and SUB_THEME atomic matrices."""
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    assert np.array_equal(npz["codes"].astype("<U6"), px["codes"].astype("<U6")), "codes mismatch"
    T = int(px["T"])
    stock_sw2 = npz["stock_sw2"][:T].astype(np.int16)
    sub_mask = npz["sub_mask"][:T].astype(np.uint64)
    sw2_list = [str(x) for x in npz["sw2_list"]]
    sub_ids = [str(x) for x in npz["sub_ids"]]
    npz.close()

    mr = pd.read_parquet(MAINLINE_PQ, columns=T2_ATOM_COLS, filters=[("trade_date", "<=", cutoff)])
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(mr.columns))
    assert not any(str(c).startswith("fwd_") for c in mr.columns)
    atoms = compute_theme_atomic_cols(mr)
    d2i = px["d2i"]

    def _fill_layer(layer: str, id_col: str, ids_list: list[str]) -> dict[str, np.ndarray]:
        m_lay = (mr["theme_layer"] == layer).to_numpy()
        ti = mr.loc[m_lay, "trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        id_map = {s: i for i, s in enumerate(ids_list)}
        ki = mr.loc[m_lay, id_col].astype(str).map(id_map).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (ki >= 0)
        idx_src = np.flatnonzero(m_lay)[ok]
        ti, ki = ti[ok], ki[ok]
        K = len(ids_list)
        mats: dict[str, np.ndarray] = {}
        for k_nm, arr_v in atoms.items():
            dv = 1.0 if k_nm == "amts" else 0.0
            mat = np.full((T, K), dv, dtype=np.float32)
            mat[ti, ki] = arr_v[idx_src]
            mats[k_nm] = mat
        return mats

    sw2_mats = _fill_layer("SW2", "theme_name", sw2_list)
    sub_mats = _fill_layer("SUB_THEME", "theme_id", sub_ids)
    del mr, atoms
    gc.collect()
    return {
        "T": T, "K2": len(sw2_list), "KS": len(sub_ids),
        "unk_k": sw2_list.index("未知") if "未知" in sw2_list else -1,
        "stock_sw2": stock_sw2, "sub_mask": sub_mask,
        "sw2": sw2_mats, "sub": sub_mats,
    }

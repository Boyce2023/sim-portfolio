#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""table2_pit_bridge.py — Read-Only Dual-Layer Table 2 + Table 1 PIT Feature Bridge.

Provides:
  1. All 70+ atomic columns of `mainline_reflexivity_pit.parquet` across SW2 (131) and SUB_THEME (60),
     strictly dropping & asserting exclusion of the 7 forbidden future label columns.
  2. Strictly causal (<= T) Four-Quadrant Dynamic State Transitions:
       - Q2_StealthFlow -> Q1_Resonance ignition (`trans_q2_to_q1`)
       - Q0_Neutral -> Q1_Resonance fresh start (`trans_q0_to_q1`)
       - Q1 consecutive days streak (`q1_streak`: Day 1 vs 2-4 vs 5+)
       - Q1/Q2 -> Q3/Q4 degradation (`trans_q1_to_q3q4`)
       - Q1/Q2 -> SpiralBreak inflection (`trans_q1q2_to_brk`)
  3. Engine F: SUB_THEME vs SW2 Scissors (`t2_scis_*`) & Market Rotation Regime (`t2_mkt_*`).
  4. Selective read-only join from Table 1 (`stock_flow_chip_pit.parquet`, 0 financials/valuations).
  5. Explicit separation of Layer A (`T <= 15:00`) vs Layer B (`T evening / T+1 09:25 Full PIT`).

Zero yfinance (D12). Verified 2024-12-31 truncation diff == 0.0.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
TABLE1_PARQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
TABLE2_PARQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
RESONANCE_CACHE = SIM / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"
W2B_CACHE = SIM / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave2b_true_base_thermometer/_cache"

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})

# Allowed Table 1 non-financial price/chip/flow/inst columns
TABLE1_USE_COLS = [
    "date", "code6", "listed_days", "open_ret", "intraday_ret", "amt_yi", "turn_pct",
    "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60", "turn_20d_mean", "amt_20d_mean",
    "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
    "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share",
    "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
]

T2_NUM_COLS = [
    "n_const", "amt_yi", "mkt_amt_yi", "amt_share", "amt_surge_20d",
    "F_amt_share_1d_chg", "F_amt_share_2d_chg",
    "F_up_dn_spread_yi", "F_up_dn_spread_ratio", "F_up_dn_spread_ratio_2d", "F_up_dn_spread_2d_bps",
    "F_rel_spread_ratio", "F_rel_spread_ratio_2d",
    "F_big_core_up", "F_big_core_up5", "F_big_core_dn", "F_big_core_net", "F_big_core_up_2d",
    "F_zt_1d", "F_zt_breadth_2d", "F_20cm_elastic_cnt_2d", "F_early_seal_cnt_2d", "F_early_seal_ratio_2d", "F_consec_zt_2d",
    "F_lhb_inst_cnt_2d", "F_lhb_inst_net_2d_yi",
    "F_beacon_20cm_08_cnt_2d", "F_beacon_20cm_05_cnt_2d", "F_beacon_20cm_08_net_2d_yi",
    "margin_avail_flag", "F_margin_net_2d_chg",
    "F_rel_strength_1d", "F_rel_strength_2d", "ex_5d_prior", "ex_10d_prior",
    "theme_r1", "theme_rel_5d", "theme_rel_10d",
    "other_top1_r1", "other_top1_zt_amt_share", "other_top1_yizi_amt_share",
    "ext_zt_amt_share", "ext_yizi_amt_share", "ext_yizi_cnt",
    "flash_avail_flag", "flash_cnt_1d", "F_flash_1d_z60", "F_news_delta_5d", "F_news_delta_7d",
    "F_ir_cnt_5d", "F_ir_z60", "F_broker_z60", "us_ret_1d", "F_us_decouple_signal",
    "F_reg_suppression_5d", "F_rotation_velocity", "F_catalyst_waves_10d",
    "F_news_to_flow_spiral", "F_spiral_break_alert", "F_diffusion_new_5d", "F_diffusion_relay_5d",
    "rk_amt_sh_2d_chg", "rk_spread_2d", "rk_rel_2d", "rk_rot_vel",
    "score_track1_info", "score_track2_money", "score_money_no_beacon",
    "score_track3_static", "score_track4_reflex", "score_t4_no_beacon", "score_t4_no_brk_pen",
]


def _compute_layer_a_scores(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Strictly <= T 15:00 Layer A scores & quadrants (zero LHB, zero 20cm beacon, zero evening reg)."""
    n = len(df)
    def g(col: str, default: float = 0.0) -> np.ndarray:
        return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(np.float64)

    fl_av = g("flash_avail_flag", 0.0) > 0.5
    mg_av = g("margin_avail_flag", 0.0) > 0.5

    p_amt = g("rk_amt_sh_2d_chg", 0.5) * (18.0 * 0.67) + np.clip((g("amt_surge_20d", 1.0) - 1.0) / 0.8, 0.0, 1.0) * (18.0 * 0.33)
    p_sp = np.clip(g("F_rel_spread_ratio_2d", 0.0), 0.0, 1.0) * (16.0 * 0.625) + g("rk_spread_2d", 0.5) * (16.0 * 0.375)
    bc_up2 = g("F_big_core_up_2d", 0.0)
    bc_net = g("F_big_core_net", 0.0)
    p_bc = np.clip(bc_up2 / 8.0, 0.0, 1.0) * (12.0 * 0.667) + np.where(bc_net >= 2, 12.0 * 0.333, np.where(bc_net > 0, 12.0 * 0.167, 0.0))
    p_zt = np.clip(g("F_zt_breadth_2d", 0.0) / 10.0, 0.0, 1.0) * (14.0 * 0.571) + np.clip(g("F_20cm_elastic_cnt_2d", 0.0) / 5.0, 0.0, 1.0) * (14.0 * 0.429)
    p_es = np.clip(g("F_early_seal_ratio_2d", 0.0) / 0.50, 0.0, 1.0) * (12.0 * 0.5) + np.clip(g("F_consec_zt_2d", 0.0) / 4.0, 0.0, 1.0) * (12.0 * 0.5)
    p_mg = np.where(mg_av, np.clip(g("F_margin_net_2d_chg", 0.0) / 0.004, 0.0, 1.0) * 4.0, 0.0)
    p_rel = g("rk_rel_2d", 0.5) * 4.0

    raw_m = p_amt + p_sp + p_bc + p_zt + p_es + p_mg + p_rel
    denom_m = 18.0 + 16.0 + 12.0 + 14.0 + 12.0 + np.where(mg_av, 4.0, 0.0) + 4.0
    sc_m_la = np.round(np.clip(raw_m / np.maximum(denom_m, 1.0) * 100.0, 0.0, 100.0), 2)

    amt_sh = g("amt_share", 0.0)
    amt_chg1 = g("F_amt_share_1d_chg", 0.0)
    amt_chg2 = g("F_amt_share_2d_chg", 0.0)
    sp1 = g("F_up_dn_spread_ratio", 0.0)
    sp2 = g("F_up_dn_spread_ratio_2d", 0.0)
    rsp1 = g("F_rel_spread_ratio", 0.0)
    rsp2 = g("F_rel_spread_ratio_2d", 0.0)
    zt2 = g("F_zt_breadth_2d", 0.0)
    nd7 = g("F_news_delta_7d", 0.0)
    f1z = g("F_flash_1d_z60", 0.0)
    ir_z = g("F_ir_z60", 0.0)

    money_strong = (sc_m_la >= 46.0) & ((amt_chg2 > 0.0) | (rsp2 >= 0.20)) & ((zt2 >= 2.0) | (bc_up2 >= 2.0))
    info_inc = fl_av & ((nd7 >= 0.30) | (f1z >= 0.65) | (ir_z >= 1.0))
    info_hot = fl_av & ((nd7 >= 0.70) | (f1z >= 1.20))
    bleed_cond = ((sp1 <= -0.10) | (bc_net <= -3.0)) & ((amt_chg1 < 0.0) | (rsp1 < 0.0)) & ((amt_sh >= 0.018) | (g("amt_surge_20d", 1.0) >= 1.15))

    q_code = np.zeros(n, dtype=np.int8)
    q_code = np.where(bleed_cond, 4, q_code)
    q_code = np.where(info_hot & (~money_strong) & (sp2 <= 0.05) & (rsp2 <= 0.08), 3, q_code)
    q_code = np.where(money_strong & (~info_inc), 2, q_code)
    q_code = np.where(money_strong & info_inc, 1, q_code)

    q_adj4 = np.where(q_code == 1, 13.0, np.where(q_code == 2, 7.0, np.where(q_code == 3, -18.0, np.where(q_code == 4, -14.0, 0.0))))
    info_sub = np.where(fl_av, np.clip(nd7 / 2.5, 0.0, 1.0) * 6.0 + np.clip(ir_z / 2.5, 0.0, 1.0) * 2.0 + np.clip(g("F_broker_z60", 0.0) / 2.5, 0.0, 1.0) * 2.0, 0.0)
    us_dec = (g("F_us_decouple_signal", 0.0) > 0.5).astype(np.float64) * 6.0
    p_cw = np.clip(np.maximum(g("F_catalyst_waves_10d", 0.0) - 1.0, 0.0) / 3.0, 0.0, 1.0) * 7.0
    p_sp = np.clip(g("F_news_to_flow_spiral", 0.0) / 3.0, 0.0, 1.0) * 11.0
    p_dif = np.where(rsp2 > 0.0, np.clip(g("F_diffusion_relay_5d", 0.0) / 0.45, 0.0, 1.0) * 7.0, 0.0)
    p_brk = (g("F_spiral_break_alert", 0.0) > 0.5).astype(np.float64) * (-14.0)

    sc_t4_la = np.round(np.clip(sc_m_la * 0.55 + q_adj4 + info_sub * 0.4 + us_dec * 0.7 + p_cw + p_sp + p_dif + p_brk, 0.0, 100.0), 2)
    sc_t4_la_nb = np.round(np.clip(sc_t4_la - p_brk, 0.0, 100.0), 2)
    return {
        "la_score_money": sc_m_la,
        "la_score_t4": sc_t4_la,
        "la_score_t4_nb": sc_t4_la_nb,
        "la_q_code": q_code.astype(np.float64),
    }


def _add_causal_state_transitions(mats: dict[str, np.ndarray], T: int, K: int) -> None:
    """Strictly causal (<= t) quadrant state transitions and momentum deltas on (T, K) matrices."""
    for prefix, q_key, t4_key, t2_key in [
        ("", "q_code", "score_track4_reflex", "score_track2_money"),
        ("la_", "la_q_code", "la_score_t4", "la_score_money"),
    ]:
        qc = np.nan_to_num(mats[q_key], nan=0.0)
        q_prev1 = np.zeros((T, K), dtype=np.float32)
        q_prev1[1:] = qc[:-1]
        had_q2_3d = np.zeros((T, K), dtype=bool)
        had_q1_3d = np.zeros((T, K), dtype=bool)
        had_q1q2_3d = np.zeros((T, K), dtype=bool)
        for lag in (1, 2, 3):
            sl_p = np.zeros((T, K), dtype=np.float32)
            sl_p[lag:] = qc[:-lag]
            had_q2_3d |= (sl_p == 2.0)
            had_q1_3d |= (sl_p == 1.0)
            had_q1q2_3d |= ((sl_p == 1.0) | (sl_p == 2.0))

        q1_streak = np.zeros((T, K), dtype=np.float32)
        q1q2_streak = np.zeros((T, K), dtype=np.float32)
        for t in range(T):
            is_q1 = qc[t] == 1.0
            is_12 = (qc[t] == 1.0) | (qc[t] == 2.0)
            if t == 0:
                q1_streak[t] = np.where(is_q1, 1.0, 0.0)
                q1q2_streak[t] = np.where(is_12, 1.0, 0.0)
            else:
                q1_streak[t] = np.where(is_q1, q1_streak[t - 1] + 1.0, 0.0)
                q1q2_streak[t] = np.where(is_12, q1q2_streak[t - 1] + 1.0, 0.0)

        mats[f"{prefix}q1_streak"] = q1_streak
        mats[f"{prefix}q1q2_streak"] = q1q2_streak
        mats[f"{prefix}trans_q2_to_q1"] = ((qc == 1.0) & had_q2_3d).astype(np.float32)
        mats[f"{prefix}trans_q0_to_q1"] = ((qc == 1.0) & (q_prev1 == 0.0)).astype(np.float32)
        mats[f"{prefix}trans_q1_to_q3q4"] = (((qc == 3.0) | (qc == 4.0)) & had_q1_3d).astype(np.float32)
        brk = np.nan_to_num(mats["F_spiral_break_alert"], nan=0.0) > 0.5
        mats[f"{prefix}trans_q1q2_to_brk"] = (brk & had_q1q2_3d).astype(np.float32)

        t4 = np.nan_to_num(mats[t4_key], nan=50.0)
        t2 = np.nan_to_num(mats[t2_key], nan=50.0)
        t4_p3 = np.full((T, K), 50.0, dtype=np.float32)
        t2_p3 = np.full((T, K), 50.0, dtype=np.float32)
        if T > 3:
            t4_p3[3:] = t4[:-3]
            t2_p3[3:] = t2[:-3]
        mats[f"{prefix}t4_chg3"] = (t4 - t4_p3).astype(np.float32)
        mats[f"{prefix}t2_chg3"] = (t2 - t2_p3).astype(np.float32)


def load_table2_context(cutoff: str = "2026-12-02") -> dict[str, Any]:
    """Load Table 2 strictly <= cutoff (dropping all 7 fwd_* columns) and stock_theme_pit npz."""
    cutoff = str(cutoff)[:10]
    import pyarrow.parquet as pq
    all_cols = pq.ParquetFile(TABLE2_PARQ).schema.names
    use_cols = [c for c in all_cols if c not in FORBIDDEN_FWD_COLS]
    assert FORBIDDEN_FWD_COLS.isdisjoint(use_cols), "FORBIDDEN FWD COLS PRESENT"

    df = pd.read_parquet(TABLE2_PARQ, columns=use_cols)
    df = df[df["trade_date"].astype(str) <= cutoff].copy()
    assert FORBIDDEN_FWD_COLS.isdisjoint(df.columns), "FORBIDDEN FWD COLS IN DF"

    npz_tag = cutoff.replace("-", "")
    npz_path = RESONANCE_CACHE / f"stock_theme_pit_{npz_tag}.npz"
    if not npz_path.exists():
        npz_path = RESONANCE_CACHE / "stock_theme_pit_20261202.npz"
    npz = np.load(npz_path, allow_pickle=True)
    cal = [str(d) for d in npz["cal"] if str(d) <= cutoff]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    codes = [str(c) for c in npz["codes"]]
    c2j = {c: j for j, c in enumerate(codes)}
    sw2_list = [str(x) for x in npz["sw2_list"]]
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    sub_ids = [str(x) for x in npz["sub_ids"]]
    sub_to_idx = {s: i for i, s in enumerate(sub_ids)}

    q_map = {"Q0_Neutral": 0.0, "Q1_Resonance": 1.0, "Q2_StealthFlow": 2.0, "Q3_EmptyNoise": 3.0, "Q4_BleedSource": 4.0}
    df["q_code"] = df["quadrant"].map(q_map).fillna(0.0).astype(np.float64)

    la = _compute_layer_a_scores(df)
    for k, v in la.items():
        df[k] = v

    panel_cols = T2_NUM_COLS + ["q_code", "la_score_money", "la_score_t4", "la_score_t4_nb", "la_q_code"]

    def _to_mats(layer_name: str, id_to_idx: dict[str, int]) -> dict[str, np.ndarray]:
        K = len(id_to_idx)
        sub_df = df[df["theme_layer"] == layer_name]
        ti = sub_df["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        ki = sub_df["theme_id"].astype(str).map(id_to_idx).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (ki >= 0)
        ti, ki = ti[ok], ki[ok]
        mats: dict[str, np.ndarray] = {}
        for col in panel_cols:
            arr = np.full((T, K), np.nan, dtype=np.float32)
            vals = pd.to_numeric(sub_df[col], errors="coerce").to_numpy(np.float32)[ok]
            arr[ti, ki] = vals
            mats[col] = arr
        _add_causal_state_transitions(mats, T, K)
        return mats

    sw2_mats = _to_mats("SW2", sw2_to_idx)
    sub_mats = _to_mats("SUB_THEME", sub_to_idx)
    del df
    gc.collect()

    act_sub = np.nan_to_num(sub_mats["n_const"], nan=0.0) >= 5.0
    sub_qc = np.nan_to_num(sub_mats["q_code"], nan=0.0)
    sub_la_qc = np.nan_to_num(sub_mats["la_q_code"], nan=0.0)
    sub_t4 = np.where(act_sub, np.nan_to_num(sub_mats["score_track4_reflex"], nan=0.0), -1.0)
    sub_la_t4 = np.where(act_sub, np.nan_to_num(sub_mats["la_score_t4"], nan=0.0), -1.0)
    sub_t4_sorted = np.sort(sub_t4, axis=1)[:, ::-1]
    sub_la_t4_sorted = np.sort(sub_la_t4, axis=1)[:, ::-1]

    # Rotation intensity: top3 inflow velocity minus top3 outflow velocity across active SUB_THEME
    rv = np.where(act_sub, np.nan_to_num(sub_mats["F_rotation_velocity"], nan=0.0), np.nan)
    rv_in = np.where(sub_t4 >= 45.0, rv, -999.0)
    rv_out = np.where(np.nan_to_num(sub_mats["amt_share"], nan=0.0) >= 0.015, rv, 999.0)
    rv_in_top3 = np.sort(rv_in, axis=1)[:, -3:]
    rv_out_bot3 = np.sort(rv_out, axis=1)[:, :3]
    rot_int = (np.where(rv_in_top3 > -500, rv_in_top3, 0.0).mean(axis=1) - np.where(rv_out_bot3 < 500, rv_out_bot3, 0.0).mean(axis=1)).astype(np.float32)

    mkt_ctx = {
        "t2_mkt_q1_cnt": ((sub_qc == 1.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_mkt_q2_cnt": ((sub_qc == 2.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_mkt_q3_cnt": ((sub_qc == 3.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_mkt_q4_cnt": ((sub_qc == 4.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_mkt_brk_cnt": ((np.nan_to_num(sub_mats["F_spiral_break_alert"], nan=0.0) > 0.5) & act_sub).sum(axis=1).astype(np.float32),
        "t2_mkt_bcn08_sum": np.where(act_sub, np.nan_to_num(sub_mats["F_beacon_20cm_08_cnt_2d"], nan=0.0), 0.0).sum(axis=1).astype(np.float32),
        "t2_mkt_top1_t4": sub_t4_sorted[:, 0].astype(np.float32),
        "t2_mkt_top3_t4_mean": sub_t4_sorted[:, :3].mean(axis=1).astype(np.float32),
        "t2_mkt_top1_vs_5_gap": (sub_t4_sorted[:, 0] - sub_t4_sorted[:, 4]).astype(np.float32),
        "t2_mkt_rot_intensity": rot_int,
        "t2_mkt_amt_yi": np.nan_to_num(sub_mats["mkt_amt_yi"], nan=0.0).max(axis=1).astype(np.float32),
        "t2_mkt_yizi_amt_sh": np.nan_to_num(sub_mats["ext_yizi_amt_share"], nan=0.0).max(axis=1).astype(np.float32),
        "t2_la_mkt_q1_cnt": ((sub_la_qc == 1.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_la_mkt_q2_cnt": ((sub_la_qc == 2.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_la_mkt_q3_cnt": ((sub_la_qc == 3.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_la_mkt_q4_cnt": ((sub_la_qc == 4.0) & act_sub).sum(axis=1).astype(np.float32),
        "t2_la_mkt_top1_t4": sub_la_t4_sorted[:, 0].astype(np.float32),
        "t2_la_mkt_top3_t4_mean": sub_la_t4_sorted[:, :3].mean(axis=1).astype(np.float32),
        "t2_la_mkt_top1_vs_5_gap": (sub_la_t4_sorted[:, 0] - sub_la_t4_sorted[:, 4]).astype(np.float32),
    }

    stock_sw2 = npz["stock_sw2"][:T].copy()
    sub_mask = npz["sub_mask"][:T].copy()
    del npz
    gc.collect()
    return {
        "cal": cal, "d2i": d2i, "codes": codes, "c2j": c2j,
        "sw2_list": sw2_list, "sub_ids": sub_ids,
        "stock_sw2": stock_sw2, "sub_mask": sub_mask,
        "sw2_mats": sw2_mats, "sub_mats": sub_mats,
        "mkt_ctx": mkt_ctx, "T": T,
    }


def load_table1_for_candidates(pairs_req: set[tuple[str, str]] | set[str], cutoff: str = "2026-12-02") -> pd.DataFrame:
    """Stream Table 1 (`stock_flow_chip_pit.parquet`) keeping ONLY exact (date, code6) pairs <= cutoff (RSS < 150 MB)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    try:
        pa.set_memory_pool(pa.system_memory_pool())
    except Exception:
        pass
    cut_s = str(cutoff)[:10]
    is_pairs = len(pairs_req) > 0 and isinstance(next(iter(pairs_req)), tuple)
    if is_pairs:
        dt_set = {str(d)[:10] for d, _ in pairs_req}
        cd_set = {str(c).zfill(6) for _, c in pairs_req}
        key_set = {(str(d)[:10], str(c).zfill(6)) for d, c in pairs_req}
    else:
        cd_set = {str(c).zfill(6) for c in pairs_req}
        dt_set = None
        key_set = None

    pf = pq.ParquetFile(TABLE1_PARQ)
    chunks = []
    for batch in pf.iter_batches(batch_size=300_000, columns=TABLE1_USE_COLS):
        dfb = batch.to_pandas()
        m = (dfb["date"].astype(str) <= cut_s) & dfb["code6"].isin(cd_set)
        if dt_set is not None:
            m &= dfb["date"].isin(dt_set)
        dfb = dfb.loc[m]
        if dfb.empty:
            continue
        if key_set is not None:
            keep_m = [((str(d)[:10], str(c)) in key_set) for d, c in zip(dfb["date"], dfb["code6"])]
            dfb = dfb.loc[keep_m]
        if not dfb.empty:
            chunks.append(dfb)
    pa.default_memory_pool().release_unused()
    t1 = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=TABLE1_USE_COLS)
    rename_map = {c: f"t1_{c}" for c in TABLE1_USE_COLS if c not in ("date", "code6")}
    t1 = t1.rename(columns=rename_map)
    for c in rename_map.values():
        if t1[c].dtype == bool:
            t1[c] = t1[c].astype(np.float32)
        elif pd.api.types.is_numeric_dtype(t1[c]):
            t1[c] = t1[c].astype(np.float32)
    return t1


def attach_table2_features(
    df: pd.DataFrame,
    ctx: dict[str, Any],
    t1_df: pd.DataFrame | None = None,
    date_col: str = "date",
) -> pd.DataFrame:
    """Strictly PIT vectorized join of Table 2 atomic/transition/scissor features (+ optional Table 1)."""
    n = len(df)
    if n == 0:
        return df.copy()
    d2i, c2j = ctx["d2i"], ctx["c2j"]
    ti = df[date_col].astype(str).str[:10].map(d2i).fillna(-1).to_numpy(np.int32)
    jj = df["ticker"].astype(str).str[:6].map(c2j).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (jj >= 0)
    ti_ok = np.where(ok, ti, 0)
    jj_ok = np.where(ok, jj, 0)

    sw2_idx = np.where(ok, ctx["stock_sw2"][ti_ok, jj_ok], -1).astype(np.int32)
    has_sw2 = sw2_idx >= 0
    sw2_idx_safe = np.where(has_sw2, sw2_idx, 0)

    sw2_m = ctx["sw2_mats"]
    sub_m = ctx["sub_mats"]
    K_sub = len(ctx["sub_ids"])
    bits = np.uint64(1) << np.arange(K_sub, dtype=np.uint64)

    mask_u64 = np.where(ok, ctx["sub_mask"][ti_ok, jj_ok], np.uint64(0))
    mem = (mask_u64[:, None] & bits[None, :]) != 0
    sub_nconst = np.nan_to_num(sub_m["n_const"][ti_ok], nan=0.0)
    mem_act = mem & (sub_nconst >= 5.0)
    mem_eff = np.where(mem_act.any(axis=1)[:, None], mem_act, mem)
    has_sub = mem_eff.any(axis=1)

    sub_t4_raw = np.nan_to_num(sub_m["score_track4_reflex"][ti_ok], nan=50.0)
    sub_t2_raw = np.nan_to_num(sub_m["score_track2_money"][ti_ok], nan=50.0)
    b_idx = np.argmax(np.where(mem_eff, sub_t4_raw + 1e-4 * sub_t2_raw, -1e9), axis=1)

    sub_la_t4_raw = np.nan_to_num(sub_m["la_score_t4"][ti_ok], nan=50.0)
    sub_la_t2_raw = np.nan_to_num(sub_m["la_score_money"][ti_ok], nan=50.0)
    b_la_idx = np.argmax(np.where(mem_eff, sub_la_t4_raw + 1e-4 * sub_la_t2_raw, -1e9), axis=1)

    out: dict[str, np.ndarray] = {
        "t2_has_sw2": has_sw2.astype(np.float32),
        "t2_has_sub": has_sub.astype(np.float32),
        "t2_sub_cnt": mem_eff.sum(axis=1).astype(np.float32),
    }

    def _sw2(col: str, default: float = 0.0) -> np.ndarray:
        v = np.where(has_sw2, sw2_m[col][ti_ok, sw2_idx_safe], default).astype(np.float32)
        return np.where(np.isfinite(v), v, default).astype(np.float32)

    def _bsub(col: str, default: float = 0.0, use_la_idx: bool = False) -> np.ndarray:
        idx_u = b_la_idx if use_la_idx else b_idx
        v_s = sub_m[col][ti_ok, idx_u]
        v_w = sw2_m[col][ti_ok, sw2_idx_safe]
        v = np.where(has_sub, v_s, np.where(has_sw2, v_w, default)).astype(np.float32)
        return np.where(np.isfinite(v), v, default).astype(np.float32)

    def _sub_agg(col: str, mode: str = "max", default: float = 0.0) -> np.ndarray:
        mat = sub_m[col][ti_ok]
        mat_f = np.where(np.isfinite(mat), mat, default)
        if mode == "max":
            v_s = np.where(mem_eff, mat_f, -1e9).max(axis=1)
        elif mode == "min":
            v_s = np.where(mem_eff, mat_f, 1e9).min(axis=1)
        else:
            v_s = np.where(mem_eff, mat_f, 0.0).sum(axis=1) / np.maximum(mem_eff.sum(axis=1), 1)
        return np.where(has_sub, v_s, _sw2(col, default)).astype(np.float32)

    # Atomic + composite columns across SW2, BestSub, Dual
    core_map = [
        ("t4", "score_track4_reflex", 50.0), ("t4_nb", "score_t4_no_brk_pen", 50.0),
        ("t4_nobcn", "score_t4_no_beacon", 50.0), ("t3", "score_track3_static", 50.0),
        ("t2", "score_track2_money", 50.0), ("t2_nobcn", "score_money_no_beacon", 50.0),
        ("t1", "score_track1_info", 0.0),
        ("amt_sh", "amt_share", 0.0), ("amt_sh_1d", "F_amt_share_1d_chg", 0.0), ("amt_sh_2d", "F_amt_share_2d_chg", 0.0),
        ("amt_surge", "amt_surge_20d", 1.0),
        ("sp1", "F_up_dn_spread_ratio", 0.0), ("sp2", "F_up_dn_spread_ratio_2d", 0.0), ("sp2_bps", "F_up_dn_spread_2d_bps", 0.0),
        ("rsp1", "F_rel_spread_ratio", 0.0), ("rsp2", "F_rel_spread_ratio_2d", 0.0),
        ("bc_up", "F_big_core_up", 0.0), ("bc_up5", "F_big_core_up5", 0.0), ("bc_dn", "F_big_core_dn", 0.0),
        ("bc_net", "F_big_core_net", 0.0), ("bc_up2", "F_big_core_up_2d", 0.0),
        ("zt1", "F_zt_1d", 0.0), ("zt2", "F_zt_breadth_2d", 0.0), ("el20_2d", "F_20cm_elastic_cnt_2d", 0.0),
        ("early_cnt", "F_early_seal_cnt_2d", 0.0), ("early_r", "F_early_seal_ratio_2d", 0.0), ("consec_zt", "F_consec_zt_2d", 0.0),
        ("lhb_cnt", "F_lhb_inst_cnt_2d", 0.0), ("lhb_net", "F_lhb_inst_net_2d_yi", 0.0),
        ("bcn08", "F_beacon_20cm_08_cnt_2d", 0.0), ("bcn05", "F_beacon_20cm_05_cnt_2d", 0.0), ("bcn08_net", "F_beacon_20cm_08_net_2d_yi", 0.0),
        ("margin_chg", "F_margin_net_2d_chg", 0.0),
        ("rel_1d", "F_rel_strength_1d", 0.0), ("rel_2d", "F_rel_strength_2d", 0.0),
        ("rel_5d", "theme_rel_5d", 0.0), ("rel_10d", "theme_rel_10d", 0.0),
        ("ex5_prior", "ex_5d_prior", 0.0), ("ex10_prior", "ex_10d_prior", 0.0),
        ("theme_r1", "theme_r1", 0.0), ("other_top1_r1", "other_top1_r1", 0.0),
        ("other_top1_zt", "other_top1_zt_amt_share", 0.0), ("other_top1_yz", "other_top1_yizi_amt_share", 0.0),
        ("ext_zt_sh", "ext_zt_amt_share", 0.0), ("ext_yizi_sh", "ext_yizi_amt_share", 0.0), ("ext_yizi_cnt", "ext_yizi_cnt", 0.0),
        ("flash_1d", "flash_cnt_1d", 0.0), ("flash_z1", "F_flash_1d_z60", 0.0),
        ("news_z5", "F_news_delta_5d", 0.0), ("news_z7", "F_news_delta_7d", 0.0),
        ("ir_cnt5", "F_ir_cnt_5d", 0.0), ("ir_z60", "F_ir_z60", 0.0), ("broker_z60", "F_broker_z60", 0.0),
        ("us_ret1", "us_ret_1d", 0.0), ("us_dec", "F_us_decouple_signal", 0.0),
        ("reg5d", "F_reg_suppression_5d", 0.0), ("rot_vel", "F_rotation_velocity", 0.0),
        ("waves10", "F_catalyst_waves_10d", 0.0), ("spiral", "F_news_to_flow_spiral", 0.0),
        ("brk", "F_spiral_break_alert", 0.0), ("diff_new5", "F_diffusion_new_5d", 0.0), ("diff5", "F_diffusion_relay_5d", 0.0),
        ("rk_amt_sh", "rk_amt_sh_2d_chg", 0.5), ("rk_sp2", "rk_spread_2d", 0.5),
        ("rk_rel_2d", "rk_rel_2d", 0.5), ("rk_rot_vel", "rk_rot_vel", 0.5),
        ("q1_streak", "q1_streak", 0.0), ("q1q2_streak", "q1q2_streak", 0.0),
        ("trans_q2_q1", "trans_q2_to_q1", 0.0), ("trans_q0_q1", "trans_q0_to_q1", 0.0),
        ("trans_q1_q34", "trans_q1_to_q3q4", 0.0), ("trans_12_brk", "trans_q1q2_to_brk", 0.0),
        ("t4_chg3", "t4_chg3", 0.0), ("t2_chg3", "t2_chg3", 0.0),
    ]
    for short, col, dflt in core_map:
        v_sw = _sw2(col, dflt)
        v_bs = _bsub(col, dflt, use_la_idx=False)
        out[f"t2_sw2_{short}"] = v_sw
        out[f"t2_bsub_{short}"] = v_bs
        out[f"t2_dual_{short}"] = np.where(has_sub, 0.65 * v_bs + 0.35 * v_sw, v_sw).astype(np.float32)

    # Engine F: SUB_THEME vs SW2 Scissors (Sub bursting while broad SW2 not yet crowded!)
    for short in ("t4", "t2", "sp2", "rsp2", "amt_surge", "spiral", "rel_5d", "waves10", "rot_vel", "diff5", "broker_z60", "news_z7"):
        out[f"t2_scis_{short}"] = np.where(has_sub, out[f"t2_bsub_{short}"] - out[f"t2_sw2_{short}"], 0.0).astype(np.float32)

    # Multi-subtheme max / any aggregations
    for short, col, dflt in [
        ("t4", "score_track4_reflex", 50.0), ("t4_nb", "score_t4_no_brk_pen", 50.0),
        ("t2", "score_track2_money", 50.0), ("spiral", "F_news_to_flow_spiral", 0.0),
        ("waves10", "F_catalyst_waves_10d", 0.0), ("rot_vel", "F_rotation_velocity", 0.0),
        ("diff5", "F_diffusion_relay_5d", 0.0), ("bcn08", "F_beacon_20cm_08_cnt_2d", 0.0),
        ("bcn05", "F_beacon_20cm_05_cnt_2d", 0.0), ("reg5d", "F_reg_suppression_5d", 0.0),
        ("zt2", "F_zt_breadth_2d", 0.0), ("bc_net", "F_big_core_net", 0.0),
        ("us_dec", "F_us_decouple_signal", 0.0), ("brk", "F_spiral_break_alert", 0.0),
        ("trans_q2_q1", "trans_q2_to_q1", 0.0), ("trans_q1_q34", "trans_q1_to_q3q4", 0.0),
        ("q1_streak", "q1_streak", 0.0),
    ]:
        out[f"t2_max_{short}"] = _sub_agg(col, "max", dflt)
    out["t2_mean_t4"] = _sub_agg("score_track4_reflex", "mean", 50.0)
    out["t2_max_us_ret1"] = _sub_agg("us_ret_1d", "max", 0.0)
    out["t2_min_us_ret1"] = _sub_agg("us_ret_1d", "min", 0.0)

    # Quadrants (Layer B Full PIT)
    qc_sw = _sw2("q_code", 0.0)
    qc_bs = _bsub("q_code", 0.0, use_la_idx=False)
    sub_qc_mat = np.nan_to_num(sub_m["q_code"][ti_ok], nan=0.0)
    any_q1 = np.where(has_sub, (mem_eff & (sub_qc_mat == 1.0)).any(axis=1), qc_sw == 1.0)
    any_q2 = np.where(has_sub, (mem_eff & (sub_qc_mat == 2.0)).any(axis=1), qc_sw == 2.0)
    any_q1q2 = any_q1 | any_q2
    any_q3 = np.where(has_sub, (mem_eff & (sub_qc_mat == 3.0)).any(axis=1), qc_sw == 3.0)
    any_q4 = np.where(has_sub, (mem_eff & (sub_qc_mat == 4.0)).any(axis=1), qc_sw == 4.0)

    out["t2_bsub_q1"] = (qc_bs == 1.0).astype(np.float32)
    out["t2_bsub_q2"] = (qc_bs == 2.0).astype(np.float32)
    out["t2_bsub_q1q2"] = ((qc_bs == 1.0) | (qc_bs == 2.0)).astype(np.float32)
    out["t2_bsub_q3"] = (qc_bs == 3.0).astype(np.float32)
    out["t2_bsub_q4"] = (qc_bs == 4.0).astype(np.float32)
    out["t2_sw2_q1"] = (qc_sw == 1.0).astype(np.float32)
    out["t2_sw2_q2"] = (qc_sw == 2.0).astype(np.float32)
    out["t2_sw2_q1q2"] = ((qc_sw == 1.0) | (qc_sw == 2.0)).astype(np.float32)
    out["t2_sw2_q3"] = (qc_sw == 3.0).astype(np.float32)
    out["t2_sw2_q4"] = (qc_sw == 4.0).astype(np.float32)
    out["t2_any_q1"] = any_q1.astype(np.float32)
    out["t2_any_q2"] = any_q2.astype(np.float32)
    out["t2_any_q1q2"] = any_q1q2.astype(np.float32)
    out["t2_any_q3_pure"] = (any_q3 & (~any_q1q2)).astype(np.float32)
    out["t2_any_q4"] = any_q4.astype(np.float32)
    out["t2_any_brk"] = ((out["t2_max_brk"] > 0.5) | (out["t2_sw2_brk"] > 0.5)).astype(np.float32)
    out["t2_q1q2_nobrk"] = (out["t2_bsub_q1q2"] * (1.0 - out["t2_bsub_brk"])).astype(np.float32)
    out["t2_any_q1q2_nobrk"] = (any_q1q2 & (out["t2_bsub_brk"] < 0.5)).astype(np.float32)

    # Layer A (<= T 15:00) strictly isolated scores, transitions & quadrants
    for short, col, dflt in [
        ("t4", "la_score_t4", 50.0), ("t4_nb", "la_score_t4_nb", 50.0), ("t2", "la_score_money", 50.0),
        ("q1_streak", "la_q1_streak", 0.0), ("q1q2_streak", "la_q1q2_streak", 0.0),
        ("trans_q2_q1", "la_trans_q2_to_q1", 0.0), ("trans_q0_q1", "la_trans_q0_to_q1", 0.0),
        ("trans_q1_q34", "la_trans_q1_to_q3q4", 0.0), ("trans_12_brk", "la_trans_q1q2_to_brk", 0.0),
        ("t4_chg3", "la_t4_chg3", 0.0), ("t2_chg3", "la_t2_chg3", 0.0),
    ]:
        v_sw = _sw2(col, dflt)
        v_bs = _bsub(col, dflt, use_la_idx=True)
        out[f"t2_la_sw2_{short}"] = v_sw
        out[f"t2_la_bsub_{short}"] = v_bs
        out[f"t2_la_dual_{short}"] = np.where(has_sub, 0.65 * v_bs + 0.35 * v_sw, v_sw).astype(np.float32)

    out["t2_la_scis_t4"] = np.where(has_sub, out["t2_la_bsub_t4"] - out["t2_la_sw2_t4"], 0.0).astype(np.float32)
    out["t2_la_scis_t2"] = np.where(has_sub, out["t2_la_bsub_t2"] - out["t2_la_sw2_t2"], 0.0).astype(np.float32)

    la_qc_sw = _sw2("la_q_code", 0.0)
    la_qc_bs = _bsub("la_q_code", 0.0, use_la_idx=True)
    sub_la_qc_mat = np.nan_to_num(sub_m["la_q_code"][ti_ok], nan=0.0)
    la_any_q1 = np.where(has_sub, (mem_eff & (sub_la_qc_mat == 1.0)).any(axis=1), la_qc_sw == 1.0)
    la_any_q2 = np.where(has_sub, (mem_eff & (sub_la_qc_mat == 2.0)).any(axis=1), la_qc_sw == 2.0)
    la_any_q1q2 = la_any_q1 | la_any_q2
    la_any_q3 = np.where(has_sub, (mem_eff & (sub_la_qc_mat == 3.0)).any(axis=1), la_qc_sw == 3.0)
    la_any_q4 = np.where(has_sub, (mem_eff & (sub_la_qc_mat == 4.0)).any(axis=1), la_qc_sw == 4.0)

    out["t2_la_bsub_q1"] = (la_qc_bs == 1.0).astype(np.float32)
    out["t2_la_bsub_q2"] = (la_qc_bs == 2.0).astype(np.float32)
    out["t2_la_bsub_q1q2"] = ((la_qc_bs == 1.0) | (la_qc_bs == 2.0)).astype(np.float32)
    out["t2_la_bsub_q3"] = (la_qc_bs == 3.0).astype(np.float32)
    out["t2_la_bsub_q4"] = (la_qc_bs == 4.0).astype(np.float32)
    out["t2_la_sw2_q1q2"] = ((la_qc_sw == 1.0) | (la_qc_sw == 2.0)).astype(np.float32)
    out["t2_la_sw2_q3"] = (la_qc_sw == 3.0).astype(np.float32)
    out["t2_la_any_q1q2"] = la_any_q1q2.astype(np.float32)
    out["t2_la_any_q3_pure"] = (la_any_q3 & (~la_any_q1q2)).astype(np.float32)
    out["t2_la_any_q4"] = la_any_q4.astype(np.float32)
    out["t2_la_q1q2_nobrk"] = (out["t2_la_bsub_q1q2"] * (1.0 - out["t2_bsub_brk"])).astype(np.float32)

    for mk_k, mk_arr in ctx["mkt_ctx"].items():
        out[mk_k] = np.where(ok, mk_arr[ti_ok], 0.0).astype(np.float32)

    res = pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)

    if t1_df is not None and not t1_df.empty:
        res["_dt_k"] = res[date_col].astype(str).str[:10]
        res["_c6_k"] = res["ticker"].astype(str).str[:6]
        t1_use = t1_df.drop_duplicates(["date", "code6"], keep="first")
        res = res.merge(t1_use, left_on=["_dt_k", "_c6_k"], right_on=["date", "code6"], how="left", suffixes=("", "_drop_t1"))
        drop_c = [c for c in res.columns if c.endswith("_drop_t1") or c in ("_dt_k", "_c6_k", "code6")]
        if date_col != "date" and "date" in res.columns:
            drop_c.append("date")
        elif date_col == "date" and "date_drop_t1" in res.columns:
            pass
        res = res.drop(columns=[c for c in drop_c if c in res.columns])
    return res


def verify_truncation_zero_drift() -> float:
    """Verify exact max_diff == 0.0 at 2024-12-31 physical truncation across all 4 pools (Table 2 + Table 1)."""
    ctx_full = load_table2_context("2026-12-02")
    ctx_tr = load_table2_context("2024-12-31")
    all_c = set()
    dfs_f, dfs_t = {}, {}
    for fam in ("s1", "s2", "s3", "s4"):
        df_iv = pd.read_parquet(W2B_CACHE / f"pool_{fam}_isval.parquet", columns=["date", "ticker"])
        dfs_f[fam] = df_iv[df_iv["date"].astype(str) <= "2024-12-31"].sort_values(["date", "ticker"]).reset_index(drop=True)
        dfs_t[fam] = pd.read_parquet(W2B_CACHE / f"trunc_{fam}_20241231.parquet", columns=["date", "ticker"]).sort_values(["date", "ticker"]).reset_index(drop=True)
        assert len(dfs_f[fam]) == len(dfs_t[fam]), f"Row mismatch {fam}"
        all_c.update(dfs_f[fam]["ticker"].astype(str).str[:6].tolist())

    t1_full = load_table1_for_candidates(all_c, "2026-12-02")
    t1_tr = load_table1_for_candidates(all_c, "2024-12-31")

    max_diff = 0.0
    n_chk = 0
    for fam in ("s1", "s2", "s3", "s4"):
        jf = attach_table2_features(dfs_f[fam], ctx_full, t1_df=t1_full)
        jt = attach_table2_features(dfs_t[fam], ctx_tr, t1_df=t1_tr)
        chk_cols = [c for c in jf.columns if c.startswith(("t2_", "t1_"))]
        n_chk = len(chk_cols)
        for c in chk_cols:
            a = pd.to_numeric(jf[c], errors="coerce").to_numpy(np.float64)
            b = pd.to_numeric(jt[c], errors="coerce").to_numpy(np.float64)
            bn = np.isnan(a) & np.isnan(b)
            d = float(np.max(np.where(bn, 0.0, np.abs(np.nan_to_num(a, nan=1e9) - np.nan_to_num(b, nan=1e9)))))
            if d > max_diff:
                max_diff = d
                if d > 0.0:
                    print(f"[TRUNC DRIFT] {fam} {c}: {d}")
    print(f"[Table2+Table1 PIT Bridge Trunc Check <= 2024-12-31] checked {n_chk} cols across S1..S4 -> max_diff = {max_diff:.1e}")
    assert max_diff == 0.0, f"Truncation drift detected: {max_diff}"
    return max_diff


if __name__ == "__main__":
    verify_truncation_zero_drift()

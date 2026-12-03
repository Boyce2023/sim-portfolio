#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_parallel_engine.py
===================
Strictly PIT, zero-lookahead, zero-yfinance (D12) research & simulation engine
for parallel mainline-resonance A-share paradigms (Tracks P1..P5).
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
FEATURE_DIR = SIM / "data/feature_store"
STOCK_PQ = FEATURE_DIR / "stock_flow_chip_pit.parquet"
MAINLINE_PQ = FEATURE_DIR / "mainline_reflexivity_pit.parquet"
RES_DIR = SIM / "backtests_astock/rd_money_info_mainline_resonance_20261203"
RES_CACHE = RES_DIR / "_cache"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

SUB_FEATS = [
    "score_track4_reflex",
    "score_t4_no_brk_pen",
    "score_track2_money",
    "score_track1_info",
    "score_track3_static",
    "amt_yi",
    "amt_share",
    "F_news_to_flow_spiral",
    "F_catalyst_waves_10d",
    "F_diffusion_relay_5d",
    "F_rotation_velocity",
    "rk_rot_vel",
    "F_amt_share_2d_chg",
    "F_amt_share_1d_chg",
    "F_rel_spread_ratio_1d",
    "F_rel_spread_ratio",
    "F_rel_spread_ratio_2d",
    "F_up_dn_spread_2d_bps",
    "F_spiral_break_alert",
    "F_beacon_20cm_08_cnt_2d",
    "F_beacon_20cm_05_cnt_2d",
    "F_zt_breadth_2d",
    "F_zt_1d",
    "F_20cm_elastic_cnt_2d",
    "F_big_core_up",
    "F_big_core_dn",
    "F_big_core_net",
    "F_lhb_inst_cnt_2d",
    "F_lhb_inst_net_2d_yi",
    "F_margin_net_2d_chg",
    "F_early_seal_ratio_2d",
    "F_consec_zt_2d",
    "F_reg_suppression_5d",
    "F_rel_strength_1d",
    "F_rel_strength_2d",
    "theme_r1",
    "theme_rel_5d",
    "theme_rel_10d",
    "ex_5d_prior",
    "ex_10d_prior",
    "ext_yizi_amt_share",
    "other_top1_r1",
    "rank_t4",
    "rank_t4_nb",
    "rank_rot",
    "is_q1",
    "is_q2",
    "is_q3",
    "is_q4",
]


def load_csi300_returns(cal: list[str]) -> np.ndarray:
    idx_j = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8"))
    sh300 = idx_j["sh000300"]
    all_dts = sorted(sh300.keys())
    ret_map = {all_dts[i]: sh300[all_dts[i]] / sh300[all_dts[i - 1]] - 1.0 for i in range(1, len(all_dts))}
    return np.array([ret_map.get(d, 0.0) for d in cal], dtype=np.float64)


def build_pit_context(cutoff: str = "2026-12-02") -> dict[str, Any]:
    """Build strictly PIT dense daily price tensor & theme tensors <= cutoff."""
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    cal = [str(d) for d in npz["cal"] if str(d) <= cutoff]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    codes = [str(c).zfill(6) for c in npz["codes"]]
    N = len(codes)
    c2j = {c: j for j, c in enumerate(codes)}
    sw2_list = [str(x) for x in npz["sw2_list"]]
    sub_ids = [str(x) for x in npz["sub_ids"]]
    stock_sw2 = npz["stock_sw2"][:T].astype(np.int16)
    sub_mask = npz["sub_mask"][:T].astype(np.uint64)

    # Load daily OHLC & status from stock_flow_chip_pit strictly <= cutoff
    cols = [
        "date", "code6", "mkt", "is_st", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "is_zt", "is_yizi", "is_dt", "amt_yi", "ret",
    ]
    df = pq.read_table(STOCK_PQ, columns=cols, filters=[("date", "<=", cutoff)]).to_pandas()
    df["ti"] = df["date"].map(d2i)
    df["j"] = df["code6"].map(c2j)
    df = df[df["ti"].notna() & df["j"].notna()].copy()
    ti_arr = df["ti"].to_numpy(dtype=np.int32)
    jj_arr = df["j"].to_numpy(dtype=np.int32)

    ao = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    pac = np.full((T, N), np.nan, dtype=np.float32)
    qfq_arr = np.ones((T, N), dtype=np.float32)
    open_raw = np.full((T, N), np.nan, dtype=np.float32)
    close_raw = np.full((T, N), np.nan, dtype=np.float32)
    pre_raw = np.full((T, N), np.nan, dtype=np.float32)
    has_trade = np.zeros((T, N), dtype=bool)
    is_st = np.zeros((T, N), dtype=bool)
    is_zt = np.zeros((T, N), dtype=bool)
    is_yizi = np.zeros((T, N), dtype=bool)
    is_dt = np.zeros((T, N), dtype=bool)
    lim = np.full((T, N), 0.10, dtype=np.float32)

    qfq_v = np.where(df["qfq_factor"].to_numpy(np.float32) > 0, df["qfq_factor"].to_numpy(np.float32), 1.0)
    ao[ti_arr, jj_arr] = df["open"].to_numpy(np.float32) / qfq_v
    ah[ti_arr, jj_arr] = df["high"].to_numpy(np.float32) / qfq_v
    al[ti_arr, jj_arr] = df["low"].to_numpy(np.float32) / qfq_v
    ac[ti_arr, jj_arr] = df["adj_close"].to_numpy(np.float32)
    pac[ti_arr, jj_arr] = df["pre_close"].to_numpy(np.float32) / qfq_v
    qfq_arr[ti_arr, jj_arr] = qfq_v
    open_raw[ti_arr, jj_arr] = df["open"].to_numpy(np.float32)
    close_raw[ti_arr, jj_arr] = df["close"].to_numpy(np.float32)
    pre_raw[ti_arr, jj_arr] = df["pre_close"].to_numpy(np.float32)
    has_trade[ti_arr, jj_arr] = True
    st_v = df["is_st"].to_numpy(bool)
    is_st[ti_arr, jj_arr] = st_v
    is_zt[ti_arr, jj_arr] = df["is_zt"].to_numpy(bool)
    is_yizi[ti_arr, jj_arr] = df["is_yizi"].to_numpy(bool)
    is_dt[ti_arr, jj_arr] = df["is_dt"].to_numpy(bool)

    mkt_v = df["mkt"].to_numpy()
    lim_v = np.where(mkt_v == "30cm", 0.30, np.where(mkt_v == "20cm", 0.20, np.where(st_v, 0.05, 0.10))).astype(np.float32)
    lim[ti_arr, jj_arr] = lim_v

    # Forward-fill ac for suspended days MTM
    ac_ff = ac.copy()
    for t in range(1, T):
        miss = ~np.isfinite(ac_ff[t])
        ac_ff[t, miss] = ac_ff[t - 1, miss]

    # Market daily context strictly from PIT stock_flow_chip_pit
    mkt_ctx = pd.DataFrame({
        "date": cal,
        "mkt_zt_cnt": np.sum(is_zt & (~is_st), axis=1),
        "mkt_dt_cnt": np.sum(is_dt & (~is_st), axis=1),
        "mkt_yizi_cnt": np.sum(is_yizi & (~is_st), axis=1),
    })
    non_st = df[~df["is_st"]].copy()
    agg = non_st.groupby("date").agg(
        mkt_up_ratio=("ret", lambda x: float(np.mean(x > 0))),
        mkt_amt_yi=("amt_yi", "sum"),
        mkt_20cm_zt=("is_zt", lambda x: 0),  # overwritten below
    )
    z20 = non_st[non_st["mkt"] == "20cm"].groupby("date")["is_zt"].sum()
    z10 = non_st[non_st["mkt"].isin(["SH10", "SZ10"])].groupby("date")["is_zt"].sum()
    mkt_ctx["mkt_up_ratio"] = mkt_ctx["date"].map(agg["mkt_up_ratio"]).fillna(0.5)
    mkt_ctx["mkt_amt_yi"] = mkt_ctx["date"].map(agg["mkt_amt_yi"]).fillna(0.0)
    mkt_ctx["mkt_20cm_zt"] = mkt_ctx["date"].map(z20).fillna(0).astype(int)
    mkt_ctx["mkt_10cm_zt"] = mkt_ctx["date"].map(z10).fillna(0).astype(int)
    c300_ret = load_csi300_returns(cal)
    mkt_ctx["c300_ret_1d"] = c300_ret
    c3_nav = np.cumprod(1.0 + c300_ret)
    c3_5d = np.zeros(T, dtype=np.float64)
    for t in range(5, T):
        c3_5d[t] = c3_nav[t] / c3_nav[t - 5] - 1.0
    mkt_ctx["c300_ret_5d"] = c3_5d

    # Load mainline_reflexivity_pit (for trunc2024, verify/score directly from panel_pit_trunc2024 if present)
    if cutoff <= "2024-12-31" and (RES_CACHE / "panel_pit_trunc2024.parquet").exists():
        sys.path.insert(0, str(RES_DIR))
        import step2_scorecard_and_ablation as s2  # noqa: E402
        ml_raw = pd.read_parquet(RES_CACHE / "panel_pit_trunc2024.parquet")
        ml_df = s2.score_panel_all_tracks(ml_raw)
    else:
        ml_df = pd.read_parquet(MAINLINE_PQ, filters=[("trade_date", "<=", cutoff)])

    sub_df = ml_df[ml_df["theme_layer"] == "SUB_THEME"].copy()
    sw2_df = ml_df[ml_df["theme_layer"] == "SW2"].copy()

    # Cross-sectional daily rank within SUB_THEME (strictly same day <= t)
    sub_df["rank_t4"] = sub_df.groupby("trade_date")["score_track4_reflex"].rank(ascending=False, method="min")
    sub_df["rank_t4_nb"] = sub_df.groupby("trade_date")["score_t4_no_brk_pen"].rank(ascending=False, method="min")
    sub_df["rank_rot"] = sub_df.groupby("trade_date")["F_rotation_velocity"].rank(ascending=False, method="min")
    for qv, cname in [("Q1_Resonance", "is_q1"), ("Q2_StealthFlow", "is_q2"), ("Q3_EmptyNoise", "is_q3"), ("Q4_BleedSource", "is_q4")]:
        sub_df[cname] = (sub_df["quadrant"] == qv).astype(np.float32)
        sw2_df[cname] = (sw2_df["quadrant"] == qv).astype(np.float32)

    sub_id2k = {tid: k for k, tid in enumerate(sub_ids)}
    sw2_id2k = {nm: k for k, nm in enumerate(sw2_list)}
    K_sub, K_sw2 = len(sub_ids), len(sw2_list)

    sub_tensor: dict[str, np.ndarray] = {}
    s_ti = sub_df["trade_date"].map(d2i).to_numpy(dtype=np.int32)
    s_k = sub_df["theme_id"].map(sub_id2k).fillna(-1).to_numpy(dtype=np.int32)
    valid_s = s_k >= 0
    for col in SUB_FEATS:
        arr = np.full((T, K_sub), np.nan, dtype=np.float32)
        if col in sub_df.columns:
            arr[s_ti[valid_s], s_k[valid_s]] = sub_df[col].to_numpy(np.float32)[valid_s]
        sub_tensor[col] = arr

    sw2_tensor: dict[str, np.ndarray] = {}
    w_ti = sw2_df["trade_date"].map(d2i).to_numpy(dtype=np.int32)
    w_k = sw2_df["theme_id"].map(sw2_id2k).fillna(-1).to_numpy(dtype=np.int32)
    valid_w = w_k >= 0
    for col in ["score_track4_reflex", "score_t4_no_brk_pen", "score_track2_money", "F_spiral_break_alert", "F_beacon_20cm_08_cnt_2d", "F_beacon_20cm_05_cnt_2d", "is_q1", "is_q2", "is_q3", "is_q4"]:
        arr = np.full((T, K_sw2), np.nan, dtype=np.float32)
        if col in sw2_df.columns:
            arr[w_ti[valid_w], w_k[valid_w]] = sw2_df[col].to_numpy(np.float32)[valid_w]
        sw2_tensor[col] = arr

    return {
        "cutoff": cutoff, "cal": cal, "T": T, "d2i": d2i,
        "codes": codes, "N": N, "c2j": c2j,
        "sw2_list": sw2_list, "sub_ids": sub_ids,
        "stock_sw2": stock_sw2, "sub_mask": sub_mask,
        "sub_tensor": sub_tensor, "sw2_tensor": sw2_tensor,
        "ao": ao, "ah": ah, "al": al, "ac": ac, "ac_ff": ac_ff, "pac": pac,
        "qfq": qfq_arr, "open_raw": open_raw, "close_raw": close_raw, "pre_raw": pre_raw,
        "has_trade": has_trade, "is_st": is_st, "is_zt": is_zt, "is_yizi": is_yizi, "is_dt": is_dt, "lim": lim,
        "c300_ret": c300_ret, "mkt_ctx": mkt_ctx,
    }


def attach_mainline_vec(ctx: dict[str, Any], ti_arr: np.ndarray, j_arr: np.ndarray) -> pd.DataFrame:
    """Vectorized strictly PIT attachment of mainline + SW2 features at (sig_ti, j)."""
    M = len(ti_arr)
    K = len(ctx["sub_ids"])
    mvals = ctx["sub_mask"][ti_arr, j_arr]
    bit_mat = ((mvals[:, None] >> np.arange(K, dtype=np.uint64)[None, :]) & 1).astype(bool)
    has_sub = bit_mat.any(axis=1)

    st = ctx["sub_tensor"]
    wt = ctx["sw2_tensor"]
    sw2_i = ctx["stock_sw2"][ti_arr, j_arr]
    has_sw2 = sw2_i >= 0
    sw2_safe = np.maximum(sw2_i, 0)

    def _sw2_val(col: str, default: float = 0.0) -> np.ndarray:
        v = np.where(has_sw2, wt[col][ti_arr, sw2_safe], default)
        return np.where(np.isfinite(v), v, default)

    sw_t4 = _sw2_val("score_track4_reflex", 50.0)
    sw_t4_nb = _sw2_val("score_t4_no_brk_pen", 50.0)
    sw_t2 = _sw2_val("score_track2_money", 50.0)
    sw_brk = _sw2_val("F_spiral_break_alert", 0.0)
    sw_b08 = _sw2_val("F_beacon_20cm_08_cnt_2d", 0.0)
    sw_b05 = _sw2_val("F_beacon_20cm_05_cnt_2d", 0.0)
    sw_q1 = _sw2_val("is_q1", 0.0)
    sw_q2 = _sw2_val("is_q2", 0.0)
    sw_q3 = _sw2_val("is_q3", 0.0)
    sw_q4 = _sw2_val("is_q4", 0.0)

    # For SUB_THEME, select best_sub by highest score_track4_reflex (matches MainlineFeatureLookup!)
    t4_mat = st["score_track4_reflex"][ti_arr, :]
    t4_masked = np.where(bit_mat & np.isfinite(t4_mat), t4_mat, -1e9)
    best_k = np.argmax(t4_masked, axis=1)
    best_valid = has_sub & (t4_masked[np.arange(M), best_k] > -1e8)

    t4nb_mat = st["score_t4_no_brk_pen"][ti_arr, :]
    t4nb_masked = np.where(bit_mat & np.isfinite(t4nb_mat), t4nb_mat, -1e9)
    best_k_nb = np.argmax(t4nb_masked, axis=1)

    rot_mat = st["F_rotation_velocity"][ti_arr, :]
    rot_masked = np.where(bit_mat & np.isfinite(rot_mat), rot_mat, -1e9)
    best_k_rot = np.argmax(rot_masked, axis=1)

    def _sub_best(col: str, idx_k: np.ndarray, fb: np.ndarray) -> np.ndarray:
        v = st[col][ti_arr, idx_k]
        return np.where(best_valid & np.isfinite(v), v, fb)

    def _sub_max(col: str, fb: np.ndarray) -> np.ndarray:
        m = np.where(bit_mat & np.isfinite(st[col][ti_arr, :]), st[col][ti_arr, :], -1e9)
        mx = np.max(m, axis=1)
        return np.where(best_valid & (mx > -1e8), mx, fb)

    def _sub_min(col: str, fb: np.ndarray) -> np.ndarray:
        m = np.where(bit_mat & np.isfinite(st[col][ti_arr, :]), st[col][ti_arr, :], 1e9)
        mn = np.min(m, axis=1)
        return np.where(best_valid & (mn < 1e8), mn, fb)

    def _sub_any(col: str, thr: float = 0.5) -> np.ndarray:
        m = bit_mat & (np.nan_to_num(st[col][ti_arr, :], nan=0.0) >= thr)
        return m.any(axis=1).astype(np.int8)

    bs_t4 = _sub_best("score_track4_reflex", best_k, sw_t4)
    bs_t4_nb = _sub_best("score_t4_no_brk_pen", best_k_nb, sw_t4_nb)
    bs_t1 = _sub_max("score_track1_info", np.full(M, 50.0, dtype=np.float32))
    bs_t3 = _sub_max("score_track3_static", np.full(M, 50.0, dtype=np.float32))
    bs_t2 = _sub_max("score_track2_money", sw_t2)
    bs_amt_yi = _sub_best("amt_yi", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_amt_sh = _sub_best("amt_share", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_sp = _sub_max("F_news_to_flow_spiral", np.zeros(M, dtype=np.float32))
    bs_cw = _sub_max("F_catalyst_waves_10d", np.zeros(M, dtype=np.float32))
    bs_dif = _sub_max("F_diffusion_relay_5d", np.zeros(M, dtype=np.float32))
    bs_rot = _sub_max("F_rotation_velocity", np.zeros(M, dtype=np.float32))
    bs_rk_rot = _sub_min("rank_rot", np.full(M, 60.0, dtype=np.float32))
    bs_amt1 = _sub_best("F_amt_share_1d_chg", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_amt2 = _sub_best("F_amt_share_2d_chg", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_rsp1 = _sub_best("F_rel_spread_ratio", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_rsp2 = _sub_best("F_rel_spread_ratio_2d", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_sbps = _sub_best("F_up_dn_spread_2d_bps", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_zt2 = _sub_max("F_zt_breadth_2d", np.zeros(M, dtype=np.float32))
    bs_zt1 = _sub_max("F_zt_1d", np.zeros(M, dtype=np.float32))
    bs_el20 = _sub_max("F_20cm_elastic_cnt_2d", np.zeros(M, dtype=np.float32))
    bs_bc_up = _sub_max("F_big_core_up", np.zeros(M, dtype=np.float32))
    bs_bc_dn = _sub_best("F_big_core_dn", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_bc_net = _sub_max("F_big_core_net", np.zeros(M, dtype=np.float32))
    bs_inst_c2 = _sub_max("F_lhb_inst_cnt_2d", np.zeros(M, dtype=np.float32))
    bs_inst2 = _sub_max("F_lhb_inst_net_2d_yi", np.zeros(M, dtype=np.float32))
    bs_mg2 = _sub_max("F_margin_net_2d_chg", np.zeros(M, dtype=np.float32))
    bs_esr = _sub_max("F_early_seal_ratio_2d", np.zeros(M, dtype=np.float32))
    bs_czt = _sub_max("F_consec_zt_2d", np.zeros(M, dtype=np.float32))
    bs_reg5 = _sub_max("F_reg_suppression_5d", np.zeros(M, dtype=np.float32))
    bs_r1 = _sub_best("theme_r1", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_rel1 = _sub_best("F_rel_strength_1d", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_rel2 = _sub_best("F_rel_strength_2d", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_rel5 = _sub_best("theme_rel_5d", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_rel10 = _sub_best("theme_rel_10d", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_ex5p = _sub_best("ex_5d_prior", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_ex10p = _sub_best("ex_10d_prior", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_ext_yz = _sub_best("ext_yizi_amt_share", best_k_nb, np.zeros(M, dtype=np.float32))
    bs_oth1 = _sub_best("other_top1_r1", best_k_nb, np.zeros(M, dtype=np.float32))
    n_sub_match = bit_mat.sum(axis=1).astype(np.int16)
    n_sub_q1 = (bit_mat & (np.nan_to_num(st["is_q1"][ti_arr, :], nan=0.0) >= 0.5)).sum(axis=1).astype(np.int16)

    bs_rk_t4 = _sub_min("rank_t4", np.full(M, 60.0, dtype=np.float32))
    bs_rk_t4_nb = _sub_min("rank_t4_nb", np.full(M, 60.0, dtype=np.float32))
    bs_brk = _sub_best("F_spiral_break_alert", best_k, sw_brk).astype(np.int8)
    bs_nb_brk = _sub_best("F_spiral_break_alert", best_k_nb, sw_brk).astype(np.int8)
    any_brk = (_sub_any("F_spiral_break_alert") | (sw_brk >= 0.5)).astype(np.int8)
    any_q1 = np.where(best_valid, _sub_any("is_q1"), (sw_q1 >= 0.5).astype(np.int8))
    any_q2 = np.where(best_valid, _sub_any("is_q2"), (sw_q2 >= 0.5).astype(np.int8))
    any_q4 = np.where(best_valid, _sub_any("is_q4"), (sw_q4 >= 0.5).astype(np.int8))
    all_q3 = np.where(
        best_valid,
        ((~bit_mat) | (np.nan_to_num(st["is_q3"][ti_arr, :], nan=0.0) >= 0.5)).all(axis=1).astype(np.int8),
        (sw_q3 >= 0.5).astype(np.int8),
    )
    any_bcn08 = (_sub_any("F_beacon_20cm_08_cnt_2d", 1.0) | (sw_b08 >= 1.0)).astype(np.int8)
    any_bcn05 = (_sub_any("F_beacon_20cm_05_cnt_2d", 1.0) | (sw_b05 >= 1.0)).astype(np.int8)

    dual_t4 = np.where(best_valid, 0.65 * bs_t4 + 0.35 * sw_t4, sw_t4)
    dual_t4_nb = np.where(best_valid, 0.65 * bs_t4_nb + 0.35 * sw_t4_nb, sw_t4_nb)
    dual_t2 = np.where(best_valid, 0.65 * bs_t2 + 0.35 * sw_t2, sw_t2)

    sub_names = np.array(ctx["sub_ids"], dtype=object)
    sw2_names = np.array(ctx["sw2_list"], dtype=object)
    best_sub_id = np.where(best_valid, sub_names[best_k], np.where(has_sw2, sw2_names[sw2_safe], ""))
    best_sub_id_nb = np.where(best_valid, sub_names[best_k_nb], np.where(has_sw2, sw2_names[sw2_safe], ""))
    best_sub_id_rot = np.where(best_valid, sub_names[best_k_rot], "")

    return pd.DataFrame({
        "ml_has_sub": best_valid.astype(np.int8),
        "best_sub_id": best_sub_id,
        "best_sub_id_nb": best_sub_id_nb,
        "best_sub_id_rot": best_sub_id_rot,
        "sw2_t4": np.round(sw_t4, 2),
        "sw2_t4_nb": np.round(sw_t4_nb, 2),
        "sw2_t2": np.round(sw_t2, 2),
        "sw2_brk": sw_brk.astype(np.int8),
        "best_sub_t4": np.round(bs_t4, 2),
        "best_sub_t4_nb": np.round(bs_t4_nb, 2),
        "best_sub_t1": np.round(bs_t1, 2),
        "best_sub_t2": np.round(bs_t2, 2),
        "best_sub_t3": np.round(bs_t3, 2),
        "best_sub_amt_yi": np.round(bs_amt_yi, 2),
        "best_sub_amt_sh": np.round(bs_amt_sh, 5),
        "best_sub_sp": np.round(bs_sp, 3),
        "best_sub_cw": np.round(bs_cw, 2),
        "best_sub_diff": np.round(bs_dif, 3),
        "best_sub_rot": np.round(bs_rot, 3),
        "best_sub_rk_rot": bs_rk_rot.astype(np.int16),
        "best_sub_amt1": np.round(bs_amt1, 5),
        "best_sub_amt2": np.round(bs_amt2, 5),
        "best_sub_rsp1": np.round(bs_rsp1, 3),
        "best_sub_rsp2": np.round(bs_rsp2, 3),
        "best_sub_sbps": np.round(bs_sbps, 2),
        "best_sub_zt2": np.round(bs_zt2, 1),
        "best_sub_zt1": np.round(bs_zt1, 1),
        "best_sub_el20": np.round(bs_el20, 1),
        "best_sub_bc_up": np.round(bs_bc_up, 1),
        "best_sub_bc_dn": np.round(bs_bc_dn, 1),
        "best_sub_bc_net": np.round(bs_bc_net, 1),
        "best_sub_inst_c2": np.round(bs_inst_c2, 1),
        "best_sub_inst2": np.round(bs_inst2, 3),
        "best_sub_mg2": np.round(bs_mg2, 5),
        "best_sub_esr": np.round(bs_esr, 3),
        "best_sub_czt": np.round(bs_czt, 1),
        "best_sub_reg5": np.round(bs_reg5, 1),
        "best_sub_r1": np.round(bs_r1, 4),
        "best_sub_rel1": np.round(bs_rel1, 4),
        "best_sub_rel2": np.round(bs_rel2, 4),
        "best_sub_rel5": np.round(bs_rel5, 4),
        "best_sub_rel10": np.round(bs_rel10, 4),
        "best_sub_ex5p": np.round(bs_ex5p, 4),
        "best_sub_ex10p": np.round(bs_ex10p, 4),
        "best_sub_ext_yz": np.round(bs_ext_yz, 4),
        "best_sub_oth1": np.round(bs_oth1, 4),
        "n_sub_match": n_sub_match,
        "n_sub_q1": n_sub_q1,
        "best_sub_rk_t4": bs_rk_t4.astype(np.int16),
        "best_sub_rk_t4_nb": bs_rk_t4_nb.astype(np.int16),
        "best_sub_brk": bs_brk,
        "best_sub_nb_brk": bs_nb_brk,
        "any_brk": any_brk,
        "any_q1": any_q1,
        "any_q2": any_q2,
        "any_q4": any_q4,
        "all_q3": all_q3,
        "any_bcn08": any_bcn08,
        "any_bcn05": any_bcn05,
        "dual_t4": np.round(dual_t4, 2),
        "dual_t4_nb": np.round(dual_t4_nb, 2),
        "dual_t2": np.round(dual_t2, 2),
    })


def simulate_trade_causal(
    ctx: dict[str, Any],
    buy_ti: int,
    j: int,
    buy_mode: str = "OPEN",
    exit_cfg: dict[str, Any] | None = None,
    fee_rt: float = 0.0030,
) -> dict[str, Any] | None:
    """
    Strictly causal daily trade simulator with DtDefer, ZT extension, MA5/MA10 trend ride, and exact MTM tie-out.
    - buy_mode: 'OPEN' (09:25 auction), 'TOUCH_ZT' (intraday ZT sweep if open<zt and high>=zt),
                or 'EOD_1455' (buy close on day buy_ti if not ZT and not DT).
    """
    T = ctx["T"]
    if buy_ti >= T - 1:
        return None
    if not ctx["has_trade"][buy_ti, j] or ctx["is_st"][buy_ti, j]:
        return None

    ao_b = float(ctx["ao"][buy_ti, j])
    ah_b = float(ctx["ah"][buy_ti, j])
    ac_b = float(ctx["ac"][buy_ti, j])
    pac_b = float(ctx["pac"][buy_ti, j])
    lim_b = float(ctx["lim"][buy_ti, j])
    if not (np.isfinite(ao_b) and ao_b > 0 and np.isfinite(ac_b) and ac_b > 0 and np.isfinite(pac_b) and pac_b > 0):
        return None

    op_ret = ao_b / pac_b - 1.0
    if buy_mode == "EOD_1455":
        if bool(ctx["is_zt"][buy_ti, j]) or bool(ctx["is_dt"][buy_ti, j]):
            return None
        buy_adj = ac_b
        buy_hhmm = 1455
    else:
        if bool(ctx["is_yizi"][buy_ti, j]) or op_ret >= lim_b - 0.004:
            return None
        if buy_mode == "TOUCH_ZT":
            pre_r = float(ctx["pre_raw"][buy_ti, j])
            zt_raw = round(pre_r * (1.0 + lim_b) + 1e-9, 2)
            zt_adj = zt_raw / float(ctx["qfq"][buy_ti, j])
            if not (np.isfinite(ah_b) and ah_b >= zt_adj - 1e-4):
                return None
            buy_adj = zt_adj
            buy_hhmm = 1000
        else:
            buy_adj = ao_b
            buy_hhmm = 925

    cfg = exit_cfg or {}
    mode = cfg.get("mode", "ZT_EXTEND")
    hold_days = int(cfg.get("hold_days", 1))
    max_hold = int(cfg.get("max_hold", hold_days + 3))
    weak_open_cut = cfg.get("weak_open_cut", None)
    take_open_pct = cfg.get("take_open_pct", None)
    stop_close_pct = cfg.get("stop_close_pct", None)
    tp_close_pct = cfg.get("tp_close_pct", None)
    trail_dd = cfg.get("trail_dd", None)
    trail_arm = float(cfg.get("trail_arm", 0.08))
    ma_len = int(cfg.get("ma_len", 5))

    ex_ti = None
    ex_hhmm = 1500
    ex_adj = None
    ex_rsn = ""
    peak_c = buy_adj

    tgt_ti = min(buy_ti + hold_days, T - 1)
    max_ti = min(buy_ti + max_hold, T - 1)

    for k in range(buy_ti + 1, T):
        ht_k = bool(ctx["has_trade"][k, j])
        if not ht_k:
            if k == T - 1:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, float(ctx["ac_ff"][k, j]), "END_HOLD"
                break
            continue

        ao_k = float(ctx["ao"][k, j])
        ac_k = float(ctx["ac"][k, j])
        pac_k = float(ctx["pac"][k, j])
        lim_k = float(ctx["lim"][k, j])
        op_k = ao_k / pac_k - 1.0 if (np.isfinite(pac_k) and pac_k > 0) else 0.0
        can_sell_open = (op_k > -lim_k + 0.004)
        can_sell_close = (not bool(ctx["is_dt"][k, j]))
        prev_zt = bool(ctx["is_zt"][k - 1, j])

        if ex_rsn == "DEFER_DT":
            if can_sell_open:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 925, ao_k, "DT_DEFER_OPEN"
                break
            elif can_sell_close:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, ac_k, "DT_DEFER_CLOSE"
                break
            elif k == T - 1:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, ac_k, "END_DT"
                break
            continue

        if weak_open_cut is not None and (not prev_zt) and op_k <= float(weak_open_cut) and can_sell_open:
            ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 925, ao_k, "WEAK_OPEN_CUT"
            break
        if take_open_pct is not None and op_k >= float(take_open_pct) and (op_k < lim_k - 0.004) and can_sell_open:
            ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 925, ao_k, "OPEN_TP"
            break

        if ac_k > peak_c:
            peak_c = ac_k
        cur_ret = ac_k / buy_adj - 1.0

        # Early close triggers on k >= buy_ti + 1
        if k == T - 1:
            ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, ac_k, "END_EOD"
            break

        if stop_close_pct is not None and cur_ret <= float(stop_close_pct) and (not bool(ctx["is_zt"][k, j])):
            if can_sell_close:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, ac_k, "STOP_CLOSE"
                break
            else:
                ex_rsn = "DEFER_DT"
                continue

        if tp_close_pct is not None and cur_ret >= float(tp_close_pct) and (not bool(ctx["is_zt"][k, j])):
            if can_sell_close:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, ac_k, "TP_CLOSE"
                break
            else:
                ex_rsn = "DEFER_DT"
                continue

        if k >= tgt_ti:
            if mode == "ZT_EXTEND":
                if bool(ctx["is_zt"][k, j]) and k < max_ti:
                    continue
            elif mode == "MA_TREND":
                if k < max_ti:
                    if bool(ctx["is_zt"][k, j]):
                        continue
                    # Compute strictly causal trailing ma_len close average up to k
                    win_c = ctx["ac_ff"][max(0, k - ma_len + 1) : k + 1, j]
                    ma_v = float(np.nanmean(win_c))
                    if np.isfinite(ma_v) and ac_k >= ma_v:
                        if trail_dd is None or (peak_c / buy_adj - 1.0 < trail_arm) or ((peak_c - ac_k) / peak_c < float(trail_dd)):
                            continue
            elif mode == "TRAIL_CLOSE":
                if k < max_ti:
                    if bool(ctx["is_zt"][k, j]):
                        continue
                    pk_ret = peak_c / buy_adj - 1.0
                    if pk_ret >= trail_arm and (peak_c - ac_k) / peak_c >= float(trail_dd or 0.05):
                        pass  # exit
                    elif cur_ret > -0.04:
                        continue

            if can_sell_close:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, ac_k, ("MAX_HOLD" if k == max_ti else "TARGET_CLOSE")
                break
            else:
                ex_rsn = "DEFER_DT"
                continue

    if ex_ti is None or ex_adj is None or not np.isfinite(ex_adj):
        return None

    # Build exact close-to-close MTM multiplier pairs (100% consistent with intraday_sell_engine)
    segs: list[tuple[int, float]] = []
    prev_adj = buy_adj
    for tk in range(buy_ti, ex_ti + 1):
        if tk < ex_ti:
            cur = float(ctx["ac_ff"][tk, j]) if np.isfinite(ctx["ac_ff"][tk, j]) and ctx["ac_ff"][tk, j] > 0 else prev_adj
            m = cur / prev_adj
            prev_adj = cur
        else:
            m = (ex_adj * (1.0 - fee_rt)) / prev_adj
        segs.append((tk, float(m)))
    net_ret = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    cal = ctx["cal"]
    return {
        "buy_ti": buy_ti,
        "exit_ti": ex_ti,
        "buy_date": cal[buy_ti],
        "buy_hhmm": buy_hhmm,
        "exit_date": cal[ex_ti],
        "exit_hhmm": ex_hhmm,
        "code6": ctx["codes"][j],
        "buy_adj": float(buy_adj),
        "exit_adj": float(ex_adj),
        "op_ret": float(op_ret),
        "net_ret": float(net_ret),
        "hold_days": int(ex_ti - buy_ti),
        "exit_rsn": ex_rsn,
        "segs": segs,
    }


def eval_window_metrics_fast(
    dr: np.ndarray,
    cal_arr: np.ndarray,
    c300: np.ndarray,
    trades_df: pd.DataFrame,
    segs_list: list[list[tuple[int, float]]],
    lo: str,
    hi: str,
    ex924: bool = False,
) -> dict[str, Any]:
    m = (cal_arr >= lo) & (cal_arr <= hi)
    if ex924:
        m &= ~((cal_arr >= "2024-09-24") & (cal_arr <= "2024-10-10"))
    tw = int(m.sum())
    if tw == 0:
        return {"n_days": 0, "n": 0, "nav": 1.0}
    ds = dr[m]
    c3 = c300[m]
    nav = float(np.prod(1.0 + ds))
    c3_mult = float(np.prod(1.0 + c3))
    cv = np.cumprod(1.0 + ds)
    pk = np.maximum.accumulate(np.r_[1.0, cv])[1:]
    mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0)
    cagr = (nav ** (242.0 / tw) - 1.0) * 100.0 if nav > 0 else -100.0
    sd = float(np.std(ds, ddof=1)) if tw > 1 else 0.0
    sharpe = float(np.mean(ds) / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0
    calmar = float(cagr / mdd) if mdd > 1e-6 else (99.0 if cagr > 0 else 0.0)

    if trades_df is not None and not trades_df.empty:
        mtr = (trades_df["buy_date"] >= lo) & (trades_df["buy_date"] <= hi)
        if ex924:
            mtr &= ~((trades_df["buy_date"] >= "2024-09-24") & (trades_df["buy_date"] <= "2024-10-10"))
        sub = trades_df[mtr]
        win_idx = np.flatnonzero(mtr.to_numpy())
    else:
        sub = pd.DataFrame()
        win_idx = np.array([], dtype=int)

    n = int(len(sub))
    if n > 0:
        r = sub["net_ret"].to_numpy(float)
        wr = float((r > 0).mean() * 100.0)
        mean_r = float(r.mean() * 100.0)
        w, l = r[r > 0], r[r <= 0]
        plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
        avg_h = float(sub["hold_days"].mean())
        # Ex-top3 and Ex-top5 removing top-K trade MTM segments cleanly
        imps = sorted(
            [(sum(math.log(max(1e-12, mult)) for ti, mult in segs_list[i] if m[ti]), i) for i in win_idx],
            reverse=True,
        )
        def _ex_k(k: int) -> float:
            if n <= k:
                return 1.0
            m_ex = 1.0 + dr.copy()
            for _, i in imps[:k]:
                for ti, mult in segs_list[i]:
                    if m[ti] and mult > 1e-12:
                        m_ex[ti] /= mult
            return float(np.prod(np.clip(m_ex[m], 1e-6, 20.0)))
        ex3, ex5 = _ex_k(3), _ex_k(5)
    else:
        wr = mean_r = plr = avg_h = 0.0
        ex3 = ex5 = 1.0

    return {
        "n_days": tw, "n": n, "wr_pct": round(wr, 2), "mean_pct": round(mean_r, 3),
        "plr": round(plr, 2), "avg_hold": round(avg_h, 2),
        "nav": round(nav, 4), "ex3_mult": round(ex3, 4), "ex5_mult": round(ex5, 4),
        "mdd_pct": round(mdd, 2), "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
        "csi300_mult": round(c3_mult, 4), "excess_csi300_pp": round((nav - c3_mult) * 100.0, 2),
    }


def run_standalone_sim(
    ctx: dict[str, Any],
    cand_df: pd.DataFrame,
    rank_col: str,
    buy_mode: str = "OPEN",
    exit_cfg: dict[str, Any] | None = None,
    fee_rt: float = 0.0030,
    lo_cal: str = "2021-03-01",
    hi_cal: str = "2026-12-02",
) -> dict[str, Any]:
    """Run BOTH single-slot 100% compounding AND daily EW cohort evaluation."""
    if cand_df.empty:
        return {"n_cand": 0, "trades_df": pd.DataFrame(), "windows": {}, "ew": {}}
    T = ctx["T"]
    cal = ctx["cal"]
    cal_arr = np.array(cal, dtype="<U10")
    sub = cand_df[(cand_df["buy_date"] >= lo_cal) & (cand_df["buy_date"] <= hi_cal)].copy()
    sub["buy_ti"] = sub["buy_date"].map(ctx["d2i"])
    sub["j"] = sub["code6"].map(ctx["c2j"])
    sub = sub[sub["buy_ti"].notna() & sub["j"].notna()].copy()
    sub["buy_ti"] = sub["buy_ti"].astype(np.int32)
    sub["j"] = sub["j"].astype(np.int32)
    srt = sub.sort_values(["buy_ti", rank_col, "code6"], ascending=[True, False, True], kind="mergesort")

    # 1. Single-slot selection
    taken = []
    free_ex_ti = -1
    free_ex_hh = 0
    in_hh = 1455 if buy_mode == "EOD_1455" else (1000 if buy_mode == "TOUCH_ZT" else 925)
    for bti, grp in srt.groupby("buy_ti", sort=True):
        if free_ex_ti >= 0 and (bti < free_ex_ti or (bti == free_ex_ti and in_hh <= free_ex_hh)):
            continue
        row = grp.iloc[0]
        sim_r = simulate_trade_causal(ctx, int(bti), int(row["j"]), buy_mode=buy_mode, exit_cfg=exit_cfg, fee_rt=fee_rt)
        if sim_r is None:
            continue
        sim_r["sig_date"] = row["sig_date"]
        sim_r["score"] = float(row[rank_col])
        taken.append(sim_r)
        free_ex_ti = sim_r["exit_ti"]
        free_ex_hh = int(sim_r["exit_hhmm"])

    dr = np.zeros(T, dtype=np.float64)
    day_mult = np.ones(T, dtype=np.float64)
    for rec in taken:
        for tk, m in rec["segs"]:
            day_mult[tk] *= m
    dr = day_mult - 1.0
    tdf = pd.DataFrame([{k: v for k, v in r.items() if k != "segs"} for r in taken])
    segs_list = [r["segs"] for r in taken]

    wins = {}
    win_defs = [
        ("FULL", lo_cal, hi_cal, False),
        ("V23_WIN", "2021-11-16", "2026-11-16", False),
        ("IS_21_23", lo_cal, "2023-12-31", False),
        ("IS_21_24", lo_cal, "2024-12-31", False),
        ("VAL_EX924", "2024-01-01", "2025-06-30", True),
        ("VAULT_25H2_26", "2025-07-01", hi_cal, False),
        ("OOS_25_26", "2025-01-01", hi_cal, False),
        ("Y2025", "2025-01-01", "2025-12-31", False),
        ("Y2026", "2026-01-01", hi_cal, False),
        ("Y2022", "2022-01-01", "2022-12-31", False),
        ("Y2023", "2023-01-01", "2023-12-31", False),
        ("Y2024_EX924", "2024-01-01", "2024-12-31", True),
    ]
    for wn, lo, hi, ex9 in win_defs:
        if lo <= hi_cal and hi >= lo_cal:
            wins[wn] = eval_window_metrics_fast(dr, cal_arr, ctx["c300_ret"], tdf, segs_list, lo, hi, ex924=ex9)

    # 2. All-candidate Daily EW Cohort check
    ew_recs = []
    for row in srt.itertuples(index=False):
        sr = simulate_trade_causal(ctx, int(row.buy_ti), int(row.j), buy_mode=buy_mode, exit_cfg=exit_cfg, fee_rt=fee_rt)
        if sr is not None:
            ew_recs.append({"buy_date": sr["buy_date"], "net_ret": sr["net_ret"], "hold_days": sr["hold_days"]})
    ew_df = pd.DataFrame(ew_recs)
    ew_summary: dict[str, Any] = {}
    if not ew_df.empty:
        d_ew = ew_df.groupby("buy_date")["net_ret"].mean()
        for wn, lo, hi, ex9 in [
            ("FULL", lo_cal, hi_cal, False),
            ("IS_21_23", lo_cal, "2023-12-31", False),
            ("IS_21_24", lo_cal, "2024-12-31", False),
            ("VAL_EX924", "2024-01-01", "2025-06-30", True),
            ("VAULT_25H2_26", "2025-07-01", hi_cal, False),
            ("OOS_25_26", "2025-01-01", hi_cal, False),
            ("Y2025", "2025-01-01", "2025-12-31", False),
            ("Y2026", "2026-01-01", hi_cal, False),
        ]:
            if lo > hi_cal or hi < lo_cal:
                continue
            me = (ew_df["buy_date"] >= lo) & (ew_df["buy_date"] <= hi)
            md = (d_ew.index >= lo) & (d_ew.index <= hi)
            mc = (cal_arr >= lo) & (cal_arr <= hi)
            if ex9:
                me &= ~((ew_df["buy_date"] >= "2024-09-24") & (ew_df["buy_date"] <= "2024-10-10"))
                md &= ~((d_ew.index >= "2024-09-24") & (d_ew.index <= "2024-10-10"))
                mc &= ~((cal_arr >= "2024-09-24") & (cal_arr <= "2024-10-10"))
            sub_e = ew_df[me]
            sub_d = d_ew[md]
            m_c3 = float(np.prod(1.0 + ctx["c300_ret"][mc]))
            ew_mult = float(np.prod(1.0 + sub_d.to_numpy(float))) if len(sub_d) else 1.0
            r_e = sub_e["net_ret"].to_numpy(float)
            ew_summary[wn] = {
                "n_trades": int(len(r_e)), "n_days": int(len(sub_d)),
                "wr_pct": round(float((r_e > 0).mean() * 100.0), 2) if len(r_e) else 0.0,
                "mean_pct": round(float(r_e.mean() * 100.0), 3) if len(r_e) else 0.0,
                "ew_cohort_mult": round(ew_mult, 4),
                "excess_csi300_pp": round((ew_mult - m_c3) * 100.0, 2),
            }

    return {"n_cand": len(sub), "trades_df": tdf, "segs_list": segs_list, "dr": dr, "windows": wins, "ew": ew_summary}

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_engine.py
==========
Strictly PIT, zero-lookahead, zero-yfinance (D12) research & simulation engine
for Multi-Wave Mainline Resonance Day-2 First-Board (10cm & 20cm Dual-Track).
"""
from __future__ import annotations

import json
import math
import sqlite3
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
DATA_DIR = SIM / "data"
FEATURE_DIR = DATA_DIR / "feature_store"
STOCK_PQ = FEATURE_DIR / "stock_flow_chip_pit.parquet"
MAINLINE_PQ = FEATURE_DIR / "mainline_reflexivity_pit.parquet"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
RES_DIR = SIM / "backtests_astock/rd_money_info_mainline_resonance_20261203"
RES_CACHE = RES_DIR / "_cache"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

SUB_FEATS = [
    "score_track4_reflex", "score_t4_no_brk_pen", "score_track2_money", "score_track1_info", "score_track3_static",
    "amt_yi", "amt_share", "amt_surge_20d",
    "F_news_to_flow_spiral", "F_catalyst_waves_10d", "F_diffusion_relay_5d", "F_diffusion_new_5d",
    "F_rotation_velocity", "rk_rot_vel", "F_amt_share_2d_chg", "F_amt_share_1d_chg",
    "F_rel_spread_ratio", "F_rel_spread_ratio_2d", "F_up_dn_spread_ratio", "F_up_dn_spread_2d_bps",
    "F_spiral_break_alert", "F_beacon_20cm_08_cnt_2d", "F_beacon_20cm_05_cnt_2d", "F_beacon_20cm_08_net_2d_yi",
    "F_zt_breadth_2d", "F_zt_1d", "F_20cm_elastic_cnt_2d",
    "F_big_core_up", "F_big_core_up5", "F_big_core_dn", "F_big_core_net",
    "F_lhb_inst_cnt_2d", "F_lhb_inst_net_2d_yi", "F_margin_net_2d_chg",
    "F_early_seal_ratio_2d", "F_consec_zt_2d", "F_reg_suppression_5d",
    "F_flash_1d_z60", "F_news_delta_5d", "F_news_delta_7d", "F_ir_cnt_5d", "F_ir_z60", "F_broker_z60",
    "F_us_decouple_signal", "F_rel_strength_1d", "F_rel_strength_2d",
    "theme_r1", "theme_rel_5d", "theme_rel_10d", "ex_5d_prior", "ex_10d_prior",
    "ext_yizi_amt_share", "ext_zt_amt_share", "other_top1_r1", "other_top1_yizi_amt_share",
    "rank_t4", "rank_t4_nb", "rank_rot", "is_q1", "is_q2", "is_q3", "is_q4",
]


def load_index_returns(cal: list[str], key: str = "sh000300") -> np.ndarray:
    idx_j = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8"))
    ser = idx_j[key]
    all_dts = sorted(ser.keys())
    ret_map = {all_dts[i]: ser[all_dts[i]] / ser[all_dts[i - 1]] - 1.0 for i in range(1, len(all_dts))}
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

    cols = [
        "date", "code6", "mkt", "is_st", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "is_zt", "is_yizi", "is_dt", "amt_yi", "ret", "streak",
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
    amt_arr = np.zeros((T, N), dtype=np.float32)
    ret_arr = np.zeros((T, N), dtype=np.float32)
    streak_arr = np.zeros((T, N), dtype=np.int16)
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
    amt_arr[ti_arr, jj_arr] = np.nan_to_num(df["amt_yi"].to_numpy(np.float32), nan=0.0)
    ret_arr[ti_arr, jj_arr] = np.nan_to_num(df["ret"].to_numpy(np.float32), nan=0.0)
    streak_arr[ti_arr, jj_arr] = np.nan_to_num(df["streak"].to_numpy(np.float32), nan=0).astype(np.int16)
    has_trade[ti_arr, jj_arr] = True
    st_v = df["is_st"].to_numpy(bool)
    is_st[ti_arr, jj_arr] = st_v
    is_zt[ti_arr, jj_arr] = df["is_zt"].to_numpy(bool)
    is_yizi[ti_arr, jj_arr] = df["is_yizi"].to_numpy(bool)
    is_dt[ti_arr, jj_arr] = df["is_dt"].to_numpy(bool)

    mkt_v = df["mkt"].to_numpy()
    lim_v = np.where(mkt_v == "30cm", 0.30, np.where(mkt_v == "20cm", 0.20, np.where(st_v, 0.05, 0.10))).astype(np.float32)
    lim[ti_arr, jj_arr] = lim_v

    ac_ff = ac.copy()
    for t in range(1, T):
        miss = ~np.isfinite(ac_ff[t])
        ac_ff[t, miss] = ac_ff[t - 1, miss]

    # Exact instant-seal set (<=09:31:00 and open_board_count==0) from zt_micro_tape strictly <= cutoff
    con_z = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    zt_db = pd.read_sql_query(
        "SELECT trade_date, sec_code, first_seal_time, open_board_count FROM zt_micro_tape WHERE trade_date <= ?",
        con_z, params=(cutoff,),
    )
    con_z.close()
    fs_str = zt_db["first_seal_time"].fillna("").astype(str)
    ob_cnt = zt_db["open_board_count"].fillna(0).to_numpy()
    m_inst = (fs_str != "") & (fs_str <= "09:31:00") & (ob_cnt == 0)
    instant_seal_set = set(zip(zt_db.loc[m_inst, "trade_date"], zt_db.loc[m_inst, "sec_code"].astype(str).str[:6].str.zfill(6)))

    # Market daily context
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
    )
    z20 = non_st[non_st["mkt"] == "20cm"].groupby("date")["is_zt"].sum()
    z10 = non_st[non_st["mkt"].isin(["SH10", "SZ10"])].groupby("date")["is_zt"].sum()
    mkt_ctx["mkt_up_ratio"] = mkt_ctx["date"].map(agg["mkt_up_ratio"]).fillna(0.5)
    mkt_ctx["mkt_amt_yi"] = mkt_ctx["date"].map(agg["mkt_amt_yi"]).fillna(0.0)
    mkt_ctx["mkt_20cm_zt"] = mkt_ctx["date"].map(z20).fillna(0).astype(int)
    mkt_ctx["mkt_10cm_zt"] = mkt_ctx["date"].map(z10).fillna(0).astype(int)
    c300_ret = load_index_returns(cal, "sh000300")
    c1000_ret = load_index_returns(cal, "sz399107")
    mkt_ctx["c300_ret_1d"] = c300_ret
    c3_nav = np.cumprod(1.0 + c300_ret)
    c3_5d = np.zeros(T, dtype=np.float64)
    c3_20d = np.zeros(T, dtype=np.float64)
    for t in range(5, T):
        c3_5d[t] = c3_nav[t] / c3_nav[t - 5] - 1.0
    for t in range(20, T):
        c3_20d[t] = c3_nav[t] / c3_nav[t - 20] - 1.0
    mkt_ctx["c300_ret_5d"] = c3_5d
    mkt_ctx["c300_ret_20d"] = c3_20d

    # Load Table 2 Mainline Reflexivity strictly <= cutoff
    if cutoff <= "2024-12-31" and (RES_CACHE / "panel_pit_trunc2024.parquet").exists():
        sys.path.insert(0, str(RES_DIR))
        import step2_scorecard_and_ablation as s2  # noqa: E402
        ml_raw = pd.read_parquet(RES_CACHE / "panel_pit_trunc2024.parquet")
        ml_df = s2.score_panel_all_tracks(ml_raw)
    else:
        ml_df = pd.read_parquet(MAINLINE_PQ, filters=[("trade_date", "<=", cutoff)])

    sub_df = ml_df[ml_df["theme_layer"] == "SUB_THEME"].copy()
    sw2_df = ml_df[ml_df["theme_layer"] == "SW2"].copy()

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
        "sw2_list": sw2_list, "sub_ids": sub_ids, "sub_id2k": sub_id2k, "sw2_id2k": sw2_id2k,
        "stock_sw2": stock_sw2, "sub_mask": sub_mask,
        "sub_tensor": sub_tensor, "sw2_tensor": sw2_tensor,
        "ao": ao, "ah": ah, "al": al, "ac": ac, "ac_ff": ac_ff, "pac": pac,
        "qfq": qfq_arr, "open_raw": open_raw, "close_raw": close_raw, "pre_raw": pre_raw,
        "amt_arr": amt_arr, "ret_arr": ret_arr, "streak_arr": streak_arr,
        "has_trade": has_trade, "is_st": is_st, "is_zt": is_zt, "is_yizi": is_yizi, "is_dt": is_dt, "lim": lim,
        "instant_seal_set": instant_seal_set,
        "c300_ret": c300_ret, "c1000_ret": c1000_ret, "mkt_ctx": mkt_ctx,
    }


def attach_mainline_vec(ctx: dict[str, Any], ti_arr: np.ndarray, j_arr: np.ndarray) -> pd.DataFrame:
    """Vectorized strictly PIT attachment of Table 2 mainline + SW2 features at (sig_ti, j)."""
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

    t4_mat = st["score_track4_reflex"][ti_arr, :]
    t4_masked = np.where(bit_mat & np.isfinite(t4_mat), t4_mat, -1e9)
    best_k = np.argmax(t4_masked, axis=1)
    best_valid = has_sub & (t4_masked[np.arange(M), best_k] > -1e8)

    t4nb_mat = st["score_t4_no_brk_pen"][ti_arr, :]
    t4nb_masked = np.where(bit_mat & np.isfinite(t4nb_mat), t4nb_mat, -1e9)
    best_k_nb = np.argmax(t4nb_masked, axis=1)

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

    sub_names = np.array(ctx["sub_ids"], dtype=object)
    sw2_names = np.array(ctx["sw2_list"], dtype=object)
    best_sub_id = np.where(best_valid, sub_names[best_k], np.where(has_sw2, sw2_names[sw2_safe], ""))
    best_sub_id_nb = np.where(best_valid, sub_names[best_k_nb], np.where(has_sw2, sw2_names[sw2_safe], ""))

    out = {
        "ml_has_sub": best_valid.astype(np.int8),
        "best_sub_id": best_sub_id,
        "best_sub_id_nb": best_sub_id_nb,
        "sw2_t4": np.round(sw_t4, 2),
        "sw2_t4_nb": np.round(sw_t4_nb, 2),
        "sw2_t2": np.round(sw_t2, 2),
        "sw2_brk": sw_brk.astype(np.int8),
        "best_sub_t4": np.round(bs_t4, 2),
        "best_sub_t4_nb": np.round(bs_t4_nb, 2),
        "best_sub_t1": np.round(bs_t1, 2),
        "best_sub_t2": np.round(bs_t2, 2),
        "best_sub_t3": np.round(bs_t3, 2),
        "best_sub_amt_yi": np.round(_sub_best("amt_yi", best_k_nb, np.zeros(M, np.float32)), 2),
        "best_sub_amt_sh": np.round(_sub_best("amt_share", best_k_nb, np.zeros(M, np.float32)), 5),
        "best_sub_amt_surge20": np.round(_sub_best("amt_surge_20d", best_k_nb, np.ones(M, np.float32)), 3),
        "best_sub_sp": np.round(_sub_max("F_news_to_flow_spiral", np.zeros(M, np.float32)), 3),
        "best_sub_cw": np.round(_sub_max("F_catalyst_waves_10d", np.zeros(M, np.float32)), 2),
        "best_sub_diff": np.round(_sub_max("F_diffusion_relay_5d", np.zeros(M, np.float32)), 3),
        "best_sub_diff_new": np.round(_sub_max("F_diffusion_new_5d", np.zeros(M, np.float32)), 1),
        "best_sub_rot": np.round(_sub_max("F_rotation_velocity", np.zeros(M, np.float32)), 3),
        "best_sub_rk_rot": _sub_min("rank_rot", np.full(M, 60.0, np.float32)).astype(np.int16),
        "best_sub_amt1": np.round(_sub_best("F_amt_share_1d_chg", best_k_nb, np.zeros(M, np.float32)), 5),
        "best_sub_amt2": np.round(_sub_best("F_amt_share_2d_chg", best_k_nb, np.zeros(M, np.float32)), 5),
        "best_sub_rsp1": np.round(_sub_best("F_rel_spread_ratio", best_k_nb, np.zeros(M, np.float32)), 3),
        "best_sub_rsp2": np.round(_sub_best("F_rel_spread_ratio_2d", best_k_nb, np.zeros(M, np.float32)), 3),
        "best_sub_sbps": np.round(_sub_best("F_up_dn_spread_2d_bps", best_k_nb, np.zeros(M, np.float32)), 2),
        "best_sub_zt2": np.round(_sub_max("F_zt_breadth_2d", np.zeros(M, np.float32)), 1),
        "best_sub_zt1": np.round(_sub_max("F_zt_1d", np.zeros(M, np.float32)), 1),
        "best_sub_el20": np.round(_sub_max("F_20cm_elastic_cnt_2d", np.zeros(M, np.float32)), 1),
        "best_sub_bc_up": np.round(_sub_max("F_big_core_up", np.zeros(M, np.float32)), 1),
        "best_sub_bc_dn": np.round(_sub_best("F_big_core_dn", best_k_nb, np.zeros(M, np.float32)), 1),
        "best_sub_bc_net": np.round(_sub_max("F_big_core_net", np.zeros(M, np.float32)), 1),
        "best_sub_inst_c2": np.round(_sub_max("F_lhb_inst_cnt_2d", np.zeros(M, np.float32)), 1),
        "best_sub_inst2": np.round(_sub_max("F_lhb_inst_net_2d_yi", np.zeros(M, np.float32)), 3),
        "best_sub_mg2": np.round(_sub_max("F_margin_net_2d_chg", np.zeros(M, np.float32)), 5),
        "best_sub_esr": np.round(_sub_max("F_early_seal_ratio_2d", np.zeros(M, np.float32)), 3),
        "best_sub_czt": np.round(_sub_max("F_consec_zt_2d", np.zeros(M, np.float32)), 1),
        "best_sub_reg5": np.round(_sub_max("F_reg_suppression_5d", np.zeros(M, np.float32)), 1),
        "best_sub_f1z": np.round(_sub_best("F_flash_1d_z60", best_k_nb, np.zeros(M, np.float32)), 3),
        "best_sub_nd7": np.round(_sub_best("F_news_delta_7d", best_k_nb, np.zeros(M, np.float32)), 3),
        "best_sub_irz": np.round(_sub_best("F_ir_z60", best_k_nb, np.zeros(M, np.float32)), 3),
        "best_sub_brz": np.round(_sub_best("F_broker_z60", best_k_nb, np.zeros(M, np.float32)), 3),
        "best_sub_usdec": _sub_any("F_us_decouple_signal"),
        "best_sub_r1": np.round(_sub_best("theme_r1", best_k_nb, np.zeros(M, np.float32)), 4),
        "best_sub_rel1": np.round(_sub_best("F_rel_strength_1d", best_k_nb, np.zeros(M, np.float32)), 4),
        "best_sub_rel2": np.round(_sub_best("F_rel_strength_2d", best_k_nb, np.zeros(M, np.float32)), 4),
        "best_sub_rel5": np.round(_sub_best("theme_rel_5d", best_k_nb, np.zeros(M, np.float32)), 4),
        "best_sub_rel10": np.round(_sub_best("theme_rel_10d", best_k_nb, np.zeros(M, np.float32)), 4),
        "best_sub_ex5p": np.round(_sub_best("ex_5d_prior", best_k_nb, np.zeros(M, np.float32)), 4),
        "best_sub_ex10p": np.round(_sub_best("ex_10d_prior", best_k_nb, np.zeros(M, np.float32)), 4),
        "best_sub_ext_yz": np.round(_sub_best("ext_yizi_amt_share", best_k_nb, np.zeros(M, np.float32)), 4),
        "best_sub_ext_zt": np.round(_sub_best("ext_zt_amt_share", best_k_nb, np.zeros(M, np.float32)), 4),
        "best_sub_oth1": np.round(_sub_best("other_top1_r1", best_k_nb, np.zeros(M, np.float32)), 4),
        "n_sub_match": bit_mat.sum(axis=1).astype(np.int16),
        "n_sub_q1": (bit_mat & (np.nan_to_num(st["is_q1"][ti_arr, :], nan=0.0) >= 0.5)).sum(axis=1).astype(np.int16),
        "best_sub_rk_t4": _sub_min("rank_t4", np.full(M, 60.0, np.float32)).astype(np.int16),
        "best_sub_rk_t4_nb": _sub_min("rank_t4_nb", np.full(M, 60.0, np.float32)).astype(np.int16),
        "best_sub_brk": _sub_best("F_spiral_break_alert", best_k, sw_brk).astype(np.int8),
        "best_sub_nb_brk": _sub_best("F_spiral_break_alert", best_k_nb, sw_brk).astype(np.int8),
        "any_brk": (_sub_any("F_spiral_break_alert") | (sw_brk >= 0.5)).astype(np.int8),
        "any_q1": np.where(best_valid, _sub_any("is_q1"), (sw_q1 >= 0.5).astype(np.int8)),
        "any_q2": np.where(best_valid, _sub_any("is_q2"), (sw_q2 >= 0.5).astype(np.int8)),
        "any_q4": np.where(best_valid, _sub_any("is_q4"), (sw_q4 >= 0.5).astype(np.int8)),
        "all_q3": np.where(best_valid, ((~bit_mat) | (np.nan_to_num(st["is_q3"][ti_arr, :], nan=0.0) >= 0.5)).all(axis=1).astype(np.int8), (sw_q3 >= 0.5).astype(np.int8)),
        "any_bcn08": (_sub_any("F_beacon_20cm_08_cnt_2d", 1.0) | (sw_b08 >= 1.0)).astype(np.int8),
        "any_bcn05": (_sub_any("F_beacon_20cm_05_cnt_2d", 1.0) | (sw_b05 >= 1.0)).astype(np.int8),
        "best_sub_bcn08_net": np.round(_sub_max("F_beacon_20cm_08_net_2d_yi", np.zeros(M, np.float32)), 3),
        "dual_t4": np.round(np.where(best_valid, 0.65 * bs_t4 + 0.35 * sw_t4, sw_t4), 2),
        "dual_t4_nb": np.round(np.where(best_valid, 0.65 * bs_t4_nb + 0.35 * sw_t4_nb, sw_t4_nb), 2),
        "dual_t2": np.round(np.where(best_valid, 0.65 * bs_t2 + 0.35 * sw_t2, sw_t2), 2),
    }
    return pd.DataFrame(out)


def simulate_trade_causal(
    ctx: dict[str, Any],
    buy_ti: int,
    j: int,
    buy_mode: str = "OPEN",
    exit_cfg: dict[str, Any] | None = None,
    fee_rt: float = 0.0030,
) -> dict[str, Any] | None:
    """Strictly causal simulator with DtDefer, ZT extension, weak-open cut, MA5/MA10 trend & trail."""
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
            if (ctx["cal"][buy_ti], ctx["codes"][j]) in ctx["instant_seal_set"]:
                return None
            buy_adj = zt_adj
            buy_hhmm = 1000
        else:
            if op_ret <= -lim_b + 0.004:
                return None
            buy_adj = ao_b
            buy_hhmm = 925

    cfg = exit_cfg or {}
    mode = cfg.get("mode", "ZT_EXTEND")
    hold_days = int(cfg.get("hold_days", 1))
    max_hold = int(cfg.get("max_hold", hold_days + 3))
    weak_open_cut = cfg.get("weak_open_cut", None)
    broken_open_cut = cfg.get("broken_open_cut", None)
    take_open_pct = cfg.get("take_open_pct", None)
    stop_close_pct = cfg.get("stop_close_pct", None)
    tp_close_pct = cfg.get("tp_close_pct", None)
    trail_dd = cfg.get("trail_dd", None)
    trail_arm = float(cfg.get("trail_arm", 0.12))
    ma_len = int(cfg.get("ma_len", 5))

    ex_ti = None
    ex_hhmm = 1500
    ex_adj = None
    ex_rsn = ""
    peak_c = buy_adj

    tgt_ti = min(buy_ti + hold_days, T - 1)
    max_ti = min(buy_ti + max_hold, T - 1)

    for k in range(buy_ti + 1, T):
        if not ctx["has_trade"][k, j]:
            if k == T - 1:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, float(ctx["ac_ff"][k, j]), "END_HOLD"
                break
            continue

        ao_k = float(ctx["ao"][k, j])
        ac_k = float(ctx["ac"][k, j])
        pac_k = float(ctx["pac"][k, j])
        lim_k = float(ctx["lim"][k, j])
        op_k = ao_k / pac_k - 1.0 if (np.isfinite(pac_k) and pac_k > 0) else 0.0
        can_sell_open = op_k > -lim_k + 0.004
        can_sell_close = not bool(ctx["is_dt"][k, j])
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

        if broken_open_cut is not None and k == buy_ti + 1 and (not prev_zt) and op_k <= float(broken_open_cut) and can_sell_open:
            ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 925, ao_k, "BROKEN_OPEN_CUT"
            break
        if weak_open_cut is not None and (not prev_zt) and op_k <= float(weak_open_cut) and can_sell_open:
            ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 925, ao_k, "WEAK_OPEN_CUT"
            break
        if take_open_pct is not None and op_k >= float(take_open_pct) and (op_k < lim_k - 0.004) and can_sell_open:
            ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 925, ao_k, "OPEN_TP"
            break

        if ac_k > peak_c:
            peak_c = ac_k
        cur_ret = ac_k / buy_adj - 1.0

        if k == T - 1:
            ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, ac_k, "END_EOD"
            break

        if stop_close_pct is not None and cur_ret <= float(stop_close_pct) and (not bool(ctx["is_zt"][k, j])):
            if can_sell_close:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, ac_k, "STOP_CLOSE"
                break
            ex_rsn = "DEFER_DT"
            continue

        if tp_close_pct is not None and cur_ret >= float(tp_close_pct) and (not bool(ctx["is_zt"][k, j])):
            if can_sell_close:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, ac_k, "TP_CLOSE"
                break
            ex_rsn = "DEFER_DT"
            continue

        if k >= tgt_ti:
            if mode == "FIXED_HOLD":
                pass
            elif mode == "ZT_EXTEND":
                if bool(ctx["is_zt"][k, j]) and k < max_ti:
                    continue
            elif mode == "MA_TREND":
                if k < max_ti:
                    if bool(ctx["is_zt"][k, j]):
                        continue
                    win_c = ctx["ac_ff"][max(0, k - ma_len + 1) : k + 1, j]
                    ma_v = float(np.nanmean(win_c))
                    if np.isfinite(ma_v) and ac_k >= ma_v:
                        if trail_dd is None or (peak_c / buy_adj - 1.0 < trail_arm) or ((peak_c - ac_k) / peak_c < float(trail_dd)):
                            continue
            elif mode == "SMART_ZT_TRAIL":
                if k < max_ti:
                    if bool(ctx["is_zt"][k, j]):
                        continue
                    pk_ret = peak_c / buy_adj - 1.0
                    dd_pk = (peak_c - ac_k) / peak_c
                    if pk_ret >= trail_arm and dd_pk < float(trail_dd or 0.05):
                        win_c = ctx["ac_ff"][max(0, k - ma_len + 1) : k + 1, j]
                        ma_v = float(np.nanmean(win_c))
                        if np.isfinite(ma_v) and ac_k >= ma_v:
                            continue

            if can_sell_close:
                ex_ti, ex_hhmm, ex_adj, ex_rsn = k, 1500, ac_k, ("MAX_HOLD" if k == max_ti else "TARGET_CLOSE")
                break
            ex_rsn = "DEFER_DT"
            continue

    if ex_ti is None or ex_adj is None or not np.isfinite(ex_adj):
        return None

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
        "buy_ti": buy_ti, "exit_ti": ex_ti,
        "buy_date": cal[buy_ti], "buy_hhmm": buy_hhmm,
        "exit_date": cal[ex_ti], "exit_hhmm": ex_hhmm,
        "code6": ctx["codes"][j],
        "buy_adj": float(buy_adj), "exit_adj": float(ex_adj),
        "op_ret": float(op_ret), "net_ret": float(net_ret),
        "hold_days": int(ex_ti - buy_ti), "exit_rsn": ex_rsn, "segs": segs,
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
    slot_mult: np.ndarray | None = None,
    trade_slots: list[int] | None = None,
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
        imps = sorted(
            [(sum(math.log(max(1e-12, mult)) for ti, mult in segs_list[i] if m[ti]), i) for i in win_idx],
            reverse=True,
        )
        def _ex_k(k: int) -> float:
            if n <= k:
                return 1.0
            if slot_mult is not None and trade_slots is not None and slot_mult.shape[0] > 1:
                sm = slot_mult.copy()
                for _, i in imps[:k]:
                    s_i = trade_slots[i]
                    for ti, mult in segs_list[i]:
                        if m[ti] and mult > 1e-12:
                            sm[s_i, ti] /= mult
                return float(np.mean(np.prod(np.clip(sm[:, m], 1e-6, 20.0), axis=1)))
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
    watch_k: int = 1,
    dual_slot: bool = False,
) -> dict[str, Any]:
    """
    Causal simulator supporting:
      - OPEN / EOD_1455 single-slot (Top 1) or dual-slot (2x 50% slots)
      - TOUCH_ZT strictly causal Pre-Commit Watchlist (watch_k=1 commits only to Top-1 pre-open candidate;
        watch_k=2 commits to Top-2 pre-open, worst-first if both touch ZT on same day!)
      - Full All-Candidate Daily EW Cohort (100% including broken boards in denominator!)
    """
    if cand_df.empty:
        return {"n_cand": 0, "trades_df": pd.DataFrame(), "dr": np.zeros(ctx["T"]), "windows": {}, "ew": {}}
    T = ctx["T"]
    cal = ctx["cal"]
    cal_arr = np.array(cal, dtype="<U10")
    sub = cand_df[(cand_df["buy_date"] >= lo_cal) & (cand_df["buy_date"] <= hi_cal)].copy()
    sub["buy_ti"] = sub["buy_date"].map(ctx["d2i"])
    sub["j"] = sub["code6"].map(ctx["c2j"])
    sub = sub[sub["buy_ti"].notna() & sub["j"].notna()].copy()
    sub["buy_ti"] = sub["buy_ti"].astype(np.int32)
    sub["j"] = sub["j"].astype(np.int32)
    srt = sub.sort_values(["buy_ti", rank_col, "code6"], ascending=[True, False, True], kind="mergesort").copy()
    srt["rank_score_val"] = srt[rank_col].astype(float)

    # 1. Single-slot OR Dual-slot simulation
    n_slots = 2 if dual_slot else 1
    slot_free = [(-1, 0) for _ in range(n_slots)]
    taken: list[dict[str, Any]] = []
    in_hh = 1455 if buy_mode == "EOD_1455" else (1000 if buy_mode == "TOUCH_ZT" else 925)

    for bti, grp in srt.groupby("buy_ti", sort=True):
        if buy_mode == "TOUCH_ZT":
            # Pre-Commit Watchlist strictly BEFORE intraday starts (Top watch_k by score!)
            grp_watch = grp.head(max(1, watch_k))
            # Simulate all that actually touch ZT
            touched = []
            for row in grp_watch.itertuples(index=False):
                sr = simulate_trade_causal(ctx, int(bti), int(row.j), buy_mode="TOUCH_ZT", exit_cfg=exit_cfg, fee_rt=fee_rt)
                if sr is not None:
                    sr["sig_date"] = row.sig_date
                    sr["score"] = float(row.rank_score_val)
                    touched.append(sr)
            if not touched:
                continue
            # Conservative tie-break if multiple pre-committed names touch ZT: worst-return first (never cherry-pick!)
            touched.sort(key=lambda x: x["net_ret"])
            cand_iter = touched
        else:
            cand_iter = []
            for row in grp.itertuples(index=False):
                sr = simulate_trade_causal(ctx, int(bti), int(row.j), buy_mode=buy_mode, exit_cfg=exit_cfg, fee_rt=fee_rt)
                if sr is not None:
                    sr["sig_date"] = row.sig_date
                    sr["score"] = float(row.rank_score_val)
                    cand_iter.append(sr)
                    if len(cand_iter) >= n_slots:
                        break

        for sr in cand_iter:
            free_idx = next((s for s, (fti, fhh) in enumerate(slot_free) if fti < 0 or bti > fti or (bti == fti and in_hh > fhh)), None)
            if free_idx is None:
                break
            sr["slot"] = free_idx
            sr["slot_weight"] = 1.0 / n_slots
            taken.append(sr)
            slot_free[free_idx] = (sr["exit_ti"], int(sr["exit_hhmm"]))

    if n_slots == 1:
        day_mult = np.ones(T, dtype=np.float64)
        for rec in taken:
            for tk, m in rec["segs"]:
                day_mult[tk] *= m
        dr = day_mult - 1.0
        segs_list = [r["segs"] for r in taken]
        slot_nav = None
        trade_slots = None
    else:
        slot_nav = np.ones((n_slots, T), dtype=np.float64)
        for rec in taken:
            s_i = rec["slot"]
            for tk, m in rec["segs"]:
                slot_nav[s_i, tk] *= m
        cum_s = np.cumprod(slot_nav, axis=1)
        tot_nav = np.mean(cum_s, axis=0)
        dr = np.r_[tot_nav[0] - 1.0, tot_nav[1:] / np.maximum(tot_nav[:-1], 1e-12) - 1.0]
        segs_list = [r["segs"] for r in taken]
        trade_slots = [r["slot"] for r in taken]

    tdf = pd.DataFrame([{k: v for k, v in r.items() if k != "segs"} for r in taken])
    wins = {}
    win_defs = [
        ("FULL", lo_cal, hi_cal, False),
        ("V23_WIN", "2021-11-16", "2026-11-16", False),
        ("IS_21_23", lo_cal, "2023-12-31", False),
        ("IS_21_24", lo_cal, "2024-12-31", False),
        ("VAL_EX924", "2024-01-01", "2025-06-30", True),
        ("VAL_24Q4_25H1", "2024-10-11", "2025-06-30", False),
        ("VAULT_25H2_26", "2025-07-01", hi_cal, False),
        ("OOS_25_26", "2025-01-01", hi_cal, False),
        ("Y2021", "2021-01-01", "2021-12-31", False),
        ("Y2022", "2022-01-01", "2022-12-31", False),
        ("Y2023", "2023-01-01", "2023-12-31", False),
        ("Y2024_EX924", "2024-01-01", "2024-12-31", True),
        ("Y2025", "2025-01-01", "2025-12-31", False),
        ("Y2026", "2026-01-01", hi_cal, False),
    ]
    for wn, lo, hi, ex9 in win_defs:
        if lo <= hi_cal and hi >= lo_cal:
            wins[wn] = eval_window_metrics_fast(dr, cal_arr, ctx["c300_ret"], tdf, segs_list, lo, hi, ex924=ex9, slot_mult=slot_nav, trade_slots=trade_slots)

    # 2. Full All-Candidate Daily EW Cohort (for TOUCH_ZT includes 100% broken boards!)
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
            ("FULL", lo_cal, hi_cal, False), ("IS_21_23", lo_cal, "2023-12-31", False),
            ("IS_21_24", lo_cal, "2024-12-31", False), ("VAL_EX924", "2024-01-01", "2025-06-30", True),
            ("VAULT_25H2_26", "2025-07-01", hi_cal, False), ("OOS_25_26", "2025-01-01", hi_cal, False),
            ("Y2025", "2025-01-01", "2025-12-31", False), ("Y2026", "2026-01-01", hi_cal, False),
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
            w_e, l_e = r_e[r_e > 0], r_e[r_e <= 0]
            plr_e = float(w_e.mean() / abs(l_e.mean())) if (len(w_e) and len(l_e) and l_e.mean() < 0) else 0.0
            ew_summary[wn] = {
                "n_trades": int(len(r_e)), "n_days": int(len(sub_d)),
                "wr_pct": round(float((r_e > 0).mean() * 100.0), 2) if len(r_e) else 0.0,
                "mean_pct": round(float(r_e.mean() * 100.0), 3) if len(r_e) else 0.0,
                "plr": round(plr_e, 2),
                "ew_cohort_mult": round(ew_mult, 4),
                "excess_csi300_pp": round((ew_mult - m_c3) * 100.0, 2),
            }

    return {"n_cand": len(sub), "trades_df": tdf, "segs_list": segs_list, "dr": dr, "windows": wins, "ew": ew_summary}


def run_hitz_causal_sim(
    ctx: dict[str, Any],
    touch_pass_df: pd.DataFrame,
    rank_col: str,
    exit_cfg: dict[str, Any] | None = None,
    fee_rt: float = 0.0080,
    lo_cal: str = "2021-03-01",
    hi_cal: str = "2026-12-02",
    n_mc: int = 20,
    dual_slot: bool = False,
) -> dict[str, Any]:
    """
    100% Causal HIT_ZT Simulator for QMT Conditional Limit-Up Buy on ALL passing candidates (Score >= thr).
    Because intraday minute arrival order between two stocks hitting ZT on the same day isn't observed
    for broken boards, we report THREE strictly honest calibers:
      1. EW Cohort: equal-weight daily across ALL passing candidates that touched ZT (100% broken boards incl.)
      2. MC-Arrival Single/Dual-Slot: median/mean across `n_mc` uniform random intraday arrival orders
      3. Worst-First Conservative Lower Bound: always fills the lowest-return (broken-first) candidate!
    """
    if touch_pass_df.empty:
        return {"n_cand": 0, "ew": {}, "mc_windows": {}, "worst_windows": {}, "mc_trades_sample": pd.DataFrame(), "worst_trades": pd.DataFrame()}

    T = ctx["T"]
    cal = ctx["cal"]
    cal_arr = np.array(cal, dtype="<U10")
    sub = touch_pass_df[(touch_pass_df["buy_date"] >= lo_cal) & (touch_pass_df["buy_date"] <= hi_cal)].copy()
    sub["buy_ti"] = sub["buy_date"].map(ctx["d2i"])
    sub["j"] = sub["code6"].map(ctx["c2j"])
    sub = sub[sub["buy_ti"].notna() & sub["j"].notna()].copy()
    sub["buy_ti"] = sub["buy_ti"].astype(np.int32)
    sub["j"] = sub["j"].astype(np.int32)
    sub["rank_score_val"] = sub[rank_col].astype(float)

    # Pre-simulate every touched-ZT trade once (100% causal!)
    all_sims: dict[int, list[dict[str, Any]]] = {}
    ew_recs: list[dict[str, Any]] = []
    for row in sub.itertuples(index=False):
        sr = simulate_trade_causal(ctx, int(row.buy_ti), int(row.j), buy_mode="TOUCH_ZT", exit_cfg=exit_cfg, fee_rt=fee_rt)
        if sr is not None:
            sr["sig_date"] = row.sig_date
            sr["score"] = float(row.rank_score_val)
            sr["sealed"] = bool(getattr(row, "buy_is_zt", False))
            sr["buy_op_ret"] = float(getattr(row, "buy_op_ret", 0.0))
            all_sims.setdefault(int(row.buy_ti), []).append(sr)
            ew_recs.append({"buy_date": sr["buy_date"], "net_ret": sr["net_ret"], "hold_days": sr["hold_days"], "sealed": sr["sealed"]})

    # 1. EW Cohort across windows
    ew_df = pd.DataFrame(ew_recs)
    ew_summary: dict[str, Any] = {}
    win_defs = [
        ("FULL", lo_cal, hi_cal, False), ("IS_21_23", lo_cal, "2023-12-31", False),
        ("IS_21_24", lo_cal, "2024-12-31", False), ("VAL_EX924", "2024-01-01", "2025-06-30", True),
        ("VAL_24Q4_25H1", "2024-10-11", "2025-06-30", False),
        ("VAULT_25H2_26", "2025-07-01", hi_cal, False), ("OOS_25_26", "2025-01-01", hi_cal, False),
        ("Y2021", "2021-01-01", "2021-12-31", False), ("Y2022", "2022-01-01", "2022-12-31", False),
        ("Y2023", "2023-01-01", "2023-12-31", False), ("Y2024_EX924", "2024-01-01", "2024-12-31", True),
        ("Y2025", "2025-01-01", "2025-12-31", False), ("Y2026", "2026-01-01", hi_cal, False),
    ]
    if not ew_df.empty:
        d_ew = ew_df.groupby("buy_date")["net_ret"].mean()
        for wn, lo, hi, ex9 in win_defs:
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
            w_e, l_e = r_e[r_e > 0], r_e[r_e <= 0]
            plr_e = float(w_e.mean() / abs(l_e.mean())) if (len(w_e) and len(l_e) and l_e.mean() < 0) else 0.0
            ew_summary[wn] = {
                "n_trades": int(len(r_e)), "n_days": int(len(sub_d)),
                "seal_pct": round(float(sub_e["sealed"].mean() * 100.0), 1) if len(r_e) else 0.0,
                "wr_pct": round(float((r_e > 0).mean() * 100.0), 2) if len(r_e) else 0.0,
                "mean_pct": round(float(r_e.mean() * 100.0), 3) if len(r_e) else 0.0,
                "plr": round(plr_e, 2),
                "ew_cohort_mult": round(ew_mult, 4),
                "excess_csi300_pp": round((ew_mult - m_c3) * 100.0, 2),
            }

    def _run_one_order(mode_ord: str, rng: np.random.Generator | None = None) -> dict[str, Any]:
        n_slots = 2 if dual_slot else 1
        slot_free = [(-1, 0) for _ in range(n_slots)]
        taken = []
        for bti in sorted(all_sims.keys()):
            cands = list(all_sims[bti])
            if mode_ord == "worst":
                cands.sort(key=lambda x: (x["net_ret"], x["code6"]))
            elif mode_ord == "score":
                cands.sort(key=lambda x: (-x["score"], x["code6"]))
            else:
                perm = rng.permutation(len(cands))
                cands = [cands[idx] for idx in perm]
            for sr in cands:
                free_idx = next((s for s, (fti, fhh) in enumerate(slot_free) if fti < 0 or bti > fti or (bti == fti and 1000 > fhh)), None)
                if free_idx is None:
                    break
                sr_c = dict(sr)
                sr_c["slot"] = free_idx
                taken.append(sr_c)
                slot_free[free_idx] = (sr_c["exit_ti"], int(sr_c["exit_hhmm"]))

        slot_nav = np.ones((n_slots, T), dtype=np.float64)
        for rec in taken:
            s_i = rec["slot"]
            for tk, m in rec["segs"]:
                slot_nav[s_i, tk] *= m
        cum_s = np.cumprod(slot_nav, axis=1)
        tot_nav = np.mean(cum_s, axis=0)
        dr = np.r_[tot_nav[0] - 1.0, tot_nav[1:] / np.maximum(tot_nav[:-1], 1e-12) - 1.0]
        segs_list = [r["segs"] for r in taken]
        trade_slots = [r["slot"] for r in taken]
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k != "segs"} for r in taken])
        wins = {}
        for wn, lo, hi, ex9 in win_defs:
            if lo <= hi_cal and hi >= lo_cal:
                wins[wn] = eval_window_metrics_fast(dr, cal_arr, ctx["c300_ret"], tdf, segs_list, lo, hi, ex924=ex9, slot_mult=slot_nav if n_slots > 1 else None, trade_slots=trade_slots)
        return {"windows": wins, "trades_df": tdf, "dr": dr, "segs_list": segs_list}

    worst_res = _run_one_order("worst")
    score_res = _run_one_order("score")
    rng_mc = np.random.default_rng(20261203)
    mc_runs = [_run_one_order("rand", rng_mc) for _ in range(max(1, n_mc))]
    mc_wins: dict[str, Any] = {}
    for wn in worst_res["windows"]:
        navs = [r["windows"][wn]["nav"] for r in mc_runs]
        ex3s = [r["windows"][wn]["ex3_mult"] for r in mc_runs]
        wrs = [r["windows"][wn]["wr_pct"] for r in mc_runs]
        means = [r["windows"][wn]["mean_pct"] for r in mc_runs]
        mdds = [r["windows"][wn]["mdd_pct"] for r in mc_runs]
        ns = [r["windows"][wn]["n"] for r in mc_runs]
        c3 = worst_res["windows"][wn]["csi300_mult"]
        med_nav = float(np.median(navs))
        mc_wins[wn] = {
            "n": int(round(np.mean(ns))), "wr_pct": round(float(np.median(wrs)), 2),
            "mean_pct": round(float(np.median(means)), 3), "nav": round(med_nav, 4),
            "ex3_mult": round(float(np.median(ex3s)), 4), "mdd_pct": round(float(np.median(mdds)), 2),
            "csi300_mult": c3, "excess_csi300_pp": round((med_nav - c3) * 100.0, 2),
            "p25_nav": round(float(np.quantile(navs, 0.25)), 4),
            "p75_nav": round(float(np.quantile(navs, 0.75)), 4),
        }
    return {
        "n_cand": len(ew_df), "ew": ew_summary,
        "mc_windows": mc_wins, "worst_windows": worst_res["windows"], "score_windows": score_res["windows"],
        "worst_trades": worst_res["trades_df"], "score_trades": score_res["trades_df"],
        "mc_dr_median_run": mc_runs[int(np.argsort([r["windows"].get("FULL", r["windows"].get("IS_21_23", {"nav": 1.0}))["nav"] for r in mc_runs])[len(mc_runs) // 2])],
    }

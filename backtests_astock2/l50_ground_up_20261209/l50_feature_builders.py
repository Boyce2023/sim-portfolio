#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l50_feature_builders.py — Strictly PIT atomic feature builders across Dimensions 3..8."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
from collections import defaultdict
import gc
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FS_DIR = DATA_DIR / "feature_store"
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
L47_ATT1 = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
L47_ATT2 = ROOT / "sim-portfolio/backtests_astock2/l47_new_attention_3src_20261209"
L46_W4A_DIR = ROOT / "sim-portfolio/backtests_astock2/l46_buwen_wave4a_theme_defense_20261204"
L47_CC_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_concept_correlation_20261207"
L47_US_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_us_chain_split_20261207"
W8_DIR = ROOT / "sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild"
W10_DIR = ROOT / "sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203"
L46_FINAL = ROOT / "sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204"
L46_POL = ROOT / "sim-portfolio/backtests_astock2/l46_pol_rerank_and_t2_branch_entry_20261204"
L47_COM = ROOT / "sim-portfolio/backtests_astock2/l47_missed_wave2_sub_zsxq_5m_20261204"
RES_CACHE = ROOT / "sim-portfolio/backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"

for _p in (str(PROD_DIR), str(SEESAW_DIR), str(L47_ATT1), str(L47_ATT2), str(L46_W4A_DIR), str(L47_CC_DIR), str(L47_US_DIR), str(W8_DIR), str(W10_DIR), str(L46_FINAL), str(L46_POL), str(L47_COM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RE_TRAD = re.compile(
    r"(?:生态|园林|百货|纺织|农|牧|城建|商贸|食品|实业|水泥|建设|贸易|地产|酒店|旅游|置业|建工|水务|环保|市政|燃气|供热|港务|高速|物流|包装|纸业|化纤|酒|物业)"
)
RE_BIO = re.compile(r"(?:生物|基因|生命)")
TOX_STRICT_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")
CONS_SW1_L47 = frozenset({"食品饮料", "商贸零售", "社会服务", "美容护理", "纺织服饰", "家用电器"})


def _to_days(vals: Any) -> np.ndarray:
    s = pd.to_datetime(pd.Series(vals).astype(str).str[:10], errors="coerce")
    ns = s.to_numpy(dtype="datetime64[ns]").view("int64")
    return np.where(s.isna().to_numpy(), -999999, ns // 86_400_000_000_000).astype(np.int32)


def _rank_pct_1d(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    if n < 2:
        return np.full(n, 0.5, dtype=np.float32)
    return pd.Series(arr).rank(pct=True).to_numpy(np.float32)

def build_dim3_and_mkt(
    px: dict[str, Any], ret1_m: np.ndarray, ret20_m: np.ndarray, abps_m: np.ndarray,
    sig_ti: np.ndarray, jj: np.ndarray, c6s: np.ndarray, names: np.ndarray,
    fund_cnt_row: np.ndarray, cutoff: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Compute Dim 3 (Theme/Sector/Reflexivity) + Dim 6 market breadth/regime series."""
    T, N = int(px["T"]), int(px["N"])
    cal, codes, d2i, c2j = px["dates"], px["codes"], px["d2i"], px["c2m"]
    ht, is_st, is_zt, board_id, amt_yi = px["ht"], px["is_st"], px["is_zt"], px["board_id"], px["amt_yi"]

    npz_t = np.load(RES_CACHE / "stock_theme_pit_20261202.npz", allow_pickle=True)
    T0, N0 = len(npz_t["cal"]), len(npz_t["codes"])
    sw2_list = np.array([str(x) for x in npz_t["sw2_list"]], dtype=object)
    sub_ids = np.array([str(x) for x in npz_t["sub_ids"]], dtype=object)
    K2, KS = len(sw2_list), len(sub_ids)
    stock_sw2 = np.full((T, N), -1, dtype=np.int16)
    sub_mask = np.zeros((T, N), dtype=np.uint64)
    t_copy = min(T, T0)
    stock_sw2[:t_copy, :N0] = npz_t["stock_sw2"][:t_copy]
    sub_mask[:t_copy, :N0] = npz_t["sub_mask"][:t_copy]
    if T > T0:
        stock_sw2[T0:, :N0] = npz_t["stock_sw2"][T0 - 1 : T0]
        sub_mask[T0:, :N0] = npz_t["sub_mask"][T0 - 1 : T0]
    npz_t.close()

    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1", "sw2"])
    tm["c6"] = tm["code6"].astype(str).str.zfill(6)
    sw2_to_sw1 = dict(zip(tm["sw2"].astype(str), tm["sw1"].astype(str)))
    c6_to_sw1 = dict(zip(tm["c6"], tm["sw1"].astype(str)))
    c6_to_sw2 = dict(zip(tm["c6"], tm["sw2"].astype(str)))
    sw2_to_k = {str(s): i for i, s in enumerate(sw2_list)}
    for j_e in range(N0, N):
        s2_n = c6_to_sw2.get(str(codes[j_e]), "未知")
        stock_sw2[:, j_e] = sw2_to_k.get(s2_n, -1)

    mkt_amt = np.maximum(np.where(ht & (~is_st), amt_yi, 0.0).sum(axis=1, dtype=np.float64), 100.0).astype(np.float32)
    cs = np.concatenate([[0.0], np.cumsum(mkt_amt, dtype=np.float64)])
    hi = np.arange(1, T + 1)
    lo = np.maximum(0, hi - 20)
    mkt_amt_ma20 = ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)
    mkt_amt_ratio = (mkt_amt / np.maximum(mkt_amt_ma20, 100.0)).astype(np.float32)

    ew_r1 = np.zeros(T, dtype=np.float32)
    mkt_zt20_cnt = np.zeros(T, dtype=np.float32)
    mkt_up_ratio = np.zeros(T, dtype=np.float32)
    sw2_r1 = np.zeros((T, K2), dtype=np.float32)
    sw2_n = np.zeros((T, K2), dtype=np.int16)
    is20_j = board_id >= 2
    mkt_rk_r1 = np.full((T, N), 0.5, dtype=np.float32)
    mkt_rk_r20 = np.full((T, N), 0.5, dtype=np.float32)
    mkt_rk_abps = np.full((T, N), 0.5, dtype=np.float32)
    intra_r1 = np.full((T, N), 0.5, dtype=np.float32)
    intra_r20 = np.full((T, N), 0.5, dtype=np.float32)

    for t in range(T):
        js = np.flatnonzero(ht[t] & (~is_st[t]))
        if not len(js):
            continue
        rt = ret1_m[t, js]
        ew_r1[t] = float(np.mean(rt))
        mkt_up_ratio[t] = float(np.mean(rt > 0))
        mkt_zt20_cnt[t] = float((is_zt[t, js] & is20_j[js]).sum())
        if len(js) >= 50:
            mkt_rk_r1[t, js] = _rank_pct_1d(rt)
            mkt_rk_r20[t, js] = _rank_pct_1d(ret20_m[t, js])
            mkt_rk_abps[t, js] = _rank_pct_1d(abps_m[t, js])
        s2 = stock_sw2[t, js]
        vs = (s2 >= 0) & (s2 < K2)
        if vs.any():
            sv = s2[vs]
            cnt = np.bincount(sv, minlength=K2)
            sw2_n[t] = cnt
            sw2_r1[t] = np.where(cnt > 0, np.bincount(sv, weights=rt[vs], minlength=K2) / np.maximum(cnt, 1), 0.0)
            for sid in np.flatnonzero(cnt >= 2):
                ms = js[vs][sv == sid]
                intra_r1[t, ms] = _rank_pct_1d(ret1_m[t, ms])
                intra_r20[t, ms] = _rank_pct_1d(ret20_m[t, ms])
    ew_idx = np.cumprod(1.0 + ew_r1.astype(np.float64))
    ew_r5 = pd.Series(ew_idx).pct_change(5).fillna(0.0).to_numpy(np.float32)
    ew_dd20 = (ew_idx / pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    c3 = px["c300_c"].astype(np.float64)
    c3_dd60 = (c3 / pd.Series(c3).rolling(60, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    c3_dd120 = (c3 / pd.Series(c3).rolling(120, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)

    from step1b_probe_rot_clean import gt_ma, hyst  # noqa: E402
    idx20 = np.cumprod(1.0 + np.where(np.isfinite(ew_r1), ew_r1, 0.0).astype(np.float64))
    reg_dual = (
        hyst(gt_ma(c3, 60) | gt_ma(idx20, 60), 3, 3)
        & (gt_ma(c3, 10) | gt_ma(idx20, 10) | (pd.Series(c3).pct_change(5).fillna(0).to_numpy() > 0) | (pd.Series(idx20).pct_change(5).fillna(0).to_numpy() > 0))
    ).astype(np.int8)

    sw2_r5 = pd.DataFrame(1.0 + sw2_r1).rolling(5, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_r20 = pd.DataFrame(1.0 + sw2_r1).rolling(20, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_idx = np.cumprod(1.0 + sw2_r1.astype(np.float64), axis=0)
    sw2_dd120 = (sw2_idx / pd.DataFrame(sw2_idx).rolling(120, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    sw2_pct_r20 = np.full((T, K2), 0.5, dtype=np.float32)
    unk_id = sw2_to_k.get("未知", -1)
    for t in range(T):
        ok_k = np.flatnonzero((sw2_n[t] >= 5) & (np.arange(K2) != unk_id))
        if len(ok_k) >= 5:
            sw2_pct_r20[t, ok_k] = _rank_pct_1d(sw2_r20[t, ok_k])

    mr_cols = [
        "trade_date", "theme_layer", "theme_id", "theme_name", "n_const",
        "score_track4_reflex", "score_track2_money", "F_up_dn_spread_ratio_2d",
        "ext_zt_amt_share", "F_spiral_break_alert",
    ]
    mr = pd.read_parquet(FS_DIR / "mainline_reflexivity_pit.parquet", columns=mr_cols, filters=[("trade_date", "<=", cutoff)])
    sub_to_k = {str(s): i for i, s in enumerate(sub_ids)}
    sw2_t4 = np.full((T, K2), 50.0, dtype=np.float32)
    sw2_sp2 = np.zeros((T, K2), dtype=np.float32)
    sw2_ext = np.zeros((T, K2), dtype=np.float32)
    sw2_brk = np.zeros((T, K2), dtype=bool)
    mr_w = mr[mr["theme_layer"] == "SW2"]
    ti_w = mr_w["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_w = mr_w["theme_name"].astype(str).map(sw2_to_k).fillna(-1).to_numpy(np.int32)
    ok_w = (ti_w >= 0) & (ki_w >= 0)
    sw2_t4[ti_w[ok_w], ki_w[ok_w]] = np.nan_to_num(mr_w["score_track4_reflex"].to_numpy(np.float32), nan=50.0)[ok_w]
    sw2_sp2[ti_w[ok_w], ki_w[ok_w]] = np.nan_to_num(mr_w["F_up_dn_spread_ratio_2d"].to_numpy(np.float32), nan=0.0)[ok_w]
    sw2_ext[ti_w[ok_w], ki_w[ok_w]] = np.nan_to_num(mr_w["ext_zt_amt_share"].to_numpy(np.float32), nan=0.0)[ok_w]
    sw2_brk[ti_w[ok_w], ki_w[ok_w]] = np.nan_to_num(mr_w["F_spiral_break_alert"].to_numpy(np.float32), nan=0.0)[ok_w] > 0.5

    sub_t4 = np.full((T, KS), 50.0, dtype=np.float32)
    sub_t2 = np.full((T, KS), 50.0, dtype=np.float32)
    sub_nc = np.zeros((T, KS), dtype=np.float32)
    sub_sp2 = np.zeros((T, KS), dtype=np.float32)
    sub_ext = np.zeros((T, KS), dtype=np.float32)
    sub_brk = np.zeros((T, KS), dtype=bool)
    mr_s = mr[mr["theme_layer"] == "SUB_THEME"]
    ti_s = mr_s["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_s = mr_s["theme_id"].astype(str).map(sub_to_k).fillna(-1).to_numpy(np.int32)
    ok_s = (ti_s >= 0) & (ki_s >= 0)
    sub_t4[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_s["score_track4_reflex"].to_numpy(np.float32), nan=50.0)[ok_s]
    sub_t2[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_s["score_track2_money"].to_numpy(np.float32), nan=50.0)[ok_s]
    sub_nc[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_s["n_const"].to_numpy(np.float32), nan=0.0)[ok_s]
    sub_sp2[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_s["F_up_dn_spread_ratio_2d"].to_numpy(np.float32), nan=0.0)[ok_s]
    sub_ext[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_s["ext_zt_amt_share"].to_numpy(np.float32), nan=0.0)[ok_s]
    sub_brk[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_s["F_spiral_break_alert"].to_numpy(np.float32), nan=0.0)[ok_s] > 0.5
    del mr, mr_w, mr_s
    # Fine sub-theme + Buwen master 20d rank + causal rolling sister-cluster 3d return
    from l46_w4a_features import _build_sw3_and_buwen_mats  # noqa: E402
    import rolling_pit_bt_lib as rpit  # noqa: E402

    sm = _build_sw3_and_buwen_mats(px, cutoff)
    ac_c = np.where(ht & (px["ac_ff"] > 0), px["ac_ff"], np.nan)
    r20_px = np.full((T, N), np.nan, dtype=np.float32)
    r20_px[20:] = ac_c[20:] / np.maximum(ac_c[:-20], 1e-6) - 1.0
    sub_r20 = np.full((T, KS), np.nan, dtype=np.float32)
    sub_ew1 = np.full((T, KS), np.nan, dtype=np.float32)
    for s in range(KS):
        bit = np.uint64(1) << np.uint64(s)
        m_mem = ht & (~is_st) & ((sub_mask & bit) != 0)
        ok20 = m_mem & np.isfinite(r20_px)
        cnt20 = ok20.sum(axis=1)
        m_ok = cnt20 >= 3
        sub_r20[m_ok, s] = np.nansum(np.where(ok20[m_ok], r20_px[m_ok], 0.0), axis=1) / cnt20[m_ok]
        cnt1 = m_mem.sum(axis=1)
        m1 = cnt1 >= 3
        sub_ew1[m1, s] = (np.where(m_mem[m1], ret1_m[m1], 0.0).sum(axis=1) / cnt1[m1]) - ew_r1[m1]
    sub_rk20 = pd.DataFrame(sub_r20).rank(axis=1, pct=True).fillna(0.5).to_numpy(np.float32)

    ex_ew3 = pd.DataFrame(1.0 + np.nan_to_num(sub_ew1, nan=0.0)).rolling(3, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    ex_ew5 = pd.DataFrame(1.0 + np.nan_to_num(sub_ew1, nan=0.0)).rolling(5, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    ex_ew20 = pd.DataFrame(1.0 + np.nan_to_num(sub_ew1, nan=0.0)).rolling(20, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sis_res = rpit.compute_causal_rolling_corr_and_signals(sub_ew1, ex_ew3, ex_ew5, ex_ew20, sub_mask, win=250, min_p=120, max_jacc=1.0)
    sis_r3_mat = sis_res["sis_r3"]

    M = len(sig_ti)
    bits = np.uint64(1) << np.arange(KS, dtype=np.uint64)
    has_sub = np.zeros(M, dtype=bool)
    b_idx = np.zeros(M, dtype=np.int32)
    t2_dual_t4 = np.zeros(M, dtype=np.float32)
    t2_bsub_sp2 = np.zeros(M, dtype=np.float32)
    t2_bsub_ext = np.zeros(M, dtype=np.float32)
    t2_any_brk = np.zeros(M, dtype=np.int8)
    s2_idx = stock_sw2[sig_ti, jj]
    has_sw2 = (s2_idx >= 0) & (s2_idx < K2)
    s2_safe = np.maximum(s2_idx, 0)

    for lo in range(0, M, 80_000):
        hi = min(M, lo + 80_000)
        tc, jc, hc, ws = sig_ti[lo:hi], jj[lo:hi], has_sw2[lo:hi], s2_safe[lo:hi]
        mem = (sub_mask[tc, jc, None] & bits[None, :]) != 0
        m_big = mem & (sub_nc[tc] >= 5.0)
        mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
        hs = mem_eff.any(axis=1)
        has_sub[lo:hi] = hs
        bi = np.argmax(np.where(mem_eff, sub_t4[tc] + 1e-4 * sub_t2[tc], -1e9), axis=1).astype(np.int32)
        b_idx[lo:hi] = bi
        bs_t4 = np.where(hs, sub_t4[tc, bi], np.where(hc, sw2_t4[tc, ws], 50.0))
        w_t4 = np.where(hc, sw2_t4[tc, ws], 50.0)
        t2_dual_t4[lo:hi] = np.maximum(bs_t4, w_t4).astype(np.float32)
        t2_bsub_sp2[lo:hi] = np.where(hs, sub_sp2[tc, bi], np.where(hc, sw2_sp2[tc, ws], 0.0)).astype(np.float32)
        t2_bsub_ext[lo:hi] = np.where(hs, sub_ext[tc, bi], np.where(hc, sw2_ext[tc, ws], 0.0)).astype(np.float32)
        t2_any_brk[lo:hi] = np.where(hs, (mem_eff & sub_brk[tc]).any(axis=1), np.where(hc, sw2_brk[tc, ws], False)).astype(np.int8)

    k_th = sm["stock_th"][sig_ti, jj]; has_th = k_th >= 0
    r_th_rk20 = np.where(has_th, sm["th_rk20"][sig_ti, np.maximum(k_th, 0)], 0.5).astype(np.float32)
    r_sub_rk20 = np.where(has_sub, sub_rk20[sig_ti, np.maximum(b_idx, 0)], 0.5).astype(np.float32)
    fine_sub_buw = np.where(has_sub & has_th, 0.5 * r_sub_rk20 + 0.5 * r_th_rk20, np.where(has_th, r_th_rk20, r_sub_rk20)).astype(np.float32)

    clean_nm = pd.Series(names).astype(str).str.replace(r"^(?:XD|XR|DR|\*?ST|S)", "", regex=True)
    b2_bad = (clean_nm.str.contains(RE_TRAD, na=False).to_numpy(bool) | (clean_nm.str.contains(RE_BIO, na=False).to_numpy(bool) & (fund_cnt_row < 15.0))).astype(np.int8)
    sis_r3 = np.where(has_sub, sis_r3_mat[sig_ti, np.maximum(b_idx, 0)], np.nan).astype(np.float32)
    sw2_str = np.where(has_sw2, sw2_list[s2_safe], "未知").astype(object)
    sw1_str = np.array([sw2_to_sw1.get(str(s2), c6_to_sw1.get(str(c), "未知")) for s2, c in zip(sw2_str, c6s)], dtype=object)

    dim3 = {
        "sw1": sw1_str, "sw2": sw2_str,
        "sw2_r5": np.where(has_sw2, sw2_r5[sig_ti, s2_safe], 0.0).astype(np.float32),
        "sw2_r20": np.where(has_sw2, sw2_r20[sig_ti, s2_safe], 0.0).astype(np.float32),
        "sw2_dd120": np.where(has_sw2, sw2_dd120[sig_ti, s2_safe], 0.0).astype(np.float32),
        "sw2_pct_r20": np.where(has_sw2, sw2_pct_r20[sig_ti, s2_safe], 0.5).astype(np.float32),
        "intra_sw2_rk_r1": intra_r1[sig_ti, jj], "intra_sw2_rk_r20": intra_r20[sig_ti, jj],
        "mkt_rk_r1": mkt_rk_r1[sig_ti, jj], "mkt_rk_r20": mkt_rk_r20[sig_ti, jj], "mkt_rk_abps": mkt_rk_abps[sig_ti, jj],
        "t2_dual_t4": t2_dual_t4, "t2_bsub_sp2": t2_bsub_sp2, "t2_bsub_ext_zt_sh": t2_bsub_ext,
        "t2_any_brk": t2_any_brk, "fine_sub_buw": fine_sub_buw, "b2_bad": b2_bad, "sis_r3": sis_r3,
    }
    mkt = {
        "c3_dd60": c3_dd60[sig_ti], "c3_dd120": c3_dd120[sig_ti], "ew_dd20": ew_dd20[sig_ti],
        "ew_r5": ew_r5[sig_ti], "mkt_zt20_cnt": mkt_zt20_cnt[sig_ti], "mkt_up_ratio": mkt_up_ratio[sig_ti],
        "mkt_amt_ratio": mkt_amt_ratio[sig_ti], "reg_dual": reg_dual[sig_ti],
        "c3_dd60_t": c3_dd60, "mkt_amt": mkt_amt, "sw2_str": sw2_str,
    }
    gc.collect()
    return dim3, mkt, stock_sw2

def build_dim4_smart_money(
    px: dict[str, Any], sig_ti: np.ndarray, jj: np.ndarray, dates: np.ndarray, c6s: np.ndarray,
    listed_days: np.ndarray, amt_yi_mat: np.ndarray, lhb_inst_mat: np.ndarray, lhb_lasa_mat: np.ndarray,
    amt20_row: np.ndarray, cutoff: str,
) -> dict[str, np.ndarray]:
    """Compute strictly PIT Dim 4 Smart Money / Inst / Chip / Margin features."""
    T, N = int(px["T"]), int(px["N"])
    cal, d2i, c2j = px["dates"], px["d2i"], px["c2m"]
    M = len(sig_ti)
    sd_ord = _to_days(dates)
    by_c: dict[str, np.ndarray] = {}
    for c, idxs in pd.Series(np.arange(M, dtype=np.int32)).groupby(pd.Series(c6s), sort=False):
        by_c[str(c)] = idxs.to_numpy(np.int32)

    # 1. LHB 1d/10d/cnt60 + Lasa 1d/5d (clean_lhb_5y <= 2026-11-17 + stock_flow_chip_pit > 2026-11-17)
    ht = px["ht"]
    lhb_inst_1d = (lhb_inst_mat[sig_ti, jj] / np.maximum(amt_yi_mat[sig_ti, jj], 0.05)).astype(np.float32)
    lhb_inst_10d = np.zeros(M, dtype=np.float32)
    lhb_lasa_1d = lhb_lasa_mat[sig_ti, jj].astype(np.float32)
    lhb_lasa_5d = np.zeros(M, dtype=np.float32)
    by_j: dict[int, list[int]] = defaultdict(list)
    for ri, jv in enumerate(jj):
        by_j[int(jv)].append(ri)
    for jv, r_list in by_j.items():
        r_idx = np.asarray(r_list, dtype=np.int32)
        tr_pos = np.flatnonzero(ht[:, jv])
        if not len(tr_pos):
            continue
        pos_map = np.full(T, -1, dtype=np.int32)
        pos_map[tr_pos] = np.arange(len(tr_pos), dtype=np.int32)
        k_arr = pos_map[sig_ti[r_idx]]
        ok = k_arr >= 0
        if not ok.any():
            continue
        i_s = pd.Series(lhb_inst_mat[tr_pos, jv]).rolling(10, min_periods=1).sum().to_numpy(np.float32)
        l_s = pd.Series(lhb_lasa_mat[tr_pos, jv]).rolling(5, min_periods=1).max().to_numpy(np.float32)
        lhb_inst_10d[r_idx[ok]] = (i_s[k_arr[ok]] / np.maximum(amt20_row[r_idx[ok]], 0.05)).astype(np.float32)
        lhb_lasa_5d[r_idx[ok]] = l_s[k_arr[ok]]

    lhb_p = pd.read_parquet(DATA_DIR / "clean_lhb_5y.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME"])
    lhb_p["ds"] = pd.to_datetime(lhb_p["TRADE_DATE"]).dt.strftime("%Y-%m-%d")
    hist_max = str(lhb_p["ds"].max())
    lhb_p = lhb_p[(lhb_p["ds"] <= cutoff) & lhb_p["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)]
    pairs = set(zip(lhb_p["SECURITY_CODE"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6), lhb_p["ds"]))
    del lhb_p
    if cutoff > hist_max:
        sf_l = pd.read_parquet(FS_DIR / "stock_flow_chip_pit.parquet", columns=["date", "code6", "lhb_inst_net_yi"],
                               filters=[("date", ">", hist_max), ("date", "<=", cutoff)])
        vals = pd.to_numeric(sf_l["lhb_inst_net_yi"], errors="coerce").to_numpy(np.float64)
        ok_v = np.isfinite(vals) & (vals != 0.0)
        if ok_v.any():
            pairs.update(zip(sf_l.loc[ok_v, "code6"].astype(str).str.zfill(6), sf_l.loc[ok_v, "date"].astype(str).str[:10]))
        del sf_l
    inst_by_c: dict[str, list[int]] = defaultdict(list)
    d_ords = {d: int(_to_days([d])[0]) for d in sorted({ds for _, ds in pairs})}
    for cs, ds in pairs:
        inst_by_c[cs].append(d_ords[ds])
    lhb_inst_cnt60 = np.zeros(M, dtype=np.int16)
    for cs, r_idx in by_c.items():
        arr = inst_by_c.get(cs)
        if arr:
            ev = np.sort(np.asarray(arr, dtype=np.int32))
            sd = sd_ord[r_idx]
            lhb_inst_cnt60[r_idx] = (np.searchsorted(ev, sd, side="right") - np.searchsorted(ev, sd - 60, side="left")).astype(np.int16)

    # 2. Famous youzi 5d (ends 2026-11-17 -> NaN afterwards)
    yz = pd.read_parquet(DATA_DIR / "ths_pit_youzi_5y.parquet", columns=["date", "stock_code", "cap_inflow", "n_capital_icons"])
    yz["ds"] = yz["date"].astype(str).str[:10]
    yz_max = str(yz["ds"].max())
    yz = yz[(yz["ds"] <= cutoff) & (yz["n_capital_icons"].fillna(0) >= 1) & (yz["cap_inflow"].fillna(0) > 0)].copy()
    yz["c6"] = yz["stock_code"].astype(str).str.replace(r"\D", "", regex=True).str[:6].str.zfill(6)
    yz["ti"] = yz["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
    yz["jj"] = yz["c6"].map(c2j).fillna(-1).to_numpy(np.int32)
    yz = yz[(yz["ti"] >= 0) & (yz["jj"] >= 0)].drop_duplicates(["ti", "jj"])
    yz_mat = np.zeros((T, N), dtype=np.float32)
    yz_mat[yz["ti"].to_numpy(), yz["jj"].to_numpy()] = 1.0
    yz_5d_mat = pd.DataFrame(yz_mat).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    youzi_famous_5d = np.where(dates <= yz_max, yz_5d_mat[sig_ti, jj], np.nan).astype(np.float32)
    del yz, yz_mat, yz_5d_mat
    # 3. Fund Holdings PIT (fund_cnt quarterly, fund_full_cnt 06/12 semi-annual, fund_yoy_log; ZERO qoq!)
    fh = pd.read_parquet(DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
                         columns=["code", "report_date", "pit_avail_date", "fund_cnt", "prev_yoy_fund_cnt"])
    fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rd"] = fh["report_date"].astype(str).str[:10]
    fh["j"] = fh["code"].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    fh = fh[(fh["av"] <= cutoff) & (fh["j"] >= 0)].sort_values(["j", "av", "rd"]).reset_index(drop=True)
    fc_m, py_m, full_m = np.zeros((T, N), dtype=np.float32), np.zeros((T, N), dtype=np.float32), np.zeros((T, N), dtype=np.float32)
    for jv, grp in fh.groupby("j", sort=False):
        j_i = int(jv)
        avs, idxs = grp["av"].to_numpy("<U10"), np.searchsorted(cal, grp["av"].to_numpy("<U10"), side="left")
        v_fc = np.nan_to_num(grp["fund_cnt"].to_numpy(np.float32), nan=0.0)
        v_py = np.nan_to_num(grp["prev_yoy_fund_cnt"].to_numpy(np.float32), nan=0.0)
        for k_i in range(len(idxs)):
            s_i, e_i = int(idxs[k_i]), (int(idxs[k_i + 1]) if k_i + 1 < len(idxs) else T)
            if s_i < T and e_i > s_i:
                fc_m[s_i:e_i, j_i], py_m[s_i:e_i, j_i] = v_fc[k_i], v_py[k_i]
        pre = avs <= str(cal[0])
        if pre.any() and not (len(idxs) > 0 and idxs[0] == 0) and (int(idxs[0]) if len(idxs) else T) > 0:
            lp, end0 = int(np.flatnonzero(pre)[-1]), (int(idxs[0]) if len(idxs) else T)
            fc_m[:end0, j_i], py_m[:end0, j_i] = v_fc[lp], v_py[lp]
        g_semi = grp[grp["rd"].str[5:7].isin(["06", "12"])]
        if not g_semi.empty:
            avs_s, idx_s = g_semi["av"].to_numpy("<U10"), np.searchsorted(cal, g_semi["av"].to_numpy("<U10"), side="left")
            v_fs = np.nan_to_num(g_semi["fund_cnt"].to_numpy(np.float32), nan=0.0)
            for k_i in range(len(idx_s)):
                s_i, e_i = int(idx_s[k_i]), (int(idx_s[k_i + 1]) if k_i + 1 < len(idx_s) else T)
                if s_i < T and e_i > s_i:
                    full_m[s_i:e_i, j_i] = v_fs[k_i]
            pre_s = avs_s <= str(cal[0])
            if pre_s.any() and not (len(idx_s) > 0 and idx_s[0] == 0) and (int(idx_s[0]) if len(idx_s) else T) > 0:
                full_m[: (int(idx_s[0]) if len(idx_s) else T), j_i] = v_fs[int(np.flatnonzero(pre_s)[-1])]
    del fh
    fund_cnt = fc_m[sig_ti, jj]
    fund_full_cnt = full_m[sig_ti, jj]
    fund_yoy_log = (np.log1p(np.maximum(fund_cnt, 0.0)) - np.log1p(np.maximum(py_m[sig_ti, jj], 0.0))).astype(np.float32)

    # 4. Top50 PM Consensus
    pm = pd.read_parquet(DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet",
                         columns=["pool_type", "pit_avail_date", "quarter", "stock_code", "n_top_pm_hold", "n_top_pm_new_or_heavy_add"])
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["av"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    pm["j"] = pm["stock_code"].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    pm = pm[(pm["av"] <= cutoff) & (pm["j"] >= 0)].sort_values(["av", "quarter", "j"])
    pm1_m, pmnh_m = np.zeros((T, N), dtype=np.float32), np.zeros((T, N), dtype=np.float32)
    q_list = [(av, grp) for (av, _), grp in pm.groupby(["av", "quarter"], sort=True)]
    av_idx = np.searchsorted(cal, np.array([q[0] for q in q_list], dtype="<U10"), side="left")
    for qi, (av, grp) in enumerate(q_list):
        s_i, e_i = int(av_idx[qi]), (int(av_idx[qi + 1]) if qi + 1 < len(q_list) else T)
        js = grp["j"].to_numpy(np.int32)
        if s_i < T and e_i > s_i:
            pm1_m[s_i:e_i, js] = grp["n_top_pm_hold"].fillna(0).to_numpy(np.float32)
            pmnh_m[s_i:e_i, js] = grp["n_top_pm_new_or_heavy_add"].fillna(0).to_numpy(np.float32)
        elif qi == len(q_list) - 1 or av_idx[qi + 1] > 0:
            if av <= str(cal[0]) and e_i > 0:
                pm1_m[:e_i, js] = grp["n_top_pm_hold"].fillna(0).to_numpy(np.float32)
                pmnh_m[:e_i, js] = grp["n_top_pm_new_or_heavy_add"].fillna(0).to_numpy(np.float32)
    del pm
    pm_nh, pm1_cnt = pmnh_m[sig_ti, jj], pm1_m[sig_ti, jj]
    # 5. Holder Num Clean (pit_avail_date <= T)
    hn = pd.read_parquet(DATA_DIR / "attention_pit/holder_num_pit_2021_2026.parquet",
                         columns=["code6", "pit_avail_date", "end_date", "pre_holder_num", "holder_num_chg_pct"])
    hn["c6"] = hn["code6"].astype(str).str[:6].str.zfill(6)
    hn["av"] = hn["pit_avail_date"].astype(str).str[:10]
    hn = hn[hn["av"] <= cutoff].sort_values(["c6", "av", "end_date"], kind="mergesort")
    hn["av_d"] = _to_days(hn["av"])
    hn["ed_d"] = _to_days(hn["end_date"].astype(str).str[:10])
    hn["chg"] = pd.to_numeric(hn["holder_num_chg_pct"], errors="coerce").to_numpy(np.float32)
    hn["pre"] = pd.to_numeric(hn["pre_holder_num"], errors="coerce").to_numpy(np.float32)
    hn_clean = np.full(M, np.nan, dtype=np.float32)
    for cs, g in hn.groupby("c6", sort=False):
        r_idx = by_c.get(str(cs))
        if r_idx is None:
            continue
        av_d, ed_d, chg, pre = g["av_d"].to_numpy(np.int32), g["ed_d"].to_numpy(np.int32), g["chg"].to_numpy(np.float32), g["pre"].to_numpy(np.float32)
        best_pos = np.zeros(len(av_d), dtype=np.int32)
        mx_ed, bp = -9999999, 0
        for p_i in range(len(av_d)):
            if ed_d[p_i] >= mx_ed:
                mx_ed, bp = int(ed_d[p_i]), p_i
            best_pos[p_i] = bp
        k = np.searchsorted(av_d, sd_ord[r_idx], side="right") - 1
        ok = k >= 0
        if ok.any():
            pos = best_pos[k[ok]]
            c_v, p_v, ld_v = chg[pos], pre[pos], listed_days[r_idx[ok]]
            val = np.where((p_v >= 100.0) & (ld_v >= 120.0) & np.isfinite(c_v), c_v, np.nan).astype(np.float32)
            hn_clean[r_idx[ok]] = val
    del hn

    # 6. Inst Survey 60d (pit_avail_date <= T, survey_date >= T-59)
    sv = pd.read_parquet(DATA_DIR / "attention_pit/inst_survey_pit_2021_2026.parquet",
                         columns=["code6", "pit_avail_date", "survey_date", "org_cnt"])
    sv["c6"] = sv["code6"].astype(str).str[:6].str.zfill(6)
    sv["av"] = sv["pit_avail_date"].astype(str).str[:10]
    sv = sv[sv["av"] <= cutoff].sort_values(["c6", "av", "survey_date"], kind="mergesort")
    sv["av_d"] = _to_days(sv["av"])
    sv["sd_d"] = _to_days(sv["survey_date"].astype(str).str[:10])
    sv["org"] = pd.to_numeric(sv["org_cnt"], errors="coerce").fillna(0).to_numpy(np.int32)
    inst_survey_60d = np.zeros(M, dtype=np.int16)
    inst_survey_org_60d = np.zeros(M, dtype=np.int32)
    for cs, g in sv.groupby("c6", sort=False):
        r_idx = by_c.get(str(cs))
        if r_idx is None:
            continue
        av_d, sd_d, org = g["av_d"].to_numpy(np.int32), g["sd_d"].to_numpy(np.int32), g["org"].to_numpy(np.int32)
        his = np.searchsorted(av_d, sd_ord[r_idx], side="right")
        for ri_loc, hi in zip(r_idx, his):
            if hi <= 0:
                continue
            sd_i = int(sd_ord[ri_loc])
            lo = int(np.searchsorted(av_d[:hi], sd_i - 180, side="left"))
            mw = sd_d[lo:hi] >= (sd_i - 59)
            if mw.any():
                inst_survey_60d[ri_loc] = int(mw.sum())
                inst_survey_org_60d[ri_loc] = int(org[lo:hi][mw].sum())
    del sv

    # 7. Margin Net Buy 5d / Amt (strictly pit_avail_date <= T -> T-1 trade date!)
    mg = pd.read_parquet(DATA_DIR / "a_margin_pit_2015_2026.parquet",
                         columns=["pit_avail_date", "code", "rzjme"],
                         filters=[("pit_avail_date", ">=", "2020-12-15"), ("pit_avail_date", "<=", cutoff)])
    mg["av"] = mg["pit_avail_date"].astype(str).str[:10]
    mg_max_av = str(mg["av"].max()) if not mg.empty else ""
    mg["ti"] = np.searchsorted(cal, mg["av"].to_numpy("<U10"), side="left").astype(np.int32)
    mg["jj"] = mg["code"].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    mg = mg[(mg["ti"] >= 0) & (mg["ti"] < T) & (mg["jj"] >= 0)]
    rz_m, rz_cnt_m = np.zeros((T, N), dtype=np.float32), np.zeros((T, N), dtype=np.float32)
    np.add.at(rz_m, (mg["ti"].to_numpy(np.int32), mg["jj"].to_numpy(np.int32)), np.nan_to_num(mg["rzjme"].to_numpy(np.float64) / 1e8, nan=0.0).astype(np.float32))
    np.add.at(rz_cnt_m, (mg["ti"].to_numpy(np.int32), mg["jj"].to_numpy(np.int32)), np.isfinite(mg["rzjme"].to_numpy(np.float32)).astype(np.float32))
    del mg
    rz5_m = pd.DataFrame(rz_m).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    cnt5_m = pd.DataFrame(rz_cnt_m).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    amt_lag = np.vstack([amt_yi_mat[:1], amt_yi_mat[:-1]])
    amt5_m = pd.DataFrame(amt_lag).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    m_ratio = np.where((cnt5_m >= 1.0) & (amt5_m >= 0.05), rz5_m / np.maximum(amt5_m, 0.25), np.nan).astype(np.float32)
    margin_nb_5d = np.where(dates <= mg_max_av, m_ratio[sig_ti, jj], np.nan).astype(np.float32)
    del rz_m, rz_cnt_m, rz5_m, cnt5_m, amt5_m, amt_lag, m_ratio

    # 8. Block Trade Inst 30d count (pit_avail_date <= T, trade_date >= T-29)
    bt = pd.read_parquet(DATA_DIR / "attention_pit/block_trade_pit_2021_2026.parquet",
                         columns=["trade_date", "pit_avail_date", "code6", "is_inst_buyer"])
    bt = bt[(bt["pit_avail_date"].astype(str).str[:10] <= cutoff) & (bt["is_inst_buyer"].fillna(False))].copy()
    bt["c6"] = bt["code6"].astype(str).str[:6].str.zfill(6)
    bt = bt.sort_values(["c6", "pit_avail_date", "trade_date"], kind="mergesort")
    bt["av_d"], bt["td_d"] = _to_days(bt["pit_avail_date"]), _to_days(bt["trade_date"])
    bt_inst_30d_cnt = np.zeros(M, dtype=np.int16)
    for cs, g in bt.groupby("c6", sort=False):
        r_idx = by_c.get(str(cs))
        if r_idx is None:
            continue
        av_d, td_d = g["av_d"].to_numpy(np.int32), g["td_d"].to_numpy(np.int32)
        his = np.searchsorted(av_d, sd_ord[r_idx], side="right")
        for ri_loc, hi in zip(r_idx, his):
            if hi <= 0:
                continue
            sd_i = int(sd_ord[ri_loc])
            lo = int(np.searchsorted(av_d[:hi], sd_i - 90, side="left"))
            bt_inst_30d_cnt[ri_loc] = int((td_d[lo:hi] >= (sd_i - 29)).sum())
    del bt
    return {
        "lhb_inst_1d": lhb_inst_1d, "lhb_inst_10d": lhb_inst_10d, "lhb_inst_cnt60": lhb_inst_cnt60,
        "lhb_lasa_1d": lhb_lasa_1d, "lhb_lasa_5d": lhb_lasa_5d, "youzi_famous_5d": youzi_famous_5d,
        "fund_cnt": fund_cnt, "fund_full_cnt": fund_full_cnt, "fund_yoy_log": fund_yoy_log,
        "pm_nh": pm_nh, "pm1_cnt": pm1_cnt, "hn_clean": hn_clean,
        "inst_survey_60d": inst_survey_60d, "inst_survey_org_60d": inst_survey_org_60d,
        "margin_net_buy_5d_to_amt": margin_nb_5d, "bt_inst_30d_cnt": bt_inst_30d_cnt,
    }

def build_dim5_attention(
    dates: np.ndarray, c6s: np.ndarray, sw2_arr: np.ndarray, sw1_arr: np.ndarray, cutoff: str,
) -> dict[str, np.ndarray]:
    """Compute strictly PIT Dim 5 Attention / Heat / Narrative features."""
    M = len(dates)
    sd_ord = _to_days(dates)
    by_c = {str(c): idxs.to_numpy(np.int32) for c, idxs in pd.Series(np.arange(M, dtype=np.int32)).groupby(pd.Series(c6s), sort=False)}

    # 1. Broker reports (90d count, unique orgs 90d, gap days)
    br_parts = [pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code", "org_name", "info_code"])]
    em_p = PROD_DIR / "_live_cache/em_reports_delta.parquet"
    if em_p.exists():
        br_parts.append(pd.read_parquet(em_p, columns=["publish_date", "code", "org_name", "info_code"]))
    br = pd.concat(br_parts, ignore_index=True)
    br["ds"] = br["publish_date"].astype(str).str[:10]
    br = br[br["ds"].str.match(r"^\d{4}-\d{2}-\d{2}$") & (br["ds"] <= cutoff)].copy()
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    br["org"] = br["org_name"].fillna("").astype(str)
    ic = br["info_code"].fillna("").astype(str).str.strip()
    br = pd.concat([br[ic != ""].drop_duplicates("info_code", keep="last"), br[ic == ""].drop_duplicates(["ds", "c6", "org"], keep="last")], ignore_index=True)
    br["do"] = _to_days(br["ds"])
    br = br.sort_values(["c6", "do"], kind="mergesort")
    brok_cnt90, brok_orgs90, brok_gap = np.zeros(M, dtype=np.int16), np.zeros(M, dtype=np.int16), np.full(M, 9999, dtype=np.int16)
    for cs, g in br.groupby("c6", sort=False):
        r_idx = by_c.get(str(cs))
        if r_idx is None:
            continue
        dos, orgs = g["do"].to_numpy(np.int32), g["org"].tolist()
        sd = sd_ord[r_idx]
        idxs = np.searchsorted(dos, sd, side="right")
        i90s = np.searchsorted(dos, sd - 90, side="left")
        c90 = idxs - i90s
        brok_cnt90[r_idx] = c90.astype(np.int16)
        ok_g = idxs > 0
        brok_gap[r_idx[ok_g]] = np.minimum(9999, sd[ok_g] - dos[idxs[ok_g] - 1]).astype(np.int16)
        for ri_loc, i90, ix, c_v in zip(r_idx, i90s, idxs, c90):
            if c_v > 0:
                brok_orgs90[ri_loc] = len({o for o in orgs[i90:ix] if o})
    del br, br_parts

    # 2. Industry reports 30d (SW2 + 银行Ⅱ crosswalk, NaN after ir_max=2026-11-27)
    ir = pd.read_parquet(DATA_DIR / "a_industry_reports_5y_pit.parquet", columns=["publish_date", "industry_name", "info_code"])
    ir["ds"] = ir["publish_date"].astype(str).str[:10]
    ir_max = str(ir["ds"].max())
    ir = ir[ir["ds"] <= cutoff].drop_duplicates("info_code", keep="last")
    ir["do"] = _to_days(ir["ds"])
    ir_by_nm: dict[str, list[int]] = defaultdict(list)
    bank_sw2 = ("国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ")
    for nm, do in zip(ir["industry_name"].fillna("").astype(str), ir["do"].to_numpy(np.int32)):
        if nm in ("银行Ⅱ", "银行"):
            for bnm in bank_sw2:
                ir_by_nm[bnm].append(int(do))
        elif nm:
            ir_by_nm[nm].append(int(do))
    ir_arr = {k: np.sort(np.asarray(v, dtype=np.int32)) for k, v in ir_by_nm.items()}
    ind_rep_30d = np.full(M, np.nan, dtype=np.float32)
    m_ir = dates <= ir_max
    by_sw2 = {str(s): idxs.to_numpy(np.int32) for s, idxs in pd.Series(np.flatnonzero(m_ir)).groupby(pd.Series(sw2_arr[m_ir]), sort=False)}
    for s2, r_idx in by_sw2.items():
        arr = ir_arr.get(s2)
        if arr is None:
            s1_vals = sw1_arr[r_idx]
            for s1_u in np.unique(s1_vals):
                arr1 = ir_arr.get(str(s1_u))
                sub_r = r_idx[s1_vals == s1_u]
                if arr1 is not None:
                    sd = sd_ord[sub_r]
                    ind_rep_30d[sub_r] = (np.searchsorted(arr1, sd, side="right") - np.searchsorted(arr1, sd - 30, side="left")).astype(np.float32)
                else:
                    ind_rep_30d[sub_r] = 0.0
        else:
            sd = sd_ord[r_idx]
            ind_rep_30d[r_idx] = (np.searchsorted(arr, sd, side="right") - np.searchsorted(arr, sd - 30, side="left")).astype(np.float32)
    del ir, ir_by_nm, ir_arr
    # 3. ZSXQ PIT features (>= 2025-02-13; NaN before 2025-02-13 except risk_5d=0)
    zsxq_cnt30 = np.full(M, np.nan, dtype=np.float32)
    zsxq_gap = np.full(M, np.nan, dtype=np.float32)
    zsxq_90 = np.full(M, np.nan, dtype=np.float32)
    zsxq_risk_5d = np.zeros(M, dtype=np.int16)
    m_zwin = dates >= "2025-02-13"
    if m_zwin.any():
        zsxq_cnt30[m_zwin] = 0.0
        zsxq_gap[m_zwin] = 9999.0
        zsxq_90[m_zwin] = 0.0
        z_df = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet",
                               columns=["eod_trade_date", "pit_listed_tickers", "n_pit_tickers", "is_empty_or_ad"])
        z_df = z_df[(~z_df["is_empty_or_ad"].fillna(False)) & z_df["eod_trade_date"].notna() & (z_df["n_pit_tickers"] >= 1)].copy()
        z_df["eod"] = z_df["eod_trade_date"].astype(str).str[:10]
        z_df = z_df[z_df["eod"] <= cutoff]
        z_ords = {d: int(_to_days([d])[0]) for d in z_df["eod"].unique()}
        z_any: dict[str, list[int]] = defaultdict(list)
        for eod, tks in zip(z_df["eod"], z_df["pit_listed_tickers"].astype(str)):
            do = z_ords[eod]
            for c in tks.split(","):
                cs = c.strip().zfill(6)
                if cs:
                    z_any[cs].append(do)
        del z_df
        z_by_c = {cs: np.sort(np.asarray(v, dtype=np.int32)) for cs, v in z_any.items()}
        for cs, r_idx in by_c.items():
            r_z = r_idx[dates[r_idx] >= "2025-02-13"]
            arr = z_by_c.get(cs)
            if len(r_z) and arr is not None:
                sd = sd_ord[r_z]
                ix = np.searchsorted(arr, sd, side="right")
                ok = ix > 0
                zsxq_cnt30[r_z] = (ix - np.searchsorted(arr, sd - 30, side="left")).astype(np.float32)
                zsxq_gap[r_z[ok]] = np.minimum(9999, sd[ok] - arr[ix[ok] - 1]).astype(np.float32)

        ev_p = ROOT / "sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
        ze = pd.read_parquet(ev_p, columns=["date", "tickers", "pit_ok"], filters=[("date", "<=", cutoff)])
        ze = ze[ze["pit_ok"].fillna(False) & (ze["tickers"].astype(str).str.len() > 0)]
        ze_ords = {d: int(_to_days([d])[0]) for d in ze["date"].astype(str).str[:10].unique()}
        ze_map: dict[str, list[int]] = defaultdict(list)
        for ds_v, tks in zip(ze["date"].astype(str).str[:10], ze["tickers"].astype(str)):
            di = ze_ords[ds_v]
            for tk in tks.split(","):
                tk = tk.strip()[:6]
                if len(tk) == 6 and tk.isdigit():
                    ze_map[tk].append(di)
        del ze
        for cs, r_idx in by_c.items():
            r_z = r_idx[dates[r_idx] >= "2025-02-13"]
            v_arr = ze_map.get(cs)
            if len(r_z) and v_arr:
                arr = np.sort(np.asarray(v_arr, dtype=np.int32))
                sd = sd_ord[r_z]
                zsxq_90[r_z] = (np.searchsorted(arr, sd, side="right") - np.searchsorted(arr, sd - 90, side="right")).astype(np.float32)

        zsp = pd.read_parquet(FS_DIR / "zsxq_stock_pit_features.parquet",
                              columns=["trade_date", "code6", "eod_avail_flag", "risk_alert_5d_cnt"],
                              filters=[("trade_date", "<=", cutoff)])
        zsp = zsp[zsp["eod_avail_flag"] == 1].copy()
        zsp["date"] = zsp["trade_date"].astype(str).str[:10]
        zsp["code6"] = zsp["code6"].astype(str).str.zfill(6)
        idx_z = np.flatnonzero(m_zwin)
        mz = pd.DataFrame({"date": dates[idx_z], "code6": c6s[idx_z]}).merge(zsp.drop_duplicates(["date", "code6"]), on=["date", "code6"], how="left")
        zsxq_risk_5d[idx_z] = pd.to_numeric(mz["risk_alert_5d_cnt"], errors="coerce").fillna(0).to_numpy(np.int16)
        del zsp, mz

    # 4. Flash/IR industry heat (SW2, flash_avail_flag == 1, NaN when missing / after 2026-11-11)
    fl = pd.read_parquet(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet",
                         columns=["trade_date", "theme_layer", "theme_name", "flash_avail_flag", "heat_z_60d"],
                         filters=[("trade_date", "<=", cutoff)])
    fl = fl[(fl["theme_layer"] == "SW2") & (fl["flash_avail_flag"] == 1)].copy()
    fl["date"] = fl["trade_date"].astype(str).str[:10]
    fl["sw2"] = fl["theme_name"].astype(str)
    mf = pd.DataFrame({"date": dates, "sw2": sw2_arr}).merge(fl[["date", "sw2", "heat_z_60d"]].drop_duplicates(["date", "sw2"]), on=["date", "sw2"], how="left")
    flash_ir_heat_sw2 = pd.to_numeric(mf["heat_z_60d"], errors="coerce").to_numpy(np.float32)
    del fl, mf
    return {
        "brok_cnt_90d": brok_cnt90, "brok_orgs_90d": brok_orgs90, "brok_gap": brok_gap,
        "ind_rep_30d": ind_rep_30d, "zsxq_cnt30": zsxq_cnt30, "zsxq_gap": zsxq_gap,
        "zsxq_risk_5d": zsxq_risk_5d, "zsxq_90": zsxq_90, "flash_ir_heat_sw2": flash_ir_heat_sw2,
    }

def build_dim6_policy_and_dim7_us(
    px: dict[str, Any], mkt: dict[str, np.ndarray], sig_ti: np.ndarray, c6s: np.ndarray,
    sw2_arr: np.ndarray, r20_row: np.ndarray, r60_row: np.ndarray, cutoff: str,
) -> dict[str, np.ndarray]:
    """Compute strictly PIT Dim 6 Policy/Macro & Dim 7 US Cross-Market features."""
    from _w8_policy_us_lib import POL_SW2_MAP, load_strict_policy_ctx  # noqa: E402
    import us_chain_split_lib as ulib  # noqa: E402

    cal, T = px["dates"], int(px["T"])
    pol = load_strict_policy_ctx(cal, cutoff)
    c3_dd60_t = mkt["c3_dd60_t"]
    pol_macro_shock_t = ((pol["rescue_5d"] + 0.5 * pol["liq_5d"] + 0.8 * pol["top_auth_5d"]) * np.maximum(0.0, -c3_dd60_t)).astype(np.float32)

    u_sw2 = np.unique(sw2_arr)
    sw2_doms = {s2: [d for d, tup in POL_SW2_MAP.items() if s2 in tup] for s2 in u_sw2}
    sw2_to_ui = {str(s2): idx for idx, s2 in enumerate(u_sw2)}
    pol_dom_mat = np.zeros((T, len(u_sw2)), dtype=np.float32)
    for s2, ui in sw2_to_ui.items():
        for dom in sw2_doms[s2]:
            pol_dom_mat[:, ui] += pol["dom_5d"][dom]
    ui_row = np.array([sw2_to_ui[str(s)] for s in sw2_arr], dtype=np.int32)

    us_ctx = ulib.load_us_chain_ctx_pit(cal, cutoff, ulib.V1_CHAINS)
    sw2_to_ucid = {str(s2): int(ulib.map_v1(str(s2))) for s2 in u_sw2}
    us_cid = np.array([sw2_to_ucid[str(s)] for s in sw2_arr], dtype=np.int8)
    v_us = us_cid >= 0
    uc_safe = np.maximum(us_cid, 0)
    us_r1 = np.where(v_us, np.nan_to_num(us_ctx["r1"][sig_ti, uc_safe], nan=0.0), 0.0).astype(np.float32)
    us_r20 = np.where(v_us, np.nan_to_num(us_ctx["r20"][sig_ti, uc_safe], nan=0.0), 0.0).astype(np.float32)
    us_r60 = np.where(v_us, np.nan_to_num(us_ctx["r60"][sig_ti, uc_safe], nan=0.0), 0.0).astype(np.float32)
    us_ex20 = np.where(v_us, np.nan_to_num(us_ctx["ex20"][sig_ti, uc_safe], nan=0.0), 0.0).astype(np.float32)

    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "chain"])
    ov_set = set(tm.loc[tm["chain"] == "海外链", "code6"].astype(str).str.zfill(6))
    is_overseas = np.array([1 if c in ov_set else 0 for c in c6s], dtype=np.int8)

    return {
        "pol_macro_shock": pol_macro_shock_t[sig_ti],
        "pol_liq_5d": pol["liq_5d"][sig_ti].astype(np.float32),
        "pol_rescue_10d": pol["rescue_10d"][sig_ti].astype(np.float32),
        "pol_dom_5d": pol_dom_mat[sig_ti, ui_row],
        "pol_crack_5d": pol["crack_5d"][sig_ti].astype(np.float32),
        "c3_dd60": mkt["c3_dd60"], "c3_dd120": mkt["c3_dd120"],
        "ew_dd20": mkt["ew_dd20"], "ew_r5": mkt["ew_r5"],
        "mkt_zt20_cnt": mkt["mkt_zt20_cnt"], "mkt_up_ratio": mkt["mkt_up_ratio"],
        "mkt_amt_ratio": mkt["mkt_amt_ratio"], "reg_dual": mkt["reg_dual"],
        "us_cid": us_cid, "us_r1": us_r1, "us_r20": us_r20,
        "us_scissor_20d": np.where(v_us, us_r20 - r20_row, 0.0).astype(np.float32),
        "us_scissor_60d": np.where(v_us, us_r60 - r60_row, 0.0).astype(np.float32),
        "us_chain_ex20": us_ex20, "is_overseas": is_overseas,
    }

def build_dim8_safety_and_l48(
    px: dict[str, Any], dates: np.ndarray, c6s: np.ndarray, sw1_arr: np.ndarray,
    sig_ti: np.ndarray, jj: np.ndarray, brk_180d: np.ndarray, real_turn_20d: np.ndarray,
    cutoff: str, is_sanity_1208: bool = False,
) -> dict[str, np.ndarray]:
    """Compute Dim 8 Safety / Execution gates & exact L4.8_S5_HNVETO_NOBT benchmark columns."""
    T, M = int(px["T"]), len(sig_ti)
    cal = px["dates"]
    ent_t = sig_ti + 1
    in_b = ent_t < T
    et_s = np.minimum(ent_t, T - 1)
    ao_e = px["ao"][et_s, jj].astype(np.float64)
    pac_e = px["pac"][et_s, jj].astype(np.float64)
    buyable_t1o = (in_b & px["ht"][et_s, jj] & px["buyable_open"][et_s, jj] & np.isfinite(ao_e) & (ao_e > 0)).astype(np.int8)
    t1_open_gap_pct = np.where(in_b & np.isfinite(ao_e) & (ao_e > 0) & np.isfinite(pac_e) & (pac_e > 0), np.round((ao_e / pac_e - 1.0) * 100.0, 2), 0.0).astype(np.float32)

    # Strictly < T+1 09:25 CNINFO toxic notices
    req_c6 = set(c6s.tolist())
    con = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    tx = pd.read_sql_query(
        "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE trade_date_avail <= ? "
        "AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')",
        con, params=(cutoff,),
    )
    con.close()
    tx["c6"] = tx["sec_code"].astype(str).str[:6].str.zfill(6)
    tx = tx[tx["c6"].isin(req_c6) & tx["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
    tx["pub_dt"], tx["pub_hm"] = tx["pub_datetime_cst"].astype(str).str[:10], tx["pub_datetime_cst"].astype(str).str[11:16]
    tx["eff"] = np.where(tx["pub_hm"] <= "09:25", tx["pub_dt"], pd.to_datetime(tx["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    tx["eff_d"] = _to_days(tx["eff"])
    tx_by_c = {c: np.sort(g["eff_d"].to_numpy(np.int32)) for c, g in tx.groupby("c6", sort=False)}
    del tx
    next_td_fallback = (pd.Timestamp(cutoff) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    t1_dates = np.where(ent_t < T, cal[et_s], next_td_fallback)
    t1_ord = _to_days(t1_dates)
    tox_90d_t1 = np.zeros(M, dtype=np.int8)
    by_c = {str(c): idxs.to_numpy(np.int32) for c, idxs in pd.Series(np.arange(M, dtype=np.int32)).groupby(pd.Series(c6s), sort=False)}
    for cs, r_idx in by_c.items():
        ev = tx_by_c.get(cs)
        if ev is not None:
            tq = t1_ord[r_idx]
            tox_90d_t1[r_idx] = (np.searchsorted(ev, tq, side="right") > np.searchsorted(ev, tq - 90, side="right")).astype(np.int8)

    sc_l48 = np.full(M, -1e9, dtype=np.float32)
    br_l48 = np.full(M, "NONE", dtype=object)
    tr_l48 = np.zeros(M, dtype=np.int32)
    hd_l48 = np.zeros(M, dtype=np.int16)
    tie_l48 = (brk_180d - 0.05 * real_turn_20d).astype(np.float32)
    rot_cons_veto_l48 = pd.Series(sw1_arr).isin(CONS_SW1_L47).to_numpy(np.int8)

    if not is_sanity_1208:
        import run_block1_l47_joint as rb1  # noqa: E402
        import l47_common as c2  # noqa: E402
        import stage2_schemes as s2s  # noqa: E402
        import step2_stage2_merged_l47 as s2m  # noqa: E402
        import attention_pit_lib as apl2  # noqa: E402
        (_, _, _), (f5a_ctx, _, _) = rb1.build_f5a_pair(c2.VLT_HI, "full")
        df_f = f5a_ctx["b"]["df"]
        sc0_f, tr0_f, br0_f, hd0_f, bun_f = s2m._load_bun(L47_ATT1 / "_cache/attn_full.npz")
        assert len(df_f) == len(sc0_f)
        sc48 = s2s.apply_stage2_scheme("S5_BRANCH_ABCDE_C", sc0_f, br0_f, bun_f, p_hot=0.0)
        m_pb = (br0_f == "PB") & (sc48 >= 95.0)
        idx_pb = np.flatnonzero(m_pb).astype(np.int32)
        if len(idx_pb):
            ds_f, c6_f = df_f["date"].astype(str).to_numpy(), df_f["code6"].astype(str).str.zfill(6).to_numpy()
            hn = apl2.attach_holder_num_pit(ds_f, c6_f, idx_pb, c2.VLT_HI)
            no_ipo = (hn["hn_pre_num"][idx_pb] >= 100.0) & (df_f["listed_days"].to_numpy(np.float32)[idx_pb] >= 120.0)
            veto = no_ipo & np.isfinite(hn["hn_chg_pct"][idx_pb]) & (hn["hn_chg_pct"][idx_pb] >= 10.0)
            sc48[idx_pb[veto]] = -1e9
        el = sc48 > -1e8
        l48_df = pd.DataFrame({
            "date": df_f["date"].astype(str).to_numpy()[el],
            "code6": df_f["code6"].astype(str).str.zfill(6).to_numpy()[el],
            "sc": sc48[el].astype(np.float32), "br": br0_f[el].astype(object),
            "tr": tr0_f[el].astype(np.int32), "hd": hd0_f[el].astype(np.int16),
            "tie": np.nan_to_num(f5a_ctx["b"]["feat"]["tie_ortho"][el], nan=0.0).astype(np.float32),
        })
        m_df = pd.DataFrame({"date": dates, "code6": c6s}).merge(l48_df.drop_duplicates(["date", "code6"]), on=["date", "code6"], how="left")
        hit = m_df["sc"].notna().to_numpy()
        assert int((sc48 >= 95.0).sum()) == int((m_df["sc"].fillna(-1e9) >= 95.0).sum()), "L4.8 >= 95 row loss!"
        sc_l48[hit] = m_df.loc[hit, "sc"].to_numpy(np.float32)
        br_l48[hit] = m_df.loc[hit, "br"].to_numpy(object)
        tr_l48[hit] = m_df.loc[hit, "tr"].to_numpy(np.int32)
        hd_l48[hit] = m_df.loc[hit, "hd"].to_numpy(np.int16)
        tie_l48[hit] = m_df.loc[hit, "tie"].to_numpy(np.float32)
        del f5a_ctx, df_f, bun_f, l48_df, m_df
        gc.collect()
    return {
        "buyable_t1o": buyable_t1o, "t1_open_gap_pct": t1_open_gap_pct, "tox_90d_t1_0925": tox_90d_t1,
        "sc_l48": sc_l48, "br_l48": br_l48, "tr_l48": tr_l48, "hd_l48": hd_l48,
        "tie_l48": tie_l48, "rot_cons_veto_l48": rot_cons_veto_l48,
    }

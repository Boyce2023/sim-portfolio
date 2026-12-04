#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7b_data_builder.py — Low-RSS (<=1300 MB) Full First-Board extractor + ZT snapshot + T+1/T+2 & Fwd paths."""
from __future__ import annotations

import gc
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _w7b_common import FWD_H, RES_CACHE, STOCK_PQ, load_c300_aligned, rss_mb

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _r_mean(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def _r_sum(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return (cs[hi] - cs[lo]).astype(np.float32)


def _r_ext(x: np.ndarray, w: int, is_max: bool = True) -> np.ndarray:
    s = pd.Series(x).rolling(w, min_periods=1)
    return (s.max() if is_max else s.min()).to_numpy(np.float32)


def build_subproc1a(cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build FULL first-board candidates (no ml_ok pre-drop!), ZT snapshot across all streaks, and Fwd paths."""
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    cal = [str(d) for d in npz["cal"] if str(d) <= cutoff]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    codes = [str(c).zfill(6) for c in npz["codes"]]
    N = len(codes)
    c2j = {c: j for j, c in enumerate(codes)}
    sub_ids = [str(x) for x in npz["sub_ids"]]
    sub_mask = npz["sub_mask"][:T].astype(np.uint64)
    stock_sw2 = npz["stock_sw2"][:T].astype(np.int16)
    sw2_list = [str(x) for x in npz["sw2_list"]]
    del npz

    ao = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    pac = np.full((T, N), np.nan, dtype=np.float32)
    amt = np.zeros((T, N), dtype=np.float32)
    ret = np.zeros((T, N), dtype=np.float32)
    turn = np.zeros((T, N), dtype=np.float32)
    rfmv = np.full((T, N), np.nan, dtype=np.float32)
    inst_net = np.zeros((T, N), dtype=np.float32)
    yz_net = np.zeros((T, N), dtype=np.float32)
    lasa_pct = np.zeros((T, N), dtype=np.float32)
    ht = np.zeros((T, N), dtype=bool)
    is_st = np.zeros((T, N), dtype=bool)
    is_zt = np.zeros((T, N), dtype=bool)
    is_yizi = np.zeros((T, N), dtype=bool)
    is_dt = np.zeros((T, N), dtype=bool)
    is_locked_dt = np.zeros((T, N), dtype=bool)
    zt_touch = np.zeros((T, N), dtype=bool)
    red_day = np.zeros((T, N), dtype=bool)
    cand_mask = np.zeros((T, N), dtype=bool)
    zt_rows_list: list[pd.DataFrame] = []

    stream_cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "float_mv_yi", "ret", "is_zt", "is_yizi", "is_dt", "streak", "halt_10d", "tox_90d",
        "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_lasa_buy_pct", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    ]
    pf = pq.ParquetFile(STOCK_PQ)
    for bi, batch in enumerate(pf.iter_batches(batch_size=120_000, columns=stream_cols)):
        b = batch.to_pandas()
        del batch
        b = b[(b["date"] <= cutoff) & b["mkt"].isin(["SH10", "SZ10", "20cm"])]
        if b.empty:
            continue
        ti = b["date"].map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if not ok.any():
            continue
        b = b.loc[ok]
        ti, jj = ti[ok], jj[ok]
        qfq = np.where(b["qfq_factor"].to_numpy(np.float32) > 0, b["qfq_factor"].to_numpy(np.float32), 1.0)
        op_r, hi_r, lo_r, cl_r = b["open"].to_numpy(np.float32), b["high"].to_numpy(np.float32), b["low"].to_numpy(np.float32), b["close"].to_numpy(np.float32)
        pc_r, ac_v = b["pre_close"].to_numpy(np.float32), b["adj_close"].to_numpy(np.float32)
        st_v, zt_v, yz_v, dt_v = b["is_st"].to_numpy(bool), b["is_zt"].to_numpy(bool), b["is_yizi"].to_numpy(bool), b["is_dt"].to_numpy(bool)
        mkt_v = b["mkt"].to_numpy()
        amt_v = np.nan_to_num(b["amt_yi"].to_numpy(np.float32), nan=0.0)
        rfm_v = np.where(np.isfinite(b["real_free_mcap_yi"].to_numpy(np.float32)), b["real_free_mcap_yi"].to_numpy(np.float32), b["float_mv_yi"].to_numpy(np.float32))
        ok_p = np.isfinite(op_r) & (op_r > 0) & np.isfinite(cl_r) & (cl_r > 0) & np.isfinite(ac_v) & (ac_v > 0)
        ht[ti[ok_p], jj[ok_p]] = True
        ao[ti, jj], ah[ti, jj], al[ti, jj], ac[ti, jj], pac[ti, jj] = op_r / qfq, hi_r / qfq, lo_r / qfq, ac_v, pc_r / qfq
        amt[ti, jj], ret[ti, jj], turn[ti, jj] = amt_v, np.nan_to_num(b["ret"].to_numpy(np.float32), nan=0.0), np.nan_to_num(b["turn_pct"].to_numpy(np.float32), nan=0.0)
        rfmv[ti, jj] = rfm_v
        inst_net[ti, jj] = np.nan_to_num(b["lhb_inst_net_yi"].to_numpy(np.float32), nan=0.0)
        yz_net[ti, jj] = np.nan_to_num(b["lhb_youzi_net_yi"].to_numpy(np.float32), nan=0.0)
        lasa_pct[ti, jj] = np.nan_to_num(b["lhb_lasa_buy_pct"].to_numpy(np.float32), nan=0.0)
        is_st[ti, jj], is_zt[ti, jj], is_yizi[ti, jj], is_dt[ti, jj] = st_v, zt_v, yz_v, dt_v
        lim_v = np.where(mkt_v == "20cm", 0.20, np.where(st_v, 0.05, 0.10)).astype(np.float32)
        zt_touch[ti, jj] = (hi_r >= np.round(pc_r * (1.0 + lim_v) + 1e-9, 2) - 1e-4) & (~zt_v)
        is_locked_dt[ti, jj] = dt_v & (hi_r <= np.round(pc_r * (1.0 - lim_v) + 1e-9, 2) + 0.005)
        red_day[ti, jj] = cl_r > op_r

        # Save compact snapshot of ALL non-ST ZT stocks (all streaks!) for intra-theme leadership ranking
        m_zt_snap = zt_v & (~st_v) & (b["date"].to_numpy() >= "2021-01-04") & ok_p
        if m_zt_snap.any():
            zt_rows_list.append(pd.DataFrame({
                "sig_date": b["date"].to_numpy()[m_zt_snap],
                "sig_ti": ti[m_zt_snap],
                "j": jj[m_zt_snap],
                "code6": b["code6"].to_numpy()[m_zt_snap],
                "is_20cm": (mkt_v[m_zt_snap] == "20cm").astype(np.int8),
                "is_yizi": yz_v[m_zt_snap].astype(np.int8),
                "streak": b["streak"].to_numpy(np.int16)[m_zt_snap],
                "amt_yi": amt_v[m_zt_snap],
                "rfmv_yi": np.maximum(rfm_v[m_zt_snap], 1.0),
                "seal_ratio": np.nan_to_num(b["seal_ratio"].to_numpy(np.float32)[m_zt_snap], nan=0.0),
                "first_seal_hhmm": np.nan_to_num(b["first_seal_hhmm"].to_numpy(np.float32)[m_zt_snap], nan=1500.0),
                "reopen_cnt": np.nan_to_num(b["reopen_cnt"].to_numpy(np.float32)[m_zt_snap], nan=0.0),
                "sub_mask_u64": sub_mask[ti[m_zt_snap], jj[m_zt_snap]],
                "sw2_id": stock_sw2[ti[m_zt_snap], jj[m_zt_snap]],
            }))

        # Full clean first-board candidates (NO ml_ok pre-drop! Relative liquidity applied below)
        m_fb = (
            zt_v & (b["streak"].to_numpy(np.int16) == 1) & (~st_v)
            & (~b["tox_90d"].to_numpy(bool)) & (b["halt_10d"].to_numpy(np.int16) == 0)
            & (b["listed_days"].to_numpy(np.int32) >= 20) & (cl_r >= 1.5)
            & (b["date"].to_numpy() >= "2021-03-01") & (ti < T - 1) & ok_p
        )
        if m_fb.any():
            cand_mask[ti[m_fb], jj[m_fb]] = True
        if bi % 8 == 7:
            pa.default_memory_pool().release_unused()
    pa.default_memory_pool().release_unused()
    gc.collect()

    zt_snap_df = pd.concat(zt_rows_list, ignore_index=True) if zt_rows_list else pd.DataFrame()
    del zt_rows_list

    is_20_col = np.array([c.startswith(("30", "688", "689")) for c in codes], dtype=bool)
    mkt_amt_yi = np.maximum(amt.sum(axis=1, dtype=np.float64), 100.0).astype(np.float32)

    # Filter cand_mask by relative liquidity (>= 0.15 bps of market turnover) instead of fixed yuan!
    c_ti0, c_jj0 = np.nonzero(cand_mask)
    rel_liq_bps = (amt[c_ti0, c_jj0] / mkt_amt_yi[c_ti0]) * 1e4
    drop_ill = rel_liq_bps < 0.15
    if drop_ill.any():
        cand_mask[c_ti0[drop_ill], c_jj0[drop_ill]] = False

    # Row-by-row market, relative beacon & SUB_THEME open-gap matrices
    K_sub = len(sub_ids)
    bits = np.uint64(1) << np.arange(K_sub, dtype=np.uint64)
    bcn_1d_mkt, bcn_1d_mcap, bcn_1d_net, thm_1d_net = [np.zeros((T, K_sub), dtype=np.float32) for _ in range(4)]
    sub_op_m = np.zeros((T, K_sub), dtype=np.float32)
    mkt_op_m, mkt_zt, mkt_dt, mkt_yz, mkt_zt20, mkt_up, mkt_yz0925 = [np.zeros(T, dtype=np.float32) for _ in range(7)]

    for t in range(T):
        tr = ht[t] & (~is_st[t])
        op_t = np.where(tr & (pac[t] > 0), ao[t] / pac[t] - 1.0, np.nan)
        ok_o = tr & np.isfinite(op_t)
        mkt_op_m[t] = float(np.nanmean(op_t[ok_o])) if ok_o.any() else 0.0
        idx_o = np.flatnonzero(ok_o)
        if len(idx_o):
            bm_o = (sub_mask[t, idx_o, None] & bits[None, :]) != 0
            cnt_s = bm_o.sum(axis=0)
            sub_op_m[t] = np.where(cnt_s > 0, (bm_o * op_t[idx_o, None]).sum(axis=0) / np.maximum(cnt_s, 1), mkt_op_m[t])
        mkt_zt[t] = float(np.sum(is_zt[t] & tr))
        mkt_dt[t] = float(np.sum(is_dt[t] & tr))
        mkt_yz[t] = float(np.sum(is_yizi[t] & tr))
        mkt_yz0925[t] = float(np.sum(is_yizi[t] & tr))
        mkt_zt20[t] = float(np.sum(is_zt[t] & tr & is_20_col))
        mkt_up[t] = float(np.mean(ret[t, tr] > 0)) if tr.any() else 0.5
        idx = np.flatnonzero(tr & (inst_net[t] != 0.0))
        if len(idx):
            bm = (sub_mask[t, idx, None] & bits[None, :]) != 0
            net_bps = (inst_net[t, idx] / mkt_amt_yi[t]) * 1e4
            net_mcap = inst_net[t, idx] / np.maximum(rfmv[t, idx], 5.0)
            i20z = is_20_col[idx] & is_zt[t, idx]
            bcn_1d_mkt[t] = (bm * (i20z & (net_bps >= 0.45))[:, None]).sum(axis=0)
            bcn_1d_mcap[t] = (bm * (i20z & (net_mcap >= 0.005))[:, None]).sum(axis=0)
            bcn_1d_net[t] = (bm * np.where(i20z, net_bps, 0.0)[:, None]).sum(axis=0)
            thm_1d_net[t] = (bm * net_bps[:, None]).sum(axis=0)

    bcn_rel_mkt_2d, bcn_rel_mcap_2d = bcn_1d_mkt.copy(), bcn_1d_mcap.copy()
    bcn_rel_net_mkt_bps, thm_inst_rel_mkt_bps = bcn_1d_net.copy(), thm_1d_net.copy()
    bcn_rel_mkt_2d[1:] += bcn_1d_mkt[:-1]
    bcn_rel_mcap_2d[1:] += bcn_1d_mcap[:-1]
    bcn_rel_net_mkt_bps[1:] += bcn_1d_net[:-1]
    thm_inst_rel_mkt_bps[1:] += thm_1d_net[:-1]
    del bcn_1d_mkt, bcn_1d_mcap, bcn_1d_net, thm_1d_net, sub_mask

    cand_ti, cand_jj = np.nonzero(cand_mask)
    cand_ti, cand_jj = cand_ti.astype(np.int32), cand_jj.astype(np.int32)
    M = len(cand_ti)
    by_j: dict[int, list[int]] = {}
    for row_i, jv in enumerate(cand_jj):
        by_j.setdefault(int(jv), []).append(row_i)

    roll_cols = {
        "prev_ret": np.zeros(M, dtype=np.float32), "prev2_ret": np.zeros(M, dtype=np.float32),
        "prev_amt_yi": np.zeros(M, dtype=np.float32), "prev_turn": np.zeros(M, dtype=np.float32),
        "prev_is_dt": np.zeros(M, dtype=np.int8), "prev_amp_pct": np.zeros(M, dtype=np.float32),
        "prev_clv": np.zeros(M, dtype=np.float32), "dist_ma10": np.zeros(M, dtype=np.float32),
        "ma5_gt_ma10": np.zeros(M, dtype=np.int8), "ma10_gt_ma20": np.zeros(M, dtype=np.int8),
        "ma20_gt_ma60": np.zeros(M, dtype=np.int8), "ma_bull_align": np.zeros(M, dtype=np.int8),
        "ma20_slope_5d": np.zeros(M, dtype=np.float32), "ma60_slope_5d": np.zeros(M, dtype=np.float32),
        "pos_20d_box": np.zeros(M, dtype=np.float32), "pos_60d_box": np.zeros(M, dtype=np.float32),
        "pos_120d_box": np.zeros(M, dtype=np.float32), "prev_pos_60d_box": np.zeros(M, dtype=np.float32),
        "dd_from_60d_high": np.zeros(M, dtype=np.float32), "amp_20d_box": np.zeros(M, dtype=np.float32),
        "amp_60d_box": np.zeros(M, dtype=np.float32), "breakout_60d_high": np.zeros(M, dtype=np.int8),
        "zt_cnt_5d": np.zeros(M, dtype=np.int16), "zt_cnt_120d": np.zeros(M, dtype=np.int16),
        "broken_zt_20d": np.zeros(M, dtype=np.int16), "broken_zt_60d": np.zeros(M, dtype=np.int16),
        "up_days_5d": np.zeros(M, dtype=np.int16), "red_days_5d": np.zeros(M, dtype=np.int16),
        "amt_3d_mean": np.zeros(M, dtype=np.float32), "days_since_prev_zt": np.full(M, 999, dtype=np.int16),
        "lhb_inst_3d_sum": np.zeros(M, dtype=np.float32), "lhb_inst_10d_sum": np.zeros(M, dtype=np.float32),
        "lhb_youzi_3d_sum": np.zeros(M, dtype=np.float32), "lhb_lasa_5d_max": np.zeros(M, dtype=np.float32),
    }
    lag_mat = np.full((M, 9), np.nan, dtype=np.float32)

    for jv, r_idxs in by_j.items():
        tr_t = np.flatnonzero(ht[:, jv])
        pos_map = np.full(T, -1, dtype=np.int32)
        pos_map[tr_t] = np.arange(len(tr_t), dtype=np.int32)
        ac_s, ah_s, al_s, pac_s = ac[tr_t, jv], ah[tr_t, jv], al[tr_t, jv], pac[tr_t, jv]
        amt_s, ret_s, turn_s = amt[tr_t, jv], ret[tr_t, jv], turn[tr_t, jv]
        zt_s, dt_s = is_zt[tr_t, jv].astype(np.float32), is_dt[tr_t, jv].astype(np.int8)
        zt_tch, red_s = zt_touch[tr_t, jv].astype(np.float32), red_day[tr_t, jv].astype(np.float32)
        inst_s, yz_s, lasa_s = inst_net[tr_t, jv], yz_net[tr_t, jv], lasa_pct[tr_t, jv]
        ma5, ma10, ma20, ma60 = _r_mean(ac_s, 5), _r_mean(ac_s, 10), _r_mean(ac_s, 20), _r_mean(ac_s, 60)
        hi20, lo20 = _r_ext(ah_s, 20, True), _r_ext(al_s, 20, False)
        hi60, lo60 = _r_ext(ah_s, 60, True), _r_ext(al_s, 60, False)
        hi120, lo120 = _r_ext(ah_s, 120, True), _r_ext(al_s, 120, False)
        zt5, zt120 = _r_sum(zt_s, 5), _r_sum(zt_s, 120)
        bzt20, bzt60 = _r_sum(zt_tch, 20), _r_sum(zt_tch, 60)
        up5, rd5 = _r_sum((ret_s > 0).astype(np.float32), 5), _r_sum(red_s, 5)
        amt3 = _r_mean(amt_s, 3)
        i3, i10, y3, l5 = _r_sum(inst_s, 3), _r_sum(inst_s, 10), _r_sum(yz_s, 3), _r_ext(lasa_s, 5, True)
        for ri in r_idxs:
            tv = int(cand_ti[ri])
            p = int(pos_map[tv])
            if p < 0:
                continue
            for l_i in range(1, 10):
                if p - l_i >= 0:
                    lag_mat[ri, l_i - 1] = ac_s[p - l_i]
            if p >= 1:
                roll_cols["prev_ret"][ri], roll_cols["prev_amt_yi"][ri], roll_cols["prev_turn"][ri] = ret_s[p - 1], amt_s[p - 1], turn_s[p - 1]
                roll_cols["prev_is_dt"][ri] = dt_s[p - 1]
                roll_cols["prev_amp_pct"][ri] = (ah_s[p - 1] - al_s[p - 1]) / max(pac_s[p - 1], 1e-4)
                roll_cols["prev_clv"][ri] = (2.0 * ac_s[p - 1] - ah_s[p - 1] - al_s[p - 1]) / max(ah_s[p - 1] - al_s[p - 1], 1e-4)
                roll_cols["prev_pos_60d_box"][ri] = (ac_s[p - 1] - lo60[p]) / max(hi60[p] - lo60[p], 1e-4)
                roll_cols["breakout_60d_high"][ri] = int(ac_s[p] >= hi60[p - 1] * 0.995)
            if p >= 2:
                roll_cols["prev2_ret"][ri] = ret_s[p - 2]
            roll_cols["dist_ma10"][ri] = ac_s[p] / max(ma10[p], 1e-4) - 1.0
            roll_cols["ma5_gt_ma10"][ri], roll_cols["ma10_gt_ma20"][ri], roll_cols["ma20_gt_ma60"][ri] = int(ma5[p] > ma10[p]), int(ma10[p] > ma20[p]), int(ma20[p] > ma60[p])
            roll_cols["ma_bull_align"][ri] = int((ma5[p] > ma10[p]) and (ma10[p] > ma20[p]) and (ma20[p] > ma60[p]))
            if p >= 5:
                roll_cols["ma20_slope_5d"][ri], roll_cols["ma60_slope_5d"][ri] = ma20[p] / max(ma20[p - 5], 1e-4) - 1.0, ma60[p] / max(ma60[p - 5], 1e-4) - 1.0
            roll_cols["pos_20d_box"][ri] = (ac_s[p] - lo20[p]) / max(hi20[p] - lo20[p], 1e-4)
            roll_cols["pos_60d_box"][ri] = (ac_s[p] - lo60[p]) / max(hi60[p] - lo60[p], 1e-4)
            roll_cols["pos_120d_box"][ri] = (ac_s[p] - lo120[p]) / max(hi120[p] - lo120[p], 1e-4)
            roll_cols["dd_from_60d_high"][ri] = ac_s[p] / max(hi60[p], 1e-4) - 1.0
            roll_cols["amp_20d_box"][ri] = (hi20[p] - lo20[p]) / max(lo20[p], 1e-4)
            roll_cols["amp_60d_box"][ri] = (hi60[p] - lo60[p]) / max(lo60[p], 1e-4)
            roll_cols["zt_cnt_5d"][ri], roll_cols["zt_cnt_120d"][ri] = int(zt5[p]), int(zt120[p])
            roll_cols["broken_zt_20d"][ri], roll_cols["broken_zt_60d"][ri] = int(bzt20[p]), int(bzt60[p])
            roll_cols["up_days_5d"][ri], roll_cols["red_days_5d"][ri] = int(up5[p]), int(rd5[p])
            roll_cols["amt_3d_mean"][ri] = amt3[p]
            roll_cols["lhb_inst_3d_sum"][ri], roll_cols["lhb_inst_10d_sum"][ri] = i3[p], i10[p]
            roll_cols["lhb_youzi_3d_sum"][ri], roll_cols["lhb_lasa_5d_max"][ri] = y3[p], l5[p]
            prev_z = np.flatnonzero(zt_s[:p] > 0.5)
            if len(prev_z):
                roll_cols["days_since_prev_zt"][ri] = min(999, tv - int(tr_t[prev_z[-1]]))
    del inst_net, yz_net, lasa_pct, zt_touch, red_day, turn, rfmv
    gc.collect()

    for t in range(1, T):
        miss = ~np.isfinite(ac[t])
        ac[t, miss] = ac[t - 1, miss]

    cand_df = pd.DataFrame({
        "sig_date": np.array([cal[t] for t in cand_ti], dtype=object),
        "code6": np.array([codes[j] for j in cand_jj], dtype=object),
        "sig_ti": cand_ti, "j": cand_jj, **roll_cols,
    })
    cand_df["ticker"] = cand_df["code6"] + np.where(cand_df["code6"].str.startswith(("6",)), ".SH", ".SZ")

    t1_ti, t2_ti = np.minimum(cand_ti + 1, T - 1), np.minimum(cand_ti + 2, T - 1)

    def _lim_at(ti_a: np.ndarray) -> np.ndarray:
        return np.where(is_20_col[cand_jj], 0.20, np.where(is_st[ti_a, cand_jj], 0.05, 0.10)).astype(np.float32)

    def _buy_ok(ti_a: np.ndarray, lim_a: np.ndarray) -> np.ndarray:
        o_r = ao[ti_a, cand_jj] / np.maximum(pac[ti_a, cand_jj], 1e-4) - 1.0
        one_z = (np.abs(ah[ti_a, cand_jj] - al[ti_a, cand_jj]) <= np.maximum(ah[ti_a, cand_jj] * 1e-4, 1e-4)) & (o_r >= lim_a - 0.0025)
        return ht[ti_a, cand_jj] & (~is_st[ti_a, cand_jj]) & (~one_z) & (o_r < lim_a - 0.0025) & (o_r > -lim_a + 0.0025) & np.isfinite(ao[ti_a, cand_jj]) & (ao[ti_a, cand_jj] > 0)

    lim_t1, lim_t2 = _lim_at(t1_ti), _lim_at(t2_ti)
    cand_df["t1_date"] = [cal[x] for x in t1_ti]
    cand_df["t2_date"] = [cal[x] for x in t2_ti]
    cand_df["t1_buyable_open"] = _buy_ok(t1_ti, lim_t1) & (cand_ti + 1 < T)
    cand_df["t2_buyable_open"] = _buy_ok(t2_ti, lim_t2) & (cand_ti + 2 < T)

    ao_t1, ac_t0 = ao[t1_ti, cand_jj], ac[cand_ti, cand_jj]
    cand_df["t1_op_ret"] = np.where(ht[t1_ti, cand_jj] & (ac_t0 > 0), ao_t1 / ac_t0 - 1.0, np.nan).astype(np.float32)
    cand_df["t1_op_vs_lim"] = (cand_df["t1_op_ret"] / np.maximum(lim_t1, 0.05)).astype(np.float32)
    cand_df["t1_op_abs"] = np.abs(cand_df["t1_op_ret"]).astype(np.float32)

    ht_t1 = ht[t1_ti, cand_jj]
    ah_t1, al_t1, ac_t1 = ah[t1_ti, cand_jj], al[t1_ti, cand_jj], ac[t1_ti, cand_jj]
    cand_df["t1_eod_ok"] = ht_t1 & (~is_st[t1_ti, cand_jj]) & (~is_dt[t1_ti, cand_jj]) & (cand_ti + 2 < T)
    cand_df["t1_cl_ret"] = np.where(ht_t1 & (ac_t0 > 0), ac_t1 / ac_t0 - 1.0, 0.0).astype(np.float32)
    cand_df["t1_intraday_ret"] = np.where(ht_t1 & (ao_t1 > 0), ac_t1 / ao_t1 - 1.0, 0.0).astype(np.float32)
    cand_df["t1_clv"] = np.where(ht_t1, (2.0 * ac_t1 - ah_t1 - al_t1) / np.maximum(ah_t1 - al_t1, 1e-4), 0.0).astype(np.float32)
    cand_df["t1_amt_ratio_t0"] = (amt[t1_ti, cand_jj] / np.maximum(amt[cand_ti, cand_jj], 0.05)).astype(np.float32)
    cand_df["t1_is_zt"] = is_zt[t1_ti, cand_jj].astype(np.int8)
    cand_df["t2_op_ret"] = np.where(ht[t2_ti, cand_jj] & (ac_t1 > 0), ao[t2_ti, cand_jj] / ac_t1 - 1.0, np.nan).astype(np.float32)

    cand_df["t1_mkt_op_mean"] = mkt_op_m[t1_ti]
    cand_df["t1_mkt_yizi_0925"] = mkt_yz0925[t1_ti].astype(np.int16)
    cand_df["t1_op_vs_mkt"] = (cand_df["t1_op_ret"] - cand_df["t1_mkt_op_mean"]).astype(np.float32)

    c300 = load_c300_aligned(cal)
    c300_r20 = np.zeros(T, dtype=np.float32)
    if T > 20:
        c300_r20[20:] = (c300[20:] / np.maximum(c300[:-20], 1e-6) - 1.0).astype(np.float32)
    mkt_a_s = pd.Series(mkt_amt_yi)
    mkt_a20 = mkt_a_s.rolling(20, min_periods=5).mean().to_numpy(np.float32)
    cand_df["mkt_zt_cnt"] = mkt_zt[cand_ti].astype(np.int16)
    cand_df["mkt_dt_cnt"] = mkt_dt[cand_ti].astype(np.int16)
    cand_df["mkt_yz_cnt"] = mkt_yz[cand_ti].astype(np.int16)
    cand_df["mkt_zt20_cnt"] = mkt_zt20[cand_ti].astype(np.int16)
    cand_df["mkt_up_ratio"] = mkt_up[cand_ti]
    cand_df["mkt_amt_yi"] = mkt_amt_yi[cand_ti]
    cand_df["mkt_amt_surge_20d"] = (mkt_amt_yi[cand_ti] / np.maximum(mkt_a20[cand_ti], 100.0)).astype(np.float32)
    cand_df["c300_ret_20d"] = c300_r20[cand_ti]

    # T+1 market-wide open yizi count & open gap vector for ZT peers at T+1 09:25
    t1_op_all = {}
    t1_yz_all = {}
    zt_snap_df["t1_op_ret"] = np.nan
    zt_snap_df["t1_is_yizi_0925"] = np.int8(0)
    z_ti = zt_snap_df["sig_ti"].to_numpy(np.int32)
    z_jj = zt_snap_df["j"].to_numpy(np.int32)
    z_t1 = np.minimum(z_ti + 1, T - 1)
    z_ok = (z_ti + 1 < T) & ht[z_t1, z_jj] & (ac[z_ti, z_jj] > 0)
    z_op = np.where(z_ok, ao[z_t1, z_jj] / np.maximum(ac[z_ti, z_jj], 1e-4) - 1.0, np.nan).astype(np.float32)
    z_lim = np.where(zt_snap_df["is_20cm"].to_numpy() == 1, 0.20, 0.10).astype(np.float32)
    z_yz = z_ok & (np.abs(ah[z_t1, z_jj] - al[z_t1, z_jj]) <= np.maximum(ah[z_t1, z_jj] * 1e-4, 1e-4)) & (z_op >= z_lim - 0.0025)
    zt_snap_df["t1_op_ret"] = z_op
    zt_snap_df["t1_is_yizi_0925"] = z_yz.astype(np.int8)

    np.savez_compressed(
        f"/tmp/w7b_bcn_{tag}.npz",
        bcn_rel_mkt_2d=bcn_rel_mkt_2d, bcn_rel_mcap_2d=bcn_rel_mcap_2d,
        bcn_rel_net_mkt_bps=bcn_rel_net_mkt_bps, thm_inst_rel_mkt_bps=thm_inst_rel_mkt_bps,
        sub_op_m=sub_op_m,
    )

    fwd_d: dict[str, Any] = {
        "sig_date": cand_df["sig_date"].to_numpy(),
        "code6": cand_df["code6"].to_numpy(),
        "sig_ti": cand_ti,
    }
    for lag in range(1, 10):
        fwd_d[f"ac_lag{lag}"] = lag_mat[:, lag - 1]
    for h in range(FWD_H):
        th = np.minimum(cand_ti + h, T - 1)
        in_b = (cand_ti + h) < T
        ht_h = in_b & ht[th, cand_jj]
        ao_h, ah_h, al_h, ac_h, pac_h = ao[th, cand_jj], ah[th, cand_jj], al[th, cand_jj], ac[th, cand_jj], pac[th, cand_jj]
        lim_h = _lim_at(th)
        op_r_h = np.where(ht_h & (pac_h > 0), ao_h / np.maximum(pac_h, 1e-4) - 1.0, np.nan)
        one_dt = ht_h & (np.abs(ah_h - al_h) <= np.maximum(ah_h * 1e-4, 1e-4)) & (op_r_h <= -lim_h + 0.0025)
        sello_h = ht_h & (~one_dt) & (op_r_h > -lim_h + 0.0025) & np.isfinite(ao_h) & (ao_h > 0)
        fwd_d[f"f_ht_{h}"] = ht_h.astype(np.int8)
        fwd_d[f"f_ao_{h}"] = np.where(in_b, ao_h, np.nan).astype(np.float32)
        fwd_d[f"f_ah_{h}"] = np.where(in_b, ah_h, np.nan).astype(np.float32)
        fwd_d[f"f_al_{h}"] = np.where(in_b, al_h, np.nan).astype(np.float32)
        fwd_d[f"f_ac_{h}"] = np.where(in_b, ac_h, np.nan).astype(np.float32)
        fwd_d[f"f_sello_{h}"] = sello_h.astype(np.int8)
        fwd_d[f"f_zt_{h}"] = (in_b & is_zt[th, cand_jj]).astype(np.int8)
        fwd_d[f"f_dt_{h}"] = (in_b & is_dt[th, cand_jj]).astype(np.int8)

    fwd_df = pd.DataFrame(fwd_d)
    cal_df = pd.DataFrame({"ti": np.arange(T, dtype=np.int32), "date": cal})
    print(f"  [Subproc1a {cutoff}] cand={len(cand_df):,} zt_snap={len(zt_snap_df):,} RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1500.0, f"RSS > 1500 MB: {rss_mb()}"
    return cand_df, fwd_df, cal_df, zt_snap_df

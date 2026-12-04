#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w10_build_pool.py — Build strictly causal Wave 10 unified feature & forward-return pool.

Preserves 100% exact Wave 8A rows (`in_w8 == 1`) for C0 parity while expanding the full clean
active A-share universe (`in_w8 == 0` extra rows) for the nested clean Rotation (`ROT`) branch.
Replaces sawtooth `fund_cnt_qoq` with strict same-caliber YoY (`fund_cnt_yoy`, `fund_yoy_log`,
`hold_pct_float_yoy`) and Top-50 PM heavy-holding metrics (`pm_hold`, `pm_new_or_add`, `pm_chg_pp`).
Zero yfinance (D12). Zero Table-2 fwd_* leakage. Low RSS <= 1500 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from w10_common import (
    A_DAILY_PQ, A_DELIST_PQ, CACHE_DIR, CNINFO_DB, FORBIDDEN_FWD_COLS, FORBIDDEN_OLD_SHELLS,
    FUND_HOLD_PQ, MAINLINE_PQ, RES_CACHE, STOCK_PQ, TOP50_PM_PQ, W8_CACHE,
    calc_fee_rates, load_parquet_sharded, rss_mb, save_cols_parquet_sharded,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"

TOX_STRICT_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")

W8_1A_NEED = [
    "date", "code6", "sig_ti", "j", "buyable_t1o", "reg_risk_10d",
    "is_zt", "is_yizi", "is_20cm", "streak", "ret", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "dist_ma20", "dist_ma60", "ma_bull_align", "ma20_gt_ma60",
    "prev_pos_60d_box", "dd_from_20d_high", "hr30_t", "brk_180d", "sw2_r5", "sw2_r20",
    "sw2_dd120", "sw2_sh_ratio", "intra_sw2_rk_r1", "intra_sw2_rk_r20", "days_since_prev_zt",
    "stk_amt_mkt_bps", "stk_rfmv_mkt_ratio", "stk_amt_vs_ma20", "real_turn", "real_turn_20d",
    "turn_20d_mean", "stk_lhb_inst_to_amt", "stk_lhb_inst_10d_to_amt20", "fund_cnt",
    "ew_r5", "ew_dd20", "csi300_dd120", "mkt_amt_jump", "mkt_zt20_cnt",
    "lhb_lasa_buy_pct", "lhb_lasa_5d_max", "climax_mine", "csrk_ret20", "listed_days",
    "name", "sw2",
]

W8_1B_NEED = [
    "tox_90d_t1_0925", "pol_dom_5d", "pol_crack_5d", "pol_aligned_score", "pol_macro_shock",
    "pol_rescue_10d", "pol_liq_5d", "us_cid", "us_chain_r1", "us_scissor_20d", "us_scissor_60d",
    "us_chain_ex20", "t2_dual_t4", "t2_bsub_t4", "t2_bsub_bcn08", "t2_bcn_rel_mkt_2d",
    "t2_bsub_sp2", "t2_bsub_cold_ign", "kpl_best_cold_ign", "t2_bsub_ext_zt_sh",
    "t2_sw2_ext_yizi_cnt", "ix_sp_x_lowpos60", "ix_rel_lag_10d", "stk_seal_to_fmv_pct",
    "intra_sub_fb_time_rk", "intra_kpl_fb_time_rk", "t2_any_brk",
    "t2_sw2_t4", "t2_sw2_t2", "t2_sw2_rel_5d", "t2_sw2_sp2", "t2_sw2_brk",
]


def _roll_mean_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def _roll_sum_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return (cs[hi] - cs[lo]).astype(np.float32)


def _roll_ext_1d(x: np.ndarray, w: int, is_max: bool = True) -> np.ndarray:
    s = pd.Series(x).rolling(w, min_periods=1)
    return (s.max() if is_max else s.min()).to_numpy(np.float32)


def _attach_ev_counts(
    c_dates: np.ndarray, c_keys: np.ndarray, ev_by_k: dict[str, np.ndarray],
    cal_arr: np.ndarray, d2i: dict[str, int], wins: tuple[int, ...], pfx: str,
) -> dict[str, np.ndarray]:
    M = len(c_dates)
    out = {f"{pfx}_{w}d": np.zeros(M, dtype=np.int16) for w in wins}
    cand_ti = np.array([d2i.get(str(d), -1) for d in c_dates], dtype=np.int32)
    ev_ti = {}
    for k, dts in ev_by_k.items():
        idx = np.searchsorted(cal_arr, dts, side="left")
        idx = idx[idx < len(cal_arr)]
        if len(idx):
            ev_ti[k] = np.sort(idx.astype(np.int32))
    by_k: dict[str, list[int]] = defaultdict(list)
    for ri, k in enumerate(c_keys):
        if k in ev_ti:
            by_k[k].append(ri)
    for k, r_idxs in by_k.items():
        ev, tq = ev_ti[k], cand_ti[r_idxs]
        hi = np.searchsorted(ev, tq, side="right")
        for w in wins:
            lo = np.searchsorted(ev, tq - (w - 1), side="left")
            out[f"{pfx}_{w}d"][r_idxs] = np.maximum(0, hi - lo).astype(np.int16)
    return out


def _compute_brk180_and_2020_matrices(
    cal: np.ndarray, codes: np.ndarray, d2i: dict[str, int], c2j: dict[str, int],
    ht: np.ndarray, ac_ff: np.ndarray, ah: np.ndarray, al: np.ndarray, ao: np.ndarray, amt_yi: np.ndarray,
    extra_js: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact brk_180d, prev_pos_60d_box, ma20_gt_ma60, ma_bull_align, climax_mine for extra_js."""
    T, N = len(cal), len(codes)
    tickers = np.array([f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in codes], dtype="<U9")
    t2j = {str(t): j for j, t in enumerate(tickers)}

    pre_dts_s: set[str] = set()
    pf0 = pq.ParquetFile(A_DAILY_PQ)
    for b in pf0.iter_batches(batch_size=250_000, columns=["date"]):
        d = b.to_pandas()["date"]
        d = d[(d >= pd.Timestamp("2020-01-01")) & (d <= pd.Timestamp("2020-12-31"))]
        if not d.empty:
            pre_dts_s.update(pd.to_datetime(d).dt.strftime("%Y-%m-%d").unique().tolist())
    del pf0
    pre_dts = sorted(pre_dts_s)
    Tp = len(pre_dts)
    pd2i = {d: i for i, d in enumerate(pre_dts)}

    p_ht = np.zeros((Tp, N), dtype=bool)
    p_ah = np.full((Tp, N), np.nan, dtype=np.float32)
    p_al = np.full((Tp, N), np.nan, dtype=np.float32)
    p_ac = np.full((Tp, N), np.nan, dtype=np.float32)
    t_lo, t_hi = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31")
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        pf = pq.ParquetFile(pq_p)
        for batch in pf.iter_batches(batch_size=80_000, columns=["date", "ticker", "high", "low", "close", "adj_close", "volume"]):
            b = batch.to_pandas(); del batch
            b = b[(b["date"] >= t_lo) & (b["date"] <= t_hi)]
            if b.empty:
                continue
            jj = b["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
            ti = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").map(pd2i).fillna(-1).to_numpy(np.int32)
            ok = (jj >= 0) & (ti >= 0)
            if not ok.any():
                continue
            b = b.loc[ok]; ti, jj = ti[ok], jj[ok]
            cl, ac, vl = b["close"].to_numpy(np.float32), b["adj_close"].to_numpy(np.float32), b["volume"].to_numpy(np.float32)
            ac_u = np.where(np.isfinite(ac) & (ac > 0), ac, cl)
            ok_p = np.isfinite(cl) & (cl > 0) & np.isfinite(vl) & (vl > 0) & np.isfinite(ac_u) & (ac_u > 0)
            if not ok_p.any():
                continue
            ti_p, jj_p = ti[ok_p], jj[ok_p]
            qr = ac_u[ok_p] / cl[ok_p]
            p_ht[ti_p, jj_p] = True
            p_ah[ti_p, jj_p] = (b["high"].to_numpy(np.float32)[ok_p] * qr).astype(np.float32)
            p_al[ti_p, jj_p] = (b["low"].to_numpy(np.float32)[ok_p] * qr).astype(np.float32)
            p_ac[ti_p, jj_p] = ac_u[ok_p].astype(np.float32)
        del pf
        pa.default_memory_pool().release_unused()

    brk180 = np.full((T, N), 0.5, dtype=np.float32)
    ppos60 = np.full((T, N), 0.5, dtype=np.float32)
    ma20_60 = np.zeros((T, N), dtype=np.int8)
    ma_bull = np.zeros((T, N), dtype=np.int8)
    climax = np.zeros((T, N), dtype=np.int8)

    for jv in extra_js:
        ht_s = np.concatenate([p_ht[:, jv], ht[:, jv]])
        tr_pos = np.flatnonzero(ht_s)
        if not len(tr_pos):
            continue
        ac_all = np.concatenate([p_ac[:, jv], ac_ff[:, jv]])[tr_pos]
        ah_all = np.concatenate([p_ah[:, jv], ah[:, jv]])[tr_pos]
        al_all = np.concatenate([p_al[:, jv], al[:, jv]])[tr_pos]
        ao_only = np.concatenate([p_ac[:, jv], ao[:, jv]])[tr_pos]
        amt_s = np.concatenate([np.zeros(Tp, dtype=np.float32), amt_yi[:, jv]])[tr_pos]

        ma5 = _roll_mean_1d(ac_all, 5)
        ma10 = _roll_mean_1d(ac_all, 10)
        ma20 = _roll_mean_1d(ac_all, 20)
        ma60 = _roll_mean_1d(ac_all, 60)
        hi60 = _roll_ext_1d(ah_all, 60, True)
        lo60 = _roll_ext_1d(al_all, 60, False)
        hi180 = _roll_ext_1d(ah_all, 180, True)
        amt20 = _roll_mean_1d(amt_s, 20)
        clv_s = np.where(ah_all > al_all + 1e-6, (ac_all - al_all) / np.maximum(ah_all - al_all, 1e-6), 0.5)

        m_cur = tr_pos >= Tp
        cur_k = np.flatnonzero(m_cur)
        cur_t = tr_pos[cur_k] - Tp
        km1 = np.maximum(0, cur_k - 1)

        brk180[cur_t, jv] = (ac_all[cur_k] / np.maximum(hi180[cur_k], 1e-6)).astype(np.float32)
        ppos60[cur_t, jv] = ((ac_all[km1] - lo60[km1]) / np.maximum(hi60[km1] - lo60[km1], 1e-6)).astype(np.float32)
        ma20_60[cur_t, jv] = (ma20[cur_k] > ma60[cur_k]).astype(np.int8)
        ma_bull[cur_t, jv] = ((ma5[cur_k] > ma10[cur_k]) & (ma10[cur_k] > ma20[cur_k]) & (ma20[cur_k] > ma60[cur_k])).astype(np.int8)
        climax[cur_t, jv] = ((amt_s[cur_k] >= 2.8 * np.maximum(amt20[cur_k], 0.05)) & (clv_s[cur_k] < 0.35) & (ac_all[cur_k] < ao_only[cur_k])).astype(np.int8)

    del p_ht, p_ah, p_al, p_ac
    gc.collect()
    return brk180, ppos60, ma20_60, ma_bull, climax


def build_pool(mode: str, audit_months_only: bool = False) -> None:
    t0 = time.time()
    cutoff = {"iv": "2025-06-30", "trunc": "2024-12-31", "full": "2026-12-02"}[mode]
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"

    mt = np.load(W8_CACHE / f"w8_px_meta_{tag}.npz", allow_pickle=False)
    all_dates = mt["dates"].astype("<U10")
    T = int(np.searchsorted(all_dates, cutoff, side="right"))
    cal = all_dates[:T]
    codes = mt["codes"].astype("<U6")
    N = len(codes)
    board_id = mt["board_id"]
    ht = mt["ht"][:T]
    is_st = mt["is_st"][:T]
    is_zt = mt["is_zt"][:T]
    is_yz = mt["is_yizi"][:T]
    buyable_open = mt["buyable_open"][:T]
    sellable_open = mt["sellable_open"][:T]
    del mt

    amt_z = np.load(W8_CACHE / f"w8_px_amt_{tag}.npz", allow_pickle=False)
    amt_yi = amt_z["amt_yi"][:T]
    c300 = amt_z["c300_c"][:T]
    del amt_z

    ao = np.load(W8_CACHE / f"w8_px_ao_{tag}.npz", allow_pickle=False)["ao"][:T]
    ah = np.load(W8_CACHE / f"w8_px_ah_{tag}.npz", allow_pickle=False)["ah"][:T]
    al = np.load(W8_CACHE / f"w8_px_al_{tag}.npz", allow_pickle=False)["al"][:T]
    ac_ff = np.load(W8_CACHE / f"w8_px_ac_{tag}.npz", allow_pickle=False)["ac_ff"][:T]

    d2i = {str(d): i for i, d in enumerate(cal)}
    c2j = {str(c): i for i, c in enumerate(codes)}

    # 1. Strictly PIT institutional matrices (Fund YoY & Top50 PM, <= cutoff)
    fc_pit = np.zeros((T, N), dtype=np.float32)
    prev_yoy_fc = np.zeros((T, N), dtype=np.float32)
    fc_yoy = np.zeros((T, N), dtype=np.float32)
    fc_qoq_raw = np.zeros((T, N), dtype=np.float32)
    hp_yoy = np.zeros((T, N), dtype=np.float32)

    fh = pd.read_parquet(
        FUND_HOLD_PQ,
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "prev_yoy_fund_cnt", "fund_cnt_yoy", "fund_cnt_qoq", "hold_pct_float_yoy"],
    )
    fh["avail"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rdate"] = fh["report_date"].astype(str).str[:10]
    fh = fh[fh["avail"] <= cutoff].copy()
    fh["j"] = fh["code"].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    fh = fh[fh["j"] >= 0].sort_values(["j", "avail", "rdate"]).reset_index(drop=True)
    for jv, grp in fh.groupby("j", sort=False):
        j_i = int(jv)
        avs = grp["avail"].to_numpy("<U10")
        idxs = np.searchsorted(cal, avs, side="left")
        v_fc = np.nan_to_num(grp["fund_cnt"].to_numpy(np.float32), nan=0.0)
        v_py = np.nan_to_num(grp["prev_yoy_fund_cnt"].to_numpy(np.float32), nan=0.0)
        v_yy = np.nan_to_num(grp["fund_cnt_yoy"].to_numpy(np.float32), nan=0.0)
        v_qq = np.nan_to_num(grp["fund_cnt_qoq"].to_numpy(np.float32), nan=0.0)
        v_hp = np.nan_to_num(grp["hold_pct_float_yoy"].to_numpy(np.float32), nan=0.0)
        for k_i in range(len(idxs)):
            s_i = int(idxs[k_i])
            e_i = int(idxs[k_i + 1]) if k_i + 1 < len(idxs) else T
            if s_i < T and e_i > s_i:
                fc_pit[s_i:e_i, j_i] = v_fc[k_i]
                prev_yoy_fc[s_i:e_i, j_i] = v_py[k_i]
                fc_yoy[s_i:e_i, j_i] = v_yy[k_i]
                fc_qoq_raw[s_i:e_i, j_i] = v_qq[k_i]
                hp_yoy[s_i:e_i, j_i] = v_hp[k_i]
        pre_m = avs <= str(cal[0])
        if pre_m.any() and not (len(idxs) > 0 and idxs[0] == 0):
            lp = int(np.flatnonzero(pre_m)[-1])
            end0 = int(idxs[0]) if len(idxs) else T
            if end0 > 0:
                fc_pit[:end0, j_i] = v_fc[lp]
                prev_yoy_fc[:end0, j_i] = v_py[lp]
                fc_yoy[:end0, j_i] = v_yy[lp]
                fc_qoq_raw[:end0, j_i] = v_qq[lp]
                hp_yoy[:end0, j_i] = v_hp[lp]
    del fh
    fc_yoy_log = (np.log1p(np.maximum(fc_pit, 0.0)) - np.log1p(np.maximum(prev_yoy_fc, 0.0))).astype(np.float32)

    pm_hold = np.zeros((T, N), dtype=np.float32)
    pm_na = np.zeros((T, N), dtype=np.float32)
    pm_wc = np.zeros((T, N), dtype=np.float32)
    pm_p4 = np.zeros((T, N), dtype=np.float32)
    pm = pd.read_parquet(
        TOP50_PM_PQ,
        columns=["pool_type", "pit_avail_date", "quarter", "stock_code", "n_top_pm_hold", "n_top_pm_new_or_heavy_add", "sum_weight_chg_pp"],
    )
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["avail"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    pm = pm[pm["avail"] <= cutoff].copy()
    pm["j"] = pm["stock_code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    pm = pm[pm["j"] >= 0].sort_values(["avail", "quarter", "j"]).reset_index(drop=True)
    if not pm.empty:
        q_list = [(av, qtr, grp) for (av, qtr), grp in pm.groupby(["avail", "quarter"], sort=True)]
        qh = np.zeros((len(q_list), N), dtype=np.float32)
        qna = np.zeros((len(q_list), N), dtype=np.float32)
        qwc = np.zeros((len(q_list), N), dtype=np.float32)
        q_avs = []
        for qi, (av, _, grp) in enumerate(q_list):
            q_avs.append(av)
            js = grp["j"].to_numpy(np.int32)
            qh[qi, js] = grp["n_top_pm_hold"].fillna(0).to_numpy(np.float32)
            qna[qi, js] = grp["n_top_pm_new_or_heavy_add"].fillna(0).to_numpy(np.float32)
            qwc[qi, js] = grp["sum_weight_chg_pp"].fillna(0).to_numpy(np.float32)
        qh_p4 = np.zeros_like(qh)
        for qi in range(len(q_list)):
            qh_p4[qi] = np.max(qh[max(0, qi - 4) : qi], axis=0) if qi > 0 else 0.0
        av_idx = np.searchsorted(cal, np.array(q_avs, dtype="<U10"), side="left")
        for qi in range(len(q_list)):
            s_i = int(av_idx[qi])
            e_i = int(av_idx[qi + 1]) if qi + 1 < len(q_list) else T
            if s_i < T and e_i > s_i:
                pm_hold[s_i:e_i] = qh[qi][None, :]
                pm_na[s_i:e_i] = qna[qi][None, :]
                pm_wc[s_i:e_i] = qwc[qi][None, :]
                pm_p4[s_i:e_i] = qh_p4[qi][None, :]
        first_ai = int(av_idx[0]) if len(q_list) > 0 else T
        for qi in range(len(q_list) - 1, -1, -1):
            if q_avs[qi] <= str(cal[0]) and first_ai > 0:
                pm_hold[:first_ai] = qh[qi][None, :]
                pm_na[:first_ai] = qna[qi][None, :]
                pm_wc[:first_ai] = qwc[qi][None, :]
                pm_p4[:first_ai] = qh_p4[qi][None, :]
                break
    del pm
    gc.collect()

    if audit_months_only:
        # Unsupervised 12-calendar-month positivity check across all active SH10/SZ10/20cm stock-days
        mon_arr = np.array([int(str(d)[5:7]) for d in cal], dtype=np.int32)
        act_m = ht & (~is_st)
        rep_12: dict[str, Any] = {}
        for col_nm, mat in [
            ("fund_cnt_qoq_bad", fc_qoq_raw),
            ("fund_cnt_yoy", fc_yoy),
            ("fund_yoy_log", fc_yoy_log),
            ("hold_pct_float_yoy", hp_yoy),
            ("pm_hold_ge1", pm_hold),
            ("pm_chg_pp_pos", pm_wc),
        ]:
            rows_m = []
            for m_i in range(1, 13):
                mm = act_m[mon_arr == m_i]
                vals = mat[mon_arr == m_i][mm]
                pos_r = float((vals >= (1.0 if col_nm == "pm_hold_ge1" else 1e-9)).mean() * 100.0)
                neg_r = float((vals < 0.0).mean() * 100.0)
                rows_m.append({
                    "month": f"{m_i:02d}", "n": int(len(vals)),
                    "pos_pct": round(pos_r, 2), "neg_pct": round(neg_r, 2),
                    "med": round(float(np.median(vals)), 4),
                })
            rep_12[col_nm] = rows_m
        (CACHE_DIR / "fund_12month_distribution.json").write_text(json.dumps(rep_12, indent=2))
        print(f"[Audit 12-month fund distributions saved] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
        return

    # 2. Stream STOCK_PQ (<= cutoff) into compact (T, N) matrices for full-market ROT + Mkt EW
    npz_t = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    assert np.array_equal(npz_t["codes"].astype("<U6"), codes)
    stock_sw2 = npz_t["stock_sw2"][:T].astype(np.int16)
    sw2_list = np.array([str(x) for x in npz_t["sw2_list"]], dtype=object)
    sub_ids_list = np.array([str(x) for x in npz_t["sub_ids"]], dtype=object)
    sub_mask = npz_t["sub_mask"][:T].astype(np.uint64)
    del npz_t
    K2 = len(sw2_list)

    ret = np.zeros((T, N), dtype=np.float32)
    r5 = np.zeros((T, N), dtype=np.float32)
    r10 = np.zeros((T, N), dtype=np.float32)
    r20 = np.zeros((T, N), dtype=np.float32)
    r60 = np.zeros((T, N), dtype=np.float32)
    dd20 = np.zeros((T, N), dtype=np.float32)
    dma20 = np.zeros((T, N), dtype=np.float32)
    dma60 = np.zeros((T, N), dtype=np.float32)
    turn_20m = np.zeros((T, N), dtype=np.float32)
    turn_pct = np.zeros((T, N), dtype=np.float32)
    lock_pct = np.zeros((T, N), dtype=np.float32)
    amt20_yi = np.zeros((T, N), dtype=np.float32)
    rfmv_yi = np.full((T, N), np.nan, dtype=np.float32)
    lhb_inst = np.zeros((T, N), dtype=np.float32)
    lhb_lasa = np.zeros((T, N), dtype=np.float32)
    listed_d = np.zeros((T, N), dtype=np.int32)
    reg_risk = np.zeros((T, N), dtype=np.int16)
    tox_90 = np.zeros((T, N), dtype=np.int8)
    clean_base = np.zeros((T, N), dtype=bool)
    names_last = np.full(N, "", dtype=object)

    cols_sf = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "close", "ret",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma20", "dist_ma60",
        "turn_pct", "turn_20d_mean", "lock_top10_pct", "amt_20d_mean", "real_free_mcap_yi", "float_mv_yi",
        "lhb_inst_net_yi", "lhb_lasa_buy_pct", "reg_risk_10d", "halt_10d", "zdjk_active", "reg_letter_10d", "tox_90d",
    ]
    pf = pq.ParquetFile(STOCK_PQ)
    for rg_i in range(pf.num_row_groups):
        b = pf.read_row_group(rg_i, columns=cols_sf, use_threads=False).to_pandas()
        b = b[(b["date"] >= cal[0]) & (b["date"] <= cutoff) & b["mkt"].isin(["SH10", "SZ10", "20cm"])]
        if b.empty:
            del b
            pa.default_memory_pool().release_unused()
            continue
        ti = b["date"].map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if not ok.any():
            del b
            pa.default_memory_pool().release_unused()
            continue
        b = b.loc[ok]
        ti, jj = ti[ok], jj[ok]
        ret[ti, jj] = np.nan_to_num(b["ret"].to_numpy(np.float32), nan=0.0)
        r5[ti, jj] = np.nan_to_num(b["ret_5d"].to_numpy(np.float32), nan=0.0)
        r10[ti, jj] = np.nan_to_num(b["ret_10d"].to_numpy(np.float32), nan=0.0)
        r20[ti, jj] = np.nan_to_num(b["ret_20d"].to_numpy(np.float32), nan=0.0)
        r60[ti, jj] = np.nan_to_num(b["ret_60d"].to_numpy(np.float32), nan=0.0)
        dd20[ti, jj] = np.nan_to_num(b["dd_from_20d_high"].to_numpy(np.float32), nan=0.0)
        dma20[ti, jj] = np.nan_to_num(b["dist_ma20"].to_numpy(np.float32), nan=-1.0)
        dma60[ti, jj] = np.nan_to_num(b["dist_ma60"].to_numpy(np.float32), nan=-1.0)
        turn_pct[ti, jj] = np.nan_to_num(b["turn_pct"].to_numpy(np.float32), nan=0.0)
        turn_20m[ti, jj] = np.nan_to_num(b["turn_20d_mean"].to_numpy(np.float32), nan=0.0)
        lock_pct[ti, jj] = np.clip(np.nan_to_num(b["lock_top10_pct"].to_numpy(np.float32), nan=0.0), 0.0, 92.0)
        amt20_yi[ti, jj] = np.maximum(np.nan_to_num(b["amt_20d_mean"].to_numpy(np.float32), nan=0.05), 0.05)
        rf = b["real_free_mcap_yi"].to_numpy(np.float32); fm = b["float_mv_yi"].to_numpy(np.float32)
        rfmv_yi[ti, jj] = np.maximum(np.nan_to_num(np.where(np.isfinite(rf) & (rf > 0), rf, fm), nan=10.0), 5.0)
        lhb_inst[ti, jj] = np.nan_to_num(b["lhb_inst_net_yi"].to_numpy(np.float32), nan=0.0)
        lhb_lasa[ti, jj] = np.nan_to_num(b["lhb_lasa_buy_pct"].to_numpy(np.float32), nan=0.0)
        ld = b["listed_days"].fillna(0).to_numpy(np.int32)
        listed_d[ti, jj] = ld
        rr = b["reg_risk_10d"].fillna(1).to_numpy(np.int16)
        reg_risk[ti, jj] = rr
        tx = b["tox_90d"].fillna(True).to_numpy(np.int8)
        tox_90[ti, jj] = tx
        clean_base[ti, jj] = (
            (~b["is_st"].fillna(True).to_numpy(bool))
            & (ld >= 20)
            & (b["close"].fillna(0.0).to_numpy(np.float32) >= 1.5)
            & (b["halt_10d"].fillna(1).to_numpy(np.int32) == 0)
            & (~b["zdjk_active"].fillna(True).to_numpy(bool))
            & (b["reg_letter_10d"].fillna(1).to_numpy(np.int32) == 0)
        )
        for j_v, nm_v in zip(jj, b["name"].fillna("").astype(str).to_numpy()):
            if nm_v:
                names_last[j_v] = nm_v
        del b
        pa.default_memory_pool().release_unused()
    del pf
    gc.collect()

    # Market & SW2 cross-sectional metrics (100% causal <= T close)
    mkt_amt = np.maximum(np.where(ht & (~is_st), amt_yi, 0.0).sum(axis=1, dtype=np.float64), 100.0).astype(np.float32)
    amt_bps = (amt_yi / mkt_amt[:, None]) * 1e4
    amt_vs_ma20 = amt_yi / np.maximum(amt20_yi, 0.05)
    real_turn = turn_pct / np.maximum(0.08, 1.0 - lock_pct / 100.0)
    real_turn_20d = turn_20m / np.maximum(0.08, 1.0 - lock_pct / 100.0)
    mkt_amt_jump = (mkt_amt / np.maximum(_roll_mean_1d(mkt_amt, 20), 100.0)).astype(np.float32)

    ew_r1 = np.zeros(T, dtype=np.float32)
    mkt_zt20_cnt = np.zeros(T, dtype=np.float32)
    sw2_r1 = np.zeros((T, K2), dtype=np.float32)
    sw2_amt_sh = np.zeros((T, K2), dtype=np.float32)
    sw2_n = np.zeros((T, K2), dtype=np.int16)
    is20_j = board_id >= 2

    csrk_r20 = np.full((T, N), 0.5, dtype=np.float32)
    csrk_r60 = np.full((T, N), 0.5, dtype=np.float32)
    intra_sw2_rk_r20 = np.full((T, N), 0.5, dtype=np.float32)

    for t in range(T):
        js = np.flatnonzero(ht[t] & (~is_st[t]))
        if not len(js):
            continue
        rt = ret[t, js]
        ew_r1[t] = float(np.mean(rt))
        mkt_zt20_cnt[t] = float((is_zt[t, js] & is20_j[js]).sum())
        if len(js) >= 50:
            csrk_r20[t, js] = pd.Series(r20[t, js]).rank(pct=True).to_numpy(np.float32)
            csrk_r60[t, js] = pd.Series(r60[t, js]).rank(pct=True).to_numpy(np.float32)
        s2 = stock_sw2[t, js]; vs = (s2 >= 0) & (s2 < K2)
        if vs.any():
            sv = s2[vs]; cnt = np.bincount(sv, minlength=K2)
            sw2_n[t] = cnt
            sw2_r1[t] = np.where(cnt > 0, np.bincount(sv, weights=rt[vs], minlength=K2) / np.maximum(cnt, 1), 0.0)
            sw2_amt_sh[t] = np.bincount(sv, weights=amt_yi[t, js[vs]], minlength=K2) / mkt_amt[t]
            # Intra-SW2 ret_20d rank
            for sid in np.flatnonzero(cnt >= 2):
                m_s = js[vs][sv == sid]
                intra_sw2_rk_r20[t, m_s] = pd.Series(r20[t, m_s]).rank(pct=True).to_numpy(np.float32)

    ew_idx = np.cumprod(1.0 + ew_r1.astype(np.float64))
    ew_r5 = pd.Series(ew_idx).pct_change(5).fillna(0.0).to_numpy(np.float32)
    ew_dd20 = (ew_idx / pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    c3_dd120 = (c300 / pd.Series(c300).rolling(120, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)

    sw2_r5 = pd.DataFrame(1.0 + sw2_r1).rolling(5, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_r20 = pd.DataFrame(1.0 + sw2_r1).rolling(20, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_sh5 = pd.DataFrame(sw2_amt_sh).rolling(5, min_periods=1).mean().shift(1).fillna(0.002).to_numpy(np.float32)
    sw2_sh_ratio = (sw2_amt_sh / np.maximum(sw2_sh5, 0.001)).astype(np.float32)
    sw2_idx = np.cumprod(1.0 + sw2_r1.astype(np.float64), axis=0)
    sw2_dd120 = (sw2_idx / pd.DataFrame(sw2_idx).rolling(120, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)

    # Load Table 2 SW2 & SUB_THEME strictly <= cutoff (NEVER fwd_*!)
    mr_cols = [
        "trade_date", "theme_layer", "theme_id", "theme_name", "n_const",
        "score_track2_money", "score_track4_reflex", "theme_rel_5d",
        "F_up_dn_spread_ratio_2d", "F_spiral_break_alert",
    ]
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(mr_cols))
    mr = pd.read_parquet(MAINLINE_PQ, columns=mr_cols, filters=[("trade_date", "<=", cutoff)])
    sw2_to_k = {str(s): i for i, s in enumerate(sw2_list)}
    sub_to_k = {str(s): i for i, s in enumerate(sub_ids_list)}
    K_sub = len(sub_ids_list)

    sw2_t2 = np.full((T, K2), 50.0, dtype=np.float32)
    sw2_t4 = np.full((T, K2), 50.0, dtype=np.float32)
    sw2_rel5 = np.zeros((T, K2), dtype=np.float32)
    sw2_sp2 = np.zeros((T, K2), dtype=np.float32)
    sw2_brk = np.zeros((T, K2), dtype=np.float32)
    mr_sw2 = mr[mr["theme_layer"] == "SW2"]
    ti_m = mr_sw2["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_m = mr_sw2["theme_name"].astype(str).map(sw2_to_k).fillna(-1).to_numpy(np.int32)
    ok_m = (ti_m >= 0) & (ki_m >= 0)
    for src, dst, dval in [
        ("score_track2_money", sw2_t2, 50.0), ("score_track4_reflex", sw2_t4, 50.0),
        ("theme_rel_5d", sw2_rel5, 0.0), ("F_up_dn_spread_ratio_2d", sw2_sp2, 0.0),
        ("F_spiral_break_alert", sw2_brk, 0.0),
    ]:
        vals = np.nan_to_num(mr_sw2[src].to_numpy(np.float32), nan=dval)
        dst[ti_m[ok_m], ki_m[ok_m]] = vals[ok_m]

    # Cross-sectional SW2 sector strength percentiles across valid SW2 sectors (sw2_n >= 5)
    sw2_pct_r20 = np.full((T, K2), 0.5, dtype=np.float32)
    sw2_pct_r5 = np.full((T, K2), 0.5, dtype=np.float32)
    sw2_pct_t4 = np.full((T, K2), 0.5, dtype=np.float32)
    sw2_pct_t2 = np.full((T, K2), 0.5, dtype=np.float32)
    unk_id = sw2_to_k.get("未知", -1)
    for t in range(T):
        ok_k = np.flatnonzero((sw2_n[t] >= 5) & (np.arange(K2) != unk_id))
        if len(ok_k) >= 5:
            for src_m, dst_m in [
                (sw2_r20, sw2_pct_r20), (sw2_r5, sw2_pct_r5),
                (sw2_t4, sw2_pct_t4), (sw2_t2, sw2_pct_t2),
            ]:
                dst_m[t, ok_k] = pd.Series(src_m[t, ok_k]).rank(pct=True).to_numpy(np.float32)

    # SUB_THEME mats for t2_dual_t4 / t2_any_brk on extra rows
    sub_t2 = np.full((T, K_sub), 50.0, dtype=np.float32)
    sub_t4 = np.full((T, K_sub), 50.0, dtype=np.float32)
    sub_nc = np.zeros((T, K_sub), dtype=np.float32)
    sub_brk = np.zeros((T, K_sub), dtype=bool)
    mr_sub = mr[mr["theme_layer"] == "SUB_THEME"]
    ti_s = mr_sub["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_s = mr_sub["theme_id"].astype(str).map(sub_to_k).fillna(-1).to_numpy(np.int32)
    ok_s = (ti_s >= 0) & (ki_s >= 0)
    sub_t2[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_sub["score_track2_money"].to_numpy(np.float32), nan=50.0)[ok_s]
    sub_t4[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_sub["score_track4_reflex"].to_numpy(np.float32), nan=50.0)[ok_s]
    sub_nc[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_sub["n_const"].to_numpy(np.float32), nan=0.0)[ok_s]
    sub_brk[ti_s[ok_s], ki_s[ok_s]] = (np.nan_to_num(mr_sub["F_spiral_break_alert"].to_numpy(np.float32), nan=0.0)[ok_s] > 0.5)
    del mr, mr_sw2, mr_sub
    gc.collect()

    # 3. Load existing Wave 8A rows (`in_w8 = 1`)
    a8 = load_parquet_sharded(W8_CACHE / f"w8_feat_1a_{mode}.parquet", columns=W8_1A_NEED)
    b8 = load_parquet_sharded(W8_CACHE / f"w8_feat_1b_{mode}.parquet", columns=W8_1B_NEED)
    assert len(a8) == len(b8)
    assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(a8.columns) | set(b8.columns))
    df_w8 = pd.concat([a8, b8], axis=1)
    del a8, b8
    df_w8["in_w8"] = np.int8(1)
    w8_ti = df_w8["sig_ti"].to_numpy(np.int32)
    w8_jj = df_w8["j"].to_numpy(np.int32)
    gc.collect()

    # Attach new W10 columns onto Wave 8A rows
    w8_s2 = np.maximum(stock_sw2[w8_ti, w8_jj], 0)
    df_w8["fund_cnt_yoy"] = fc_yoy[w8_ti, w8_jj]
    df_w8["prev_yoy_fund_cnt"] = prev_yoy_fc[w8_ti, w8_jj]
    df_w8["fund_yoy_log"] = fc_yoy_log[w8_ti, w8_jj]
    df_w8["hold_pct_float_yoy"] = hp_yoy[w8_ti, w8_jj]
    df_w8["pm_hold"] = pm_hold[w8_ti, w8_jj]
    df_w8["pm_new_or_add"] = pm_na[w8_ti, w8_jj]
    df_w8["pm_chg_pp"] = pm_wc[w8_ti, w8_jj]
    df_w8["pm_prev4q_max"] = pm_p4[w8_ti, w8_jj]
    df_w8["sw2_pct_r20"] = sw2_pct_r20[w8_ti, w8_s2]
    df_w8["sw2_pct_r5"] = sw2_pct_r5[w8_ti, w8_s2]
    df_w8["sw2_pct_t4"] = sw2_pct_t4[w8_ti, w8_s2]
    df_w8["sw2_pct_t2"] = sw2_pct_t2[w8_ti, w8_s2]
    df_w8["csrk_ret60"] = csrk_r60[w8_ti, w8_jj]

    # Mark existing w8 pairs on grid
    in_w8_grid = np.zeros((T, N), dtype=bool)
    in_w8_grid[w8_ti, w8_jj] = True

    # 4. Find additional clean active ROT candidates NOT in w8_feat_1a
    rot_cand_mask = (
        clean_base & ht & (~is_st) & (~in_w8_grid)
        & (np.concatenate([buyable_open[1:], np.zeros((1, N), dtype=bool)], axis=0))
        & (reg_risk == 0) & (~is_zt) & (~is_yz)
        & (amt_bps >= 1.5) & (listed_d >= 40)
    )
    rot_cand_mask[-1, :] = False
    ex_ti, ex_jj = np.nonzero(rot_cand_mask)
    ex_ti, ex_jj = ex_ti.astype(np.int32), ex_jj.astype(np.int32)

    # Compute exact brk_180d, prev_pos_60d_box, ma20_gt_ma60, ma_bull_align, climax_mine for extra_js
    uniq_ex_j = np.unique(ex_jj)
    brk180_m, ppos60_m, ma20_60_m, ma_bull_m, climax_m = _compute_brk180_and_2020_matrices(
        cal, codes, d2i, c2j, ht, ac_ff, ah, al, ao, amt_yi, uniq_ex_j,
    )
    # Keep extra ROT rows with brk_180d >= 0.78 (loose physical near-high pre-filter)
    keep_ex = brk180_m[ex_ti, ex_jj] >= 0.78
    ex_ti, ex_jj = ex_ti[keep_ex], ex_jj[keep_ex]
    M_ex = len(ex_ti)
    print(f"  [W10 Pool {mode}] in_w8={len(df_w8):,} + extra_rot={M_ex:,} | RSS={rss_mb()} MB", flush=True)

    # Compute 5d lasa max & 10d inst sum along each extra j
    lasa5_ex = np.zeros(M_ex, dtype=np.float32)
    inst10_ex = np.zeros(M_ex, dtype=np.float32)
    ex_by_j: dict[int, list[int]] = defaultdict(list)
    for ri, jv in enumerate(ex_jj):
        ex_by_j[int(jv)].append(ri)
    for jv, r_idxs in ex_by_j.items():
        tr_pos = np.flatnonzero(ht[:, jv])
        if not len(tr_pos):
            continue
        pos_map = np.full(T, -1, dtype=np.int32)
        pos_map[tr_pos] = np.arange(len(tr_pos), dtype=np.int32)
        ls5 = _roll_ext_1d(lhb_lasa[tr_pos, jv], 5, True)
        i10 = _roll_sum_1d(lhb_inst[tr_pos, jv], 10)
        a20s = amt20_yi[tr_pos, jv]
        for ri in r_idxs:
            k = int(pos_map[ex_ti[ri]])
            if k >= 0:
                lasa5_ex[ri] = float(ls5[k])
                inst10_ex[ri] = float(i10[k] / a20s[k])

    # Compute exact causal tox_90d_t1_0925 & t2_dual_t4 / t2_any_brk for extra ROT rows
    ex_dates = cal[ex_ti]
    ex_codes = codes[ex_jj]
    req_ex_c6 = set(ex_codes.tolist())
    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    tox_df = pd.read_sql_query(
        "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE trade_date_avail <= ? AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')",
        con_cn, params=(cutoff,),
    )
    con_cn.close()
    tox_df["code6"] = tox_df["sec_code"].astype(str).str[:6].str.zfill(6)
    tox_df = tox_df[tox_df["code6"].isin(req_ex_c6) & tox_df["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
    tox_df["pub_dt"] = tox_df["pub_datetime_cst"].astype(str).str[:10]
    tox_df["pub_hm"] = tox_df["pub_datetime_cst"].astype(str).str[11:16]
    tox_df["eff_avail_dt"] = np.where(
        tox_df["pub_hm"] <= "09:25", tox_df["pub_dt"],
        pd.to_datetime(tox_df["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"),
    )
    tox_ev = {c6: grp["eff_avail_dt"].to_numpy() for c6, grp in tox_df.groupby("code6", sort=False)}
    t1_ex_dates = np.array([cal[min(int(t) + 1, T - 1)] for t in ex_ti], dtype="<U10")
    tox_t1_ex = (_attach_ev_counts(t1_ex_dates, ex_codes, tox_ev, cal, d2i, (90,), "tx")["tx_90d"] > 0).astype(np.int8)
    del tox_df, tox_ev

    # t2_dual_t4 & t2_any_brk for extra rows
    bits = np.uint64(1) << np.arange(K_sub, dtype=np.uint64)
    ex_s2 = stock_sw2[ex_ti, ex_jj]
    ex_s2_safe = np.maximum(ex_s2, 0)
    ex_t2_dual_t4 = np.zeros(M_ex, dtype=np.float32)
    ex_t2_bsub_t4 = np.zeros(M_ex, dtype=np.float32)
    ex_t2_any_brk = np.zeros(M_ex, dtype=np.int8)
    for lo in range(0, M_ex, 80_000):
        hi = min(M_ex, lo + 80_000)
        tc, jc = ex_ti[lo:hi], ex_jj[lo:hi]
        mem = (sub_mask[tc, jc, None] & bits[None, :]) != 0
        m_big = mem & (sub_nc[tc] >= 5.0)
        mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
        hs = mem_eff.any(axis=1)
        sc = np.where(mem_eff, sub_t4[tc] + 1e-4 * sub_t2[tc], -1e9)
        bi = np.argmax(sc, axis=1)
        bs_t4 = np.where(hs, sub_t4[tc, bi], sw2_t4[tc, ex_s2_safe[lo:hi]])
        w_t4 = sw2_t4[tc, ex_s2_safe[lo:hi]]
        ex_t2_bsub_t4[lo:hi] = bs_t4
        ex_t2_dual_t4[lo:hi] = np.maximum(bs_t4, w_t4)
        abk = (mem_eff & sub_brk[tc]).any(axis=1)
        ex_t2_any_brk[lo:hi] = np.where(hs, abk, sw2_brk[tc, ex_s2_safe[lo:hi]] > 0.5).astype(np.int8)
    del sub_mask, sub_t2, sub_t4, sub_nc, sub_brk

    ex_amt_t = np.maximum(amt_yi[ex_ti, ex_jj], 0.05)
    ex_dict: dict[str, Any] = {
        "date": ex_dates.astype("<U10"),
        "code6": ex_codes.astype("<U6"),
        "sig_ti": ex_ti,
        "j": ex_jj,
        "buyable_t1o": np.ones(M_ex, dtype=np.int8),
        "reg_risk_10d": reg_risk[ex_ti, ex_jj].astype(np.float32),
        "is_zt": np.zeros(M_ex, dtype=np.int8),
        "is_yizi": np.zeros(M_ex, dtype=np.int8),
        "is_20cm": (board_id[ex_jj] >= 2).astype(np.int8),
        "streak": np.zeros(M_ex, dtype=np.float32),
        "ret": ret[ex_ti, ex_jj],
        "ret_5d": r5[ex_ti, ex_jj],
        "ret_10d": r10[ex_ti, ex_jj],
        "ret_20d": r20[ex_ti, ex_jj],
        "ret_60d": r60[ex_ti, ex_jj],
        "dist_ma20": dma20[ex_ti, ex_jj],
        "dist_ma60": dma60[ex_ti, ex_jj],
        "ma_bull_align": ma_bull_m[ex_ti, ex_jj].astype(np.float32),
        "ma20_gt_ma60": ma20_60_m[ex_ti, ex_jj].astype(np.float32),
        "prev_pos_60d_box": ppos60_m[ex_ti, ex_jj],
        "dd_from_20d_high": dd20[ex_ti, ex_jj],
        "hr30_t": np.ones(M_ex, dtype=np.float32),
        "brk_180d": brk180_m[ex_ti, ex_jj],
        "sw2_r5": sw2_r5[ex_ti, ex_s2_safe],
        "sw2_r20": sw2_r20[ex_ti, ex_s2_safe],
        "sw2_dd120": sw2_dd120[ex_ti, ex_s2_safe],
        "sw2_sh_ratio": sw2_sh_ratio[ex_ti, ex_s2_safe],
        "intra_sw2_rk_r1": np.full(M_ex, 0.5, dtype=np.float32),
        "intra_sw2_rk_r20": intra_sw2_rk_r20[ex_ti, ex_jj],
        "days_since_prev_zt": np.full(M_ex, 99.0, dtype=np.float32),
        "stk_amt_mkt_bps": amt_bps[ex_ti, ex_jj].astype(np.float32),
        "stk_rfmv_mkt_ratio": (rfmv_yi[ex_ti, ex_jj] / mkt_amt[ex_ti] * 100.0).astype(np.float32),
        "stk_amt_vs_ma20": amt_vs_ma20[ex_ti, ex_jj].astype(np.float32),
        "real_turn": real_turn[ex_ti, ex_jj].astype(np.float32),
        "real_turn_20d": real_turn_20d[ex_ti, ex_jj].astype(np.float32),
        "turn_20d_mean": turn_20m[ex_ti, ex_jj],
        "stk_lhb_inst_to_amt": (lhb_inst[ex_ti, ex_jj] / ex_amt_t).astype(np.float32),
        "stk_lhb_inst_10d_to_amt20": inst10_ex,
        "fund_cnt": fc_pit[ex_ti, ex_jj],
        "ew_r5": ew_r5[ex_ti],
        "ew_dd20": ew_dd20[ex_ti],
        "csi300_dd120": c3_dd120[ex_ti],
        "mkt_amt_jump": mkt_amt_jump[ex_ti],
        "mkt_zt20_cnt": mkt_zt20_cnt[ex_ti],
        "lhb_lasa_buy_pct": lhb_lasa[ex_ti, ex_jj],
        "lhb_lasa_5d_max": lasa5_ex,
        "climax_mine": climax_m[ex_ti, ex_jj].astype(np.float32),
        "csrk_ret20": csrk_r20[ex_ti, ex_jj],
        "listed_days": listed_d[ex_ti, ex_jj].astype(np.float32),
        "name": np.array([str(names_last[j_v]) for j_v in ex_jj], dtype=object),
        "sw2": np.where(ex_s2 >= 0, sw2_list[ex_s2_safe], "未知").astype(object),
        "tox_90d_t1_0925": tox_t1_ex,
        "pol_dom_5d": np.zeros(M_ex, dtype=np.float32),
        "pol_crack_5d": np.zeros(M_ex, dtype=np.float32),
        "pol_aligned_score": np.zeros(M_ex, dtype=np.float32),
        "pol_macro_shock": np.zeros(M_ex, dtype=np.float32),
        "pol_rescue_10d": np.zeros(M_ex, dtype=np.float32),
        "pol_liq_5d": np.zeros(M_ex, dtype=np.float32),
        "us_cid": np.full(M_ex, -1.0, dtype=np.float32),
        "us_chain_r1": np.zeros(M_ex, dtype=np.float32),
        "us_scissor_20d": np.zeros(M_ex, dtype=np.float32),
        "us_scissor_60d": np.zeros(M_ex, dtype=np.float32),
        "us_chain_ex20": np.zeros(M_ex, dtype=np.float32),
        "t2_dual_t4": ex_t2_dual_t4,
        "t2_bsub_t4": ex_t2_bsub_t4,
        "t2_bsub_bcn08": np.zeros(M_ex, dtype=np.float32),
        "t2_bcn_rel_mkt_2d": np.zeros(M_ex, dtype=np.float32),
        "t2_bsub_sp2": np.zeros(M_ex, dtype=np.float32),
        "t2_bsub_cold_ign": np.zeros(M_ex, dtype=np.float32),
        "kpl_best_cold_ign": np.zeros(M_ex, dtype=np.float32),
        "t2_bsub_ext_zt_sh": np.zeros(M_ex, dtype=np.float32),
        "t2_sw2_ext_yizi_cnt": np.zeros(M_ex, dtype=np.float32),
        "ix_sp_x_lowpos60": np.zeros(M_ex, dtype=np.float32),
        "ix_rel_lag_10d": np.zeros(M_ex, dtype=np.float32),
        "stk_seal_to_fmv_pct": np.zeros(M_ex, dtype=np.float32),
        "intra_sub_fb_time_rk": np.full(M_ex, 99.0, dtype=np.float32),
        "intra_kpl_fb_time_rk": np.full(M_ex, 99.0, dtype=np.float32),
        "t2_any_brk": ex_t2_any_brk,
        "t2_sw2_t4": sw2_t4[ex_ti, ex_s2_safe],
        "t2_sw2_t2": sw2_t2[ex_ti, ex_s2_safe],
        "t2_sw2_rel_5d": sw2_rel5[ex_ti, ex_s2_safe],
        "t2_sw2_sp2": sw2_sp2[ex_ti, ex_s2_safe],
        "t2_sw2_brk": sw2_brk[ex_ti, ex_s2_safe],
        "in_w8": np.zeros(M_ex, dtype=np.int8),
        "fund_cnt_yoy": fc_yoy[ex_ti, ex_jj],
        "prev_yoy_fund_cnt": prev_yoy_fc[ex_ti, ex_jj],
        "fund_yoy_log": fc_yoy_log[ex_ti, ex_jj],
        "hold_pct_float_yoy": hp_yoy[ex_ti, ex_jj],
        "pm_hold": pm_hold[ex_ti, ex_jj],
        "pm_new_or_add": pm_na[ex_ti, ex_jj],
        "pm_chg_pp": pm_wc[ex_ti, ex_jj],
        "pm_prev4q_max": pm_p4[ex_ti, ex_jj],
        "sw2_pct_r20": sw2_pct_r20[ex_ti, ex_s2_safe],
        "sw2_pct_r5": sw2_pct_r5[ex_ti, ex_s2_safe],
        "sw2_pct_t4": sw2_pct_t4[ex_ti, ex_s2_safe],
        "sw2_pct_t2": sw2_pct_t2[ex_ti, ex_s2_safe],
        "csrk_ret60": csrk_r60[ex_ti, ex_jj],
    }
    df_ex = pd.DataFrame(ex_dict)
    del ex_dict, ex_ti, ex_jj, w8_ti, w8_jj, w8_s2, ex_s2, ex_s2_safe
    del lasa5_ex, inst10_ex, tox_t1_ex, ex_t2_dual_t4, ex_t2_bsub_t4, ex_t2_any_brk, ex_amt_t
    del ret, r5, r10, r20, r60, dd20, dma20, dma60, turn_20m, turn_pct, lock_pct, amt20_yi, rfmv_yi
    del lhb_inst, lhb_lasa, listed_d, fc_pit, prev_yoy_fc, fc_yoy, fc_qoq_raw, hp_yoy, fc_yoy_log
    del pm_hold, pm_na, pm_wc, pm_p4, brk180_m, ppos60_m, ma20_60_m, ma_bull_m, climax_m
    del intra_sw2_rk_r20, csrk_r20, csrk_r60, sw2_r1, sw2_r5, sw2_r20, sw2_sh5, sw2_sh_ratio, sw2_idx
    del sw2_dd120, sw2_pct_r20, sw2_pct_r5, sw2_pct_t4, sw2_pct_t2, sw2_t2, sw2_t4, sw2_rel5, sw2_sp2, sw2_brk
    del sw2_n, sw2_amt_sh, ah, al, ac_ff, is_zt, amt_yi, amt_vs_ma20, real_turn, real_turn_20d
    del stock_sw2, in_w8_grid, rot_cand_mask, mkt_amt
    gc.collect()
    pa.default_memory_pool().release_unused()

    df_all = pd.concat([df_w8, df_ex], ignore_index=True)
    del df_w8, df_ex
    df_all = df_all.sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    n_all = len(df_all)

    # Save sharded feature parquet (< 30 MB / shard) without duplicating DataFrame in RAM
    cols_save = {c: df_all.pop(c).to_numpy() for c in list(df_all.columns)}
    del df_all
    gc.collect()
    save_cols_parquet_sharded(cols_save, CACHE_DIR / f"w10_feat_{mode}.parquet", n_all, chunk_rows=90_000)

    # Keep only index arrays needed for forward outcomes & free the 80 feature columns
    ti_all = cols_save["sig_ti"].astype(np.int32)
    jj_all = cols_save["j"].astype(np.int32)
    ds_all = cols_save["date"].astype("<U10")
    c6_all = cols_save["code6"].astype("<U6")
    del cols_save
    gc.collect()
    pa.default_memory_pool().release_unused()

    # 5. Causal Forward Outcomes (30 bps net) for Daily-EW evaluation (skip for trunc if unused, or build for iv/full)
    if mode in ("iv", "full"):
        c_buy, c_sell = calc_fee_rates(30.0)
        M_tot = n_all
        ent_ti = ti_all + 1
        ok_in = (ent_ti < T - 1) & ht[np.minimum(ent_ti, T - 1), jj_all] & buyable_open[np.minimum(ent_ti, T - 1), jj_all]
        p_in = np.where(ok_in, ao[np.minimum(ent_ti, T - 1), jj_all], np.nan)
        ok_in &= np.isfinite(p_in) & (p_in > 0)
        pac = np.load(W8_CACHE / f"w8_px_pac_{tag}.npz", allow_pickle=False)["pac"][:T]
        p_prev = pac[np.minimum(ent_ti, T - 1), jj_all]
        del pac
        gap_pct = np.where((p_prev > 0) & np.isfinite(p_prev) & np.isfinite(p_in), (p_in / p_prev - 1.0) * 100.0, np.nan).astype(np.float32)

        fwd_cols: dict[str, Any] = {
            "date": ds_all,
            "code6": c6_all,
            "gap_pct": gap_pct,
        }
        for h in (5, 8, 10, 15, 20):
            arr = np.full(M_tot, np.nan, dtype=np.float32)
            for ri in np.flatnonzero(ok_in):
                et = int(ent_ti[ri]); m = int(jj_all[ri])
                xt = min(et + h, T - 1)
                while xt < T - 1 and (not (ht[xt, m] and sellable_open[xt, m] and np.isfinite(ao[xt, m]) and ao[xt, m] > 0)):
                    xt += 1
                if xt > et and ht[xt, m] and sellable_open[xt, m] and np.isfinite(ao[xt, m]) and ao[xt, m] > 0:
                    arr[ri] = float((ao[xt, m] * (1.0 - c_sell)) / (p_in[ri] * (1.0 + c_buy)) - 1.0)
            fwd_cols[f"fwd_{h}d"] = arr
        pd.DataFrame(fwd_cols).to_parquet(CACHE_DIR / f"w10_fwd_{mode}.parquet", index=False, compression="zstd")
        del fwd_cols, ti_all, jj_all, ds_all, c6_all, ent_ti, ok_in, p_in, p_prev, gap_pct
        gc.collect()

        # Full clean active buyable A-share daily EW benchmark (for pure stock-selection alpha!)
        mkt_ok = (
            clean_base & ht & (~is_st)
            & np.concatenate([buyable_open[1:], np.zeros((1, N), dtype=bool)], axis=0)
            & (reg_risk == 0) & (tox_90 == 0) & (~is_yz) & (amt_bps >= 0.35)
        )
        mkt_ok[-1, :] = False
        mkt_rows = []
        for t in range(T - 2):
            js = np.flatnonzero(mkt_ok[t])
            if not len(js):
                mkt_rows.append({"date": cal[t], "n_pool": 0, "ew_5d": np.nan, "ew_8d": np.nan, "ew_10d": np.nan, "ew_15d": np.nan, "ew_20d": np.nan})
                continue
            et = t + 1
            p_e = ao[et, js]
            ok_e = np.isfinite(p_e) & (p_e > 0)
            js, p_e = js[ok_e], p_e[ok_e]
            rec_d: dict[str, Any] = {"date": cal[t], "n_pool": int(len(js))}
            for h in (5, 8, 10, 15, 20):
                xt0 = min(et + h, T - 1)
                # Fast vectorized exit (defer only non-sellable few)
                can_s = ht[xt0, js] & sellable_open[xt0, js] & np.isfinite(ao[xt0, js]) & (ao[xt0, js] > 0)
                p_x = np.where(can_s, ao[xt0, js], np.nan)
                for ii in np.flatnonzero(~can_s):
                    m = int(js[ii]); xt = xt0
                    while xt < T - 1 and (not (ht[xt, m] and sellable_open[xt, m] and np.isfinite(ao[xt, m]) and ao[xt, m] > 0)):
                        xt += 1
                    if xt > et and ht[xt, m] and sellable_open[xt, m] and np.isfinite(ao[xt, m]) and ao[xt, m] > 0:
                        p_x[ii] = ao[xt, m]
                rets_h = (p_x * (1.0 - c_sell)) / (p_e * (1.0 + c_buy)) - 1.0
                rec_d[f"ew_{h}d"] = float(np.nanmean(rets_h)) if np.isfinite(rets_h).any() else np.nan
            mkt_rows.append(rec_d)
        pd.DataFrame(mkt_rows).to_parquet(CACHE_DIR / f"w10_mkt_ew_{mode}.parquet", index=False, compression="zstd")

    print(f"[W10 Pool {mode} DONE] rows={n_all:,} in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 6000.0, f"RSS too high: {rss_mb()}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["iv", "trunc", "full"])
    ap.add_argument("--audit-months-only", action="store_true")
    args = ap.parse_args()
    build_pool(args.mode, audit_months_only=args.audit_months_only)

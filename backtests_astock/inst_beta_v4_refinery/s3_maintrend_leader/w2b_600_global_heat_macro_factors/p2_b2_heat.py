#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p2_b2_heat.py
Domain 2 (`B2_3Layer_Heat_EarlyIgnition`, 108 factors, `ALT_5Y_2021_2026`):
  - Strictly PIT 2016-2020 = NaN (`add_21`, zero pre-2021 zero-filling!)
  - Sources: `pit_flash_ir_industry_heat_2021_2026.parquet` (filtered `<= cutoff`) + `cninfo_ir_qa_5y_pit.db` (`<= T 15:00`) + `sw2_id`
  - Key mechanics:
    * 3-layer institutional lead minus retail lag (`inst_lead_minus_retail_lag_3layer`, `_t1`, SW2 & SUB_THEME)
    * Low-position telegraphic flash & IR ignition slope (`flash_share_5d - 60d/120d`, `ir_surge`, `overnight_burst`)
    * De-drifted `sector_share` slope & multi-day hot streak (`top5_days_in_20d`, `top3_streak_days`)
    * Inverted-U sweet-zone heat avoiding retail 95th-percentile euphoria (`retail_lag_pct_rank < 0.90`, `flash_share <= p95`)
    * Hot early-inst sector leader x intra-SW2 stock relative strength / low-crowding / washout pullback
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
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
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2b_common import (
    DATA_DIR,
    RAW_CACHE_FULL,
    S3_W2B_DIR,
    SUBTHEME_KW_PATTERNS,
    SW2_TO_SUBTHEMES,
    TMP_SLICE_DIR,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    lag_mat,
    load_arr,
    load_raw_ctx,
    map_pub_dt_to_idx,
    rolling_mean,
    rolling_sum,
    sqlite_ro,
    within_group_rank_pct,
)


def _build_pit_subtheme_and_ir(
    ctx: dict,
    sw2_rel: np.ndarray,
    sw2_names: list[str],
    sub_ids: list[str],
    rel_21: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build strictly causal `(M21, N)` SUB_THEME primary/secondary indices and stock IR QA activity."""
    cutoff = str(ctx["cutoff"])
    dates_ev = ctx["dates_ev"]
    i21 = ctx["i21_ev"]
    dates_21 = dates_ev[i21:]
    T21, N = len(dates_21), ctx["N"]
    c6_j = ctx["c6_to_j"]
    sub_to_id = {sid: idx for idx, sid in enumerate(sub_ids)}

    sw2_p1 = np.full(len(sw2_names) + 5, -1, dtype=np.int16)
    sw2_p2 = np.full(len(sw2_names) + 5, -1, dtype=np.int16)
    for wid, wname in enumerate(sw2_names):
        subs = SW2_TO_SUBTHEMES.get(wname, [])
        if len(subs) >= 1 and subs[0] in sub_to_id:
            sw2_p1[wid] = sub_to_id[subs[0]]
        if len(subs) >= 2 and subs[1] in sub_to_id:
            sw2_p2[wid] = sub_to_id[subs[1]]

    # Causal IR QA window starting 65 trading days before 2021-01-04 so 60d rolling is warm at 2021-01-04
    buf_i0 = max(0, i21 - 70)
    dates_buf = dates_ev[buf_i0:]
    T_buf = len(dates_buf)
    sl_21 = i21 - buf_i0
    ir_cnt_buf = np.zeros((T_buf, N), dtype=np.float32)

    compiled = [(sub_to_id[sid], re.compile(pat)) for sid, pat in SUBTHEME_KW_PATTERNS if sid in sub_to_id]
    stock_sub_events: dict[int, list[tuple[int, int]]] = defaultdict(list)

    conn = sqlite_ro(DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    cur = conn.execute(
        "SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa "
        "WHERE substr(pub_datetime_cst,1,10) <= ? AND fetch_status='DONE'",
        (cutoff,),
    )
    rows = cur.fetchmany(3000)
    while rows:
        pdts = np.array([r[1] or "" for r in rows], dtype=object)
        eod_buf = map_pub_dt_to_idx(pdts, dates_buf, "15:00:00")
        for i, (c6, _pdt, title, full_text) in enumerate(rows):
            bi = int(eod_buf[i])
            if bi < 0 or bi >= T_buf:
                continue
            cj = c6_j.get(str(c6).zfill(6))
            if cj is None:
                continue
            ir_cnt_buf[bi, cj] += 1.0
            txt = f"{title or ''}\n{(full_text or '')[:1200]}"
            best_sid, best_hits = -1, 0
            for sid_idx, rx in compiled:
                h = len(rx.findall(txt))
                if h > best_hits:
                    best_hits, best_sid = h, sid_idx
            if best_sid >= 0 and best_hits >= 2:
                ei_21 = bi - sl_21
                stock_sub_events[cj].append((ei_21, best_sid))
        rows = cur.fetchmany(3000)
    conn.close()

    # Compute full daily (T21, N) int16 sub1/sub2 so chunked cache_selected matches slice 100% identically!
    sw2_full = load_arr(ctx, "sw2_id", start_ev=i21).astype(np.int16)
    clip_sw2 = np.clip(sw2_full, 0, len(sw2_names))
    sub1_full = np.where(sw2_full >= 0, sw2_p1[clip_sw2], -1).astype(np.int16)
    sub2_full = np.where(sw2_full >= 0, sw2_p2[clip_sw2], -1).astype(np.int16)
    del sw2_full, clip_sw2

    for cj, evs in stock_sub_events.items():
        evs.sort(key=lambda x: x[0])
        for ei_21, sid_idx in evs:
            t0_fill = max(0, ei_21)
            if t0_fill < T21 and sub1_full[t0_fill, cj] != sid_idx:
                sub2_full[t0_fill:, cj] = sub1_full[t0_fill:, cj]
                sub1_full[t0_fill:, cj] = sid_idx

    sub1_rel = sub1_full[rel_21].copy()
    sub2_rel = sub2_full[rel_21].copy()
    del sub1_full, sub2_full

    ir_5d = rolling_sum(ir_cnt_buf, 5, min_p=1)[sl_21 + rel_21].astype(np.float32)
    ir_20d = rolling_sum(ir_cnt_buf, 20, min_p=1)[sl_21 + rel_21].astype(np.float32)
    ir_60d = rolling_sum(ir_cnt_buf, 60, min_p=1)[sl_21 + rel_21].astype(np.float32)
    del ir_cnt_buf
    gc.collect()
    return sub1_rel, sub2_rel, (ir_5d, ir_20d, ir_60d)


def build_domain2_heat(
    ctx: dict,
    collector: FactorCollector,
    out_idx: np.ndarray | None = None,
) -> None:
    t0 = time.time()
    cutoff = str(ctx["cutoff"])
    dates_ev = ctx["dates_ev"]
    i21 = ctx["i21_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    dates_21 = dates_ev[i21:]
    T21 = len(dates_21)
    d21_map = {str(d): i for i, d in enumerate(dates_21)}
    print(f"[S3-W2B-B2] Building Domain 2 (B2_3Layer_Heat_EarlyIgnition, 108 factors, T21={T21})...", flush=True)

    sw2_names = ctx["sw_vocab"]["sw2"]
    sw2_map = {nm: i for i, nm in enumerate(sw2_names)}
    n_sw2 = len(sw2_names)

    heat_cols_want = [
        "trade_date", "theme_layer", "theme_id", "theme_name",
        "flash_avail_flag", "ir_avail_flag", "retail_avail_flag", "broker_report_avail_flag",
        "flash_cnt", "flash_share", "flash_share_5d", "flash_share_20d", "flash_share_60d", "flash_share_120d",
        "overnight_share", "overnight_burst", "surge_ratio_5d_vs_60d", "share_surge_5d_vs_120d",
        "heat_z_20d", "heat_z_60d", "mainline_20d_z120", "flash_1d_z_60d",
        "share_pct_rank_5d", "surge_pct_rank_60d", "top3_streak_days", "top3_streak_20d", "top5_days_in_20d", "top5_days_in_60d",
        "ir_cnt_5d", "ir_cnt_20d", "ir_share_5d", "ir_share_20d", "ir_share_60d", "ir_share_surge_20v60", "ir_surge_z_60d",
        "flash_x_ir_resonance", "broker_report_share", "broker_report_share_z_60d", "broker_first_cov_share",
        "inst_ind_lead_z", "retail_sector_share", "retail_lag_z", "inst_lead_minus_retail_lag",
        "inst_lead_pct_rank", "retail_lag_pct_rank", "early_inst_golden_flag",
        "inst_ind_lead_z_3layer", "inst_lead_minus_retail_lag_3layer",
        "flash_share_5d_t1", "heat_z_60d_t1", "mainline_20d_z120_t1", "surge_ratio_5d_vs_60d_t1",
        "ir_surge_z_60d_t1", "flash_x_ir_resonance_t1", "inst_ind_lead_z_3layer_t1", "inst_lead_minus_retail_lag_3layer_t1",
        "early_inst_golden_flag_t1", "sw2_ew_ret_5d", "sw2_ew_ret_20d",
    ]
    df_h = pq.read_table(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet", columns=heat_cols_want).to_pandas()
    df_h["trade_date"] = df_h["trade_date"].astype(str).str.slice(0, 10)
    # STRICT PHYSICAL TRUNCATION
    df_h = df_h[df_h["trade_date"] <= cutoff].copy()
    df_h["t21"] = df_h["trade_date"].map(d21_map).fillna(-1).astype(np.int32)
    df_h = df_h[df_h["t21"] >= 0]

    sub_ids = sorted(df_h.loc[df_h["theme_layer"] == "SUB_THEME", "theme_id"].dropna().unique().tolist())
    sub_map = {s: i for i, s in enumerate(sub_ids)}
    n_sub = len(sub_ids)

    num_cols = [c for c in heat_cols_want if c not in ("trade_date", "theme_layer", "theme_id", "theme_name")]
    sw2_t = {c: np.full((T21, n_sw2 + 1), np.nan, dtype=np.float32) for c in num_cols}
    sub_t = {c: np.full((T21, n_sub + 1), np.nan, dtype=np.float32) for c in num_cols}

    df_sw = df_h[df_h["theme_layer"] == "SW2"].copy()
    df_sw["sid"] = df_sw["theme_name"].map(sw2_map).fillna(-1).astype(np.int32)
    df_sw = df_sw[df_sw["sid"] >= 0]
    tsw = df_sw["t21"].to_numpy(np.int32)
    ssw = df_sw["sid"].to_numpy(np.int32)
    for c in num_cols:
        sw2_t[c][tsw, ssw] = df_sw[c].to_numpy(np.float32)

    df_sb = df_h[df_h["theme_layer"] == "SUB_THEME"].copy()
    df_sb["sid"] = df_sb["theme_id"].map(sub_map).fillna(-1).astype(np.int32)
    df_sb = df_sb[df_sb["sid"] >= 0]
    tsb = df_sb["t21"].to_numpy(np.int32)
    ssb = df_sb["sid"].to_numpy(np.int32)
    for c in num_cols:
        sub_t[c][tsb, ssb] = df_sb[c].to_numpy(np.float32)
    del df_h, df_sw, df_sb
    gc.collect()

    # Forward-fill small missing gaps across active trading days strictly forward
    for ddict in (sw2_t, sub_t):
        for c, mat in ddict.items():
            ddict[c][:, :-1] = pd.DataFrame(mat[:, :-1]).ffill(limit=5).to_numpy(np.float32)

    # Pre-compute daily sector-level rolling derivatives on tiny (T21, 132) / (T21, 61) matrices!
    for ddict in (sw2_t, sub_t):
        base = ddict["inst_lead_minus_retail_lag_3layer"]
        df_b = pd.DataFrame(base)
        ddict["_lead3_slp5"] = (df_b - df_b.shift(5)).to_numpy(np.float32)
        ddict["_lead3_slp10"] = (df_b - df_b.shift(10)).to_numpy(np.float32)
        ddict["_lead3_ma5"] = df_b.rolling(5, min_periods=2).mean().to_numpy(np.float32)
        ddict["_lead3_ma20"] = df_b.rolling(20, min_periods=8).mean().to_numpy(np.float32)

    assert out_idx is not None
    M_tot = len(out_idx)
    mask21 = out_idx >= i21
    idx_21 = out_idx[mask21]
    rel_21 = idx_21 - i21
    M21 = len(rel_21)

    if M21 == 0:
        empty = np.full((M_tot, N), np.nan, dtype=np.float32)
        for nm in sorted(collector.keep_names or ()):
            if nm.startswith("b2_"):
                collector.add(nm, "B2_3Layer_Heat_EarlyIgnition", empty, coverage_tier="ALT_5Y_2021_2026", coverage_start_date="2021-01-04")
        return

    sw2_21 = load_arr(ctx, "sw2_id", out_idx=idx_21).astype(np.int32)
    sub1_21, sub2_21, (stk_ir5, stk_ir20, stk_ir60) = _build_pit_subtheme_and_ir(ctx, sw2_21, sw2_names, sub_ids, rel_21)

    ht = load_arr(ctx, "has_trade", out_idx=idx_21) > 0
    is_st = load_arr(ctx, "is_st", out_idx=idx_21) > 0
    dl = load_arr(ctx, "days_listed", out_idx=idx_21) >= 60
    rc = load_arr(ctx, "raw_close", out_idx=idx_21)
    a20 = load_arr(ctx, "amt20_yi", out_idx=idx_21)
    trad = ht & (~is_st) & dl & (rc >= 1.2) & np.isfinite(a20) & (a20 >= 2.0)
    del ht, is_st, dl, rc, a20

    ac = load_arr(ctx, "adj_close", out_idx=idx_21)
    ma20 = load_arr(ctx, "ma20", out_idx=idx_21)
    ma60 = load_arr(ctx, "ma60", out_idx=idx_21)
    p120 = load_arr(ctx, "pos_120d", out_idx=idx_21)
    p250 = load_arr(ctx, "pos_250d", out_idx=idx_21)
    dhi120 = load_arr(ctx, "dist_high_120d", out_idx=idx_21)
    dhi250 = load_arr(ctx, "dist_high_250d", out_idx=idx_21)
    r5 = load_arr(ctx, "ret_5d", out_idx=idx_21)
    r20 = load_arr(ctx, "ret_20d", out_idx=idx_21)
    r40 = load_arr(ctx, "ret_40d", out_idx=idx_21)
    r60 = load_arr(ctx, "ret_60d", out_idx=idx_21)
    amtr = load_arr(ctx, "amt_ratio_20d", out_idx=idx_21)
    a5v20 = load_arr(ctx, "amt5_vs_amt20", out_idx=idx_21)
    trn20 = load_arr(ctx, "turn_20d", out_idx=idx_21)
    vol60 = load_arr(ctx, "vol_60d", out_idx=idx_21)
    wash = load_arr(ctx, "washout_dn_up_10d", out_idx=idx_21)
    upsh = load_arr(ctx, "upper_shadow_5d", out_idx=idx_21)

    bull_20_60 = np.where(trad & np.isfinite(ma20) & np.isfinite(ma60) & (ma20 > ma60) & (ac > ma60), 1.0, 0.0).astype(np.float32)
    del ac, ma20, ma60

    low_120 = np.clip(1.0 - p120, 0.0, 1.0).astype(np.float32)
    low_250 = np.clip(1.0 - p250, 0.0, 1.0).astype(np.float32)
    rk_low_pos = np.nan_to_num(1.0 - cs_rank_pct(p120, trad), nan=0.5).astype(np.float32)
    rk_low_vol = np.nan_to_num(1.0 - cs_rank_pct(vol60, trad), nan=0.5).astype(np.float32)
    rk_low_trn = np.nan_to_num(1.0 - cs_rank_pct(trn20, trad), nan=0.5).astype(np.float32)
    rk_shrink = np.nan_to_num(1.0 - cs_rank_pct(a5v20, trad), nan=0.5).astype(np.float32)
    rk_wash = np.nan_to_num(cs_rank_pct(1.0 / np.clip(wash, 0.2, 5.0), trad), nan=0.5).astype(np.float32)
    rk_clean_k = np.nan_to_num(1.0 - cs_rank_pct(upsh, trad), nan=0.5).astype(np.float32)
    rk_r60_in = np.nan_to_num(within_group_rank_pct(r60, sw2_21, trad, unk_id=-1), nan=0.5).astype(np.float32)
    rk_r20_in = np.nan_to_num(within_group_rank_pct(r20, sw2_21, trad, unk_id=-1), nan=0.5).astype(np.float32)
    rk_dhi120_in = np.nan_to_num(within_group_rank_pct(dhi120, sw2_21, trad, unk_id=-1), nan=0.5).astype(np.float32)
    rk_lowtrn_in = np.nan_to_num(1.0 - within_group_rank_pct(trn20, sw2_21, trad, unk_id=-1), nan=0.5).astype(np.float32)

    stk_ir_acc = ((stk_ir5 / 5.0 + 0.05) / (stk_ir60 / 60.0 + 0.05)).astype(np.float32)
    stk_ir_20_60 = ((stk_ir20 / 20.0 + 0.05) / (stk_ir60 / 60.0 + 0.05)).astype(np.float32)

    rows_i = rel_21[:, None].astype(np.int32)
    sw2_idx = np.where((sw2_21 >= 0) & (sw2_21 < n_sw2), sw2_21, n_sw2)
    sub1_idx = np.where((sub1_21 >= 0) & (sub1_21 < n_sub), sub1_21, n_sub)
    sub2_idx = np.where((sub2_21 >= 0) & (sub2_21 < n_sub), sub2_21, n_sub)

    def _sw2(col: str) -> np.ndarray:
        return sw2_t[col][rows_i, sw2_idx].astype(np.float32)

    def _sub(col: str) -> np.ndarray:
        v1 = sub_t[col][rows_i, sub1_idx]
        v2 = sub_t[col][rows_i, sub2_idx]
        return np.where(np.isfinite(v1) & np.isfinite(v2), 0.7 * v1 + 0.3 * v2, np.where(np.isfinite(v1), v1, v2)).astype(np.float32)

    def _blend(col: str, w_sw: float = 0.5) -> np.ndarray:
        a, b = _sw2(col), _sub(col)
        return np.where(np.isfinite(a) & np.isfinite(b), w_sw * a + (1.0 - w_sw) * b, np.where(np.isfinite(a), a, b)).astype(np.float32)

    def _emit(nm: str, raw_mat: np.ndarray, desc: str, gr: str = "continuous") -> None:
        out_m = np.full((M_tot, N), np.nan, dtype=np.float32)
        if M21 > 0:
            out_m[mask21] = np.where(trad, raw_mat, np.nan).astype(np.float32)
        collector.add(
            nm, "B2_3Layer_Heat_EarlyIgnition", out_m,
            desc=desc, granularity=gr,
            coverage_tier="ALT_5Y_2021_2026", coverage_start_date="2021-01-04",
        )

    # Core 3-layer & heat arrays (kept compact)
    lead3_sw = _sw2("inst_lead_minus_retail_lag_3layer")
    lead3_sb = _sub("inst_lead_minus_retail_lag_3layer")
    lead3_bl = np.where(np.isfinite(lead3_sw) & np.isfinite(lead3_sb), 0.5 * lead3_sw + 0.5 * lead3_sb, np.where(np.isfinite(lead3_sw), lead3_sw, lead3_sb)).astype(np.float32)
    lead3_t1_bl = _blend("inst_lead_minus_retail_lag_3layer_t1")
    lead2_sw = _sw2("inst_lead_minus_retail_lag")
    lead2_sb = _sub("inst_lead_minus_retail_lag")
    inst3_sw = _sw2("inst_ind_lead_z_3layer")
    inst3_sb = _sub("inst_ind_lead_z_3layer")
    inst3_bl = np.where(np.isfinite(inst3_sw) & np.isfinite(inst3_sb), 0.5 * inst3_sw + 0.5 * inst3_sb, np.where(np.isfinite(inst3_sw), inst3_sw, inst3_sb)).astype(np.float32)
    ret_rk_sw = _sw2("retail_lag_pct_rank")
    ret_rk_sb = _sub("retail_lag_pct_rank")
    ret_rk_bl = np.where(np.isfinite(ret_rk_sw) & np.isfinite(ret_rk_sb), 0.5 * ret_rk_sw + 0.5 * ret_rk_sb, np.where(np.isfinite(ret_rk_sw), ret_rk_sw, ret_rk_sb)).astype(np.float32)
    inst_rk_bl = _blend("inst_lead_pct_rank")
    hz60_sw = _sw2("heat_z_60d")
    hz60_sb = _sub("heat_z_60d")
    hz60_bl = np.where(np.isfinite(hz60_sw) & np.isfinite(hz60_sb), 0.5 * hz60_sw + 0.5 * hz60_sb, np.where(np.isfinite(hz60_sw), hz60_sw, hz60_sb)).astype(np.float32)
    fsh5_sw = _sw2("flash_share_5d")
    fsh60_sw = _sw2("flash_share_60d")
    fsh120_sw = _sw2("flash_share_120d")
    fsh5_sb = _sub("flash_share_5d")
    fsh60_sb = _sub("flash_share_60d")
    gold_sw = _sw2("early_inst_golden_flag")
    gold_sb = _sub("early_inst_golden_flag")
    res_sw = _sw2("flash_x_ir_resonance")
    res_sb = _sub("flash_x_ir_resonance")

    non_euph_95 = (np.nan_to_num(ret_rk_bl, nan=0.5) < 0.90).astype(np.float32)
    non_euph_soft = np.clip(1.0 - np.maximum(0.0, np.nan_to_num(ret_rk_bl, nan=0.5) - 0.70) / 0.30, 0.0, 1.0).astype(np.float32)

    # === Group A (1..24): 3-Layer Inst Lead minus Retail Lag ===
    _emit("b2_h01_3layer_lead_sw2", lead3_sw, "SW2 3-layer inst lead minus retail lag")
    _emit("b2_h02_3layer_lead_sub", lead3_sb, "SUB_THEME 3-layer inst lead minus retail lag")
    _emit("b2_h03_3layer_lead_blend", lead3_bl, "SW2+SUB_THEME blended 3-layer inst lead minus retail lag")
    _emit("b2_h04_3layer_lead_t1_blend", lead3_t1_bl, "T-1 lagged 3-layer inst lead minus retail lag")
    _emit("b2_h05_2layer_lead_sw2", lead2_sw, "SW2 2-layer inst lead minus retail lag")
    _emit("b2_h06_2layer_lead_sub", lead2_sb, "SUB_THEME 2-layer inst lead minus retail lag")
    _emit("b2_h07_3layer_inst_z_sw2", inst3_sw, "SW2 3-layer institutional lead z-score")
    _emit("b2_h08_3layer_inst_z_sub", inst3_sb, "SUB_THEME 3-layer institutional lead z-score")
    _emit("b2_h09_3layer_inst_z_blend", inst3_bl, "Blended 3-layer institutional lead z-score")
    _emit("b2_h10_3layer_inst_z_t1", _blend("inst_ind_lead_z_3layer_t1"), "T-1 3-layer institutional lead z-score")
    _emit("b2_h11_3layer_lead_slp5", _blend("_lead3_slp5"), "5d acceleration of 3-layer inst lead minus retail lag")
    _emit("b2_h12_3layer_lead_slp10", _blend("_lead3_slp10"), "10d acceleration of 3-layer inst lead minus retail lag")
    _emit("b2_h13_3layer_lead_ma5", _blend("_lead3_ma5"), "5d smoothed 3-layer inst lead minus retail lag")
    _emit("b2_h14_3layer_lead_x_lowpos", lead3_bl * low_120, "3-layer inst lead x stock 120d low-pos")
    _emit("b2_h15_3layer_lead_x_low250", lead3_bl * low_250, "3-layer inst lead x stock 250d low-pos")
    _emit("b2_h16_3layer_lead_x_sw2_rs", lead3_sw * rk_r60_in, "3-layer inst lead x within-SW2 60d relative strength")
    _emit("b2_h17_3layer_lead_x_sw2_brk", lead3_sw * rk_dhi120_in, "3-layer inst lead x within-SW2 120d breakout leader")
    _emit("b2_h18_3layer_lead_x_lowtrn", lead3_bl * rk_low_trn, "3-layer inst lead x low turnover uncrowded stock")
    _emit("b2_h19_3layer_lead_x_lowvol", lead3_bl * rk_low_vol, "3-layer inst lead x low-volatility steady leader")
    _emit("b2_h20_3layer_lead_x_trend", lead3_bl * bull_20_60, "3-layer inst lead x MA20>MA60 uptrend")
    _emit("b2_h21_3layer_lead_x_clean_k", lead3_bl * rk_clean_k, "3-layer inst lead x clean-candle absorption")
    _emit("b2_h22_3layer_lead_x_washout", lead3_bl * rk_wash, "3-layer inst lead x washout shrink-down volume")
    _emit("b2_h23_3layer_sub_minus_sw2", lead3_sb - lead3_sw, "SUB_THEME minus SW2 3-layer lead niche divergence")
    _emit("b2_h24_early_gold_3layer_x_rs", (0.5 * gold_sw + 0.5 * gold_sb) * (0.5 + rk_r60_in), "Early institutional golden flag x intra-sector RS")

    # === Group B (25..50): Flash & IR Low-Position Ignition Slopes ===
    _emit("b2_h25_flash_dedrift_5v60_sw2", fsh5_sw - fsh60_sw, "SW2 flash share de-drifted slope (5d - 60d)")
    _emit("b2_h26_flash_dedrift_5v120_sw2", fsh5_sw - fsh120_sw, "SW2 flash share de-drifted slope (5d - 120d)")
    _emit("b2_h27_flash_dedrift_5v60_sub", fsh5_sb - fsh60_sb, "SUB_THEME flash share de-drifted slope (5d - 60d)")
    _emit("b2_h28_flash_slp5_x_lowpos", (fsh5_sw - fsh60_sw) * low_120, "Flash share 5d-60d ignition x 120d low-pos")
    _emit("b2_h29_flash_slp120_x_low250", _sw2("share_surge_5d_vs_120d") * low_250, "Flash share 5v120 surge x 250d low-pos")
    _emit("b2_h30_surge_5v60_sw2", _sw2("surge_ratio_5d_vs_60d"), "SW2 flash surge ratio 5d vs 60d")
    _emit("b2_h31_surge_5v60_sub", _sub("surge_ratio_5d_vs_60d"), "SUB_THEME flash surge ratio 5d vs 60d")
    _emit("b2_h32_surge_5v60_x_lowpos", _blend("surge_ratio_5d_vs_60d") * rk_low_pos, "Blended flash 5v60 surge x stock low-pos rank")
    _emit("b2_h33_overnight_burst_sw2", _sw2("overnight_burst"), "SW2 overnight/BMO flash burst")
    _emit("b2_h34_overnight_burst_sub", _sub("overnight_burst"), "SUB_THEME overnight/BMO flash burst")
    _emit("b2_h35_overnight_burst_x_lowpos", _blend("overnight_burst") * low_120 * non_euph_soft, "Overnight flash burst x low-pos x anti-euphoria")
    _emit("b2_h36_overnight_share_x_sw2_rs", _blend("overnight_share") * rk_r20_in, "Overnight news concentration x intra-SW2 20d leader")
    _emit("b2_h37_ir_share_slp_5v60_sw2", _sw2("ir_share_5d") - _sw2("ir_share_60d"), "SW2 IR share de-drifted slope (5d - 60d)")
    _emit("b2_h38_ir_share_slp_5v60_sub", _sub("ir_share_5d") - _sub("ir_share_60d"), "SUB_THEME IR share de-drifted slope (5d - 60d)")
    _emit("b2_h39_ir_surge20v60_sw2", _sw2("ir_share_surge_20v60"), "SW2 IR share surge 20d vs 60d")
    _emit("b2_h40_ir_surge_z60_blend", _blend("ir_surge_z_60d"), "Blended IR surge 60d z-score")
    _emit("b2_h41_ir_surge_z60_x_lowpos", _blend("ir_surge_z_60d") * low_120, "IR surge 60d z-score x stock 120d low-pos")
    _emit("b2_h42_ir_surge_t1_x_trend", _blend("ir_surge_z_60d_t1") * bull_20_60, "T-1 IR surge z-score x MA20>MA60 trend")
    _emit("b2_h43_flash_x_ir_res_sw2", res_sw, "SW2 flash x IR resonance")
    _emit("b2_h44_flash_x_ir_res_sub", res_sb, "SUB_THEME flash x IR resonance")
    _emit("b2_h45_flash_x_ir_res_x_low", (0.5 * res_sw + 0.5 * res_sb) * low_250, "Blended flash x IR resonance x 250d low-pos")
    _emit("b2_h46_stk_ir_acc_5v60", np.log1p(stk_ir_acc) * np.where(stk_ir60 > 0, 1.0, 0.5), "Stock CNINFO IR QA 5d vs 60d ignition acceleration")
    _emit("b2_h47_stk_ir_acc_x_sec_ir", stk_ir_acc * np.clip(_blend("ir_surge_z_60d") + 1.0, 0.0, 4.0), "Stock IR acceleration x sector IR surge resonance")
    _emit("b2_h48_stk_ir_20v60_x_lowpos", stk_ir_20_60 * rk_low_pos, "Stock IR 20v60 acceleration x low-pos")
    _emit("b2_h49_flash_20v60_x_shrink", (_sw2("flash_share_20d") - fsh60_sw) * rk_shrink, "SW2 20v60 heat build x stock shrink-vol consolidation")
    _emit("b2_h50_mainline_z120_x_lowpos", _blend("mainline_20d_z120") * low_250, "20d mainline heat z120 x 250d low-pos")

    # === Group C (51..78): Inverted-U Sweet-Zone Heat & Retail 95th-Pct Euphoria Shield ===
    fsh_pct_sw = cs_rank_pct(fsh5_sw, trad)
    bell_hz_sw = np.exp(-0.5 * ((np.clip(hz60_sw, -3.0, 4.0) - 1.0) / 1.0) ** 2).astype(np.float32)
    bell_hz_sb = np.exp(-0.5 * ((np.clip(hz60_sb, -3.0, 4.0) - 1.0) / 1.0) ** 2).astype(np.float32)
    bell_hz_bl = np.exp(-0.5 * ((np.clip(hz60_bl, -3.0, 4.0) - 1.0) / 1.0) ** 2).astype(np.float32)
    bell_inst_rk = np.clip(1.0 - np.abs(np.nan_to_num(inst_rk_bl, nan=0.5) - 0.65) * 2.0, 0.0, 1.0).astype(np.float32)
    bell_fsh_rk = np.clip(1.0 - np.abs(np.nan_to_num(_sw2("share_pct_rank_5d"), nan=0.5) - 0.65) * 2.0, 0.0, 1.0).astype(np.float32)
    no_fsh_95 = (np.nan_to_num(fsh_pct_sw, nan=0.5) <= 0.95).astype(np.float32)

    _emit("b2_h51_bell_hz60_sw2", bell_hz_sw * non_euph_95, "Inverted-U SW2 heat_z_60d bell (mu=1.0) x retail<90%")
    _emit("b2_h52_bell_hz60_sub", bell_hz_sb * non_euph_95, "Inverted-U SUB_THEME heat_z_60d bell x retail<90%")
    _emit("b2_h53_bell_hz60_blend_soft", bell_hz_bl * non_euph_soft, "Inverted-U blended heat_z_60d bell x soft euphoria shield")
    _emit("b2_h54_bell_hz60_x_sw2_rs", bell_hz_sw * non_euph_95 * rk_r60_in, "Sweet-zone SW2 heat x intra-SW2 60d leader")
    _emit("b2_h55_bell_hz60_x_lowtrn", bell_hz_bl * non_euph_95 * rk_low_trn, "Sweet-zone heat x low-turnover stock")
    _emit("b2_h56_bell_hz60_x_trend", bell_hz_bl * non_euph_95 * bull_20_60, "Sweet-zone heat x MA20>MA60 uptrend")
    _emit("b2_h57_bell_inst_rk_x_no95", bell_inst_rk * no_fsh_95, "Inverted-U inst_lead_pct_rank (mu=0.65) x flash<=p95")
    _emit("b2_h58_bell_fsh_rk_x_no95", bell_fsh_rk * non_euph_95, "Inverted-U share_pct_rank_5d (mu=0.65) x retail<90%")
    _emit("b2_h59_bell_hz20_sw2", np.exp(-0.5 * ((np.clip(_sw2("heat_z_20d"), -3.0, 4.0) - 0.8) / 1.0) ** 2) * non_euph_soft, "Inverted-U heat_z_20d bell (mu=0.8) x anti-euphoria")
    _emit("b2_h60_sweet_heat_1_25_mask", ((hz60_bl >= 0.3) & (hz60_bl <= 2.2) & (ret_rk_bl < 0.85)).astype(np.float32) * (0.5 + rk_r60_in), "Sweet-zone heat_z in [0.3,2.2] & retail<85% x SW2 leader")
    _emit("b2_h61_anti_retail_p95_spike", -(np.maximum(0.0, ret_rk_bl - 0.85) * (0.5 + np.nan_to_num(p120, nan=0.5))), "Shield against retail euphoria >85% x high stock pos")
    _emit("b2_h62_anti_retail_lag_z_hi", -(np.maximum(0.0, _blend("retail_lag_z") - 1.2) * np.nan_to_num(trn20, nan=1.0)), "Shield against retail_lag_z > 1.2 x high stock turnover")
    _emit("b2_h63_anti_flash_p95_crowding", -((fsh_pct_sw > 0.92).astype(np.float32) * np.maximum(0.0, np.nan_to_num(p120, nan=0.5) - 0.50)), "Shield against SW2 flash_share > p92 crowd chase")
    _emit("b2_h64_anti_retail_share_div", -(np.maximum(0.0, _blend("retail_sector_share") - fsh5_bl if "fsh5_bl" in locals() else _blend("retail_sector_share") - 0.5 * fsh5_sw - 0.5 * fsh5_sb)), "Shield: retail sector share overheating over flash")
    _emit("b2_h65_mainline_bell_x_lowvol", np.exp(-0.5 * ((np.clip(_blend("mainline_20d_z120"), -2.5, 4.0) - 1.2) / 1.0) ** 2) * non_euph_95 * rk_low_vol, "Mainline z120 sweet bell x low-vol stock")
    _emit("b2_h66_top5_days20_sweet", np.clip(1.0 - np.abs(_blend("top5_days_in_20d") - 6.0) / 6.0, 0.0, 1.0) * non_euph_95, "Inverted-U top5 heat days in 20d (sweet=6 days)")
    _emit("b2_h67_top5_days60_sweet", np.clip(1.0 - np.abs(_blend("top5_days_in_60d") - 15.0) / 15.0, 0.0, 1.0) * non_euph_95 * bull_20_60, "Inverted-U top5 heat days in 60d (sweet=15d) x trend")
    _emit("b2_h68_top3_streak_early", np.where((_blend("top3_streak_days") >= 1) & (_blend("top3_streak_days") <= 4), 1.0, 0.0).astype(np.float32) * non_euph_soft * low_120, "Early top3 streak (1-4 days) x low-pos non-euphoria")
    _emit("b2_h69_anti_long_streak_overheat", -np.maximum(0.0, _blend("top3_streak_20d") - 8.0) * np.nan_to_num(p120, nan=0.5), "Shield against >8d top3 streak exhaustion")
    _emit("b2_h70_lead3_gated_no_p95", lead3_bl * non_euph_95 * no_fsh_95, "3-layer inst lead gated by retail<90% & flash<=p95")
    _emit("b2_h71_inst3_gated_no_p95", inst3_bl * non_euph_95 * no_fsh_95, "3-layer inst z gated by retail<90% & flash<=p95")
    _emit("b2_h72_broker_shr_z60_sweet", np.exp(-0.5 * ((np.clip(_blend("broker_report_share_z_60d"), -2.5, 4.0) - 1.0) / 1.0) ** 2) * non_euph_95, "Broker report share z60 inverted-U bell x anti-euphoria")
    _emit("b2_h73_broker_first_cov_shr_x_low", _blend("broker_first_cov_share") * low_120 * non_euph_soft, "Sector broker first-coverage share x stock low-pos")
    _emit("b2_h74_heat_diff_20_vs_60_bell", np.exp(-0.5 * ((np.clip(_sw2("heat_z_20d") - hz60_sw, -2.5, 3.0) - 0.6) / 0.8) ** 2) * non_euph_95, "Heat 20d vs 60d acceleration sweet bell")
    _emit("b2_h75_surgerk_sweet_x_dhi", np.clip(1.0 - np.abs(_blend("surge_pct_rank_60d") - 0.70) * 2.0, 0.0, 1.0) * rk_dhi120_in * non_euph_95, "Surge pct rank sweet (0.70) x intra-SW2 breakout")
    _emit("b2_h76_mainline_t1_bell_x_lowtrn", np.exp(-0.5 * ((np.clip(_blend("mainline_20d_z120_t1"), -2.5, 4.0) - 1.1) / 1.0) ** 2) * rk_low_trn, "T-1 mainline bell x low turnover")
    _emit("b2_h77_inst_pct_minus_ret_pct", np.nan_to_num(inst_rk_bl, nan=0.5) - np.nan_to_num(ret_rk_bl, nan=0.5), "Institutional rank minus retail rank spread")
    _emit("b2_h78_inst_pct_minus_ret_x_brk", (np.nan_to_num(inst_rk_bl, nan=0.5) - np.nan_to_num(ret_rk_bl, nan=0.5)) * rk_dhi120_in, "Inst-minus-retail rank spread x intra-SW2 breakout")

    # === Group D (79..108): Hot Early-Inst Sector x Stock Alpha / Low Crowding / Microstructure ===
    hot_gate = np.clip(lead3_bl * 0.5 + 0.5, 0.0, 1.0) * non_euph_95
    hot_sw_gate = np.clip(lead3_sw * 0.5 + 0.5, 0.0, 1.0) * non_euph_95

    _emit("b2_h79_hot_sw2_x_in_r60", hot_sw_gate * rk_r60_in, "Early-inst hot SW2 x intra-SW2 60d leader")
    _emit("b2_h80_hot_sw2_x_in_r20", hot_sw_gate * rk_r20_in, "Early-inst hot SW2 x intra-SW2 20d leader")
    _emit("b2_h81_hot_sw2_x_in_lowtrn", hot_sw_gate * rk_lowtrn_in, "Early-inst hot SW2 x intra-SW2 low-turnover stealth stock")
    _emit("b2_h82_hot_sw2_x_in_brk120", hot_sw_gate * rk_dhi120_in, "Early-inst hot SW2 x intra-SW2 120d high proximity")
    _emit("b2_h83_hot_sw2_x_laggard_bull", hot_sw_gate * (1.0 - rk_r20_in) * bull_20_60, "Early-inst hot SW2 x uptrending intra-sector catch-up")
    _emit("b2_h84_hot_sw2_x_stk_ir_acc", hot_gate * np.log1p(stk_ir_acc), "Hot early-inst sector x stock IR QA acceleration")
    _emit("b2_h85_hot_sw2_x_stk_ir20", hot_gate * np.log1p(stk_ir20), "Hot early-inst sector x stock 20d IR QA breadth")
    _emit("b2_h86_hot_x_lowpos_bull", hot_gate * low_120 * bull_20_60, "Hot early-inst sector x stock low-pos uptrend")
    _emit("b2_h87_hot_x_lowvol_trend", hot_gate * rk_low_vol * bull_20_60, "Hot early-inst sector x low-vol trend")
    _emit("b2_h88_hot_x_shrink_consol", hot_gate * rk_shrink * rk_clean_k, "Hot early-inst sector x clean shrink-vol consolidation")
    _emit("b2_h89_hot_x_washout_pb", hot_gate * rk_wash * (1.0 - cs_rank_pct(r5, trad)), "Hot early-inst sector x 5d washout pullback")
    _emit("b2_h90_hot_x_amt_ignite", hot_gate * cs_rank_pct(amtr, trad) * low_120, "Hot early-inst sector x low-pos volume ignition")
    _emit("b2_h91_sw2_ew_r20_x_lead3", _sw2("sw2_ew_ret_20d") * np.clip(lead3_sw, 0.0, 3.0), "SW2 20d momentum confirmed by 3-layer inst lead")
    _emit("b2_h92_sw2_ew_r5_pullback_hot", (-_sw2("sw2_ew_ret_5d")) * np.clip(lead3_sw, 0.0, 3.0) * bull_20_60, "Hot inst-led SW2 short 5d sector dip")
    _emit("b2_h93_stk_vs_sw2_mom_x_res", (r20 - _sw2("sw2_ew_ret_20d")) * np.clip(_blend("flash_x_ir_resonance"), 0.0, 4.0) * non_euph_95, "Stock excess over SW2 20d x flash*IR resonance")
    _emit("b2_h94_sw2_vs_stk_laggard_res", (_sw2("sw2_ew_ret_20d") - r20) * np.clip(lead3_sw, 0.0, 3.0) * bull_20_60, "SW2 hot-inst relay catch-up (sector ahead of stock)")
    _emit("b2_h95_lead3_x_avail_layers", lead3_bl * (_sw2("flash_avail_flag") + _sw2("ir_avail_flag") + _sw2("broker_report_avail_flag")) / 3.0, "3-layer inst lead scaled by active source layers")
    _emit("b2_h96_flash_1d_z60_x_lowpos", _blend("flash_1d_z_60d") * low_120 * non_euph_soft, "Single-day flash spike z60 x low-pos anti-euphoria")
    _emit("b2_h97_broker_ir_flash_tri_z", (np.nan_to_num(_blend("broker_report_share_z_60d"), nan=0.0) + np.nan_to_num(_blend("ir_surge_z_60d"), nan=0.0) + np.nan_to_num(hz60_bl, nan=0.0)) / 3.0 * non_euph_95, "Tri-channel z-score (broker+IR+flash) x anti-euphoria")
    _emit("b2_h98_inst_lead_persist_20d", _blend("_lead3_ma20") * non_euph_95, "20d persistent 3-layer inst lead x anti-euphoria")
    _emit("b2_h99_inst_lead_accel_5v20", (_blend("_lead3_ma5") - _blend("_lead3_ma20")) * non_euph_soft, "3-layer inst lead 5d-vs-20d acceleration")
    _emit("b2_h100_ir_vs_retail_z_spread", np.nan_to_num(_blend("ir_surge_z_60d"), nan=0.0) - np.nan_to_num(_blend("retail_lag_z"), nan=0.0), "IR institutional surge z minus retail lag z")
    _emit("b2_h101_flash_vs_retail_z_spread", np.nan_to_num(hz60_bl, nan=0.0) - np.nan_to_num(_blend("retail_lag_z"), nan=0.0), "Flash heat z60 minus retail lag z")
    _emit("b2_h102_sub_minus_sw2_ir_surge", _sub("ir_surge_z_60d") - _sw2("ir_surge_z_60d"), "SUB_THEME minus SW2 IR institutional surge")
    _emit("b2_h103_hot_sub_x_stk_r40", np.clip(lead3_sb * 0.5 + 0.5, 0.0, 1.0) * cs_rank_pct(r40, trad) * non_euph_95, "Hot early-inst SUB_THEME x 40d momentum")
    _emit("b2_h104_hot_sub_x_dhi250", np.clip(lead3_sb * 0.5 + 0.5, 0.0, 1.0) * cs_rank_pct(dhi250, trad) * non_euph_95, "Hot early-inst SUB_THEME x 250d breakout")
    _emit("b2_h105_t1_gold_x_lowtrn_rs", _blend("early_inst_golden_flag_t1") * rk_lowtrn_in * rk_r60_in, "T-1 early golden flag x intra-SW2 low-turn leader")
    _emit("b2_h106_anti_hot_high_turn_trap", -(np.maximum(0.0, np.nan_to_num(ret_rk_bl, nan=0.5) - 0.75) * cs_rank_pct(trn20, trad) * np.nan_to_num(p120, nan=0.5)), "Shield against retail-hot + high-turn + high-pos trap")
    _emit("b2_h107_bell_heat_x_midpos_steady", bell_hz_bl * non_euph_95 * (1.0 - np.abs(np.nan_to_num(p250, nan=0.5) - 0.45) * 1.5).clip(0.0, 1.0) * rk_low_vol, "Sweet-zone heat x mid-low 250d pos x low vol")
    _emit("b2_h108_s3_3layer_heat_master", (0.30 * cs_rank_pct(lead3_bl * non_euph_95, trad) + 0.25 * bell_hz_bl * non_euph_95 + 0.25 * hot_sw_gate * rk_r60_in + 0.20 * cs_rank_pct(res_sw * low_120, trad)).astype(np.float32), "S3 3-layer heat & early-ignition composite")

    del sw2_21, sub1_21, sub2_21, stk_ir5, stk_ir20, stk_ir60, trad, sw2_t, sub_t
    gc.collect()
    check_mem("b2_heat_done")
    print(f"[S3-W2B-B2] Done 108 factors in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--raw-dir", default=str(RAW_CACHE_FULL))
    ap.add_argument("--eval-npz", default=str(S3_W2B_DIR / "s3_w2b_eval_base.npz"))
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--t-start", type=int, default=0)
    ap.add_argument("--t-end", type=int, default=-1)
    ap.add_argument("--manifest-out", default=str(S3_W2B_DIR / "_manifest_B2.json"))
    args = ap.parse_args()

    ctx = load_raw_ctx(Path(args.raw_dir))
    if args.mode == "slice":
        req_idx = np.load(args.eval_npz)["eval_ev_indices"]
    else:
        te = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
        req_idx = np.arange(args.t_start, te, dtype=np.int32)
    keep_names = set(json.loads(Path(args.keep_json).read_text())) if args.keep_json else None

    collector = FactorCollector(
        mode=args.mode, out_dir=Path(args.out_dir),
        eval_ev_indices=req_idx if args.mode == "slice" else None,
        keep_names=keep_names, i21_ev=ctx["i21_ev"], t_start=args.t_start,
    )
    build_domain2_heat(ctx, collector, out_idx=req_idx)
    if args.mode == "slice":
        Path(args.manifest_out).write_text(json.dumps(collector.registry, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
W0-3 Master Builder:
2.45M Flash News + 42k CNINFO IR Q&A + Retail Community (Xueqiu / Guba / Community)
-> Strictly PIT Cross-Sectional Share Panels (2021-2026), 3-Layer Inst-vs-Retail Lead-Lag,
   Unipolar Mainline vs Fast Rotation Regime State Machine, 2024-12-31 Hard Truncation 0.0 Proof,
   and 6-Window Historical Mainline Blind Verification.

Zero yfinance / Zero akshare. All SQLite mode=ro. Peak RSS < 1.8 GB per subprocess.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

BUILDER_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v4_wave0_data_builders")
if str(BUILDER_DIR) not in sys.path:
    sys.path.insert(0, str(BUILDER_DIR))

import w0_3_scanners as sc
import w0_3_theme_dictionary as td

DATA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
OUT_HEAT = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
OUT_REGIME = DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet"
OUT_AUDIT = DATA_DIR / "pit_flash_ir_heat_audit.json"

BLIND_WINDOWS = [
    ("2021_06_08_lithium_semi", "2021-06-01", "2021-08-31", "锂电/新能源/半导体"),
    ("2023_03_05_ai_cpo", "2023-03-01", "2023-05-31", "AI/算力/光模块"),
    ("2024_0924_10_policy_fin_tech", "2024-09-24", "2024-10-31", "券商/政策/科技"),
    ("2025_11_12_space_ai", "2025-11-01", "2025-12-31", "商业航天/AI"),
    ("2026_02_03_energy_res_ai", "2026-02-01", "2026-03-31", "能源/资源/AI"),
    ("2026_04_06_cpo_pcb_mlcc", "2026-04-01", "2026-06-30", "光模块/PCB/MLCC/算力"),
]


def _rolling_sum_valid(mat: np.ndarray, valid: np.ndarray, win: int, min_p: int) -> np.ndarray:
    """Strictly causal rolling sum over valid days only; returns NaN if valid[di] is False or count < min_p."""
    n_d, k = mat.shape
    v_int = valid.astype(np.int32)
    clean = np.where(valid[:, None], mat.astype(np.float64), 0.0)
    cs_v = np.cumsum(v_int)
    cs_x = np.cumsum(clean, axis=0)
    out = np.full((n_d, k), np.nan, dtype=np.float64)
    for di in range(n_d):
        if not valid[di]:
            continue
        lo = di - win
        cnt = int(cs_v[di] - (cs_v[lo] if lo >= 0 else 0))
        if cnt < min_p:
            continue
        s = cs_x[di] - (cs_x[lo] if lo >= 0 else 0.0)
        out[di] = s
    return out


def _rolling_share(cnt_2d: np.ndarray, valid_1d: np.ndarray, win: int, min_p: int) -> np.ndarray:
    """Compute cross-sectional share from rolling window sums across valid days."""
    rs = _rolling_sum_valid(cnt_2d, valid_1d, win, min_p)
    tot = np.nansum(rs, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        sh = np.where(np.isfinite(rs), rs / np.maximum(tot, 1.0), np.nan)
    return sh.astype(np.float64)


def _rolling_prior_mean_std_z(
    val_2d: np.ndarray,
    valid_1d: np.ndarray,
    win: int,
    min_p: int,
    std_floor: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal prior baseline Z-score and mean over [di - win, di - 1] (excluding di).
    Only finite entries where valid_1d is True contribute to baseline.
    """
    n_d, k = val_2d.shape
    ok = valid_1d[:, None] & np.isfinite(val_2d)
    x = np.where(ok, val_2d.astype(np.float64), 0.0)
    c = ok.astype(np.int32)
    cs_c = np.cumsum(c, axis=0)
    cs_x = np.cumsum(x, axis=0)
    cs_x2 = np.cumsum(x * x, axis=0)

    z_out = np.full((n_d, k), np.nan, dtype=np.float32)
    m_out = np.full((n_d, k), np.nan, dtype=np.float32)
    for di in range(1, n_d):
        if not valid_1d[di]:
            continue
        hi = di - 1
        lo = di - win - 1
        cnt = cs_c[hi] - (cs_c[lo] if lo >= 0 else 0)
        sx = cs_x[hi] - (cs_x[lo] if lo >= 0 else 0.0)
        sx2 = cs_x2[hi] - (cs_x2[lo] if lo >= 0 else 0.0)
        enough = (cnt >= min_p) & ok[di]
        if not np.any(enough):
            continue
        cnt_f = np.maximum(cnt, 1).astype(np.float64)
        mu = sx / cnt_f
        var = np.maximum(sx2 / cnt_f - mu * mu, 0.0)
        sd = np.maximum(np.sqrt(var), std_floor)
        z = (x[di] - mu) / sd
        m_out[di, enough] = mu[enough].astype(np.float32)
        z_out[di, enough] = z[enough].astype(np.float32)
    return z_out, m_out


def _rolling_20d_distinct_codes(offsets: np.ndarray, code_ids: np.ndarray, n_d: int, win: int = 20) -> np.ndarray:
    """Exact causal rolling distinct code count over [di-win+1 .. di]."""
    out = np.zeros(n_d, dtype=np.int32)
    # Sliding window using refcount dict
    from collections import Counter
    ref: Counter[int] = Counter()
    for di in range(n_d):
        s0, e0 = int(offsets[di]), int(offsets[di + 1])
        for cid in code_ids[s0:e0]:
            ref[int(cid)] += 1
        drop = di - win
        if drop >= 0:
            ds0, de0 = int(offsets[drop]), int(offsets[drop + 1])
            for cid in code_ids[ds0:de0]:
                c_i = int(cid)
                ref[c_i] -= 1
                if ref[c_i] <= 0:
                    del ref[c_i]
        out[di] = len(ref)
    return out


def _compute_layer_panel(
    layer_name: str,
    theme_ids: List[str],
    theme_names: List[str],
    sw1_groups: List[str],
    cal_dates: np.ndarray,
    p_start: int,
    flash_eod: np.ndarray,
    flash_ov: np.ndarray,
    flash_bmo: np.ndarray,
    flash_avail: np.ndarray,
    ir_eod: np.ndarray,
    ir_ov: np.ndarray,
    ir_avail: np.ndarray,
    retail_sources: List[Tuple[str, np.ndarray, np.ndarray]],
    sw2_ret_1d: np.ndarray | None,
    broker_inputs: Tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Compute full de-drifted shares, Z-scores, lead-lag, streaks, and t1 shifted columns for one layer."""
    n_d = len(cal_dates)
    k = len(theme_ids)
    std_floor_5d = 5e-4 if layer_name == "SUB_THEME" else 3e-4
    std_floor_1d = 1e-3 if layer_name == "SUB_THEME" else 6e-4

    # Flash de-drifted shares & prior-baseline Z-scores
    f_sh1 = _rolling_share(flash_eod, flash_avail, 1, 1)
    f_sh5 = _rolling_share(flash_eod, flash_avail, 5, 3)
    f_sh20 = _rolling_share(flash_eod, flash_avail, 20, 10)
    f_sh60 = _rolling_share(flash_eod, flash_avail, 60, 20)
    f_sh120 = _rolling_share(flash_eod, flash_avail, 120, 40)

    f_z20, _ = _rolling_prior_mean_std_z(f_sh1, flash_avail, 20, 10, std_floor_1d)
    f_1d_z60, _ = _rolling_prior_mean_std_z(f_sh1, flash_avail, 60, 20, std_floor_1d)
    z_20d_60, f_mu60 = _rolling_prior_mean_std_z(f_sh5, flash_avail, 60, 20, std_floor_5d)
    f_z60 = z_20d_60
    _, f_mu120 = _rolling_prior_mean_std_z(f_sh5, flash_avail, 120, 40, std_floor_5d)

    # Strictly lagged-baseline 20d mainline Z-score: compares flash_share_20d[T] against [T-140..T-21]
    # so a 2-4 month unipolar mainline does NOT wash out its own baseline after 25 days.
    mainline_20d_z120 = np.full((n_d, k), np.nan, dtype=np.float32)
    for di in range(n_d):
        if not flash_avail[di]:
            continue
        lo, hi = max(0, di - 140), max(0, di - 20)
        if hi - lo < 20:
            continue
        win = f_sh20[lo:hi]
        ok = (np.sum(np.isfinite(win), axis=0) >= 20) & np.isfinite(f_sh20[di])
        if not np.any(ok):
            continue
        mu = np.nanmean(win[:, ok], axis=0)
        sd = np.maximum(np.nanstd(win[:, ok], axis=0), std_floor_5d)
        mainline_20d_z120[di, ok] = ((f_sh20[di, ok] - mu) / sd).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        f_surge_5v60 = np.where(np.isfinite(f_sh5) & np.isfinite(f_mu60), f_sh5 / np.maximum(f_mu60, 1e-4), np.nan).astype(np.float32)
        f_surge_5v120 = np.where(np.isfinite(f_sh5) & np.isfinite(f_mu120), f_sh5 / np.maximum(f_mu120, 1e-4), np.nan).astype(np.float32)

    # Overnight share & burst (usable at T 09:20)
    tot_ov = np.maximum(flash_ov.sum(axis=1, keepdims=True), 1)
    ov_sh = np.where(flash_avail[:, None], flash_ov / tot_ov, np.nan).astype(np.float32)
    f_sh60_t1 = np.vstack([np.full((1, k), np.nan, dtype=np.float32), f_sh60[:-1].astype(np.float32)])
    ov_burst = np.where(np.isfinite(ov_sh) & np.isfinite(f_sh60_t1), ov_sh / np.maximum(f_sh60_t1, 1e-4), np.nan).astype(np.float32)

    # Institutional IR shares & surge Z
    ir_cnt_5 = _rolling_sum_valid(ir_eod, ir_avail, 5, 1)
    ir_cnt_20 = _rolling_sum_valid(ir_eod, ir_avail, 20, 5)
    ir_sh5 = _rolling_share(ir_eod, ir_avail, 5, 3)
    ir_sh20 = _rolling_share(ir_eod, ir_avail, 20, 10)
    ir_sh60 = _rolling_share(ir_eod, ir_avail, 60, 20)
    ir_z5, _ = _rolling_prior_mean_std_z(ir_sh5, ir_avail, 60, 20, std_floor_5d)
    ir_z20, ir_mu20_60 = _rolling_prior_mean_std_z(ir_sh20, ir_avail, 60, 20, std_floor_5d)
    with np.errstate(divide="ignore", invalid="ignore"):
        ir_surge_20v60 = np.where(np.isfinite(ir_sh20) & np.isfinite(ir_mu20_60), ir_sh20 / np.maximum(ir_mu20_60, 1e-4), np.nan).astype(np.float32)
        ir_surge_z = np.where(
            np.isfinite(ir_z5) & np.isfinite(ir_z20),
            0.5 * ir_z5 + 0.5 * ir_z20,
            np.where(np.isfinite(ir_z20), ir_z20, ir_z5),
        ).astype(np.float32)

    # W0-1 Broker Reports (stock + industry reports -> 5d share, prior-60d Z, 20d first-coverage share)
    if broker_inputs is not None:
        br_eod, br_fc_eod, br_avail_b = broker_inputs
        br_avail = br_avail_b.astype(np.int8)
        br_sh = _rolling_share(br_eod, br_avail_b, 5, 3).astype(np.float32)
        br_z60, _ = _rolling_prior_mean_std_z(br_sh, br_avail_b, 60, 20, std_floor_5d)
        br_fc_sh = _rolling_share(br_fc_eod, br_avail_b, 20, 10).astype(np.float32)
    else:
        br_sh = np.full((n_d, k), np.nan, dtype=np.float32)
        br_z60 = np.full((n_d, k), np.nan, dtype=np.float32)
        br_fc_sh = np.full((n_d, k), np.nan, dtype=np.float32)
        br_avail = np.zeros(n_d, dtype=np.int8)

    # Positive-only resonance & 2-layer inst_ind_lead_z (kept untouched for backward compat) + 3-layer composite
    f_pos = np.maximum(f_z60, 0.0)
    ir_pos = np.maximum(ir_surge_z, 0.0)
    resonance = np.where(np.isfinite(f_z60) & np.isfinite(ir_surge_z), f_pos * ir_pos, np.nan).astype(np.float32)
    inst_ind_lead_z = np.where(
        np.isfinite(f_z60) & np.isfinite(ir_surge_z),
        0.55 * ir_surge_z + 0.45 * f_z60,
        np.where(np.isfinite(ir_surge_z), ir_surge_z, f_z60),
    ).astype(np.float32)

    num_3l = np.zeros((n_d, k), dtype=np.float64)
    den_3l = np.zeros((n_d, k), dtype=np.float64)
    for w_3l, arr_3l in ((0.40, ir_surge_z), (0.25, br_z60), (0.35, f_z60)):
        ok_3l = np.isfinite(arr_3l)
        num_3l = np.where(ok_3l, num_3l + w_3l * arr_3l, num_3l)
        den_3l = np.where(ok_3l, den_3l + w_3l, den_3l)
    inst_ind_lead_z_3layer = np.where(den_3l > 0.0, num_3l / np.maximum(den_3l, 1e-9), np.nan).astype(np.float32)

    # Retail lag layer: per-source de-drifted share & prior Z-score under strict causal availability mask
    src_shares = []
    src_zs = []
    src_names = []
    for s_name, s_cnt, s_avail in retail_sources:
        sh5_s = _rolling_share(s_cnt, s_avail, 5, 3)
        z60_s, _ = _rolling_prior_mean_std_z(sh5_s, s_avail, 60, 20, std_floor_5d)
        src_shares.append(sh5_s)
        src_zs.append(z60_s)
        src_names.append(s_name)

    retail_share = np.full((n_d, k), np.nan, dtype=np.float32)
    retail_lag_z = np.full((n_d, k), np.nan, dtype=np.float32)
    retail_avail_1d = np.zeros(n_d, dtype=np.int8)
    retail_src_str = []
    for di in range(n_d):
        active_sh = []
        active_z = []
        active_nm = []
        for idx, (_sn, _sc, sav) in enumerate(retail_sources):
            if sav[di] and np.any(np.isfinite(src_zs[idx][di])):
                active_sh.append(src_shares[idx][di])
                active_z.append(src_zs[idx][di])
                active_nm.append(src_names[idx])
        if active_z:
            retail_avail_1d[di] = 1
            retail_share[di] = np.nanmean(np.vstack(active_sh), axis=0).astype(np.float32)
            retail_lag_z[di] = np.nanmean(np.vstack(active_z), axis=0).astype(np.float32)
            retail_src_str.append("+".join(active_nm))
        else:
            retail_src_str.append("NONE")

    inst_lead_minus_retail_lag = np.where(
        np.isfinite(inst_ind_lead_z) & np.isfinite(retail_lag_z),
        inst_ind_lead_z - retail_lag_z,
        np.nan,
    ).astype(np.float32)

    inst_lead_minus_retail_lag_3layer = np.where(
        np.isfinite(inst_ind_lead_z_3layer) & np.isfinite(retail_lag_z),
        inst_ind_lead_z_3layer - retail_lag_z,
        np.nan,
    ).astype(np.float32)

    # Cross-sectional percentile ranks within (day, layer)
    def row_pct_rank(arr: np.ndarray) -> np.ndarray:
        out = np.full((n_d, k), np.nan, dtype=np.float32)
        for di in range(n_d):
            row = arr[di]
            fin = np.isfinite(row)
            if np.sum(fin) < 5:
                continue
            s = pd.Series(row[fin]).rank(pct=True, method="average").to_numpy(dtype=np.float32)
            out[di, fin] = s
        return out

    share_pct_rk = row_pct_rank(f_sh5)
    surge_pct_rk = row_pct_rank(f_z60)
    inst_pct_rk = row_pct_rank(inst_ind_lead_z)
    retail_pct_rk = row_pct_rank(retail_lag_z)

    early_golden = np.where(
        np.isfinite(inst_pct_rk) & np.isfinite(retail_pct_rk) & np.isfinite(inst_ind_lead_z),
        ((inst_pct_rk >= 0.85) & (inst_ind_lead_z >= 1.0) & (retail_pct_rk <= 0.65)).astype(np.float32),
        np.nan,
    ).astype(np.float32)

    # Mainline ranking score & Top3/Top5 persistence streaks (strictly causal)
    # 5d mainline score (fast breakout) + 20d lagged-baseline mainline score (sustained 2-4m mainline)
    mainline_score = np.where(
        flash_avail[:, None] & np.isfinite(f_z60) & (f_sh5 >= 0.004),
        f_z60 + 0.25 * np.nan_to_num(ir_pos, nan=0.0),
        -99.0,
    ).astype(np.float32)
    z20_eff = np.where(np.isfinite(mainline_20d_z120), mainline_20d_z120, f_z60 * 2.0)
    mainline_score_20d = np.where(
        flash_avail[:, None] & np.isfinite(z20_eff) & (f_sh20 >= 0.005),
        z20_eff + 0.25 * np.nan_to_num(ir_pos, nan=0.0),
        -99.0,
    ).astype(np.float32)

    in_top3 = np.zeros((n_d, k), dtype=np.int8)
    in_top5 = np.zeros((n_d, k), dtype=np.int8)
    in_top3_20d = np.zeros((n_d, k), dtype=np.int8)
    for di in range(n_d):
        if not flash_avail[di]:
            continue
        if np.any(mainline_score[di] > -50.0):
            order = np.argsort(-mainline_score[di], kind="mergesort")
            for idx in order[:3]:
                if mainline_score[di, idx] > -50.0:
                    in_top3[di, idx] = 1
            for idx in order[:5]:
                if mainline_score[di, idx] > -50.0:
                    in_top5[di, idx] = 1
        if np.any(mainline_score_20d[di] > -50.0):
            order20 = np.argsort(-mainline_score_20d[di], kind="mergesort")
            for idx in order20[:3]:
                if mainline_score_20d[di, idx] > -50.0:
                    in_top3_20d[di, idx] = 1

    top3_streak = np.zeros((n_d, k), dtype=np.int16)
    top3_streak_20d = np.zeros((n_d, k), dtype=np.int16)
    for di in range(n_d):
        if not flash_avail[di]:
            continue
        if di == 0 or not flash_avail[di - 1]:
            top3_streak[di] = in_top3[di]
            top3_streak_20d[di] = in_top3_20d[di]
        else:
            top3_streak[di] = np.where(in_top3[di] == 1, top3_streak[di - 1] + 1, 0)
            top3_streak_20d[di] = np.where(in_top3_20d[di] == 1, top3_streak_20d[di - 1] + 1, 0)

    top5_20d = _rolling_sum_valid(in_top5, flash_avail, 20, 1)
    top5_60d = _rolling_sum_valid(in_top5, flash_avail, 60, 1)
    top5_20d_i = np.nan_to_num(top5_20d, nan=0.0).astype(np.int16)
    top5_60d_i = np.nan_to_num(top5_60d, nan=0.0).astype(np.int16)

    # SW2 market return linkage (only for SW2 layer)
    if sw2_ret_1d is not None:
        r1 = sw2_ret_1d
        # Compound 5d and 20d returns strictly causally over available trading days
        r5 = np.full((n_d, k), np.nan, dtype=np.float32)
        r20 = np.full((n_d, k), np.nan, dtype=np.float32)
        log1p_r = np.log1p(np.where(np.isfinite(r1), r1.astype(np.float64), 0.0))
        valid_r = np.isfinite(r1).astype(np.int32)
        cs_lr = np.cumsum(log1p_r, axis=0)
        cs_vr = np.cumsum(valid_r, axis=0)
        for di in range(n_d):
            if di >= 4:
                cnt5 = cs_vr[di] - (cs_vr[di - 5] if di >= 5 else 0)
                ok5 = cnt5 >= 3
                s5 = cs_lr[di] - (cs_lr[di - 5] if di >= 5 else 0.0)
                r5[di, ok5] = np.expm1(s5[ok5]).astype(np.float32)
            if di >= 19:
                cnt20 = cs_vr[di] - (cs_vr[di - 20] if di >= 20 else 0)
                ok20 = cnt20 >= 12
                s20 = cs_lr[di] - (cs_lr[di - 20] if di >= 20 else 0.0)
                r20[di, ok20] = np.expm1(s20[ok20]).astype(np.float32)
    else:
        r1 = np.full((n_d, k), np.nan, dtype=np.float32)
        r5 = np.full((n_d, k), np.nan, dtype=np.float32)
        r20 = np.full((n_d, k), np.nan, dtype=np.float32)

    def sh1_t1(arr: np.ndarray, fill_val=np.nan) -> np.ndarray:
        res = np.empty_like(arr)
        res[0] = fill_val
        res[1:] = arr[:-1]
        return res

    # Slice output from p_start..n_d
    m_d = n_d - p_start
    dates_out = cal_dates[p_start:]
    rep_dates = np.repeat(dates_out, k)
    rep_tid = np.tile(np.array(theme_ids, dtype=object), m_d)
    rep_tname = np.tile(np.array(theme_names, dtype=object), m_d)
    rep_sw1 = np.tile(np.array(sw1_groups, dtype=object), m_d)

    def fl(a: np.ndarray, dtype=np.float32) -> np.ndarray:
        return a[p_start:].reshape(-1).astype(dtype)

    f_cnt_out = np.where(flash_avail[:, None], flash_eod.astype(np.float32), np.nan)
    ov_cnt_out = np.where(flash_avail[:, None], flash_ov.astype(np.float32), np.nan)
    bmo_cnt_out = np.where(flash_avail[:, None], flash_bmo.astype(np.float32), np.nan)
    ir_cnt1_out = np.where(ir_avail[:, None], ir_eod.astype(np.float32), np.nan)
    ir_ov_out = np.where(ir_avail[:, None], ir_ov.astype(np.float32), np.nan)

    df_out = pd.DataFrame({
        "trade_date": rep_dates,
        "theme_layer": np.full(m_d * k, layer_name, dtype=object),
        "theme_id": rep_tid,
        "theme_name": rep_tname,
        "sw1_group": rep_sw1,
        "flash_avail_flag": np.repeat(flash_avail[p_start:].astype(np.int8), k),
        "ir_avail_flag": np.repeat(ir_avail[p_start:].astype(np.int8), k),
        "retail_avail_flag": np.repeat(retail_avail_1d[p_start:].astype(np.int8), k),
        "retail_sources_active": np.repeat(np.array(retail_src_str[p_start:], dtype=object), k),
        "broker_report_avail_flag": np.repeat(br_avail[p_start:].astype(np.int8), k),
        "flash_cnt": fl(f_cnt_out),
        "flash_share": fl(f_sh1),
        "flash_share_5d": fl(f_sh5),
        "flash_share_20d": fl(f_sh20),
        "flash_share_60d": fl(f_sh60),
        "flash_share_120d": fl(f_sh120),
        "overnight_cnt": fl(ov_cnt_out),
        "bmo_cnt": fl(bmo_cnt_out),
        "overnight_share": fl(ov_sh),
        "overnight_burst": fl(ov_burst),
        "surge_ratio_5d_vs_60d": fl(f_surge_5v60),
        "share_surge_5d_vs_120d": fl(f_surge_5v120),
        "heat_z_20d": fl(f_z20),
        "heat_z_60d": fl(f_z60),
        "mainline_20d_z120": fl(mainline_20d_z120),
        "flash_1d_z_60d": fl(f_1d_z60),
        "share_pct_rank_5d": fl(share_pct_rk),
        "surge_pct_rank_60d": fl(surge_pct_rk),
        "top3_streak_days": fl(top3_streak, np.int16),
        "top3_streak_20d": fl(top3_streak_20d, np.int16),
        "top5_days_in_20d": fl(top5_20d_i, np.int16),
        "top5_days_in_60d": fl(top5_60d_i, np.int16),
        "ir_cnt_1d": fl(ir_cnt1_out),
        "ir_cnt_5d": fl(ir_cnt_5),
        "ir_cnt_20d": fl(ir_cnt_20),
        "ir_overnight_cnt": fl(ir_ov_out),
        "ir_share_5d": fl(ir_sh5),
        "ir_share_20d": fl(ir_sh20),
        "ir_share_60d": fl(ir_sh60),
        "ir_share_surge_20v60": fl(ir_surge_20v60),
        "ir_surge_z_60d": fl(ir_surge_z),
        "flash_x_ir_resonance": fl(resonance),
        "broker_report_share": fl(br_sh),
        "broker_report_share_z_60d": fl(br_z60),
        "inst_ind_lead_z": fl(inst_ind_lead_z),
        "retail_sector_share": fl(retail_share),
        "retail_lag_z": fl(retail_lag_z),
        "inst_lead_minus_retail_lag": fl(inst_lead_minus_retail_lag),
        "inst_lead_pct_rank": fl(inst_pct_rk),
        "retail_lag_pct_rank": fl(retail_pct_rk),
        "early_inst_golden_flag": fl(early_golden),
        "sw2_ew_ret_1d": fl(r1),
        "sw2_ew_ret_5d": fl(r5),
        "sw2_ew_ret_20d": fl(r20),
        # Strictly morning-usable T-1 state columns (col_t1[T] == col[T-1])
        "flash_share_t1": fl(sh1_t1(f_sh1)),
        "flash_share_5d_t1": fl(sh1_t1(f_sh5)),
        "heat_z_60d_t1": fl(sh1_t1(f_z60)),
        "mainline_20d_z120_t1": fl(sh1_t1(mainline_20d_z120)),
        "surge_ratio_5d_vs_60d_t1": fl(sh1_t1(f_surge_5v60)),
        "top3_streak_days_t1": fl(sh1_t1(top3_streak, 0), np.int16),
        "top3_streak_20d_t1": fl(sh1_t1(top3_streak_20d, 0), np.int16),
        "ir_surge_z_60d_t1": fl(sh1_t1(ir_surge_z)),
        "flash_x_ir_resonance_t1": fl(sh1_t1(resonance)),
        "inst_ind_lead_z_t1": fl(sh1_t1(inst_ind_lead_z)),
        "retail_lag_z_t1": fl(sh1_t1(retail_lag_z)),
        "inst_lead_minus_retail_lag_t1": fl(sh1_t1(inst_lead_minus_retail_lag)),
        "early_inst_golden_flag_t1": fl(sh1_t1(early_golden)),
        "sw2_ew_ret_1d_t1": fl(sh1_t1(r1)),
        "sw2_ew_ret_5d_t1": fl(sh1_t1(r5)),
        "sw2_ew_ret_20d_t1": fl(sh1_t1(r20)),
        # W0-1 Broker Reports + 3-layer composite & T-1 morning-usable columns
        "broker_first_cov_share": fl(br_fc_sh),
        "inst_ind_lead_z_3layer": fl(inst_ind_lead_z_3layer),
        "inst_lead_minus_retail_lag_3layer": fl(inst_lead_minus_retail_lag_3layer),
        "broker_report_avail_flag_t1": np.repeat(np.concatenate(([np.int8(0)], br_avail[:-1].astype(np.int8)))[p_start:], k),
        "broker_report_share_t1": fl(sh1_t1(br_sh)),
        "broker_report_share_z_60d_t1": fl(sh1_t1(br_z60)),
        "broker_first_cov_share_t1": fl(sh1_t1(br_fc_sh)),
        "inst_ind_lead_z_3layer_t1": fl(sh1_t1(inst_ind_lead_z_3layer)),
        "inst_lead_minus_retail_lag_3layer_t1": fl(sh1_t1(inst_lead_minus_retail_lag_3layer)),
    })

    regime_inputs = {
        "f_sh1": f_sh1, "f_sh5": f_sh5, "f_sh20": f_sh20, "f_z60": f_z60, "z20_eff": z20_eff,
        "mainline_score": mainline_score, "mainline_score_20d": mainline_score_20d,
        "top3_streak": top3_streak, "top3_streak_20d": top3_streak_20d,
        "inst_ind_lead_z": inst_ind_lead_z, "early_golden": early_golden,
        "inst_lead_minus_retail_lag": inst_lead_minus_retail_lag,
        "retail_avail_1d": retail_avail_1d, "retail_src_str": np.array(retail_src_str, dtype=object),
    }
    return df_out, regime_inputs


def _build_regime_daily(
    cal_dates: np.ndarray,
    p_start: int,
    flash_avail: np.ndarray,
    ir_avail: np.ndarray,
    tot_msgs_eod: np.ndarray,
    matched_sub_eod: np.ndarray,
    matched_sw2_eod: np.ndarray,
    ir_tot_eod: np.ndarray,
    sub_names: List[str],
    sw2_names: List[str],
    sub_ri: Dict[str, np.ndarray],
    sw2_ri: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Build daily market heat concentration and Unipolar Mainline vs Fast Rotation state machine."""
    n_d = len(cal_dates)

    def hhi_from_share(sh: np.ndarray, valid: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            h = np.nansum(sh.astype(np.float64) ** 2, axis=1)
        return np.where(valid & np.any(np.isfinite(sh), axis=1), h, np.nan).astype(np.float32)

    def topk_share(sh: np.ndarray, valid: np.ndarray, k_top: int) -> np.ndarray:
        out = np.full(n_d, np.nan, dtype=np.float32)
        for di in range(n_d):
            if not valid[di]:
                continue
            row = sh[di]
            fin = row[np.isfinite(row)]
            if len(fin) >= k_top:
                out[di] = float(np.sort(fin)[-k_top:].sum())
        return out

    def entropy_norm(sh: np.ndarray, valid: np.ndarray, n_themes: int) -> Tuple[np.ndarray, np.ndarray]:
        ent = np.full(n_d, np.nan, dtype=np.float32)
        ent_n = np.full(n_d, np.nan, dtype=np.float32)
        denom = float(np.log(max(n_themes, 2)))
        for di in range(n_d):
            if not valid[di]:
                continue
            row = sh[di]
            p = row[np.isfinite(row) & (row > 0)]
            if len(p) > 0:
                p = p / p.sum()
                h = float(-np.sum(p * np.log(p)))
                ent[di] = h
                ent_n[di] = h / denom
        return ent, ent_n

    sub_hhi_1d = hhi_from_share(sub_ri["f_sh1"], flash_avail)
    sub_hhi_5d = hhi_from_share(sub_ri["f_sh5"], flash_avail)
    sub_hhi_20d = hhi_from_share(sub_ri["f_sh20"], flash_avail)
    sw2_hhi_1d = hhi_from_share(sw2_ri["f_sh1"], flash_avail)
    sw2_hhi_5d = hhi_from_share(sw2_ri["f_sh5"], flash_avail)
    sw2_hhi_20d = hhi_from_share(sw2_ri["f_sh20"], flash_avail)

    # Positive surge HHI (concentration of abnormal buzz)
    f_z = np.maximum(np.nan_to_num(sub_ri["f_z60"], nan=0.0), 0.0)
    z_sum = np.maximum(f_z.sum(axis=1, keepdims=True), 1e-6)
    z_share = np.where(flash_avail[:, None] & (z_sum > 0.1), f_z / z_sum, np.nan)
    surge_hhi_5d = hhi_from_share(z_share, flash_avail)
    surge_hhi_20d = pd.Series(surge_hhi_5d).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)

    top1_sh5 = topk_share(sub_ri["f_sh5"], flash_avail, 1)
    top3_sh5 = topk_share(sub_ri["f_sh5"], flash_avail, 3)
    top1_sh20 = topk_share(sub_ri["f_sh20"], flash_avail, 1)
    top3_sh20 = topk_share(sub_ri["f_sh20"], flash_avail, 3)
    top5_sh20 = topk_share(sub_ri["f_sh20"], flash_avail, 5)
    ent_20d, ent_norm_20d = entropy_norm(sub_ri["f_sh20"], flash_avail, len(sub_names))

    # Daily Top-K sets & rotation speeds
    def compute_top_sets(score_2d: np.ndarray, valid: np.ndarray):
        top1 = np.full(n_d, -1, dtype=np.int16)
        top3_sets: List[set[int]] = [set() for _ in range(n_d)]
        top5_lists: List[List[int]] = [[] for _ in range(n_d)]
        for di in range(n_d):
            if not valid[di]:
                continue
            row = score_2d[di]
            if not np.any(row > -50.0):
                continue
            order = np.argsort(-row, kind="mergesort")
            valid_ord = [int(idx) for idx in order if row[idx] > -50.0]
            if valid_ord:
                top1[di] = valid_ord[0]
                top3_sets[di] = set(valid_ord[:3])
                top5_lists[di] = valid_ord[:5]
        return top1, top3_sets, top5_lists

    sub_top1, sub_top3_sets, sub_top5_lists = compute_top_sets(sub_ri["mainline_score"], flash_avail)
    sw2_top1, sw2_top3_sets, sw2_top5_lists = compute_top_sets(sw2_ri["mainline_score"], flash_avail)
    sub20_top1, sub20_top3_sets, sub20_top5_lists = compute_top_sets(sub_ri["mainline_score_20d"], flash_avail)

    def jaccard_lag(sets_list: List[set[int]], valid: np.ndarray, lag: int) -> np.ndarray:
        out = np.full(n_d, np.nan, dtype=np.float32)
        for di in range(lag, n_d):
            if valid[di] and valid[di - lag] and sets_list[di] and sets_list[di - lag]:
                u = len(sets_list[di] | sets_list[di - lag])
                out[di] = float(len(sets_list[di] & sets_list[di - lag]) / u) if u > 0 else np.nan
        return out

    jacc5 = jaccard_lag(sub_top3_sets, flash_avail, 5)
    jacc20 = jaccard_lag(sub_top3_sets, flash_avail, 20)
    jacc5_sm5 = pd.Series(jacc5).rolling(5, min_periods=2).mean().to_numpy(dtype=np.float32)
    jacc20_sm5 = pd.Series(jacc20).rolling(5, min_periods=2).mean().to_numpy(dtype=np.float32)
    sw2_jacc5 = jaccard_lag(sw2_top3_sets, flash_avail, 5)
    sw2_jacc20 = jaccard_lag(sw2_top3_sets, flash_avail, 20)
    jacc5_20v120 = jaccard_lag(sub20_top3_sets, flash_avail, 5)
    jacc20_top5_20v120 = jaccard_lag([set(x) for x in sub20_top5_lists], flash_avail, 20)

    turnover_20d = np.full(n_d, np.nan, dtype=np.float32)
    uniq_top1_20d = np.zeros(n_d, dtype=np.int16)
    uniq_top3_20d = np.zeros(n_d, dtype=np.int16)
    for di in range(n_d):
        if not flash_avail[di]:
            continue
        lo = max(0, di - 19)
        t1s = [int(sub_top1[j]) for j in range(lo, di + 1) if flash_avail[j] and sub_top1[j] >= 0]
        if len(t1s) >= 5:
            switches = sum(1 for a, b in zip(t1s[:-1], t1s[1:]) if a != b)
            turnover_20d[di] = float(switches / (len(t1s) - 1))
            uniq_top1_20d[di] = len(set(t1s))
        u3 = set()
        for j in range(lo, di + 1):
            if flash_avail[j]:
                u3.update(sub_top3_sets[j])
        uniq_top3_20d[di] = len(u3)

    top1_streak = np.zeros(n_d, dtype=np.int16)
    max_top3_streak = np.zeros(n_d, dtype=np.int16)
    top1_20v120_streak = np.zeros(n_d, dtype=np.int16)
    mkt_top1_z = np.full(n_d, np.nan, dtype=np.float32)
    mkt_top3_z_mean = np.full(n_d, np.nan, dtype=np.float32)
    top3_20v120_z = np.full(n_d, np.nan, dtype=np.float32)
    n_surging_z15 = np.zeros(n_d, dtype=np.int16)

    top5_themes_today = []
    top3_themes_20d = []
    top5_sw2_today = []
    top3_sw2_20d = []
    top3_inst_lead_today = []
    top3_golden_today = []
    text_regime = []

    for di in range(n_d):
        if flash_avail[di]:
            t1 = int(sub_top1[di])
            if t1 >= 0:
                top1_streak[di] = sub_ri["top3_streak"][di, t1]
            if sub_top3_sets[di]:
                max_top3_streak[di] = max(int(sub_ri["top3_streak"][di, idx]) for idx in sub_top3_sets[di])
            t1_20 = int(sub20_top1[di])
            if t1_20 >= 0:
                top1_20v120_streak[di] = sub_ri["top3_streak_20d"][di, t1_20]
            fz_row = sub_ri["f_z60"][di]
            fin = fz_row[np.isfinite(fz_row)]
            if len(fin) >= 3:
                sfin = np.sort(fin)
                mkt_top1_z[di] = float(sfin[-1])
                mkt_top3_z_mean[di] = float(sfin[-3:].mean())
                n_surging_z15[di] = int(np.sum(fin >= 1.5))
            if sub20_top3_sets[di]:
                top3_20v120_z[di] = float(np.nanmean([sub_ri["z20_eff"][di, idx] for idx in sub20_top3_sets[di]]))

        top5_themes_today.append("|".join(sub_names[idx] for idx in sub_top5_lists[di]) if sub_top5_lists[di] else "")
        top5_sw2_today.append("|".join(sw2_names[idx] for idx in sw2_top5_lists[di]) if sw2_top5_lists[di] else "")

        # 20d sustained mainline leaders (from lagged-baseline 20d mainline_score_20d)
        if flash_avail[di] and sub20_top5_lists[di]:
            top3_themes_20d.append("|".join(sub_names[idx] for idx in sub20_top5_lists[di][:3]))
        else:
            top3_themes_20d.append("")
        if flash_avail[di]:
            lo = max(0, di - 19)
            w_mask = flash_avail[lo : di + 1]
            if np.sum(w_mask) >= 3:
                avg_sw = np.mean(np.where(sw2_ri["mainline_score_20d"][lo : di + 1][w_mask] > -50, sw2_ri["mainline_score_20d"][lo : di + 1][w_mask], 0.0), axis=0)
                ord20_sw = np.argsort(-avg_sw, kind="mergesort")[:3]
                top3_sw2_20d.append("|".join(sw2_names[idx] for idx in ord20_sw if avg_sw[idx] > 0))
            else:
                top3_sw2_20d.append("")
        else:
            top3_sw2_20d.append("")

        inst_row = sub_ri["inst_ind_lead_z"][di]
        if np.any(np.isfinite(inst_row)):
            sc_i = np.where(np.isfinite(inst_row), inst_row, -999.0)
            ord_i = np.argsort(-sc_i, kind="mergesort")[:3]
            top3_inst_lead_today.append("|".join(sub_names[idx] for idx in ord_i if sc_i[idx] > -100))
        else:
            top3_inst_lead_today.append("")

        g_mask = sub_ri["early_golden"][di] == 1.0
        if np.any(g_mask):
            g_idxs = np.where(g_mask)[0]
            g_scores = np.nan_to_num(sub_ri["inst_lead_minus_retail_lag"][di, g_idxs], nan=0.0)
            g_ord = g_idxs[np.argsort(-g_scores, kind="mergesort")][:3]
            top3_golden_today.append("|".join(sub_names[idx] for idx in g_ord))
        else:
            top3_golden_today.append("")

        # Strictly causal 3-state regime classifier (20d lagged-baseline mainline persistence vs fast rotation vs cold)
        if not flash_avail[di]:
            text_regime.append("NO_FLASH_DATA")
        else:
            tz20 = float(top3_20v120_z[di]) if np.isfinite(top3_20v120_z[di]) else 0.0
            tz5 = float(mkt_top3_z_mean[di]) if np.isfinite(mkt_top3_z_mean[di]) else 0.0
            j5_20 = float(jacc5_20v120[di]) if np.isfinite(jacc5_20v120[di]) else 0.0
            j20_20 = float(jacc20_top5_20v120[di]) if np.isfinite(jacc20_top5_20v120[di]) else 0.0
            stk20 = int(top1_20v120_streak[di])
            shhi20 = float(surge_hhi_20d[di]) if np.isfinite(surge_hhi_20d[di]) else 0.0
            if (tz20 < 4.5 and tz5 < 3.0) or (tz20 < 3.3 and tz5 < 3.5):
                text_regime.append("COLD_DISPERSED")
            elif (stk20 >= 14 and tz20 >= 5.0) or (j5_20 >= 0.50 and j20_20 >= 0.18) or (tz20 >= 6.4 and j5_20 >= 0.50) or (shhi20 >= 0.080 and stk20 >= 10):
                text_regime.append("UNIPOLAR_MAINLINE")
            else:
                text_regime.append("FAST_ROTATION")

    def s_t1(arr, fill=np.nan):
        if isinstance(arr, list):
            return [""] + arr[:-1]
        out = np.empty_like(arr)
        out[0] = fill
        out[1:] = arr[:-1]
        return out

    s_slice = slice(p_start, n_d)
    df = pd.DataFrame({
        "trade_date": cal_dates[s_slice],
        "flash_avail_flag": flash_avail[s_slice].astype(np.int8),
        "ir_avail_flag": ir_avail[s_slice].astype(np.int8),
        "retail_avail_flag": sub_ri["retail_avail_1d"][s_slice].astype(np.int8),
        "retail_sources_active": sub_ri["retail_src_str"][s_slice],
        "flash_tot_msgs_1d": tot_msgs_eod[s_slice].astype(np.int32),
        "flash_matched_sub_hits_1d": matched_sub_eod[s_slice].astype(np.int32),
        "flash_matched_sw2_hits_1d": matched_sw2_eod[s_slice].astype(np.int32),
        "ir_tot_msgs_1d": ir_tot_eod[s_slice].astype(np.int32),
        "heat_hhi_1d": sub_hhi_1d[s_slice],
        "heat_hhi_5d": sub_hhi_5d[s_slice],
        "heat_hhi_20d": sub_hhi_20d[s_slice],
        "sw2_heat_hhi_1d": sw2_hhi_1d[s_slice],
        "sw2_heat_hhi_5d": sw2_hhi_5d[s_slice],
        "sw2_heat_hhi_20d": sw2_hhi_20d[s_slice],
        "surge_hhi_5d": surge_hhi_5d[s_slice],
        "surge_hhi_20d": surge_hhi_20d[s_slice],
        "top1_share_5d": top1_sh5[s_slice],
        "top3_share_5d": top3_sh5[s_slice],
        "top1_share_20d": top1_sh20[s_slice],
        "top3_share_20d": top3_sh20[s_slice],
        "top5_share_20d": top5_sh20[s_slice],
        "heat_entropy_20d": ent_20d[s_slice],
        "heat_entropy_norm_20d": ent_norm_20d[s_slice],
        "top3_jaccard_5d": jacc5[s_slice],
        "top3_jaccard_5d_smooth5": jacc5_sm5[s_slice],
        "top3_jaccard_20d": jacc20[s_slice],
        "top3_jaccard_20d_smooth5": jacc20_sm5[s_slice],
        "top3_20v120_jaccard_5d": jacc5_20v120[s_slice],
        "top5_20v120_jaccard_20d": jacc20_top5_20v120[s_slice],
        "sw2_top3_jaccard_5d": sw2_jacc5[s_slice],
        "sw2_top3_jaccard_20d": sw2_jacc20[s_slice],
        "leader_turnover_20d": turnover_20d[s_slice],
        "n_unique_top1_20d": uniq_top1_20d[s_slice],
        "n_unique_top3_20d": uniq_top3_20d[s_slice],
        "top1_streak_days": top1_streak[s_slice],
        "max_top3_streak_today": max_top3_streak[s_slice],
        "top1_20v120_streak": top1_20v120_streak[s_slice],
        "mkt_top1_surge_z": mkt_top1_z[s_slice],
        "mkt_top3_surge_z_mean": mkt_top3_z_mean[s_slice],
        "top3_20v120_z": top3_20v120_z[s_slice],
        "n_surging_themes_z15": n_surging_z15[s_slice],
        "text_regime": np.array(text_regime, dtype=object)[s_slice],
        "top5_themes_today": np.array(top5_themes_today, dtype=object)[s_slice],
        "top3_themes_20d": np.array(top3_themes_20d, dtype=object)[s_slice],
        "top5_sw2_today": np.array(top5_sw2_today, dtype=object)[s_slice],
        "top3_sw2_20d": np.array(top3_sw2_20d, dtype=object)[s_slice],
        "top3_inst_lead_themes_today": np.array(top3_inst_lead_today, dtype=object)[s_slice],
        "top3_golden_themes_today": np.array(top3_golden_today, dtype=object)[s_slice],
        # T-1 morning-usable shifted columns
        "text_regime_t1": np.array(s_t1(text_regime), dtype=object)[s_slice],
        "heat_hhi_5d_t1": s_t1(sub_hhi_5d)[s_slice],
        "heat_hhi_20d_t1": s_t1(sub_hhi_20d)[s_slice],
        "surge_hhi_5d_t1": s_t1(surge_hhi_5d)[s_slice],
        "top1_share_20d_t1": s_t1(top1_sh20)[s_slice],
        "top3_share_20d_t1": s_t1(top3_sh20)[s_slice],
        "heat_entropy_20d_t1": s_t1(ent_20d)[s_slice],
        "top3_jaccard_5d_t1": s_t1(jacc5)[s_slice],
        "top3_jaccard_20d_t1": s_t1(jacc20)[s_slice],
        "top3_20v120_jaccard_5d_t1": s_t1(jacc5_20v120)[s_slice],
        "top5_20v120_jaccard_20d_t1": s_t1(jacc20_top5_20v120)[s_slice],
        "leader_turnover_20d_t1": s_t1(turnover_20d)[s_slice],
        "top1_streak_days_t1": s_t1(top1_streak, 0)[s_slice],
        "top1_20v120_streak_t1": s_t1(top1_20v120_streak, 0)[s_slice],
        "top3_20v120_z_t1": s_t1(top3_20v120_z)[s_slice],
        "top5_themes_today_t1": np.array(s_t1(top5_themes_today), dtype=object)[s_slice],
        "top3_themes_20d_t1": np.array(s_t1(top3_themes_20d), dtype=object)[s_slice],
        "top5_sw2_today_t1": np.array(s_t1(top5_sw2_today), dtype=object)[s_slice],
        "top3_golden_themes_today_t1": np.array(s_t1(top3_golden_today), dtype=object)[s_slice],
    })
    return df


def stage4_assemble_panels(cutoff: str, tag: str, out_heat_path: Path, out_regime_path: Path) -> Dict:
    """Assemble industry_heat and regime_daily parquets from Stage 0-3 caches."""
    t0 = time.time()
    s0 = np.load(sc.CACHE_DIR / f"stage0_{tag}.npz", allow_pickle=True)
    s1 = np.load(sc.CACHE_DIR / f"stage1_flash_{tag}.npz", allow_pickle=True)
    s2 = np.load(sc.CACHE_DIR / f"stage2_ir_{tag}.npz", allow_pickle=True)
    s3 = np.load(sc.CACHE_DIR / f"stage3_retail_{tag}.npz", allow_pickle=True)

    cal_dates = s0["cal_dates"].astype(str)
    sw2_list = list(s0["sw2_list"])
    sw2_ret_1d = s0["sw2_ret_1d"]
    n_d = len(cal_dates)
    p_start = int(np.searchsorted(cal_dates, "2021-01-04"))

    _sw2_list, sw2_to_sw1, _hist = td.load_pit_sw2_table(cutoff)
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sub_names = [x[1] for x in td.SUB_THEME_DEFS]
    sub_sw1 = [x[2] for x in td.SUB_THEME_DEFS]
    sw2_sw1 = [sw2_to_sw1.get(s, "") for s in sw2_list]

    tot_msgs_eod = s1["tot_msgs_eod"]
    flash_avail = (cal_dates >= "2021-01-19") & (cal_dates <= "2026-11-11") & (tot_msgs_eod >= 50)
    ir_tot_eod = s2["tot_msgs_eod"]
    ir_avail = cal_dates >= "2021-01-21"

    # Compute causal 20d breadth gates for retail sources
    xq_posts = s3["xq_posts"]
    gb_posts = s3["gb_posts"]
    comm_posts = s3["comm_posts"]
    xq_codes20 = _rolling_20d_distinct_codes(s3["xq_code_offsets"], s3["xq_code_ids"], n_d, 20)
    gb_codes20 = _rolling_20d_distinct_codes(s3["gb_code_offsets"], s3["gb_code_ids"], n_d, 20)
    comm_codes20 = _rolling_20d_distinct_codes(s3["comm_code_offsets"], s3["comm_code_ids"], n_d, 20)

    def roll5(arr):
        return pd.Series(arr).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int32)

    def roll20(arr):
        return pd.Series(arr).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int32)

    # Strictly causal source availability gates (both sufficient volume and sufficient stock breadth)
    xq_avail = (cal_dates <= "2026-11-13") & (roll5(xq_posts) >= 10) & (roll20(xq_posts) >= 60) & (xq_codes20 >= 40)
    gb_avail = (cal_dates <= "2026-11-12") & (roll5(gb_posts) >= 100) & (roll20(gb_posts) >= 500) & (gb_codes20 >= 150)
    comm_avail = (roll5(comm_posts) >= 25) & (roll20(comm_posts) >= 100) & (comm_codes20 >= 35)

    s_br = np.load(sc.CACHE_DIR / f"stage_broker_{tag}.npz", allow_pickle=True)
    br_avail = (cal_dates >= "2021-01-04") & (s_br["tot_msgs_eod"] > 0)

    df_sub, sub_ri = _compute_layer_panel(
        "SUB_THEME", sub_ids, sub_names, sub_sw1, cal_dates, p_start,
        s1["sub_eod"], s1["sub_ov"], s1["sub_bmo"], flash_avail,
        s2["sub_eod"], s2["sub_ov"], ir_avail,
        [("xq", s3["xq_sub"], xq_avail), ("gb", s3["gb_sub"], gb_avail), ("comm", s3["comm_sub"], comm_avail)],
        None, (s_br["sub_eod"], s_br["sub_fc_eod"], br_avail),
    )
    df_sw2, sw2_ri = _compute_layer_panel(
        "SW2", sw2_list, sw2_list, sw2_sw1, cal_dates, p_start,
        s1["sw2_eod"], s1["sw2_ov"], s1["sw2_bmo"], flash_avail,
        s2["sw2_eod"], s2["sw2_ov"], ir_avail,
        [("xq", s3["xq_sw2"], xq_avail), ("gb", s3["gb_sw2"], gb_avail), ("comm", s3["comm_sw2"], comm_avail)],
        sw2_ret_1d, (s_br["sw2_eod"], s_br["sw2_fc_eod"], br_avail),
    )

    df_heat = pd.concat([df_sub, df_sw2], ignore_index=True).sort_values(["trade_date", "theme_layer", "theme_id"]).reset_index(drop=True)
    df_regime = _build_regime_daily(
        cal_dates, p_start, flash_avail, ir_avail,
        tot_msgs_eod, s1["matched_sub_msgs_eod"], s1["matched_sw2_msgs_eod"], ir_tot_eod,
        sub_names, sw2_list, sub_ri, sw2_ri,
    )

    df_heat.to_parquet(out_heat_path, index=False, compression="zstd")
    df_regime.to_parquet(out_regime_path, index=False, compression="zstd")
    sc.check_mem_guard(f"Stage4 ({tag})", limit_mb=1200.0)
    print(f"[Stage4] Wrote heat={df_heat.shape}, regime={df_regime.shape} in {time.time()-t0:.1f}s", flush=True)

    return {
        "flash_meta": json.loads(str(s1["meta_json"][0])),
        "ir_meta": json.loads(str(s2["meta_json"][0])),
        "retail_meta": json.loads(str(s3["meta_json"][0])),
        "broker_meta": json.loads(str(s_br["meta_json"][0])),
        "broker_active_days": int(br_avail[p_start:].sum()),
        "retail_gate_days": {
            "total_panel_days": int(len(df_regime)),
            "xq_active_days": int(xq_avail[p_start:].sum()),
            "gb_active_days": int(gb_avail[p_start:].sum()),
            "comm_active_days": int(comm_avail[p_start:].sum()),
            "any_retail_active_days": int(df_regime["retail_avail_flag"].sum()),
        },
    }


def run_pipeline(cutoff: str, out_heat: Path, out_regime: Path, reuse_cache: bool = False) -> Dict:
    tag = sc.tag_for_cutoff(cutoff)
    ctx = mp.get_context("spawn")
    stages = []
    if not reuse_cache:
        stages.extend([
            sc.stage0_calendar_and_sw2_returns,
            sc.stage1_scan_flash_news,
            sc.stage2_scan_ir_qa,
            sc.stage3_scan_retail,
            sc.stage_scan_broker_reports,
        ])
    elif not (sc.CACHE_DIR / f"stage_broker_{tag}.npz").exists():
        stages.append(sc.stage_scan_broker_reports)
    for fn in stages:
        p = ctx.Process(target=fn, args=(cutoff, tag))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker {fn.__name__} failed with exitcode={p.exitcode}")
    meta = stage4_assemble_panels(cutoff, tag, out_heat, out_regime)
    return meta


def verify_truncation_zero_diff(full_heat: Path, full_regime: Path, trunc_heat: Path, trunc_regime: Path, cutoff: str = "2024-12-31") -> Dict:
    """Strictly verify zero lookahead leakage: full[<=cutoff] vs trunc[<=cutoff] must have max_abs_diff == 0.0."""
    results = {}
    for label, fp_full, fp_trunc, key_cols in (
        ("industry_heat", full_heat, trunc_heat, ["trade_date", "theme_layer", "theme_id"]),
        ("regime_daily", full_regime, trunc_regime, ["trade_date"]),
    ):
        a = pd.read_parquet(fp_full)
        a = a[a["trade_date"] <= cutoff].sort_values(key_cols).reset_index(drop=True)
        b = pd.read_parquet(fp_trunc)
        b = b[b["trade_date"] <= cutoff].sort_values(key_cols).reset_index(drop=True)
        assert len(a) == len(b), f"{label} row mismatch: {len(a)} vs {len(b)}"
        assert list(a.columns) == list(b.columns), f"{label} col mismatch"

        max_abs = 0.0
        worst_col = ""
        nan_mismatches = 0
        str_mismatches = 0
        for col in a.columns:
            if pd.api.types.is_numeric_dtype(a[col]):
                va = a[col].to_numpy(dtype=np.float64)
                vb = b[col].to_numpy(dtype=np.float64)
                na = np.isnan(va)
                nb = np.isnan(vb)
                mm = int(np.sum(na != nb))
                nan_mismatches += mm
                both = ~na & ~nb
                if np.any(both):
                    d = float(np.max(np.abs(va[both] - vb[both])))
                    if d > max_abs:
                        max_abs = d
                        worst_col = col
            else:
                sa = a[col].fillna("").astype(str).to_numpy()
                sb = b[col].fillna("").astype(str).to_numpy()
                sm = int(np.sum(sa != sb))
                str_mismatches += sm

        results[label] = {
            "rows_le_20241231": int(len(a)),
            "columns_checked": int(len(a.columns)),
            "max_abs_diff": max_abs,
            "worst_col": worst_col,
            "nan_mask_mismatches": nan_mismatches,
            "str_mismatches": str_mismatches,
            "zero_leakage_pass": (max_abs == 0.0 and nan_mismatches == 0 and str_mismatches == 0),
        }
    return results


def evaluate_blind_windows(heat_path: Path, regime_path: Path) -> Dict:
    """Verify the 6 historical mainline windows + institutional lead vs retail lag timing."""
    df_h = pd.read_parquet(heat_path)
    df_r = pd.read_parquet(regime_path)
    sub_h = df_h[df_h["theme_layer"] == "SUB_THEME"].copy()
    sw2_h = df_h[df_h["theme_layer"] == "SW2"].copy()

    all_dates = sorted(df_r["trade_date"].unique())
    dt_to_i = {d: i for i, d in enumerate(all_dates)}

    out = {}
    for w_key, s_dt, e_dt, desc in BLIND_WINDOWS:
        r_win = df_r[(df_r["trade_date"] >= s_dt) & (df_r["trade_date"] <= e_dt)]
        h_win = sub_h[(sub_h["trade_date"] >= s_dt) & (sub_h["trade_date"] <= e_dt)]
        sw_win = sw2_h[(sw2_h["trade_date"] >= s_dt) & (sw2_h["trade_date"] <= e_dt)]

        reg_dist = r_win["text_regime"].value_counts().to_dict()
        # Top sub-themes by average heat_z_60d & total flash_cnt
        top_sub = (
            h_win.groupby("theme_name", as_index=False)
            .agg(mean_heat_z60=("heat_z_60d", "mean"), max_heat_z60=("heat_z_60d", "max"),
                 mean_ir_z60=("ir_surge_z_60d", "mean"), tot_flash_cnt=("flash_cnt", "sum"),
                 top3_days=("top3_streak_days", lambda s: int((s > 0).sum())))
            .sort_values("mean_heat_z60", ascending=False)
            .head(5)
        )
        top_sw2 = (
            sw_win.groupby("theme_name", as_index=False)
            .agg(mean_heat_z60=("heat_z_60d", "mean"), tot_flash_cnt=("flash_cnt", "sum"))
            .sort_values("mean_heat_z60", ascending=False)
            .head(5)
        )

        # Lead-lag test on the #1 sub-theme in this window (looking 25 trading days BEFORE s_dt through e_dt!)
        lead_theme = str(top_sub.iloc[0]["theme_name"]) if not top_sub.empty else ""
        lead_info = {}
        if lead_theme and s_dt in dt_to_i or any(d >= s_dt for d in all_dates):
            idx0 = next(i for i, d in enumerate(all_dates) if d >= s_dt)
            pre_dt = all_dates[max(0, idx0 - 25)]
            t_series = sub_h[(sub_h["theme_name"] == lead_theme) & (sub_h["trade_date"] >= pre_dt) & (sub_h["trade_date"] <= e_dt)].sort_values("trade_date")
            # First date where inst_ind_lead_z >= 0.8 & inst_lead_minus_retail_lag > 0.3 vs first date retail_lag_z >= 1.0 or retail peak
            inst_on = t_series[(t_series["inst_ind_lead_z"] >= 0.8) & (t_series["inst_lead_minus_retail_lag"] > 0.3)]
            gold_on = t_series[t_series["early_inst_golden_flag"] == 1.0]
            ret_hot = t_series[t_series["retail_lag_z"] >= 1.0]
            ret_peak_row = t_series.loc[t_series["retail_lag_z"].idxmax()] if t_series["retail_lag_z"].notna().any() else None
            inst_peak_row = t_series.loc[t_series["inst_ind_lead_z"].idxmax()] if t_series["inst_ind_lead_z"].notna().any() else None

            first_inst_dt = str(inst_on.iloc[0]["trade_date"]) if not inst_on.empty else None
            first_gold_dt = str(gold_on.iloc[0]["trade_date"]) if not gold_on.empty else None
            first_ret_dt = str(ret_hot.iloc[0]["trade_date"]) if not ret_hot.empty else None
            ret_peak_dt = str(ret_peak_row["trade_date"]) if ret_peak_row is not None else None
            inst_peak_dt = str(inst_peak_row["trade_date"]) if inst_peak_row is not None else None

            lead_days_vs_ret_first = (dt_to_i[first_ret_dt] - dt_to_i[first_inst_dt]) if (first_inst_dt and first_ret_dt) else None
            lead_days_vs_ret_peak = (dt_to_i[ret_peak_dt] - dt_to_i[first_inst_dt]) if (first_inst_dt and ret_peak_dt) else None
            lead_info = {
                "lead_theme": lead_theme,
                "first_inst_lead_dt": first_inst_dt,
                "first_golden_flag_dt": first_gold_dt,
                "inst_peak_dt": inst_peak_dt,
                "first_retail_hot_dt": first_ret_dt,
                "retail_peak_dt": ret_peak_dt,
                "inst_lead_days_before_retail_hot": lead_days_vs_ret_first,
                "inst_lead_days_before_retail_peak": lead_days_vs_ret_peak,
            }

        out[w_key] = {
            "expected_theme": desc,
            "window": f"{s_dt}..{e_dt}",
            "trading_days": int(len(r_win)),
            "regime_counts": reg_dist,
            "mean_hhi_20d": round(float(r_win["heat_hhi_20d"].mean()), 5) if r_win["heat_hhi_20d"].notna().any() else None,
            "mean_jaccard_5d": round(float(r_win["top3_jaccard_5d"].mean()), 3) if r_win["top3_jaccard_5d"].notna().any() else None,
            "mean_20v120_jaccard_5d": round(float(r_win["top3_20v120_jaccard_5d"].mean()), 3) if r_win["top3_20v120_jaccard_5d"].notna().any() else None,
            "mean_20v120_z": round(float(r_win["top3_20v120_z"].mean()), 3) if r_win["top3_20v120_z"].notna().any() else None,
            "top5_sub_themes": top_sub.to_dict(orient="records"),
            "top5_sw2": top_sw2.to_dict(orient="records"),
            "lead_lag_check": lead_info,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-27")
    ap.add_argument("--skip-trunc", action="store_true")
    ap.add_argument("--reuse-cache", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    print(f"=== W0-3 Build Full Panel (cutoff={args.cutoff}) ===", flush=True)
    meta_full = run_pipeline(args.cutoff, OUT_HEAT, OUT_REGIME, reuse_cache=args.reuse_cache)

    trunc_res = {}
    if not args.skip_trunc:
        print("=== W0-3 Build 2024-12-31 Truncated Panel for Zero-Leakage Check ===", flush=True)
        trunc_heat = sc.CACHE_DIR / "trunc_heat_20241231.parquet"
        trunc_regime = sc.CACHE_DIR / "trunc_regime_20241231.parquet"
        run_pipeline("2024-12-31", trunc_heat, trunc_regime, reuse_cache=args.reuse_cache)
        trunc_res = verify_truncation_zero_diff(OUT_HEAT, OUT_REGIME, trunc_heat, trunc_regime, "2024-12-31")
        print("Truncation Check:", json.dumps(trunc_res, ensure_ascii=False, indent=2), flush=True)
        for k, v in trunc_res.items():
            assert v["zero_leakage_pass"], f"TRUNCATION FAILED on {k}: {v}"

    blind = evaluate_blind_windows(OUT_HEAT, OUT_REGIME)
    df_r = pd.read_parquet(OUT_REGIME)
    regime_dist = df_r["text_regime"].value_counts().to_dict()

    audit = {
        "task": "W0_3_PIT_FLASH_IR_HEAT_AND_REGIME",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "outputs": {
            "industry_heat_parquet": str(OUT_HEAT),
            "regime_daily_parquet": str(OUT_REGIME),
            "audit_json": str(OUT_AUDIT),
        },
        "honest_source_coverage": {
            "panel_calendar_range": f"{df_r['trade_date'].min()}..{df_r['trade_date'].max()} ({len(df_r)} trading days)",
            "flash_news_exact_range": f"{meta_full['flash_meta']['min_dt']}..{meta_full['flash_meta']['max_dt']} (masked flash_avail_flag=0 outside 2021-01-19..2026-11-11)",
            "cninfo_ir_qa_exact_range": f"{meta_full['ir_meta']['min_dt']}..{meta_full['ir_meta']['max_dt']}",
            "retail_sources_range": meta_full["retail_meta"],
            "retail_causal_gate_days": meta_full["retail_gate_days"],
            "broker_reports_w0_1_merged": True,
            "broker_reports_meta": meta_full["broker_meta"],
            "broker_active_days": meta_full["broker_active_days"],
        },
        "yearly_uniformity": {
            "flash_news_by_year": meta_full["flash_meta"]["yr_counts"],
            "cninfo_ir_qa_by_year": meta_full["ir_meta"]["yr_counts"],
        },
        "pit_time_bucketing_spec": {
            "eod_trade_date": "pub_datetime_cst < T 15:00:00 -> T, else -> next trading day T+1",
            "bmo_trade_date": "pub_datetime_cst < T 09:20:00 -> T, else -> next trading day T+1",
            "overnight_burst": "items in [prev_T 15:00:00, T 09:20:00), strictly usable before T 09:20 auction",
            "t1_usage_spec": "Daily rows reflect day T 15:00 EOD state; T+1 morning strategies MUST consume *_t1 columns (where col_t1[T] == col[T-1]) plus overnight_burst/bmo_cnt.",
            "broker_report_eod_spec": "publish_date (no HH:MM:SS) -> conservative eod_trade_date = next_trade_date_if_holiday_else_same_day; trading strategies consume *_t1 (strictly +1 trading day lag).",
        },
        "truncation_check_2024_12_31": trunc_res,
        "regime_distribution_2021_2026": regime_dist,
        "blind_historical_windows": blind,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    with open(OUT_AUDIT, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"=== W0-3 DONE in {time.time()-t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

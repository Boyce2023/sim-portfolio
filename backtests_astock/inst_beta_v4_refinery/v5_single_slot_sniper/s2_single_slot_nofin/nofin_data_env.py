#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
nofin_data_env.py
100% pure tape, sub-sector rotation, attention, and institutional holding environment
for V5.1-S2-NOFIN (strictly zero corporate-ratio or price-volatility inputs).

Memory-disciplined streaming & disk-mmap architecture: peak RSS strictly < 1.8 GB.
Supports strict physical <= cutoff_date isolation for causal truncation proofs.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

import nofin_gov_ks as gov_ks

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
W1B_REG_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
W1B_POL_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
IR_HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
IR_REG_PARQ = DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet"
IND_REP_PARQ = DATA_DIR / "a_industry_reports_5y_pit.parquet"
BROKER_REP_PARQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
CONCEPT_BIZ_PARQ = DATA_DIR / "a_concept_business_pit.parquet"
TOP50_PM_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
FUND_HOLD_PARQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
MARGIN_PARQ = DATA_DIR / "a_margin_pit_2015_2026.parquet"
TODAY_FEAT_PARQ = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"
IR_QA_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
XQ_GB_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
US_PRICE_DIR = DATA_DIR / "us_price_db"

OUT_DIR = Path(__file__).resolve().parent

SW1_TO_US_ETF = {
    "电子": "SMH",
    "通信": "SMH",
    "计算机": "IGV",
    "传媒": "QQQ",
    "机械设备": "BOTZ",
    "汽车": "BOTZ",
    "电力设备": "QQQ",
    "有色金属": "COPX",
    "基础化工": "COPX",
    "煤炭": "XLE",
    "石油石化": "XLE",
    "医药生物": "XBI",
    "国防军工": "ITA",
}

W1B_REG_ALLOW_COLS = [
    "date",
    "csi300_open", "csi300_close", "csi300_r1_eod", "csi300_r20_eod", "csi300_r60_eod",
    "csi300_ab20_eod", "csi300_ab60_eod", "csi300_dd60_eod",
    "all_a_ab20_ratio", "all_a_ab60_ratio", "mkt_amt_pct250", "mkt_amt_ratio20",
    "sw2_ab20_ratio", "sw2_amt_hhi_5d", "sw2_top3_amt_share_5d", "sw2_ret20_top3_jaccard_20d",
    "tmt_ret5", "tmt_ret10", "tmt_ret20", "tmt_ret60", "tmt_amt_share_pct250",
    "tmt_below_ma10", "tmt_below_ma20", "tmt_vol_stall",
]

W1B_POL_ALLOW_COLS = [
    "date", "v3_score_eod", "w1b_v3_max5_eod_or_live", "w1b_bench_dd60_min5d",
    "w1b_amt_ratio20", "pos_cluster_causal_10d", "llm_is_hard_action_rescue_5d",
]


def _cs_rank_pct(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        ok = mask[t] & np.isfinite(mat[t])
        cnt = int(ok.sum())
        if cnt < 2:
            continue
        vals = mat[t, ok].astype(np.float64)
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float64)
        ranks[order] = np.arange(cnt, dtype=np.float64)
        sv = vals[order]
        i = 0
        while i < cnt:
            j = i + 1
            while j < cnt and sv[j] == sv[i]:
                j += 1
            if j - i > 1:
                ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        out[t, ok] = (ranks / (cnt - 1)).astype(np.float32)
    return out


def _within_group_rank_pct(mat: np.ndarray, grp: np.ndarray, mask: np.ndarray, unk_id: int) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        ok = mask[t] & np.isfinite(mat[t]) & (grp[t] != unk_id) & (grp[t] >= 0)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        g = grp[t, idx]
        v = mat[t, idx].astype(np.float64)
        order = np.lexsort((v, g))
        gs = g[order]
        vs = v[order]
        brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
        starts = np.r_[0, brk]
        ends = np.r_[brk, len(gs)]
        r_sorted = np.full(len(gs), 0.5, dtype=np.float64)
        for st, en in zip(starts, ends):
            m = en - st
            if m <= 1:
                continue
            rk = np.arange(m, dtype=np.float64)
            i = 0
            while i < m:
                j = i + 1
                while j < m and vs[st + j] == vs[st + i]:
                    j += 1
                if j - i > 1:
                    rk[i:j] = 0.5 * (i + j - 1)
                i = j
            r_sorted[st:en] = rk / (m - 1)
        out[t, idx[order]] = r_sorted.astype(np.float32)
    return out


def _rolling_mean_2d(mat: np.ndarray, win: int, min_p: int) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - win)
    hi = np.arange(1, T + 1)
    chunk = 800
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), dtype=np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), dtype=np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        s = cs_v[hi] - cs_v[lo]
        c = cs_c[hi] - cs_c[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(c >= min_p, s / np.maximum(c, 1), np.nan).astype(np.float32)
    return out


def _rolling_max_2d(mat: np.ndarray, win: int) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    chunk = 600
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(win, min_periods=1).max().to_numpy(np.float32)
    return out


def _rolling_min_2d(mat: np.ndarray, win: int) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    chunk = 600
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(win, min_periods=1).min().to_numpy(np.float32)
    return out


def _ffill_chunked(mat: np.ndarray, limit: int | None = None) -> np.ndarray:
    T, N = mat.shape
    out = np.empty((T, N), dtype=np.float32)
    chunk = 600
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).ffill(limit=limit).to_numpy(np.float32)
    return out


def _causal_sector_desoe(
    cdir: Path,
    sw_mat: np.ndarray,
    unk_id: int,
    n_groups: int,
    out_map: dict[str, str],
) -> list[str]:
    ht_ev = np.load(cdir / "has_trade.npy")
    trad_ev = np.load(cdir / "tradable_T.npy")
    r1_ev = np.load(cdir / "r1.npy")
    amt_ev = np.load(cdir / "amount_yuan.npy")
    amt20_ev = np.load(cdir / "amt20_yi.npy")
    fmv_ev = np.load(cdir / "float_mv_yi.npy")
    ma20_ev = np.load(cdir / "ma20.npy")
    ac_ev = np.load(cdir / "adj_close.npy")
    zt_ev = np.load(cdir / "zt_flag.npy")

    T, N = ht_ev.shape
    K = n_groups
    valid_k = np.zeros((T, K), dtype=bool)
    ex3_r1 = np.full((T, K), np.nan, dtype=np.float64)
    med_r1 = np.full((T, K), np.nan, dtype=np.float64)
    t5a_r1 = np.full((T, K), np.nan, dtype=np.float64)
    ind_amt = np.zeros((T, K), dtype=np.float64)
    pct_ma20 = np.full((T, K), np.nan, dtype=np.float32)
    zt_pct = np.zeros((T, K), dtype=np.float32)
    grp_cnt = np.zeros((T, K), dtype=np.float32)
    mkt_amt = np.zeros(T, dtype=np.float64)

    for t in range(T):
        ok = ht_ev[t] & trad_ev[t] & np.isfinite(r1_ev[t]) & (sw_mat[t] >= 0) & (sw_mat[t] != unk_id)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        gs = sw_mat[t, idx]
        fmvs = np.nan_to_num(fmv_ev[t, idx], nan=0.0)
        mkt_amt[t] = float(np.nansum(amt_ev[t, idx]) / 1e8)
        order = np.lexsort((-fmvs, gs))
        gs_s = gs[order]
        cols = idx[order]
        brk = np.flatnonzero(gs_s[1:] != gs_s[:-1]) + 1
        starts = np.r_[0, brk]
        ends = np.r_[brk, len(gs_s)]
        ab20_t = np.isfinite(ac_ev[t]) & np.isfinite(ma20_ev[t]) & (ac_ev[t] > ma20_ev[t])
        for st, en in zip(starts, ends):
            gid = int(gs_s[st])
            cnt = en - st
            if cnt <= 0:
                continue
            valid_k[t, gid] = True
            grp_cnt[t, gid] = float(cnt)
            cs = cols[st:en]
            gr1 = r1_ev[t, cs].astype(np.float64)
            gam = np.nan_to_num(amt_ev[t, cs].astype(np.float64) / 1e8, nan=0.0)
            ga20 = np.nan_to_num(amt20_ev[t, cs].astype(np.float64), nan=0.0)
            k_drop = min(3, max(0, cnt - 3))
            ex3_r1[t, gid] = float(np.mean(gr1[k_drop:]))
            med_r1[t, gid] = float(np.median(gr1))
            k5 = min(5, cnt)
            top5_i = np.argpartition(-ga20, k5 - 1)[:k5]
            t5a_r1[t, gid] = float(np.mean(gr1[top5_i]))
            ind_amt[t, gid] = float(np.sum(gam))
            pct_ma20[t, gid] = float(np.mean(ab20_t[cs]))
            zt_pct[t, gid] = float(np.mean(zt_ev[t, cs]))

    del ht_ev, trad_ev, r1_ev, amt_ev, amt20_ev, fmv_ev, ma20_ev, ac_ev, zt_ev
    gc.collect()

    ind_amt_sh = np.where(mkt_amt[:, None] > 1.0, ind_amt / np.maximum(mkt_amt[:, None], 1.0), 0.0)

    def _comp_ret(r1_k: np.ndarray, w: int) -> np.ndarray:
        lg = np.where(valid_k, np.log1p(np.clip(np.nan_to_num(r1_k, nan=0.0), -0.3, 0.3)), 0.0)
        cnt = valid_k.astype(np.int32)
        cs_l = np.vstack([np.zeros((1, K), dtype=np.float64), np.cumsum(lg, axis=0)])
        cs_c = np.vstack([np.zeros((1, K), dtype=np.int32), np.cumsum(cnt, axis=0)])
        lo = np.maximum(0, np.arange(1, T + 1) - w)
        hi = np.arange(1, T + 1)
        s = cs_l[hi] - cs_l[lo]
        c = cs_c[hi] - cs_c[lo]
        return np.where(valid_k & (c >= max(1, w // 2)), np.expm1(s), np.nan).astype(np.float32)

    ex3_5, ex3_20 = _comp_ret(ex3_r1, 5), _comp_ret(ex3_r1, 20)
    med_5, med_20 = _comp_ret(med_r1, 5), _comp_ret(med_r1, 20)
    t5a_5, t5a_20 = _comp_ret(t5a_r1, 5), _comp_ret(t5a_r1, 20)

    amt_ma20 = _rolling_mean_2d(np.where(valid_k, ind_amt.astype(np.float32), np.nan), 20, 10)
    amt_ma60 = _rolling_mean_2d(np.where(valid_k, ind_amt.astype(np.float32), np.nan), 60, 20)
    sh_5 = _rolling_mean_2d(np.where(valid_k, ind_amt_sh.astype(np.float32), np.nan), 5, 3)
    sh_60 = _rolling_mean_2d(np.where(valid_k, ind_amt_sh.astype(np.float32), np.nan), 60, 20)

    amt_20v60 = np.where(valid_k & (amt_ma60 > 0), amt_ma20 / np.maximum(amt_ma60, 1e-6), np.nan).astype(np.float32)
    sh_5v60 = np.where(valid_k & (sh_60 > 0), sh_5 / np.maximum(sh_60, 1e-6), np.nan).astype(np.float32)

    sh_5_df = pd.DataFrame(sh_5)
    sh_mu = sh_5_df.shift(1).rolling(60, min_periods=20).mean().to_numpy(np.float32)
    sh_sd = np.maximum(sh_5_df.shift(1).rolling(60, min_periods=20).std().to_numpy(np.float32), 1e-4)
    sh_z60 = np.where(valid_k & np.isfinite(sh_mu), (sh_5 - sh_mu) / sh_sd, np.nan).astype(np.float32)

    pma20_c5 = np.full((T, K), np.nan, dtype=np.float32)
    pma20_c5[5:] = np.where(valid_k[5:] & valid_k[:-5], pct_ma20[5:] - pct_ma20[:-5], np.nan)
    zt_5d = _rolling_mean_2d(zt_pct, 5, 3)

    idx_lvl = np.cumprod(1.0 + np.where(valid_k, np.nan_to_num(ex3_r1, nan=0.0), 0.0), axis=0).astype(np.float32)
    idx_hi60 = _rolling_max_2d(idx_lvl, 60)
    sec_dd60 = np.where(valid_k & (idx_hi60 > 0), idx_lvl / np.maximum(idx_hi60, 1e-6) - 1.0, np.nan).astype(np.float32)

    desoe_20 = (
        0.25 * np.nan_to_num(_cs_rank_pct(ex3_20, valid_k), nan=0.5)
        + 0.20 * np.nan_to_num(_cs_rank_pct(med_20, valid_k), nan=0.5)
        + 0.20 * np.nan_to_num(_cs_rank_pct(t5a_20, valid_k), nan=0.5)
        + 0.20 * np.nan_to_num(_cs_rank_pct(pct_ma20, valid_k), nan=0.5)
        + 0.15 * np.nan_to_num(_cs_rank_pct(amt_20v60, valid_k), nan=0.5)
    ).astype(np.float32)
    desoe_20 = np.where(valid_k & np.isfinite(ex3_20), desoe_20, np.nan).astype(np.float32)
    desoe_20_rk = _cs_rank_pct(desoe_20, valid_k)

    desoe_5 = (
        0.25 * np.nan_to_num(_cs_rank_pct(ex3_5, valid_k), nan=0.5)
        + 0.20 * np.nan_to_num(_cs_rank_pct(med_5, valid_k), nan=0.5)
        + 0.20 * np.nan_to_num(_cs_rank_pct(t5a_5, valid_k), nan=0.5)
        + 0.20 * np.nan_to_num(_cs_rank_pct(sh_5v60, valid_k), nan=0.5)
        + 0.15 * np.nan_to_num(_cs_rank_pct(pma20_c5, valid_k), nan=0.5)
    ).astype(np.float32)
    desoe_5 = np.where(valid_k & np.isfinite(ex3_5), desoe_5, np.nan).astype(np.float32)
    desoe_5_rk = _cs_rank_pct(desoe_5, valid_k)

    k_mats = {
        "desoe_20d": desoe_20_rk,
        "desoe_5d": desoe_5_rk,
        "pct_ma20": pct_ma20,
        "amt_share_z60": sh_z60,
        "zt_pct_5d": zt_5d,
        "sec_dd60": sec_dd60,
        "amt_share_5d": sh_5,
        "liq_cnt": grp_cnt,
    }
    saved = []
    for key, fname in out_map.items():
        k_mat = k_mats[key]
        out = np.full((T, N), np.nan, dtype=np.float32)
        for t in range(T):
            g = sw_mat[t]
            ok = (g >= 0) & (g != unk_id) & (g < K)
            out[t, ok] = k_mat[t, g[ok]]
        np.save(cdir / f"{fname}.npy", out)
        saved.append(fname)
        del out
    gc.collect()
    return saved


def _compute_4state_regime_eod(dates_ev: np.ndarray, cutoff_date: str | None) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    wb = pd.read_parquet(W1B_REG_PARQ, columns=W1B_REG_ALLOW_COLS)
    wb["date"] = wb["date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        wb = wb[wb["date"] <= cutoff_date]
    wb = wb.set_index("date").reindex([str(d) for d in dates_ev]).reset_index()

    text_unip = np.zeros(len(wb), dtype=bool)
    if IR_REG_PARQ.exists():
        ir = pd.read_parquet(IR_REG_PARQ, columns=["trade_date", "text_regime"])
        ir["trade_date"] = ir["trade_date"].astype(str).str.slice(0, 10)
        if cutoff_date:
            ir = ir[ir["trade_date"] <= cutoff_date]
        ir_map = dict(zip(ir["trade_date"], ir["text_regime"].astype(str)))
        text_unip = np.array([ir_map.get(str(d), "") == "UNIPOLAR_MAINLINE" for d in wb["date"]], dtype=bool)

    c3_ab60 = wb["csi300_ab60_eod"].fillna(0.0).to_numpy(np.float64)
    c3_r60 = wb["csi300_r60_eod"].fillna(0.0).to_numpy(np.float64)
    all_ab60 = wb["all_a_ab60_ratio"].fillna(0.0).to_numpy(np.float64)
    amt_pct = wb["mkt_amt_pct250"].fillna(0.5).to_numpy(np.float64)
    tmt_r60 = wb["tmt_ret60"].fillna(0.0).to_numpy(np.float64)
    tmt_sh = wb["tmt_amt_share_pct250"].fillna(0.0).to_numpy(np.float64)
    tmt_bm10 = wb["tmt_below_ma10"].fillna(0.0).to_numpy(np.float64)
    tmt_bm20 = wb["tmt_below_ma20"].fillna(0.0).to_numpy(np.float64)
    tmt_r5 = wb["tmt_ret5"].fillna(0.0).to_numpy(np.float64)
    tmt_r10 = wb["tmt_ret10"].fillna(0.0).to_numpy(np.float64)
    tmt_r20 = wb["tmt_ret20"].fillna(0.0).to_numpy(np.float64)
    tmt_vst = wb["tmt_vol_stall"].fillna(0.0).to_numpy(np.float64)
    sw2_hhi = wb["sw2_amt_hhi_5d"].fillna(0.0).to_numpy(np.float64)
    sw2_t3sh = wb["sw2_top3_amt_share_5d"].fillna(0.0).to_numpy(np.float64)
    sw2_jac = wb["sw2_ret20_top3_jaccard_20d"].fillna(0.0).to_numpy(np.float64)
    sw2_ab20 = wb["sw2_ab20_ratio"].fillna(0.0).to_numpy(np.float64)

    s4_bear = ((c3_ab60 == 0) & (c3_r60 < -0.03)) | ((c3_ab60 == 0) & (all_ab60 < 0.30) & (amt_pct < 0.45))
    s3_def = (~s4_bear) & (
        (tmt_r60 > 0.03)
        & (tmt_sh >= 0.65)
        & (tmt_bm10 == 1)
        & (tmt_bm20 == 1)
        & ((tmt_r5 < -0.02) | (tmt_r10 < -0.03) | (tmt_vst == 1))
        & (tmt_r20 >= -0.08)
    )
    s1_unip = (~s4_bear) & (~s3_def) & (
        ((c3_ab60 == 1) | (all_ab60 >= 0.40))
        & ((sw2_hhi >= 0.0235) | (sw2_t3sh >= 0.160))
        & ((sw2_jac >= 0.30) | text_unip)
        & (sw2_ab20 >= 0.20)
    )
    state_eod = np.where(
        s4_bear, "STATE_4_BEAR_FREEZE_CASH",
        np.where(s3_def, "STATE_3_TECH_EARLY_BREAK_DEFENSE",
                 np.where(s1_unip, "STATE_1_UNIPOLAR_MAINLINE", "STATE_2_FAST_ROTATION"))
    )

    wp = pd.read_parquet(W1B_POL_PARQ, columns=W1B_POL_ALLOW_COLS)
    wp["date"] = wp["date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        wp = wp[wp["date"] <= cutoff_date]
    wp = wp.set_index("date").reindex([str(d) for d in dates_ev]).reset_index()

    v3e = wp["v3_score_eod"].fillna(0.0).to_numpy(np.float64)
    v3m5 = wp["w1b_v3_max5_eod_or_live"].fillna(0.0).to_numpy(np.float64)
    dd60m5 = wp["w1b_bench_dd60_min5d"].fillna(0.0).to_numpy(np.float64)
    amtr20 = wp["w1b_amt_ratio20"].fillna(0.0).to_numpy(np.float64)
    cl10 = wp["pos_cluster_causal_10d"].fillna(0.0).to_numpy(np.float64)
    hr5 = wp["llm_is_hard_action_rescue_5d"].fillna(0.0).to_numpy(np.float64)
    f6_16 = (dd60m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2.0) & ((hr5 >= 1.0) | (v3m5 >= 65.0))
    pol_d0 = (v3e >= 60.0) | f6_16
    pol_win20 = pd.Series(pol_d0.astype(np.int8)).rolling(20, min_periods=1).max().to_numpy(bool)
    return state_eod, wb, pol_win20


def _stream_adaily_day(date_str: str) -> pd.DataFrame:
    """Read single trading day from a_daily.parquet inside an isolated child process so parent RSS stays < 1.8 GB."""
    import io
    import subprocess
    import sys

    code = (
        "import gc, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq, pandas as pd, sys; "
        f"pf = pq.ParquetFile({str(PRICE_DIR / 'a_daily.parquet')!r}); "
        "cols = ['date','ticker','open','high','low','close','volume','amount','turn','qfq_factor']; "
        f"tdt = pd.Timestamp({date_str!r}); chunks = []; "
        "\nfor bi, b in enumerate(pf.iter_batches(batch_size=50000, columns=cols)):\n"
        "    sub = b.filter(pc.equal(b['date'], tdt))\n"
        "    if sub.num_rows > 0: chunks.append(sub.to_pandas())\n"
        "    del b, sub\n"
        "    if bi % 8 == 7: pa.default_memory_pool().release_unused()\n"
        "df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=cols); "
        "sys.stdout.write(df.to_json(orient='records', date_format='iso'))"
    )
    raw = subprocess.check_output([sys.executable, "-c", code], text=True)
    return pd.read_json(io.StringIO(raw), orient="records") if raw.strip() else pd.DataFrame()


def build_nofin_cache(cutoff_date: str | None = None, force: bool = False) -> Path:
    """Build pure non-ratio mmap cache in s2_single_slot_nofin/_cache_nofin_{tag}/ (< 1.2 GB peak RSS)."""
    tag = "full" if cutoff_date is None else f"trunc_{cutoff_date.replace('-', '')}"
    cdir = OUT_DIR / f"_cache_nofin_{tag}"
    meta_p = cdir / "_meta.json"
    if meta_p.exists() and not force:
        return cdir

    cdir.mkdir(parents=True, exist_ok=True)
    eff_cut = cutoff_date or "2026-11-27"

    dates_w2b = np.array([str(x) for x in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    t_w2b_end = int(np.searchsorted(dates_w2b, eff_cut, side="right"))
    dates_base = dates_w2b[:t_w2b_end]
    codes = np.array([str(x).zfill(6) for x in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    tickers = np.array([str(x) for x in np.load(W2B_RAW / "tickers.npy")], dtype="<U12")
    bt = np.load(W2B_RAW / "board_type.npy").astype(np.int8)
    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        sw_vocab = json.load(f)
    N = len(tickers)
    tk_to_j = {str(t): j for j, t in enumerate(tickers)}
    c6_to_j = {str(c): j for j, c in enumerate(codes)}

    need_1127 = (eff_cut >= "2026-11-27") and ("2026-11-27" not in set(dates_base))
    dates_all = np.append(dates_base, np.array(["2026-11-27"], dtype="<U10")) if need_1127 else dates_base
    T_all = len(dates_all)
    i16 = int(np.searchsorted(dates_all, "2016-01-04", side="left"))
    dates_ev = dates_all[i16:]
    T_ev = len(dates_ev)

    np.save(cdir / "dates.npy", dates_ev)
    np.save(cdir / "codes.npy", codes)
    np.save(cdir / "tickers.npy", tickers)
    np.save(cdir / "board_type.npy", bt)

    ad27_map: dict[int, tuple] = {}
    tf_map: dict[str, dict] = {}
    if need_1127:
        ad27 = _stream_adaily_day("2026-11-27")
        tf = pd.read_parquet(TODAY_FEAT_PARQ, columns=["c6", "is_st", "float_mv_yi", "total_mv_yi", "is_tradable"])
        tf["c6"] = tf["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
        tf_map = tf.set_index("c6").to_dict(orient="index")
        for r in ad27.itertuples(index=False):
            j = tk_to_j.get(str(r.ticker), -1)
            if j >= 0:
                q = float(r.qfq_factor) if (pd.notna(r.qfq_factor) and float(r.qfq_factor) > 0) else 1.0
                v = float(r.volume) if pd.notna(r.volume) else 0.0
                ad27_map[j] = (
                    float(r.open), float(r.high), float(r.low), float(r.close),
                    v, float(r.amount) if pd.notna(r.amount) else 0.0,
                    float(r.turn) if pd.notna(r.turn) else 0.0, q,
                )
        del ad27, tf
        gc.collect()

    RAW_NAME_MAP = {"sw1": "sw_l1", "sw2": "sw_l2", "sw3": "sw_l3"}

    def _build_all(nm: str, dtype, fill_val=np.nan) -> np.ndarray:
        raw_nm = RAW_NAME_MAP.get(nm, nm)
        mm = np.load(W2B_RAW / f"{raw_nm}.npy", mmap_mode="r")
        arr = np.full((T_all, N), fill_val, dtype=dtype)
        arr[:t_w2b_end] = mm[:t_w2b_end].astype(dtype)
        del mm
        return arr

    # Stage 1: Core binary flags + SW + raw/adj prices written immediately to disk & freed
    for nm, dtype, fv in [
        ("has_trade", bool, False), ("tradable_T", bool, False), ("is_st", bool, False),
        ("days_listed", np.int16, -1), ("sw1", np.int16, sw_vocab["unk1"]),
        ("sw2", np.int16, sw_vocab["unk2"]), ("sw3", np.int16, sw_vocab["unk3"]),
    ]:
        a = _build_all(nm, dtype, fv)
        if need_1127:
            if nm in ("sw1", "sw2", "sw3", "is_st"):
                a[-1] = a[-2]
            if nm == "days_listed":
                a[-1] = np.where(a[-2] >= 0, a[-2] + 1, 1)
            for j, rec in ad27_map.items():
                tfi = tf_map.get(str(codes[j]))
                has_t = rec[4] > 0 and rec[3] > 0
                if nm == "has_trade":
                    a[-1, j] = has_t
                elif nm == "tradable_T":
                    a[-1, j] = has_t and (bool(tfi["is_tradable"]) if tfi else True)
                elif nm == "is_st" and tfi:
                    a[-1, j] = bool(tfi["is_st"])
        np.save(cdir / f"{nm}.npy", a[i16:])
        del a
    gc.collect()

    ht_all = _build_all("has_trade", bool, False)
    if need_1127:
        for j, rec in ad27_map.items():
            ht_all[-1, j] = rec[4] > 0 and rec[3] > 0

    for nm, idx_ad, adj_by_q in [
        ("open_raw", 0, False), ("close_raw", 3, False), ("qfq_factor", 7, False),
        ("adj_open", 0, True), ("adj_high", 1, True), ("adj_low", 2, True),
        ("float_mv_yi", -1, False), ("total_mv_yi", -2, False),
    ]:
        a = _build_all(nm, np.float32, np.nan)
        if need_1127:
            if nm in ("float_mv_yi", "total_mv_yi"):
                a[-1] = a[-2]
                for c6, tfi in tf_map.items():
                    j = c6_to_j.get(c6, -1)
                    if j >= 0 and pd.notna(tfi[nm]):
                        a[-1, j] = float(tfi[nm])
            else:
                for j, rec in ad27_map.items():
                    a[-1, j] = (rec[idx_ad] / rec[7]) if adj_by_q else rec[idx_ad]
        np.save(cdir / f"{nm}.npy", a[i16:])
        del a
    gc.collect()

    ac_all = _build_all("adj_close", np.float32, np.nan)
    if need_1127:
        for j, rec in ad27_map.items():
            ac_all[-1, j] = rec[3] / rec[7]
    np.save(cdir / "adj_close.npy", ac_all[i16:])
    ac_ff = _ffill_chunked(np.where(ht_all & np.isfinite(ac_all) & (ac_all > 0), ac_all, np.nan))
    del ac_all
    gc.collect()

    prev_ac = np.full((T_all, N), np.nan, dtype=np.float32)
    prev_ac[1:] = ac_ff[:-1]
    np.save(cdir / "prev_adj_close.npy", prev_ac[i16:])

    # Limit ratios + returns (load small arrays cleanly, free immediately)
    is_st_ev = np.load(cdir / "is_st.npy")
    ao_ev = np.load(cdir / "adj_open.npy")
    ah_ev = np.load(cdir / "adj_high.npy")
    al_ev = np.load(cdir / "adj_low.npy")
    trad_ev = np.load(cdir / "tradable_T.npy")

    lim_ev = np.full((T_ev, N), 0.10, dtype=np.float32)
    i_cyb20 = int(np.searchsorted(dates_ev, "2020-08-24", side="left"))
    lim_ev[:, bt == 2] = 0.20
    lim_ev[i_cyb20:, bt == 1] = 0.20
    lim_ev[:, bt == 3] = 0.30
    lim_ev[is_st_ev] = 0.05

    ht_ev = ht_all[i16:]
    with np.errstate(divide="ignore", invalid="ignore"):
        r1_ev = np.where(ht_ev & (prev_ac[i16:] > 0), ac_ff[i16:] / prev_ac[i16:] - 1.0, np.nan).astype(np.float32)
        op_ret_ev = np.where(ht_ev & (prev_ac[i16:] > 0), ao_ev / prev_ac[i16:] - 1.0, np.nan).astype(np.float32)
        zt_ev = ht_ev & (r1_ev >= (lim_ev - 0.0025))
        one_zt = ht_ev & (np.abs(ah_ev - al_ev) <= np.maximum(ah_ev * 1e-4, 1e-4)) & (op_ret_ev >= (lim_ev - 0.0025))
        one_dt = ht_ev & (np.abs(ah_ev - al_ev) <= np.maximum(ah_ev * 1e-4, 1e-4)) & (op_ret_ev <= (-lim_ev + 0.0025))
        buyable_ev = trad_ev & (~one_zt) & (op_ret_ev < (lim_ev - 0.0025))
        sellable_ev = trad_ev & (~one_dt) & (op_ret_ev > (-lim_ev + 0.0025))
    np.save(cdir / "r1.npy", r1_ev)
    np.save(cdir / "zt_flag.npy", zt_ev)
    np.save(cdir / "buyable_day.npy", buyable_ev)
    np.save(cdir / "sellable_day.npy", sellable_ev)
    del is_st_ev, ao_ev, ah_ev, al_ev, trad_ev, ht_ev
    del r1_ev, op_ret_ev, zt_ev, one_zt, one_dt, buyable_ev, sellable_ev, lim_ev, prev_ac
    gc.collect()

    for lag in (3, 5, 20, 60):
        denom = np.r_[np.full((lag, N), np.nan, dtype=np.float32), ac_ff[:-lag]]
        with np.errstate(divide="ignore", invalid="ignore"):
            rl = np.where(ht_all & (denom > 0), ac_ff / denom - 1.0, np.nan).astype(np.float32)
        np.save(cdir / f"r{lag}.npy", rl[i16:])
        del rl, denom

    for win, minp in [(10, 6), (20, 12), (30, 18), (60, 30), (120, 60)]:
        ma = _rolling_mean_2d(ac_ff, win, minp)
        np.save(cdir / f"ma{win}.npy", ma[i16:])
        if win == 20:
            sl5 = np.full((T_all, N), np.nan, dtype=np.float32)
            sl5[5:] = ma[5:] - ma[:-5]
            np.save(cdir / "ma20_slope5.npy", sl5[i16:])
            del sl5
        del ma
    gc.collect()

    # High/Low position & dd60 -> free before loading adj_open for upsh
    ah_all = _build_all("adj_high", np.float32, np.nan)
    if need_1127:
        for j, rec in ad27_map.items():
            ah_all[-1, j] = rec[1] / rec[7]
    hi60 = _rolling_max_2d(np.where(ht_all, ah_all, ac_ff), 60)
    hi120 = _rolling_max_2d(np.where(ht_all, ah_all, ac_ff), 120)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd60 = np.where(hi60 > 0, ac_ff / np.maximum(hi60, 1e-6) - 1.0, np.nan).astype(np.float32)
    np.save(cdir / "hi60.npy", hi60[i16:])
    np.save(cdir / "hi120.npy", hi120[i16:])
    np.save(cdir / "dd60.npy", dd60[i16:])
    del hi60, dd60

    al_all = _build_all("adj_low", np.float32, np.nan)
    if need_1127:
        for j, rec in ad27_map.items():
            al_all[-1, j] = rec[2] / rec[7]
    lo120 = _rolling_min_2d(np.where(ht_all, al_all, ac_ff), 120)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos120 = np.where(hi120 > lo120, (ac_ff - lo120) / np.maximum(hi120 - lo120, 1e-6), np.nan).astype(np.float32)
    np.save(cdir / "pos120.npy", pos120[i16:])
    del hi120, lo120, pos120
    gc.collect()

    ao_all = _build_all("adj_open", np.float32, np.nan)
    if need_1127:
        for j, rec in ad27_map.items():
            ao_all[-1, j] = rec[0] / rec[7]
    hl = np.maximum(ah_all - al_all, 1e-4)
    upsh_1d = np.where(ht_all, (ah_all - np.maximum(ao_all, ac_ff)) / hl, np.nan).astype(np.float32)
    del ah_all, al_all, ao_all, hl, ac_ff
    upsh_5d = _rolling_mean_2d(upsh_1d, 5, 3)
    np.save(cdir / "upsh_1d.npy", upsh_1d[i16:])
    np.save(cdir / "upsh_5d.npy", upsh_5d[i16:])
    del upsh_1d, upsh_5d
    gc.collect()

    # Amount & Turnover indicators
    amt_all = _build_all("amount", np.float32, 0.0)
    if need_1127:
        for j, rec in ad27_map.items():
            amt_all[-1, j] = rec[5]
    np.save(cdir / "amount_yuan.npy", amt_all[i16:])
    amt_yi = np.where(ht_all & (amt_all > 0), amt_all / 1e8, np.nan).astype(np.float32)
    del amt_all
    amt5 = _rolling_mean_2d(amt_yi, 5, 3)
    amt20 = _rolling_mean_2d(amt_yi, 20, 10)
    with np.errstate(divide="ignore", invalid="ignore"):
        amt5v20 = np.where(amt20 > 0, amt5 / np.maximum(amt20, 1e-6), np.nan).astype(np.float32)
        amtr20 = np.where(amt20 > 0, amt_yi / np.maximum(amt20, 1e-6), np.nan).astype(np.float32)
    np.save(cdir / "amt20_yi.npy", amt20[i16:])
    np.save(cdir / "amt5v20.npy", amt5v20[i16:])
    np.save(cdir / "amt_ratio20.npy", amtr20[i16:])
    del amt5, amt5v20, amtr20
    amt60 = _rolling_mean_2d(amt_yi, 60, 20)
    del amt_yi
    with np.errstate(divide="ignore", invalid="ignore"):
        amt20v60 = np.where(amt60 > 0, amt20 / np.maximum(amt60, 1e-6), np.nan).astype(np.float32)
    np.save(cdir / "amt20v60.npy", amt20v60[i16:])
    del amt20, amt60, amt20v60

    turn_all = _build_all("turn", np.float32, np.nan)
    if need_1127:
        for j, rec in ad27_map.items():
            turn_all[-1, j] = rec[6]
    turn60 = _rolling_mean_2d(np.where(ht_all, turn_all, np.nan), 60, 20)
    np.save(cdir / "turn60.npy", turn60[i16:])
    del turn_all, turn60, ht_all
    gc.collect()

    # Stage 2: Governance mask, Regime, SW1/SW2/SW3 streaming save (one level at a time)
    is_st_ev = np.load(cdir / "is_st.npy")
    gov_block, gov_meta = gov_ks.build_nofin_gov_mask(dates_ev, codes, is_st_ev, cutoff_date=eff_cut)
    np.save(cdir / "gov_block.npy", gov_block)
    del gov_block, is_st_ev
    gc.collect()

    state_eod, wb_df, pol_win20 = _compute_4state_regime_eod(dates_ev, cutoff_date=eff_cut)
    pd.DataFrame({
        "date": [str(d) for d in dates_ev],
        "state_eod": state_eod,
        "pol_win20": pol_win20.astype(np.int8),
        "csi300_open": wb_df["csi300_open"].to_numpy(np.float64),
        "csi300_close": wb_df["csi300_close"].to_numpy(np.float64),
        "csi300_r60_eod": wb_df["csi300_r60_eod"].to_numpy(np.float64),
        "all_a_ab60_ratio": wb_df["all_a_ab60_ratio"].to_numpy(np.float64),
        "sw2_ab20_ratio": wb_df["sw2_ab20_ratio"].to_numpy(np.float64),
    }).to_parquet(cdir / "regime_panel.parquet", index=False)
    del state_eod, wb_df, pol_win20

    factor_names = []
    sw1_arr = np.load(cdir / "sw1.npy")
    factor_names.extend(_causal_sector_desoe(cdir, sw1_arr, sw_vocab["unk1"], len(sw_vocab["sw1"]), {
        "desoe_20d": "f_sw1_desoe_20d",
        "desoe_5d": "f_sw1_desoe_5d",
        "zt_pct_5d": "f_sw1_zt_pct_5d",
        "amt_share_z60": "f_sw1_amt_share_z60",
    }))
    del sw1_arr
    gc.collect()

    sw2_arr = np.load(cdir / "sw2.npy")
    factor_names.extend(_causal_sector_desoe(cdir, sw2_arr, sw_vocab["unk2"], len(sw_vocab["sw2"]), {
        "desoe_20d": "f_sw2_desoe_20d",
        "desoe_5d": "f_sw2_desoe_5d",
        "amt_share_z60": "f_sw2_amt_share_z60",
        "zt_pct_5d": "f_sw2_zt_pct_5d",
        "pct_ma20": "f_sw2_pct_ma20",
        "sec_dd60": "f_sw2_dd60",
        "amt_share_5d": "f_sw2_amt_share_5d",
        "liq_cnt": "f_sw2_liq_cnt",
    }))
    del sw2_arr
    gc.collect()

    sw3_arr = np.load(cdir / "sw3.npy")
    _causal_sector_desoe(cdir, sw3_arr, sw_vocab["unk3"], len(sw_vocab["sw3"]), {"desoe_20d": "f_sw3_desoe_20d"})
    del sw3_arr
    sw3_raw = np.load(cdir / "f_sw3_desoe_20d.npy")
    sw2_desoe = np.load(cdir / "f_sw2_desoe_20d.npy")
    np.save(cdir / "f_sw3_desoe_20d.npy", np.where(np.isfinite(sw3_raw), sw3_raw, sw2_desoe).astype(np.float32))
    factor_names.append("f_sw3_desoe_20d")
    del sw3_raw, sw2_desoe
    gc.collect()

    # Stage 3: Pure stock tape & intra-SW2 ranks (sequential save & immediate free)
    elig = (
        np.load(cdir / "has_trade.npy")
        & np.load(cdir / "tradable_T.npy")
        & (~np.load(cdir / "is_st.npy"))
        & (np.load(cdir / "days_listed.npy") >= 60)
        & (np.load(cdir / "close_raw.npy") >= 1.2)
        & (np.load(cdir / "amt20_yi.npy") >= 2.0)
    )
    sw2_arr = np.load(cdir / "sw2.npy")
    for src_nm, fn_nm, fn_call in [
        ("r3", "f_intra_sw2_r3", lambda a: _within_group_rank_pct(a, sw2_arr, elig, sw_vocab["unk2"])),
        ("r20", "f_intra_sw2_r20", lambda a: _within_group_rank_pct(a, sw2_arr, elig, sw_vocab["unk2"])),
        ("r60", "f_intra_sw2_r60", lambda a: _within_group_rank_pct(a, sw2_arr, elig, sw_vocab["unk2"])),
        ("r20", "f_rk_r20", lambda a: _cs_rank_pct(a, elig)),
        ("r60", "f_rk_r60", lambda a: _cs_rank_pct(a, elig)),
        ("amt5v20", "f_rk_amt5v20", lambda a: _cs_rank_pct(a, elig)),
    ]:
        src_a = np.load(cdir / f"{src_nm}.npy")
        np.save(cdir / f"{fn_nm}.npy", fn_call(src_a))
        factor_names.append(fn_nm)
        del src_a
    del sw2_arr

    rk_up = 1.0 - _cs_rank_pct(np.load(cdir / "upsh_5d.npy"), elig)
    rk_lt = 1.0 - _cs_rank_pct(np.load(cdir / "turn60.npy"), elig)
    rk_r60_a = np.load(cdir / "f_rk_r60.npy")
    f_clean = (np.nan_to_num(rk_up, nan=0.5) * np.nan_to_num(rk_lt, nan=0.5) * np.nan_to_num(rk_r60_a, nan=0.5)).astype(np.float32)
    np.save(cdir / "f_clean_lockup.npy", f_clean)
    factor_names.append("f_clean_lockup")
    del rk_up, rk_lt, rk_r60_a, f_clean, elig

    ac_a = np.load(cdir / "adj_close.npy")
    ma20_a = np.load(cdir / "ma20.npy")
    ma60_a = np.load(cdir / "ma60.npy")
    hi60_a = np.load(cdir / "hi60.npy")
    hi120_a = np.load(cdir / "hi120.npy")
    r20_a = np.load(cdir / "r20.npy")
    bull_20_60 = (np.isfinite(ma20_a) & np.isfinite(ma60_a) & (ma20_a > ma60_a)).astype(np.float32)
    near_brk = (
        (np.where(hi120_a > 0, ac_a / np.maximum(hi120_a, 1e-6), 0.0) >= 0.92)
        | (np.where(hi60_a > 0, ac_a / np.maximum(hi60_a, 1e-6), 0.0) >= 0.92)
    ).astype(np.float32)
    f_fresh = (near_brk * bull_20_60 * np.clip(1.0 - np.maximum(np.nan_to_num(r20_a, nan=0.0) - 0.12, 0.0) / 0.35, 0.0, 1.0)).astype(np.float32)
    np.save(cdir / "f_fresh_brk_nochase.npy", f_fresh)
    factor_names.append("f_fresh_brk_nochase")
    del ma20_a, ma60_a, hi60_a, hi120_a, r20_a, bull_20_60, near_brk, f_fresh

    p120_fill = np.nan_to_num(np.load(cdir / "pos120.npy"), nan=0.5)
    f_p120 = (np.exp(-0.5 * ((p120_fill - 0.72) / 0.18) ** 2) * np.where(p120_fill > 0.92, 0.4, 1.0)).astype(np.float32)
    np.save(cdir / "f_pos120_sweet_bell.npy", f_p120)
    del p120_fill, f_p120

    fmv_a = np.load(cdir / "float_mv_yi.npy")
    f_fmv = np.exp(-0.5 * ((np.log(np.clip(np.nan_to_num(fmv_a, nan=80.0), 10.0, 5000.0)) - np.log(55.0)) / 0.85) ** 2).astype(np.float32)
    np.save(cdir / "f_fmv_compact_bell.npy", f_fmv)
    del fmv_a, f_fmv

    dd60_a = np.load(cdir / "dd60.npy")
    ma10_a = np.load(cdir / "ma10.npy")
    r3_a = np.load(cdir / "r3.npy")
    r3_in_a = np.load(cdir / "f_intra_sw2_r3.npy")
    f_wash = (np.clip((-np.nan_to_num(dd60_a, nan=0.0) - 0.15) / 0.35, 0.0, 1.0)
              * (np.isfinite(ma10_a) & (ac_a > ma10_a) & (np.nan_to_num(r3_a, nan=0.0) > 0.02)).astype(np.float32)
              * np.nan_to_num(r3_in_a, nan=0.5)).astype(np.float32)
    np.save(cdir / "f_washout_ignition.npy", f_wash)
    factor_names.extend(["f_pos120_sweet_bell", "f_fmv_compact_bell", "f_washout_ignition"])
    del ac_a, dd60_a, ma10_a, r3_a, r3_in_a, f_wash
    gc.collect()

    # Stage 4: 3-Layer Heat + Industry Reports + PM + Fund Holdings + Broker + Concept + Margin + Xueqiu + US
    sw2_names = sw_vocab["sw2"]
    sw2_name_to_id = {str(nm): idx for idx, nm in enumerate(sw2_names)}
    K2 = len(sw2_names)
    sw2_arr = np.load(cdir / "sw2.npy")

    f_heat_lead = np.full((T_ev, N), np.nan, dtype=np.float32)
    f_heat_ml = np.full((T_ev, N), np.nan, dtype=np.float32)
    f_ret_pct = np.full((T_ev, N), np.nan, dtype=np.float32)
    if IR_HEAT_PARQ.exists():
        ih = pd.read_parquet(
            IR_HEAT_PARQ,
            columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer", "mainline_20d_z120", "retail_lag_pct_rank"],
        )
        pa.default_memory_pool().release_unused()
        ih["trade_date"] = ih["trade_date"].astype(str).str.slice(0, 10)
        ih = ih[(ih["trade_date"] <= eff_cut) & (ih["theme_layer"] == "SW2")].copy()
        k_lead = np.full((T_ev, K2), np.nan, dtype=np.float32)
        k_ml = np.full((T_ev, K2), np.nan, dtype=np.float32)
        k_ret = np.full((T_ev, K2), np.nan, dtype=np.float32)
        d_map = {str(d): i for i, d in enumerate(dates_ev)}
        for r in ih.itertuples(index=False):
            ti = d_map.get(str(r.trade_date), -1)
            ki = sw2_name_to_id.get(str(r.theme_name), -1)
            if ti >= 0 and ki >= 0:
                if pd.notna(r.inst_lead_minus_retail_lag_3layer):
                    k_lead[ti, ki] = float(r.inst_lead_minus_retail_lag_3layer)
                if pd.notna(r.mainline_20d_z120):
                    k_ml[ti, ki] = float(r.mainline_20d_z120)
                if pd.notna(r.retail_lag_pct_rank):
                    k_ret[ti, ki] = float(r.retail_lag_pct_rank)
        for t in range(T_ev):
            g = sw2_arr[t]
            ok = (g >= 0) & (g != sw_vocab["unk2"]) & (g < K2)
            f_heat_lead[t, ok] = k_lead[t, g[ok]]
            f_heat_ml[t, ok] = k_ml[t, g[ok]]
            f_ret_pct[t, ok] = k_ret[t, g[ok]]
        del ih, k_lead, k_ml, k_ret
    np.save(cdir / "f_heat_inst_lead.npy", f_heat_lead)
    np.save(cdir / "f_heat_mainline_z120.npy", f_heat_ml)
    np.save(cdir / "retail_lag_pct.npy", f_ret_pct)
    factor_names.extend(["f_heat_inst_lead", "f_heat_mainline_z120"])
    del f_heat_lead, f_heat_ml, f_ret_pct
    gc.collect()

    f_ir_z = np.full((T_ev, N), np.nan, dtype=np.float32)
    f_ir_p95 = np.zeros((T_ev, N), dtype=bool)
    if IND_REP_PARQ.exists():
        rep = pd.read_parquet(IND_REP_PARQ, columns=["publish_date", "org_name", "org_full_name", "industry_name"])
        pa.default_memory_pool().release_unused()
        rep["publish_date"] = rep["publish_date"].astype(str).str.slice(0, 10)
        rep = rep[rep["publish_date"] <= eff_cut].copy()
        is_tb = rep["org_name"].astype(str).str.contains("头豹", na=False) | rep["org_full_name"].astype(str).str.contains("头豹", na=False)
        rep = rep[~is_tb].copy()
        k_cnt = np.zeros((T_ev, K2), dtype=np.float32)
        ei = np.searchsorted(dates_ev, rep["publish_date"].to_numpy("<U10"), side="left")
        ks = rep["industry_name"].astype(str).map(sw2_name_to_id).fillna(-1).to_numpy(np.int32)
        ok_r = (ei < T_ev) & (ks >= 0)
        np.add.at(k_cnt, (ei[ok_r], ks[ok_r]), 1.0)
        sh_r = k_cnt / np.maximum(k_cnt.sum(axis=1, keepdims=True), 1.0)
        sh20 = _rolling_mean_2d(sh_r, 20, 5)
        sh30 = _rolling_mean_2d(sh_r, 30, 5)
        sh120 = _rolling_mean_2d(sh_r, 120, 20)
        sh30_df = pd.DataFrame(sh30)
        sd120 = np.maximum(sh30_df.shift(1).rolling(120, min_periods=20).std().to_numpy(np.float32), 1e-4)
        k_rz = np.where(sh20 > 0, (sh20 - sh120) / sd120, 0.0).astype(np.float32)
        k_p95 = (sh30_df.rolling(250, min_periods=40).rank(pct=True).to_numpy(np.float32) >= 0.95) & (k_cnt.cumsum(axis=0) > 5)
        has_rw = np.cumsum(k_cnt.sum(axis=1)) > 0
        for t in range(T_ev):
            if not has_rw[t]:
                continue
            g = sw2_arr[t]
            ok = (g >= 0) & (g != sw_vocab["unk2"]) & (g < K2)
            f_ir_z[t, ok] = k_rz[t, g[ok]]
            f_ir_p95[t, ok] = k_p95[t, g[ok]]
        del rep, k_cnt, sh_r, sh20, sh30, sh120, k_rz, k_p95
    np.save(cdir / "f_ind_rep_z.npy", f_ir_z)
    np.save(cdir / "ind_rep_p95.npy", f_ir_p95)
    factor_names.append("f_ind_rep_z")
    del f_ir_z, f_ir_p95, sw2_arr
    gc.collect()

    # PM Top-50 saved and freed BEFORE loading Fund Holdings
    pm_hold = np.zeros((T_ev, N), dtype=np.float32)
    pm_na = np.zeros((T_ev, N), dtype=np.float32)
    pm_wc = np.zeros((T_ev, N), dtype=np.float32)
    pm_p4 = np.zeros((T_ev, N), dtype=np.float32)
    if TOP50_PM_PARQ.exists():
        pm = pd.read_parquet(
            TOP50_PM_PARQ,
            columns=["pool_type", "quarter", "pit_avail_date", "stock_code", "n_top_pm_hold", "n_top_pm_new_or_heavy_add", "sum_weight_chg_pp"],
        )
        pa.default_memory_pool().release_unused()
        pm["avail"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
        pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["avail"] <= eff_cut)].copy()
        pm["cj"] = pm["stock_code"].astype(str).str.zfill(6).map(c6_to_j).fillna(-1).astype(np.int32)
        pm["ai"] = np.searchsorted(dates_ev, pm["avail"].to_numpy("<U10"), side="right")
        pm = pm[(pm["ai"] < T_ev) & (pm["cj"] >= 0)].copy()
        q_list = sorted(pm["quarter"].unique())
        q_idx = {q: i for i, q in enumerate(q_list)}
        Q = len(q_list)
        if Q > 0:
            qh = np.zeros((Q, N), dtype=np.float32)
            qna = np.zeros((Q, N), dtype=np.float32)
            qwc = np.zeros((Q, N), dtype=np.float32)
            qai = np.full(Q, T_ev, dtype=np.int32)
            for r in pm.itertuples(index=False):
                qi, j = q_idx[str(r.quarter)], int(r.cj)
                qh[qi, j] = float(r.n_top_pm_hold)
                qna[qi, j] = float(r.n_top_pm_new_or_heavy_add)
                qwc[qi, j] = float(r.sum_weight_chg_pp)
                qai[qi] = min(qai[qi], int(r.ai))
            qh_p4 = np.zeros_like(qh)
            for qi in range(1, Q):
                qh_p4[qi] = np.max(qh[max(0, qi - 4):qi], axis=0)
            valid_q = np.flatnonzero(qai < T_ev)
            for pos_q, qi in enumerate(valid_q):
                lo = int(qai[qi])
                nxt = int(qai[valid_q[pos_q + 1]]) if pos_q + 1 < len(valid_q) else T_ev
                hi = min(nxt, lo + 140)
                pm_hold[lo:hi] = qh[qi][None, :]
                pm_na[lo:hi] = qna[qi][None, :]
                pm_wc[lo:hi] = qwc[qi][None, :]
                pm_p4[lo:hi] = qh_p4[qi][None, :]
            del qh, qna, qwc, qh_p4
        del pm
    np.save(cdir / "pm_hold.npy", pm_hold)
    np.save(cdir / "pm_prev4q_max.npy", pm_p4)
    np.save(cdir / "f_pm_sweet_1_6.npy", np.where((pm_hold >= 1.0) & (pm_hold <= 6.0), np.exp(-0.5 * ((pm_hold - 3.5) / 1.8) ** 2), 0.0).astype(np.float32))
    np.save(cdir / "f_pm_newface_anti_old.npy", np.where((pm_hold >= 1.0) & (pm_hold <= 6.0) & ((pm_na >= 1.0) | (pm_wc > 0.0)) & (pm_p4 <= 7.0), 1.0, 0.0).astype(np.float32))
    del pm_na, pm_wc, pm_p4
    gc.collect()

    fh_cnt = np.zeros((T_ev, N), dtype=np.float32)
    fh_cq = np.zeros((T_ev, N), dtype=np.float32)
    if FUND_HOLD_PARQ.exists():
        pf_f = pq.ParquetFile(FUND_HOLD_PARQ)
        f_chunks = []
        for b in pf_f.iter_batches(batch_size=300_000, columns=["code", "report_date", "pit_avail_date", "fund_cnt", "fund_cnt_qoq"]):
            df_f = b.to_pandas()
            del b
            df_f["avail"] = df_f["pit_avail_date"].astype(str).str.slice(0, 10)
            df_f = df_f[df_f["avail"] <= eff_cut]
            if not df_f.empty:
                f_chunks.append(df_f)
        del pf_f
        pa.default_memory_pool().release_unused()
        fh = pd.concat(f_chunks, ignore_index=True) if f_chunks else pd.DataFrame()
        del f_chunks
        if not fh.empty:
            fh["ai"] = np.searchsorted(dates_ev, fh["avail"].to_numpy("<U10"), side="right")
            fh["cj"] = fh["code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6).map(c6_to_j).fillna(-1).astype(np.int32)
            fh = fh[(fh["ai"] < T_ev) & (fh["cj"] >= 0)].copy()
            r_list = sorted(fh["report_date"].astype(str).unique())
            r_idx = {rd: i for i, rd in enumerate(r_list)}
            R = len(r_list)
            if R > 0:
                rh = np.zeros((R, N), dtype=np.float32)
                rq = np.zeros((R, N), dtype=np.float32)
                rai = np.full(R, T_ev, dtype=np.int32)
                for r in fh.itertuples(index=False):
                    ri, j = r_idx[str(r.report_date)], int(r.cj)
                    rh[ri, j] = float(r.fund_cnt) if pd.notna(r.fund_cnt) else 0.0
                    rq[ri, j] = float(r.fund_cnt_qoq) if pd.notna(r.fund_cnt_qoq) else 0.0
                    rai[ri] = min(rai[ri], int(r.ai))
                valid_r = np.flatnonzero(rai < T_ev)
                for pos_r, ri in enumerate(valid_r):
                    lo = int(rai[ri])
                    nxt = int(rai[valid_r[pos_r + 1]]) if pos_r + 1 < len(valid_r) else T_ev
                    hi = min(nxt, lo + 200)
                    fh_cnt[lo:hi] = rh[ri][None, :]
                    fh_cq[lo:hi] = rq[ri][None, :]
                del rh, rq
        del fh
    np.save(cdir / "fh_cnt.npy", fh_cnt)
    np.save(cdir / "f_light_chip_anti_crowd.npy", (1.0 - 0.5 * np.clip(pm_hold / 12.0, 0.0, 1.0) - 0.5 * np.clip(fh_cnt / 80.0, 0.0, 1.0)).astype(np.float32))
    np.save(cdir / "f_fh_sweet_qoq.npy", (np.where(fh_cnt > 0, np.exp(-0.5 * ((np.log1p(fh_cnt) - 2.3) / 1.0) ** 2), 0.0) * (1.0 + np.clip(fh_cq, 0.0, 20.0) / 20.0)).astype(np.float32))
    factor_names.extend(["f_pm_sweet_1_6", "f_pm_newface_anti_old", "f_light_chip_anti_crowd", "f_fh_sweet_qoq"])
    del pm_hold, fh_cnt, fh_cq
    gc.collect()

    # Broker Coverage & Concept First-Add
    br_acc = np.full((T_ev, N), np.nan, dtype=np.float32)
    if BROKER_REP_PARQ.exists():
        br = pd.read_parquet(BROKER_REP_PARQ, columns=["publish_date", "publish_datetime", "code", "org_name", "org_full_name", "is_first_coverage"])
        pa.default_memory_pool().release_unused()
        br["publish_date"] = br["publish_date"].astype(str).str.slice(0, 10)
        br = br[br["publish_date"] <= eff_cut].copy()
        is_tb = br["org_name"].astype(str).str.contains("头豹", na=False) | br["org_full_name"].astype(str).str.contains("头豹", na=False)
        br = br[~is_tb].copy()
        pdt = br["publish_datetime"].fillna("").astype(str).str.slice(11, 19)
        is_zero = (pdt == "00:00:00") | (pdt == "") | (pdt >= "15:00:00")
        ei_l = np.searchsorted(dates_ev, br["publish_date"].to_numpy("<U10"), side="left")
        ei_r = np.searchsorted(dates_ev, br["publish_date"].to_numpy("<U10"), side="right")
        on_cal = (ei_l < T_ev) & (dates_ev[np.minimum(ei_l, T_ev - 1)] == br["publish_date"].to_numpy("<U10"))
        ai = np.where(on_cal & (~is_zero.to_numpy()), ei_l, ei_r)
        cj = br["code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6).map(c6_to_j).fillna(-1).to_numpy(np.int32)
        ok_b = (ai < T_ev) & (cj >= 0)
        b_cnt = np.zeros((T_ev, N), dtype=np.float32)
        b_fc = np.zeros((T_ev, N), dtype=np.float32)
        np.add.at(b_cnt, (ai[ok_b], cj[ok_b]), 1.0)
        np.add.at(b_fc, (ai[ok_b], cj[ok_b]), br["is_first_coverage"].fillna(0).to_numpy(np.float32)[ok_b])
        c20 = _rolling_mean_2d(b_cnt, 20, 1) * 20.0
        c120 = _rolling_mean_2d(b_cnt, 120, 1) * 120.0
        fc60 = _rolling_mean_2d(b_fc, 60, 1) * 60.0
        has_br = np.cumsum(b_cnt.sum(axis=1)) > 0
        br_acc = np.where(has_br[:, None], (c20 + 0.5 * fc60) / np.maximum(c120 / 6.0 + 0.5, 0.5), np.nan).astype(np.float32)
        del br, b_cnt, b_fc, c20, c120, fc60
    np.save(cdir / "f_br_cov_accel.npy", br_acc)
    factor_names.append("f_br_cov_accel")
    del br_acc

    kpl_p = np.zeros((T_ev, N), dtype=np.float32)
    if CONCEPT_BIZ_PARQ.exists():
        cb = pd.read_parquet(CONCEPT_BIZ_PARQ, columns=["record_type", "pit_avail_date", "code"])
        pa.default_memory_pool().release_unused()
        cb["avail"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
        cb = cb[(cb["avail"] <= eff_cut) & (cb["record_type"].isin(["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"]))].copy()
        ai = np.searchsorted(dates_ev, cb["avail"].to_numpy("<U10"), side="right")
        cj = cb["code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6).map(c6_to_j).fillna(-1).to_numpy(np.int32)
        ok_c = (ai < T_ev) & (cj >= 0)
        hit = np.zeros((T_ev, N), dtype=np.float32)
        w = np.where(cb["record_type"].to_numpy()[ok_c] == "KPL_CONCEPT_FIRST_ADD_PIT", 1.0, 0.5).astype(np.float32)
        np.add.at(hit, (ai[ok_c], cj[ok_c]), w)
        kpl_p = (_rolling_mean_2d(hit, 30, 1) * 30.0).astype(np.float32)
        del cb, hit
    np.save(cdir / "f_kpl_concept_pulse.npy", kpl_p)
    factor_names.append("f_kpl_concept_pulse")
    del kpl_p
    gc.collect()

    # Stream Margin parquet by batches
    rz = np.full((T_ev, N), np.nan, dtype=np.float32)
    rj = np.zeros((T_ev, N), dtype=np.float32)
    if MARGIN_PARQ.exists():
        pf_m = pq.ParquetFile(MARGIN_PARQ)
        for b in pf_m.iter_batches(batch_size=300_000, columns=["date", "pit_avail_date", "code", "rzye", "rzjme"]):
            df_m = b.to_pandas()
            del b
            df_m["avail"] = df_m["pit_avail_date"].astype(str).str.slice(0, 10)
            df_m["d"] = df_m["date"].astype(str).str.slice(0, 10)
            df_m = df_m[(df_m["avail"] <= eff_cut) & (df_m["d"] <= eff_cut)]
            if df_m.empty:
                del df_m
                continue
            ai_a = np.searchsorted(dates_ev, df_m["avail"].to_numpy("<U10"), side="left")
            cj_a = df_m["code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6).map(c6_to_j).fillna(-1).to_numpy(np.int32)
            ok_m = (ai_a < T_ev) & (cj_a >= 0)
            if ok_m.any():
                rz[ai_a[ok_m], cj_a[ok_m]] = df_m["rzye"].to_numpy(np.float32)[ok_m]
                rj[ai_a[ok_m], cj_a[ok_m]] = np.nan_to_num(df_m["rzjme"].to_numpy(np.float32)[ok_m], nan=0.0)
            del df_m
        del pf_m
        pa.default_memory_pool().release_unused()
    rz_f = _ffill_chunked(rz, limit=5)
    del rz
    rz_pct = np.full((T_ev, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        rz_pct[:, c0:c1] = pd.DataFrame(rz_f[:, c0:c1]).rolling(250, min_periods=40).rank(pct=True).to_numpy(np.float32)
    del rz_f
    rj20 = _rolling_mean_2d(rj, 20, 5) * 20.0
    del rj
    amt20_arr = np.load(cdir / "amt20_yi.npy")
    rj_rat = np.where(amt20_arr > 0, rj20 / np.maximum(amt20_arr * 1e8 * 20.0, 1e6), 0.0)
    del amt20_arr
    rz_bell = np.exp(-0.5 * ((np.nan_to_num(rz_pct, nan=0.5) - 0.55) / 0.25) ** 2).astype(np.float32)
    f_mg = np.where(np.isfinite(rz_pct), rz_bell + np.clip(rj_rat * 10.0, -0.5, 0.5), np.nan).astype(np.float32)
    np.save(cdir / "f_margin_sweet.npy", f_mg)
    factor_names.append("f_margin_sweet")
    del rz_pct, rj20, rj_rat, rz_bell, f_mg
    gc.collect()

    # Xueqiu crowd surge for climax exit
    xq_surge = np.zeros((T_ev, N), dtype=np.float32)
    if XQ_GB_DB.exists():
        con_x = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
        try:
            q_x = "SELECT substr(d1_date,1,10) AS d, substr(symbol,3,6) AS c6, COUNT(*) AS cnt FROM xueqiu_posts WHERE substr(d1_date,1,10) <= ? GROUP BY d, c6"
            dfx = pd.read_sql_query(q_x, con_x, params=(eff_cut,))
            if not dfx.empty:
                ai = np.searchsorted(dates_ev, dfx["d"].to_numpy("<U10"), side="left")
                cj = dfx["c6"].astype(str).str.zfill(6).map(c6_to_j).fillna(-1).astype(np.int32)
                ok_x = (ai < T_ev) & (cj >= 0)
                xmat = np.zeros((T_ev, N), dtype=np.float32)
                np.add.at(xmat, (ai[ok_x], cj[ok_x]), dfx["cnt"].to_numpy(np.float32)[ok_x])
                x5 = _rolling_mean_2d(xmat, 5, 1)
                x60 = _rolling_mean_2d(xmat, 60, 10)
                xq_surge = np.where(x60 > 0.1, x5 / np.maximum(x60, 0.1), 0.0).astype(np.float32)
                del xmat, x5, x60
            del dfx
        finally:
            con_x.close()
    np.save(cdir / "xq_surge_5v60.npy", xq_surge)
    del xq_surge

    # US Sector ETF pure return & 20d scissors (strictly us_date < a_date)
    us_etf_r20 = {}
    sw1_names = sw_vocab["sw1"]
    sw1_arr = np.load(cdir / "sw1.npy")
    r20_arr = np.load(cdir / "r20.npy")
    for etf in sorted(set(SW1_TO_US_ETF.values()) | {"SPY"}):
        sub = "benchmarks" if etf in ("SPY", "QQQ") else "sectors"
        fp = US_PRICE_DIR / sub / f"{etf}.parquet"
        if not fp.exists():
            continue
        ud = pd.read_parquet(fp)
        ud_dates = pd.to_datetime(ud.index).strftime("%Y-%m-%d") if "date" not in ud.columns else ud["date"].astype(str).str.slice(0, 10)
        uc = ud["adj_close"] if "adj_close" in ud.columns else ud["close"]
        u_df = pd.DataFrame({"d": ud_dates, "c": uc.to_numpy(np.float64)}).sort_values("d")
        u_df = u_df[u_df["d"] <= eff_cut].reset_index(drop=True)
        u_df["r20"] = u_df["c"] / u_df["c"].shift(20) - 1.0
        idx_u = np.searchsorted(u_df["d"].to_numpy("<U10"), dates_ev, side="left") - 1
        ok_u = idx_u >= 0
        arr20 = np.full(T_ev, np.nan, dtype=np.float32)
        arr20[ok_u] = u_df["r20"].to_numpy(np.float32)[idx_u[ok_u]]
        us_etf_r20[etf] = arr20

    f_us_bkt = np.full((T_ev, N), np.nan, dtype=np.float32)
    f_us_scis = np.full((T_ev, N), np.nan, dtype=np.float32)
    sw1_to_etf_arr = [SW1_TO_US_ETF.get(str(nm), "SPY") for nm in sw1_names]
    for t in range(T_ev):
        s1 = sw1_arr[t]
        for s_id, etf in enumerate(sw1_to_etf_arr):
            m = s1 == s_id
            if not m.any() or etf not in us_etf_r20:
                continue
            ur20 = us_etf_r20[etf][t]
            f_us_bkt[t, m] = ur20
            if np.isfinite(ur20):
                f_us_scis[t, m] = ur20 - np.nan_to_num(r20_arr[t, m], nan=0.0)
    np.save(cdir / "f_us_bkt_r20.npy", f_us_bkt)
    np.save(cdir / "f_us_scis_20d.npy", f_us_scis)
    factor_names.extend(["f_us_bkt_r20", "f_us_scis_20d"])
    del f_us_bkt, f_us_scis, sw1_arr, r20_arr
    gc.collect()

    meta = {
        "cutoff_date": eff_cut,
        "date_start": str(dates_ev[0]),
        "date_end": str(dates_ev[-1]),
        "n_dates": int(T_ev),
        "n_stocks": int(N),
        "factors": sorted(factor_names),
        "gov_meta": {k: v for k, v in gov_meta.items() if isinstance(v, (int, str))},
        "zero_ratio_tables": True,
    }
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return cdir


class NofinEnv:
    """Lightweight read-only mmap wrapper for fast simulation and Walk-Forward evaluation."""

    def __init__(self, cutoff_date: str | None = None, force_rebuild: bool = False):
        self.cdir = build_nofin_cache(cutoff_date=cutoff_date, force=force_rebuild)
        self.meta = json.loads((self.cdir / "_meta.json").read_text(encoding="utf-8"))
        self.dates = np.load(self.cdir / "dates.npy")
        self.codes = np.load(self.cdir / "codes.npy")
        self.tickers = np.load(self.cdir / "tickers.npy")
        self.board_type = np.load(self.cdir / "board_type.npy")
        self.reg_df = pd.read_parquet(self.cdir / "regime_panel.parquet")
        self.state_eod = self.reg_df["state_eod"].to_numpy(object)
        self.pol_win20 = self.reg_df["pol_win20"].to_numpy(bool)
        self.csi300_open = self.reg_df["csi300_open"].to_numpy(np.float64)
        self.csi300_close = self.reg_df["csi300_close"].to_numpy(np.float64)
        self.T = len(self.dates)
        self.N = len(self.codes)
        with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
            self.sw_vocab = json.load(f)
        self._mm: dict[str, np.ndarray] = {}

    def arr(self, name: str) -> np.ndarray:
        if name not in self._mm:
            self._mm[name] = np.load(self.cdir / f"{name}.npy", mmap_mode="r")
        return self._mm[name]

    def read_arr(self, name: str) -> np.ndarray:
        return np.load(self.cdir / f"{name}.npy")

    def clear_mm(self) -> None:
        self._mm.clear()
        gc.collect()

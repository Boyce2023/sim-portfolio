#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""fund_pit_lib.py — Strictly PIT mutual-fund & Top50-PM alignment for L4.7 (Zero yfinance, Zero QoQ)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FH_PQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
PM_CONS_PQ = DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet"
PM_RAW_PQ = DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet"
PM_ROS_PQ = DATA_DIR / "top50_pm_roster_by_year_2016_2026.parquet"
SF_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def _prev_yoy_rdate(rdate: str) -> str:
    return f"{int(rdate[:4]) - 1}{rdate[4:]}"


def _prev_q_rdate(rdate: str) -> str:
    yr, md = int(rdate[:4]), rdate[5:]
    if md == "03-31":
        return f"{yr - 1}-12-31"
    if md == "06-30":
        return f"{yr}-03-31"
    if md == "09-30":
        return f"{yr}-06-30"
    return f"{yr}-09-30"


def _row_pct_rank_active(mat: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Per-day cross-sectional percentile rank in [0, 1] over active & finite cells (zero values get bottom rank)."""
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        m = active[t] & np.isfinite(mat[t])
        k = int(m.sum())
        if k <= 1:
            continue
        vals = mat[t, m].astype(np.float64)
        rk = pd.Series(vals).rank(method="average").to_numpy(np.float64)
        out[t, m] = ((rk - 1.0) / (k - 1.0)).astype(np.float32)
    return out


def build_fh_daily_mats(
    cal: np.ndarray, codes: np.ndarray, active_mask: np.ndarray,
    rfm_mat: np.ndarray, cutoff: str,
) -> dict[str, np.ndarray]:
    """Build strictly PIT (pit_avail_date <= sig_date <= cutoff) synced fund matrices (T, N)."""
    T, N = len(cal), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}

    cols = [
        "code", "report_date", "pit_avail_date", "fund_cnt", "hold_shares",
        "hold_mv", "hold_pct_float", "new_inst_entry", "em_hold_chg_pct",
    ]
    fh = pd.read_parquet(FH_PQ, columns=cols)
    fh["avail"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rdate"] = fh["report_date"].astype(str).str[:10]
    fh["j"] = fh["code"].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    fh = fh[(fh["avail"] <= cutoff) & (fh["j"] >= 0)].copy()

    # Map each report_date -> (avail_date, per-field (N,) array)
    q_meta = fh.groupby("rdate")["avail"].max().sort_index()
    rdates = sorted(q_meta.index.tolist())

    q_vecs: dict[str, dict[str, np.ndarray]] = {}
    for rd, g in fh.groupby("rdate", sort=True):
        js = g["j"].to_numpy(np.int32)
        fc = np.zeros(N, dtype=np.float32)
        sh = np.zeros(N, dtype=np.float32)
        mv = np.zeros(N, dtype=np.float32)
        hp = np.zeros(N, dtype=np.float32)
        nw = np.zeros(N, dtype=np.float32)
        em = np.full(N, np.nan, dtype=np.float32)
        fc[js] = np.nan_to_num(g["fund_cnt"].to_numpy(np.float32), nan=0.0)
        sh[js] = np.nan_to_num(g["hold_shares"].to_numpy(np.float32), nan=0.0)
        mv[js] = np.nan_to_num(g["hold_mv"].to_numpy(np.float32), nan=0.0) / 1e8  # in 亿元
        hp[js] = np.nan_to_num(g["hold_pct_float"].to_numpy(np.float32), nan=0.0)
        nw[js] = np.nan_to_num(g["new_inst_entry"].to_numpy(np.float32), nan=0.0)
        em[js] = g["em_hold_chg_pct"].to_numpy(np.float32)
        q_vecs[rd] = {"fc": fc, "sh": sh, "mv": mv, "hp": hp, "nw": nw, "em": em}

    # Build day-level schedule of latest market-wide rdate & latest full (06/12) rdate
    full_rdates = [r for r in rdates if r[5:7] in ("06", "12")]
    cur_rd_idx = np.full(T, -1, dtype=np.int32)
    full_rd_idx = np.full(T, -1, dtype=np.int32)

    q_avail_pairs = sorted((str(q_meta[r]), r) for r in rdates)
    f_avail_pairs = sorted((str(q_meta[r]), r) for r in full_rdates)
    for t, ds in enumerate(cal.astype(str)):
        best_r = -1
        for i, (av, _) in enumerate(q_avail_pairs):
            if av <= ds:
                best_r = i
        cur_rd_idx[t] = best_r
        best_f = -1
        for i, (av, _) in enumerate(f_avail_pairs):
            if av <= ds:
                best_f = i
        full_rd_idx[t] = best_f

    # Pre-allocate (T, N) matrices
    out_names = [
        "fc_cur", "fc_yoy", "fc_yoy_log", "hp_cur", "hp_yoy",
        "mv_cur_yi", "sh_yoy_log", "sh_yoy_pct", "new_inst_cur", "yoy_new_cur", "em_chg_pct",
        "fc_full", "fc_full_yoy_log", "hp_full", "hp_full_yoy", "mv_full_yi",
    ]
    mats = {k: np.zeros((T, N), dtype=np.float32) for k in out_names}
    mats["em_chg_pct"][:] = np.nan
    is_full_regime = np.zeros(T, dtype=bool)
    zeros_n = np.zeros(N, dtype=np.float32)

    for idx_q, (_, rd) in enumerate(q_avail_pairs):
        t_mask = cur_rd_idx == idx_q
        if not t_mask.any():
            continue
        is_full_regime[t_mask] = rd[5:7] in ("06", "12")
        vc = q_vecs[rd]
        vy = q_vecs.get(_prev_yoy_rdate(rd))
        py_fc = vy["fc"] if vy is not None else zeros_n
        py_hp = vy["hp"] if vy is not None else zeros_n
        py_sh = vy["sh"] if vy is not None else zeros_n

        fc_y = vc["fc"] - py_fc
        fc_yl = np.log1p(np.maximum(vc["fc"], 0.0)) - np.log1p(np.maximum(py_fc, 0.0))
        hp_y = vc["hp"] - py_hp
        sh_yl = np.log1p(np.maximum(vc["sh"], 0.0)) - np.log1p(np.maximum(py_sh, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            sh_yp = np.where(py_sh > 0, np.clip((vc["sh"] - py_sh) / py_sh * 100.0, -100.0, 1000.0), np.nan)
        yoy_nw = ((vc["fc"] > 0) & (py_fc == 0)).astype(np.float32)

        mats["fc_cur"][t_mask] = vc["fc"]
        mats["fc_yoy"][t_mask] = fc_y
        mats["fc_yoy_log"][t_mask] = fc_yl
        mats["hp_cur"][t_mask] = vc["hp"]
        mats["hp_yoy"][t_mask] = hp_y
        mats["mv_cur_yi"][t_mask] = vc["mv"]
        mats["sh_yoy_log"][t_mask] = sh_yl
        mats["sh_yoy_pct"][t_mask] = sh_yp
        mats["new_inst_cur"][t_mask] = vc["nw"]
        mats["yoy_new_cur"][t_mask] = yoy_nw
        mats["em_chg_pct"][t_mask] = vc["em"]

    for idx_f, (_, rd) in enumerate(f_avail_pairs):
        t_mask = full_rd_idx == idx_f
        if not t_mask.any():
            continue
        vc = q_vecs[rd]
        vy = q_vecs.get(_prev_yoy_rdate(rd))
        py_fc = vy["fc"] if vy is not None else zeros_n
        py_hp = vy["hp"] if vy is not None else zeros_n
        mats["fc_full"][t_mask] = vc["fc"]
        mats["fc_full_yoy_log"][t_mask] = np.log1p(np.maximum(vc["fc"], 0.0)) - np.log1p(np.maximum(py_fc, 0.0))
        mats["hp_full"][t_mask] = vc["hp"]
        mats["hp_full_yoy"][t_mask] = vc["hp"] - py_hp
        mats["mv_full_yi"][t_mask] = vc["mv"]

    # Hold MV / real_free_mcap_yi (guarded against zero/tiny rfm)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok_rfm = np.isfinite(rfm_mat) & (rfm_mat >= 1.0)
        mats["mv_rfm_cur"] = np.where(ok_rfm, mats["mv_cur_yi"] / rfm_mat * 100.0, np.nan).astype(np.float32)
        mats["mv_rfm_full"] = np.where(ok_rfm, mats["mv_full_yi"] / rfm_mat * 100.0, np.nan).astype(np.float32)

    # Cross-sectional percentile ranks on active market stocks
    mats["fc_cur_pct_mkt"] = _row_pct_rank_active(mats["fc_cur"], active_mask)
    mats["fc_full_pct_mkt"] = _row_pct_rank_active(mats["fc_full"], active_mask)
    mats["hp_cur_pct_mkt"] = _row_pct_rank_active(mats["hp_cur"], active_mask)
    mats["mv_rfm_cur_pct_mkt"] = _row_pct_rank_active(mats["mv_rfm_cur"], active_mask)
    mats["is_full_regime"] = is_full_regime
    return mats


def load_sf_chip_mats(
    cal: np.ndarray, codes: np.ndarray, cutoff: str,
) -> dict[str, np.ndarray]:
    """Load strictly PIT <= cutoff real_free_mcap_yi, amt_20d_mean, turn_20d_mean, active_mask."""
    T, N = len(cal), len(codes)
    d2i = {str(d): i for i, d in enumerate(cal)}
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}

    sf = pd.read_parquet(
        SF_PQ,
        columns=["date", "code6", "is_st", "close", "real_free_mcap_yi", "float_mv_yi", "amt_20d_mean", "turn_20d_mean"],
        filters=[("date", "<=", cutoff)],
    )
    ti = sf["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    jj = sf["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (jj >= 0)
    ti, jj = ti[ok], jj[ok]

    rfm = np.full((T, N), np.nan, dtype=np.float32)
    fmv = np.full((T, N), np.nan, dtype=np.float32)
    amt20 = np.full((T, N), np.nan, dtype=np.float32)
    turn20 = np.full((T, N), np.nan, dtype=np.float32)
    active = np.zeros((T, N), dtype=bool)

    rfm[ti, jj] = sf["real_free_mcap_yi"].to_numpy(np.float32)[ok]
    fmv[ti, jj] = sf["float_mv_yi"].to_numpy(np.float32)[ok]
    amt20[ti, jj] = sf["amt_20d_mean"].to_numpy(np.float32)[ok]
    turn20[ti, jj] = sf["turn_20d_mean"].to_numpy(np.float32)[ok]
    is_st = sf["is_st"].fillna(True).to_numpy(bool)[ok]
    cls_ok = np.isfinite(sf["close"].to_numpy(np.float32)[ok]) & (sf["close"].to_numpy(np.float32)[ok] > 0)
    active[ti, jj] = (~is_st) & cls_ok
    return {"rfm": rfm, "fmv": fmv, "amt20": amt20, "turn20": turn20, "active": active}


def build_pm_daily_mats(
    cal: np.ndarray, codes: np.ndarray, cutoff: str,
) -> dict[str, np.ndarray]:
    """Build strictly PIT prev_year_top50_pit matrices (T, N), incl. exit-aware net weight chg."""
    T, N = len(cal), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}

    pm = pd.read_parquet(
        PM_CONS_PQ,
        columns=[
            "pool_type", "report_date", "pit_avail_date", "stock_code",
            "n_top_pm_hold", "n_top_pm_new_entry", "n_top_pm_heavy_add",
            "n_top_pm_new_or_heavy_add", "sum_nav_weight", "max_nav_weight", "sum_weight_chg_pp",
        ],
    )
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["avail"] = pm["pit_avail_date"].astype(str).str[:10]
    pm["rdate"] = pm["report_date"].astype(str).str[:10]
    pm["j"] = pm["stock_code"].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    pm = pm[(pm["avail"] <= cutoff) & (pm["j"] >= 0)].copy()

    q_meta = pm.groupby("rdate")["avail"].max().sort_index()
    rdates = sorted(q_meta.index.tolist())
    q_avail_pairs = sorted((str(q_meta[r]), r) for r in rdates)

    # Also build exit-aware net weight chg on the SAME prev-year roster between q and prev_q
    ros = pd.read_parquet(PM_ROS_PQ, columns=["year", "fund_code"])
    ros["fc"] = ros["fund_code"].astype(str).str.zfill(6)
    ros_by_yr = {int(y): set(g["fc"]) for y, g in ros.groupby("year")}
    pm_raw = pd.read_parquet(
        PM_RAW_PQ,
        columns=["fund_code", "report_date", "pit_avail_date", "stock_code", "is_ashare", "nav_weight_pct"],
    )
    pm_raw = pm_raw[pm_raw["is_ashare"].astype(bool)].copy()
    pm_raw["fc"] = pm_raw["fund_code"].astype(str).str.zfill(6)
    pm_raw["rdate"] = pm_raw["report_date"].astype(str).str[:10]
    pm_raw["avail"] = pm_raw["pit_avail_date"].astype(str).str[:10]
    pm_raw["j"] = pm_raw["stock_code"].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    pm_raw = pm_raw[(pm_raw["avail"] <= cutoff) & (pm_raw["j"] >= 0)].copy()

    # Map (rdate, fund_code, j) -> nav_weight
    raw_by_rd: dict[str, dict[str, np.ndarray]] = {}
    for rd, g in pm_raw.groupby("rdate", sort=True):
        fdict: dict[str, np.ndarray] = {}
        for fc_s, fg in g.groupby("fc", sort=False):
            arr = np.zeros(N, dtype=np.float32)
            arr[fg["j"].to_numpy(np.int32)] = np.nan_to_num(fg["nav_weight_pct"].to_numpy(np.float32), nan=0.0)
            fdict[fc_s] = arr
        raw_by_rd[rd] = fdict

    q_vecs: dict[str, dict[str, np.ndarray]] = {}
    for rd, g in pm.groupby("rdate", sort=True):
        js = g["j"].to_numpy(np.int32)
        d_vec = {}
        for dst, src in [
            ("pm_hold", "n_top_pm_hold"), ("pm_new", "n_top_pm_new_entry"),
            ("pm_ha", "n_top_pm_heavy_add"), ("pm_nh", "n_top_pm_new_or_heavy_add"),
            ("pm_sum_w", "sum_nav_weight"), ("pm_max_w", "max_nav_weight"), ("pm_wchg_pp", "sum_weight_chg_pp"),
        ]:
            v = np.zeros(N, dtype=np.float32)
            v[js] = np.nan_to_num(g[src].to_numpy(np.float32), nan=0.0)
            d_vec[dst] = v

        # Net weight change over same prev_year roster (including exits!)
        yr_r = int(rd[:4])
        roster = ros_by_yr.get(yr_r - 1, set())
        pq = _prev_q_rdate(rd)
        cur_fd = raw_by_rd.get(rd, {})
        prv_fd = raw_by_rd.get(pq, {})
        net_wc = np.zeros(N, dtype=np.float32)
        for fc_s in roster:
            if fc_s in cur_fd:
                net_wc += cur_fd[fc_s]
            if fc_s in prv_fd:
                net_wc -= prv_fd[fc_s]
        d_vec["pm_wchg_net"] = net_wc
        q_vecs[rd] = d_vec

    cur_idx = np.full(T, -1, dtype=np.int32)
    for t, ds in enumerate(cal.astype(str)):
        best = -1
        for i, (av, _) in enumerate(q_avail_pairs):
            if av <= ds:
                best = i
        cur_idx[t] = best

    fields = ["pm_hold", "pm_new", "pm_ha", "pm_nh", "pm_sum_w", "pm_max_w", "pm_wchg_pp", "pm_wchg_net"]
    mats = {k: np.zeros((T, N), dtype=np.float32) for k in fields}
    pm_q_is_13 = np.zeros(T, dtype=bool)
    for idx_q, (_, rd) in enumerate(q_avail_pairs):
        tm = cur_idx == idx_q
        if not tm.any():
            continue
        pm_q_is_13[tm] = rd[5:7] in ("03", "09")
        vc = q_vecs[rd]
        for k in fields:
            mats[k][tm] = vc[k]
    mats["pm_q_is_13"] = pm_q_is_13
    return mats

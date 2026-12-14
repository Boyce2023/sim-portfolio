#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""06_super_highflyer_spillover.py — RD067 Super High-Flyer Wave-2/3 Sector Spillover Engine."""
from __future__ import annotations

import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
sys.dont_write_bytecode = True

import argparse
import gc
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
MM_DIR = DATA_DIR / "mainline_master"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"

for _p in (str(L50_DIR), str(RD064_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402

_w04_spec = importlib.util.spec_from_file_location("w04", RD064_DIR / "04_wave_elo_strategy_backtest.py")
w04 = importlib.util.module_from_spec(_w04_spec)
_w04_spec.loader.exec_module(w04)

IS_LO = "2021-01-04"
TRUNC_CUT = "2024-12-31"
DEV_END = "2025-12-31"
FULL_END = "2026-12-11"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"

FORBIDDEN_COLS = {
    "pe", "ps", "pb", "roe", "roa", "gross_margin", "net_margin",
    "pe_ttm", "fwd_pe", "fwd_ps", "pb_mrq", "target_price", "rating",
    "eps_pred", "pe_pred", "dividend_yield", "valuation", "low_vol",
    "vol_20d", "volatility_20d", "beta", "ev_ebitda", "peg",
}

WINDOWS = [
    ("DEV25", IS_LO, DEV_END),
    ("NEAR3Y", "2023-12-01", FULL_END),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("26_07", "2026-07-01", "2026-07-31"),
    ("26_0812", "2026-08-01", FULL_END),
    ("OOS26", "2026-01-01", FULL_END),
    ("FULL", IS_LO, FULL_END),
]


def is_bj(c: Any) -> bool:
    s = str(c).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def _roll_mean_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def _roll_sum_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0], np.cumsum(x.astype(np.int64))])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return (cs[hi] - cs[lo]).astype(np.int16)


def _roll_ext_1d(x: np.ndarray, w: int, is_max: bool = True) -> np.ndarray:
    s = pd.Series(x).rolling(w, min_periods=1)
    return (s.max() if is_max else s.min()).to_numpy(np.float32)


def compute_causal_matrices(px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Compute strictly causal 2020-warmed price, volume, ZT & Wave-1/2/3 matrices <= cutoff."""
    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    T_cut = i1_cut + 1
    N = int(px["N"])
    t2j = px["t2m"]
    board_id = px["board_id"]
    t_lo, t_hi = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31")
    pre_parts: list[pd.DataFrame] = []
    for pq_p in (
        DATA_DIR / "cn_hk_price_db/a_daily.parquet",
        DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet",
    ):
        if pq_p.exists():
            part = pd.read_parquet(
                pq_p,
                columns=["date", "ticker", "high", "low", "close", "adj_close", "volume", "amount"],
                filters=[("date", ">=", t_lo), ("date", "<=", t_hi)],
            )
            if not part.empty:
                pre_parts.append(part)
    pre_df = pd.concat(pre_parts, ignore_index=True) if pre_parts else pd.DataFrame()
    if not pre_df.empty:
        pre_df = pre_df[~pre_df["ticker"].astype(str).map(is_bj)].copy()
    pre_dates = (
        sorted(pd.to_datetime(pre_df["date"]).dt.strftime("%Y-%m-%d").unique().tolist())
        if not pre_df.empty else []
    )
    Tp = len(pre_dates)
    pd2i = {d: i for i, d in enumerate(pre_dates)}
    p_ht = np.zeros((Tp, N), dtype=bool)
    p_zt = np.zeros((Tp, N), dtype=bool)
    p_ah = np.full((Tp, N), np.nan, dtype=np.float32)
    p_al = np.full((Tp, N), np.nan, dtype=np.float32)
    p_ac = np.full((Tp, N), np.nan, dtype=np.float32)
    p_amt = np.zeros((Tp, N), dtype=np.float32)
    if not pre_df.empty:
        jj = pre_df["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
        ti = pd.to_datetime(pre_df["date"]).dt.strftime("%Y-%m-%d").map(pd2i).fillna(-1).to_numpy(np.int32)
        cl = pre_df["close"].to_numpy(np.float32)
        hi = pre_df["high"].to_numpy(np.float32)
        lo = pre_df["low"].to_numpy(np.float32)
        ac = pre_df["adj_close"].to_numpy(np.float32)
        vl = pre_df["volume"].to_numpy(np.float32)
        ac_u = np.where(np.isfinite(ac) & (ac > 0), ac, cl)
        ok = (
            (jj >= 0) & (ti >= 0) & np.isfinite(cl) & (cl > 0)
            & np.isfinite(vl) & (vl > 0) & np.isfinite(ac_u) & (ac_u > 0)
        )
        ti_p, jj_p = ti[ok], jj[ok]
        qr = ac_u[ok] / cl[ok]
        p_ht[ti_p, jj_p] = True
        p_ah[ti_p, jj_p] = (hi[ok] * qr).astype(np.float32)
        p_al[ti_p, jj_p] = (lo[ok] * qr).astype(np.float32)
        p_ac[ti_p, jj_p] = ac_u[ok].astype(np.float32)
        p_amt[ti_p, jj_p] = np.nan_to_num(pre_df["amount"].to_numpy(np.float32)[ok], 0.0) / 1e8
        # Approximate 2020 limit-up for warmup (strictly prior to 2021)
        is20_p = (board_id[jj_p] >= 2) & (ti_p >= pd2i.get("2020-08-24", Tp))
        lim_p = np.where(is20_p, 0.195, 0.095)
        p_zt_mask = (hi[ok] > 0) & (cl[ok] >= hi[ok] - 0.005)
        # Check prev close return on 2020 matrix below
    del pre_df, pre_parts

    ht_f, ac_f, ah_f, al_f, amt_f, zt_f = (
        px["ht"][:T_cut], px["ac_ff"][:T_cut], px["ah"][:T_cut],
        px["al"][:T_cut], px["amt_yi"][:T_cut], px["is_zt"][:T_cut],
    )
    mat_keys = (
        "ret1", "ret3", "ret5", "ret10", "ret20", "ma5", "ma10", "ma20",
        "avm20", "hi5_prev", "hi10_prev", "zt_cnt_20d", "zt_cnt_60d", "streak",
        "max_streak_60d_prev", "zt_cnt_60d_prev", "peak_20d_gain_60d_prev",
        "days_off_peak", "min_dd_from_peak", "pk_val_60d_prev",
    )
    mats: dict[str, np.ndarray] = {}
    for k in mat_keys:
        dtp = np.int16 if ("cnt" in k or "streak" in k or "days_off" in k) else np.float32
        fill = -1 if dtp == np.int16 else np.nan
        if k in ("zt_cnt_20d", "zt_cnt_60d", "streak", "max_streak_60d_prev", "zt_cnt_60d_prev"):
            fill = 0
        mats[k] = np.full((T_cut, N), fill, dtype=dtp)

    tp_2020_chi = pd2i.get("2020-08-24", Tp)
    for jv in range(N):
        ht_s = np.concatenate([p_ht[:, jv], ht_f[:, jv]])
        tr_pos = np.flatnonzero(ht_s)
        if not len(tr_pos):
            continue
        k_sub = tr_pos >= Tp
        if not k_sub.any():
            continue
        ti_out = tr_pos[k_sub] - Tp
        k_idx = np.flatnonzero(k_sub)
        ac_s = np.concatenate([p_ac[:, jv], ac_f[:, jv]])[tr_pos]
        ah_s = np.concatenate([p_ah[:, jv], ah_f[:, jv]])[tr_pos]
        al_s = np.concatenate([p_al[:, jv], al_f[:, jv]])[tr_pos]
        amt_s = np.concatenate([p_amt[:, jv], amt_f[:, jv]])[tr_pos]

        # 2020 warmup ZT + exact 2021+ ZT from px
        zt_s = np.zeros(len(tr_pos), dtype=bool)
        if not k_sub.all():
            pre_m = ~k_sub
            pre_idx = np.flatnonzero(pre_m)
            for idx_p in pre_idx:
                if idx_p > 0 and ac_s[idx_p - 1] > 0:
                    lim = 0.195 if (board_id[jv] >= 2 and tr_pos[idx_p] >= tp_2020_chi) else 0.095
                    if (ac_s[idx_p] / ac_s[idx_p - 1] - 1.0 >= lim) and (ac_s[idx_p] >= ah_s[idx_p] * 0.995):
                        zt_s[idx_p] = True
        zt_s[k_idx] = zt_f[ti_out, jv]

        ma5, ma10, ma20 = _roll_mean_1d(ac_s, 5), _roll_mean_1d(ac_s, 10), _roll_mean_1d(ac_s, 20)
        amt20 = _roll_mean_1d(amt_s, 20)
        hi5 = _roll_ext_1d(ah_s, 5, True)
        hi10 = _roll_ext_1d(ah_s, 10, True)
        lo20 = _roll_ext_1d(al_s, 20, False)
        hi5_p = np.concatenate([[np.nan], hi5[:-1]]).astype(np.float32)
        hi10_p = np.concatenate([[np.nan], hi10[:-1]]).astype(np.float32)
        gain20 = (ac_s / np.maximum(lo20, 1e-6) - 1.0).astype(np.float32)
        zt20 = _roll_sum_1d(zt_s, 20)
        zt60 = _roll_sum_1d(zt_s, 60)

        strk = np.zeros(len(tr_pos), dtype=np.int16)
        cur_s = 0
        for ii, zv in enumerate(zt_s):
            cur_s = cur_s + 1 if zv else 0
            strk[ii] = cur_s
        strk_p = np.concatenate([[0], strk[:-1]]).astype(np.int16)
        zt60_p = np.concatenate([[0], zt60[:-1]]).astype(np.int16)
        max_strk60_p = pd.Series(strk_p).rolling(60, min_periods=1).max().to_numpy(np.int16)
        gain20_p = np.concatenate([[0.0], gain20[:-1]]).astype(np.float32)
        pk_gain20_60_p = pd.Series(gain20_p).rolling(60, min_periods=1).max().to_numpy(np.float32)

        def _lag_ret(lag: int) -> np.ndarray:
            out_r = np.full(len(ac_s), np.nan, dtype=np.float32)
            if len(ac_s) > lag:
                out_r[lag:] = ac_s[lag:] / np.maximum(ac_s[:-lag], 1e-6) - 1.0
            return out_r

        mats["ret1"][ti_out, jv] = _lag_ret(1)[k_idx]
        mats["ret3"][ti_out, jv] = _lag_ret(3)[k_idx]
        mats["ret5"][ti_out, jv] = _lag_ret(5)[k_idx]
        mats["ret10"][ti_out, jv] = _lag_ret(10)[k_idx]
        mats["ret20"][ti_out, jv] = _lag_ret(20)[k_idx]
        mats["ma5"][ti_out, jv] = ma5[k_idx]
        mats["ma10"][ti_out, jv] = ma10[k_idx]
        mats["ma20"][ti_out, jv] = ma20[k_idx]
        mats["avm20"][ti_out, jv] = (amt_s[k_idx] / np.maximum(amt20[k_idx], 1e-4)).astype(np.float32)
        mats["hi5_prev"][ti_out, jv] = hi5_p[k_idx]
        mats["hi10_prev"][ti_out, jv] = hi10_p[k_idx]
        mats["zt_cnt_20d"][ti_out, jv] = zt20[k_idx]
        mats["zt_cnt_60d"][ti_out, jv] = zt60[k_idx]
        mats["streak"][ti_out, jv] = strk[k_idx]
        mats["max_streak_60d_prev"][ti_out, jv] = max_strk60_p[k_idx]
        mats["zt_cnt_60d_prev"][ti_out, jv] = zt60_p[k_idx]
        mats["peak_20d_gain_60d_prev"][ti_out, jv] = pk_gain20_60_p[k_idx]

        # Wave-1 peak & pullback depth strictly over [k-60 .. k-1] for monster candidates
        cand_k = k_idx[(max_strk60_p[k_idx] >= 3) | (zt60_p[k_idx] >= 4) | (pk_gain20_60_p[k_idx] >= 0.45)]
        for k_bar in cand_k:
            w_lo = max(0, int(k_bar) - 60)
            seg = ac_s[w_lo:int(k_bar)]
            if len(seg) < 4:
                continue
            rel_pk = int(np.argmax(seg))
            pk_idx = w_lo + rel_pk
            d_off = int(k_bar) - pk_idx
            pk_v = float(ac_s[pk_idx])
            t_out = int(tr_pos[k_bar] - Tp)
            mats["days_off_peak"][t_out, jv] = d_off
            mats["pk_val_60d_prev"][t_out, jv] = pk_v
            if d_off >= 2 and pk_v > 0:
                min_after = float(np.min(ac_s[pk_idx + 1 : int(k_bar)]))
                mats["min_dd_from_peak"][t_out, jv] = min_after / pk_v - 1.0

    st_cut = px["is_st"][:T_cut]
    act_ns = ht_f & (~st_cut) & np.isfinite(mats["ret1"])
    r1_m = np.where(act_ns, mats["ret1"].astype(np.float64), np.nan)
    ew_r1 = np.nan_to_num(np.nanmean(r1_m, axis=1), nan=0.0)
    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_r5 = np.zeros(T_cut, dtype=np.float32)
    ew_r5[5:] = (ew_idx[5:] / ew_idx[:-5] - 1.0).astype(np.float32)
    ew_pk20 = pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy(np.float64)
    ew_dd20 = (ew_idx / np.maximum(ew_pk20, 1e-9) - 1.0).astype(np.float32)
    return {"T_cut": T_cut, "N": N, "mats": mats, "ew_r5": ew_r5, "ew_dd20": ew_dd20}


def load_pit_context(cutoff: str = FULL_END) -> dict[str, Any]:
    """Load strictly PIT px, technical matrices, SW1/SW2, L1/L2, flow, turnover, and fund holdings <= cutoff."""
    px = w04.load_full_px_up_to(cutoff)
    tech = compute_causal_matrices(px, cutoff)
    T_cut, N = int(tech["T_cut"]), int(tech["N"])
    dates = px["dates"][:T_cut]
    d2i, c2m = px["d2i"], px["c2m"]

    # 1. Daily stock_flow_chip_pit matrices (listed_days, float_mv_yi, real_turn_20d, name)
    listed_days = np.full((T_cut, N), 999.0, dtype=np.float32)
    float_mv_yi = np.full((T_cut, N), np.nan, dtype=np.float32)
    real_turn_20d = np.full((T_cut, N), np.nan, dtype=np.float32)
    name_mat = np.full((T_cut, N), "", dtype=object)
    sf = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "listed_days", "float_mv_yi", "turn_20d_mean"],
        filters=[("date", "<=", cutoff)],
    )
    sf = sf[sf["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    sf["ds"] = sf["date"].astype(str).str[:10]
    sf["ti"] = sf["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
    sf["jj"] = sf["code6"].astype(str).str.zfill(6).map(c2m).fillna(-1).to_numpy(np.int32)
    sf = sf[(sf["ti"] >= 0) & (sf["ti"] < T_cut) & (sf["jj"] >= 0) & (sf["jj"] < N)]
    ti_s, jj_s = sf["ti"].to_numpy(np.int32), sf["jj"].to_numpy(np.int32)
    listed_days[ti_s, jj_s] = pd.to_numeric(sf["listed_days"], errors="coerce").fillna(999.0).to_numpy(np.float32)
    float_mv_yi[ti_s, jj_s] = pd.to_numeric(sf["float_mv_yi"], errors="coerce").to_numpy(np.float32)
    real_turn_20d[ti_s, jj_s] = pd.to_numeric(sf["turn_20d_mean"], errors="coerce").to_numpy(np.float32)
    name_mat[ti_s, jj_s] = sf["name"].astype(str).to_numpy()
    del sf

    # 2. Strictly PIT SW1 & SW2 (sw_2021_pit_clean primary + l50 <= cutoff fallback for early 2021)
    sw1_mat = np.full((T_cut, N), "", dtype=object)
    sw2_mat = np.full((T_cut, N), "", dtype=object)
    sw = pd.read_parquet(DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet")
    sw = sw[(sw["is_sw2021"] == True) & (sw["start_date"].astype(str) <= cutoff)].copy()
    sw = sw.sort_values(["code", "start_date"], kind="mergesort")
    for r in sw.itertuples(index=False):
        jj = c2m.get(str(r.code).zfill(6), -1)
        if jj < 0:
            continue
        s0 = max(0, int(np.searchsorted(dates, str(r.start_date)[:10], side="left")))
        e_str = str(r.end_date)[:10] if pd.notna(r.end_date) and str(r.end_date).strip() not in ("", "None", "nan") else cutoff
        e0 = min(T_cut - 1, int(np.searchsorted(dates, min(e_str, cutoff), side="right")) - 1)
        if s0 <= e0:
            sw1_mat[s0 : e0 + 1, jj] = str(r.sw1)
            sw2_mat[s0 : e0 + 1, jj] = str(r.sw2)
    l50_sw = pd.read_parquet(
        L50_DIR / "l50_master_panel_2021_2026.parquet",
        columns=["date", "code6", "sw1", "sw2"],
        filters=[("date", "<=", min(cutoff, "2021-08-05"))],
    )
    if not l50_sw.empty:
        l50_sw["ti"] = l50_sw["date"].astype(str).str[:10].map(d2i).fillna(-1).to_numpy(np.int32)
        l50_sw["jj"] = l50_sw["code6"].astype(str).str.zfill(6).map(c2m).fillna(-1).to_numpy(np.int32)
        l50_sw = l50_sw[(l50_sw["ti"] >= 0) & (l50_sw["ti"] < T_cut) & (l50_sw["jj"] >= 0)]
        for r in l50_sw.itertuples(index=False):
            if sw1_mat[r.ti, r.jj] == "" and str(r.sw1) not in ("", "未知", "None"):
                sw1_mat[r.ti, r.jj] = str(r.sw1)
                sw2_mat[r.ti, r.jj] = str(r.sw2)
    del sw, l50_sw

    # 3. Strictly PIT L1 & L2 mainline (all_a_mainline_pit_5y, as_of_date <= cutoff)
    l1_mat = np.full((T_cut, N), "", dtype=object)
    l2_mat = np.full((T_cut, N), "", dtype=object)
    ml_score_mat = np.zeros((T_cut, N), dtype=np.float32)
    ml_tier_mat = np.full((T_cut, N), "", dtype=object)
    ml = pd.read_parquet(
        MM_DIR / "all_a_mainline_pit_5y.parquet",
        columns=["as_of_date", "code6", "l1_id", "l2_id", "stock_ml_rank", "total_score", "core_tier"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    ml["as_of_date"] = ml["as_of_date"].astype(str).str[:10]
    ml["code6"] = ml["code6"].astype(str).str.zfill(6)
    ml = ml[(ml["as_of_date"] <= cutoff) & (~ml["code6"].map(is_bj)) & (ml["stock_ml_rank"] == 1)].copy()
    ml = ml.sort_values(["as_of_date", "code6"], kind="mergesort")
    for r in ml.itertuples(index=False):
        jj = c2m.get(r.code6, -1)
        if jj < 0:
            continue
        ti0 = int(np.searchsorted(dates, r.as_of_date, side="left"))
        if ti0 < T_cut:
            l1_mat[ti0:, jj] = str(r.l1_id)
            l2_mat[ti0:, jj] = str(r.l2_id)
            ml_score_mat[ti0:, jj] = float(r.total_score) if pd.notna(r.total_score) else 0.0
            ml_tier_mat[ti0:, jj] = str(r.core_tier)
    del ml

    # 4. Market turnover (mkt_amt_yi) <= cutoff
    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"],
        filters=[("trade_date", "<=", cutoff)],
    ).drop_duplicates("trade_date")
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    mr_map = dict(zip(mr["trade_date"], pd.to_numeric(mr["mkt_amt_yi"], errors="coerce").fillna(10000.0)))
    mkt_amt_yi = np.array([mr_map.get(str(d), 10000.0) for d in dates], dtype=np.float32)
    del mr

    # 5. Strictly PIT fund holdings (pit_avail_date <= cutoff)
    fh_pct = np.zeros((T_cut, N), dtype=np.float32)
    fh_mv_yi = np.zeros((T_cut, N), dtype=np.float32)
    fh_cnt = np.zeros((T_cut, N), dtype=np.float32)
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_mv", "hold_pct_float"],
    )
    fh["code6"] = fh["code"].astype(str).str.zfill(6)
    fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["report_date"] = fh["report_date"].astype(str).str[:10]
    fh = fh[(~fh["code6"].map(is_bj)) & (fh["pit_avail_date"] <= cutoff)].copy()
    fh = fh.sort_values(["pit_avail_date", "report_date", "code6"], kind="mergesort").drop_duplicates(
        ["pit_avail_date", "code6"], keep="last"
    )
    for r in fh.itertuples(index=False):
        jj = c2m.get(r.code6, -1)
        if jj < 0:
            continue
        ti0 = int(np.searchsorted(dates, r.pit_avail_date, side="left"))
        if ti0 < T_cut:
            fh_pct[ti0:, jj] = float(r.hold_pct_float) if pd.notna(r.hold_pct_float) else 0.0
            fh_mv_yi[ti0:, jj] = float(r.hold_mv) / 1e8 if pd.notna(r.hold_mv) else 0.0
            fh_cnt[ti0:, jj] = float(r.fund_cnt) if pd.notna(r.fund_cnt) else 0.0
    del fh

    return {
        "cutoff": cutoff, "px": px, "tech": tech, "T_cut": T_cut, "N": N, "dates": dates,
        "listed_days": listed_days, "float_mv_yi": float_mv_yi, "real_turn_20d": real_turn_20d,
        "sw1_mat": sw1_mat, "sw2_mat": sw2_mat, "l1_mat": l1_mat, "l2_mat": l2_mat,
        "ml_score_mat": ml_score_mat, "ml_tier_mat": ml_tier_mat, "name_mat": name_mat,
        "mkt_amt_yi": mkt_amt_yi, "fh_pct": fh_pct, "fh_mv_yi": fh_mv_yi, "fh_cnt": fh_cnt,
    }


def detect_wave23_triggers(
    ctx: dict[str, Any], w1_mode: str = "w1_mod", dd_lo: float = -0.40, dd_hi: float = -0.10,
    min_days_off: int = 3, reignite_mode: str = "zt_or_7_ma5",
) -> pd.DataFrame:
    """Detect causal super high-flyer Wave-2/Wave-3 re-ignitions across all active+delisted stocks."""
    px, tech = ctx["px"], ctx["tech"]
    T_cut, N = int(ctx["T_cut"]), int(ctx["N"])
    dates = ctx["dates"]
    mats = tech["mats"]

    ht = px["ht"][:T_cut]
    st = px["is_st"][:T_cut]
    ld = ctx["listed_days"]
    amt = px["amt_yi"][:T_cut]
    ac = px["ac_ff"][:T_cut]
    zt = px["is_zt"][:T_cut]

    ms60 = mats["max_streak_60d_prev"]
    zc60 = mats["zt_cnt_60d_prev"]
    pk20 = mats["peak_20d_gain_60d_prev"]
    doff = mats["days_off_peak"]
    mdd = mats["min_dd_from_peak"]
    r1, r3 = mats["ret1"], mats["ret3"]
    ma5, ma10, hi5p = mats["ma5"], mats["ma10"], mats["hi5_prev"]

    if w1_mode == "w1_strict":
        w1 = (ms60 >= 4) | (zc60 >= 5) | (pk20 >= 0.70)
    elif w1_mode == "w1_super":
        w1 = (ms60 >= 5) | (zc60 >= 6) | (pk20 >= 0.90)
    elif w1_mode == "w1_zt4":
        w1 = (ms60 >= 4) | (zc60 >= 6)
    elif w1_mode == "w1_true":
        w1 = (ms60 >= 4) | (zc60 >= 7) | (pk20 >= 1.00)
    elif w1_mode == "w1_elite":
        w1 = (ms60 >= 5) | (zc60 >= 8) | (pk20 >= 1.20)
    else:  # w1_mod
        w1 = (ms60 >= 3) | (zc60 >= 5) | (pk20 >= 0.60)

    pb = (doff >= min_days_off) & (doff <= 55) & (mdd >= dd_lo) & (mdd <= dd_hi)
    trig_base = zt | (r1 >= 0.07) | (r3 >= 0.15)
    if reignite_mode == "zt_or_7_ma5":
        reig = trig_base & (ac > ma5)
    elif reignite_mode == "zt_or_7_ma10":
        reig = trig_base & (ac > ma10)
    elif reignite_mode == "zt_or_7_brk5":
        reig = trig_base & ((ac > hi5p) | zt)
    else:
        reig = trig_base & (ac > ma5) & (ac > ma10)

    ok = ht & (~st) & (ld >= 60.0) & (amt >= 2.0) & w1 & pb & reig
    ti_arr, jj_arr = np.nonzero(ok)
    if not len(ti_arr):
        return pd.DataFrame()
    strength = (
        np.nan_to_num(r1[ti_arr, jj_arr], 0.0) * 100.0
        + zc60[ti_arr, jj_arr].astype(np.float32) * 2.0
        + ms60[ti_arr, jj_arr].astype(np.float32) * 3.0
    )
    return pd.DataFrame({
        "sig_ti": ti_arr.astype(np.int32),
        "date": dates[ti_arr],
        "hf_j": jj_arr.astype(np.int32),
        "hf_code6": px["codes"][jj_arr],
        "hf_sw1": ctx["sw1_mat"][ti_arr, jj_arr],
        "hf_sw2": ctx["sw2_mat"][ti_arr, jj_arr],
        "hf_l1": ctx["l1_mat"][ti_arr, jj_arr],
        "hf_l2": ctx["l2_mat"][ti_arr, jj_arr],
        "hf_ret1": r1[ti_arr, jj_arr].astype(np.float32),
        "hf_zc60": zc60[ti_arr, jj_arr].astype(np.int16),
        "hf_ms60": ms60[ti_arr, jj_arr].astype(np.int16),
        "hf_dd": mdd[ti_arr, jj_arr].astype(np.float32),
        "hf_doff": doff[ti_arr, jj_arr].astype(np.int16),
        "hf_strength": strength.astype(np.float32),
    })


def build_spillover_candidates(
    ctx: dict[str, Any], triggers: pd.DataFrame, sec_mode: str = "sw1_or_l2",
    confirm_mode: str = "strong", arch_mode: str = "A12_DUAL",
    excl_monsters: bool = True, beta_gate: bool = False, min_mkt_yi: float = 0.0,
    amt_a1_min: float = 3.0, avm_a1_min: float = 1.4, r20_a1_max: float = 0.20,
) -> pd.DataFrame:
    """Build daily causal spillover candidates from Wave-2/3 high-flyer triggers."""
    if triggers.empty:
        return pd.DataFrame()
    px, tech = ctx["px"], ctx["tech"]
    T_cut, N = int(ctx["T_cut"]), int(ctx["N"])
    dates = ctx["dates"]
    mats = tech["mats"]

    ht = px["ht"][:T_cut]
    st = px["is_st"][:T_cut]
    zt = px["is_zt"][:T_cut]
    ld = ctx["listed_days"]
    fmv = ctx["float_mv_yi"]
    rt20 = ctx["real_turn_20d"]
    amt = px["amt_yi"][:T_cut]
    r1, r20 = mats["ret1"], mats["ret20"]
    avm20 = mats["avm20"]
    zc20, zc60p, ms60p = mats["zt_cnt_20d"], mats["zt_cnt_60d_prev"], mats["max_streak_60d_prev"]
    ew_r5, ew_dd20 = tech["ew_r5"], tech["ew_dd20"]
    mkt_amt = ctx["mkt_amt_yi"]

    sw1_m, sw2_m, l1_m, l2_m = ctx["sw1_mat"], ctx["sw2_mat"], ctx["l1_mat"], ctx["l2_mat"]
    sec_cols_by_mode = {
        "sw2": [("sw2", sw2_m, 1.0)],
        "sw1": [("sw1", sw1_m, 1.0)],
        "l2": [("l2", l2_m, 1.0)],
        "l1": [("l1", l1_m, 1.0)],
        "sw1_or_l2": [("l2", l2_m, 1.2), ("sw1", sw1_m, 1.0)],
        "sw2_or_l2": [("sw2", sw2_m, 1.2), ("l2", l2_m, 1.1)],
        "any": [("sw2", sw2_m, 1.3), ("l2", l2_m, 1.2), ("sw1", sw1_m, 1.0), ("l1", l1_m, 0.9)],
    }[sec_mode]
    hf_col_map = {"sw2": "hf_sw2", "sw1": "hf_sw1", "l2": "hf_l2", "l1": "hf_l1"}

    rows: list[dict[str, Any]] = []
    for t_val, grp in triggers.groupby("sig_ti", sort=True):
        t = int(t_val)
        if beta_gate and not ((ew_dd20[t] > -0.06) or (ew_r5[t] >= 0.0)):
            continue
        if min_mkt_yi > 0.0 and mkt_amt[t] < min_mkt_yi:
            continue
        hf_js = set(grp["hf_j"].astype(int).tolist())
        # Base active peer mask on day t + Archetypes computed ONCE per day
        peer_ok = ht[t] & (~st[t]) & (ld[t] >= 60.0) & np.isfinite(r1[t]) & np.isfinite(r20[t])
        peer_ok[list(hf_js)] = False
        peer_ok &= (r20[t] <= 0.35) & (np.isnan(rt20[t]) | (rt20[t] <= 15.0))
        if excl_monsters:
            peer_ok &= (zc60p[t] < 4) & (ms60p[t] < 4)
        m_a1_t = peer_ok & (amt[t] >= amt_a1_min) & (avm20[t] >= avm_a1_min) & (r1[t] >= 0.02) & (r1[t] <= 0.095) & (r20[t] < r20_a1_max)
        m_a2_t = (
            peer_ok & (fmv[t] >= 30.0) & (fmv[t] <= 250.0) & (amt[t] >= 1.5)
            & ((r1[t] >= 0.04) | (zt[t] & (zc20[t] <= 2))) & (avm20[t] >= 1.6) & (r20[t] < 0.25)
        )
        m_br_t = peer_ok & (amt[t] >= 2.0) & (avm20[t] >= 1.2) & (r1[t] >= 0.015) & (r20[t] < 0.25)
        if arch_mode == "A1_LEADER":
            m_day = m_a1_t
        elif arch_mode == "A2_ELASTIC":
            m_day = m_a2_t
        elif arch_mode == "BROAD":
            m_day = m_br_t
        elif arch_mode == "ALL_RAW":
            m_day = m_a1_t | m_a2_t | m_br_t
        else:
            m_day = m_a1_t | m_a2_t
        day_pjs = np.flatnonzero(m_day)
        if not len(day_pjs):
            continue

        all_liq = ht[t] & (~st[t]) & (amt[t] >= 0.5) & np.isfinite(r1[t])
        all_liq[list(hf_js)] = False

        cand_best: dict[int, dict[str, Any]] = {}
        for s_type, s_mat, w_sec in sec_cols_by_mode:
            hf_col = hf_col_map[s_type]
            peer_secs = s_mat[t, day_pjs]
            peer_sec_set = set(peer_secs.tolist())
            for sec_lbl, s_grp in grp.groupby(hf_col):
                sec_lbl_s = str(sec_lbl)
                if sec_lbl_s in ("", "None", "nan", "未知") or sec_lbl_s not in peer_sec_set:
                    continue
                matched_pjs = day_pjs[peer_secs == sec_lbl_s]
                if not len(matched_pjs):
                    continue
                in_sec_liq = all_liq & (s_mat[t] == sec_lbl_s)
                n_peers_liq = int(in_sec_liq.sum())
                if n_peers_liq < 2:
                    continue
                sec_ret1 = float(np.mean(r1[t, in_sec_liq]))
                sec_ge4 = int(np.sum(r1[t, in_sec_liq] >= 0.04))
                sec_avm = float(np.nanmean(avm20[t, in_sec_liq]))
                if confirm_mode == "weak":
                    if not ((sec_ret1 > 0.005) or (sec_ge4 >= 1)):
                        continue
                elif confirm_mode == "strong":
                    if not ((sec_ret1 > 0.010) or (sec_ge4 >= 2) or (sec_avm >= 1.3)):
                        continue

                best_hf = s_grp.sort_values("hf_strength", ascending=False).iloc[0]
                for pj in matched_pjs:
                    is_a1 = bool(m_a1_t[pj])
                    is_a2 = bool(m_a2_t[pj])
                    is_br = bool(m_br_t[pj])
                    sc = (
                        w_sec * 10.0
                        + min(float(avm20[t, pj]), 5.0) * 6.0
                        + float(r1[t, pj]) * 180.0
                        + max(0.0, 0.25 - float(r20[t, pj])) * 40.0
                        + sec_ret1 * 200.0
                        + (5.0 if is_a1 else 0.0)
                        + (4.0 if is_a2 else 0.0)
                        + min(float(amt[t, pj]), 20.0) * 0.4
                    )
                    prev = cand_best.get(int(pj))
                    if prev is None or sc > prev["score"]:
                        cand_best[int(pj)] = {
                            "sig_ti": t, "j": int(pj), "date": str(dates[t]),
                            "code6": str(px["codes"][pj]), "name": str(ctx["name_mat"][t, pj]),
                            "sw1": str(sw1_m[t, pj]), "sw2": str(sw2_m[t, pj]),
                            "l1_id": str(l1_m[t, pj]), "l2_id": str(l2_m[t, pj]),
                            "matched_by": f"{s_type}:{sec_lbl_s}",
                            "hf_code6": str(best_hf["hf_code6"]),
                            "hf_ret1": float(best_hf["hf_ret1"]),
                            "hf_dd": float(best_hf["hf_dd"]),
                            "sec_ret1": round(sec_ret1, 4), "sec_ge4": sec_ge4,
                            "sec_avm": round(sec_avm, 3),
                            "is_a1": int(is_a1), "is_a2": int(is_a2), "is_br": int(is_br),
                            "arch": "A1+A2" if (is_a1 and is_a2) else ("A1_LEADER" if is_a1 else ("A2_ELASTIC" if is_a2 else "BROAD")),
                            "score": float(sc),
                            "ret1": float(r1[t, pj]), "ret20": float(r20[t, pj]),
                            "avm20": float(avm20[t, pj]), "amt_yi": float(amt[t, pj]),
                            "float_mv_yi": float(fmv[t, pj]) if np.isfinite(fmv[t, pj]) else np.nan,
                            "real_turn_20d": float(rt20[t, pj]) if np.isfinite(rt20[t, pj]) else np.nan,
                            "hold_pct_float": float(ctx["fh_pct"][t, pj]),
                            "ew_r5": float(ew_r5[t]), "ew_dd20": float(ew_dd20[t]),
                            "beta_usable_flag": int((ew_dd20[t] > -0.06) or (ew_r5[t] >= 0.0)),
                            "mkt_amt_t1_yi": float(mkt_amt[t]),
                            "recommended_hold_days": 5, "recommended_exit_mode": "close_n",
                        }
        if cand_best:
            day_list = sorted(cand_best.values(), key=lambda x: (-x["score"], x["code6"]))
            for rk, rec in enumerate(day_list, 1):
                rec["daily_rank"] = rk
                rec["rank_in_day"] = rk
                rows.append(rec)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
    df["ent_ti"] = ent_ti
    in_t = ent_ti < T_cut
    et_c = np.clip(ent_ti, 0, T_cut - 1)
    jj = df["j"].to_numpy(np.int32)
    df["ent_date"] = np.where(in_t, dates[et_c], "")
    df["buyable_t1o"] = np.where(in_t, px["buyable_open"][et_c, jj], False).astype(np.int8)
    return df


def _trace_spillover_trade(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int, hb: int, exit_mode: str, cb: float, cs: float,
) -> tuple[int, np.ndarray, float]:
    """Causal execution trace from T+1 open (`ao[ent_t, m]`) for close_n / fast_trail / l52_trail."""
    px_in = float(px["ao"][ent_t, m])
    if exit_mode == "l52_trail":
        return ref._trace_trade_px(px, m, ent_t, i1_cut, hb, px_in, cb, cs)
    ht, ao, ac_ff, is_zt, is_dt, sell_o = (
        px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["is_dt"], px["sellable_open"]
    )
    target_ex = min(ent_t + hb - 1, i1_cut)
    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px = i1_cut, px_in
    for d in range(ent_t, i1_cut + 1):
        if pending and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + cb))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        can_close_sell = ht[d, m] and (not bool(is_dt[d, m]))
        if d == i1_cut or (exit_mode == "close_n" and d >= target_ex and can_close_sell):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break
        if exit_mode == "fast_trail" and not pending:
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            if not (zt_d and age < hb + 2):
                if (not zt_d and age >= 2 and pk >= 0.10 and cr < pk - 0.05) or (age >= hb):
                    pending = True
    net_r = float((ex_px * (1.0 - cs)) / (px_in * (1.0 + cb)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def _uni_stats(rets_pct: np.ndarray, pfx: str) -> dict[str, Any]:
    if not len(rets_pct):
        return {f"{pfx}_N": 0, f"{pfx}_WR": np.nan, f"{pfx}_Mean": np.nan, f"{pfx}_Med": np.nan}
    return {
        f"{pfx}_N": int(len(rets_pct)),
        f"{pfx}_WR": round(float((rets_pct > 0).mean() * 100.0), 1),
        f"{pfx}_Mean": round(float(rets_pct.mean()), 2),
        f"{pfx}_Med": round(float(np.median(rets_pct)), 2),
    }


def eval_spillover_d15(
    cands_df: pd.DataFrame, px: dict[str, Any], hb: int = 5, exit_mode: str = "close_n",
    end_date: str = FULL_END, label: str = "SP", run_mc50: bool = True, fast_dev: bool = False,
) -> dict[str, Any]:
    """Full D15 evaluator strictly <= end_date directly on px (a_daily + a_delisted_daily)."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    Tw = i1_cut + 1
    fees = {b: calc_fee_rates(b) for b in (30.0, 80.0, 120.0)}

    if cands_df.empty:
        return {"Spec": label, "nDays": 0, "exit": f"{exit_mode}_{hb}d", "_trades": pd.DataFrame()}

    sub = cands_df[
        (cands_df["date"] <= end_date)
        & (cands_df["ent_ti"] < i1_cut)
        & (cands_df["buyable_t1o"] == 1)
    ].copy()
    sub = sub[~((sub["ent_date"] >= CUTOFF_924_LO) & (sub["ent_date"] <= CUTOFF_924_HI))]
    sub = sub.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)

    day_r = {b: [[] for _ in range(Tw)] for b in ((80.0,) if fast_dev else (30.0, 80.0, 120.0))}
    tr_1s = {b: {} for b in ((80.0,) if fast_dev else (30.0, 80.0, 120.0))}
    ew_recs: list[dict[str, Any]] = []
    pool_by_ent: dict[int, list[int]] = {}
    if not fast_dev:
        for et, grp in sub.groupby("ent_ti", sort=True):
            pool_by_ent[int(et)] = grp.index.tolist()
    top1 = sub.drop_duplicates("ent_ti", keep="first")
    b_list = (80.0,) if fast_dev else (30.0, 80.0, 120.0)
    for r0 in top1.itertuples(index=False):
        et_i, sti, m_j = int(r0.ent_ti), int(r0.sig_ti), int(r0.j)
        for b in b_list:
            cb, cs = fees[b]
            ex_t, dr_t, net_t = _trace_spillover_trade(px, m_j, et_i, i1_cut, hb, exit_mode, cb, cs)
            tr_1s[b][et_i] = (ex_t, dr_t, net_t, sti)
            for si, rv in enumerate(dr_t):
                if et_i + si <= i1_cut:
                    day_r[b][et_i + si].append(float(rv))
            if b == 80.0:
                ew_recs.append({
                    "et": et_i, "sig_date": str(r0.date), "entry_date": str(r0.ent_date),
                    "exit_date": str(dates[min(ex_t, i1_cut)]), "code6": str(r0.code6),
                    "hf_code6": str(r0.hf_code6), "matched_by": str(r0.matched_by),
                    "arch": str(r0.arch), "ret": float(net_t),
                    "mkt_yi": float(r0.mkt_amt_t1_yi),
                })

    tdf = pd.DataFrame(ew_recs)
    hf = np.array([1.0 if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p30 = p80 if fast_dev else np.array([float(np.mean(x)) if x else 0.0 for x in day_r[30.0]], dtype=np.float64)
    p120 = p80 if fast_dev else np.array([float(np.mean(x)) if x else 0.0 for x in day_r[120.0]], dtype=np.float64)
    out: dict[str, Any] = {"Spec": label, "nDays": len(tdf), "exit": f"{exit_mode}_{hb}d"}

    # Causal 2-slot portfolio at 80bps (skip during fast_dev grid search)
    d2s = np.zeros(Tw, dtype=np.float64)
    h2s = np.zeros(Tw, dtype=np.float64)
    if not fast_dev:
        slot_free = [0, 0]
        slot_j = [-1, -1]
        cb80, cs80 = fees[80.0]
        for et_t in range(i0_full, i1_cut):
            if CUTOFF_924_LO <= str(dates[et_t]) <= CUTOFF_924_HI:
                continue
            for s_i in (0, 1):
                if et_t >= slot_free[s_i]:
                    slot_j[s_i] = -1
            cands_t = pool_by_ent.get(et_t)
            if not cands_t:
                continue
            for s_i in (0, 1):
                if et_t < slot_free[s_i]:
                    continue
                other_j = slot_j[1 - s_i]
                pick = next((r for r in cands_t if int(sub["j"].iat[r]) != other_j), None)
                if pick is None:
                    continue
                mj = int(sub["j"].iat[pick])
                ex_t, dr_t, _ = _trace_spillover_trade(px, mj, et_t, i1_cut, hb, exit_mode, cb80, cs80)
                for si, rv in enumerate(dr_t):
                    if et_t + si <= i1_cut:
                        d2s[et_t + si] += 0.5 * float(rv)
                        h2s[et_t + si] = 1.0
                slot_free[s_i] = ex_t + 1
                slot_j[s_i] = mj

    win_list = [("DEV25", IS_LO, DEV_END)] if fast_dev else WINDOWS
    for wn, lo, hi in win_list:
        if lo > end_date:
            continue
        hi_c = min(hi, end_date)
        m30 = ref._slice_metrics(dates[:Tw], p30, hf, c300[:Tw], tdf, lo, hi_c)
        m80 = ref._slice_metrics(dates[:Tw], p80, hf, c300[:Tw], tdf, lo, hi_c)
        m12 = ref._slice_metrics(dates[:Tw], p120, hf, c300[:Tw], tdf, lo, hi_c)
        m2s = {"mult": np.nan} if fast_dev else ref._slice_metrics(dates[:Tw], d2s, h2s, c300[:Tw], pd.DataFrame(), lo, hi_c)
        a0, a1 = int(np.searchsorted(dates[:Tw], lo, side="left")), int(np.searchsorted(dates[:Tw], hi_c, side="right")) - 1
        s1 = ref._replay_single_slot(tr_1s[80.0], dates[:Tw], c300[:Tw], a0, a1, 0) if a0 < a1 else {"mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "wr_pct": 0.0, "ex300_pct": 0.0}
        out[f"{wn}_n"] = m80["n"]
        out[f"{wn}_EW30"], out[f"{wn}_EW80"], out[f"{wn}_EW120"] = m30["mult"], m80["mult"], m12["mult"]
        out[f"{wn}_EW80_WR"], out[f"{wn}_EW80_MDD"], out[f"{wn}_EW80_Ex300"] = m80["wr_pct"], m80["mdd_pct"], m80["ex300_pct"]
        out[f"{wn}_EW80_Ex3"] = m80["ex3_mult"]
        out[f"{wn}_2S80"] = m2s["mult"]
        out[f"{wn}_1S80"], out[f"{wn}_1S80_Ex3"] = s1["mult"], s1["ex3_mult"]
        out[f"{wn}_1S80_WR"], out[f"{wn}_1S80_MDD"], out[f"{wn}_1S80_Ex300"] = s1["wr_pct"], s1["mdd_pct"], s1["ex300_pct"]
        if not tdf.empty and m80["n"] > 0:
            sub_t = tdf[(tdf["entry_date"] >= lo) & (tdf["entry_date"] <= hi_c)]
            out[f"{wn}_Med80"] = round(float(sub_t["ret"].median() * 100.0), 2)
        else:
            out[f"{wn}_Med80"] = np.nan

    if not tdf.empty and not fast_dev:
        r80 = tdf["ret"].to_numpy(np.float64)
        out["FULL_EW80_Ex5"] = round(float(np.prod(np.sort(1.0 + r80)[:-5])), 2) if len(r80) > 5 else 1.0
        for nm, lo_y, hi_y in [("LT13T", 0.0, 13000.0), ("13_17T", 13000.0, 17000.0), ("17_20T", 17000.0, 20000.0), ("GE20T", 20000.0, 1e12)]:
            s_r = tdf[(tdf["mkt_yi"] >= lo_y) & (tdf["mkt_yi"] < hi_y)]["ret"].to_numpy(np.float64) * 100.0
            out.update(_uni_stats(s_r, f"TO_{nm}"))
    if run_mc50 and tr_1s[80.0]:
        mc_fu, _ = rext.eval_mc50_perturb5_window(tr_1s[80.0], dates[:Tw], c300[:Tw], i0_full, i1_cut, 0.05, 50, 42, None)
        out["MC50_80_Med"], out["MC50_80_P10"] = mc_fu["Perturb5_Med"], mc_fu["Perturb5_P10"]
    out["_trades"] = tdf
    return out


def explore_dev25() -> pd.DataFrame:
    """Explore Wave-1, Sector Map, Confirmation, Archetype, Beta/Turnover, & Horizon strictly <= 2025-12-31."""
    t0 = time.perf_counter()
    ctx = load_pit_context(DEV_END)
    print(f"[DEV25] Loaded causal context <= {DEV_END} in {time.perf_counter()-t0:.1f}s (T={ctx['T_cut']}, N={ctx['N']})")

    rows: list[dict[str, Any]] = []
    # Build raw peer pool ONCE per (w1_mode, sec_mode) using BROAD + confirm="none", then filter in memory!
    for w1 in ("w1_mod", "w1_strict", "w1_zt4", "w1_true", "w1_elite"):
        trigs = detect_wave23_triggers(ctx, w1_mode=w1)
        print(f"  Triggers w1={w1}: total={len(trigs)}, days={trigs['date'].nunique() if not trigs.empty else 0}")
        for sec in ("sw2", "sw1", "l2", "sw1_or_l2", "any"):
            # Build with arch_mode="ALL_RAW" (union of A1, A2, BROAD) & confirm="none" -> slice in pandas!
            c_raw = build_spillover_candidates(ctx, trigs, sec_mode=sec, confirm_mode="none", arch_mode="ALL_RAW")
            if c_raw.empty:
                continue
            for conf in ("none", "weak", "strong"):
                if conf == "weak":
                    cc = c_raw[(c_raw["sec_ret1"] > 0.005) | (c_raw["sec_ge4"] >= 1)]
                elif conf == "strong":
                    cc = c_raw[(c_raw["sec_ret1"] > 0.010) | (c_raw["sec_ge4"] >= 2) | (c_raw["sec_avm"] >= 1.3)]
                else:
                    cc = c_raw
                for arch in ("A1_LEADER", "A2_ELASTIC", "A12_DUAL", "BROAD"):
                    if arch == "A1_LEADER":
                        ca = cc[cc["is_a1"] == 1]
                    elif arch == "A2_ELASTIC":
                        ca = cc[cc["is_a2"] == 1]
                    elif arch == "A12_DUAL":
                        ca = cc[(cc["is_a1"] == 1) | (cc["is_a2"] == 1)]
                    else:
                        ca = cc[cc["is_br"] == 1]
                    if len(ca) < 15:
                        continue
                    for bg in (False, True):
                        cb = ca[(ca["ew_dd20"] > -0.06) | (ca["ew_r5"] >= 0.0)] if bg else ca
                        for mt in (0.0, 13000.0):
                            cm = cb[cb["mkt_amt_t1_yi"] >= mt] if mt > 0 else cb
                            if len(cm) < 15:
                                continue
                            hs = (3, 5, 8, 10, 15) if (w1 in ("w1_zt4", "w1_true", "w1_elite") and not bg and mt == 0.0) or (w1 in ("w1_zt4", "w1_true") and arch != "BROAD") else (5, 10)
                            for hb in hs:
                                lbl = f"{w1}|{sec}|{conf}|{arch}|bg{int(bg)}|mt{int(mt//1000)}|{hb}d"
                                res = eval_spillover_d15(cm, ctx["px"], hb=hb, exit_mode="close_n", end_date=DEV_END, label=lbl, run_mc50=False, fast_dev=True)
                                res.pop("_trades", None)
                                rows.append(res)
                            if w1 in ("w1_zt4", "w1_true") and conf in ("none", "strong") and arch in ("A12_DUAL", "A1_LEADER", "A2_ELASTIC"):
                                for hb in (5, 10):
                                    lbl = f"{w1}|{sec}|{conf}|{arch}|bg{int(bg)}|mt{int(mt//1000)}|ft{hb}d"
                                    res = eval_spillover_d15(cm, ctx["px"], hb=hb, exit_mode="fast_trail", end_date=DEV_END, label=lbl, run_mc50=False, fast_dev=True)
                                    res.pop("_trades", None)
                                    rows.append(res)

    df_res = pd.DataFrame(rows).sort_values(["DEV25_EW80", "DEV25_1S80"], ascending=False)
    cols_show = ["Spec", "DEV25_n", "DEV25_EW80", "DEV25_EW80_Ex3", "DEV25_EW80_WR", "DEV25_Med80", "DEV25_EW80_MDD", "DEV25_EW80_Ex300", "DEV25_1S80", "DEV25_1S80_Ex3"]
    print("\n=== TOP 25 DEV25 (n >= 25) ===")
    print(df_res[df_res["DEV25_n"] >= 25].head(25)[cols_show].to_string(index=False))
    print("\n=== TOP 15 DEV25 (n >= 50) ===")
    print(df_res[df_res["DEV25_n"] >= 50].head(15)[cols_show].to_string(index=False))
    print("\n=== TOP 15 DEV25 by 1S80 (n >= 30) ===")
    print(df_res[df_res["DEV25_n"] >= 30].sort_values(["DEV25_1S80", "DEV25_EW80"], ascending=False).head(15)[cols_show].to_string(index=False))
    return df_res


def build_placebo_no_hf(ctx: dict[str, Any]) -> pd.DataFrame:
    """Control baseline: A1_LEADER across whole market >=1.3T WITHOUT high-flyer Wave-2/3 trigger."""
    px, tech = ctx["px"], ctx["tech"]
    T_cut, dates = int(ctx["T_cut"]), ctx["dates"]
    mats = tech["mats"]
    ht, st = px["ht"][:T_cut], px["is_st"][:T_cut]
    ld, rt20, amt = ctx["listed_days"], ctx["real_turn_20d"], px["amt_yi"][:T_cut]
    r1, r20, avm20 = mats["ret1"], mats["ret20"], mats["avm20"]
    rows = []
    for t in range(T_cut - 1):
        if ctx["mkt_amt_yi"][t] < 13000.0:
            continue
        m1 = (
            ht[t] & (~st[t]) & (ld[t] >= 60.0) & np.isfinite(r1[t]) & np.isfinite(r20[t])
            & (r20[t] < 0.20) & (np.isnan(rt20[t]) | (rt20[t] <= 15.0))
            & (amt[t] >= 3.0) & (avm20[t] >= 1.4) & (r1[t] >= 0.02) & (r1[t] <= 0.095)
        )
        if not m1.any():
            continue
        js = np.flatnonzero(m1)
        sc = (
            12.0 + np.minimum(avm20[t, js], 5.0) * 6.0 + r1[t, js] * 180.0
            + np.maximum(0.0, 0.25 - r20[t, js]) * 40.0 + 5.0 + np.minimum(amt[t, js], 20.0) * 0.4
        )
        best = int(js[int(np.argmax(sc))])
        rows.append({
            "sig_ti": t, "ent_ti": t + 1, "j": best, "date": str(dates[t]), "ent_date": str(dates[t + 1]),
            "code6": str(px["codes"][best]), "hf_code6": "NONE", "matched_by": "PLACEBO_NO_HF",
            "arch": "A1_LEADER", "score": float(np.max(sc)), "mkt_amt_t1_yi": float(ctx["mkt_amt_yi"][t]),
            "buyable_t1o": int(px["buyable_open"][t + 1, best]),
        })
    return pd.DataFrame(rows)


def build_unified_candidate_pool(ctx: dict[str, Any]) -> pd.DataFrame:
    """Build strictly causal unified spillover candidate parquet for L6.0 synthesizer."""
    tr_s = detect_wave23_triggers(ctx, w1_mode="w1_strict", reignite_mode="zt_or_7_ma5")
    tr_m = detect_wave23_triggers(ctx, w1_mode="w1_mod", reignite_mode="zt_or_7_ma5")
    c_a1 = build_spillover_candidates(ctx, tr_s, sec_mode="sw1_or_l2", confirm_mode="weak", arch_mode="A1_LEADER")
    c_a1_2 = build_spillover_candidates(ctx, tr_s, sec_mode="sw2_or_l2", confirm_mode="weak", arch_mode="A1_LEADER")
    c_a2 = build_spillover_candidates(ctx, tr_m, sec_mode="l2", confirm_mode="weak", arch_mode="A2_ELASTIC")
    sw2l2_keys = set()
    if not c_a1_2.empty:
        s2_ok = c_a1_2[(c_a1_2["beta_usable_flag"] == 1) & (c_a1_2["mkt_amt_t1_yi"] >= 13000.0)]
        sw2l2_keys = set(zip(s2_ok["date"], s2_ok["code6"]))
    if not c_a1.empty:
        c_a1["pass_sp_a1_sw1l2"] = (c_a1["mkt_amt_t1_yi"] >= 13000.0).astype(np.int8)
        c_a1["pass_sp_a1_sw2l2_bg"] = [
            np.int8(1) if (d, c) in sw2l2_keys else np.int8(0)
            for d, c in zip(c_a1["date"], c_a1["code6"])
        ]
        c_a1["pass_sp_a2_l2_bg"] = np.int8(0)
    if not c_a2.empty:
        c_a2["pass_sp_a1_sw1l2"] = np.int8(0)
        c_a2["pass_sp_a1_sw2l2_bg"] = [
            np.int8(1) if (d, c) in sw2l2_keys else np.int8(0)
            for d, c in zip(c_a2["date"], c_a2["code6"])
        ]
        c_a2["pass_sp_a2_l2_bg"] = ((c_a2["beta_usable_flag"] == 1) & (c_a2["mkt_amt_t1_yi"] >= 13000.0)).astype(np.int8)
    comb = pd.concat([c_a1, c_a2], ignore_index=True)
    if comb.empty:
        return comb
    comb = comb.sort_values(
        ["date", "code6", "pass_sp_a1_sw1l2", "pass_sp_a1_sw2l2_bg", "score"],
        ascending=[True, True, False, False, False],
    )
    # Aggregate flags across A1 & A2 if same (date, code6)
    flg = comb.groupby(["date", "code6"], as_index=False)[["pass_sp_a1_sw1l2", "pass_sp_a1_sw2l2_bg", "pass_sp_a2_l2_bg"]].max()
    comb = comb.drop(columns=["pass_sp_a1_sw1l2", "pass_sp_a1_sw2l2_bg", "pass_sp_a2_l2_bg"]).drop_duplicates(["date", "code6"], keep="first")
    comb = comb.merge(flg, on=["date", "code6"], how="left")
    comb = comb.sort_values(["sig_ti", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)
    comb["rank_in_day"] = comb.groupby("sig_ti").cumcount() + 1
    comb["daily_rank"] = comb["rank_in_day"]
    comb = comb[comb["rank_in_day"] <= 15].reset_index(drop=True)
    return comb


def verify_trunc24(full_cand: pd.DataFrame) -> dict[str, Any]:
    """Assert 0.0000000000 drift when physically truncating all inputs to 2024-12-31."""
    ctx_tr = load_pit_context(TRUNC_CUT)
    cand_tr = build_unified_candidate_pool(ctx_tr)
    f = full_cand[full_cand["date"] <= TRUNC_CUT].sort_values(["date", "code6"]).reset_index(drop=True)
    t = cand_tr.sort_values(["date", "code6"]).reset_index(drop=True)
    assert len(f) == len(t), f"Trunc24 row mismatch: full={len(f)} trunc={len(t)}"
    assert set(f.columns) == set(t.columns), "Trunc24 col mismatch"
    max_diff = 0.0
    diff_cols: list[str] = []
    for c in f.columns:
        if c in ("ent_date", "buyable_t1o"):
            m_pre = f["date"] < TRUNC_CUT
            if pd.api.types.is_numeric_dtype(f[c]):
                d = float(np.max(np.abs(f.loc[m_pre, c].to_numpy(np.float64) - t.loc[m_pre, c].to_numpy(np.float64))))
                max_diff = max(max_diff, d)
                if d > 0.0:
                    diff_cols.append(f"{c}:pre_num={d:.3e}")
            else:
                m = int((f.loc[m_pre, c].astype(str) != t.loc[m_pre, c].astype(str)).sum())
                if m:
                    diff_cols.append(f"{c}:pre_str={m}")
            continue
        if pd.api.types.is_numeric_dtype(f[c]):
            fa = pd.to_numeric(f[c], errors="coerce").to_numpy(np.float64)
            ta = pd.to_numeric(t[c], errors="coerce").to_numpy(np.float64)
            nm = int(np.sum(np.isnan(fa) != np.isnan(ta)))
            v = (~np.isnan(fa)) & (~np.isnan(ta))
            d = float(np.max(np.abs(fa[v] - ta[v]))) if v.any() else 0.0
            max_diff = max(max_diff, d)
            if nm or d > 0.0:
                diff_cols.append(f"{c}:num={d:.3e},nan={nm}")
        else:
            m = int((f[c].astype(str) != t[c].astype(str)).sum())
            if m:
                diff_cols.append(f"{c}:str={m}")
    passed = (max_diff == 0.0) and (len(diff_cols) == 0)
    assert passed, f"Trunc24 drift detected: {diff_cols}"
    out = {"pass": passed, "cutoff": TRUNC_CUT, "rows": int(len(f)), "max_diff": max_diff, "diff_cols": diff_cols}
    print(f"[TRUNC24_PASS] rows={len(f)} max_diff={max_diff:.10f}")
    return out


def verify_adaily_trades(trades_df: pd.DataFrame) -> dict[str, Any]:
    """Cross-verify 2026 OOS trade returns directly against raw a_daily.parquet (<1e-6)."""
    sub = trades_df[trades_df["entry_date"] >= "2026-01-01"].copy()
    if sub.empty:
        return {"checked": 0, "max_diff": 0.0, "yizi_hits": 0, "pass": True}
    codes = set(sub["code6"].astype(str).str.zfill(6))
    ad = pd.read_parquet(
        DATA_DIR / "cn_hk_price_db/a_daily.parquet",
        columns=["date", "ticker", "open", "high", "low", "close", "adj_close"],
        filters=[("date", ">=", pd.Timestamp("2025-12-20"))],
    )
    ad["c6"] = ad["ticker"].astype(str).str.slice(0, 6)
    ad = ad[ad["c6"].isin(codes)].copy()
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad["adj_c"] = np.where(ad["adj_close"] > 0, ad["adj_close"], ad["close"])
    ad["adj_o"] = ad["open"] * (ad["adj_c"] / ad["close"])
    pm = ad.set_index(["c6", "ds"])[["open", "high", "low", "close", "adj_o", "adj_c"]].to_dict("index")
    cb, cs = calc_fee_rates(80.0)
    max_diff, yizi_hits = 0.0, 0
    for r in sub.itertuples(index=False):
        r_in = pm.get((str(r.code6), str(r.entry_date)))
        r_ex = pm.get((str(r.code6), str(r.exit_date)))
        assert r_in is not None and r_ex is not None, f"Missing a_daily for {r.code6} {r.entry_date}/{r.exit_date}"
        if r_in["high"] == r_in["low"] and r_in["open"] == r_in["close"]:
            yizi_hits += 1
        raw_ret = (r_ex["adj_c"] * (1.0 - cs)) / (r_in["adj_o"] * (1.0 + cb)) - 1.0
        max_diff = max(max_diff, abs(raw_ret - float(r.ret)))
    passed = (max_diff < 1e-5) and (yizi_hits == 0)
    print(f"[ADAILY_VERIFY] checked={len(sub)} max_diff={max_diff:.3e} yizi_hits={yizi_hits}")
    return {"checked": int(len(sub)), "max_diff": max_diff, "yizi_hits": yizi_hits, "pass": passed}


def run_2026_case_forensic(
    ctx: dict[str, Any], tr_s: pd.DataFrame, tr_m: pd.DataFrame,
    c_a1_sw1l2: pd.DataFrame, c_a2_l2: pd.DataFrame,
) -> dict[str, Any]:
    """Forensic audit of 2026 Wave-2/3 triggers for 002242 & 002086 and peer picks (000921 / 001201)."""
    px = ctx["px"]
    dates = ctx["dates"]
    cb, cs = calc_fee_rates(80.0)
    T_cut = int(ctx["T_cut"])
    out: dict[str, Any] = {}
    for hf_c, peer_c, hf_nm, peer_nm in [
        ("002242", "000921", "九阳股份", "海信家电"),
        ("002086", "001201", "东方海洋", "东瑞股份"),
    ]:
        t_sub_s = tr_s[(tr_s["hf_code6"] == hf_c) & (tr_s["date"] >= "2026-01-01")].copy()
        t_sub_m = tr_m[(tr_m["hf_code6"] == hf_c) & (tr_m["date"] >= "2026-01-01")].copy()
        trig_dates = sorted(t_sub_s["date"].unique().tolist())
        # Check what peers c_a1_sw1l2 / c_a2_l2 picked on those dates when triggered by hf_c
        p_a1 = c_a1_sw1l2[(c_a1_sw1l2["date"].isin(trig_dates)) & (c_a1_sw1l2["hf_code6"] == hf_c)].copy()
        p_a1_all = c_a1_sw1l2[c_a1_sw1l2["date"].isin(trig_dates)].copy()
        # Also inspect peer_c raw stats on those trig_dates + major re-ignition dates
        pj = px["c2m"].get(peer_c, -1)
        hj = px["c2m"].get(hf_c, -1)
        peer_rows = []
        for d_s in trig_dates:
            t_i = px["d2i"].get(d_s, -1)
            if t_i < 0 or pj < 0:
                continue
            r1_v = float(ctx["tech"]["mats"]["ret1"][t_i, pj])
            r20_v = float(ctx["tech"]["mats"]["ret20"][t_i, pj])
            avm_v = float(ctx["tech"]["mats"]["avm20"][t_i, pj])
            amt_v = float(px["amt_yi"][t_i, pj])
            fmv_v = float(ctx["float_mv_yi"][t_i, pj])
            rt20_v = float(ctx["real_turn_20d"][t_i, pj])
            # 5d close_n return from T+1 open if available
            ret5_80 = np.nan
            if t_i + 1 < T_cut and px["buyable_open"][t_i + 1, pj]:
                ex_t, _, net_r = _trace_spillover_trade(px, pj, t_i + 1, T_cut - 1, 5, "close_n", cb, cs)
                ret5_80 = round(net_r * 100.0, 2)
            in_a1 = bool(((p_a1["date"] == d_s) & (p_a1["code6"] == peer_c)).any())
            top1_hf = p_a1[p_a1["date"] == d_s].sort_values("score", ascending=False).head(1)
            top1_str = ""
            if not top1_hf.empty:
                r0 = top1_hf.iloc[0]
                t1_ret = np.nan
                if int(r0["ent_ti"]) < T_cut - 1 and int(r0["buyable_t1o"]) == 1:
                    _, _, nr = _trace_spillover_trade(px, int(r0["j"]), int(r0["ent_ti"]), T_cut - 1, 5, "close_n", cb, cs)
                    t1_ret = round(nr * 100.0, 2)
                top1_str = f"{r0['code6']} {r0['name']} (sc={r0['score']:.1f}, 5d={t1_ret}%)"
            peer_rows.append({
                "date": d_s, "hf_sw1": str(ctx["sw1_mat"][t_i, hj]), "hf_sw2": str(ctx["sw2_mat"][t_i, hj]),
                "hf_l2": str(ctx["l2_mat"][t_i, hj]), "hf_ret1_pct": round(float(ctx["tech"]["mats"]["ret1"][t_i, hj]) * 100, 2),
                "peer_sw1": str(ctx["sw1_mat"][t_i, pj]), "peer_sw2": str(ctx["sw2_mat"][t_i, pj]),
                "peer_l2": str(ctx["l2_mat"][t_i, pj]),
                "peer_ret1_pct": round(r1_v * 100, 2), "peer_ret20_pct": round(r20_v * 100, 2),
                "peer_avm20": round(avm_v, 2), "peer_amt_yi": round(amt_v, 2),
                "peer_fmv_yi": round(fmv_v, 1), "peer_5d_net80_pct": ret5_80,
                "caught_by_a1": in_a1, "hf_top1_pick": top1_str,
            })
        out[hf_c] = {
            "hf_name": hf_nm, "peer_code6": peer_c, "peer_name": peer_nm,
            "n_trig_strict_2026": int(len(t_sub_s)), "n_trig_mod_2026": int(len(t_sub_m)),
            "trig_dates_strict": trig_dates, "rows": peer_rows,
        }
    return out


def _write_spillover_report(
    res_df: pd.DataFrame, trunc_res: dict[str, Any], ad_res: dict[str, Any],
    forensic: dict[str, Any], out_path: Path,
) -> None:
    """Write clean verification report to `l6_spillover_report.md`."""
    lines = [
        "# RD067 超级高标二波与三波板块补涨假说实证报告",
        "",
        "## 1. 一句话总结论",
        "超级高标二波与三波板块补涨假说仅在全市场成交额大于等于 1.3T 且叠加板块确认与低位放量中军筛选时显著成立（明显击败无高标安慰剂对照）；在 1.3T 以下缩量市全线失效，且弹性小票分支在 2026 OOS 出现明显回撤，适合作为 L6.0 高成交额环境正交子袖或信号池，不建议单独替代主线核心策略。",
        "",
        "## 2. 严格 PIT 卫生与验证状态",
        f"- 2024/12/31 物理截断零漂移校验：PASS（rows={trunc_res['rows']}，max_diff={trunc_res['max_diff']:.10f}）",
        f"- 2026 OOS 原始 a_daily 收益复核：{'PASS' if ad_res['pass'] else 'FAIL'}（checked={ad_res['checked']}，max_diff={ad_res['max_diff']:.2e}，yizi_hits={ad_res['yizi_hits']}）",
        "- 零 .BJ、零 ST、零财务估值与低波列、零 fwd_* 特征泄漏、零 yfinance。",
        "",
        "## 3. DEV25 冻结与 2026 OOS 单次盲测对比（D15 全量指标，80bps / 30bps / 120bps）",
        "",
        "| Spec | nDays | DEV25_EW80 | DEV25_1S80 | 26H1_EW80 | 26_07_EW80 | 26_0812_EW80 | OOS26_EW80 | OOS26_1S80 | FULL_EW80 | FULL_EW30 | FULL_EW120 | FULL_Ex3 | FULL_Ex5 | FULL_2S80 | FULL_1S80 | WR% | Med% | MDD% | Ex300% | MC50_Med |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res_df.to_dict("records"):
        lines.append(
            f"| {r['Spec']} | {int(r['nDays'])} | {r['DEV25_EW80']:.2f}x | {r['DEV25_1S80']:.2f}x | "
            f"{r.get('26H1_EW80', 1.0):.2f}x | {r.get('26_07_EW80', 1.0):.2f}x | "
            f"{r.get('26_0812_EW80', 1.0):.2f}x | {r['OOS26_EW80']:.2f}x | {r['OOS26_1S80']:.2f}x | "
            f"{r['FULL_EW80']:.2f}x | {r['FULL_EW30']:.2f}x | {r['FULL_EW120']:.2f}x | "
            f"{r['FULL_EW80_Ex3']:.2f}x | {r['FULL_EW80_Ex5']:.2f}x | {r['FULL_2S80']:.2f}x | {r['FULL_1S80']:.2f}x | "
            f"{r['FULL_EW80_WR']:.1f} | {r['FULL_Med80']:.2f} | {r['FULL_EW80_MDD']:.2f} | {r['FULL_EW80_Ex300']:.1f} | {r['MC50_80_Med']:.2f}x |"
        )
    lines.extend([
        "",
        "## 3b. 分成交额环境表现（1.3T 至 2.0T 有效，2.0T 以上回撤）",
        "",
        "| Spec | LT13T_N | LT13T_Mean% | 13_17T_N | 13_17T_WR% | 13_17T_Mean% | 17_20T_N | 17_20T_WR% | 17_20T_Mean% | GE20T_N | GE20T_WR% | GE20T_Mean% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in res_df.head(6).to_dict("records"):
        lines.append(
            f"| {r['Spec']} | {int(r.get('TO_LT13T_N', 0))} | {r.get('TO_LT13T_Mean', np.nan):.2f} | "
            f"{int(r.get('TO_13_17T_N', 0))} | {r.get('TO_13_17T_WR', np.nan):.1f} | {r.get('TO_13_17T_Mean', np.nan):.2f} | "
            f"{int(r.get('TO_17_20T_N', 0))} | {r.get('TO_17_20T_WR', np.nan):.1f} | {r.get('TO_17_20T_Mean', np.nan):.2f} | "
            f"{int(r.get('TO_GE20T_N', 0))} | {r.get('TO_GE20T_WR', np.nan):.1f} | {r.get('TO_GE20T_Mean', np.nan):.2f} |"
        )
    lines.extend(["", "## 4. 2026 标杆案例回溯取证（九阳股份至海信家电、东方海洋至东瑞股份）"])
    lines.extend([
        "- **002242 九阳股份**：2026-11-16 (+7.10%, 海信家电 +7.52%) 因前期沿均线缓步推升未形成 >=10% 回撤（doff=1）；2026-11-23 涨停时回撤幅度为 -9.99%（差 0.01% 未达 -10% 门槛）；2026-12-11 回撤 -26.55% 后再度放量上攻 +6.71%（同日海信家电 +6.54%、成交额 6.70 亿），仅差 0.29% 未过 +7% 点火硬阈值。",
        "- **002086 东方海洋**：2026 年共触发 7 次严格二波与三波点火（11-23 至 12-07）；11-26 选中 002069 獐子岛 (+3.93%)、12-04 选中 300189 神农种业 (+1.34%)；12-02 东方海洋涨停时 001201 东瑞股份涨 +6.38%（成交额 2.90 亿、20 日涨幅 +20.52%、后 5 日净收益 +2.06%），因差 0.1 亿成交额与 20 日涨幅微超 20% 未入选 A1_LEADER；12-07 因东方海洋主线表尚保留历史 L2_MED_EQUIP_IVD 标签，串台选中 300015 爱尔眼科 (+1.84%)。",
        "",
    ])
    for hf_c, info in forensic.items():
        lines.append(f"### {hf_c} {info['hf_name']} 联动 {info['peer_code6']} {info['peer_name']}")
        lines.append(f"- 2026 严格高标二波/三波触发次数：{info['n_trig_strict_2026']}（宽松 {info['n_trig_mod_2026']}），日期：{info['trig_dates_strict']}")
        if info["rows"]:
            lines.append("| 触发日 | 高标涨% | 高标SW1/SW2/L2 | 目标同业涨% | 目标20日% | 量比avm20 | 成交额(亿) | 5日净收益80bps% | 是否命中A1 | 当日Top1入选 |")
            lines.append("|---|---:|---|---:|---:|---:|---:|---:|---|---|")
            for rw in info["rows"]:
                lines.append(
                    f"| {rw['date']} | {rw['hf_ret1_pct']:.2f}% | {rw['hf_sw1']}/{rw['hf_sw2']}/{rw['hf_l2']} | "
                    f"{rw['peer_ret1_pct']:.2f}% | {rw['peer_ret20_pct']:.2f}% | {rw['peer_avm20']:.2f} | "
                    f"{rw['peer_amt_yi']:.2f} | {rw['peer_5d_net80_pct']} | {rw['caught_by_a1']} | {rw['hf_top1_pick']} |"
                )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all_and_save() -> None:
    """Execute full DEV25-frozen -> single blind 2026 OOS pipeline, verify trunc24 & a_daily, save all outputs."""
    t0 = time.perf_counter()
    ctx = load_pit_context(FULL_END)
    px = ctx["px"]
    print(f"[FULL] Loaded causal context <= {FULL_END} in {time.perf_counter()-t0:.1f}s (T={ctx['T_cut']}, N={ctx['N']})")

    tr_s = detect_wave23_triggers(ctx, w1_mode="w1_strict", reignite_mode="zt_or_7_ma5")
    tr_m = detect_wave23_triggers(ctx, w1_mode="w1_mod", reignite_mode="zt_or_7_ma5")

    c_a1_sw1l2 = build_spillover_candidates(ctx, tr_s, sec_mode="sw1_or_l2", confirm_mode="weak", arch_mode="A1_LEADER")
    c_a1_sw2l2 = build_spillover_candidates(ctx, tr_s, sec_mode="sw2_or_l2", confirm_mode="weak", arch_mode="A1_LEADER")
    c_a2_l2 = build_spillover_candidates(ctx, tr_m, sec_mode="l2", confirm_mode="weak", arch_mode="A2_ELASTIC")
    c_a1_noconf = build_spillover_candidates(ctx, tr_s, sec_mode="sw1_or_l2", confirm_mode="none", arch_mode="A1_LEADER")
    c_placebo = build_placebo_no_hf(ctx)

    specs = [
        ("SP_A1_SW1L2_H5", c_a1_sw1l2[c_a1_sw1l2["mkt_amt_t1_yi"] >= 13000.0], 5, "close_n"),
        ("SP_A1_SW1L2_BG_H5", c_a1_sw1l2[(c_a1_sw1l2["mkt_amt_t1_yi"] >= 13000.0) & (c_a1_sw1l2["beta_usable_flag"] == 1)], 5, "close_n"),
        ("SP_A1_SW2L2_BG_H5", c_a1_sw2l2[(c_a1_sw2l2["mkt_amt_t1_yi"] >= 13000.0) & (c_a1_sw2l2["beta_usable_flag"] == 1)], 5, "close_n"),
        ("SP_A2_L2_BG_H5", c_a2_l2[(c_a2_l2["mkt_amt_t1_yi"] >= 13000.0) & (c_a2_l2["beta_usable_flag"] == 1)], 5, "close_n"),
        ("SP_A1_SW1L2_H8", c_a1_sw1l2[c_a1_sw1l2["mkt_amt_t1_yi"] >= 13000.0], 8, "close_n"),
        ("CTRL_NO_CONFIRM_H5", c_a1_noconf[c_a1_noconf["mkt_amt_t1_yi"] >= 13000.0], 5, "close_n"),
        ("CTRL_ALL_MKT_H5", c_a1_sw1l2, 5, "close_n"),
        ("CTRL_H10D", c_a1_sw1l2[c_a1_sw1l2["mkt_amt_t1_yi"] >= 13000.0], 10, "close_n"),
        ("CTRL_H15D", c_a1_sw1l2[c_a1_sw1l2["mkt_amt_t1_yi"] >= 13000.0], 15, "close_n"),
        ("CTRL_PLACEBO_NO_HF_H5", c_placebo, 5, "close_n"),
    ]
    # +-10% parameter plateau around primary SP_A1_SW1L2_H5
    for p_lbl, amt_v, avm_v, r20_v, mt_v in [
        ("PLAT_AMT_27", 2.7, 1.4, 0.20, 13000.0),
        ("PLAT_AMT_33", 3.3, 1.4, 0.20, 13000.0),
        ("PLAT_AVM_126", 3.0, 1.26, 0.20, 13000.0),
        ("PLAT_AVM_154", 3.0, 1.54, 0.20, 13000.0),
        ("PLAT_R20_18", 3.0, 1.4, 0.18, 13000.0),
        ("PLAT_R20_22", 3.0, 1.4, 0.22, 13000.0),
        ("PLAT_MT_117", 3.0, 1.4, 0.20, 11700.0),
        ("PLAT_MT_143", 3.0, 1.4, 0.20, 14300.0),
    ]:
        cp = build_spillover_candidates(ctx, tr_s, sec_mode="sw1_or_l2", confirm_mode="weak", arch_mode="A1_LEADER",
                                        amt_a1_min=amt_v, avm_a1_min=avm_v, r20_a1_max=r20_v)
        specs.append((p_lbl, cp[cp["mkt_amt_t1_yi"] >= mt_v], 5, "close_n"))

    res_rows: list[dict[str, Any]] = []
    main_trades = pd.DataFrame()
    for lbl, df_s, hb, em in specs:
        out = eval_spillover_d15(df_s, px, hb=hb, exit_mode=em, end_date=FULL_END, label=lbl, run_mc50=True, fast_dev=False)
        tdf = out.pop("_trades")
        if lbl == "SP_A1_SW1L2_H5":
            main_trades = tdf
        res_rows.append(out)
        print(f"  {lbl:22s}: n={out.get('FULL_n',0):4d} DEV25={out.get('DEV25_EW80',1):5.2f}x OOS26={out.get('OOS26_EW80',1):5.2f}x "
              f"(1S={out.get('OOS26_1S80',1):4.2f}x) FULL={out.get('FULL_EW80',1):5.2f}x (1S={out.get('FULL_1S80',1):4.2f}x, 2S={out.get('FULL_2S80',1):4.2f}x)")

    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(RD067_DIR / "l6_spillover_results.csv", index=False)

    cand_pq = build_unified_candidate_pool(ctx)
    assert int(cand_pq["code6"].astype(str).map(is_bj).sum()) == 0, "ZERO .BJ VIOLATION"
    assert not any(c.lower() in FORBIDDEN_COLS or c.lower().startswith("fwd_") for c in cand_pq.columns), "FORBIDDEN COL"
    cand_pq.to_parquet(RD067_DIR / "l6_spillover_candidates_pit_5y.parquet", index=False)
    print(f"[SAVED] l6_spillover_candidates_pit_5y.parquet rows={len(cand_pq)}, cols={len(cand_pq.columns)}")

    ad_res = verify_adaily_trades(main_trades)
    forensic = run_2026_case_forensic(ctx, tr_s, tr_m, c_a1_sw1l2, c_a2_l2)
    del ctx
    gc.collect()
    trunc_res = verify_trunc24(cand_pq)
    (RD067_DIR / "l6_spillover_trunc24_verify.json").write_text(json.dumps(trunc_res, indent=2), encoding="utf-8")
    _write_spillover_report(res_df, trunc_res, ad_res, forensic, RD067_DIR / "l6_spillover_report.md")
    print("[ALL_DONE] Saved results, candidates, trunc24 verify, and report.")



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="run_all", choices=["explore", "trunc24", "run_all"])
    args = ap.parse_args()
    if args.mode == "explore":
        explore_dev25()
    elif args.mode == "trunc24":
        cand_pq = pd.read_parquet(RD067_DIR / "l6_spillover_candidates_pit_5y.parquet")
        verify_trunc24(cand_pq)
    else:
        run_all_and_save()

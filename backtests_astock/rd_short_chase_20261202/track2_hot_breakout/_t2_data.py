#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Strict PIT matrix builder for Track 2 Hot-Regime Momentum Breakout Chase (2021-01-01..2026-11-30)."""
from __future__ import annotations

import datetime
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
CDIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
DMP_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet"
RD049_IDX = DATA / "rd049_index_kline_cache.json"
AD_PARQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA / "a_valuation_isst_pit_2015_2026.parquet"
KPL_JSONL = DATA / "kpl_plates_2018_2026_merged.jsonl"
TOX_PARQ = DATA / "pit_reg_tox_notices_5y_complete.parquet"
MARGIN_PARQ = DATA / "a_margin_pit_2015_2026.parquet"
FUND_PARQ = DATA / "a_fund_holdings_pit_2015_2026.parquet"
TOP10_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
ST_JSON = DATA / "st_universe.json"
SW_VOCAB_JSON = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json"

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)
REG_INC = ("监管函", "关注函", "问询函", "监管工作函", "通报批评", "公开谴责", "立案", "风险提示")
REG_EXC = ("回复", "取消", "撤销", "解除", "不予")
KPL_SKIP_PLATES = {"其他", "ST板块", "新股与次新股", "次新股"}


def is_valid_a_ticker(tk: str) -> bool:
    if not (tk.endswith(".SH") or tk.endswith(".SZ")):
        return False
    c6 = tk[:6]
    return c6.startswith(("600", "601", "603", "605", "688", "689", "000", "001", "002", "003", "004", "300", "301", "302"))


def roll_mean_2d(mat: np.ndarray, w: int, min_p: int = 1) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - w)
    hi = np.arange(1, T + 1)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        c = cs_c[hi] - cs_c[lo]
        s = cs_v[hi] - cs_v[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(c >= min_p, s / np.maximum(c, 1), np.nan).astype(np.float32)
    return out


def roll_sum_2d(mat: np.ndarray, w: int) -> np.ndarray:
    T, N = mat.shape
    out = np.zeros((T, N), dtype=np.float32)
    lo = np.maximum(0, np.arange(1, T + 1) - w)
    hi = np.arange(1, T + 1)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sub = np.where(np.isfinite(mat[:, c0:c1]), mat[:, c0:c1].astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(sub, axis=0)])
        out[:, c0:c1] = (cs_v[hi] - cs_v[lo]).astype(np.float32)
    return out


def roll_max_min_pre(hi_mat: np.ndarray, lo_mat: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal max(hi[t-w:t]) and min(lo[t-w:t]) excluding day t."""
    T, N = hi_mat.shape
    out_hi = np.full((T, N), np.nan, dtype=np.float32)
    out_lo = np.full((T, N), np.nan, dtype=np.float32)
    df_h = pd.DataFrame(hi_mat)
    df_l = pd.DataFrame(lo_mat)
    out_hi[:] = df_h.shift(1).rolling(w, min_periods=max(5, w // 3)).max().to_numpy(np.float32)
    out_lo[:] = df_l.shift(1).rolling(w, min_periods=max(5, w // 3)).min().to_numpy(np.float32)
    return out_hi, out_lo


def load_track2_env(start_hist: str = "2019-06-01", end_date: str = "2026-12-02") -> dict[str, Any]:
    t0 = time.time()
    print("[Data 1/6] Loading a_daily + a_delisted_daily (including delisted Q8 check)...")
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "turn", "qfq_factor"]
    frames = []
    prior_counts: dict[str, int] = {}
    t_cut = pd.Timestamp(start_hist)
    t_end = pd.Timestamp(end_date)
    for p in (AD_PARQ, DELIST_PARQ):
        pf = pq.ParquetFile(p)
        for b in pf.iter_batches(batch_size=500_000, columns=cols):
            df = b.to_pandas()
            m_tk = df["ticker"].map(is_valid_a_ticker)
            df = df[m_tk]
            if df.empty:
                continue
            pre = df[df["date"] < t_cut]
            if not pre.empty:
                vc = pre["ticker"].value_counts()
                for k, v in vc.items():
                    prior_counts[k] = prior_counts.get(k, 0) + int(v)
            sub = df[(df["date"] >= t_cut) & (df["date"] <= t_end)]
            if not sub.empty:
                frames.append(sub)
    raw = pd.concat(frames, ignore_index=True)
    raw["dt"] = raw["date"].dt.strftime("%Y-%m-%d")
    raw = raw.sort_values(["dt", "ticker"]).drop_duplicates(["dt", "ticker"], keep="last").reset_index(drop=True)

    dates = np.array(sorted(raw["dt"].unique()), dtype=str)
    tickers = np.array(sorted(raw["ticker"].unique()), dtype=str)
    codes = np.array([t[:6] for t in tickers], dtype=str)
    T, N = len(dates), len(tickers)
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2j = {str(t): j for j, t in enumerate(tickers)}
    print(f"    Matrix shape: T={T} ({dates[0]}..{dates[-1]}), N={N}")

    ti_idx = raw["dt"].map(d2i).to_numpy(np.int32)
    tj_idx = raw["ticker"].map(t2j).to_numpy(np.int32)

    open_raw = np.full((T, N), np.nan, dtype=np.float32)
    high_raw = np.full((T, N), np.nan, dtype=np.float32)
    low_raw = np.full((T, N), np.nan, dtype=np.float32)
    close_raw = np.full((T, N), np.nan, dtype=np.float32)
    adj_open = np.full((T, N), np.nan, dtype=np.float32)
    adj_high = np.full((T, N), np.nan, dtype=np.float32)
    adj_low = np.full((T, N), np.nan, dtype=np.float32)
    adj_close = np.full((T, N), np.nan, dtype=np.float32)
    volume = np.zeros((T, N), dtype=np.float32)
    amount = np.zeros((T, N), dtype=np.float32)
    turn = np.full((T, N), np.nan, dtype=np.float32)

    qfq = np.where(raw["qfq_factor"].to_numpy(np.float64) > 0, raw["qfq_factor"].to_numpy(np.float64), 1.0)
    o_v = raw["open"].to_numpy(np.float64)
    h_v = raw["high"].to_numpy(np.float64)
    l_v = raw["low"].to_numpy(np.float64)
    c_v = raw["close"].to_numpy(np.float64)
    ac_v = raw["adj_close"].to_numpy(np.float64)

    open_raw[ti_idx, tj_idx] = o_v.astype(np.float32)
    high_raw[ti_idx, tj_idx] = h_v.astype(np.float32)
    low_raw[ti_idx, tj_idx] = l_v.astype(np.float32)
    close_raw[ti_idx, tj_idx] = c_v.astype(np.float32)
    adj_open[ti_idx, tj_idx] = (o_v / qfq).astype(np.float32)
    adj_high[ti_idx, tj_idx] = (h_v / qfq).astype(np.float32)
    adj_low[ti_idx, tj_idx] = (l_v / qfq).astype(np.float32)
    adj_close[ti_idx, tj_idx] = np.where(np.isfinite(ac_v) & (ac_v > 0), ac_v, c_v / qfq).astype(np.float32)
    volume[ti_idx, tj_idx] = np.nan_to_num(raw["volume"].to_numpy(np.float32), nan=0.0)
    amount[ti_idx, tj_idx] = np.nan_to_num(raw["amount"].to_numpy(np.float32), nan=0.0)
    turn[ti_idx, tj_idx] = raw["turn"].to_numpy(np.float32)
    del raw

    has_trade = (volume > 0) & (amount > 0) & np.isfinite(adj_open) & np.isfinite(adj_close) & (adj_close > 0) & (close_raw > 0)
    days_listed = np.zeros((T, N), dtype=np.int32)
    for j, tk in enumerate(tickers):
        base = prior_counts.get(str(tk), 0)
        days_listed[:, j] = base + np.cumsum((close_raw[:, j] > 0).astype(np.int32))
    # Also mark traded cumsum fallback if needed; prior_counts covers pre-2019-06 history

    print("[Data 2/6] Loading PIT isST, float_mv_yi, CSI300, and price limits...")
    is_st = np.zeros((T, N), dtype=bool)
    float_mv_yi = np.full((T, N), np.nan, dtype=np.float32)
    val_df = pd.read_parquet(VAL_PARQ, columns=["date", "ticker", "isST", "float_mv_yi"])
    val_df = val_df[(val_df["date"] >= start_hist) & (val_df["date"] <= end_date)]
    val_df = val_df[val_df["ticker"].isin(t2j) & val_df["date"].isin(d2i)]
    vi = val_df["date"].map(d2i).to_numpy(np.int32)
    vj = val_df["ticker"].map(t2j).to_numpy(np.int32)
    is_st[vi, vj] = val_df["isST"].fillna(0).astype(int).to_numpy(bool)
    float_mv_yi[vi, vj] = val_df["float_mv_yi"].to_numpy(np.float32)
    last_val_dt = str(val_df["date"].max())
    del val_df
    # Forward-fill float_mv_yi & is_st ONLY for trailing days after last_val_dt (2026-11-27..2026-12-02)
    i_val_end = d2i.get(last_val_dt, T - 1)
    st_set = set()
    if ST_JSON.exists():
        st_obj = json.loads(ST_JSON.read_text(encoding="utf-8"))
        st_set = {str(x)[-6:].zfill(6) for x in st_obj.get("codes", [])}
    for ti in range(i_val_end + 1, T):
        is_st[ti] = is_st[i_val_end] | np.array([c in st_set for c in codes], dtype=bool)
        ratio = np.where((close_raw[i_val_end] > 0) & (close_raw[ti] > 0), close_raw[ti] / close_raw[i_val_end], 1.0)
        float_mv_yi[ti] = float_mv_yi[i_val_end] * ratio
    # Back/forward fill internal NaNs in float_mv_yi safely via pd.DataFrame ffill (causal!)
    float_mv_yi = pd.DataFrame(np.where(float_mv_yi > 0, float_mv_yi, np.nan)).ffill().to_numpy(np.float32)

    is_20cm_stk = np.array([c[:3] in ("300", "301", "688", "689") for c in codes], dtype=bool)
    is_10cm_stk = ~is_20cm_stk
    i_cyb20 = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_st10 = int(np.searchsorted(dates, "2026-07-06", side="left"))
    board_20 = np.zeros((T, N), dtype=bool)
    board_20[:, [c[:3] in ("688", "689") for c in codes]] = True
    board_20[i_cyb20:, [c[:3] in ("300", "301") for c in codes]] = True

    lim_mat = np.full((T, N), 0.10, dtype=np.float32)
    lim_mat[board_20] = 0.20
    st5 = is_st & (~board_20)
    st5[i_st10:, :] = False
    lim_mat[st5] = 0.05

    ac_ff = pd.DataFrame(np.where(has_trade, adj_close, np.nan)).ffill().to_numpy(np.float32)
    pac = np.vstack([np.full((1, N), np.nan, np.float32), ac_ff[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = np.where(has_trade & (pac > 0), adj_close / pac - 1.0, np.nan).astype(np.float32)
        op_ret = np.where(has_trade & (pac > 0), adj_open / pac - 1.0, np.nan).astype(np.float32)
        hi_ret = np.where(has_trade & (pac > 0), adj_high / pac - 1.0, np.nan).astype(np.float32)
    zt_exact = has_trade & np.isfinite(r1) & (r1 >= lim_mat - 0.003)
    dt_exact = has_trade & np.isfinite(r1) & (r1 <= -lim_mat + 0.003)
    zt_touch = has_trade & np.isfinite(hi_ret) & (hi_ret >= lim_mat - 0.003)
    one_zt = has_trade & (np.abs(adj_high - adj_low) <= np.maximum(adj_high * 1e-4, 1e-4)) & (op_ret >= lim_mat - 0.003)
    one_dt = has_trade & (np.abs(adj_high - adj_low) <= np.maximum(adj_high * 1e-4, 1e-4)) & (op_ret <= -lim_mat + 0.003)
    sellable_close = has_trade & (~dt_exact) & (~one_dt)

    # CSI 300 benchmark
    dmp = pd.read_parquet(DMP_PARQ, columns=["date", "csi300_close"])
    c300_map = dict(zip(dmp["date"].astype(str).str[:10], dmp["csi300_close"].astype(float)))
    ik = json.loads(RD049_IDX.read_text(encoding="utf-8"))["sh000300"]
    for k, v in ik.items():
        c300_map[k] = float(v)
    csi300 = np.array([c300_map.get(str(d), np.nan) for d in dates], dtype=np.float64)
    assert np.isfinite(csi300).all(), "Missing CSI300 dates!"

    print(f"[Data 3/6] Computing technical, breakout, and chip matrices ({time.time()-t0:.1f}s)...")
    ma5 = roll_mean_2d(ac_ff, 5, 3)
    ma20 = roll_mean_2d(ac_ff, 20, 10)
    ma60 = roll_mean_2d(ac_ff, 60, 30)
    pre_hi20, _ = roll_max_min_pre(np.where(has_trade, adj_high, np.nan), np.where(has_trade, adj_low, np.nan), 20)
    pre_hi60, _ = roll_max_min_pre(np.where(has_trade, adj_high, np.nan), np.where(has_trade, adj_low, np.nan), 60)
    pre_hi120, _ = roll_max_min_pre(np.where(has_trade, adj_high, np.nan), np.where(has_trade, adj_low, np.nan), 120)
    hi180_inc = pd.DataFrame(np.where(has_trade, adj_high, np.nan)).rolling(180, min_periods=40).max().to_numpy(np.float32)
    lo180_inc = pd.DataFrame(np.where(has_trade, adj_low, np.nan)).rolling(180, min_periods=40).min().to_numpy(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos180 = np.where(hi180_inc > lo180_inc, (ac_ff - lo180_inc) / np.maximum(hi180_inc - lo180_inc, 1e-6), np.nan).astype(np.float32)

    amt_nan = np.where(has_trade, amount, np.nan)
    vol_nan = np.where(has_trade, volume, np.nan)
    amt20_pre = pd.DataFrame(amt_nan).shift(1).rolling(20, min_periods=5).mean().to_numpy(np.float32)
    vol20_pre = pd.DataFrame(vol_nan).shift(1).rolling(20, min_periods=5).mean().to_numpy(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        amtr20 = np.where(has_trade & (amt20_pre > 0), amount / amt20_pre, np.nan).astype(np.float32)
        volr20 = np.where(has_trade & (vol20_pre > 0), volume / vol20_pre, np.nan).astype(np.float32)
    amt20_yi = (amt20_pre / 1e8).astype(np.float32)

    rng = adj_high - adj_low
    with np.errstate(divide="ignore", invalid="ignore"):
        clv = np.where(has_trade & (rng > 1e-6), (adj_close - adj_low) / rng, np.where(zt_exact, 1.0, np.where(dt_exact, 0.0, 0.5))).astype(np.float32)
        upsh1 = np.where(has_trade & (rng > 1e-6), (adj_high - np.maximum(adj_open, adj_close)) / rng, 0.0).astype(np.float32)

    ac_df = pd.DataFrame(ac_ff)
    r5 = (ac_df / ac_df.shift(5) - 1.0).to_numpy(np.float32)
    r20 = (ac_df / ac_df.shift(20) - 1.0).to_numpy(np.float32)
    r60 = (ac_df / ac_df.shift(60) - 1.0).to_numpy(np.float32)
    r5_pre = np.vstack([np.full((1, N), np.nan, np.float32), r5[:-1]])
    r20_pre = np.vstack([np.full((1, N), np.nan, np.float32), r20[:-1]])
    zt_cnt_60 = roll_sum_2d(zt_exact.astype(np.float32), 60)

    # Serious anomaly 10d +100% headroom vs CSI300 (strictly PIT)
    hr10_pit = np.full((T, N), np.nan, dtype=np.float32)
    for k in range(1, 11):
        c_k = np.vstack([np.full((k, N), np.nan, np.float32), ac_ff[:-k]])
        i_ratio = np.concatenate([np.full(k, np.nan), csi300[k:] / csi300[:-k]])[:, None]
        lim_px = c_k * (2.0 + (i_ratio - 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            hr_k = lim_px / np.maximum(ac_ff, 1e-6) - 1.0
        hr10_pit = np.fmin(hr10_pit, hr_k.astype(np.float32))

    print(f"[Data 4/6] Mapping SW2 industries & KPL hot plates ({time.time()-t0:.1f}s)...")
    c_dates = np.load(CDIR / "dates.npy", allow_pickle=True).astype(str)
    c_tks = np.load(CDIR / "tickers.npy", allow_pickle=True).astype(str)
    c_sw2 = np.load(CDIR / "sw2.npy", mmap_mode="r")
    sw_vocab = json.loads(SW_VOCAB_JSON.read_text(encoding="utf-8"))
    sw_unk2 = int(sw_vocab["unk2"])
    c_d2i = {str(d): i for i, d in enumerate(c_dates)}
    c_t2j = {str(t): j for j, t in enumerate(c_tks)}
    col_map = np.array([c_t2j.get(str(t), -1) for t in tickers], dtype=np.int32)
    sw2 = np.full((T, N), -1, dtype=np.int32)
    valid_col = col_map >= 0
    last_ci = len(c_dates) - 1
    for ti, dt in enumerate(dates):
        ci = c_d2i.get(str(dt), last_ci if str(dt) > str(c_dates[-1]) else -1)
        if ci >= 0:
            sw2[ti, valid_col] = c_sw2[ci, col_map[valid_col]]
    del c_sw2

    # SW2 cross-sectional axes (Axis 1: sector strength, Axis 2: intra-sector lead)
    sw2_r20 = np.full((T, N), np.nan, dtype=np.float32)
    sw2_r5 = np.full((T, N), np.nan, dtype=np.float32)
    sw2_rk20 = np.full((T, N), np.nan, dtype=np.float32)
    sw2_zt_peers = np.zeros((T, N), dtype=np.int16)
    sw2_big_peers = np.zeros((T, N), dtype=np.int16)
    intra_sw2_r20_pct = np.full((T, N), np.nan, dtype=np.float32)
    intra_sw2_r5_pct = np.full((T, N), np.nan, dtype=np.float32)
    sw2_amt_share = np.full((T, N), np.nan, dtype=np.float32)

    # First pass: compute per-(ti, sw2_id) amt_share to get 60d z-score
    K2 = len(sw_vocab["sw2"])
    sw2_day_share = np.full((T, K2), np.nan, dtype=np.float32)
    valid_base = has_trade & (~is_st) & (days_listed >= 20)
    for ti in range(T):
        vb = valid_base[ti]
        g = sw2[ti]
        ok = vb & (g >= 0) & (g < K2) & (g != sw_unk2)
        if not ok.any():
            continue
        tot_amt = float(amount[ti, vb].sum())
        if tot_amt <= 0:
            continue
        g_ok = g[ok]
        amt_ok = amount[ti, ok]
        r20_ok = r20[ti, ok]
        r5_ok = r5[ti, ok]
        zt_ok = zt_exact[ti, ok].astype(np.int32)
        big_ok = (r1[ti, ok] >= 0.05).astype(np.int32)
        idx_ok = np.flatnonzero(ok)

        sec_r20_map = {}
        for gid in np.unique(g_ok):
            mg = g_ok == gid
            cnt = int(mg.sum())
            sw2_day_share[ti, gid] = float(amt_ok[mg].sum() / tot_amt)
            if cnt < 3:
                continue
            js = idx_ok[mg]
            r20_g = r20_ok[mg]
            r5_g = r5_ok[mg]
            m20 = float(np.nanmean(r20_g)) if np.isfinite(r20_g).any() else np.nan
            m5 = float(np.nanmean(r5_g)) if np.isfinite(r5_g).any() else np.nan
            sw2_r20[ti, js] = m20
            sw2_r5[ti, js] = m5
            if np.isfinite(m20):
                sec_r20_map[int(gid)] = m20
            zt_sum = int(zt_ok[mg].sum())
            big_sum = int(big_ok[mg].sum())
            sw2_zt_peers[ti, js] = (zt_sum - zt_ok[mg]).astype(np.int16)
            sw2_big_peers[ti, js] = (big_sum - big_ok[mg]).astype(np.int16)
            fin20 = np.isfinite(r20_g)
            if fin20.sum() >= 3:
                rk = (rankdata(r20_g[fin20], method="average") - 0.5) / float(fin20.sum())
                intra_sw2_r20_pct[ti, js[fin20]] = rk.astype(np.float32)
            fin5 = np.isfinite(r5_g)
            if fin5.sum() >= 3:
                rk5 = (rankdata(r5_g[fin5], method="average") - 0.5) / float(fin5.sum())
                intra_sw2_r5_pct[ti, js[fin5]] = rk5.astype(np.float32)
        if sec_r20_map:
            sorted_g = sorted(sec_r20_map.items(), key=lambda kv: -kv[1])
            rk_map = {gid: i + 1 for i, (gid, _) in enumerate(sorted_g)}
            for j in idx_ok:
                gid = int(sw2[ti, j])
                if gid in rk_map:
                    sw2_rk20[ti, j] = rk_map[gid]
    # SW2 amt share 60d Z-score
    df_sh = pd.DataFrame(sw2_day_share)
    sh_z = ((df_sh - df_sh.shift(1).rolling(60, min_periods=20).mean()) / df_sh.shift(1).rolling(60, min_periods=20).std().clip(lower=1e-6)).to_numpy(np.float32)
    sw2_amt_share_z60 = np.full((T, N), np.nan, dtype=np.float32)
    for ti in range(T):
        g = sw2[ti]
        ok = (g >= 0) & (g < K2)
        sw2_amt_share_z60[ti, ok] = sh_z[ti, g[ok]]

    # KPL plates
    kpl_best_rank = np.full((T, N), 999, dtype=np.int16)
    kpl_plate_cnt = np.zeros((T, N), dtype=np.int16)
    c6_to_js: dict[str, list[int]] = {}
    for j, c6 in enumerate(codes):
        c6_to_js.setdefault(str(c6), []).append(j)
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            ti = d2i.get(obj["date"])
            if ti is None:
                continue
            rank_idx = 0
            for pl in obj.get("plates", []):
                pname = str(pl.get("plate", ""))
                if pname in KPL_SKIP_PLATES:
                    continue
                rank_idx += 1
                for stk in pl.get("stocks", []):
                    c6 = str(stk[0]).zfill(6)
                    for j in c6_to_js.get(c6, ()):
                        kpl_plate_cnt[ti, j] += 1
                        if rank_idx < kpl_best_rank[ti, j]:
                            kpl_best_rank[ti, j] = rank_idx

    print(f"[Data 5/6] Loading PIT top10 lockup, poison-pill notices, margin, and fund holdings ({time.time()-t0:.1f}s)...")
    lock_top10 = np.full((T, N), 38.0, dtype=np.float32)
    if TOP10_JSON.exists():
        holders = json.loads(TOP10_JSON.read_text(encoding="utf-8"))
        for c6, recs in holders.items():
            js = c6_to_js.get(str(c6).zfill(6))
            if not js or not recs:
                continue
            valid_recs = sorted([(str(r[0])[:10], str(r[1])[:10], float(r[2])) for r in recs if len(r) >= 3], key=lambda x: (x[0], x[1]))
            if not valid_recs:
                continue
            p_dates = [r[0] for r in valid_recs]
            r_vals = [r[2] for r in valid_recs]
            # Running max by report_date among pub_date <= dt
            ptr = 0
            cur_lock = np.nan
            best_rep = ""
            for ti, dt in enumerate(dates):
                dt_s = str(dt)
                while ptr < len(valid_recs) and p_dates[ptr] <= dt_s:
                    if valid_recs[ptr][1] >= best_rep:
                        best_rep = valid_recs[ptr][1]
                        cur_lock = r_vals[ptr]
                    ptr += 1
                if np.isfinite(cur_lock):
                    for j in js:
                        lock_top10[ti, j] = cur_lock
    real_free_mcap = (float_mv_yi * (1.0 - np.clip(lock_top10, 0.0, 95.0) / 100.0)).astype(np.float32)

    # Poison-pill (90d) & regulatory notices (10d) strictly <= T+1 09:25
    has_tox_90d = np.zeros((T, N), dtype=bool)
    has_reg_10d = np.zeros((T, N), dtype=bool)
    tox_df = pd.read_parquet(TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
    tox_df["c6"] = tox_df["sec_code"].astype(str).str.zfill(6)
    titles = tox_df["title"].astype(str)
    tox_df["is_tox"] = titles.str.contains(TOX_STRICT_RE, regex=True)
    tox_df["is_reg"] = titles.apply(lambda s: any(k in s for k in REG_INC) and not any(k in s for k in REG_EXC))
    tox_df = tox_df[tox_df["is_tox"] | tox_df["is_reg"]].copy()
    tox_df["p_dt"] = pd.to_datetime(tox_df["pub_datetime_cst"], errors="coerce")
    tox_df = tox_df.dropna(subset=["p_dt"])
    date_ts_vis = pd.to_datetime(dates) + pd.Timedelta(days=1, hours=9, minutes=25)
    date_ts = pd.to_datetime(dates)
    for c6, grp in tox_df.groupby("c6"):
        js = c6_to_js.get(str(c6))
        if not js:
            continue
        for row_t in grp.itertuples(index=False):
            pt = row_t.p_dt
            vis_start = np.searchsorted(date_ts_vis, pt, side="left")
            if row_t.is_tox:
                vis_end = np.searchsorted(date_ts, pt + pd.Timedelta(days=90), side="right")
                if vis_start < vis_end:
                    for j in js:
                        has_tox_90d[vis_start:vis_end, j] = True
            if row_t.is_reg:
                vis_end = np.searchsorted(date_ts, pt + pd.Timedelta(days=10), side="right")
                if vis_start < vis_end:
                    for j in js:
                        has_reg_10d[vis_start:vis_end, j] = True
    has_tox_reg = has_tox_90d | has_reg_10d
    del tox_df

    # Margin PIT
    margin_rzjme_ratio = np.full((T, N), np.nan, dtype=np.float32)
    mdf = pd.read_parquet(MARGIN_PARQ, columns=["date", "pit_avail_date", "code", "rzjme"])
    mdf["c6"] = mdf["code"].astype(str).str.zfill(6)
    mdf = mdf[(mdf["pit_avail_date"] >= start_hist) & (mdf["pit_avail_date"] <= end_date)]
    # Align on trade date where pit_avail_date <= T+1? Strictly pit_avail_date <= T!
    mdf = mdf[mdf["pit_avail_date"].isin(d2i)]
    mi = mdf["pit_avail_date"].map(d2i).to_numpy(np.int32)
    # Map code -> first matching j
    c6_first_j = {c6: js[0] for c6, js in c6_to_js.items()}
    mdf["j"] = mdf["c6"].map(c6_first_j)
    mdf = mdf.dropna(subset=["j"])
    mi = mdf["pit_avail_date"].map(d2i).to_numpy(np.int32)
    mj = mdf["j"].to_numpy(np.int32)
    rz_vals = mdf["rzjme"].to_numpy(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        margin_rzjme_ratio[mi, mj] = np.where(amount[mi, mj] > 0, rz_vals / amount[mi, mj], np.nan)
    del mdf

    # Fund holdings PIT (quarterly, forward-filled from pit_avail_date)
    fund_hold_pct = np.full((T, N), np.nan, dtype=np.float32)
    fund_cnt_qoq = np.full((T, N), np.nan, dtype=np.float32)
    fdf = pd.read_parquet(FUND_PARQ, columns=["code", "report_date", "pit_avail_date", "hold_pct_float", "fund_cnt_qoq"])
    fdf["c6"] = fdf["code"].astype(str).str.zfill(6)
    fdf = fdf.sort_values(["c6", "pit_avail_date", "report_date"])
    for c6, grp in fdf.groupby("c6"):
        js = c6_to_js.get(str(c6))
        if not js:
            continue
        pds = grp["pit_avail_date"].astype(str).str[:10].tolist()
        hp = grp["hold_pct_float"].to_numpy(np.float32)
        fq = grp["fund_cnt_qoq"].to_numpy(np.float32)
        for idx_r in range(len(pds)):
            ti_s = int(np.searchsorted(dates, pds[idx_r], side="left"))
            if ti_s < T:
                for j in js:
                    fund_hold_pct[ti_s:, j] = hp[idx_r]
                    fund_cnt_qoq[ti_s:, j] = fq[idx_r]
    del fdf

    print(f"[Data 6/6] Computing market-level relay ecology & regime series ({time.time()-t0:.1f}s)...")
    mkt_zt10_cnt = np.sum(valid_base & is_10cm_stk[None, :] & zt_exact, axis=1).astype(np.int32)
    mkt_zt20_cnt = np.sum(valid_base & is_20cm_stk[None, :] & zt_exact, axis=1).astype(np.int32)
    mkt_nuke_cnt = np.sum(valid_base & dt_exact, axis=1).astype(np.int32)
    mkt_up_ratio = np.array([
        float(np.mean(r1[ti, valid_base[ti]] > 0)) if valid_base[ti].any() else np.nan for ti in range(T)
    ], dtype=np.float32)
    mkt_tot_amt = np.sum(np.where(valid_base, amount, 0.0), axis=1).astype(np.float64) / 1e8
    mkt_amt20_pre = pd.Series(mkt_tot_amt).shift(1).rolling(20, min_periods=5).mean().to_numpy(np.float64)
    mkt_amtr20 = (mkt_tot_amt / np.maximum(mkt_amt20_pre, 1e-6)).astype(np.float32)
    touched_cnt = np.sum(valid_base & zt_touch, axis=1).astype(np.float32)
    sealed_cnt = np.sum(valid_base & zt_exact, axis=1).astype(np.float32)
    mkt_broken_rate = np.where(touched_cnt > 0, (touched_cnt - sealed_cnt) / touched_cnt, 0.0).astype(np.float32)
    # Yesterday's limit-up premium today (mean r1[t] of stocks that were zt_exact at t-1)
    mkt_zt_prem = np.full(T, np.nan, dtype=np.float32)
    for ti in range(1, T):
        prev_zt = valid_base[ti - 1] & zt_exact[ti - 1] & has_trade[ti] & np.isfinite(r1[ti])
        if prev_zt.sum() >= 3:
            mkt_zt_prem[ti] = float(np.mean(r1[ti, prev_zt]))

    csi300_r5 = pd.Series(csi300).pct_change(5).to_numpy(np.float32)
    csi300_r60 = pd.Series(csi300).pct_change(60).to_numpy(np.float32)

    return {
        "dates": dates, "d2i": d2i, "tickers": tickers, "codes": codes, "T": T, "N": N,
        "open_raw": open_raw, "high_raw": high_raw, "low_raw": low_raw, "close_raw": close_raw,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "ac_ff": ac_ff, "pac": pac, "volume": volume, "amount": amount, "turn": turn,
        "has_trade": has_trade, "days_listed": days_listed, "is_st": is_st,
        "is_20cm": is_20cm_stk, "is_10cm": is_10cm_stk, "lim_mat": lim_mat,
        "r1": r1, "op_ret": op_ret, "hi_ret": hi_ret,
        "zt_exact": zt_exact, "dt_exact": dt_exact, "zt_touch": zt_touch,
        "one_zt": one_zt, "one_dt": one_dt, "sellable_close": sellable_close,
        "ma5": ma5, "ma20": ma20, "ma60": ma60,
        "pre_hi20": pre_hi20, "pre_hi60": pre_hi60, "pre_hi120": pre_hi120, "pos180": pos180,
        "amtr20": amtr20, "volr20": volr20, "amt20_yi": amt20_yi,
        "clv": clv, "upsh1": upsh1, "r5": r5, "r20": r20, "r60": r60,
        "r5_pre": r5_pre, "r20_pre": r20_pre, "zt_cnt_60": zt_cnt_60, "hr10_pit": hr10_pit,
        "float_mv_yi": float_mv_yi, "real_free_mcap": real_free_mcap,
        "sw2": sw2, "sw2_r20": sw2_r20, "sw2_r5": sw2_r5, "sw2_rk20": sw2_rk20,
        "sw2_amt_share_z60": sw2_amt_share_z60, "sw2_zt_peers": sw2_zt_peers, "sw2_big_peers": sw2_big_peers,
        "intra_sw2_r20_pct": intra_sw2_r20_pct, "intra_sw2_r5_pct": intra_sw2_r5_pct,
        "kpl_best_rank": kpl_best_rank, "kpl_plate_cnt": kpl_plate_cnt,
        "has_tox_reg": has_tox_reg, "has_tox_90d": has_tox_90d, "has_reg_10d": has_reg_10d,
        "margin_rzjme_ratio": margin_rzjme_ratio,
        "fund_hold_pct": fund_hold_pct, "fund_cnt_qoq": fund_cnt_qoq,
        "csi300": csi300, "csi300_r5": csi300_r5, "csi300_r60": csi300_r60,
        "mkt_zt10_cnt": mkt_zt10_cnt, "mkt_zt20_cnt": mkt_zt20_cnt, "mkt_nuke_cnt": mkt_nuke_cnt,
        "mkt_up_ratio": mkt_up_ratio, "mkt_amtr20": mkt_amtr20,
        "mkt_broken_rate": mkt_broken_rate, "mkt_zt_prem": mkt_zt_prem,
    }

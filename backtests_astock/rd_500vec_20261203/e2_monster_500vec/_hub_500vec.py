#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_hub_500vec.py — Clean Strictly PIT Hot-Source Data Hub for E2 Monster 500+ Vector R&D.
- Warmup from 2017-06-01 (ensures 3Y+ history for RD051 self-pattern memory & V3.3 dsh120/pos180/pos750 on 2020-08-24).
- Modern evaluation window: 2020-08-24 .. 2026-12-01.
- ZERO yfinance (D12). ZERO references to deleted inst_beta_20261127 / inst_beta_v4_refinery.
- Supports `end_cutoff` for end-to-end 2024-12-31 physical truncation verification.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
WORK_DIR = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
CACHE_DIR = WORK_DIR / "_cache"

AD_PARQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA / "a_valuation_isst_pit_2015_2026.parquet"
ST_UNIV_JSON = DATA / "st_universe.json"
SW_CLEAN_PARQ = DATA / "v3_deps/sw_2021_pit_clean.parquet"
SW_CODE_XLS = SIM / "backtest/2026-10-08-sector/sw_code.xls"
SW_STOCK_XLS = SIM / "backtest/2026-10-08-sector/sw_stock.xls"
DMP_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
IDX_5Y_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

WARMUP_START = "2017-06-01"
MODERN_START = "2020-08-24"
MODERN_END = "2026-12-01"


def classify_board_id(ticker: str) -> int:
    c = ticker[:6]
    if c.startswith(("688", "689")):
        return 3
    if c.startswith(("300", "301")):
        return 2
    if c.startswith(("600", "601", "603", "605", "000", "001", "002", "003", "004", "302")):
        return 1
    return 0


def round2_arr(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 100.0 + 0.5 + 1e-9) / 100.0


def rolling_max(arr: np.ndarray, w: int, min_p: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=min_p).max().to_numpy(dtype=np.float32)


def rolling_min(arr: np.ndarray, w: int, min_p: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=min_p).min().to_numpy(dtype=np.float32)


def rolling_mean(arr: np.ndarray, w: int, min_p: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=min_p).mean().to_numpy(dtype=np.float32)


def compute_streaks(is_zt: np.ndarray, is_ow_zt: np.ndarray, has_trade: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T, N = is_zt.shape
    zt_streak = np.zeros((T, N), dtype=np.int16)
    turn_zt_streak = np.zeros((T, N), dtype=np.int16)
    prev_s = np.zeros(N, dtype=np.int16)
    prev_tz = np.zeros(N, dtype=np.int16)
    for t in range(T):
        z, ht = is_zt[t], has_trade[t]
        tz = z & (~is_ow_zt[t])
        cont = z & ht
        cur_s = np.where(cont, prev_s + 1, 0).astype(np.int16)
        cur_tz = np.where(cont, prev_tz + tz.astype(np.int16), 0).astype(np.int16)
        zt_streak[t], turn_zt_streak[t] = cur_s, cur_tz
        prev_s, prev_tz = cur_s, cur_tz
    return zt_streak, turn_zt_streak


def _load_sw2_pit_matrix(dates: np.ndarray, codes: np.ndarray, end_cutoff: str) -> tuple[np.ndarray, list[str], int]:
    """Build strictly PIT (T, N) SW2 industry index matrix from sw_2021_pit_clean + sw_code.xls."""
    T, N = len(dates), len(codes)
    c2j = {str(c): j for j, c in enumerate(codes)}

    # Load sw_code mapping (industry_code -> sw2 name)
    code_to_sw2: dict[str, str] = {}
    if SW_CODE_XLS.exists():
        try:
            swc = pd.read_csv(SW_CODE_XLS, sep="\t")
        except Exception:
            swc = pd.read_excel(SW_CODE_XLS)
        for r in swc.itertuples(index=False):
            ic = str(r[0]).strip().zfill(6)
            nm2 = str(r[2]).strip() if pd.notna(r[2]) else ""
            if nm2 and nm2 != "nan":
                code_to_sw2[ic] = nm2

    sw = pd.read_parquet(SW_CLEAN_PARQ, columns=["code", "industry_code", "sw2", "start_date", "end_date"])
    sw["c6"] = sw["code"].astype(str).str[:6].str.zfill(6)
    sw["sw2_eff"] = sw["sw2"].where(sw["sw2"].notna() & (sw["sw2"].astype(str) != "None"), sw["industry_code"].astype(str).str.zfill(6).map(code_to_sw2))
    sw = sw[sw["c6"].isin(c2j) & sw["sw2_eff"].notna()].copy()
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw = sw[sw["sd"] <= end_cutoff].sort_values(["c6", "sd"]).reset_index(drop=True)

    sw2_vocab = sorted(set(sw["sw2_eff"].astype(str)) | {"未知"})
    sw2_to_id = {nm: i for i, nm in enumerate(sw2_vocab)}
    unk2 = sw2_to_id["未知"]
    sw2_mat = np.full((T, N), unk2, dtype=np.int16)

    for c6, grp in sw.groupby("c6", sort=False):
        j = c2j[str(c6)]
        for r in grp.itertuples(index=False):
            i0 = int(np.searchsorted(dates, r.sd, side="left"))
            i1 = int(np.searchsorted(dates, min(r.ed, end_cutoff), side="right"))
            if i1 > i0:
                sw2_mat[i0:i1, j] = sw2_to_id[str(r.sw2_eff)]
    return sw2_mat, sw2_vocab, unk2


def build_sw2_panel(d: dict[str, Any]) -> dict[str, np.ndarray]:
    T, N = d["T"], d["N"]
    sw2, sw2_names, unk2 = d["sw2"], d["sw2_names"], int(d["unk2"])
    S = len(sw2_names)
    non_st = d["has_trade"] & (~d["is_st"]) & (d["days_listed"] >= 6) & np.isfinite(d["ret1"])
    ret1 = np.where(non_st, d["ret1"], 0.0)
    is_zt = d["is_zt"] & non_st

    sw2_n = np.zeros((T, S), dtype=np.int32)
    sw2_zt = np.zeros((T, S), dtype=np.int32)
    sw2_ew = np.zeros((T, S), dtype=np.float32)
    sw2_amt = np.zeros((T, S), dtype=np.float32)

    for s in range(S):
        if s == unk2:
            continue
        m = non_st & (sw2 == s)
        cnt = np.sum(m, axis=1)
        sw2_n[:, s] = cnt
        sw2_zt[:, s] = np.sum(is_zt & (sw2 == s), axis=1)
        sw2_amt[:, s] = np.sum(np.where(m, d["amt"], 0.0), axis=1) / 1e8
        sum_r = np.sum(np.where(m, ret1, 0.0), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sw2_ew[:, s] = np.where(cnt > 0, sum_r / np.maximum(cnt, 1), 0.0)

    sw2_idx = np.cumprod(1.0 + sw2_ew.astype(np.float64), axis=0)
    def pct_chg(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float32)
        out[k:] = (arr[k:] / np.maximum(arr[:-k], 1e-6) - 1.0).astype(np.float32)
        return out

    sw2_r3, sw2_r5, sw2_r20 = pct_chg(sw2_idx, 3), pct_chg(sw2_idx, 5), pct_chg(sw2_idx, 20)
    sw2_pk120 = pd.DataFrame(sw2_idx).rolling(120, min_periods=20).max().to_numpy(dtype=np.float64)
    sw2_dd120 = (sw2_idx / np.maximum(sw2_pk120, 1e-6) - 1.0).astype(np.float32)
    sw2_amt_ma20 = pd.DataFrame(sw2_amt).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    sw2_amt_spike3 = pd.DataFrame(sw2_amt).rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32) / np.maximum(sw2_amt_ma20, 0.1)
    # Institutional lead proxy inside SW2: 3d excess return minus 3d amt-adjusted crowding + amt surge when low dd120
    sw2_zt5 = pd.DataFrame(sw2_zt).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)

    valid_s = np.ones(S, dtype=bool)
    if 0 <= unk2 < S:
        valid_s[unk2] = False
    sw2_rank_r20 = np.full((T, S), 999, dtype=np.int16)
    sw2_rank_r5 = np.full((T, S), 999, dtype=np.int16)
    for t in range(T):
        idx_s = np.flatnonzero(valid_s & (sw2_n[t] >= 3))
        if len(idx_s) == 0:
            continue
        sw2_rank_r20[t, idx_s[np.argsort(-sw2_r20[t, idx_s], kind="mergesort")]] = np.arange(1, len(idx_s) + 1, dtype=np.int16)
        sw2_rank_r5[t, idx_s[np.argsort(-sw2_r5[t, idx_s], kind="mergesort")]] = np.arange(1, len(idx_s) + 1, dtype=np.int16)

    return {
        "sw2_n": sw2_n, "sw2_zt": sw2_zt, "sw2_ew": sw2_ew,
        "sw2_r3": sw2_r3, "sw2_r5": sw2_r5, "sw2_r20": sw2_r20,
        "sw2_dd120": sw2_dd120, "sw2_zt5": sw2_zt5,
        "sw2_amt_spike3": sw2_amt_spike3,
        "sw2_rank_r20": sw2_rank_r20, "sw2_rank_r5": sw2_rank_r5,
    }


def load_price_hub(end_cutoff: str = "2026-12-02") -> dict[str, Any]:
    """Load strictly PIT price, volume, ZT/DT, SW2 & market state matrices up to `end_cutoff`."""
    t0 = time.time()
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    flt = ds.field("date") <= pd.Timestamp(end_cutoff)
    ad = ds.dataset(AD_PARQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
    dl = ds.dataset(DELIST_PARQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
    full = pd.concat([ad, dl], ignore_index=True)
    del ad, dl

    full["board_id"] = [classify_board_id(t) for t in full["ticker"].to_numpy()]
    full = full[full["board_id"] > 0].copy()
    full = full.sort_values(["ticker", "date"], kind="mergesort").drop_duplicates(["ticker", "date"], keep="first").reset_index(drop=True)
    full["days_listed"] = full.groupby("ticker").cumcount() + 1

    sub = full[(full["date"] >= pd.Timestamp(WARMUP_START)) & (full["date"] <= pd.Timestamp(end_cutoff))].copy()
    sub["date_s"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
    del full

    na_q = sub["qfq_factor"].isna() | (sub["qfq_factor"] <= 0)
    if na_q.any():
        sub.loc[na_q, "qfq_factor"] = 1.0
        sub.loc[na_q, "adj_close"] = sub.loc[na_q, "close"]

    dates = np.array(sorted(sub["date_s"].unique()), dtype=str)
    tickers = np.array(sorted(sub["ticker"].unique()), dtype=str)
    codes = np.array([t[:6] for t in tickers], dtype=str)
    T, N = len(dates), len(tickers)
    d2i = {str(x): i for i, x in enumerate(dates)}
    t2j = {str(x): j for j, x in enumerate(tickers)}
    c2j = {str(x): j for j, x in enumerate(codes)}
    board_id = np.array([classify_board_id(t) for t in tickers], dtype=np.int8)

    ti = sub["date_s"].map(d2i).to_numpy(dtype=np.int32)
    tj = sub["ticker"].map(t2j).to_numpy(dtype=np.int32)

    def make_mat(val: np.ndarray, dtype=np.float32, fill=np.nan) -> np.ndarray:
        m = np.full((T, N), fill, dtype=dtype)
        m[ti, tj] = val.astype(dtype, copy=False)
        return m

    open_raw = make_mat(sub["open"].to_numpy())
    high_raw = make_mat(sub["high"].to_numpy())
    low_raw = make_mat(sub["low"].to_numpy())
    close_raw = make_mat(sub["close"].to_numpy())
    adj_close = make_mat(sub["adj_close"].to_numpy())
    qfq = make_mat(sub["qfq_factor"].to_numpy())
    vol = make_mat(sub["volume"].to_numpy(), fill=0.0)
    amt = make_mat(sub["amount"].to_numpy(), fill=0.0)
    oshare = make_mat(sub["oshare"].to_numpy())
    turn = make_mat(sub["turn"].to_numpy(), fill=np.nan)
    days_listed = make_mat(sub["days_listed"].to_numpy(), dtype=np.int32, fill=0)
    del sub

    has_trade = np.isfinite(close_raw) & (close_raw > 0) & (vol > 0) & np.isfinite(open_raw) & (open_raw > 0)
    adj_open = np.where(has_trade & (qfq > 0), open_raw / qfq, np.nan).astype(np.float32)
    adj_high = np.where(has_trade & (qfq > 0), high_raw / qfq, np.nan).astype(np.float32)
    adj_low = np.where(has_trade & (qfq > 0), low_raw / qfq, np.nan).astype(np.float32)
    adj_close_ff = pd.DataFrame(adj_close).ffill().to_numpy(dtype=np.float32)
    prev_adj_c = np.vstack([np.full((1, N), np.nan, dtype=np.float32), adj_close_ff[:-1]])
    ref_prev_c = prev_adj_c * qfq

    val = pd.read_parquet(VAL_PARQ, columns=["date", "ticker", "isST", "float_mv_yi"])
    val = val[(val["date"] >= WARMUP_START) & (val["date"] <= end_cutoff) & val["ticker"].isin(t2j)].copy()
    v_ti = val["date"].map(d2i).to_numpy()
    v_tj = val["ticker"].map(t2j).to_numpy()
    ok_v = pd.notna(v_ti) & pd.notna(v_tj)
    v_ti, v_tj = v_ti[ok_v].astype(np.int32), v_tj[ok_v].astype(np.int32)

    is_st = np.full((T, N), np.nan, dtype=np.float32)
    is_st[v_ti, v_tj] = val.loc[ok_v, "isST"].to_numpy(dtype=np.float32)
    is_st_bool = (pd.DataFrame(is_st).ffill().fillna(0.0).to_numpy() > 0.5)
    if end_cutoff > "2026-11-26" and ST_UNIV_JSON.exists():
        st_json = json.load(open(ST_UNIV_JSON, encoding="utf-8"))
        st_codes = {str(x)[-6:].zfill(6) for x in (st_json.get("codes", st_json) if isinstance(st_json, dict) else st_json)}
        st_mask_j = np.array([c in st_codes for c in codes], dtype=bool)
        post_val = dates > "2026-11-26"
        if post_val.any():
            is_st_bool[post_val, :] |= st_mask_j[None, :]

    float_mv = np.full((T, N), np.nan, dtype=np.float32)
    float_mv[v_ti, v_tj] = val.loc[ok_v, "float_mv_yi"].to_numpy(dtype=np.float32)
    est_fmv = close_raw * oshare / 1e8
    float_mv = np.where(np.isfinite(float_mv) & (float_mv > 0), float_mv, est_fmv).astype(np.float32)
    del val

    with np.errstate(divide="ignore", invalid="ignore"):
        est_turn = np.where(has_trade & (oshare > 0), vol / oshare * 100.0, np.nan)
    turn_pct = np.where(np.isfinite(turn) & (turn > 0), np.where(turn < 1.0, turn * 100.0, turn), est_turn).astype(np.float32)

    is_20_mat = (board_id[None, :] == 3) | ((board_id[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    st_lim = np.where((~is_20_mat) & (dates[:, None] < "2026-07-06"), 0.05, np.where(is_20_mat, 0.20, 0.10))
    eff_lim = np.where(is_st_bool, st_lim, np.where(is_20_mat, 0.20, 0.10)).astype(np.float32)

    zt_px = round2_arr(ref_prev_c * (1.0 + eff_lim))
    dt_px = round2_arr(ref_prev_c * (1.0 - eff_lim))
    is_zt = has_trade & np.isfinite(zt_px) & (close_raw >= zt_px - 0.005)
    touched_zt = has_trade & np.isfinite(zt_px) & (high_raw >= zt_px - 0.005)
    is_dt = has_trade & np.isfinite(dt_px) & (close_raw <= dt_px + 0.005)
    is_locked_dt = is_dt & (high_raw <= dt_px + 0.005)
    is_one_word = has_trade & (np.abs(high_raw - low_raw) <= 0.005)
    is_one_word_zt = is_zt & is_one_word

    ret1 = np.where(has_trade & (prev_adj_c > 0), adj_close / prev_adj_c - 1.0, np.nan).astype(np.float32)
    open_gap = np.where(has_trade & (prev_adj_c > 0), adj_open / prev_adj_c - 1.0, np.nan).astype(np.float32)
    zt_streak, turn_zt_streak = compute_streaks(is_zt, is_one_word_zt, has_trade)

    ma5 = rolling_mean(adj_close_ff, 5, 3)
    ma10 = rolling_mean(adj_close_ff, 10, 5)
    ma20 = rolling_mean(adj_close_ff, 20, 10)
    ma60 = rolling_mean(adj_close_ff, 60, 20)

    non_st_tr = has_trade & (~is_st_bool) & (days_listed >= 6) & np.isfinite(ret1)
    n_active = np.maximum(1, np.sum(non_st_tr, axis=1))
    mkt_ew_ret = np.sum(np.where(non_st_tr, ret1, 0.0), axis=1) / n_active
    mkt_ew_lvl = np.cumprod(1.0 + mkt_ew_ret.astype(np.float64))
    mkt_ew_ma20 = pd.Series(mkt_ew_lvl).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float64)
    mkt_ew_pk20 = pd.Series(mkt_ew_lvl).rolling(20, min_periods=5).max().to_numpy(dtype=np.float64)
    mkt_ew_r5 = (pd.Series(mkt_ew_lvl) / pd.Series(mkt_ew_lvl).shift(5) - 1.0).fillna(0.0).to_numpy(dtype=np.float64)
    mkt_ew_r10 = (pd.Series(mkt_ew_lvl) / pd.Series(mkt_ew_lvl).shift(10) - 1.0).fillna(0.0).to_numpy(dtype=np.float64)
    mkt_ew_vs_ma20 = (mkt_ew_lvl / np.maximum(mkt_ew_ma20, 1e-6) - 1.0) * 100.0
    mkt_ew_dd20 = (mkt_ew_lvl / np.maximum(mkt_ew_pk20, 1e-6) - 1.0) * 100.0

    # Market median 5d return + micro infighting stats for exact causal RD049 2D state
    ret5_mat = (adj_close_ff / np.vstack([np.full((5, N), np.nan, dtype=np.float32), adj_close_ff[:-5]]) - 1.0) * 100.0
    alla_med_r5 = np.nanmedian(np.where(non_st_tr, ret5_mat, np.nan), axis=1)
    mkt_zt_tot = np.sum(is_zt & non_st_tr, axis=1)
    mkt_dt_tot = np.sum(is_dt & non_st_tr, axis=1)
    mkt_zb = np.sum(touched_zt & (~is_zt) & non_st_tr, axis=1)
    mkt_tz = np.sum(touched_zt & non_st_tr, axis=1)
    mkt_zb_rate = np.where(mkt_tz > 0, mkt_zb / mkt_tz * 100.0, 0.0)
    prev_hb2 = np.vstack([np.zeros((1, N), dtype=bool), zt_streak[:-1] >= 2]) & non_st_tr
    hb2_promo = np.where(np.sum(prev_hb2, axis=1) > 0, np.sum(prev_hb2 & is_zt, axis=1) / np.maximum(1, np.sum(prev_hb2, axis=1)), 0.40)
    hb2_fail_open = np.where(np.sum(prev_hb2 & (~is_zt), axis=1) > 0, np.nanmean(np.where(prev_hb2 & (~is_zt), open_gap * 100.0, np.nan), axis=1), -2.0)
    duanban_damian = np.where(np.sum(prev_hb2 & (~is_zt), axis=1) > 0, np.sum(prev_hb2 & (~is_zt) & (ret1 <= -0.05), axis=1) / np.maximum(1, np.sum(prev_hb2, axis=1)) * 100.0, 15.0)

    dmp = pd.read_parquet(DMP_PARQ, columns=["date", "csi300_close", "csi1000_close", "sh_comp_close"])
    dmp["date"] = dmp["date"].astype(str).str[:10]
    dmp = dmp[dmp["date"] <= end_cutoff].set_index("date").reindex(dates)
    csi300_c = pd.Series(dmp["csi300_close"].to_numpy(dtype=np.float64)).ffill().bfill().to_numpy(dtype=np.float64)
    csi1000_c = pd.Series(dmp["csi1000_close"].to_numpy(dtype=np.float64)).ffill().bfill().to_numpy(dtype=np.float64)
    if IDX_5Y_JSON.exists():
        idx_5y = json.load(open(IDX_5Y_JSON, encoding="utf-8"))
        for ti_d, ds_str in enumerate(dates):
            if ds_str <= end_cutoff and ds_str in idx_5y.get("sh000300", {}):
                csi300_c[ti_d] = float(idx_5y["sh000300"][ds_str])

    c1000_s = pd.Series(csi1000_c)
    c1000_vs_ma20 = (c1000_s / c1000_s.rolling(20, min_periods=5).mean() - 1.0).fillna(0.0).to_numpy() * 100.0
    c1000_dd20 = (c1000_s / c1000_s.rolling(21, min_periods=5).max() - 1.0).fillna(0.0).to_numpy() * 100.0
    c1000_r5 = c1000_s.pct_change(5).fillna(0.0).to_numpy() * 100.0
    c1000_r10 = c1000_s.pct_change(10).fillna(0.0).to_numpy() * 100.0

    # RD049 2D State Machine (strictly causal EOD t)
    x_score = (
        0.25 * np.clip((-1.0 - c1000_vs_ma20) / 5.5, 0.0, 1.0)
        + 0.25 * np.clip((-3.0 - c1000_dd20) / 8.5, 0.0, 1.0)
        + 0.20 * np.clip((-1.5 - c1000_r5) / 5.5, 0.0, 1.0)
        + 0.15 * np.clip((-2.0 - c1000_r10) / 7.5, 0.0, 1.0)
        + 0.15 * np.clip((-1.5 - np.nan_to_num(alla_med_r5, 0.0)) / 5.0, 0.0, 1.0)
    ) * 100.0
    y_score = (
        0.20 * np.clip((0.40 - hb2_promo) / 0.22, 0.0, 1.0)
        + 0.20 * np.clip((duanban_damian - 15.0) / 25.0, 0.0, 1.0)
        + 0.20 * np.clip((-2.0 - np.nan_to_num(hb2_fail_open, -2.0)) / 4.0, 0.0, 1.0)
        + 0.20 * np.clip((mkt_zb_rate - 30.0) / 16.0, 0.0, 1.0)
        + 0.20 * np.clip((mkt_dt_tot - 5.0) / 15.0, 0.0, 1.0)
    ) * 100.0
    r_union = 100.0 * (1.0 - (1.0 - x_score / 100.0) * (1.0 - y_score / 100.0))
    is_red_floor = (c1000_dd20 <= -13.5) | (c1000_r10 <= -11.5) | (c1000_r5 <= -8.5)

    sw2, sw2_names, unk2 = _load_sw2_pit_matrix(dates, codes, end_cutoff)

    d = {
        "dates": dates, "tickers": tickers, "codes": codes,
        "T": T, "N": N, "d2i": d2i, "t2j": t2j, "c2j": c2j,
        "board_id": board_id, "is_20_mat": is_20_mat,
        "open_raw": open_raw, "high_raw": high_raw, "low_raw": low_raw, "close_raw": close_raw,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low,
        "adj_close": adj_close, "adj_close_ff": adj_close_ff, "qfq": qfq,
        "vol": vol, "amt": amt, "turn_pct": turn_pct, "float_mv": float_mv, "days_listed": days_listed,
        "has_trade": has_trade, "is_st": is_st_bool,
        "zt_px": zt_px, "dt_px": dt_px, "is_zt": is_zt, "touched_zt": touched_zt,
        "is_dt": is_dt, "is_locked_dt": is_locked_dt, "is_one_word": is_one_word, "is_one_word_zt": is_one_word_zt,
        "ret1": ret1, "open_gap": open_gap, "zt_streak": zt_streak, "turn_zt_streak": turn_zt_streak,
        "ma5": ma5, "ma10": ma10, "ma20": ma20, "ma60": ma60,
        "csi300_c": csi300_c, "csi1000_c": csi1000_c,
        "mkt_ew_ret": mkt_ew_ret, "mkt_zt_tot": mkt_zt_tot, "mkt_dt_tot": mkt_dt_tot, "mkt_zb_rate": mkt_zb_rate,
        "rd49_x_score": x_score.astype(np.float32), "rd49_y_score": y_score.astype(np.float32),
        "rd49_r_union": r_union.astype(np.float32), "rd49_is_red_floor": is_red_floor.astype(np.float32),
        "sw2": sw2, "sw2_names": sw2_names, "unk2": unk2,
    }
    sw2_panel = build_sw2_panel(d)
    print(f"[Hub500Vec Ready] ({T}x{N}, {dates[0]}..{dates[-1]}) in {time.time()-t0:.2f}s.")
    return {"d": d, "sw2_panel": sw2_panel}

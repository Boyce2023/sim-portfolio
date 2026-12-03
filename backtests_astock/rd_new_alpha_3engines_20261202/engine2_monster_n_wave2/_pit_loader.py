#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_pit_loader.py — Strict 10Y PIT (2015-01-05 .. 2026-12-02) matrix loader for Engine 2.
Zero yfinance (D12). Read-only on all SQLite (?mode=ro) and parquet sources.
Never touches a_concept_live_snapshot_*.parquet.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import pickle
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
OUT_DIR = SIM / "backtests_astock/rd_new_alpha_3engines_20261202/engine2_monster_n_wave2"
CACHE_DIR = OUT_DIR / "_cold_cache"

AD_PARQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA / "a_valuation_isst_pit_2015_2026.parquet"
KPL_JSONL = DATA / "kpl_plates_2018_2026_merged.jsonl"
CNINFO_DB = DATA / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA / "pit_reg_tox_notices_5y_complete.parquet"
ST_UNIV_JSON = DATA / "st_universe.json"
DMP_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
IDX_5Y_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
W2B_DIR = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"

ZT_TAPE_DB = DATA / "zt_micro_tape_5y_pit.db"
LHB_BUY_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
COMM_DB = DATA / "astock_community_5y_pit.db"
XQ_GB_DB = DATA / "xueqiu_guba_5y_pit.db"
HOLDERS_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
HOLDERS_FREE_JSON = SIM / "backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json"

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)
REG_INC = ("监管函", "关注函", "问询函", "监管工作函", "通报批评", "公开谴责", "立案", "风险提示")
REG_EXC = ("回复", "取消", "撤销", "解除", "不予")

KPL_META_EXCLUDE = {"其他", "新股与次新股", "次新股", "ST板块", "公告", "复牌", ""}

RE_LHASA = re.compile(r"(?:拉萨|东方财富证券.*拉萨)")
RE_INST = re.compile(r"机构专用")
RE_QUANT = re.compile(r"(?:华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|开源.*西安西大街|国泰(?:君安|海通).*总部|摩根大通)")
RE_YOUZI = re.compile(
    r"(?:大连金马路|大连黄河路|六一中路|天津东丽开发区二纬路|北京东直门南大街|北京广渠门内大街|"
    r"上海江苏路|上海建国西路|杭州延安路|兴业证券.*陕西分公司|西安朱雀大街|"
    r"南京太平南路|宁波桑田路|上海宛平南路|上海红宝石路|上海茅台路|宁波和源路|北京长椿街)"
)
RE_DAY_SURF = re.compile(
    r"(?:杭州上塘路|宜昌沿江大道|宜昌珍珠路|佛山绿景路|佛山季华六路|佛山季华五路|江阴.*营业部|苏州.*营业部)"
)
LHB_CAT_EXPLAIN_RE = re.compile(r"(?:10个交易日|30个交易日|严重异常)")
LHB_CAT_NAMES = {"自然人", "中小投资者", "其他自然人", "机构投资者", "深股通投资者", "机构", "沪股通", "投资者分类"}


def classify_board_id(ticker: str) -> int:
    """1=Mainboard (60/00/302), 2=ChiNext (300/301), 3=STAR (688/689), 0=Exclude."""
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


def rolling_max(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).max().to_numpy(dtype=np.float32)


def rolling_min(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).min().to_numpy(dtype=np.float32)


def rolling_mean(arr: np.ndarray, w: int, min_p: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=min_p).mean().to_numpy(dtype=np.float32)


def compute_streaks(is_zt: np.ndarray, is_ow_zt: np.ndarray, has_trade: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-(t, j) consecutive ZT streak, turnover-ZT count in streak, and streak start row index."""
    T, N = is_zt.shape
    zt_streak = np.zeros((T, N), dtype=np.int16)
    turn_zt_streak = np.zeros((T, N), dtype=np.int16)
    streak_start = np.full((T, N), -1, dtype=np.int32)

    prev_s = np.zeros(N, dtype=np.int16)
    prev_tz = np.zeros(N, dtype=np.int16)
    prev_st = np.full(N, -1, dtype=np.int32)

    for t in range(T):
        z = is_zt[t]
        ht = has_trade[t]
        tz = z & (~is_ow_zt[t])
        cont = z & ht
        cur_s = np.where(cont, prev_s + 1, 0).astype(np.int16)
        cur_tz = np.where(cont, prev_tz + tz.astype(np.int16), 0).astype(np.int16)
        cur_st = np.where(cont, np.where(prev_s > 0, prev_st, t), -1).astype(np.int32)
        zt_streak[t] = cur_s
        turn_zt_streak[t] = cur_tz
        streak_start[t] = cur_st
        prev_s = cur_s
        prev_tz = cur_tz
        prev_st = cur_st

    return zt_streak, turn_zt_streak, streak_start


def load_10y_pit_matrix(use_cache: bool = True) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "pit_10y_matrix.pkl"
    if use_cache and cache_path.exists():
        t0 = time.time()
        with open(cache_path, "rb") as f:
            d = pickle.load(f)
        print(f"[Loader Cache Hit] {cache_path.name} loaded in {time.time()-t0:.2f}s (T={d['T']}, N={d['N']}).")
        return d

    t0 = time.time()
    start_slice = "2015-01-05"
    print("[Loader 1/5] Loading 10Y daily + delisted parquet...")
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    ad = pd.read_parquet(AD_PARQ, columns=cols)
    dl = pd.read_parquet(DELIST_PARQ, columns=cols)
    full = pd.concat([ad, dl], ignore_index=True)
    del ad, dl
    full["board_id"] = [classify_board_id(t) for t in full["ticker"].to_numpy()]
    full = full[full["board_id"] > 0].copy()
    full = full.sort_values(["ticker", "date"], kind="mergesort").drop_duplicates(["ticker", "date"], keep="first").reset_index(drop=True)
    full["days_listed"] = full.groupby("ticker").cumcount() + 1

    sub = full[full["date"] >= pd.Timestamp(start_slice)].copy()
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
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2j = {str(t): j for j, t in enumerate(tickers)}
    c2j = {str(c): j for j, c in enumerate(codes)}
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

    print(f"[Loader 2/5] Matrix ({T}x{N}) built in {time.time()-t0:.1f}s. Loading PIT isST & float_mv...")
    val = pd.read_parquet(VAL_PARQ, columns=["date", "ticker", "isST", "float_mv_yi"])
    val = val[(val["date"] >= start_slice) & val["ticker"].isin(t2j)].copy()
    v_ti = val["date"].map(d2i).to_numpy()
    v_tj = val["ticker"].map(t2j).to_numpy()
    ok_v = pd.notna(v_ti) & pd.notna(v_tj)
    v_ti, v_tj = v_ti[ok_v].astype(np.int32), v_tj[ok_v].astype(np.int32)

    is_st = np.full((T, N), np.nan, dtype=np.float32)
    is_st[v_ti, v_tj] = val.loc[ok_v, "isST"].to_numpy(dtype=np.float32)
    is_st_bool = (pd.DataFrame(is_st).ffill().fillna(0.0).to_numpy() > 0.5)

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

    # Fill turn if NaN using vol / oshare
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

    print("[Loader 3/5] Computing streaks, technicals, indices, hr10/hr30...")
    zt_streak, turn_zt_streak, streak_start = compute_streaks(is_zt, is_one_word_zt, has_trade)

    ma5 = rolling_mean(adj_close_ff, 5, 3)
    ma10 = rolling_mean(adj_close_ff, 10, 5)
    ma20 = rolling_mean(adj_close_ff, 20, 10)
    hi20 = rolling_max(np.where(has_trade, adj_high, np.nan), 20)
    lo20 = rolling_min(np.where(has_trade, adj_low, np.nan), 20)
    pos20 = np.where(hi20 > lo20, (adj_close_ff - lo20) / (hi20 - lo20), 0.5).astype(np.float32)
    hi60 = rolling_max(np.where(has_trade, adj_high, np.nan), 60)
    lo60 = rolling_min(np.where(has_trade, adj_low, np.nan), 60)
    pos60 = np.where(hi60 > lo60, (adj_close_ff - lo60) / (hi60 - lo60), 0.5).astype(np.float32)
    r20 = adj_close_ff / np.vstack([np.full((20, N), np.nan, dtype=np.float32), adj_close_ff[:-20]]) - 1.0

    rng_t = np.maximum(high_raw - low_raw, 1e-6)
    clv = np.where(has_trade, (close_raw - low_raw) / rng_t, 0.5).astype(np.float32)
    upper_shadow = np.where(has_trade, (high_raw - np.maximum(open_raw, close_raw)) / rng_t, 0.0).astype(np.float32)
    lower_shadow = np.where(has_trade, (np.minimum(open_raw, close_raw) - low_raw) / rng_t, 0.0).astype(np.float32)

    # Market daily stats (non-ST & listed >= 6)
    non_st_tr = has_trade & (~is_st_bool) & (days_listed >= 6) & np.isfinite(ret1)
    n_active = np.maximum(1, np.sum(non_st_tr, axis=1))
    mkt_ew_ret = np.sum(np.where(non_st_tr, ret1, 0.0), axis=1) / n_active
    mkt_up_ratio = np.sum(non_st_tr & (ret1 > 0), axis=1) / n_active
    mkt_zt10 = np.sum(is_zt & non_st_tr & (~is_20_mat), axis=1)
    mkt_zt20 = np.sum(is_zt & non_st_tr & is_20_mat, axis=1)
    mkt_zt_tot = mkt_zt10 + mkt_zt20
    mkt_dt10 = np.sum(is_dt & non_st_tr & (~is_20_mat), axis=1)
    mkt_dt20 = np.sum(is_dt & non_st_tr & is_20_mat, axis=1)
    mkt_dt_tot = mkt_dt10 + mkt_dt20
    mkt_zhaban = np.sum(touched_zt & (~is_zt) & non_st_tr, axis=1)
    mkt_touched_zt = np.sum(touched_zt & non_st_tr, axis=1)
    mkt_zhaban_rate = np.where(mkt_touched_zt > 0, mkt_zhaban / mkt_touched_zt, 0.0)
    mkt_max_streak = np.max(np.where(non_st_tr, zt_streak, 0), axis=1)
    mkt_amt_yi = np.nansum(np.where(has_trade, amt, 0.0), axis=1) / 1e8

    # Indices: CSI300, sh000002 (SH A-share), sz399107 (SZ A-share)
    dmp = pd.read_parquet(DMP_PARQ, columns=["date", "csi300_close", "sh_comp_close"])
    dmp["date"] = dmp["date"].astype(str).str[:10]
    dmp = dmp.set_index("date").reindex(dates)
    idx_5y = json.load(open(IDX_5Y_JSON, encoding="utf-8"))

    csi300_c = np.array(dmp["csi300_close"].to_numpy(dtype=np.float64), copy=True)
    sh_a_c = np.array(dmp["sh_comp_close"].to_numpy(dtype=np.float64), copy=True)
    sz_a_c = np.array(dmp["csi300_close"].to_numpy(dtype=np.float64), copy=True)
    for ti_d, ds_str in enumerate(dates):
        if ds_str in idx_5y.get("sh000300", {}):
            csi300_c[ti_d] = float(idx_5y["sh000300"][ds_str])
        if ds_str in idx_5y.get("sh000002", {}):
            sh_a_c[ti_d] = float(idx_5y["sh000002"][ds_str])
        if ds_str in idx_5y.get("sz399107", {}):
            sz_a_c[ti_d] = float(idx_5y["sz399107"][ds_str])

    csi300_c = pd.Series(csi300_c).ffill().bfill().to_numpy(dtype=np.float64)
    sh_a_c = pd.Series(sh_a_c).ffill().bfill().to_numpy(dtype=np.float64)
    sz_a_c = pd.Series(sz_a_c).ffill().bfill().to_numpy(dtype=np.float64)
    csi300_r5 = (pd.Series(csi300_c) / pd.Series(csi300_c).shift(5) - 1.0).to_numpy(dtype=np.float64)
    csi300_r1 = (pd.Series(csi300_c) / pd.Series(csi300_c).shift(1) - 1.0).to_numpy(dtype=np.float64)

    # Exact exchange-matched hr10_pit & hr30_pit (sh000002 for 6*, sz399107 for non-6*)
    is_sh = np.array([c.startswith("6") for c in codes], dtype=bool)
    hr10_pit = np.full((T, N), np.nan, dtype=np.float32)
    hr30_pit = np.full((T, N), np.nan, dtype=np.float32)
    for k in range(1, 11):
        c_k = np.vstack([np.full((k, N), np.nan, dtype=np.float32), adj_close_ff[:-k]])
        r_sh = np.concatenate([np.full(k, np.nan), sh_a_c[k:] / sh_a_c[:-k]])[:, None]
        r_sz = np.concatenate([np.full(k, np.nan), sz_a_c[k:] / sz_a_c[:-k]])[:, None]
        i_rat = np.where(is_sh[None, :], r_sh, r_sz)
        lim_px = c_k * (2.0 + (i_rat - 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            hr_k = lim_px / np.maximum(adj_close_ff, 1e-6) - 1.0
        hr10_pit = np.fmin(hr10_pit, hr_k.astype(np.float32))
    for k in range(1, 31):
        c_k = np.vstack([np.full((k, N), np.nan, dtype=np.float32), adj_close_ff[:-k]])
        r_sh = np.concatenate([np.full(k, np.nan), sh_a_c[k:] / sh_a_c[:-k]])[:, None]
        r_sz = np.concatenate([np.full(k, np.nan), sz_a_c[k:] / sz_a_c[:-k]])[:, None]
        i_rat = np.where(is_sh[None, :], r_sh, r_sz)
        lim_px = c_k * (3.0 + (i_rat - 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            hr_k = lim_px / np.maximum(adj_close_ff, 1e-6) - 1.0
        hr30_pit = np.fmin(hr30_pit, hr_k.astype(np.float32))

    print("[Loader 4/5] Loading SW2 & KPL plates (2018-2026)...")
    w2b_dates = np.load(W2B_DIR / "dates.npy", allow_pickle=True).astype(str)
    w2b_tickers = np.load(W2B_DIR / "tickers.npy", allow_pickle=True).astype(str)
    w2b_sw2 = np.load(W2B_DIR / "sw_l2.npy")
    sw_vocab = json.load(open(W2B_DIR / "sw_vocab.json", encoding="utf-8"))
    sw2_names = sw_vocab["sw2"]
    unk2 = int(sw_vocab["unk2"])
    sw2 = np.full((T, N), unk2, dtype=np.int16)
    w_d_idx = np.array([d2i.get(str(d), -1) for d in w2b_dates], dtype=np.int32)
    w_t_idx = np.array([t2j.get(str(t), -1) for t in w2b_tickers], dtype=np.int32)
    valid_wd, valid_wt = w_d_idx >= 0, w_t_idx >= 0
    sw2[np.ix_(w_d_idx[valid_wd], w_t_idx[valid_wt])] = w2b_sw2[np.ix_(valid_wd, valid_wt)]
    last_w_ti = d2i.get("2026-11-26", T - 1)
    for ti_post in range(last_w_ti + 1, T):
        sw2[ti_post] = sw2[last_w_ti]

    kpl_by_date: dict[str, dict[str, Any]] = {}
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt_s = str(o["date"])[:10]
            plates_raw = []
            rk = 0
            for pl in o.get("plates", []):
                pname = str(pl.get("plate", "")).strip()
                stks = pl.get("stocks", [])
                c_set = {str(s[0]).strip().zfill(6) for s in stks if s and s[0]}
                if not c_set or pname in KPL_META_EXCLUDE:
                    continue
                rk += 1
                plates_raw.append((pname, rk, len(c_set), c_set))
            plates_raw.sort(key=lambda x: (-x[2], x[1]))
            plates_ranked = {}
            c_plates_ranked = defaultdict(list)
            for idx_p, (pname, _, cnt, c_set) in enumerate(plates_raw, 1):
                plates_ranked[pname] = (idx_p, cnt, c_set)
                for c6 in c_set:
                    c_plates_ranked[c6].append((pname, idx_p, cnt))
            kpl_by_date[dt_s] = {"plates": plates_ranked, "code_plates": dict(c_plates_ranked)}

    print("[Loader 5/5] Loading CNINFO + Reg/Tox PIT notices (mode=ro)...")
    tox_tmp = defaultdict(list)
    reg_tmp = defaultdict(list)
    conn_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    for c6, pub_cst, title in conn_cn.execute("SELECT sec_code, pub_datetime_cst, title FROM notices"):
        ti_s = str(title or "")
        c6z = str(c6).zfill(6)
        pub_s = str(pub_cst or "")[:19]
        if not pub_s:
            continue
        if TOX_STRICT_RE.search(ti_s):
            tox_tmp[c6z].append(pub_s)
        if any(w in ti_s for w in REG_INC) and not any(w in ti_s for w in REG_EXC):
            reg_tmp[c6z].append(pub_s)
    conn_cn.close()

    rtx = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
    for r in rtx.itertuples(index=False):
        c6z = str(r.sec_code).zfill(6)
        pub_s = str(r.pub_datetime_cst or "")[:19]
        ti_s = str(r.title or "")
        if not pub_s:
            continue
        if TOX_STRICT_RE.search(ti_s):
            tox_tmp[c6z].append(pub_s)
        if any(w in ti_s for w in REG_INC) and not any(w in ti_s for w in REG_EXC):
            reg_tmp[c6z].append(pub_s)
    del rtx

    tox_dt_by_code = {c6: np.array(sorted(set(lst)), dtype=str) for c6, lst in tox_tmp.items()}
    reg_dt_by_code = {c6: np.array(sorted(set(lst)), dtype=str) for c6, lst in reg_tmp.items()}

    out = {
        "dates": dates, "tickers": tickers, "codes": codes,
        "T": T, "N": N, "d2i": d2i, "t2j": t2j, "c2j": c2j,
        "board_id": board_id, "is_20_mat": is_20_mat,
        "open_raw": open_raw, "high_raw": high_raw, "low_raw": low_raw, "close_raw": close_raw,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "adj_close_ff": adj_close_ff, "prev_adj_c": prev_adj_c, "ref_prev_c": ref_prev_c, "qfq": qfq,
        "vol": vol, "amt": amt, "turn_pct": turn_pct, "oshare": oshare, "days_listed": days_listed,
        "has_trade": has_trade, "is_st": is_st_bool, "float_mv": float_mv,
        "zt_px": zt_px, "dt_px": dt_px, "is_zt": is_zt, "touched_zt": touched_zt,
        "is_dt": is_dt, "is_locked_dt": is_locked_dt, "is_one_word": is_one_word, "is_one_word_zt": is_one_word_zt,
        "ret1": ret1, "open_gap": open_gap,
        "zt_streak": zt_streak, "turn_zt_streak": turn_zt_streak, "streak_start": streak_start,
        "ma5": ma5, "ma10": ma10, "ma20": ma20, "pos20": pos20, "pos60": pos60, "r20": r20,
        "clv": clv, "upper_shadow": upper_shadow, "lower_shadow": lower_shadow,
        "hr10_pit": hr10_pit, "hr30_pit": hr30_pit,
        "mkt_ew_ret": mkt_ew_ret, "mkt_up_ratio": mkt_up_ratio,
        "mkt_zt10": mkt_zt10, "mkt_zt20": mkt_zt20, "mkt_zt_tot": mkt_zt_tot,
        "mkt_dt10": mkt_dt10, "mkt_dt20": mkt_dt20, "mkt_dt_tot": mkt_dt_tot,
        "mkt_zhaban_rate": mkt_zhaban_rate, "mkt_max_streak": mkt_max_streak, "mkt_amt_yi": mkt_amt_yi,
        "csi300_c": csi300_c, "csi300_r1": csi300_r1, "csi300_r5": csi300_r5,
        "sw2": sw2, "sw2_names": sw2_names, "unk2": unk2,
        "kpl_by_date": kpl_by_date,
        "tox_dt_by_code": tox_dt_by_code, "reg_dt_by_code": reg_dt_by_code,
    }
    with open(cache_path, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Loader Done] Cached to {cache_path.name} in {time.time()-t0:.1f}s ({T}x{N}, {dates[0]}..{dates[-1]}).")
    return out


def load_aux_for_codes(cand_codes: set[str]) -> dict[str, Any]:
    """Load ZT micro tape, LHB (deduped), Top10 holders, and Community heat for candidate codes."""
    t0 = time.time()
    # 1. Top10 Lockup
    holders: dict[str, list] = {}
    if HOLDERS_JSON.exists():
        raw_h = json.loads(HOLDERS_JSON.read_text(encoding="utf-8"))
        for c6, lst in raw_h.items():
            c6z = str(c6).zfill(6)
            if c6z in cand_codes and lst:
                sr = sorted(
                    [(str(x[0])[:10], str(x[1])[:10], float(x[2])) for x in lst if len(x) >= 3 and str(x[0])[:10] >= "2000-01-01"],
                    key=lambda x: (x[0], x[1]),
                )
                if sr:
                    holders[c6z] = sr
    if HOLDERS_FREE_JSON.exists():
        raw_f = json.loads(HOLDERS_FREE_JSON.read_text(encoding="utf-8"))
        for c6, lst in raw_f.items():
            c6z = str(c6).zfill(6)
            if c6z in cand_codes and c6z not in holders and lst:
                by_ed = {}
                for it in lst:
                    nd = str(it.get("NOTICE_DATE") or "")[:10]
                    ed = str(it.get("END_DATE") or "")[:10]
                    rt = float(it.get("FREE_HOLDNUM_RATIO") or 0.0)
                    if nd >= "2000-01-01" and ed and rt > 0:
                        rec = by_ed.setdefault(ed, [nd, 0.0])
                        rec[0] = min(rec[0], nd)
                        rec[1] += rt
                if by_ed:
                    holders[c6z] = sorted([(v[0], ed, min(95.0, v[1])) for ed, v in by_ed.items()])

    # 2. ZT Micro Tape (SQLite mode=ro)
    zt_tape: dict[tuple[str, str], tuple[float, float, int, int, str]] = {}
    con_zt = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    for td, sc, fst, sa, obc, bc, pn in con_zt.execute(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count, board_count, plate_name FROM zt_micro_tape"
    ):
        c6 = str(sc).zfill(6)
        if c6 not in cand_codes:
            continue
        mins = np.nan
        if fst and len(fst) >= 5:
            try:
                hh, mm = int(fst[:2]), int(fst[3:5])
                ss = int(fst[6:8]) if len(fst) >= 8 else 0
                m0 = hh * 60 + mm + ss / 60.0
                mins = max(0.0, m0 - 570.0) if m0 <= 690.0 else (120.0 if m0 < 780.0 else 120.0 + min(120.0, m0 - 780.0))
            except Exception:
                pass
        zt_tape[(str(td)[:10], c6)] = (mins, float(sa or 0.0), int(obc or 0), int(bc or 1), str(pn or ""))
    con_zt.close()

    # 3. LHB buy/sell (exact deduplication)
    b_map: dict[tuple[str, str, str], list[tuple[str, float, float]]] = defaultdict(list)
    s_map: dict[tuple[str, str, str], list[tuple[str, float, float]]] = defaultdict(list)
    tid_meta: dict[tuple[str, str, str], list] = {}
    bcnt: Counter = Counter()
    lhb_cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "EXPLANATION", "TRADE_ID"]
    for pq, is_b in ((LHB_BUY_PARQ, True), (LHB_SELL_PARQ, False)):
        ldf = pd.read_parquet(pq, columns=lhb_cols)
        ldf["c6"] = ldf["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
        ldf = ldf[ldf["c6"].isin(cand_codes)]
        ldf["dt"] = ldf["TRADE_DATE"].astype(str).str[:10]
        for r in ldf.itertuples(index=False):
            exp = str(r.EXPLANATION or "")
            dept = str(r.OPERATEDEPT_NAME or "").strip()
            if LHB_CAT_EXPLAIN_RE.search(exp) or dept in LHB_CAT_NAMES:
                continue
            tid = str(r.TRADE_ID or "")
            bv = 0.0 if (r.BUY is None or pd.isna(r.BUY)) else float(r.BUY)
            sv = 0.0 if (r.SELL is None or pd.isna(r.SELL)) else float(r.SELL)
            k = (r.dt, r.c6, tid)
            if is_b:
                bcnt[(r.dt, r.c6, tid, dept, round(bv, 2), round(sv, 2))] += 1
                b_map[k].append((dept, bv, sv))
            else:
                if bcnt[(r.dt, r.c6, tid, dept, round(bv, 2), round(sv, 2))] > 0:
                    bcnt[(r.dt, r.c6, tid, dept, round(bv, 2), round(sv, 2))] -= 1
                    continue
                s_map[k].append((dept, bv, sv))
            is3 = 1 if "连续" in exp else 0
            cur = tid_meta.get(k)
            if cur is None:
                tid_meta[k] = [is3, bv + sv]
            else:
                cur[1] += bv + sv

    best_tid: dict[tuple[str, str], tuple[tuple, str]] = {}
    for (dt_l, c6_l, tid_s), (is3, vol_l) in tid_meta.items():
        ck = (is3, -vol_l, tid_s)
        prev = best_tid.get((dt_l, c6_l))
        if prev is None or ck < prev[0]:
            best_tid[(dt_l, c6_l)] = (ck, tid_s)

    lhb_stats: dict[tuple[str, str], dict[str, float]] = {}
    for (dt_l, c6_l), (_, tid_s) in best_tid.items():
        k = (dt_l, c6_l, tid_s)
        rows_b = b_map.get(k, [])
        rows_s = s_map.get(k, [])
        all_rows = rows_b + rows_s
        lh_cnt = sum(1 for d_n, bv, _ in rows_b if bv > 0 and RE_LHASA.search(d_n))
        lh_buy = sum(bv for d_n, bv, _ in rows_b if RE_LHASA.search(d_n))
        lh_sell = sum(sv for d_n, _, sv in rows_s if RE_LHASA.search(d_n))
        inst_net = sum(bv - sv for d_n, bv, sv in all_rows if RE_INST.search(d_n)) / 1e4
        youzi_net = sum(bv - sv for d_n, bv, sv in all_rows if RE_YOUZI.search(d_n)) / 1e4
        daysurf_buy = sum(bv for d_n, bv, _ in rows_b if RE_DAY_SURF.search(d_n)) / 1e4
        quant_net = sum(bv - sv for d_n, bv, sv in all_rows if RE_QUANT.search(d_n)) / 1e4
        tot_net = sum(bv - sv for _, bv, sv in all_rows) / 1e4
        tot_buy = sum(bv for _, bv, _ in rows_b)
        lhb_stats[(dt_l, c6_l)] = {
            "has_lhb": 1.0,
            "lh_buy_cnt": float(lh_cnt),
            "lh_buy_pct": float(lh_buy / tot_buy) if tot_buy > 0 else 0.0,
            "lh_net_wan": (lh_buy - lh_sell) / 1e4,
            "inst_net_wan": inst_net,
            "youzi_net_wan": youzi_net,
            "daysurf_buy_wan": daysurf_buy,
            "quant_net_wan": quant_net,
            "lhb_tot_net_wan": tot_net,
        }

    # 4. Community Heat (Xueqiu + Guba strictly <= 15:00:00 on T, SQLite mode=ro)
    xq_pre15: dict[tuple[str, str], int] = defaultdict(int)
    xq_full: dict[tuple[str, str], int] = defaultdict(int)
    gb_pre15: dict[tuple[str, str], int] = defaultdict(int)
    gb_full: dict[tuple[str, str], int] = defaultdict(int)

    if XQ_GB_DB.exists():
        con_xg = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
        for sym, dt_s in con_xg.execute(
            "SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2020-11-01' AND created_time_str <= '2026-11-13 23:59:59'"
        ):
            c6 = str(sym)[-6:].zfill(6)
            if c6 in cand_codes:
                ds_p, hms_p = str(dt_s)[:10], str(dt_s)[11:19]
                xq_full[(c6, ds_p)] += 1
                if hms_p <= "15:00:00":
                    xq_pre15[(c6, ds_p)] += 1
        con_xg.close()

    if COMM_DB.exists():
        con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
        for src, sym, dt_s in con_cm.execute(
            "SELECT source, symbol, pub_datetime_cst FROM community_posts WHERE source IN ('xueqiu','eastmoney_guba') AND pub_datetime_cst >= '2020-11-01'"
        ):
            c6 = str(sym or "")[-6:].zfill(6)
            if c6 not in cand_codes:
                continue
            ds_p, hms_p = str(dt_s)[:10], str(dt_s)[11:19]
            if src == "xueqiu" and ds_p >= "2026-11-14":
                xq_full[(c6, ds_p)] += 1
                if hms_p <= "15:00:00":
                    xq_pre15[(c6, ds_p)] += 1
            elif src == "eastmoney_guba":
                gb_full[(c6, ds_p)] += 1
                if hms_p <= "15:00:00":
                    gb_pre15[(c6, ds_p)] += 1
        con_cm.close()

    print(f"[Aux Done] holders={len(holders)}, zt_tape={len(zt_tape)}, lhb={len(lhb_stats)} in {time.time()-t0:.1f}s.")
    return {
        "holders": holders,
        "zt_tape": zt_tape,
        "lhb_stats": lhb_stats,
        "xq_pre15": xq_pre15,
        "xq_full": xq_full,
        "gb_pre15": gb_pre15,
        "gb_full": gb_full,
    }


if __name__ == "__main__":
    d = load_10y_pit_matrix(use_cache=False)
    print("Dates:", d["dates"][0], "->", d["dates"][-1], "T=", d["T"], "N=", d["N"])

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
pit_10y_loader.py
Strictly PIT (2015-01-05 .. 2026-12-02) market & stock data loader for Track A.
- Zero yfinance (D12).
- Exact 2020-08-24 ChiNext 10%->20% and 2026-07-06 ST 5%->10% limit transitions.
- Exact CNINFO pub_datetime_cst <= T 14:55:00 veto (no post-close leakage).
- KPL plates strict T-2/T-1 lookup (2018-04-03 .. 2026-12-01).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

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

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"

AD_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
W2B_DIR = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
DMP_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
IDX_5Y_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)
REG_INC = ("监管函", "关注函", "问询函", "监管工作函", "通报批评", "公开谴责", "立案", "风险提示")
REG_EXC = ("回复", "取消", "撤销", "解除", "不予")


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


def rolling_sum(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).sum().to_numpy(dtype=np.float32)


def load_10y_pit_data(start_slice: str = "2015-01-05", use_cache: bool = True) -> dict[str, Any]:
    import pickle
    cache_path = Path(__file__).resolve().parent / "_cache_10y_pit.pkl"
    if use_cache and cache_path.exists():
        t_c = time.time()
        with open(cache_path, "rb") as f:
            obj = pickle.load(f)
        print(f"[Loader Cache Hit] Loaded {cache_path.name} in {time.time()-t_c:.2f}s.")
        return obj
    t0 = time.time()
    print("[Loader 1/5] Loading 1990-2026 daily + delisted price DB...")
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

    print(f"[Loader 2/5] Matrix ({T}x{N}) built in {time.time()-t0:.1f}s. Loading PIT isST, float_mv, limits...")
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

    # Exact 10-year historical price limit regime:
    # STAR (board_id==3): 20% always; ChiNext (board_id==2): 20% >= 2020-08-24, 10% before;
    # Mainboard (board_id==1): 10% (ST: 5% before 2026-07-06, 10% >= 2026-07-06)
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

    print("[Loader 3/5] Computing technicals, market regime & CSI300...")
    ma5 = rolling_mean(adj_close_ff, 5, 3)
    ma10 = rolling_mean(adj_close_ff, 10, 5)
    ma20 = rolling_mean(adj_close_ff, 20, 10)
    r3 = adj_close_ff / np.vstack([np.full((3, N), np.nan, dtype=np.float32), adj_close_ff[:-3]]) - 1.0
    r5 = adj_close_ff / np.vstack([np.full((5, N), np.nan, dtype=np.float32), adj_close_ff[:-5]]) - 1.0
    r20 = adj_close_ff / np.vstack([np.full((20, N), np.nan, dtype=np.float32), adj_close_ff[:-20]]) - 1.0

    hi60 = rolling_max(np.where(has_trade, adj_high, np.nan), 60)
    lo60 = rolling_min(np.where(has_trade, adj_low, np.nan), 60)
    pos60 = np.where(hi60 > lo60, (adj_close_ff - lo60) / (hi60 - lo60), 0.5).astype(np.float32)
    hi20 = rolling_max(np.where(has_trade, adj_high, np.nan), 20)
    lo20 = rolling_min(np.where(has_trade, adj_low, np.nan), 20)
    pos20 = np.where(hi20 > lo20, (adj_close_ff - lo20) / (hi20 - lo20), 0.5).astype(np.float32)

    vol_nan = np.where(has_trade, vol, np.nan)
    ma5_vol_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), rolling_mean(vol_nan, 5, 2)[:-1]])
    ma20_vol_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), rolling_mean(vol_nan, 20, 5)[:-1]])
    prev_vol = np.vstack([np.full((1, N), np.nan, dtype=np.float32), vol[:-1]])
    vol_prev_ratio = np.where(has_trade & (prev_vol > 0), vol / prev_vol, np.nan).astype(np.float32)
    vol_ma5_ratio = np.where(has_trade & (ma5_vol_prev > 0), vol / ma5_vol_prev, np.nan).astype(np.float32)
    vol_ma20_ratio = np.where(has_trade & (ma20_vol_prev > 0), vol / ma20_vol_prev, np.nan).astype(np.float32)

    rng_t = np.maximum(high_raw - low_raw, 1e-6)
    lower_shadow_ratio = np.where(has_trade, (np.minimum(open_raw, close_raw) - low_raw) / rng_t, 0.0).astype(np.float32)
    upper_shadow_ratio = np.where(has_trade, (high_raw - np.maximum(open_raw, close_raw)) / rng_t, 0.0).astype(np.float32)
    clv = np.where(has_trade, (close_raw - low_raw) / rng_t, 0.5).astype(np.float32)
    amp_t = np.where(has_trade & (ref_prev_c > 0), (high_raw - low_raw) / ref_prev_c, 0.0).astype(np.float32)

    # Market daily stats (strictly non-ST & days_listed >= 6)
    non_st_tr = has_trade & (~is_st_bool) & (days_listed >= 6) & np.isfinite(ret1)
    n_active = np.maximum(1, np.sum(non_st_tr, axis=1))
    mkt_ew_ret = np.sum(np.where(non_st_tr, ret1, 0.0), axis=1) / n_active
    mkt_up_ratio = np.sum(non_st_tr & (ret1 > 0), axis=1) / n_active
    mkt_zt10 = np.sum(is_zt & non_st_tr & (~is_20_mat), axis=1)
    mkt_zt20 = np.sum(is_zt & non_st_tr & is_20_mat, axis=1)
    mkt_zt_tot = mkt_zt10 + mkt_zt20
    mkt_dt_tot = np.sum(is_dt & non_st_tr, axis=1)
    mkt_amt = np.nansum(np.where(has_trade, amt, 0.0), axis=1) / 1e8  # 亿元
    mkt_amt_ma20 = pd.Series(mkt_amt).rolling(20, min_periods=5).mean().shift(1).to_numpy(dtype=np.float64)
    mkt_amt_ratio20 = np.where(mkt_amt_ma20 > 0, mkt_amt / mkt_amt_ma20, 1.0)

    ew_idx = np.cumprod(1.0 + np.nan_to_num(mkt_ew_ret, nan=0.0))
    ew_s = pd.Series(ew_idx)
    ew_r3 = (ew_s / ew_s.shift(3) - 1.0).to_numpy(dtype=np.float64)
    ew_r5 = (ew_s / ew_s.shift(5) - 1.0).to_numpy(dtype=np.float64)
    ew_r10 = (ew_s / ew_s.shift(10) - 1.0).to_numpy(dtype=np.float64)
    ew_r20 = (ew_s / ew_s.shift(20) - 1.0).to_numpy(dtype=np.float64)
    ew_ma5 = ew_s.rolling(5, min_periods=3).mean().to_numpy(dtype=np.float64)
    ew_ma10 = ew_s.rolling(10, min_periods=5).mean().to_numpy(dtype=np.float64)
    ew_ma20 = ew_s.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
    ew_ma60 = ew_s.rolling(60, min_periods=20).mean().to_numpy(dtype=np.float64)

    dmp = pd.read_parquet(DMP_PARQ, columns=["date", "csi300_close"])
    dmp["date"] = dmp["date"].astype(str).str[:10]
    dmp = dmp.set_index("date").reindex(dates)
    idx_5y = json.load(open(IDX_5Y_JSON, encoding="utf-8"))
    csi300_c = dmp["csi300_close"].to_numpy(dtype=np.float64)
    for ti_d, ds_str in enumerate(dates):
        if not np.isfinite(csi300_c[ti_d]) and ds_str in idx_5y.get("sh000300", {}):
            csi300_c[ti_d] = float(idx_5y["sh000300"][ds_str])
    csi300_c = pd.Series(csi300_c).ffill().bfill().to_numpy(dtype=np.float64)
    csi300_s = pd.Series(csi300_c)
    csi300_ma20 = csi300_s.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
    csi300_r5 = (csi300_s / csi300_s.shift(5) - 1.0).to_numpy(dtype=np.float64)
    csi300_r20 = (csi300_s / csi300_s.shift(20) - 1.0).to_numpy(dtype=np.float64)

    print("[Loader 4/5] Loading SW2 (2015-2026) & KPL plates (2018-2026)...")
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

    # KPL plates: per date -> ordered list of (plate_name, rank_1based, set_of_codes)
    # Exclude non-thematic meta-buckets like '其他', '新股与次新股', '公告', 'ST板块' when ranking thematic plates,
    # while keeping full raw list if needed.
    KPL_META_EXCLUDE = {"其他", "新股与次新股", "次新股", "ST板块", "公告", "复牌", ""}
    kpl_by_date: dict[str, dict[str, Any]] = {}
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt_s = str(o["date"])[:10]
            plates_raw = []
            rk = 0
            c_plates = defaultdict(list)
            for pl in o.get("plates", []):
                pname = str(pl.get("plate", "")).strip()
                stks = pl.get("stocks", [])
                c_set = {str(s[0]).strip().zfill(6) for s in stks if s and s[0]}
                if not c_set or pname in KPL_META_EXCLUDE:
                    continue
                rk += 1
                plates_raw.append((pname, rk, len(c_set), c_set))
                for c6 in c_set:
                    c_plates[c6].append((pname, rk, len(c_set)))
            # Sort strictly by count desc to ensure rank reflects ZT count!
            plates_raw.sort(key=lambda x: (-x[2], x[1]))
            plates_ranked = {}
            c_plates_ranked = defaultdict(list)
            for idx_p, (pname, _, cnt, c_set) in enumerate(plates_raw, 1):
                plates_ranked[pname] = (idx_p, cnt, c_set)
                for c6 in c_set:
                    c_plates_ranked[c6].append((pname, idx_p, cnt))
            kpl_by_date[dt_s] = {"plates": plates_ranked, "code_plates": dict(c_plates_ranked)}

    print("[Loader 5/5] Loading CNINFO + Reg/Tox PIT notices (mode=ro, pub_datetime_cst)...")
    tox_dt_by_code: dict[str, np.ndarray] = {}
    reg_dt_by_code: dict[str, np.ndarray] = {}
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

    for c6, lst in tox_tmp.items():
        tox_dt_by_code[c6] = np.array(sorted(set(lst)), dtype=str)
    for c6, lst in reg_tmp.items():
        reg_dt_by_code[c6] = np.array(sorted(set(lst)), dtype=str)

    out = {
        "dates": dates, "tickers": tickers, "codes": codes,
        "T": T, "N": N, "d2i": d2i, "t2j": t2j, "c2j": c2j,
        "board_id": board_id, "is_20_mat": is_20_mat,
        "open_raw": open_raw, "high_raw": high_raw, "low_raw": low_raw, "close_raw": close_raw,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "adj_close_ff": adj_close_ff, "prev_adj_c": prev_adj_c, "ref_prev_c": ref_prev_c, "qfq": qfq,
        "vol": vol, "amt": amt, "turn": turn, "oshare": oshare, "days_listed": days_listed,
        "has_trade": has_trade, "is_st": is_st_bool, "float_mv": float_mv,
        "zt_px": zt_px, "dt_px": dt_px, "is_zt": is_zt, "touched_zt": touched_zt,
        "is_dt": is_dt, "is_locked_dt": is_locked_dt, "is_one_word": is_one_word, "is_one_word_zt": is_one_word_zt,
        "ret1": ret1, "open_gap": open_gap,
        "ma5": ma5, "ma10": ma10, "ma20": ma20, "r3": r3, "r5": r5, "r20": r20,
        "pos20": pos20, "pos60": pos60,
        "vol_prev_ratio": vol_prev_ratio, "vol_ma5_ratio": vol_ma5_ratio, "vol_ma20_ratio": vol_ma20_ratio,
        "lower_shadow_ratio": lower_shadow_ratio, "upper_shadow_ratio": upper_shadow_ratio,
        "clv": clv, "amp_t": amp_t,
        "mkt_ew_ret": mkt_ew_ret, "mkt_up_ratio": mkt_up_ratio,
        "mkt_zt10": mkt_zt10, "mkt_zt20": mkt_zt20, "mkt_zt_tot": mkt_zt_tot, "mkt_dt_tot": mkt_dt_tot,
        "mkt_amt": mkt_amt, "mkt_amt_ratio20": mkt_amt_ratio20,
        "ew_idx": ew_idx, "ew_r3": ew_r3, "ew_r5": ew_r5, "ew_r10": ew_r10, "ew_r20": ew_r20,
        "ew_ma5": ew_ma5, "ew_ma10": ew_ma10, "ew_ma20": ew_ma20, "ew_ma60": ew_ma60,
        "csi300_c": csi300_c, "csi300_ma20": csi300_ma20, "csi300_r5": csi300_r5, "csi300_r20": csi300_r20,
        "sw2": sw2, "sw2_names": sw2_names, "unk2": unk2,
        "kpl_by_date": kpl_by_date,
        "tox_dt_by_code": tox_dt_by_code, "reg_dt_by_code": reg_dt_by_code,
    }
    if use_cache:
        with open(cache_path, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Loader Done] 10Y PIT data ready in {time.time()-t0:.1f}s ({T} days x {N} tickers).")
    return out

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Core daily price/valuation/index/limit matrix builder (2019-06-01..2026-12-01). Zero yfinance (D12)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
WORK_DIR = SIM / "backtests_astock/rd_new_frontiers_20261202/tail_1455_micro_rev_basket_10r"
CACHE_DIR = WORK_DIR / "_cache"

AD_PARQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA / "a_valuation_isst_pit_2015_2026.parquet"
ST_UNIV_JSON = DATA / "st_universe.json"
DMP_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"

WARMUP_START = "2019-06-01"
EVAL_START = "2020-08-24"
EVAL_END = "2026-12-01"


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


def build_core_panel(max_date: str = EVAL_END, use_cache: bool = True) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = max_date.replace("-", "")
    npz_path = CACHE_DIR / f"core_panel_{tag}.npz"
    meta_path = CACHE_DIR / f"core_meta_{tag}.json"
    if use_cache and npz_path.exists() and meta_path.exists():
        t0 = time.time()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        z = np.load(npz_path, allow_pickle=False)
        d: dict[str, Any] = {k: z[k] for k in z.files}
        d["dates"] = np.array(meta["dates"], dtype=str)
        d["tickers"] = np.array(meta["tickers"], dtype=str)
        d["codes"] = np.array(meta["codes"], dtype=str)
        d["T"] = int(meta["T"])
        d["N"] = int(meta["N"])
        d["d2i"] = {str(x): i for i, x in enumerate(d["dates"])}
        d["t2j"] = {str(x): j for j, x in enumerate(d["tickers"])}
        d["c2j"] = {str(x): j for j, x in enumerate(d["codes"])}
        print(f"[CorePanel Hit] {npz_path.name} loaded in {time.time()-t0:.2f}s ({d['T']}x{d['N']}).")
        return d

    t0 = time.time()
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    ad = pd.read_parquet(AD_PARQ, columns=cols)
    dl = pd.read_parquet(DELIST_PARQ, columns=cols)
    full = pd.concat([ad, dl], ignore_index=True)
    del ad, dl
    full["board_id"] = [classify_board_id(t) for t in full["ticker"].to_numpy()]
    full = full[full["board_id"] > 0].copy()
    full["date_s"] = pd.to_datetime(full["date"]).dt.strftime("%Y-%m-%d")
    full = full[full["date_s"] <= max_date].copy()
    full = full.sort_values(["ticker", "date_s"], kind="mergesort").drop_duplicates(["ticker", "date_s"], keep="first").reset_index(drop=True)
    full["days_listed"] = full.groupby("ticker").cumcount() + 1

    sub = full[full["date_s"] >= WARMUP_START].copy()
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

    val = pd.read_parquet(VAL_PARQ, columns=["date", "ticker", "isST", "float_mv_yi", "total_mv_yi", "peTTM_pit", "pbMRQ_pit", "psTTM_pit"])
    val = val[(val["date"] >= "2019-01-01") & (val["date"] <= max_date) & val["ticker"].isin(t2j)].copy()
    v_ti = val["date"].map(d2i).to_numpy()
    v_tj = val["ticker"].map(t2j).to_numpy()
    ok_v = pd.notna(v_ti) & pd.notna(v_tj)
    v_ti, v_tj = v_ti[ok_v].astype(np.int32), v_tj[ok_v].astype(np.int32)

    is_st = np.full((T, N), np.nan, dtype=np.float32)
    is_st[v_ti, v_tj] = val.loc[ok_v, "isST"].to_numpy(dtype=np.float32)
    is_st_bool = (pd.DataFrame(is_st).ffill().fillna(0.0).to_numpy() > 0.5)
    st_json = json.loads(ST_UNIV_JSON.read_text(encoding="utf-8"))
    st_codes = {str(x)[-6:].zfill(6) for x in (st_json.get("codes", st_json) if isinstance(st_json, dict) else st_json)}
    st_mask_j = np.array([c in st_codes for c in codes], dtype=bool)
    post_val = dates > "2026-11-26"
    if post_val.any():
        is_st_bool[post_val, :] |= st_mask_j[None, :]

    def val_mat(cname: str, ffill_lim: int = 5) -> np.ndarray:
        m = np.full((T, N), np.nan, dtype=np.float32)
        m[v_ti, v_tj] = val.loc[ok_v, cname].to_numpy(dtype=np.float32)
        return pd.DataFrame(m).ffill(limit=ffill_lim).to_numpy(dtype=np.float32)

    raw_fmv = np.full((T, N), np.nan, dtype=np.float32)
    raw_fmv[v_ti, v_tj] = val.loc[ok_v, "float_mv_yi"].to_numpy(dtype=np.float32)
    raw_tmv = np.full((T, N), np.nan, dtype=np.float32)
    raw_tmv[v_ti, v_tj] = val.loc[ok_v, "total_mv_yi"].to_numpy(dtype=np.float32)
    c_ff = pd.DataFrame(np.where(has_trade, close_raw, np.nan)).ffill().to_numpy(dtype=np.float32)
    fsh = pd.DataFrame(np.where(np.isfinite(raw_fmv) & (c_ff > 0), raw_fmv / c_ff, np.nan)).ffill(limit=10).to_numpy(dtype=np.float32)
    tsh = pd.DataFrame(np.where(np.isfinite(raw_tmv) & (c_ff > 0), raw_tmv / c_ff, np.nan)).ffill(limit=10).to_numpy(dtype=np.float32)
    est_fmv = close_raw * oshare / 1e8
    float_mv = np.where(np.isfinite(raw_fmv) & (raw_fmv > 0), raw_fmv, np.where(np.isfinite(fsh), c_ff * fsh, est_fmv)).astype(np.float32)
    total_mv = np.where(np.isfinite(raw_tmv) & (raw_tmv > 0), raw_tmv, np.where(np.isfinite(tsh), c_ff * tsh, float_mv)).astype(np.float32)
    pe_ttm = val_mat("peTTM_pit", 5)
    pb_mrq = val_mat("pbMRQ_pit", 5)
    ps_ttm = val_mat("psTTM_pit", 5)
    del val

    with np.errstate(divide="ignore", invalid="ignore"):
        est_turn = np.where(has_trade & (oshare > 0), vol / oshare * 100.0, np.nan)
    turn_pct = np.where(np.isfinite(turn) & (turn > 0), np.where(turn < 1.0, turn * 100.0, turn), est_turn).astype(np.float32)

    is_20_mat = (board_id[None, :] == 3) | ((board_id[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    st_lim = np.where((~is_20_mat) & (dates[:, None] < "2026-07-06"), 0.05, np.where(is_20_mat, 0.20, 0.10))
    eff_lim = np.where(is_st_bool, st_lim, np.where(is_20_mat, 0.20, 0.10)).astype(np.float32)
    zt_px = round2_arr(ref_prev_c * (1.0 + eff_lim)).astype(np.float32)
    dt_px = round2_arr(ref_prev_c * (1.0 - eff_lim)).astype(np.float32)
    is_zt = has_trade & np.isfinite(zt_px) & (close_raw >= zt_px - 0.005)
    touched_zt = has_trade & np.isfinite(zt_px) & (high_raw >= zt_px - 0.005)
    is_dt = has_trade & np.isfinite(dt_px) & (close_raw <= dt_px + 0.005)
    is_locked_dt = is_dt & (high_raw <= dt_px + 0.005)
    is_one_word = has_trade & (np.abs(high_raw - low_raw) <= 0.005)
    ret1 = np.where(has_trade & (prev_adj_c > 0), adj_close / prev_adj_c - 1.0, np.nan).astype(np.float32)
    open_gap = np.where(has_trade & (prev_adj_c > 0), adj_open / prev_adj_c - 1.0, np.nan).astype(np.float32)

    dmp = pd.read_parquet(DMP_PARQ, columns=["date", "csi300_close", "csi500_close", "csi1000_close", "chinext_close", "sh_comp_close"])
    dmp["date"] = dmp["date"].astype(str).str[:10]
    dmp = dmp.set_index("date").reindex(dates).ffill()

    arrays = {
        "board_id": board_id, "is_20_mat": is_20_mat, "has_trade": has_trade, "is_st": is_st_bool,
        "open_raw": open_raw, "high_raw": high_raw, "low_raw": low_raw, "close_raw": close_raw,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "adj_close_ff": adj_close_ff, "prev_adj_c": prev_adj_c, "qfq": qfq,
        "vol": vol, "amt": amt, "turn_pct": turn_pct, "days_listed": days_listed,
        "float_mv": float_mv, "total_mv": total_mv, "pe_ttm": pe_ttm, "pb_mrq": pb_mrq, "ps_ttm": ps_ttm,
        "zt_px": zt_px, "dt_px": dt_px, "is_zt": is_zt, "touched_zt": touched_zt,
        "is_dt": is_dt, "is_locked_dt": is_locked_dt, "is_one_word": is_one_word,
        "ret1": ret1, "open_gap": open_gap,
        "csi300_c": dmp["csi300_close"].to_numpy(dtype=np.float64),
        "csi500_c": dmp["csi500_close"].to_numpy(dtype=np.float64),
        "csi1000_c": dmp["csi1000_close"].to_numpy(dtype=np.float64),
        "chinext_c": dmp["chinext_close"].to_numpy(dtype=np.float64),
        "sh_comp_c": dmp["sh_comp_close"].to_numpy(dtype=np.float64),
    }
    np.savez(npz_path, **arrays)
    meta_path.write_text(json.dumps({"dates": dates.tolist(), "tickers": tickers.tolist(), "codes": codes.tolist(), "T": T, "N": N}), encoding="utf-8")
    print(f"[CorePanel Built] {T}x{N} ({dates[0]}..{dates[-1]}) in {time.time()-t0:.1f}s -> {npz_path.name}")
    arrays.update({"dates": dates, "tickers": tickers, "codes": codes, "T": T, "N": N, "d2i": d2i, "t2j": t2j, "c2j": c2j})
    return arrays


if __name__ == "__main__":
    d = build_core_panel(use_cache=False)
    print("Check dates:", d["d2i"].get("2020-08-24"), d["d2i"].get("2023-12-31"), d["d2i"].get("2025-06-30"), d["d2i"].get("2026-12-01"))

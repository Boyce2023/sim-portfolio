#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_step1_build_auc_panel.py — Strict PIT Builder for 09:15-09:25 Auction Microstructure Panel
Window: 2026-09-08 .. 2026-11-23 (47 clean trading days after excluding 5 National Day holidays + 2026-11-02 crash day).
Zero yfinance (D12). All SQLite connections strictly mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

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

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
WORK_DIR = SIM / "backtests_astock/rd_new_frontiers_20261202/auction_0920_0925_microstructure"
CACHE_DIR = WORK_DIR / "_cache"

AUCTION_DB = DATA / "auction/auction.db"
AD_PARQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA / "a_valuation_isst_pit_2015_2026.parquet"
MARGIN_PARQ = DATA / "a_margin_pit_2015_2026.parquet"
ZT_TAPE_DB = DATA / "zt_micro_tape_5y_pit.db"
CNINFO_DB = DATA / "cninfo_notices_5y_pit.db"
COMM_DB = DATA / "astock_community_5y_pit.db"
KPL_JSONL = DATA / "kpl_plates_2018_2026_merged.jsonl"
CONCEPT_BIZ_PARQ = DATA / "a_concept_business_pit.parquet"
FLASH_HEAT_PARQ = DATA / "pit_flash_ir_industry_heat_2021_2026.parquet"
FLASH_REG_PARQ = DATA / "pit_flash_ir_regime_daily_2021_2026.parquet"
LHB_BUY_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
ST_UNIV_JSON = DATA / "st_universe.json"
IDX_5Y_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
W2B_DIR = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
V22_WIDE_PARQ = SIM / "backtests_astock/v22_cross_v3_fusion_20261201/data/v22_7strats_v3_wide.parquet"
IND_CSV = DATA / "industry.csv"

HOLIDAY_BAD_DATES = {"2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07"}
PARTIAL_BAD_DATES = {"2026-11-02"}
EXCLUDED_DATES = HOLIDAY_BAD_DATES | PARTIAL_BAD_DATES

RE_LHASA = re.compile(r"(?:拉萨|山南|昌都|东方财富证券.*拉萨)")
RE_INST = re.compile(r"机构专用")
RE_QUANT = re.compile(
    r"(?:华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|开源.*西安西大街|国泰(?:君安|海通).*总部|摩根大通|量化)"
)
RE_FAMOUS = re.compile(
    r"(?:章盟主|方新侠|作手新一|炒股养家|宁波桑田路|赵老哥|欢乐海岸|宁波和源路|上海溧阳路|杭州帮|古北路|交易猿|佛山|益田路|成都|上塘路|新生代|呼家楼|六一中路|消闲派)"
)
TOX_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|风险提示)")
REG_RE = re.compile(r"(?:监管函|关注函|问询函|监管工作函|通报批评|公开谴责)")
REG_EXC = ("回复", "取消", "撤销", "解除", "不予")
ABN_RE = re.compile(r"(?:异常波动|严重异常波动)")
POS_RE = re.compile(r"(?:预增|大幅上升|扭亏|中标|重大合同|回购|增持|战略合作|签订.*协议)")
KPL_META_EXCLUDE = {"其他", "新股与次新股", "次新股", "ST板块", "公告", "复牌", ""}


def classify_board(code: str) -> int:
    c = str(code)[:6].zfill(6)
    if c.startswith(("300", "301", "688", "689")):
        return 2
    if c.startswith(("000", "001", "002", "003", "302", "600", "601", "603", "605")):
        return 1
    return 0


def round2_arr(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 100.0 + 0.5 + 1e-9) / 100.0


def extract_auction_day(con: sqlite3.Connection, dt: str) -> pd.DataFrame:
    """Extract 44 raw auction summary measurements per stock for one trading day dt."""
    rows = con.execute(
        "SELECT code, ts, price, prevclose, vol, amount, bid1, bidsz1, ask1, asksz1 "
        "FROM snapf WHERE date=? ORDER BY code, ts",
        (dt,),
    ).fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(
        rows,
        columns=["code", "ts", "price", "prevclose", "vol", "amount", "bid1", "bidsz1", "ask1", "asksz1"],
    )
    codes = df["code"].to_numpy()
    ts = df["ts"].to_numpy()
    px = df["price"].to_numpy(dtype=np.float64)
    pc = df["prevclose"].to_numpy(dtype=np.float64)
    vol = df["vol"].to_numpy(dtype=np.float64)
    amt = df["amount"].to_numpy(dtype=np.float64)
    bid1 = df["bid1"].to_numpy(dtype=np.float64)
    bsz = df["bidsz1"].to_numpy(dtype=np.float64)
    ask1 = df["ask1"].to_numpy(dtype=np.float64)
    asz = df["asksz1"].to_numpy(dtype=np.float64)

    # Group boundaries by sorted code
    _, idx_start, counts = np.unique(codes, return_index=True, return_counts=True)
    # Sort idx_start to preserve original order if np.unique sorted codes
    order = np.argsort(idx_start)
    idx_start = idx_start[order]
    counts = counts[order]
    m = len(idx_start)
    out_recs: list[dict[str, Any]] = []

    for i in range(m):
        s = int(idx_start[i])
        e = s + int(counts[i])
        c6 = str(codes[s]).zfill(6)
        t_arr = ts[s:e]
        p_arr = px[s:e]
        pc_val = float(pc[s])
        v_arr = vol[s:e]
        a_arr = amt[s:e]
        b1_arr = bid1[s:e]
        bs_arr = bsz[s:e]
        a1_arr = ask1[s:e]
        as_arr = asz[s:e]

        if not (np.isfinite(pc_val) and pc_val > 0):
            valid_pc = pc[s:e]
            valid_pc = valid_pc[np.isfinite(valid_pc) & (valid_pc > 0)]
            pc_val = float(valid_pc[0]) if len(valid_pc) > 0 else np.nan

        # Phase 1: pre-09:20 virtual (vol==0, ts < 09:20:00, px > 0)
        m_p1 = (t_arr < "09:20:00") & (v_arr == 0) & (p_arr > 0)
        # Phase 2: 09:20..09:25:00 pre-match virtual (vol==0, 09:20:00 <= ts <= 09:25:00, px > 0)
        m_p2 = (t_arr >= "09:20:00") & (t_arr <= "09:25:00") & (v_arr == 0) & (p_arr > 0)
        m_p2a = m_p2 & (t_arr < "09:24:00")
        m_p2b = m_p2 & (t_arr >= "09:24:00")
        # Phase 3: cleared auction print (vol > 0, or ts >= 09:25:03)
        m_p3_vol = (v_arr > 0) & (p_arr > 0)
        if np.any(m_p3_vol):
            idx3 = int(np.where(m_p3_vol)[0][-1])
        else:
            m_p3_ts = (t_arr >= "09:25:03") & (p_arr > 0)
            idx3 = int(np.where(m_p3_ts)[0][-1]) if np.any(m_p3_ts) else int(e - s - 1)

        open_px = float(p_arr[idx3]) if p_arr[idx3] > 0 else np.nan
        auc_vol = float(v_arr[idx3])
        auc_amt_rmb = float(a_arr[idx3]) * 1e4  # snapf amount is in 万元
        post_bid1 = float(b1_arr[idx3])
        post_bidsz1 = float(bs_arr[idx3])
        post_ask1 = float(a1_arr[idx3])
        post_asksz1 = float(as_arr[idx3])

        # Phase 1 metrics
        if np.any(m_p1):
            p1_p = p_arr[m_p1]
            p1_v = bs_arr[m_p1]
            p1_px_first, p1_px_max, p1_px_min, p1_px_last = float(p1_p[0]), float(np.max(p1_p)), float(np.min(p1_p)), float(p1_p[-1])
            p1_vvol_first, p1_vvol_max, p1_vvol_last = float(p1_v[0]), float(np.max(p1_v)), float(p1_v[-1])
            p1_vamt_max = float(np.max(p1_p * p1_v * 100.0))
        else:
            p1_px_first = p1_px_max = p1_px_min = p1_px_last = np.nan
            p1_vvol_first = p1_vvol_max = p1_vvol_last = p1_vamt_max = np.nan

        # Phase 2 metrics (pre-match non-cancellable)
        if np.any(m_p2):
            p2_p = p_arr[m_p2]
            p2_v = bs_arr[m_p2]
            p2_t = t_arr[m_p2]
            p2_px_first, p2_px_last = float(p2_p[0]), float(p2_p[-1])
            p2_px_max, p2_px_min = float(np.max(p2_p)), float(np.min(p2_p))
            p2_vvol_first, p2_vvol_last = float(p2_v[0]), float(p2_v[-1])
            p2_vamt_first = p2_px_first * p2_vvol_first * 100.0
            p2_vamt_last = p2_px_last * p2_vvol_last * 100.0

            # Stepwise trajectory dynamics in Phase 2
            if len(p2_p) >= 2:
                dp = np.diff(p2_p)
                dv = np.diff(p2_v)
                nz = dp != 0
                up_steps = int(np.sum(dp > 0))
                dn_steps = int(np.sum(dp < 0))
                mono_up_ratio = up_steps / (up_steps + dn_steps) if (up_steps + dn_steps) > 0 else 0.5
                all_step_up_ratio = float(np.mean(dp >= 0)) - float(np.mean(dp < 0))
                vol_mono_up_ratio = float(np.mean(dv > 0))
                # Max drawdown during 09:20..09:25:00
                run_max = np.maximum.accumulate(p2_p)
                max_dd_0920 = float(np.max((run_max - p2_p) / pc_val)) if (np.isfinite(pc_val) and pc_val > 0) else 0.0
            else:
                mono_up_ratio = 0.5
                all_step_up_ratio = 0.0
                vol_mono_up_ratio = 0.5
                max_dd_0920 = 0.0

            # 09:23:42 (end of Phase 2a)
            if np.any(m_p2a):
                p2a_px_last = float(p_arr[m_p2a][-1])
                p2a_vvol_last = float(bs_arr[m_p2a][-1])
                p2a_vamt_last = p2a_px_last * p2a_vvol_last * 100.0
            else:
                p2a_px_last, p2a_vvol_last, p2a_vamt_last = p2_px_first, p2_vvol_first, p2_vamt_first

            # 09:24:24 / 09:24:30 / 09:24:45
            if np.any(m_p2b):
                p2b_p = p_arr[m_p2b]
                p2b_v = bs_arr[m_p2b]
                p2b_t = t_arr[m_p2b]
                p2b_px_first = float(p2b_p[0])
                p2b_vvol_first = float(p2b_v[0])
                # nearest <= 09:24:33
                idx_30 = np.where(p2b_t <= "09:24:33")[0]
                i30 = int(idx_30[-1]) if len(idx_30) > 0 else 0
                p2b_px_30s = float(p2b_p[i30])
                p2b_vvol_30s = float(p2b_v[i30])
                p2b_vamt_30s = p2b_px_30s * p2b_vvol_30s * 100.0
                # nearest <= 09:24:45
                idx_45 = np.where(p2b_t <= "09:24:45")[0]
                i45 = int(idx_45[-1]) if len(idx_45) > 0 else i30
                p2b_px_45s = float(p2b_p[i45])
            else:
                p2b_px_first, p2b_vvol_first = p2a_px_last, p2a_vvol_last
                p2b_px_30s, p2b_vvol_30s, p2b_vamt_30s = p2a_px_last, p2a_vvol_last, p2a_vamt_last
                p2b_px_45s = p2_px_last
        else:
            p2_px_first = p2_px_last = p2_px_max = p2_px_min = np.nan
            p2_vvol_first = p2_vvol_last = p2_vamt_first = p2_vamt_last = np.nan
            p2a_px_last = p2a_vvol_last = p2a_vamt_last = np.nan
            p2b_px_first = p2b_vvol_first = p2b_px_30s = p2b_vvol_30s = p2b_vamt_30s = p2b_px_45s = np.nan
            mono_up_ratio = vol_mono_up_ratio = 0.5
            all_step_up_ratio = max_dd_0920 = 0.0

        out_recs.append(
            {
                "date": dt,
                "code": c6,
                "snap_prevclose": pc_val,
                "snap_open_px": open_px,
                "auc_vol": auc_vol,
                "auc_amt_rmb": auc_amt_rmb,
                "post_bid1": post_bid1,
                "post_bidsz1": post_bidsz1,
                "post_ask1": post_ask1,
                "post_asksz1": post_asksz1,
                "p1_px_first": p1_px_first,
                "p1_px_max": p1_px_max,
                "p1_px_min": p1_px_min,
                "p1_px_last": p1_px_last,
                "p1_vvol_first": p1_vvol_first,
                "p1_vvol_max": p1_vvol_max,
                "p1_vvol_last": p1_vvol_last,
                "p1_vamt_max": p1_vamt_max,
                "p2_px_first": p2_px_first,
                "p2_px_last": p2_px_last,
                "p2_px_max": p2_px_max,
                "p2_px_min": p2_px_min,
                "p2_vvol_first": p2_vvol_first,
                "p2_vvol_last": p2_vvol_last,
                "p2_vamt_first": p2_vamt_first,
                "p2_vamt_last": p2_vamt_last,
                "p2a_px_last": p2a_px_last,
                "p2a_vvol_last": p2a_vvol_last,
                "p2a_vamt_last": p2a_vamt_last,
                "p2b_px_first": p2b_px_first,
                "p2b_vvol_first": p2b_vvol_first,
                "p2b_px_30s": p2b_px_30s,
                "p2b_vvol_30s": p2b_vvol_30s,
                "p2b_vamt_30s": p2b_vamt_30s,
                "p2b_px_45s": p2b_px_45s,
                "mono_up_ratio": mono_up_ratio,
                "all_step_up_ratio": all_step_up_ratio,
                "vol_mono_up_ratio": vol_mono_up_ratio,
                "max_dd_0920": max_dd_0920,
            }
        )
    return pd.DataFrame(out_recs)


def _rolling_sum_mat(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).sum().to_numpy(dtype=np.float32)


def _rolling_mean_mat(arr: np.ndarray, w: int, min_p: int = 1) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=min_p).mean().to_numpy(dtype=np.float32)


def _rolling_max_mat(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).max().to_numpy(dtype=np.float32)


def _rolling_min_mat(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=1).min().to_numpy(dtype=np.float32)


def _rolling_std_mat(arr: np.ndarray, w: int, min_p: int = 5) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=min_p).std().to_numpy(dtype=np.float32)


def build_panel(truncate_date: str | None = None, use_cache: bool = True) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"_trunc_{truncate_date}" if truncate_date else ""
    panel_parq = CACHE_DIR / f"auc_master_panel{tag}.parquet"
    meta_json = CACHE_DIR / f"auc_panel_meta{tag}.json"
    if use_cache and panel_parq.exists() and meta_json.exists() and not truncate_date:
        t0 = time.time()
        df = pd.read_parquet(panel_parq)
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        print(f"[Step1 Cache Hit] Loaded {len(df)} rows across {len(meta['clean_dates'])} clean days in {time.time()-t0:.2f}s.")
        return {"df": df, "meta": meta}

    t0 = time.time()
    print("[Step1 1/7] Extracting 09:15-09:25 microstructure from auction.db (mode=ro)...")
    con_a = sqlite3.connect(f"file:{AUCTION_DB}?mode=ro", uri=True)
    raw_dates = sorted([r[0] for r in con_a.execute("SELECT DISTINCT date FROM snapf")])
    if truncate_date:
        raw_dates = [d for d in raw_dates if d <= truncate_date]
    clean_dates = [d for d in raw_dates if d not in EXCLUDED_DATES]

    auc_cache_parq = CACHE_DIR / f"auc_raw_47d{tag}.parquet"
    if use_cache and auc_cache_parq.exists() and not truncate_date:
        auc_df = pd.read_parquet(auc_cache_parq)
    else:
        parts = []
        for dt in clean_dates:
            parts.append(extract_auction_day(con_a, dt))
        auc_df = pd.concat(parts, ignore_index=True)
        if not truncate_date:
            auc_df.to_parquet(auc_cache_parq, index=False)
    con_a.close()
    print(f"  -> Auction extracted: {len(auc_df)} rows across {len(clean_dates)} clean days ({time.time()-t0:.2f}s)")

    print("[Step1 2/7] Loading daily price matrix (a_daily + delisted, 2025-07-01..)...")
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    ad = pd.read_parquet(AD_PARQ, columns=cols)
    dl = pd.read_parquet(DELIST_PARQ, columns=cols)
    daily = pd.concat([ad, dl], ignore_index=True)
    del ad, dl
    daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    daily["code"] = daily["ticker"].str[:6].str.zfill(6)
    daily["board"] = [classify_board(c) for c in daily["code"].to_numpy()]
    daily = daily[daily["board"] > 0].copy()
    if truncate_date:
        daily = daily[daily["date"] <= truncate_date].copy()

    # Exact listing age from full history before slicing 2025-07-01
    daily = daily.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    daily["days_listed"] = daily.groupby("code").cumcount() + 1
    daily = daily[daily["date"] >= "2025-07-01"].copy()

    na_q = daily["qfq_factor"].isna() | (daily["qfq_factor"] <= 0)
    if na_q.any():
        daily.loc[na_q, "qfq_factor"] = 1.0
        daily.loc[na_q, "adj_close"] = daily.loc[na_q, "close"]

    dates_all = np.array(sorted(daily["date"].unique()), dtype=str)
    codes_all = np.array(sorted(daily["code"].unique()), dtype=str)
    T, N = len(dates_all), len(codes_all)
    d2i = {str(d): i for i, d in enumerate(dates_all)}
    c2j = {str(c): j for j, c in enumerate(codes_all)}
    board_arr = np.array([classify_board(c) for c in codes_all], dtype=np.int8)
    lim_arr = np.where(board_arr == 2, 0.20, 0.10).astype(np.float64)

    ti = daily["date"].map(d2i).to_numpy(dtype=np.int32)
    tj = daily["code"].map(c2j).to_numpy(dtype=np.int32)

    def _mat(col: str, dtype=np.float32, fill=np.nan) -> np.ndarray:
        m = np.full((T, N), fill, dtype=dtype)
        m[ti, tj] = daily[col].to_numpy(dtype=dtype, copy=False)
        return m

    open_raw = _mat("open")
    high_raw = _mat("high")
    low_raw = _mat("low")
    close_raw = _mat("close")
    adj_close = _mat("adj_close")
    qfq = _mat("qfq_factor")
    vol = _mat("volume", fill=0.0)
    amt = _mat("amount", fill=0.0)
    turn = _mat("turn")
    oshare = _mat("oshare")
    days_listed = _mat("days_listed", dtype=np.int32, fill=0)

    has_trade = np.isfinite(close_raw) & (close_raw > 0) & (vol > 0) & np.isfinite(open_raw) & (open_raw > 0)
    adj_open = np.where(has_trade & (qfq > 0), open_raw / qfq, np.nan).astype(np.float32)
    adj_high = np.where(has_trade & (qfq > 0), high_raw / qfq, np.nan).astype(np.float32)
    adj_low = np.where(has_trade & (qfq > 0), low_raw / qfq, np.nan).astype(np.float32)

    # Forward-fill last traded adj_close & qfq to handle suspensions cleanly for prev_close
    adj_close_ff = pd.DataFrame(np.where(has_trade, adj_close, np.nan)).ffill().to_numpy(dtype=np.float32)
    qfq_ff = pd.DataFrame(np.where(has_trade & (qfq > 0), qfq, np.nan)).ffill().to_numpy(dtype=np.float32)
    prev_adj_close = np.vstack([np.full((1, N), np.nan, dtype=np.float32), adj_close_ff[:-1]])
    prev_raw_equiv = np.where(np.isfinite(prev_adj_close) & (qfq_ff > 0), prev_adj_close * qfq_ff, np.nan).astype(np.float64)

    zt_px = round2_arr(prev_raw_equiv * (1.0 + lim_arr[None, :]))
    dt_px = round2_arr(prev_raw_equiv * (1.0 - lim_arr[None, :]))
    is_zt = has_trade & np.isfinite(zt_px) & (close_raw >= zt_px - 0.005)
    is_dt = has_trade & np.isfinite(dt_px) & (close_raw <= dt_px + 0.005)
    is_locked_dt = is_dt & (high_raw <= dt_px + 0.005)
    is_one_word_zt = is_zt & (low_raw >= zt_px - 0.005)

    ret1 = np.where(has_trade & (prev_adj_close > 0), adj_close / prev_adj_close - 1.0, np.nan).astype(np.float32)
    sellable_close = has_trade & (~is_locked_dt)
    sellable_open = has_trade & np.isfinite(dt_px) & (open_raw > dt_px + 0.005)

    # Precompute daily technical matrices (all shifted to <= T-1 later when extracting for day T)
    ma5 = _rolling_mean_mat(adj_close_ff, 5, 3)
    ma10 = _rolling_mean_mat(adj_close_ff, 10, 5)
    ma20 = _rolling_mean_mat(adj_close_ff, 20, 10)
    ma60 = _rolling_mean_mat(adj_close_ff, 60, 20)
    ma120 = _rolling_mean_mat(adj_close_ff, 120, 40)
    amt5 = _rolling_mean_mat(np.where(has_trade, amt, np.nan), 5, 2)
    amt20 = _rolling_mean_mat(np.where(has_trade, amt, np.nan), 20, 5)
    turn5 = _rolling_mean_mat(np.where(has_trade, turn, np.nan), 5, 2)
    turn20 = _rolling_mean_mat(np.where(has_trade, turn, np.nan), 20, 5)
    hi20 = _rolling_max_mat(np.where(has_trade, adj_high, np.nan), 20)
    lo20 = _rolling_min_mat(np.where(has_trade, adj_low, np.nan), 20)
    hi60 = _rolling_max_mat(np.where(has_trade, adj_high, np.nan), 60)
    lo60 = _rolling_min_mat(np.where(has_trade, adj_low, np.nan), 60)
    hi120 = _rolling_max_mat(np.where(has_trade, adj_high, np.nan), 120)
    lo120 = _rolling_min_mat(np.where(has_trade, adj_low, np.nan), 120)
    hi250 = _rolling_max_mat(np.where(has_trade, adj_high, np.nan), 250)
    lo250 = _rolling_min_mat(np.where(has_trade, adj_low, np.nan), 250)
    std20 = _rolling_std_mat(ret1, 20, 10)
    zt5 = _rolling_sum_mat(is_zt.astype(np.float32), 5)
    zt20 = _rolling_sum_mat(is_zt.astype(np.float32), 20)
    zt60 = _rolling_sum_mat(is_zt.astype(np.float32), 60)
    zt120 = _rolling_sum_mat(is_zt.astype(np.float32), 120)
    dt20 = _rolling_sum_mat(is_dt.astype(np.float32), 20)
    is_yang = has_trade & (adj_close > adj_open)
    yang5 = _rolling_sum_mat(is_yang.astype(np.float32), 5)

    # ZT streak & days since last ZT
    zt_streak = np.zeros((T, N), dtype=np.int16)
    days_since_zt = np.full((T, N), 999, dtype=np.int16)
    cur_s = np.zeros(N, dtype=np.int16)
    cur_d = np.full(N, 999, dtype=np.int16)
    for t in range(T):
        z = is_zt[t] & has_trade[t]
        cur_s = np.where(z, cur_s + 1, 0).astype(np.int16)
        cur_d = np.where(z, 0, np.minimum(999, cur_d + 1)).astype(np.int16)
        zt_streak[t] = cur_s
        days_since_zt[t] = cur_d
    streak_max_20 = _rolling_max_mat(zt_streak.astype(np.float32), 20)

    print("[Step1 3/7] Loading Valuation/ST, Margin, SW2, CSI300...")
    val = pd.read_parquet(
        VAL_PARQ,
        columns=["date", "code", "float_mv_yi", "total_mv_yi", "isST", "peTTM_pit", "pbMRQ_pit", "psTTM_pit"],
        filters=[("date", ">=", "2025-07-01")],
    )
    if truncate_date:
        val = val[val["date"] <= truncate_date]
    val["code"] = val["code"].astype(str).str.zfill(6)
    val = val[val["code"].isin(c2j) & val["date"].isin(d2i)].copy()
    vti = val["date"].map(d2i).to_numpy(dtype=np.int32)
    vtj = val["code"].map(c2j).to_numpy(dtype=np.int32)
    float_mv_mat = np.full((T, N), np.nan, dtype=np.float32)
    total_mv_mat = np.full((T, N), np.nan, dtype=np.float32)
    isst_mat = np.zeros((T, N), dtype=bool)
    pe_mat = np.full((T, N), np.nan, dtype=np.float32)
    pb_mat = np.full((T, N), np.nan, dtype=np.float32)
    ps_mat = np.full((T, N), np.nan, dtype=np.float32)
    float_mv_mat[vti, vtj] = val["float_mv_yi"].to_numpy(dtype=np.float32)
    total_mv_mat[vti, vtj] = val["total_mv_yi"].to_numpy(dtype=np.float32)
    isst_mat[vti, vtj] = val["isST"].fillna(False).to_numpy(dtype=bool)
    pe_mat[vti, vtj] = val["peTTM_pit"].to_numpy(dtype=np.float32)
    pb_mat[vti, vtj] = val["pbMRQ_pit"].to_numpy(dtype=np.float32)
    ps_mat[vti, vtj] = val["psTTM_pit"].to_numpy(dtype=np.float32)
    del val

    # st_universe.json fallback
    st_codes_extra = set()
    if ST_UNIV_JSON.exists():
        st_j = json.loads(ST_UNIV_JSON.read_text(encoding="utf-8"))
        if isinstance(st_j, dict):
            for k in st_j.get("st_codes", st_j.keys()):
                if len(str(k)) >= 6:
                    st_codes_extra.add(str(k)[:6].zfill(6))
        elif isinstance(st_j, list):
            for k in st_j:
                st_codes_extra.add(str(k)[:6].zfill(6))

    # Margin PIT
    mar = pd.read_parquet(
        MARGIN_PARQ,
        columns=["pit_avail_date", "code", "rzye", "rzjme", "rzyezb"],
        filters=[("pit_avail_date", ">=", "2025-07-01")],
    )
    if truncate_date:
        mar = mar[mar["pit_avail_date"] <= truncate_date]
    mar["code"] = mar["code"].astype(str).str.zfill(6)
    mar = mar[mar["code"].isin(c2j) & mar["pit_avail_date"].isin(d2i)].drop_duplicates(["pit_avail_date", "code"], keep="last")
    mti = mar["pit_avail_date"].map(d2i).to_numpy(dtype=np.int32)
    mtj = mar["code"].map(c2j).to_numpy(dtype=np.int32)
    rzye_mat = np.zeros((T, N), dtype=np.float32)
    rzjme_mat = np.zeros((T, N), dtype=np.float32)
    rzyezb_mat = np.zeros((T, N), dtype=np.float32)
    rzye_mat[mti, mtj] = mar["rzye"].fillna(0).to_numpy(dtype=np.float32)
    rzjme_mat[mti, mtj] = mar["rzjme"].fillna(0).to_numpy(dtype=np.float32)
    rzyezb_mat[mti, mtj] = mar["rzyezb"].fillna(0).to_numpy(dtype=np.float32)
    del mar

    # SW2 map from wave2b (plus industry.csv fallback)
    sv = json.loads((W2B_DIR / "sw_vocab.json").read_text(encoding="utf-8"))
    sw2_vocab = sv["sw2"]
    w_dates = np.load(W2B_DIR / "dates.npy")
    w_codes = np.load(W2B_DIR / "codes.npy")
    w_sw2 = np.load(W2B_DIR / "sw_l2.npy", mmap_mode="r")
    last_w_idx = int(np.searchsorted(w_dates, "2026-11-23", side="right") - 1)
    sw2_by_code: dict[str, str] = {}
    for idx_w, wc in enumerate(w_codes):
        sid = int(w_sw2[min(last_w_idx, len(w_dates) - 1), idx_w])
        if 0 <= sid < len(sw2_vocab):
            sw2_by_code[str(wc).zfill(6)] = sw2_vocab[sid]
    if IND_CSV.exists():
        ind_df = pd.read_csv(IND_CSV, usecols=["code", "industry"]).dropna()
        for r in ind_df.itertuples(index=False):
            c6 = str(r.code)[-6:].zfill(6)
            if c6 not in sw2_by_code:
                sw2_by_code[c6] = str(r.industry)
    sw2_arr = np.array([sw2_by_code.get(str(c), "UNKNOWN") for c in codes_all], dtype=object)

    # CSI300 benchmark
    idx_j = json.loads(IDX_5Y_JSON.read_text(encoding="utf-8"))
    raw_csi = idx_j["sh000300"]
    if isinstance(raw_csi, dict):
        csi_map = {str(k)[:10]: float(v) for k, v in raw_csi.items()}
    else:
        csi_map = {str(x["date"])[:10]: float(x["close"]) for x in raw_csi}
    csi_close = np.array([csi_map.get(str(d), np.nan) for d in dates_all], dtype=np.float64)
    csi_ret1 = np.zeros(T, dtype=np.float64)
    csi_ret5 = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        if np.isfinite(csi_close[t]) and np.isfinite(csi_close[t - 1]) and csi_close[t - 1] > 0:
            csi_ret1[t] = csi_close[t] / csi_close[t - 1] - 1.0
        if t >= 5 and np.isfinite(csi_close[t]) and np.isfinite(csi_close[t - 5]) and csi_close[t - 5] > 0:
            csi_ret5[t] = csi_close[t] / csi_close[t - 5] - 1.0

    # Market daily breadth stats (at T, shifted to T-1 when joining to day T)
    mkt_up_ratio = np.nanmean((ret1 > 0).astype(np.float32) * np.where(has_trade, 1.0, np.nan), axis=1)
    mkt_ew_ret1 = np.nanmean(np.where(has_trade, ret1, np.nan), axis=1)
    mkt_ew_ret5 = pd.Series(1.0 + np.nan_to_num(mkt_ew_ret1, nan=0.0)).rolling(5).apply(lambda x: np.prod(x) - 1.0, raw=True).fillna(0.0).to_numpy()
    mkt_zt_tot = np.sum(is_zt, axis=1).astype(np.float32)
    mkt_zt10 = np.sum(is_zt[:, board_arr == 1], axis=1).astype(np.float32)
    mkt_zt20 = np.sum(is_zt[:, board_arr == 2], axis=1).astype(np.float32)
    mkt_dt_tot = np.sum(is_dt, axis=1).astype(np.float32)
    touch_zt = has_trade & np.isfinite(zt_px) & (high_raw >= zt_px - 0.005)
    mkt_touch_zt = np.sum(touch_zt, axis=1).astype(np.float32)
    mkt_zhaban_rate = np.where(mkt_touch_zt > 0, (mkt_touch_zt - mkt_zt_tot) / mkt_touch_zt, 0.0)
    mkt_amt_tril = np.sum(np.where(has_trade, amt, 0.0), axis=1) / 1e12

    # SW2 daily ret & zt counts
    unique_sw2 = sorted(set(sw2_arr) - {"UNKNOWN"})
    sw2_to_id = {s: k for k, s in enumerate(unique_sw2)}
    sw2_id_arr = np.array([sw2_to_id.get(s, -1) for s in sw2_arr], dtype=np.int32)
    K_sw = len(unique_sw2)
    sw2_ret1_mat = np.zeros((T, K_sw), dtype=np.float32)
    sw2_zt_mat = np.zeros((T, K_sw), dtype=np.float32)
    sw2_up_mat = np.zeros((T, K_sw), dtype=np.float32)
    sw2_amt_mat = np.zeros((T, K_sw), dtype=np.float32)
    for k in range(K_sw):
        cols_k = np.where(sw2_id_arr == k)[0]
        if len(cols_k) == 0:
            continue
        r_k = np.where(has_trade[:, cols_k], ret1[:, cols_k], np.nan)
        sw2_ret1_mat[:, k] = np.nanmean(r_k, axis=1)
        sw2_zt_mat[:, k] = np.sum(is_zt[:, cols_k], axis=1)
        sw2_up_mat[:, k] = np.nanmean((r_k > 0).astype(np.float32) * np.where(has_trade[:, cols_k], 1.0, np.nan), axis=1)
        sw2_amt_mat[:, k] = np.sum(np.where(has_trade[:, cols_k], amt[:, cols_k], 0.0), axis=1)
    sw2_ret1_mat = np.nan_to_num(sw2_ret1_mat, nan=0.0)
    sw2_ret3_mat = _rolling_sum_mat(sw2_ret1_mat, 3)
    sw2_ret5_mat = _rolling_sum_mat(sw2_ret1_mat, 5)
    sw2_ret20_mat = _rolling_sum_mat(sw2_ret1_mat, 20)
    sw2_amt_share_mat = sw2_amt_mat / (np.sum(sw2_amt_mat, axis=1, keepdims=True) + 1.0)

    print("[Step1 4/7] Loading ZT Tape, LHB, KPL, Flash Heat, ConceptBiz, CNINFO, Community...")
    # ZT micro tape (strictly trade_date <= T-1)
    con_zt = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    zt_rows = con_zt.execute(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, board_count, open_board_count "
        "FROM zt_micro_tape WHERE trade_date >= '2025-07-01' AND trade_date <= ?",
        (truncate_date or "2026-11-25",),
    ).fetchall()
    con_zt.close()
    zt_map: dict[tuple[str, str], tuple[float, float, int, int]] = {}
    for td, sc, fst, sa, bc, obc in zt_rows:
        c6 = str(sc).zfill(6)
        mins = 360.0
        if fst and len(str(fst)) >= 5:
            try:
                hh, mm = int(str(fst)[:2]), int(str(fst)[3:5])
                mins = (hh - 9) * 60 + (mm - 30)
                if hh >= 13:
                    mins -= 90
                mins = float(max(0, min(240, mins)))
            except Exception:
                mins = 120.0
        zt_map[(str(td), c6)] = (mins, float(sa or 0.0) / 1e8, int(bc or 1), int(obc or 0))

    # LHB buy/sell
    lhb_b = pd.read_parquet(LHB_BUY_PARQ)
    lhb_s = pd.read_parquet(LHB_SELL_PARQ)
    lhb_b["dt"] = lhb_b["TRADE_DATE"].astype(str).str[:10]
    lhb_s["dt"] = lhb_s["TRADE_DATE"].astype(str).str[:10]
    win_lo = "2025-12-01"
    win_hi = truncate_date or "2026-11-25"
    lhb_b = lhb_b[(lhb_b["dt"] >= win_lo) & (lhb_b["dt"] <= win_hi)].copy()
    lhb_s = lhb_s[(lhb_s["dt"] >= win_lo) & (lhb_s["dt"] <= win_hi)].copy()
    lhb_all = pd.concat([lhb_b.assign(_side="B"), lhb_s.assign(_side="S")], ignore_index=True)
    lhb_all["c6"] = lhb_all["SECURITY_CODE"].astype(str).str.zfill(6)
    lhb_all["dept"] = lhb_all["OPERATEDEPT_NAME"].fillna("").astype(str)
    lhb_all["is_lhasa"] = lhb_all["dept"].str.contains(RE_LHASA, regex=True)
    lhb_all["is_inst"] = lhb_all["dept"].str.contains(RE_INST, regex=True)
    lhb_all["is_quant"] = lhb_all["dept"].str.contains(RE_QUANT, regex=True)
    lhb_all["is_famous"] = lhb_all["dept"].str.contains(RE_FAMOUS, regex=True)
    lhb_all["buy_v"] = lhb_all["BUY"].fillna(0).astype(float)
    lhb_all["sell_v"] = lhb_all["SELL"].fillna(0).astype(float)
    lhb_all["net_v"] = lhb_all["NET"].fillna(0).astype(float)

    # Aggregate daily LHB per (dt, code)
    lhb_daily: dict[tuple[str, str], dict[str, float]] = {}
    for (dt, c6), g in lhb_all.groupby(["dt", "c6"], sort=False):
        b_tot = float(g[g["_side"] == "B"]["buy_v"].sum())
        s_tot = float(g[g["_side"] == "S"]["sell_v"].sum())
        net_tot = b_tot - s_tot
        lhasa_amt = float((g["buy_v"] + g["sell_v"])[g["is_lhasa"]].sum())
        tot_trd = float((g["buy_v"] + g["sell_v"]).sum()) + 1.0
        inst_net = float(g[g["is_inst"]]["net_v"].sum())
        inst_bcnt = int(g[(g["_side"] == "B") & g["is_inst"]].shape[0])
        lhasa_cnt = int(g["is_lhasa"].sum())
        quant_amt = float((g["buy_v"] + g["sell_v"])[g["is_quant"]].sum())
        famous_cnt = int(g[(g["_side"] == "B") & g["is_famous"]].shape[0])
        b_rows = g[g["_side"] == "B"]["buy_v"].sort_values(ascending=False)
        top1_share = float(b_rows.iloc[0] / (b_tot + 1.0)) if len(b_rows) > 0 else 0.0
        lhb_daily[(dt, c6)] = {
            "net_yi": net_tot / 1e8,
            "tot_yi": tot_trd / 1e8,
            "inst_net_yi": inst_net / 1e8,
            "inst_bcnt": inst_bcnt,
            "lhasa_amt": lhasa_amt,
            "tot_trd": tot_trd,
            "lhasa_cnt": lhasa_cnt,
            "quant_amt": quant_amt,
            "famous_cnt": famous_cnt,
            "top1_share": top1_share,
        }
    del lhb_b, lhb_s, lhb_all

    # KPL plates (strictly date <= T-1)
    kpl_stock_day: dict[tuple[str, str], tuple[int, int]] = {}
    if KPL_JSONL.exists():
        with open(KPL_JSONL, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                dt = str(obj.get("date", ""))[:10]
                if dt < "2026-08-01" or (truncate_date and dt > truncate_date):
                    continue
                cnt_map: dict[str, int] = defaultdict(int)
                max_sz_map: dict[str, int] = defaultdict(int)
                for pl in obj.get("plates", []):
                    pnm = str(pl.get("plate", ""))
                    if pnm in KPL_META_EXCLUDE:
                        continue
                    stks = pl.get("stocks", [])
                    sz = len(stks)
                    for st in stks:
                        c6 = str(st[0]).zfill(6)
                        cnt_map[c6] += 1
                        if sz > max_sz_map[c6]:
                            max_sz_map[c6] = sz
                for c6 in cnt_map:
                    kpl_stock_day[(dt, c6)] = (cnt_map[c6], max_sz_map[c6])

    # Flash IR industry heat (_t1 columns for date T) & regime
    fh = pd.read_parquet(
        FLASH_HEAT_PARQ,
        columns=[
            "trade_date", "theme_layer", "theme_name",
            "flash_share_t1", "heat_z_60d_t1", "mainline_20d_z120_t1",
            "ir_surge_z_60d_t1", "flash_x_ir_resonance_t1",
            "inst_ind_lead_z_t1", "retail_lag_z_t1", "inst_lead_minus_retail_lag_t1",
            "broker_report_share_t1",
        ],
        filters=[("trade_date", ">=", "2026-08-20"), ("theme_layer", "==", "SW2")],
    )
    if truncate_date:
        fh = fh[fh["trade_date"] <= truncate_date]
    fh_map: dict[tuple[str, str], dict[str, float]] = {}
    for r in fh.itertuples(index=False):
        fh_map[(str(r.trade_date), str(r.theme_name))] = {
            "flash_share_t1": float(r.flash_share_t1 or 0.0),
            "heat_z_60d_t1": float(r.heat_z_60d_t1 or 0.0),
            "mainline_20d_z120_t1": float(r.mainline_20d_z120_t1 or 0.0),
            "ir_surge_z_60d_t1": float(r.ir_surge_z_60d_t1 or 0.0),
            "flash_x_ir_res_t1": float(r.flash_x_ir_resonance_t1 or 0.0),
            "inst_ind_lead_t1": float(r.inst_ind_lead_z_t1 or 0.0),
            "retail_lag_t1": float(r.retail_lag_z_t1 or 0.0),
            "inst_minus_ret_t1": float(r.inst_lead_minus_retail_lag_t1 or 0.0),
            "broker_share_t1": float(r.broker_report_share_t1 or 0.0),
        }
    del fh

    freg = pd.read_parquet(
        FLASH_REG_PARQ,
        columns=["trade_date", "heat_hhi_1d", "heat_hhi_5d", "flash_tot_msgs_1d"],
        filters=[("trade_date", ">=", "2026-08-20")],
    ).sort_values("trade_date")
    freg["hhi_1d_t1"] = freg["heat_hhi_1d"].shift(1)
    freg["hhi_5d_t1"] = freg["heat_hhi_5d"].shift(1)
    freg_map = freg.set_index("trade_date")[["hhi_1d_t1", "hhi_5d_t1"]].to_dict("index")
    del freg

    # ConceptBiz PIT
    cb = pd.read_parquet(
        CONCEPT_BIZ_PARQ,
        columns=["record_type", "pit_avail_date", "code", "revenue_pct", "gross_margin"],
        filters=[("record_type", "==", "MAINOP_PRODUCT_PIT")],
    )
    cb["code"] = cb["code"].astype(str).str.zfill(6)
    cb = cb[cb["pit_avail_date"] <= (truncate_date or "2026-11-25")].sort_values(["code", "pit_avail_date"])
    cb_latest: dict[str, tuple[float, float, int]] = {}
    for c6, g in cb.groupby("code", sort=False):
        ld = g["pit_avail_date"].iloc[-1]
        sub_g = g[g["pit_avail_date"] == ld]
        max_rev = float(sub_g["revenue_pct"].max()) if sub_g["revenue_pct"].notna().any() else np.nan
        w_gm = float((sub_g["revenue_pct"].fillna(0) * sub_g["gross_margin"].fillna(0)).sum()) if sub_g["gross_margin"].notna().any() else np.nan
        cb_latest[str(c6)] = (max_rev, w_gm, int(len(sub_g)))
    del cb

    # CNINFO notices (2026-07-15 .. 2026-11-24)
    con_n = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    n_rows = con_n.execute(
        "SELECT sec_code, pub_datetime_cst, title FROM notices "
        "WHERE pub_datetime_cst >= '2026-07-15' AND pub_datetime_cst <= ?",
        ((truncate_date or "2026-11-24") + " 09:25:00",),
    ).fetchall()
    con_n.close()
    notice_by_code: dict[str, list[tuple[str, int, int, int, int]]] = defaultdict(list)
    for sc, pdt, title in n_rows:
        c6 = str(sc).zfill(6)
        t_str = str(title or "")
        is_tox = 1 if TOX_RE.search(t_str) else 0
        is_reg = 1 if (REG_RE.search(t_str) and not any(ex in t_str for ex in REG_EXC)) else 0
        is_abn = 1 if ABN_RE.search(t_str) else 0
        is_pos = 1 if POS_RE.search(t_str) else 0
        notice_by_code[c6].append((str(pdt), is_tox, is_reg, is_abn, is_pos))
    for c6 in notice_by_code:
        notice_by_code[c6].sort(key=lambda x: x[0])

    # Community posts (2026-08-20 .. 2026-11-24)
    con_c = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    c_rows = con_c.execute(
        "SELECT symbol, pub_datetime_cst, like_count FROM community_posts "
        "WHERE pub_datetime_cst >= '2026-08-20' AND pub_datetime_cst <= ?",
        ((truncate_date or "2026-11-24") + " 09:25:00",),
    ).fetchall()
    con_c.close()
    comm_by_code: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for sym, pdt, lk in c_rows:
        c6 = str(sym)[-6:].zfill(6)
        comm_by_code[c6].append((str(pdt), int(lk or 0)))
    for c6 in comm_by_code:
        comm_by_code[c6].sort(key=lambda x: x[0])

    # V22 / V23 matched candidate lookup
    v22_map: dict[tuple[str, str], dict[str, Any]] = {}
    if V22_WIDE_PARQ.exists():
        v22w = pd.read_parquet(
            V22_WIDE_PARQ,
            columns=["strategy", "buy_date", "code6", "v22_score", "v22_pass", "net_ret", "buy_hhmm", "in_v22_champion"],
        )
        v22w["buy_date"] = v22w["buy_date"].astype(str).str[:10]
        v22w["code6"] = v22w["code6"].astype(str).str.zfill(6)
        for r in v22w.itertuples(index=False):
            key = (r.buy_date, r.code6)
            # Keep champion or passing if duplicate strategy
            prev = v22_map.get(key)
            if prev is None or (bool(r.in_v22_champion) and not prev["in_v22_champion"]) or (bool(r.v22_pass) and not prev["v22_pass"]):
                v22_map[key] = {
                    "v22_strategy": str(r.strategy),
                    "v22_score": float(r.v22_score),
                    "v22_pass": int(bool(r.v22_pass)),
                    "v22_buy_hhmm": int(r.buy_hhmm) if np.isfinite(r.buy_hhmm) else 925,
                    "in_v22_champion": int(bool(r.in_v22_champion)),
                    "v22_net_ret": float(r.net_ret) if np.isfinite(r.net_ret) else np.nan,
                }

    print("[Step1 5/7] Computing forward returns (T Close, T+1 Open/Close, DYN_ZT_RIDE, DYN_MA5_TRAIL, H2_CLOSE)...")
    # Vectorized merge of auction rows onto (ti, tj)
    auc_df["ti"] = auc_df["date"].map(d2i)
    auc_df["tj"] = auc_df["code"].map(c2j)
    auc_df = auc_df.dropna(subset=["ti", "tj"]).copy()
    auc_df["ti"] = auc_df["ti"].astype(np.int32)
    auc_df["tj"] = auc_df["tj"].astype(np.int32)
    auc_df = auc_df.sort_values(["ti", "tj"]).reset_index(drop=True)

    ti_a = auc_df["ti"].to_numpy(dtype=np.int32)
    tj_a = auc_df["tj"].to_numpy(dtype=np.int32)
    M = len(auc_df)

    # Exact daily prices & T-1 PIT features
    tm1 = ti_a - 1
    assert np.all(tm1 >= 0), "Need at least 1 prior day"
    prev_c_daily = prev_raw_equiv[ti_a, tj_a]
    snap_pc = auc_df["snap_prevclose"].to_numpy(dtype=np.float64)
    prev_c_eff = np.where(np.isfinite(snap_pc) & (snap_pc > 0), snap_pc, prev_c_daily)

    lim_a = lim_arr[tj_a]
    zt_px_a = round2_arr(prev_c_eff * (1.0 + lim_a))
    dt_px_a = round2_arr(prev_c_eff * (1.0 - lim_a))
    open_a = open_raw[ti_a, tj_a].astype(np.float64)
    qfq_a = qfq[ti_a, tj_a].astype(np.float64)
    ht_a = has_trade[ti_a, tj_a]
    is_st_a = isst_mat[ti_a, tj_a] | np.isin(auc_df["code"].to_numpy(), list(st_codes_extra))
    dl_a = days_listed[ti_a, tj_a]
    is_20_a = (board_arr[tj_a] == 2).astype(np.int8)

    open_pct_a = np.where(prev_c_eff > 0, open_a / prev_c_eff - 1.0, np.nan)
    is_zt_open_a = np.isfinite(zt_px_a) & (open_a >= zt_px_a - 0.005)
    is_dt_open_a = np.isfinite(dt_px_a) & (open_a <= dt_px_a + 0.005)
    is_one_word_zt_a = is_one_word_zt[ti_a, tj_a]
    open_buyable_a = ht_a & (~is_st_a) & (dl_a >= 30) & (~is_zt_open_a) & (~is_dt_open_a) & (~is_one_word_zt_a) & (open_a >= 1.5)

    # Buy price in adj scale: open_raw[ti, tj] / qfq[ti, tj]
    buy_px_adj = np.where(ht_a & (qfq_a > 0), open_a / qfq_a, np.nan).astype(np.float64)

    # Simulate exits cleanly with strict T+1 + limit-down deferral!
    ret_t_close = np.full(M, np.nan, dtype=np.float64)
    ret_t1_open = np.full(M, np.nan, dtype=np.float64)
    ret_t1_close = np.full(M, np.nan, dtype=np.float64)
    ret_t2_close = np.full(M, np.nan, dtype=np.float64)
    ret_zt_ride = np.full(M, np.nan, dtype=np.float64)
    ret_ma5_trail = np.full(M, np.nan, dtype=np.float64)
    ex_ti_t1c = np.full(M, -1, dtype=np.int32)
    ex_ti_ztr = np.full(M, -1, dtype=np.int32)
    ex_ti_ma5 = np.full(M, -1, dtype=np.int32)
    t_sealed_zt = is_zt[ti_a, tj_a].astype(np.int8)
    t_touched_zt = touch_zt[ti_a, tj_a].astype(np.int8)
    t_day_big_loss5 = np.zeros(M, dtype=np.int8)
    t1_big_loss5 = np.zeros(M, dtype=np.int8)
    t1_big_loss7 = np.zeros(M, dtype=np.int8)

    def _defer_close_px(t_start: int, j: int) -> tuple[int, float]:
        for tk in range(t_start, min(t_start + 15, T)):
            if sellable_close[tk, j]:
                return tk, float(adj_close[tk, j])
        for tk in range(t_start, T):
            if has_trade[tk, j]:
                return tk, float(adj_close[tk, j])
        return -1, np.nan

    def _defer_open_px(t_start: int, j: int) -> tuple[int, float]:
        for tk in range(t_start, min(t_start + 15, T)):
            if sellable_open[tk, j]:
                return tk, float(adj_open[tk, j])
            if sellable_close[tk, j]:
                return tk, float(adj_close[tk, j])
        return _defer_close_px(t_start, j)

    for idx in range(M):
        t0_i = int(ti_a[idx])
        j = int(tj_a[idx])
        pin = float(buy_px_adj[idx])
        if not (np.isfinite(pin) and pin > 0 and ht_a[idx]):
            continue
        rc0 = float(adj_close[t0_i, j]) / pin - 1.0
        ret_t_close[idx] = rc0
        t_day_big_loss5[idx] = 1 if rc0 <= -0.05 else 0

        if t0_i + 1 >= T:
            continue
        _, p_t1o = _defer_open_px(t0_i + 1, j)
        ret_t1_open[idx] = p_t1o / pin - 1.0 if np.isfinite(p_t1o) else np.nan

        ei1, p_t1c = _defer_close_px(t0_i + 1, j)
        if np.isfinite(p_t1c):
            r1c = p_t1c / pin - 1.0
            ret_t1_close[idx] = r1c
            ex_ti_t1c[idx] = ei1
            t1_big_loss5[idx] = 1 if r1c <= -0.05 else 0
            t1_big_loss7[idx] = 1 if r1c <= -0.07 else 0

        if t0_i + 2 < T:
            _, p_t2c = _defer_close_px(t0_i + 2, j)
            ret_t2_close[idx] = p_t2c / pin - 1.0 if np.isfinite(p_t2c) else np.nan

        # DYN_ZT_RIDE: if sealed ZT on T, ride consecutive ZTs up to 5d, exit at 1st non-ZT close (or if not ZT on T and T yin/weak T+1 open -> cut at T+1 open, else T+1 close)
        d0_zt = bool(is_zt[t0_i, j])
        if d0_zt:
            t_tgt = min(t0_i + 5, T - 1)
            for k in range(1, 6):
                tk = t0_i + k
                if tk >= T:
                    t_tgt = T - 1
                    break
                if has_trade[tk, j] and (not is_zt[tk, j]):
                    t_tgt = tk
                    break
            eiz, pz = _defer_close_px(t_tgt, j)
            if np.isfinite(pz):
                ret_zt_ride[idx] = pz / pin - 1.0
                ex_ti_ztr[idx] = eiz
        else:
            # Non-ZT on T: exit T+1 close (or T+1 open if weak T yin)
            if np.isfinite(p_t1c):
                ret_zt_ride[idx] = p_t1c / pin - 1.0
                ex_ti_ztr[idx] = ei1

        # DYN_MA5_TRAIL: if D0 not ZT & (D0 close < open or D1 gap < +0.5%), exit D1 open; else ride ZT or close >= MA5 & close >= peak*0.95 up to 5d
        tk1 = t0_i + 1
        d0_yang = float(adj_close[t0_i, j]) >= pin
        d1_gap = (float(adj_open[tk1, j]) / float(adj_close[t0_i, j]) - 1.0) if (has_trade[tk1, j] and adj_close[t0_i, j] > 0) else -1.0
        if (not d0_zt) and ((not d0_yang) or (d1_gap < 0.005)):
            if sellable_open[tk1, j]:
                ret_ma5_trail[idx] = float(adj_open[tk1, j]) / pin - 1.0
                ex_ti_ma5[idx] = tk1
            elif np.isfinite(p_t1c):
                ret_ma5_trail[idx] = p_t1c / pin - 1.0
                ex_ti_ma5[idx] = ei1
        else:
            peak = float(adj_close[t0_i, j])
            t_tgt = min(t0_i + 5, T - 1)
            for k in range(1, 6):
                tk = t0_i + k
                if tk >= T:
                    t_tgt = T - 1
                    break
                if not has_trade[tk, j]:
                    continue
                ck = float(adj_close[tk, j])
                peak = max(peak, ck)
                if is_zt[tk, j]:
                    continue
                m5v = float(ma5[tk, j])
                if (np.isfinite(m5v) and ck < m5v) or (ck <= peak * 0.95) or (k >= 5):
                    t_tgt = tk
                    break
            eim, pm = _defer_close_px(t_tgt, j)
            if np.isfinite(pm):
                ret_ma5_trail[idx] = pm / pin - 1.0
                ex_ti_ma5[idx] = eim

    print("[Step1 6/7] Assembling all T-1 daily, LHB, KPL, ZT tape, SW2, notices, community columns...")
    # Helper to map date & code for <= T-1 lookups
    dates_list = list(dates_all)
    import bisect

    # Pre-build auxiliary arrays of length M
    prev_is_zt = is_zt[tm1, tj_a].astype(np.int8)
    prev_is_one_word_zt = is_one_word_zt[tm1, tj_a].astype(np.int8)
    prev_ret = ret1[tm1, tj_a].astype(np.float64)
    prev_amt_mat = amt[tm1, tj_a].astype(np.float64)
    ma5_amt_mat = amt5[tm1, tj_a].astype(np.float64)
    ma20_amt_mat = amt20[tm1, tj_a].astype(np.float64)
    fmv_t1 = float_mv_mat[tm1, tj_a].astype(np.float64)
    tmv_t1 = total_mv_mat[tm1, tj_a].astype(np.float64)
    prev_zt_streak = zt_streak[tm1, tj_a].astype(np.int32)

    # Compute LHB 5d/20d, ZT tape, KPL, Flash, Biz, Notices, Community per row
    n_cols_extra: dict[str, np.ndarray] = {
        k: np.zeros(M, dtype=np.float32)
        for k in [
            "prev_first_seal_min", "prev_seal_amt_yi", "prev_board_count", "prev_open_board_cnt",
            "zt_5d_avg_seal_min", "zt_5d_open_cnt_sum",
            "lhb_flag_1d", "lhb_flag_5d", "lhb_flag_20d",
            "lhb_net_yi_5d", "lhb_inst_net_yi_5d", "lhb_inst_buy_cnt_5d",
            "lhb_lhasa_ratio_5d", "lhb_lhasa_cnt_5d", "lhb_quant_ratio_5d",
            "lhb_famous_cnt_5d", "lhb_buy_conc_5d", "lhb_inst_net_yi_20d", "lhb_lhasa_ratio_20d",
            "kpl_plate_cnt_t1", "kpl_top_plate_size_t1", "kpl_in_hot_5d",
            "flash_share_t1", "heat_z_60d_t1", "mainline_20d_z120_t1",
            "ir_surge_z_60d_t1", "flash_x_ir_res_t1", "inst_ind_lead_t1",
            "retail_lag_t1", "inst_minus_ret_t1", "broker_share_t1",
            "mkt_hhi_1d_t1", "mkt_hhi_5d_t1",
            "main_rev_pct", "gross_margin_pit", "biz_item_cnt",
            "notice_cnt_3d", "notice_cnt_30d", "pos_notice_10d",
            "neg_tox_notice_30d", "abn_notice_10d", "reg_inquiry_30d", "overnight_notice_flag",
            "comm_posts_24h", "comm_posts_5d", "comm_likes_24h", "comm_overnight_posts",
            "v22_score", "v22_pass", "in_v22_champion", "v22_buy_hhmm",
        ]
    }
    v22_strats = [""] * M
    sw2_names_a = [str(sw2_arr[j]) for j in tj_a]

    # Pre-index dates for fast window slicing
    dt_to_prev5_list: dict[int, list[str]] = {}
    dt_to_prev20_list: dict[int, list[str]] = {}
    dt_to_prev3_str: dict[int, str] = {}
    dt_to_prev10_str: dict[int, str] = {}
    dt_to_prev30_str: dict[int, str] = {}
    for t_val in np.unique(ti_a):
        dt_to_prev5_list[int(t_val)] = [str(dates_all[k]) for k in range(max(0, t_val - 5), t_val)]
        dt_to_prev20_list[int(t_val)] = [str(dates_all[k]) for k in range(max(0, t_val - 20), t_val)]
        dt_to_prev3_str[int(t_val)] = str(dates_all[max(0, t_val - 3)])
        dt_to_prev10_str[int(t_val)] = str(dates_all[max(0, t_val - 10)])
        dt_to_prev30_str[int(t_val)] = str(dates_all[max(0, t_val - 30)])

    codes_col = auc_df["code"].to_numpy()
    dates_col = auc_df["date"].to_numpy()

    for i in range(M):
        t_val = int(ti_a[i])
        dt_str = str(dates_col[i])
        dt_m1 = str(dates_all[t_val - 1])
        c6 = str(codes_col[i])

        # ZT tape
        zt_prev = zt_map.get((dt_m1, c6))
        if zt_prev is not None:
            n_cols_extra["prev_first_seal_min"][i] = zt_prev[0]
            n_cols_extra["prev_seal_amt_yi"][i] = zt_prev[1]
            n_cols_extra["prev_board_count"][i] = zt_prev[2]
            n_cols_extra["prev_open_board_cnt"][i] = zt_prev[3]
        else:
            n_cols_extra["prev_first_seal_min"][i] = 240.0
            n_cols_extra["prev_board_count"][i] = float(prev_zt_streak[i])

        s_mins = []
        op_sum = 0
        for pdt in dt_to_prev5_list[t_val]:
            z5 = zt_map.get((pdt, c6))
            if z5 is not None:
                s_mins.append(z5[0])
                op_sum += z5[3]
        n_cols_extra["zt_5d_avg_seal_min"][i] = float(np.mean(s_mins)) if s_mins else 240.0
        n_cols_extra["zt_5d_open_cnt_sum"][i] = float(op_sum)

        # LHB
        if (dt_m1, c6) in lhb_daily:
            n_cols_extra["lhb_flag_1d"][i] = 1.0
        net5 = inst_net5 = lhasa_amt5 = tot5 = quant_amt5 = 0.0
        inst_bc5 = lhasa_c5 = fam5 = flag5 = 0
        conc_list = []
        for pdt in dt_to_prev5_list[t_val]:
            ld = lhb_daily.get((pdt, c6))
            if ld:
                flag5 += 1
                net5 += ld["net_yi"]
                inst_net5 += ld["inst_net_yi"]
                inst_bc5 += ld["inst_bcnt"]
                lhasa_amt5 += ld["lhasa_amt"]
                tot5 += ld["tot_trd"]
                lhasa_c5 += ld["lhasa_cnt"]
                quant_amt5 += ld["quant_amt"]
                fam5 += ld["famous_cnt"]
                conc_list.append(ld["top1_share"])
        n_cols_extra["lhb_flag_5d"][i] = 1.0 if flag5 > 0 else 0.0
        n_cols_extra["lhb_net_yi_5d"][i] = net5
        n_cols_extra["lhb_inst_net_yi_5d"][i] = inst_net5
        n_cols_extra["lhb_inst_buy_cnt_5d"][i] = float(inst_bc5)
        n_cols_extra["lhb_lhasa_ratio_5d"][i] = lhasa_amt5 / tot5 if tot5 > 0 else 0.0
        n_cols_extra["lhb_lhasa_cnt_5d"][i] = float(lhasa_c5)
        n_cols_extra["lhb_quant_ratio_5d"][i] = quant_amt5 / tot5 if tot5 > 0 else 0.0
        n_cols_extra["lhb_famous_cnt_5d"][i] = float(fam5)
        n_cols_extra["lhb_buy_conc_5d"][i] = float(np.mean(conc_list)) if conc_list else 0.0

        inst_net20 = lhasa_amt20 = tot20 = 0.0
        flag20 = 0
        for pdt in dt_to_prev20_list[t_val]:
            ld = lhb_daily.get((pdt, c6))
            if ld:
                flag20 += 1
                inst_net20 += ld["inst_net_yi"]
                lhasa_amt20 += ld["lhasa_amt"]
                tot20 += ld["tot_trd"]
        n_cols_extra["lhb_flag_20d"][i] = float(flag20)
        n_cols_extra["lhb_inst_net_yi_20d"][i] = inst_net20
        n_cols_extra["lhb_lhasa_ratio_20d"][i] = lhasa_amt20 / tot20 if tot20 > 0 else 0.0

        # KPL
        kp = kpl_stock_day.get((dt_m1, c6))
        if kp:
            n_cols_extra["kpl_plate_cnt_t1"][i] = float(kp[0])
            n_cols_extra["kpl_top_plate_size_t1"][i] = float(kp[1])
        k5 = sum(1 for pdt in dt_to_prev5_list[t_val] if (pdt, c6) in kpl_stock_day)
        n_cols_extra["kpl_in_hot_5d"][i] = float(k5)

        # Flash heat & regime
        sw_nm = sw2_names_a[i]
        fh_d = fh_map.get((dt_str, sw_nm))
        if fh_d:
            n_cols_extra["flash_share_t1"][i] = fh_d["flash_share_t1"]
            n_cols_extra["heat_z_60d_t1"][i] = fh_d["heat_z_60d_t1"]
            n_cols_extra["mainline_20d_z120_t1"][i] = fh_d["mainline_20d_z120_t1"]
            n_cols_extra["ir_surge_z_60d_t1"][i] = fh_d["ir_surge_z_60d_t1"]
            n_cols_extra["flash_x_ir_res_t1"][i] = fh_d["flash_x_ir_res_t1"]
            n_cols_extra["inst_ind_lead_t1"][i] = fh_d["inst_ind_lead_t1"]
            n_cols_extra["retail_lag_t1"][i] = fh_d["retail_lag_t1"]
            n_cols_extra["inst_minus_ret_t1"][i] = fh_d["inst_minus_ret_t1"]
            n_cols_extra["broker_share_t1"][i] = fh_d["broker_share_t1"]
        fr_d = freg_map.get(dt_str)
        if fr_d:
            n_cols_extra["mkt_hhi_1d_t1"][i] = float(fr_d.get("hhi_1d_t1") or 0.0)
            n_cols_extra["mkt_hhi_5d_t1"][i] = float(fr_d.get("hhi_5d_t1") or 0.0)

        # ConceptBiz
        cb_d = cb_latest.get(c6)
        if cb_d:
            n_cols_extra["main_rev_pct"][i] = cb_d[0] if np.isfinite(cb_d[0]) else 0.5
            n_cols_extra["gross_margin_pit"][i] = cb_d[1] if np.isfinite(cb_d[1]) else 0.2
            n_cols_extra["biz_item_cnt"][i] = float(cb_d[2])

        # CNINFO notices <= T 09:25:00
        n_list = notice_by_code.get(c6)
        if n_list:
            hi_dt = dt_str + " 09:25:00"
            lo_on = dt_m1 + " 15:00:00"
            lo_3 = dt_to_prev3_str[t_val] + " 00:00:00"
            lo_10 = dt_to_prev10_str[t_val] + " 00:00:00"
            lo_30 = dt_to_prev30_str[t_val] + " 00:00:00"
            r_hi = bisect.bisect_right(n_list, (hi_dt, 9, 9, 9, 9))
            l_30 = bisect.bisect_left(n_list, (lo_30, -1, -1, -1, -1))
            c3 = c30 = p10 = tox30 = abn10 = reg30 = on_flag = 0
            for idx_n in range(l_30, r_hi):
                pdt_n, itx, irg, iab, ips = n_list[idx_n]
                c30 += 1
                tox30 += itx
                reg30 += irg
                if pdt_n >= lo_10:
                    p10 += ips
                    abn10 += iab
                if pdt_n >= lo_3:
                    c3 += 1
                if pdt_n >= lo_on:
                    on_flag = 1
            n_cols_extra["notice_cnt_3d"][i] = float(c3)
            n_cols_extra["notice_cnt_30d"][i] = float(c30)
            n_cols_extra["pos_notice_10d"][i] = float(p10)
            n_cols_extra["neg_tox_notice_30d"][i] = float(tox30)
            n_cols_extra["abn_notice_10d"][i] = float(abn10)
            n_cols_extra["reg_inquiry_30d"][i] = float(reg30)
            n_cols_extra["overnight_notice_flag"][i] = float(on_flag)

        # Community posts <= T 09:25:00
        c_list = comm_by_code.get(c6)
        if c_list:
            hi_dt = dt_str + " 09:25:00"
            lo_24 = dt_m1 + " 09:25:00"
            lo_on = dt_m1 + " 15:00:00"
            lo_5 = dt_to_prev5_list[t_val][0] + " 00:00:00"
            r_hi = bisect.bisect_right(c_list, (hi_dt, 999999))
            l_5 = bisect.bisect_left(c_list, (lo_5, -1))
            p24 = p5 = lk24 = pon = 0
            for idx_c in range(l_5, r_hi):
                pdt_c, lkc = c_list[idx_c]
                p5 += 1
                if pdt_c >= lo_24:
                    p24 += 1
                    lk24 += lkc
                if pdt_c >= lo_on:
                    pon += 1
            n_cols_extra["comm_posts_24h"][i] = float(p24)
            n_cols_extra["comm_posts_5d"][i] = float(p5)
            n_cols_extra["comm_likes_24h"][i] = float(lk24)
            n_cols_extra["comm_overnight_posts"][i] = float(pon)

        # V22 matched info
        vm = v22_map.get((dt_str, c6))
        if vm:
            v22_strats[i] = vm["v22_strategy"]
            n_cols_extra["v22_score"][i] = vm["v22_score"]
            n_cols_extra["v22_pass"][i] = float(vm["v22_pass"])
            n_cols_extra["in_v22_champion"][i] = float(vm["in_v22_champion"])
            n_cols_extra["v22_buy_hhmm"][i] = float(vm["v22_buy_hhmm"])

    print("[Step1 7/7] Writing daily vector features & saving panel to _cache/...")
    # Attach daily & return columns
    auc_df["prev_c_eff"] = prev_c_eff
    auc_df["lim"] = lim_a
    auc_df["zt_px"] = zt_px_a
    auc_df["dt_px"] = dt_px_a
    auc_df["open_px_daily"] = open_a
    auc_df["open_pct"] = open_pct_a
    auc_df["is_20cm"] = is_20_a
    auc_df["is_st"] = is_st_a.astype(np.int8)
    auc_df["days_listed"] = dl_a
    auc_df["open_buyable"] = open_buyable_a.astype(np.int8)
    auc_df["sw2"] = sw2_names_a

    auc_df["ret_t_close"] = ret_t_close
    auc_df["ret_t1_open"] = ret_t1_open
    auc_df["ret_t1_close"] = ret_t1_close
    auc_df["ret_t2_close"] = ret_t2_close
    auc_df["ret_zt_ride"] = ret_zt_ride
    auc_df["ret_ma5_trail"] = ret_ma5_trail
    auc_df["ex_dt_t1c"] = [str(dates_all[x]) if x >= 0 else "" for x in ex_ti_t1c]
    auc_df["ex_dt_ztr"] = [str(dates_all[x]) if x >= 0 else "" for x in ex_ti_ztr]
    auc_df["ex_dt_ma5"] = [str(dates_all[x]) if x >= 0 else "" for x in ex_ti_ma5]
    auc_df["t_sealed_zt"] = t_sealed_zt
    auc_df["t_touched_zt"] = t_touched_zt
    auc_df["t_day_big_loss5"] = t_day_big_loss5
    auc_df["t1_big_loss5"] = t1_big_loss5
    auc_df["t1_big_loss7"] = t1_big_loss7

    # Pure T-1 daily features
    auc_df["prev_is_zt"] = prev_is_zt
    auc_df["prev_is_one_word_zt"] = prev_is_one_word_zt
    auc_df["prev_zt_streak"] = prev_zt_streak
    auc_df["prev_ret"] = prev_ret
    auc_df["prev_amt_rmb"] = prev_amt_mat
    auc_df["ma5_amt_rmb"] = ma5_amt_mat
    auc_df["ma20_amt_rmb"] = ma20_amt_mat
    auc_df["float_mv_yi"] = fmv_t1
    auc_df["total_mv_yi"] = tmv_t1

    # Multi-day lagged daily technicals (strictly T-1)
    tm2 = np.maximum(0, ti_a - 2)
    tm3 = np.maximum(0, ti_a - 3)
    tm5 = np.maximum(0, ti_a - 5)
    tm10 = np.maximum(0, ti_a - 10)
    tm20 = np.maximum(0, ti_a - 20)
    tm60 = np.maximum(0, ti_a - 60)
    tm120 = np.maximum(0, ti_a - 120)

    ac_t1 = adj_close_ff[tm1, tj_a].astype(np.float64)
    ao_t1 = adj_open[tm1, tj_a].astype(np.float64)
    ah_t1 = adj_high[tm1, tj_a].astype(np.float64)
    al_t1 = adj_low[tm1, tj_a].astype(np.float64)
    rng_t1 = np.maximum(1e-6, ah_t1 - al_t1)

    auc_df["d_ret2"] = ac_t1 / np.maximum(1e-6, adj_close_ff[tm3, tj_a]) - 1.0
    auc_df["d_ret3"] = ac_t1 / np.maximum(1e-6, adj_close_ff[np.maximum(0, ti_a - 4), tj_a]) - 1.0
    auc_df["d_ret5"] = ac_t1 / np.maximum(1e-6, adj_close_ff[np.maximum(0, ti_a - 6), tj_a]) - 1.0
    auc_df["d_ret10"] = ac_t1 / np.maximum(1e-6, adj_close_ff[np.maximum(0, ti_a - 11), tj_a]) - 1.0
    auc_df["d_ret20"] = ac_t1 / np.maximum(1e-6, adj_close_ff[np.maximum(0, ti_a - 21), tj_a]) - 1.0
    auc_df["d_ret60"] = ac_t1 / np.maximum(1e-6, adj_close_ff[np.maximum(0, ti_a - 61), tj_a]) - 1.0
    auc_df["d_ret120"] = ac_t1 / np.maximum(1e-6, adj_close_ff[np.maximum(0, ti_a - 121), tj_a]) - 1.0
    auc_df["d_amp_t1"] = (ah_t1 - al_t1) / np.maximum(1e-6, adj_close_ff[tm2, tj_a])
    auc_df["d_upper_sh_t1"] = (ah_t1 - np.maximum(ao_t1, ac_t1)) / rng_t1
    auc_df["d_lower_sh_t1"] = (np.minimum(ao_t1, ac_t1) - al_t1) / rng_t1
    auc_df["d_body_t1"] = (ac_t1 - ao_t1) / np.maximum(1e-6, ao_t1)
    auc_df["d_clv_t1"] = (ac_t1 - al_t1) / rng_t1

    auc_df["d_bias_ma5"] = ac_t1 / np.maximum(1e-6, ma5[tm1, tj_a]) - 1.0
    auc_df["d_bias_ma10"] = ac_t1 / np.maximum(1e-6, ma10[tm1, tj_a]) - 1.0
    auc_df["d_bias_ma20"] = ac_t1 / np.maximum(1e-6, ma20[tm1, tj_a]) - 1.0
    auc_df["d_bias_ma60"] = ac_t1 / np.maximum(1e-6, ma60[tm1, tj_a]) - 1.0
    auc_df["d_bias_ma120"] = ac_t1 / np.maximum(1e-6, ma120[tm1, tj_a]) - 1.0
    auc_df["d_ma5_slope"] = ma5[tm1, tj_a] / np.maximum(1e-6, ma5[np.maximum(0, ti_a - 4), tj_a]) - 1.0
    auc_df["d_ma20_slope"] = ma20[tm1, tj_a] / np.maximum(1e-6, ma20[np.maximum(0, ti_a - 6), tj_a]) - 1.0

    auc_df["d_pos20"] = (ac_t1 - lo20[tm1, tj_a]) / np.maximum(1e-6, hi20[tm1, tj_a] - lo20[tm1, tj_a])
    auc_df["d_pos60"] = (ac_t1 - lo60[tm1, tj_a]) / np.maximum(1e-6, hi60[tm1, tj_a] - lo60[tm1, tj_a])
    auc_df["d_pos120"] = (ac_t1 - lo120[tm1, tj_a]) / np.maximum(1e-6, hi120[tm1, tj_a] - lo120[tm1, tj_a])
    auc_df["d_pos250"] = (ac_t1 - lo250[tm1, tj_a]) / np.maximum(1e-6, hi250[tm1, tj_a] - lo250[tm1, tj_a])
    auc_df["d_dd20"] = ac_t1 / np.maximum(1e-6, hi20[tm1, tj_a]) - 1.0
    auc_df["d_dd60"] = ac_t1 / np.maximum(1e-6, hi60[tm1, tj_a]) - 1.0
    auc_df["d_dd120"] = ac_t1 / np.maximum(1e-6, hi120[tm1, tj_a]) - 1.0

    auc_df["d_vol_ratio_5"] = prev_amt_mat / np.maximum(1.0, ma5_amt_mat)
    auc_df["d_vol_ratio_20"] = prev_amt_mat / np.maximum(1.0, ma20_amt_mat)
    auc_df["d_turn_t1"] = turn[tm1, tj_a]
    auc_df["d_turn_5"] = turn5[tm1, tj_a]
    auc_df["d_turn_20"] = turn20[tm1, tj_a]
    auc_df["d_turn_ratio_20"] = turn[tm1, tj_a] / np.maximum(1e-6, turn20[tm1, tj_a])

    auc_df["d_zt_cnt_5"] = zt5[tm1, tj_a]
    auc_df["d_zt_cnt_20"] = zt20[tm1, tj_a]
    auc_df["d_zt_cnt_60"] = zt60[tm1, tj_a]
    auc_df["d_zt_cnt_120"] = zt120[tm1, tj_a]
    auc_df["d_dt_cnt_20"] = dt20[tm1, tj_a]
    auc_df["d_yang_cnt_5"] = yang5[tm1, tj_a]
    auc_df["d_streak_max_20"] = streak_max_20[tm1, tj_a]
    auc_df["d_days_since_zt"] = days_since_zt[tm1, tj_a]
    auc_df["d_std_ret_20"] = std20[tm1, tj_a]

    # Valuation & margin T-1
    auc_df["d_peTTM_pit"] = pe_mat[tm1, tj_a]
    auc_df["d_pbMRQ_pit"] = pb_mat[tm1, tj_a]
    auc_df["d_psTTM_pit"] = ps_mat[tm1, tj_a]
    auc_df["d_rzye"] = rzye_mat[tm1, tj_a]
    auc_df["d_rzjme"] = rzjme_mat[tm1, tj_a]
    auc_df["d_rzyezb"] = rzyezb_mat[tm1, tj_a]
    auc_df["d_rzye_5d_chg"] = rzye_mat[tm1, tj_a] / np.maximum(1.0, rzye_mat[np.maximum(0, ti_a - 6), tj_a]) - 1.0

    # Market regime T-1
    auc_df["mkt_up_ratio_t1"] = mkt_up_ratio[tm1]
    auc_df["mkt_zt_tot_t1"] = mkt_zt_tot[tm1]
    auc_df["mkt_zt10_t1"] = mkt_zt10[tm1]
    auc_df["mkt_zt20_t1"] = mkt_zt20[tm1]
    auc_df["mkt_dt_tot_t1"] = mkt_dt_tot[tm1]
    auc_df["mkt_zhaban_rate_t1"] = mkt_zhaban_rate[tm1]
    auc_df["mkt_ew_ret1_t1"] = mkt_ew_ret1[tm1]
    auc_df["mkt_ew_ret5_t1"] = mkt_ew_ret5[tm1]
    auc_df["csi300_ret1_t1"] = csi_ret1[tm1]
    auc_df["csi300_ret5_t1"] = csi_ret5[tm1]
    auc_df["mkt_amt_tril_t1"] = mkt_amt_tril[tm1]

    # SW2 T-1 metrics
    sw_ids_a = sw2_id_arr[tj_a]
    valid_sw = sw_ids_a >= 0
    auc_df["sw2_ret1_t1"] = np.where(valid_sw, sw2_ret1_mat[tm1, np.maximum(0, sw_ids_a)], 0.0)
    auc_df["sw2_ret3_t1"] = np.where(valid_sw, sw2_ret3_mat[tm1, np.maximum(0, sw_ids_a)], 0.0)
    auc_df["sw2_ret5_t1"] = np.where(valid_sw, sw2_ret5_mat[tm1, np.maximum(0, sw_ids_a)], 0.0)
    auc_df["sw2_ret20_t1"] = np.where(valid_sw, sw2_ret20_mat[tm1, np.maximum(0, sw_ids_a)], 0.0)
    auc_df["sw2_zt_cnt_t1"] = np.where(valid_sw, sw2_zt_mat[tm1, np.maximum(0, sw_ids_a)], 0.0)
    auc_df["sw2_up_ratio_t1"] = np.where(valid_sw, sw2_up_mat[tm1, np.maximum(0, sw_ids_a)], 0.5)
    auc_df["sw2_amt_share_t1"] = np.where(valid_sw, sw2_amt_share_mat[tm1, np.maximum(0, sw_ids_a)], 0.0)

    for k, arr in n_cols_extra.items():
        auc_df[k] = arr
    auc_df["v22_strategy"] = v22_strats

    # Add CSI300 daily close lookup in meta
    csi_dict = {str(d): float(c) for d, c in zip(dates_all, csi_close) if np.isfinite(c)}
    split_idx = int(round(len(clean_dates) * 0.60))  # 28 IS / 19 OOS
    is_dates = clean_dates[:split_idx]
    oos_dates = clean_dates[split_idx:]
    meta = {
        "raw_snapf_dates_count": len(raw_dates),
        "excluded_dates": sorted(EXCLUDED_DATES),
        "clean_dates": clean_dates,
        "is_dates": is_dates,
        "oos_dates": oos_dates,
        "is_range": [is_dates[0], is_dates[-1]],
        "oos_range": [oos_dates[0], oos_dates[-1]],
        "csi300_close": csi_dict,
    }
    if not truncate_date:
        auc_df.to_parquet(panel_parq, index=False)
        meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step1 Complete] Panel: {auc_df.shape}, IS={len(is_dates)}d ({is_dates[0]}..{is_dates[-1]}), OOS={len(oos_dates)}d ({oos_dates[0]}..{oos_dates[-1]}), total {time.time()-t0:.2f}s.")
    return {"df": auc_df, "meta": meta}


if __name__ == "__main__":
    build_panel(use_cache=True)

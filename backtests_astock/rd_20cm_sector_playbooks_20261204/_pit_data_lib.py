#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_pit_data_lib.py — Read-only PIT price, LHB, notices & causal KPL theme loader."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import bisect
import datetime
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_CHIP_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
MAINLINE_PQ = DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet"
KPL_MERGED = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
LHB_BUY_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
REG_TOX_PQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
M5_PQ = DATA_DIR / "all_strategies_5m_complete_pit.parquet"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

NON_THEME_EXACT = {
    "其他", "公告", "ST板块", "ST摘帽", "摘帽", "次新股", "新股与次新股",
    "次新股(核准制次新股)", "次新股(注册制次新股)", "核准制次新股", "注册制次新股",
    "业绩增长", "业绩预增", "预盈预增", "一季报增长", "半年报增长", "中报增长",
    "三季报增长", "年报增长", "一季报增长,年报增长", "高送转", "高送填权",
    "股份回购", "回购", "增持", "北交所概念", "北交所概念(参股新三板)", "参股新股",
}
NON_THEME_SUBSTR = ("ST板块", "ST摘帽", "次新股", "业绩增长", "业绩预增", "季报增长", "半年报增长", "中报增长", "年报增长", "高送", "股份回购", "北交所")

TOX_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")
REG_RE = re.compile(r"(?:监管工作函|监管函|关注函|重点监控|停牌核查|严重异常波动)")
REG_EXC = re.compile(r"(?:回复|回函|延期|核查意见|复牌|募集资金|监事|独立董事|保荐)")


def load_csi300_map(max_dt: str) -> dict[str, float]:
    raw = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8"))
    return {k: float(v) for k, v in (raw.get("sh000300") or {}).items() if k <= max_dt and v}


def is_valid_theme(plate_name: str) -> bool:
    p = plate_name.strip()
    if not p or p in NON_THEME_EXACT:
        return False
    return not any(sub in p for sub in NON_THEME_SUBSTR)


def load_merged_price_panel(max_dt: str = "2026-12-03") -> pd.DataFrame:
    """Merge a_daily + a_delisted_daily (2020-06-01..max_dt), adjust OHLC via qfq_factor, dedupe."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    t_lo = pd.Timestamp("2020-06-01")
    t_hi = pd.Timestamp(max_dt)
    flt = (ds.field("date") >= t_lo) & (ds.field("date") <= t_hi)

    d1 = ds.dataset(A_DAILY_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d2 = ds.dataset(A_DELISTED_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d1["from_delisted"] = False
    d2["from_delisted"] = True
    df = pd.concat([d1, d2], ignore_index=True)
    del d1, d2

    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["c6"] = df["ticker"].astype(str).str.slice(0, 6)
    tk = df["ticker"].astype(str)
    is_shsz = tk.str.endswith((".SH", ".SZ"))
    c3 = df["c6"].str.slice(0, 3)
    c2 = df["c6"].str.slice(0, 2)
    is_20 = is_shsz & c3.isin(["300", "301", "302", "688", "689"])
    is_10 = is_shsz & c2.isin(["00", "60"])
    df = df[(is_20 | is_10) & (df["amount"] > 0) & (df["close"] > 0)].copy()
    df["is_20cm"] = df["c6"].str.slice(0, 3).isin(["300", "301", "302", "688", "689"])

    df.sort_values(["ticker", "dt", "from_delisted"], kind="mergesort", inplace=True)
    df.drop_duplicates(subset=["ticker", "dt"], keep="first", inplace=True)
    df.sort_values(["c6", "dt", "from_delisted"], kind="mergesort", inplace=True)
    df.drop_duplicates(subset=["c6", "dt"], keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

    qf = pd.to_numeric(df["qfq_factor"], errors="coerce").to_numpy(np.float64)
    cl = df["close"].to_numpy(np.float64)
    acl = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(np.float64)
    adjf = np.where((qf > 0) & np.isfinite(qf), 1.0 / qf, np.where((cl > 0) & (acl > 0), acl / cl, 1.0))
    df["adjf"] = adjf
    df["adj_open"] = df["open"].to_numpy(np.float64) * adjf
    df["adj_high"] = df["high"].to_numpy(np.float64) * adjf
    df["adj_low"] = df["low"].to_numpy(np.float64) * adjf
    df["adj_c"] = cl * adjf

    g = df.groupby("c6", sort=False)
    prev_adj_c = g["adj_c"].shift(1).to_numpy(np.float64)
    df["pre_c"] = prev_adj_c / adjf
    df["ret"] = df["adj_c"] / prev_adj_c - 1.0
    df["open_ret"] = df["adj_open"] / prev_adj_c - 1.0
    df["high_ret"] = df["adj_high"] / prev_adj_c - 1.0
    df["low_ret"] = df["adj_low"] / prev_adj_c - 1.0
    df["amt_yi"] = df["amount"].to_numpy(np.float64) / 1e8
    df["turn_pct"] = df["turn"].to_numpy(np.float64) * 100.0
    return df


def attach_chip_and_rolling(df: pd.DataFrame, max_dt: str) -> pd.DataFrame:
    """Join PIT ST/hygiene/fund from stock_flow_chip_pit & compute exact board limits, streaks, MAs."""
    sf_cols = [
        "date", "code6", "name", "is_st", "listed_days", "float_mv_yi",
        "lock_top10_pct", "real_free_mcap_yi", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_lasa_buy_pct",
        "zdjk_active", "tox_90d", "reg_risk_10d", "reg_letter_10d", "halt_10d",
        "fund_cnt", "fund_hold_pct_float", "top50_pm_cnt",
    ]
    sf = pd.read_parquet(STOCK_CHIP_PQ, columns=sf_cols, filters=[("date", "<=", max_dt)])
    df = df.merge(sf, left_on=["dt", "c6"], right_on=["date", "code6"], how="left", suffixes=("", "_sf"))
    del sf
    for col in ("date_sf", "code6"):
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    df["is_st"] = df["is_st"].eq(True).to_numpy(dtype=bool)
    # Fill listed_days strictly causally from bar count when missing
    bar_ord = df.groupby("c6", sort=False).cumcount() + 1
    df["listed_days"] = df["listed_days"].fillna(bar_ord).astype(np.int32)

    pre_c = df["pre_c"].to_numpy(np.float64)
    is20 = df["is_20cm"].to_numpy(bool)
    is_st = df["is_st"].to_numpy(bool)
    lim_up = np.where(is_st, 1.05, np.where(is20, 1.20, 1.10))
    lim_dn = np.where(is_st, 0.95, np.where(is20, 0.80, 0.90))
    zt_px = np.floor(pre_c * lim_up * 100.0 + 0.5) / 100.0
    dt_px = np.floor(pre_c * lim_dn * 100.0 + 0.5) / 100.0
    df["zt_px"] = zt_px
    df["dt_px"] = dt_px

    post_ipo = df["listed_days"].to_numpy() > 5
    valid = (~is_st) & post_ipo & (df["close"].to_numpy() > 0) & (pre_c > 0) & np.isfinite(pre_c)
    op = df["open"].to_numpy(np.float64)
    hi = df["high"].to_numpy(np.float64)
    lo = df["low"].to_numpy(np.float64)
    cl = df["close"].to_numpy(np.float64)
    rt = df["ret"].to_numpy(np.float64)
    min_zt_rt = np.where(is20, 0.190, 0.095)
    max_dt_rt = np.where(is20, -0.185, -0.095)

    df["is_zt"] = valid & (cl >= zt_px - 0.011) & (rt >= min_zt_rt)
    df["touch_zt"] = valid & (hi >= zt_px - 0.011)
    df["is_yizi"] = df["is_zt"].to_numpy() & (op >= zt_px - 0.011) & (lo >= zt_px - 0.011)
    df["is_yizi_open"] = valid & (op >= zt_px - 0.011)
    df["is_dt_exact"] = valid & (cl <= dt_px + 0.011) & (rt <= max_dt_rt)
    df["is_yizi_dt"] = valid & (op <= dt_px + 0.011) & (hi <= dt_px + 0.011)

    c6_arr = df["c6"].to_numpy()
    zt_arr = df["is_zt"].to_numpy()
    streaks = np.zeros(len(df), dtype=np.int16)
    cur_c, cur_s = None, 0
    for i in range(len(df)):
        if c6_arr[i] != cur_c:
            cur_c, cur_s = c6_arr[i], 0
        cur_s = cur_s + 1 if zt_arr[i] else 0
        streaks[i] = cur_s
    df["streak"] = streaks

    g = df.groupby("c6", sort=False)
    df["ret_3d"] = df["adj_c"] / g["adj_c"].shift(3) - 1.0
    df["ret_5d"] = df["adj_c"] / g["adj_c"].shift(5) - 1.0
    df["ret_10d"] = df["adj_c"] / g["adj_c"].shift(10) - 1.0
    df["ret_20d"] = df["adj_c"] / g["adj_c"].shift(20) - 1.0

    # Compute heavy rolling windows ONLY on 20cm rows (10cm only needs ret_5d/ret_10d/is_zt/streak)
    for col in ("amp_20d", "high_20d_prev", "high_60d_prev", "ma5_adj", "amt_20d_mean", "amt_ratio_20d", "amt_60d_mean", "turn_20d_mean"):
        df[col] = np.nan
    for col in ("brk_20d_high", "brk_60d_high"):
        df[col] = False
    for col in ("big10_cnt_60d", "big10_cnt_120d", "zt_cnt_20d", "zt_cnt_60d", "zt_cnt_120d"):
        df[col] = np.int16(0)

    m20 = df["is_20cm"].to_numpy(bool)
    d20 = df.loc[m20, ["c6", "adj_c", "adj_high", "amt_yi", "turn_pct", "is_zt", "ret"]].copy()
    d20["amp_1d"] = np.where(pre_c[m20] > 0, (hi[m20] - lo[m20]) / pre_c[m20], np.nan)
    d20["big10"] = (d20["ret"].to_numpy(np.float64) >= 0.10).astype(np.float32)
    d20["zt_f"] = d20["is_zt"].astype(np.float32)
    g20 = d20.groupby("c6", sort=False)
    d20["ah_p"] = g20["adj_high"].shift(1)
    g20 = d20.groupby("c6", sort=False)
    df.loc[m20, "amp_20d"] = g20["amp_1d"].rolling(20, min_periods=5).mean().to_numpy()
    h20 = g20["ah_p"].rolling(20, min_periods=5).max().to_numpy()
    h60 = g20["ah_p"].rolling(60, min_periods=10).max().to_numpy()
    df.loc[m20, "high_20d_prev"] = h20
    df.loc[m20, "high_60d_prev"] = h60
    df.loc[m20, "brk_20d_high"] = d20["adj_c"].to_numpy(np.float64) > h20
    df.loc[m20, "brk_60d_high"] = d20["adj_c"].to_numpy(np.float64) > h60
    df.loc[m20, "big10_cnt_60d"] = g20["big10"].rolling(60, min_periods=1).sum().to_numpy().astype(np.int16)
    df.loc[m20, "big10_cnt_120d"] = g20["big10"].rolling(120, min_periods=1).sum().to_numpy().astype(np.int16)
    df.loc[m20, "ma5_adj"] = g20["adj_c"].rolling(5, min_periods=5).mean().to_numpy()
    a20m = g20["amt_yi"].rolling(20, min_periods=5).mean().to_numpy()
    df.loc[m20, "amt_20d_mean"] = a20m
    df.loc[m20, "amt_ratio_20d"] = np.where(a20m > 0, d20["amt_yi"].to_numpy(np.float64) / a20m, np.nan)
    df.loc[m20, "amt_60d_mean"] = g20["amt_yi"].rolling(60, min_periods=10).mean().to_numpy()
    df.loc[m20, "turn_20d_mean"] = g20["turn_pct"].rolling(20, min_periods=5).mean().to_numpy()
    df.loc[m20, "zt_cnt_20d"] = g20["zt_f"].rolling(20, min_periods=1).sum().to_numpy().astype(np.int16)
    df.loc[m20, "zt_cnt_60d"] = g20["zt_f"].rolling(60, min_periods=1).sum().to_numpy().astype(np.int16)
    df.loc[m20, "zt_cnt_120d"] = g20["zt_f"].rolling(120, min_periods=1).sum().to_numpy().astype(np.int16)
    return df


def load_lhb_180d_pit(df20_keys: pd.DataFrame, max_dt: str) -> pd.DataFrame:
    """Compute strictly PIT (<= T-1) trailing 180d & 60d institutional LHB net-buy from raw LHB."""
    cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"]
    lb = pd.read_parquet(LHB_BUY_PQ, columns=cols)
    ls = pd.read_parquet(LHB_SELL_PQ, columns=cols)
    lhb = pd.concat([lb, ls], ignore_index=True)
    del lb, ls
    lhb["dt"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["dt"] <= max_dt].copy()
    lhb["c6"] = lhb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lhb = lhb[lhb["c6"].str.slice(0, 3).isin(["300", "301", "302", "688", "689"])].copy()
    dnm = lhb["OPERATEDEPT_NAME"].astype(str).str.strip()
    dcd = lhb["OPERATEDEPT_CODE"].astype(str).str.strip()
    exp = lhb["EXPLANATION"].astype(str)
    is_inst = dnm.str.contains("机构专用", na=False) | (dcd == "0")
    lhb = lhb[is_inst & (~exp.str.contains("严重异常期间", na=False))].copy()
    lhb["BUY"] = pd.to_numeric(lhb["BUY"], errors="coerce").fillna(0.0)
    lhb["SELL"] = pd.to_numeric(lhb["SELL"], errors="coerce").fillna(0.0)
    lhb["NET"] = pd.to_numeric(lhb["NET"], errors="coerce").fillna(0.0)
    lhb = lhb.drop_duplicates(subset=["dt", "c6", "TRADE_ID", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "BUY", "SELL"]).copy()
    lhb["is_1d"] = ~lhb["EXPLANATION"].astype(str).str.contains("连续|三个交易日|3个交易日", na=False)
    by_tid = lhb.groupby(["dt", "c6", "TRADE_ID", "is_1d"], as_index=False)["NET"].sum()
    by_tid["abs_net"] = by_tid["NET"].abs()
    by_tid.sort_values(["dt", "c6", "is_1d", "abs_net"], ascending=[True, True, False, False], inplace=True)
    by_day = by_tid.drop_duplicates(subset=["dt", "c6"], keep="first").copy()

    ev_by_c6: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    for r in by_day.sort_values(["c6", "dt"]).itertuples(index=False):
        ord_d = datetime.date.fromisoformat(r.dt).toordinal()
        ev_by_c6[r.c6][0].append(ord_d)
        ev_by_c6[r.c6][1].append(float(r.NET) / 1e8)

    net180 = np.zeros(len(df20_keys), dtype=np.float64)
    cnt180 = np.zeros(len(df20_keys), dtype=np.int32)
    net60 = np.zeros(len(df20_keys), dtype=np.float64)
    for i, (c6, sdt) in enumerate(zip(df20_keys["c6"], df20_keys["sig_dt"])):
        ev = ev_by_c6.get(c6)
        if not ev or not sdt:
            continue
        ods, nets = ev
        hi_o = datetime.date.fromisoformat(sdt).toordinal()
        r_idx = bisect.bisect_right(ods, hi_o)
        l180 = bisect.bisect_left(ods, hi_o - 180)
        l60 = bisect.bisect_left(ods, hi_o - 60)
        if r_idx > l180:
            net180[i] = float(sum(nets[l180:r_idx]))
            cnt180[i] = int(sum(1 for v in nets[l180:r_idx] if v > 0))
        if r_idx > l60:
            net60[i] = float(sum(nets[l60:r_idx]))
    return pd.DataFrame({"lhb_inst_net_180d_yi": net180, "lhb_inst_pos_cnt_180d": cnt180, "lhb_inst_net_60d_yi": net60}, index=df20_keys.index)


def load_premarket_tox_reg(cands: pd.DataFrame, max_dt: str) -> tuple[np.ndarray, np.ndarray]:
    """Strictly premarket (< buy_date 09:25:00) tox & reg notices check."""
    if cands.empty:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    codes = sorted(cands["c6"].unique().tolist())
    events: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    cut_max = f"{max_dt} 09:25:00"
    codes_set = set(codes)
    if CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        try:
            q = (
                "SELECT sec_code, pub_datetime_cst, title FROM notices "
                "WHERE pub_datetime_cst >= '2020-09-01' AND pub_datetime_cst <= ? "
                "AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市%' OR title LIKE '%风险%' OR title LIKE '%函%' OR title LIKE '%核查%')"
            )
            for sc, pub, ti in con.execute(q, (cut_max,)):
                c6 = str(sc).zfill(6)
                if c6 not in codes_set:
                    continue
                t, ps = str(ti or ""), str(pub)[:19]
                if TOX_RE.search(t):
                    events[c6][0].append(ps)
                if REG_RE.search(t) and not REG_EXC.search(t):
                    events[c6][1].append(ps)
        finally:
            con.close()
    if REG_TOX_PQ.exists():
        rt = pd.read_parquet(REG_TOX_PQ, columns=["sec_code", "pub_datetime_cst", "title"])
        rt["c6"] = rt["sec_code"].astype(str).str[:6].str.zfill(6)
        rt = rt[rt["c6"].isin(set(codes)) & (rt["pub_datetime_cst"].astype(str) <= cut_max)]
        for r in rt.itertuples(index=False):
            t, ps = str(r.title or ""), str(r.pub_datetime_cst)[:19]
            if TOX_RE.search(t):
                events[r.c6][0].append(ps)
            if REG_RE.search(t) and not REG_EXC.search(t):
                events[r.c6][1].append(ps)
    for c6 in events:
        events[c6][0].sort()
        events[c6][1].sort()
    tox_hit = np.zeros(len(cands), dtype=bool)
    reg_hit = np.zeros(len(cands), dtype=bool)
    for i, (c6, bd) in enumerate(zip(cands["c6"], cands["dt"])):
        ev = events.get(c6)
        if not ev:
            continue
        hi_ts = f"{bd} 09:25:00"
        d90 = (datetime.date.fromisoformat(bd) - datetime.timedelta(days=90)).isoformat()
        d10 = (datetime.date.fromisoformat(bd) - datetime.timedelta(days=10)).isoformat()
        if ev[0]:
            tox_hit[i] = bisect.bisect_left(ev[0], hi_ts) > bisect.bisect_left(ev[0], d90)
        if ev[1]:
            reg_hit[i] = bisect.bisect_left(ev[1], hi_ts) > bisect.bisect_left(ev[1], d10)
    return tox_hit, reg_hit

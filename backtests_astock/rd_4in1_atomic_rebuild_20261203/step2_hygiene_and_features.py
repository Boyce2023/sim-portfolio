#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_hygiene_and_features.py — Step 2: Clean Unified 4-in-1 Consecutive-Board Base & Scale-Invariant Atoms
Ultra-lean 3-pass memory-safe builder (Peak RSS < 1.2 GB, single-thread OMP/BLAS/PyArrow=1):
  - _cache/univ_trunc2024.parquet (all inputs strictly <= 2024-12-31)
  - _cache/univ_full.parquet      (all inputs strictly <= 2026-12-03)

Enforces ALL Chapter 2 Iron Laws:
  - assert "yfinance" not in sys.modules
  - ZERO 2016-2020 rows loaded (modern registration regime 2021-01-04+ only)
  - Merges a_daily.parquet + a_delisted_daily.parquet + stock_flow_chip_pit.parquet
  - assert_no_fwd(df) on mainline_reflexivity_pit.parquet
  - ZERO financial/valuation/low-vol features
  - 100% market-relative normalized size/amount/LHB features (zero fixed-yuan cutoffs)
  - All SQLite connections use ?mode=ro and uri=True
  - Runs 12-month sawtooth audit on institutional/holdings columns
  - Proves zero feature truncation drift between univ_trunc2024 and univ_full <= 2024-12-16
  - Prints ZERO 2025+ return statistics (blind vault remains sealed until Step 5)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import bisect
import gc
import json
import math
import re
import resource
import sqlite3
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

A_DAILY_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
PQ1_PATH = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
PQ2_PATH = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
SW_PIT_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
KPL_MERGED = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
ZDJK_DIR = SIM / "data/kpl/zdjk"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
REG_TOX_PQ = SIM / "data/pit_reg_tox_notices_5y_complete.parquet"
HOLDERS_ALL = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
HOLDERS_FREE = SIM / "backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json"

DB_ZT_TAPE = SIM / "data/zt_micro_tape_5y_pit.db"
DB_PIT_NOTICES = SIM / "data/cninfo_notices_5y_pit.db"
DB_XQ_GB = SIM / "data/xueqiu_guba_5y_pit.db"
DB_COMM = SIM / "data/astock_community_5y_pit.db"
LHB_BUY_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})

NON_THEME = {
    "", "其他", "公告", "ST板块", "三季报增长", "业绩增长", "半年报增长",
    "年报增长", "一季报增长", "中报增长", "次新股", "核准制次新股", "注册制次新股",
    "回购", "增持", "高送转", "摘帽", "预盈预增",
}
EVENT_BASKET = {
    "并购重组", "股权转让", "资产注入", "国企改革", "央企改革", "地方国资改革",
    "业绩增长", "预盈预增", "摘帽", "回购", "增持", "次新股", "高送转", "参股新股",
    "三季报增长", "半年报增长", "年报增长", "一季报增长", "中报增长",
}
TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|终止上市)"
)
REG_INC = ("监管工作函", "监管函", "关注函", "重点监控", "停牌核查", "问询函", "警示函")
REG_EXC = ("回复", "回函", "取消", "撤销", "解除", "不予", "核查意见", "延期")
MA_PAT = re.compile(r"(重组|收购|股权转让|实控人变更|控制权变更|资产注入|借壳|重大合同|中标)")
Q_RE = re.compile(r"(?:量化|华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|开源.*西安西大街|国泰君安.*总部|国泰海通.*总部|摩根大通)")
SURF_YZ = re.compile(r"(?:上塘路|财通.*杭州上塘|东方财富.*昌都|佛山|绿景路|苏南|消闲派|国泰(?:君安|海通).*宜昌|开源.*西安西大街)")
RE_LHASA = re.compile(r"(?:拉萨|山南|昌都)")


def assert_no_fwd(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if c in FORBIDDEN_FWD_COLS or str(c).startswith("fwd_")]
    assert not bad, f"FORBIDDEN fwd_* 未来标签列混入特征矩阵: {bad}"


def audit_monthly_calendar_sawtooth(
    df: pd.DataFrame, feat_col: str, date_col: str = "buy_date", max_month_pos_gap: float = 0.35,
) -> float:
    work = df[[date_col, feat_col]].dropna().copy()
    if work.empty:
        return 0.0
    work["month"] = pd.to_datetime(work[date_col]).dt.month
    stats = work.groupby("month")[feat_col].agg(pos_ratio=lambda s: float((s > 0).mean())).reindex(range(1, 13))
    spread = float(stats["pos_ratio"].max() - stats["pos_ratio"].min())
    assert spread <= max_month_pos_gap, f"CALENDAR SAWTOOTH ALERT: {feat_col} spread={spread:.3f} > {max_month_pos_gap}"
    return spread


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _norm_xq_pid(raw_pid: Any) -> str:
    s = str(raw_pid or "").strip()
    if s.startswith("xq_"):
        return s[3:]
    if s.startswith("xq") and s[2:].isdigit():
        return s[2:]
    return s


def _time_to_min_from_0930(tstr: Any) -> float:
    if tstr is None or pd.isna(tstr):
        return np.nan
    s = str(tstr).strip()
    if not s or s.startswith("99") or s in ("None", "nan", "NaN", "<NA>"):
        return np.nan
    try:
        if ":" in s:
            parts = s.split(":")
            hh, mm = int(parts[0]), int(parts[1])
        else:
            val = int(float(s))
            hh, mm = val // 100, val % 100
        if hh < 9 or (hh == 9 and mm <= 30):
            return 0.0
        if hh < 12:
            return float((hh - 9) * 60 + (mm - 30))
        return float(120 + (hh - 13) * 60 + mm)
    except Exception:
        return np.nan


def _load_sw2_lookup(end_cutoff: str) -> dict[str, tuple[list[str], list[str]]]:
    sw = pd.read_parquet(SW_PIT_PQ)
    sw = sw[sw["start_date"].astype(str).str[:10] <= end_cutoff].copy()
    sw21 = sw[sw["is_sw2021"]].copy()
    sw14 = sw[~sw["is_sw2021"]].copy()
    xwalk: dict[str, str] = {}
    if not sw21.empty and not sw14.empty:
        s21 = sw21.sort_values(["code", "start_date"]).drop_duplicates("code", keep="first")[["code", "sw2"]].rename(columns={"sw2": "sw2_21"})
        s14 = sw14.sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
        m = s14.merge(s21, on="code", how="inner")
        if not m.empty:
            cw = m.groupby(["industry_code", "sw2_21"]).size().reset_index(name="cnt").sort_values(
                ["industry_code", "cnt", "sw2_21"], ascending=[True, False, True], kind="mergesort"
            ).drop_duplicates("industry_code", keep="first")
            xwalk = dict(zip(cw["industry_code"].astype(str), cw["sw2_21"].astype(str)))
    sw["sw2_res"] = sw["sw2"].fillna(sw["industry_code"].map(xwalk))
    sw = sw[sw["sw2_res"].notna()].sort_values(["code", "start_date", "sw2_res"], kind="mergesort")
    tmp: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in sw[["code", "start_date", "sw2_res"]].itertuples(index=False):
        tmp[str(r.code).zfill(6)].append((str(r.start_date)[:10], str(r.sw2_res)))
    return {c: ([x[0] for x in v], [x[1] for x in v]) for c, v in tmp.items()}


def _get_sw2(sw_lu: dict[str, tuple[list[str], list[str]]], c6: str, dt_s: str) -> str:
    ent = sw_lu.get(c6)
    if not ent:
        return ""
    dts, names = ent
    idx = bisect.bisect_right(dts, dt_s) - 1
    return names[idx] if idx >= 0 else ""


def _load_holders_pit() -> dict[str, list]:
    p_all = json.load(open(HOLDERS_ALL, encoding="utf-8")) if HOLDERS_ALL.exists() else {}
    p_free = json.load(open(HOLDERS_FREE, encoding="utf-8")) if HOLDERS_FREE.exists() else {}
    for c6, lst in p_free.items():
        if lst and c6 not in p_all:
            by_ed = {}
            for it in lst:
                nd = str(it.get("NOTICE_DATE") or "")[:10]
                ed = str(it.get("END_DATE") or "")[:10]
                rt = float(it.get("FREE_HOLDNUM_RATIO") or 0.0)
                if nd >= "2000-01-01" and ed and rt > 0:
                    rec = by_ed.setdefault(ed, [nd, 0.0, 0.0])
                    rec[0] = min(rec[0], nd)
                    rec[1] += rt
                    if rt >= 5.0:
                        rec[2] += rt
            if by_ed:
                p_all[c6] = sorted([[v[0], ed, round(min(95.0, v[1]), 2), round(min(95.0, v[2]), 2)] for ed, v in by_ed.items()])
    return p_all


def build_dataset_for_cutoff(end_cutoff: str) -> pd.DataFrame:
    t0 = time.time()
    print(f"\n[Step 2 Build cutoff={end_cutoff}] Pass 1: Market Regimes & Candidate Keys (RSS={_rss_mb()} MB)...", flush=True)

    # PASS 1: Year-by-year streaming scan on pq1 (Peak RSS < 600 MB) strictly 2021-01-04 <= date <= end_cutoff
    dt_only = ds.dataset(PQ1_PATH, format="parquet").scanner(
        columns=["date"], filter=(ds.field("date") >= "2021-01-04") & (ds.field("date") <= end_cutoff)
    ).to_table()
    cal = sorted(set(dt_only.column("date").to_pylist()))
    del dt_only
    d2i = {d: i for i, d in enumerate(cal)}

    p1_cols = [
        "date", "code6", "mkt", "is_st", "open", "high", "close", "pre_close",
        "amt_yi", "real_free_mcap_yi", "is_zt", "is_yizi", "is_dt", "streak", "open_ret",
    ]
    mkt_agg_parts = []
    zt_codes: set[str] = set()
    end_yr = int(end_cutoff[:4])
    for yr in range(2021, end_yr + 1):
        lo_read = f"{yr - 1}-12-15" if yr > 2021 else "2021-01-04"
        hi_read = min(f"{yr}-12-31", end_cutoff)
        lo_keep = f"{yr}-01-01"
        tbl = ds.dataset(PQ1_PATH, format="parquet").scanner(
            columns=p1_cols,
            filter=(ds.field("date") >= lo_read) & (ds.field("date") <= hi_read),
        ).to_table()
        pq_thin = tbl.to_pandas(self_destruct=True)
        del tbl
        pq_thin["c6"] = pq_thin["code6"].astype(str).str[:6].str.zfill(6)
        pq_thin["dt"] = pq_thin["date"].astype(str).str[:10]
        pq_thin = pq_thin.sort_values(["c6", "dt"], kind="mergesort").drop_duplicates(["c6", "dt"], keep="last").reset_index(drop=True)
        pq_thin["d_idx"] = pq_thin["dt"].map(d2i).fillna(-99).astype(np.int32)
        pq_thin["is_st"] = pq_thin["is_st"].fillna(False).astype(bool)
        pq_thin["is_zt"] = pq_thin["is_zt"].fillna(False).astype(bool)
        pq_thin["is_yizi"] = pq_thin["is_yizi"].fillna(False).astype(bool)
        pq_thin["is_dt"] = pq_thin["is_dt"].fillna(False).astype(bool)
        pq_thin["streak"] = pq_thin["streak"].fillna(0).astype(np.int16)

        g = pq_thin.groupby("c6", sort=False)
        prev_didx = g["d_idx"].shift(1).fillna(-99).to_numpy(np.int32)
        prev_st = g["streak"].shift(1).fillna(0).to_numpy(np.int16)
        prev2_st = g["streak"].shift(2).fillna(0).to_numpy(np.int16)
        prev_zt = g["is_zt"].shift(1).fillna(False).to_numpy(bool)
        prev_yz = g["is_yizi"].shift(1).fillna(False).to_numpy(bool)

        in_yr = pq_thin["dt"].to_numpy() >= lo_keep
        d_idx_arr = pq_thin["d_idx"].to_numpy(np.int32)
        dt_col = pq_thin["dt"].to_numpy()
        mkt_col = pq_thin["mkt"].to_numpy()
        st_col = pq_thin["is_st"].to_numpy(bool)
        zt_col = pq_thin["is_zt"].to_numpy(bool)
        dt_flag = pq_thin["is_dt"].to_numpy(bool)
        yz_col = pq_thin["is_yizi"].to_numpy(bool)
        hi_col = pq_thin["high"].to_numpy(float)
        cl_col = pq_thin["close"].to_numpy(float)
        op_col = pq_thin["open"].to_numpy(float)
        pc_col = pq_thin["pre_close"].to_numpy(float)
        oret_col = pq_thin["open_ret"].to_numpy(float)
        streak_col = pq_thin["streak"].to_numpy(np.int16)

        is10 = np.isin(mkt_col, ["SH10", "SZ10"]) & (~st_col)
        is20 = (mkt_col == "20cm") & (~st_col)
        zt_px10 = np.floor(pc_col * 1.10 * 100.0 + 0.5) / 100.0
        dt_px10 = np.floor(pc_col * 0.90 * 100.0 + 0.5) / 100.0
        touch10 = is10 & (pc_col > 0) & (hi_col >= zt_px10 - 0.005)
        zt10 = is10 & zt_col
        dt10 = is10 & (dt_flag | ((pc_col > 0) & (cl_col <= dt_px10 + 0.005)))
        nuke10 = touch10 & (pc_col > 0) & ((cl_col / np.maximum(pc_col, 1e-4) - 1.0) <= -0.05)

        adj_ok = (d_idx_arr - prev_didx) == 1
        p1_m = is10 & adj_ok & (prev_st == 1)
        p2_m = is10 & adj_ok & (prev_st == 2)
        reb_den = is10 & adj_ok & (prev2_st >= 3) & (~prev_zt)
        reb_num = reb_den & zt_col
        fb20_deep = is20 & adj_ok & prev_zt & (~prev_yz) & (~yz_col) & (op_col > 0) & (oret_col >= -0.10) & (oret_col <= -0.03)

        tmp_m = pd.DataFrame({
            "dt": dt_col[in_yr],
            "amt": pq_thin["amt_yi"].fillna(0.0).to_numpy(float)[in_yr],
            "rfmv": pq_thin["real_free_mcap_yi"].fillna(0.0).to_numpy(float)[in_yr],
            "zt10": zt10[in_yr].astype(np.int32),
            "touch10": touch10[in_yr].astype(np.int32),
            "dt10": dt10[in_yr].astype(np.int32),
            "st10": np.where(is10[in_yr], streak_col[in_yr], 0),
            "nuke10": nuke10[in_yr].astype(np.int32),
            "p1_den": p1_m[in_yr].astype(np.int32),
            "p1_num": (p1_m & zt_col)[in_yr].astype(np.int32),
            "p2_den": p2_m[in_yr].astype(np.int32),
            "p2_num": (p2_m & zt_col)[in_yr].astype(np.int32),
            "reb_den": reb_den[in_yr].astype(np.int32),
            "reb_num": reb_num[in_yr].astype(np.int32),
            "fb20_deep": fb20_deep[in_yr].astype(np.int32),
        })
        mkt_agg_parts.append(tmp_m.groupby("dt", sort=True).agg(
            mkt_amt_yi=("amt", "sum"), mkt_rfmv_yi=("rfmv", "sum"),
            mkt10_zt_cnt=("zt10", "sum"), mkt10_touch_cnt=("touch10", "sum"),
            mkt10_dt_cnt=("dt10", "sum"), mkt10_max_streak=("st10", "max"),
            mkt10_nuke_cnt=("nuke10", "sum"), p1_den=("p1_den", "sum"),
            p1_num=("p1_num", "sum"), p2_den=("p2_den", "sum"),
            p2_num=("p2_num", "sum"), reb_den=("reb_den", "sum"),
            reb_num=("reb_num", "sum"), fb20_deep=("fb20_deep", "sum"),
        ))
        zt_codes.update(pq_thin.loc[in_yr & is10 & zt_col, "c6"].unique())
        del tmp_m, pq_thin
        pa.default_memory_pool().release_unused()
        gc.collect()

    mkt_agg = pd.concat(mkt_agg_parts).groupby(level=0).sum().reindex(cal, fill_value=0)
    del mkt_agg_parts

    mkt_agg["mkt10_seal_rate"] = mkt_agg["mkt10_zt_cnt"] / np.maximum(mkt_agg["mkt10_touch_cnt"], 1.0)
    mkt_agg["p12_rate"] = mkt_agg["p1_num"] / np.maximum(mkt_agg["p1_den"], 1.0)
    mkt_agg["p23_rate"] = mkt_agg["p2_num"] / np.maximum(mkt_agg["p2_den"], 1.0)
    rd10 = mkt_agg["reb_den"].rolling(10, min_periods=1).sum()
    rn10 = mkt_agg["reb_num"].rolling(10, min_periods=1).sum()
    mkt_agg["mkt10_reb_r10"] = np.where(rd10 >= 3, rn10 / np.maximum(rd10, 1.0), 0.15)

    t1_cols = ["mkt_amt_yi", "mkt_rfmv_yi", "mkt10_zt_cnt", "mkt10_dt_cnt", "mkt10_max_streak",
               "mkt10_seal_rate", "mkt10_nuke_cnt", "p12_rate", "p23_rate", "mkt10_reb_r10"]
    mkt_t1 = mkt_agg[t1_cols].shift(1).bfill()
    mkt_t1.columns = [f"{c}_t1" for c in t1_cols]
    mkt_t1["mkt20_fb_deep_0925"] = mkt_agg["fb20_deep"].astype(float)

    idx_raw = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8"))
    csi_map = {k: float(v) for k, v in idx_raw.get("sh000300", {}).items() if "2021-01-04" <= k <= end_cutoff}
    sh_map = {k: float(v) for k, v in idx_raw.get("sh000002", {}).items() if "2021-01-04" <= k <= end_cutoff}
    sz_map = {k: float(v) for k, v in idx_raw.get("sz399107", {}).items() if "2021-01-04" <= k <= end_cutoff}
    csi_s = pd.Series([csi_map.get(d, np.nan) for d in cal], index=cal).ffill()
    mkt_t1["csi300_ret_1d_t1"] = (csi_s.shift(1) / csi_s.shift(2) - 1.0).fillna(0.0)
    mkt_t1["csi300_ret_5d_t1"] = (csi_s.shift(1) / csi_s.shift(6) - 1.0).fillna(0.0)
    mkt_t1_dict = mkt_t1.to_dict("index")
    del mkt_agg, mkt_t1

    if A_DELISTED_PQ.exists():
        adel_c6 = ds.dataset(A_DELISTED_PQ, format="parquet").scanner(
            columns=["ticker"], filter=(ds.field("date") >= pd.Timestamp("2021-01-04")) & (ds.field("date") <= pd.Timestamp(end_cutoff))
        ).to_table().column("ticker").to_pylist()
        zt_codes.update(str(t)[:6].zfill(6) for t in adel_c6 if str(t)[:2] in ("00", "60"))
    zt_sorted = sorted(zt_codes)
    print(f"  Pass 1 done: {len(zt_sorted)} codes (RSS={_rss_mb()} MB)", flush=True)

    # PASS 2: Sharded 8-chunk load of a_daily + a_delisted_daily (Peak RSS < 900 MB!)
    ad_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    cand_parts: list[pd.DataFrame] = []
    n_shards = 8
    shard_list = [zt_sorted[i::n_shards] for i in range(n_shards)]

    def _dev_px(c6_v: str, row_i: int, st_b: int, dt_arr_l, c_arr_l, af_arr_l) -> float:
        imap = sh_map if c6_v.startswith("60") else sz_map
        k_prev = row_i - 1
        if k_prev < st_b:
            return 99999.0
        ir = imap.get(dt_arr_l[k_prev])
        if not ir:
            return 99999.0
        adj_k = af_arr_l[row_i]
        bp = 99999.0
        for m in range(1, min(11, row_i - st_b + 1)):
            p = row_i - m
            bi = imap.get(dt_arr_l[p])
            bc = c_arr_l[p] * af_arr_l[p] / adj_k
            if bi and bc > 0:
                bp = min(bp, bc * (1.93 + (ir / bi - 1.0)))
        for m in range(1, min(31, row_i - st_b + 1)):
            p = row_i - m
            bi = imap.get(dt_arr_l[p])
            bc = c_arr_l[p] * af_arr_l[p] / adj_k
            if bi and bc > 0:
                bp = min(bp, bc * (2.93 + (ir / bi - 1.0)))
        return float(bp)

    for sh_c6 in shard_list:
        if not sh_c6:
            continue
        sh_tks = [f"{c}.SH" if c.startswith("6") else f"{c}.SZ" for c in sh_c6]
        flt_ad = (ds.field("date") >= pd.Timestamp("2021-01-04")) & (ds.field("date") <= pd.Timestamp(end_cutoff)) & ds.field("ticker").isin(sh_tks)
        t_act = ds.dataset(A_DAILY_PQ, format="parquet").scanner(columns=ad_cols, filter=flt_ad).to_table()
        df_act = t_act.to_pandas(self_destruct=True)
        del t_act
        df_act["dl"] = 0
        parts = [df_act]
        if A_DELISTED_PQ.exists():
            t_del = ds.dataset(A_DELISTED_PQ, format="parquet").scanner(columns=ad_cols, filter=flt_ad).to_table()
            df_del = t_del.to_pandas(self_destruct=True)
            del t_del
            if not df_del.empty:
                df_del["dl"] = 1
                parts.append(df_del)
        raw = pd.concat(parts, ignore_index=True)
        del parts, df_act
        raw["c6"] = raw["ticker"].astype(str).str[:6].str.zfill(6)
        raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
        raw = raw[
            raw["ticker"].astype(str).str.endswith((".SH", ".SZ"))
            & (raw["dt"] >= "2021-01-04") & (raw["dt"] <= end_cutoff)
        ].sort_values(["c6", "dt", "dl"], kind="mergesort").drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)
        raw["d_idx"] = raw["dt"].map(d2i).astype(np.int32)
        raw["adjf"] = np.where((raw["close"] > 0) & raw["adj_close"].notna() & (raw["adj_close"] > 0), raw["adj_close"] / raw["close"], 1.0)
        raw["adj_open"] = raw["open"] * raw["adjf"]
        raw["adj_high"] = raw["high"] * raw["adjf"]
        raw["adj_low"] = raw["low"] * raw["adjf"]
        raw["adj_close_clean"] = np.where(raw["adj_close"].notna() & (raw["adj_close"] > 0), raw["adj_close"], raw["close"])

        t_ps = ds.dataset(PQ1_PATH, format="parquet").scanner(
            columns=["date", "code6", "name", "mkt", "is_st", "listed_days", "pre_close", "streak"],
            filter=(ds.field("date") >= "2021-01-04") & (ds.field("date") <= end_cutoff) & ds.field("code6").isin(sh_c6),
        ).to_table()
        pq_s = t_ps.to_pandas(self_destruct=True)
        del t_ps
        pq_s["c6"] = pq_s["code6"].astype(str).str[:6].str.zfill(6)
        pq_s["dt"] = pq_s["date"].astype(str).str[:10]
        pq_s = pq_s.drop_duplicates(["c6", "dt"], keep="last").drop(columns=["date", "code6"])

        raw = raw.merge(pq_s, on=["c6", "dt"], how="left")
        del pq_s

        raw["name"] = raw["name"].fillna("").astype(str)
        raw["is_st"] = raw["is_st"].fillna(False).astype(bool) | raw["name"].str.contains("ST|退", regex=True)
        mkt_fb = np.where(raw["c6"].str.startswith("60"), "SH10", "SZ10")
        raw["mkt"] = np.where(raw["mkt"].notna(), raw["mkt"], mkt_fb)
        raw["streak"] = raw["streak"].fillna(0).astype(np.int16)

        g = raw.groupby("c6", sort=False)
        raw["prev_dt"] = g["dt"].shift(1)
        raw["prev_d_idx"] = g["d_idx"].shift(1).fillna(-99).astype(np.int32)
        raw["prev_adj_c"] = g["adj_close_clean"].shift(1)
        raw["pre_close_adj"] = np.where(raw["adjf"] > 0, raw["prev_adj_c"] / raw["adjf"], raw["pre_close"])
        raw["open_ret"] = np.where((raw["pre_close_adj"] > 0) & (raw["open"] > 0), raw["open"] / raw["pre_close_adj"] - 1.0, np.nan)
        raw["lim_rate"] = np.where(raw["is_st"], 0.05, 0.10)
        raw["zt_px"] = np.floor(raw["pre_close_adj"] * (1.0 + raw["lim_rate"]) * 100.0 + 0.5) / 100.0
        raw["dt_px"] = np.floor(raw["pre_close_adj"] * (1.0 - raw["lim_rate"]) * 100.0 + 0.5) / 100.0
        raw["is_zt_exact"] = (raw["volume"] > 0) & (raw["pre_close_adj"] > 0) & (raw["close"] >= raw["zt_px"] - 0.005)
        raw["is_dt_exact"] = (raw["volume"] > 0) & (raw["pre_close_adj"] > 0) & (raw["close"] <= raw["dt_px"] + 0.005)
        raw["is_yizi_exact"] = raw["is_zt_exact"] & (raw["open"] >= raw["zt_px"] - 0.005) & (raw["low"] >= raw["zt_px"] - 0.005)

        raw["prev_zt"] = g["is_zt_exact"].shift(1).fillna(False).astype(bool)
        raw["prev_streak"] = g["streak"].shift(1).fillna(0).astype(np.int16)
        raw["prev_is_yizi"] = g["is_yizi_exact"].shift(1).fillna(False).astype(bool)

        cand_mask = (
            raw["mkt"].isin(["SH10", "SZ10"]) & (~raw["is_st"])
            & (raw["d_idx"] - raw["prev_d_idx"] == 1)
            & raw["prev_zt"]
            & raw["prev_streak"].isin([1, 2, 3, 4])
            & (raw["volume"] > 0) & (raw["open"] > 0)
            & (~raw["is_yizi_exact"]) & (raw["open_ret"] < 0.097)
        )
        cand_indices = np.flatnonzero(cand_mask.to_numpy())
        if len(cand_indices) == 0:
            del raw
            continue

        c6_arr = raw["c6"].to_numpy()
        dt_arr = raw["dt"].to_numpy()
        o_arr = raw["open"].to_numpy(float)
        h_arr = raw["high"].to_numpy(float)
        l_arr = raw["low"].to_numpy(float)
        c_arr = raw["close"].to_numpy(float)
        ac_arr = raw["adj_close_clean"].to_numpy(float)
        ah_arr = raw["adj_high"].to_numpy(float)
        al_arr = raw["adj_low"].to_numpy(float)
        ao_arr = raw["adj_open"].to_numpy(float)
        af_arr = raw["adjf"].to_numpy(float)
        vol_arr = raw["volume"].to_numpy(float)
        pc_arr = raw["pre_close_adj"].to_numpy(float)
        dtp_arr = raw["dt_px"].to_numpy(float)
        iszt_arr = raw["is_zt_exact"].to_numpy(bool)
        isdt_arr = raw["is_dt_exact"].to_numpy(bool)
        isyz_arr = raw["is_yizi_exact"].to_numpy(bool)
        pst_arr = raw["prev_streak"].to_numpy(int)

        code_bounds: dict[str, tuple[int, int]] = {}
        cur_c, st_i = c6_arr[0], 0
        for idx_r in range(1, len(c6_arr)):
            if c6_arr[idx_r] != cur_c:
                code_bounds[cur_c] = (st_i, idx_r)
                cur_c, st_i = c6_arr[idx_r], idx_r
        code_bounds[cur_c] = (st_i, len(c6_arr))

        def _daily_zt_chain_ret(row_i: int, en_i: int, s_len: int) -> tuple[float, float, str, int, float, str]:
            buy_adj = ao_arr[row_i]
            if buy_adj <= 0 or row_i + 1 >= en_i:
                return np.nan, np.nan, dt_arr[row_i], 1500, np.nan, "end_data"
            k1 = row_i + 1
            while k1 < en_i - 1 and (vol_arr[k1] <= 0 or (np.isfinite(dtp_arr[k1]) and o_arr[k1] <= dtp_arr[k1] + 0.005 and h_arr[k1] <= dtp_arr[k1] + 0.005)):
                k1 += 1
            px_t1 = o_arr[k1] * af_arr[k1] if (k1 > row_i + 1 and vol_arr[k1] > 0) else (ac_arr[k1] if vol_arr[k1] > 0 else buy_adj)
            o2t1c_030 = (px_t1 / buy_adj) * (1.0 - 0.0030) - 1.0

            def _finish(kx: int, rsn: str) -> tuple[float, float, str, int, str]:
                if isdt_arr[kx] and kx + 1 < en_i:
                    kd = kx + 1
                    while kd < en_i - 1 and (vol_arr[kd] <= 0 or (np.isfinite(dtp_arr[kd]) and o_arr[kd] <= dtp_arr[kd] + 0.005 and h_arr[kd] <= dtp_arr[kd] + 0.005)):
                        kd += 1
                    px_r = o_arr[kd] * af_arr[kd] if (kd > kx and vol_arr[kd] > 0) else (ac_arr[kd] if vol_arr[kd] > 0 else buy_adj)
                    hh = 925 if (kd > kx and vol_arr[kd] > 0) else 1500
                    return (px_r / buy_adj) * 0.9970 - 1.0, (px_r / buy_adj) * 0.9920 - 1.0, dt_arr[kd], hh, f"{rsn}|dt_defer"
                px_r = ac_arr[kx] if vol_arr[kx] > 0 else buy_adj
                return (px_r / buy_adj) * 0.9970 - 1.0, (px_r / buy_adj) * 0.9920 - 1.0, dt_arr[kx], 1500, rsn

            if iszt_arr[row_i]:
                k = row_i + 1
                while k < en_i and (k - row_i) <= 10:
                    if vol_arr[k] <= 0:
                        k += 1; continue
                    if np.isfinite(dtp_arr[k]) and o_arr[k] <= dtp_arr[k] + 0.005 and h_arr[k] <= dtp_arr[k] + 0.005 and k + 1 < en_i:
                        r30, r80, ed, eh, rs = _finish(k, "zt_dt_open")
                        return o2t1c_030, r30, ed, eh, r80, rs
                    if iszt_arr[k]:
                        k += 1; continue
                    r30, r80, ed, eh, rs = _finish(k, "zt_break_eod")
                    return o2t1c_030, r30, ed, eh, r80, rs
                r30, r80, ed, eh, rs = _finish(min(en_i - 1, k), "zt_max_eod")
                return o2t1c_030, r30, ed, eh, r80, rs
            else:
                k_d1 = row_i + 1
                while k_d1 < en_i - 1 and (vol_arr[k_d1] <= 0 or (np.isfinite(dtp_arr[k_d1]) and o_arr[k_d1] <= dtp_arr[k_d1] + 0.005 and h_arr[k_d1] <= dtp_arr[k_d1] + 0.005)):
                    k_d1 += 1
                if k_d1 > row_i + 1 and vol_arr[k_d1] > 0:
                    px_r = o_arr[k_d1] * af_arr[k_d1]
                    return o2t1c_030, (px_r / buy_adj) * 0.9970 - 1.0, dt_arr[k_d1], 925, (px_r / buy_adj) * 0.9920 - 1.0, "yizi_dt_open"
                pc0, pc1 = pc_arr[row_i], pc_arr[k_d1]
                op1_r = (o_arr[k_d1] / pc1 - 1.0) if pc1 > 0 else 0.0
                if not (c_arr[row_i] >= pc0 and op1_r >= 0.005) and not (s_len == 2):
                    px_r = o_arr[k_d1] * af_arr[k_d1]
                    return o2t1c_030, (px_r / buy_adj) * 0.9970 - 1.0, dt_arr[k_d1], 925, (px_r / buy_adj) * 0.9920 - 1.0, "fail_open_cut"
                if iszt_arr[k_d1]:
                    k = k_d1 + 1
                    while k < en_i and (k - row_i) <= 10:
                        if vol_arr[k] <= 0:
                            k += 1; continue
                        if iszt_arr[k]:
                            k += 1; continue
                        r30, r80, ed, eh, rs = _finish(k, "d1zt_break")
                        return o2t1c_030, r30, ed, eh, r80, rs
                    r30, r80, ed, eh, rs = _finish(min(en_i - 1, k), "d1zt_max")
                    return o2t1c_030, r30, ed, eh, r80, rs
                r30, r80, ed, eh, rs = _finish(k_d1, "unseal_d1_eod")
                return o2t1c_030, r30, ed, eh, r80, rs

        n_c = len(cand_indices)
        pre_pos20 = np.full(n_c, np.nan)
        pre_ret10 = np.full(n_c, np.nan)
        pre_d0_pct = np.full(n_c, np.nan)
        b1_is_yizi = np.zeros(n_c, dtype=np.int8)
        dev_headroom = np.full(n_c, np.nan)
        o2t1c_vec = np.full(n_c, np.nan)
        dly_ret30_vec = np.full(n_c, np.nan)
        dly_ret80_vec = np.full(n_c, np.nan)
        dly_ed_vec: list[str] = []
        dly_eh_vec = np.zeros(n_c, dtype=np.int16)
        dly_rsn_vec: list[str] = []
        prev_dip_vec = np.zeros(n_c, dtype=float)
        prev_close_vec = np.zeros(n_c, dtype=float)

        for pos, ri in enumerate(cand_indices):
            c6_v = c6_arr[ri]
            st_b, en_b = code_bounds[c6_v]
            s_len = int(pst_arr[ri])
            i_pre = ri - s_len - 1
            i_b1 = ri - s_len
            if ri - 1 >= st_b:
                prev_close_vec[pos] = c_arr[ri - 1]
                p_pc = pc_arr[ri - 1]
                prev_dip_vec[pos] = (l_arr[ri - 1] / p_pc - 1.0) if p_pc > 0 else 0.0
            if i_b1 >= st_b:
                b1_is_yizi[pos] = int(isyz_arr[i_b1])
            if i_pre >= st_b + 5:
                lo_w = max(st_b, i_pre - 19)
                mx20 = float(np.max(ah_arr[lo_w:i_pre + 1]))
                mn20 = float(np.min(al_arr[lo_w:i_pre + 1]))
                if mx20 > mn20 + 1e-8:
                    pre_pos20[pos] = (ac_arr[i_pre] - mn20) / (mx20 - mn20)
                if i_pre - 10 >= st_b and ac_arr[i_pre - 10] > 0:
                    pre_ret10[pos] = ac_arr[i_pre] / ac_arr[i_pre - 10] - 1.0
                if i_pre - 1 >= st_b and ac_arr[i_pre - 1] > 0:
                    pre_d0_pct[pos] = ac_arr[i_pre] / ac_arr[i_pre - 1] - 1.0
            dp = _dev_px(c6_v, ri, st_b, dt_arr, c_arr, af_arr)
            dev_headroom[pos] = (dp / o_arr[ri] - 1.0) if (dp < 90000.0 and o_arr[ri] > 0) else 0.50
            o21, dr30, ed_s, eh_i, dr80, rsn_s = _daily_zt_chain_ret(ri, en_b, s_len)
            o2t1c_vec[pos] = o21
            dly_ret30_vec[pos] = dr30
            dly_ret80_vec[pos] = dr80
            dly_ed_vec.append(ed_s)
            dly_eh_vec[pos] = eh_i
            dly_rsn_vec.append(rsn_s)

        sh_df = raw.iloc[cand_indices][[
            "c6", "name", "mkt", "dt", "prev_dt", "prev_streak", "prev_is_yizi", "listed_days",
            "open", "high", "low", "close", "pre_close_adj", "adjf", "open_ret", "zt_px", "dt_px",
            "is_zt_exact", "is_dt_exact", "is_yizi_exact", "dl",
        ]].copy().reset_index(drop=True)
        sh_df["pre_pos20"] = pre_pos20
        sh_df["pre_ret10"] = pre_ret10
        sh_df["pre_d0_pct"] = pre_d0_pct
        sh_df["b1_is_yizi"] = b1_is_yizi
        sh_df["prev_dip_pct"] = prev_dip_vec
        sh_df["prev_close"] = prev_close_vec
        sh_df["dev_headroom"] = dev_headroom
        sh_df["o2t1c_030"] = o2t1c_vec
        sh_df["dly_ret_030"] = dly_ret30_vec
        sh_df["dly_ret_080"] = dly_ret80_vec
        sh_df["dly_exit_date"] = dly_ed_vec
        sh_df["dly_exit_hhmm"] = dly_eh_vec
        sh_df["dly_exit_reason"] = dly_rsn_vec
        cand_parts.append(sh_df)
        del raw, sh_df
        pa.default_memory_pool().release_unused()
        gc.collect()

    cands = pd.concat(cand_parts, ignore_index=True)
    del cand_parts
    cands = cands.rename(columns={"dt": "buy_date"})
    cands["sig_date"] = cands["prev_dt"].astype(str).str[:10]
    cands.drop(columns=["prev_dt"], inplace=True)
    print(f"  Pass 2 sliced to {len(cands)} cands (RSS={_rss_mb()} MB)", flush=True)

    # PASS 3: Merge pq1 sig_date metadata strictly for cand_c6 & cand_sig_dates (tiny!)
    cand_c6_set = set(cands["c6"].unique())
    cand_sd_set = set(cands["sig_date"].unique())
    pq_meta = ds.dataset(PQ1_PATH, format="parquet").scanner(
        columns=[
            "date", "code6", "amt_yi", "turn_pct", "amt_20d_mean", "real_free_mcap_yi", "lock_top10_pct",
            "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lhb_inst_net_1d_yi", "lhb_lasa_buy_pct",
            "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d", "fund_cnt", "top50_pm_cnt",
        ],
        filter=(ds.field("date") >= "2021-01-04") & (ds.field("date") <= end_cutoff) & ds.field("code6").isin(sorted(cand_c6_set)),
    ).to_table().to_pandas()
    pq_meta["c6"] = pq_meta["code6"].astype(str).str[:6].str.zfill(6)
    pq_meta["sig_date"] = pq_meta["date"].astype(str).str[:10]
    pq_meta = pq_meta[pq_meta["sig_date"].isin(cand_sd_set)].drop_duplicates(["c6", "sig_date"], keep="last")
    pq_meta = pq_meta.drop(columns=["date", "code6"]).rename(columns={
        "amt_yi": "prev_amt_yi", "turn_pct": "prev_turn_pct", "amt_20d_mean": "prev_amt20",
        "real_free_mcap_yi": "prev_rfmv_yi", "lock_top10_pct": "prev_lock_pct",
        "seal_ratio": "prev_seal_ratio", "first_seal_hhmm": "prev_first_seal", "reopen_cnt": "prev_reopen_cnt",
        "lhb_inst_net_1d_yi": "prev_lhb_inst", "lhb_lasa_buy_pct": "prev_lhb_lasa",
        "reg_risk_10d": "prev_reg_risk", "reg_letter_10d": "prev_reg_let", "halt_10d": "prev_halt",
        "zdjk_active": "prev_zdjk", "tox_90d": "prev_tox_90d",
        "fund_cnt": "prev_fund_cnt", "top50_pm_cnt": "prev_top50_pm",
    })
    cands = cands.merge(pq_meta, on=["c6", "sig_date"], how="left")
    del pq_meta
    for col_z in ("prev_amt_yi", "prev_turn_pct", "prev_amt20", "prev_rfmv_yi", "prev_lhb_inst", "prev_lhb_lasa", "prev_fund_cnt", "prev_top50_pm"):
        cands[col_z] = cands[col_z].fillna(0.0).astype(float)
    for col_i in ("prev_reg_risk", "prev_reg_let", "prev_halt", "prev_zdjk", "prev_tox_90d"):
        cands[col_i] = cands[col_i].fillna(0).astype(int)

    # Map T-1 market columns
    for col_m in ("mkt_amt_yi_t1", "mkt_rfmv_yi_t1", "mkt10_zt_cnt_t1", "mkt10_dt_cnt_t1",
                  "mkt10_max_streak_t1", "mkt10_seal_rate_t1", "mkt10_nuke_cnt_t1",
                  "p12_rate_t1", "p23_rate_t1", "mkt10_reb_r10_t1", "mkt20_fb_deep_0925",
                  "csi300_ret_1d_t1", "csi300_ret_5d_t1"):
        cands[col_m] = [mkt_t1_dict.get(d, {}).get(col_m, np.nan) for d in cands["buy_date"]]

    # 100% scale-invariant market-normalized features (Chapter 2.3!)
    cands["amt_mkt_bps"] = (cands["prev_amt_yi"] / np.maximum(cands["mkt_amt_yi_t1"], 100.0)) * 10000.0
    cands["rfmv_mkt_bp"] = (cands["prev_rfmv_yi"] / np.maximum(cands["mkt_rfmv_yi_t1"], 1000.0)) * 10000.0
    cands["vol_ratio_20d"] = cands["prev_amt_yi"] / np.maximum(cands["prev_amt20"], 0.05)
    cands["lhb_inst_mkt_norm"] = cands["prev_lhb_inst"] / (np.maximum(cands["mkt_amt_yi_t1"], 1000.0) / 10000.0)
    cands["lhb_inst_to_amt"] = cands["prev_lhb_inst"] / np.maximum(cands["prev_amt_yi"], 0.1)
    cands["gap_to_max_streak"] = cands["mkt10_max_streak_t1"].fillna(4.0) - cands["prev_streak"].astype(float)

    # Holders backfill for lock_top10_pct
    holders_map = _load_holders_pit()
    lk_vals = cands["prev_lock_pct"].to_numpy(float)
    for i, (c6_v, sd_v, cur_lk) in enumerate(zip(cands["c6"], cands["sig_date"], lk_vals)):
        if np.isnan(cur_lk):
            recs = [x for x in holders_map.get(c6_v, []) if isinstance(x, (list, tuple)) and len(x) > 2 and str(x[0]) <= sd_v]
            if recs:
                lk_vals[i] = float(max(recs, key=lambda x: str(x[1]))[2])
    cands["lock_top10_pct_clean"] = np.where(np.isfinite(lk_vals), lk_vals, 35.0)
    del holders_map

    # ZT Micro Tape (?mode=ro)
    con_zt = sqlite3.connect(f"file:{DB_ZT_TAPE}?mode=ro", uri=True)
    zt_df = pd.read_sql_query(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count, plate_name, reason_desc FROM zt_micro_tape WHERE trade_date >= '2021-01-01' AND trade_date <= ?",
        con_zt, params=(end_cutoff,),
    )
    con_zt.close()
    zt_df["c6"] = zt_df["sec_code"].astype(str).str[:6].str.zfill(6)
    zt_df["sd"] = zt_df["trade_date"].astype(str).str[:10]
    zt_df = zt_df.drop_duplicates(["sd", "c6"], keep="last")
    zt_lu = zt_df.set_index(["sd", "c6"]).to_dict("index")
    del zt_df

    fs_min = np.full(len(cands), np.nan)
    obc_arr = np.full(len(cands), np.nan)
    seal_amt_yi = np.full(len(cands), np.nan)
    zt_reason: list[str] = []
    for i, (c6_v, sd_v, pfs, pobc, psr, pamt) in enumerate(zip(
        cands["c6"], cands["sig_date"], cands["prev_first_seal"], cands["prev_reopen_cnt"], cands["prev_seal_ratio"], cands["prev_amt_yi"]
    )):
        z = zt_lu.get((sd_v, c6_v))
        if z is not None:
            m_t = _time_to_min_from_0930(z.get("first_seal_time"))
            fs_min[i] = m_t if np.isfinite(m_t) else _time_to_min_from_0930(pfs)
            obc_arr[i] = float(z["open_board_count"]) if z.get("open_board_count") is not None else float(pobc if pd.notna(pobc) else 0.0)
            sa = float(z.get("seal_amount") or 0.0) / 1e8
            seal_amt_yi[i] = sa if sa > 0 else (float(psr) * float(pamt) if (pd.notna(psr) and pamt > 0) else np.nan)
            zt_reason.append(str(z.get("reason_desc") or z.get("plate_name") or ""))
        else:
            fs_min[i] = _time_to_min_from_0930(pfs)
            obc_arr[i] = float(pobc) if pd.notna(pobc) else 0.0
            seal_amt_yi[i] = (float(psr) * float(pamt)) if (pd.notna(psr) and pamt > 0) else np.nan
            zt_reason.append("")
    cands["prev_first_seal_min"] = fs_min
    cands["prev_open_board_cnt"] = obc_arr
    cands["prev_seal_to_fmv_pct"] = np.where(
        (seal_amt_yi > 0) & (cands["prev_rfmv_yi"] > 0.2),
        seal_amt_yi / np.maximum(cands["prev_rfmv_yi"], 0.5) * 100.0,
        np.where(cands["prev_seal_ratio"].notna(), cands["prev_seal_ratio"].to_numpy(float) * 10.0, 0.0),
    )
    cands["prev_seal_ratio_clean"] = np.where(
        (seal_amt_yi > 0) & (cands["prev_amt_yi"] > 0.05),
        seal_amt_yi / np.maximum(cands["prev_amt_yi"], 0.05),
        cands["prev_seal_ratio"].fillna(0.0),
    )
    del zt_lu

    # KPL dynamic plates strictly 2021-01-04..end_cutoff
    kpl_stock_plate: dict[tuple[str, str], str] = {}
    kpl_plate_sz: dict[tuple[str, str], int] = {}
    plate_elo: dict[str, float] = defaultdict(lambda: 100.0)
    kpl_plate_elo: dict[tuple[str, str], float] = {}
    if KPL_MERGED.exists():
        all_kpl = []
        with open(KPL_MERGED, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                dt_k = str(obj.get("date", ""))[:10]
                if "2021-01-04" <= dt_k <= end_cutoff:
                    all_kpl.append((dt_k, obj.get("plates", [])))
        all_kpl.sort(key=lambda x: x[0])
        for dt_k, pls in all_kpl:
            for pl in pls:
                pname = str(pl.get("plate", "其他")).strip()
                c6s = [str(s[0])[:6].zfill(6) for s in pl.get("stocks", []) if s]
                kpl_plate_sz[(dt_k, pname)] = len(c6s)
                kpl_plate_elo[(dt_k, pname)] = plate_elo[pname]
                if pname not in NON_THEME:
                    for c6_s in c6s:
                        if (dt_k, c6_s) not in kpl_stock_plate:
                            kpl_stock_plate[(dt_k, c6_s)] = pname
            active_today = set()
            for pl in pls:
                pname = str(pl.get("plate", "其他")).strip()
                if pname not in NON_THEME:
                    active_today.add(pname)
                    plate_elo[pname] = 0.90 * plate_elo[pname] + 0.10 * (100.0 + min(30.0, len(pl.get("stocks", [])) * 2.0))
            for pname in list(plate_elo.keys()):
                if pname not in active_today:
                    plate_elo[pname] = 0.95 * plate_elo[pname] + 0.05 * 100.0

    plates_out = []
    plate_sz_out = np.zeros(len(cands), dtype=np.int16)
    plate_elo_out = np.full(len(cands), 100.0)
    is_event_plate = np.zeros(len(cands), dtype=np.int8)
    for i, (sd_v, c6_v, rsn_v) in enumerate(zip(cands["sig_date"], cands["c6"], zt_reason)):
        pn = kpl_stock_plate.get((sd_v, c6_v), "")
        if not pn and rsn_v:
            tok = re.split(r"[+、,，/]", rsn_v)[0].strip()
            if tok and tok not in NON_THEME:
                pn = tok
        if not pn:
            pn = "其他"
        plates_out.append(pn)
        plate_sz_out[i] = kpl_plate_sz.get((sd_v, pn), 1)
        plate_elo_out[i] = kpl_plate_elo.get((sd_v, pn), 100.0)
        is_event_plate[i] = int(pn in EVENT_BASKET)

    cands["plate"] = plates_out
    cands["plate_zt_sz"] = plate_sz_out
    cands["plate_elo_t1"] = plate_elo_out
    cands["is_event_plate"] = is_event_plate
    cands["has_valid_plate"] = (~cands["plate"].isin(list(NON_THEME))) & (cands["is_event_plate"] == 0)

    daily_hhi: dict[str, float] = {}
    plate_rk_map: dict[tuple[str, str], int] = {}
    for sd_v in sorted(cand_sd_set):
        pls_d = [(pn, sz) for (d_k, pn), sz in kpl_plate_sz.items() if d_k == sd_v and pn not in NON_THEME and pn not in EVENT_BASKET and sz >= 1]
        if pls_d:
            pls_d.sort(key=lambda x: (-x[1], x[0]))
            tot_sz = sum(x[1] for x in pls_d)
            daily_hhi[sd_v] = sum((x[1] / tot_sz) ** 2 for x in pls_d)
            for rk_i, (pn, _) in enumerate(pls_d, 1):
                plate_rk_map[(sd_v, pn)] = rk_i
        else:
            daily_hhi[sd_v] = 0.0
    cands["plate_hhi_t1"] = [daily_hhi.get(sd_v, 0.0) for sd_v in cands["sig_date"]]
    cands["plate_rk_t1"] = [plate_rk_map.get((sd_v, pn), 99) for sd_v, pn in zip(cands["sig_date"], cands["plate"])]

    cands["board_open_rk_pct"] = cands.groupby(["buy_date", "prev_streak"])["open_ret"].rank(pct=True, ascending=True)
    cands["board_open_rk_desc"] = cands.groupby(["buy_date", "prev_streak"])["open_ret"].rank(ascending=False, method="min")
    cands["board_rival_cnt"] = cands.groupby(["buy_date", "prev_streak"])["c6"].transform("count")

    vp_df = cands[cands["has_valid_plate"]].copy()
    vp_df["_p_med_open"] = vp_df.groupby(["buy_date", "plate"])["open_ret"].transform("median")
    vp_df["_p_rk"] = vp_df.groupby(["buy_date", "plate"])["open_ret"].rank(ascending=False, method="min")
    vp_df["_p_max_st"] = vp_df.groupby(["buy_date", "plate"])["prev_streak"].transform("max")
    fb_ho_m = (vp_df["prev_streak"] == 1) & (vp_df["open_ret"] >= 0.015)
    vp_df["_p_fb_ho"] = fb_ho_m.groupby([vp_df["buy_date"], vp_df["plate"]]).transform("sum")
    peer_open_lead = np.zeros(len(cands), dtype=float)
    plate_open_rk = np.full(len(cands), 99.0)
    plate_has_higher_b = np.zeros(len(cands), dtype=np.int8)
    plate_fb_ho_cnt = np.zeros(len(cands), dtype=np.int16)
    m_vp = cands["has_valid_plate"].to_numpy(bool)
    peer_open_lead[m_vp] = (vp_df["open_ret"] - vp_df["_p_med_open"]).to_numpy(float)
    plate_open_rk[m_vp] = vp_df["_p_rk"].to_numpy(float)
    plate_has_higher_b[m_vp] = (vp_df["_p_max_st"].to_numpy(int) > vp_df["prev_streak"].to_numpy(int)).astype(np.int8)
    plate_fb_ho_cnt[m_vp] = vp_df["_p_fb_ho"].to_numpy(np.int16)
    cands["plate_open_lead"] = peer_open_lead
    cands["plate_open_rk"] = plate_open_rk
    cands["plate_has_higher_b"] = plate_has_higher_b
    cands["plate_fb_ho_cnt"] = plate_fb_ho_cnt
    del vp_df, kpl_stock_plate, kpl_plate_sz, kpl_plate_elo

    # SW2 + Mainline Reflexivity (ZERO fwd_*)
    sw_lu = _load_sw2_lookup(end_cutoff)
    cands["sw2"] = [_get_sw2(sw_lu, c6_v, sd_v) for c6_v, sd_v in zip(cands["c6"], cands["sig_date"])]
    del sw_lu
    pq2 = ds.dataset(PQ2_PATH, format="parquet").scanner(
        columns=["trade_date", "theme_layer", "theme_name", "score_track4_reflex", "F_zt_1d", "F_amt_share_2d_chg", "F_rel_strength_2d"],
        filter=(ds.field("trade_date") >= "2021-01-04") & (ds.field("trade_date") <= end_cutoff) & (ds.field("theme_layer") == "SW2"),
    ).to_table().to_pandas()
    assert_no_fwd(pq2)
    pq2["sd"] = pq2["trade_date"].astype(str).str[:10]
    pq2_sub = pq2[["sd", "theme_name", "score_track4_reflex", "F_zt_1d", "F_amt_share_2d_chg", "F_rel_strength_2d"]].drop_duplicates(["sd", "theme_name"])
    cands = cands.merge(
        pq2_sub.rename(columns={
            "sd": "sig_date", "theme_name": "sw2",
            "score_track4_reflex": "sw2_reflex_t1", "F_zt_1d": "sw2_zt_1d_t1",
            "F_amt_share_2d_chg": "sw2_amt_chg2d_t1", "F_rel_strength_2d": "sw2_rel_str2d_t1",
        }),
        on=["sig_date", "sw2"], how="left",
    )
    del pq2, pq2_sub

    # LHB 1d-priority deduplicated (project columns + filter by candidate codes)
    lhb_cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "EXPLANATION", "TRADE_ID"]
    lhb_b = ds.dataset(LHB_BUY_PQ, format="parquet").scanner(
        columns=lhb_cols, filter=ds.field("SECURITY_CODE").isin(sorted(cand_c6_set))
    ).to_table().to_pandas(self_destruct=True)
    lhb_s = ds.dataset(LHB_SELL_PQ, format="parquet").scanner(
        columns=lhb_cols, filter=ds.field("SECURITY_CODE").isin(sorted(cand_c6_set))
    ).to_table().to_pandas(self_destruct=True)
    lhb_b["side"] = "B"; lhb_s["side"] = "S"
    lhb = pd.concat([lhb_b, lhb_s], ignore_index=True)
    del lhb_b, lhb_s
    lhb["c6"] = lhb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lhb["sd"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["sd"].isin(cand_sd_set) & (lhb["sd"] <= end_cutoff)].copy()
    lhb["is_three"] = lhb["EXPLANATION"].astype(str).str.contains("三个交易日|3个交易日").astype(int)
    lhb["TRADE_ID_STR"] = lhb["TRADE_ID"].astype(str)
    canon = lhb.groupby(["sd", "c6", "is_three"], as_index=False)["TRADE_ID_STR"].min()
    lhb = lhb.merge(canon, on=["sd", "c6", "is_three"], how="inner")
    lhb["dept"] = lhb["OPERATEDEPT_NAME"].astype(str).str.strip()
    lhb_feat: dict[tuple[str, str], tuple[int, int, int]] = {}
    for (sd_v, c6_v), g_lhb in lhb.groupby(["sd", "c6"], sort=False):
        has_1d = bool((g_lhb["is_three"] == 0).any())
        gu = g_lhb[g_lhb["is_three"] == 0] if has_1d else g_lhb
        buys = gu[gu["side"] == "B"].drop_duplicates(["dept", "BUY", "SELL"])
        sells = gu[gu["side"] == "S"].drop_duplicates(["dept", "BUY", "SELL"])
        b_names = buys["dept"].tolist()
        s_names = sells["dept"].tolist()
        lh_cnt = sum(1 for nm in b_names if RE_LHASA.search(nm))
        surf = int(any(SURF_YZ.search(nm) for nm in b_names))
        q_sell = sum(1 for nm in s_names if Q_RE.search(nm))
        lhb_feat[(sd_v, c6_v)] = (lh_cnt, surf, q_sell)
    del lhb, canon
    cands["lhb_lh_cnt_t1"] = [lhb_feat.get((sd, c6), (0, 0, 0))[0] for sd, c6 in zip(cands["sig_date"], cands["c6"])]
    cands["lhb_surf_yz_t1"] = [lhb_feat.get((sd, c6), (0, 0, 0))[1] for sd, c6 in zip(cands["sig_date"], cands["c6"])]
    cands["lhb_quant_sell_t1"] = [lhb_feat.get((sd, c6), (0, 0, 0))[2] for sd, c6 in zip(cands["sig_date"], cands["c6"])]
    del lhb_feat

    # Xueqiu (?mode=ro)
    xq_by_c6: dict[str, list[tuple[str, str]]] = defaultdict(list)
    con_xq = sqlite3.connect(f"file:{DB_XQ_GB}?mode=ro", uri=True)
    for sym, pid, ts in con_xq.execute(
        "SELECT symbol, post_id, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2021-01-01' AND created_time_str <= ?",
        (f"{end_cutoff} 09:25:00",),
    ):
        c6_s = str(sym)[:6].zfill(6)
        if c6_s in cand_c6_set:
            xq_by_c6[c6_s].append((str(ts), _norm_xq_pid(pid)))
    con_xq.close()
    con_cm = sqlite3.connect(f"file:{DB_COMM}?mode=ro", uri=True)
    for sym, pid, ts in con_cm.execute(
        "SELECT symbol, post_id, pub_datetime_cst FROM community_posts WHERE source='xueqiu' AND pub_datetime_cst >= '2021-01-01' AND pub_datetime_cst <= ?",
        (f"{end_cutoff} 09:25:00",),
    ):
        c6_s = str(sym)[:6].zfill(6)
        if c6_s in cand_c6_set:
            xq_by_c6[c6_s].append((str(ts), _norm_xq_pid(pid)))
    con_cm.close()
    xq_ts_arrs = {c6_s: ([x[0] for x in sorted(lst)], [x[1] for x in sorted(lst)]) for c6_s, lst in xq_by_c6.items()}
    del xq_by_c6
    xq_cnt_pre = np.zeros(len(cands), dtype=np.int32)
    for i, (c6_s, sd_v, bd_v) in enumerate(zip(cands["c6"], cands["sig_date"], cands["buy_date"])):
        ent = xq_ts_arrs.get(c6_s)
        if ent:
            ts_l, pid_l = ent
            lo = bisect.bisect_left(ts_l, f"{sd_v} 00:00:00")
            hi = bisect.bisect_left(ts_l, f"{bd_v} 09:25:00")
            if hi > lo:
                xq_cnt_pre[i] = len(set(pid_l[lo:hi]))
    cands["xq_cnt_pre"] = xq_cnt_pre
    del xq_ts_arrs

    # Notices (?mode=ro)
    con_nt = sqlite3.connect(f"file:{DB_PIT_NOTICES}?mode=ro", uri=True)
    nt_rows = con_nt.execute(
        "SELECT sec_code, pub_datetime_cst, trade_date_avail, title FROM notices WHERE pub_datetime_cst >= '2020-10-01' AND pub_datetime_cst <= ?",
        (f"{end_cutoff} 09:25:00",),
    ).fetchall()
    con_nt.close()
    nt_by_c6: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for sc, pdt, av, ti in nt_rows:
        c6_s = str(sc)[:6].zfill(6)
        if c6_s in cand_c6_set:
            nt_by_c6[c6_s].append((str(pdt), str(av or ""), str(ti or "")))
    del nt_rows
    rt_pq = pd.read_parquet(REG_TOX_PQ, columns=["sec_code", "pub_datetime_cst", "title"])
    rt_pq["c6"] = rt_pq["sec_code"].astype(str).str[:6].str.zfill(6)
    rt_pq = rt_pq[rt_pq["c6"].isin(cand_c6_set) & (rt_pq["pub_datetime_cst"].astype(str) <= f"{end_cutoff} 09:25:00")]
    for sc, pdt, ti in zip(rt_pq["c6"], rt_pq["pub_datetime_cst"], rt_pq["title"]):
        nt_by_c6[sc].append((str(pdt), "", str(ti or "")))
    del rt_pq
    for c6_s in nt_by_c6:
        nt_by_c6[c6_s].sort(key=lambda x: x[0])

    zdjk_by_dt: dict[str, set[str]] = {}
    if ZDJK_DIR.exists():
        for zf in ZDJK_DIR.glob("*.json"):
            bname = zf.stem
            if bname.isdigit() and len(bname) == 8:
                ds_iso = f"{bname[:4]}-{bname[4:6]}-{bname[6:8]}"
                if "2021-01-01" <= ds_iso <= end_cutoff:
                    try:
                        zd = json.loads(zf.read_text(encoding="utf-8"))
                        zdjk_by_dt[ds_iso] = {str(it[0]).zfill(6) for it in zd.get("List", []) if it}
                    except Exception:
                        pass

    notice_tox = np.zeros(len(cands), dtype=bool)
    notice_reg = np.zeros(len(cands), dtype=bool)
    notice_ma = np.zeros(len(cands), dtype=bool)
    for i, (c6_s, bd_v) in enumerate(zip(cands["c6"], cands["buy_date"])):
        ts_bd = pd.Timestamp(bd_v)
        d90 = (ts_bd - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        d10 = (ts_bd - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        d4 = (ts_bd - pd.Timedelta(days=4)).strftime("%Y-%m-%d")
        cut = f"{bd_v} 09:25:00"
        lst = nt_by_c6.get(c6_s)
        if lst:
            lo = bisect.bisect_left(lst, (d90, "", ""))
            for idx_n in range(lo, len(lst)):
                pdt, av, ti = lst[idx_n]
                if pdt >= cut:
                    break
                if av and av > bd_v:
                    continue
                if TOX_STRICT_RE.search(ti):
                    notice_tox[i] = True
                if pdt[:10] >= d10 and any(w in ti for w in REG_INC) and not any(w in ti for w in REG_EXC):
                    notice_reg[i] = True
                if pdt[:10] >= d4 and MA_PAT.search(ti) and not any(w in ti for w in ("不涉及", "不存在", "澄清", "风险提示")):
                    notice_ma[i] = True
        for d_chk, zset in zdjk_by_dt.items():
            if d10 <= d_chk < bd_v and c6_s in zset:
                notice_reg[i] = True
                break
    cands["notice_tox_strict"] = notice_tox
    cands["notice_reg_strict"] = notice_reg
    cands["notice_ma"] = notice_ma
    del nt_by_c6, zdjk_by_dt

    cands["hygiene_ok"] = (
        (cands["listed_days"].fillna(0) >= 60)
        & (cands["prev_amt20"] >= 0.30)
        & (cands["prev_tox_90d"] == 0) & (~cands["notice_tox_strict"])
        & (cands["prev_reg_risk"] == 0) & (cands["prev_reg_let"] == 0)
        & (cands["prev_halt"] == 0) & (cands["prev_zdjk"] == 0) & (~cands["notice_reg_strict"])
        & ((~cands["prev_is_yizi"]) | (cands["prev_streak"] == 4))
        & ((cands["prev_streak"] < 4) | (cands["dev_headroom"] >= 0.12))
    )

    sp_fc = audit_monthly_calendar_sawtooth(cands, "prev_fund_cnt", "buy_date", 0.35)
    sp_pm = audit_monthly_calendar_sawtooth(cands, "prev_top50_pm", "buy_date", 0.35)
    assert_no_fwd(cands)
    print(f"  [Sawtooth Check] prev_fund_cnt spread={sp_fc:.3f}, prev_top50_pm spread={sp_pm:.3f} [PASS]")

    keep_cols = [
        "c6", "name", "mkt", "buy_date", "sig_date", "prev_streak", "hygiene_ok",
        "open", "high", "low", "close", "pre_close_adj", "adjf", "open_ret", "zt_px", "dt_px",
        "is_zt_exact", "is_dt_exact", "is_yizi_exact", "dl",
        "amt_mkt_bps", "rfmv_mkt_bp", "vol_ratio_20d", "prev_turn_pct", "lock_top10_pct_clean",
        "pre_pos20", "pre_ret10", "pre_d0_pct", "b1_is_yizi",
        "prev_dip_pct", "prev_close", "prev_first_seal_min", "prev_open_board_cnt", "prev_seal_ratio_clean", "prev_seal_to_fmv_pct",
        "plate", "sw2", "has_valid_plate", "is_event_plate", "plate_zt_sz", "plate_elo_t1",
        "plate_hhi_t1", "plate_rk_t1", "plate_open_lead", "plate_open_rk", "plate_has_higher_b", "plate_fb_ho_cnt",
        "board_open_rk_pct", "board_open_rk_desc", "board_rival_cnt",
        "sw2_reflex_t1", "sw2_zt_1d_t1", "sw2_amt_chg2d_t1", "sw2_rel_str2d_t1",
        "prev_lhb_lasa", "lhb_lh_cnt_t1", "lhb_surf_yz_t1", "lhb_quant_sell_t1", "lhb_inst_mkt_norm", "lhb_inst_to_amt",
        "xq_cnt_pre", "notice_ma", "dev_headroom", "gap_to_max_streak",
        "mkt_amt_yi_t1", "mkt10_zt_cnt_t1", "mkt10_dt_cnt_t1", "mkt10_max_streak_t1", "mkt10_seal_rate_t1",
        "mkt10_nuke_cnt_t1", "p12_rate_t1", "p23_rate_t1", "mkt10_reb_r10_t1", "mkt20_fb_deep_0925",
        "csi300_ret_1d_t1", "csi300_ret_5d_t1", "prev_fund_cnt", "prev_top50_pm",
        "o2t1c_030", "dly_ret_030", "dly_ret_080", "dly_exit_date", "dly_exit_hhmm", "dly_exit_reason",
    ]
    out_df = cands[keep_cols].sort_values(["buy_date", "c6"], kind="mergesort").reset_index(drop=True)
    pa.default_memory_pool().release_unused()
    gc.collect()
    print(f"  [Build DONE cutoff={end_cutoff}] rows={len(out_df)}, hygiene_ok={int(out_df['hygiene_ok'].sum())} ({time.time()-t0:.1f}s, peak_RSS={_rss_mb()} MB)", flush=True)
    return out_df


def main() -> None:
    df_tr = build_dataset_for_cutoff("2024-12-31")
    df_tr.to_parquet(CACHE_DIR / "univ_trunc2024.parquet", index=False)

    df_fl = build_dataset_for_cutoff("2026-12-03")
    df_fl.to_parquet(CACHE_DIR / "univ_full.parquet", index=False)

    a = df_tr[df_tr["dly_exit_date"] <= "2024-12-16"].sort_values(["buy_date", "c6"]).reset_index(drop=True)
    b = df_fl[df_fl["dly_exit_date"] <= "2024-12-16"].sort_values(["buy_date", "c6"]).reset_index(drop=True)
    assert len(a) == len(b) and (a["buy_date"] == b["buy_date"]).all() and (a["c6"] == b["c6"]).all(), "Row mismatch in truncation check!"

    num_cols = [c for c in a.select_dtypes(include=[np.number, bool]).columns]
    max_diff = 0.0
    diff_col = ""
    for c in num_cols:
        va = a[c].to_numpy(float)
        vb = b[c].to_numpy(float)
        ok = np.isfinite(va) & np.isfinite(vb)
        if ok.any():
            d = float(np.max(np.abs(va[ok] - vb[ok])))
            if d > max_diff:
                max_diff = d
                diff_col = c
    print(f"\n[Truncation Feature & Daily Parity <= 2024-12-16] rows={len(a)}, max_abs_diff={max_diff:.10f} (col={diff_col})")
    assert max_diff < 1e-6, f"Truncation drift detected on {diff_col}: {max_diff}"

    hy = df_tr[df_tr["hygiene_ok"]].copy()
    print("\n=== Step 2 Clean Hygiene Pool Counts (<= 2024-12-31 only) ===")
    for s in (1, 2, 3, 4):
        sub = hy[hy["prev_streak"] == s]
        n_is = int((sub["buy_date"] <= "2023-12-31").sum())
        n_24 = int((sub["buy_date"] >= "2024-01-01").sum())
        n_24_ex = int(((sub["buy_date"] >= "2024-01-01") & (~sub["buy_date"].between("2024-09-24", "2024-10-10"))).sum())
        print(f"  streak={s} (tier {s}to{s+1}): IS(21-23)={n_is}, VAL(24)={n_24}, VAL_EX924={n_24_ex}, IS o2t1c mean={sub[sub['buy_date']<='2023-12-31']['o2t1c_030'].mean()*100:+.2f}%")

    core_cols = [
        "amt_mkt_bps", "rfmv_mkt_bp", "vol_ratio_20d", "prev_turn_pct", "lock_top10_pct_clean",
        "pre_pos20", "pre_ret10", "open_ret", "board_open_rk_pct", "plate_open_lead",
        "plate_fb_ho_cnt", "prev_open_board_cnt", "prev_first_seal_min", "prev_seal_ratio_clean",
        "lhb_lh_cnt_t1", "xq_cnt_pre", "mkt20_fb_deep_0925", "dev_headroom", "sw2_reflex_t1",
    ]
    cmat = hy[hy["buy_date"] <= "2023-12-31"][core_cols].corr().abs()
    hi_pairs = []
    for i in range(len(core_cols)):
        for j in range(i + 1, len(core_cols)):
            v = float(cmat.iloc[i, j])
            if np.isfinite(v) and v >= 0.45:
                hi_pairs.append((core_cols[i], core_cols[j], round(v, 3)))
    print("\n=== Step 2 IS Feature Pairs with |corr| >= 0.45 ===", hi_pairs)
    print("\n[Step 2 COMPLETE]")


if __name__ == "__main__":
    main()

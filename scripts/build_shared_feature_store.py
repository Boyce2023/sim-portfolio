#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_shared_feature_store.py — A股全市场共享只读基模底座 Table 1 构建引擎

产物：
  - sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet
  - sim-portfolio/data/feature_store/feature_store_meta.json

绝对铁律：
  1. 仅写入 100% 客观只读 PIT（点时点）原始事实（量价、筹码、微观涨停、龙虎榜、两融、监管公告、公募持仓家数）。
  2. 严禁写入任何特定策略的打分公式、阈值偏见或财务/估值/业绩预告字段。
  3. 严禁 import yfinance（D12）；所有 SQLite 强制 ?mode=ro 只读连接；写盘强制 .tmp + os.replace 原子替换。
  4. 严格 PIT 零未来函数：每行 (date, code6) 仅使用 <= date 收盘/盘后客观可见数据。

用法：
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/build_shared_feature_store.py --mode full
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/build_shared_feature_store.py --mode incremental
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import bisect
import datetime
import fcntl
import json
import re
import sqlite3
import sys
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.compute as pc
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = DATA_DIR / "feature_store"
OUT_PARQ = OUT_DIR / "stock_flow_chip_pit.parquet"
META_JSON = OUT_DIR / "feature_store_meta.json"

# Source paths (strictly read-only consumption)
A_DAILY_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELISTED_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
BJ_DAILY_PARQ = DATA_DIR / "cn_hk_price_db/bj_daily.parquet"
BJ_EXT_PARQ = SIM / "backtests_astock/rd_native_monster_archetypes_20261203/bj_daily_2025_202612.parquet"

VAL_ISST_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
CSRC_L2_CSV = DATA_DIR / "csrc_industry_l2.csv"

HOLDERS_ALL_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
HOLDERS_20CM_JSON = SIM / "backtests_astock2/rd022_20cm_strategy_suite_20261124/part2_native_strategies/pit_top10_20cm_summary.json"
HOLDERS_FREE_JSON = SIM / "backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json"

ZT_TAPE_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
LHB_BUY_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PARQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
CLEAN_LHB_PARQ = DATA_DIR / "clean_lhb_5y.parquet"
MARGIN_PARQ = DATA_DIR / "a_margin_pit_2015_2026.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
ZDJK_DIR = DATA_DIR / "kpl/zdjk"
FUND_HOLD_PARQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
TOP50_HOLD_PARQ = DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet"
TOP50_ROSTER_PARQ = DATA_DIR / "top50_pm_roster_by_year_2016_2026.parquet"

BJ_OPEN_DATE = "2021-11-15"
FULL_START_DATE = "2021-01-01"
WARMUP_DAYS_INC = 155  # >=105 trading days for 60d rolling windows & streak parity

# LHB seat regexes (mutually exclusive buckets aligned with RD016 / fast_4to5 / e3v3)
CAT_NAMES = {
    "自然人", "中小投资者", "其他自然人", "机构投资者",
    "深股通投资者", "沪股通投资者", "机构", "沪股通", "深股通", "投资者分类",
}
RE_INST = re.compile(r"机构专用")
RE_NORTH = re.compile(r"(?:沪股通专用|深股通专用)")
RE_LASA = re.compile(r"(?:拉萨|山南|昌都)")
RE_QUANT = re.compile(
    r"(?:量化|华鑫.*上海分公司|国际金融.*上海分公司|中金.*上海分公司|中信.*上海分公司|"
    r"高盛|瑞银|开源.*西安西大街|国泰君安.*总部|国泰海通.*总部|摩根大通)"
)
RE_YOUZI = re.compile(
    r"(?:大连金马路|大连黄河路|六一中路|二纬路|东直门南大街|广渠门内大街|中信.*北京总部|"
    r"上海江苏路|长宁区江苏路|上海建国西路|杭州延安路|杭州广福|海阳西路|陕西分公司|"
    r"西安朱雀大街|南京太平南路|宁波桑田路|宁波和源路|上海宛平南路|上海红宝石路|"
    r"上海茅台路|北京长椿街|宜昌沿江大道|宜昌珍珠路|杭州上塘路|苏州留园路|"
    r"北京知春路|西安太华路|湖里大道|浙江互联网|佛山绿景路|佛山季华)"
)
YOUZI_DEPT_CODES = {
    "10657404", "10030463", "10318896", "10147201", "10045035", "10526806", "10361413",
    "10026729", "10000526027", "10025390", "10000147202", "10025054", "10046704",
    "10023415", "10000526029", "10102873", "10063083", "10456710", "10453418",
    "10024604", "10477800", "10119151", "10000213448",
}

TOX_TRUE_EVIL_RE = re.compile(
    r"(?:减持.*(?:计划|预披露)|(?:计划|预披露).*减持|股东减持|减持股份|立案调查|收到立案|立案告知书|退市风险|违法违规|终止上市|问询函|关注函|监管工作函)"
)
TOX_EXEMPT_RE = re.compile(
    r"(?:不减持|承诺不减持|终止减持|提前终止减持|减持.*(?:完成|结果|完毕)|实施完毕|回复|回函|取消|撤销|解除|不予|股票交易风险提示|业绩预告|资产减值|商誉减值|计提减值)"
)
TOX_STRICT_RE = TOX_TRUE_EVIL_RE  # 向后兼容别名


def is_true_toxic_notice(title: str) -> bool:
    """A3 真毒丸判定：命中 TOX_TRUE_EVIL_RE 且不命中 TOX_EXEMPT_RE。"""
    t = str(title or "")
    return bool(TOX_TRUE_EVIL_RE.search(t)) and (not bool(TOX_EXEMPT_RE.search(t)))

OUTPUT_COLUMNS = [
    "date", "code6", "name", "mkt", "board_type", "is_st", "listed_days",
    "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
    "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "float_mv_yi",
    "lock_top10_pct", "real_free_mcap_yi",
    "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high",
    "dist_ma5", "dist_ma20", "dist_ma60", "turn_20d_mean", "amt_20d_mean",
    "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d",
    "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi",
    "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
    "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share",
    "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
    "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt",
]

ARROW_SCHEMA = pa.schema([
    ("date", pa.string()),
    ("code6", pa.string()),
    ("name", pa.string()),
    ("mkt", pa.string()),
    ("board_type", pa.string()),
    ("is_st", pa.bool_()),
    ("listed_days", pa.int32()),
    ("open", pa.float32()),
    ("high", pa.float32()),
    ("low", pa.float32()),
    ("close", pa.float32()),
    ("pre_close", pa.float32()),
    ("adj_close", pa.float32()),
    ("qfq_factor", pa.float32()),
    ("ret", pa.float32()),
    ("open_ret", pa.float32()),
    ("intraday_ret", pa.float32()),
    ("amt_yi", pa.float32()),
    ("turn_pct", pa.float32()),
    ("float_mv_yi", pa.float32()),
    ("lock_top10_pct", pa.float32()),
    ("real_free_mcap_yi", pa.float32()),
    ("ret_5d", pa.float32()),
    ("ret_10d", pa.float32()),
    ("ret_20d", pa.float32()),
    ("ret_60d", pa.float32()),
    ("dd_from_20d_high", pa.float32()),
    ("dist_ma5", pa.float32()),
    ("dist_ma20", pa.float32()),
    ("dist_ma60", pa.float32()),
    ("turn_20d_mean", pa.float32()),
    ("amt_20d_mean", pa.float32()),
    ("is_zt", pa.bool_()),
    ("is_yizi", pa.bool_()),
    ("is_dt", pa.bool_()),
    ("streak", pa.int16()),
    ("zt_cnt_20d", pa.int16()),
    ("zt_cnt_60d", pa.int16()),
    ("seal_ratio", pa.float32()),
    ("first_seal_hhmm", pa.int16()),
    ("reopen_cnt", pa.int16()),
    ("lhb_listed", pa.bool_()),
    ("lhb_inst_net_yi", pa.float32()),
    ("lhb_inst_net_1d_yi", pa.float32()),
    ("lhb_youzi_net_yi", pa.float32()),
    ("lhb_quant_net_yi", pa.float32()),
    ("lhb_lasa_buy_pct", pa.float32()),
    ("lhb_north_net_yi", pa.float32()),
    ("margin_elig", pa.bool_()),
    ("rzye_yi", pa.float32()),
    ("rzmre_yi", pa.float32()),
    ("rzjme_yi", pa.float32()),
    ("rz_amt_share", pa.float32()),
    ("reg_risk_10d", pa.int16()),
    ("reg_letter_10d", pa.int16()),
    ("halt_10d", pa.int16()),
    ("zdjk_active", pa.bool_()),
    ("tox_90d", pa.bool_()),
    ("fund_cnt", pa.int32()),
    ("fund_cnt_qoq", pa.int32()),
    ("fund_hold_pct_float", pa.float32()),
    ("top50_pm_cnt", pa.int16()),
    ("fund_cnt_strict_pit", pa.int32()),
    ("top50_pm_curr_yr_cnt", pa.int16()),
])


def _classify_mkt(ticker_series: pd.Series) -> pd.Series:
    tk = ticker_series.astype(str)
    c2 = tk.str.slice(0, 2)
    is_bj = tk.str.endswith(".BJ") | c2.isin(["43", "83", "87", "92"])
    return pd.Series(
        np.select(
            [is_bj, c2.isin(["30", "68"]), c2 == "60", c2 == "00"],
            ["30cm", "20cm", "SH10", "SZ10"],
            default="OTHER",
        ),
        index=ticker_series.index,
    )


def _atomic_write_parquet(table: pa.Table, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}")
    try:
        pq.write_table(table, tmp, compression="zstd", compression_level=1, row_group_size=500_000, use_dictionary=True)
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception as exc:
                sys.stderr.write(f"[WARN] build_shared_feature_store parquet tmp cleanup failed ({tmp}): {exc}\n")


def _atomic_write_json(obj: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception as exc:
                sys.stderr.write(f"[WARN] build_shared_feature_store json tmp cleanup failed ({tmp}): {exc}\n")


def _load_recent_trade_dates(n_days: int = 10) -> list[str]:
    cutoff = pd.Timestamp.today() - pd.Timedelta(days=max(60, n_days * 2 + 25))
    tbl = ds.dataset(A_DAILY_PARQ, format="parquet").scanner(
        columns=["date"],
        filter=ds.field("date") >= cutoff,
    ).to_table()
    dts = sorted({pd.Timestamp(x).strftime("%Y-%m-%d") for x in tbl.column("date").to_pylist() if x is not None})
    return dts[-n_days:]


def _compute_prior_bar_counts(warmup_start: str) -> dict[str, int]:
    """Count traded bars strictly before warmup_start per ticker so listed_days matches full build 100%."""
    t_w = pd.Timestamp(warmup_start)
    t_bj_open = pd.Timestamp(BJ_OPEN_DATE)
    counts: dict[str, int] = defaultdict(int)

    for p, is_bj in ((A_DAILY_PARQ, False), (A_DELISTED_PARQ, False), (BJ_DAILY_PARQ, True)):
        if not p.exists():
            continue
        flt = (ds.field("date") < t_w) & (ds.field("amount") > 0)
        if is_bj:
            flt = flt & (ds.field("date") >= t_bj_open)
        tbl = ds.dataset(p, format="parquet").scanner(columns=["ticker"], filter=flt).to_table()
        if tbl.num_rows == 0:
            continue
        vc = tbl.column("ticker").value_counts()
        for item in vc.to_pylist():
            counts[str(item["values"])] += int(item["counts"])

    # Avoid double-counting overlap if BJ_EXT_PARQ >= 2025 overlaps BJ_DAILY_PARQ
    if BJ_EXT_PARQ.exists() and warmup_start > "2025-01-01":
        # Check bars in [2025-01-01, warmup_start) only in BJ_EXT_PARQ not already in BJ_DAILY_PARQ
        bj_old_max = "2026-09-08"
        if warmup_start > bj_old_max:
            flt = (ds.field("date") > pd.Timestamp(bj_old_max)) & (ds.field("date") < t_w) & (ds.field("amount") > 0)
            tbl = ds.dataset(BJ_EXT_PARQ, format="parquet").scanner(columns=["ticker"], filter=flt).to_table()
            if tbl.num_rows > 0:
                vc = tbl.column("ticker").value_counts()
                for item in vc.to_pylist():
                    counts[str(item["values"])] += int(item["counts"])
    return counts


def _load_price_panel(warmup_start: str) -> tuple[pd.DataFrame, dict[str, str]]:
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    t_w = pd.Timestamp(warmup_start)
    t_bj_w = max(t_w, pd.Timestamp(BJ_OPEN_DATE))
    frames = []
    source_max: dict[str, str] = {}

    for label, p, is_bj in (
        ("a_daily", A_DAILY_PARQ, False),
        ("a_delisted", A_DELISTED_PARQ, False),
        ("bj_daily", BJ_DAILY_PARQ, True),
        ("bj_ext", BJ_EXT_PARQ, True),
    ):
        if not p.exists():
            continue
        t_cut = t_bj_w if is_bj else t_w
        tbl = ds.dataset(p, format="parquet").scanner(
            columns=cols,
            filter=(ds.field("date") >= t_cut) & (ds.field("amount") > 0),
        ).to_table()
        if tbl.num_rows > 0:
            dfb = tbl.to_pandas()
            dfb["date_str"] = pd.to_datetime(dfb["date"]).dt.strftime("%Y-%m-%d")
            source_max[label] = str(dfb["date_str"].max())
            frames.append(dfb)

    df = pd.concat(frames, ignore_index=True)
    del frames
    df["mkt"] = _classify_mkt(df["ticker"])
    df = df[df["mkt"] != "OTHER"].copy()
    # Keep last so bj_ext overrides bj_daily cleanly if identical date/ticker
    df = df.sort_values(["ticker", "date_str"], kind="mergesort")
    df = df.drop_duplicates(subset=["ticker", "date_str"], keep="last").reset_index(drop=True)
    df["code6"] = df["ticker"].astype(str).str.slice(0, 6)
    return df, source_max


def _load_pit_lockup_map() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build strictly PIT (notice_date -> lock_top10_pct) step arrays per code6."""
    merged: dict[str, list[tuple[str, str, float]]] = {}
    for p in (HOLDERS_ALL_JSON, HOLDERS_20CM_JSON):
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for c6, lst in raw.items():
            if not lst:
                continue
            c6_s = str(c6).zfill(6)
            recs = merged.setdefault(c6_s, [])
            for x in lst:
                if isinstance(x, (list, tuple)) and len(x) >= 3 and x[2] is not None:
                    nd = str(x[0])[:10]
                    ed = str(x[1])[:10]
                    if "2000-01-01" <= nd <= "2099-12-31":
                        recs.append((nd, ed, float(np.clip(float(x[2]), 0.0, 95.0))))

    if HOLDERS_FREE_JSON.exists():
        with open(HOLDERS_FREE_JSON, "r", encoding="utf-8") as f:
            raw_f = json.load(f)
        for c6, lst in raw_f.items():
            c6_s = str(c6).zfill(6)
            if c6_s in merged or not lst:
                continue
            by_ed: dict[str, list[Any]] = {}
            for it in lst:
                nd = str(it.get("NOTICE_DATE") or "")[:10]
                ed = str(it.get("END_DATE") or "")[:10]
                rt = float(it.get("FREE_HOLDNUM_RATIO") or 0.0)
                if nd and ed and rt > 0:
                    rec = by_ed.setdefault(ed, [nd, 0.0])
                    rec[0] = min(rec[0], nd)
                    rec[1] += rt
            if by_ed:
                merged[c6_s] = [(v[0], ed, float(np.clip(v[1], 0.0, 95.0))) for ed, v in by_ed.items()]

    # Convert to monotonic PIT schedule: as notice_date progresses, track running max(end_date) value
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c6, recs in merged.items():
        recs.sort(key=lambda r: (r[0], r[1]))
        nds, vals = [], []
        best_ed, cur_val = "", np.nan
        for nd, ed, v in recs:
            if ed >= best_ed:
                best_ed = ed
                cur_val = v
                if nds and nds[-1] == nd:
                    vals[-1] = cur_val
                else:
                    nds.append(nd)
                    vals.append(cur_val)
        if nds:
            out[c6] = (np.array(nds, dtype=object), np.array(vals, dtype=np.float32))
    return out


def _attach_pit_st_and_names(df: pd.DataFrame, warmup_start: str) -> pd.DataFrame:
    """Attach strictly PIT ST flag & PIT latest name known <= date."""
    max_dt = str(df["date_str"].max())

    # 1. PIT isST from valuation_isst (ONLY isST flag, ZERO valuation cols)
    val_max_dt = "2026-11-26"
    if VAL_ISST_PARQ.exists():
        val = ds.dataset(VAL_ISST_PARQ, format="parquet").scanner(
            columns=["date", "ticker", "isST"],
            filter=ds.field("date") >= warmup_start,
        ).to_table().to_pandas()
        if not val.empty:
            val["date_str"] = val["date"].astype(str).str[:10]
            val_max_dt = str(val["date_str"].max())
            val = val.drop_duplicates(["date_str", "ticker"], keep="last")
            df = df.merge(val[["date_str", "ticker", "isST"]], on=["date_str", "ticker"], how="left")
        else:
            df["isST"] = np.nan
    else:
        df["isST"] = np.nan
    df["isST"] = df.groupby("ticker", sort=False)["isST"].ffill()

    # 2. PIT names + BJ/recent ST names from cninfo_notices_5y_pit.db & zt_micro_tape_5y_pit.db
    # Build static baseline names from csrc_industry_l2.csv (lowest priority fallback)
    base_name: dict[str, str] = {}
    if CSRC_L2_CSV.exists():
        try:
            cdf = pd.read_csv(CSRC_L2_CSV, usecols=["code", "code_name"], dtype=str).fillna("")
            for c, nm in zip(cdf["code"], cdf["code_name"]):
                if c and nm:
                    base_name[str(c)[-6:].zfill(6)] = str(nm).strip()
        except Exception as exc:
            sys.stderr.write(f"[WARN] build_shared_feature_store CSRC_L2_CSV read failed ({CSRC_L2_CSV}): {exc}\n")

    # Gather PIT (code6, dt_str, name) from cninfo and zt_micro_tape (fast baseline + window split in incremental mode)
    name_events: dict[str, list[tuple[str, str]]] = defaultdict(list)
    use_split = warmup_start > "2020-08-01"
    if CNINFO_DB.exists():
        con_c = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        if use_split:
            for sc, nm, mx_pub in con_c.execute(
                "SELECT sec_code, sec_name, MAX(pub_datetime_cst) "
                "FROM notices WHERE sec_name IS NOT NULL AND sec_name != '' AND pub_datetime_cst < ? GROUP BY sec_code",
                (warmup_start,),
            ):
                if sc and nm and mx_pub:
                    name_events[str(sc).zfill(6)].append((str(mx_pub)[:10], str(nm).strip()))
            q_c = (
                "SELECT sec_code, sec_name, substr(pub_datetime_cst, 1, 10) "
                "FROM notices WHERE sec_name IS NOT NULL AND sec_name != '' "
                "AND pub_datetime_cst >= ? AND pub_datetime_cst <= ?"
            )
            params_c = (warmup_start, f"{max_dt} 23:59:59")
        else:
            q_c = (
                "SELECT sec_code, sec_name, substr(pub_datetime_cst, 1, 10) "
                "FROM notices WHERE sec_name IS NOT NULL AND sec_name != '' AND pub_datetime_cst <= ?"
            )
            params_c = (f"{max_dt} 23:59:59",)
        for sc, nm, pub in con_c.execute(q_c, params_c):
            if sc and nm:
                name_events[str(sc).zfill(6)].append((str(pub), str(nm).strip()))
        con_c.close()
    if ZT_TAPE_DB.exists():
        con_z = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
        if use_split:
            for sc, nm, mx_td in con_z.execute(
                "SELECT sec_code, sec_name, MAX(trade_date) "
                "FROM zt_micro_tape WHERE sec_name IS NOT NULL AND sec_name != '' AND trade_date < ? GROUP BY sec_code",
                (warmup_start,),
            ):
                if sc and nm and mx_td:
                    name_events[str(sc).zfill(6)].append((str(mx_td)[:10], str(nm).strip()))
            q_z = (
                "SELECT trade_date, sec_code, sec_name FROM zt_micro_tape "
                "WHERE sec_name IS NOT NULL AND sec_name != '' AND trade_date >= ? AND trade_date <= ?"
            )
            params_z = (warmup_start, max_dt)
        else:
            q_z = (
                "SELECT trade_date, sec_code, sec_name FROM zt_micro_tape "
                "WHERE sec_name IS NOT NULL AND sec_name != '' AND trade_date <= ?"
            )
            params_z = (max_dt,)
        for td, sc, nm in con_z.execute(q_z, params_z):
            if sc and nm:
                name_events[str(sc).zfill(6)].append((str(td)[:10], str(nm).strip()))
        con_z.close()

    # Deduplicate and sort PIT name schedule per code6
    name_sched: dict[str, tuple[list[str], list[str]]] = {}
    for c6, evs in name_events.items():
        evs.sort(key=lambda x: x[0])
        dts, nms = [], []
        for dt_s, nm in evs:
            if dts and dts[-1] == dt_s:
                nms[-1] = nm
            else:
                dts.append(dt_s)
                nms.append(nm)
        name_sched[c6] = (dts, nms)

    codes_arr = df["code6"].to_numpy()
    dates_arr = df["date_str"].to_numpy()
    resolved_names = np.empty(len(df), dtype=object)

    # Fast grouped lookup
    order = np.lexsort((dates_arr, codes_arr))
    sorted_c = codes_arr[order]
    sorted_d = dates_arr[order]
    starts = np.flatnonzero(np.r_[True, sorted_c[1:] != sorted_c[:-1]])
    ends = np.r_[starts[1:], len(df)]
    res_sorted = np.empty(len(df), dtype=object)
    for st_i, en_i in zip(starts, ends):
        c6 = sorted_c[st_i]
        sched = name_sched.get(c6)
        fb = base_name.get(c6, c6)
        if not sched:
            res_sorted[st_i:en_i] = fb
        else:
            ev_dts, ev_nms = sched
            idxs = np.searchsorted(ev_dts, sorted_d[st_i:en_i], side="right") - 1
            res_sorted[st_i:en_i] = [ev_nms[k] if k >= 0 else fb for k in idxs]
    resolved_names[order] = res_sorted
    df["name"] = pd.Series(resolved_names, index=df.index, dtype="string").fillna(df["code6"])

    # Trust true PIT isST where valuation_isst covers (prevents cninfo scraped sec_name lookahead like *ST三房/*ST佳缘)
    has_isst = df["isST"].notna().to_numpy()
    val_st = (df["isST"].fillna(0) > 0.5).to_numpy()
    name_st = df["name"].astype(str).str.contains("ST|退", case=False, na=False).to_numpy()
    post_val = (df["date_str"] > val_max_dt).to_numpy()
    is_st = np.where(has_isst & (~post_val), val_st, val_st | name_st)
    if ST_UNIV_JSON.exists() and post_val.any():
        with open(ST_UNIV_JSON, "r", encoding="utf-8") as f:
            st_u = {str(x)[-6:].zfill(6) for x in json.load(f).get("codes", [])}
        is_st = is_st | (post_val & df["code6"].isin(st_u).to_numpy())
    df["is_st"] = is_st.astype(bool)
    df.drop(columns=["isST"], inplace=True)
    return df


def _load_zt_micro_tape(output_start: str, max_dt: str) -> tuple[pd.DataFrame, str]:
    if not ZT_TAPE_DB.exists():
        return pd.DataFrame(columns=["date_str", "code6", "seal_amount", "first_seal_hhmm", "reopen_cnt"]), ""
    con = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    zt = pd.read_sql_query(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count "
        "FROM zt_micro_tape WHERE trade_date >= ? AND trade_date <= ?",
        con,
        params=(output_start, max_dt),
    )
    mx = con.execute("SELECT MAX(trade_date) FROM zt_micro_tape").fetchone()[0] or ""
    con.close()
    if zt.empty:
        return pd.DataFrame(columns=["date_str", "code6", "seal_amount", "first_seal_hhmm", "reopen_cnt"]), str(mx)[:10]

    zt["date_str"] = zt["trade_date"].astype(str).str[:10]
    zt["code6"] = zt["sec_code"].astype(str).str[:6].str.zfill(6)
    zt = zt.drop_duplicates(subset=["date_str", "code6"], keep="last").copy()

    def _hhmm(val: Any) -> float:
        s = str(val or "").strip()
        if not s:
            return np.nan
        dig = "".join(ch for ch in s if ch.isdigit())
        if len(dig) >= 4:
            hh, mm = int(dig[:2]), int(dig[2:4])
            if 9 <= hh <= 15 and 0 <= mm <= 59:
                return float(hh * 100 + mm)
        return np.nan

    zt["first_seal_hhmm"] = zt["first_seal_time"].map(_hhmm)
    zt["reopen_cnt"] = pd.to_numeric(zt["open_board_count"], errors="coerce")
    zt["seal_amount"] = pd.to_numeric(zt["seal_amount"], errors="coerce")
    return zt[["date_str", "code6", "seal_amount", "first_seal_hhmm", "reopen_cnt"]], str(mx)[:10]


def _load_lhb_agg(output_start: str, max_dt: str) -> tuple[pd.DataFrame, str]:
    """
    Deduplicate LHB without double-counting Buy5/Sell5 overlap or 1d/3d overlap.
    - Drop investor category summary rows.
    - Deduplicate within (date, code6, TRADE_ID, dept_name, BUY, SELL) ignoring side.
    - lhb_inst_net_yi = max across TRADE_IDs (exact parity with rd_native_monster_archetypes).
    - lhb_inst_net_1d_yi = 1-day list inst net (NaN if only 3-day list).
    - youzi/quant/lasa/north: prefer 1-day list if present, else fallback to 3-day list.
    """
    cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"]
    lhb_max_dt = ""
    if LHB_BUY_PARQ.exists():
        mx_b = pc.max(ds.dataset(LHB_BUY_PARQ, format="parquet").scanner(columns=["TRADE_DATE"]).to_table().column("TRADE_DATE")).as_py()
        if mx_b:
            lhb_max_dt = str(mx_b)[:10]
    flt = (ds.field("TRADE_DATE") >= output_start) & (ds.field("TRADE_DATE") <= f"{max_dt} 99")
    frames = []
    for p in (LHB_BUY_PARQ, LHB_SELL_PARQ):
        if p.exists():
            tbl_p = ds.dataset(p, format="parquet").scanner(columns=cols, filter=flt).to_table()
            if tbl_p.num_rows > 0:
                df_p = tbl_p.to_pandas()
                df_p["date_str"] = df_p["TRADE_DATE"].astype(str).str[:10]
                df_p = df_p[(df_p["date_str"] >= output_start) & (df_p["date_str"] <= max_dt)]
                if not df_p.empty:
                    frames.append(df_p)
    if not frames:
        return pd.DataFrame(), lhb_max_dt
    raw = pd.concat(frames, ignore_index=True)
    del frames
    raw["code6"] = raw["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    raw["dept_name"] = raw["OPERATEDEPT_NAME"].astype(str).str.strip()
    raw["dept_code"] = raw["OPERATEDEPT_CODE"].astype(str).str.strip()
    raw["exp_str"] = raw["EXPLANATION"].astype(str)

    # Filter out investor category summary rows & 严重异常期间 summary listings
    raw = raw[~raw["dept_name"].isin(CAT_NAMES) & (~raw["exp_str"].str.contains("严重异常期间", na=False))].copy()
    raw["BUY"] = pd.to_numeric(raw["BUY"], errors="coerce").fillna(0.0)
    raw["SELL"] = pd.to_numeric(raw["SELL"], errors="coerce").fillna(0.0)
    raw["NET"] = pd.to_numeric(raw["NET"], errors="coerce").fillna(0.0)

    # Deduplicate same seat appearing on both Buy-5 and Sell-5 within same TRADE_ID
    raw = raw.drop_duplicates(subset=["date_str", "code6", "TRADE_ID", "dept_name", "BUY", "SELL"]).copy()
    raw["is_3d"] = raw["exp_str"].str.contains("连续|三个交易日|3个交易日", na=False)

    dnm = raw["dept_name"]
    is_inst = dnm.str.contains(RE_INST, na=False)
    is_north = (~is_inst) & (dnm.str.contains(RE_NORTH, na=False) | raw["dept_code"].isin(["10434470", "10634757"]))
    is_lasa = (~is_inst) & (~is_north) & dnm.str.contains(RE_LASA, na=False) & (~dnm.str.contains("东亚", na=False))
    is_quant = (~is_inst) & (~is_north) & (~is_lasa) & dnm.str.contains(RE_QUANT, na=False)
    is_youzi = (~is_inst) & (~is_north) & (~is_lasa) & (~is_quant) & (
        raw["dept_code"].isin(YOUZI_DEPT_CODES) | dnm.str.contains(RE_YOUZI, na=False)
    )

    net_v = raw["NET"].to_numpy(dtype=np.float64)
    buy_v = raw["BUY"].to_numpy(dtype=np.float64)
    raw["inst_net"] = np.where(is_inst, net_v, 0.0) / 1e8
    raw["youzi_net"] = np.where(is_youzi, net_v, 0.0) / 1e8
    raw["quant_net"] = np.where(is_quant, net_v, 0.0) / 1e8
    raw["north_net"] = np.where(is_north, net_v, 0.0) / 1e8
    raw["lasa_buy"] = np.where(is_lasa, buy_v, 0.0)
    raw["tot_buy"] = buy_v

    per_tid = raw.groupby(["date_str", "code6", "TRADE_ID", "is_3d"], as_index=False).agg(
        inst_net=("inst_net", "sum"),
        youzi_net=("youzi_net", "sum"),
        quant_net=("quant_net", "sum"),
        north_net=("north_net", "sum"),
        lasa_buy=("lasa_buy", "sum"),
        tot_buy=("tot_buy", "sum"),
    )
    per_tid["lasa_buy_pct"] = np.where(
        per_tid["tot_buy"] > 0.0,
        np.clip(per_tid["lasa_buy"] / per_tid["tot_buy"] * 100.0, 0.0, 100.0),
        0.0,
    )

    # Max inst across all TRADE_IDs (without summing across overlapping 1d/3d reasons)
    max_inst = per_tid.groupby(["date_str", "code6"])["inst_net"].max().rename("lhb_inst_net_yi")

    # Pure 1-day inst net (take canonical min TRADE_ID among 1-day lists)
    sub_1d = per_tid[~per_tid["is_3d"]].sort_values(["date_str", "code6", "TRADE_ID"])
    inst_1d = sub_1d.groupby(["date_str", "code6"])["inst_net"].first().rename("lhb_inst_net_1d_yi")

    # Canonical list per (date_str, code6) for non-inst buckets: prefer 1-day (is_3d=False), then min(TRADE_ID)
    canon = per_tid.sort_values(["date_str", "code6", "is_3d", "TRADE_ID"]).groupby(["date_str", "code6"], as_index=False).first()
    canon = canon.set_index(["date_str", "code6"])

    out = pd.DataFrame({
        "lhb_inst_net_yi": max_inst,
        "lhb_inst_net_1d_yi": inst_1d,
        "lhb_youzi_net_yi": canon["youzi_net"],
        "lhb_quant_net_yi": canon["quant_net"],
        "lhb_lasa_buy_pct": canon["lasa_buy_pct"],
        "lhb_north_net_yi": canon["north_net"],
    }).reset_index()
    out["lhb_listed"] = True
    return out, lhb_max_dt


def _load_margin_pit(output_start: str, max_dt: str, amt_lookup: dict[tuple[str, str], float]) -> tuple[pd.DataFrame, str]:
    """Load strictly PIT margin data keyed by pit_avail_date == date."""
    if not MARGIN_PARQ.exists():
        return pd.DataFrame(), ""
    mx_m = pc.max(ds.dataset(MARGIN_PARQ, format="parquet").scanner(columns=["pit_avail_date"]).to_table().column("pit_avail_date")).as_py()
    max_avail = str(mx_m)[:10] if mx_m else ""
    tbl_mg = ds.dataset(MARGIN_PARQ, format="parquet").scanner(
        columns=["date", "pit_avail_date", "code", "rzye", "rzmre", "rzjme"],
        filter=(ds.field("pit_avail_date") >= output_start) & (ds.field("pit_avail_date") <= max_dt),
    ).to_table()
    if tbl_mg.num_rows == 0:
        return pd.DataFrame(), max_avail
    mg = tbl_mg.to_pandas()
    mg["avail_str"] = mg["pit_avail_date"].astype(str).str[:10]
    mg["date_str"] = mg["avail_str"]
    mg["m_trade_date"] = mg["date"].astype(str).str[:10]
    mg["code6"] = mg["code"].astype(str).str[:6].str.zfill(6)
    mg = mg.drop_duplicates(subset=["date_str", "code6"], keep="last").copy()

    # Denominator for rz_amt_share must be stock turnover on margin trade date (m_trade_date), strictly <= date_str
    keys = list(zip(mg["m_trade_date"].to_numpy(), mg["code6"].to_numpy()))
    m_amts = np.array([amt_lookup.get(k, np.nan) for k in keys], dtype=np.float64)
    rzmre = pd.to_numeric(mg["rzmre"], errors="coerce").to_numpy(dtype=np.float64)
    rzjme = pd.to_numeric(mg["rzjme"], errors="coerce").to_numpy(dtype=np.float64)
    rzye = pd.to_numeric(mg["rzye"], errors="coerce").to_numpy(dtype=np.float64)

    mg["margin_elig"] = True
    mg["rzye_yi"] = (rzye / 1e8).astype(np.float32)
    mg["rzmre_yi"] = (rzmre / 1e8).astype(np.float32)
    mg["rzjme_yi"] = (rzjme / 1e8).astype(np.float32)
    mg["rz_amt_share"] = np.where((m_amts > 0) & np.isfinite(rzmre), np.clip(rzmre / m_amts, 0.0, 1.0), np.nan).astype(np.float32)
    return mg[["date_str", "code6", "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share"]], max_avail


def _load_reg_and_tox_events(min_output_date: str, max_dt: str) -> tuple[dict[str, dict[str, list[str]]], dict[str, list[tuple[str, str, str]]], str]:
    """Load strictly PIT regulatory, halt, and toxic notice timestamps (<= max_dt 23:59:59) + ZDJK intervals."""
    win_start = (pd.Timestamp(min_output_date) - pd.Timedelta(days=95)).strftime("%Y-%m-%d")
    cutoff_ts = f"{max_dt} 23:59:59"

    raw_records: list[tuple[str, str, str]] = []
    max_notice_dt = ""
    if CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        q = (
            "SELECT sec_code, pub_datetime_cst, title FROM notices "
            "WHERE pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
            "AND (title LIKE '%风险%' OR title LIKE '%核查%' OR title LIKE '%函%' OR title LIKE '%减持%' "
            "OR title LIKE '%立案%' OR title LIKE '%退市%' OR title LIKE '%终止上市%' OR title LIKE '%违法违规%')"
        )
        for sc, pub, title in con.execute(q, (win_start, cutoff_ts)):
            if sc and pub and title:
                raw_records.append((str(sc).zfill(6), str(pub)[:19], str(title)))
        mx = con.execute("SELECT MAX(pub_datetime_cst) FROM notices").fetchone()[0] or ""
        max_notice_dt = str(mx)[:10]
        con.close()

    if REG_TOX_PARQ.exists():
        rt = ds.dataset(REG_TOX_PARQ, format="parquet").scanner(
            columns=["sec_code", "pub_datetime_cst", "title"],
            filter=(ds.field("pub_datetime_cst") >= win_start) & (ds.field("pub_datetime_cst") <= cutoff_ts),
        ).to_table().to_pandas()
        for r in rt.itertuples(index=False):
            if r.sec_code and r.pub_datetime_cst and r.title:
                raw_records.append((str(r.sec_code)[:6].zfill(6), str(r.pub_datetime_cst)[:19], str(r.title)))

    # Deduplicate same notice across cninfo & reg_tox on (code6, pub_date, title)
    events: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"risk": [], "letter": [], "halt": [], "tox": []})
    seen = set()
    for c6, pub, t in raw_records:
        key = (c6, pub[:10], t[:40])
        if key in seen:
            continue
        seen.add(key)
        d = events[c6]
        if "风险提示" in t and ("交易" in t or "波动" in t):
            d["risk"].append(pub)
        is_reg_letter = (
            ("监管工作函" in t)
            or ("监管函" in t)
            or ("关注函" in t)
            or ("问询函" in t and any(k in t for k in ("异常", "波动", "交易", "股价")))
        ) and not any(
            ex in t for ex in ("回复", "回函", "撤销", "取消", "解除", "向特定对象发行", "专项说明", "核查意见")
        )
        if is_reg_letter:
            d["letter"].append(pub)
        if "停牌核查" in t:
            d["halt"].append(pub)
        if is_true_toxic_notice(t):
            d["tox"].append(pub)

    for d in events.values():
        for k in d:
            d[k].sort()

    zd_intervals: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    if ZDJK_DIR.exists():
        for fn in sorted(os.listdir(ZDJK_DIR)):
            if not fn.endswith(".json"):
                continue
            fdt = f"{fn[:4]}-{fn[4:6]}-{fn[6:8]}"
            if fdt > max_dt:
                continue
            try:
                with open(ZDJK_DIR / fn, "r", encoding="utf-8") as zf:
                    obj = json.load(zf)
                for item in obj.get("List", []):
                    c6, s_dt, e_dt = str(item[0]).zfill(6), str(item[2])[:10], str(item[3])[:10]
                    zd_intervals[c6].append((fdt, s_dt, e_dt))
            except Exception as exc:
                print(f"[WARN feature_store] ZDJK {fn} read failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    return events, zd_intervals, max_notice_dt


def _attach_institutional_holdings_pit(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Attach strictly PIT objective institutional holder counts (ZERO financial/valuation fields):
      - fund_cnt, fund_cnt_qoq, fund_hold_pct_float from a_fund_holdings_pit_2015_2026.parquet (pit_avail_date <= date)
      - top50_pm_cnt from top50_pm_holdings_2016_2026_pit.parquet + roster (max(pit_avail_date, rank_end_date) <= date)
    """
    src_max: dict[str, str] = {}
    dates_sorted = sorted(df["date_str"].unique())
    codes_set = set(df["code6"].unique())

    # 1. Mutual fund holder counts (strictly pit_avail_date <= date)
    if FUND_HOLD_PARQ.exists():
        fh = pd.read_parquet(FUND_HOLD_PARQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt", "fund_cnt_qoq", "hold_pct_float"])
        fh["code6"] = fh["code"].astype(str).str[:6].str.zfill(6)
        fh["avail"] = fh["pit_avail_date"].astype(str).str[:10]
        src_max["fund_holdings"] = str(fh["avail"].max())
        fh = fh[fh["code6"].isin(codes_set)].sort_values(["code6", "avail", "report_date"]).drop_duplicates(["code6", "avail"], keep="last")

        fh_map = {
            c6: (
                g["avail"].to_numpy(dtype=object),
                g["fund_cnt"].to_numpy(dtype=np.float32),
                g["fund_cnt_qoq"].to_numpy(dtype=np.float32),
                g["hold_pct_float"].to_numpy(dtype=np.float32),
            )
            for c6, g in fh.groupby("code6", sort=False)
        }
        # Strict cross-quarter zero-reset map: per market-wide disclosure wave, unlisted codes strictly reset to 0
        wave_dates = sorted(fh["avail"].unique())
        wave_maps: dict[str, dict[str, int]] = {}
        for wd, g_w in fh.groupby("avail", sort=False):
            g_w2 = g_w.sort_values("report_date").drop_duplicates("code6", keep="last")
            wave_maps[str(wd)] = dict(
                zip(g_w2["code6"].astype(str), pd.to_numeric(g_w2["fund_cnt"], errors="coerce").fillna(0).astype(np.int32))
            )
        del fh

        n = len(df)
        fc_arr = np.zeros(n, dtype=np.int32)
        fq_arr = np.zeros(n, dtype=np.int32)
        fp_arr = np.zeros(n, dtype=np.float32)

        c_col = df["code6"].to_numpy()
        d_col = df["date_str"].to_numpy()
        order = np.lexsort((d_col, c_col))
        sc, sd = c_col[order], d_col[order]
        starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
        ends = np.r_[starts[1:], n]
        fc_s, fq_s, fp_s = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.float32)
        for st_i, en_i in zip(starts, ends):
            rec = fh_map.get(sc[st_i])
            if not rec:
                continue
            av_d, v_cnt, v_qoq, v_pct = rec
            idxs = np.searchsorted(av_d, sd[st_i:en_i], side="right") - 1
            valid = idxs >= 0
            if valid.any():
                vi = idxs[valid]
                sl = slice(st_i, en_i)
                tmp_c = np.zeros(en_i - st_i, dtype=np.int32)
                tmp_q = np.zeros(en_i - st_i, dtype=np.int32)
                tmp_p = np.zeros(en_i - st_i, dtype=np.float32)
                tmp_c[valid] = np.nan_to_num(v_cnt[vi], nan=0.0).astype(np.int32)
                tmp_q[valid] = np.nan_to_num(v_qoq[vi], nan=0.0).astype(np.int32)
                tmp_p[valid] = np.nan_to_num(v_pct[vi], nan=0.0).astype(np.float32)
                fc_s[sl], fq_s[sl], fp_s[sl] = tmp_c, tmp_q, tmp_p
        fc_arr[order], fq_arr[order], fp_arr[order] = fc_s, fq_s, fp_s
        df["fund_cnt"] = fc_arr
        df["fund_cnt_qoq"] = fq_arr
        df["fund_hold_pct_float"] = fp_arr
        # Attach strict zero-reset fund_cnt_strict_pit
        w_arr = np.array(wave_dates, dtype=object)
        day_to_wave: dict[str, str] = {}
        for d in dates_sorted:
            wi = int(np.searchsorted(w_arr, d, side="right")) - 1
            if wi >= 0:
                day_to_wave[d] = str(w_arr[wi])
        fcs_arr = np.zeros(n, dtype=np.int32)
        for i_row in range(n):
            wk = day_to_wave.get(d_col[i_row])
            if wk is not None:
                fcs_arr[i_row] = wave_maps[wk].get(c_col[i_row], 0)
        df["fund_cnt_strict_pit"] = fcs_arr
    else:
        df["fund_cnt"] = pd.array([pd.NA] * len(df), dtype="Int32")
        df["fund_cnt_qoq"] = pd.array([pd.NA] * len(df), dtype="Int32")
        df["fund_hold_pct_float"] = np.float32(np.nan)
        df["fund_cnt_strict_pit"] = pd.array([pd.NA] * len(df), dtype="Int32")

    # 2. Top-50 active equity PM count (cumulative legacy top50_pm_cnt + strict prior-calendar-year top50_pm_curr_yr_cnt)
    if TOP50_HOLD_PARQ.exists() and TOP50_ROSTER_PARQ.exists():
        ros = pd.read_parquet(TOP50_ROSTER_PARQ, columns=["year", "fund_code", "rank_end_date"])
        ros["fund_code"] = ros["fund_code"].astype(str).str.zfill(6)
        ros["red"] = ros["rank_end_date"].astype(str).str[:10]
        ros["year"] = pd.to_numeric(ros["year"], errors="coerce").astype("Int64")
        roster_by_yr: dict[int, set[str]] = {
            int(yr): set(g["fund_code"].unique())
            for yr, g in ros.dropna(subset=["year"]).groupby("year")
        }
        # Strictly available starting the day AFTER rank_end_date (or >= next day)
        fund_unlock = (
            ros.groupby("fund_code")["red"].min()
            .apply(lambda s: (pd.Timestamp(s) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            .to_dict()
        )
        pm = pd.read_parquet(TOP50_HOLD_PARQ, columns=["fund_code", "report_date", "pit_avail_date", "stock_code"])
        pm["fund_code"] = pm["fund_code"].astype(str).str.zfill(6)
        pm["code6"] = pm["stock_code"].astype(str).str[:6].str.zfill(6)
        pm["avail"] = pm["pit_avail_date"].astype(str).str[:10]
        pm["rep"] = pm["report_date"].astype(str).str[:10]
        src_max["top50_pm_holdings"] = str(pm["avail"].max())
        pm["fund_unlock"] = pm["fund_code"].map(fund_unlock).fillna("2099-12-31")
        pm = pm[pm["code6"].isin(codes_set)].copy()

        # Milestone event dates across filings & roster unlocks
        milestones = sorted(
            (set(pm["avail"].unique()) | set(fund_unlock.values()))
            & set(d for d in (set(pm["avail"].unique()) | set(fund_unlock.values())) if d <= dates_sorted[-1])
        )
        # Ensure we evaluate at milestones <= max date; compute per-milestone active fund latest-quarter counts
        # Keep only milestones relevant to [min_date - 180d .. max_date] + the latest milestone before min_date
        min_d = dates_sorted[0]
        prior_ms = [m for m in milestones if m <= min_d]
        active_ms = ([prior_ms[-1]] if prior_ms else []) + [m for m in milestones if m > min_d]

        # Pre-index per fund's filings sorted by avail
        pm_f_av = pm[["fund_code", "avail", "rep", "fund_unlock"]].drop_duplicates(["fund_code", "avail", "rep"])
        # For each milestone M, select for each unlocked fund its latest rep with avail <= M
        ms_counts: dict[str, dict[str, int]] = {}
        for m in active_ms:
            sub_meta = pm_f_av[(pm_f_av["fund_unlock"] <= m) & (pm_f_av["avail"] <= m)]
            if sub_meta.empty:
                ms_counts[m] = {}
                continue
            latest_q = sub_meta.sort_values("rep").groupby("fund_code", as_index=False).last()[["fund_code", "rep"]]
            sub_h = pm.merge(latest_q, on=["fund_code", "rep"], how="inner")
            cnt_s = sub_h.groupby("code6")["fund_code"].nunique()
            ms_counts[m] = {str(k): int(v) for k, v in cnt_s.items()}

        ms_arr = np.array(active_ms, dtype=object)
        # Map every trading day in dates_sorted to its active milestone once
        day_to_ms: dict[str, str] = {}
        for d in dates_sorted:
            idx = int(np.searchsorted(ms_arr, d, side="right")) - 1
            if idx >= 0:
                day_to_ms[d] = str(ms_arr[idx])

        pm_cnt_arr = np.zeros(len(df), dtype=np.int16)
        d_col = df["date_str"].to_numpy()
        c_col = df["code6"].to_numpy()
        for i_row in range(len(df)):
            ms_k = day_to_ms.get(d_col[i_row])
            if ms_k is not None:
                pm_cnt_arr[i_row] = ms_counts[ms_k].get(c_col[i_row], 0)
        df["top50_pm_cnt"] = pm_cnt_arr

        # 2b. Strict prior-calendar-year Top-50 only (year == int(date[:4]) - 1, reset cleanly every quarter wave)
        pm_wave_dates = sorted(pm["avail"].unique())
        pm_w_arr = np.array(pm_wave_dates, dtype=object)
        # Precompute per (roster_year, pm_wave) exact counts using only funds in roster_year & latest market-wide rep <= wave
        yr_wave_counts: dict[tuple[int, str], dict[str, int]] = {}
        day_yr_wave: dict[str, tuple[int, str]] = {}
        needed_pairs: set[tuple[int, str]] = set()
        for d in dates_sorted:
            wi = int(np.searchsorted(pm_w_arr, d, side="right")) - 1
            if wi >= 0:
                pair = (int(d[:4]) - 1, str(pm_w_arr[wi]))
                day_yr_wave[d] = pair
                needed_pairs.add(pair)
        for ry, pw in sorted(needed_pairs):
            fset = roster_by_yr.get(ry)
            if not fset:
                yr_wave_counts[(ry, pw)] = {}
                continue
            sub_m = pm_f_av[(pm_f_av["fund_code"].isin(fset)) & (pm_f_av["avail"] <= pw)]
            if sub_m.empty:
                yr_wave_counts[(ry, pw)] = {}
                continue
            latest_rep = str(sub_m["rep"].max())
            sub_h = pm[(pm["fund_code"].isin(fset)) & (pm["rep"] == latest_rep) & (pm["avail"] <= pw)]
            cnt_s = sub_h.groupby("code6")["fund_code"].nunique()
            yr_wave_counts[(ry, pw)] = {str(k): int(v) for k, v in cnt_s.items()}
        pm_cy_arr = np.zeros(len(df), dtype=np.int16)
        for i_row in range(len(df)):
            pk = day_yr_wave.get(d_col[i_row])
            if pk is not None:
                pm_cy_arr[i_row] = yr_wave_counts[pk].get(c_col[i_row], 0)
        df["top50_pm_curr_yr_cnt"] = pm_cy_arr
    else:
        df["top50_pm_cnt"] = pd.array([pd.NA] * len(df), dtype="Int16")
        df["top50_pm_curr_yr_cnt"] = pd.array([pd.NA] * len(df), dtype="Int16")
    return df, src_max


def build_window(output_start: str, warmup_start: str) -> tuple[pd.DataFrame, dict[str, str]]:
    t0 = time.time()
    print(f"[FeatureStore] Building window output>={output_start} (warmup>={warmup_start})...", flush=True)

    prior_counts = _compute_prior_bar_counts(warmup_start)
    df, src_max = _load_price_panel(warmup_start)
    max_dt = str(df["date_str"].max())
    print(f"  [1/6] Price panel loaded: {len(df):,} warmup rows, max_date={max_dt} ({time.time()-t0:.1f}s)", flush=True)

    df = _attach_pit_st_and_names(df, warmup_start)

    # Listed days (cumulative traded bars from true listing date)
    df = df.sort_values(["ticker", "date_str"], kind="mergesort").reset_index(drop=True)
    g = df.groupby("ticker", sort=False)
    df["listed_days"] = (df["ticker"].map(prior_counts).fillna(0).astype(np.int32) + g.cumcount().astype(np.int32) + 1).astype(np.int32)

    # Clean QFQ & prev_close
    qf = pd.to_numeric(df["qfq_factor"], errors="coerce").replace(0, np.nan).fillna(1.0).astype(np.float64)
    df["qfq_factor"] = qf.astype(np.float32)
    adj_c = pd.to_numeric(df["adj_close"], errors="coerce").astype(np.float64)
    prev_adj_c = adj_c.groupby(df["ticker"], sort=False).shift(1)
    pre_c = prev_adj_c * qf
    df["pre_close"] = pre_c.astype(np.float32)

    op = pd.to_numeric(df["open"], errors="coerce").astype(np.float64)
    hi = pd.to_numeric(df["high"], errors="coerce").astype(np.float64)
    lo = pd.to_numeric(df["low"], errors="coerce").astype(np.float64)
    cl = pd.to_numeric(df["close"], errors="coerce").astype(np.float64)
    adj_o = op / qf
    adj_h = hi / qf

    df["ret"] = (adj_c / prev_adj_c - 1.0).astype(np.float32)
    df["open_ret"] = (adj_o / prev_adj_c - 1.0).astype(np.float32)
    df["intraday_ret"] = np.where(op > 0, cl / op - 1.0, np.nan).astype(np.float32)
    amt = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).astype(np.float64)
    turn_dec = pd.to_numeric(df["turn"], errors="coerce").astype(np.float64)
    df["amt_yi"] = (amt / 1e8).astype(np.float32)
    df["turn_pct"] = (turn_dec * 100.0).astype(np.float32)

    osh = pd.to_numeric(df["oshare"], errors="coerce").astype(np.float64)
    est_fmv = np.where((osh > 0) & (cl > 0), cl * osh / 1e8, np.where((turn_dec > 0) & (amt > 0), amt / turn_dec / 1e8, np.nan))
    df["float_mv_yi"] = est_fmv.astype(np.float32)

    # Limit up / down (strict non-ST and post-IPO price-limit phase)
    is_bj = df["mkt"] == "30cm"
    is_20 = df["mkt"] == "20cm"
    lim_ratio = np.where(is_bj, 1.30, np.where(is_20, 1.20, 1.10))
    zt_px = np.floor(pre_c * lim_ratio * 100.0 + 0.5) / 100.0
    dt_px = np.floor(pre_c * (2.0 - lim_ratio) * 100.0 + 0.5) / 100.0
    min_zt_ret = np.where(is_bj, 0.285, np.where(is_20, 0.190, 0.092))
    # IPO first 5 trading days have no limit on SH/SZ/20cm; BSE first day has no limit
    post_ipo_lim = np.where(is_bj, df["listed_days"] > 1, df["listed_days"] > 5)
    valid_px = (~df["is_st"].to_numpy()) & post_ipo_lim & (cl > 0) & (pre_c > 0)

    is_zt = valid_px & (cl >= zt_px - 0.011) & (df["ret"].to_numpy() >= min_zt_ret)
    is_yizi = is_zt & (op >= zt_px - 0.011) & (lo >= zt_px - 0.011)
    is_dt = valid_px & (cl <= dt_px + 0.011) & (df["ret"].to_numpy() <= -(min_zt_ret - 0.005))
    df["is_zt"] = is_zt
    df["is_yizi"] = is_yizi
    df["is_dt"] = is_dt

    # Consecutive ZT streak
    tks = df["ticker"].to_numpy()
    streaks = np.zeros(len(df), dtype=np.int16)
    cur_tk, cur_s = None, 0
    for i in range(len(df)):
        if tks[i] != cur_tk:
            cur_tk = tks[i]
            cur_s = 0
        cur_s = cur_s + 1 if is_zt[i] else 0
        streaks[i] = cur_s
    df["streak"] = streaks

    # Rolling price, turnover, and ZT counts (vectorized within warmup)
    df["_adj_c"] = adj_c
    df["_adj_h"] = adj_h
    df["_zt_f"] = is_zt.astype(np.float32)
    g = df.groupby("ticker", sort=False)

    for w in (5, 10, 20, 60):
        df[f"ret_{w}d"] = (adj_c / g["_adj_c"].shift(w) - 1.0).astype(np.float32)
    for w in (5, 20, 60):
        ma = g["_adj_c"].rolling(w, min_periods=w).mean().to_numpy(dtype=np.float64)
        df[f"dist_ma{w}"] = np.where(ma > 0, adj_c / ma - 1.0, np.nan).astype(np.float32)
    hi20 = g["_adj_h"].rolling(20, min_periods=1).max().to_numpy(dtype=np.float64)
    df["dd_from_20d_high"] = np.where(hi20 > 0, adj_c / hi20 - 1.0, np.nan).astype(np.float32)
    df["turn_20d_mean"] = g["turn_pct"].rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    df["amt_20d_mean"] = g["amt_yi"].rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    df["zt_cnt_20d"] = np.nan_to_num(g["_zt_f"].rolling(20, min_periods=1).sum().to_numpy(), nan=0.0).astype(np.int16)
    df["zt_cnt_60d"] = np.nan_to_num(g["_zt_f"].rolling(60, min_periods=1).sum().to_numpy(), nan=0.0).astype(np.int16)

    # Save (date_str, code6) -> raw amount for exact margin trade-date denominator before slicing to output_start
    amt_lookup = dict(zip(zip(df["date_str"].to_numpy(), df["code6"].to_numpy()), amt))

    df.drop(columns=["_adj_c", "_adj_h", "_zt_f"], inplace=True)

    # Slice to target output window [output_start .. max_dt]
    df = df[df["date_str"] >= output_start].sort_values(["date_str", "code6"], kind="mergesort").reset_index(drop=True)
    print(f"  [2/6] Rolling price/limit computed, sliced to {len(df):,} rows ({time.time()-t0:.1f}s)", flush=True)

    # Attach PIT lockup & real_free_mcap_yi
    lock_map = _load_pit_lockup_map()
    lock_arr = np.full(len(df), np.nan, dtype=np.float32)
    c_col = df["code6"].to_numpy()
    d_col = df["date_str"].to_numpy()
    order = np.lexsort((d_col, c_col))
    sc, sd = c_col[order], d_col[order]
    starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    ends = np.r_[starts[1:], len(df)]
    lock_s = np.full(len(df), np.nan, dtype=np.float32)
    for st_i, en_i in zip(starts, ends):
        rec = lock_map.get(sc[st_i])
        if not rec:
            continue
        nds, vals = rec
        idxs = np.searchsorted(nds, sd[st_i:en_i], side="right") - 1
        valid = idxs >= 0
        if valid.any():
            tmp_l = np.full(en_i - st_i, np.nan, dtype=np.float32)
            tmp_l[valid] = vals[idxs[valid]]
            lock_s[st_i:en_i] = tmp_l
    lock_arr[order] = lock_s
    df["lock_top10_pct"] = lock_arr
    df["real_free_mcap_yi"] = np.where(
        np.isfinite(lock_arr) & np.isfinite(df["float_mv_yi"].to_numpy()),
        df["float_mv_yi"].to_numpy() * (1.0 - lock_arr / 100.0),
        np.nan,
    ).astype(np.float32)

    # 3. Micro tape
    zt_df, zt_max_dt = _load_zt_micro_tape(output_start, max_dt)
    src_max["zt_micro_tape"] = zt_max_dt
    df = df.merge(zt_df, on=["date_str", "code6"], how="left")
    amt_raw_yuan = df["amt_yi"].to_numpy(dtype=np.float64) * 1e8
    sa = df["seal_amount"].to_numpy(dtype=np.float64)
    df["seal_ratio"] = np.where((amt_raw_yuan > 0) & np.isfinite(sa), sa / amt_raw_yuan, np.nan).astype(np.float32)
    df["first_seal_hhmm"] = pd.array(df["first_seal_hhmm"].round().astype("Int16"))
    df["reopen_cnt"] = pd.array(df["reopen_cnt"].round().astype("Int16"))
    df.drop(columns=["seal_amount"], inplace=True)
    print(f"  [3/6] Lockup + ZT micro tape merged ({time.time()-t0:.1f}s)", flush=True)

    # 4. LHB
    lhb_df, lhb_max_dt = _load_lhb_agg(output_start, max_dt)
    src_max["lhb"] = lhb_max_dt
    if not lhb_df.empty:
        df = df.merge(lhb_df, on=["date_str", "code6"], how="left")
    else:
        for col in ("lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi"):
            df[col] = np.nan
    df["lhb_listed"] = df["lhb_listed"].eq(True).to_numpy(dtype=bool)
    for col in ("lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi"):
        df[col] = df[col].astype(np.float32)

    # 5. Margin (strictly pit_avail_date == date)
    mg_df, mg_max_avail = _load_margin_pit(output_start, max_dt, amt_lookup)
    src_max["margin_pit_avail"] = mg_max_avail
    if not mg_df.empty:
        df = df.merge(mg_df, on=["date_str", "code6"], how="left")
    else:
        for col in ("margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share"):
            df[col] = np.nan
    # If date <= max_margin_avail and no record -> margin_elig=False; if date > max_margin_avail -> nullable <NA>
    is_mg = df["margin_elig"].eq(True).to_numpy()
    in_cov = df["date_str"].to_numpy() <= mg_max_avail
    mg_arr = pd.array([True if m else (False if c else pd.NA) for m, c in zip(is_mg, in_cov)], dtype="boolean")
    df["margin_elig"] = mg_arr
    for col in ("rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share"):
        df[col] = df[col].astype(np.float32)
    print(f"  [4/6] LHB + Margin merged ({time.time()-t0:.1f}s)", flush=True)

    # 6. Regulatory & toxic notices (<= date 23:59:59) + ZDJK intervals
    reg_events, zd_intervals, notice_max_dt = _load_reg_and_tox_events(output_start, max_dt)
    src_max["cninfo_notices"] = notice_max_dt
    n = len(df)
    risk10_arr = np.zeros(n, dtype=np.int16)
    let10_arr = np.zeros(n, dtype=np.int16)
    halt10_arr = np.zeros(n, dtype=np.int16)
    tox90_arr = np.zeros(n, dtype=bool)
    zdjk_arr = np.zeros(n, dtype=bool)

    unique_dates = sorted(df["date_str"].unique())
    dt_bounds = {
        d: (
            (pd.Timestamp(d) - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
            (pd.Timestamp(d) - pd.Timedelta(days=90)).strftime("%Y-%m-%d"),
            f"{d} 23:59:59",
        )
        for d in unique_dates
    }

    c_col = df["code6"].to_numpy()
    d_col = df["date_str"].to_numpy()
    for i in range(n):
        c6 = c_col[i]
        ds_i = d_col[i]
        ev = reg_events.get(c6)
        if ev:
            d10, d90, hi_ts = dt_bounds[ds_i]
            if ev["risk"]:
                risk10_arr[i] = bisect.bisect_right(ev["risk"], hi_ts) - bisect.bisect_left(ev["risk"], d10)
            if ev["letter"]:
                let10_arr[i] = bisect.bisect_right(ev["letter"], hi_ts) - bisect.bisect_left(ev["letter"], d10)
            if ev["halt"]:
                halt10_arr[i] = bisect.bisect_right(ev["halt"], hi_ts) - bisect.bisect_left(ev["halt"], d10)
            if ev["tox"]:
                tox90_arr[i] = (bisect.bisect_right(ev["tox"], hi_ts) - bisect.bisect_left(ev["tox"], d90)) > 0
        zds = zd_intervals.get(c6)
        if zds:
            for fdt, sdt, edt in zds:
                if fdt <= ds_i and sdt <= ds_i <= edt:
                    zdjk_arr[i] = True
                    break

    df["reg_risk_10d"] = risk10_arr
    df["reg_letter_10d"] = let10_arr
    df["halt_10d"] = halt10_arr
    df["zdjk_active"] = zdjk_arr
    df["tox_90d"] = tox90_arr
    print(f"  [5/6] Regulatory & toxic flags attached ({time.time()-t0:.1f}s)", flush=True)

    # 7. Institutional holder counts (pure objective PIT)
    df, inst_src_max = _attach_institutional_holdings_pit(df)
    src_max.update(inst_src_max)

    # Final column alignment
    df["date"] = df["date_str"].astype(str)
    df["board_type"] = df["mkt"].astype(str)
    for col in ("open", "high", "low", "close", "adj_close"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    df = df[OUTPUT_COLUMNS].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    print(f"  [6/6] Assembled {len(df):,} rows x {len(OUTPUT_COLUMNS)} cols in {time.time()-t0:.1f}s", flush=True)
    return df, src_max


def _df_to_arrow(df: pd.DataFrame) -> pa.Table:
    return pa.Table.from_pandas(df, schema=ARROW_SCHEMA, preserve_index=False)


def _compute_meta_and_write(table: pa.Table, mode: str, src_max: dict[str, str], elapsed: float) -> dict[str, Any]:
    # Compute summary stats directly in PyArrow C++ (sub-second on 7.3M rows)
    mm_dt = pc.min_max(table.column("date")).as_py()
    d_min, d_max = str(mm_dt["min"]), str(mm_dt["max"])
    n_days = int(len(pc.unique(table.column("date"))))
    n_codes = int(len(pc.unique(table.column("code6"))))
    mkt_vc = {str(x["values"]): int(x["counts"]) for x in table.column("mkt").value_counts().to_pylist()}

    n_rows = table.num_rows
    null_rates = {}
    for col_name in table.column_names:
        col = table.column(col_name)
        nc = col.null_count
        if pa.types.is_floating(col.type):
            nc += int(pc.sum(pc.is_nan(col)).as_py() or 0)
        null_rates[col_name] = round(nc / n_rows * 100.0, 2) if n_rows > 0 else 0.0

    # Conditional null rate for optional event columns (Arrow C++ mask count, including float NaN)
    def _cond_null_pct(mask_col: str, val_col: str) -> float:
        m = pc.equal(table.column(mask_col), True)
        cnt = int(pc.sum(m).as_py() or 0)
        if cnt == 0:
            return 0.0
        sub_c = table.column(val_col).filter(m)
        miss = sub_c.null_count
        if pa.types.is_floating(sub_c.type):
            miss += int(pc.sum(pc.is_nan(sub_c)).as_py() or 0)
        return round(miss / cnt * 100.0, 2)

    cond_nulls = {
        "seal_ratio_on_is_zt_pct": _cond_null_pct("is_zt", "seal_ratio"),
        "lhb_inst_on_lhb_listed_pct": _cond_null_pct("lhb_listed", "lhb_inst_net_yi"),
        "rzye_on_margin_elig_pct": _cond_null_pct("margin_elig", "rzye_yi"),
    }

    size_mb = round(OUT_PARQ.stat().st_size / (1024 * 1024), 2) if OUT_PARQ.exists() else 0.0
    meta = {
        "schema_version": "1.0",
        "table_name": "stock_flow_chip_pit",
        "built_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "build_mode": mode,
        "elapsed_sec": round(elapsed, 2),
        "data_as_of_date": d_max,
        "date_min": d_min,
        "date_max": d_max,
        "trading_days": n_days,
        "row_count": n_rows,
        "unique_codes": n_codes,
        "column_count": len(OUTPUT_COLUMNS),
        "file_size_mb": size_mb,
        "boards_row_counts": mkt_vc,
        "source_max_dates": src_max,
        "null_rates_pct": null_rates,
        "conditional_null_rates_pct": cond_nulls,
        "pit_guarantees": [
            "Zero strategy scoring formulas, thresholds, or selection bias",
            "Zero financial/valuation/earnings-preannounce fields",
            "All SQLite connections strictly mode=ro",
            "Margin joined strictly by pit_avail_date == date",
            "Notices & ZDJK strictly <= date 23:59:59 CST",
            "Top50 PM count strictly max(holding.pit_avail_date, roster_unlock_date) <= date",
        ],
    }
    return _merge_and_write_meta(meta, META_JSON)


def _merge_and_write_meta(meta: dict[str, Any], meta_path: Path = META_JSON) -> dict[str, Any]:
    """Atomically write Table 1 meta while preserving any existing 'table2' block."""
    if meta_path.exists():
        try:
            raw = meta_path.read_bytes().decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
            if raw:
                prev_meta, _ = json.JSONDecoder().raw_decode(raw)
                if isinstance(prev_meta, dict) and "table2" in prev_meta:
                    meta["table2"] = prev_meta["table2"]
        except Exception as exc:
            sys.stderr.write(f"[WARN] build_shared_feature_store meta read failed ({meta_path}): {exc}\n")
    _atomic_write_json(meta, meta_path)
    return meta


def _run_main_locked(args: argparse.Namespace) -> int:
    t0 = time.time()
    if args.mode == "incremental" and not OUT_PARQ.exists():
        print("[WARN] Target parquet does not exist; falling back to --mode full", flush=True)
        args.mode = "full"

    if args.mode == "full":
        df_new, src_max = build_window(FULL_START_DATE, "2020-08-01")
        tbl_final = _df_to_arrow(df_new)
        _atomic_write_parquet(tbl_final, OUT_PARQ)
    else:
        recent_dts = _load_recent_trade_dates(max(args.inc_days, 1))
        if not recent_dts:
            raise RuntimeError("No recent trading dates found in a_daily.parquet")
        refresh_start = recent_dts[0]
        warmup_start = (pd.Timestamp(refresh_start) - pd.Timedelta(days=WARMUP_DAYS_INC)).strftime("%Y-%m-%d")
        df_inc, src_max = build_window(refresh_start, warmup_start)
        tbl_new = _df_to_arrow(df_inc)

        t_merge = time.time()
        tbl_old = pq.read_table(OUT_PARQ, filters=[("date", "<", refresh_start)])
        if tbl_old.schema != ARROW_SCHEMA:
            tbl_old = tbl_old.cast(ARROW_SCHEMA)
        tbl_final = pa.concat_tables([tbl_old, tbl_new])
        _atomic_write_parquet(tbl_final, OUT_PARQ)
        print(f"  [Merge+Write] Replaced >= {refresh_start} ({tbl_new.num_rows:,} rows) in {time.time()-t_merge:.2f}s", flush=True)

    meta = _compute_meta_and_write(tbl_final, args.mode, src_max, time.time() - t0)
    print(
        f"[DONE] mode={args.mode} | rows={meta['row_count']:,} | range={meta['date_min']}..{meta['date_max']} "
        f"({meta['trading_days']}d) | size={meta['file_size_mb']}MB | elapsed={meta['elapsed_sec']}s",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build shared read-only PIT Table 1: stock_flow_chip_pit.parquet")
    ap.add_argument("--mode", choices=("full", "incremental"), default="full")
    ap.add_argument("--inc-days", type=int, default=5, help="Number of trailing trading days to refresh in incremental mode")
    args = ap.parse_args()

    lock_path = DATA_DIR / ".locks" / "feature_store_t1.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            return _run_main_locked(args)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(main())

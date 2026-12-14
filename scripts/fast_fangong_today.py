#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
fast_fangong_today.py — V25.0 第 7 策略《反攻》（s_fangong）实盘与回放选股引擎（M4_PureTape_Integer + S_Fangong_Theme Top 3）
==================================================================================
纯股票户版 M4_PureTape_Integer Top 3 等权篮子：
  1. 右侧放量爆发信号 T0_TAPE（四条件全满足）：
     - 指数暴涨：(创业板指 >= +3.5%) 或 (沪深300 >= +2.5%) 或 (中证1000 >= +3.5%)
     - 全场普涨：非北交所可交易A股上涨家数占比 up_ratio >= 82.0%
     - 此前深跌：T0 前 3 日内存在 等权全A 60日回撤 <= -6.0% 或 沪深300 60日回撤 <= -6.0%
     - 冷却间隔：距上次 T0_TAPE 触发严格 > 8 个交易日
  2. 20cm 池硬门（p_gate == 0）：
     - 创业板 300/301 或 科创板 688/689，非ST，上市 >= 30 交易日，T0 收盘 >= 1.5 元，20日均额 >= 2.0 亿
     - dd60_pre <= -20.0%，T0 涨幅 >= +5.0%，T0 上影线 < 25.0%，T+1 09:25 开盘 [-3.0%, +6.0%) 且非一字
  3. M4_PureTape_Integer 打分（底分 60 + p1_washout + p2_thrust + p3_sector + p6_gap_fmv + p_tie_amt）：
     - 输出 Top 3 等权篮子买点卡；仅当前 6 策略全线空仓且无盘中条件单占槽时买入；
     - 次日起遇前 6 策略任一出票立刻 09:25 清仓让路，否则最晚持有 5 个交易日 15:00 收盘清仓。

⛔ 铁律：严禁 import yfinance（D12）；腾讯直连走 ProxyHandler({})。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import datetime
import json
import re
import sqlite3
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden!"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM_DIR = f"{ROOT}/sim-portfolio"
SCRIPTS_DIR = f"{SIM_DIR}/scripts"
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import s44_rules_engine as eng  # noqa: E402

DATA_DIR = f"{SIM_DIR}/data"
A_DAILY_PARQ = f"{DATA_DIR}/cn_hk_price_db/a_daily.parquet"
FUND_BASIC_PARQ = f"{DATA_DIR}/a_fundamentals_pit_2015_2026.parquet"
ST_UNIVERSE_JSON = f"{DATA_DIR}/st_universe.json"
TOX_NOTICES_PQ = Path(DATA_DIR) / "pit_reg_tox_notices_5y_complete.parquet"

FANGONG_TOX_RE = re.compile(
    r"(?:立案告知书|立案调查|收到立案|减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|减持计划|退市风险|违法违规)"
)
FANGONG_TOX_EXC_RE = re.compile(r"(?:回复|回函|核查意见|延期的|不涉及|风险评估报告|事前认可函)")


def _query_fangong_tox_90d(codes: list[str], t0_date: str, buy_date: str) -> dict[str, list[str]]:
    """Query strict poison-pill notices (立案告知书/立案调查/减持计划/退市风险) strictly < buy_date 09:25."""
    out: dict[str, list[str]] = {}
    clean = sorted({str(c).zfill(6) for c in codes if c})
    if not clean:
        return out
    lo90 = f"{(datetime.date.fromisoformat(t0_date) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
    hi = f"{buy_date} 09:25:00"
    rows: list[tuple[str, str, str]] = []
    if eng.CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{eng.CNINFO_DB}?mode=ro", uri=True)
        try:
            ph = ",".join("?" * len(clean))
            q_rows = con.execute(
                f"SELECT sec_code, pub_datetime_cst, title FROM notices "
                f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst < ?",
                clean + [lo90, hi],
            ).fetchall()
            rows.extend((str(sc).zfill(6), str(pdt or ""), str(ttl or "")) for sc, pdt, ttl in q_rows)
        except Exception as exc:
            print(f"[WARN fast_fangong] CNINFO_DB 查询毒丸失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            con.close()
    if TOX_NOTICES_PQ.exists():
        try:
            t_df = pq.read_table(
                TOX_NOTICES_PQ,
                columns=["sec_code", "pub_datetime_cst", "title"],
                filters=[("sec_code", "in", clean)],
            ).to_pandas()
            for r in t_df.itertuples(index=False):
                pdt = str(r.pub_datetime_cst or "")
                if lo90 <= pdt < hi:
                    rows.append((str(r.sec_code).zfill(6), pdt, str(r.title or "")))
        except Exception as exc:
            print(f"[WARN fast_fangong] TOX_NOTICES_PQ 查询毒丸失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    seen: set[tuple[str, str, str]] = set()
    for c6, pdt, ttl in rows:
        if FANGONG_TOX_RE.search(ttl) and (not FANGONG_TOX_EXC_RE.search(ttl)):
            k = (c6, pdt[:10], ttl[:50])
            if k not in seen:
                seen.add(k)
                out.setdefault(c6, []).append(f"{pdt[:10]}:{ttl[:28]}")
    return out

# T0_TAPE 历史已定基准日期（用于冷启动锚定 8 日冷却窗口）
KNOWN_T0_TAPE_DATES: tuple[str, ...] = (
    "2022-03-16", "2022-04-27", "2022-10-12", "2022-11-01", "2022-11-29",
    "2023-07-25", "2023-12-28", "2024-02-08", "2024-02-29", "2024-04-17",
    "2024-07-31", "2024-09-24", "2024-10-14", "2024-11-05", "2025-01-14",
    "2026-04-08", "2026-11-04",
)

INDEX_SPECS = (
    ("sz399006", "chinext", "创业板指"),
    ("sh000300", "csi300", "沪深300"),
    ("sh000852", "csi1000", "中证1000"),
)

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_UA = {"User-Agent": "Mozilla/5.0"}


def _http_text(url: str, timeout: float = 3.0) -> str:
    req = urllib.request.Request(url, headers=_UA)
    with _OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read()
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _fetch_idx_kline(secid: str, limit: int = 180) -> dict[str, float]:
    url = f"https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param={secid},day,,,{limit},"
    try:
        js = json.loads(_http_text(url, timeout=3.0))
        days = ((js.get("data") or {}).get(secid) or {}).get("day") or []
        return {str(r[0])[:10]: float(r[2]) for r in days if len(r) >= 3 and float(r[2]) > 0}
    except Exception as exc:
        print(f"[WARN fast_fangong] _fetch_idx_kline({secid}) 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return {}


def _fetch_idx_live_snap() -> dict[str, tuple[str, int, float]]:
    url = "http://qt.gtimg.cn/q=sz399006,sh000300,sh000852"
    out: dict[str, tuple[str, int, float]] = {}
    try:
        txt = _http_text(url, timeout=2.5)
        for ln in txt.strip().splitlines():
            if "~" not in ln:
                continue
            lhs, _, rhs = ln.partition("=")
            p = rhs.split("~")
            if len(p) > 31:
                secid = lhs.strip().split("_")[-1]
                cl = float(p[3] or 0.0)
                dt14 = str(p[30]).strip()
                q_dt = f"{dt14[:4]}-{dt14[4:6]}-{dt14[6:8]}" if len(dt14) >= 8 and dt14[:8].isdigit() else ""
                q_hm = int(dt14[8:12]) if len(dt14) >= 12 and dt14[8:12].isdigit() else 0
                if secid and cl > 0 and q_dt:
                    out[secid] = (q_dt, q_hm, cl)
    except Exception as exc:
        print(f"[WARN fast_fangong] _fetch_idx_live_snap 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    return out


def fetch_tencent_quotes(codes: list[str], batch_size: int = 80, max_workers: int = 4) -> dict[str, dict[str, Any]]:
    if not codes:
        return {}
    syms = sorted({("sh" if str(c).zfill(6).startswith(("5", "6", "9")) else "sz") + str(c).zfill(6) for c in codes})
    chunks = [syms[i:i + batch_size] for i in range(0, len(syms), batch_size)]

    def _run_chunk(ch: list[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        url = "http://qt.gtimg.cn/q=" + ",".join(ch)
        for _ in range(3):
            try:
                raw = _http_text(url, timeout=4.0)
                for ln in raw.splitlines():
                    if '="' not in ln:
                        continue
                    f = ln.split('="', 1)[1].split("~")
                    if len(f) <= 38:
                        continue
                    c6 = f[2].strip().zfill(6)
                    cur, pre, op = float(f[3] or 0), float(f[4] or 0), float(f[5] or 0)
                    hi, lo = float(f[33] or 0), float(f[34] or 0)
                    b1, s1 = float(f[10] or 0), float(f[20] or 0)
                    q_ts = str(f[30]).strip()
                    dt8 = q_ts[:8]
                    q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
                    q_hhmm = q_ts[8:12] if len(q_ts) >= 12 and q_ts[8:12].isdigit() else ""
                    is20 = c6.startswith(("30", "688", "689"))
                    lim = 1.20 if is20 else 1.10
                    zt = float(np.floor(pre * lim * 100.0 + 0.5) / 100.0) if pre > 0 else 0.0
                    opct = (op / pre - 1.0) if (pre > 0 and op > 0) else 0.0
                    cpct = (cur / pre - 1.0) if (pre > 0 and cur > 0) else 0.0
                    is_yz = bool(op > 0 and zt > 0 and (op >= zt - 0.011 or (b1 > 0 and s1 == 0 and opct >= 0.195)))
                    out[c6] = {
                        "code": c6, "name": f[1].strip(), "pre": pre, "open": op, "cur": cur,
                        "hi": hi, "lo": lo, "opct": opct, "cpct": cpct, "zt": zt,
                        "is_yizi": is_yz, "q_dt": q_dt, "q_hhmm": q_hhmm,
                    }
                if out:
                    return out
            except Exception as exc:
                print(f"[WARN fast_fangong] fetch_tencent_quotes chunk retry failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return out

    if len(chunks) == 1:
        return _run_chunk(chunks[0])
    res: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for part in ex.map(_run_chunk, chunks):
            res.update(part)
    return res


def _load_st_set() -> set[str]:
    if not os.path.exists(ST_UNIVERSE_JSON):
        return set()
    with open(ST_UNIVERSE_JSON, encoding="utf-8") as f:
        d = json.load(f)
    codes = d.get("codes", d) if isinstance(d, dict) else d
    return {str(x)[-6:].zfill(6) for x in codes}


def _next_weekday(dt_s: str) -> str:
    d = datetime.date.fromisoformat(dt_s) + datetime.timedelta(days=1)
    while d.weekday() >= 5:
        d += datetime.timedelta(days=1)
    return d.isoformat()


def _resolve_dates(asof: str | None, idx_series: dict[str, dict[str, float]], ad_dates: list[str]) -> tuple[str, str, str, bool]:
    """Resolve (t0_date, buy_date, mode, t1_in_adaily) cleanly."""
    all_closed = sorted(set(ad_dates) | set(idx_series.get("sh000300", {}).keys()))
    if asof:
        buy_date = datetime.date.fromisoformat(asof).isoformat()
        prev = [d for d in all_closed if d < buy_date]
        if not prev:
            raise ValueError(f"找不到早于 {buy_date} 的交易日记录")
        t0_date = prev[-1]
        return t0_date, buy_date, "asof_replay", (buy_date in set(ad_dates))

    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    today_s = now.strftime("%Y-%m-%d")
    now_hm = int(now.strftime("%H%M"))
    is_weekday = now.weekday() < 5

    # 盘后 (>=15:00) 且今日已收盘，则今日即 T0，目标买日为下一交易日
    if is_weekday and now_hm >= 1500 and today_s in set(all_closed):
        return today_s, _next_weekday(today_s), "premarket", False

    # 交易日盘前/盘中 (09:25 场景)：严格取上一已收盘日作为 T0
    if is_weekday and now_hm < 1500:
        prev = [d for d in all_closed if d < today_s]
        t0_date = prev[-1]
        mode = "premarket" if now_hm < 925 else "0925_live"
        return t0_date, today_s, mode, False

    # 周末或非交易日：取最新已收盘日作 T0
    t0_date = all_closed[-1]
    return t0_date, _next_weekday(t0_date), "premarket", False


def _load_market_window(
    start_d: datetime.date,
    end_d: datetime.date,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    cols = columns or ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "qfq_factor"]
    df = (
        ds.dataset(A_DAILY_PARQ, format="parquet")
        .scanner(columns=cols, filter=(ds.field("date") >= ds.scalar(start_d)) & (ds.field("date") <= ds.scalar(end_d)))
        .to_table()
        .to_pandas()
    )
    u_dates = df["date"].unique()
    dt_map = {d: pd.Timestamp(d).strftime("%Y-%m-%d") for d in u_dates}
    df = df.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="first").reset_index(drop=True)
    df["dt"] = df["date"].map(dt_map)
    return df


def _compute_daily_tape_table(
    ad: pd.DataFrame,
    idx_series: dict[str, dict[str, float]],
    t0_date: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute exact T0_TAPE daily trigger table & 8-day cooldown status up to t0_date."""
    sub = ad[(ad["dt"] <= t0_date) & (~ad["ticker"].str.endswith(".BJ"))].copy()
    tk_arr = sub["ticker"].to_numpy()
    ac_arr = sub["adj_close"].to_numpy(dtype=np.float64)
    prev_ac = np.roll(ac_arr, 1)
    same_tk = np.empty(len(tk_arr), dtype=bool)
    same_tk[0] = False
    same_tk[1:] = (tk_arr[1:] == tk_arr[:-1])
    sub["r1"] = np.where(same_tk & (prev_ac > 0), ac_arr / prev_ac - 1.0, np.nan)
    m = (sub["volume"] > 0) & sub["r1"].notna() & (sub["r1"].abs() <= 0.35)
    sub_m = sub.loc[m, ["dt", "r1"]].copy()
    sub_m["up_flag"] = (sub_m["r1"] > 0).astype(np.float64)
    mkt = sub_m.groupby("dt", as_index=True).agg(
        ew_ret=("r1", "mean"),
        up_ratio=("up_flag", "mean"),
    ).sort_index()
    mkt["ew_lvl"] = (1.0 + mkt["ew_ret"]).cumprod()
    mkt["ew_dd60"] = mkt["ew_lvl"] / mkt["ew_lvl"].rolling(60, min_periods=10).max() - 1.0
    mkt["pre_ew_dd60"] = mkt["ew_dd60"].shift(1).rolling(3, min_periods=1).min()

    # Merge index closes
    for secid, pfx, _ in INDEX_SPECS:
        s_map = idx_series.get(secid, {})
        s_ser = pd.Series({d: v for d, v in s_map.items() if d <= t0_date}).sort_index()
        mkt[f"{pfx}_close"] = mkt.index.map(s_ser)
        mkt[f"{pfx}_cc_ret"] = mkt[f"{pfx}_close"] / mkt[f"{pfx}_close"].shift(1) - 1.0

    c3 = mkt["csi300_close"]
    mkt["csi300_dd60"] = c3 / c3.rolling(60, min_periods=10).max() - 1.0
    mkt["pre_c3_dd60"] = mkt["csi300_dd60"].shift(1).rolling(3, min_periods=1).min()

    idx_surge = (
        (mkt["chinext_cc_ret"] >= 0.035)
        | (mkt["csi300_cc_ret"] >= 0.025)
        | (mkt["csi1000_cc_ret"] >= 0.035)
    )
    deep_pre = (mkt["pre_ew_dd60"] <= -0.06) | (mkt["pre_c3_dd60"] <= -0.06)
    mkt["raw_tape"] = idx_surge & (mkt["up_ratio"] >= 0.82) & deep_pre

    # Cooldown replay (> 8 trading days since prior trigger)
    dts = list(mkt.index)
    known_set = set(KNOWN_T0_TAPE_DATES)
    last_trig_i = -999
    last_trig_dt: str | None = None
    trig_flags: list[bool] = []
    for i, d in enumerate(dts):
        if d in known_set:
            is_t = True
        elif bool(mkt.loc[d, "raw_tape"]) and (i - last_trig_i > 8):
            is_t = True
        else:
            is_t = False
        if is_t:
            last_trig_i = i
            last_trig_dt = d
        trig_flags.append(is_t)
    mkt["triggered_tape"] = trig_flags

    if t0_date not in mkt.index:
        # a_daily lags behind index t0_date; fallback stats from index series + latest a_daily
        last_ad_dt = dts[-1] if dts else ""
        print(
            f"[WARN fast_fangong] a_daily滞后: t0_date={t0_date} 不在 a_daily 最新截面({last_ad_dt})中，T0_TAPE按滞后数据估算！",
            file=sys.stderr,
        )
        row_info = {
            "t0_in_adaily": False,
            "adaily_lag_warning": True,
            "adaily_max_dt": last_ad_dt,
            "chinext_cc_ret": _latest_idx_ret(idx_series.get("sz399006", {}), t0_date),
            "csi300_cc_ret": _latest_idx_ret(idx_series.get("sh000300", {}), t0_date),
            "csi1000_cc_ret": _latest_idx_ret(idx_series.get("sh000852", {}), t0_date),
            "up_ratio": float(mkt["up_ratio"].iloc[-1]) if not mkt.empty else 0.0,
            "pre_ew_dd60": float(mkt["ew_dd60"].iloc[-1]) if not mkt.empty else 0.0,
            "pre_c3_dd60": _latest_idx_dd60(idx_series.get("sh000300", {}), t0_date),
            "raw_signal": False,
            "triggered": False,
            "cooldown_blocked": False,
            "last_trigger_t0": last_trig_dt,
            "days_since_last_trigger": None,
        }
        return mkt, row_info

    cur = mkt.loc[t0_date]
    t0_i = dts.index(t0_date)
    prev_trigs = [i for i in range(t0_i) if trig_flags[i]]
    prev_dt = dts[prev_trigs[-1]] if prev_trigs else (max([d for d in known_set if d < t0_date], default=None))
    days_since = (t0_i - prev_trigs[-1]) if prev_trigs else None
    raw_sig = bool(cur["raw_tape"])
    trig = bool(cur["triggered_tape"])
    cd_blk = bool(raw_sig and not trig)
    row_info = {
        "t0_in_adaily": True,
        "adaily_lag_warning": False,
        "adaily_max_dt": t0_date,
        "chinext_cc_ret": float(cur["chinext_cc_ret"]) if pd.notna(cur["chinext_cc_ret"]) else 0.0,
        "csi300_cc_ret": float(cur["csi300_cc_ret"]) if pd.notna(cur["csi300_cc_ret"]) else 0.0,
        "csi1000_cc_ret": float(cur["csi1000_cc_ret"]) if pd.notna(cur["csi1000_cc_ret"]) else 0.0,
        "up_ratio": float(cur["up_ratio"]),
        "pre_ew_dd60": float(cur["pre_ew_dd60"]) if pd.notna(cur["pre_ew_dd60"]) else 0.0,
        "pre_c3_dd60": float(cur["pre_c3_dd60"]) if pd.notna(cur["pre_c3_dd60"]) else 0.0,
        "raw_signal": raw_sig,
        "triggered": trig,
        "cooldown_blocked": cd_blk,
        "last_trigger_t0": prev_dt if not trig else t0_date,
        "days_since_last_trigger": days_since,
    }
    return mkt, row_info


def _eval_fangong_t0_wide_and_cf(row_info: dict[str, Any]) -> dict[str, Any]:
    """
    S6.0 s_fangong 反事实卡边标签评估（原宽口径兜底 k=1 已于 S5.0 永久退役，绝不混入窄口径 triggered/top3）：
      - FG_dd60_m5: min_dd60 in (-6.0%, -5.0%]
      - FG_cy325  : chinext_cc_ret in [3.25%, 3.50%) 且 csi300<2.5% 且 csi1000<3.5%
      - FG_cool7  : 冷却期 cool_days=7 (i-last_trig_i > 7，即 days_since==8；<8仍拦)
    硬红线: up_ratio >= 82.0%, 至少一项指数达标(含cy>=3.25%), min_dd60 <= -5.0%, days_since > 7。
    """
    trig = bool(row_info.get("triggered", False))
    cy = float(row_info.get("chinext_cc_ret", 0.0) or 0.0)
    c3 = float(row_info.get("csi300_cc_ret", 0.0) or 0.0)
    ck = float(row_info.get("csi1000_cc_ret", 0.0) or 0.0)
    up = float(row_info.get("up_ratio", 0.0) or 0.0)
    ew_dd = float(row_info.get("pre_ew_dd60", 0.0) or 0.0)
    c3_dd = float(row_info.get("pre_c3_dd60", 0.0) or 0.0)
    min_dd = min(ew_dd, c3_dd)
    ds = row_info.get("days_since_last_trigger")

    idx_n = (cy >= 0.035) or (c3 >= 0.025) or (ck >= 0.035)
    dd_n = (ew_dd <= -0.06) or (c3_dd <= -0.06)
    cd_n = (ds is None) or (int(ds) > 8)
    up_n = up >= 0.82

    if trig:
        return {
            "wide_ok": False, "wide_triggered": False, "k_wide": 0, "wide_tags": "",
            "wide_block_reason": "", "cf_gap": 0.0, "edge_label": "",
        }

    # 反事实距离：按 4 项 T0_TAPE 中未达标维度统计卡边程度
    n_miss = int(not idx_n) + int(not up_n) + int(not dd_n) + int(not cd_n)
    idx_ratio = max(cy / 0.035, c3 / 0.025, ck / 0.035)
    up_gap_pp = round((0.82 - up) * 100.0, 2)
    cf_gap = round(max(0.0, up_gap_pp, (1.0 - idx_ratio) * 3.5, (min_dd - (-0.06)) * 100.0), 2)

    red_up_ok = up >= 0.82
    red_idx_ok = idx_n or (0.0325 <= cy < 0.035)
    red_dd_ok = min_dd <= -0.05
    red_cd_ok = (ds is None) or (int(ds) > 7)
    all_red_ok = red_up_ok and red_idx_ok and red_dd_ok and red_cd_ok

    hits: list[str] = []
    if (not dd_n) and (-0.06 < min_dd <= -0.05):
        hits.append("FG_dd60_m5")
    if (not idx_n) and (0.0325 <= cy < 0.035):
        hits.append("FG_cy325")
    if (not cd_n) and (ds is not None and int(ds) == 8):
        hits.append("FG_cool7")

    # S5.0: all 20 main-portfolio wide_k1 rules retired (Pure Narrow Only)
    k_wide, wide_tags, wide_ok, wide_blk = 0, "", False, ""

    if n_miss == 1 and all_red_ok:
        edge_lbl = f"★真卡边(单维临界:{wide_tags or '冷却/回撤'})"
    elif up_n and idx_ratio >= 0.90 and min_dd <= -0.045:
        edge_lbl = f"★真卡边(缺{n_miss}维,普涨{up*100:.1f}%,指数倍{idx_ratio:.2f}x)"
    else:
        edge_lbl = f"非卡边(缺{n_miss}维,普涨{up*100:.1f}%,指数倍{idx_ratio:.2f}x,dd60={min_dd*100:.2f}%)"

    return {
        "wide_ok": wide_ok,
        "wide_triggered": wide_ok,
        "k_wide": k_wide,
        "wide_tags": wide_tags,
        "wide_block_reason": wide_blk,
        "cf_gap": cf_gap,
        "edge_label": edge_lbl,
    }


def _latest_idx_ret(mp: dict[str, float], t0_date: str) -> float:
    dts = [d for d in sorted(mp.keys()) if d <= t0_date]
    if len(dts) < 2:
        return 0.0
    return float(mp[dts[-1]] / mp[dts[-2]] - 1.0)


def _latest_idx_dd60(mp: dict[str, float], t0_date: str) -> float:
    dts = [d for d in sorted(mp.keys()) if d <= t0_date][-61:-1]
    if not dts:
        return 0.0
    vals = [mp[d] for d in dts]
    return float(vals[-1] / max(vals) - 1.0)


def _load_sw2_and_names() -> tuple[dict[str, str], dict[str, str]]:
    df_f = pd.read_parquet(
        FUND_BASIC_PARQ,
        columns=["ticker", "SECURITY_NAME_ABBR", "PUBLISHNAME", "NOTICE_DATE"],
    ).sort_values("NOTICE_DATE").drop_duplicates("ticker", keep="last")
    sw2_map = dict(zip(df_f["ticker"].astype(str), df_f["PUBLISHNAME"].fillna("未知").astype(str)))
    nm_map = dict(zip(df_f["ticker"].astype(str), df_f["SECURITY_NAME_ABBR"].fillna("").astype(str)))
    return sw2_map, nm_map


def _count_full_days_listed(tickers: list[str], t0_date: str) -> dict[str, int]:
    if not tickers:
        return {}
    end_d = datetime.date.fromisoformat(t0_date)
    tbl = (
        ds.dataset(A_DAILY_PARQ, format="parquet")
        .scanner(columns=["ticker"], filter=(ds.field("ticker").isin(tickers)) & (ds.field("date") <= ds.scalar(end_d)))
        .to_table()
        .to_pandas()
    )
    return tbl.groupby("ticker").size().to_dict()


def _score_m4_candidates(
    ad: pd.DataFrame,
    t0_date: str,
    buy_date: str,
    mode: str,
    t1_in_adaily: bool,
    st_set: set[str],
    mock_open: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    sw2_map, nm_map = _load_sw2_and_names()

    ad_t0 = ad[ad["dt"] <= t0_date].copy()
    qfq = ad_t0["qfq_factor"].replace(0, 1.0)
    ad_t0["adj_open"] = (ad_t0["open"] / qfq).astype(np.float32)
    ad_t0["adj_high"] = (ad_t0["high"] / qfq).astype(np.float32)
    ad_t0["adj_low"] = (ad_t0["low"] / qfq).astype(np.float32)
    ad_t0["adj_close_f32"] = ad_t0["adj_close"].astype(np.float32)

    dts = sorted(ad_t0["dt"].unique())
    tm1_date = dts[-2]
    t0_rows = ad_t0[ad_t0["dt"] == t0_date].set_index("ticker")
    tm1_rows = ad_t0[ad_t0["dt"] == tm1_date].set_index("ticker")
    win_cnts = ad_t0.groupby("ticker").size().to_dict()

    # Cross-sectional SW2 stats across all valid non-BJ A-shares on T0
    r1_all: dict[str, float] = {}
    for tk, r in t0_rows.iterrows():
        if tk.endswith(".BJ") or tk[:6] in st_set or float(r["volume"]) <= 0:
            continue
        if tk in tm1_rows.index:
            pc = float(tm1_rows.loc[tk, "adj_close_f32"])
            if pc > 0:
                r1_all[tk] = float(np.float32(r["adj_close_f32"]) / np.float32(pc) - np.float32(1.0))

    sw2_groups: dict[str, list[tuple[str, float]]] = {}
    for tk, rv in r1_all.items():
        if win_cnts.get(tk, 0) < 20:
            continue
        sw = sw2_map.get(tk, "未知")
        if sw and sw != "未知":
            sw2_groups.setdefault(sw, []).append((tk, rv))

    sw2_breadth: dict[str, float] = {}
    in_sw2_rank: dict[str, float] = {}
    for sw, lst in sw2_groups.items():
        if len(lst) >= 3:
            sw2_breadth[sw] = sum(1 for _, v in lst if v >= 0.05) / len(lst)
        if len(lst) >= 2:
            rk_ser = pd.Series([v for _, v in lst], index=[k for k, _ in lst]).rank(pct=True)
            for k, rk in rk_ser.items():
                in_sw2_rank[k] = float(rk)

    # Pre-filter 20cm candidates (300/301, 688/689)
    ad20 = ad_t0[ad_t0["ticker"].str[:3].isin(["300", "301", "688", "689"])]
    t0_pre_cands: list[dict[str, Any]] = []
    suspicious_dl: list[str] = []

    for tk, g in ad20.groupby("ticker", sort=False):
        c6 = tk[:6]
        if c6 in st_set:
            continue
        g = g.sort_values("dt").reset_index(drop=True)
        if g["dt"].iloc[-1] != t0_date or len(g) < 3:
            continue
        r0 = g.iloc[-1]
        rm1 = g.iloc[-2]
        if float(r0["volume"]) <= 0 or float(r0["close"]) < 1.5:
            continue
        amt20_yi = float(g["amount"].tail(20).mean()) / 1e8
        if amt20_yi < 2.0:
            continue
        pc0 = float(rm1["adj_close_f32"])
        c0 = float(r0["adj_close_f32"])
        if not (np.isfinite(pc0) and pc0 > 0 and np.isfinite(c0) and c0 > 0):
            continue
        r1_0 = float(np.float32(c0) / np.float32(pc0) - np.float32(1.0))
        if not np.isfinite(r1_0) or r1_0 < 0.05:
            continue
        o0, h0, l0 = float(r0["adj_open"]), float(r0["adj_high"]), float(r0["adj_low"])
        rng0 = h0 - l0
        upsh = (h0 - max(o0, c0)) / rng0 if (np.isfinite(rng0) and rng0 > max(pc0 * 1e-4, 1e-6)) else 0.0
        if not np.isfinite(upsh) or upsh >= 0.25:
            continue

        g_pre = g.iloc[:-1]
        cp = float(g_pre["adj_close_f32"].iloc[-1])
        hi60 = float(g_pre["adj_high"].tail(60).max())
        hi20 = float(g_pre["adj_high"].tail(20).max())
        ma5 = float(g_pre["adj_close_f32"].tail(5).mean())
        if not (np.isfinite(cp) and np.isfinite(hi60) and hi60 > 0 and np.isfinite(hi20) and hi20 > 0 and np.isfinite(ma5) and ma5 > 0):
            continue
        dd60_pre = cp / hi60 - 1.0
        if dd60_pre > -0.20:
            continue
        dd20_pre = cp / hi20 - 1.0
        bias5 = cp / ma5 - 1.0
        pc_m2 = float(g.iloc[-3]["adj_close_f32"])
        r1_m1 = float(np.float32(rm1["adj_close_f32"]) / np.float32(pc_m2) - np.float32(1.0)) if (np.isfinite(pc_m2) and pc_m2 > 0) else 0.0
        amt20_pre = float(g["amount"].iloc[-21:-1].mean()) / 1e8
        amtr20 = (float(r0["amount"]) / 1e8) / amt20_pre if amt20_pre > 1e-6 else 1.0
        fmv_yi = float(r0["close"]) * float(r0["oshare"]) / 1e8 if float(r0["oshare"]) > 0 else 50.0

        if len(g) < 30:
            suspicious_dl.append(tk)
        t0_pre_cands.append({
            "ticker": tk, "code": c6, "name": nm_map.get(tk) or c6,
            "sw2": sw2_map.get(tk, "未知"),
            "close_t0_raw": float(r0["close"]), "adj_close_t0": c0,
            "r1_t0": r1_0, "r1_tminus1": r1_m1, "upper_shadow_t0": upsh,
            "is_zt_t0": bool(r1_0 >= 0.197),
            "dd60_pre": dd60_pre, "dd20_pre": dd20_pre, "bias_ma5_pre": bias5,
            "amt20_yi": amt20_yi, "amt_ratio20_t0": amtr20, "fmv_yi": fmv_yi,
            "in_sw2_ret_rank_t0": in_sw2_rank.get(tk, 0.5),
            "sw2_breadth_t0": sw2_breadth.get(sw2_map.get(tk, "未知"), 0.0),
            "win_rows": len(g),
        })

    if suspicious_dl:
        dl_full = _count_full_days_listed(suspicious_dl, t0_date)
        t0_pre_cands = [c for c in t0_pre_cands if dl_full.get(c["ticker"], c["win_rows"]) >= 30]

    cand_c6_list = sorted({c["code"] for c in t0_pre_cands})
    zdjk_map: dict[str, dict[str, Any]] = {}
    reg_map: dict[str, dict[str, int]] = {}
    abn_map: dict[str, dict[str, Any]] = {}
    halt_map: dict[str, int] = {}
    tox_map: dict[str, list[str]] = {}
    gate_errors: list[str] = []
    if cand_c6_list:
        try:
            zdjk_map = eng.load_zdjk_pit(t0_date, buy_date)
        except Exception as exc:
            gate_errors.append(f"A1_zdjk校验异常(fail-closed):{type(exc).__name__}")
            print(f"[ERROR fast_fangong] load_zdjk_pit({t0_date},{buy_date}) 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        try:
            cal_sfc = eng.get_sfc_calendar()
            sfc_sd = t0_date if (cal_sfc and t0_date in cal_sfc) else (max([d for d in cal_sfc if d <= t0_date], default="") if cal_sfc else "")
            if not sfc_sd:
                raise RuntimeError(f"SFC_PQ无<=t0_date({t0_date})交易日历")
            if sfc_sd != t0_date:
                print(f"[WARN fast_fangong] SFC_PQ滞后(t0={t0_date}, sfc={sfc_sd})，A2/A3/A4/halt_10d使用{sfc_sd}+CNINFO", file=sys.stderr)
            reg_map = eng.load_reg_pit(sfc_sd)
            abn_map = eng.compute_abn_spaces_batch(cand_c6_list, sfc_sd)
            hdf = pq.read_table(
                eng.SFC_PQ, columns=["code6", "halt_10d"],
                filters=[("date", "==", sfc_sd), ("code6", "in", cand_c6_list)],
            ).to_pandas()
            for hr in hdf.itertuples(index=False):
                halt_map[str(hr.code6).zfill(6)] = int(hr.halt_10d or 0)
            if sfc_sd != t0_date:
                cn_reg = eng._cninfo_reg_10d_counts(t0_date)
                for c6_k, cnts in cn_reg.items():
                    cur_r = reg_map.setdefault(c6_k, {"reg_risk_10d": 0, "reg_letter_10d": 0, "halt_10d": 0})
                    for rk in ("reg_risk_10d", "reg_letter_10d", "halt_10d"):
                        cur_r[rk] = max(int(cur_r.get(rk, 0)), int(cnts.get(rk, 0)))
        except Exception as exc:
            gate_errors.append(f"A2_A3_A4_halt校验异常(fail-closed):{type(exc).__name__}")
            print(f"[ERROR fast_fangong] A2/A3/A4/halt_10d 校验异常(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        tox_map = _query_fangong_tox_90d(cand_c6_list, t0_date, buy_date)

    # Resolve T+1 open price & gap_t1
    ad_t1 = ad[ad["dt"] == buy_date].set_index("ticker") if (t1_in_adaily and buy_date in set(ad["dt"])) else pd.DataFrame()
    q_live: dict[str, dict[str, Any]] = {}
    if not t1_in_adaily and mode != "premarket" and t0_pre_cands:
        q_live = fetch_tencent_quotes([c["code"] for c in t0_pre_cands])

    fg_thm_map: dict[str, dict[str, Any]] = {}
    fg_degs: list[str] = []
    if t0_pre_cands:
        try:
            _scripts_dir = os.path.dirname(os.path.abspath(__file__))
            if _scripts_dir not in sys.path:
                sys.path.insert(0, _scripts_dir)
            import theme_engine_v1_pit as te
            b_fg = te.evaluate_live_theme_bundle(
                t0_date=t0_date,
                buy_date=buy_date,
                cands_fangong=[{"code": c["code"], "score": 0.0} for c in t0_pre_cands],
                live_open_map=None,
            )
            fg_degs = list(b_fg.get("degradations") or [])
            fg_thm_map = {str(r["code6"]).zfill(6): r for r in (b_fg.get("fangong") or [])}
        except Exception as _fg_err:
            fg_degs = [f"FANGONG_THEME_FALLBACK:{_fg_err}"]
            print(f"[WARN] theme_engine_v1_pit 反攻降级为0分: {_fg_err}", file=sys.stderr)

    evaluated: list[dict[str, Any]] = []
    for c in t0_pre_cands:
        tk, c6 = c["ticker"], c["code"]
        pre_c = c["close_t0_raw"]
        zt_px = float(np.floor(pre_c * 1.20 * 100.0 + 0.5) / 100.0)
        gap_t1: float | None = None
        open_px = 0.0
        cur_px = pre_c
        cur_pct = 0.0
        buyable = True
        vetos: list[str] = []
        hard_vetoed = False

        if gate_errors:
            vetos.extend(gate_errors)
            hard_vetoed = True
        if c6 in zdjk_map:
            z = zdjk_map[c6]
            vetos.append(f"A1_zdjk({z['start_date']}..{z['end_date']})")
            hard_vetoed = True
        reg_c = reg_map.get(c6) or {}
        reg_let = int(reg_c.get("reg_letter_10d", 0) or 0)
        if reg_let > 0:
            vetos.append(f"A2_reg_letter_10d={reg_let}")
            hard_vetoed = True
        h10 = max(int(halt_map.get(c6, 0) or 0), int(reg_c.get("halt_10d", 0) or 0))
        if h10 > 0:
            vetos.append("停牌核查10日(halt_10d)")
            hard_vetoed = True
        abn_c = abn_map.get(c6) or {}
        sp10 = abn_c.get("space_10d100")
        sp30 = abn_c.get("space_30d200")
        if (not gate_errors) and (c6 not in abn_map):
            vetos.append(f"A3_A4异动数据缺失({c6},fail-closed)")
            hard_vetoed = True
        if abn_c.get("veto_a3") or (sp10 is not None and float(sp10) <= 0.0):
            vetos.append(f"A3_space10={float(sp10 or 0.0):.2f}%<=0")
            hard_vetoed = True
        if abn_c.get("veto_a4") or (sp30 is not None and float(sp30) <= eng.A4_SPACE30_VETO_LE_PCT):
            vetos.append(f"A4_space30={float(sp30 or 0.0):.2f}%<=18")
            hard_vetoed = True
        tox_hits = tox_map.get(c6) or []
        if tox_hits:
            vetos.append(f"毒丸({tox_hits[-1]})")
            hard_vetoed = True
        if hard_vetoed:
            buyable = False

        if mock_open and c6 in mock_open:
            gap_t1 = float(mock_open[c6])
            open_px = round(pre_c * (1.0 + gap_t1), 2)
            cur_px = open_px
            cur_pct = gap_t1
            if open_px >= zt_px - 0.011 or gap_t1 >= 0.197:
                buyable = False
                vetos.append("一字涨停不可买")
        elif t1_in_adaily:
            if tk not in ad_t1.index:
                continue
            rt1 = ad_t1.loc[tk]
            if float(rt1["volume"]) <= 0:
                continue
            qfq1 = float(rt1["qfq_factor"]) if float(rt1["qfq_factor"]) > 0 else 1.0
            ao1 = float(rt1["open"]) / qfq1
            ah1 = float(rt1["high"]) / qfq1
            al1 = float(rt1["low"]) / qfq1
            gap_t1 = ao1 / c["adj_close_t0"] - 1.0
            open_px = round(float(rt1["open"]), 2)
            cur_px = float(rt1["close"])
            cur_pct = cur_px / pre_c - 1.0 if pre_c > 0 else 0.0
            one_zt = (abs(ah1 - al1) <= max(ah1 * 1e-4, 1e-4)) and (gap_t1 >= 0.197)
            if one_zt or gap_t1 >= 0.197:
                buyable = False
                vetos.append("一字涨停不可买")
        elif mode != "premarket":
            rq = q_live.get(c6, {})
            if rq.get("name"):
                c["name"] = rq["name"]
            if "ST" in c["name"].upper() or "退" in c["name"]:
                continue
            q_dt_s = str(rq.get("q_dt") or "")
            q_hm_s = str(rq.get("q_hhmm") or "")
            is_lv = (
                (q_dt_s > t0_date)
                and (q_dt_s >= buy_date)
                and (len(q_hm_s) == 4 and q_hm_s.isdigit() and q_hm_s >= "0925")
                and float(rq.get("open", 0.0)) > 0.0
            )
            if not is_lv:
                buyable = False
                vetos.append("待09:25竞价")
            else:
                pre_c = float(rq.get("pre") or pre_c)
                open_px = float(rq["open"])
                cur_px = float(rq.get("cur") or open_px)
                gap_t1 = float(rq["opct"])
                cur_pct = float(rq["cpct"])
                zt_px = float(rq.get("zt") or zt_px)
                if rq.get("is_yizi") or gap_t1 >= 0.197:
                    buyable = False
                    vetos.append("一字涨停不可买")
        else:
            vetos.append("盘前待明日09:25竞价")

        if gap_t1 is not None and not (-0.03 <= gap_t1 < 0.06):
            vetos.append(f"竞价{gap_t1*100:+.2f}%出[-3%,+6%)")

        p_gate = 0 if (buyable and gap_t1 is not None and -0.03 <= gap_t1 < 0.06) else (-30 if gap_t1 is not None else 0)
        if mode == "premarket" and not (mock_open and c6 in mock_open):
            # 盘前模式按平开 0% 预览基础分
            p_gate_eff = 0
            gap_eff = 0.0
        else:
            p_gate_eff = p_gate
            gap_eff = gap_t1 if gap_t1 is not None else 0.0

        p1_washout = (
            (4 if c["bias_ma5_pre"] <= -0.08 else (2 if c["bias_ma5_pre"] <= -0.04 else (-2 if c["bias_ma5_pre"] > 0.01 else 0)))
            + (2 if c["r1_tminus1"] <= -0.03 else (-2 if c["r1_tminus1"] > 0.03 else 0))
            + (2 if c["dd20_pre"] <= -0.25 else 0)
        )
        r1_pts = int(np.clip(np.floor(c["r1_t0"] * 100.0) - 5, 0, 15))
        upsh = c["upper_shadow_t0"]
        amtr20 = c["amt_ratio20_t0"]
        p2_thrust = (
            r1_pts
            + (3 if c["is_zt_t0"] else 0)
            + (3 if upsh <= 0.05 else (1 if upsh <= 0.12 else (-3 if upsh >= 0.18 else 0)))
            + (2 if 1.2 <= amtr20 <= 4.5 else (-1 if amtr20 < 0.8 else 0))
        )
        in_rk = c["in_sw2_ret_rank_t0"]
        sw_br = c["sw2_breadth_t0"]
        p3_sector = (
            (3 if in_rk >= 0.90 else (1 if in_rk >= 0.75 else (-2 if in_rk < 0.40 else 0)))
            + (2 if sw_br >= 0.45 else 0)
        )
        log_fmv = float(np.log(max(c["fmv_yi"], 0.1)))
        gap_pts = 0 if (mode == "premarket" and not (mock_open and c6 in mock_open)) else (3 if -0.025 <= gap_eff <= 0.035 else (-2 if gap_eff >= 0.05 else 0))
        fmv_pts = 2 if log_fmv <= 4.3 else (-2 if log_fmv >= 5.5 else 0)
        p6_gap_fmv = gap_pts + fmv_pts

        ft = fg_thm_map.get(c6, {})
        zt1_f = int(ft.get("m1_zt_1d", 0) or 0)
        byz_f = int(ft.get("m1_big_yizi_1d", 0) or 0)
        fa_f = int(ft.get("m2_sw2_flash_avail", 0) or 0)
        nmp_f = ft.get("m2_sw2_news_minus_px", np.nan)
        gap_f = int(ft.get("m3_best_ml_gap", 999) or 999)
        t0yz_f = int(ft.get("m4_t0_yizi_cnt", 0) or 0)
        fg_m1_width = 2 if zt1_f >= 3 else (-2 if zt1_f in (1, 2) else 0)
        fg_m1_byz = -3 if byz_f >= 1 else 0
        fg_m2_spring = 2 if (fa_f == 1 and nmp_f is not None and np.isfinite(nmp_f) and float(nmp_f) >= 0.30) else 0
        fg_m3_old90 = -2 if gap_f > 90 else 0
        fg_m4_t0yz = -2 if t0yz_f >= 1 else 0
        s_fg_theme = int(fg_m1_width + fg_m1_byz + fg_m2_spring + fg_m3_old90 + fg_m4_t0yz)
        fg_reasons = []
        if fg_m1_width: fg_reasons.append(f"M1宽度({fg_m1_width:+d})")
        if fg_m1_byz: fg_reasons.append(f"M1大一字({fg_m1_byz:+d})")
        if fg_m2_spring: fg_reasons.append(f"M2叙事弹簧({fg_m2_spring:+d})")
        if fg_m3_old90: fg_reasons.append(f"M3老古董({fg_m3_old90:+d})")
        if fg_m4_t0yz: fg_reasons.append(f"M4_T0一字({fg_m4_t0yz:+d})")

        p_tie = round(0.001 * float(np.clip(amtr20, 0.0, 10.0)), 6)
        m4_base_int_score = int(60 + p_gate_eff + p1_washout + p2_thrust + p3_sector + p6_gap_fmv)
        int_score = int(m4_base_int_score + s_fg_theme)
        total_score = round(float(int_score) + p_tie, 6)
        passed = bool(buyable and gap_t1 is not None and p_gate == 0 and len(vetos) == 0)
        limit_px = min(zt_px, round(open_px * 1.005, 2)) if (zt_px > 0 and open_px > 0) else open_px

        evaluated.append({
            **c,
            "pre_close": round(pre_c, 2),
            "open_px": round(open_px, 2),
            "gap_t1": round(gap_t1, 6) if gap_t1 is not None else None,
            "cur_px": round(cur_px, 2),
            "cur_pct": round(cur_pct, 6),
            "zt_px": round(zt_px, 2),
            "limit_px": round(limit_px, 2),
            "p_gate": int(p_gate_eff),
            "p1_washout": int(p1_washout),
            "p2_thrust": int(p2_thrust),
            "p3_sector": int(p3_sector),
            "p6_gap_fmv": int(p6_gap_fmv),
            "p_tie_amt": p_tie,
            "m4_base_int_score": m4_base_int_score,
            "s_fangong_theme": s_fg_theme,
            "s_fangong_factors": {
                "M1_width": fg_m1_width, "M1_big_yizi": fg_m1_byz,
                "M2_spring": fg_m2_spring, "M3_old90": fg_m3_old90, "M4_t0_yizi": fg_m4_t0yz,
            },
            "s_fangong_reasons": fg_reasons,
            "int_score": int_score,
            "score": total_score,
            "passed": passed,
            "hard_vetoed": hard_vetoed,
            "space_10d100": sp10,
            "space_30d200": sp30,
            "reg_letter_10d": reg_let,
            "halt_10d": h10,
            "tox_hits": tox_hits,
            "vetos": vetos,
        })

    evaluated.sort(key=lambda x: (-int(x["passed"]), -x["score"], x["ticker"]))
    return evaluated, fg_degs


def evaluate_fangong_today(
    asof: str | None = None,
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    t_start = time.time()
    anchor_d = datetime.date.fromisoformat(asof) if asof else datetime.date.today()
    start_d = anchor_d - datetime.timedelta(days=165)

    # 1. Fetch index klines + minimal 4-col tape window concurrently (~0.3s)
    idx_lim = 180 if not asof else max(180, min(1800, int((datetime.date.today() - anchor_d).days * 0.75) + 220))
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_idx = {secid: ex.submit(_fetch_idx_kline, secid, idx_lim) for secid, _, _ in INDEX_SPECS}
        f_snap = ex.submit(_fetch_idx_live_snap)
        f_ad = ex.submit(_load_market_window, start_d, anchor_d, ["date", "ticker", "adj_close", "volume"])
        idx_series = {}
        for secid, fut in f_idx.items():
            try:
                idx_series[secid] = fut.result(timeout=4.0)
            except Exception as exc:
                print(f"[WARN fast_fangong] idx_kline({secid}) timeout/err: {type(exc).__name__}: {exc}", file=sys.stderr)
                idx_series[secid] = {}
        try:
            snap = f_snap.result(timeout=4.0)
        except Exception as exc:
            print(f"[WARN fast_fangong] idx_live_snap timeout/err: {type(exc).__name__}: {exc}", file=sys.stderr)
            snap = {}
        ad_tape = f_ad.result()

    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    today_s = now.strftime("%Y-%m-%d")
    now_hm = int(now.strftime("%H%M"))
    for secid, (q_dt, q_hm, cl_v) in snap.items():
        if q_hm >= 1500 or q_dt < today_s or (now_hm >= 1500 and q_dt == today_s):
            idx_series.setdefault(secid, {})[q_dt] = cl_v

    ad_dates = sorted(ad_tape["dt"].unique())

    t0_date, buy_date, auto_mode, t1_in_adaily = _resolve_dates(asof, idx_series, ad_dates)
    mode = "asof_replay" if asof else ("premarket" if premarket else auto_mode)

    _, trig_info = _compute_daily_tape_table(ad_tape, idx_series, t0_date)
    triggered = bool(trig_info["triggered"])
    wide_meta = _eval_fangong_t0_wide_and_cf(trig_info)

    if not triggered:
        reasons = []
        ic = trig_info
        if not (ic["chinext_cc_ret"] >= 0.035 or ic["csi300_cc_ret"] >= 0.025 or ic["csi1000_cc_ret"] >= 0.035):
            reasons.append("三大指数未达爆发阈值(创业板>=3.5%/沪深300>=2.5%/中证1000>=3.5%)")
        if ic["up_ratio"] < 0.82:
            reasons.append(f"全A普涨度{ic['up_ratio']*100:.2f}%<82%")
        if not (ic["pre_ew_dd60"] <= -0.06 or ic["pre_c3_dd60"] <= -0.06):
            reasons.append("T0前3日无60日回撤<=-6%深跌底座")
        if ic["cooldown_blocked"]:
            reasons.append(f"处于8交易日冷却期内(上次触发{ic['last_trigger_t0']}，间隔{ic['days_since_last_trigger']}日)")

        wide_top3: list[dict[str, Any]] = []
        wide_cands: list[dict[str, Any]] = []
        fg_degs_w: list[str] = []
        if wide_meta["wide_ok"]:
            ad_w = _load_market_window(start_d, anchor_d)
            st_set_w = _load_st_set()
            wide_cands, fg_degs_w = _score_m4_candidates(
                ad=ad_w, t0_date=t0_date, buy_date=buy_date, mode=mode,
                t1_in_adaily=t1_in_adaily, st_set=st_set_w, mock_open=mock_open,
            )
            w_passed = [x for x in wide_cands if not x.get("hard_vetoed")] if (mode == "premarket" and not mock_open) else [x for x in wide_cands if x["passed"]]
            w_picks = w_passed[:top_k]
            w_pct = round(100.0 / len(w_picks), 1) if w_picks else 0.0
            wide_top3 = [{**p, "rank": rk, "weight_pct": w_pct} for rk, p in enumerate(w_picks, 1)]

        return {
            "strategy_id": "s_fangong",
            "strategy_name": "反攻",
            "scorecard": "M4_PureTape_Integer",
            "adaily_lag_warning": bool(ic.get("adaily_lag_warning", False)),
            "theme_degradations": fg_degs_w,
            "t0_date": t0_date,
            "buy_date": buy_date,
            "mode": mode,
            "triggered": False,
            "raw_signal": bool(ic["raw_signal"]),
            "cooldown_blocked": bool(ic["cooldown_blocked"]),
            "last_trigger_t0": ic["last_trigger_t0"],
            "days_since_last_trigger": ic["days_since_last_trigger"],
            "trigger_reason": ("今日日线尚未写入a_daily(仅索引指数日线)；" if not ic.get("t0_in_adaily", True) else "") + ("；".join(reasons) if reasons else "未满足T0_TAPE触发条件"),
            "index_stats": {
                "chinext_cc_ret": round(ic["chinext_cc_ret"], 6),
                "csi300_cc_ret": round(ic["csi300_cc_ret"], 6),
                "csi1000_cc_ret": round(ic["csi1000_cc_ret"], 6),
                "up_ratio": round(ic["up_ratio"], 6),
                "pre_ew_dd60": round(ic["pre_ew_dd60"], 6),
                "pre_c3_dd60": round(ic["pre_c3_dd60"], 6),
            },
            "pool_count": 0,
            "top3": [],
            "all_candidates": [],
            "wide_ok": bool(wide_meta["wide_ok"]),
            "wide_triggered": bool(wide_meta["wide_triggered"]),
            "k_wide": int(wide_meta["k_wide"]),
            "wide_tags": str(wide_meta["wide_tags"]),
            "wide_block_reason": str(wide_meta["wide_block_reason"]),
            "wide_top3": wide_top3,
            "wide_candidates": wide_cands,
            "cf_gap": wide_meta["cf_gap"],
            "edge_label": wide_meta["edge_label"],
            "elapsed_sec": round(time.time() - t_start, 3),
        }

    ad = _load_market_window(start_d, anchor_d)
    st_set = _load_st_set()
    evaluated, fg_degs = _score_m4_candidates(
        ad=ad, t0_date=t0_date, buy_date=buy_date, mode=mode,
        t1_in_adaily=t1_in_adaily, st_set=st_set, mock_open=mock_open,
    )
    if mode == "premarket" and not mock_open:
        passed_list = [x for x in evaluated if not x.get("hard_vetoed")]
    else:
        passed_list = [x for x in evaluated if x["passed"]]

    picks = passed_list[:top_k]
    w_pct = round(100.0 / len(picks), 1) if picks else 0.0
    top3: list[dict[str, Any]] = []
    for rk, p in enumerate(picks, 1):
        top3.append({**p, "rank": rk, "weight_pct": w_pct})

    ic = trig_info
    return {
        "strategy_id": "s_fangong",
        "strategy_name": "反攻",
        "scorecard": "M4_PureTape_Integer+S_Fangong_Theme",
        "adaily_lag_warning": bool(ic.get("adaily_lag_warning", False)),
        "theme_degradations": fg_degs,
        "t0_date": t0_date,
        "buy_date": buy_date,
        "mode": mode,
        "triggered": True,
        "raw_signal": True,
        "cooldown_blocked": False,
        "last_trigger_t0": ic["last_trigger_t0"],
        "days_since_last_trigger": ic["days_since_last_trigger"],
        "trigger_reason": "T0_TAPE 右侧放量爆发激活",
        "index_stats": {
            "chinext_cc_ret": round(ic["chinext_cc_ret"], 6),
            "csi300_cc_ret": round(ic["csi300_cc_ret"], 6),
            "csi1000_cc_ret": round(ic["csi1000_cc_ret"], 6),
            "up_ratio": round(ic["up_ratio"], 6),
            "pre_ew_dd60": round(ic["pre_ew_dd60"], 6),
            "pre_c3_dd60": round(ic["pre_c3_dd60"], 6),
        },
        "pool_count": len(evaluated),
        "passed_count": len(passed_list),
        "top3": top3,
        "all_candidates": evaluated,
        "wide_ok": False,
        "wide_triggered": False,
        "k_wide": 0,
        "wide_tags": "",
        "wide_block_reason": "",
        "wide_top3": [],
        "wide_candidates": [],
        "cf_gap": 0.0,
        "edge_label": "",
        "elapsed_sec": round(time.time() - t_start, 3),
    }


def format_fangong_report(
    res: dict[str, Any],
    v22_occupied: bool = False,
    occupying_desc: str = "",
) -> str:
    idx = res["index_stats"]
    lines = [
        "=== [7] 第五梯队空仓策略《反攻》(s_fangong | V23.1 M4_PureTape_Integer+S_Fangong_Theme Top 3 等权篮子) ===",
        f"  信号日 T0={res['t0_date']} -> 目标买日={res['buy_date']} | 模式={res['mode']} | 耗时={res['elapsed_sec']:.2f}s",
        (
            f"  昨日指数实测：创业板指 {idx['chinext_cc_ret']*100:+.2f}% | "
            f"沪深300 {idx['csi300_cc_ret']*100:+.2f}% | 中证1000 {idx['csi1000_cc_ret']*100:+.2f}% | "
            f"全A普涨度 {idx['up_ratio']*100:.2f}% | "
            f"T0前深跌(等权/沪深300) {idx['pre_ew_dd60']*100:+.2f}% / {idx['pre_c3_dd60']*100:+.2f}%"
        ),
    ]
    if not res["triggered"]:
        edge_s = f" | {res['edge_label']}" if res.get("edge_label") else ""
        blk_s = f" | [{res['wide_block_reason']}]" if res.get("wide_block_reason") else ""
        lines.append(f"  触发结论：triggered=False（未触发）| 原因：{res['trigger_reason']}{edge_s}{blk_s}")
        if res.get("wide_ok"):
            lines.append(f"  🟡【S6.0 观察标签（原宽口径已退役，{res['wide_tags']}）】：")
            for p in (res.get("wide_top3") or []):
                gap_s = f"{p['gap_t1']*100:+.2f}%" if p["gap_t1"] is not None else "待09:25"
                px_s = f"今开{p['open_px']:.2f}(限价{p['limit_px']:.2f})" if p["open_px"] > 0 else f"昨收{p['pre_close']:.2f}"
                lines.append(
                    f"    [宽Top {p['rank']} · 权重{p['weight_pct']:.1f}%] {p['code']} {p['name']} ({p['sw2']}) | "
                    f"M4+题={p['score']:.4f}({p['int_score']}分) | {px_s} 竞价{gap_s} | T0={p['r1_t0']*100:+.2f}% dd60={p['dd60_pre']*100:.1f}%"
                )
            if not res.get("wide_top3"):
                lines.append("    宽口径触发日内无满足 M4 硬门禁的 20cm 标的")
        return "\n".join(lines)

    if v22_occupied:
        lines.append(f"  触发结论：triggered=True 但让路空仓（前 6 策略已有占槽/条件单：{occupying_desc}）")
    elif res["mode"] == "premarket":
        lines.append("  触发结论：triggered=True（盘前预备：待明日 09:25 确认 1 至 6 策略彻底空仓且无条件单占槽，且竞价落入 [-3%, +6%) 后激活买入）")
    else:
        lines.append(f"  触发结论：triggered=True ✅【Top 3 等权篮子激活】(硬门通过 {res['passed_count']}/{res['pool_count']} 只)")

    lines.append("  执行铁律：仅当前 6 策略彻底空仓且无盘中条件单占槽时 09:30 开盘等权买入；次日起前 6 策略出票立刻 09:25 让路清仓，否则最晚持有 5 个交易日 15:00 收盘卖。")
    for p in res["top3"]:
        gap_s = f"{p['gap_t1']*100:+.2f}%" if p["gap_t1"] is not None else "待09:25"
        px_s = f"今开{p['open_px']:.2f}(限价{p['limit_px']:.2f})" if p["open_px"] > 0 else f"昨收{p['pre_close']:.2f}"
        thm_s = f" 题材={p.get('s_fangong_theme', 0):+d}" + (f"({'/'.join(p.get('s_fangong_reasons') or [])})" if p.get("s_fangong_reasons") else "")
        lines.append(
            f"  [Top {p['rank']} · 权重{p['weight_pct']:.1f}%] {p['code']} {p['name']} ({p['sw2']}) | "
            f"M4+题={p['score']:.4f}({p['int_score']}分: M4={p.get('m4_base_int_score', p['int_score'])}{thm_s} [p1={p['p1_washout']:+d} p2={p['p2_thrust']:+d} p3={p['p3_sector']:+d} p6={p['p6_gap_fmv']:+d}]) | "
            f"{px_s} 竞价{gap_s} | T0={p['r1_t0']*100:+.2f}% dd60={p['dd60_pre']*100:.1f}% 量比={p['amt_ratio20_t0']:.2f}x"
        )
    if not res["top3"]:
        lines.append("  今日无满足 M4 硬门禁的 20cm 标的")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="V25.0 第 7 策略《反攻》(s_fangong) M4_PureTape_Integer 实盘选股引擎")
    ap.add_argument("--asof", type=str, default=None, help="历史回放目标买日 YYYY-MM-DD（如 2026-11-30）")
    ap.add_argument("--premarket", action="store_true", help="盘前推演模式")
    ap.add_argument("--mock-open", type=str, default="", help="模拟竞价涨幅，如 '300085=0.022'")
    ap.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = ap.parse_args()

    mock_map: dict[str, float] = {}
    if args.mock_open:
        for pair in args.mock_open.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                mock_map[k.strip().zfill(6)] = float(v.strip())

    res = evaluate_fangong_today(
        asof=args.asof,
        premarket=args.premarket,
        mock_open=mock_map or None,
    )
    if args.json:
        out_obj = {k: v for k, v in res.items() if k != "all_candidates"}
        out_obj["candidate_count"] = len(res.get("all_candidates", []))
        print(json.dumps(out_obj, ensure_ascii=False, indent=2))
    else:
        print(format_fangong_report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())

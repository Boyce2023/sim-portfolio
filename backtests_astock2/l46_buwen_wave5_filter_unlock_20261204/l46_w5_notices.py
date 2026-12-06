#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w5_notices.py — Strictly PIT CNINFO & Reg-Tox notice decomposition for Wave 5 (Module 5A)."""
from __future__ import annotations

import re
import sqlite3
import numpy as np
import pandas as pd

from l46_w5_common import DATA_DIR

TOX_STRICT_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")
RE_FATAL = re.compile(r"立案调查|收到立案|立案|退市风险|违法违规|行政处罚|造假|虚增")
RE_RED = re.compile(r"减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持")
RE_ALERT = re.compile(r"股票交易风险提示|交易风险提示|严重异常波动")
RE_HARD_P = re.compile(r"立案|行政处罚|退市|违法违规|造假|虚增|警示函|责令改正|预亏|业绩快报修正|业绩预告修正|下修|问询函")


def _build_ev_ti(sub: pd.DataFrame, cal: np.ndarray) -> dict[str, np.ndarray]:
    T = len(cal)
    out: dict[str, np.ndarray] = {}
    for c6, g in sub.groupby("code6", sort=False):
        ix = np.searchsorted(cal, g["eff_dt"].to_numpy(), side="left")
        ix = ix[ix < T]
        if len(ix):
            out[c6] = np.sort(ix.astype(np.int32))
    return out


def _flag_90d(ev_map: dict[str, np.ndarray], work_idx: np.ndarray, c6_all: np.ndarray, ti_all: np.ndarray, T: int) -> np.ndarray:
    res = np.zeros(len(c6_all), dtype=bool)
    t1_ti = np.minimum(ti_all + 1, T - 1)
    for ri in work_idx:
        ev = ev_map.get(c6_all[ri])
        if ev is not None:
            tq = int(t1_ti[ri])
            if np.searchsorted(ev, tq, side="right") > np.searchsorted(ev, tq - 89, side="left"):
                res[ri] = True
    return res


def load_pit_notice_flags(
    cal: np.ndarray, work_idx: np.ndarray, target_c6: set[str], c6_all: np.ndarray, ti_all: np.ndarray, cutoff: str,
) -> dict[str, np.ndarray]:
    """Decompose tox_90d_t1_0925 strictly <= cutoff into fatal, hard_p, reduction, and risk alert."""
    T = len(cal)
    con = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    tdf = pd.read_sql_query(
        "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE trade_date_avail <= ? "
        "AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')",
        con, params=(cutoff,),
    )
    con.close()
    tdf["code6"] = tdf["sec_code"].astype(str).str[:6].str.zfill(6)
    tdf = tdf[tdf["code6"].isin(target_c6) & tdf["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
    tdf["pub_dt"] = tdf["pub_datetime_cst"].astype(str).str[:10]
    tdf["pub_hm"] = tdf["pub_datetime_cst"].astype(str).str[11:16]
    tdf["eff_dt"] = np.where(tdf["pub_hm"] <= "09:25", tdf["pub_dt"], pd.to_datetime(tdf["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    tdf = tdf[tdf["eff_dt"] <= cutoff].copy()
    tdf["is_fatal"] = tdf["title"].astype(str).str.contains(RE_FATAL)
    tdf["is_red"] = tdf["title"].astype(str).str.contains(RE_RED) & (~tdf["is_fatal"])
    tdf["is_alert"] = tdf["title"].astype(str).str.contains(RE_ALERT) & (~tdf["is_fatal"]) & (~tdf["is_red"])

    p5y = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet")
    p16 = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_2016_2020.parquet")
    pall = pd.concat([p16[["sec_code", "pub_datetime_cst", "title"]], p5y[["sec_code", "pub_datetime_cst", "title"]]], ignore_index=True)
    pall["code6"] = pall["sec_code"].astype(str).str[:6].str.zfill(6)
    pall = pall[(pall["pub_datetime_cst"].astype(str).str[:10] <= cutoff) & pall["code6"].isin(target_c6)].copy()
    pall["pub_dt"] = pall["pub_datetime_cst"].astype(str).str[:10]
    pall["pub_hm"] = pall["pub_datetime_cst"].astype(str).str[11:16]
    pall["eff_dt"] = np.where(pall["pub_hm"] <= "09:25", pall["pub_dt"], pd.to_datetime(pall["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    pall = pall[pall["eff_dt"] <= cutoff].copy()
    pall["is_hard_p"] = pall["title"].astype(str).str.contains(RE_HARD_P)

    return {
        "has_fatal": _flag_90d(_build_ev_ti(tdf[tdf["is_fatal"]], cal), work_idx, c6_all, ti_all, T),
        "has_red": _flag_90d(_build_ev_ti(tdf[tdf["is_red"]], cal), work_idx, c6_all, ti_all, T),
        "has_alert": _flag_90d(_build_ev_ti(tdf[tdf["is_alert"]], cal), work_idx, c6_all, ti_all, T),
        "has_hard_p": _flag_90d(_build_ev_ti(pall[pall["is_hard_p"]], cal), work_idx, c6_all, ti_all, T),
    }

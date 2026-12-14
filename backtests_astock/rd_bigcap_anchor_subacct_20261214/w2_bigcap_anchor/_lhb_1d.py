#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lhb_1d.py — Strict pure 1-day LHB loader and seat classifier (excludes all 3-day/multi-day lists)."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

LHB_B = "sim-portfolio/backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_S = "sim-portfolio/backtest/2026-10-20-lhasa/lhb_sell.parquet"

CAT_NAMES = {
    "自然人", "中小投资者", "其他自然人", "机构投资者",
    "深股通投资者", "沪股通投资者", "机构", "沪股通", "深股通", "投资者分类",
}
BAD_EXP_RE = re.compile(
    r"(?:连续|三个交易日|3个交易日|三日|异常期间|严重异常|退市|可转债|北交所|10个交易日|十个交易日|30日|三十日|精选层)"
)
RE_LASA = re.compile(r"(?:拉萨|山南|昌都|东方财富)")
RE_INST = re.compile(r"机构专用")
RE_NORTH = re.compile(r"(?:沪股通|深股通)")
RE_QUANT = re.compile(
    r"(?:量化|华鑫.*上海分公司|国际金融.*上海分公司|中金.*上海分公司|中信.*上海分公司|"
    r"高盛|瑞银|开源.*西安西大街|国泰君安.*总部|国泰海通.*总部|摩根大通)"
)
FAMOUS_CODES = {
    "10026937", "10025080", "10025054", "10454270", "10657404", "10045035",
    "10024604", "10023415", "10456710", "10000213448", "10453418", "10477800",
    "10063083", "10000147202", "10147201", "10361413", "10119151",
    "10030463", "10318896", "10526806", "10026729", "10000526027",
    "10025390", "10046704", "10000526029", "10102873",
}


def load_pure_1d_lhb(min_date: str = "2021-07-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (daily_agg_df, seat_level_df) strictly from pure 1-day LHB records."""
    cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"]
    lb = pd.read_parquet(LHB_B, columns=cols)
    ls = pd.read_parquet(LHB_S, columns=cols)
    raw = pd.concat([lb, ls], ignore_index=True)
    raw["date"] = raw["TRADE_DATE"].astype(str).str[:10]
    raw = raw[raw["date"] >= min_date].copy()
    raw["code6"] = raw["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    raw["dept_code"] = raw["OPERATEDEPT_CODE"].astype(str).str.strip()
    raw["dept_name"] = raw["OPERATEDEPT_NAME"].astype(str).str.strip()
    raw["exp"] = raw["EXPLANATION"].astype(str)

    raw = raw[~raw["exp"].str.contains(BAD_EXP_RE, na=False)].copy()
    raw = raw[~raw["dept_name"].isin(CAT_NAMES)].copy()
    for c in ("BUY", "SELL", "NET"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0.0) / 1e8

    raw["abs_net"] = raw["NET"].abs()
    raw = raw.sort_values(["date", "code6", "dept_code", "BUY", "abs_net"], ascending=[True, True, True, False, False])
    canon = raw.drop_duplicates(subset=["date", "code6", "dept_code"], keep="first").copy()

    dn = canon["dept_name"]
    is_lasa = dn.str.contains(RE_LASA, na=False) & (~dn.str.contains("东亚", na=False))
    is_inst = (~is_lasa) & (dn.str.contains(RE_INST, na=False) | (canon["dept_code"] == "0"))
    is_north = (~is_lasa) & (~is_inst) & dn.str.contains(RE_NORTH, na=False)
    is_quant = (~is_lasa) & (~is_inst) & (~is_north) & dn.str.contains(RE_QUANT, na=False)
    is_youzi = (~is_lasa) & (~is_inst) & (~is_north) & (~is_quant)

    canon["bucket"] = np.select(
        [is_lasa, is_inst, is_north, is_quant, is_youzi],
        ["LASA", "INST", "NORTH", "QUANT", "YOUZI"],
        default="OTHER",
    )
    canon["is_famous"] = is_youzi & canon["dept_code"].isin(FAMOUS_CODES)
    canon["is_zyd"] = is_youzi & (canon["dept_code"] == "10026937")
    return _aggregate_daily(canon), canon


def _aggregate_daily(c: pd.DataFrame) -> pd.DataFrame:
    c = c.copy()
    c["yz_pos_net"] = np.where((c["bucket"] == "YOUZI") & (c["NET"] > 0), c["NET"], 0.0)
    c["yz_net"] = np.where(c["bucket"] == "YOUZI", c["NET"], 0.0)
    c["yz_buy"] = np.where(c["bucket"] == "YOUZI", c["BUY"], 0.0)
    c["yz_sell"] = np.where(c["bucket"] == "YOUZI", c["SELL"], 0.0)
    c["yz_neg_sell"] = np.where((c["bucket"] == "YOUZI") & (c["NET"] < 0), -c["NET"], 0.0)
    c["yz_50m"] = ((c["bucket"] == "YOUZI") & (c["NET"] >= 0.50)).astype(np.int16)
    c["yz_80m"] = ((c["bucket"] == "YOUZI") & (c["NET"] >= 0.80)).astype(np.int16)
    c["yz_1y"] = ((c["bucket"] == "YOUZI") & (c["NET"] >= 1.00)).astype(np.int16)
    c["q_net"] = np.where(c["bucket"] == "QUANT", c["NET"], 0.0)
    c["q_buy"] = np.where(c["bucket"] == "QUANT", c["BUY"], 0.0)
    c["n_net"] = np.where(c["bucket"] == "NORTH", c["NET"], 0.0)
    c["n_buy"] = np.where(c["bucket"] == "NORTH", c["BUY"], 0.0)
    c["i_net"] = np.where(c["bucket"] == "INST", c["NET"], 0.0)
    c["i_buy"] = np.where(c["bucket"] == "INST", c["BUY"], 0.0)
    c["l_buy"] = np.where(c["bucket"] == "LASA", c["BUY"], 0.0)
    c["fam_net"] = np.where(c["is_famous"], c["NET"], 0.0)
    c["zyd_net"] = np.where(c["is_zyd"], c["NET"], 0.0)

    agg = c.groupby(["date", "code6"], as_index=False).agg(
        lhb1d_yz_max_net_yi=("yz_pos_net", "max"),
        lhb1d_yz_max_buy_yi=("yz_buy", "max"),
        lhb1d_yz_pos_net_yi=("yz_pos_net", "sum"),
        lhb1d_yz_net_yi=("yz_net", "sum"),
        lhb1d_yz_buy_yi=("yz_buy", "sum"),
        lhb1d_yz_sell_yi=("yz_sell", "sum"),
        lhb1d_yz_max_sell_yi=("yz_neg_sell", "max"),
        lhb1d_yz_cnt_50m=("yz_50m", "sum"),
        lhb1d_yz_cnt_80m=("yz_80m", "sum"),
        lhb1d_yz_cnt_1y=("yz_1y", "sum"),
        lhb1d_quant_net_yi=("q_net", "sum"),
        lhb1d_quant_max_net_yi=("q_net", "max"),
        lhb1d_quant_buy_yi=("q_buy", "sum"),
        lhb1d_north_net_yi=("n_net", "sum"),
        lhb1d_north_buy_yi=("n_buy", "sum"),
        lhb1d_inst_net_yi=("i_net", "sum"),
        lhb1d_inst_buy_yi=("i_buy", "sum"),
        lhb1d_lasa_buy_yi=("l_buy", "sum"),
        lhb1d_total_buy_yi=("BUY", "sum"),
        lhb1d_famous_net_yi=("fam_net", "sum"),
        lhb1d_zyd_net_yi=("zyd_net", "sum"),
    )
    agg["lhb1d_listed"] = True
    return agg

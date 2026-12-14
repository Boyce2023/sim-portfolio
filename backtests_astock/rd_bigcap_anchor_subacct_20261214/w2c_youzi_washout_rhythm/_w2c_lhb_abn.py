#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2c_lhb_abn.py — Strict 1-day LHB anchor & 4-index abnormality space calculator for Track 2C."""
from __future__ import annotations

import os, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

W2C_DIR = Path(__file__).resolve().parent
if str(W2C_DIR) not in sys.path:
    sys.path.insert(0, str(W2C_DIR))
import _w2c_common as w2c  # noqa: E402

FAMOUS_YZ_CODES = {
    "10026937", "10025080", "10030463", "10437429", "10561512", "10453418", "10318896",
}
LASA_CODES = {"10472087", "10484371", "10678762"}


def build_1d_lhb_features(target_codes: set[str], cal: list[str]) -> pd.DataFrame:
    """Load strictly 1-day LHB (is_three==0), dedup (date, stock_code, dept_code), compute T-day lasa% & yz anchor."""
    df = pq.read_table(
        w2c.LHB_PQ,
        columns=["date", "stock_code", "dept_code", "dept_name", "BUY", "SELL", "NET", "EXPLANATION", "is_three"],
        filters=[("is_three", "=", 0), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["stock_code"].astype(str).str.zfill(6)
    df = df[df["code6"].isin(target_codes)].copy()
    exp = df["EXPLANATION"].astype(str)
    bad = exp.str.contains("连续|三个交易日|三日|累计|异常期间|退市|精选层|可转债", regex=True, na=False)
    df = df[~bad].copy()
    df["dept_code"] = df["dept_code"].astype(str)
    df = df.drop_duplicates(["date", "code6", "dept_code"], keep="first")

    dn = df["dept_name"].astype(str)
    is_lasa = df["dept_code"].isin(LASA_CODES) | dn.str.contains("拉萨|东方财富证券", regex=True, na=False)
    is_inst = dn.str.contains("机构专用|沪股通专用|深股通专用|港股通", regex=True, na=False)
    is_yz = (~is_lasa) & (~is_inst)
    df["lasa_buy"] = np.where(is_lasa, df["BUY"].fillna(0.0), 0.0)
    df["tot_buy"] = df["BUY"].fillna(0.0)
    df["yz_net"] = np.where(is_yz, df["NET"].fillna(0.0), 0.0)
    df["famous_yz_net"] = np.where(df["dept_code"].isin(FAMOUS_YZ_CODES), df["NET"].fillna(0.0), 0.0)

    daily = df.groupby(["date", "code6"], as_index=False).agg(
        lhb_lasa_buy=("lasa_buy", "sum"),
        lhb_tot_buy=("tot_buy", "sum"),
        lhb_yz_net_w=("yz_net", "sum"),
        lhb_famous_net_w=("famous_yz_net", "sum"),
    )
    daily["lhb_1d_lasa_pct"] = np.where(daily["lhb_tot_buy"] > 0, daily["lhb_lasa_buy"] / daily["lhb_tot_buy"] * 100.0, 0.0)
    daily["lhb_1d_yz_net_yi"] = daily["lhb_yz_net_w"] / 1e8
    daily["lhb_1d_famous_yi"] = daily["lhb_famous_net_w"] / 1e8
    daily["is_yz_anchor_30m"] = (daily["lhb_1d_yz_net_yi"] >= 0.30) | (daily["lhb_1d_famous_yi"] >= 0.30)
    return daily[["date", "code6", "lhb_1d_lasa_pct", "lhb_1d_yz_net_yi", "is_yz_anchor_30m"]]

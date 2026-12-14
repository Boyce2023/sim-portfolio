#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_duli20_extract.py — Clean 2021-2026 s_duli_20cm extractor with configurable mkt1t_norm & exit trees."""
from __future__ import annotations

import json, math, sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

TRACK3 = Path(__file__).resolve().parent.parent
if str(TRACK3) not in sys.path:
    sys.path.insert(0, str(TRACK3))
import _lib_core as lc  # noqa: E402
import _lib_eval as le  # noqa: E402
sys.path.insert(0, str(lc.SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"))
import dual_core_temp_radar as dctr  # noqa: E402


def load_lhb_1d_5y(asof_date: str) -> dict[tuple[str, str], tuple[float, int]]:
    cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"]
    flt = (ds.field("TRADE_DATE") >= "2021-01-01") & (ds.field("TRADE_DATE") <= f"{asof_date} 99")
    frames = []
    for p in (dctr.LHB_BUY_PQ, dctr.LHB_SELL_PQ):
        if p.exists():
            t = ds.dataset(p, format="parquet").scanner(columns=cols, filter=flt).to_table()
            if t.num_rows > 0:
                frames.append(t.to_pandas())
    lhb = pd.concat(frames, ignore_index=True)
    lhb["date_str"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["date_str"] <= asof_date].copy()
    lhb["code6"] = lhb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lhb["dept_name"] = lhb["OPERATEDEPT_NAME"].astype(str).str.strip()
    lhb["exp_str"] = lhb["EXPLANATION"].astype(str)
    lhb = lhb[~lhb["dept_name"].isin(dctr.CAT_NAMES) & (~lhb["exp_str"].str.contains("严重异常期间", na=False))].copy()
    for c in ("BUY", "SELL", "NET"):
        lhb[c] = pd.to_numeric(lhb[c], errors="coerce").fillna(0.0)
    lhb = lhb.drop_duplicates(subset=["date_str", "code6", "TRADE_ID", "dept_name", "BUY", "SELL"])
    sub_1d = lhb[~lhb["exp_str"].str.contains("连续|三个交易日|3个交易日", na=False)].copy()
    is_inst = sub_1d["dept_name"].str.contains(dctr.RE_INST, na=False).to_numpy(bool)
    nv = sub_1d["NET"].to_numpy(float)
    sub_1d["inst_net_yi"] = np.where(is_inst, nv, 0.0) / 1e8
    sub_1d["inst_neg_cnt"] = (is_inst & (nv < 0)).astype(np.int32)
    per_tid = sub_1d.groupby(["date_str", "code6", "TRADE_ID"], as_index=False).agg(inst_net=("inst_net_yi", "sum"), n_inst_neg=("inst_neg_cnt", "sum"))
    best = per_tid.sort_values(["date_str", "code6", "inst_net", "TRADE_ID"], ascending=[True, True, False, True]).groupby(["date_str", "code6"], as_index=False).first()
    return {(r.date_str, r.code6): (float(r.inst_net), int(r.n_inst_neg)) for r in best.itertuples(index=False)}


def compute_l6b_switch(df: pd.DataFrame) -> pd.Series:
    """Exact L6b SymDualEQ causal switch on buy_date."""
    if df.empty:
        return pd.Series(dtype=bool)
    by_day = df.groupby("buy_date", sort=True).agg(
        exit_date=("exit_date", "max"),
        net030=("gross_ret", lambda s: round(float(((1.0 + s) * 0.997 - 1.0).mean() * 100.0), 2)),
    ).reset_index()
    is_off, hist, sw = False, [], {}
    for r in by_day.itertuples(index=False):
        bd = str(r.buy_date)
        settled = sorted([x for x in hist if x[0] < bd], key=lambda x: x[0])
        if not is_off:
            if len(settled) >= 3 and sum(1 for x in settled[-3:] if x[1] > 0) <= 1 and float(np.mean([x[1] for x in settled[-3:]])) < 0:
                is_off = True
            if len(settled) >= 2 and settled[-1][1] < -3.0 and settled[-2][1] < -3.0:
                is_off = True
        else:
            if len(settled) >= 1 and settled[-1][1] > 3.0:
                is_off = False
            elif len(settled) >= 2 and float(np.mean([settled[-1][1], settled[-2][1]])) > 1.0:
                is_off = False
        sw[bd] = not is_off
        hist.append((str(r.exit_date), float(r.net030)))
    return df["buy_date"].map(lambda d: sw.get(d, True))

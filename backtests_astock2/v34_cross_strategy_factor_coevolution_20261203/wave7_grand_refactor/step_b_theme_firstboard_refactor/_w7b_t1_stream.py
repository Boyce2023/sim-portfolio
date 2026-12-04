#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7b_t1_stream.py — Subproc 1b: low-RSS Table 1 candidate row-group join."""
from __future__ import annotations

import gc
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from _w7b_common import STOCK_PQ, rss_mb

assert "yfinance" not in sys.modules, "D12 VIOLATION"

T1_KEEP_COLS = [
    "date", "code6", "name", "mkt", "listed_days", "open", "high", "low", "close", "pre_close",
    "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "float_mv_yi", "lock_top10_pct",
    "real_free_mcap_yi", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high",
    "dist_ma5", "dist_ma20", "dist_ma60", "turn_20d_mean", "amt_20d_mean", "is_yizi",
    "zt_cnt_20d", "zt_cnt_60d", "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lhb_listed",
    "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi",
    "lhb_lasa_buy_pct", "lhb_north_net_yi", "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi",
    "rz_amt_share", "reg_risk_10d", "reg_letter_10d", "zdjk_active",
    "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
]


def run_subproc1b_t1(cand_df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    cand_df = cand_df.copy()
    cand_df["_row_id"] = np.arange(len(cand_df), dtype=np.int32)
    pairs_set = set(zip(cand_df["sig_date"].astype(str), cand_df["code6"].astype(str)))
    dt_pa = pa.array(sorted(cand_df["sig_date"].astype(str).unique()))
    cd_pa = pa.array(sorted(cand_df["code6"].astype(str).unique()))

    pf = pq.ParquetFile(STOCK_PQ)
    chunks = []
    for rg_i in range(pf.num_row_groups):
        rg_k = pf.read_row_group(rg_i, columns=["date", "code6"])
        m_rg = pc.and_(
            pc.less_equal(rg_k.column(0), cutoff),
            pc.and_(pc.is_in(rg_k.column(0), value_set=dt_pa), pc.is_in(rg_k.column(1), value_set=cd_pa)),
        )
        idx = np.flatnonzero(m_rg.to_numpy(zero_copy_only=False))
        if len(idx) == 0:
            del rg_k, m_rg
            continue
        d_sub = rg_k.column(0).take(idx).to_pylist()
        c_sub = rg_k.column(1).take(idx).to_pylist()
        del rg_k, m_rg
        keep_pos = [idx[k] for k, (d, c) in enumerate(zip(d_sub, c_sub)) if (d, c) in pairs_set]
        if not keep_pos:
            continue
        rg_v = pf.read_row_group(rg_i, columns=T1_KEEP_COLS).take(keep_pos)
        chunks.append(rg_v.to_pandas())
        del rg_v
        pa.default_memory_pool().release_unused()

    t1_sub = pd.concat(chunks, ignore_index=True).drop_duplicates(["date", "code6"], keep="first")
    del chunks
    gc.collect()

    cand_df = cand_df.merge(t1_sub.rename(columns={"date": "sig_date"}), on=["sig_date", "code6"], how="left")
    cand_df = cand_df.sort_values("_row_id").drop(columns=["_row_id"]).reset_index(drop=True)
    cand_df["is_20cm"] = (cand_df["mkt"] == "20cm").astype(np.int8)
    cand_df["ret_2d"] = ((1.0 + cand_df["ret"]) * (1.0 + cand_df["prev_ret"]) - 1.0).astype(np.float32)
    cand_df["ret_3d"] = ((1.0 + cand_df["ret_2d"]) * (1.0 + cand_df["prev2_ret"]) - 1.0).astype(np.float32)
    for k, cn in [("ret_5d", "ret_5d_ex_t0"), ("ret_10d", "ret_10d_ex_t0"), ("ret_20d", "ret_20d_ex_t0"), ("ret_60d", "ret_60d_ex_t0")]:
        cand_df[cn] = ((1.0 + cand_df[k]) / np.maximum(1.0 + cand_df["ret"], 0.1) - 1.0).astype(np.float32)
    cand_df["t1_op_vs_ma5"] = ((1.0 + cand_df["dist_ma5"]) * (1.0 + cand_df["t1_op_ret"].fillna(0.0)) - 1.0).astype(np.float32)
    cand_df["vol_contraction_3v20"] = (cand_df["amt_3d_mean"] / np.maximum(cand_df["amt_20d_mean"], 0.05)).astype(np.float32)
    cand_df["amt_ratio_20d"] = (cand_df["amt_yi"] / np.maximum(cand_df["amt_20d_mean"], 0.05)).astype(np.float32)
    cand_df["amt_ratio_1d"] = (cand_df["amt_yi"] / np.maximum(cand_df["prev_amt_yi"], 0.05)).astype(np.float32)
    cand_df["shrink_before_zt"] = (cand_df["prev_amt_yi"] / np.maximum(cand_df["amt_20d_mean"], 0.05)).astype(np.float32)
    cand_df["turn_ratio_20d"] = (cand_df["turn_pct"] / np.maximum(cand_df["turn_20d_mean"], 0.1)).astype(np.float32)
    cand_df["real_turn_pct"] = (cand_df["turn_pct"] / np.maximum(1.0 - cand_df["lock_top10_pct"].fillna(0.0) / 100.0, 0.1)).astype(np.float32)
    cand_df["real_turn_20d"] = (cand_df["turn_20d_mean"] / np.maximum(1.0 - cand_df["lock_top10_pct"].fillna(0.0) / 100.0, 0.1)).astype(np.float32)
    cand_df["t0_amp_pct"] = ((cand_df["high"] - cand_df["low"]) / np.maximum(cand_df["pre_close"], 1e-4)).astype(np.float32)
    cand_df["t0_lower_shadow_pct"] = ((np.minimum(cand_df["open"], cand_df["close"]) - cand_df["low"]) / np.maximum(cand_df["pre_close"], 1e-4)).astype(np.float32)
    cand_df["t0_upper_shadow_pct"] = ((cand_df["high"] - np.maximum(cand_df["open"], cand_df["close"])) / np.maximum(cand_df["pre_close"], 1e-4)).astype(np.float32)

    print(f"  [Subproc1b {cutoff}] rows={len(cand_df):,} RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1500.0, f"RSS > 1500 MB: {rss_mb()}"
    return cand_df

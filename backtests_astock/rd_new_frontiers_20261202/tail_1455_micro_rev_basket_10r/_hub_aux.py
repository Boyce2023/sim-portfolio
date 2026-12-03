#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Strictly PIT auxiliary panel builders: SW2, Margin, Fundamentals, Preannounce, Tox/CNINFO, Flash, LHB/Youzi, KPL."""
from __future__ import annotations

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
WORK_DIR = SIM / "backtests_astock/rd_new_frontiers_20261202/tail_1455_micro_rev_basket_10r"
CACHE_DIR = WORK_DIR / "_cache"

W2B_DIR = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
MARGIN_PARQ = DATA / "a_margin_pit_2015_2026.parquet"
FUND_PARQ = DATA / "a_fundamentals_pit_2015_2026.parquet"
PRE_PARQ = DATA / "a_earnings_preannounce_pit_2015_2026.parquet"
CONCEPT_PARQ = DATA / "a_concept_business_pit.parquet"
CNINFO_DB = DATA / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA / "pit_reg_tox_notices_5y_complete.parquet"
FLASH_HEAT_PARQ = DATA / "pit_flash_ir_industry_heat_2021_2026.parquet"
FLASH_REG_PARQ = DATA / "pit_flash_ir_regime_daily_2021_2026.parquet"
THS_YOUZI_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/ths_pit_youzi_5y.parquet"
CLEAN_LHB_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/clean_lhb_5y.parquet"
KPL_JSONL = DATA / "kpl_plates_2018_2026_merged.jsonl"

TOX_STRICT_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|终止上市|ST警示)")
REG_INC = ("监管函", "关注函", "通报批评", "公开谴责", "立案")
REG_EXC = ("回复", "取消", "撤销", "解除", "不予")
RE_LHASA = re.compile(r"(?:拉萨|东方财富证券.*拉萨)")
RE_INST = re.compile(r"机构专用")
RE_QUANT = re.compile(r"(?:华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|开源.*西安西大街|国泰(?:君安|海通).*总部|摩根大通|量化)")
RE_YOUZI = re.compile(r"(?:章盟主|方新侠|作手新一|炒股养家|宁波桑田路|赵老哥|欢乐海岸|宁波和源路|上海溧阳路|杭州帮|古北路|交易猿|佛山|益田路|成都|上塘路|新生代|呼家楼|六一中路|消闲派)")
LHB_CAT_NAMES = {"自然人", "中小投资者", "其他自然人", "机构投资者", "深股通投资者", "机构", "沪股通", "投资者分类"}
KPL_META_EXCLUDE = {"其他", "新股与次新股", "次新股", "ST板块", "公告", "复牌", ""}


def build_sw2_and_flash(d: dict[str, Any], max_date: str) -> dict[str, Any]:
    T, N, dates, d2i, t2j = d["T"], d["N"], d["dates"], d["d2i"], d["t2j"]
    w2b_dates = np.load(W2B_DIR / "dates.npy", allow_pickle=True).astype(str)
    w2b_tickers = np.load(W2B_DIR / "tickers.npy", allow_pickle=True).astype(str)
    w2b_sw2 = np.load(W2B_DIR / "sw_l2.npy")
    sw_vocab = json.loads((W2B_DIR / "sw_vocab.json").read_text(encoding="utf-8"))
    sw2_names, unk2 = sw_vocab["sw2"], int(sw_vocab["unk2"])
    S = len(sw2_names)

    sw2 = np.full((T, N), unk2, dtype=np.int16)
    w_d_idx = np.array([d2i.get(str(x), -1) if str(x) <= max_date else -1 for x in w2b_dates], dtype=np.int32)
    w_t_idx = np.array([t2j.get(str(x), -1) for x in w2b_tickers], dtype=np.int32)
    vd, vt = w_d_idx >= 0, w_t_idx >= 0
    sw2[np.ix_(w_d_idx[vd], w_t_idx[vt])] = w2b_sw2[np.ix_(vd, vt)]
    last_w = max([int(i) for i in w_d_idx if i >= 0], default=-1)
    if 0 <= last_w < T - 1:
        sw2[last_w + 1 :] = sw2[last_w]

    non_st = d["has_trade"] & (~d["is_st"]) & (d["days_listed"] >= 6) & np.isfinite(d["ret1"])
    r1 = np.where(non_st, d["ret1"].astype(np.float64), 0.0)
    sw2_ew = np.zeros((T, S), dtype=np.float32)
    sw2_up = np.zeros((T, S), dtype=np.float32)
    sw2_disp = np.zeros((T, S), dtype=np.float32)
    sw2_zt = np.zeros((T, S), dtype=np.float32)
    sw2_n = np.zeros((T, S), dtype=np.int32)
    for s in range(S):
        if s == unk2:
            continue
        m = non_st & (sw2 == s)
        cnt = np.sum(m, axis=1)
        sw2_n[:, s] = cnt
        denom = np.maximum(cnt, 1)
        ew_s = np.sum(np.where(m, r1, 0.0), axis=1, dtype=np.float64) / denom
        sw2_ew[:, s] = np.where(cnt > 0, ew_s, 0.0)
        sw2_up[:, s] = np.where(cnt > 0, np.sum(m & (d["ret1"] > 0), axis=1) / denom, 0.5)
        sw2_zt[:, s] = np.sum(m & d["is_zt"], axis=1)
        sq = np.sum(np.where(m, (r1 - ew_s[:, None]) ** 2, 0.0), axis=1) / denom
        sw2_disp[:, s] = np.where(cnt > 2, np.sqrt(np.maximum(sq, 0.0)), 0.0)

    sw2_idx = np.cumprod(1.0 + sw2_ew.astype(np.float64), axis=0)
    def pct_k(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float32)
        out[k:] = (arr[k:] / np.maximum(arr[:-k], 1e-6) - 1.0).astype(np.float32)
        return out

    sw2_r3, sw2_r5, sw2_r10 = pct_k(sw2_idx, 3), pct_k(sw2_idx, 5), pct_k(sw2_idx, 10)
    sw2_zt5 = pd.DataFrame(sw2_zt).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    sw2_rank_r5 = np.full((T, S), 999, dtype=np.int16)
    for t in range(T):
        idx_s = np.flatnonzero((np.arange(S) != unk2) & (sw2_n[t] >= 3))
        if len(idx_s):
            sw2_rank_r5[t, idx_s[np.argsort(-sw2_r5[t, idx_s], kind="mergesort")]] = np.arange(1, len(idx_s) + 1, dtype=np.int16)

    # Flash industry heat (_t1 strictly PIT!) & Flash regime (_t1 strictly PIT!)
    s2idx = {str(nm): i for i, nm in enumerate(sw2_names)}
    fh_cols = ["trade_date", "theme_layer", "theme_name", "flash_share_5d_t1", "heat_z_60d_t1", "surge_ratio_5d_vs_60d_t1", "ir_surge_z_60d_t1", "flash_x_ir_resonance_t1", "inst_ind_lead_z_t1", "retail_lag_z_t1", "inst_lead_minus_retail_lag_t1", "broker_report_share_z_60d_t1"]
    fh = pd.read_parquet(FLASH_HEAT_PARQ, columns=fh_cols)
    fh = fh[(fh["theme_layer"] == "SW2") & (fh["trade_date"].astype(str).str[:10] <= max_date)].copy()
    fh["ti"] = fh["trade_date"].astype(str).str[:10].map(d2i)
    fh["si"] = fh["theme_name"].astype(str).map(s2idx)
    fh = fh.dropna(subset=["ti", "si"])
    f_ti, f_si = fh["ti"].to_numpy(np.int32), fh["si"].to_numpy(np.int32)
    flash_sw2 = {}
    for c in fh_cols[3:]:
        m = np.full((T, S), np.nan, dtype=np.float32)
        m[f_ti, f_si] = fh[c].to_numpy(dtype=np.float32)
        flash_sw2[c] = m

    fr_cols = ["trade_date", "heat_hhi_5d_t1", "heat_entropy_20d_t1", "top3_jaccard_5d_t1", "top3_20v120_z_t1"]
    fr = pd.read_parquet(FLASH_REG_PARQ, columns=fr_cols)
    fr["td"] = fr["trade_date"].astype(str).str[:10]
    fr = fr[fr["td"] <= max_date].set_index("td").reindex(dates)
    flash_reg = {c: fr[c].to_numpy(dtype=np.float32) for c in fr_cols[1:]}

    return {
        "sw2": sw2, "sw2_names": sw2_names, "unk2": unk2,
        "sw2_n": sw2_n, "sw2_ew": sw2_ew, "sw2_up": sw2_up, "sw2_disp": sw2_disp,
        "sw2_zt": sw2_zt, "sw2_zt5": sw2_zt5, "sw2_r3": sw2_r3, "sw2_r5": sw2_r5, "sw2_r10": sw2_r10,
        "sw2_rank_r5": sw2_rank_r5, "flash_sw2": flash_sw2, "flash_reg": flash_reg,
    }

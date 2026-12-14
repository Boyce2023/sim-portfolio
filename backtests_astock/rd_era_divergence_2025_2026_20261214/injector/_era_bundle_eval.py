#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_era_bundle_eval.py — Final Top-10 independent selection, exact anchor/5d-inst checks, pairwise ortho & 3 bundled packages."""
from __future__ import annotations

import json
import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _era_common import INJ_DIR, apply_regime_switch, normalize_pit_21_24
from _era_engines import ALL_STRATS, StrategyEngine, load_all_engines
from _era_feature_hub import EraFeatureHub
from _era_runner_lib import extract_marginal_trades

# Final curated Top-10 independent era-divergence candidates + Anchor + F061_S2 exact check
TOP_SPECS = [
    # 1. D5 Authenticity x Vol (2to3) — Pure turnover switch winner
    {"rank_id": "E01", "cid": "M15_2to3_kpl_foc_180d", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "miner",
     "source": "auth", "col": "kpl_theme_focus_180d", "mode": "PEN_LOW", "w": -10.0, "label": "2to3 180日题材专注度弱票扣10分"},
    # 2. D5 Authenticity x Vol (L4) — New-catalyst cross-sector beats stale mainop text
    {"rank_id": "E02", "cid": "M12_L4_mainop_rev_pct", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner",
     "source": "auth", "col": "mainop_match_rev_pct", "mode": "REV", "w": -8.0, "label": "L4 老主营文本匹配占比反向扣8分"},
    # 3. D5 Authenticity x Vol (L4) — SW industry static match penalty (even stronger 26 OOS)
    {"rank_id": "E03", "cid": "M07_L4_sw_match_kpl", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner",
     "source": "auth", "col": "sw_match_kpl", "is_bin": True, "mode": "REV", "w": -5.0, "label": "L4 静态申万行业匹配反向扣5分"},
    # 4. D3 Margin & Inst (L1) — Heavy sell-side broker coverage penalty (non-T9!)
    {"rank_id": "E04", "cid": "M09_L1_broker_org180", "strategy": "L1", "mechanism": "D3_Margin_Inst", "origin": "miner",
     "source": "auth", "col": "broker_org_cnt_180d", "mode": "REV", "w": -10.0, "label": "L1 180日卖方覆盖家数反向扣10分"},
    # 5. D3 Margin & Inst (3to4) — T-1 Institutional LHB net buy veto
    {"rank_id": "E05", "cid": "M01b_3to4_lhb_1d_inst", "strategy": "3to4_S45", "mechanism": "D3_Margin_Inst", "origin": "both",
     "source": "sfc", "col": "lhb_inst_net_yi", "mode": "VETO_HIGH", "w": 0.0, "label": "3to4 昨日龙虎榜机构净买高位否决"},
    # 6. D4 Mainline Reflexivity (L1) — F013 near-5d abnormal negative feedback penalty
    {"rank_id": "E06", "cid": "M28_L1_F013_abn_eco", "strategy": "L1", "mechanism": "D4_Mainline_Ref", "origin": "miner",
     "source": "plugin", "col": "abn_neg_eco", "is_bin": True, "mode": "REV", "w": -5.0, "label": "L1 F013近5日高标异动负反馈扣5分"},
    # 7. D3 Margin & Inst (2to3) — Zero/low PIT mutual fund holdings penalty
    {"rank_id": "E07", "cid": "M13_2to3_fund_cnt_pit", "strategy": "2to3", "mechanism": "D3_Margin_Inst", "origin": "miner",
     "source": "auth", "col": "fund_cnt_pit", "mode": "PEN_LOW", "w": -5.0, "label": "2to3 零公募持仓弱票扣5分"},
    # 8. D4 Mainline Reflexivity (L4) — Weak sector reflexivity penalty
    {"rank_id": "E08", "cid": "RV_L4_mr_reflex", "strategy": "L4_F061_S45", "mechanism": "D4_Mainline_Ref", "origin": "scanner",
     "source": "mlr", "col": "score_track4_reflex", "mode": "PEN_LOW", "w": -8.0, "label": "L4 板块反身性主线分低分位扣8分"},
    # 9. D2 Capacity & Liquidity (L1) — Mega 20d avg turnover penalty on L1 rebound
    {"rank_id": "E09", "cid": "RV_L1_amt_20d", "strategy": "L1", "mechanism": "D2_Capacity_Liq", "origin": "scanner",
     "source": "sfc", "col": "amt_20d_mean", "mode": "PEN_HIGH", "w": -3.0, "label": "L1 20日均成交额高分位扣3分"},
    # 10. D1 Quant & Chip (L4) — Quant LHB net sell penalty
    {"rank_id": "E10", "cid": "RV_L4_quant_share", "strategy": "L4_F061_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner",
     "source": "sfc", "col": "lhb_quant_net_ratio", "mode": "PEN_LOW", "w": -3.0, "label": "L4 量化席位净卖占比低分位扣3分"},
    # Extra Reference 1: Anchor G14_2to3_auth_nf_pen10 (exact q25 on 2to3 passed-like <=35 & full q25)
    {"rank_id": "ANC", "cid": "ANCHOR_2to3_auth_nf", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "anchor",
     "source": "auth", "col": "auth_tape_nonfin_score", "mode": "PEN_LOW", "w": -10.0, "label": "锚点 2to3 非财务正宗分弱票扣10分"},
    # Extra Reference 2: F061_S2 exact t1_lhb_5d_inst_yi != 0 hard veto on 3to4
    {"rank_id": "REF1", "cid": "M01_3to4_lhb_5d_inst_nz", "strategy": "3to4_S45", "mechanism": "D3_Margin_Inst", "origin": "miner",
     "source": "sfc", "col": "t1_lhb_5d_inst_yi", "mode": "VETO_NZ", "w": 0.0, "label": "旧案 3to4 近5日机构龙虎榜非零否决"},
    # Extra Reference 3: L1 fund_hold_pct_pit high penalty
    {"rank_id": "REF2", "cid": "M29_L1_fund_hold_pit", "strategy": "L1", "mechanism": "D3_Margin_Inst", "origin": "miner",
     "source": "auth", "col": "fund_hold_pct_pit", "mode": "PEN_HIGH", "w": -8.0, "label": "L1 高公募持仓比例高分位扣8分"},
    # Extra Reference 4: 2to3 rev_top1_kpl_corr_20d high penalty
    {"rank_id": "REF3", "cid": "M03_2to3_rev_kpl_c20", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "miner",
     "source": "auth", "col": "rev_top1_kpl_corr_20d", "mode": "PEN_HIGH", "w": -10.0, "label": "2to3 近20日主线强相关拥挤扣10分"},
]


def build_raw_delta_mask(spec: dict[str, Any], eng: StrategyEngine, hub: EraFeatureHub) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, dict[str, float]]:
    v = hub.get_vector(spec["source"], spec["col"], eng.dts_buy, eng.dts_sig, eng.c6s)
    is_bin = bool(spec.get("is_bin", False))
    s_pos, low_tail, qst = normalize_pit_21_24(v, eng.dts_buy, is_bin=is_bin)
    high_tail = (s_pos >= 0.75) if not is_bin else (s_pos > 0.5)
    mode, w = spec["mode"], float(spec["w"])
    if mode == "PEN_LOW":
        return np.where(low_tail, w, 0.0), None, v, qst
    if mode == "PEN_HIGH":
        return np.where(high_tail, w, 0.0), None, v, qst
    if mode == "REV":
        return s_pos * w, None, v, qst
    if mode == "POS":
        return s_pos * w, None, v, qst
    if mode == "VETO_HIGH":
        return np.zeros(eng.n_rows), ~high_tail, v, qst
    if mode == "VETO_NZ":
        nz = np.isfinite(v) & (np.abs(v) > 1e-6)
        return np.zeros(eng.n_rows), ~nz, v, qst
    raise ValueError(f"Unknown mode: {mode}")

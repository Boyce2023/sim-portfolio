#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_build_deliverables_lib.py — Classification, scoring, and deduplication for mined era-divergence candidates."""
from __future__ import annotations

from typing import Any


def classify_dim(factor: str, fid: str) -> str:
    s = f"{factor} {fid}".lower()
    if any(k in s for k in ("lhb", "quant", "lasa", "seal", "reopen", "turn", "amp", "wash", "shadow", "f008", "f016", "f017", "f018", "f022", "f023", "f026", "f039", "f49_chip", "rival_open", "auc_rk")):
        return "D1_量化筹码微结构"
    if any(k in s for k in ("rfm", "mcap", "amt_yi", "amt_20d", "amt_ratio", "mkt_amt", "f001")):
        return "D2_容量流动性上移"
    if any(k in s for k in ("margin", "rz_", "fund_", "broker_", "inst_", "f019", "f037", "f061", "inst5d", "c2_fund")):
        return "D3_两融与机构共振"
    if any(k in s for k in ("kpl_theme", "kpl_distinct", "kpl_market", "kpl_on", "kpl_early", "kpl_is_first", "plate_3b", "base_pool", "f011", "f012", "f013", "f036")):
        return "D4_主线厚度与反身性"
    if any(k in s for k in ("auth", "mainop", "mainbiz", "sw_match", "sw2_purity", "target_kpl", "rev_top1", "tape_", "kpl_ex_corr", "kpl_top15", "sw2_max", "sw2_top15", "sw2_ex", "ir_neg", "is_orthodox", "f075")):
        return "D5_非财务正宗度"
    return "D6_位置涨幅与情绪"


def classify_regime(p1a: float | None, p1b: float | None, p25: float | None, p26: float | None,
                    amt_lt: float | None, amt_ge: float | None, y25_lt: float | None = None, y25_ge: float | None = None) -> str:
    if p25 is None or p26 is None:
        return "UNKNOWN"
    sign = 1.0 if p25 >= 0 else -1.0
    p1a_s = (p1a or 0.0) * sign
    p1b_s = (p1b or 0.0) * sign if p1b is not None else None
    amt_gap = ((amt_ge or 0.0) - (amt_lt or 0.0)) * sign
    y25_gap = ((y25_ge - y25_lt) * sign) if (y25_lt is not None and y25_ge is not None) else None
    if p1b_s is not None and p1b_s > 0.5 and p1b_s > p1a_s + 0.5 and amt_gap > 1.0:
        if y25_gap is not None and y25_gap < -1.0:
            return "HYBRID_ENHANCED (924起效+25结构深化)"
        return "PURE_TURNOVER_SWITCH (纯成交额>=1.3T驱动)"
    if p1b_s is not None and p1b_s <= 0.0 and y25_gap is not None and y25_gap >= 2.0:
        return "HYBRID_25P_VOL_GATED (25+结构切换且高量能放大)"
    if p1b_s is not None and p1b_s <= max(0.0, p1a_s):
        return "STRUCTURAL_2025_PLUS (2025+市场结构切换)"
    if amt_gap > 2.0 and (p1b_s is None or p1b_s > 0.0):
        return "HYBRID_ENHANCED (量能+结构双驱动)"
    return "STRUCTURAL_2025_PLUS (2025+市场结构切换)"


def robust_score(p25: float | None, p26: float | None, p26h2: float | None, st25: float | None, st26: float | None,
                 p1a: float | None, metric: str) -> float:
    if p25 is None or p26 is None:
        return -999.0
    if metric == "G23_dNAV%":
        s25 = st25 if st25 is not None else p25
        s26 = st26 if st26 is not None else p26
        floor_st = min(s25, s26)
        h2_bon = 5.0 if (p26h2 is not None and p26h2 > 0) else -5.0
        div_bon = min(20.0, max(0.0, -(p1a or 0.0) * 0.2))
        return round(floor_st * 1.5 + 0.3 * (p25 + p26) + h2_bon + div_bon, 2)
    # DEW spread (pp)
    sgn = 1.0 if p25 >= 0 else -1.0
    a25, a26 = p25 * sgn, p26 * sgn
    h2_bon = 1.0 if (p26h2 is not None and p26h2 * sgn > 0) else 0.0
    div_bon = max(0.0, min(a25, a26) - (p1a or 0.0) * sgn)
    return round(min(a25, a26) * 2.0 + 0.4 * (a25 + a26) + h2_bon + 0.5 * div_bon, 2)

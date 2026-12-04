#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_factor_taxonomy.py — 6 Physical Atomic Families & red-line normalization/compliance classifier."""
from __future__ import annotations

import re

ATOMIC_FAMILIES = (
    "F1_Theme_Lifecycle_ColdStart_Scarcity",
    "F2_Sector_Reflexive_Spiral",
    "F3_Stock_Morphology_Pattern",
    "F4_Chip_Turnover_RelInst",
    "F5_CrossSector_MarketTemp",
    "F6_External_US_Policy_Catalyst",
)

# Raw absolute yuan columns that violate relative-normalization unless scaled by mkt_amt or rfm
RAW_YUAN_RE = re.compile(
    r"(^|_)(amt_yi|amt20_yi|amount_yi|amt_3d_mean|fmv_yi|float_mv_yi|real_free_mcap_yi|amt_20d_mean|"
    r"lhb_inst_net_yi|lhb_inst_net_1d_yi|lhb_youzi_net_yi|lhb_quant_net_yi|lhb_north_net_yi|"
    r"rzye_yi|rzmre_yi|rzjme_yi|e2_pk_amt_yi|F_up_dn_spread_yi|F_lhb_inst_net_2d_yi|"
    r"F_beacon_20cm_08_net_2d_yi|t2_mkt_amt_yi|mkt_amt_yi|lhb_inst_3d_sum|lhb_inst_10d_sum|lhb_youzi_3d_sum)$"
)

# Explicitly whitelisted non-yuan or already-relativized or fund-count columns
REL_ALLOW_RE = re.compile(
    r"(bps|ratio|pct|share|surge|rk_|_rk|rank|slope|z60|z20|cnt|streak|days|clv|dist_|bias_|dd_|"
    r"pos|ret|r1|r3|r5|r10|r20|r60|fund_cnt|top50_pm|pm_max|fh_cnt|rfm|rel_|scis|spiral|q1|q2|q3|q4|"
    r"pol_amp|pol_sc|us_|f_us)"
)


def is_unnormalized_yuan_col(raw_col: str) -> bool:
    c = raw_col.lower()
    if REL_ALLOW_RE.search(c) and not RAW_YUAN_RE.search(c):
        return False
    return bool(RAW_YUAN_RE.search(c))


def classify_atomic_family(factor_name: str) -> str:
    s = factor_name.lower()
    # F6: External US / Policy / News / Regulatory Catalyst
    if any(k in s for k in (
        "pol_amp", "pol_sc", "us_", "f_us", "flash", "news", "ir_", "broker_z", "reg_", "halt", "tox", "zdjk",
        "xq_", "gb_", "comm_", "decouple", "stale_rehash", "novel", "promo", "se3_", "llm_", "scis20", "scis60",
        "d5_", "d8_", "d9_", "fn_", "w1a_", "dead_narrative",
    )):
        return "F6_External_US_Policy_Catalyst"
    # F1: Theme Lifecycle / Cold Start / Scarcity / Lagged Extension
    if any(k in s for k in (
        "first_add", "cold", "scarcity", "ex_5d", "ex_10d", "ex5_", "ex10_", "thm_ex", "thmex", "theme_rel",
        "waves10", "diffusion", "diff_rel", "q1_streak", "sub_cnt", "t2_has_sub", "early_ex", "ix_rel_lag",
        "ix_sp_x", "kpl_1d", "kpl_5d", "lifecycle", "age", "days_since", "w_since_pk", "relay",
    )):
        return "F1_Theme_Lifecycle_ColdStart_Scarcity"
    # F5: Cross-Sector Siphon & Market Temperature / Breadth
    if any(k in s for k in (
        "mkt_", "c300", "csi", "ew_", "other_top1", "ext_zt", "ext_yizi", "rot_vel", "siphon", "zb20", "zb_rate",
        "yest_zt", "max_board", "max_streak", "up_ratio", "dt_cnt", "yz_cnt", "n_const", "sc_mkt", "d4_",
        "t1_mkt_", "macro_",
    )):
        return "F5_CrossSector_MarketTemp"
    # F4: Chip / Turnover / Relativized Institution / LHB / Lasa / Margin / Beacon
    if any(k in s for k in (
        "turn", "trn", "amt_ratio", "fmv", "rfm", "lock_top10", "listed_days", "lhb_", "inst_", "youzi", "quant",
        "lasa", "north", "fund_", "top50_pm", "pm_", "fh_", "margin", "rz", "bcn", "beacon", "sponsor",
        "shrink", "vol_surge", "org_buy", "day_surf", "rel_net", "seal_to_fmv", "seal_ratio", "d3_", "d11_",
        "t1o_lhb", "amtr20", "amt_r", "amt_20", "aspk", "reig",
    )):
        return "F4_Chip_Turnover_RelInst"
    # F2: Sector Reflexive Spiral / Quadrant / Big Core / Flow Scissors
    if any(k in s for k in (
        "spiral", "sp_chg", "score_track", "q1", "q2", "q3", "q4", "tr_q", "trans_", "deg_", "brk", "abrk",
        "recov", "amt_surge", "amt_share", "amt_sh", "spread", "rsp", "big_core", "bc_net", "bc_dn", "el20",
        "zt_breadth", "zt2_rate", "early_seal", "consec_zt", "scis", "bsub", "dual", "sw2_", "thm_", "se1_",
        "se2_", "se4_", "se5_", "se6_", "t2_", "mr_", "sub_", "maxsub_", "sp1", "t4_",
    )):
        return "F2_Sector_Reflexive_Spiral"
    # F3: Stock Morphology / Pattern (default for stock price/MA/K-line/ZT/open/gap/pullback features)
    return "F3_Stock_Morphology_Pattern"

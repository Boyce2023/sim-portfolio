#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
scorecards_20cm_thermo.py — 100% Score-Only Thermometer Scorecards for 20cm 补涨.
Strict causality lock: `_se` forbids any `t1o_*` column on all EOD scorecards.
Zero yfinance (D12). Zero extra hard cuts beyond base liquidity/fmv floor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _s(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(float)


def _se(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    assert not col.startswith("t1o_"), f"CAUSALITY BREACH: EOD scorecard referenced {col}"
    return _s(df, col, default)


SCORECARD_DEFS_20CM: dict[str, dict[str, float | str]] = {
    "M1_early_no_siphon": {"eod": +2.0, "t1o": +2.0, "type": "POS", "desc": "先锋早盘封板且无大单吸金"},
    "M1X_20cm_1d_live": {"eod": +1.5, "t1o": +1.5, "type": "POS", "desc": "同题材昨日20cm涨停活口>=1"},
    "M1X_lb3_1d_live": {"eod": +1.5, "t1o": +1.5, "type": "POS", "desc": "同题材>=3连板活口主线>=1"},
    "M1_pion_sweet_4_22": {"eod": +1.5, "t1o": +1.5, "type": "POS", "desc": "3日先锋占比4%-22%甜蜜区"},
    "CS_same_theme_promo2": {"eod": +1.0, "t1o": +1.0, "type": "POS", "desc": "同题材1进2晋级助攻"},
    "M3_awake_or_dormant": {"eod": +1.5, "t1o": +1.5, "type": "POS", "desc": "M3严格唤醒或15-59d休眠重启"},
    "FN_fresh_burst_7d": {"eod": +1.0, "t1o": +1.0, "type": "POS", "desc": "7日去重快讯净新增催化"},
    "US_t0_1d_pos": {"eod": +1.5, "t1o": +1.5, "type": "POS", "desc": "映射美股前夜涨>1.5%"},
    "ST_zt10_breadth": {"eod": +1.0, "t1o": +1.0, "type": "POS/NEG", "desc": "10cm涨停>=35加1.0,<25扣2.5"},
    "ST_zt20_ge16_overheat": {"eod": -2.0, "t1o": -2.0, "type": "REV_TRAP", "desc": "20cm涨停>=16情绪过热透支扣2"},
    "ST_zb20_rate_ge40": {"eod": -1.5, "t1o": -1.5, "type": "REV_TRAP", "desc": "20cm炸板率>=40%情绪分歧扣1.5"},
    "ST_yest_zt20_ge3pct": {"eod": -2.0, "t1o": -2.0, "type": "REV_TRAP", "desc": "昨日20cm溢价>=3%透支扣2"},
    "M1X_20cm_3d_climax": {"eod": -1.5, "t1o": -1.5, "type": "REV_TRAP", "desc": "3日20cm高潮>=2吸金透支"},
    "CS_mkt_max_board_ge6": {"eod": -1.5, "t1o": -1.5, "type": "REV_TRAP", "desc": "空间板>=6虹吸20cm流动性"},
    "FN_stk_20d_days_ge7": {"eod": -3.0, "t1o": -3.0, "type": "REV_TRAP", "desc": "20日内个股反复见报>=7天拥挤"},
    "T0_auc_peer_nuke": {"eod": -2.5, "t1o": -2.5, "type": "REV_TRAP", "desc": "T日早盘同题材竞价核按钮"},
    "M2_dead_any_sw2": {"eod": -1.0, "t1o": -1.0, "type": "REV_TRAP", "desc": "M2死叙事钝化(高热滞涨)"},
    "T1O_M4_peer_nuke": {"eod": +0.0, "t1o": -4.0, "type": "REV_TRAP+INT", "desc": "T+1 09:25同题材均开<-2%扣4,低开再扣2"},
    "T1O_M4_oh45_x_gap": {"eod": +0.0, "t1o": +1.5, "type": "INTERACT", "desc": "同行竞价>4.5%×低平开+1.5/高开>3%-2.5"},
    "T1O_FN_denial_24h": {"eod": +0.0, "t1o": -6.0, "type": "REV_TRAP", "desc": "隔夜澄清空头公告重罚"},
    "T1O_US_strong20d": {"eod": +0.0, "t1o": -1.5, "type": "REV_TRAP", "desc": "美股映射20d已过热>=8%"},
    "T1O_US_drop3_x_flat": {"eod": +0.0, "t1o": +1.0, "type": "INTERACT", "desc": "美股跌<-3%×平开抗跌韧性+1.0"},
}


def compute_20cm_thermo_scorecards(df: pd.DataFrame, k_eod: float = 0.85, k_t1o: float = 0.85) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    b_eod = _s(df, "w1a_sc_final", 50.0)
    b_t1o = _s(df, "w1a_sc_t1o", 50.0)
    b_ieod = _s(df, "w1a_sc_inst", 50.0)
    b_it1o = _s(df, "w1a_sc_inst_t1o", 50.0)

    eod_p1_pos = (
        np.where(_se(df, "thm_m1_early_no_siphon") > 0.5, 2.0, 0.0)
        + np.where(_se(df, "thm_m1x_20cm_1d") >= 1.0, 1.5, 0.0)
        + np.where(_se(df, "thm_m1x_lb3_1d") >= 1.0, 1.5, 0.0)
        + np.where(_se(df, "thm_m1_pion_sweet_4_22") > 0.5, 1.5, 0.0)
        + np.where(_se(df, "thm_cs_same_theme_promo2") > 0.5, 1.0, 0.0)
        + np.where((_se(df, "thm_m3_awake_strict") > 0.5) | (_se(df, "thm_u3_stage_dormant") > 0.5), 1.5, 0.0)
    )
    eod_p1_neg = -np.where(_se(df, "thm_m1x_20cm_3d") >= 2.0, 1.5, 0.0)

    eod_p2_pos = (
        np.where(_se(df, "thm_fn_fresh_burst") > 0.5, 1.0, 0.0)
        + np.where(_se(df, "thm_t0_us_1d_ret") > 0.015, 1.5, 0.0)
        + np.where(_se(df, "thm_st_zt10_cnt_t") >= 35.0, 1.0, 0.0)
    )
    eod_p2_neg = (
        np.where(_se(df, "thm_st_zt10_cnt_t") < 25.0, -2.5, 0.0)
        + np.where(_se(df, "thm_st_zt20_cnt_t") >= 16.0, -2.0, 0.0)
        + np.where(_se(df, "thm_st_zb20_rate_t") >= 0.40, -1.5, 0.0)
        + np.where(_se(df, "thm_st_yest_zt20_prem") >= 0.03, -2.0, 0.0)
        + np.where(_se(df, "thm_cs_mkt_max_board") >= 6.0, -1.5, 0.0)
        + np.where(_se(df, "thm_fn_stk_20d_days") >= 7.0, -3.0, 0.0)
        + np.where(_se(df, "thm_t0_auc_peer_nuke") > 0.5, -2.5, 0.0)
        + np.where(_se(df, "thm_m2_dead_any_sw2") > 0.5, -1.0, 0.0)
    )

    eod_pos = eod_p1_pos + eod_p2_pos
    eod_neg = eod_p1_neg + eod_p2_neg
    eod_delta = eod_pos + eod_neg

    g1 = _s(df, "t1o_gap_pct", 0.0)
    t1o_neg_add = (
        np.where(_s(df, "t1o_m4_peer_nuke") > 0.5, -4.0, 0.0)
        + np.where(_s(df, "t1o_fn_stk_24h_denial") > 0.5, -6.0, 0.0)
        + np.where(_s(df, "t1o_us_strong_20d") > 0.5, -1.5, 0.0)
    )
    t1o_inter = (
        np.where((_s(df, "t1o_m4_peer_nuke") > 0.5) & (g1 < -0.01), -2.0, 0.0)
        + np.where(_s(df, "t1o_m4_peer_overheat_gt45") > 0.5, np.where((g1 >= -0.01) & (g1 <= 0.03), 1.5, np.where(g1 > 0.03, -2.5, 0.0)), 0.0)
        + np.where((_s(df, "t1o_us_drop_lt3") > 0.5) & (g1 >= -0.01) & (g1 <= 0.025) & (_s(df, "t1o_m4_peer_nuke") < 0.5), 1.0, 0.0)
    )

    out["sc_w1a_eod"] = b_eod
    out["sc_w1a_t1o"] = b_t1o
    out["sc_w1a_inst_eod"] = b_ieod
    out["sc_w1a_inst_t1o"] = b_it1o

    out["sc_v1_r2_eod"] = np.clip(b_eod + k_eod * (eod_p1_pos + eod_p1_neg), 0.0, 100.0)
    out["sc_v2_r3_eod"] = np.clip(b_eod + k_eod * eod_delta, 0.0, 100.0)
    out["sc_eod_pos_only"] = np.clip(b_eod + k_eod * eod_pos, 0.0, 100.0)
    out["sc_eod_neg_only"] = np.clip(b_eod + k_eod * eod_neg, 0.0, 100.0)
    out["sc_final_eod"] = out["sc_v2_r3_eod"]
    out["sc_inst_eod"] = np.clip(b_ieod + k_eod * eod_delta, 0.0, 100.0)

    out["sc_v1_r2_t1o"] = np.clip(b_t1o + k_t1o * (eod_p1_pos + eod_p1_neg), 0.0, 100.0)
    out["sc_v2_r3_t1o"] = np.clip(b_t1o + k_t1o * (eod_delta + t1o_neg_add), 0.0, 100.0)
    out["sc_v3_r4_t1o"] = np.clip(b_t1o + k_t1o * (eod_delta + t1o_neg_add + t1o_inter), 0.0, 100.0)
    out["sc_t1o_pos_only"] = np.clip(b_t1o + k_t1o * eod_pos, 0.0, 100.0)
    out["sc_t1o_neg_only"] = np.clip(b_t1o + k_t1o * (eod_neg + t1o_neg_add), 0.0, 100.0)
    out["sc_final_t1o"] = out["sc_v3_r4_t1o"]
    out["sc_inst_t1o"] = np.clip(b_it1o + k_t1o * (eod_delta + t1o_neg_add + t1o_inter), 0.0, 100.0)
    out["tie_thermo"] = _s(df, "w1a_tie_coev", 0.0) + 0.01 * (_se(df, "thm_m1x_20cm_1d") + _se(df, "thm_m1x_lb3_1d"))
    return out

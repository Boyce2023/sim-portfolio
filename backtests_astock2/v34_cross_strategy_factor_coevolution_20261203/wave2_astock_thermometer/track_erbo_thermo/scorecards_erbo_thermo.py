#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
scorecards_erbo_thermo.py — 100% Score-Only Thermometer Scorecards for 缩量二波.
Pure Fangong Mutual-Feed + Reverse Trap Removal (zero noisy hot-chase bias against quiet pullbacks).
Strict causality lock: `_se` forbids any `t1o_*` column on all EOD scorecards.
Zero yfinance (D12).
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


SCORECARD_DEFS_ERBO: dict[str, dict[str, float | str]] = {
    "CS_in_fangong_5d": {"eod": +3.0, "t1o": +3.0, "type": "POS", "desc": "高标断板反攻5日窗互哺(ERBO核引擎)"},
    "M3_awake_strict": {"eod": +1.5, "t1o": +1.5, "type": "POS", "desc": "M3严格唤醒主线"},
    "M2_sw2_flash_rk_ge75": {"eod": -2.5, "t1o": -2.5, "type": "REV_TRAP", "desc": "SW2快讯占比>=75%过度拥挤"},
    "M2_dead_any_sw2": {"eod": -1.5, "t1o": -1.5, "type": "REV_TRAP", "desc": "M2死叙事钝化(高热滞涨)"},
    "T0_auc_peer_nuke": {"eod": -3.5, "t1o": -3.5, "type": "REV_TRAP", "desc": "T日早盘同题材竞价核按钮"},
    "ST_zt20_ge16_climax": {"eod": -3.5, "t1o": -3.5, "type": "REV_TRAP", "desc": "20cm涨停>=16高潮虹吸10cm二波"},
    "ST_yest_zt20_ge3pct": {"eod": -2.0, "t1o": -2.0, "type": "REV_TRAP", "desc": "昨日20cm溢价>=3%透支"},
    "ST_zb20_rate_ge45": {"eod": -1.5, "t1o": -1.5, "type": "REV_TRAP", "desc": "20cm炸板率>=45%情绪退潮"},
    "FN_stk_20d_days_ge7": {"eod": -2.5, "t1o": -2.5, "type": "REV_TRAP", "desc": "20日内个股反复见报>=7天非缩量静默"},
    "T1O_M4_peer_nuke": {"eod": +0.0, "t1o": -4.5, "type": "REV_TRAP+INT", "desc": "T+1 09:25同题材核按钮扣4.5,低开再扣2.5"},
    "T1O_M4_peer_yizi_ge2": {"eod": +0.0, "t1o": -2.0, "type": "REV_TRAP", "desc": "T+1同题材>=2只一字板吸金"},
    "T1O_M4_peer_oh45": {"eod": +0.0, "t1o": -1.5, "type": "REV_TRAP", "desc": "T+1同题材均开>4.5%分流反噬二波"},
    "T1O_FN_stale_rehash": {"eod": +0.0, "t1o": -2.0, "type": "REV_TRAP", "desc": "隔夜7日去重旧闻炒冷饭"},
    "T1O_FN_denial_24h": {"eod": +0.0, "t1o": -6.0, "type": "REV_TRAP", "desc": "隔夜澄清否认公告重罚"},
    "T1O_US_drop3_x_gap": {"eod": +0.0, "t1o": +2.5, "type": "INTERACT", "desc": "美股跌<-3%×平开抗跌+2.5/低开+2.0/高开>2%-2.5"},
    "T1O_US_s4_5d_ge3": {"eod": +0.0, "t1o": +1.5, "type": "POS", "desc": "隔夜映射美股S4链5d趋势>=3%"},
}


def compute_erbo_thermo_scorecards(df: pd.DataFrame, k_eod: float = 0.80, k_t1o: float = 0.80) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    b_eod = _s(df, "w1a_sc_final", 50.0)
    b_t1o = _s(df, "w1a_sc_t1o", 50.0)
    b_ieod = _s(df, "w1a_sc_inst", 50.0)
    b_it1o = _s(df, "w1a_sc_inst_t1o", 50.0)

    eod_pos = (
        np.where(_se(df, "thm_cs_in_fangong_5d") > 0.5, 3.0, 0.0)
        + np.where(_se(df, "thm_m3_awake_strict") > 0.5, 1.5, 0.0)
    )
    eod_neg = (
        np.where(_se(df, "thm_m2_sw2_flash_rk5") >= 0.75, -2.5, 0.0)
        + np.where(_se(df, "thm_m2_dead_any_sw2") > 0.5, -1.5, 0.0)
        + np.where(_se(df, "thm_t0_auc_peer_nuke") > 0.5, -3.5, 0.0)
        + np.where(_se(df, "thm_st_zt20_cnt_t") >= 16.0, -3.5, 0.0)
        + np.where(_se(df, "thm_st_yest_zt20_prem") >= 0.03, -2.0, 0.0)
        + np.where(_se(df, "thm_st_zb20_rate_t") >= 0.45, -1.5, 0.0)
        + np.where(_se(df, "thm_fn_stk_20d_days") >= 7.0, -2.5, 0.0)
    )
    eod_delta = eod_pos + eod_neg

    g1 = _s(df, "t1o_gap_pct", 0.0)
    t1o_extra_pos = np.where(_s(df, "t1o_us_s4_5d") >= 0.03, 1.5, 0.0)
    t1o_extra_neg = (
        np.where(_s(df, "t1o_m4_peer_nuke") > 0.5, -4.5, 0.0)
        + np.where(_s(df, "t1o_m4_peer_yizi_cnt") >= 2.0, -2.0, 0.0)
        + np.where(_s(df, "t1o_m4_peer_overheat_gt45") > 0.5, -1.5, 0.0)
        + np.where(_s(df, "t1o_fn_stale_rehash") > 0.5, -2.0, 0.0)
        + np.where(_s(df, "t1o_fn_stk_24h_denial") > 0.5, -6.0, 0.0)
    )
    t1o_inter = (
        np.where((_s(df, "t1o_m4_peer_nuke") > 0.5) & (g1 < -0.01), -2.5, 0.0)
        + np.where(_s(df, "t1o_us_drop_lt3") > 0.5, np.where((g1 >= -0.01) & (g1 <= 0.015), 2.5, np.where(g1 < -0.01, 2.0, -2.5)), 0.0)
    )

    out["sc_w1a_eod"] = b_eod
    out["sc_w1a_t1o"] = b_t1o
    out["sc_w1a_inst_eod"] = b_ieod
    out["sc_w1a_inst_t1o"] = b_it1o

    out["sc_v1_r2_eod"] = np.clip(b_eod + k_eod * eod_pos, 0.0, 100.0)
    out["sc_v2_r3_eod"] = np.clip(b_eod + k_eod * eod_delta, 0.0, 100.0)
    out["sc_eod_pos_only"] = out["sc_v1_r2_eod"]
    out["sc_eod_neg_only"] = np.clip(b_eod + k_eod * eod_neg, 0.0, 100.0)
    out["sc_final_eod"] = out["sc_v2_r3_eod"]
    out["sc_inst_eod"] = np.clip(b_ieod + k_eod * eod_delta, 0.0, 100.0)

    out["sc_v1_r2_t1o"] = np.clip(b_t1o + k_t1o * (eod_pos + t1o_extra_pos), 0.0, 100.0)
    out["sc_v2_r3_t1o"] = np.clip(b_t1o + k_t1o * (eod_delta + t1o_extra_pos + t1o_extra_neg), 0.0, 100.0)
    out["sc_v3_r4_t1o"] = np.clip(b_t1o + k_t1o * (eod_delta + t1o_extra_pos + t1o_extra_neg + t1o_inter), 0.0, 100.0)
    out["sc_t1o_pos_only"] = np.clip(b_t1o + k_t1o * (eod_pos + t1o_extra_pos), 0.0, 100.0)
    out["sc_t1o_neg_only"] = np.clip(b_t1o + k_t1o * (eod_neg + t1o_extra_neg), 0.0, 100.0)
    out["sc_final_t1o"] = out["sc_v3_r4_t1o"]
    out["sc_inst_t1o"] = np.clip(b_it1o + k_t1o * (eod_delta + t1o_extra_pos + t1o_extra_neg + t1o_inter), 0.0, 100.0)
    out["tie_thermo"] = _s(df, "w1a_tie_coev", 0.0) + 0.01 * _se(df, "thm_cs_in_fangong_5d")
    return out

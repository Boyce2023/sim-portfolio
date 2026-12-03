#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_scorecards_v2.py — Locked IS-Derived 0-100 Weighted Scorecards & Clean X_WAVE2_TRAIL Simulator.
Rules and weights were locked strictly from IS (2021-2023) before any PRE / OOS evaluation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from _wave2_exits import _defer_close

WIDE_12F_SPEC = [
    ("F1 [D6]", "d6_turn_pct_t", "当日换手率(%)收缩", "<5%: +16 | <8%: +11 | <11%: +5 | >=16%: -15"),
    ("F2 [D2]", "d2_vol_ratio_pk", "成交量相对一波峰值缩量比", "<0.25: +12 | <0.40: +6 | >=0.70: -10"),
    ("F3 [D2]", "d2_dist_ma20", "收盘偏离20日均线冷却度", "<=0.05: +8 | <=0.12: +4 | >=0.25: -10"),
    ("F4 [D5]", "d5_min_hr10_wave + d5_hr10_t", "一波逼近异动红线且调整后释放空间", "min_hr<=0.18&hr>=0.30: +14 | <=0.28&>=0.20: +8 | >0.50: -10"),
    ("F5 [D2]", "d2_ret1_t + d2_clv_t", "二波重启当日阳线推力与实体位置", "r1>=2.5%&CLV>=0.55: +10 | r1>=1%&CLV>=0.5: +4 | r1<-1%: -8"),
    ("F6 [D2]", "d2_amp_t", "当日振幅收敛度", "<=5.5%: +5 | >=10%: -6"),
    ("F7 [D6]", "d6_rzye_vs_amt", "融资余额/当日缩量成交额筹码锁仓比(非两融0)", ">=8.0x: +4 | <2.0x: -4"),
    ("F8 [D8]", "d8_mkt_zhaban_rate_t + d8_mkt_ew_ret_t", "全市场低炸板率与赚钱效应顺风", "炸板<=25%&等权>=0: +6 | 炸板>=38%或大跌<=-1%: -10"),
    ("F9 [D4]", "d4_sw2_ex5_t", "所属SW2板块5日超额防过热拥挤", "<2%: +3 | >=5%: -6"),
    ("F10 [D3]", "d3_lhasa_max_eod", "T-1前龙虎榜拉萨系散户净买排斥(缺失中性0)", "上榜且拉萨<10%: +4 | 拉萨>=25%: -12"),
    ("F11 [D7]", "d7_main_rev_pct", "主营业务收入集中度(缺失中性0)", ">=60%: +3 | <30%: -2"),
    ("F12 [D1]", "is_20 + d1_pk_amt_yi", "10cm主板结构与波峰流动性容量", "10cm:+5/20cm:-5 | 峰额>=8亿:+2"),
]

U1_11F_SPEC = [
    ("F1 [D6]", "d6_turn_pct_t", "当日换手率(%)收缩", "<5%: +16 | <8%: +11 | <11%: +5 | >=16%: -15"),
    ("F2 [D2]", "d2_vol_ratio_pk", "成交量相对一波峰值缩量比", "<0.25: +12 | <0.40: +6 | >=0.70: -10"),
    ("F3 [D2]", "d2_dist_ma20", "收盘偏离20日均线冷却度", "<=0.05: +8 | <=0.12: +4 | >=0.25: -10"),
    ("F4 [D5]", "d5_hr10_released", "压异动释放空间(hr10_t - min_hr10_wave)", ">=0.50: +7 | >=0.30: +4 | hr10<0.25: -8"),
    ("F5 [D2]", "d2_amp_t", "当日振幅收敛度", "<=5.5%: +5 | >=10%: -6"),
    ("F6 [D6]", "d6_rzye_vs_amt", "融资余额/当日缩量成交额(非两融中性0)", ">=8.0x: +4 | <2.0x: -4"),
    ("F7 [D8]", "d8_mkt_zhaban_rate_t + d8_mkt_ew_ret_t", "全市场低炸板率与赚钱效应顺风", "炸板<=25%&等权>=0: +6 | 炸板>=38%或大跌<=-1%: -10"),
    ("F8 [D4]", "d4_sw2_ex5_t", "所属SW2板块5日超额防过热", "<2%: +3 | >=5%: -6"),
    ("F9 [D3]", "d3_lhasa_max_eod", "T-1前龙虎榜拉萨系散户排斥(缺失中性0)", "上榜且拉萨<10%: +4 | 拉萨>=25%: -12"),
    ("F10 [D7]", "d7_main_rev_pct", "主营业务收入集中度(缺失中性0)", ">=60%: +3 | <30%: -2"),
    ("F11 [D1]", "is_20 + d1_pk_amt_yi", "主板结构与波峰流动性容量", "10cm:+5/20cm:-5 | 峰额>=8亿:+2"),
]


def recompute_clean_w2tr(sh: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Recompute X_WAVE2_TRAIL with zero NaN guarantee (handles max_tr suspension properly)."""
    T = sh["T"]
    ht, ac, ah, al, ma5, is_zt, sc = (
        sh["ht"], sh["ac"], sh["ah"], sh["al"], sh["ma5"], sh["is_zt"], sh["sellable_close"]
    )
    out = df.copy()
    rets = np.full(len(out), np.nan, dtype=np.float64)
    exs = np.full(len(out), -1, dtype=np.int32)
    rsns: list[str] = [""] * len(out)

    ti_v = out["ti"].to_numpy(dtype=np.int32)
    j_v = out["j"].to_numpy(dtype=np.int32)
    for idx in range(len(out)):
        ti, j = int(ti_v[idx]), int(j_v[idx])
        p_in = float(ac[ti, j])
        if not (np.isfinite(p_in) and p_in > 0) or ti + 1 >= T:
            continue
        lo3 = al[max(0, ti - 2) : ti + 1, j]
        fin = lo3[np.isfinite(lo3)]
        stop_3d = max(p_in * 0.89, float(np.min(fin)) if len(fin) else p_in * 0.90)
        max_tr = min(ti + 15, T - 1)
        pk_c = p_in
        pk_h = float(ah[ti, j]) if np.isfinite(ah[ti, j]) else p_in
        trail_active = False
        ex_i, ex_p, rsn = -1, np.nan, "MAX_15D"
        for tr in range(ti + 1, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            pk_c = max(pk_c, cv)
            pk_h = max(pk_h, hv)
            if (pk_h / p_in - 1.0 >= 0.18) or (pk_c / p_in - 1.0 >= 0.15):
                trail_active = True
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            trig = False
            if cv < stop_3d:
                trig, rsn = True, "STOP_3DLOW"
            elif trail_active and (cv <= pk_c * 0.90):
                trig, rsn = True, "TRAIL_DD10"
            elif trail_active and (cv < m5v):
                trig, rsn = True, "TRAIL_MA5"
            elif (not trail_active) and d_h >= 6 and (cv < p_in):
                trig, rsn = True, "WEAK_6D"
            elif tr == max_tr:
                trig, rsn = True, "MAX_15D"
            if trig:
                if sc[tr, j]:
                    ex_i, ex_p = tr, cv
                else:
                    ex_i, ex_p = _defer_close(sh, tr + 1, j, T)
                    rsn += "_DEF"
                break
        if ex_i < 0:
            ex_i, ex_p = _defer_close(sh, max_tr, j, T)
            rsn = "HALT_DEF"
        if np.isfinite(ex_p) and ex_p > 0:
            exs[idx] = ex_i
            rets[idx] = ex_p / p_in - 1.0
            rsns[idx] = rsn

    out["w2tr_ret"] = rets
    out["w2tr_ex"] = exs
    out["w2tr_rsn"] = rsns
    return out


def apply_locked_scorecards(df: pd.DataFrame, perturb: dict[str, float] | None = None) -> pd.DataFrame:
    """
    Compute locked `sc_wide_12f` and `sc_u1_11f` (0-100 scale) and `is_u1_pool` flag.
    Optional `perturb` dict multiplies key cutoffs by factor (e.g. 0.8 or 1.2) for +-20% robustness tests.
    """
    p = perturb or {}
    m_turn = p.get("turn", 1.0)
    m_vpk = p.get("vpk", 1.0)
    m_ma20 = p.get("ma20", 1.0)
    m_hr = p.get("hr10", 1.0)
    m_amp = p.get("amp", 1.0)
    m_zb = p.get("zb", 1.0)

    out = df.copy()
    turn = out["d6_turn_pct_t"].to_numpy(float)
    vpk = out["d2_vol_ratio_pk"].to_numpy(float)
    dma20 = out["d2_dist_ma20"].to_numpy(float)
    h10_rel = out["d5_hr10_released"].to_numpy(float)
    min_h10 = out["d5_min_hr10_wave"].to_numpy(float)
    h10 = out["d5_hr10_t"].to_numpy(float)
    amp = out["d2_amp_t"].to_numpy(float)
    rz_rat = out["d6_rzye_vs_amt"].to_numpy(float)
    zb = out["d8_mkt_zhaban_rate_t"].to_numpy(float)
    mew = out["d8_mkt_ew_ret_t"].to_numpy(float)
    sw2ex = out["d4_sw2_ex5_t"].fillna(0.0).to_numpy(float)
    lhd = out["d3_lhb_days_eod"].to_numpy(float)
    lhm = out["d3_lhasa_max_eod"].to_numpy(float)
    revp = out["d7_main_rev_pct"].fillna(0.5).to_numpy(float)
    is20 = out["is_20"].to_numpy(float)
    pkamt = out["d1_pk_amt_yi"].to_numpy(float)
    r1 = out["d2_ret1_t"].to_numpy(float)
    clv = out["d2_clv_t"].to_numpy(float)

    # U1 Press-Abnormal Restart 11F (locked in IS 2021-2023)
    u_f1 = np.where(turn < 5.0 * m_turn, 16.0, np.where(turn < 8.0 * m_turn, 11.0, np.where(turn < 11.0 * m_turn, 5.0, np.where(turn >= 16.0 * m_turn, -15.0, 0.0))))
    u_f2 = np.where(vpk < 0.25 * m_vpk, 12.0, np.where(vpk < 0.40 * m_vpk, 6.0, np.where(vpk >= 0.70 * m_vpk, -10.0, 0.0)))
    u_f3 = np.where(dma20 <= 0.05 * m_ma20, 8.0, np.where(dma20 <= 0.12 * m_ma20, 4.0, np.where(dma20 >= 0.25 * m_ma20, -10.0, 0.0)))
    u_f4 = np.where(h10_rel >= 0.50 * m_hr, 7.0, np.where(h10_rel >= 0.30 * m_hr, 4.0, np.where(h10 < 0.25 * m_hr, -8.0, 0.0)))
    u_f5 = np.where(amp <= 0.055 * m_amp, 5.0, np.where(amp >= 0.10 * m_amp, -6.0, 0.0))
    u_f6 = np.where(np.isfinite(rz_rat) & (rz_rat >= 8.0), 4.0, np.where(np.isfinite(rz_rat) & (rz_rat < 2.0), -4.0, 0.0))
    u_f7 = np.where((zb <= 0.25 * m_zb) & (mew >= 0.0), 6.0, np.where((zb >= 0.38 * m_zb) | (mew <= -0.01), -10.0, 0.0))
    u_f8 = np.where(sw2ex >= 0.05, -6.0, np.where(sw2ex < 0.02, 3.0, 0.0))
    u_f9 = np.where(lhm >= 0.25, -12.0, np.where((lhd > 0) & (lhm < 0.10), 4.0, 0.0))
    u_f10 = np.where(revp >= 0.60, 3.0, np.where(revp < 0.30, -2.0, 0.0))
    u_f11 = np.where(is20 == 0, 5.0, -5.0) + np.where(pkamt >= 8.0, 2.0, 0.0)
    out["sc_u1_11f"] = np.clip(35.0 + u_f1 + u_f2 + u_f3 + u_f4 + u_f5 + u_f6 + u_f7 + u_f8 + u_f9 + u_f10 + u_f11, 0.0, 100.0)

    # Wide 12F (Zero hard gates before score! Exact IS-locked formula from _stage3_check_w2na_and_tune_is.py)
    w_f4 = np.where((min_h10 <= 0.18) & (h10 >= 0.30 * m_hr), 14.0, np.where((min_h10 <= 0.28) & (h10 >= 0.20 * m_hr), 8.0, np.where(min_h10 > 0.50, -10.0, 0.0)))
    w_f5 = np.where((r1 >= 0.025) & (clv >= 0.55), 10.0, np.where((r1 >= 0.01) & (clv >= 0.50), 4.0, np.where(r1 < -0.01, -8.0, 0.0)))
    out["sc_wide_12f"] = np.clip(24.0 + u_f1 + u_f2 + u_f3 + w_f4 + w_f5 + u_f5 + u_f6 + u_f7 + u_f8 + u_f9 + u_f10 + u_f11, 0.0, 100.0)

    out["is_u1_pool"] = (
        (out["b4_eod"] == 1)
        | ((out["min_hr10_wave"] <= 0.25) & (out["hr10_t"] >= 0.20) & (out["ret1_t"] >= 0.02) & (out["clv_t"] >= 0.50))
    ).astype(int)
    return out

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_scorecard_14f.py — Single Source of Truth for W2_14F_Pro (0-100 Orthogonal Scorecard).
Derived strictly inside IS (2020-08-24 .. 2023-12-31).
Zero yfinance (D12). Zero brittle pre-gates inside scorecard.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

W2_14F_SPEC = [
    ("F1 [D6]", "d6_turn_pct_t", "买日换手率(%)极致收缩", "<5%: +16 | <8%: +11 | <11%: +5 | >=16%: -15"),
    ("F2 [D2]", "d2_vol_ratio_pk", "买日成交量相对波峰缩量比", "<0.25: +12 | <0.40: +6 | >=0.70: -10"),
    ("F3 [D2]", "d2_dist_ma20", "收盘偏离20日均线冷却度", "<=5%: +8 | <=12%: +4 | >=25%: -10"),
    ("F4 [D5]", "d5_min_hr10_wave + d5_hr10_t", "一波逼近异动红线且调整后释放空间", "min_hr<=0.18&hr>=0.30: +14 | <=0.28&>=0.20: +8 | >0.50: -10"),
    ("F5 [D2]", "d2_ret1_t + d2_clv_t", "二波重启当日企稳阳线推力与实体位置", "r1>=2.5%&CLV>=0.55: +10 | r1>=1%&CLV>=0.5: +4 | r1<-1%: -8"),
    ("F6 [D2]", "d2_pull_lsh_mean", "调整期日均下影线承接吸收度(R4新增)", ">=0.33: +6 | <0.16: -4"),
    ("F7 [D2]", "d2_amp_t", "买日日内振幅收敛度", "<=5.5%: +5 | >=10%: -6"),
    ("F8 [D6]", "d6_rzye_vs_amt", "融资余额比买日缩量成交额筹码锁仓(非两融0)", ">=8.0x: +4 | <2.0x: -4"),
    ("F9 [D8]", "d8_mkt_zhaban_rate_t + d8_mkt_ew_ret_t", "全市场低炸板率与赚钱效应顺风", "炸板<=25%&等权>=0: +6 | 炸板>=38%或等权<=-1%: -10"),
    ("F10 [D4]", "d4_sw2_ex5_t", "所属SW2板块5日超额防过热拥挤", "<2%: +3 | >=5%: -6"),
    ("F11 [D3]", "d3_lhasa_max_eod", "T-1前龙虎榜拉萨系散户接盘排斥(缺失中性0)", "上榜且拉萨<10%: +4 | 拉萨>=25%: -12"),
    ("F12 [D7]", "d7_earn_pre_neg_90d", "近90日业绩预亏/预减公告排雷(R4新增)", "存在预亏预减公告: -8 | 无: 0"),
    ("F13 [D7]", "d7_main_rev_pct", "主营业务收入集中度(缺失中性0)", ">=60%: +3 | <30%: -2"),
    ("F14 [D1]", "is_20 + d1_pk_amt_yi", "10cm主板结构与波峰流动性容量", "10cm:+5/20cm:-5 | 波峰成交额>=8亿:+2"),
]


def compute_w2_14f_pro(df: pd.DataFrame, perturb: dict[str, float] | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """
    Compute 0-100 W2_14F_Pro scorecard (Base=24, clipped [0,100]).
    Optional `perturb` scales cutoff thresholds by 0.8x / 1.2x for +-20% red-team robustness.
    """
    p = perturb or {}
    m_turn = p.get("turn", 1.0)
    m_vpk = p.get("vpk", 1.0)
    m_ma20 = p.get("ma20", 1.0)
    m_hr = p.get("hr10", 1.0)
    m_amp = p.get("amp", 1.0)
    m_zb = p.get("zb", 1.0)
    m_lsh = p.get("lsh", 1.0)

    turn = df["d6_turn_pct_t"].to_numpy(float)
    vpk = df["d2_vol_ratio_pk"].to_numpy(float)
    dma20 = df["d2_dist_ma20"].to_numpy(float)
    min_h10 = df["d5_min_hr10_wave"].to_numpy(float)
    h10 = df["d5_hr10_t"].to_numpy(float)
    r1 = df["d2_ret1_t"].to_numpy(float)
    clv = df["d2_clv_t"].to_numpy(float)
    lsh_p = df["d2_pull_lsh_mean"].to_numpy(float)
    amp = df["d2_amp_t"].to_numpy(float)
    rz = df["d6_rzye_vs_amt"].to_numpy(float)
    zb = df["d8_mkt_zhaban_rate_t"].to_numpy(float)
    mew = df["d8_mkt_ew_ret_t"].to_numpy(float)
    sw2ex = df["d4_sw2_ex5_t"].fillna(0.0).to_numpy(float)
    lhd = df["d3_lhb_days_eod"].to_numpy(float)
    lhm = df["d3_lhasa_max_eod"].to_numpy(float)
    epneg = df["d7_earn_pre_neg_90d"].fillna(0.0).to_numpy(float)
    revp = df["d7_main_rev_pct"].fillna(0.5).to_numpy(float)
    is20 = df["is_20"].to_numpy(float)
    pkamt = df["d1_pk_amt_yi"].to_numpy(float)

    f1 = np.where(turn < 5.0 * m_turn, 16.0, np.where(turn < 8.0 * m_turn, 11.0, np.where(turn < 11.0 * m_turn, 5.0, np.where(turn >= 16.0 * m_turn, -15.0, 0.0))))
    f2 = np.where(vpk < 0.25 * m_vpk, 12.0, np.where(vpk < 0.40 * m_vpk, 6.0, np.where(vpk >= 0.70 * m_vpk, -10.0, 0.0)))
    f3 = np.where(dma20 <= 0.05 * m_ma20, 8.0, np.where(dma20 <= 0.12 * m_ma20, 4.0, np.where(dma20 >= 0.25 * m_ma20, -10.0, 0.0)))
    f4 = np.where((min_h10 <= 0.18) & (h10 >= 0.30 * m_hr), 14.0, np.where((min_h10 <= 0.28) & (h10 >= 0.20 * m_hr), 8.0, np.where(min_h10 > 0.50, -10.0, 0.0)))
    f5 = np.where((r1 >= 0.025) & (clv >= 0.55), 10.0, np.where((r1 >= 0.01) & (clv >= 0.50), 4.0, np.where(r1 < -0.01, -8.0, 0.0)))
    f6 = np.where(lsh_p >= 0.33 * m_lsh, 6.0, np.where(lsh_p < 0.16 * m_lsh, -4.0, 0.0))
    f7 = np.where(amp <= 0.055 * m_amp, 5.0, np.where(amp >= 0.10 * m_amp, -6.0, 0.0))
    f8 = np.where(np.isfinite(rz) & (rz >= 8.0), 4.0, np.where(np.isfinite(rz) & (rz < 2.0), -4.0, 0.0))
    f9 = np.where((zb <= 0.25 * m_zb) & (mew >= 0.0), 6.0, np.where((zb >= 0.38 * m_zb) | (mew <= -0.01), -10.0, 0.0))
    f10 = np.where(sw2ex >= 0.05, -6.0, np.where(sw2ex < 0.02, 3.0, 0.0))
    f11 = np.where(lhm >= 0.25, -12.0, np.where((lhd > 0) & (lhm < 0.10), 4.0, 0.0))
    f12 = np.where(epneg > 0.5, -8.0, 0.0)
    f13 = np.where(revp >= 0.60, 3.0, np.where(revp < 0.30, -2.0, 0.0))
    f14 = np.where(is20 == 0, 5.0, -5.0) + np.where(pkamt >= 8.0, 2.0, 0.0)

    sc = pd.Series(np.clip(24.0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10 + f11 + f12 + f13 + f14, 0.0, 100.0), index=df.index, name="sc_w2_14f_pro")
    comp = pd.DataFrame({f"f{k}": v for k, v in enumerate([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14], 1)}, index=df.index)
    return sc, comp

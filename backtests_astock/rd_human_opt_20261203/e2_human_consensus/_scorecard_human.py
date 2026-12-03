#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_scorecard_human.py — Frozen Pre-VAULT Scorecards & Clean Fixed-Stop Exits for E2 Human Consensus R&D.
Strictly calibrated inside <= 2025-06-30 ONLY (ZERO VAULT PEEK):
  - Track A (`sc_human`, Base=40.0): 15-Pillar Full-Modern Human-Consensus Scorecard (2020-2026, Classic Liq10 + G16)
  - Track B (`sc_deep_quant`, Base=42.0): 11-Pillar 2024-2026 Quant-Era Deep-Washout Sniper (Wide Pool, NO_G16)
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

OLD500 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_500vec_20261203/e2_monster_500vec")
if str(OLD500) not in sys.path:
    sys.path.insert(0, str(OLD500))
from _exits_500vec import _defer_close, _try_tp


HUMAN15_SPEC: list[dict[str, str]] = [
    {"id": "H1 [D13/D6]", "cols": "cs_real_turn", "desc": "扣前十大真实换手收缩(人脑缩量锁筹)", "rules": "<5.5%:+11 | <8.5%:+7 | <12%:+3 | >=17.5%:-8 | >=24%:-14"},
    {"id": "H2 [D2]", "cols": "d2_vol_ratio_pk", "desc": "买日缩量比波峰(窒息出清)", "rules": "<0.24:+8 | <0.38:+4 | >=0.65:-10"},
    {"id": "H3 [D2]", "cols": "d2_amp_t + d2_amp_ratio + d2_ret1_t + d2_clv_t", "desc": "反量化尾盘追涨: 买在温和企稳小阳/小阴(避>=3.8%大阳线与CLV>=0.92)", "rules": "amp<=5.5%&ampr>=0.68&r1[-1.5%,+2.8%]&clv<0.90:+7 | r1>=3.8%或clv>=0.92:-5"},
    {"id": "H4 [D5]", "cols": "d5_min_hr10_wave + d5_hr10_t + d5_min_hr30_wave + d5_hr30_t", "desc": "一波贴线压异动+二波释放空间(修复紧贴<=0.06强监管与>0.48弱势反水)", "rules": "min10<=0.06或min30<=0.12:-11 | min10>0.48:-4 | min10(0.10..0.34]&hr10>=0.24:+7"},
    {"id": "H5 [D10/D2/D1]", "cols": "v33_pos180 + d2_dist_ma20 + d1_pk_vs_ma250 + v33_sw2_dd120", "desc": "低位起涨安全垫与板块出清空间", "rules": "pos180<=0.65:+3/>=0.86:-5 | dma20[-2%,12%]:+2/>=24%:-5 | ma250>=1.8:-4"},
    {"id": "H6 [D1]", "cols": "d1_pk_tot_open_cnt + d1_big_yang_20 + d1_wave_len_days", "desc": "一波换手分歧记忆(避光头一字死炒与过度高潮)", "rules": "open 1..3:+3/0:-2 | big_yang 2..6:+2 | wlen<10:-3"},
    {"id": "H7 [D12/D21]", "cols": "cs_kpl_in20d_clean + ng_old_monster_2y + nc_hd_old_face_diff_plate + d7_kpl_concept_cnt", "desc": "老题材跨界换新概念辨识度与老妖套牢记忆排斥", "rules": "kpl 1..5:+3 | 老妖2年内:-4 | 跨界老辨识:+2 | 概念>=11:-3"},
    {"id": "H8 [D20/D7]", "cols": "nc_is_pure_outsider_causal + nc_has_ir_survey_90d", "desc": "名字主业跨界纯外行扣分 + 近90日机构调研背书", "rules": "纯外行蹭科技:-6 | 90日机构调研:+3"},
    {"id": "H9 [D20/D21/D6]", "cols": "cs_lock10_merged + cs_real_free_mcap + d7_fund_pct_float + ng_code_board_601 + d6_rzyezb_pct", "desc": "高标双轨筹码锁仓 + 公募底仓 + 601大盘记忆 + 融资拥挤负向排雷", "rules": "lock>=40%&rfmv>=30:+2 | 公募>=1.5%:+2 | 601:+1 | 融资>=5.5%:-5"},
    {"id": "H10 [D3/D20]", "cols": "d3_lhb_days_eod + d3_lhasa_max_eod + nc_lhb_day_surf_cnt + cs_4to5_quant_sell", "desc": "龙虎榜纯净度(去拉萨接盘/一日游/量化砸盘)", "rules": "拉萨>=25%:-9 | 上榜且拉萨<10%:+3 | 一日游:-3 | 量化净卖:-3"},
    {"id": "H11 [D4/V3.3/RD050]", "cols": "d4_sw2_ex5_t + v33_etf22_amt_spike + rd50_prim_etf_ret1", "desc": "板块防拥挤 + ETF爆量见顶反向修正 + 主线ETF正动量", "rules": "sw2ex5<2%:+2/>=4.5%:-4 | ETF量比[1.10..1.32]:-4 | ETF涨>=0.8%:+2"},
    {"id": "H12 [V3.3]", "cols": "v33_intra_sw2_r20", "desc": "行业内部补涨空间(取代VAL反水的雪球热度)", "rules": "行业内分位<=0.65:+3 | >0.88:-4"},
    {"id": "H13 [D8]", "cols": "d8_mkt_zhaban_rate_t + d8_mkt_zb_3d_avg + d8_mkt_ew_ret_t + d8_mkt_amt_vs_20d", "desc": "大盘低炸板高胜率窗口与全市场量能支撑", "rules": "zb<=26%&zb3<=31%&mew>=-0.3%:+4 | zb>=35%或zb3>=35%或mew<=-1.2%:-7"},
    {"id": "H14 [D7/V3.3/D15]", "cols": "d7_earn_pre_neg_90d + v33_clx_mine + alt_xq_crowd_trap", "desc": "三大硬排雷(预亏预减/高位巨量长上影/雪球高拥挤)", "rules": "预亏:-7 | CLX:-9 | 雪球拥挤:-8"},
    {"id": "H15 [W1B]", "cols": "v33_s1_eod_ge60", "desc": "尾盘资金强承接确认信号", "rules": "s1_eod>=1:+4 | 0:0"},
]

DEEP11_SPEC: list[dict[str, str]] = [
    {"id": "S1 [DeepWash]", "cols": "dd_t + dist_ma20", "desc": "量化深洗核心: 从波峰深砸18%-38%破20日线砸出恐慌止损盘", "rules": "dd[-38%,-20%]:+9 | [-20%,-17%):+6 | [-17%,-14%):+1 | >-14%:-9 ; dma20<=-4%:+4 | <=-1%:+2 | >0:-4"},
    {"id": "S2 [Patience]", "cols": "w_days", "desc": "充分洗盘换手周期(避开2-4天急跌接飞刀)", "rules": "10..20日:+5 | 7..9日:+2 | <7日:-5"},
    {"id": "S3 [AliveShrink]", "cols": "cs_real_turn + vpk", "desc": "深洗后的活口温和缩量(真锁仓惜售而非无人问津)", "rules": "real_turn 3.5..10.5%:+5 | >=15%:-7 ; vpk<=0.28:+3 | >=0.48:-5"},
    {"id": "S4 [LowAlt]", "cols": "d2_dist_ma60 + d1_pk_vs_ma250", "desc": "低位起涨与回踩60日线中轴支撑", "rules": "dma60<=8%:+4/>=30%:-4 ; pk_vs_ma250<=0.65:+2/>=1.45:-3"},
    {"id": "S5 [SectorWash]", "cols": "sw2_dd120 + v33_intra_sw2_r20", "desc": "SW2二级行业深度出清与板块内部滞涨补涨空间", "rules": "sw2_dd120<=-12%:+4/>-3%:-3 ; intra<=0.65:+2/>0.88:-2"},
    {"id": "S6 [RegRoom]", "cols": "min_hr10 + ex30_t", "desc": "30日严重异动空间充裕+规避10日贴线监管刀锋", "rules": "min_hr10<=0.06或ex30>=0.80:-8 | ex30<=0.45:+3"},
    {"id": "S7 [PanicFloor]", "cols": "zb3 + rd49_x_score + mew5", "desc": "低3日炸板生态 + RD049小盘超跌底背离 + 冰点恐慌免罚分", "rules": "zb3<=0.33:+4 | (>=0.39&非恐慌):-4 ; rd49_x>=18:+3"},
    {"id": "S8 [20cmElastic]", "cols": "d8_mkt_zt20 + d2_amp_ratio + r1_t", "desc": "20cm活跃度风险偏好风向 + 买日唤醒弹性(反尾盘暴拉)", "rules": "zt20>=7:+4 | (<=2&非恐慌):-5 ; ampr>=0.65&r1<=3.5%:+2"},
    {"id": "S9 [FundQual]", "cols": "d6_pe_pos_flag + d7_fund_pct_float + nc_has_ir_90d", "desc": "正盈利基本面过滤 + 公募底仓 + 近90日机构调研", "rules": "PE>0:+1/亏损:-4 ; 公募>=1%:+2 ; 机构调研90d:+2"},
    {"id": "S10 [NameIdentity]", "cols": "ng_old_monster_2y + ng_code_board_603 + ng_code_board_000 + ng_code_board_601 + nc_is_pure_outsider_causal + ng_name_number_root", "desc": "老妖记忆排斥 + 603小次新规避 vs 000/601主板基因 + 纯外行/数字名扣分", "rules": "2年老妖:-4 | 603:-3 | 000/601:+2 | 纯外行:-4 | 数字根:-2"},
    {"id": "S11 [HardTraps]", "cols": "d3_lhb_days + d3_lhasa_proxy + nc_lhb_day_surf + d7_earn_pre_neg_90d + v33_clx_mine + alt_xq_crowd_trap", "desc": "全维毒丸与游资/拉萨/情绪拥挤硬排雷", "rules": "拉萨>=25%:-8/净上榜:+2 | 一日游:-3 | 预亏:-5 | CLX:-7 | 雪球拥挤:-7"},
]


def compute_sc_human(
    df: pd.DataFrame,
    perturb: dict[str, float] | None = None,
    drop_pillar: str | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Track A: 15-Pillar Full-Modern Human-Consensus Scorecard (Base=40.0, 0..100, Classic Liq10)."""
    p = perturb or {}
    m_rt = p.get("rturn", 1.0); m_vpk = p.get("vpk", 1.0); m_amp = p.get("amp", 1.0)
    m_hr = p.get("hr", 1.0); m_pos = p.get("pos", 1.0); m_zb = p.get("zb", 1.0); m_rz = p.get("rz", 1.0)

    def ga(c: str, default: float = np.nan) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) if c in df.columns else np.full(len(df), default, float)

    rturn = ga("cs_real_turn", 12.0)
    vpk = ga("d2_vol_ratio_pk", 0.5)
    amp = ga("d2_amp_t", 0.05)
    ampr = ga("d2_amp_ratio", 0.7)
    r1 = ga("d2_ret1_t", 0.0)
    clv = ga("d2_clv_t", 0.5)
    min_h10 = ga("d5_min_hr10_wave", 0.5)
    h10 = ga("d5_hr10_t", 0.5)
    min_h30 = ga("d5_min_hr30_wave", 0.5)
    h30 = ga("d5_hr30_t", 0.5)
    pos180 = ga("v33_pos180", 0.5)
    dma20 = ga("d2_dist_ma20", 0.10)
    pk_ma250 = ga("d1_pk_vs_ma250", 1.0)
    sw2dd = np.nan_to_num(ga("v33_sw2_dd120", 0.0), nan=0.0)
    pk_open = ga("d1_pk_tot_open_cnt", 0.0)
    big_y20 = ga("d1_big_yang_20", 2.0)
    wlen = ga("d1_wave_len_days", 14.0)
    kpl20 = ga("cs_kpl_in20d_clean", 0.0)
    kpl_cnt = ga("d7_kpl_concept_cnt", 5.0)
    old_m2y = ga("ng_old_monster_2y", 0.0)
    old_diff = ga("nc_hd_old_face_diff_plate", 0.0)
    outsider = ga("nc_is_pure_outsider_causal", 0.0)
    ir90 = ga("nc_has_ir_survey_90d", 0.0)
    lock10 = ga("cs_lock10_merged", 40.0)
    rfmv = ga("cs_real_free_mcap", 30.0)
    fund_pct = ga("d7_fund_pct_float", 0.0)
    c601 = ga("ng_code_board_601", 0.0)
    rzyezb = ga("d6_rzyezb_pct", 0.0)
    lhd = np.nan_to_num(ga("d3_lhb_days_eod", 0.0), nan=0.0)
    lhm = np.nan_to_num(ga("d3_lhasa_max_eod", 0.0), nan=0.0)
    surf = ga("nc_lhb_day_surf_cnt", 0.0)
    qsell = ga("cs_4to5_quant_sell", 0.0)
    sw2ex = np.nan_to_num(ga("d4_sw2_ex5_t", 0.0), nan=0.0)
    etf_spk = ga("v33_etf22_amt_spike", 1.0)
    etf_r1 = np.nan_to_num(ga("rd50_prim_etf_ret1", 0.0), nan=0.0)
    intra_r20 = ga("v33_intra_sw2_r20", 0.5)
    zb = ga("d8_mkt_zhaban_rate_t", 0.3)
    zb3 = ga("d8_mkt_zb_3d_avg", 0.3)
    mew = ga("d8_mkt_ew_ret_t", 0.0)
    mkt_amt = ga("d8_mkt_amt_vs_20d", 1.0)
    epneg = ga("d7_earn_pre_neg_90d", 0.0)
    clx = ga("v33_clx_mine", 0.0)
    xqt = ga("alt_xq_crowd_trap", 0.0)
    s1_eod = ga("v33_s1_eod_ge60", 0.0)

    h1 = np.where(rturn < 5.5 * m_rt, 11.0, np.where(rturn < 8.5 * m_rt, 7.0, np.where(rturn < 12.0 * m_rt, 3.0, np.where(rturn >= 24.0 * m_rt, -14.0, np.where(rturn >= 17.5 * m_rt, -8.0, 0.0)))))
    h2 = np.where(vpk < 0.24 * m_vpk, 8.0, np.where(vpk < 0.38 * m_vpk, 4.0, np.where(vpk >= 0.65 * m_vpk, -10.0, 0.0)))
    h3 = (
        np.where((amp <= 0.055 * m_amp) & (ampr >= 0.68) & (r1 >= -0.015) & (r1 <= 0.028) & (clv < 0.90), 7.0,
                 np.where((amp <= 0.068 * m_amp) & (ampr >= 0.56) & (r1 >= -0.025) & (r1 <= 0.035), 2.0, 0.0))
        + np.where((ampr < 0.50) | (amp >= 0.10 * m_amp), -5.0, 0.0)
        + np.where((r1 >= 0.038) | (clv >= 0.92), -5.0, 0.0)
    )
    h4 = np.where(
        (min_h10 <= 0.06) | (min_h30 <= 0.12) | (h10 < 0.15 * m_hr), -11.0,
        np.where((min_h10 > 0.48), -4.0,
                 np.where((min_h10 > 0.10) & (min_h10 <= 0.34) & (h10 >= 0.24 * m_hr) & (h30 >= 0.35 * m_hr), 7.0,
                          np.where((min_h10 > 0.06) & (min_h10 <= 0.44) & (h10 >= 0.18 * m_hr), 3.0, 0.0)))
    )
    h5 = (
        np.where(pos180 <= 0.65 * m_pos, 3.0, np.where(pos180 >= 0.86 * m_pos, -5.0, 0.0))
        + np.where((dma20 >= -0.02) & (dma20 <= 0.12), 2.0, np.where(dma20 >= 0.24, -5.0, 0.0))
        + np.where(pk_ma250 >= 1.80, -4.0, 0.0) + np.where(sw2dd <= -0.10, 1.0, 0.0)
    )
    h6 = (
        np.where((pk_open >= 1.0) & (pk_open <= 3.0), 3.0, np.where(pk_open < 0.5, -2.0, 0.0))
        + np.where((big_y20 >= 2.0) & (big_y20 <= 6.0), 2.0, np.where((big_y20 <= 1.0) | (big_y20 >= 8.0), -3.0, 0.0))
        + np.where(wlen < 10.0, -3.0, 0.0)
    )
    h7 = (
        np.where((kpl20 >= 1.0) & (kpl20 <= 5.0), 3.0, np.where(kpl20 < 0.5, -2.0, 0.0))
        + np.where(old_m2y > 0.5, -4.0, 0.0) + np.where(old_diff > 0.5, 2.0, 0.0) + np.where(kpl_cnt >= 11.0, -3.0, 0.0)
    )
    h8 = np.where(outsider > 0.5, -6.0, 0.0) + np.where(ir90 > 0.5, 3.0, 0.0)
    h9 = (
        np.where((lock10 >= 40.0) & (rfmv >= 30.0), 2.0, np.where(rfmv < 18.0, -2.0, 0.0))
        + np.where(fund_pct >= 1.5, 2.0, 0.0) + np.where(c601 > 0.5, 1.0, 0.0)
        + np.where(rzyezb >= 5.5 * m_rz, -5.0, np.where(rzyezb >= 3.8 * m_rz, -2.0, 0.0))
    )
    h10 = (
        np.where(lhm >= 0.25, -9.0, np.where((lhd > 0.0) & (lhm < 0.10), 3.0, 0.0))
        + np.where(surf >= 0.5, -3.0, 0.0) + np.where(qsell >= 0.5, -3.0, 0.0)
    )
    h11 = (
        np.where(sw2ex < 0.02, 2.0, np.where(sw2ex >= 0.045, -4.0, 0.0))
        + np.where((etf_spk >= 1.10) & (etf_spk <= 1.32), -4.0, np.where(etf_spk <= 1.05, 1.0, 0.0))
        + np.where(etf_r1 >= 0.008, 2.0, np.where(etf_r1 <= -0.015, -2.0, 0.0))
    )
    h12 = np.where(intra_r20 <= 0.65, 3.0, np.where(intra_r20 > 0.88, -4.0, 0.0))
    h13 = (
        np.where((zb <= 0.26 * m_zb) & (zb3 <= 0.31 * m_zb) & (mew >= -0.003), 4.0,
                 np.where((zb >= 0.35 * m_zb) | (zb3 >= 0.35 * m_zb) | (mew <= -0.012), -7.0, 0.0))
        + np.where(mkt_amt >= 1.00, 1.0, np.where(mkt_amt < 0.80, -3.0, 0.0))
    )
    h14 = np.where(epneg > 0.5, -7.0, 0.0) + np.where(clx > 0.5, -9.0, 0.0) + np.where(xqt > 0.5, -8.0, 0.0)
    h15 = np.where(s1_eod >= 1.0, 4.0, 0.0)

    pillars = [h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]
    if drop_pillar and drop_pillar.startswith("h") and drop_pillar[1:].isdigit():
        idx = int(drop_pillar[1:]) - 1
        if 0 <= idx < len(pillars):
            pillars[idx] = np.zeros_like(pillars[idx])
    sc = pd.Series(np.clip(40.0 + sum(pillars), 0.0, 100.0), index=df.index, name="sc_human")
    comp = pd.DataFrame({f"h{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def compute_sc_deep_quant(
    df: pd.DataFrame,
    perturb: dict[str, float] | None = None,
    drop_pillar: str | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Track B: 11-Pillar 2024-2026 Quant-Era Deep-Washout Sniper Scorecard (Base=42.0, 0..100)."""
    p = perturb or {}
    m_dd = p.get("dd", 1.0); m_rt = p.get("rturn", 1.0); m_vpk = p.get("vpk", 1.0)
    m_ma = p.get("ma", 1.0); m_zb = p.get("zb", 1.0); m_ex = p.get("ex30", 1.0)

    def ga(c: str, d0: float = 0.0) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").fillna(d0).to_numpy(float) if c in df.columns else np.full(len(df), d0, float)

    dd_t = ga("dd_t", -0.15); dma20 = ga("dist_ma20", 0.0); w_days = ga("w_days", 10.0)
    rturn = ga("cs_real_turn", 12.0); vpk = ga("vpk", 0.4); dma60 = ga("d2_dist_ma60", 0.1); pk_ma250 = ga("d1_pk_vs_ma250", 1.0)
    sw2dd = ga("sw2_dd120", 0.0); intr20 = ga("v33_intra_sw2_r20", 0.5); ex30 = ga("ex30_t", 0.5); min_h10 = ga("min_hr10", 0.3)
    zb3 = ga("zb3", 0.30); mew5 = ga("mew5", 0.0); rd49_x = ga("rd49_x_score", 0.0)
    zt20 = ga("d8_mkt_zt20", 6.0); amp_r = ga("d2_amp_ratio", 0.7); r1 = ga("r1_t", 0.0)
    pe_pos = ga("d6_pe_pos_flag", 1.0); fund_pct = ga("d7_fund_pct_float", 0.0); ir90 = ga("nc_has_ir_90d", 0.0)
    old_m2y = ga("ng_old_monster_2y", 0.0); c603 = ga("ng_code_board_603", 0.0); c000 = ga("ng_code_board_000", 0.0); c601 = ga("ng_code_board_601", 0.0)
    outsider = ga("nc_is_pure_outsider_causal", 0.0); num_r = ga("ng_name_number_root", 0.0)
    lhm = ga("d3_lhasa_proxy", 0.0); surf = ga("nc_lhb_day_surf", 0.0); epneg = ga("d7_earn_pre_neg_90d", 0.0)
    clx = ga("v33_clx_mine", 0.0); xqt = ga("alt_xq_crowd_trap", 0.0)

    is_panic = (mew5 <= -0.07) | (rd49_x >= 35.0)

    s1 = (
        np.where((dd_t <= -0.20 * m_dd) & (dd_t >= -0.38), 9.0,
                 np.where((dd_t <= -0.17 * m_dd) & (dd_t > -0.20 * m_dd), 6.0,
                          np.where((dd_t <= -0.14 * m_dd) & (dd_t > -0.17 * m_dd), 1.0, -9.0)))
        + np.where(dma20 <= -0.04 * m_ma, 4.0, np.where(dma20 <= -0.01, 2.0, -4.0))
    )
    s2 = np.where((w_days >= 10) & (w_days <= 20), 5.0, np.where(w_days >= 7, 2.0, -5.0))
    s3 = (
        np.where((rturn >= 3.5) & (rturn <= 10.5 * m_rt), 5.0,
                 np.where(rturn < 3.5, 2.0, np.where(rturn <= 12.5 * m_rt, 1.0, np.where(rturn >= 15.0 * m_rt, -7.0, -2.0))))
        + np.where(vpk <= 0.28 * m_vpk, 3.0, np.where(vpk <= 0.36 * m_vpk, 1.0, np.where(vpk >= 0.48 * m_vpk, -5.0, 0.0)))
    )
    s4 = np.where(dma60 <= 0.08, 4.0, np.where(dma60 >= 0.30, -4.0, 0.0)) + np.where(pk_ma250 <= 0.65, 2.0, np.where(pk_ma250 >= 1.45, -3.0, 0.0))
    s5 = np.where(sw2dd <= -0.12, 4.0, np.where(sw2dd > -0.03, -3.0, 0.0)) + np.where(intr20 <= 0.65, 2.0, np.where(intr20 > 0.88, -2.0, 0.0))
    s6 = np.where((min_h10 <= 0.06) | (ex30 >= 0.80 * m_ex), -8.0, np.where(ex30 <= 0.45 * m_ex, 3.0, np.where(ex30 <= 0.62 * m_ex, 1.0, 0.0)))
    s7 = np.where(zb3 <= 0.33 * m_zb, 4.0, np.where((zb3 >= 0.39 * m_zb) & (~is_panic), -4.0, 0.0)) + np.where(rd49_x >= 18.0, 3.0, 0.0)
    s8 = np.where(zt20 >= 7.0, 4.0, np.where((zt20 <= 2.0) & (~is_panic), -5.0, 0.0)) + np.where((amp_r >= 0.65) & (r1 <= 0.035), 2.0, np.where(amp_r < 0.45, -2.0, 0.0))
    s9 = np.where(pe_pos < 0.5, -4.0, 1.0) + np.where(fund_pct >= 1.0, 2.0, 0.0) + np.where(ir90 > 0.5, 2.0, 0.0)
    s10 = np.where(old_m2y > 0.5, -4.0, 0.0) + np.where(c603 > 0.5, -3.0, np.where((c000 > 0.5) | (c601 > 0.5), 2.0, 0.0)) + np.where(outsider > 0.5, -4.0, 0.0) + np.where(num_r > 0.5, -2.0, 0.0)
    s11 = np.where(lhm >= 0.25, -8.0, np.where((ga("d3_lhb_days") > 0) & (lhm < 0.10), 2.0, 0.0)) + np.where(surf > 0.5, -3.0, 0.0) + np.where(epneg > 0.5, -5.0, 0.0) + np.where(clx > 0.5, -7.0, 0.0) + np.where(xqt > 0.5, -7.0, 0.0)

    pillars = [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11]
    if drop_pillar and drop_pillar.startswith("s") and drop_pillar[1:].isdigit():
        idx = int(drop_pillar[1:]) - 1
        if 0 <= idx < len(pillars):
            pillars[idx] = np.zeros_like(pillars[idx])
    sc = pd.Series(np.clip(42.0 + sum(pillars), 0.0, 100.0), index=df.index, name="sc_deep_quant")
    comp = pd.DataFrame({f"s{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def sim_tp_fixed_stop(
    sh: dict[str, Any],
    df_sub: pd.DataFrame,
    name: str,
    tp: float = 0.15,
    hard_stop: float = 0.08,
    stall_day: int = 7,
    max_hold: int = 10,
    zt_unlock_tp: float | None = None,
) -> pd.DataFrame:
    """Anti-quant-whipsaw fixed-stop TP exit (+ optional limit-up unlock to higher target & MA5 trail)."""
    out = df_sub.copy().reset_index(drop=True)
    T = sh["T"]
    ht, ac, al, ma5, is_zt, sc = sh["ht"], sh["ac"], sh["al"], sh["ma5"], sh["is_zt"], sh["sellable_close"]
    buy_col = "buy_ti_hub" if "buy_ti_hub" in out.columns else "ti_hub"
    rets = np.full(len(out), np.nan)
    exs = np.full(len(out), -1, dtype=np.int32)
    rsns = [""] * len(out)

    for i in range(len(out)):
        buy_ti = int(out[buy_col].iat[i])
        j = int(out["j_hub"].iat[i])
        if buy_ti + 1 >= T:
            continue
        p_in = float(ac[buy_ti, j])
        if not (np.isfinite(p_in) and p_in > 0):
            continue
        stop_px = p_in * (1.0 - hard_stop)
        max_tr = min(buy_ti + max_hold, T - 1)
        unlocked = False
        done = False
        for tr in range(buy_ti + 1, max_tr + 1):
            if not ht[tr, j]:
                continue
            cur_tp = tp if not unlocked else float(zt_unlock_tp or tp)
            tgt = p_in * (1.0 + cur_tp)
            hit, px_h = _try_tp(sh, tr, j, tgt)
            if hit:
                exs[i], rets[i], rsns[i] = tr, float(px_h / p_in - 1.0), "TP"
                done = True
                break
            cv = float(ac[tr, j])
            if zt_unlock_tp is not None and is_zt[tr, j] and tr < T - 1:
                unlocked = True
                continue
            d_h = tr - buy_ti
            rsn = ""
            if cv < stop_px:
                rsn = "STOP_FIX"
            elif unlocked and np.isfinite(ma5[tr, j]) and cv < float(ma5[tr, j]) and cv > p_in * 1.03:
                rsn = "ZT_MA5"
            elif (not unlocked) and stall_day > 0 and d_h >= stall_day and cv < p_in * 1.02:
                rsn = f"STALL_{stall_day}D"
            elif tr == max_tr:
                rsn = f"MAX_{max_hold}D"
            if rsn:
                if sc[tr, j]:
                    exs[i], rets[i], rsns[i] = tr, float(cv / p_in - 1.0), rsn
                else:
                    ex_i, ex_p = _defer_close(sh, tr + 1, j, T)
                    exs[i], rets[i], rsns[i] = ex_i, float(ex_p / p_in - 1.0), rsn + "_DEF"
                done = True
                break
        if not done:
            ex_i, ex_p = _defer_close(sh, max_tr, j, T)
            exs[i], rets[i], rsns[i] = ex_i, float(ex_p / p_in - 1.0), "END"
    out[f"{name}_ex"] = exs
    out[f"{name}_ret"] = rets
    out[f"{name}_rsn"] = rsns
    return out

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
scorecards_e2.py — Progressive 0-100 Score-Only Cross-Strategy Co-Evolution Scorecards for 「缩量二波」 (E2_CoEv).
100% Score-Only (ZERO extra hard cuts: board/liquidity/ecology/T+1 gaps are ALL +/- scoring points).
Supports both Pure Zero-Holdings and Whitelisted V3.3 Inst-Chip (fund_cnt + top50_pm, 0 PE/PB/PS/ROE/preann).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _s(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(float)


def compute_e2_scorecards(df: pd.DataFrame) -> pd.DataFrame:
    """Attach progressive R3/R4/R5/R7/Final/Inst/T1O 0-100 scorecards & ablations."""
    out = df.copy()

    # --- Positive Cross-Strategy Alpha Pillars ---
    p_dry = (
        np.clip((9.5 - _s(df, "d1_real_turn")) / 6.0, 0.0, 1.0) * 14.0
        + np.clip((0.40 - _s(df, "e2_shrink_vs_pk")) / 0.25, 0.0, 1.0) * 10.0
        + np.clip((0.50 - _s(df, "e2_shrink_vs_m5")) / 0.30, 0.0, 1.0) * 4.0
        + np.clip((_s(df, "d1_dsh120") - 8.0) / 30.0, 0.0, 1.0) * 4.0
    )
    p_stab = (
        np.where((_s(df, "d1_ret1") >= -0.020) & (_s(df, "d1_ret1") <= 0.032) & (_s(df, "d1_clv") >= 0.45) & (_s(df, "d1_clv") < 0.90), 6.0, 0.0)
        + np.clip((_s(df, "d1_lower_shadow") - 0.15) / 0.35, 0.0, 1.0) * 4.0
    )
    p_low = np.clip((0.62 - _s(df, "d1_pos180")) / 0.48, 0.0, 1.0) * 10.0 + np.clip((0.20 - _s(df, "d1_ret60")) / 0.40, 0.0, 1.0) * 8.0
    p_hr = (
        np.clip((_s(df, "d2_hr30_t") - 1.50) / 0.30, 0.0, 1.0) * 6.0
        + np.clip(_s(df, "e2_hr10_release_since_pk") / 0.25, 0.0, 1.0) * 6.0
    )
    p_wave = (
        _s(df, "e2_is_b1") * 4.0 + _s(df, "e2_is_b2") * 3.0 + _s(df, "e2_is_b3") * 4.0 - _s(df, "e2_is_b5") * 4.0
        + np.where((_s(df, "e2_w_since_pk") >= 6.0) & (_s(df, "e2_w_since_pk") <= 14.0), 3.0, 0.0)
    )
    p_csec = (
        np.clip((-_s(df, "d4_sw2_dd120") - 0.05) / 0.16, 0.0, 1.0) * 7.0
        + np.clip((0.04 - _s(df, "d4_r20_ex_sw2")) / 0.16, 0.0, 1.0) * 5.0
        + np.where(_s(df, "d4_c_sec_score") >= 8.0, 4.0, 0.0)
    )
    p_inst = np.clip((_s(df, "d5_inst3_t1") + 0.10) / 1.0, 0.0, 1.0) * 3.5 + _s(df, "d5_gold_20d_t1") * 2.5 + np.where(_s(df, "d8_ir_survey_90d") > 0.5, 3.0, 0.0)
    p_us = (
        np.clip((_s(df, "d6_us_scissor_60d") + 0.12) / 0.28, 0.0, 1.0) * 5.0
        + np.clip((_s(df, "d6_etf22_amt_spike") - 0.92) / 0.40, 0.0, 1.0) * 4.0
        + np.clip((_s(df, "d9_hb4_repack_10d") - 0.20) / 0.35, 0.0, 1.0) * 3.0
    )
    pos_core = p_dry + p_stab + p_low + p_hr + p_wave + p_csec + p_inst + p_us

    # --- 2nd-Order Cross-Strategy Interactions ---
    inter_core = (
        np.clip((_s(df, "d10_dry_x_hr10_x_nolhasa") - 0.20) / 0.25, 0.0, 1.0) * 9.0
        + np.clip(_s(df, "e2_csec_deep_x_shrink") / 0.06, 0.0, 1.0) * 5.0
        + np.clip(_s(df, "e2_heat_x_clean_youzi") / 0.80, 0.0, 1.0) * 4.0
        + np.clip((_s(df, "e2_us_chain_x_wave2") + 0.05) / 0.18, 0.0, 1.0) * 4.0
        + np.clip(_s(df, "e2_anti_lhasa_rebound") / 0.50, 0.0, 1.0) * 4.0
    )

    # --- Reverse / Anti-Indicator Trap Deductions ---
    neg_traps = (
        np.clip((_s(df, "d1_real_turn") - 12.0) / 14.0, 0.0, 1.2) * 14.0
        + np.clip((_s(df, "e2_shrink_vs_pk") - 0.45) / 0.35, 0.0, 1.0) * 12.0
        + np.where((_s(df, "d1_ret1") >= 0.042) | (_s(df, "d1_clv") >= 0.92), 6.0, 0.0)
        + np.clip((_s(df, "d1_bias_ma20") - 0.10) / 0.14, 0.0, 1.0) * 8.0
        + np.clip(_s(df, "d3_lhasa_max_10d") / 0.20, 0.0, 1.0) * 12.0 + _s(df, "d3_lhb_surf_trap") * 6.0
        + _s(df, "d1_clx_mine") * 10.0 + _s(df, "d8_xq_crowd_trap") * 8.0 + np.clip(_s(df, "d8_ir_denial_30d"), 0.0, 2.0) * 5.0
        + _s(df, "d6_s5a_strict") * 9.0 + _s(df, "d10_s5a_x_highpos_trap") * 5.0
        + np.clip((_s(df, "d10_csrk_d7_kpl_elo_5d") - 0.72) / 0.25, 0.0, 1.0) * 6.0
        + np.clip((_s(df, "d9_bj_ew_r20") - 0.03) / 0.08, 0.0, 1.0) * 6.0
        + np.where(_s(df, "d2_hr10_min5") <= 0.55, 8.0, 0.0)
        + np.where(_s(df, "d1_pos180") >= 0.85, 6.0, 0.0)
    )

    # Smooth traps for matched-quantile ablation without zero-tie saturation
    neg_soft = (
        np.clip((_s(df, "d1_real_turn") - 7.0) / 14.0, 0.0, 1.5) * 14.0
        + np.clip((_s(df, "e2_shrink_vs_pk") - 0.30) / 0.40, 0.0, 1.2) * 12.0
        + np.where((_s(df, "d1_ret1") >= 0.042) | (_s(df, "d1_clv") >= 0.92), 6.0, 0.0)
        + np.clip((_s(df, "d1_bias_ma20") - 0.04) / 0.16, 0.0, 1.2) * 8.0
        + np.clip(_s(df, "d3_lhasa_max_10d") / 0.20, 0.0, 1.0) * 12.0 + _s(df, "d3_lhb_surf_trap") * 6.0
        + _s(df, "d1_clx_mine") * 10.0 + _s(df, "d8_xq_crowd_trap") * 8.0 + np.clip(_s(df, "d8_ir_denial_30d"), 0.0, 2.0) * 5.0
        + _s(df, "d6_s5a_strict") * 9.0 + _s(df, "d10_s5a_x_highpos_trap") * 5.0
        + np.clip((_s(df, "d10_csrk_d7_kpl_elo_5d") - 0.50) / 0.40, 0.0, 1.0) * 6.0
        + np.clip((_s(df, "d9_bj_ew_r20") - 0.01) / 0.08, 0.0, 1.0) * 6.0
        + np.where(_s(df, "d2_hr10_min5") <= 0.65, 8.0, 0.0)
        + np.clip((_s(df, "d1_pos180") - 0.60) / 0.35, 0.0, 1.0) * 6.0
    )

    # 100% Score-Only Board / Liquidity / Ecology Adjustments (ZERO extra hard cuts!)
    board_liq = (
        np.where(_s(df, "d2_is_20cm") > 0.5, -20.0, 3.0)
        + np.where(_s(df, "d2_days_listed") < 180.0, -10.0, 0.0)
        + np.where(_s(df, "d1_amt_yi") < 0.80, -6.0, 1.0)
    )
    eco_sc = (
        np.where((_s(df, "d9_mkt_zb_rate") <= 0.34) & (_s(df, "d9_mkt_zb_3d") <= 0.33) & (_s(df, "d9_mkt_ew_r5") >= -0.05), 3.0,
                 np.where((_s(df, "d9_mkt_zb_rate") >= 0.39) | (_s(df, "d9_mkt_ew_r5") < -0.06), -16.0, -5.0))
        + np.clip((_s(df, "d9_chinext_vs_ma20") + 0.02) / 0.06, -1.0, 1.0) * 3.5
    )

    sc_v1 = np.clip(28.0 + pos_core * 0.58 + board_liq, 0.0, 100.0)
    sc_v2 = np.clip(40.0 + pos_core * 0.54 - neg_traps * 0.85 + board_liq, 0.0, 100.0)
    sc_v3 = np.clip(32.0 + pos_core * 0.50 + inter_core * 0.78 - neg_traps * 0.85 + board_liq, 0.0, 100.0)
    sc_v4 = np.clip(sc_v3 + np.exp(-((_s(df, "e2_pullback_pct") + 0.16) / 0.08) ** 2) * 1.5, 0.0, 100.0)
    sc_final = np.clip(32.0 + pos_core * 0.50 + inter_core * 0.78 - neg_traps * 0.85 + board_liq + eco_sc, 0.0, 100.0)

    sc_pos_only = np.clip(32.0 + pos_core * 0.50 + inter_core * 0.78 + board_liq + eco_sc, 0.0, 100.0)
    sc_neg_only = np.clip(95.0 - neg_soft + board_liq * 0.5 + eco_sc * 0.3, 0.0, 100.0)

    # T+1 09:25 Open-Confirmation Risk Scoring (ZERO hard gap cut!)
    t1_gap = _s(df, "t1o_gap_pct")
    t1_vs = _s(df, "t1o_gap_vs_etf")
    t1_pen = (
        np.where((t1_gap > 0.025) | (t1_gap < -0.045), -18.0, np.where((t1_gap >= -0.025) & (t1_gap <= 0.012), 1.5, 0.0))
        + np.where(t1_vs < -0.020, -6.0, 0.0)
    )
    sc_t1o = np.clip(sc_final + t1_pen, 0.0, 100.0)

    # Whitelisted V3.3 Inst-Chip Co-Evolution Upgrade (fund_cnt_qoq negative IC=-0.083 + pm_hold)
    inst_adj = (
        np.clip((-_s(df, "d11_fund_cnt_qoq")) / 8.0, -1.0, 1.0) * 3.0
        + np.where(_s(df, "d11_pm_hold") >= 1.0, 2.0, 0.0)
        - np.where(_s(df, "d11_fund_cnt") <= 0.5, 3.0, 0.0)
    )
    sc_inst_final = np.clip(sc_final + inst_adj, 0.0, 100.0)
    sc_inst_t1o = np.clip(sc_inst_final + t1_pen, 0.0, 100.0)

    tie_coev = (
        _s(df, "d10_dry_x_hr10_x_nolhasa") * 0.4
        + np.clip((0.50 - _s(df, "e2_shrink_vs_pk")), 0.0, 0.5)
        + np.clip(sc_final / 100.0, 0.0, 1.0) * 0.4
    )

    out["sc_e2_naive"] = np.clip(50.0 + (0.45 - _s(df, "e2_shrink_vs_pk")) * 40.0 + _s(df, "e2_wave_gain_pk") * 10.0, 0.0, 100.0)
    out["sc_e2_v1_r3"] = sc_v1
    out["sc_e2_v2_r4"] = sc_v2
    out["sc_e2_v3_r5"] = sc_v3
    out["sc_e2_v4_r7"] = sc_v4
    out["sc_e2_pos_only"] = sc_pos_only
    out["sc_e2_neg_only"] = sc_neg_only
    out["sc_e2_final"] = sc_final
    out["sc_e2_t1o_final"] = sc_t1o
    out["sc_e2_inst_final"] = sc_inst_final
    out["sc_e2_inst_t1o_final"] = sc_inst_t1o
    out["tie_coev"] = tie_coev
    return out


E2_SCORECARD_SPEC: dict[str, list[dict[str, object]]] = {
    "positive_pillars": [
        {"name": "d1_real_turn (low) + e2_shrink_vs_pk + d1_dsh120", "source": "极致缩量+低真换手锁仓", "weight": 28.0},
        {"name": "d1_ret1[-2%,+3.2%] + d1_lower_shadow", "source": "缩量企稳小阴小阳与下影承接", "weight": 10.0},
        {"name": "d1_pos180 (low) + d1_ret60 (low)", "source": "中长期低位安全垫", "weight": 18.0},
        {"name": "d2_hr30_t + e2_hr10_release_since_pk", "source": "压异动安全空间与调整释放度", "weight": 12.0},
        {"name": "e2_is_b1/b2/b3 + e2_w_since_pk[6..14]", "source": "真妖形态与洗盘周期", "weight": 14.0},
        {"name": "d4_sw2_dd120 + d4_r20_ex_sw2 + d4_c_sec_score", "source": "政策_C_sec_lead板块深跌与滞涨补涨", "weight": 16.0},
        {"name": "d5_inst3_t1 + d5_gold_20d_t1 + d8_ir_survey_90d", "source": "轮动/主升浪_申万三层机构热度+90日调研", "weight": 9.0},
        {"name": "d6_us_scissor_60d + d6_etf22_amt_spike + d9_hb4_repack_10d", "source": "美股映射剪刀差+ETF脉冲+反包生态", "weight": 12.0},
    ],
    "second_order_interactions": [
        {"name": "d10_dry_x_hr10_x_nolhasa", "source": "极致缩量×异动空间×低拉萨", "weight": 9.0},
        {"name": "e2_csec_deep_x_shrink", "source": "C_sec_lead深跌×二波缩量", "weight": 5.0},
        {"name": "e2_heat_x_clean_youzi", "source": "申万热度×低拉萨真游资", "weight": 4.0},
        {"name": "e2_us_chain_x_wave2", "source": "美股链×主题龙二波共振", "weight": 4.0},
        {"name": "e2_anti_lhasa_rebound", "source": "低拉萨×下影线承接反弹", "weight": 4.0},
    ],
    "reverse_traps_negative": [
        {"name": "d1_real_turn (high) + e2_shrink_vs_pk (high)", "source": "伪缩量放量出货扣分", "weight": -26.0},
        {"name": "d1_ret1>=4.2% | clv>=0.92 + bias_ma20", "source": "反尾盘大阳追涨与乖离透支", "weight": -14.0},
        {"name": "d3_lhasa_max_10d + d3_lhb_surf_trap", "source": "龙虎榜拉萨接盘+一日游反指", "weight": -18.0},
        {"name": "d1_clx_mine + d8_xq_crowd_trap + d8_ir_denial_30d", "source": "高位巨阴+雪球拥挤+互动易辟谣", "weight": -28.0},
        {"name": "d6_s5a_strict + highpos_trap", "source": "老龙反包避雷器(S5a)二次反抽陷阱", "weight": -14.0},
        {"name": "d10_csrk_d7_kpl_elo_5d + d9_bj_ew_r20", "source": "KPL拥挤接盘+北证虹吸反指", "weight": -12.0},
        {"name": "d2_hr10_min5<=0.55 + d1_pos180>=0.85", "source": "极贴异动监管线与高位透支扣分", "weight": -14.0},
    ],
    "score_only_regime_and_t1o": [
        {"name": "d2_is_20cm + days_listed + amt_yi", "source": "全打分制板型与流动性(20cm扣20分/上市<180d扣10分/<0.8亿扣6分，零硬切)", "weight": "[-36, +4]"},
        {"name": "d9_mkt_zb_rate + chinext_vs_ma20", "source": "全打分制炸板生态与创业板趋势连续分", "weight": "[-19.5, +6.5]"},
        {"name": "t1o_gap_pct + t1o_gap_vs_etf", "source": "T+1 09:25 微低开平开加分(+1.5)/高开>2.5%或暴跌<-4.5%重扣18分，零硬切", "weight": "[-24, +1.5]"},
    ],
    "whitelisted_v33_inst_chip": [
        {"name": "d11_fund_cnt_qoq (neg) + d11_pm_hold>=1", "source": "政策/轮动/主升浪 公募环比不扎堆(-QoQ加分)+Top50基金经理底仓", "weight": "[-3, +5]"},
        {"name": "d11_fund_cnt==0 (trap)", "source": "反指：零机构覆盖边角妖股扣分", "weight": -3.0},
    ],
}

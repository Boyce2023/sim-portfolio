#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
scorecards_e3.py — Progressive 0-100 Cross-Strategy Co-Evolution Scorecards for 「20cm 补涨」 (E3_CoEv).
100% Zero-Financial PIT (inherits V3.3 C_sec_lead, sw2_3layer_heat, US_chain_scissor,
S5a deadcat trap, E2 abnormal-vol headroom, KPL pulse, LHB/CS community traps).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _s(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(float)


def compute_e3_scorecards(df: pd.DataFrame) -> pd.DataFrame:
    """Attach progressive R3/R4/R5/R7/T1O 0-100 scorecards & positive/negative ablations."""
    out = df.copy()
    n = len(out)

    # --- Positive Cross-Strategy Alpha Components (V3.3 + E2 + KPL + Microstructure) ---
    # P1: Clean Efficiency & Low-Turnover Chip Lock (replaces banned PB penalty cleanly)
    dry_eff = np.clip((_s(df, "d10_ret_per_rturn_x_clv") - 0.005) / 0.018, 0.0, 1.0) * 14.0
    small_lock = np.clip((_s(df, "e3_small_rfmv_x_lock") - 0.18) / 0.30, 0.0, 1.0) * 8.0
    low_pos = np.clip((0.72 - _s(df, "d1_pos180")) / 0.55, 0.0, 1.0) * 9.0

    # P2: E2 -> E3 Headroom & Anti-Exhaustion Gift (hr10/hr30 headroom)
    hr30_p = np.clip((_s(df, "d2_hr30_t") - 1.65) / 0.25, 0.0, 1.0) * 8.0
    hr10_m = np.clip((_s(df, "d2_hr10_min10") - 0.65) / 0.25, 0.0, 1.0) * 6.0

    # P3: V3.3 C_sec_lead (Deep SW2 Drawdown + Intra-Sector Lag + Instant SW2 Thrust)
    csec_p = np.where(_s(df, "d4_c_sec_score") >= 10.0, 6.0, np.where(_s(df, "d4_c_sec_score") >= 0.0, 2.5, 0.0))
    sw2_dd_p = np.clip((-_s(df, "d4_sw2_dd120") - 0.05) / 0.16, 0.0, 1.0) * 7.0
    lag_in_sec = np.clip((0.06 - _s(df, "d4_r20_ex_sw2")) / 0.18, 0.0, 1.0) * 7.0
    sw2_r1_p = np.clip((_s(df, "d4_sw2_r1") - 0.005) / 0.025, 0.0, 1.0) * 5.0

    # P4: V3.3 SW2 3-Layer Institutional Lead Heat & US Supply-Chain Scissor
    inst3_p = np.clip((_s(df, "d5_inst3_t1") + 0.10) / 1.10, 0.0, 1.0) * 5.0 + _s(df, "d5_gold_20d_t1") * 3.0
    us_scis = np.clip((_s(df, "d6_us_scissor_20d") + 0.04) / 0.18, 0.0, 1.0) * 6.0
    etf_spk = np.clip((_s(df, "d6_etf22_amt_spike") - 0.95) / 0.45, 0.0, 1.0) * 5.0

    # P5: KPL Theme Dragon & Macro Ecology
    th_r1_p = np.clip((_s(df, "d7_th_ew_r1") - 0.005) / 0.030, 0.0, 1.0) * 6.0
    kpl_pulse = np.where(_s(df, "d7_kpl_in20d") >= 1.0, 3.0, 0.0) + np.where(_s(df, "d7_th_bj_peer_up") > 0.5, 2.0, 0.0)

    # --- 2nd-Order Cross-Strategy Interactions (Module 3) ---
    int_dry_room = np.clip((_s(df, "d10_dry_x_hr10_x_nolhasa") - 0.25) / 0.30, 0.0, 1.0) * 9.0
    int_csec_catch = np.clip(_s(df, "e3_csec_catchup_spread") / 0.035, 0.0, 1.0) * 5.0
    int_us_20cm = np.clip(_s(df, "e3_us_20cm_firstmove") / 0.0025, 0.0, 1.0) * 4.0
    int_anti_crowd = np.clip((_s(df, "d10_anti_crowd_acc_smallrfm") - 0.25) / 0.45, 0.0, 1.0) * 5.0
    int_zt20_eco = np.clip((_s(df, "e3_zt20_eco_x_ret_turn") - 0.003) / 0.010, 0.0, 1.0) * 4.0

    # --- Reverse / Anti-Indicator Trap Deductions (Module 1: Negative Weights) ---
    trap_turn = np.clip((_s(df, "d1_real_turn") - 18.0) / 18.0, 0.0, 1.0) * 14.0
    trap_chase = np.clip((_s(df, "d1_bias_ma20") - 0.09) / 0.12, 0.0, 1.0) * 10.0
    trap_s5a = _s(df, "d6_s5a_strict") * 12.0 + _s(df, "d10_s5a_x_highpos_trap") * 6.0
    trap_lhasa = np.clip(_s(df, "d3_lhasa_max_10d") / 0.25, 0.0, 1.0) * 10.0 + _s(df, "d3_lhb_surf_trap") * 6.0
    trap_clx = _s(df, "d1_clx_mine") * 10.0 + np.clip((_s(df, "d1_upper_shadow") - 0.45) / 0.35, 0.0, 1.0) * 6.0
    trap_crowd_xq = _s(df, "d8_xq_crowd_trap") * 8.0 + np.clip((_s(df, "d8_ir_denial_30d")), 0.0, 2.0) * 5.0
    trap_bj_drain = np.clip((_s(df, "d9_bj_ew_r20") - 0.03) / 0.08, 0.0, 1.0) * 7.0
    trap_kpl_crowd = np.clip((_s(df, "d10_csrk_d7_kpl_elo_5d") - 0.72) / 0.25, 0.0, 1.0) * 7.0
    trap_amt_bloat = np.clip((_s(df, "d1_amt_yi") - 6.0) / 8.0, 0.0, 1.0) * 6.0

    pos_core = dry_eff + small_lock + low_pos + hr30_p + hr10_m + csec_p + sw2_dd_p + lag_in_sec + sw2_r1_p + inst3_p + us_scis + etf_spk + th_r1_p
    inter_core = int_dry_room + int_csec_catch + int_us_20cm + int_anti_crowd + int_zt20_eco + kpl_pulse
    neg_traps = trap_turn + trap_chase + trap_s5a + trap_lhasa + trap_clx + trap_crowd_xq + trap_bj_drain + trap_kpl_crowd + trap_amt_bloat

    # Base 38 + Pos -> v1 (R3); Base 48 + Pos - Traps -> v2 (R4); Base 42 + Pos + Inter - Traps -> v3 (R5)
    sc_v1 = np.clip(32.0 + pos_core * 0.75, 0.0, 100.0)
    sc_v2 = np.clip(44.0 + pos_core * 0.72 - neg_traps * 0.85, 0.0, 100.0)
    sc_v3 = np.clip(38.0 + pos_core * 0.62 + inter_core * 0.90 - neg_traps * 0.92, 0.0, 100.0)

    # Pure ablation scorecards (Pos-Only vs RevTrap-Only vs Full 3-Layer)
    sc_pos_only = np.clip(38.0 + pos_core * 0.62 + inter_core * 0.75, 0.0, 100.0)
    neg_soft = (
        np.clip((_s(df, "d1_real_turn") - 7.0) / 18.0, 0.0, 1.5) * 14.0
        + np.clip((_s(df, "d1_bias_ma20") - 0.05) / 0.14, 0.0, 1.2) * 10.0
        + _s(df, "d6_s5a_strict") * 12.0 + _s(df, "d10_s5a_x_highpos_trap") * 6.0
        + np.clip(_s(df, "d3_lhasa_max_10d") / 0.25, 0.0, 1.0) * 10.0 + _s(df, "d3_lhb_surf_trap") * 6.0
        + _s(df, "d1_clx_mine") * 10.0 + np.clip((_s(df, "d1_upper_shadow") - 0.25) / 0.40, 0.0, 1.0) * 6.0
        + _s(df, "d8_xq_crowd_trap") * 8.0 + np.clip((_s(df, "d8_ir_denial_30d")), 0.0, 2.0) * 5.0
        + np.clip((_s(df, "d9_bj_ew_r20") - 0.01) / 0.08, 0.0, 1.0) * 7.0
        + np.clip((_s(df, "d10_csrk_d7_kpl_elo_5d") - 0.50) / 0.45, 0.0, 1.0) * 7.0
        + np.clip((_s(df, "d1_amt_yi") - 2.0) / 8.0, 0.0, 1.0) * 6.0
    )
    sc_neg_only = np.clip(95.0 - neg_soft, 0.0, 100.0)

    # R7+R8 100% Score-Only Board / Cap / Launch / Ecology Adjustment (ZERO extra hard cuts!)
    eco_ok = (
        ((_s(df, "d9_chinext_vs_ma20") > -0.04) | (_s(df, "d9_csi1000_dd20") <= -0.11))
        & (_s(df, "d9_mkt_dt_tot") < 35.0)
        & (_s(df, "d9_mkt_zb_rate") < 0.45)
        & (_s(df, "d9_mkt_zb20_rate") > 0.001)
    )
    eco_score = np.where(eco_ok, 2.0, -20.0) + np.where(_s(df, "d9_mkt_ew_r5") < -0.06, -8.0, 0.0)
    cap_liq_score = (
        np.where(_s(df, "d1_fmv_yi") <= 65.0, 2.5, np.where(_s(df, "d1_fmv_yi") >= 100.0, -14.0, 0.0))
        + np.where(_s(df, "d1_ret1") < 0.050, -3.0, 1.0)
        + np.where(_s(df, "d1_amt_yi") < 0.50, -2.5, 0.5)
    )
    sc_v4_r7 = np.clip(sc_v3 + cap_liq_score, 0.0, 100.0)
    sc_final = np.clip(sc_v3 + cap_liq_score + eco_score, 0.0, 100.0)

    # T+1 09:25 Open-Confirmation Veto Overlay (strictly causal gap & open-vs-ETF risk scoring, zero hard cut!)
    t1_gap = _s(df, "t1o_gap_pct")
    t1_vs_etf = _s(df, "t1o_gap_vs_etf")
    t1_veto = np.where((t1_gap > 0.038) | (t1_gap < -0.010), -20.0, 0.0) + np.where(t1_vs_etf < -0.015, -6.0, 0.0)
    sc_t1o = np.clip(sc_final + t1_veto, 0.0, 100.0)

    # Whitelisted V3.3 Inst-Chip Co-Evolution Upgrade (fund_cnt + top50_pm, strictly 0 financials/valuations/preann)
    inst_pos = (
        _s(df, "d11_pm_newface_anti_old") * 3.0
        + np.clip((_s(df, "d11_inst_clean_x_csec") - 0.35) / 1.15, 0.0, 1.0) * 2.5
    )
    inst_neg = (
        np.where(_s(df, "d11_fund_cnt") <= 0.5, 3.5, 0.0)
        + np.where((_s(df, "d11_fund_cnt") >= 45.0) & (_s(df, "d11_fund_cnt_qoq") > 2.0), 3.0, 0.0)
    )
    sc_inst_final = np.clip(sc_final - 0.5 + inst_pos - inst_neg, 0.0, 100.0)
    sc_inst_t1o = np.clip(sc_inst_final + t1_veto, 0.0, 100.0)

    # Within-day tie breaker
    tie_coev = (
        _s(df, "d10_dry_x_hr10_x_nolhasa") * 0.45
        + _s(df, "d10_ret_per_rturn_x_clv") * 15.0
        + np.clip(sc_final / 100.0, 0.0, 1.0) * 0.30
    )

    out["sc_e3_naive"] = np.clip(50.0 + _s(df, "d1_ret1") * 120.0 - _s(df, "d1_pos180") * 12.0, 0.0, 100.0)
    out["sc_e3_v1_r3"] = sc_v1
    out["sc_e3_v2_r4"] = sc_v2
    out["sc_e3_v3_r5"] = sc_v3
    out["sc_e3_pos_only"] = sc_pos_only
    out["sc_e3_neg_only"] = sc_neg_only
    out["sc_e3_v4_r7"] = sc_v4_r7
    out["sc_e3_final"] = sc_final
    out["sc_e3_t1o_final"] = sc_t1o
    out["sc_e3_inst_final"] = sc_inst_final
    out["sc_e3_inst_t1o_final"] = sc_inst_t1o
    out["tie_coev"] = tie_coev
    return out


E3_SCORECARD_SPEC: dict[str, list[dict[str, object]]] = {
    "positive_pillars": [
        {"name": "d10_ret_per_rturn_x_clv", "source": "低换手拉升效率", "weight": 14.0},
        {"name": "e3_small_rfmv_x_lock", "source": "真流通小盘高锁仓", "weight": 8.0},
        {"name": "d1_pos180 (low)", "source": "180d低位弹性", "weight": 9.0},
        {"name": "d2_hr30_t + d2_hr10_min10", "source": "缩量二波互哺_异动安全空间", "weight": 14.0},
        {"name": "d4_c_sec_score + d4_sw2_dd120 + d4_r20_ex_sw2", "source": "政策_C_sec_lead深跌补涨+板块内滞后", "weight": 25.0},
        {"name": "d5_inst3_t1 + d5_gold_20d_t1", "source": "轮动/主升浪_申万三层机构先导热度", "weight": 8.0},
        {"name": "d6_us_scissor_20d + d6_etf22_amt_spike", "source": "美股映射剪刀差+ETF放量", "weight": 11.0},
        {"name": "d7_th_ew_r1 + d7_kpl_in20d", "source": "KPL热点脉冲与主题共振", "weight": 6.0},
    ],
    "second_order_interactions": [
        {"name": "d10_dry_x_hr10_x_nolhasa", "source": "缩量×异动空间×低拉萨", "weight": 9.0},
        {"name": "e3_csec_catchup_spread", "source": "C_sec_lead×个股相对板块补涨剪刀差", "weight": 5.0},
        {"name": "e3_us_20cm_firstmove", "source": "美股链×低位×20cm首动", "weight": 4.0},
        {"name": "d10_anti_crowd_acc_smallrfm", "source": "低雪球拥挤×真小盘吸筹", "weight": 5.0},
        {"name": "e3_zt20_eco_x_ret_turn", "source": "昨日20cm溢价生态×换手效率", "weight": 4.0},
    ],
    "reverse_traps_negative": [
        {"name": "d1_real_turn (high)", "source": "真换手过热反杀", "weight": -14.0},
        {"name": "d1_bias_ma20 (high)", "source": "短线乖离透支反指", "weight": -10.0},
        {"name": "d6_s5a_strict + highpos_trap", "source": "老龙反包避雷器(S5a)", "weight": -18.0},
        {"name": "d3_lhasa_max_10d + d3_lhb_surf_trap", "source": "龙虎榜拉萨散户/一日游反指", "weight": -16.0},
        {"name": "d1_clx_mine + upper_shadow", "source": "高位天量上影避雷", "weight": -16.0},
        {"name": "d8_xq_crowd_trap + d8_ir_denial_30d", "source": "雪球拥挤+互动易辟谣扣分", "weight": -18.0},
        {"name": "d9_bj_ew_r20 (high)", "source": "北证30cm虹吸抽血反指", "weight": -7.0},
        {"name": "d10_csrk_d7_kpl_elo_5d", "source": "KPL高热拥挤滞后接盘反指", "weight": -7.0},
        {"name": "d1_amt_yi (bloat)", "source": "大额放量滞涨扣分", "weight": -6.0},
    ],
    "score_only_regime_and_t1o": [
        {"name": "eco_ok + mkt_ew_r5", "source": "全打分制生态护栏(零硬切：破位/高炸板/冰点扣20至28分)", "weight": "[-28, +2]"},
        {"name": "d1_fmv_yi + d1_ret1 + d1_amt_yi", "source": "全打分制市值(>=100亿扣14分)/起爆强度/流动性阶梯分", "weight": "[-19.5, +4]"},
        {"name": "t1o_gap_pct + t1o_gap_vs_etf", "source": "T+1 09:25 风险扣分(<-1%或>+3.8%扣20分，弱于ETF<-1.5%扣6分，零硬切)", "weight": "[-26, 0]"},
    ],
    "whitelisted_v33_inst_chip": [
        {"name": "d11_pm_newface_anti_old + d11_inst_clean_x_csec", "source": "政策/轮动/主升浪 Top50基金经理新面孔破冰×低拥挤吸筹", "weight": 5.5},
        {"name": "d11_fund_cnt==0 | crowded_add", "source": "反指：零机构覆盖(-3.5)与高位公募扎堆增持(-3.0)", "weight": -6.5},
    ],
}

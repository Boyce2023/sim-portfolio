#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
scorecard_definitions.py
Shared 0-100 deterministic institutional Beta scorecards across historical backtest (step2)
AND live Monday runner (live_scorecard_runner_20261127.py) -> 100% parity, zero lookahead!

Strategies (6 complementary institutional Beta modules, 4-6 crisp components each = 100 pts):
1. IB1_PolicySurge      : Policy-bottom / Surge-Week1 institutional reversal grab (20cm edge + oversold + red-team clean)
2. IB2_MainTrend        : Two-Stage Fine Sub-Industry Main-Trend #1 Leader Rider (20-60d+ slow push + 3-stmt order accel)
3. IB3_SubBetaRotation  : Two-Stage Fine Sub-Industry #1 Leader Rotation ("大 Beta 内切小 Beta 轮动", Stage1 Top12% SW3 -> Stage2 #1 leader)
4. IB4_USMappingScissor : Overseas Supply Chain Mapping Scissor + Anti-Crowd x PV Triple Synergy
5. IB5_SlowBullQuality  : Slow-Bull Valuation Residual (GP_Yield/RevPS) & Wave-2 Shrinking-Volume Pullback
6. IB6_30cmPolicyRocket : 30cm BSE Policy-Rocket Independent Satellite (strict regime gate + liquidity >=5000万 + auto-cash)

All strategies enforce astock2 Red-Team Risk Gates:
- Anti-crowding hard cap: hold_pct_float < 25.0%
- Notice toxicity / unlock / executive resignation gate (f2_reg_tox_120d / f2_not_unlock_20d / not_resign_45d; heavy penalty on active reduce_60d)
- Single-quarter GM collapse + negative OCF quality veto (f2_trap_gm_collapse_h09 >= 1 with OCF/NP < 0 OR GM_qoq < -5pp & OCF < 0)
"""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata

STRAT_IDS = [
    "IB1_PolicySurge",
    "IB2_MainTrend",
    "IB3_SubBetaRotation",
    "IB4_USMappingScissor",
    "IB5_SlowBullQuality",
    "IB6_30cmPolicyRocket",
]

SCORECARD_METADATA = {
    "IB1_PolicySurge": {
        "cn_name": "政策底首周机构中军抢筹打分表",
        "horizon": "10-20d",
        "target_regime": "SURGE_WEEK1 / WAVE2_REIGNITE / 高放量脉冲 (mkt_amt_ratio20>=1.25 & is_beta_on)",
        "gap_gate": [-0.03, 0.05],
        "preferred_exit": "Fixed_20d (实证5Y最优) / Fixed_10d",
        "weights": {
            "1_景气成长与估值剪刀差(rev/deduct_np/RevPS/preann)": 25,
            "2_起爆细分子行业与20cm弹性(sw3_ignit/in_sw3/20cm)": 22,
            "3_机构流动性与反过度拥挤(amt20/mcap甜区/LHB/低拥挤)": 18,
            "4_左侧超跌修复空间(c_ma60/ret_20d_pre未透支)": 20,
            "5_温和放量非一字阳线(amt_spike/不封板大阳)": 15,
        },
        "hard_gates": [
            "非BJ, 非ST, list_days>=120, amt20>=3亿, float_mv>=80亿(实盘>=100亿)",
            "ret_1d>=+2%, amt_spike<2.50, hold_pct_float<25%, 无单季毛利骤降+负OCF恶化",
            "实盘全量开启120d公告黑名单(监管/解禁/辞任/减持)",
        ],
    },
    "IB2_MainTrend": {
        "cn_name": "两阶段细分子行业主升总龙头打分表",
        "horizon": "20-60d+",
        "target_regime": "is_beta_on==1 (尤适 DUAL_ENGINE / INDUSTRY_CYCLE / 主升浪)",
        "gap_gate": [-0.03, 0.06],
        "preferred_exit": "MA20_1d (实证1仓最优) / MA20_2d (3仓优选)",
        "weights": {
            "1_Stage1_细分子行业景气起爆(sw3_ignit/sw2_prosperity)": 22,
            "2_Stage2_子行业内部龙一强度与站上均线(in_sw3_ret20/ret5/放量)": 24,
            "3_三表先导订单与业绩加速度(CL_qoq/RevAccel/GPYield/预增)": 24,
            "4_机构容量与无脉冲趋势(in_sw3_fmv/amt20/rzye_amt20/no_climax)": 16,
            "5_买方关注与低公募拥挤(ir_prosperity/LHB/anti_crowd)": 14,
        },
        "hard_gates": [
            "Stage1: sw3_ignit_score>=0.75 (Top25%起爆细分) 或 sw2_sector_score>=0.80",
            "Stage2: (in_sw3_ret20>=0.65 或 in_sw3_ret5>=0.72&ret20>=0.50) & c_ma20>=-2% & zt_cnt_5d<=2",
            "非BJ, list_days>=120, amt20>=3亿, float_mv>=60亿且(>=100亿或细分市值前35%)",
            "Red-Team: hold_pct_float<25%, 无毛利崩溃+负OCF (实盘+120d公告黑名单)",
        ],
    },
    "IB3_SubBetaRotation": {
        "cn_name": "大Beta内切小Beta轮动（两阶段细分子行业龙一轮动器）",
        "horizon": "10-30d (Regime_Defense / Hyst_Swap_15 / Fixed_10d)",
        "target_regime": "is_beta_on==1 (大Beta开火期内的高频小Beta切换核心)",
        "gap_gate": [-0.03, 0.06],
        "preferred_exit": "Regime_Defense / Fixed_10d (OOS爆发) / Hyst_Swap_15 (协同Router最优)",
        "weights": {
            "1_Stage1_小Beta细分起爆动量(sw3_ignit+sw2_combo_lag20)": 28,
            "2_Stage2_子行业龙一RS与扩散卡位(in_sw3_ret20/ret5/in_sw3_fmv/L2扩散)": 28,
            "3_订单与盈利剪刀差验证(CL_qoq/RevPS_scissor/RevAccel/preann)": 20,
            "4_非连板放量与流动性未枯竭(amt_spike/amt20_60/no_climax20)": 14,
            "5_买方催化与反公募拥挤(anti_crowd_cnt_qoq/ir/LHB)": 10,
        },
        "hard_gates": [
            "Stage1: 严格锁死 sw3_ignit_score>=0.78 (全市场Top22%机构容量级起爆细分子行业)",
            "Stage2: (in_sw3_ret20>=0.65 或 in_sw3_ret5>=0.72&ret20>=0.50) & in_sw3_fmv>=0.40 & c_ma20>=-2%",
            "非BJ, list_days>=120, amt20>=2.5亿, float_mv>=50亿, amt20_60>=0.75, zt_cnt_5d<=2",
            "Red-Team: hold_pct_float<25%, 无毛利崩溃+负OCF (实盘+120d公告黑名单)",
        ],
    },
    "IB4_USMappingScissor": {
        "cn_name": "海外映射滞涨剪刀差与M3三重共振打分表",
        "horizon": "20-40d",
        "target_regime": "is_beta_on==1 (DUAL_ENGINE / INDUSTRY_CYCLE / 美股硬科技映射窗口)",
        "gap_gate": [-0.03, 0.06],
        "preferred_exit": "Trail_12pct (实证最优) / MA20_2d",
        "weights": {
            "1_海外链滞涨剪刀差与AI光映射(us_lag_20d/60d/ai_optic_ex20)": 30,
            "2_反公募过度拥挤(anti_crowd_cnt_qoq/anti_crowd_hp, M3协同核)": 20,
            "3_细分子行业起爆与量价同步(sw3_ignit/ret_vol_corr20/in_sw3_ret20)": 20,
            "4_海外链订单与景气剪刀差(CL_qoq/RevAccel/RevPS_scissor)": 18,
            "5_低特质波动与机构流动性(neg_ivol_60d/amt20)": 12,
        },
        "hard_gates": [
            "us_chain_id>=0 (真正隶属AI算力光模块/半导体/电网/铜金油/果链/医药海外映射链)",
            "f5_us_lag_scissor_20d > -0.15 且 c_ma20>=-3% (确认趋势企稳不接飞刀)",
            "非BJ, list_days>=120, amt20>=2.5亿, float_mv>=60亿, zt_cnt_5d<=2, Red-Team全过",
        ],
    },
    "IB5_SlowBullQuality": {
        "cn_name": "缓涨慢牛动态估值残差与二波回踩打分表",
        "horizon": "20-60d",
        "target_regime": "SLOW_TREND_BULL / WAVE2_REIGNITE / DEFENSIVE_FLAT (is_beta_on==1)",
        "gap_gate": [-0.03, 0.05],
        "preferred_exit": "Regime_Defense (全5期正收益最优) / Hyst_Swap_15",
        "weights": {
            "1_动态估值残差与毛利性价比(gp_yield_3y/RevPS_scissor/pb_roe_resid)": 25,
            "2_三表订单与现金流质量(CL_qoq/FCF_rev/OCF_NP)": 22,
            "3_二波缩量回踩均线蓄势(wave2_ma30_dry_combo/chip_conc_250d)": 20,
            "4_低特质波动与无脉冲吸筹(neg_ivol_60d/no_climax_120d)": 18,
            "5_稳健融资杠杆比与行业协同(rzye_to_amt20/sw3_ignit)": 15,
        },
        "hard_gates": [
            "非BJ, list_days>=120, amt20>=2.5亿, float_mv>=80亿",
            "rev_q_yoy>=0% & deduct_eps_yoy>=-10% & c_ma60>=-8% & c_ma20>=-5% (剔除零增长躺平银行)",
            "Red-Team: hold_pct_float<25%, 无毛利崩溃+负OCF (实盘+120d公告黑名单)",
        ],
    },
    "IB6_30cmPolicyRocket": {
        "cn_name": "政策反转期30cm北交所高弹性独立卫星打分表",
        "horizon": "5-15d",
        "target_regime": "STRICT POLICY SWITCH ONLY (POLICY/DUAL & SURGE/WAVE2 或 bj30_amt>=80亿&r5>=3%; 其余时段强制空仓!)",
        "gap_gate": [-0.03, 0.08],
        "preferred_exit": "MA10_1d (实证最优) / MA20_2d",
        "weights": {
            "1_盈利成长与毛利估值性价比(gp_yield_3y/rev_q_yoy/deduct_eps_yoy/CL_qoq)": 30,
            "2_北交所核心流动性承载(amt20_rank/float_mv)": 25,
            "3_海外映射与细分子行业景气(us_lag_20d/sw3_ignit)": 25,
            "4_趋势动量与低波控险(ret_20d/amt_spike/neg_ivol_60d)": 20,
        },
        "hard_gates": [
            "board_type==2 (30cm北交所), amt20>=0.5亿 (5000万硬门槛), list_days>=60",
            "strict_policy_switch==1 (狂热/慢牛/Beta关闭期间自动切现金)",
            "Red-Team: hold_pct_float<25%, 无毛利崩溃+负OCF (实盘+120d公告黑名单)",
        ],
    },
}


def _rank_on_mask(arr: np.ndarray, mask: np.ndarray, default_val: float = 0.40) -> np.ndarray:
    """Fast percentile rank in (0, 1] evaluated over `mask & isfinite(arr)`; NaN filled cleanly."""
    out = np.full(len(arr), np.float32(default_val), dtype=np.float32)
    ok = mask & np.isfinite(arr)
    k = int(ok.sum())
    if k >= 5:
        out[ok] = (rankdata(arr[ok], method="average") / float(k)).astype(np.float32)
    return out


def score_day_all_strategies(
    v: dict[str, np.ndarray],
    top_k: int = 30,
    use_cninfo_gates: bool = True,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """
    Score all 6 institutional Beta strategies on a single day's 1D cross-section vector dict `v`.
    When use_cninfo_gates=False (main historical 2015-2026 backtests), avoids the 75x CNINFO notice
    coverage jump between 2022-2024 and 2025-2026 while keeping uniform 2015-2026 PV/3-stmt/fund/GM
    gates active. When use_cninfo_gates=True (2025-2026 ablation & Monday live runner), activates
    full CNINFO blacklist vetoes (real_reg_tox, unlock20d, resign45d, reduce60d).
    """
    N = len(v["ret_1d"])
    trad = v["tradable_T"].astype(bool)
    is_st = v["is_st"].astype(bool)
    is_bj = v["is_bj"].astype(bool)
    is_20 = v["is_20cm"].astype(bool)
    ldays = np.nan_to_num(v["days_listed"], nan=0.0)
    fmv = np.nan_to_num(v["float_mv_yi"], nan=0.0)
    amt20 = np.nan_to_num(v["amt20_yi"], nan=0.0)
    amt20_60 = np.nan_to_num(v["amt20_60_ratio"], nan=0.8)
    amt_spk = np.nan_to_num(v["amt_spike_t0"], nan=1.0)
    zt_5d = np.nan_to_num(v["zt_cnt_5d"], nan=0)
    is_zt = v["is_zt_t0"].astype(bool)
    r1 = np.nan_to_num(v["ret_1d"], nan=0.0)
    r5 = np.nan_to_num(v["ret_5d"], nan=0.0)
    r20 = np.nan_to_num(v["ret_20d"], nan=0.0)
    r20_pre = np.nan_to_num(v["ret_20d_pre"], nan=0.0)
    cma20 = np.nan_to_num(v["c_ma20"], nan=-1.0)
    cma60 = np.nan_to_num(v["c_ma60"], nan=-1.0)

    # Universal Red-Team Risk Veto (ZERO lookahead)
    hp = np.nan_to_num(v["hold_pct_float"], nan=0.0)
    reg_tox = np.nan_to_num(v["f2_reg_tox_120d"], nan=0.0)
    unlock20 = np.nan_to_num(v["f2_not_unlock_20d"], nan=0.0)
    reduce60 = np.nan_to_num(v["f2_not_reduce_60d"], nan=0.0)
    resign45 = v["not_resign_45d"].astype(bool)
    gm_trap = np.nan_to_num(v["f2_trap_gm_collapse_h09"], nan=0.0)
    gm_qoq = np.nan_to_num(v["f2_gm_q_chg_qoq"], nan=0.0)
    ocf_np = np.nan_to_num(v["f2_ocf_ttm_to_np_ttm"], nan=0.5)
    np_qoq = np.nan_to_num(v["f1_np_qoq"], nan=0.0)

    # Hard veto: >=25% fund float crowding & Q3 GM collapse + neg OCF (100% density uniform 2015-2026)
    # Optional CNINFO notice vetoes (real_tox, unlock20d, resign45d, reduce60d) controlled by use_cninfo_gates
    gm_ocf_bad = ((gm_trap >= 1.0) & (ocf_np < 0.0)) | ((gm_qoq < -5.0) & (np_qoq < -20.0) & (ocf_np < 0.0))
    rt_clean = trad & (~is_st) & (hp < 25.0) & (~gm_ocf_bad)
    if use_cninfo_gates:
        rt_clean = rt_clean & (reg_tox <= 0.0) & (unlock20 <= 0.0) & (~resign45)

    red_penalty = (
        np.where(gm_trap >= 1.0, -4.0, 0.0)
        + np.where((gm_qoq < -5.0) & (np_qoq < -20.0), -8.0, 0.0)
        + (np.where(reduce60 > 0.0, -6.0, 0.0) if use_cninfo_gates else 0.0)
    )

    # Common rank denominator pool for main A-shares & separate BSE pool
    main_rank_pool = rt_clean & (~is_bj) & (ldays >= 120) & (amt20 >= 2.0) & (fmv >= 50.0)
    bj_rank_pool = rt_clean & is_bj & (ldays >= 60) & (amt20 >= 0.5)

    # Precompute cross-sectional ranks once over main_rank_pool (blazingly fast!)
    rk_cl = _rank_on_mask(v["f1_cl_qoq"], main_rank_pool, 0.40)
    rk_rev_acc = _rank_on_mask(v["f1_rev_yoy_chg_ytd"], main_rank_pool, 0.40)
    rk_gp3y = _rank_on_mask(v["f3_gp_yield_pct_3y"], main_rank_pool, 0.45)
    rk_sciss = _rank_on_mask(v["f3_rev_vs_ps_scissor_a03"], main_rank_pool, 0.45)
    rk_pbroe = _rank_on_mask(v["f3_cheap_pb_roe_resid"], main_rank_pool, 0.45)
    rk_fcf = _rank_on_mask(v["f1_fcf_to_rev_ttm"], main_rank_pool, 0.45)
    rk_ocfnp = _rank_on_mask(v["f2_ocf_ttm_to_np_ttm"], main_rank_pool, 0.45)
    rk_sw3 = np.clip(np.nan_to_num(v["sw3_ignit_score"], nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_sw2 = np.clip(np.nan_to_num(v["sw2_sector_score"], nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_sw2_lag = _rank_on_mask(v["f6_sw2_combo_x_lag20"], main_rank_pool, 0.45)
    rk_in3_r20 = np.clip(np.nan_to_num(v["in_sw3_ret20_rank"], nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_in3_r5 = np.clip(np.nan_to_num(v["in_sw3_ret5_rank"], nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_in3_fmv = np.clip(np.nan_to_num(v["in_sw3_fmv_rank"], nan=0.40), 0.0, 1.0).astype(np.float32)
    rk_diff40 = _rank_on_mask(v["f9_l2_diffusion_lag_40d"], main_rank_pool, 0.45)
    rk_ivol = _rank_on_mask(v["f8_neg_ivol_60d"], main_rank_pool, 0.45)
    rk_noclim120 = _rank_on_mask(v["f2_no_climax_ratio_120d"], main_rank_pool, 0.45)
    rk_noclim20 = _rank_on_mask(v["f2_no_climax_ratio_20d"], main_rank_pool, 0.45)
    rk_rvc20 = _rank_on_mask(v["f2_ret_vol_corr_20d"], main_rank_pool, 0.45)
    rk_w2dry = _rank_on_mask(v["f10_wave2_ma30_dry_combo"], main_rank_pool, 0.40)
    rk_chip250 = _rank_on_mask(v["f7_chip_conc_250d"], main_rank_pool, 0.45)
    rk_rzamt = _rank_on_mask(v["f4_rzye_to_amt20"], main_rank_pool, 0.45)
    rk_amt20 = _rank_on_mask(amt20, main_rank_pool, 0.40)
    rk_ac_hp = _rank_on_mask(v["f6_anti_crowd_hp"], main_rank_pool, 0.50)
    rk_ac_qoq = _rank_on_mask(v["f6_anti_crowd_cnt_qoq"], main_rank_pool, 0.50)
    rk_ir = _rank_on_mask(v["f1_ir_prosperity_score_60d"], main_rank_pool, 0.45)
    rk_us20 = _rank_on_mask(v["f5_us_lag_scissor_20d"], main_rank_pool, 0.40)
    rk_us60 = _rank_on_mask(v["f5_us_lag_scissor_60d"], main_rank_pool, 0.40)
    rk_aiopt = _rank_on_mask(v["f5_ai_optic_ex20_x_ai"], main_rank_pool, 0.40)

    lhb = np.nan_to_num(v["f3_lhb_inst_net_60d_yi"], nan=0.0)
    pre_pos = (np.nan_to_num(v["f4_pre_pos_60d"], nan=0.0) > 0.5).astype(np.float32)
    not_ctr = (np.nan_to_num(v["f2_not_contract_60d"], nan=0.0) > 0.0).astype(np.float32)
    rev_qy = np.nan_to_num(v["f1_rev_q_yoy"], nan=-999.0)
    eps_qy = np.nan_to_num(v["f1_deduct_eps_yoy"], nan=-999.0)

    candidates = {}
    full_scores = {}

    def _pack(sid: str, elig: np.ndarray, raw_sc: np.ndarray):
        sc = np.where(elig, raw_sc, -1e4).astype(np.float32)
        full_scores[sid] = sc
        idx = np.flatnonzero(elig)
        if len(idx) == 0:
            candidates[sid] = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
            return
        vals = sc[idx]
        ord_i = np.argsort(-vals, kind="mergesort")[:top_k]
        candidates[sid] = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float32))

    # ------------------------------------------------------------------
    # 1. IB1_PolicySurge (5-20d Policy Bottom / Surge-Week1 Institutional Grab)
    # ------------------------------------------------------------------
    e1 = (
        rt_clean & (~is_bj) & (ldays >= 120)
        & (fmv >= 80.0) & (amt20 >= 3.0)
        & (r1 >= 0.02) & (amt_spk < 2.50)
    )
    # Comp 1 (25): Growth + Rev/PS Scissor + Positive Preann
    ib1_c1 = (
        np.where(rev_qy >= 20.0, 9.0, np.where(rev_qy >= 10.0, 5.5, np.where(rev_qy >= 0.0, 2.0, -3.0)))
        + np.where(eps_qy >= 30.0, 8.0, np.where(eps_qy >= 15.0, 5.0, np.where(eps_qy >= 0.0, 2.0, -3.0)))
        + 4.5 * rk_sciss + 3.5 * pre_pos
    )
    # Comp 2 (22): Fine SW3/SW2 Ignition + within-SW3 leadership + 20cm bounce elasticity
    ib1_c2 = 12.0 * np.maximum(rk_sw3, rk_sw2) + 5.0 * rk_in3_r20 + np.where(is_20, 5.0, 0.0)
    # Comp 3 (18): Liquidity depth + flexible mcap sweet zone + LHB + anti-crowding
    ib1_c3 = (
        np.where(amt20 >= 5.0, 6.0, 3.0)
        + np.where((fmv >= 100.0) & (fmv <= 800.0), 5.0, 2.5)
        + np.where(lhb >= 0.3, 4.0, np.where(lhb <= -1.0, -3.0, 1.0))
        + 3.0 * rk_ac_hp
    )
    # Comp 4 (20): Mean-reversion room (pullback below MA60 + not chased last 20d)
    ib1_c4 = (
        np.where(cma60 <= -0.08, 11.0, np.where(cma60 <= 0.0, 7.0, np.where(cma60 <= 0.12, 2.5, -4.0)))
        + np.where(r20_pre < -0.05, 9.0, np.where(r20_pre <= 0.06, 5.5, np.where(r20_pre <= 0.20, 1.0, -8.0)))
    )
    # Comp 5 (15): Moderate volume expansion + BigYang non-ZT structure (strongly favor buyable BigYang over sealed ZT)
    candle1 = np.where(
        is_20,
        np.where((~is_zt) & (r1 >= 0.08), 8.5, np.where(is_zt, 4.0, 3.5)),
        np.where((~is_zt) & (r1 >= 0.045), 8.0, np.where(is_zt, 3.5, 3.0)),
    )
    ib1_c5 = candle1 + np.where((amt_spk >= 1.10) & (amt_spk <= 1.95), 6.5, np.where(amt_spk < 2.35, 3.5, 1.0))
    _pack("IB1_PolicySurge", e1, ib1_c1 + ib1_c2 + ib1_c3 + ib1_c4 + ib1_c5 + red_penalty)

    # ------------------------------------------------------------------
    # 2. IB2_MainTrend (Two-Stage Fine Sub-Industry Main-Trend #1 Leader Rider)
    # ------------------------------------------------------------------
    # Stage 1: Top 25% igniting SW3 (or Top 20% SW2); Stage 2: within-SW3 leader, close near/above MA20, capacity
    e2 = (
        rt_clean & (~is_bj) & (ldays >= 120)
        & ((rk_sw3 >= 0.75) | (rk_sw2 >= 0.80))
        & ((rk_in3_r20 >= 0.65) | ((rk_in3_r5 >= 0.72) & (rk_in3_r20 >= 0.50)))
        & (cma20 >= -0.02)
        & (amt20 >= 3.0) & (amt20_60 >= 0.70)
        & (fmv >= 60.0) & ((fmv >= 100.0) | (rk_in3_fmv >= 0.65))
        & (zt_5d <= 2) & (amt_spk < 3.20)
    )
    ib2_c1 = 14.0 * rk_sw3 + 8.0 * rk_sw2_lag
    ib2_c2 = (
        11.0 * rk_in3_r20 + 6.0 * rk_in3_r5
        + np.where((amt_spk >= 1.10) & (amt_spk <= 2.60) & (r1 > 0.01), 7.0, np.where(cma60 > 0.0, 3.5, 1.0))
    )
    ib2_c3 = 9.0 * rk_cl + 6.0 * rk_rev_acc + 6.0 * np.maximum(rk_gp3y, rk_sciss) + 3.0 * np.maximum(pre_pos, not_ctr)
    ib2_c4 = 5.0 * rk_in3_fmv + 4.0 * rk_amt20 + 4.0 * rk_rzamt + 3.0 * rk_noclim120
    ib2_c5 = 6.0 * rk_ac_qoq + 5.0 * rk_ir + np.where(lhb > 0.2, 3.0, 0.5)
    _pack("IB2_MainTrend", e2, ib2_c1 + ib2_c2 + ib2_c3 + ib2_c4 + ib2_c5 + red_penalty)

    # ------------------------------------------------------------------
    # 3. IB3_SubBetaRotation (Two-Stage "大Beta内切小Beta轮动" #1 Leader Picker)
    # ------------------------------------------------------------------
    # Stage 1: Top 22% institutional igniting SW3 fine sub-industry (cnt>=4 & sum_amt20>=25亿)
    # Stage 2: #1/#2 leader within that SW3 (20d leader OR fresh 5d breakout leader) + top-60% size + c_ma20 >= -2%
    e3 = (
        rt_clean & (~is_bj) & (ldays >= 120)
        & (rk_sw3 >= 0.78)
        & ((rk_in3_r20 >= 0.65) | ((rk_in3_r5 >= 0.72) & (rk_in3_r20 >= 0.50)))
        & (rk_in3_fmv >= 0.40)
        & (cma20 >= -0.02)
        & (amt20 >= 2.5) & (amt20_60 >= 0.75)
        & (fmv >= 50.0) & (zt_5d <= 2) & (amt_spk < 3.20)
    )
    ib3_c1 = 19.0 * rk_sw3 + 9.0 * rk_sw2_lag
    ib3_c2 = 12.0 * rk_in3_r20 + 7.0 * rk_in3_r5 + 5.0 * rk_in3_fmv + 4.0 * rk_diff40
    ib3_c3 = 7.5 * rk_cl + 5.5 * rk_sciss + 4.5 * rk_rev_acc + 2.5 * pre_pos
    ib3_c4 = np.where((amt_spk >= 1.15) & (amt_spk <= 2.60) & (r1 > 0.0), 7.5, 2.5) + 4.0 * rk_noclim20 + np.where(amt20_60 >= 1.0, 2.5, 1.0)
    ib3_c5 = 5.0 * rk_ac_qoq + 3.5 * rk_ir + np.where(lhb > 0.2, 1.5, 0.0)
    _pack("IB3_SubBetaRotation", e3, ib3_c1 + ib3_c2 + ib3_c3 + ib3_c4 + ib3_c5 + red_penalty)

    # ------------------------------------------------------------------
    # 4. IB4_USMappingScissor (Overseas Supply Chain Lag Scissor + M3 Triple Synergy)
    # ------------------------------------------------------------------
    # Require cma20 >= -0.03 so we catch uptrend reversals rather than falling knives!
    us_cid = np.nan_to_num(v["us_chain_id"], nan=-1).astype(np.int8)
    us_lag20 = np.nan_to_num(v["f5_us_lag_scissor_20d"], nan=-9.0)
    e4 = (
        rt_clean & (~is_bj) & (ldays >= 120)
        & (us_cid >= 0)
        & (us_lag20 > -0.15)
        & (cma20 >= -0.03)
        & (amt20 >= 2.5) & (fmv >= 60.0) & (zt_5d <= 2)
    )
    ib4_c1 = 16.0 * rk_us20 + 7.0 * rk_us60 + 7.0 * rk_aiopt
    ib4_c2 = 12.0 * rk_ac_qoq + 8.0 * rk_ac_hp
    ib4_c3 = 8.0 * rk_sw3 + 6.0 * rk_rvc20 + 6.0 * rk_in3_r20
    ib4_c4 = 7.0 * rk_cl + 6.0 * rk_rev_acc + 5.0 * rk_sciss
    ib4_c5 = 7.0 * rk_ivol + 5.0 * rk_amt20
    _pack("IB4_USMappingScissor", e4, ib4_c1 + ib4_c2 + ib4_c3 + ib4_c4 + ib4_c5 + red_penalty)

    # ------------------------------------------------------------------
    # 5. IB5_SlowBullQuality (Slow Bull Dynamic Valuation Residual + Wave-2 Dry Pullback)
    # ------------------------------------------------------------------
    # Exclude stagnant zero-growth traps (require rev_q_yoy >= 0 & cma20 >= -0.05) so we avoid 4-year sleepy bank locks!
    e5 = (
        rt_clean & (~is_bj) & (ldays >= 120)
        & (amt20 >= 2.5) & (fmv >= 80.0)
        & (rev_qy >= 0.0) & (eps_qy >= -10.0)
        & (cma60 >= -0.08) & (cma20 >= -0.05)
        & (zt_5d <= 1) & (amt_spk < 2.50)
    )
    ib5_c1 = 10.0 * rk_gp3y + 9.0 * rk_sciss + 6.0 * rk_pbroe
    ib5_c2 = 9.0 * rk_cl + 7.0 * rk_fcf + 6.0 * rk_ocfnp
    ib5_c3 = 12.0 * rk_w2dry + 8.0 * rk_chip250
    ib5_c4 = 10.0 * rk_ivol + 8.0 * rk_noclim120
    ib5_c5 = 9.0 * rk_rzamt + 6.0 * np.maximum(rk_sw3, rk_sw2)
    _pack("IB5_SlowBullQuality", e5, ib5_c1 + ib5_c2 + ib5_c3 + ib5_c4 + ib5_c5 + red_penalty)

    # ------------------------------------------------------------------
    # 6. IB6_30cmPolicyRocket (BSE 30cm Policy-Surge Independent Satellite)
    # ------------------------------------------------------------------
    e6 = rt_clean & is_bj & (ldays >= 60) & (amt20 >= 0.5) & (zt_5d <= 2)
    bj_gp = _rank_on_mask(v["f3_gp_yield_pct_3y"], bj_rank_pool, 0.45)
    bj_rev = _rank_on_mask(v["f1_rev_q_yoy"], bj_rank_pool, 0.45)
    bj_eps = _rank_on_mask(v["f1_deduct_eps_yoy"], bj_rank_pool, 0.45)
    bj_cl = _rank_on_mask(v["f1_cl_qoq"], bj_rank_pool, 0.45)
    bj_amt = _rank_on_mask(amt20, bj_rank_pool, 0.45)
    bj_fmv = _rank_on_mask(fmv, bj_rank_pool, 0.45)
    bj_us = _rank_on_mask(v["f5_us_lag_scissor_20d"], bj_rank_pool, 0.45)
    bj_r20 = _rank_on_mask(r20, bj_rank_pool, 0.45)
    bj_ivol = _rank_on_mask(v["f8_neg_ivol_60d"], bj_rank_pool, 0.45)

    ib6_c1 = 10.0 * bj_gp + 8.0 * bj_rev + 6.0 * bj_eps + 6.0 * bj_cl
    ib6_c2 = 16.0 * bj_amt + 9.0 * bj_fmv
    ib6_c3 = 13.0 * bj_us + 12.0 * rk_sw3
    ib6_c4 = 10.0 * bj_r20 + 6.0 * bj_ivol + np.where((amt_spk >= 1.15) & (amt_spk <= 2.80), 4.0, 1.0)
    _pack("IB6_30cmPolicyRocket", e6, ib6_c1 + ib6_c2 + ib6_c3 + ib6_c4 + np.where(ldays >= 120, 3.0, 0.0) + red_penalty)

    return candidates, full_scores

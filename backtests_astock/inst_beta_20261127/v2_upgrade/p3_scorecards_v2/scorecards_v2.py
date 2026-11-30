#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
scorecards_v2.py
InstBeta V2.0 — 4-Domain Full-Fusion Deterministic Scorecards (0-100) + Regime Router V2.
Imported identically by BOTH historical backtests (`step3_run_v2_backtest_and_audit.py`)
AND live Monday runner (`step4_live_runner_v2_20261127.py`) -> guarantees 0.000000 parity,
zero lookahead, and zero yfinance/akshare dependency.

Fuses 4 Domains:
1) Domain 1 (Wave 2A): Institutional PV stability (`f8_neg_ivol_60d`, `f2_no_climax`, `w2_ma30_dry`, `chip_conc_250d`)
2) Domain 2 (Wave 2B): 3-Stmt Double Inflection & Order Accel + Within-SW2 CFP/PEG + Small-Beta SW3 Prosperity + Margin Lock (`f4_rzye_to_amt20`)
3) Domain 3 (Wave 2C): Orthogonal Alt-Data Steel Aces (`-f4_xq_cnt_60d`, `-f5_etf_all_concept_cnt_t1`, `f1_np_accel_streak`, `f6_rd049_us_vix_x_tech`, `-f1_ir_breadth_in_sw2_20d`, `-f5_stk_minus_pri_etf_60d_t1`, `-f5_bj_amt_share_t1`, `f5_stk_vs_20cm_leader_lag_5d`)
4) Domain 4 (Red-Team + V2 Infra): Strict unprofitable `-U/-UW` exclusion, Q3 GM+OCF collapse veto, >=25% fund crowding veto, live 120d CNINFO notice blacklist (`use_cninfo_gates=True` in OOS/Live, `False` in 2015-2026 main backtest), and SmartUnion multi-strategy Router V2 (`min_score=71.0`).
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

STRAT_IDS_V2 = [
    "IB1_PolicySurge",
    "IB2_MainTrend",
    "IB3_SubBetaRotation",
    "IB4_USMappingScissor",
    "IB5_SlowBullQuality",
    "IB6_30cmPolicyRocket",
]

SCORECARD_METADATA_V2 = {
    "version": "InstBeta_V2.0_FourDomain_FullFusion",
    "Regime_Router_V2": {
        "cn_name": "V2 四域全融合多策略总控路由器 (SmartUnion + Multi-Strategy Resonance)",
        "beta_valve": "V2_Valve_H_Cash1d (分板块10/20/30cm独立开关 + 15d政策底部快车道 + 冰点天量刹车 + 关阀1d清仓)",
        "entry_floor": 71.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit_1slot": "E7_Hybrid_Champion (FastCut7d-7% / BE+12%->-2% / WideTrail15%+MA30 / ClimaxDist / SmartSwap)",
        "preferred_exit_3slot": "E7_Hybrid_Champion (主推3仓) / V2_Valve_H_DynTier (防御低回撤档)",
        "blend_rules": {
            "SURGE_WEEK1_or_WAVE2_REIGNITE": "0.55*IB1 + 0.45*IB3 + 2.0 (双确认); 单通IB1或IB3-2",
            "INDUSTRY_CYCLE_or_MANIA_BULL": "0.55*IB3 + 0.30*IB2 + 0.15*max(IB4,IB3) + 2.0 (双确认); 单通IB3或IB2-2",
            "DUAL_ENGINE": "0.45*IB2 + 0.55*IB3 + 2.0 (双确认); 单通IB3-1或IB2-2",
            "SLOW_TREND_or_DEFENSIVE": "0.40*IB5 + 0.60*IB3 + 2.0 (双确认); 单通IB3-1或IB5-2",
        },
    },
    "IB1_PolicySurge": {
        "cn_name": "V2 政策底首周机构中军抢筹打分表",
        "horizon": "10-20d",
        "target_regime": "SURGE_WEEK1 / WAVE2_REIGNITE / V2 policy_rev_fast_lane==1",
        "entry_floor": 75.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "Fixed_20d (V2实证最优)",
        "weights": {
            "1_景气成长与预告隐含EP(rev/eps/RevPS/pre_ep[W2B])": 28,
            "2_起爆细分与20cm弹性(sw3_ignit/in_sw3/20cm)": 22,
            "3_流动性反拥挤与非主ETF超涨(amt20/mcap/LHB/stk_etf60[W2C])": 19,
            "4_左侧超跌修复空间(c_ma60/ret20_pre未透支)": 20,
            "5_温和放量非一字阳线(amt_spike/不封板大阳)": 11,
        },
        "v2_upgrades": [
            "硬剔除交易所未盈利 -U/-UW 壳股 (`is_u_pit`)",
            "+W2B `f5_pre_implied_ep` (+3.0 centered rank): 预告隐含收益率",
            "+W2C `-f5_stk_minus_pri_etf_60d_t1` (+1.5 centered rank): 防追高已透支主题ETF个股",
        ],
    },
    "IB2_MainTrend": {
        "cn_name": "V2 两阶段细分子行业主升总龙头打分表",
        "horizon": "20-60d+",
        "target_regime": "V2_Valve_H==1 (尤适 DUAL_ENGINE / INDUSTRY_CYCLE)",
        "entry_floor": 72.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "E7_Hybrid_Champion (1仓与3仓均全面碾压MA20)",
        "weights": {
            "1_Stage1_细分子行业景气起爆(sw3_ignit/sw3_prosperity[W2B]/sw2_lag)": 24,
            "2_Stage2_子行业龙一强度与站上均线(in_sw3_ret20/ret5/放量)": 24,
            "3_三表连加速与双拐点(CL/RevAccel/np_accel_streak[W2C]/dbl_inflect[W2B]/GP)": 25,
            "4_两融锁筹与机构容量(rz_amt20[W2B增强]/in_sw3_fmv/amt20/no_climax)": 16,
            "5_雪球极致反拥挤与调研LHB(anti_xq60[W2C]/ir/LHB)": 11,
        },
        "v2_upgrades": [
            "硬剔除交易所未盈利 -U/-UW 壳股 (`is_u_pit`)",
            "+W2B `f4_rzye_to_amt20` (+3.5 centered rank): 高融资锁仓低换手筹码加速",
            "+W2C `-f4_xq_cnt_60d` (+3.0 centered rank, default 0.65): 雪球60日热度反向排雷",
            "+W2C `f1_np_accel_streak` (+2.5 centered rank): 连续单季净利润加速连胜",
            "+W2B `f6_sw3_prosperity_combo` (+2.0 centered rank): 小Beta申万三级景气综合(C16=0.729)",
            "+W2B `f1_dbl_inflect_score` (+1.5 centered rank): 订单+毛利率双拐点",
        ],
    },
    "IB3_SubBetaRotation": {
        "cn_name": "V2 大Beta内切小Beta轮动（细分子行业龙一轮动器）",
        "horizon": "10-30d",
        "target_regime": "V2_Valve_H==1 (全天候主力轮动核心)",
        "entry_floor": 70.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "E7_Hybrid_Champion (1仓+2690.8%, Sh 1.53; 3仓+861.3%, Sh 1.46)",
        "weights": {
            "1_Stage1_小Beta细分起爆动量(sw3_ignit+sw2_combo_lag20)": 28,
            "2_Stage2_子行业龙一RS与扩散卡位(in_sw3_ret20/ret5/fmv/L2扩散)": 28,
            "3_订单与盈利剪刀差验证(CL_qoq/RevPS_scissor/RevAccel/preann)": 20,
            "4_非连板放量与流动性未枯竭(amt_spike/amt20_60/no_climax20)": 14,
            "5_买方催化与防蹭概念排雷(anti_concept[W2C]/anti_crowd/ir/LHB)": 10,
        },
        "v2_upgrades": [
            "硬剔除交易所未盈利 -U/-UW 壳股 (`is_u_pit`; 保留高增长扭亏真龙一不误杀22.6%大波段)",
            "+W2C `-f5_etf_all_concept_cnt_t1` (+2.0 centered rank, default 0.55): 多概念蹭热点反拥挤排雷",
        ],
    },
    "IB4_USMappingScissor": {
        "cn_name": "V2 海外映射滞涨剪刀差与M3三重共振打分表",
        "horizon": "20-40d",
        "target_regime": "V2_Valve_H==1 (DUAL_ENGINE / INDUSTRY_CYCLE / 美股映射)",
        "entry_floor": 65.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "E7_Hybrid_Champion",
        "weights": {
            "1_海外链滞涨剪刀差与AI光/VIX共振(us_lag/ai_optic[W2C增强]/vix_tech[W2C])": 34,
            "2_两融锁筹与反公募拥挤(rzye_amt20[W2B]/anti_crowd_qoq/hp)": 22,
            "3_细分子行业起爆与量价同步(sw3_ignit/ret_vol_corr20/in_sw3_ret20)": 18,
            "4_海外链订单毛利双拐点(dbl_inflect[W2B]/CL_qoq/RevAccel/RevPS)": 16,
            "5_低特质波动与机构流动性(neg_ivol_60d/amt20)": 10,
        },
        "v2_upgrades": [
            "硬剔除交易所未盈利 -U/-UW 壳股 (`is_u_pit`)",
            "+W2B `f4_rzye_to_amt20` (+3.5) + `f1_dbl_inflect_score` (+3.0)",
            "+W2C `f5_ai_optic_ex20_x_ai` (+2.0) + `f6_rd049_us_vix_x_tech` (+2.0)",
        ],
    },
    "IB5_SlowBullQuality": {
        "cn_name": "V2 缓涨慢牛动态现金流估值与二波回踩打分表",
        "horizon": "20-60d",
        "target_regime": "V2_Valve_H_tier==1 降仓防守档 / SLOW_TREND_BULL / DEFENSIVE_FLAT",
        "entry_floor": 75.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "E6_TimeStop_DeadMoney (V2实战最优; 替换静态PB/ROE后由-9.2%逆转为+273.5%)",
        "weights": {
            "1_动态现金流估值与营收PS剪刀差(gp3y/cfp_sw2[W2B]/rev_ps[W2B],减半PB/ROE)": 26,
            "2_三表订单与现金流质量(CL_qoq/FCF_rev/OCF_NP)": 22,
            "3_二波缩量回踩与筹码集中(wave2_ma30_dry_combo/chip_conc_250d)": 20,
            "4_低波动吸筹与调研反拥挤(neg_ivol/no_climax/anti_ir_breadth20[W2C])": 17,
            "5_稳健融资与行业协同(rzye_amt20/sw3_ignit)": 15,
        },
        "v2_upgrades": [
            "硬剔除交易所未盈利 -U/-UW 壳股 (`is_u_pit`)",
            "-3.0 削减 OOS 拖累的静态 `PB/ROE` 残差",
            "+W2B `f2_cfp_ttm_sw2_pct` (+2.0) + `f2_rev_vs_ps_scissors` (+2.0): 申万二级行业内自由现金流估值",
            "+W2C `-f1_ir_breadth_in_sw2_20d` (+2.5, default 0.50): 机构调研扎堆反拥挤",
        ],
    },
    "IB6_30cmPolicyRocket": {
        "cn_name": "V2 政策反转期30cm北交所高弹性独立卫星打分表",
        "horizon": "5-15d",
        "target_regime": "V2_Valve_H_30cm==1 (BJ>MA10 & 成交>=50亿 & 全市场占比<=2.5%防过热)",
        "entry_floor": 78.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "E7_Hybrid_Champion (125bps 魔鬼压测 5Y +62.9%, MDD -11.0%, Sh 0.79)",
        "weights": {
            "1_盈利成长与毛利估值性价比(gp_yield_3y/rev_q_yoy/deduct_eps/CL)": 28,
            "2_北交所成交占比逃顶反拥挤与流动性(amt20/fmv/anti_bj_share[W2C])": 27,
            "3_20cm领涨补涨剪刀差与海外映射(bj_vs_20cm_lag5[W2C]/us_lag/sw3)": 27,
            "4_趋势动量与低波控险(ret_20d/amt_spike/neg_ivol_60d)": 18,
        },
        "v2_upgrades": [
            "硬剔除未盈利 -U/-UW (`is_u_pit`)",
            "+W2C `-f5_bj_amt_share_t1` (+4.0 centered rank): 北交所单票成交拥挤逃顶雷达",
            "+W2C `f5_stk_vs_20cm_leader_lag_5d` (+5.0 centered rank): 30cm相对20cm龙头5日补涨剪刀差",
        ],
    },
}


def validate_live_input_integrity_v2(tf: pd.DataFrame) -> dict[str, float]:
    """Hard pre-scoring integrity gate: forbid silent NaN->0 pass-through on corrupt live snapshots."""
    n_tot = len(tf)
    if n_tot < 5200:
        raise RuntimeError(f"Live input integrity FAIL: total rows {n_tot} < 5200")
    act = tf[(tf["is_tradable"] == 1) & (tf["is_st_live"] == 0) & (tf["list_days_t0"] >= 120)]
    if len(act) < 4000:
        raise RuntimeError(f"Live input integrity FAIL: active mature rows {len(act)} < 4000")
    required_cols = [
        "close", "float_mv_yi", "amt20_yi_t0", "ret_t0", "ret_20d_t0", "c_ma20_t0",
        "sw3_ignit_score", "in_sw3_ret20_rank", "f1_cl_qoq", "f3_gp_yield_pct_3y",
        "f8_neg_ivol_60d", "hold_pct_float",
        "f2_cfp_ttm_sw2_pct", "f1_dbl_inflect_score", "f6_sw3_prosperity_combo",
        "f1_np_accel_streak",
    ]
    cov = {}
    for col in required_cols:
        if col not in tf.columns:
            raise RuntimeError(f"Live input integrity FAIL: missing required column {col}")
        rate = float(act[col].notna().mean())
        cov[col] = round(rate * 100.0, 2)
        if rate < 0.85:
            raise RuntimeError(f"Live input integrity FAIL: {col} non-null rate {rate*100:.1f}% < 85.0%!")
    print(f"[V2-INTEGRITY-GATE PASS] n_tot={n_tot}, active_mature={len(act)}, min_cov={min(cov.values()):.1f}%", flush=True)
    return cov


def _rank_on_mask(arr: np.ndarray | None, mask: np.ndarray, default_val: float = 0.45) -> np.ndarray:
    """Fast cross-sectional percentile rank in (0, 1] over `mask & isfinite(arr)`; NaN filled cleanly."""
    out = np.full(len(mask), np.float32(default_val), dtype=np.float32)
    if arr is None:
        return out
    ok = mask & np.isfinite(arr)
    k = int(ok.sum())
    if k >= 5:
        out[ok] = (rankdata(arr[ok], method="average") / float(k)).astype(np.float32)
    return out


def _neg_rank_on_mask(arr: np.ndarray | None, mask: np.ndarray, default_val: float = 0.50) -> np.ndarray:
    """Cross-sectional rank of (-arr) on `mask & isfinite(arr)` without mutating read-only mmap."""
    if arr is None:
        return np.full(len(mask), np.float32(default_val), dtype=np.float32)
    return _rank_on_mask(-np.asarray(arr, dtype=np.float32), mask, default_val=default_val)


def score_day_all_strategies_v2(
    v: dict[str, np.ndarray],
    top_k: int = 30,
    use_cninfo_gates: bool = True,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """
    Score all 6 InstBeta V2.0 strategies deterministically on a single day's 1D cross-section vector dict `v`.
    Returns `(top_k candidates dict, full 0..100 score array dict)`.
    Stocks failing hard gates / `-U` veto receive `-1e4` (strictly unbuyable).
    """
    N = len(v["ret_1d"])
    trad = v["tradable_T"].astype(bool)
    is_st = v["is_st"].astype(bool)
    is_bj = v["is_bj"].astype(bool)
    is_20 = v["is_20cm"].astype(bool)
    ldays = np.nan_to_num(v["days_listed"], copy=True, nan=0.0)
    fmv = np.nan_to_num(v["float_mv_yi"], copy=True, nan=0.0)
    amt20 = np.nan_to_num(v["amt20_yi"], copy=True, nan=0.0)
    amt20_60 = np.nan_to_num(v["amt20_60_ratio"], copy=True, nan=0.8)
    amt_spk = np.nan_to_num(v["amt_spike_t0"], copy=True, nan=1.0)
    zt_5d = np.nan_to_num(v["zt_cnt_5d"], copy=True, nan=0)
    is_zt = v["is_zt_t0"].astype(bool)
    r1 = np.nan_to_num(v["ret_1d"], copy=True, nan=0.0)
    r5 = np.nan_to_num(v["ret_5d"], copy=True, nan=0.0)
    r20 = np.nan_to_num(v["ret_20d"], copy=True, nan=0.0)
    r20_pre = np.nan_to_num(v["ret_20d_pre"], copy=True, nan=0.0)
    cma20 = np.nan_to_num(v["c_ma20"], copy=True, nan=-1.0)
    cma60 = np.nan_to_num(v["c_ma60"], copy=True, nan=-1.0)

    # Strict PIT exchange `-U/-UW` pre-profit veto (both backtest and live!)
    is_u_pit = v["is_u_pit"].astype(bool)

    # Universal Red-Team Risk Veto
    hp = np.nan_to_num(v["hold_pct_float"], copy=True, nan=0.0)
    reg_tox = np.nan_to_num(v["f2_reg_tox_120d"], copy=True, nan=0.0)
    unlock20 = np.nan_to_num(v["f2_not_unlock_20d"], copy=True, nan=0.0)
    reduce60 = np.nan_to_num(v["f2_not_reduce_60d"], copy=True, nan=0.0)
    resign45 = v["not_resign_45d"].astype(bool)
    gm_trap = np.nan_to_num(v["f2_trap_gm_collapse_h09"], copy=True, nan=0.0)
    gm_qoq = np.nan_to_num(v["f2_gm_q_chg_qoq"], copy=True, nan=0.0)
    ocf_np = np.nan_to_num(v["f2_ocf_ttm_to_np_ttm"], copy=True, nan=0.5)
    np_qoq = np.nan_to_num(v["f1_np_qoq"], copy=True, nan=0.0)

    gm_ocf_bad = ((gm_trap >= 1.0) & (ocf_np < 0.0)) | ((gm_qoq < -5.0) & (np_qoq < -20.0) & (ocf_np < 0.0))
    rt_clean = trad & (~is_st) & (hp < 25.0) & (~gm_ocf_bad)
    if use_cninfo_gates:
        rt_clean = rt_clean & (reg_tox <= 0.0) & (unlock20 <= 0.0) & (~resign45)

    red_penalty = (
        np.where(gm_trap >= 1.0, -4.0, 0.0)
        + np.where((gm_qoq < -5.0) & (np_qoq < -20.0), -8.0, 0.0)
        + (np.where(reduce60 > 0.0, -6.0, 0.0) if use_cninfo_gates else 0.0)
    )

    main_rank_pool = rt_clean & (~is_bj) & (ldays >= 120) & (amt20 >= 2.0) & (fmv >= 50.0)
    bj_rank_pool = rt_clean & is_bj & (ldays >= 60) & (amt20 >= 0.5)

    # V1 Core Ranks over main_rank_pool
    rk_cl = _rank_on_mask(v["f1_cl_qoq"], main_rank_pool, 0.40)
    rk_rev_acc = _rank_on_mask(v["f1_rev_yoy_chg_ytd"], main_rank_pool, 0.40)
    rk_gp3y = _rank_on_mask(v["f3_gp_yield_pct_3y"], main_rank_pool, 0.45)
    rk_sciss = _rank_on_mask(v["f3_rev_vs_ps_scissor_a03"], main_rank_pool, 0.45)
    rk_pbroe = _rank_on_mask(v["f3_cheap_pb_roe_resid"], main_rank_pool, 0.45)
    rk_fcf = _rank_on_mask(v["f1_fcf_to_rev_ttm"], main_rank_pool, 0.45)
    rk_ocfnp = _rank_on_mask(v["f2_ocf_ttm_to_np_ttm"], main_rank_pool, 0.45)
    rk_sw3 = np.clip(np.nan_to_num(v["sw3_ignit_score"], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_sw2 = np.clip(np.nan_to_num(v["sw2_sector_score"], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_sw2_lag = _rank_on_mask(v["f6_sw2_combo_x_lag20"], main_rank_pool, 0.45)
    rk_in3_r20 = np.clip(np.nan_to_num(v["in_sw3_ret20_rank"], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_in3_r5 = np.clip(np.nan_to_num(v["in_sw3_ret5_rank"], copy=True, nan=0.35), 0.0, 1.0).astype(np.float32)
    rk_in3_fmv = np.clip(np.nan_to_num(v["in_sw3_fmv_rank"], copy=True, nan=0.40), 0.0, 1.0).astype(np.float32)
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

    # Wave 2B + Wave 2C Orthogonal Steel Ranks (default neutral=0.50 if sparse/pre-2021)
    rk_w2b_pre_ep = _rank_on_mask(v.get("f5_pre_implied_ep"), main_rank_pool, 0.45)
    rk_w2b_sw3_prosp = _rank_on_mask(v.get("f6_sw3_prosperity_combo"), main_rank_pool, 0.45)
    rk_w2b_dbl_inf = _rank_on_mask(v.get("f1_dbl_inflect_score"), main_rank_pool, 0.45)
    rk_w2b_cfp_sw2 = _rank_on_mask(v.get("f2_cfp_ttm_sw2_pct"), main_rank_pool, 0.45)
    rk_w2b_rev_ps = _rank_on_mask(v.get("f2_rev_vs_ps_scissors"), main_rank_pool, 0.45)

    rk_w2c_anti_xq60 = _neg_rank_on_mask(v.get("f4_xq_cnt_60d"), main_rank_pool, 0.65)
    rk_w2c_anti_con = _neg_rank_on_mask(v.get("f5_etf_all_concept_cnt_t1"), main_rank_pool, 0.55)
    rk_w2c_anti_stketf = _neg_rank_on_mask(v.get("f5_stk_minus_pri_etf_60d_t1"), main_rank_pool, 0.50)
    rk_w2c_anti_ir_br = _neg_rank_on_mask(v.get("f1_ir_breadth_in_sw2_20d"), main_rank_pool, 0.50)
    rk_w2c_np_streak = _rank_on_mask(v.get("f1_np_accel_streak"), main_rank_pool, 0.45)
    rk_w2c_vix_tech = _rank_on_mask(v.get("f6_rd049_us_vix_x_tech"), main_rank_pool, 0.45)

    lhb = np.nan_to_num(v["f3_lhb_inst_net_60d_yi"], copy=True, nan=0.0)
    pre_pos = (np.nan_to_num(v["f4_pre_pos_60d"], copy=True, nan=0.0) > 0.5).astype(np.float32)
    not_ctr = (np.nan_to_num(v["f2_not_contract_60d"], copy=True, nan=0.0) > 0.0).astype(np.float32)
    rev_qy = np.nan_to_num(v["f1_rev_q_yoy"], copy=True, nan=-999.0)
    eps_qy = np.nan_to_num(v["f1_deduct_eps_yoy"], copy=True, nan=-999.0)

    candidates = {}
    full_scores = {}

    def _pack(sid: str, elig: np.ndarray, raw_sc: np.ndarray):
        eff_elig = elig & (~is_u_pit)
        sc = np.where(eff_elig, np.clip(raw_sc, 0.0, 100.0), np.float32(-1e4)).astype(np.float32)
        full_scores[sid] = sc
        idx = np.flatnonzero(eff_elig)
        if len(idx) == 0:
            candidates[sid] = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
            return
        vals = sc[idx]
        ord_i = np.argsort(-vals, kind="mergesort")[:top_k]
        candidates[sid] = (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float32))

    # ------------------------------------------------------------------
    # 1. IB1_PolicySurge V2 (+3.0 W2B pre_implied_ep + 1.5 W2C anti_stk_etf60)
    # ------------------------------------------------------------------
    e1 = (
        rt_clean & (~is_bj) & (ldays >= 120)
        & (fmv >= 80.0) & (amt20 >= 3.0)
        & (r1 >= 0.02) & (amt_spk < 2.50)
    )
    ib1_c1 = (
        np.where(rev_qy >= 20.0, 9.0, np.where(rev_qy >= 10.0, 5.5, np.where(rev_qy >= 0.0, 2.0, -3.0)))
        + np.where(eps_qy >= 30.0, 8.0, np.where(eps_qy >= 15.0, 5.0, np.where(eps_qy >= 0.0, 2.0, -3.0)))
        + 4.5 * rk_sciss + 3.5 * pre_pos + 3.0 * (rk_w2b_pre_ep - np.float32(0.50))
    )
    ib1_c2 = 12.0 * np.maximum(rk_sw3, rk_sw2) + 5.0 * rk_in3_r20 + np.where(is_20, 5.0, 0.0)
    ib1_c3 = (
        np.where(amt20 >= 5.0, 6.0, 3.0)
        + np.where((fmv >= 100.0) & (fmv <= 800.0), 5.0, 2.5)
        + np.where(lhb >= 0.3, 4.0, np.where(lhb <= -1.0, -3.0, 1.0))
        + 3.0 * rk_ac_hp + 1.5 * (rk_w2c_anti_stketf - np.float32(0.50))
    )
    ib1_c4 = (
        np.where(cma60 <= -0.08, 11.0, np.where(cma60 <= 0.0, 7.0, np.where(cma60 <= 0.12, 2.5, -4.0)))
        + np.where(r20_pre < -0.05, 9.0, np.where(r20_pre <= 0.06, 5.5, np.where(r20_pre <= 0.20, 1.0, -8.0)))
    )
    candle1 = np.where(
        is_20,
        np.where((~is_zt) & (r1 >= 0.08), 8.5, np.where(is_zt, 4.0, 3.5)),
        np.where((~is_zt) & (r1 >= 0.045), 8.0, np.where(is_zt, 3.5, 3.0)),
    )
    ib1_c5 = candle1 + np.where((amt_spk >= 1.10) & (amt_spk <= 1.95), 6.5, np.where(amt_spk < 2.35, 3.5, 1.0))
    _pack("IB1_PolicySurge", e1, ib1_c1 + ib1_c2 + ib1_c3 + ib1_c4 + ib1_c5 + red_penalty)

    # ------------------------------------------------------------------
    # 2. IB2_MainTrend V2 (+W2B rzamt/sw3_prosp/dbl_inflect + W2C anti_xq60/np_streak)
    # ------------------------------------------------------------------
    e2 = (
        rt_clean & (~is_bj) & (ldays >= 120)
        & ((rk_sw3 >= 0.75) | (rk_sw2 >= 0.80))
        & ((rk_in3_r20 >= 0.65) | ((rk_in3_r5 >= 0.72) & (rk_in3_r20 >= 0.50)))
        & (cma20 >= -0.02)
        & (amt20 >= 3.0) & (amt20_60 >= 0.70)
        & (fmv >= 60.0) & ((fmv >= 100.0) | (rk_in3_fmv >= 0.65))
        & (zt_5d <= 2) & (amt_spk < 3.20)
    )
    ib2_c1 = 14.0 * rk_sw3 + 8.0 * rk_sw2_lag + 2.0 * (rk_w2b_sw3_prosp - np.float32(0.50))
    ib2_c2 = (
        11.0 * rk_in3_r20 + 6.0 * rk_in3_r5
        + np.where((amt_spk >= 1.10) & (amt_spk <= 2.60) & (r1 > 0.01), 7.0, np.where(cma60 > 0.0, 3.5, 1.0))
    )
    ib2_c3 = (
        9.0 * rk_cl + 6.0 * rk_rev_acc + 6.0 * np.maximum(rk_gp3y, rk_sciss) + 3.0 * np.maximum(pre_pos, not_ctr)
        + 2.5 * (rk_w2c_np_streak - np.float32(0.50)) + 1.5 * (rk_w2b_dbl_inf - np.float32(0.50))
    )
    ib2_c4 = 5.0 * rk_in3_fmv + 4.0 * rk_amt20 + 4.0 * rk_rzamt + 3.5 * (rk_rzamt - np.float32(0.50)) + 3.0 * rk_noclim120
    ib2_c5 = 6.0 * rk_ac_qoq + 5.0 * rk_ir + np.where(lhb > 0.2, 3.0, 0.5) + 3.0 * (rk_w2c_anti_xq60 - np.float32(0.50))
    _pack("IB2_MainTrend", e2, ib2_c1 + ib2_c2 + ib2_c3 + ib2_c4 + ib2_c5 + red_penalty)

    # ------------------------------------------------------------------
    # 3. IB3_SubBetaRotation V2 (SW3 Stage1/Stage2 precision sniper + W2C anti_concept)
    # ------------------------------------------------------------------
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
    ib3_c5 = 5.0 * rk_ac_qoq + 3.5 * rk_ir + np.where(lhb > 0.2, 1.5, 0.0) + 2.0 * (rk_w2c_anti_con - np.float32(0.50))
    _pack("IB3_SubBetaRotation", e3, ib3_c1 + ib3_c2 + ib3_c3 + ib3_c4 + ib3_c5 + red_penalty)

    # ------------------------------------------------------------------
    # 4. IB4_USMappingScissor V2 (+W2B rzamt/dbl_inflect + W2C aiopt/vix_tech)
    # ------------------------------------------------------------------
    us_cid = np.nan_to_num(v["us_chain_id"], copy=True, nan=-1).astype(np.int8)
    us_lag20 = np.nan_to_num(v["f5_us_lag_scissor_20d"], copy=True, nan=-9.0)
    e4 = (
        rt_clean & (~is_bj) & (ldays >= 120)
        & (us_cid >= 0)
        & (us_lag20 > -0.15)
        & (cma20 >= -0.03)
        & (amt20 >= 2.5) & (fmv >= 60.0) & (zt_5d <= 2)
    )
    ib4_c1 = 16.0 * rk_us20 + 7.0 * rk_us60 + 7.0 * rk_aiopt + 2.0 * (rk_aiopt - np.float32(0.50)) + 2.0 * (rk_w2c_vix_tech - np.float32(0.50))
    ib4_c2 = 12.0 * rk_ac_qoq + 8.0 * rk_ac_hp + 3.5 * (rk_rzamt - np.float32(0.50))
    ib4_c3 = 8.0 * rk_sw3 + 6.0 * rk_rvc20 + 6.0 * rk_in3_r20
    ib4_c4 = 7.0 * rk_cl + 6.0 * rk_rev_acc + 5.0 * rk_sciss + 3.0 * (rk_w2b_dbl_inf - np.float32(0.50))
    ib4_c5 = 7.0 * rk_ivol + 5.0 * rk_amt20
    _pack("IB4_USMappingScissor", e4, ib4_c1 + ib4_c2 + ib4_c3 + ib4_c4 + ib4_c5 + red_penalty)

    # ------------------------------------------------------------------
    # 5. IB5_SlowBullQuality V2 (-3.0 pbroe + W2B cfp_sw2/rev_ps + W2C anti_ir_breadth)
    # ------------------------------------------------------------------
    e5 = (
        rt_clean & (~is_bj) & (ldays >= 120)
        & (amt20 >= 2.5) & (fmv >= 80.0)
        & (rev_qy >= 0.0) & (eps_qy >= -10.0)
        & (cma60 >= -0.08) & (cma20 >= -0.05)
        & (zt_5d <= 1) & (amt_spk < 2.50)
    )
    ib5_c1 = (
        10.0 * rk_gp3y + 9.0 * rk_sciss + 6.0 * rk_pbroe
        - 3.0 * (rk_pbroe - np.float32(0.50))
        + 2.0 * (rk_w2b_cfp_sw2 - np.float32(0.50))
        + 2.0 * (rk_w2b_rev_ps - np.float32(0.50))
    )
    ib5_c2 = 9.0 * rk_cl + 7.0 * rk_fcf + 6.0 * rk_ocfnp
    ib5_c3 = 12.0 * rk_w2dry + 8.0 * rk_chip250
    ib5_c4 = 10.0 * rk_ivol + 8.0 * rk_noclim120 + 2.5 * (rk_w2c_anti_ir_br - np.float32(0.50))
    ib5_c5 = 9.0 * rk_rzamt + 6.0 * np.maximum(rk_sw3, rk_sw2)
    _pack("IB5_SlowBullQuality", e5, ib5_c1 + ib5_c2 + ib5_c3 + ib5_c4 + ib5_c5 + red_penalty)

    # ------------------------------------------------------------------
    # 6. IB6_30cmPolicyRocket V2 (+4.0 W2C anti_bj_share + 5.0 W2C stk_vs_20cm_lag5)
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
    bj_anti_sh = _neg_rank_on_mask(v.get("f5_bj_amt_share_t1"), bj_rank_pool, 0.50)
    bj_lag5 = _rank_on_mask(v.get("f5_stk_vs_20cm_leader_lag_5d"), bj_rank_pool, 0.50)

    ib6_c1 = 10.0 * bj_gp + 8.0 * bj_rev + 6.0 * bj_eps + 6.0 * bj_cl
    ib6_c2 = 16.0 * bj_amt + 9.0 * bj_fmv + 4.0 * (bj_anti_sh - np.float32(0.50))
    ib6_c3 = 13.0 * bj_us + 12.0 * rk_sw3 + 5.0 * (bj_lag5 - np.float32(0.50))
    ib6_c4 = 10.0 * bj_r20 + 6.0 * bj_ivol + np.where((amt_spk >= 1.15) & (amt_spk <= 2.80), 4.0, 1.0)
    _pack("IB6_30cmPolicyRocket", e6, ib6_c1 + ib6_c2 + ib6_c3 + ib6_c4 + np.where(ldays >= 120, 3.0, 0.0) + red_penalty)

    return candidates, full_scores


def compute_router_day_v2(
    fulls_day: dict[str, np.ndarray],
    drv_t: str,
    pace_t: str,
    top_k: int = 30,
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Deterministic SmartUnion + Multi-Strategy Resonance (+2.0) Regime Router V2.
    Shared by BOTH historical `step3` AND live `step4` for exact `0.000000` parity.
    """
    a1 = fulls_day["IB1_PolicySurge"]
    a2 = fulls_day["IB2_MainTrend"]
    a3 = fulls_day["IB3_SubBetaRotation"]
    a4 = fulls_day["IB4_USMappingScissor"]
    a5 = fulls_day["IB5_SlowBullQuality"]

    if pace_t in ("SURGE_WEEK1", "WAVE2_REIGNITE"):
        sc = np.where(
            a1 > 0.0,
            np.where(a3 > 0.0, 0.55 * a1 + 0.45 * a3 + 2.0, a1),
            np.where(a3 > 0.0, a3 - 2.0, -1e4),
        )
    elif drv_t == "INDUSTRY_CYCLE" or pace_t == "MANIA_BULL":
        both = (a3 > 0.0) & (a2 > 0.0)
        sc = np.where(
            both,
            0.55 * a3 + 0.30 * a2 + 0.15 * np.maximum(a4, a3) + 2.0,
            np.where(a3 > 0.0, a3, np.where(a2 > 0.0, a2 - 2.0, -1e4)),
        )
    elif drv_t == "DUAL_ENGINE":
        both = (a2 > 0.0) & (a3 > 0.0)
        sc = np.where(
            both,
            0.45 * a2 + 0.55 * a3 + 2.0,
            np.where(a3 > 0.0, a3 - 1.0, np.where(a2 > 0.0, a2 - 2.0, -1e4)),
        )
    else:
        both = (a5 > 0.0) & (a3 > 0.0)
        sc = np.where(
            both,
            0.40 * a5 + 0.60 * a3 + 2.0,
            np.where(a3 > 0.0, a3 - 1.0, np.where(a5 > 0.0, a5 - 2.0, -1e4)),
        )

    sc = np.where(sc > 0.0, np.clip(sc, 0.0, 100.0), -1e4).astype(np.float32)
    idx = np.flatnonzero(sc > 0.0)
    if len(idx) == 0:
        return (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)), sc
    vals = sc[idx]
    ord_i = np.argsort(-vals, kind="mergesort")[:top_k]
    return (idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float32)), sc

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
scorecards_v21.py
InstBeta V2.1 — Four-Domain Fusion Scorecards (0-100) + Regime Router V2.1.
Key surgical fixes over V2.0 (resolving all 4 red-team BLOCK_MUST_FIX items):
1) Router entry floor moved off the fl=71.0 cliff onto the smooth fl=65.0 plateau
   (verified across fl=63 / 65 / 67), with 3-slot institutional sizing as primary.
2) Macro Beta Valve upgraded from P1_Valve_H (2019-2020 false-kill) to astock2 standalone
   `v2_fusion_p1_a2` (primary) and `v2_m2_binary_full` (robust control), zero Valve_H intersection;
   IB6 30cm satellite bridged directly to `astock2_v2_track/ib6_v2_engine.py` (with `f5_bj_amt_share`
   overheat escape radar + Trail_15pct).
3) Replaced static 2026-11-27 `_load_is_u_col` name list with strictly PIT `pit_unprofitable_star`
   reconstructed from disclosed annual/interim statements <= T-1 (with live suffix overlay ONLY
   on live trading day 2026-11-27).
4) Hardened `use_cninfo_gates=True` live safety shield: `is_zt_t0 == False` limit-up veto,
   120d pledge veto, termination/withdrawal (`终止.*购买资产|撤回.*申请`) veto, expanded director/CFO
   resignation (`董事.*辞职|辞任|财务负责人`) veto, inquiry-transfer (`询价转让`) & unlock/reg vetoes.

Imported identically by BOTH historical backtests (`step2_run_v21_backtest_and_audit.py`)
AND live Monday runner (`step3_live_runner_v21_20261127.py`) -> guarantees 0.000000 parity.
Zero yfinance / Zero akshare.
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

STRAT_IDS_V21 = [
    "IB1_PolicySurge",
    "IB2_MainTrend",
    "IB3_SubBetaRotation",
    "IB4_USMappingScissor",
    "IB5_SlowBullQuality",
    "IB6_30cmPolicyRocket",
]

SCORECARD_METADATA_V21 = {
    "version": "InstBeta_V2.1_Plateau65_A2Valve_PITStar",
    "Regime_Router_V21": {
        "cn_name": "V2.1 四域全融合多策略总控路由器 (fl=65宽高原 + astock2双锁总阀 + 3仓机构主口径)",
        "beta_valve": "astock2 v2_fusion_p1_a2 (主战总阀: P1_E x A2_Ch1趋势 + Ch2政策底部6日快车道 + Ch3熊市冰点冷却; 对照: v2_m2_binary_full)",
        "primary_slots": 3,
        "entry_floor": 65.0,
        "plateau_verified": [63.0, 65.0, 67.0],
        "gap_gate": [-0.03, 0.04],
        "preferred_exit_3slot": "E7_Hybrid_Champion (FastCut7d-7% / BE+12%->-2% / WideTrail15%+MA30 / ClimaxDist / SmartSwap)",
        "preferred_exit_1slot": "E7_Hybrid_Champion",
        "blend_rules": {
            "SURGE_WEEK1_or_WAVE2_REIGNITE": "0.55*IB1 + 0.45*IB3 + 2.0 (双确认); 单通IB1或IB3-2",
            "INDUSTRY_CYCLE_or_MANIA_BULL": "0.55*IB3 + 0.30*IB2 + 0.15*max(IB4,IB3) + 2.0 (双确认); 单通IB3或IB2-2",
            "DUAL_ENGINE": "0.45*IB2 + 0.55*IB3 + 2.0 (双确认); 单通IB3-1或IB2-2",
            "SLOW_TREND_or_DEFENSIVE": "0.40*IB5 + 0.60*IB3 + 2.0 (双确认); 单通IB3-1或IB5-2",
        },
    },
    "IB1_PolicySurge": {
        "cn_name": "V2.1 政策底首周机构中军抢筹打分表",
        "horizon": "10-20d",
        "target_regime": "SURGE_WEEK1 / WAVE2_REIGNITE / A2_Ch2_FastLane",
        "entry_floor": 75.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "Fixed_20d",
        "weights": {
            "1_景气成长与预告隐含EP": 28,
            "2_起爆细分与20cm弹性": 22,
            "3_流动性反拥挤与非主ETF超涨": 19,
            "4_左侧超跌修复空间": 20,
            "5_温和放量非一字阳线": 11,
        },
        "v21_upgrades": [
            "严格 PIT 科创/创业注册制未盈利标记 `pit_unprofitable_star`（零静态11-27名录前视）",
            "实盘门禁补全涨停/质押/终止重组/董事辞任/询价转让与23:59晚间公告全覆盖",
        ],
    },
    "IB2_MainTrend": {
        "cn_name": "V2.1 两阶段细分子行业主升总龙头打分表",
        "horizon": "20-60d+",
        "target_regime": "v2_fusion_p1_a2==1 / v2_m2_binary_full==1",
        "entry_floor": 72.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "E7_Hybrid_Champion",
        "weights": {
            "1_Stage1_细分子行业景气起爆": 24,
            "2_Stage2_子行业龙一强度与站上均线": 24,
            "3_三表连加速与双拐点": 25,
            "4_两融锁筹与机构容量": 16,
            "5_雪球极致反拥挤与调研LHB": 11,
        },
    },
    "IB3_SubBetaRotation": {
        "cn_name": "V2.1 大Beta内切小Beta轮动（细分子行业龙一轮动器）",
        "horizon": "10-30d",
        "target_regime": "v2_fusion_p1_a2==1 / v2_m2_binary_full==1",
        "entry_floor": 70.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "E7_Hybrid_Champion",
        "weights": {
            "1_Stage1_小Beta细分起爆动量": 28,
            "2_Stage2_子行业龙一RS与扩散卡位": 28,
            "3_订单与盈利剪刀差验证": 20,
            "4_非连板放量与流动性未枯竭": 14,
            "5_买方催化与防蹭概念排雷": 10,
        },
    },
    "IB4_USMappingScissor": {
        "cn_name": "V2.1 海外映射滞涨剪刀差与M3三重共振打分表",
        "horizon": "20-40d",
        "target_regime": "v2_fusion_p1_a2==1 / 美股映射",
        "entry_floor": 65.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "E7_Hybrid_Champion",
        "weights": {
            "1_海外链滞涨剪刀差与AI光/VIX共振": 34,
            "2_两融锁筹与反公募拥挤": 22,
            "3_细分子行业起爆与量价同步": 18,
            "4_海外链订单毛利双拐点": 16,
            "5_低特质波动与机构流动性": 10,
        },
    },
    "IB5_SlowBullQuality": {
        "cn_name": "V2.1 缓涨慢牛动态现金流估值与二波回踩打分表",
        "horizon": "20-60d",
        "target_regime": "v2_fusion_p1_a2==1 / SLOW_TREND_BULL",
        "entry_floor": 75.0,
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "E6_TimeStop_DeadMoney",
        "weights": {
            "1_动态现金流估值与营收PS剪刀差": 26,
            "2_三表订单与现金流质量": 22,
            "3_二波缩量回踩与筹码集中": 20,
            "4_低波动吸筹与调研反拥挤": 17,
            "5_稳健融资与行业协同": 15,
        },
    },
    "IB6_30cmPolicyRocket": {
        "cn_name": "V2.1 政策反转期30cm北交所高弹性独立卫星 (对接 astock2 ib6_v2_engine 过热逃顶版)",
        "horizon": "5-15d",
        "target_regime": "sw_a2_ma10_esc==1 / sw_fus_ma10_esc==1 (BJ>MA10 & 成交>=25亿 & f5_bj_amt_share 逃顶锁==0)",
        "entry_floor": 78.0,
        "satellite_engine": "astock2_v2_track/ib6_v2_engine.py (Trail_15pct, 2 slots, 80bps/120bps verified)",
        "gap_gate": [-0.03, 0.04],
        "preferred_exit": "Trail_15pct + bj_escape_lock",
        "weights": {
            "ib6_v2_engine": "30% us_lag_20d + 22% stk_to_a_theme_lag_20d + 18% anti_bj_amt_share + 14% bp_pit + 8% fund + 8% anti_ret20",
        },
    },
}


def validate_live_input_integrity_v21(tf: pd.DataFrame) -> dict[str, float]:
    """Hard pre-scoring integrity gate: >=5200 rows and >=85% critical non-null rate."""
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
    print(f"[V21-INTEGRITY-GATE PASS] n_tot={n_tot}, active_mature={len(act)}, min_cov={min(cov.values()):.1f}%", flush=True)
    return cov


def _rank_on_mask(arr: np.ndarray | None, mask: np.ndarray, default_val: float = 0.45) -> np.ndarray:
    """Fast cross-sectional percentile rank in (0, 1] over `mask & isfinite(arr)`."""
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


def score_day_all_strategies_v21(
    v: dict[str, np.ndarray],
    top_k: int = 30,
    use_cninfo_gates: bool = True,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """
    Score all 6 InstBeta V2.1 strategies deterministically on a single day's 1D vector dict `v`.
    When `use_cninfo_gates=True` (live & OOS CNINFO mode), also blocks:
      - `is_zt_t0 == True` (no chasing T0 limit-ups)
      - `f2_not_pledge_120d > 0` (120d share pledge veto)
      - `f2_term_abort_120d > 0` (M&A / CB termination / withdrawal veto)
      - `not_resign_45d == True` (director / CFO / top executive resignation)
      - `f2_not_xunjia_120d > 0` (inquiry-transfer / active reduction plan veto)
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
    r20 = np.nan_to_num(v["ret_20d"], copy=True, nan=0.0)
    r20_pre = np.nan_to_num(v["ret_20d_pre"], copy=True, nan=0.0)
    cma20 = np.nan_to_num(v["c_ma20"], copy=True, nan=-1.0)
    cma60 = np.nan_to_num(v["c_ma60"], copy=True, nan=-1.0)

    # Strictly PIT STAR/ChiNext unprofitable flag (overlaid with exchange -U/-UW ONLY on live T0)
    is_u_pit = v["is_u_pit"].astype(bool)

    hp = np.nan_to_num(v["hold_pct_float"], copy=True, nan=0.0)
    reg_tox = np.nan_to_num(v["f2_reg_tox_120d"], copy=True, nan=0.0)
    unlock20 = np.nan_to_num(v["f2_not_unlock_20d"], copy=True, nan=0.0)
    reduce60 = np.nan_to_num(v["f2_not_reduce_60d"], copy=True, nan=0.0)
    resign45 = v["not_resign_45d"].astype(bool)
    pledge_120 = np.nan_to_num(v.get("f2_not_pledge_120d", np.zeros(N, dtype=np.float32)), copy=True, nan=0.0)
    term_abort = np.nan_to_num(v.get("f2_term_abort_120d", np.zeros(N, dtype=np.float32)), copy=True, nan=0.0)
    xunjia_120 = np.nan_to_num(v.get("f2_not_xunjia_120d", np.zeros(N, dtype=np.float32)), copy=True, nan=0.0)

    gm_trap = np.nan_to_num(v["f2_trap_gm_collapse_h09"], copy=True, nan=0.0)
    gm_qoq = np.nan_to_num(v["f2_gm_q_chg_qoq"], copy=True, nan=0.0)
    ocf_np = np.nan_to_num(v["f2_ocf_ttm_to_np_ttm"], copy=True, nan=0.5)
    np_qoq = np.nan_to_num(v["f1_np_qoq"], copy=True, nan=0.0)

    gm_ocf_bad = ((gm_trap >= 1.0) & (ocf_np < 0.0)) | ((gm_qoq < -5.0) & (np_qoq < -20.0) & (ocf_np < 0.0))
    rt_clean = trad & (~is_st) & (hp < 25.0) & (~gm_ocf_bad)
    if use_cninfo_gates:
        rt_clean = (
            rt_clean
            & (reg_tox <= 0.0)
            & (unlock20 <= 0.0)
            & (~resign45)
            & (term_abort <= 0.0)
            & (pledge_120 <= 0.0)
            & (xunjia_120 <= 0.0)
            & (~is_zt)
        )

    red_penalty = (
        np.where(gm_trap >= 1.0, -4.0, 0.0)
        + np.where((gm_qoq < -5.0) & (np_qoq < -20.0), -8.0, 0.0)
        + (np.where(reduce60 > 0.0, -6.0, 0.0) if use_cninfo_gates else 0.0)
    )

    main_rank_pool = rt_clean & (~is_bj) & (ldays >= 120) & (amt20 >= 2.0) & (fmv >= 50.0)
    bj_rank_pool = rt_clean & is_bj & (ldays >= 60) & (amt20 >= 0.5)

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

    # 1. IB1_PolicySurge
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

    # 2. IB2_MainTrend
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

    # 3. IB3_SubBetaRotation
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

    # 4. IB4_USMappingScissor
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

    # 5. IB5_SlowBullQuality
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

    # 6. IB6_30cmPolicyRocket (4-domain legacy grid score; production 30cm satellite bridged to ib6_v2_engine)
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


def compute_router_day_v21(
    fulls_day: dict[str, np.ndarray],
    drv_t: str,
    pace_t: str,
    top_k: int = 30,
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Deterministic SmartUnion + Multi-Strategy Resonance (+2.0) Regime Router V2.1 (entry_floor=65.0).
    Shared by BOTH historical `step2` AND live `step3` for exact `0.000000` parity.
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

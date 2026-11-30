#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p1_b5_macro.py
Domain 5 (`B5_Macro_Policy_GoldenWindow_Interaction`, 88 factors, 100% `FULL_10Y_2016_2026`):
  - Strictly causal daily `s3_macro_golden_panel_2016_2026_pit.parquet` (or truncated `--cutoff` build)
  - Policy rescue golden window (21-60d / 0-30d / 10-60d) x stock breakout, shrink-vol, low-crowding
  - Index multi-resonance (`ChiNext > MA20 & > MA60`, `gw_w8_golden_window`) x 40d/60d/90d trend leaders
  - Market turnover inverted-U sweet spot (30%-70% / 30%-85%) x main-trend breakout & washout
  - Monthly waterpool (+10d lagged PIT) / `rd029` / `br` / `mv2` policy tailwind x 7 agnostic equal-weight industry buckets
ZERO akshare, ZERO yfinance, ZERO hk_daily, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2b_common import (
    RAW_CACHE_FULL,
    S3_W2B_DIR,
    TMP_SLICE_DIR,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    load_arr,
    load_raw_ctx,
    within_group_rank_pct,
)


def _load_macro_aligned(ctx: dict, out_idx: np.ndarray | None, t_start: int, t_end: int) -> dict[str, np.ndarray]:
    macro_path = Path(json.loads((ctx["raw_dir"] / "ctx_meta.json").read_text(encoding="utf-8"))["macro_path"])
    df = pd.read_parquet(macro_path)
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df = df[df["date"] <= str(ctx["cutoff"])].drop_duplicates("date", keep="last").set_index("date")
    dates_ev = ctx["dates_ev"]
    target_dates = dates_ev[out_idx] if out_idx is not None else dates_ev[t_start:t_end]
    aligned = df.reindex(target_dates).ffill().fillna(0.0)
    out = {}
    for c in aligned.columns:
        out[c] = aligned[c].to_numpy(np.float32)
    return out


def build_domain5_macro(
    ctx: dict,
    collector: FactorCollector,
    out_idx: np.ndarray | None = None,
    t_start: int = 0,
    t_end: int | None = None,
) -> None:
    t0 = time.time()
    T_ev, N = ctx["T_ev"], ctx["N"]
    te = T_ev if t_end is None else int(t_end)
    idx_arg = out_idx if out_idx is not None else np.arange(t_start, te, dtype=np.int32)
    M = len(idx_arg)
    print(f"[S3-W2B-B5] Building Domain 5 (B5_Macro_Policy_GoldenWindow_Interaction, 88 factors, M={M})...", flush=True)

    mc = _load_macro_aligned(ctx, out_idx=idx_arg, t_start=t_start, t_end=te)

    def _m(col: str, default: float = 0.0) -> np.ndarray:
        if col in mc:
            return np.nan_to_num(mc[col], nan=default).astype(np.float32)[:, None]
        return np.full((M, 1), default, dtype=np.float32)

    ht = load_arr(ctx, "has_trade", out_idx=idx_arg) > 0
    is_st = load_arr(ctx, "is_st", out_idx=idx_arg) > 0
    dl = load_arr(ctx, "days_listed", out_idx=idx_arg) >= 60
    rc = load_arr(ctx, "raw_close", out_idx=idx_arg)
    a20 = load_arr(ctx, "amt20_yi", out_idx=idx_arg)
    trad = ht & (~is_st) & dl & (rc >= 1.2) & np.isfinite(a20) & (a20 >= 2.0)
    del ht, is_st, dl, rc, a20

    sw2 = load_arr(ctx, "sw2_id", out_idx=idx_arg).astype(np.int32)
    bkt = load_arr(ctx, "bkt_id", out_idx=idx_arg).astype(np.int32)
    ac = load_arr(ctx, "adj_close", out_idx=idx_arg)
    ma20 = load_arr(ctx, "ma20", out_idx=idx_arg)
    ma60 = load_arr(ctx, "ma60", out_idx=idx_arg)
    ma120 = load_arr(ctx, "ma120", out_idx=idx_arg)
    p120 = load_arr(ctx, "pos_120d", out_idx=idx_arg)
    p250 = load_arr(ctx, "pos_250d", out_idx=idx_arg)
    dhi120 = load_arr(ctx, "dist_high_120d", out_idx=idx_arg)
    dhi250 = load_arr(ctx, "dist_high_250d", out_idx=idx_arg)
    r5 = load_arr(ctx, "ret_5d", out_idx=idx_arg)
    r20 = load_arr(ctx, "ret_20d", out_idx=idx_arg)
    r40 = load_arr(ctx, "ret_40d", out_idx=idx_arg)
    r60 = load_arr(ctx, "ret_60d", out_idx=idx_arg)
    r90 = load_arr(ctx, "ret_90d", out_idx=idx_arg)
    vol20 = load_arr(ctx, "vol_20d", out_idx=idx_arg)
    vol60 = load_arr(ctx, "vol_60d", out_idx=idx_arg)
    amtr = load_arr(ctx, "amt_ratio_20d", out_idx=idx_arg)
    a5v20 = load_arr(ctx, "amt5_vs_amt20", out_idx=idx_arg)
    trn20 = load_arr(ctx, "turn_20d", out_idx=idx_arg)
    trn60 = load_arr(ctx, "turn_60d", out_idx=idx_arg)
    wash = load_arr(ctx, "washout_dn_up_10d", out_idx=idx_arg)
    upsh = load_arr(ctx, "upper_shadow_5d", out_idx=idx_arg)

    # Stock-level ranks & trend structures (cross-sectional, strictly causal at T)
    rk_r40 = cs_rank_pct(r40, trad)
    rk_r60 = cs_rank_pct(r60, trad)
    rk_r90 = cs_rank_pct(r90, trad)
    rk_r20 = cs_rank_pct(r20, trad)
    rk_dhi120 = cs_rank_pct(dhi120, trad)
    rk_dhi250 = cs_rank_pct(dhi250, trad)
    rk_low_vol = 1.0 - cs_rank_pct(vol60, trad)
    rk_low_trn = 1.0 - cs_rank_pct(trn60, trad)
    rk_low_pos = 1.0 - cs_rank_pct(p120, trad)
    rk_shrink = 1.0 - cs_rank_pct(a5v20, trad)
    rk_wash = cs_rank_pct(1.0 / np.clip(wash, 0.2, 5.0), trad)
    rk_clean_k = 1.0 - cs_rank_pct(upsh, trad)
    rk_amt_surge = cs_rank_pct(amtr, trad)
    rk_sw2_r60 = within_group_rank_pct(r60, sw2, trad, unk_id=-1)
    rk_bkt_r60 = within_group_rank_pct(r60, bkt, trad, unk_id=-1)

    bull_20_60 = np.where(trad & np.isfinite(ma20) & np.isfinite(ma60) & (ma20 > ma60), 1.0, 0.0).astype(np.float32)
    bull_align = np.where(
        trad & np.isfinite(ac) & np.isfinite(ma20) & np.isfinite(ma60) & np.isfinite(ma120)
        & (ac > ma20) & (ma20 > ma60) & (ma60 > ma120),
        1.0, 0.0,
    ).astype(np.float32)
    brk_120 = cs_rank_pct(np.where(trad, (dhi120 + 0.05) * bull_20_60 - np.maximum(0.0, r5), np.nan), trad)
    trend_lead = (0.40 * rk_r60 + 0.30 * rk_dhi250 + 0.30 * bull_align).astype(np.float32)
    steady_trend = (0.35 * rk_r60 + 0.25 * rk_r90 + 0.20 * rk_low_vol + 0.20 * rk_clean_k).astype(np.float32)
    def_quality = (0.40 * rk_low_vol + 0.30 * rk_low_trn + 0.30 * rk_low_pos).astype(np.float32)
    stealth_brk = (0.40 * rk_dhi120 + 0.35 * rk_shrink + 0.25 * rk_low_trn).astype(np.float32)
    pullback_leader = (0.45 * rk_r60 + 0.30 * (1.0 - cs_rank_pct(r5, trad)) + 0.25 * rk_wash).astype(np.float32)

    # 7-bucket agnostic sector momentum & breadth (strictly symmetric across 7 buckets)
    bkt_r20 = np.full((M, N), np.nan, dtype=np.float32)
    bkt_r60 = np.full((M, N), np.nan, dtype=np.float32)
    bkt_ab60 = np.full((M, N), np.nan, dtype=np.float32)
    for b_id in range(7):
        bm = (bkt == b_id) & trad
        for src, dst in [(r20, bkt_r20), (r60, bkt_r60)]:
            fin = bm & np.isfinite(src)
            cnt = fin.sum(axis=1, keepdims=True)
            mu = np.where(cnt >= 5, np.nansum(np.where(fin, src, 0.0), axis=1, keepdims=True) / np.maximum(cnt, 1), np.nan)
            dst[bm] = np.broadcast_to(mu, (M, N))[bm]
        fin_ab = bm & np.isfinite(ac) & np.isfinite(ma60)
        cnt_ab = fin_ab.sum(axis=1, keepdims=True)
        ab_vec = (ac > ma60).astype(np.float32)
        mu_ab = np.where(cnt_ab >= 5, np.sum(np.where(fin_ab, ab_vec, 0.0), axis=1, keepdims=True) / np.maximum(cnt_ab, 1), np.nan)
        bkt_ab60[bm] = np.broadcast_to(mu_ab, (M, N))[bm]
    rk_bkt_mom20 = cs_rank_pct(bkt_r20, trad)
    rk_bkt_mom60 = cs_rank_pct(bkt_r60, trad)
    rk_bkt_bread60 = cs_rank_pct(bkt_ab60, trad)
    rk_bkt_rs_combo = (0.50 * rk_bkt_mom60 + 0.50 * rk_bkt_r60).astype(np.float32)

    # Macro vectors (shape M x 1)
    r_21_60 = np.clip(_m("gw__rescue_21_60d"), 0.0, 1.0)
    r_0_20 = np.clip(_m("gw__rescue_0_20d"), 0.0, 1.0)
    r_10_60 = np.clip(_m("gw__rescue_10_60d"), 0.0, 1.0)
    r_0_60 = np.clip(_m("gw__rescue_0_60d"), 0.0, 1.0)
    r_gt120 = np.clip(_m("gw__rescue_gt120d"), 0.0, 1.0)
    p2_21_60 = np.clip(_m("p2__pos_win_21_60d"), 0.0, 1.0)
    p2_0_30 = np.clip(_m("p2__pos_win_0_30d"), 0.0, 1.0)
    p2_tight = np.clip(_m("p2__tight_win_0_45d"), 0.0, 1.0)
    p2_stance = np.clip((_m("p2__macro_stance_score") + 3.0) / 6.0, 0.0, 1.0)
    p2_eq_up = np.clip(_m("p2__is_equity_upgrade"), 0.0, 1.0)

    cx_bull = np.clip(_m("gw_w8_chinext_gt20_gt60"), 0.0, 1.0)
    c300_bull = np.clip(_m("gw_w8_csi300_gt20_gt60"), 0.0, 1.0)
    c1k_bull = np.clip(_m("gw_w8_csi1000_gt20_gt60"), 0.0, 1.0)
    gw_w8 = np.clip(_m("gw_w8_golden_window"), 0.0, 1.0)
    n_idx_ab60 = np.clip(_m("dmp_n_idx_ab60") / 5.0, 0.0, 1.0)

    amt_s30_70 = np.clip(_m("gw__amt250_sweet_30_70"), 0.0, 1.0)
    amt_s30_85 = np.clip(_m("gw__amt250_sweet_30_85"), 0.0, 1.0)
    amt_750_sw = np.clip(_m("gw__amt750_sweet_30_70"), 0.0, 1.0)
    amt_cold = np.clip(_m("gw__amt250_cold_lt25"), 0.0, 1.0)
    amt_frenzy = np.clip(_m("gw__amt250_frenzy_gt90"), 0.0, 1.0)
    amt_pct250 = np.clip(_m("dmp_amt_pct_250d"), 0.0, 1.0)
    amt_bell = np.clip(1.0 - np.abs(amt_pct250 - 0.55) * 2.0, 0.0, 1.0)
    cx_x_amt = np.clip(_m("gw__chinext_bull_x_amt_sweet"), 0.0, 1.0)

    wp_pct3y = np.clip(_m("wp10d__net_waterpool_trading_pct_mcap_pct_3y"), 0.0, 1.0)
    wp_val = np.tanh(_m("wp10d__net_waterpool_trading_pct_mcap") * 2.0) * 0.5 + 0.5
    wp_etf22 = np.tanh(_m("wp10d__nt_etf22_wflow_yi") / 500.0) * 0.5 + 0.5
    wp_margin = np.tanh(_m("wp10d__margin_net_chg_yi") / 400.0) * 0.5 + 0.5
    wp_ins = np.tanh(-_m("wp10d__insider_net_reduce_yi") / 200.0) * 0.5 + 0.5
    rd_s2 = np.clip(_m("rd029__S2_4Gate_DynExit_w"), 0.0, 1.0)
    rd_s3a = np.clip(_m("rd029__S3a_HoldETF_PolicyEscape_w"), 0.0, 1.0)
    rd_s3b = np.clip(_m("rd029__S3b_HoldETF_Escape_1overVol_w"), 0.0, 1.0)
    br_on = np.clip(_m("br__is_beta_on_t1"), 0.0, 1.0)
    br_int = np.clip(_m("br__beta_intensity_0_100_t1") / 100.0, 0.0, 1.0)
    br_4g = np.clip(_m("br__four_gate_count") / 4.0, 0.0, 1.0)
    mv2_m1 = np.clip(_m("mv2__v2_m1_dual_lock_t1"), 0.0, 1.0)
    mv2_fast = np.clip(_m("mv2__ch2_fast_lane_w6_t1"), 0.0, 1.0)
    mv2_sw20 = np.clip(_m("mv2__sw2_ab20_ratio"), 0.0, 1.0)
    p1b_ab20 = np.clip(_m("p1b__pct_above_ma20"), 0.0, 1.0)
    p1b_ab60 = np.clip(_m("p1b__pct_above_ma60"), 0.0, 1.0)
    p1b_erp3y = np.clip(_m("p1b__erp_csi300_pct_3y"), 0.0, 1.0)
    p1b_sz_spr = np.clip(_m("p1b__large10_minus_micro30_ret_20d") * 5.0, -1.0, 1.0)
    p4_m1m2 = np.clip((_m("p4m__cn_m1_m2_diff") + 10.0) / 20.0, 0.0, 1.0)
    p4_bond3y = np.clip(_m("p4m__cn_bond_10y_pct_3y"), 0.0, 1.0)
    gw_4g_sum = np.clip(_m("gw__macro_4gate_sum_mw") / 4.0, 0.0, 1.0)
    gw_pain = np.clip(_m("gw__macro_pain_neg_mw"), 0.0, 1.0)
    mw_wp3m = np.tanh(_m("mw__wp_net_waterpool_trading_mcap_3m") * 2.0) * 0.5 + 0.5
    mw_bb = np.clip(_m("mw__wp_buyback_to_drain"), 0.0, 2.0) * 0.5

    def _emit(nm: str, raw_mat: np.ndarray, desc: str, gr: str = "continuous") -> None:
        arr = np.where(trad, raw_mat, np.nan).astype(np.float32)
        collector.add(
            nm, "B5_Macro_Policy_GoldenWindow_Interaction", arr,
            desc=desc, granularity=gr,
            coverage_tier="FULL_10Y_2016_2026", coverage_start_date="2016-01-04",
        )

    def _sw(gate: np.ndarray, on_feat: np.ndarray, off_feat: np.ndarray) -> np.ndarray:
        return (gate * on_feat + (1.0 - gate) * off_feat).astype(np.float32)

    # --- Group A (1..24): Policy Rescue Windows x Stock Breakout / Liquidity / Low Crowding ---
    _emit("b5_m01_rescue21_60_x_dhi120", _sw(r_21_60, rk_dhi120, rk_low_pos), "Rescue 21-60d golden window x 120d high breakout / off-win low-pos")
    _emit("b5_m02_rescue21_60_x_trend_lead", _sw(r_21_60, trend_lead, def_quality), "Rescue 21-60d x S3 trend leader / off-win low-vol defense")
    _emit("b5_m03_rescue21_60_x_stealth_brk", _sw(r_21_60, stealth_brk, rk_low_trn), "Rescue 21-60d x shrink-vol breakout / off-win low turnover")
    _emit("b5_m04_rescue21_60_x_bkt_rs", _sw(r_21_60, rk_bkt_rs_combo, rk_low_vol), "Rescue 21-60d x 7-bucket agnostic leader / off-win low vol")
    _emit("b5_m05_rescue21_60_x_amt_surge", _sw(r_21_60, rk_amt_surge * rk_dhi120, rk_low_vol), "Rescue 21-60d x volume-confirmed breakout")
    _emit("b5_m06_rescue21_60_x_pullback", _sw(r_21_60, pullback_leader, def_quality), "Rescue 21-60d x trend pullback leader")
    _emit("b5_m07_rescue0_20_x_washout", _sw(r_0_20, rk_wash * rk_low_pos, steady_trend), "Rescue 0-20d acute window x low-pos washout / off-win steady trend")
    _emit("b5_m08_rescue0_20_x_shrink_low", _sw(r_0_20, rk_shrink * rk_low_pos, rk_r60), "Rescue 0-20d x volume-dry low-pos turnaround")
    _emit("b5_m09_rescue10_60_x_r40", _sw(r_10_60, rk_r40, rk_low_vol), "Rescue 10-60d x 40d momentum / off-win low vol")
    _emit("b5_m10_rescue10_60_x_sw2_rs", _sw(r_10_60, rk_sw2_r60, rk_low_trn), "Rescue 10-60d x within-SW2 60d relative strength")
    _emit("b5_m11_rescue0_60_x_steady", _sw(r_0_60, steady_trend, def_quality), "Rescue 0-60d x steady low-vol trend")
    _emit("b5_m12_rescue_gt120_x_def_shield", _sw(r_gt120, def_quality, trend_lead), "Post-rescue >120d decay regime x low-vol/low-turn defense")
    _emit("b5_m13_p2_win21_60_x_trend", _sw(p2_21_60, trend_lead, def_quality), "Policy event 21-60d positive window x trend leader")
    _emit("b5_m14_p2_win21_60_x_bkt_mom", _sw(p2_21_60, rk_bkt_mom60 * rk_dhi250, rk_low_vol), "Policy event 21-60d x 7-bucket 60d momentum x 250d proximity")
    _emit("b5_m15_p2_win0_30_x_brk120", _sw(p2_0_30, brk_120, steady_trend), "Policy event 0-30d window x early bull breakout")
    _emit("b5_m16_p2_tight_anti_high", -p2_tight * cs_rank_pct(p250, trad) + (1.0 - p2_tight) * rk_r60, "Tightening 0-45d window shield against high-pos stocks")
    _emit("b5_m17_p2_stance_x_r60", _sw(p2_stance, rk_r60, rk_low_vol), "Policy macro stance score x 60d trend / low-vol switch")
    _emit("b5_m18_p2_equp_x_bkt60", _sw(p2_eq_up, rk_bkt_rs_combo, def_quality), "Equity policy upgrade x 7-bucket agnostic trend")
    _emit("b5_m19_rescue_pure_gate_21_60_brk", r_21_60 * rk_dhi250 * rk_low_trn, "Pure rescue 21-60d window x low-turnover 250d breakout")
    _emit("b5_m20_rescue_pure_gate_10_60_bkt", r_10_60 * rk_bkt_mom20 * rk_bkt_r60, "Pure rescue 10-60d window x 7-bucket rotation leader")
    _emit("b5_m21_hard_rescue_decay_x_r40", np.exp(-np.clip(_m("gw__days_since_hard_rescue"), 0.0, 360.0) / 60.0) * rk_r40, "Exponential hard-rescue decay kernel x 40d momentum")
    _emit("b5_m22_policy_rescue20_x_clean_k", _sw(np.clip(_m("br__policy_rescue_20d_pit"), 0.0, 1.0), rk_clean_k * rk_dhi120, rk_low_vol), "20d policy rescue flag x clean-candle breakout")
    _emit("b5_m23_policy_cat20_x_bkt_bread", _sw(np.clip(_m("br__policy_catalyst_20d_pit"), 0.0, 1.0), rk_bkt_bread60 * rk_sw2_r60, def_quality), "20d policy catalyst x 7-bucket breadth x SW2 alpha")
    _emit("b5_m24_macro_pain_contrarian", _sw(gw_pain, rk_wash * rk_low_pos, trend_lead), "Macro pain regime x low-pos washout / normal trend")

    # --- Group B (25..46): Index Multi-Resonance & ChiNext > MA20 & > MA60 Trend Window ---
    _emit("b5_m25_cx_bull_x_r60", _sw(cx_bull, rk_r60, rk_low_vol), "ChiNext > MA20 & > MA60 window x 60d leader / off-win low vol")
    _emit("b5_m26_cx_bull_x_r90", _sw(cx_bull, rk_r90, def_quality), "ChiNext bull window x 90d long trend / off-win defense")
    _emit("b5_m27_cx_bull_x_bkt_rs", _sw(cx_bull, rk_bkt_rs_combo, rk_low_trn), "ChiNext bull window x 7-bucket agnostic trend leader")
    _emit("b5_m28_cx_bull_x_dhi250", _sw(cx_bull, rk_dhi250 * rk_clean_k, rk_low_pos), "ChiNext bull window x clean 250d high breakout")
    _emit("b5_m29_c300_bull_x_steady", _sw(c300_bull, steady_trend, def_quality), "CSI300 > MA20 & > MA60 x steady low-vol trend")
    _emit("b5_m30_c1k_bull_x_pullback", _sw(c1k_bull, pullback_leader, rk_low_vol), "CSI1000 > MA20 & > MA60 x pullback trend leader")
    _emit("b5_m31_gw_w8_golden_x_trend", _sw(gw_w8, trend_lead, def_quality), "W8 multi-index golden window x S3 trend leader")
    _emit("b5_m32_gw_w8_golden_x_bkt60", _sw(gw_w8, rk_bkt_mom60 * rk_sw2_r60, rk_low_vol), "W8 golden window x 7-bucket sector + within-SW2 leader")
    _emit("b5_m33_n_idx_ab60_x_r40", _sw(n_idx_ab60, rk_r40, rk_low_vol), "Fraction of 5 major indices > MA60 x 40d momentum / low-vol switch")
    _emit("b5_m34_n_idx_ab60_x_brk", _sw(n_idx_ab60, brk_120, def_quality), "Multi-index > MA60 breadth x early bull breakout")
    _emit("b5_m35_cx_minus_c300_r20_x_growth_beta", _sw(np.clip((_m("dmp_chinext_r20") - _m("dmp_csi300_r20")) * 5.0 + 0.5, 0.0, 1.0), rk_r60, rk_low_vol), "ChiNext vs CSI300 20d relative spread x 60d momentum / defense")
    _emit("b5_m36_c1k_minus_c300_x_stealth", _sw(np.clip((_m("dmp_csi1000_r20") - _m("dmp_csi300_r20")) * 5.0 + 0.5, 0.0, 1.0), stealth_brk, rk_low_trn), "Small-vs-large 20d spread x stealth shrink-vol breakout")
    _emit("b5_m37_breadth_ab60_x_r60", _sw(p1b_ab60, rk_r60, def_quality), "All-A pct above MA60 x 60d trend / off-win defense")
    _emit("b5_m38_breadth_ab20_sweet_x_r40", (1.0 - np.abs(p1b_ab20 - 0.55) * 2.0) * rk_r40 + np.abs(p1b_ab20 - 0.55) * rk_low_vol, "Market breadth MA20 inverted-U mid-zone x 40d trend")
    _emit("b5_m39_sw2_ab20_ratio_x_bkt_rs", _sw(mv2_sw20, rk_bkt_rs_combo, rk_low_vol), "SW2 breadth above MA20 ratio x 7-bucket agnostic trend")
    _emit("b5_m40_cx_bull_pure_brk250", cx_bull * rk_dhi250 * bull_align, "Pure ChiNext bull window x full bull-aligned 250d breakout")
    _emit("b5_m41_mkt_size_spread_x_lowvol", -p1b_sz_spr * rk_low_pos + (1.0 + p1b_sz_spr) * 0.5 * rk_r60, "Market large-vs-micro spread condition x stock trend/lowpos")
    _emit("b5_m42_zt_minus_dt_x_clean_brk", _sw(np.clip((_m("p1b__zt_ratio") - _m("p1b__dt_ratio")) * 20.0 + 0.5, 0.0, 1.0), rk_dhi120 * rk_clean_k, rk_low_vol), "Market limit-up minus limit-down ratio x clean breakout")
    _emit("b5_m43_cx_bull_x_lowvol_trend", _sw(cx_bull, steady_trend, rk_low_pos * rk_low_vol), "ChiNext bull x steady high-Sharpe trend / off-win deep defense")
    _emit("b5_m44_gw_w8_x_washout_rel", _sw(gw_w8, rk_bkt_r60 * rk_wash, def_quality), "W8 golden window x within-bucket washout leader")
    _emit("b5_m45_macro_trend_score_x_r60", _sw(np.clip(_m("mv2__macro_trend_score") / 3.0, 0.0, 1.0), rk_r60, def_quality), "MV2 macro trend score x 60d leader / low-vol switch")
    _emit("b5_m46_idx_bull_combo_x_bkt_bread", (0.5 * cx_bull + 0.5 * c1k_bull) * rk_bkt_bread60 * rk_r60, "Dual ChiNext/C1000 bull x 7-bucket breadth & momentum")

    # --- Group C (47..66): Market Turnover Inverted-U Golden Band (30%-70% / 30%-85%) ---
    _emit("b5_m47_amt250_s30_70_x_trend", _sw(amt_s30_70, trend_lead, def_quality), "Market amt 250d pct [30%-70%] golden band x S3 trend leader")
    _emit("b5_m48_amt250_s30_70_x_bkt60", _sw(amt_s30_70, rk_bkt_rs_combo, rk_low_vol), "Market amt [30%-70%] x 7-bucket 60d leader / off-band low vol")
    _emit("b5_m49_amt250_s30_85_x_steady", _sw(amt_s30_85, steady_trend, def_quality), "Market amt [30%-85%] x steady trend / defense")
    _emit("b5_m50_amt750_s30_70_x_r60", _sw(amt_750_sw, rk_r60 * rk_clean_k, rk_low_vol), "Market 3Y amt [30%-70%] golden band x clean 60d leader")
    _emit("b5_m51_amt_bell_continuous_x_trend", _sw(amt_bell, trend_lead, def_quality), "Continuous inverted-U market turnover bell (center=0.55) x trend")
    _emit("b5_m52_amt_bell_continuous_x_bkt", _sw(amt_bell, rk_bkt_mom60 * rk_sw2_r60, rk_low_trn), "Continuous market turnover bell x 7-bucket & SW2 momentum")
    _emit("b5_m53_cx_bull_x_amt_sweet_x_r60", _sw(cx_x_amt, rk_r60 * rk_dhi250, def_quality), "ChiNext bull x amt sweet [30%-70%] x 250d main-trend breakout")
    _emit("b5_m54_cx_bull_x_amt_sweet_x_bkt", _sw(cx_x_amt, rk_bkt_rs_combo, rk_low_vol), "ChiNext bull x amt sweet x 7-bucket agnostic leader")
    _emit("b5_m55_amt_frenzy_shield_lowvol", _sw(amt_frenzy, rk_low_vol * rk_low_trn * rk_low_pos, rk_r60), "Market turnover >90% frenzy shield: flee high-turn/high-vol")
    _emit("b5_m56_amt_frenzy_anti_upsh", -amt_frenzy * cs_rank_pct(upsh, trad) + (1.0 - amt_frenzy) * rk_dhi120, "Market turnover >90% frenzy shield against upper-shadow blowoff")
    _emit("b5_m57_amt_cold_lt25_x_stealth", _sw(amt_cold, stealth_brk * rk_low_vol, rk_r60), "Cold market amt <25% x stealth shrink-vol / low-vol accumulation")
    _emit("b5_m58_amt_sweet_x_washout_brk", _sw(amt_s30_70, rk_wash * rk_dhi120, rk_low_vol), "Amt golden band [30%-70%] x washout breakout")
    _emit("b5_m59_amt_ratio20_mid_x_r40", _sw(np.clip(1.0 - np.abs(_m("dmp_amt_ratio_20d") - 1.10) * 1.5, 0.0, 1.0), rk_r40, def_quality), "Market amt ratio20 inverted-U (~1.10x) x 40d momentum")
    _emit("b5_m60_amt_sweet_pure_brk", amt_s30_85 * rk_dhi120 * rk_clean_k, "Pure amt sweet [30%-85%] x clean 120d breakout")
    _emit("b5_m61_amt_bell_x_r90_lowvol", amt_bell * rk_r90 * rk_low_vol, "Market turnover bell x 90d low-vol leader")
    _emit("b5_m62_amt_sweet_x_sw2_rel", _sw(amt_s30_70, rk_sw2_r60 * rk_clean_k, rk_low_trn), "Market amt sweet x within-SW2 clean momentum")
    _emit("b5_m63_amt_3y_bell_x_pullback", _sw(np.clip(1.0 - np.abs(_m("p1b__amount_pct_3y") - 0.55) * 2.0, 0.0, 1.0), pullback_leader, def_quality), "3Y market amt bell x pullback leader")
    _emit("b5_m64_turn_250_bell_x_trend", _sw(np.clip(1.0 - np.abs(_m("p1b__turn_pct_250d") - 0.55) * 2.0, 0.0, 1.0), trend_lead, def_quality), "Market 250d turnover bell x S3 trend leader")
    _emit("b5_m65_amt_cold_lt25_x_bkt_bread", _sw(amt_cold, rk_bkt_bread60 * rk_low_trn, rk_bkt_mom60), "Cold market <25% x resilient 7-bucket breadth & low turn")
    _emit("b5_m66_amt_s30_70_x_r40_lowvol", _sw(amt_s30_70, 0.5 * rk_r40 + 0.5 * rk_low_vol, def_quality), "Market amt sweet x balanced 40d trend & low vol")

    # --- Group D (67..88): Waterpool (+10d PIT) / rd029 / br / mv2 x 7 Agnostic Buckets & ERP/Liquidity ---
    _emit("b5_m67_wp_pct3y_x_bkt_rs", _sw(wp_pct3y, rk_bkt_rs_combo, def_quality), "Monthly waterpool 3Y pct (+10d PIT) x 7-bucket agnostic trend")
    _emit("b5_m68_wp_pct3y_x_trend_lead", _sw(wp_pct3y, trend_lead, rk_low_vol), "Monthly waterpool 3Y pct x S3 trend leader / low-vol switch")
    _emit("b5_m69_wp_val_x_stealth_brk", _sw(wp_val, stealth_brk, def_quality), "Monthly net waterpool level x stealth breakout")
    _emit("b5_m70_wp_etf22_x_bkt_mom20", _sw(wp_etf22, rk_bkt_mom20 * rk_r60, rk_low_vol), "National team ETF22 monthly flow x 7-bucket 20d/60d trend")
    _emit("b5_m71_wp_margin_x_dhi250", _sw(wp_margin, rk_dhi250 * rk_clean_k, rk_low_pos), "Monthly margin net flow (+10d PIT) x clean 250d breakout")
    _emit("b5_m72_wp_ins_calm_x_r60", _sw(wp_ins, rk_r60 * rk_wash, def_quality), "Low insider selling waterpool x 60d washout trend")
    _emit("b5_m73_rd029_s2_x_trend_lead", _sw(rd_s2, trend_lead, def_quality), "rd029 4Gate dynamic exit weight x S3 trend leader")
    _emit("b5_m74_rd029_s2_x_bkt_rs", _sw(rd_s2, rk_bkt_rs_combo, rk_low_trn), "rd029 4Gate dynamic exit weight x 7-bucket agnostic trend")
    _emit("b5_m75_rd029_s3a_x_steady", _sw(rd_s3a, steady_trend, def_quality), "rd029 policy escape weight x steady trend")
    _emit("b5_m76_rd029_s3b_x_bkt_bread", _sw(rd_s3b, rk_bkt_bread60 * rk_r60, rk_low_vol), "rd029 vol-scaled escape x 7-bucket breadth x 60d trend")
    _emit("b5_m77_br_on_x_brk120", _sw(br_on, brk_120, def_quality), "Beta regime on (T-1) x early bull breakout")
    _emit("b5_m78_br_int_x_bkt_mom60", _sw(br_int, rk_bkt_mom60 * rk_dhi120, rk_low_vol), "Beta intensity [0-1] x 7-bucket 60d momentum x 120d breakout")
    _emit("b5_m79_br_4gate_x_pullback", _sw(br_4g, pullback_leader, def_quality), "4-gate macro count x trend pullback leader")
    _emit("b5_m80_mv2_m1_dual_x_bkt_rs", _sw(mv2_m1, rk_bkt_rs_combo, rk_low_vol), "MV2 dual-lock regime (T-1) x 7-bucket agnostic leader")
    _emit("b5_m81_mv2_fast_x_r40", _sw(mv2_fast, rk_r40 * rk_dhi120, def_quality), "MV2 fast-lane W6 regime x 40d 120d-breakout")
    _emit("b5_m82_erp_3y_x_lowpos_rev", _sw(p1b_erp3y, rk_low_pos * rk_wash, trend_lead), "CSI300 ERP 3Y pct x low-pos washout / low-ERP momentum")
    _emit("b5_m83_cn_m1m2_x_bkt_rs", _sw(p4_m1m2, rk_bkt_rs_combo, rk_low_vol), "CN M1-M2 liquidity scissors x 7-bucket agnostic momentum")
    _emit("b5_m84_cn_bond10y_low_x_growth_brk", _sw(1.0 - p4_bond3y, rk_r60 * rk_dhi250, def_quality), "Low CN 10Y yield regime x 60d 250d-high trend")
    _emit("b5_m85_wp_3m_x_bkt_bread", _sw(mw_wp3m, rk_bkt_bread60 * rk_sw2_r60, rk_low_vol), "3M waterpool flow (+10d PIT) x 7-bucket breadth & SW2 RS")
    _emit("b5_m86_wp_buyback_x_lowtrn", _sw(np.clip(mw_bb, 0.0, 1.0), rk_low_trn * rk_r60, def_quality), "Market buyback-to-drain ratio x low-turnover 60d trend")
    _emit("b5_m87_4gate_sum_x_steady", _sw(gw_4g_sum, steady_trend, def_quality), "4-gate macro sum x steady trend / defense")
    _emit("b5_m88_s3_macro_golden_combo", (0.25 * _sw(r_21_60, trend_lead, def_quality) + 0.25 * _sw(gw_w8, rk_bkt_rs_combo, rk_low_vol) + 0.25 * _sw(amt_bell, stealth_brk, def_quality) + 0.25 * _sw(wp_pct3y, steady_trend, def_quality)).astype(np.float32), "S3 macro policy golden window 4-pillar composite")

    del sw2, bkt, ac, ma20, ma60, ma120, p120, p250, dhi120, dhi250, r5, r20, r40, r60, r90, vol20, vol60, amtr, a5v20, trn20, trn60, wash, upsh
    gc.collect()
    check_mem("b5_macro_done")
    print(f"[S3-W2B-B5] Done 88 factors in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--raw-dir", default=str(RAW_CACHE_FULL))
    ap.add_argument("--eval-npz", default=str(S3_W2B_DIR / "s3_w2b_eval_base.npz"))
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--t-start", type=int, default=0)
    ap.add_argument("--t-end", type=int, default=-1)
    ap.add_argument("--manifest-out", default=str(S3_W2B_DIR / "_manifest_B5.json"))
    args = ap.parse_args()

    ctx = load_raw_ctx(Path(args.raw_dir))
    out_idx = np.load(args.eval_npz)["eval_ev_indices"] if args.mode == "slice" else None
    keep_names = set(json.loads(Path(args.keep_json).read_text())) if args.keep_json else None
    t_end = None if args.t_end < 0 else args.t_end

    collector = FactorCollector(
        mode=args.mode, out_dir=Path(args.out_dir),
        eval_ev_indices=out_idx, keep_names=keep_names,
        i21_ev=ctx["i21_ev"], t_start=args.t_start,
    )
    build_domain5_macro(ctx, collector, out_idx, t_start=args.t_start, t_end=t_end)
    if args.mode == "slice":
        Path(args.manifest_out).write_text(json.dumps(collector.registry, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

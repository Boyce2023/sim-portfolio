#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
factors_f1_f3.py
Generates F1 (Relative Strength & Downside Resilience), F2 (Institutional Accumulation),
and F3 (VCP / Minervini / Wave-2 MA Pullback Reversal).
Every factor is oriented +1 according to its economic hypothesis.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from factor_eval_core import (
    rolling_mean, rolling_sum, rolling_std, rolling_max, rolling_min,
    rolling_median, rolling_ols_slope_r2, cs_pct_rank,
)


def _lag(arr, k):
    out = np.full_like(arr, np.nan)
    if k < arr.shape[0]:
        out[k:] = arr[:-k]
    return out


def _ret_w(adj_c_ff, w):
    prev = _lag(adj_c_ff, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(prev > 0, adj_c_ff / prev - 1.0, np.nan).astype(np.float32)


def _idx_ret_w(cumlog, w):
    out = np.full(len(cumlog), np.nan, dtype=np.float32)
    out[w:] = np.expm1(cumlog[w:] - cumlog[:-w]).astype(np.float32)
    return out[:, None]


def build_f1(b):
    """F1: Relative Strength & Downside Resilience (~74 factors)."""
    f = {}
    fam = "F1_RS_Resilience"
    c, h, l = b["adj_c_ff"], b["adj_h"], b["adj_l"]
    r1, trad = b["ret_1d"], b["tradable"]
    r300 = b["r_300"][:, None]
    T, N = c.shape

    def add(name, mat):
        f[name] = (fam, 1, np.where(b["has_trade"], mat, np.nan).astype(np.float32))

    # 1. Multi-horizon excess vs CSI300, ChiNext, CSI1000, All-A Median, SW L1
    rets = {w: _ret_w(c, w) for w in (3, 5, 10, 20, 40, 60, 120, 250)}
    for w in (3, 5, 10, 20, 40, 60, 120, 250):
        add(f"f1_ex_300_{w}d", rets[w] - _idx_ret_w(b["cl_300"], w))
    for w in (5, 10, 20, 40, 60, 120):
        add(f"f1_ex_cx_{w}d", rets[w] - _idx_ret_w(b["cl_cx"], w))
        add(f"f1_ex_1000_{w}d", rets[w] - _idx_ret_w(b["cl_1000"], w))
    for w in (5, 10, 20, 40, 60, 120, 250):
        add(f"f1_ex_mktmed_{w}d", rets[w] - _idx_ret_w(b["cl_med"], w))

    # SW L1 cumulative excess
    cl_l1 = np.cumsum(np.log1p(np.clip(b["l1_ret"], -0.3, 0.5)), axis=0, dtype=np.float64)
    for w in (5, 10, 20, 40, 60):
        l1_rw = np.full((T, N), np.nan, dtype=np.float32)
        l1_rw[w:] = np.expm1(cl_l1[w:] - cl_l1[:-w]).astype(np.float32)
        add(f"f1_ex_l1_{w}d", rets[w] - l1_rw)

    # 2. Downside resilience & Downside/Upside Beta asymmetry
    ok_r = np.isfinite(r1)
    dn_m = ok_r & (r300 < 0.0)
    hdn_m = ok_r & (r300 < -0.01)
    up_m = ok_r & (r300 > 0.0)
    ex1 = np.where(ok_r, r1 - r300, 0.0).astype(np.float32)
    r1_0 = np.where(ok_r, r1, 0.0).astype(np.float32)
    rm_0 = np.broadcast_to(r300, (T, N)).astype(np.float32)

    for w in (20, 60, 120):
        cnt_dn = rolling_sum(dn_m.astype(np.float32), w, min_p=3)
        cnt_hdn = rolling_sum(hdn_m.astype(np.float32), w, min_p=2)
        s_dn_ex = rolling_sum(np.where(dn_m, ex1, 0.0), w, min_p=3)
        s_hdn_ex = rolling_sum(np.where(hdn_m, ex1, 0.0), w, min_p=2)
        s_dn_pos = rolling_sum((dn_m & (r1 > 0)).astype(np.float32), w, min_p=3)
        add(f"f1_down_ex_300_{w}d", np.where(cnt_dn >= 3, s_dn_ex / np.maximum(cnt_dn, 1.0), np.nan))
        add(f"f1_hard_down_ex_{w}d", np.where(cnt_hdn >= 2, s_hdn_ex / np.maximum(cnt_hdn, 1.0), np.nan))
        add(f"f1_down_pos_hit_{w}d", np.where(cnt_dn >= 3, s_dn_pos / np.maximum(cnt_dn, 1.0), np.nan))

        # Sortino excess
        dn_dev_sq = rolling_mean(np.where(ok_r & (ex1 < 0), ex1 ** 2, 0.0), w)
        mu_ex = rolling_mean(np.where(ok_r, ex1, np.nan), w)
        add(f"f1_sortino_ex_{w}d", mu_ex / (np.sqrt(np.maximum(dn_dev_sq, 1e-8)) + 1e-4))

    def _cond_beta(mask, w):
        cnt = rolling_sum(mask.astype(np.float32), w, min_p=10)
        sx = rolling_sum(np.where(mask, rm_0, 0.0), w, min_p=10)
        sy = rolling_sum(np.where(mask, r1_0, 0.0), w, min_p=10)
        sxx = rolling_sum(np.where(mask, rm_0 * rm_0, 0.0), w, min_p=10)
        sxy = rolling_sum(np.where(mask, rm_0 * r1_0, 0.0), w, min_p=10)
        mx, my = sx / np.maximum(cnt, 1.0), sy / np.maximum(cnt, 1.0)
        vx = sxx / np.maximum(cnt, 1.0) - mx * mx
        cxy = sxy / np.maximum(cnt, 1.0) - mx * my
        return np.where((cnt >= 10) & (vx > 1e-7), cxy / np.maximum(vx, 1e-7), np.nan).astype(np.float32)

    for w in (60, 120, 250):
        bd = _cond_beta(dn_m, w)
        bu = _cond_beta(up_m, w)
        add(f"f1_neg_down_beta_{w}d", -bd)
        add(f"f1_up_beta_{w}d", bu)
        add(f"f1_beta_asym_{w}d", bu - bd)

    # 3. RS Line highs & Front-running
    rs_300 = c / np.exp(b["cl_300"][:, None]).astype(np.float32)
    rs_med = c / np.exp(b["cl_med"][:, None]).astype(np.float32)
    for w in (20, 60, 120, 250):
        add(f"f1_rs300_dist_hi_{w}d", rs_300 / np.maximum(rolling_max(rs_300, w, min_p=w // 2), 1e-6))
        add(f"f1_rsmed_dist_hi_{w}d", rs_med / np.maximum(rolling_max(rs_med, w, min_p=w // 2), 1e-6))

    for w in (20, 60):
        m_dd = (r300 < -0.005) & ok_r
        cnt_dd = rolling_sum(m_dd.astype(np.float32), w, min_p=3)
        dd_ex = rolling_sum(np.where(m_dd, ex1, 0.0), w, min_p=3) / np.maximum(cnt_dd, 1.0)
        add(f"f1_frontrun_dd_{w}d", np.where(cnt_dd >= 3, dd_ex + 0.5 * (rets[5] - _idx_ret_w(b["cl_300"], 5)), np.nan))

    # 4. Price proximity to N-day high & off-low
    for w in (20, 60, 120, 250, 500):
        add(f"f1_dist_hi_{w}d", c / np.maximum(b["hi_max"][w], 1e-4))
    for w in (60, 120, 250):
        add(f"f1_dist_lo_{w}d", c / np.maximum(b["lo_min"][w], 1e-4) - 1.0)

    # 5. RS Rank Momentum
    rk20 = cs_pct_rank(rets[20], mask=trad)
    for w in (5, 10, 20, 40):
        add(f"f1_rs_rank_mom_{w}d", rk20 - _lag(rk20, w))

    return f


def build_f2(b):
    """F2: Institutional Trend Accumulation & Price-Volume Structure (~73 factors)."""
    f = {}
    fam = "F2_Inst_Accum"
    c, o, h, l, vwap = b["adj_c_ff"], b["adj_o"], b["adj_h"], b["adj_l"], b["adj_v"]
    r1, amt0, amt_tr, vol0 = b["ret_1d"], b["amt_0"], b["amt_tr"], np.where(b["has_trade"], b["volume"], 0.0).astype(np.float32)
    turn_tr, clv, trad = b["turn_tr"], b["clv"], b["tradable"]
    T, N = c.shape

    def add(name, mat):
        f[name] = (fam, 1, np.where(b["has_trade"], mat, np.nan).astype(np.float32))

    ok_r = np.isfinite(r1)
    up_amt = np.where(ok_r & (r1 > 0), amt0, 0.0).astype(np.float32)
    dn_amt = np.where(ok_r & (r1 < 0), amt0, 0.0).astype(np.float32)
    bup_amt = np.where(ok_r & (r1 > 0.02), amt0, 0.0).astype(np.float32)
    bdn_amt = np.where(ok_r & (r1 < -0.02), amt0, 0.0).astype(np.float32)

    for w in (5, 10, 20, 40, 60, 120):
        su = rolling_sum(up_amt, w)
        sd = rolling_sum(dn_amt, w)
        add(f"f2_up_dn_amt_ratio_{w}d", np.log((su + 1e7) / (sd + 1e7)))
    for w in (20, 40, 60, 120):
        su = rolling_sum(bup_amt, w)
        sd = rolling_sum(bdn_amt, w)
        add(f"f2_big_up_dn_amt_{w}d", np.log((su + 1e7) / (sd + 1e7)))

    amt_ma20 = b["amt_ma"][20]
    turn_ma60 = rolling_mean(turn_tr, 60, min_p=20)
    vol_up_day = (ok_r & (r1 > 0) & (amt0 > 1.2 * amt_ma20)).astype(np.float32)
    vol_dn_day = (ok_r & (r1 < 0) & (amt0 > 1.2 * amt_ma20)).astype(np.float32)
    mild_acc = (ok_r & (r1 > 0) & (turn_tr >= 0.8 * turn_ma60) & (turn_tr <= 2.5 * turn_ma60)).astype(np.float32)

    for w in (10, 20, 40, 60):
        add(f"f2_vol_up_minus_dn_cnt_{w}d", rolling_mean(vol_up_day - vol_dn_day, w))
        add(f"f2_mild_turn_accum_{w}d", rolling_mean(mild_acc, w))

    for w in (20, 60, 120):
        amax = rolling_max(amt_tr, w)
        amed = rolling_median(amt_tr, w)
        add(f"f2_no_climax_ratio_{w}d", -np.log(np.maximum(amax, 1.0) / np.maximum(amed, 1.0)))

    log_amt = np.where(amt0 > 0, np.log(np.maximum(amt0, 1.0)), np.nan).astype(np.float32)
    log_amt_rel = np.where(amt0 > 0, np.log(np.maximum(amt0, 1.0) / np.maximum(amt_ma20, 1.0)), np.nan).astype(np.float32)
    c_df = pd.DataFrame(c)
    la_df = pd.DataFrame(log_amt)
    r1_df = pd.DataFrame(r1)
    lar_df = pd.DataFrame(log_amt_rel)

    for w in (10, 20, 40, 60):
        sl_a, _ = rolling_ols_slope_r2(log_amt, w)
        add(f"f2_amt_trend_slope_{w}d", sl_a)
        add(f"f2_pv_corr_{w}d", c_df.rolling(w, min_periods=max(5, w // 2)).corr(la_df).values.astype(np.float32))
        add(f"f2_ret_vol_corr_{w}d", r1_df.rolling(w, min_periods=max(5, w // 2)).corr(lar_df).values.astype(np.float32))

    # OBV normalized net signed volume & range position
    signed_vol = np.where(ok_r, np.sign(r1) * vol0, 0.0).astype(np.float64)
    obv = np.cumsum(signed_vol, axis=0)
    for w in (10, 20, 40, 60):
        obv_chg = obv - _lag(obv, w)
        v_sum = rolling_sum(vol0, w)
        add(f"f2_obv_slope_{w}d", np.where(v_sum > 0, obv_chg / np.maximum(v_sum, 1.0), np.nan))
    for w in (20, 60, 120, 250):
        omax = rolling_max(obv.astype(np.float32), w)
        omin = rolling_min(obv.astype(np.float32), w)
        add(f"f2_obv_dist_hi_{w}d", (obv.astype(np.float32) - omin) / np.maximum(omax - omin, 1e-4))
    for w in (20, 60):
        obv_norm = (obv - _lag(obv, w)) / np.maximum(rolling_sum(vol0, w), 1.0)
        ret_w = _ret_w(c, w)
        add(f"f2_obv_px_div_{w}d", cs_pct_rank(obv_norm.astype(np.float32), trad) - cs_pct_rank(ret_w, trad))

    # CMF (Chaikin Money Flow)
    clv_vol = np.where(np.isfinite(clv), clv * vol0, 0.0).astype(np.float32)
    cmf_cache = {}
    for w in (5, 10, 20, 40, 60):
        cmf_w = rolling_sum(clv_vol, w) / np.maximum(rolling_sum(vol0, w), 1.0)
        cmf_cache[w] = cmf_w
        if w >= 10:
            add(f"f2_cmf_{w}d", cmf_w)
    for w in (10, 20):
        add(f"f2_cmf_slope_{w}d", cmf_cache[5] - cmf_cache[w])

    # Split-invariant rolling adj_VWAP deviation & slope
    vwap_amt = np.where(np.isfinite(vwap) & (amt0 > 0), vwap * amt0, 0.0).astype(np.float64)
    r_vwap = {}
    for w in (5, 10, 20, 40, 60):
        vw = (rolling_sum(vwap_amt.astype(np.float32), w) / np.maximum(rolling_sum(amt0, w), 1.0)).astype(np.float32)
        r_vwap[w] = vw
        add(f"f2_vwap_dev_{w}d", np.where(vw > 0, c / vw - 1.0, np.nan))
    for w in (10, 20, 40):
        add(f"f2_vwap_slope_{w}d", np.where(r_vwap[w] > 0, r_vwap[5] / r_vwap[w] - 1.0, np.nan))

    # Trend Smoothness R^2, R^2 * slope, Frog-in-the-pan
    pos_d = (ok_r & (r1 > 0)).astype(np.float32)
    neg_d = (ok_r & (r1 < 0)).astype(np.float32)
    for w in (20, 40, 60, 120):
        sl, r2 = rolling_ols_slope_r2(b["log_c"], w)
        add(f"f2_trend_r2_{w}d", r2)
        add(f"f2_smooth_trend_{w}d", r2 * sl * np.sqrt(float(w)))
        ret_w = _ret_w(c, w)
        fp = np.sign(ret_w) * (rolling_mean(pos_d, w) - rolling_mean(neg_d, w))
        add(f"f2_frog_pan_{w}d", fp)

    # Amount above MA_m
    amt_60 = rolling_sum(amt0, 60)
    for m in (20, 60, 120, 250):
        above = np.where(c > b["ma"][m], amt0, 0.0).astype(np.float32)
        add(f"f2_amt_above_ma_{m}", rolling_sum(above, 60) / np.maximum(amt_60, 1.0))

    return f


def build_f3(b):
    """F3: VCP / Minervini / Wave-2 MA Pullback Reversal (~60 factors)."""
    f = {}
    fam = "F3_VCP_Breakout"
    c, o, h, l = b["adj_c_ff"], b["adj_o"], b["adj_h"], b["adj_l"]
    r1, amt0, amt_tr = b["ret_1d"], b["amt_0"], b["amt_tr"]
    ma, atr, rstd, himax, lomin = b["ma"], b["atr"], b["rstd"], b["hi_max"], b["lo_min"]

    def add(name, mat):
        f[name] = (fam, 1, np.where(b["has_trade"], mat, np.nan).astype(np.float32))

    # 1. ATR & Return Std Contraction ratios
    for a, b_w in [(5, 20), (5, 60), (10, 40), (10, 60), (20, 60), (20, 120)]:
        add(f"f3_neg_atr_ratio_{a}_{b_w}", -atr[a] / np.maximum(atr[b_w], 1e-5))
        add(f"f3_neg_std_ratio_{a}_{b_w}", -rstd[a] / np.maximum(rstd[b_w], 1e-5))

    # 2. Range Contraction & multi-stage VCP score
    rng10 = (himax[10] - lomin[10]) / np.maximum(c, 1e-4)
    rng20 = (himax[20] - lomin[20]) / np.maximum(c, 1e-4)
    rng40 = (himax[40] - lomin[40]) / np.maximum(c, 1e-4)
    rng80 = (himax[80] - lomin[80]) / np.maximum(c, 1e-4)
    for w in (20, 40, 60, 120):
        rng_w = (himax[w] - lomin[w]) / np.maximum(c, 1e-4)
        add(f"f3_range_contraction_{w}d", -rng10 / np.maximum(rng_w, 1e-5))
    vcp_3 = ((rng10 < rng20).astype(np.float32) + (rng20 < rng40).astype(np.float32)
             + (rng40 < rng80).astype(np.float32) + (b["amt_ma"][10] < b["amt_ma"][40]).astype(np.float32))
    add("f3_vcp_3stage", vcp_3)

    # 3. Bollinger Band Squeeze & Release
    bb_w20 = 2.0 * rolling_std(c, 20) / np.maximum(ma[20], 1e-4)
    for w in (60, 120, 250):
        bb_max = rolling_max(bb_w20, w)
        add(f"f3_bb_squeeze_{w}d", -bb_w20 / np.maximum(bb_max, 1e-5))
    bb_min_lag1_5 = rolling_min(_lag(bb_w20, 1), 5, min_p=2)
    bb_med_120 = rolling_median(bb_w20, 120)
    vol_surge = amt0 / np.maximum(b["amt_ma"][20], 1.0)
    for w in (10, 20, 40):
        sq_flag = (bb_min_lag1_5 / np.maximum(rolling_max(bb_w20, 120), 1e-5) < 0.55).astype(np.float32)
        add(f"f3_bb_sq_rel_bin_{w}d", rolling_max(sq_flag * vol_surge * np.maximum(r1, 0.0), w, min_p=1))
        sq_cont = np.clip(-np.log(np.maximum(bb_min_lag1_5, 1e-4) / np.maximum(bb_med_120, 1e-4)), 0.0, 3.0)
        add(f"f3_bb_sq_rel_cont_{w}d", rolling_mean(sq_cont * vol_surge * np.maximum(r1, 0.0), w, min_p=2))

    # 4. Higher Lows / Rising Base
    lo5 = lomin[5]
    hl_ok = (lo5 > _lag(lo5, 5)).astype(np.float32)
    log_lo5 = np.log(np.maximum(lo5, 1e-4))
    for w in (20, 40, 60, 120):
        add(f"f3_higher_lows_cnt_{w}d", rolling_mean(hl_ok, w))
    for w in (20, 40, 60):
        sl_lo, _ = rolling_ols_slope_r2(log_lo5, w)
        add(f"f3_higher_lows_slope_{w}d", sl_lo)

    # 5. Volume dry-up near highs & pullback dry-up
    near_hi60 = (c / np.maximum(himax[60], 1e-4) > 0.85).astype(np.float32)
    for w in (20, 60, 120):
        min_a3 = rolling_min(b["amt_ma"][3], 10, min_p=3)
        add(f"f3_vol_dryup_{w}d", (-min_a3 / np.maximum(b["amt_ma"][w], 1.0)) * near_hi60)
    dn_amt = np.where(np.isfinite(r1) & (r1 < 0), amt_tr, np.nan).astype(np.float32)
    for w in (10, 20, 40):
        add(f"f3_pullback_dry_amt_{w}d", -rolling_mean(dn_amt, w, min_p=2) / np.maximum(b["amt_ma"][w], 1.0))

    # 6. Wave-2 MA pullback support + engulfing ("太辰光/华正新材")
    ret60 = _ret_w(c, 60)
    dist60 = c / np.maximum(himax[60], 1e-4)
    dry_lag = np.clip(1.0 - _lag(b["amt_ma"][3], 1) / np.maximum(b["amt_ma"][20], 1.0), 0.0, 1.0)
    for m in (10, 20, 30, 60):
        prox = np.exp(-(((c / np.maximum(ma[m], 1e-4)) - 1.0) / 0.03) ** 2)
        add(f"f3_wave2_ma{m}_trig", (ret60 > 0.15).astype(np.float32) * prox * dry_lag * np.maximum(r1, 0.0))
        add(f"f3_wave2_ma{m}_cont", np.clip(dist60 - 0.70, 0.0, 0.30) * prox * dry_lag * (c > o).astype(np.float32))
    for m in (10, 20, 30):
        prox_lag = np.exp(-(((_lag(c, 1) / np.maximum(_lag(ma[m], 1), 1e-4)) - 1.0) / 0.035) ** 2)
        engulf = (c > b["prev_h_ff"]).astype(np.float32) * (amt0 > 1.2 * b["amt_ma"][5]).astype(np.float32)
        add(f"f3_wave2_engulf_ma{m}", prox_lag * engulf * np.clip(ret60, 0.0, 1.0))

    # 7. Minervini Trend Template score & continuous sub-components
    c_ma50 = c / np.maximum(ma[50], 1e-4) - 1.0
    c_ma150 = c / np.maximum(ma[150], 1e-4) - 1.0
    c_ma200 = c / np.maximum(ma[200], 1e-4) - 1.0
    ma200_sl = ma[200] / np.maximum(_lag(ma[200], 20), 1e-4) - 1.0
    above_lo250 = c / np.maximum(lomin[250], 1e-4) - 1.0
    near_hi250 = c / np.maximum(himax[250], 1e-4)
    m_score = (
        (c > ma[50]).astype(np.float32) + (c > ma[150]).astype(np.float32) + (c > ma[200]).astype(np.float32)
        + (ma[50] > ma[150]).astype(np.float32) + (ma[150] > ma[200]).astype(np.float32)
        + (ma200_sl > 0).astype(np.float32) + (above_lo250 >= 0.30).astype(np.float32)
        + (near_hi250 >= 0.75).astype(np.float32)
    )
    add("f3_minervini_score", m_score)
    add("f3_minervini_c_ma150", c_ma150)
    add("f3_minervini_ma200_slope", ma200_sl)
    add("f3_minervini_50_over_200", ma[50] / np.maximum(ma[200], 1e-4) - 1.0)
    add("f3_minervini_lo250_dist", above_lo250)
    add("f3_minervini_cont_combo", np.clip(c_ma50, -0.3, 0.5) + np.clip(ma200_sl * 5.0, -0.5, 0.5) + near_hi250)

    return f

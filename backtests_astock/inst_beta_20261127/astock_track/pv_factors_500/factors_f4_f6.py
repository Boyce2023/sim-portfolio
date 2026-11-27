#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
factors_f4_f6.py
Generates F4 (Liquidity & Capacity Sweet Spot), F5 (Non-ZT True Trend Genes),
and F6 (MA Alignment, Compression & Momentum Acceleration).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from factor_eval_core import (
    rolling_mean, rolling_sum, rolling_std, rolling_max, rolling_min,
    rolling_median, cs_pct_rank,
)
from factors_f1_f3 import _lag, _ret_w


def build_f4(b):
    """F4: Liquidity & Institutional Capacity Sweet Spot (~50 factors)."""
    f = {}
    fam = "F4_Liquidity_SweetSpot"
    c, amt0, amt_tr, r1, fcap = b["adj_c_ff"], b["amt_0"], b["amt_tr"], b["ret_1d"], b["fcap"]
    trad, amt_ma = b["tradable"], b["amt_ma"]
    T, N = c.shape

    def add(name, mat):
        f[name] = (fam, 1, np.where(b["has_trade"], mat, np.nan).astype(np.float32))

    # 1. Log avg amount & cross-sectional rank
    amt_ranks = {}
    for w in (3, 5, 10, 20, 60, 120):
        am_w = amt_ma[w] if w in amt_ma else rolling_mean(amt_tr, w)
        if w in (5, 10, 20, 60, 120):
            add(f"f4_log_amt_{w}d", np.log(np.maximum(am_w, 1e4)))
        rk = cs_pct_rank(am_w, trad)
        amt_ranks[w] = rk
        if w in (5, 20, 60):
            add(f"f4_cs_amt_rank_{w}d", rk)

    # 2. Amount market rank leap slope (entering top 50/100/200/300)
    for a, b_w in [(3, 20), (5, 20), (5, 60), (10, 60), (20, 60), (10, 120), (20, 120)]:
        add(f"f4_amt_rank_leap_{a}_{b_w}", amt_ranks[a] - amt_ranks[b_w])

    n_act = np.maximum(trad.sum(axis=1), 100)[:, None].astype(np.float32)
    for k in (50, 100, 200, 300):
        in_topk = (amt_ranks[5] >= (1.0 - float(k) / n_act)).astype(np.float32)
        add(f"f4_top_{k}_entry", in_topk * np.maximum(amt_ranks[5] - amt_ranks[60], 0.0))

    # 3. Market amount share & share leap
    tot_ma = {}
    for w in (5, 20, 60):
        tot_w = pd.Series(b["tot_mkt_amt"]).rolling(w, min_periods=max(2, w // 2)).mean().values.astype(np.float32)[:, None]
        sh_w = amt_ma[w] / np.maximum(tot_w, 1e6)
        tot_ma[w] = sh_w
        add(f"f4_mkt_amt_share_{w}d", sh_w)
    for a, b_w in [(5, 20), (5, 60), (20, 60)]:
        add(f"f4_mkt_amt_share_chg_{a}_{b_w}", tot_ma[a] / np.maximum(tot_ma[b_w], 1e-8) - 1.0)

    # 4. Self-relative amount multiple
    med60 = rolling_median(amt_tr, 60)
    med120 = rolling_median(amt_tr, 120)
    med250 = rolling_median(amt_tr, 250)
    add("f4_self_amt_mult_1_60", np.log(np.maximum(amt_tr, 1e4) / np.maximum(med60, 1e4)))
    add("f4_self_amt_mult_5_60", np.log(np.maximum(amt_ma[5], 1e4) / np.maximum(med60, 1e4)))
    add("f4_self_amt_mult_5_120", np.log(np.maximum(amt_ma[5], 1e4) / np.maximum(med120, 1e4)))
    add("f4_self_amt_mult_10_120", np.log(np.maximum(amt_ma[10], 1e4) / np.maximum(med120, 1e4)))
    add("f4_self_amt_mult_20_250", np.log(np.maximum(amt_ma[20], 1e4) / np.maximum(med250, 1e4)))

    # 5. Amihud illiquidity level & improvement
    amihud_1d = np.where(np.isfinite(r1) & (amt_tr > 0), np.abs(r1) / (amt_tr / 1e8), np.nan).astype(np.float32)
    amh = {w: rolling_mean(amihud_1d, w, min_p=max(2, w // 2)) for w in (5, 10, 20, 60, 120)}
    for w in (10, 20, 60):
        add(f"f4_neg_amihud_{w}d", -np.log(np.maximum(amh[w], 1e-7)))
    for a, b_w in [(5, 60), (10, 60), (20, 120)]:
        add(f"f4_amihud_improve_{a}_{b_w}", np.log(np.maximum(amh[b_w], 1e-7) / np.maximum(amh[a], 1e-7)))

    # 6. Float Market Cap & Inverted-U Capacity Sweet Spot Curves (200-700e8 & 1000e8+)
    fcap_ok = np.where(fcap > 1e6, fcap, np.nan).astype(np.float32)
    log_fcap = np.log(np.maximum(fcap_ok, 1e6))
    add("f4_log_fcap", log_fcap)
    add("f4_cs_fcap_rank", cs_pct_rank(log_fcap, trad))
    for tgt_yi in (200, 350, 500, 700, 1000):
        add(f"f4_sweet_{tgt_yi}e", np.exp(-((log_fcap - np.log(tgt_yi * 1e8)) / 0.70) ** 2))
    sweet_band = np.exp(-((log_fcap - np.log(380e8)) / 0.85) ** 2)
    add("f4_sweet_200_700_band", sweet_band)

    # 7. Liquidity-to-MCap capacity ratio
    fcap_yi = np.maximum(fcap_ok / 1e8, 10.0)
    for w in (5, 20, 60):
        add(f"f4_liq_cap_ratio_{w}d", (amt_ma[w] / 1e8) / np.sqrt(fcap_yi))
    add("f4_amt_vel_x_sweet", (amt_ranks[5] - amt_ranks[60]) * sweet_band)
    add("f4_amt20_x_sweet", amt_ranks[20] * sweet_band)

    return f


def build_f5(b):
    """F5: Non-Limit-Streak True Trend Genes (~50 factors)."""
    f = {}
    fam = "F5_NonZT_TrueTrend"
    c, o, h, l, vwap = b["adj_c_ff"], b["adj_o"], b["adj_h"], b["adj_l"], b["adj_v"]
    r1, is_zt, amt0, clv = b["ret_1d"], b["is_zt"], b["amt_0"], b["clv"]
    board_type, amt_ma = b["board_type"], b["amt_ma"]
    T, N = c.shape

    def add(name, mat):
        f[name] = (fam, 1, np.where(b["has_trade"], mat, np.nan).astype(np.float32))

    # 1. Non-ZT New N-day High days
    non_zt = (~is_zt) & b["has_trade"]
    for w in (10, 20, 40, 60, 120):
        is_nh_nonzt = (non_zt & (b["adj_c"] >= b["hi_max"][w] * 0.998)).astype(np.float32)
        add(f"f5_nonzt_newhigh_{w}d", rolling_mean(is_nh_nonzt, w))

    # 2. Cumulative return penalized by ZT count & ZT streak
    zt_f = is_zt.astype(np.float32)
    zt_streak2 = (is_zt & (_lag(zt_f, 1) > 0.5)).astype(np.float32)
    for w in (20, 40, 60, 120):
        ret_w = _ret_w(c, w)
        zt_cnt = rolling_sum(zt_f, w)
        add(f"f5_nonzt_cumret_{w}d", ret_w / (1.0 + zt_cnt))
    for w in (20, 60):
        ret_w = _ret_w(c, w)
        has_consec = (rolling_sum(zt_streak2, w) > 0.5).astype(np.float32)
        add(f"f5_nonzt_nostreak_{w}d", ret_w * (1.0 - 0.7 * has_consec))

    # 3. Medium-large non-limit positive candles (+3%+ & +5%+ without hitting limit)
    ok_r = np.isfinite(r1)
    med_pos = (ok_r & (~is_zt) & (r1 >= 0.03)).astype(np.float32)
    big_pos = (ok_r & (~is_zt) & (r1 >= 0.05)).astype(np.float32)
    for w in (10, 20, 40, 60):
        add(f"f5_big_nonzt_3p_{w}d", rolling_mean(med_pos, w))
        add(f"f5_super_nonzt_5p_{w}d", rolling_mean(big_pos, w))

    # 4. CLV & Amount-weighted CLV
    clv_amt = np.where(np.isfinite(clv) & (amt0 > 0), clv * amt0, 0.0).astype(np.float32)
    for w in (5, 10, 20, 40, 60):
        add(f"f5_clv_mean_{w}d", rolling_mean(clv, w))
        add(f"f5_clv_amt_wt_{w}d", rolling_sum(clv_amt, w) / np.maximum(rolling_sum(amt0, w), 1.0))

    # 5. Intraday Open-to-Close push & Tail-end rush (close vs VWAP)
    oc_ret = np.where(b["has_trade"] & (o > 0), c / o - 1.0, np.nan).astype(np.float32)
    oc_hit = (np.isfinite(oc_ret) & (oc_ret > 0)).astype(np.float32)
    tail_rush = np.where(b["has_trade"] & (vwap > 0), b["adj_c"] / vwap - 1.0, np.nan).astype(np.float32)
    for w in (5, 10, 20, 40):
        add(f"f5_intraday_oc_mean_{w}d", rolling_mean(oc_ret, w))
        add(f"f5_tail_rush_{w}d", rolling_mean(tail_rush, w))
    for w in (10, 20, 40):
        add(f"f5_intraday_oc_hit_{w}d", rolling_mean(oc_hit, w))

    # 6. Broken-ZT institutional absorption (touched high >= +8%/+16% without sealing, big volume & solid close)
    is_20_30 = (board_type >= 1)[None, :]
    touch_thresh = np.where(is_20_30, 0.15, 0.08)
    touch_r = np.where(b["has_trade"] & (b["prev_c_ff"] > 0), b["adj_h"] / b["prev_c_ff"] - 1.0, np.nan)
    absorb = (ok_r & (~is_zt) & (touch_r >= touch_thresh) & (r1 >= 0.04) & (amt0 > 1.5 * amt_ma[20])).astype(np.float32)
    for w in (10, 20, 40, 60):
        add(f"f5_broken_zt_absorb_{w}d", rolling_mean(absorb, w))

    # 7. Board Elasticity (10cm vs 20cm vs 30cm)
    is_20 = np.broadcast_to((board_type == 1)[None, :], (T, N)).astype(np.float32)
    is_30 = np.broadcast_to((board_type == 2)[None, :], (T, N)).astype(np.float32)
    lim_pct = np.where(board_type == 2, 0.30, np.where(board_type == 1, 0.20, 0.10))[None, :].astype(np.float32)
    ret20 = _ret_w(c, 20)
    rk_amt20 = cs_pct_rank(amt_ma[20], b["tradable"])
    add("f5_is_20cm", is_20)
    add("f5_is_30cm", is_30)
    add("f5_board_lim_pct", lim_pct)
    add("f5_board_lim_x_ret20", lim_pct * np.clip(ret20, -0.3, 1.0))
    add("f5_board_lim_x_nonzt", lim_pct * (ret20 / (1.0 + rolling_sum(zt_f, 20))))
    add("f5_20_30cm_x_amtrank", ((board_type >= 1)[None, :].astype(np.float32)) * rk_amt20)

    return f


def build_f6(b):
    """F6: MA Alignment, Compression & Momentum Acceleration (~60 factors)."""
    f = {}
    fam = "F6_MA_MomAccel"
    c, amt0, ma, himax = b["adj_c_ff"], b["amt_0"], b["ma"], b["hi_max"]
    T, N = c.shape

    def add(name, mat):
        f[name] = (fam, 1, np.where(b["has_trade"], mat, np.nan).astype(np.float32))

    # 1. Close over MA ratios
    for m in (5, 10, 20, 30, 40, 60, 120, 250):
        add(f"f6_c_over_ma{m}", c / np.maximum(ma[m], 1e-4) - 1.0)

    # 2. MA Ribbon Tightness / Compression
    grps = [
        ("5_10_20", [5, 10, 20]),
        ("5_10_20_60", [5, 10, 20, 60]),
        ("10_20_60_120", [10, 20, 60, 120]),
        ("20_60_120_250", [20, 60, 120, 250]),
        ("5_10_20_30_60", [5, 10, 20, 30, 60]),
    ]
    for gname, ms in grps:
        stack = np.stack([ma[m] for m in ms], axis=0)
        add(f"f6_ma_tight_std_{gname}", -np.std(stack, axis=0) / np.maximum(c, 1e-4))
    stack4 = np.stack([ma[5], ma[10], ma[20], ma[60]], axis=0)
    add("f6_ma_tight_rng_5_60", -(np.max(stack4, axis=0) - np.min(stack4, axis=0)) / np.maximum(c, 1e-4))

    # 3. MA Divergence Acceleration
    for a, b_w in [(5, 20), (10, 60), (20, 60), (20, 120), (60, 250)]:
        spread = ma[a] / np.maximum(ma[b_w], 1e-4) - 1.0
        add(f"f6_ma_div_accel_{a}_{b_w}", spread - _lag(spread, 5))

    # 4. MA Bullish Alignment Score & Golden Cross Recency
    bull_cnt = (
        (ma[5] > ma[10]).astype(np.float32)
        + (ma[10] > ma[20]).astype(np.float32)
        + (ma[20] > ma[60]).astype(np.float32)
        + (ma[60] > ma[120]).astype(np.float32)
        + (ma[120] > ma[250]).astype(np.float32)
    )
    add("f6_ma_bull_score", bull_cnt)
    add("f6_ma_bull_weighted", (
        (ma[5] / np.maximum(ma[10], 1e-4) - 1.0)
        + (ma[10] / np.maximum(ma[20], 1e-4) - 1.0)
        + (ma[20] / np.maximum(ma[60], 1e-4) - 1.0)
        + (ma[60] / np.maximum(ma[120], 1e-4) - 1.0)
    ))
    slope_up = sum(((ma[m] > _lag(ma[m], 5)).astype(np.float32) for m in (5, 10, 20, 60, 120)))
    add("f6_ma_slope_up_cnt", slope_up)

    def _recency_cross(a, b_w):
        above = ma[a] > ma[b_w]
        cross = above & (~(_lag(above.astype(np.float32), 1) > 0.5))
        # Days since last golden cross (decayed as exp(-days/20) when currently above)
        out = np.zeros((T, N), dtype=np.float32)
        last = np.full(N, -999, dtype=np.int32)
        for t in range(T):
            last[cross[t]] = t
            ok = above[t] & (last >= 0)
            out[t, ok] = np.exp(-(t - last[ok]) / 20.0)
        return out

    add("f6_golden_cross_rec_20_60", _recency_cross(20, 60))
    add("f6_golden_cross_rec_60_250", _recency_cross(60, 250))

    # 5. Classic Skip-Recent Momentum (12-1, 6-1, 3-1, etc.)
    for w, sk in [(250, 20), (120, 20), (60, 20), (60, 10), (40, 10), (20, 5)]:
        c_sk = _lag(c, sk)
        c_w = _lag(c, w)
        add(f"f6_skip_mom_{w}_{sk}", np.where(c_w > 0, c_sk / c_w - 1.0, np.nan))

    # 6. Momentum Acceleration (normalized daily velocity & diff)
    rets = {w: _ret_w(c, w) for w in (5, 10, 20, 40, 60, 120, 250)}
    for a, b_w in [(5, 20), (10, 40), (20, 60), (20, 120), (40, 120), (60, 250)]:
        add(f"f6_mom_accel_{a}_{b_w}", rets[a] / float(a) - rets[b_w] / float(b_w))
    for a, b_w in [(10, 20), (20, 40), (20, 60), (40, 120)]:
        add(f"f6_mom_diff_{a}_{b_w}", rets[a] - _lag(rets[b_w], a))

    # 7. Consecutive streaks & New-high days / recency
    def _streak(cond):
        out = np.zeros((T, N), dtype=np.float32)
        cur = np.zeros(N, dtype=np.float32)
        for t in range(T):
            cur = np.where(cond[t], cur + 1.0, 0.0)
            out[t] = cur
        return out

    add("f6_streak_up", _streak(np.isfinite(b["ret_1d"]) & (b["ret_1d"] > 0)))
    add("f6_streak_above_ma5", _streak(c > ma[5]))
    add("f6_streak_above_ma20", _streak(c > ma[20]))

    for w in (20, 60, 120, 250):
        nh = (b["has_trade"] & (b["adj_c"] >= himax[w] * 0.998)).astype(np.float32)
        add(f"f6_newhigh_days_{w}d", rolling_mean(nh, w))

    for w in (60, 250):
        nh = b["has_trade"] & (b["adj_c"] >= himax[w] * 0.998)
        rec = np.zeros((T, N), dtype=np.float32)
        last = np.full(N, -999, dtype=np.int32)
        for t in range(T):
            last[nh[t]] = t
            ok = last >= 0
            rec[t, ok] = np.exp(-(t - last[ok]) / float(w / 4.0))
        add(f"f6_recency_hi_{w}d", rec)

    # 8. Box Breakout Span (prior consolidation tightness * fresh breakout)
    vol_r = amt0 / np.maximum(b["amt_ma"][20], 1.0)
    for w in (20, 40, 60, 120):
        hi_lag = _lag(himax[w], 1)
        lo_lag = _lag(b["lo_min"][w], 1)
        rng_lag = (hi_lag - lo_lag) / np.maximum(hi_lag, 1e-4)
        brk_bin = (c > hi_lag).astype(np.float32)
        brk_str = c / np.maximum(hi_lag, 1e-4) - 1.0
        add(f"f6_box_brk_bin_{w}d", brk_bin * np.clip(1.0 - rng_lag, 0.0, 1.0) * np.minimum(vol_r, 4.0))
        add(f"f6_box_brk_cont_{w}d", brk_str * np.clip(1.0 - rng_lag, 0.0, 1.0))
        if w in (40, 60, 120):
            # Days spent strictly below previous high before breaking out
            below_cnt = rolling_sum((c < hi_lag).astype(np.float32), w)
            add(f"f6_box_days_brk_{w}d", (below_cnt / float(w)) * np.maximum(brk_str, 0.0) * np.minimum(vol_r, 4.0))

    return f

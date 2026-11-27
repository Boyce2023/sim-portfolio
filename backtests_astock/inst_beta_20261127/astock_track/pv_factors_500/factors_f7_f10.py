#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
factors_f7_f10.py
Generates F7 (Chip Distribution, Overhead Supply & Drawdown Recovery),
F8 (Turnover, Volatility, IVOL & Microstructure),
F9 (Cross-Stock Synergy, L1/L2/KPL & Rolling 60d Peer-Cluster Diffusion),
and F10 (Nonlinear Domain Interactions).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from factor_eval_core import (
    rolling_mean, rolling_sum, rolling_std, rolling_max, rolling_min,
    rolling_skew, rolling_kurt, cs_pct_rank,
)
from factors_f1_f3 import _lag, _ret_w


def build_f7(b):
    """F7: Chip Distribution, Overhead Supply & Drawdown Recovery (~50 factors)."""
    f = {}
    fam = "F7_Chip_Overhead"
    c, vwap, turn_tr, amt0 = b["adj_c_ff"], b["adj_v"], b["turn_tr"], b["amt_0"]
    ma, himax, lomin = b["ma"], b["hi_max"], b["lo_min"]
    T, N = c.shape

    def add(name, mat):
        f[name] = (fam, 1, np.where(b["has_trade"], mat, np.nan).astype(np.float32))

    # 1. Recursive CYQ Cost (C_t = min(1, d*turn)*vwap + (1 - min(1, d*turn))*C_{t-1})
    turn0 = np.where(b["has_trade"] & np.isfinite(turn_tr), turn_tr, 0.0).astype(np.float32)
    vwap_clean = np.where(b["has_trade"] & np.isfinite(vwap), vwap, c).astype(np.float32)
    for d in (0.5, 1.0, 2.0):
        cyq = np.copy(vwap_clean)
        cur = np.where(np.isfinite(cyq[0]), cyq[0], 10.0).astype(np.float32)
        for t in range(T):
            w_t = np.minimum(1.0, d * turn0[t])
            valid_t = b["has_trade"][t] & np.isfinite(vwap_clean[t]) & (vwap_clean[t] > 0)
            init_t = valid_t & (~np.isfinite(cur) | (cur <= 0))
            cur = np.where(init_t, vwap_clean[t], cur)
            cur = np.where(valid_t & (~init_t), w_t * vwap_clean[t] + (1.0 - w_t) * cur, cur)
            cyq[t] = cur
        add(f"f7_cyq_profit_d{str(d).replace('.','')}", np.where(cyq > 0, c / cyq - 1.0, np.nan))
        if d == 1.0:
            for w in (5, 10, 20):
                add(f"f7_cyq_cost_slope_{w}d", np.where(_lag(cyq, w) > 0, cyq / _lag(cyq, w) - 1.0, np.nan))

    # 2. Fast contiguous 2D lag accumulation for rolling overhead trapped-supply & chip concentration [60, 120, 250, 500]
    wins = (60, 120, 250, 500)
    low_over_turn = {}
    low_over_amt = {}
    chip_conc = {}
    chip_margin = {}

    vw_ok = np.where(np.isfinite(vwap_clean), vwap_clean, 0.0).astype(np.float32)
    tu_cum = {w: _lag(rolling_sum(turn0, w, min_p=1), 1) for w in wins}
    am_cum = {w: _lag(rolling_sum(amt0, w, min_p=1), 1) for w in wins}
    am_vw_cum = {w: _lag(rolling_sum((amt0 * vw_ok).astype(np.float32), w, min_p=1), 1) for w in wins}
    tu_vw_cum = {w: _lag(rolling_sum((turn0 * vw_ok).astype(np.float32), w, min_p=1), 1) for w in (60, 120, 250)}
    tu_vw2_cum = {w: _lag(rolling_sum((turn0 * (vw_ok ** 2)).astype(np.float32), w, min_p=1), 1) for w in (60, 120, 250)}

    for w in wins:
        avg_cost_a = am_vw_cum[w] / np.maximum(am_cum[w], 1.0)
        chip_margin[w] = np.where((am_cum[w] > 1.0) & (c > 0), (c - avg_cost_a) / np.maximum(c, 1e-4), np.nan).astype(np.float32)
        if w in (60, 120, 250):
            mu_t = tu_vw_cum[w] / np.maximum(tu_cum[w], 1e-6)
            var_t = np.maximum(tu_vw2_cum[w] / np.maximum(tu_cum[w], 1e-6) - mu_t ** 2, 0.0)
            chip_conc[w] = np.where((tu_cum[w] > 1e-6) & (mu_t > 0), -np.sqrt(var_t) / np.maximum(mu_t, 1e-4), np.nan).astype(np.float32)

    acc_tu_bel = np.zeros((T, N), dtype=np.float32)
    acc_am_bel = np.zeros((T, N), dtype=np.float32)
    max_a = amt0.copy()
    vw_at_max = vwap_clean.copy()
    maxvol_px_ratios = {}
    maxvol_amt_max = {}

    for k in range(1, 501):
        bel = vwap_clean[:-k] <= c[k:]
        acc_tu_bel[k:] += turn0[:-k] * bel
        acc_am_bel[k:] += amt0[:-k] * bel
        if k in wins:
            low_over_turn[k] = np.where(tu_cum[k] > 1e-6, acc_tu_bel / np.maximum(tu_cum[k], 1e-6), np.nan).astype(np.float32)
            low_over_amt[k] = np.where(am_cum[k] > 1.0, acc_am_bel / np.maximum(am_cum[k], 1.0), np.nan).astype(np.float32)
        if k < 500:
            better = amt0[:-k] > max_a[k:]
            max_a[k:][better] = amt0[:-k][better]
            vw_at_max[k:][better] = vwap_clean[:-k][better]
            if (k + 1) in wins:
                w_snap = k + 1
                maxvol_px_ratios[w_snap] = np.where(vw_at_max > 0, c / np.maximum(vw_at_max, 1e-4) - 1.0, np.nan).astype(np.float32)
                maxvol_amt_max[w_snap] = max_a.copy()

    for w in wins:
        add(f"f7_low_overhead_turn_{w}d", low_over_turn[w])
        add(f"f7_low_overhead_amt_{w}d", low_over_amt[w])
        add(f"f7_chip_profit_margin_{w}d", chip_margin[w])
    for w in (60, 120, 250):
        add(f"f7_chip_conc_{w}d", chip_conc[w])

    # Unlock surge (overhead rapidly cleared in past 5/10/20d)
    for w in (5, 10, 20):
        add(f"f7_unlock_surge_120_{w}d", low_over_turn[120] - _lag(low_over_turn[120], w))
        add(f"f7_unlock_surge_250_{w}d", low_over_turn[250] - _lag(low_over_turn[250], w))

    # 3. Position in N-day range & drawdown recovery
    for w in (20, 60, 120, 250, 500):
        rng = np.maximum(himax[w] - lomin[w], 1e-4)
        add(f"f7_pos_in_range_{w}d", (c - lomin[w]) / rng)
    for w in (120, 250, 500):
        # Recovery ratio from w-day drawdown weighted by off-bottom rebound
        dd = c / np.maximum(himax[w], 1e-4) - 1.0
        reb = c / np.maximum(lomin[w], 1e-4) - 1.0
        add(f"f7_dd_recovery_{w}d", reb / (np.abs(dd) + 0.05))

    # 4. Base below MA250/120/60 & fresh reclaim
    for m in (60, 120, 250):
        below_days = rolling_mean((_lag(c, 5) < _lag(ma[m], 5)).astype(np.float32), 250)
        reclaim = ((c > ma[m]) & (_lag(c, 10) < _lag(ma[m], 10))).astype(np.float32)
        add(f"f7_reclaim_ma{m}_base", below_days * reclaim)
    add("f7_reclaim_ma250_dist", (c / np.maximum(ma[250], 1e-4) - 1.0) * rolling_mean((_lag(c, 10) < _lag(ma[250], 10)).astype(np.float32), 250))

    # 5. Price relative to VWAP on max-amount battleground day in past W days
    for w in wins:
        px_ratio = maxvol_px_ratios[w]
        add(f"f7_maxvol_px_ratio_{w}d", px_ratio)
        if w in (60, 120, 250):
            add(f"f7_above_maxvol_amt_{w}d", (px_ratio > 0).astype(np.float32) * (amt0 / np.maximum(maxvol_amt_max[w], 1.0)))

    return f


def build_f8(b):
    """F8: Turnover, Volatility, IVOL & Candlestick Microstructure (~50 factors)."""
    f = {}
    fam = "F8_Vol_IVOL_Crowd"
    c, o, h, l = b["adj_c_ff"], b["adj_o"], b["adj_h"], b["adj_l"]
    r1, turn_tr, prev_c, prev_h = b["ret_1d"], b["turn_tr"], b["prev_c_ff"], b["prev_h_ff"]
    r300 = b["r_300"][:, None]
    T, N = c.shape

    def add(name, mat):
        f[name] = (fam, 1, np.where(b["has_trade"], mat, np.nan).astype(np.float32))

    # 1. Turnover level, self-percentile & dispersion
    for w in (5, 10, 20, 60, 120):
        add(f"f8_turn_mean_{w}d", rolling_mean(turn_tr, w))
    for w in (120, 250):
        tmin = rolling_min(turn_tr, w)
        tmax = rolling_max(turn_tr, w)
        add(f"f8_turn_pct_self_{w}d", (turn_tr - tmin) / np.maximum(tmax - tmin, 1e-6))
    for w in (20, 60):
        tm = rolling_mean(turn_tr, w)
        ts = rolling_std(turn_tr, w)
        add(f"f8_turn_steady_{w}d", -ts / np.maximum(tm, 1e-6))

    # 2. Realized Volatility & Parkinson High-Low Vol (negated = smoother trend preference)
    for w in (5, 10, 20, 60, 120):
        add(f"f8_neg_rvol_{w}d", -b["rstd"][w] * np.sqrt(242.0))
    hl_log_sq = np.where(b["has_trade"] & (h > l) & (l > 0), np.log(h / np.maximum(l, 1e-4)) ** 2, np.nan).astype(np.float32)
    for w in (10, 20, 60):
        add(f"f8_neg_parkinson_{w}d", -np.sqrt(np.maximum(rolling_mean(hl_log_sq, w) / (4.0 * np.log(2.0)), 0.0) * 242.0))

    # 3. IVOL, Idiosyncratic Share (1 - R^2) & Market Beta vs CSI300
    ok_r = np.isfinite(r1)
    r1_0 = np.where(ok_r, r1, 0.0).astype(np.float32)
    rm_0 = np.broadcast_to(r300, (T, N)).astype(np.float32)
    for w in (20, 60, 120):
        cnt = rolling_sum(ok_r.astype(np.float32), w, min_p=max(10, w // 2))
        sx = rolling_sum(np.where(ok_r, rm_0, 0.0), w, min_p=10)
        sy = rolling_sum(r1_0, w, min_p=10)
        sxx = rolling_sum(np.where(ok_r, rm_0 * rm_0, 0.0), w, min_p=10)
        syy = rolling_sum(r1_0 * r1_0, w, min_p=10)
        sxy = rolling_sum(np.where(ok_r, rm_0 * r1_0, 0.0), w, min_p=10)
        mx, my = sx / np.maximum(cnt, 1.0), sy / np.maximum(cnt, 1.0)
        vx = np.maximum(sxx / np.maximum(cnt, 1.0) - mx * mx, 1e-9)
        vy = np.maximum(syy / np.maximum(cnt, 1.0) - my * my, 1e-9)
        cxy = sxy / np.maximum(cnt, 1.0) - mx * my
        beta = cxy / vx
        r2_m = np.clip((cxy ** 2) / (vx * vy), 0.0, 1.0)
        ivol = np.sqrt(np.maximum(vy * (1.0 - r2_m), 0.0) * 242.0)
        add(f"f8_neg_ivol_{w}d", np.where(cnt >= 10, -ivol, np.nan))
        add(f"f8_idio_share_{w}d", np.where(cnt >= 10, 1.0 - r2_m, np.nan))
        add(f"f8_mkt_beta_{w}d", np.where(cnt >= 10, beta, np.nan))

    # 4. Skewness, Kurtosis & Upside/Downside Semivariance Ratio
    up_sq = np.where(ok_r & (r1 > 0), r1 * r1, 0.0).astype(np.float32)
    dn_sq = np.where(ok_r & (r1 < 0), r1 * r1, 0.0).astype(np.float32)
    for w in (20, 60, 120):
        add(f"f8_skew_{w}d", rolling_skew(r1, w))
        add(f"f8_neg_kurt_{w}d", -rolling_kurt(r1, w))
        su = rolling_sum(up_sq, w)
        sd = rolling_sum(dn_sq, w)
        add(f"f8_upside_semi_ratio_{w}d", np.log((su + 1e-6) / (sd + 1e-6)))

    # 5. Unfilled breakaway gaps & Overnight gap ratio
    gap_hold = np.where(
        b["has_trade"] & (prev_h > 0) & (l > prev_h * 0.995) & (o > prev_h),
        np.maximum(o / np.maximum(prev_h, 1e-4) - 1.0, 0.0),
        0.0
    ).astype(np.float32)
    gap_ret = np.where(b["has_trade"] & (prev_c > 0), o / np.maximum(prev_c, 1e-4) - 1.0, np.nan).astype(np.float32)
    for w in (5, 10, 20, 60):
        add(f"f8_gap_unfilled_{w}d", rolling_sum(gap_hold, w))
    for w in (10, 20):
        add(f"f8_gap_ret_sum_{w}d", rolling_sum(gap_ret, w))

    # 6. Candle body ratio & shadow asymmetry
    rng = np.maximum(h - l, 1e-5)
    body_r = np.where(b["has_trade"], (c - o) / rng, np.nan).astype(np.float32)
    up_shad = np.where(b["has_trade"], (h - np.maximum(o, c)) / rng, np.nan).astype(np.float32)
    lo_shad_ok = np.where(b["has_trade"] & ok_r & (r1 > -0.02), (np.minimum(o, c) - l) / rng, np.nan).astype(np.float32)
    for w in (5, 10, 20, 60):
        add(f"f8_body_ratio_{w}d", rolling_mean(body_r, w))
        add(f"f8_no_upper_shadow_{w}d", -rolling_mean(up_shad, w))
    for w in (10, 20):
        add(f"f8_lower_shadow_support_{w}d", rolling_mean(lo_shad_ok, w, min_p=3))

    return f


def build_f9(b, skip_peer60=False):
    """F9: Cross-Stock Synergy, L1/L2/L3/KPL/LHB & Rolling 60d Peer-Cluster Diffusion (~60 factors)."""
    f = {}
    fam = "F9_CrossStock_Diffusion"
    c, r1, amt0, fcap = b["adj_c_ff"], b["ret_1d"], b["amt_0"], b["fcap"]
    n_l2, trad = b["n_l2"], b["tradable"]
    amt_ma = b["amt_ma"]
    T, N = c.shape

    def add(name, mat):
        f[name] = (fam, 1, np.where(b["has_trade"], mat, np.nan).astype(np.float32))

    rets = {w: _ret_w(c, w) for w in (5, 10, 20, 40, 60)}
    cl_l1 = np.cumsum(np.log1p(np.clip(b["l1_ret"], -0.3, 0.5)), axis=0, dtype=np.float64)
    cl_l2 = np.cumsum(np.log1p(np.clip(b["l2_ret"], -0.3, 0.5)), axis=0, dtype=np.float64)
    cl_l3 = np.cumsum(np.log1p(np.clip(b["l3_ret"], -0.3, 0.5)), axis=0, dtype=np.float64)
    for w in (5, 10, 20, 40, 60):
        l1_rw = np.full((T, N), np.nan, dtype=np.float32)
        l2_rw = np.full((T, N), np.nan, dtype=np.float32)
        l3_rw = np.full((T, N), np.nan, dtype=np.float32)
        l1_rw[w:] = np.expm1(cl_l1[w:] - cl_l1[:-w]).astype(np.float32)
        l2_rw[w:] = np.expm1(cl_l2[w:] - cl_l2[:-w]).astype(np.float32)
        l3_rw[w:] = np.expm1(cl_l3[w:] - cl_l3[:-w]).astype(np.float32)
        add(f"f9_l1_ew_ret_{w}d", l1_rw)
        add(f"f9_l2_ew_ret_{w}d", l2_rw)
        if w in (5, 10, 20, 40):
            add(f"f9_l3_ew_ret_{w}d", l3_rw)
        if w == 20:
            l2_ret20_cache = l2_rw

    for w in (5, 10, 20):
        add(f"f9_l1_amt_share_chg_{w}d", b["l1_amt_sh"] / np.maximum(_lag(b["l1_amt_sh"], w), 1e-6) - 1.0)
        add(f"f9_l2_amt_share_chg_{w}d", b["l2_amt_sh"] / np.maximum(_lag(b["l2_amt_sh"], w), 1e-6) - 1.0)
        if w in (5, 20):
            add(f"f9_l3_amt_share_chg_{w}d", b["l3_amt_sh"] / np.maximum(_lag(b["l3_amt_sh"], w), 1e-6) - 1.0)

    # L2 Leader return (max ret_w among top-3 largest fcap stocks in same PIT L2), L2 breadth & diffusion lag
    sw_l2 = b["sw_l2"]
    l2_amt_sum = np.zeros((T, N), dtype=np.float32)
    l2_breadth = {w: np.full((T, N), np.nan, dtype=np.float32) for w in (10, 20, 40)}
    l2_leader = {w: np.full((T, N), np.nan, dtype=np.float32) for w in (10, 20, 40)}

    for lid in range(n_l2):
        cols = np.flatnonzero((sw_l2 == lid).any(axis=0))
        if len(cols) == 0:
            continue
        m = sw_l2[:, cols] == lid
        sub_a = np.nansum(np.where(m, amt0[:, cols], 0.0), axis=1)
        l2_amt_sum[:, cols] = np.where(m, sub_a[:, None], l2_amt_sum[:, cols])
        sub_fcap = np.where(m & trad[:, cols], fcap[:, cols], -1.0)
        k_top = min(3, len(cols))
        top_idx = np.argpartition(sub_fcap, -k_top, axis=1)[:, -k_top:]
        ti = np.arange(T)[:, None]
        for w in (10, 20, 40):
            sub_rw = np.where(m & trad[:, cols], rets[w][:, cols], np.nan)
            top_rw = sub_rw[ti, top_idx]
            with np.errstate(all="ignore"):
                ld_v = np.nan_to_num(np.nanmax(top_rw, axis=1), nan=0.0)[:, None]
                br_v = np.nan_to_num(np.nanmean((sub_rw > 0).astype(np.float32) * np.where(np.isfinite(sub_rw), 1.0, np.nan), axis=1), nan=0.5)[:, None]
            l2_leader[w][:, cols] = np.where(m, ld_v, l2_leader[w][:, cols])
            l2_breadth[w][:, cols] = np.where(m, br_v, l2_breadth[w][:, cols])

    amt_surge5 = amt_ma[5] / np.maximum(amt_ma[20], 1.0)
    for w in (10, 20, 40):
        add(f"f9_l2_leader_ret_{w}d", l2_leader[w])
        add(f"f9_l2_breadth_{w}d", l2_breadth[w])
        lag_room = l2_leader[w] - rets[w]
        add(f"f9_l2_diffusion_lag_{w}d", lag_room * np.clip(rets[5], 0.0, 0.3) * np.clip(amt_surge5, 0.0, 4.0))

    sh_in_l2_5 = amt_ma[5] / np.maximum(rolling_mean(l2_amt_sum, 5), 1.0)
    sh_in_l2_20 = amt_ma[20] / np.maximum(rolling_mean(l2_amt_sum, 20), 1.0)
    add("f9_stock_share_l2_5d", sh_in_l2_5)
    add("f9_stock_share_l2_20d", sh_in_l2_20)
    add("f9_stock_share_l2_leap", sh_in_l2_5 / np.maximum(sh_in_l2_20, 1e-6) - 1.0)

    # Rolling 60d Correlation Peer-Cluster Diffusion (strictly trailing [t-60..t-1], updated every 5d)
    r1_clean = np.where(np.isfinite(r1), np.clip(r1, -0.25, 0.25), 0.0).astype(np.float32)
    peer_ret = {w: np.full((T, N), np.nan, dtype=np.float32) for w in (5, 10, 20, 40)}
    peer_max = {w: np.full((T, N), np.nan, dtype=np.float32) for w in (10, 20, 40)}
    peer_amt_surge = np.full((T, N), np.nan, dtype=np.float32)
    peer_amt_surge20 = np.full((T, N), np.nan, dtype=np.float32)

    K_PEERS = 10
    cur_peers = None  # tuple (act_cols, peer_global_idx (len(act), K_PEERS))
    if not skip_peer60:
        for t in range(60, T):
            if (t - 60) % 5 == 0:
                act = np.flatnonzero(trad[t] & (b["amt20"][t] >= 3e7))
                if len(act) >= 50:
                    W_r = r1_clean[t - 60 : t, act].T  # (M, 60)
                    mu = W_r.mean(axis=1, keepdims=True)
                    sd = W_r.std(axis=1, keepdims=True) + 1e-6
                    Z = (W_r - mu) / sd
                    C = (Z @ Z.T) / 60.0
                    np.fill_diagonal(C, -9.0)
                    top_local = np.argpartition(C, -K_PEERS, axis=1)[:, -K_PEERS:]
                    cur_peers = (act, act[top_local])
            if cur_peers is not None:
                act, p_idx = cur_peers
                for w in (5, 10, 20, 40):
                    vals = rets[w][t][p_idx]
                    peer_ret[w][t, act] = np.nanmean(vals, axis=1)
                    if w in (10, 20, 40):
                        peer_max[w][t, act] = np.nanmax(vals, axis=1)
                peer_amt_surge[t, act] = np.nanmean(amt_surge5[t][p_idx], axis=1)
                peer_amt_surge20[t, act] = np.nanmean((amt_ma[20][t] / np.maximum(_lag(amt_ma[20], 20)[t], 1.0))[p_idx], axis=1)

    for w in (5, 10, 20, 40):
        add(f"f9_peer60_ret_{w}d", peer_ret[w])
    for w in (10, 20, 40):
        add(f"f9_peer60_leader_max_{w}d", peer_max[w])
        add(f"f9_peer60_diffusion_{w}d", (peer_max[w] - rets[w]) * np.clip(rets[5], 0.0, 0.3) * np.clip(amt_surge5, 0.0, 4.0))
    add("f9_peer60_amt_surge_5d", peer_amt_surge)
    add("f9_peer60_amt_surge_20d", peer_amt_surge20)

    # KPL PIT Plates count (valid >= 2018-04-03) & LHB Institutional Net Buy (valid >= 2021-01-04)
    kpl = b["kpl_cnt"]
    kpl_active = (kpl.sum(axis=1) > 0)[:, None]
    kpl_clean = np.where(kpl_active, kpl, np.nan).astype(np.float32)
    add("f9_kpl_cnt_1d", kpl_clean)
    add("f9_kpl_cnt_5d", np.where(kpl_active, rolling_sum(kpl, 5), np.nan))
    add("f9_kpl_cnt_20d", np.where(kpl_active, rolling_sum(kpl, 20), np.nan))

    lhb_net = b["lhb_inst_net"]
    lhb_act = (np.abs(lhb_net).sum(axis=1) > 0)
    # mark from first active LHB day onward
    i_lhb0 = int(np.flatnonzero(lhb_act)[0]) if np.any(lhb_act) else T
    lhb_mask = np.zeros((T, 1), dtype=bool)
    lhb_mask[i_lhb0:, 0] = True
    lhb_ratio = lhb_net / np.maximum(fcap, 1e8)
    for w in (5, 20, 60):
        add(f"f9_lhb_inst_net_{w}d", np.where(lhb_mask, rolling_sum(lhb_ratio, w), np.nan))

    # Style Betas & Mainline Hot-Leader Correlation
    ok_r = np.isfinite(r1)
    r1_0 = np.where(ok_r, r1, 0.0).astype(np.float32)
    st_cx = (b["r_cx"] - b["r_300"])[:, None]
    st_1000 = (b["r_1000"] - b["r_300"])[:, None]

    # Top-30 amount surge portfolio (lagged 1d signal -> today's return, strictly PIT!)
    top30_ret = np.zeros(T, dtype=np.float32)
    surge_prev = _lag(amt_surge5, 1)
    for t in range(25, T):
        cand = np.flatnonzero(trad[t] & (b["amt20"][t] >= 2e8) & np.isfinite(surge_prev[t]))
        if len(cand) >= 30:
            s_v = surge_prev[t, cand]
            top30 = cand[np.argpartition(s_v, -30)[-30:]]
            top30_ret[t] = float(np.nanmean(r1_0[t, top30]))

    def _roll_beta_or_corr(fac_1d, w, mode="beta"):
        fm = np.broadcast_to(fac_1d[:, None] if fac_1d.ndim == 1 else fac_1d, (T, N)).astype(np.float32)
        cnt = rolling_sum(ok_r.astype(np.float32), w, min_p=10)
        sx = rolling_sum(np.where(ok_r, fm, 0.0), w, min_p=10)
        sy = rolling_sum(r1_0, w, min_p=10)
        sxx = rolling_sum(np.where(ok_r, fm * fm, 0.0), w, min_p=10)
        syy = rolling_sum(r1_0 * r1_0, w, min_p=10)
        sxy = rolling_sum(np.where(ok_r, fm * r1_0, 0.0), w, min_p=10)
        mx, my = sx / np.maximum(cnt, 1.0), sy / np.maximum(cnt, 1.0)
        vx = np.maximum(sxx / np.maximum(cnt, 1.0) - mx * mx, 1e-9)
        vy = np.maximum(syy / np.maximum(cnt, 1.0) - my * my, 1e-9)
        cxy = sxy / np.maximum(cnt, 1.0) - mx * my
        if mode == "beta":
            return np.where(cnt >= 10, cxy / vx, np.nan).astype(np.float32)
        return np.where(cnt >= 10, cxy / np.sqrt(vx * vy), np.nan).astype(np.float32)

    for w in (20, 60):
        add(f"f9_beta_cx_vs_300_{w}d", _roll_beta_or_corr(st_cx, w, "beta"))
        add(f"f9_beta_1000_vs_300_{w}d", _roll_beta_or_corr(st_1000, w, "beta"))
        add(f"f9_corr_hot_leaders_{w}d", _roll_beta_or_corr(top30_ret, w, "corr"))

    # High-low switch
    dist250 = c / np.maximum(b["hi_max"][250], 1e-4)
    add("f9_hilow_switch_l2", cs_pct_rank(l2_ret20_cache, trad) - cs_pct_rank(dist250, trad))
    add("f9_hilow_switch_peer", cs_pct_rank(peer_ret[20], trad) - cs_pct_rank(dist250, trad))

    return f


def build_f10(b, cached_f):
    """F10: Domain Interactions & Nonlinear Composite Mechanisms (~45 factors)."""
    f = {}
    fam = "F10_Interactions"
    trad = b["tradable"]
    T, N = b["adj_c_ff"].shape

    def add(name, mat):
        f[name] = (fam, 1, np.where(b["has_trade"], mat, np.nan).astype(np.float32))

    # Helper: cross-sectional pct rank of an existing factor in cached_f
    rk_cache = {}
    def rk(name):
        if name not in rk_cache:
            rk_cache[name] = cs_pct_rank(cached_f[name][2], trad)
        return rk_cache[name]

    # 1. Amount Rank Leap x Trend Smoothness R^2
    for w in (20, 40, 60):
        add(f"f10_amtleap_x_smooth_{w}", rk("f4_amt_rank_leap_5_60") * rk(f"f2_smooth_trend_{w}d"))
    add("f10_amtleap5_20_x_r2_20", rk("f4_amt_rank_leap_5_20") * rk("f2_trend_r2_20d"))

    # 2. Downside Resilience x Low Overhead Supply
    for w in (60, 120):
        add(f"f10_resil_x_lowover_{w}", rk(f"f1_down_ex_300_{w}d") * rk(f"f7_low_overhead_turn_{w}d"))
    add("f10_resil250_x_lowover250", rk("f1_down_ex_300_120d") * rk("f7_low_overhead_turn_250d"))
    add("f10_downhit_x_lowover", rk("f1_down_pos_hit_60d") * rk("f7_low_overhead_amt_120d"))

    # 3. Mild Turnover Accum x Proximity to High
    for w in (60, 120, 250):
        add(f"f10_mildturn_x_nearhi_{w}", rk("f2_mild_turn_accum_40d") * rk(f"f1_dist_hi_{w}d"))
    add("f10_obv_x_nearhi", rk("f2_obv_slope_20d") * rk("f1_dist_hi_250d"))

    # 4. VCP Tightness x Breakout Volume Surge
    add("f10_vcp_x_volsurge_20", rk("f3_neg_atr_ratio_5_20") * rk("f4_self_amt_mult_5_60"))
    add("f10_vcp_x_volsurge_60", rk("f3_neg_atr_ratio_10_60") * rk("f4_self_amt_mult_1_60"))
    add("f10_squeeze_x_brk_10", rk("f3_bb_squeeze_120d") * rk("f6_box_brk_bin_20d"))
    add("f10_squeeze_x_brk_40", rk("f3_vcp_3stage") * rk("f6_box_brk_cont_60d"))

    # 5. Policy Reversal Day-1 RS x Non-ZT x Capacity Sweet Spot
    add("f10_policy_rs5_x_sweet350", rk("f1_ex_300_5d") * rk("f4_sweet_350e"))
    add("f10_policy_rs3_x_sweet500", rk("f1_ex_300_3d") * rk("f4_sweet_500e"))
    add("f10_nonzt_x_caprank_x_sweet", rk("f5_big_nonzt_3p_20d") * rk("f4_cs_amt_rank_20d") * rk("f4_sweet_200_700_band"))
    add("f10_rs5_x_amt5_x_nonzt", rk("f1_ex_mktmed_5d") * rk("f4_amt_rank_leap_5_20") * rk("f5_clv_amt_wt_20d"))

    # 6. Cluster / Industry Leader Breakout x Follower Volume Ignition
    for w in (10, 20, 40):
        add(f"f10_peer_lead_x_follow_{w}", rk(f"f9_peer60_ret_{w}d") * rk(f"f9_peer60_diffusion_{w}d"))
    for w in (10, 20):
        add(f"f10_l2_lead_x_follow_{w}", rk(f"f9_l2_leader_ret_{w}d") * rk(f"f9_l2_diffusion_lag_{w}d"))

    # 7. Non-ZT Trend x CLV x Amihud Improvement
    for w in (20, 60):
        add(f"f10_nonzt_clv_amihud_{w}", rk(f"f5_nonzt_cumret_{w}d") * rk(f"f5_clv_amt_wt_{w}d") * rk("f4_amihud_improve_10_60"))
    add("f10_nonzt_x_tailrush_20", rk("f5_super_nonzt_5p_20d") * rk("f5_tail_rush_20d"))
    add("f10_nonzt_x_tailrush_40", rk("f5_nonzt_newhigh_40d") * rk("f5_intraday_oc_mean_20d"))

    # 8. MA Compression x Momentum Accel x Positive Skew
    for w in (20, 60):
        add(f"f10_macomp_x_accel_{w}", rk("f6_ma_tight_std_5_10_20_60") * rk(f"f6_mom_accel_{w}_120" if w == 20 else "f6_mom_accel_40_120"))
    add("f10_macomp_x_skew_20", rk("f6_ma_tight_rng_5_60") * rk("f8_skew_20d"))
    add("f10_macomp_x_skew_60", rk("f6_ma_tight_std_10_20_60_120") * rk("f8_skew_60d"))

    # 9. 200-700B Sweet Spot x RS High x Low Downside Beta
    add("f10_sweet_rshi_lowdown_60", rk("f4_sweet_200_700_band") * rk("f1_rs300_dist_hi_60d") * rk("f1_neg_down_beta_60d"))
    add("f10_sweet_rshi_lowdown_120", rk("f4_sweet_200_700_band") * rk("f1_rs300_dist_hi_120d") * rk("f1_neg_down_beta_120d"))
    add("f10_sweet350_amtleap_r2", rk("f4_sweet_350e") * rk("f4_amt_rank_leap_5_60") * rk("f2_trend_r2_60d"))
    add("f10_sweet500_minervini_rs", rk("f4_sweet_500e") * rk("f3_minervini_score") * rk("f1_ex_300_60d"))

    # 10. 20cm/30cm Elasticity x Institutional Amount Floor x Smoothness
    add("f10_elast_amt_smooth_20", rk("f5_board_lim_pct") * rk("f4_cs_amt_rank_20d") * rk("f2_smooth_trend_20d"))
    add("f10_elast_amt_smooth_60", rk("f5_board_lim_pct") * rk("f4_cs_amt_rank_60d") * rk("f2_smooth_trend_60d"))
    add("f10_elast_rs_lowover", rk("f5_board_lim_x_ret20") * rk("f7_low_overhead_turn_120d"))
    add("f10_elast_amtleap_clv", rk("f5_20_30cm_x_amtrank") * rk("f4_amt_rank_leap_5_20") * rk("f5_clv_mean_20d"))

    # 11. Wave-2 MA Pullback x Prior Trend x Reversal Candle
    add("f10_wave2_ma20_combo", rk("f3_wave2_ma20_cont") * rk("f1_ex_300_60d") * rk("f5_clv_mean_5d"))
    add("f10_wave2_ma10_combo", rk("f3_wave2_ma10_cont") * rk("f1_ex_300_40d") * rk("f8_body_ratio_5d"))
    add("f10_wave2_engulf_ma20_rs", rk("f3_wave2_engulf_ma20") * rk("f3_minervini_score"))
    add("f10_wave2_ma30_dry_combo", rk("f3_wave2_ma30_cont") * rk("f3_pullback_dry_amt_20d") * rk("f1_dist_hi_120d"))

    # 12. Bonus Institutional Multi-Factor Composites
    add("f10_core_inst_trifecta", rk("f4_amt_rank_leap_5_60") * rk("f2_up_dn_amt_ratio_20d") * rk("f1_rs300_dist_hi_120d"))
    add("f10_core_trend_clean", rk("f2_smooth_trend_40d") * rk("f7_low_overhead_amt_250d") * rk("f5_nonzt_newhigh_40d"))
    add("f10_core_diffusion_clean", rk("f9_l2_ew_ret_20d") * rk("f9_peer60_ret_20d") * rk("f4_cs_amt_rank_20d"))

    return f

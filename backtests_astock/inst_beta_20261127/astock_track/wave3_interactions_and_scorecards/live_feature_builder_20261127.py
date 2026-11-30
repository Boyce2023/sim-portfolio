#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
live_feature_builder_20261127.py
Build strictly aligned 2026-11-27 close feature matrix matching historical (2891 x 5828) Wave 3A scorecard inputs.
Combines:
- today_20261127_features.parquet (real 2026-11-27 close + Q3 fundamentals/holdings/SW3/LHB/IR)
- trailing 250 days from W2B_MMAP/raw appended with 2026-11-27 live bar
- latest 2026-11-26 PIT 3-statement/margin/valuation/anti-crowding factors (price-adjusted to 2026-11-27 close)
- latest US supply chain prices <= 2026-11-25 (strictly < 2026-11-27)
Zero yfinance / Zero akshare. Peak RSS < 1.0 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wave3_common import (
    ROOT, DATA_DIR, INST_ROOT, W2A_MMAP, W2B_MMAP, MON_DIR, CACHE_DIR, C1_FAC_DIR,
    check_mem, rss_mb
)
sys.path.insert(0, f"{INST_ROOT}/astock2_track")
from t1c_common import map_sw_to_us_chain


def compute_us_chains_latest() -> tuple[dict[int, dict[str, float]], float]:
    """Compute latest US chain 5d/20d/60d returns & AI optic ex-SPY 20d as of <= 2026-11-25."""
    us_db = f"{DATA_DIR}/us_price_db"
    chains = {
        0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
        1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
        2: ["ETN", "PWR", "EME", "FIX", "GEV"],
        3: ["TSLA", "ENPH", "FSLR"],
        4: ["AAPL"],
        5: ["LLY", "NVO", "VRTX", "REGN"],
        6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
    }
    all_tks = sorted({t for v in chains.values() for t in v})
    us = pd.read_parquet(
        f"{us_db}/all_daily.parquet",
        columns=["date", "ticker", "adj_close"],
        filters=[("ticker", "in", all_tks), ("date", ">=", pd.Timestamp("2026-06-01")), ("date", "<", pd.Timestamp("2026-11-27"))],
    ).sort_values(["ticker", "date"])

    tk_rets = {}
    for tk, g in us.groupby("ticker", sort=False):
        ac = g["adj_close"].to_numpy(dtype=np.float64)
        if len(ac) < 61:
            continue
        tk_rets[tk] = {
            "r5": float(ac[-1] / ac[-6] - 1.0),
            "r20": float(ac[-1] / ac[-21] - 1.0),
            "r60": float(ac[-1] / ac[-61] - 1.0),
        }

    spy = pd.read_parquet(f"{us_db}/benchmarks/SPY.parquet").reset_index()
    dc = "date" if "date" in spy.columns else ("Date" if "Date" in spy.columns else spy.columns[0])
    spy_dt = pd.to_datetime(spy[dc])
    if isinstance(spy_dt.dtype, pd.DatetimeTZDtype):
        spy_dt = spy_dt.dt.tz_localize(None)
    spy["dt"] = spy_dt.dt.strftime("%Y-%m-%d")
    spy = spy[spy["dt"] < "2026-11-27"].sort_values("dt")
    spy_c = spy["adj_close" if "adj_close" in spy.columns else "close"].to_numpy(dtype=np.float64)
    spy_r20 = float(spy_c[-1] / spy_c[-21] - 1.0) if len(spy_c) >= 21 else 0.0

    chain_stats = {}
    for cid, mbs in chains.items():
        vals_5 = [tk_rets[t]["r5"] for t in mbs if t in tk_rets]
        vals_20 = [tk_rets[t]["r20"] for t in mbs if t in tk_rets]
        vals_60 = [tk_rets[t]["r60"] for t in mbs if t in tk_rets]
        chain_stats[cid] = {
            "r5": float(np.mean(vals_5)) if vals_5 else np.nan,
            "r20": float(np.mean(vals_20)) if vals_20 else np.nan,
            "r60": float(np.mean(vals_60)) if vals_60 else np.nan,
        }
    ai_opt = [tk_rets[t]["r20"] for t in ["NVDA", "AVGO", "ANET", "COHR", "LITE", "VRT"] if t in tk_rets]
    ai_optic_ex20 = (float(np.mean(ai_opt)) - spy_r20) if ai_opt else 0.0
    return chain_stats, ai_optic_ex20


def build_live_20261127_df() -> pd.DataFrame:
    """Return 5928-row DataFrame with all live 2026-11-27 features needed by all 6 scorecards."""
    t0 = time.time()
    tf = pd.read_parquet(f"{MON_DIR}/today_20261127_features.parquet").copy()
    tf["c6"] = tf["c6"].astype(str).str.zfill(6)
    n_live = len(tf)

    # Map each live c6 -> index in Wave 2B (5828) and Wave 2A (5813)
    codes_2b = [str(x) for x in np.load(f"{W2B_MMAP}/raw/codes.npy")]
    c2b_idx = {c: j for j, c in enumerate(codes_2b)}
    codes_2a = [str(x)[:6] for x in np.load(f"{W2A_MMAP}/raw/tickers.npy")]
    c2a_idx = {c: j for j, c in enumerate(codes_2a)}

    j_2b = np.array([c2b_idx.get(c, -1) for c in tf["c6"]], dtype=np.int32)
    j_2a = np.array([c2a_idx.get(c, -1) for c in tf["c6"]], dtype=np.int32)
    ok_2b = j_2b >= 0
    ok_2a = j_2a >= 0

    # Trailing 250 days from W2B raw (up to 2026-11-26) + append today 2026-11-27 (row 250)
    W = 250
    T_all_2b = len(np.load(f"{W2B_MMAP}/raw/dates.npy"))
    s_idx = T_all_2b - W

    ac_hist = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[s_idx:].astype(np.float64)
    ah_hist = np.load(f"{W2B_MMAP}/raw/adj_high.npy", mmap_mode="r")[s_idx:].astype(np.float64)
    al_hist = np.load(f"{W2B_MMAP}/raw/adj_low.npy", mmap_mode="r")[s_idx:].astype(np.float64)
    ao_hist = np.load(f"{W2B_MMAP}/raw/adj_open.npy", mmap_mode="r")[s_idx:].astype(np.float64)
    amt_hist = np.load(f"{W2B_MMAP}/raw/amount.npy", mmap_mode="r")[s_idx:].astype(np.float64)
    ht_hist = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[s_idx:]

    # Build (W+1, n_live) compact live arrays
    ac_mat = np.full((W + 1, n_live), np.nan, dtype=np.float64)
    ah_mat = np.full((W + 1, n_live), np.nan, dtype=np.float64)
    al_mat = np.full((W + 1, n_live), np.nan, dtype=np.float64)
    ao_mat = np.full((W + 1, n_live), np.nan, dtype=np.float64)
    amt_mat = np.zeros((W + 1, n_live), dtype=np.float64)
    ht_mat = np.zeros((W + 1, n_live), dtype=bool)

    ac_mat[:W, ok_2b] = np.where(ht_hist[:, j_2b[ok_2b]], ac_hist[:, j_2b[ok_2b]], np.nan)
    ah_mat[:W, ok_2b] = np.where(ht_hist[:, j_2b[ok_2b]], ah_hist[:, j_2b[ok_2b]], np.nan)
    al_mat[:W, ok_2b] = np.where(ht_hist[:, j_2b[ok_2b]], al_hist[:, j_2b[ok_2b]], np.nan)
    ao_mat[:W, ok_2b] = np.where(ht_hist[:, j_2b[ok_2b]], ao_hist[:, j_2b[ok_2b]], np.nan)
    amt_mat[:W, ok_2b] = np.where(ht_hist[:, j_2b[ok_2b]], amt_hist[:, j_2b[ok_2b]], 0.0)
    ht_mat[:W, ok_2b] = ht_hist[:, j_2b[ok_2b]]

    # Forward-fill close up to yesterday to scale today's adj prices
    ac_ff_pre = pd.DataFrame(ac_mat[:W]).ffill().to_numpy(dtype=np.float64)
    prev_ac_2b = ac_ff_pre[-1]
    px_cl = tf["close"].to_numpy(dtype=np.float64)
    px_pv = tf["prev_close"].to_numpy(dtype=np.float64)
    px_hi = tf["high"].to_numpy(dtype=np.float64)
    px_lo = tf["low"].to_numpy(dtype=np.float64)
    px_op = tf["open"].to_numpy(dtype=np.float64)
    amt_today = tf["amount"].fillna(0.0).to_numpy(dtype=np.float64)
    trd_today = (tf["is_tradable"] == 1).to_numpy() & np.isfinite(px_cl) & (px_cl > 0) & np.isfinite(px_pv) & (px_pv > 0)

    ratio_today = np.where(trd_today, px_cl / px_pv, 1.0)
    # If stock wasn't in 2B (brand-new IPO), anchor adj_close = close
    anchor = np.where(np.isfinite(prev_ac_2b) & (prev_ac_2b > 0), prev_ac_2b, px_pv)
    ac_mat[W] = np.where(trd_today, anchor * ratio_today, np.nan)
    ah_mat[W] = np.where(trd_today & np.isfinite(px_hi), anchor * (px_hi / px_pv), ac_mat[W])
    al_mat[W] = np.where(trd_today & np.isfinite(px_lo), anchor * (px_lo / px_pv), ac_mat[W])
    ao_mat[W] = np.where(trd_today & np.isfinite(px_op), anchor * (px_op / px_pv), ac_mat[W])
    amt_mat[W] = np.where(trd_today, amt_today, 0.0)
    ht_mat[W] = trd_today

    ac_ff = pd.DataFrame(ac_mat).ffill().to_numpy(dtype=np.float64)
    ret_1d_mat = np.where(ht_mat[1:] & (ac_ff[:-1] > 0), ac_ff[1:] / ac_ff[:-1] - 1.0, np.nan)

    # CSI300 daily returns for last 60 days + today (+4.17% on 2026-11-27)
    bm = np.load(f"{CACHE_DIR}/benchmarks.npz")
    csi300_cc_hist = bm["csi300_cc"][-60:]
    csi300_cc_60 = np.concatenate([csi300_cc_hist[1:], [0.041663]])

    # 1) Updated returns & amt20 / amt5 / vol_spike on 2026-11-27 close
    tf["ret_5d_t0"] = np.where(ac_ff[-6] > 0, ac_ff[-1] / ac_ff[-6] - 1.0, np.nan).astype(np.float32)
    tf["ret_20d_t0"] = np.where(ac_ff[-21] > 0, ac_ff[-1] / ac_ff[-21] - 1.0, np.nan).astype(np.float32)
    tf["ret_40d_t0"] = np.where(ac_ff[-41] > 0, ac_ff[-1] / ac_ff[-41] - 1.0, np.nan).astype(np.float32)
    tf["ret_60d_t0"] = np.where(ac_ff[-61] > 0, ac_ff[-1] / ac_ff[-61] - 1.0, np.nan).astype(np.float32)

    amt_nan = np.where(ht_mat & (amt_mat > 0), amt_mat, np.nan)
    amt5_t0 = np.nanmean(amt_nan[-5:], axis=0)
    amt20_t0 = np.nanmean(amt_nan[-20:], axis=0)
    tf["amt5_yi_t0"] = (amt5_t0 / 1e8).astype(np.float32)
    tf["amt20_yi_t0"] = (amt20_t0 / 1e8).astype(np.float32)

    # 2) Wave 2A PV factors updated to 2026-11-27 close
    # f8_neg_ivol_60d
    r60 = ret_1d_mat[-60:]
    ivol = np.full(n_live, np.nan, dtype=np.float32)
    for j in range(n_live):
        if not trd_today[j]:
            continue
        rj = r60[:, j]
        ok = np.isfinite(rj)
        if ok.sum() >= 15:
            x, y = csi300_cc_60[ok], rj[ok]
            vx = np.var(x) + 1e-9
            vy = np.var(y) + 1e-9
            cxy = np.mean((x - x.mean()) * (y - y.mean()))
            r2 = np.clip((cxy ** 2) / (vx * vy), 0.0, 1.0)
            ivol[j] = -float(np.sqrt(max(vy * (1.0 - r2), 0.0) * 242.0))
    tf["f8_neg_ivol_60d"] = ivol

    # f2_no_climax_ratio_120d & 20d
    with np.errstate(all="ignore"):
        amax120 = np.nanmax(amt_nan[-120:], axis=0)
        amed120 = np.nanmedian(amt_nan[-120:], axis=0)
        amax20 = np.nanmax(amt_nan[-20:], axis=0)
        amed20 = np.nanmedian(amt_nan[-20:], axis=0)
    tf["f2_no_climax_ratio_120d"] = np.where(trd_today & (amed120 > 0), -np.log(np.maximum(amax120, 1.0) / np.maximum(amed120, 1.0)), np.nan).astype(np.float32)
    tf["f2_no_climax_ratio_20d"] = np.where(trd_today & (amed20 > 0), -np.log(np.maximum(amax20, 1.0) / np.maximum(amed20, 1.0)), np.nan).astype(np.float32)

    # f3_range_contraction_120d
    with np.errstate(all="ignore"):
        rng10 = (np.nanmax(ah_mat[-10:], axis=0) - np.nanmin(al_mat[-10:], axis=0)) / np.maximum(ac_ff[-1], 1e-4)
        rng120 = (np.nanmax(ah_mat[-120:], axis=0) - np.nanmin(al_mat[-120:], axis=0)) / np.maximum(ac_ff[-1], 1e-4)
    tf["f3_range_contraction_120d"] = np.where(trd_today & (rng120 > 1e-5), -rng10 / np.maximum(rng120, 1e-5), np.nan).astype(np.float32)

    # f2_ret_vol_corr_20d
    amt_ma20_series = pd.DataFrame(amt_nan).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
    log_amt_rel = np.where(amt_mat[1:] > 0, np.log(np.maximum(amt_mat[1:], 1.0) / np.maximum(amt_ma20_series[1:], 1.0)), np.nan)
    r20_v = ret_1d_mat[-20:]
    lar20_v = log_amt_rel[-20:]
    rv_corr = np.full(n_live, np.nan, dtype=np.float32)
    for j in range(n_live):
        if not trd_today[j]:
            continue
        ok = np.isfinite(r20_v[:, j]) & np.isfinite(lar20_v[:, j])
        if ok.sum() >= 10:
            a, b = r20_v[ok, j], lar20_v[ok, j]
            sa, sb = np.std(a), np.std(b)
            if sa > 1e-8 and sb > 1e-8:
                rv_corr[j] = float(np.corrcoef(a, b)[0, 1])
    tf["f2_ret_vol_corr_20d"] = rv_corr

    # f4_sweet_700e & 200e
    fcap_yuan = tf["float_mv_yi"].to_numpy(dtype=np.float64) * 1e8
    log_fc = np.where(fcap_yuan > 1e6, np.log(np.maximum(fcap_yuan, 1e6)), np.nan)
    tf["f4_sweet_700e"] = np.exp(-((log_fc - np.log(700e8)) / 0.70) ** 2).astype(np.float32)
    tf["f4_sweet_200e"] = np.exp(-((log_fc - np.log(200e8)) / 0.70) ** 2).astype(np.float32)

    # f10_wave2_ma30_dry_combo (exact causal approximation using Wave 2A definition on 2026-11-27)
    ma30_t0 = np.nanmean(ac_ff[-30:], axis=0)
    hi60_t0 = np.nanmax(ah_mat[-60:], axis=0)
    dist60 = ac_ff[-1] / np.maximum(hi60_t0, 1e-4)
    amt3_lag = np.nanmean(amt_nan[-4:-1], axis=0)
    dry_lag = np.clip(1.0 - amt3_lag / np.maximum(amt20_t0, 1.0), 0.0, 1.0)
    prox30 = np.exp(-(((ac_ff[-1] / np.maximum(ma30_t0, 1e-4)) - 1.0) / 0.03) ** 2)
    w2_ma30_cont = np.clip(dist60 - 0.70, 0.0, 0.30) * prox30 * dry_lag * (px_cl > px_op).astype(np.float64)
    dn_amt_20 = np.where(r20_v < 0, amt_nan[-20:], np.nan)
    pull_dry_20 = -np.nanmean(dn_amt_20, axis=0) / np.maximum(amt20_t0, 1.0)
    dist120 = ac_ff[-1] / np.maximum(np.nanmax(ah_mat[-120:], axis=0), 1e-4)
    # Cross-sectional rank product across tradable stocks
    tr_ok = trd_today & (tf["is_st_live"].to_numpy() == 0) & (tf["list_days_t0"].to_numpy() >= 60)
    rk_a = pd.Series(np.where(tr_ok, w2_ma30_cont, np.nan)).rank(pct=True).to_numpy(dtype=np.float32)
    rk_b = pd.Series(np.where(tr_ok, pull_dry_20, np.nan)).rank(pct=True).to_numpy(dtype=np.float32)
    rk_c = pd.Series(np.where(tr_ok, dist120, np.nan)).rank(pct=True).to_numpy(dtype=np.float32)
    tf["f10_wave2_ma30_dry_combo"] = (rk_a * rk_b * rk_c).astype(np.float32)

    # Carry forward f7_chip_conc_250d from 2026-11-26 Wave 2A (slow-moving 250d structural anchor)
    cc250 = np.load(f"{W2A_MMAP}/factors/f7_chip_conc_250d.npy", mmap_mode="r")[-1]
    tf["f7_chip_conc_250d"] = np.where(ok_2a, cc250[np.maximum(j_2a, 0)], np.nan).astype(np.float32)

    # 3) Carry forward 1C & 2B fundamental/holding/margin factors + adjust price-sensitive valuation ratios for today!
    def _pull_1c(fn):
        arr = np.load(f"{C1_FAC_DIR}/{fn}.npy", mmap_mode="r")[-1]
        return np.where(ok_2b, arr[np.maximum(j_2b, 0)], np.nan).astype(np.float32)

    def _pull_2b(fn):
        arr = np.load(f"{W2B_MMAP}/factors/{fn}.npy", mmap_mode="r")[-1]
        return np.where(ok_2b, arr[np.maximum(j_2b, 0)], np.nan).astype(np.float32)

    for fn in [
        "f1_rev_yoy_chg_ytd", "f1_rev_q_vs_ttm_accel", "f1_dbl_inflect_streak",
        "f2_ocf_ttm_to_np_ttm", "f2_pick_peer_washout_52w", "f2_gm_q_chg_qoq",
        "f2_trap_gm_collapse_h09", "f2_trap_cash_diverge_h04", "f1_np_qoq", "f1_rev_q_yoy", "f1_deduct_eps_yoy",
        "f3_gp_yield_pct_3y", "f3_cheap_pb_roe_resid", "f3_rev_vs_ps_scissor_a03",
        "f4_pre_implied_ep_a12", "f4_pre_pos_60d", "f6_anti_crowd_hp", "f6_anti_crowd_cnt_qoq",
    ]:
        tf[fn] = _pull_1c(fn)

    # Pull latest 2B alt notice/IR/LHB snapshot from 2026-11-26 (live runner merges full 11-27 forensic SQLite on top)
    alt_dir = f"{CACHE_DIR}/alt_factors"
    def _pull_alt(fn):
        p = f"{alt_dir}/{fn}.npy"
        if not os.path.exists(p):
            return np.full(n_live, np.nan, dtype=np.float32)
        arr = np.load(p, mmap_mode="r")[-1]
        return np.where(ok_2b, arr[np.maximum(j_2b, 0)], np.nan).astype(np.float32)

    for fn in [
        "real_reg_tox_120d", "f2_not_reduce_60d", "f2_not_unlock_20d", "f2_not_pledge_60d",
        "f2_not_contract_60d", "f2_not_capex_60d", "f1_ir_prosperity_score_60d", "f3_lhb_inst_net_60d_yi",
    ]:
        tf[fn] = _pull_alt(fn)

    # Dynamic live PV ratios on 2026-11-27 close matching _cache/ helpers
    amt60_t0 = np.nanmean(amt_nan[-60:], axis=0)
    tf["amt20_60_ratio"] = np.where(trd_today & (amt60_t0 > 1e4), amt20_t0 / np.maximum(amt60_t0, 1e4), np.nan).astype(np.float32)
    tf["amt_spike_t0"] = np.where(trd_today & (amt20_t0 > 1e4), amt_today / np.maximum(amt20_t0, 1e4), np.nan).astype(np.float32)
    zt_5d_live = np.zeros(n_live, dtype=np.int8)
    for k_d in range(-5, 0):
        rk_d = ret_1d_mat[k_d]
        thr_d = np.where(tf["is_bj"].to_numpy() == 1, 0.295, np.where(tf["is_20cm"].to_numpy() == 1, 0.195, 0.095))
        zt_5d_live += (np.nan_to_num(rk_d, nan=-1.0) >= thr_d).astype(np.int8)
    tf["zt_cnt_5d"] = zt_5d_live
    tf["ma60_t0_px_dyn"] = np.where(trd_today & np.isfinite(ac_ff[-1]) & (ac_ff[-1] > 0), np.nanmean(ac_ff[-60:], axis=0) / ac_ff[-1], np.nan).astype(np.float32)

    # Adjust BP / GP_yield / PS_resid / pre_implied_ep for today's close/prev_close move!
    bp_prev = _pull_1c("f3_bp_pit")
    tf["f3_bp_pit"] = np.where(trd_today & (ratio_today > 0), bp_prev / ratio_today, bp_prev).astype(np.float32)
    tf["f4_pre_implied_ep_a12"] = np.where(trd_today & (ratio_today > 0), tf["f4_pre_implied_ep_a12"] / ratio_today, tf["f4_pre_implied_ep_a12"]).astype(np.float32)
    # Approximate live shift for gp_yield_pct_3y & rev_vs_ps_scissor_a03: slight downward adjustment for huge today jump
    tf["f3_gp_yield_pct_3y"] = np.clip(tf["f3_gp_yield_pct_3y"] - np.maximum(ratio_today - 1.0, 0.0) * 0.25, 0.0, 1.0).astype(np.float32)
    tf["f3_rev_vs_ps_scissor_a03"] = (tf["f3_rev_vs_ps_scissor_a03"] - np.log(np.maximum(ratio_today, 0.5)) * 0.3).astype(np.float32)

    for fn in ["f1_cl_qoq", "f1_cl_yoy", "f4_rzye_to_amt20", "f6_sw2_prosperity_combo"]:
        tf[fn] = _pull_2b(fn)
    tf["f4_anti_rzjme_20d"] = -_pull_2b("f4_rzjme_20d_fmv")

    # 4) SW2 Small-Beta Sector Aggregation & Diffusion on 2026-11-27 close
    sub_sw = tf[tr_ok & (tf["sw2"] != "") & tf["ret_20d_t0"].notna()].copy()
    sub_sw["abv_ma20"] = (sub_sw["c_ma20_t0"] > 0).astype(np.float32)
    agg = sub_sw.groupby("sw2").agg(
        cnt=("c6", "count"),
        ew_r5=("ret_5d_t0", "mean"),
        ew_r20=("ret_20d_t0", "mean"),
        ew_r40=("ret_40d_t0", "mean"),
        sum_a5=("amt5_yi_t0", "sum"),
        sum_a20=("amt20_yi_t0", "sum"),
        breadth=("abv_ma20", "mean"),
        prosp=("f6_sw2_prosperity_combo", "mean"),
    )
    agg = agg[(agg["cnt"] >= 4) & (agg["sum_a20"] >= 20.0)].copy()
    top3_r20 = sub_sw.sort_values("float_mv_yi", ascending=False).groupby("sw2").head(3).groupby("sw2")["ret_20d_t0"].mean()
    top3_r40 = sub_sw.sort_values("float_mv_yi", ascending=False).groupby("sw2").head(3).groupby("sw2")["ret_40d_t0"].mean()
    top3_r10 = sub_sw.sort_values("float_mv_yi", ascending=False).groupby("sw2").head(3).groupby("sw2")["ret_5d_t0"].mean()
    agg["leader_r20"] = pd.Series(agg.index.map(top3_r20), index=agg.index).fillna(agg["ew_r20"])
    agg["leader_r40"] = pd.Series(agg.index.map(top3_r40), index=agg.index).fillna(agg["ew_r40"])
    agg["amt_leap"] = np.log1p(np.maximum(agg["sum_a5"] / np.maximum(agg["sum_a20"], 0.1), 0.1))
    agg["sw2_sector_score"] = (
        0.25 * agg["breadth"].rank(pct=True)
        + 0.25 * agg["amt_leap"].rank(pct=True)
        + 0.20 * agg["leader_r20"].rank(pct=True)
        + 0.15 * agg["ew_r5"].rank(pct=True)
        + 0.15 * agg["prosp"].fillna(agg["prosp"].median()).rank(pct=True)
    ).astype(np.float32)
    agg["sw2_ret5_rank"] = agg["ew_r5"].rank(pct=True).astype(np.float32)
    top5_sw2 = set(agg.sort_values("sw2_sector_score", ascending=False).head(5).index.tolist())

    tf["sw2_sector_score"] = tf["sw2"].map(agg["sw2_sector_score"].to_dict()).astype(np.float32)
    tf["sw2_ret5_rank"] = tf["sw2"].map(agg["sw2_ret5_rank"].to_dict()).astype(np.float32)
    tf["sw2_top5_flag"] = tf["sw2"].isin(top5_sw2).astype(np.int8)
    tf["sw2_leader_r40"] = tf["sw2"].map(agg["leader_r40"].to_dict()).astype(np.float32)

    tf["in_sw2_ret20_rank"] = np.where(
        tf["sw2"] != "",
        tf.groupby("sw2")["ret_20d_t0"].rank(pct=True),
        np.nan,
    ).astype(np.float32)

    clip_r5 = np.clip(tf["ret_5d_t0"].fillna(0.0).to_numpy(dtype=np.float32), 0.0, 0.30)
    clip_as = np.clip((tf["amt5_yi_t0"] / np.maximum(tf["amt20_yi_t0"], 0.01)).fillna(0.0).to_numpy(dtype=np.float32), 0.0, 4.0)
    tf["f9_l2_diffusion_lag_40d"] = ((tf["sw2_leader_r40"] - tf["ret_40d_t0"]) * clip_r5 * clip_as).astype(np.float32)
    # Proxy f10_l2_lead_x_follow_10 on live
    rk_ld = pd.Series(np.where(tr_ok, tf["sw2_leader_r40"], np.nan)).rank(pct=True).to_numpy(dtype=np.float32)
    rk_df = pd.Series(np.where(tr_ok, tf["f9_l2_diffusion_lag_40d"], np.nan)).rank(pct=True).to_numpy(dtype=np.float32)
    tf["f10_l2_lead_x_follow_10"] = (rk_ld * rk_df).astype(np.float32)

    # 5) US Supply Chain Mapping updated to 2026-11-27 close (computed BEFORE SW3 prosperity aggregation)
    chain_stats, ai_optic_ex20 = compute_us_chains_latest()
    cids = np.array([map_sw_to_us_chain(str(s1), str(s2)) for s1, s2 in zip(tf["sw1"], tf["sw2"])], dtype=np.int8)
    tf["us_chain_id"] = cids
    tf["f5_us_chain_ret_20d"] = np.array([chain_stats[c]["r20"] if c >= 0 else np.nan for c in cids], dtype=np.float32)
    tf["f5_us_chain_ret_60d"] = np.array([chain_stats[c]["r60"] if c >= 0 else np.nan for c in cids], dtype=np.float32)
    tf["f5_us_lag_scissor_20d"] = (tf["f5_us_chain_ret_20d"] - tf["ret_20d_t0"]).astype(np.float32)
    tf["f5_us_lag_scissor_60d"] = (tf["f5_us_chain_ret_60d"] - tf["ret_60d_t0"]).astype(np.float32)
    tf["f5_ai_optic_ex20_x_ai"] = (ai_optic_ex20 * ((cids == 0).astype(np.float32) + 0.5 * (cids == 1).astype(np.float32))).astype(np.float32)

    # 4b) Two-Stage Fine Sub-Industry (SW3) Ignition & Within-SW3 Leader Ranks (exact parity with step0b)
    sub3 = tf[tr_ok & (tf["sw3"] != "") & tf["ret_20d_t0"].notna()].copy()
    sub3["abv_ma20"] = (sub3["c_ma20_t0"] > 0).astype(np.float32)
    sub3["prosp_t0"] = (
        0.45 * sub3["f1_cl_qoq"].rank(pct=True).fillna(0.5)
        + 0.35 * sub3["f1_rev_yoy_chg_ytd"].rank(pct=True).fillna(0.5)
        + 0.20 * sub3["f5_us_lag_scissor_20d"].rank(pct=True).fillna(0.5)
    )
    cnt3 = sub3.groupby("sw3")["c6"].transform("count")
    v3 = sub3[cnt3 >= 3].copy()
    agg3 = v3.groupby("sw3").agg(
        cnt=("c6", "count"),
        ew_r5=("ret_5d_t0", "mean"),
        ew_r20=("ret_20d_t0", "mean"),
        sum_a5=("amt5_yi_t0", "sum"),
        sum_a20=("amt20_yi_t0", "sum"),
        breadth=("abv_ma20", "mean"),
        prosp=("prosp_t0", "mean"),
    )
    agg3 = agg3[(agg3["cnt"] >= 4) & (agg3["sum_a20"] >= 25.0)].copy()
    top3_sw3 = v3.sort_values("float_mv_yi", ascending=False).groupby("sw3").head(3).groupby("sw3")["ret_20d_t0"].mean()
    agg3["leader_r20"] = pd.Series(agg3.index.map(top3_sw3), index=agg3.index).fillna(agg3["ew_r20"])
    agg3["amt_leap"] = np.log1p(np.maximum(agg3["sum_a5"] / np.maximum(agg3["sum_a20"], 0.1), 0.1))
    agg3["sw3_ignit_score"] = (
        0.25 * agg3["amt_leap"].rank(pct=True)
        + 0.25 * agg3["leader_r20"].rank(pct=True)
        + 0.20 * agg3["breadth"].rank(pct=True)
        + 0.15 * agg3["ew_r5"].rank(pct=True)
        + 0.15 * agg3["prosp"].rank(pct=True)
    ).astype(np.float32)

    tf["sw3_ignit_score"] = tf["sw3"].map(agg3["sw3_ignit_score"].to_dict()).astype(np.float32)
    tf["sw3_ignit_score"] = tf["sw3_ignit_score"].fillna(tf["sw2_sector_score"]).astype(np.float32)
    tf["in_sw3_ret20_rank"] = np.where(tf["sw3"] != "", tf.groupby("sw3")["ret_20d_t0"].rank(pct=True), np.nan).astype(np.float32)
    tf["in_sw3_ret20_rank"] = tf["in_sw3_ret20_rank"].fillna(tf["in_sw2_ret20_rank"]).astype(np.float32)
    tf["in_sw3_ret5_rank"] = np.where(tf["sw3"] != "", tf.groupby("sw3")["ret_5d_t0"].rank(pct=True), np.nan).astype(np.float32)
    tf["in_sw3_fmv_rank"] = np.where(tf["sw3"] != "", tf.groupby("sw3")["float_mv_yi"].rank(pct=True), np.nan).astype(np.float32)

    # Also fill live f1_rev_q_yoy / f1_deduct_eps_yoy with Q3 parquet fallback for zero NaNs on mature stocks
    tf["f1_rev_q_yoy"] = tf["f1_rev_q_yoy"].fillna(tf["rev_yoy"]).astype(np.float32)
    fb_np = np.where(tf["deduct_np_yoy"].notna(), tf["deduct_np_yoy"], tf["np_yoy"])
    tf["f1_deduct_eps_yoy"] = np.where(tf["f1_deduct_eps_yoy"].notna(), tf["f1_deduct_eps_yoy"], fb_np).astype(np.float32)

    del ac_hist, ah_hist, al_hist, ao_hist, amt_hist, ht_hist, ac_mat, ah_mat, al_mat, ao_mat, amt_mat
    gc.collect()
    check_mem("build_live_20261127_df")
    print(f"[LIVE-BUILDER] Built {len(tf)} live feature rows in {time.time()-t0:.1f}s", flush=True)
    return tf, agg, agg3

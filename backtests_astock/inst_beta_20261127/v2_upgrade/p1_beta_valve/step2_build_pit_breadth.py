#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_build_pit_breadth.py
Builds strict zero-lookahead (PIT) daily market breadth, broad index technicals,
250d/60d new high-low ratios, turnover vs 60d average, and board-level (10cm/20cm/30cm)
proxies over 2015-01-05 .. 2026-11-26 (using 2014-01-02+ warm-up).
Performs strict 2024-12-31 physical truncation verification (max_abs_diff == 0.0).
Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

ROOT = "/Users/huaichuaibeimeng/claude-projects"
INST_ROOT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127"
W2B_MMAP = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap"
REG_PARQ = f"{INST_ROOT}/astock2_track/beta_regimes_2015_2026_pit.parquet"
DMP_25_PARQ = f"{ROOT}/output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet"
DMP_LATEST_PARQ = f"{ROOT}/output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
OUT_DIR = f"{INST_ROOT}/v2_upgrade/p1_beta_valve"
os.makedirs(OUT_DIR, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def build_pit_market_base(cutoff_date: str | None = None) -> pd.DataFrame:
    """
    Build strictly causal market index + stock-level breadth base up to cutoff_date.
    Zero lookahead:
    - Market indices loaded from daily_market_panel_2000_20261125 (+ 2026-11-26 from v2_latest if full run)
      and strictly truncated <= cutoff_date BEFORE any rolling MA/std/quantile.
    - Stock-level MA20/MA60/250d-NH-NL and BSE proxy built purely from causal ret_1d cumprod
      (never rescaled by future qfq_factor) on dates <= cutoff_date.
    """
    d2b_all = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/dates.npy")], dtype="<U10")
    if cutoff_date is not None:
        T_cut = int(np.searchsorted(d2b_all, cutoff_date, side="right"))
    else:
        T_cut = len(d2b_all)
    dates_all = d2b_all[:T_cut]
    i0_ev = int(np.flatnonzero(dates_all >= "2015-01-05")[0])
    dates_ev = dates_all[i0_ev:]

    # 1. Index OHLC & Turnover from daily_market_panel_2000_20261125 (+ 2026-11-26 tail if needed)
    dmp = pd.read_parquet(DMP_25_PARQ)
    if cutoff_date is None or cutoff_date > str(dmp["date"].max()):
        dmp_lat = pd.read_parquet(DMP_LATEST_PARQ)
        extra = dmp_lat[dmp_lat["date"] > str(dmp["date"].max())].copy()
        if not extra.empty:
            dmp = pd.concat([dmp, extra], ignore_index=True)
    dmp = dmp.sort_values("date").drop_duplicates("date", keep="first").reset_index(drop=True)
    if cutoff_date is not None:
        dmp = dmp[dmp["date"] <= cutoff_date].copy().reset_index(drop=True)

    # Keep >= 2013-01-01 so 250d rolling windows are fully warm by 2015-01-05
    dmp = dmp[dmp["date"] >= "2013-01-01"].copy().reset_index(drop=True)

    idx_names = ["sh_comp", "csi300", "chinext", "csi1000", "star50"]
    for k in idx_names:
        cl = dmp[f"{k}_close"].astype(np.float64)
        dmp[f"{k}_ret1d"] = cl / cl.shift(1) - 1.0
        dmp[f"{k}_ret5d"] = cl / cl.shift(5) - 1.0
        dmp[f"{k}_ret20d"] = cl / cl.shift(20) - 1.0
        dmp[f"{k}_ma5"] = cl.rolling(5, min_periods=5).mean()
        dmp[f"{k}_ma10"] = cl.rolling(10, min_periods=10).mean()
        dmp[f"{k}_ma20"] = cl.rolling(20, min_periods=20).mean()
        dmp[f"{k}_ma60"] = cl.rolling(60, min_periods=40).mean()
        dmp[f"{k}_ma20_gt_prev5"] = (dmp[f"{k}_ma20"] > dmp[f"{k}_ma20"].shift(5)).fillna(False).astype(np.int8)
        dmp[f"{k}_gt_ma10"] = (cl > dmp[f"{k}_ma10"]).fillna(False).astype(np.int8)
        dmp[f"{k}_gt_ma20"] = (cl > dmp[f"{k}_ma20"]).fillna(False).astype(np.int8)
        dmp[f"{k}_gt_ma60"] = (cl > dmp[f"{k}_ma60"]).fillna(False).astype(np.int8)
        dmp[f"{k}_dd20"] = cl / cl.rolling(20, min_periods=5).max() - 1.0
        dmp[f"{k}_dd60"] = cl / cl.rolling(60, min_periods=10).max() - 1.0
        dmp[f"{k}_vol20"] = dmp[f"{k}_ret1d"].rolling(20, min_periods=10).std() * np.sqrt(242.0)

    amt = dmp["total_amount_yi"].astype(np.float64)
    dmp["mkt_amt_yi"] = amt
    dmp["mkt_amt_ma20"] = amt.rolling(20, min_periods=10).mean()
    dmp["mkt_amt_ma60"] = amt.rolling(60, min_periods=20).mean()
    dmp["mkt_amt_ratio20_ma"] = amt / dmp["mkt_amt_ma20"].shift(1).replace(0, np.nan)
    dmp["mkt_amt_ratio60_ma"] = amt / dmp["mkt_amt_ma60"].shift(1).replace(0, np.nan)
    dmp["mkt_amt_pct250_causal"] = amt.rolling(250, min_periods=30).apply(
        lambda x: float(np.mean(x <= x[-1])), raw=True
    )

    # 2. Purely causal stock-level breadth & BSE proxy from W2B_MMAP[:T_cut]
    ht = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[:T_cut]
    r1d = np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[:T_cut]
    amt_s = np.load(f"{W2B_MMAP}/raw/amount.npy", mmap_mode="r")[:T_cut]
    ldays = np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[:T_cut]
    is_st = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[:T_cut]
    fmv = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[:T_cut]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    tickers = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/tickers.npy")], dtype="<U12")

    N = len(tickers)
    is_bj = (bt == 2)
    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    is_20cm_all = is_kcb | is_cyb
    is_10cm = (~is_bj) & (~is_20cm_all)

    # Causal log-return cumsum -> hfq_px (strictly zero future rescaling!)
    # On non-trading days, r1d is ignored (log_px stays constant at last traded state)
    r_clean = np.where(ht & np.isfinite(r1d) & (r1d > -0.95) & (r1d < 2.0), r1d, 0.0).astype(np.float64)
    log_r = np.log1p(r_clean)
    # Mark first active trading day so pre-IPO days stay NaN
    first_seen = np.cumsum(ht.astype(np.int32), axis=0) > 0
    log_px = np.cumsum(log_r, axis=0)
    hfq_px = np.where(first_seen, np.exp(log_px), np.nan).astype(np.float32)
    del r_clean, log_r, log_px
    gc.collect()

    # Rolling MA10, MA20, MA60 and 60d/250d rolling highs/lows over causal hfq_px
    px_df = pd.DataFrame(hfq_px)
    ma10 = px_df.rolling(10, min_periods=10).mean().to_numpy(dtype=np.float32)
    ma20 = px_df.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float32)
    ma60 = px_df.rolling(60, min_periods=40).mean().to_numpy(dtype=np.float32)
    hi250 = px_df.rolling(250, min_periods=60).max().to_numpy(dtype=np.float32)
    lo250 = px_df.rolling(250, min_periods=60).min().to_numpy(dtype=np.float32)
    hi60 = px_df.rolling(60, min_periods=30).max().to_numpy(dtype=np.float32)
    lo60 = px_df.rolling(60, min_periods=30).min().to_numpy(dtype=np.float32)
    del px_df
    gc.collect()

    # Compute daily cross-sectional breadth strictly over active listed A-shares (ldays >= 20 & ht)
    mkt_pct_ma10 = np.full(T_cut, np.nan, dtype=np.float64)
    mkt_pct_ma20 = np.full(T_cut, np.nan, dtype=np.float64)
    mkt_pct_ma60 = np.full(T_cut, np.nan, dtype=np.float64)
    b10_pct_ma20 = np.full(T_cut, np.nan, dtype=np.float64)
    b20_pct_ma20 = np.full(T_cut, np.nan, dtype=np.float64)
    b30_pct_ma10 = np.full(T_cut, np.nan, dtype=np.float64)
    mkt_up_cnt = np.zeros(T_cut, dtype=np.int32)
    mkt_dn_cnt = np.zeros(T_cut, dtype=np.int32)
    mkt_up_ratio = np.full(T_cut, np.nan, dtype=np.float64)
    mkt_ud_ratio = np.full(T_cut, np.nan, dtype=np.float64)
    mkt_nh250_pct = np.full(T_cut, np.nan, dtype=np.float64)
    mkt_nl250_pct = np.full(T_cut, np.nan, dtype=np.float64)
    mkt_nh60_pct = np.full(T_cut, np.nan, dtype=np.float64)
    mkt_nl60_pct = np.full(T_cut, np.nan, dtype=np.float64)
    mkt_nhnl250_rat = np.full(T_cut, np.nan, dtype=np.float64)
    mkt_nhnl60_rat = np.full(T_cut, np.nan, dtype=np.float64)

    # BSE cap-weighted & equal-weighted proxy index (from 2021-11-15 onward)
    bj_cw_ret = np.full(T_cut, np.nan, dtype=np.float64)
    bj_ew_ret = np.full(T_cut, np.nan, dtype=np.float64)
    bj_amt_yi = np.zeros(T_cut, dtype=np.float64)
    stk_tot_amt_yi = np.zeros(T_cut, dtype=np.float64)

    for t in range(T_cut):
        ht_t = ht[t]
        ld_t = np.nan_to_num(ldays[t], nan=0.0)
        act = ht_t & (ld_t >= 20) & np.isfinite(hfq_px[t])
        if act.sum() >= 50:
            px_t = hfq_px[t]
            r_t = r1d[t]
            m10_ok = act & np.isfinite(ma10[t])
            m20_ok = act & np.isfinite(ma20[t])
            m60_ok = act & np.isfinite(ma60[t])
            if m10_ok.sum() >= 20:
                mkt_pct_ma10[t] = float(np.mean(px_t[m10_ok] > ma10[t, m10_ok]))
            if m20_ok.sum() >= 20:
                mkt_pct_ma20[t] = float(np.mean(px_t[m20_ok] > ma20[t, m20_ok]))
                m10cm = m20_ok & is_10cm
                m20cm = m20_ok & is_20cm_all
                if m10cm.sum() >= 20:
                    b10_pct_ma20[t] = float(np.mean(px_t[m10cm] > ma20[t, m10cm]))
                if m20cm.sum() >= 10:
                    b20_pct_ma20[t] = float(np.mean(px_t[m20cm] > ma20[t, m20cm]))
            if m60_ok.sum() >= 20:
                mkt_pct_ma60[t] = float(np.mean(px_t[m60_ok] > ma60[t, m60_ok]))

            r_ok = act & np.isfinite(r_t)
            if r_ok.sum() >= 20:
                up = int(np.sum(r_t[r_ok] > 1e-6))
                dn = int(np.sum(r_t[r_ok] < -1e-6))
                mkt_up_cnt[t] = up
                mkt_dn_cnt[t] = dn
                mkt_up_ratio[t] = up / max(up + dn, 1)
                mkt_ud_ratio[t] = (up + 1.0) / (dn + 1.0)

            n250_ok = act & np.isfinite(hi250[t]) & np.isfinite(lo250[t]) & (ld_t >= 250)
            if n250_ok.sum() >= 50:
                nh = int(np.sum(px_t[n250_ok] >= hi250[t, n250_ok] * 0.999))
                nl = int(np.sum(px_t[n250_ok] <= lo250[t, n250_ok] * 1.001))
                cnt250 = int(n250_ok.sum())
                mkt_nh250_pct[t] = nh / cnt250
                mkt_nl250_pct[t] = nl / cnt250
                mkt_nhnl250_rat[t] = (nh + 1.0) / (nl + 1.0)

            n60_ok = act & np.isfinite(hi60[t]) & np.isfinite(lo60[t]) & (ld_t >= 60)
            if n60_ok.sum() >= 50:
                nh6 = int(np.sum(px_t[n60_ok] >= hi60[t, n60_ok] * 0.999))
                nl6 = int(np.sum(px_t[n60_ok] <= lo60[t, n60_ok] * 1.001))
                cnt60 = int(n60_ok.sum())
                mkt_nh60_pct[t] = nh6 / cnt60
                mkt_nl60_pct[t] = nl6 / cnt60
                mkt_nhnl60_rat[t] = (nh6 + 1.0) / (nl6 + 1.0)

        stk_tot_amt_yi[t] = float(np.nansum(np.where(ht_t, amt_s[t], 0.0))) / 1e8

        # BSE 30cm proxy (strictly >= 2021-11-15)
        if dates_all[t] >= "2021-11-15":
            bj_act = ht_t & is_bj & np.isfinite(r1d[t])
            bj_amt_yi[t] = float(np.nansum(np.where(ht_t & is_bj, amt_s[t], 0.0))) / 1e8
            bj_m10 = bj_act & (ld_t >= 15) & np.isfinite(ma10[t])
            if bj_m10.sum() >= 5:
                b30_pct_ma10[t] = float(np.mean(hfq_px[t, bj_m10] > ma10[t, bj_m10]))
            if t > 0 and bj_act.sum() >= 5:
                r_bj_clean = np.where(bj_act, r1d[t], 0.0)
                bj_ew_ret[t] = float(np.mean(r1d[t, bj_act]))
                w_prev = np.where(bj_act & np.isfinite(fmv[t - 1]) & (fmv[t - 1] > 0), fmv[t - 1], 0.0)
                w_sum = float(np.sum(w_prev))
                if w_sum > 0:
                    bj_cw_ret[t] = float(np.sum(w_prev * r_bj_clean) / w_sum)
                else:
                    bj_cw_ret[t] = bj_ew_ret[t]

    del hfq_px, ma10, ma20, ma60, hi250, lo250, hi60, lo60
    gc.collect()

    stk_df = pd.DataFrame({
        "date": dates_all,
        "mkt_pct_above_ma10": mkt_pct_ma10,
        "mkt_pct_above_ma20": mkt_pct_ma20,
        "mkt_pct_above_ma60": mkt_pct_ma60,
        "b10_pct_above_ma20": b10_pct_ma20,
        "b20_pct_above_ma20": b20_pct_ma20,
        "b30_pct_above_ma10": b30_pct_ma10,
        "mkt_up_cnt": mkt_up_cnt,
        "mkt_dn_cnt": mkt_dn_cnt,
        "mkt_up_ratio_stk": mkt_up_ratio,
        "mkt_ud_ratio_stk": mkt_ud_ratio,
        "mkt_nh250_pct": mkt_nh250_pct,
        "mkt_nl250_pct": mkt_nl250_pct,
        "mkt_nh60_pct": mkt_nh60_pct,
        "mkt_nl60_pct": mkt_nl60_pct,
        "mkt_nhnl250_rat": mkt_nhnl250_rat,
        "mkt_nhnl60_rat": mkt_nhnl60_rat,
        "bj_cw_ret1d": bj_cw_ret,
        "bj_ew_ret1d": bj_ew_ret,
        "bj_amt_yi_w2b": bj_amt_yi,
        "stk_tot_amt_yi_w2b": stk_tot_amt_yi,
    })

    # Causal BSE synthetic index (base 1000 on 2021-11-15)
    bj_lvl = np.full(T_cut, np.nan, dtype=np.float64)
    cur = 1000.0
    started = False
    for t in range(T_cut):
        if dates_all[t] >= "2021-11-15":
            if not started:
                bj_lvl[t] = 1000.0
                started = True
            else:
                r = bj_cw_ret[t] if np.isfinite(bj_cw_ret[t]) else 0.0
                cur = cur * (1.0 + r)
                bj_lvl[t] = cur
    stk_df["bj_proxy_close"] = bj_lvl
    stk_df["bj_proxy_ma10"] = stk_df["bj_proxy_close"].rolling(10, min_periods=5).mean()
    stk_df["bj_proxy_ma20"] = stk_df["bj_proxy_close"].rolling(20, min_periods=10).mean()
    stk_df["bj_proxy_gt_ma10"] = (stk_df["bj_proxy_close"] > stk_df["bj_proxy_ma10"]).fillna(False).astype(np.int8)
    stk_df["bj_proxy_gt_ma20"] = (stk_df["bj_proxy_close"] > stk_df["bj_proxy_ma20"]).fillna(False).astype(np.int8)
    stk_df["bj_amt_share_stk"] = np.where(
        stk_df["date"] >= "2021-11-15",
        stk_df["bj_amt_yi_w2b"] / np.maximum(stk_df["stk_tot_amt_yi_w2b"], 1.0),
        np.nan,
    )
    stk_df["bj_amt_ratio20"] = stk_df["bj_amt_yi_w2b"] / stk_df["bj_amt_yi_w2b"].rolling(20, min_periods=10).mean().shift(1).replace(0, np.nan)
    stk_df["bj_ew_ret5d"] = (1.0 + stk_df["bj_ew_ret1d"].fillna(0)).rolling(5, min_periods=5).apply(np.prod, raw=True) - 1.0
    stk_df.loc[stk_df["date"] < "2021-11-15", ["bj_amt_ratio20", "bj_ew_ret5d"]] = np.nan

    # Rolling 5d average up_ratio
    stk_df["mkt_up_ratio_ma5"] = stk_df["mkt_up_ratio_stk"].rolling(5, min_periods=3).mean()

    # Merge index table & V1 PIT regime columns (which itself passed 2024-12-31 truncation with 0.0 diff)
    reg = pd.read_parquet(REG_PARQ)
    if cutoff_date is not None:
        reg = reg[reg["date"] <= cutoff_date].copy().reset_index(drop=True)

    keep_dmp_cols = ["date", "ew_cc_ret", "v3_score_live", "v3_score_eod", "mkt_amt_yi", "mkt_amt_ma20", "mkt_amt_ma60",
                     "mkt_amt_ratio20_ma", "mkt_amt_ratio60_ma", "mkt_amt_pct250_causal"]
    for k in idx_names:
        keep_dmp_cols += [
            f"{k}_open", f"{k}_high", f"{k}_low", f"{k}_close", f"{k}_ret1d", f"{k}_ret5d", f"{k}_ret20d",
            f"{k}_ma5", f"{k}_ma10", f"{k}_ma20", f"{k}_ma60", f"{k}_ma20_gt_prev5",
            f"{k}_gt_ma10", f"{k}_gt_ma20", f"{k}_gt_ma60", f"{k}_dd20", f"{k}_dd60", f"{k}_vol20"
        ]

    keep_reg_cols = [
        "date", "driver_regime", "driver_sub_regime", "pace_regime", "regime_pair",
        "is_beta_on", "beta_intensity_0_100", "days_since_surge_start", "surge_start_flag",
        "waterpool_score_pit", "policy_catalyst_20d_pit", "policy_rescue_20d_pit", "nt_v3_max10d_pit",
        "four_gate_count", "rd029_rescue_trigger_pit", "bj30_amt_yi", "bj30_amt_ratio20", "bj30_ew_ret_5d",
        "largecap_200y_above_ma60", "top3_sector_excess_20d", "pct_above_ma60", "pct_above_ma200"
    ]

    out = stk_df[stk_df["date"] >= "2015-01-05"].copy().reset_index(drop=True)
    out = out.merge(dmp[keep_dmp_cols], on="date", how="left")
    out = out.merge(reg[keep_reg_cols], on="date", how="left")
    assert len(out) == len(dates_ev) and np.array_equal(out["date"].to_numpy(str), dates_ev), "Date alignment error"
    return out


def main():
    t0 = time.time()
    df_full = build_pit_market_base(cutoff_date=None)
    df_trunc = build_pit_market_base(cutoff_date="2024-12-31")

    pre = df_full[df_full["date"] <= "2024-12-31"].reset_index(drop=True)
    assert len(pre) == len(df_trunc) and (pre["date"] == df_trunc["date"]).all()
    max_diff = 0.0
    diffs = {}
    for col in df_full.columns:
        if col == "date":
            continue
        if pd.api.types.is_numeric_dtype(pre[col]):
            a, b = pre[col].to_numpy(float), df_trunc[col].to_numpy(float)
            nd = int(np.sum(np.isnan(a) != np.isnan(b)))
            both = np.isfinite(a) & np.isfinite(b)
            dfv = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
            if nd > 0 or dfv > 0.0:
                diffs[col] = {"nan_diff": nd, "max_abs_diff": dfv}
            max_diff = max(max_diff, dfv)
    print(f"[Breadth Base] rows={len(df_full)}, cols={df_full.shape[1]}, trunc max_abs_diff={max_diff}, diffs={diffs}, elapsed={time.time()-t0:.1f}s, RSS={rss_mb():.1f}MB")
    out_p = f"{OUT_DIR}/_cache_pit_market_base.parquet"
    df_full.to_parquet(out_p, index=False)

    # Print descriptive stats for key thresholds (breadth, amt ratio, nh/nl, bj share)
    print("\n=== Descriptive quantiles (2015-2024 IS vs 2025-2026 OOS) ===")
    is_m = df_full["date"] <= "2024-12-31"
    for col in ["mkt_pct_above_ma20", "mkt_pct_above_ma60", "mkt_amt_ratio60_ma", "mkt_nhnl250_rat", "mkt_nhnl60_rat", "bj_amt_share_stk", "bj30_amt_yi"]:
        s = df_full.loc[is_m, col].dropna()
        if len(s) > 0:
            qs = np.quantile(s, [0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
            print(f"{col:22s}: p10={qs[0]:.3f}, p25={qs[1]:.3f}, p50={qs[2]:.3f}, p75={qs[3]:.3f}, p90={qs[4]:.3f}, p95={qs[5]:.3f}")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD085 Track W6: Macro Tape & Regime Interactions (Strict PIT, 2Y 2025-2026).

Covers:
  1. Market Turnover Regime (缩量市 vs 放量市) x stock size / open gap / D1 crash / 5m entry
  2. CSI300 Trend (above vs below MA20) & Morning Gap Regime (逆大盘极端高开)
  3. Consecutive Track Hot Streak (首日启动 vs 连续第 2/3 天霸榜) x leader vs catch-up
  4. S-Tier Extreme Gap (mean_ex >= +2.0% & >= +3.0%) full audit & winner vs crash
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

assert "yfinance" not in sys.modules, "HARD BAN: yfinance must never be imported"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/rd085_grand_execution_and_stock_alpha"
OUT_JSON = OUT_DIR / "w6_report.json"

SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
RD82_PQ = ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet"
RD84_PQ = ROOT / "sim-portfolio/backtests_astock2/rd084_intraday_entry_and_swing_t/rd084_stock_5m_matrix_2y.parquet"
DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
DELISTED_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"
FLOW_CHIP_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
POOLS_20261215_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_9pt_audited_core_pools_20261215.json"
POOLS_LATEST_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"

sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300  # noqa: E402

FRIC_DEFAULT = 1.20  # 120 bps round-trip default
FRIC_30 = 0.30
FRIC_0 = 0.00
MIN_DATE = "2024-09-01"  # warmup for 60d rolling turnover & CSI300 MA20


def limit_up_thresh(code6: str) -> float:
    if code6.startswith(("30", "68")):
        return 19.5
    if code6.startswith(("8", "4", "92")):
        return 29.5
    return 9.5


def clean_num(x: Any, nd: int = 4) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, nd)


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def sig_label(t_val: float | None) -> str:
    if t_val is None:
        return "insufficient_n"
    at = abs(t_val)
    if at >= 2.0:
        return "significant"
    if at >= 1.5:
        return "marginal"
    return "noise"


def _one_sample_t(arr: np.ndarray) -> tuple[float | None, float | None]:
    n = len(arr)
    if n < 2:
        return None, None
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return None, None
    t_val = float(np.mean(arr) / (sd / math.sqrt(n)))
    p_val = float(2.0 * sp_stats.t.sf(abs(t_val), df=n - 1))
    return t_val, p_val


def _obs_clustered_t(dates: np.ndarray, vals: np.ndarray) -> float | None:
    """Liang-Zeger one-way date-clustered t-stat for obs-weighted mean."""
    if len(vals) < 3:
        return None
    df_tmp = pd.DataFrame({"d": dates, "y": vals})
    g_cnt = df_tmp["d"].nunique()
    if g_cnt < 2:
        return None
    ybar = float(df_tmp["y"].mean())
    n = float(len(df_tmp))
    cluster_sums = df_tmp.groupby("d")["y"].apply(lambda s: float((s - ybar).sum()))
    var = (g_cnt / (g_cnt - 1.0)) * float((cluster_sums ** 2).sum()) / (n ** 2)
    if var <= 1e-18:
        return None
    return float(ybar / math.sqrt(var))


def summarize_sub(df: pd.DataFrame, val_col: str, date_col: str = "buy_date",
                  friction_bps: float = 0.0) -> dict[str, Any]:
    sub = df[[date_col, val_col]].dropna()
    n_obs = int(len(sub))
    if n_obs == 0:
        return {"n_obs": 0, "n_days": 0, "mean": None, "median": None,
                "win_rate_pct": None, "clustered_t": None, "p_val": None, "verdict": "empty"}
    fric = friction_bps / 100.0
    vals = sub[val_col].to_numpy(dtype=float) - fric
    dates = sub[date_col].to_numpy()
    daily = pd.Series(vals).groupby(dates).mean().to_numpy(dtype=float)
    n_days = int(len(daily))
    t_day, p_day = _one_sample_t(daily)
    out = {
        "n_obs": n_obs,
        "n_days": n_days,
        "mean": clean_num(np.mean(daily), 3),
        "median": clean_num(np.median(daily), 3),
        "win_rate_pct": clean_num(np.mean(daily > 0) * 100.0, 1),
        "clustered_t": clean_num(t_day, 2),
        "p_val": clean_num(p_day, 4),
        "verdict": sig_label(t_day),
    }
    if n_obs > n_days:
        out["obs_mean"] = clean_num(np.mean(vals), 3)
        out["obs_median"] = clean_num(np.median(vals), 3)
        out["obs_clustered_t"] = clean_num(_obs_clustered_t(dates, vals), 2)
    return out


def summarize_metric_split(df: pd.DataFrame, raw_col: str, ex_col: str,
                           date_col: str = "buy_date", yr_col: str = "yr",
                           fric_default: float = FRIC_DEFAULT) -> dict[str, Any]:
    """Full summary: raw, CSI300 excess at 0/30/120 bps, and 2025 vs 2026 split."""
    net_all = summarize_sub(df, ex_col, date_col, friction_bps=fric_default * 100.0)
    ex0 = summarize_sub(df, ex_col, date_col, friction_bps=0.0)
    ex30 = summarize_sub(df, ex_col, date_col, friction_bps=30.0)
    raw = summarize_sub(df, raw_col, date_col, friction_bps=0.0)
    y25 = summarize_sub(df[df[yr_col] == "2025"], ex_col, date_col, friction_bps=fric_default * 100.0)
    y26 = summarize_sub(df[df[yr_col] == "2026"], ex_col, date_col, friction_bps=fric_default * 100.0)
    y25_0 = summarize_sub(df[df[yr_col] == "2025"], ex_col, date_col, friction_bps=0.0)
    y26_0 = summarize_sub(df[df[yr_col] == "2026"], ex_col, date_col, friction_bps=0.0)
    return {
        "n_obs": net_all["n_obs"],
        "n_days": net_all["n_days"],
        "raw_mean": raw["mean"],
        "raw_median": raw["median"],
        "csi300_ex_0bps_mean": ex0["mean"],
        "csi300_ex_0bps_median": ex0["median"],
        "csi300_ex_0bps_t": ex0["clustered_t"],
        "csi300_ex_30bps_mean": ex30["mean"],
        "csi300_net_120bps": net_all,
        "yr_2025_net120": y25,
        "yr_2026_net120": y26,
        "yr_2025_ex0_mean": y25_0["mean"],
        "yr_2026_ex0_mean": y26_0["mean"],
    }


def welch_diff_daily(df_a: pd.DataFrame, df_b: pd.DataFrame, col: str,
                     date_col: str = "buy_date", friction_bps: float = 0.0) -> dict[str, Any]:
    """Difference (A - B) using daily equal-weight means, Welch t-test."""
    sa = df_a[[date_col, col]].dropna()
    sb = df_b[[date_col, col]].dropna()
    if sa.empty or sb.empty:
        return {"diff_mean": None, "diff_median": None, "welch_t": None, "p_val": None, "verdict": "empty"}
    fric = friction_bps / 100.0
    ga = (sa[col] - fric).groupby(sa[date_col]).mean().to_numpy(dtype=float)
    gb = (sb[col] - fric).groupby(sb[date_col]).mean().to_numpy(dtype=float)
    diff = float(np.mean(ga) - np.mean(gb))
    dmed = float(np.median(ga) - np.median(gb))
    if len(ga) < 2 or len(gb) < 2:
        return {"n_days_a": len(ga), "n_days_b": len(gb), "diff_mean": clean_num(diff, 3),
                "diff_median": clean_num(dmed, 3), "welch_t": None, "p_val": None, "verdict": "insufficient_n"}
    t_res = sp_stats.ttest_ind(ga, gb, equal_var=False)
    tv = float(t_res.statistic) if np.isfinite(t_res.statistic) else None
    pv = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else None
    return {
        "n_days_a": int(len(ga)), "n_days_b": int(len(gb)),
        "mean_a": clean_num(np.mean(ga), 3), "mean_b": clean_num(np.mean(gb), 3),
        "diff_mean": clean_num(diff, 3), "diff_median": clean_num(dmed, 3),
        "welch_t": clean_num(tv, 2), "p_val": clean_num(pv, 4), "verdict": sig_label(tv),
    }


def paired_spread_daily(df_a: pd.DataFrame, df_b: pd.DataFrame, col: str,
                        date_col: str = "buy_date") -> dict[str, Any]:
    """Within-day paired spread (A - B) on days where BOTH A and B have stocks."""
    sa = df_a[[date_col, col]].dropna().groupby(date_col)[col].mean()
    sb = df_b[[date_col, col]].dropna().groupby(date_col)[col].mean()
    common = sa.index.intersection(sb.index)
    if len(common) == 0:
        return {"n_days": 0, "spread_mean": None, "spread_median": None, "clustered_t": None, "verdict": "empty"}
    sp = (sa.loc[common] - sb.loc[common]).to_numpy(dtype=float)
    tv, pv = _one_sample_t(sp)
    return {
        "n_days": int(len(sp)),
        "mean_a": clean_num(sa.loc[common].mean(), 3),
        "mean_b": clean_num(sb.loc[common].mean(), 3),
        "spread_mean": clean_num(np.mean(sp), 3),
        "spread_median": clean_num(np.median(sp), 3),
        "win_a_over_b_pct": clean_num(np.mean(sp > 0) * 100.0, 1),
        "clustered_t": clean_num(tv, 2),
        "p_val": clean_num(pv, 4),
        "verdict": sig_label(tv),
    }


def load_pools_dict(path: Path) -> dict[str, list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for _l1, items in raw.get("l1_segments", {}).items():
        for it in items:
            seg = it.get("seg")
            if seg:
                out[seg] = sorted({str(c).split(".")[0].zfill(6) for c in it.get("codes", []) if c})
    return out


def build_csi300_features(csi: dict[str, tuple[float, float]]) -> tuple[pd.DataFrame, list[str]]:
    dates = sorted(csi.keys())
    rows = []
    closes = [csi[d][1] for d in dates]
    opens = [csi[d][0] for d in dates]
    for i, d in enumerate(dates):
        ma20 = float(np.mean(closes[i - 19:i + 1])) if i >= 19 else np.nan
        r5 = (closes[i] / closes[i - 5] - 1.0) * 100.0 if i >= 5 and closes[i - 5] > 0 else np.nan
        r20 = (closes[i] / closes[i - 20] - 1.0) * 100.0 if i >= 20 and closes[i - 20] > 0 else np.nan
        r60 = (closes[i] / closes[i - 60] - 1.0) * 100.0 if i >= 60 and closes[i - 60] > 0 else np.nan
        vs_ma20 = (closes[i] / ma20 - 1.0) * 100.0 if (not np.isnan(ma20) and ma20 > 0) else np.nan
        gap = (opens[i] / closes[i - 1] - 1.0) * 100.0 if i >= 1 and closes[i - 1] > 0 else np.nan
        csi_d1 = (closes[i] / opens[i] - 1.0) * 100.0 if opens[i] > 0 else np.nan
        i5 = i + 4
        i10 = i + 9
        csi_d5 = (closes[i5] / opens[i] - 1.0) * 100.0 if (i5 < len(dates) and opens[i] > 0) else np.nan
        csi_d10 = (closes[i10] / opens[i] - 1.0) * 100.0 if (i10 < len(dates) and opens[i] > 0) else np.nan
        rows.append({
            "date": d, "csi_open": opens[i], "csi_close": closes[i],
            "csi_ma20": ma20, "csi_vs_ma20": vs_ma20,
            "csi_r5": r5, "csi_r20": r20, "csi_r60": r60,
            "csi_gap": gap, "csi_d1": csi_d1, "csi_d5": csi_d5, "csi_d10": csi_d10,
        })
    return pd.DataFrame(rows), dates


def load_daily_and_market_tape(pool_codes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load active + delisted A-share daily data; return market tape (<=td) & pool stock panel."""
    cols = ["date", "ticker", "open", "high", "low", "close", "volume", "amount", "qfq_factor"]
    dt_min = pd.Timestamp(MIN_DATE).to_pydatetime()
    lf_act = (
        pl.scan_parquet(DAILY_PQ)
        .filter(pl.col("date") >= pl.lit(dt_min))
        .select(cols)
        .with_columns(pl.lit(False).alias("is_delisted"))
    )
    lf_del = (
        pl.scan_parquet(DELISTED_PQ)
        .filter(pl.col("date") >= pl.lit(dt_min))
        .select(cols)
        .with_columns(pl.lit(True).alias("is_delisted"))
    )
    comb = (
        pl.concat([lf_act, lf_del])
        .with_columns([
            pl.col("date").dt.strftime("%Y-%m-%d").alias("dt"),
            pl.col("ticker").str.slice(0, 6).alias("code6"),
        ])
        .sort(["is_delisted"])  # keep active row first if duplicated
        .unique(subset=["dt", "code6"], keep="first")
        .sort(["code6", "dt"])
        .with_columns([
            pl.when(pl.col("qfq_factor") > 0).then(pl.col("open") / pl.col("qfq_factor")).otherwise(None).alias("aopen"),
            pl.when(pl.col("qfq_factor") > 0).then(pl.col("high") / pl.col("qfq_factor")).otherwise(None).alias("ahigh"),
            pl.when(pl.col("qfq_factor") > 0).then(pl.col("low") / pl.col("qfq_factor")).otherwise(None).alias("alow"),
            pl.when(pl.col("qfq_factor") > 0).then(pl.col("close") / pl.col("qfq_factor")).otherwise(None).alias("aclose"),
        ])
        .with_columns([
            pl.col("aclose").shift(1).over("code6").alias("prev_aclose"),
            pl.col("dt").shift(1).over("code6").alias("prev_dt"),
            pl.when(pl.col("code6").str.starts_with("30") | pl.col("code6").str.starts_with("68"))
            .then(19.5)
            .when(pl.col("code6").str.starts_with("8") | pl.col("code6").str.starts_with("4") | pl.col("code6").str.starts_with("92"))
            .then(29.5)
            .otherwise(9.5)
            .alias("lim_th"),
        ])
        .with_columns([
            pl.when(pl.col("prev_aclose") > 0)
            .then((pl.col("aclose") / pl.col("prev_aclose") - 1.0) * 100.0)
            .otherwise(None)
            .alias("ret_pct"),
            pl.when(pl.col("prev_aclose") > 0)
            .then((pl.col("aopen") / pl.col("prev_aclose") - 1.0) * 100.0)
            .otherwise(None)
            .alias("gap_pct"),
        ])
        .collect()
    )
    meta = {
        "total_rows_loaded": int(comb.height),
        "delisted_rows_kept": int(comb["is_delisted"].sum()),
        "delisted_unique_codes": int(comb.filter(pl.col("is_delisted"))["code6"].n_unique()),
        "date_min": str(comb["dt"].min()),
        "date_max": str(comb["dt"].max()),
        "unique_codes": int(comb["code6"].n_unique()),
    }
    # Market-wide daily tape (strictly computed per day dt; merged on td = trade_date!)
    mkt_pl = (
        comb.filter(pl.col("volume") > 0)
        .group_by("dt")
        .agg([
            (pl.col("amount").sum() / 1e12).alias("mkt_amt_t"),
            pl.len().alias("mkt_n_stk"),
            (pl.col("ret_pct") > 0).mean().alias("mkt_adv_ratio"),
            pl.col("ret_pct").mean().alias("mkt_ew_ret"),
            pl.col("ret_pct").median().alias("mkt_med_ret"),
            (pl.col("ret_pct") >= pl.col("lim_th")).sum().alias("mkt_lu_cnt"),
            (pl.col("ret_pct") <= -pl.col("lim_th")).sum().alias("mkt_ld_cnt"),
            pl.col("gap_pct").mean().alias("mkt_ew_gap"),
        ])
        .sort("dt")
    )
    mkt_df = mkt_pl.to_pandas()
    mkt_df["mkt_amt_5d_ma"] = mkt_df["mkt_amt_t"].rolling(5, min_periods=5).mean()
    mkt_df["mkt_amt_20d_ma"] = mkt_df["mkt_amt_t"].rolling(20, min_periods=20).mean()
    mkt_df["mkt_amt_60d_ma"] = mkt_df["mkt_amt_t"].rolling(60, min_periods=40).mean()
    mkt_df["mkt_amt_ratio20"] = mkt_df["mkt_amt_t"] / mkt_df["mkt_amt_20d_ma"]
    mkt_df["mkt_amt_5v20"] = mkt_df["mkt_amt_5d_ma"] / mkt_df["mkt_amt_20d_ma"]
    # Strictly PIT expanding median of mkt_amt_t (uses only <= dt)
    mkt_df["mkt_amt_exp_med"] = mkt_df["mkt_amt_t"].expanding(min_periods=20).median()
    mkt_df["mkt_amt_rank60"] = (
        mkt_df["mkt_amt_t"]
        .rolling(60, min_periods=20)
        .apply(lambda s: float(np.mean(s <= s[-1])), raw=True)
    )
    # Pool stocks panel (keep exact trading calendar indices)
    all_dts = mkt_df["dt"].tolist()
    dt_to_idx = {d: i for i, d in enumerate(all_dts)}
    stk_pl = (
        comb.filter(pl.col("code6").is_in(pool_codes))
        .select([
            "dt", "code6", "is_delisted", "open", "high", "low", "close", "volume", "amount",
            "aopen", "ahigh", "alow", "aclose", "prev_aclose", "prev_dt", "lim_th", "ret_pct", "gap_pct",
        ])
    )
    stk_df = stk_pl.to_pandas()
    stk_df["dt_idx"] = stk_df["dt"].map(dt_to_idx)
    stk_df["is_yizi_lu"] = (
        (stk_df["gap_pct"] >= stk_df["lim_th"])
        & ((stk_df["high"] - stk_df["low"]).abs() <= 1e-6)
    )
    stk_df["is_lim_open"] = stk_df["gap_pct"] >= stk_df["lim_th"]
    return mkt_df, stk_df, meta


def load_flow_chip_panel(pool_codes: list[str]) -> pd.DataFrame:
    cols = [
        "date", "code6", "name", "is_st", "amt_yi", "amt_20d_mean", "turn_pct",
        "real_free_mcap_yi", "float_mv_yi", "fund_hold_pct_float",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "is_zt", "is_yizi", "streak", "zt_cnt_20d",
    ]
    df = (
        pl.scan_parquet(FLOW_CHIP_PQ)
        .filter((pl.col("date") >= "2024-12-01") & pl.col("code6").is_in(pool_codes))
        .select(cols)
        .collect()
        .to_pandas()
    )
    # Note: flow_chip ret_5d/ret_20d etc. are ratios; convert to pct for readability
    for c in ["ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20"]:
        df[c + "_pct"] = df[c].astype(float) * 100.0
    return df


def build_day_panel(mkt_df: pd.DataFrame, csi_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build strictly PIT day-level panel on all 476 SSOT rows + RD082 merge."""
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].map(lambda x: bool(x) if pd.notna(x) else False)
    ssot["pre_alert"] = ssot["pre_alert"].map(lambda x: bool(x) if pd.notna(x) else False)
    ssot["has_zsxq"] = ssot["has_zsxq"].map(lambda x: bool(x) if pd.notna(x) else False)
    ssot["rel_vr_climax"] = ssot["rel_vr_climax"].map(lambda x: bool(x) if pd.notna(x) else False)
    ssot["yr"] = ssot["buy_date"].astype(str).str[:4]
    ssot = ssot.sort_values("trade_date").reset_index(drop=True)

    # Strictly PIT streaks & rolling counts computed solely from chronological SSOT <= row i
    l3_list = ssot["l3_name_1"].astype(str).tolist()
    l1_list = ssot["l1_name_1"].astype(str).tolist()
    grp_list = ssot["group_1"].astype(str).tolist()
    top3_sets = [
        {str(x) for x in (r.l3_name_1, r.l3_name_2, r.l3_name_3) if pd.notna(x) and str(x) != ""}
        for r in ssot.itertuples(index=False)
    ]
    l3_streak, l1_streak, grp_streak, l3_top3_streak = [], [], [], []
    l3_cnt5, l3_cnt10, l1_cnt5, l1_cnt10 = [], [], [], []
    for i in range(len(ssot)):
        if i > 0 and l3_list[i] == l3_list[i - 1]:
            l3_streak.append(l3_streak[-1] + 1)
        else:
            l3_streak.append(1)
        if i > 0 and l1_list[i] == l1_list[i - 1]:
            l1_streak.append(l1_streak[-1] + 1)
        else:
            l1_streak.append(1)
        if i > 0 and grp_list[i] == grp_list[i - 1]:
            grp_streak.append(grp_streak[-1] + 1)
        else:
            grp_streak.append(1)
        # Consecutive days current #1 L3 appeared anywhere in Top-3
        st_t3 = 1
        j = i - 1
        while j >= 0 and l3_list[i] in top3_sets[j]:
            st_t3 += 1
            j -= 1
        l3_top3_streak.append(st_t3)
        l3_cnt5.append(sum(1 for k in range(max(0, i - 4), i + 1) if l3_list[k] == l3_list[i]))
        l3_cnt10.append(sum(1 for k in range(max(0, i - 9), i + 1) if l3_list[k] == l3_list[i]))
        l1_cnt5.append(sum(1 for k in range(max(0, i - 4), i + 1) if l1_list[k] == l1_list[i]))
        l1_cnt10.append(sum(1 for k in range(max(0, i - 9), i + 1) if l1_list[k] == l1_list[i]))
    ssot["l3_streak_pit"] = l3_streak
    ssot["l1_streak_pit"] = l1_streak
    ssot["grp_streak_pit"] = grp_streak
    ssot["l3_top3_streak_pit"] = l3_top3_streak
    ssot["l3_cnt5_pit"] = l3_cnt5
    ssot["l3_cnt10_pit"] = l3_cnt10
    ssot["l1_cnt5_pit"] = l1_cnt5
    ssot["l1_cnt10_pit"] = l1_cnt10
    ssot["fresh_launch_10d"] = (ssot["l3_streak_pit"] == 1) & (ssot["l3_cnt10_pit"] == 1)

    # Merge RD082 rich features (473 rows; inner vs left -> left keeps all 476 SSOT rows!)
    rd82 = pd.read_parquet(RD82_PQ)
    rd82_keep = [
        "buy_date", "n_stk", "mean_ex", "med_ex", "std_gap", "iqr_gap", "range_gap", "snr",
        "skew3", "kurt4", "bowley", "top1_gap", "top1_lead", "top1_z", "top1_pos_share",
        "hhi_pos", "n_eff_ratio", "n_ge2", "n_ge1", "pct_above_mean", "top23_ex", "tail_min",
        "mcap_gap_ex", "mcap_minus_eq", "amt_gap_ex", "amt_minus_eq", "t0_mean", "t0_std",
        "t0_t1_rho", "t0_top3_gap", "t0_top3_med", "lu_cnt", "lu_med_gap",
        "d1", "d1_ex300", "d5", "d5_ex300", "d10", "d10_ex300", "max15", "dd15",
        "l3_streak", "l1_streak", "track_r5_prev", "track_r10_prev", "track_r20_prev",
        "track_pos60", "t0_upper_shadow", "t0_close_pos", "g1_mcap_pct", "csi_vs_ma20",
    ]
    rd82_sub = rd82[[c for c in rd82_keep if c in rd82.columns]].rename(
        columns={"lu_cnt": "t0_lu_cnt", "l3_streak": "rd82_l3_streak", "l1_streak": "rd82_l1_streak",
                 "csi_vs_ma20": "rd82_csi_vs_ma20"}
    )
    panel = ssot.merge(rd82_sub, on="buy_date", how="left")
    panel["skew_mean_med"] = panel["mean_ex"] - panel["med_ex"]

    # Merge strictly PIT market tape on trade_date (<= td!)
    mkt_t0 = mkt_df.rename(columns={c: f"{c}_t0" for c in mkt_df.columns if c != "dt"})
    panel = panel.merge(mkt_t0, left_on="trade_date", right_on="dt", how="left").drop(columns=["dt"])
    # Also grab bd market ew gap only for diagnostic comparison vs SSOT mkt_t1_gap
    mkt_bd_gap = mkt_df[["dt", "mkt_ew_gap"]].rename(columns={"dt": "buy_date", "mkt_ew_gap": "mkt_ew_gap_bd_check"})
    panel = panel.merge(mkt_bd_gap, on="buy_date", how="left")

    # Merge CSI300 strictly PIT on trade_date (<= td), plus buy_date open gap & forward CSI returns
    csi_t0 = csi_df[["date", "csi_close", "csi_ma20", "csi_vs_ma20", "csi_r5", "csi_r20", "csi_r60"]].rename(
        columns={
            "date": "trade_date", "csi_close": "csi_close_t0", "csi_ma20": "csi_ma20_t0",
            "csi_vs_ma20": "csi_vs_ma20_t0", "csi_r5": "csi_r5_t0", "csi_r20": "csi_r20_t0",
            "csi_r60": "csi_r60_t0",
        }
    )
    csi_bd = csi_df[["date", "csi_open", "csi_gap", "csi_d1", "csi_d5", "csi_d10"]].rename(
        columns={
            "date": "buy_date", "csi_open": "csi_open_bd", "csi_gap": "csi_gap_bd",
            "csi_d1": "csi_d1_bd", "csi_d5": "csi_d5_bd", "csi_d10": "csi_d10_bd",
        }
    )
    panel = panel.merge(csi_t0, on="trade_date", how="left").merge(csi_bd, on="buy_date", how="left")
    panel["track_d5_ex300_ssot"] = panel["track_d5"] - panel["csi_d5_bd"]
    panel["track_d10_ex300_ssot"] = panel["track_d10"] - panel["csi_d10_bd"]
    panel["t1_gap_minus_og"] = panel["t1_gap"] - panel["og_t1_gap"]

    # Audit checks: streak parity, CSI MA20 parity, RD082 missing rows, mkt_t1_gap vs csi_gap_bd
    chk = panel.dropna(subset=["rd82_l3_streak"])
    corr_df = panel[["mkt_t1_gap", "csi_gap_bd", "mkt_ew_gap_bd_check"]].dropna()
    audit = {
        "ssot_rows": int(len(ssot)),
        "ssot_c1_buy_true": int(ssot["c1_buy"].sum()),
        "ssot_c1_buy_2025": int(ssot.loc[ssot["yr"] == "2025", "c1_buy"].sum()),
        "ssot_c1_buy_2026": int(ssot.loc[ssot["yr"] == "2026", "c1_buy"].sum()),
        "ssot_null_t1_gap_rows": int(ssot["t1_gap"].isna().sum()),
        "rd82_rows_merged": int(panel["mean_ex"].notna().sum()),
        "rd82_missing_buy_dates": sorted(panel.loc[panel["mean_ex"].isna(), "buy_date"].tolist()),
        "l3_streak_pit_vs_rd82_mismatch": int((chk["l3_streak_pit"] != chk["rd82_l3_streak"]).sum()),
        "l1_streak_pit_vs_rd82_mismatch": int((chk["l1_streak_pit"] != chk["rd82_l1_streak"]).sum()),
        "csi_vs_ma20_pit_vs_rd82_max_abs_diff": clean_num(
            (chk["csi_vs_ma20_t0"] - chk["rd82_csi_vs_ma20"]).abs().max(), 5
        ),
        "corr_mkt_t1_gap_vs_csi_gap_bd": clean_num(corr_df["mkt_t1_gap"].corr(corr_df["csi_gap_bd"]), 4),
        "corr_mkt_t1_gap_vs_mkt_ew_gap_bd": clean_num(corr_df["mkt_t1_gap"].corr(corr_df["mkt_ew_gap_bd_check"]), 4),
        "mkt_amt_t0_2025_mean_T": clean_num(panel.loc[panel["yr"] == "2025", "mkt_amt_t_t0"].mean(), 3),
        "mkt_amt_t0_2026_mean_T": clean_num(panel.loc[panel["yr"] == "2026", "mkt_amt_t_t0"].mean(), 3),
        "mkt_amt_ratio20_2025_mean": clean_num(panel.loc[panel["yr"] == "2025", "mkt_amt_ratio20_t0"].mean(), 3),
        "mkt_amt_ratio20_2026_mean": clean_num(panel.loc[panel["yr"] == "2026", "mkt_amt_ratio20_t0"].mean(), 3),
    }
    return panel, audit


def build_stock_panel(
    day_panel: pd.DataFrame,
    pools: dict[str, list[str]],
    stk_df: pd.DataFrame,
    fc_df: pd.DataFrame,
    all_dts: list[str],
    csi_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build stock-level panel for ALL valid SSOT days (c1_buy True & False), strict PIT."""
    dt_to_idx = {d: i for i, d in enumerate(all_dts)}
    # Fast dict lookup: (code6, dt) -> row tuple
    stk_idx = stk_df.set_index(["code6", "dt"])[
        ["aopen", "ahigh", "alow", "aclose", "open", "high", "low", "close",
         "volume", "amount", "ret_pct", "lim_th", "is_delisted"]
    ]
    aopen_map = stk_idx["aopen"].to_dict()
    ahigh_map = stk_idx["ahigh"].to_dict()
    alow_map = stk_idx["alow"].to_dict()
    aclose_map = stk_idx["aclose"].to_dict()
    rhigh_map = stk_idx["high"].to_dict()
    rlow_map = stk_idx["low"].to_dict()
    vol_map = stk_idx["volume"].to_dict()
    ret_map = stk_idx["ret_pct"].to_dict()
    delist_map = stk_idx["is_delisted"].to_dict()

    fc_map = fc_df.set_index(["code6", "date"])[
        ["is_st", "name", "amt_yi", "amt_20d_mean", "turn_pct", "real_free_mcap_yi",
         "float_mv_yi", "fund_hold_pct_float", "ret_5d_pct", "ret_10d_pct", "ret_20d_pct",
         "ret_60d_pct", "dd_from_20d_high_pct", "dist_ma20_pct", "is_zt", "is_yizi", "streak", "zt_cnt_20d"]
    ].to_dict(orient="index")

    csi_map = csi_df.set_index("date")[["csi_d1", "csi_d5", "csi_d10"]].to_dict(orient="index")

    # Build rd084 buy_date set for parity check
    rd84_bds = set(pd.read_parquet(RD84_PQ, columns=["bd"])["bd"].unique().tolist())

    rows = []
    skipped_st = 0
    skipped_yizi = 0
    skipped_halted = 0
    skipped_lim_non_yizi = 0
    n_pool_missing = 0
    n_valid_days = 0

    # Keep only rows with valid buy_date and non-null t1_gap (excludes 2026-12-21 placeholder)
    dp = day_panel[day_panel["t1_gap"].notna()].copy()
    for r in dp.itertuples(index=False):
        td = str(r.trade_date)[:10]
        bd = str(r.buy_date)[:10]
        bi = dt_to_idx.get(bd)
        ti = dt_to_idx.get(td)
        codes = pools.get(r.l3_name_1, [])
        if bi is None or ti is None or not codes:
            n_pool_missing += 1
            continue
        n_valid_days += 1
        d5_dt = all_dts[bi + 4] if (bi + 4) < len(all_dts) else None
        d10_dt = all_dts[bi + 9] if (bi + 9) < len(all_dts) else None
        w15_dts = all_dts[bi:min(bi + 15, len(all_dts))]
        csi_r = csi_map.get(bd, {})
        csi_d1 = csi_r.get("csi_d1", np.nan)
        csi_d5 = csi_r.get("csi_d5", np.nan)
        csi_d10 = csi_r.get("csi_d10", np.nan)

        for c in codes:
            k_td = (c, td)
            k_bd = (c, bd)
            b_open = aopen_map.get(k_bd)
            b_close = aclose_map.get(k_bd)
            b_vol = vol_map.get(k_bd, 0.0)
            p_close = aclose_map.get(k_td)
            if b_open is None or b_close is None or b_vol is None or b_vol <= 0 or b_open <= 0:
                skipped_halted += 1
                continue
            if p_close is None or p_close <= 0:
                skipped_halted += 1
                continue
            fc = fc_map.get(k_td, {})
            is_st = bool(fc.get("is_st", False)) or ("ST" in str(fc.get("name", "")).upper())
            if is_st:
                if r.c1_buy:
                    skipped_st += 1
                continue
            gap = (b_open / p_close - 1.0) * 100.0
            lim_th = limit_up_thresh(c)
            b_rh = rhigh_map.get(k_bd)
            b_rl = rlow_map.get(k_bd)
            is_yizi_lu = (gap >= lim_th) and (b_rh is not None and b_rl is not None and abs(b_rh - b_rl) <= 1e-6)
            is_lim_open = gap >= lim_th
            if is_yizi_lu:
                if r.c1_buy:
                    skipped_yizi += 1
                continue
            if is_lim_open and r.c1_buy:
                skipped_lim_non_yizi += 1

            d1 = (b_close / b_open - 1.0) * 100.0
            d5 = np.nan
            if d5_dt is not None:
                c5 = aclose_map.get((c, d5_dt))
                if c5 is not None and c5 > 0:
                    d5 = (c5 / b_open - 1.0) * 100.0
            d10 = np.nan
            if d10_dt is not None:
                c10 = aclose_map.get((c, d10_dt))
                if c10 is not None and c10 > 0:
                    d10 = (c10 / b_open - 1.0) * 100.0
            closes_15 = [aclose_map.get((c, d)) for d in w15_dts]
            closes_15 = [x for x in closes_15 if x is not None and x > 0]
            dd15 = (min(closes_15) / b_open - 1.0) * 100.0 if closes_15 else np.nan
            max15 = (max(closes_15) / b_open - 1.0) * 100.0 if closes_15 else np.nan
            b_al = alow_map.get(k_bd)
            b_ah = ahigh_map.get(k_bd)
            intra_low = (b_al / b_open - 1.0) * 100.0 if (b_al and b_al > 0) else np.nan
            intra_high = (b_ah / b_open - 1.0) * 100.0 if (b_ah and b_ah > 0) else np.nan

            t0_ret = ret_map.get(k_td, np.nan)
            a20 = fc.get("amt_20d_mean", np.nan)
            a_t0 = fc.get("amt_yi", np.nan)
            vr20 = (a_t0 / a20) if (a20 is not None and not np.isnan(a20) and a20 > 0 and a_t0 is not None) else np.nan

            rows.append({
                "trade_date": td, "buy_date": bd, "yr": str(r.yr),
                "c1_buy": bool(r.c1_buy), "in_rd084": bd in rd84_bds,
                "l3_name_1": r.l3_name_1, "l1_name_1": r.l1_name_1, "group_1": r.group_1,
                "code6": c, "is_delisted": bool(delist_map.get(k_bd, False)),
                "gap": gap, "is_lim_open": bool(is_lim_open),
                "gap_ex_mkt": gap - float(r.mkt_t1_gap) if pd.notna(r.mkt_t1_gap) else np.nan,
                "t0_ret": float(t0_ret) if t0_ret is not None else np.nan,
                "t0_is_zt": bool(fc.get("is_zt", False)),
                "t0_streak": float(fc.get("streak", 0) or 0),
                "zt_cnt_20d": float(fc.get("zt_cnt_20d", 0) or 0),
                "real_free_mcap_yi": float(fc.get("real_free_mcap_yi")) if fc.get("real_free_mcap_yi") is not None else np.nan,
                "float_mv_yi": float(fc.get("float_mv_yi")) if fc.get("float_mv_yi") is not None else np.nan,
                "amt_yi_t0": float(a_t0) if a_t0 is not None else np.nan,
                "amt_20d_yi": float(a20) if a20 is not None else np.nan,
                "vr20_t0": float(vr20) if vr20 is not None else np.nan,
                "turn_pct_t0": float(fc.get("turn_pct")) if fc.get("turn_pct") is not None else np.nan,
                "fund_hold_pct": float(fc.get("fund_hold_pct_float")) if fc.get("fund_hold_pct_float") is not None else np.nan,
                "ret_5d_t0": float(fc.get("ret_5d_pct")) if fc.get("ret_5d_pct") is not None else np.nan,
                "ret_10d_t0": float(fc.get("ret_10d_pct")) if fc.get("ret_10d_pct") is not None else np.nan,
                "ret_20d_t0": float(fc.get("ret_20d_pct")) if fc.get("ret_20d_pct") is not None else np.nan,
                "ret_60d_t0": float(fc.get("ret_60d_pct")) if fc.get("ret_60d_pct") is not None else np.nan,
                "dd_20d_high_t0": float(fc.get("dd_from_20d_high_pct")) if fc.get("dd_from_20d_high_pct") is not None else np.nan,
                "dist_ma20_t0": float(fc.get("dist_ma20_pct")) if fc.get("dist_ma20_pct") is not None else np.nan,
                "d1": d1, "d1_ex300": d1 - csi_d1 if pd.notna(csi_d1) else np.nan,
                "d5": d5, "d5_ex300": d5 - csi_d5 if (pd.notna(d5) and pd.notna(csi_d5)) else np.nan,
                "d10": d10, "d10_ex300": d10 - csi_d10 if (pd.notna(d10) and pd.notna(csi_d10)) else np.nan,
                "dd15": dd15, "max15": max15,
                "intra_low": intra_low, "intra_high": intra_high,
                # Macro/day attributes (all PIT <= td or 09:25 open!)
                "mkt_amt_t0": r.mkt_amt_t_t0,
                "mkt_amt_ratio20_t0": r.mkt_amt_ratio20_t0,
                "mkt_amt_rank60_t0": r.mkt_amt_rank60_t0,
                "mkt_amt_exp_med_t0": r.mkt_amt_exp_med_t0,
                "mkt_adv_ratio_t0": r.mkt_adv_ratio_t0,
                "csi_vs_ma20_t0": r.csi_vs_ma20_t0,
                "csi_gap_bd": r.csi_gap_bd,
                "mkt_t1_gap": r.mkt_t1_gap,
                "t1_gap": r.t1_gap,
                "t1_ex": r.t1_ex,
                "mean_ex": r.mean_ex,
                "med_ex": r.med_ex,
                "l3_streak_pit": int(r.l3_streak_pit),
                "l1_streak_pit": int(r.l1_streak_pit),
                "grp_streak_pit": int(r.grp_streak_pit),
                "l3_top3_streak_pit": int(r.l3_top3_streak_pit),
                "l3_cnt5_pit": int(r.l3_cnt5_pit),
                "l3_cnt10_pit": int(r.l3_cnt10_pit),
                "fresh_launch_10d": bool(r.fresh_launch_10d),
                "rel_vr": r.rel_vr,
                "pre_alert": bool(r.pre_alert),
            })

    sdf = pd.DataFrame(rows)
    # Within-track-day relative percentile ranks (strictly PIT: td features or 09:25 gap!)
    for col in ["real_free_mcap_yi", "amt_20d_yi", "t0_ret", "ret_20d_t0", "ret_5d_t0", "gap"]:
        sdf[f"{col}_pct_rk"] = sdf.groupby("buy_date")[col].rank(pct=True, method="average")
    meta = {
        "valid_ssot_days": int(n_valid_days),
        "pool_missing_days": int(n_pool_missing),
        "all_stock_rows": int(len(sdf)),
        "c1_stock_rows": int(sdf["c1_buy"].sum()),
        "c1_unique_days": int(sdf.loc[sdf["c1_buy"], "buy_date"].nunique()),
        "c1_delisted_stock_rows": int(sdf.loc[sdf["c1_buy"], "is_delisted"].sum()),
        "c1_skipped_st": int(skipped_st),
        "c1_skipped_yizi_lu_open": int(skipped_yizi),
        "c1_kept_non_yizi_lim_open": int(skipped_lim_non_yizi),
        "skipped_halted_all_days": int(skipped_halted),
    }
    return sdf, meta


def _crash_stats(df: pd.DataFrame, d1_col: str = "d1", dd_col: str = "dd15") -> dict[str, Any]:
    s1 = df[d1_col].dropna()
    if s1.empty:
        return {"n": 0, "d1_neg_pct": None, "d1_le_m3_pct": None, "d1_le_m5_pct": None, "dd15_mean": None, "dd15_le_m8_pct": None}
    sd = df[dd_col].dropna() if dd_col in df.columns else pd.Series(dtype=float)
    return {
        "n": int(len(s1)),
        "d1_mean": clean_num(s1.mean(), 3),
        "d1_median": clean_num(s1.median(), 3),
        "d1_neg_pct": clean_num((s1 < 0).mean() * 100.0, 1),
        "d1_le_m3_pct": clean_num((s1 <= -3.0).mean() * 100.0, 1),
        "d1_le_m5_pct": clean_num((s1 <= -5.0).mean() * 100.0, 1),
        "dd15_mean": clean_num(sd.mean(), 3) if not sd.empty else None,
        "dd15_median": clean_num(sd.median(), 3) if not sd.empty else None,
        "dd15_le_m8_pct": clean_num((sd <= -8.0).mean() * 100.0, 1) if not sd.empty else None,
    }


def _block_summary(df: pd.DataFrame, d1_raw: str = "d1", d1_ex: str = "d1_ex300",
                   d5_raw: str = "d5", d5_ex: str = "d5_ex300",
                   d10_raw: str = "d10", d10_ex: str = "d10_ex300") -> dict[str, Any]:
    return {
        "D1_intraday_mtm_T1_untradable": summarize_metric_split(df, d1_raw, d1_ex),
        "D5_tradable": summarize_metric_split(df, d5_raw, d5_ex),
        "D10_tradable": summarize_metric_split(df, d10_raw, d10_ex),
        "crash": _crash_stats(df, d1_raw, "dd15"),
    }


def _did_welch(df_r1: pd.DataFrame, df_r2: pd.DataFrame, grp_a: pd.Series, grp_b: pd.Series,
               col: str) -> dict[str, Any]:
    """Difference-in-differences: (A - B in R2) - (A - B in R1), day-level paired spreads."""
    def _sp(df_r: pd.DataFrame, ga: pd.Series, gb: pd.Series) -> np.ndarray:
        idx_a = ga.loc[df_r.index]
        idx_b = gb.loc[df_r.index]
        sa = df_r.loc[idx_a, ["buy_date", col]].dropna().groupby("buy_date")[col].mean()
        sb = df_r.loc[idx_b, ["buy_date", col]].dropna().groupby("buy_date")[col].mean()
        cm = sa.index.intersection(sb.index)
        return (sa.loc[cm] - sb.loc[cm]).to_numpy(dtype=float)

    sp1 = _sp(df_r1, grp_a, grp_b)
    sp2 = _sp(df_r2, grp_a, grp_b)
    if len(sp1) < 2 or len(sp2) < 2:
        return {"n_days_r1": len(sp1), "n_days_r2": len(sp2), "did_mean": None, "welch_t": None, "verdict": "insufficient_n"}
    tr = sp_stats.ttest_ind(sp2, sp1, equal_var=False)
    tv = float(tr.statistic) if np.isfinite(tr.statistic) else None
    pv = float(tr.pvalue) if np.isfinite(tr.pvalue) else None
    return {
        "n_days_r1": int(len(sp1)), "n_days_r2": int(len(sp2)),
        "spread_r1": clean_num(np.mean(sp1), 3), "spread_r2": clean_num(np.mean(sp2), 3),
        "did_r2_minus_r1": clean_num(np.mean(sp2) - np.mean(sp1), 3),
        "welch_t": clean_num(tv, 2), "p_val": clean_num(pv, 4), "verdict": sig_label(tv),
    }


def analyze_pillar1_turnover(dp: pd.DataFrame, sdf: pd.DataFrame, rd84: pd.DataFrame) -> dict[str, Any]:
    dp_v = dp[dp["t1_gap"].notna() & dp["d1"].notna()].copy()
    c1_d = dp_v[dp_v["c1_buy"]].copy()
    c1_s = sdf[sdf["c1_buy"]].copy()

    # Turnover distribution (spot 2025 vs 2026 secular shift!)
    dist = {}
    for yr_k, sub in [("ALL", dp_v), ("2025", dp_v[dp_v["yr"] == "2025"]), ("2026", dp_v[dp_v["yr"] == "2026"])]:
        s_amt = sub["mkt_amt_t_t0"].dropna()
        s_rat = sub["mkt_amt_ratio20_t0"].dropna()
        dist[yr_k] = {
            "n_days": int(len(sub)),
            "amt_T_mean": clean_num(s_amt.mean(), 3),
            "amt_T_p25": clean_num(s_amt.quantile(0.25), 3),
            "amt_T_median": clean_num(s_amt.median(), 3),
            "amt_T_p75": clean_num(s_amt.quantile(0.75), 3),
            "ratio20_mean": clean_num(s_rat.mean(), 3),
            "ratio20_p25": clean_num(s_rat.quantile(0.25), 3),
            "ratio20_median": clean_num(s_rat.median(), 3),
            "ratio20_p75": clean_num(s_rat.quantile(0.75), 3),
        }

    # Track-level turnover regimes (both ratio20 and absolute trillion RMB + expanding PIT median)
    def _track_regime(df: pd.DataFrame, label_fn) -> dict[str, Any]:
        tmp = df.copy()
        tmp["reg"] = label_fn(tmp)
        res = {}
        for k, g in tmp.groupby("reg"):
            res[str(k)] = _block_summary(g)
        return res

    r20_3bin = lambda d: np.where(d["mkt_amt_ratio20_t0"] < 0.90, "shrink_lt_0.90",
                                  np.where(d["mkt_amt_ratio20_t0"] >= 1.10, "expand_ge_1.10", "normal_0.90_1.10"))
    r20_2bin = lambda d: np.where(d["mkt_amt_ratio20_t0"] < 1.00, "below_ma20_lt_1.0", "above_ma20_ge_1.0")
    amt_4bin = lambda d: np.where(d["mkt_amt_t_t0"] < 1.2, "lt_1.2T",
                                  np.where(d["mkt_amt_t_t0"] < 1.6, "1.2_1.6T",
                                           np.where(d["mkt_amt_t_t0"] < 2.0, "1.6_2.0T", "ge_2.0T")))
    exp_2bin = lambda d: np.where(d["mkt_amt_t_t0"] < d["mkt_amt_exp_med_t0"], "below_pit_exp_med", "above_pit_exp_med")

    # Stock-level C1 panel: Turnover x Size (both fixed yi bins and within-track-day terciles!)
    c1_s["reg_r20_bin"] = np.where(c1_s["mkt_amt_ratio20_t0"] < 0.90, "shrink_lt_0.90",
                                   np.where(c1_s["mkt_amt_ratio20_t0"] >= 1.10, "expand_ge_1.10", "normal_0.90_1.10"))
    c1_s["reg_r20_2"] = np.where(c1_s["mkt_amt_ratio20_t0"] < 1.00, "shrink_lt_1.0", "expand_ge_1.0")
    c1_s["reg_amt_2"] = np.where(c1_s["mkt_amt_t0"] < c1_s["mkt_amt_exp_med_t0"], "below_exp_med", "above_exp_med")
    c1_s["size_abs"] = np.where(c1_s["real_free_mcap_yi"].isna(), "missing",
                                np.where(c1_s["real_free_mcap_yi"] < 50, "small_lt_50yi",
                                         np.where(c1_s["real_free_mcap_yi"] < 150, "mid_50_150yi", "large_ge_150yi")))
    c1_s["size_rel"] = np.where(c1_s["real_free_mcap_yi_pct_rk"].isna(), "missing",
                                np.where(c1_s["real_free_mcap_yi_pct_rk"] <= 1.0 / 3.0, "small_tercile",
                                         np.where(c1_s["real_free_mcap_yi_pct_rk"] >= 2.0 / 3.0, "large_tercile", "mid_tercile")))
    c1_s["gap_bin"] = np.where(c1_s["gap"] < -1.0, "deep_low_lt_m1",
                               np.where(c1_s["gap"] < 1.0, "flat_m1_p1",
                                        np.where(c1_s["gap"] < 3.0, "mod_high_p1_p3",
                                                 np.where(c1_s["gap"] < 6.0, "high_p3_p6", "ext_high_ge_p6"))))

    size_x_r20 = {}
    for rk in ["shrink_lt_1.0", "expand_ge_1.0"]:
        sub_r = c1_s[c1_s["reg_r20_2"] == rk]
        size_x_r20[rk] = {
            "abs_bins": {sk: _block_summary(sub_r[sub_r["size_abs"] == sk]) for sk in ["small_lt_50yi", "mid_50_150yi", "large_ge_150yi"]},
            "rel_terciles": {sk: _block_summary(sub_r[sub_r["size_rel"] == sk]) for sk in ["small_tercile", "mid_tercile", "large_tercile"]},
            "paired_small_minus_large_abs_d5": paired_spread_daily(
                sub_r[sub_r["size_abs"] == "small_lt_50yi"], sub_r[sub_r["size_abs"] == "large_ge_150yi"], "d5_ex300"),
            "paired_small_minus_large_rel_d5": paired_spread_daily(
                sub_r[sub_r["size_rel"] == "small_tercile"], sub_r[sub_r["size_rel"] == "large_tercile"], "d5_ex300"),
            "paired_small_minus_large_rel_d10": paired_spread_daily(
                sub_r[sub_r["size_rel"] == "small_tercile"], sub_r[sub_r["size_rel"] == "large_tercile"], "d10_ex300"),
            "paired_small_minus_large_rel_d1": paired_spread_daily(
                sub_r[sub_r["size_rel"] == "small_tercile"], sub_r[sub_r["size_rel"] == "large_tercile"], "d1_ex300"),
        }
    size_x_r20_3bin = {}
    for rk in ["shrink_lt_0.90", "normal_0.90_1.10", "expand_ge_1.10"]:
        sub_r = c1_s[c1_s["reg_r20_bin"] == rk]
        size_x_r20_3bin[rk] = {
            sk: _block_summary(sub_r[sub_r["size_rel"] == sk])["D5_tradable"]
            for sk in ["small_tercile", "mid_tercile", "large_tercile"]
        }
        size_x_r20_3bin[rk]["paired_S_minus_L_d5"] = paired_spread_daily(
            sub_r[sub_r["size_rel"] == "small_tercile"], sub_r[sub_r["size_rel"] == "large_tercile"], "d5_ex300")

    size_x_amt_exp = {}
    for rk in ["below_exp_med", "above_exp_med"]:
        sub_r = c1_s[c1_s["reg_amt_2"] == rk]
        size_x_amt_exp[rk] = {
            "rel_terciles_d5": {sk: _block_summary(sub_r[sub_r["size_rel"] == sk])["D5_tradable"] for sk in ["small_tercile", "mid_tercile", "large_tercile"]},
            "paired_S_minus_L_d5": paired_spread_daily(
                sub_r[sub_r["size_rel"] == "small_tercile"], sub_r[sub_r["size_rel"] == "large_tercile"], "d5_ex300"),
            "paired_S_minus_L_d10": paired_spread_daily(
                sub_r[sub_r["size_rel"] == "small_tercile"], sub_r[sub_r["size_rel"] == "large_tercile"], "d10_ex300"),
        }

    # Stock-level: Turnover x Open Gap & High-Open Crash Rate
    gap_x_r20 = {}
    for rk in ["shrink_lt_1.0", "expand_ge_1.0"]:
        sub_r = c1_s[c1_s["reg_r20_2"] == rk]
        gap_x_r20[rk] = {
            gk: {
                "D1_intraday": summarize_sub(sub_r[sub_r["gap_bin"] == gk], "d1_ex300"),
                "D5_net120": summarize_sub(sub_r[sub_r["gap_bin"] == gk], "d5_ex300", friction_bps=120.0),
                "D10_net120": summarize_sub(sub_r[sub_r["gap_bin"] == gk], "d10_ex300", friction_bps=120.0),
                "crash": _crash_stats(sub_r[sub_r["gap_bin"] == gk], "d1", "dd15"),
            }
            for gk in ["deep_low_lt_m1", "flat_m1_p1", "mod_high_p1_p3", "high_p3_p6", "ext_high_ge_p6"]
        }

    high_open_crash = {}
    for th in [2.0, 3.0, 5.0]:
        ho = c1_s[c1_s["gap"] >= th]
        ho_sh = ho[ho["reg_r20_2"] == "shrink_lt_1.0"]
        ho_ex = ho[ho["reg_r20_2"] == "expand_ge_1.0"]
        ho_sh_3 = ho[ho["reg_r20_bin"] == "shrink_lt_0.90"]
        ho_ex_3 = ho[ho["reg_r20_bin"] == "expand_ge_1.10"]
        high_open_crash[f"stock_gap_ge_{th}"] = {
            "shrink_lt_1.0": _crash_stats(ho_sh),
            "expand_ge_1.0": _crash_stats(ho_ex),
            "shrink_lt_0.90": _crash_stats(ho_sh_3),
            "expand_ge_1.10": _crash_stats(ho_ex_3),
            "diff_expand_minus_shrink_d1": welch_diff_daily(ho_ex, ho_sh, "d1_ex300"),
            "diff_expand_minus_shrink_d5": welch_diff_daily(ho_ex, ho_sh, "d5_ex300"),
            "d5_shrink_net120": summarize_sub(ho_sh, "d5_ex300", friction_bps=120.0),
            "d5_expand_net120": summarize_sub(ho_ex, "d5_ex300", friction_bps=120.0),
        }
    # Track-level high open crash rate (mean_ex >= 1% and >= 2%)
    for th in [1.0, 2.0]:
        t_ho = c1_d[c1_d["mean_ex"] >= th]
        sh = t_ho[t_ho["mkt_amt_ratio20_t0"] < 1.0]
        ex = t_ho[t_ho["mkt_amt_ratio20_t0"] >= 1.0]
        high_open_crash[f"track_mean_ex_ge_{th}"] = {
            "shrink_lt_1.0": _crash_stats(sh),
            "expand_ge_1.0": _crash_stats(ex),
            "diff_expand_minus_shrink_d1": welch_diff_daily(ex, sh, "d1_ex300"),
            "diff_expand_minus_shrink_d5": welch_diff_daily(ex, sh, "d5_ex300"),
        }

    # RD084 5m intraday cross-check (192 days / 1,958 stock-days)
    r84 = rd84.merge(
        dp[["buy_date", "mkt_amt_ratio20_t0", "mkt_amt_t_t0", "mkt_amt_exp_med_t0"]],
        left_on="bd", right_on="buy_date", how="left",
    )
    r84_entry = {}
    for rk, sub in [("shrink_lt_1.0", r84[r84["mkt_amt_ratio20_t0"] < 1.0]),
                    ("expand_ge_1.0", r84[r84["mkt_amt_ratio20_t0"] >= 1.0])]:
        entry_cols = ["open_d5", "0935_d5", "0945_d5", "1000_d5", "1030_d5", "1430_d5", "close_d5", "hit_vwap_d5", "d2_fb_d5"]
        r84_entry[rk] = {c: summarize_sub(sub, c, date_col="bd") for c in entry_cols}
        r84_entry[rk]["size_fm_lt50_open_d5"] = summarize_sub(sub[sub["fm"] < 50], "open_d5", date_col="bd")
        r84_entry[rk]["size_fm_ge150_open_d5"] = summarize_sub(sub[sub["fm"] >= 150], "open_d5", date_col="bd")
        r84_entry[rk]["paired_close_minus_open_d5"] = paired_spread_daily(
            sub.assign(_c=sub["close_d5"]), sub.assign(_c=sub["open_d5"]), "_c", date_col="bd"
        )
        # Fix paired close - open cleanly
        cm_df = sub[["bd", "close_d5", "open_d5"]].dropna().groupby("bd")[["close_d5", "open_d5"]].mean()
        sp = (cm_df["close_d5"] - cm_df["open_d5"]).to_numpy(dtype=float)
        tv, pv = _one_sample_t(sp)
        r84_entry[rk]["paired_close_minus_open_d5"] = {
            "n_days": int(len(sp)), "spread_mean": clean_num(np.mean(sp), 3),
            "clustered_t": clean_num(tv, 2), "p_val": clean_num(pv, 4), "verdict": sig_label(tv),
        }

    # Formal DiD tests
    did_tests = {
        "small_minus_large_rel_d5_expand_vs_shrink_r20": _did_welch(
            c1_s[c1_s["reg_r20_2"] == "shrink_lt_1.0"], c1_s[c1_s["reg_r20_2"] == "expand_ge_1.0"],
            c1_s["size_rel"] == "small_tercile", c1_s["size_rel"] == "large_tercile", "d5_ex300",
        ),
        "small_minus_large_rel_d10_expand_vs_shrink_r20": _did_welch(
            c1_s[c1_s["reg_r20_2"] == "shrink_lt_1.0"], c1_s[c1_s["reg_r20_2"] == "expand_ge_1.0"],
            c1_s["size_rel"] == "small_tercile", c1_s["size_rel"] == "large_tercile", "d10_ex300",
        ),
        "small_minus_large_rel_d5_above_vs_below_exp_med": _did_welch(
            c1_s[c1_s["reg_amt_2"] == "below_exp_med"], c1_s[c1_s["reg_amt_2"] == "above_exp_med"],
            c1_s["size_rel"] == "small_tercile", c1_s["size_rel"] == "large_tercile", "d5_ex300",
        ),
        "high_gap_ge3_minus_flat_d5_expand_vs_shrink_r20": _did_welch(
            c1_s[c1_s["reg_r20_2"] == "shrink_lt_1.0"], c1_s[c1_s["reg_r20_2"] == "expand_ge_1.0"],
            c1_s["gap"] >= 3.0, (c1_s["gap"] >= -1.0) & (c1_s["gap"] < 1.0), "d5_ex300",
        ),
    }

    return {
        "turnover_distribution": dist,
        "track_c1_by_ratio20_3bin": _track_regime(c1_d, r20_3bin),
        "track_c1_by_ratio20_2bin": _track_regime(c1_d, r20_2bin),
        "track_c1_by_amt_4bin_abs_CAUTION_SECULAR_TREND": _track_regime(c1_d, amt_4bin),
        "track_c1_by_pit_expanding_median": _track_regime(c1_d, exp_2bin),
        "track_all473_by_ratio20_3bin": _track_regime(dp_v, r20_3bin),
        "stock_c1_diff_expand_minus_shrink_r20_d5": welch_diff_daily(
            c1_d[c1_d["mkt_amt_ratio20_t0"] >= 1.0], c1_d[c1_d["mkt_amt_ratio20_t0"] < 1.0], "d5_ex300"
        ),
        "stock_c1_size_x_ratio20_2bin": size_x_r20,
        "stock_c1_size_x_ratio20_3bin_d5": size_x_r20_3bin,
        "stock_c1_size_x_pit_exp_med": size_x_amt_exp,
        "stock_c1_gap_x_ratio20_2bin": gap_x_r20,
        "high_open_crash_rates": high_open_crash,
        "did_tests": did_tests,
        "rd084_5m_entry_crosscheck_192d": r84_entry,
    }


def analyze_pillar2_csi_and_gap(dp: pd.DataFrame, sdf: pd.DataFrame) -> dict[str, Any]:
    dp_v = dp[dp["t1_gap"].notna() & dp["d1"].notna()].copy()
    c1_d = dp_v[dp_v["c1_buy"]].copy()

    # 2A: CSI300 Trend (strictly PIT <= td)
    def _csi_split(df: pd.DataFrame) -> dict[str, Any]:
        tmp = df.copy()
        tmp["csi_reg"] = np.where(tmp["csi_vs_ma20_t0"] >= 0, "above_ma20", "below_ma20")
        tmp["csi_3"] = np.where(tmp["csi_vs_ma20_t0"] < -1.0, "below_m1pct",
                                np.where(tmp["csi_vs_ma20_t0"] > 1.0, "above_p1pct", "near_ma20_pm1pct"))
        out = {
            "binary": {k: _block_summary(g) for k, g in tmp.groupby("csi_reg")},
            "diff_above_minus_below_d5": welch_diff_daily(
                tmp[tmp["csi_reg"] == "above_ma20"], tmp[tmp["csi_reg"] == "below_ma20"], "d5_ex300"),
            "diff_above_minus_below_d10": welch_diff_daily(
                tmp[tmp["csi_reg"] == "above_ma20"], tmp[tmp["csi_reg"] == "below_ma20"], "d10_ex300"),
            "diff_above_minus_below_d1": welch_diff_daily(
                tmp[tmp["csi_reg"] == "above_ma20"], tmp[tmp["csi_reg"] == "below_ma20"], "d1_ex300"),
            "three_bin_d5": {k: _block_summary(g)["D5_tradable"] for k, g in tmp.groupby("csi_3")},
        }
        return out

    # 2B: Morning Gap 2x2 / 3x2 Matrix (mkt_t1_gap vs track t1_gap AND mean_gap)
    def _gap_matrix(df: pd.DataFrame, mkt_col: str, trk_col: str, trk_hi: float = 3.0) -> dict[str, Any]:
        tmp = df.dropna(subset=[mkt_col, trk_col]).copy()
        mkt_neg = tmp[mkt_col] < 0
        tmp["cell"] = np.where(
            mkt_neg & (tmp[trk_col] >= trk_hi), f"mkt_neg_trk_ge_{trk_hi}",
            np.where(mkt_neg & (tmp[trk_col] >= 0), f"mkt_neg_trk_0_{trk_hi}",
                     np.where(mkt_neg, "mkt_neg_trk_lt_0",
                              np.where(tmp[trk_col] >= trk_hi, f"mkt_pos_trk_ge_{trk_hi}", f"mkt_pos_trk_lt_{trk_hi}")))
        )
        res = {k: _block_summary(g) for k, g in tmp.groupby("cell")}
        # Compare counter-trend extreme high open vs trend-aligned extreme high open & rest of mkt_neg
        a = tmp[tmp["cell"] == f"mkt_neg_trk_ge_{trk_hi}"]
        b = tmp[tmp["cell"] == f"mkt_pos_trk_ge_{trk_hi}"]
        c = tmp[mkt_neg & (tmp[trk_col] < trk_hi)]
        res["_diff_counter_vs_aligned_extreme_d5"] = welch_diff_daily(a, b, "d5_ex300")
        res["_diff_counter_extreme_vs_mkt_neg_other_d5"] = welch_diff_daily(a, c, "d5_ex300")
        res["_diff_counter_extreme_vs_mkt_neg_other_d1"] = welch_diff_daily(a, c, "d1_ex300")
        res["_diff_counter_extreme_vs_mkt_neg_other_d10"] = welch_diff_daily(a, c, "d10_ex300")
        return res

    # Also test CSI300 gap (csi_gap_bd < 0) and exact today-like threshold (mkt_t1_gap <= -0.20%)
    counter_t3_all = dp_v[(dp_v["mkt_t1_gap"] < 0) & (dp_v["t1_gap"] >= 3.0)].sort_values("buy_date")
    counter_t3_events = []
    for r in counter_t3_all.itertuples(index=False):
        s_day = sdf[sdf["buy_date"] == r.buy_date]
        counter_t3_events.append({
            "buy_date": r.buy_date, "yr": r.yr, "l3_name_1": r.l3_name_1, "group_1": r.group_1,
            "c1_buy": bool(r.c1_buy), "mkt_t1_gap": clean_num(r.mkt_t1_gap, 3),
            "csi_gap_bd": clean_num(r.csi_gap_bd, 3), "t1_gap": clean_num(r.t1_gap, 3),
            "t1_ex": clean_num(r.t1_ex, 3), "mean_ex": clean_num(r.mean_ex, 3), "med_ex": clean_num(r.med_ex, 3),
            "rel_vr": clean_num(r.rel_vr, 2), "mkt_amt_t0_T": clean_num(r.mkt_amt_t_t0, 3),
            "mkt_amt_ratio20": clean_num(r.mkt_amt_ratio20_t0, 3),
            "csi_vs_ma20_t0": clean_num(r.csi_vs_ma20_t0, 2),
            "csi_d1_bd": clean_num(r.csi_d1_bd, 2),
            "d1": clean_num(r.d1, 2), "d1_ex300": clean_num(r.d1_ex300, 2),
            "d5": clean_num(r.d5, 2), "d5_ex300": clean_num(r.d5_ex300, 2),
            "d5_net120": clean_num(r.d5_ex300 - FRIC_DEFAULT, 2) if pd.notna(r.d5_ex300) else None,
            "d10": clean_num(r.d10, 2), "d10_ex300": clean_num(r.d10_ex300, 2),
            "dd15": clean_num(r.dd15, 2),
            "pool_tradable_n": int(len(s_day)),
            "pool_d5_ex300_med": clean_num(s_day["d5_ex300"].median(), 2) if not s_day.empty else None,
        })

    # Also CSI_vs_MA20 x Turnover (2x2 macro regime!)
    c1_2x2 = {}
    for c_lbl, c_mask in [("above_ma20", c1_d["csi_vs_ma20_t0"] >= 0), ("below_ma20", c1_d["csi_vs_ma20_t0"] < 0)]:
        for t_lbl, t_mask in [("shrink_lt_1.0", c1_d["mkt_amt_ratio20_t0"] < 1.0),
                              ("expand_ge_1.0", c1_d["mkt_amt_ratio20_t0"] >= 1.0)]:
            c1_2x2[f"{c_lbl}__{t_lbl}"] = _block_summary(c1_d[c_mask & t_mask])

    # Style-siphon check: opp_group gap negative while #1 track gap positive (t1_ex >= 2%)
    c1_d["siphon_gap"] = c1_d["t1_gap"] - c1_d["og_t1_gap"]
    siphon_split = {
        "og_neg_trk_ge_2": _block_summary(c1_d[(c1_d["og_t1_gap"] < 0) & (c1_d["t1_gap"] >= 2.0)]),
        "og_pos_trk_ge_2": _block_summary(c1_d[(c1_d["og_t1_gap"] >= 0) & (c1_d["t1_gap"] >= 2.0)]),
        "all_siphon_diff_ge_3": _block_summary(c1_d[c1_d["siphon_gap"] >= 3.0]),
        "all_siphon_diff_lt_1": _block_summary(c1_d[c1_d["siphon_gap"] < 1.0]),
    }

    # Check market negative gap & today-like (mkt_t1_gap <= -0.20%) across all SSOT and C1
    dp_v["mean_gap_approx"] = dp_v["mean_ex"] + dp_v["mkt_t1_gap"]
    c1_d["mean_gap_approx"] = c1_d["mean_ex"] + c1_d["mkt_t1_gap"]
    return {
        "csi300_trend_all473": _csi_split(dp_v),
        "csi300_trend_c1_263": _csi_split(c1_d),
        "csi300_trend_x_turnover_c1_263": c1_2x2,
        "gap_matrix_all473_mkt_vs_t1gap_3pct": _gap_matrix(dp_v, "mkt_t1_gap", "t1_gap", 3.0),
        "gap_matrix_c1_mkt_vs_t1gap_3pct": _gap_matrix(c1_d, "mkt_t1_gap", "t1_gap", 3.0),
        "gap_matrix_all473_mkt_vs_t1gap_2pct": _gap_matrix(dp_v, "mkt_t1_gap", "t1_gap", 2.0),
        "gap_matrix_c1_mkt_vs_t1gap_2pct": _gap_matrix(c1_d, "mkt_t1_gap", "t1_gap", 2.0),
        "gap_matrix_all473_mkt_vs_t1ex_3pct": _gap_matrix(dp_v, "mkt_t1_gap", "t1_ex", 3.0),
        "gap_matrix_all473_mkt_vs_t1ex_2pct": _gap_matrix(dp_v, "mkt_t1_gap", "t1_ex", 2.0),
        "gap_matrix_all473_csi_gap_vs_t1gap_3pct": _gap_matrix(dp_v, "csi_gap_bd", "t1_gap", 3.0),
        "gap_matrix_c1_mkt_vs_mean_gap_3pct": _gap_matrix(c1_d, "mkt_t1_gap", "mean_gap_approx", 3.0),
        "counter_trend_mkt_le_m020_trk_ge_2_all": _block_summary(dp_v[(dp_v["mkt_t1_gap"] <= -0.20) & (dp_v["t1_gap"] >= 2.0)]),
        "counter_trend_mkt_le_m020_trk_ge_3_all": _block_summary(dp_v[(dp_v["mkt_t1_gap"] <= -0.20) & (dp_v["t1_gap"] >= 3.0)]),
        "counter_trend_mkt_neg_trk_ge_3_all_events": counter_t3_events,
        "counter_trend_mkt_neg_trk_ge_3_csi_d1_stats": summarize_sub(counter_t3_all, "csi_d1_bd"),
        "opp_group_siphon_c1": siphon_split,
        "note_on_all_ssot_vs_c1": (
            "On 3 missing RD082 dates (2025-03-17, 2025-04-08, 2025-04-09), note 2025-04-09 had "
            "mkt_t1_gap=-1.70%, t1_gap=+2.69%, track_d5=-8.20%, track_d10=-10.49% (non-C1 agriculture tariff spike)."
        ),
    }


def analyze_pillar3_streak(dp: pd.DataFrame, sdf: pd.DataFrame) -> dict[str, Any]:
    dp_v = dp[dp["t1_gap"].notna() & dp["d1"].notna()].copy()
    c1_d = dp_v[dp_v["c1_buy"]].copy()
    c1_s = sdf[sdf["c1_buy"]].copy()

    def _bucket_streak(series: pd.Series) -> pd.Series:
        return pd.Series(
            np.where(series == 1, "day1", np.where(series == 2, "day2", "day3_plus")),
            index=series.index,
        )

    def _track_streak(df: pd.DataFrame, col: str) -> dict[str, Any]:
        tmp = df.copy()
        tmp["sb"] = _bucket_streak(tmp[col])
        out = {k: _block_summary(tmp[tmp["sb"] == k]) for k in ["day1", "day2", "day3_plus"] if (tmp["sb"] == k).any()}
        out["day2_plus"] = _block_summary(tmp[tmp[col] >= 2])
        out["diff_day2plus_minus_day1_d5"] = welch_diff_daily(tmp[tmp[col] >= 2], tmp[tmp[col] == 1], "d5_ex300")
        out["diff_day2plus_minus_day1_d10"] = welch_diff_daily(tmp[tmp[col] >= 2], tmp[tmp[col] == 1], "d10_ex300")
        out["diff_day2plus_minus_day1_d1"] = welch_diff_daily(tmp[tmp[col] >= 2], tmp[tmp[col] == 1], "d1_ex300")
        return out

    # Leader vs Catch-up definitions (strictly PIT <= td or 09:25 open)
    defs = {
        "t0_ret_top30_vs_bot30": (
            c1_s["t0_ret_pct_rk"] >= 0.70, c1_s["t0_ret_pct_rk"] <= 0.30
        ),
        "t0_limit_up_vs_non_lu": (
            c1_s["t0_is_zt"].fillna(False), ~c1_s["t0_is_zt"].fillna(False)
        ),
        "ret20d_top30_vs_bot30": (
            c1_s["ret_20d_t0_pct_rk"] >= 0.70, c1_s["ret_20d_t0_pct_rk"] <= 0.30
        ),
        "gap_0925_top30_vs_bot30": (
            c1_s["gap_pct_rk"] >= 0.70, c1_s["gap_pct_rk"] <= 0.30
        ),
        "true_leader_vs_low_catchup": (
            (c1_s["t0_ret_pct_rk"] >= 0.65) & (c1_s["ret_20d_t0_pct_rk"] >= 0.50),
            (c1_s["t0_ret_pct_rk"] <= 0.45) & (c1_s["ret_20d_t0_pct_rk"] <= 0.45),
        ),
        "large_mcap_vs_small_mcap": (
            c1_s["real_free_mcap_yi_pct_rk"] >= 0.67, c1_s["real_free_mcap_yi_pct_rk"] <= 0.33
        ),
    }

    def _run_lvc(streak_col: str) -> dict[str, Any]:
        out = {}
        for dname, (m_lead, m_catch) in defs.items():
            d_res = {}
            for lbl, smask in [
                ("day1", c1_s[streak_col] == 1),
                ("day2", c1_s[streak_col] == 2),
                ("day3_plus", c1_s[streak_col] >= 3),
                ("day2_plus", c1_s[streak_col] >= 2),
            ]:
                sub = c1_s[smask]
                sub_l = sub[m_lead.loc[sub.index]]
                sub_c = sub[m_catch.loc[sub.index]]
                d_res[lbl] = {
                    "leader_d5_net120": summarize_sub(sub_l, "d5_ex300", friction_bps=120.0),
                    "catchup_d5_net120": summarize_sub(sub_c, "d5_ex300", friction_bps=120.0),
                    "leader_d10_net120": summarize_sub(sub_l, "d10_ex300", friction_bps=120.0),
                    "catchup_d10_net120": summarize_sub(sub_c, "d10_ex300", friction_bps=120.0),
                    "spread_L_minus_C_d1": paired_spread_daily(sub_l, sub_c, "d1_ex300"),
                    "spread_L_minus_C_d5": paired_spread_daily(sub_l, sub_c, "d5_ex300"),
                    "spread_L_minus_C_d10": paired_spread_daily(sub_l, sub_c, "d10_ex300"),
                    "spread_L_minus_C_d5_2025": paired_spread_daily(
                        sub_l[sub_l["yr"] == "2025"], sub_c[sub_c["yr"] == "2025"], "d5_ex300"),
                    "spread_L_minus_C_d5_2026": paired_spread_daily(
                        sub_l[sub_l["yr"] == "2026"], sub_c[sub_c["yr"] == "2026"], "d5_ex300"),
                }
            d_res["did_day2plus_minus_day1_d5"] = _did_welch(
                c1_s[c1_s[streak_col] == 1], c1_s[c1_s[streak_col] >= 2], m_lead, m_catch, "d5_ex300"
            )
            d_res["did_day2plus_minus_day1_d10"] = _did_welch(
                c1_s[c1_s[streak_col] == 1], c1_s[c1_s[streak_col] >= 2], m_lead, m_catch, "d10_ex300"
            )
            out[dname] = d_res
        return out

    # Fresh 10d launch vs repeat pullback (both have l3_streak == 1!)
    d1_only = c1_d[c1_d["l3_streak_pit"] == 1]
    fresh_vs_repeat = {
        "fresh_launch_10d": _block_summary(d1_only[d1_only["fresh_launch_10d"]]),
        "repeat_pullback_day1": _block_summary(d1_only[~d1_only["fresh_launch_10d"]]),
        "diff_fresh_minus_repeat_d5": welch_diff_daily(
            d1_only[d1_only["fresh_launch_10d"]], d1_only[~d1_only["fresh_launch_10d"]], "d5_ex300"),
    }

    return {
        "track_c1_by_l3_streak": _track_streak(c1_d, "l3_streak_pit"),
        "track_c1_by_l1_streak": _track_streak(c1_d, "l1_streak_pit"),
        "track_c1_by_l3_top3_streak": _track_streak(c1_d, "l3_top3_streak_pit"),
        "track_c1_by_grp_streak": _track_streak(c1_d, "grp_streak_pit"),
        "track_all473_by_l3_streak": _track_streak(dp_v, "l3_streak_pit"),
        "fresh_10d_vs_repeat_pullback_c1": fresh_vs_repeat,
        "leader_vs_catchup_by_l3_streak": _run_lvc("l3_streak_pit"),
        "leader_vs_catchup_by_l1_streak": _run_lvc("l1_streak_pit"),
        "leader_vs_catchup_by_l3_top3_streak": _run_lvc("l3_top3_streak_pit"),
    }


def analyze_pillar4_stier(dp: pd.DataFrame, sdf: pd.DataFrame) -> dict[str, Any]:
    dp_v = dp[dp["mean_ex"].notna() & dp["d1"].notna()].copy()
    c1_d = dp_v[dp_v["c1_buy"]].copy()
    non_c1_d = dp_v[~dp_v["c1_buy"]].copy()

    # Band comparisons: mean_ex < 0, 0-1, 1-2, 2-3, >= 3
    def _band_stats(df: pd.DataFrame) -> dict[str, Any]:
        tmp = df.copy()
        tmp["mb"] = np.where(tmp["mean_ex"] < 0, "lt_0",
                             np.where(tmp["mean_ex"] < 1.0, "0_to_1",
                                      np.where(tmp["mean_ex"] < 2.0, "1_to_2",
                                               np.where(tmp["mean_ex"] < 3.0, "2_to_3", "ge_3"))))
        out = {k: _block_summary(tmp[tmp["mb"] == k]) for k in ["lt_0", "0_to_1", "1_to_2", "2_to_3", "ge_3"]}
        out["ge_2_all"] = _block_summary(tmp[tmp["mean_ex"] >= 2.0])
        out["diff_ge3_minus_2to3_d5"] = welch_diff_daily(
            tmp[tmp["mean_ex"] >= 3.0], tmp[(tmp["mean_ex"] >= 2.0) & (tmp["mean_ex"] < 3.0)], "d5_ex300")
        out["diff_ge2_minus_lt2_d5"] = welch_diff_daily(
            tmp[tmp["mean_ex"] >= 2.0], tmp[tmp["mean_ex"] < 2.0], "d5_ex300")
        out["diff_ge2_minus_lt2_d1"] = welch_diff_daily(
            tmp[tmp["mean_ex"] >= 2.0], tmp[tmp["mean_ex"] < 2.0], "d1_ex300")
        return out

    # Exhaustive list of EVERY S-tier C1 buy (mean_ex >= +2.0%)
    stier = c1_d[c1_d["mean_ex"] >= 2.0].sort_values("mean_ex", ascending=False).copy()
    events = []
    for r in stier.itertuples(index=False):
        s_day = sdf[(sdf["buy_date"] == r.buy_date) & sdf["c1_buy"]]
        pct_g5 = float((s_day["gap"] >= 5.0).mean() * 100.0) if not s_day.empty else np.nan
        n_lim = int(s_day["is_lim_open"].sum()) if not s_day.empty else 0
        fm_med = float(s_day["real_free_mcap_yi"].median()) if (not s_day.empty and s_day["real_free_mcap_yi"].notna().any()) else np.nan
        pool_d5_ex = float(s_day["d5_ex300"].mean()) if not s_day.empty else np.nan
        pool_d5_med = float(s_day["d5_ex300"].median()) if not s_day.empty else np.nan
        pool_d10_ex = float(s_day["d10_ex300"].mean()) if not s_day.empty else np.nan
        pool_d1_raw = float(s_day["d1"].mean()) if not s_day.empty else np.nan
        lead_s = s_day[s_day["t0_ret_pct_rk"] >= 0.70]
        cat_s = s_day[s_day["t0_ret_pct_rk"] <= 0.30]
        ev = {
            "buy_date": r.buy_date,
            "trade_date": r.trade_date,
            "yr": r.yr,
            "l3_name_1": r.l3_name_1,
            "l1_name_1": r.l1_name_1,
            "group_1": r.group_1,
            "is_ge_3pct": bool(r.mean_ex >= 3.0),
            "mean_ex": clean_num(r.mean_ex, 3),
            "med_ex": clean_num(r.med_ex, 3),
            "skew_mean_minus_med": clean_num(r.skew_mean_med, 3),
            "bowley": clean_num(r.bowley, 3),
            "std_gap": clean_num(r.std_gap, 3),
            "top1_gap": clean_num(r.top1_gap, 2),
            "top1_pos_share": clean_num(r.top1_pos_share, 3),
            "n_stk_rd82": int(r.n_stk) if pd.notna(r.n_stk) else None,
            "t0_lu_cnt": int(r.t0_lu_cnt) if pd.notna(r.t0_lu_cnt) else None,
            "t1_gap_ssot": clean_num(r.t1_gap, 2),
            "mkt_t1_gap": clean_num(r.mkt_t1_gap, 2),
            "csi_gap_bd": clean_num(r.csi_gap_bd, 2),
            "rel_vr": clean_num(r.rel_vr, 2),
            "pre_alert": bool(r.pre_alert),
            "has_zsxq": bool(r.has_zsxq),
            "l3_streak_pit": int(r.l3_streak_pit),
            "l1_streak_pit": int(r.l1_streak_pit),
            "track_r20_prev": clean_num(r.track_r20_prev, 2),
            "track_pos60": clean_num(r.track_pos60, 2),
            "t0_upper_shadow": clean_num(r.t0_upper_shadow, 3),
            "t0_close_pos": clean_num(r.t0_close_pos, 3),
            "mcap_gap_ex": clean_num(r.mcap_gap_ex, 2),
            "mkt_amt_t0_T": clean_num(r.mkt_amt_t_t0, 3),
            "mkt_amt_ratio20_t0": clean_num(r.mkt_amt_ratio20_t0, 3),
            "csi_vs_ma20_t0": clean_num(r.csi_vs_ma20_t0, 2),
            "mkt_adv_ratio_t0": clean_num(r.mkt_adv_ratio_t0, 3),
            # Outcomes (RD082 track-level + fresh ST/yizi-excl pool check)
            "d1": clean_num(r.d1, 2),
            "d1_ex300": clean_num(r.d1_ex300, 2),
            "d5": clean_num(r.d5, 2),
            "d5_ex300": clean_num(r.d5_ex300, 2),
            "d5_net120": clean_num(r.d5_ex300 - FRIC_DEFAULT, 2) if pd.notna(r.d5_ex300) else None,
            "d10": clean_num(r.d10, 2),
            "d10_ex300": clean_num(r.d10_ex300, 2),
            "d10_net120": clean_num(r.d10_ex300 - FRIC_DEFAULT, 2) if pd.notna(r.d10_ex300) else None,
            "dd15": clean_num(r.dd15, 2),
            "max15": clean_num(r.max15, 2),
            # Fresh pool metrics (ST/yizi excluded)
            "pool_tradable_n": int(len(s_day)),
            "pool_non_yizi_lim_n": n_lim,
            "pool_pct_gap_ge5": clean_num(pct_g5, 1),
            "pool_fm_median_yi": clean_num(fm_med, 1),
            "pool_d1_raw_mean": clean_num(pool_d1_raw, 2),
            "pool_d5_ex300_mean": clean_num(pool_d5_ex, 2),
            "pool_d5_ex300_med": clean_num(pool_d5_med, 2),
            "pool_d10_ex300_mean": clean_num(pool_d10_ex, 2),
            "pool_leader_d5_ex300": clean_num(lead_s["d5_ex300"].mean(), 2) if not lead_s.empty else None,
            "pool_catchup_d5_ex300": clean_num(cat_s["d5_ex300"].mean(), 2) if not cat_s.empty else None,
        }
        ev["outcome_tag"] = (
            "big_winner" if (pd.notna(r.d5_ex300) and r.d5_ex300 >= 3.0)
            else ("mild_winner" if (pd.notna(r.d5_ex300) and r.d5_ex300 > 0)
                  else ("crash" if (pd.notna(r.d5_ex300) and r.d5_ex300 <= -5.0) or (pd.notna(r.dd15) and r.dd15 <= -7.0)
                        else "mild_loss"))
        )
        events.append(ev)

    # Enrich stier DF with pool features for winner vs crash discriminator tests
    ev_df = pd.DataFrame(events)
    ev_df["d1_win_postopen_NOT_PIT"] = ev_df["d1"]
    cand_features = [
        "mean_ex", "med_ex", "skew_mean_minus_med", "bowley", "std_gap", "top1_gap",
        "top1_pos_share", "t0_lu_cnt", "mkt_t1_gap", "csi_gap_bd", "rel_vr",
        "l3_streak_pit", "l1_streak_pit", "track_r20_prev", "track_pos60",
        "t0_upper_shadow", "t0_close_pos", "mcap_gap_ex", "mkt_amt_t0_T",
        "mkt_amt_ratio20_t0", "csi_vs_ma20_t0", "mkt_adv_ratio_t0",
        "pool_pct_gap_ge5", "pool_fm_median_yi", "d1_win_postopen_NOT_PIT",
    ]
    win_mask = ev_df["d5_ex300"] > 0
    crash_mask = (ev_df["d5_ex300"] <= -5.0) | (ev_df["dd15"] <= -7.0)
    discriminators = []
    for feat in cand_features:
        if feat not in ev_df.columns:
            continue
        sub = ev_df[[feat, "d5_ex300", "d10_ex300", "d1", "dd15"]].dropna(subset=[feat])
        w_vals = ev_df.loc[win_mask, feat].dropna().to_numpy(dtype=float)
        l_vals = ev_df.loc[~win_mask, feat].dropna().to_numpy(dtype=float)
        c_vals = ev_df.loc[crash_mask, feat].dropna().to_numpy(dtype=float)
        if len(w_vals) < 2 or len(l_vals) < 2:
            continue
        tr_wl = sp_stats.ttest_ind(w_vals, l_vals, equal_var=False)
        mw_wl = sp_stats.mannwhitneyu(w_vals, l_vals, alternative="two-sided")
        rho_d5, p_rho5 = sp_stats.spearmanr(sub[feat], sub["d5_ex300"])
        rho_d10, p_rho10 = sp_stats.spearmanr(sub[feat], sub["d10_ex300"])
        rho_d1, p_rho1 = sp_stats.spearmanr(sub[feat], sub["d1"])
        discriminators.append({
            "feature": feat,
            "is_pit_0925": feat != "d1_win_postopen_NOT_PIT",
            "n_win": int(len(w_vals)), "n_nonwin": int(len(l_vals)), "n_crash": int(len(c_vals)),
            "win_mean": clean_num(np.mean(w_vals), 3), "nonwin_mean": clean_num(np.mean(l_vals), 3),
            "crash_mean": clean_num(np.mean(c_vals), 3) if len(c_vals) else None,
            "win_med": clean_num(np.median(w_vals), 3), "nonwin_med": clean_num(np.median(l_vals), 3),
            "welch_t_win_vs_nonwin": clean_num(tr_wl.statistic, 2),
            "mwu_p": clean_num(mw_wl.pvalue, 4),
            "spearman_rho_d5": clean_num(rho_d5, 3), "spearman_p_d5": clean_num(p_rho5, 4),
            "spearman_rho_d10": clean_num(rho_d10, 3), "spearman_p_d10": clean_num(p_rho10, 4),
            "spearman_rho_d1": clean_num(rho_d1, 3), "spearman_p_d1": clean_num(p_rho1, 4),
            "verdict_d5_rho": sig_label(float(rho_d5 * math.sqrt((len(sub) - 2) / max(1e-9, 1 - rho_d5 ** 2)))) if abs(rho_d5) < 0.999 else "perfect",
        })
    discriminators.sort(key=lambda x: abs(x["spearman_rho_d5"] or 0.0), reverse=True)

    # Also check year & group counts inside the 21 S-tier buys
    ev_yr_split = {
        yr: {
            "n": int((ev_df["yr"] == yr).sum()),
            "d5_ex300_mean": clean_num(ev_df.loc[ev_df["yr"] == yr, "d5_ex300"].mean(), 2),
            "d5_ex300_med": clean_num(ev_df.loc[ev_df["yr"] == yr, "d5_ex300"].median(), 2),
            "d10_ex300_mean": clean_num(ev_df.loc[ev_df["yr"] == yr, "d10_ex300"].mean(), 2),
            "win_d5_ex300_pct": clean_num((ev_df.loc[ev_df["yr"] == yr, "d5_ex300"] > 0).mean() * 100.0, 1),
        }
        for yr in ["2025", "2026"]
    }

    return {
        "c1_mean_ex_bands": _band_stats(c1_d),
        "non_c1_mean_ex_bands": _band_stats(non_c1_d),
        "all_mean_ex_bands": _band_stats(dp_v),
        "stier_c1_ge_2pct_count": int(len(events)),
        "stier_c1_ge_3pct_count": int(sum(1 for e in events if e["is_ge_3pct"])),
        "stier_c1_yr_split": ev_yr_split,
        "stier_c1_all_events": events,
        "winner_vs_crash_discriminators_sorted_by_abs_rho_d5": discriminators,
        "small_sample_warning": (
            "n=21 S-tier C1 buys (9 with mean_ex >= 3.0%). Testing 24 PIT discriminators induces high multiple-testing "
            "false-discovery risk; Bonferroni p<0.0021. Treat any single predictor as exploratory hypothesis only."
        ),
    }


def _ols_robust(y: np.ndarray, X: np.ndarray, names: list[str]) -> dict[str, Any]:
    """OLS with HC1 heteroskedasticity-robust SEs (each row is 1 unique buy_date)."""
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    yv = y[ok]
    Xv = np.column_stack([np.ones(ok.sum()), X[ok]])
    n, k = Xv.shape
    if n <= k + 2:
        return {"n": int(n), "error": "insufficient_n"}
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    resid = yv - Xv @ beta
    xtx_inv = np.linalg.inv(Xv.T @ Xv)
    meat = Xv.T @ ((resid[:, None] ** 2) * Xv)
    cov_hc1 = (n / (n - k)) * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov_hc1), 1e-18))
    t_vals = beta / se
    all_names = ["intercept"] + names
    return {
        "n": int(n),
        "r2": clean_num(1.0 - np.sum(resid ** 2) / max(np.sum((yv - np.mean(yv)) ** 2), 1e-18), 4),
        "coefs": {
            nm: {"coef": clean_num(beta[i], 3), "se_hc1": clean_num(se[i], 3),
                 "t_hc1": clean_num(t_vals[i], 2), "verdict": sig_label(float(t_vals[i]))}
            for i, nm in enumerate(all_names)
        },
    }


def analyze_confounder_audits(dp: pd.DataFrame, sdf: pd.DataFrame) -> dict[str, Any]:
    """Deep skeptical audits of all 4 key W6 candidate findings (no narrative bending)."""
    dp_v = dp[dp["t1_gap"].notna() & dp["d1"].notna()].copy()
    c1_d = dp_v[dp_v["c1_buy"]].copy()
    c1_s = sdf[sdf["c1_buy"]].copy()

    # A1: Absolute mkt_amt_t0 thresholds (2.0T, 2.5T, 2.8T) + 2025/2026 + CSI_MA20 2x2 + OLS
    amt_thresh = {}
    for th in [1.8, 2.0, 2.2, 2.5, 2.8]:
        lo = c1_d[c1_d["mkt_amt_t_t0"] < th]
        hi = c1_d[c1_d["mkt_amt_t_t0"] >= th]
        amt_thresh[f"ge_{th}T_vs_lt_{th}T"] = {
            "lt": _block_summary(lo)["D5_tradable"],
            "ge": _block_summary(hi)["D5_tradable"],
            "ge_D10": _block_summary(hi)["D10_tradable"],
            "lt_D10": _block_summary(lo)["D10_tradable"],
            "diff_ge_minus_lt_d5": welch_diff_daily(hi, lo, "d5_ex300"),
            "diff_ge_minus_lt_d10": welch_diff_daily(hi, lo, "d10_ex300"),
            "diff_ge_minus_lt_d1": welch_diff_daily(hi, lo, "d1_ex300"),
            "diff_2025_d5": welch_diff_daily(hi[hi["yr"] == "2025"], lo[lo["yr"] == "2025"], "d5_ex300"),
            "diff_2026_d5": welch_diff_daily(hi[hi["yr"] == "2026"], lo[lo["yr"] == "2026"], "d5_ex300"),
        }
    amt_x_csi = {}
    for al, am in [("amt_lt_2.0T", c1_d["mkt_amt_t_t0"] < 2.0), ("amt_ge_2.0T", c1_d["mkt_amt_t_t0"] >= 2.0)]:
        for cl, cm in [("csi_above_ma20", c1_d["csi_vs_ma20_t0"] >= 0), ("csi_below_ma20", c1_d["csi_vs_ma20_t0"] < 0)]:
            amt_x_csi[f"{al}__{cl}"] = _block_summary(c1_d[am & cm])
    c1_d["yr26"] = (c1_d["yr"] == "2026").astype(float)
    ols_c1_d5 = _ols_robust(
        c1_d["d5_ex300"].to_numpy(dtype=float),
        c1_d[["mkt_amt_t_t0", "mkt_amt_ratio20_t0", "csi_vs_ma20_t0", "yr26"]].to_numpy(dtype=float),
        ["mkt_amt_t0_T", "mkt_amt_ratio20_t0", "csi_vs_ma20_t0", "is_2026"],
    )
    ols_all_d5 = _ols_robust(
        dp_v["d5_ex300"].to_numpy(dtype=float),
        dp_v[["mkt_amt_t_t0", "mkt_amt_ratio20_t0", "csi_vs_ma20_t0"]].assign(yr26=(dp_v["yr"] == "2026").astype(float)).to_numpy(dtype=float),
        ["mkt_amt_t0_T", "mkt_amt_ratio20_t0", "csi_vs_ma20_t0", "is_2026"],
    )
    # Also test C1 excluding non-yizi limit-up opens for both A2 and A3
    st_yr_amt = {}
    st_df = c1_d[c1_d["mean_ex"] >= 2.0]
    for yr in ["ALL", "2025", "2026"]:
        sub = st_df if yr == "ALL" else st_df[st_df["yr"] == yr]
        rho, pr = sp_stats.spearmanr(sub["mkt_amt_t_t0"], sub["d5_ex300"])
        st_yr_amt[yr] = {"n": int(len(sub)), "amt_mean": clean_num(sub["mkt_amt_t_t0"].mean(), 3),
                         "spearman_rho_d5": clean_num(rho, 3), "p_val": clean_num(pr, 4)}
    amt_ge29_stier = st_df[st_df["mkt_amt_t_t0"] >= 2.90]
    amt_le20_stier = st_df[st_df["mkt_amt_t_t0"] <= 2.01]

    # A2: HO3 (gap >= 3%) in shrink vs expand (dropna, 2025/2026, excl non-yizi lim open, 2x2 with amt 2T)
    ho3_res = {}
    for lbl, base_s in [("all_non_yizi", c1_s[c1_s["gap"] >= 3.0]),
                        ("excl_all_lim_open", c1_s[(c1_s["gap"] >= 3.0) & (~c1_s["is_lim_open"])])]:
        d_sub = {}
        for yr in ["ALL", "2025", "2026"]:
            s_y = (base_s if yr == "ALL" else base_s[base_s["yr"] == yr]).dropna(subset=["d5_ex300"])
            sh = s_y[s_y["mkt_amt_ratio20_t0"] < 1.0]
            ex = s_y[s_y["mkt_amt_ratio20_t0"] >= 1.0]
            d_sub[yr] = {
                "shrink_d5_net120": summarize_sub(sh, "d5_ex300", friction_bps=120.0),
                "expand_d5_net120": summarize_sub(ex, "d5_ex300", friction_bps=120.0),
                "diff_expand_minus_shrink_d5": welch_diff_daily(ex, sh, "d5_ex300"),
                "diff_expand_minus_shrink_d10": welch_diff_daily(ex, sh, "d10_ex300"),
            }
        # 2x2 amt x ratio20 on day-level means
        s2x2 = {}
        s_ok = base_s.dropna(subset=["d5_ex300"])
        for al, am in [("amt_lt_2T", s_ok["mkt_amt_t0"] < 2.0), ("amt_ge_2T", s_ok["mkt_amt_t0"] >= 2.0)]:
            for rl, rm in [("r20_lt_1", s_ok["mkt_amt_ratio20_t0"] < 1.0), ("r20_ge_1", s_ok["mkt_amt_ratio20_t0"] >= 1.0)]:
                s2x2[f"{al}__{rl}"] = summarize_sub(s_ok[am & rm], "d5_ex300", friction_bps=120.0)
        ho3_res[lbl] = {"by_yr": d_sub, "amt_x_r20_2x2_net120": s2x2}

    # A3: Day 2+ T0 Limit-Up vs Non-LU (excl non-yizi lim open, t0_streak=1 vs 2+, control for gap via OLS!)
    d2p = c1_s[c1_s["l3_streak_pit"] >= 2].dropna(subset=["d5_ex300"]).copy()
    d2p_nolu = d2p[~d2p["is_lim_open"]]
    d2p_s1 = d2p[(~d2p["t0_is_zt"]) | (d2p["t0_streak"] == 1)]
    d2p_s2 = d2p[(~d2p["t0_is_zt"]) | (d2p["t0_streak"] >= 2)]
    d2p_lu_audit = {
        "all_d2p": paired_spread_daily(d2p[d2p["t0_is_zt"]], d2p[~d2p["t0_is_zt"]], "d5_ex300"),
        "excl_all_lim_open": paired_spread_daily(d2p_nolu[d2p_nolu["t0_is_zt"]], d2p_nolu[~d2p_nolu["t0_is_zt"]], "d5_ex300"),
        "excl_all_lim_open_2025": paired_spread_daily(
            d2p_nolu[d2p_nolu["t0_is_zt"] & (d2p_nolu["yr"] == "2025")],
            d2p_nolu[(~d2p_nolu["t0_is_zt"]) & (d2p_nolu["yr"] == "2025")], "d5_ex300"),
        "excl_all_lim_open_2026": paired_spread_daily(
            d2p_nolu[d2p_nolu["t0_is_zt"] & (d2p_nolu["yr"] == "2026")],
            d2p_nolu[(~d2p_nolu["t0_is_zt"]) & (d2p_nolu["yr"] == "2026")], "d5_ex300"),
        "t0_streak1_vs_nonlu": paired_spread_daily(d2p_s1[d2p_s1["t0_is_zt"]], d2p_s1[~d2p_s1["t0_is_zt"]], "d5_ex300"),
        "t0_streak2plus_vs_nonlu": paired_spread_daily(d2p_s2[d2p_s2["t0_is_zt"]], d2p_s2[~d2p_s2["t0_is_zt"]], "d5_ex300"),
        "lu_vs_nonlu_gap_mean": {
            "lu_gap_mean": clean_num(d2p.loc[d2p["t0_is_zt"], "gap"].mean(), 2),
            "nonlu_gap_mean": clean_num(d2p.loc[~d2p["t0_is_zt"], "gap"].mean(), 2),
            "lu_fm_med_yi": clean_num(d2p.loc[d2p["t0_is_zt"], "real_free_mcap_yi"].median(), 1),
            "nonlu_fm_med_yi": clean_num(d2p.loc[~d2p["t0_is_zt"], "real_free_mcap_yi"].median(), 1),
        },
        # Matched open-gap check: T0 LU with gap < 2% vs non-LU with gap >= 0% (remove open gap confounder!)
        "lu_gap_lt2_vs_nonlu_gap_ge0": paired_spread_daily(
            d2p[d2p["t0_is_zt"] & (d2p["gap"] < 2.0)], d2p[(~d2p["t0_is_zt"]) & (d2p["gap"] >= 0.0)], "d5_ex300"
        ),
        # Also demeaned within buy_date OLS: d5_ex300_dm ~ t0_is_zt + gap + log_fm (with day-clustered SE)
        "within_day_lu_vs_gap_t0_audit": _within_day_ols_t0_lu(d2p),
    }

    # A4: Counter-trend mkt_t1_gap < 0 & 2.0 <= t1_gap < 3.0 event list (all 10 events)
    mid_ct = dp_v[(dp_v["mkt_t1_gap"] < 0) & (dp_v["t1_gap"] >= 2.0) & (dp_v["t1_gap"] < 3.0)].sort_values("buy_date")
    mid_ct_events = [
        {
            "buy_date": r.buy_date, "yr": r.yr, "l3_name_1": r.l3_name_1, "c1_buy": bool(r.c1_buy),
            "mkt_t1_gap": clean_num(r.mkt_t1_gap, 2), "t1_gap": clean_num(r.t1_gap, 2),
            "mkt_amt_t0_T": clean_num(r.mkt_amt_t_t0, 2), "mkt_amt_ratio20": clean_num(r.mkt_amt_ratio20_t0, 2),
            "d1": clean_num(r.d1, 2), "d5_ex300": clean_num(r.d5_ex300, 2),
            "d10_ex300": clean_num(r.d10_ex300, 2), "dd15": clean_num(r.dd15, 2),
        }
        for r in mid_ct.itertuples(index=False)
    ]

    return {
        "A1_mkt_amt_t0_thresholds_c1": amt_thresh,
        "A1_amt_2T_x_csi_ma20_c1": amt_x_csi,
        "A1_ols_hc1_c1_d5_ex300": ols_c1_d5,
        "A1_ols_hc1_all472_d5_ex300": ols_all_d5,
        "A1_stier_amt_by_yr": st_yr_amt,
        "A1_stier_amt_ge_2.9T": summarize_sub(amt_ge29_stier, "d5_ex300", friction_bps=120.0),
        "A1_stier_amt_le_2.0T": summarize_sub(amt_le20_stier, "d5_ex300", friction_bps=120.0),
        "A2_ho3_gap_ge3_shrink_vs_expand": ho3_res,
        "A3_day2plus_t0_lu_confounder_audit": d2p_lu_audit,
        "A4_counter_trend_mkt_neg_gap_2to3_events": mid_ct_events,
    }


def _within_day_ols_t0_lu(d2p: pd.DataFrame) -> dict[str, Any]:
    """Within-buy_date demeaned OLS of d5_ex300 on t0_is_zt, gap, log(real_free_mcap_yi)."""
    df = d2p[["buy_date", "d5_ex300", "t0_is_zt", "gap", "real_free_mcap_yi"]].dropna().copy()
    df["lu"] = df["t0_is_zt"].astype(float)
    df["log_fm"] = np.log(np.maximum(df["real_free_mcap_yi"].to_numpy(dtype=float), 1.0))
    for c in ["d5_ex300", "lu", "gap", "log_fm"]:
        df[c + "_dm"] = df[c] - df.groupby("buy_date")[c].transform("mean")
    yv = df["d5_ex300_dm"].to_numpy(dtype=float)
    Xv = df[["lu_dm", "gap_dm", "log_fm_dm"]].to_numpy(dtype=float)
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    resid = yv - Xv @ beta
    # Liang-Zeger day-clustered covariance
    xtx_inv = np.linalg.inv(Xv.T @ Xv)
    meat = np.zeros((Xv.shape[1], Xv.shape[1]))
    dates = df["buy_date"].to_numpy()
    ug = np.unique(dates)
    for g in ug:
        m = dates == g
        sg = Xv[m].T @ resid[m]
        meat += np.outer(sg, sg)
    g_cnt = len(ug)
    dof = (g_cnt / max(1, g_cnt - 1)) * ((len(yv) - 1) / max(1, len(yv) - Xv.shape[1] - g_cnt))
    cov = dof * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tv = beta / se
    names = ["t0_is_zt", "gap_pct", "log_real_free_mcap_yi"]
    return {
        "n_obs": int(len(yv)), "n_days": int(g_cnt),
        "coefs": {
            nm: {"coef": clean_num(beta[i], 3), "se_cluster": clean_num(se[i], 3),
                 "t_cluster": clean_num(tv[i], 2), "verdict": sig_label(float(tv[i]))}
            for i, nm in enumerate(names)
        },
    }


def main() -> None:
    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load pools (20261215 covers 117/117 SSOT l3_name_1; record parity vs latest)
    pools_15 = load_pools_dict(POOLS_20261215_JSON)
    pools_lat = load_pools_dict(POOLS_LATEST_JSON)
    ssot_raw = pd.read_parquet(SSOT_PQ)
    ssot_names = sorted(ssot_raw["l3_name_1"].dropna().unique().tolist())
    pool_codes = sorted({c for nm in ssot_names for c in pools_15.get(nm, [])})
    pool_audit = {
        "pools_used": str(POOLS_20261215_JSON.name),
        "ssot_unique_l3_names": len(ssot_names),
        "covered_by_20261215": sum(nm in pools_15 for nm in ssot_names),
        "covered_by_latest_20261223": sum(nm in pools_lat for nm in ssot_names),
        "total_unique_pool_codes": len(pool_codes),
    }

    csi_raw = load_csi300()
    csi_df, _csi_dts = build_csi300_features(csi_raw)
    mkt_df, stk_df, daily_meta = load_daily_and_market_tape(pool_codes)
    fc_df = load_flow_chip_panel(pool_codes)
    all_dts = mkt_df["dt"].tolist()

    day_panel, day_audit = build_day_panel(mkt_df, csi_df)
    stk_panel, stk_audit = build_stock_panel(day_panel, pools_15, stk_df, fc_df, all_dts, csi_df)
    rd84_df = pd.read_parquet(RD84_PQ)

    # Baseline C1 summary (for anchoring every table!)
    dp_v = day_panel[day_panel["t1_gap"].notna() & day_panel["d1"].notna()].copy()
    c1_d = dp_v[dp_v["c1_buy"]].copy()
    c1_s = stk_panel[stk_panel["c1_buy"]].copy()

    # Cross-check RD082 vs fresh ST/yizi-excl pool panel on C1 days
    p_day = c1_s.groupby("buy_date")[["d1_ex300", "d5_ex300", "d10_ex300"]].mean().reset_index()
    m_chk = c1_d[["buy_date", "d1_ex300", "d5_ex300", "d10_ex300"]].merge(p_day, on="buy_date", suffixes=("_82", "_fresh"))
    parity = {
        "corr_d1_ex300_rd82_vs_fresh": clean_num(m_chk["d1_ex300_82"].corr(m_chk["d1_ex300_fresh"]), 4),
        "corr_d5_ex300_rd82_vs_fresh": clean_num(m_chk["d5_ex300_82"].corr(m_chk["d5_ex300_fresh"]), 4),
        "corr_d10_ex300_rd82_vs_fresh": clean_num(m_chk["d10_ex300_82"].corr(m_chk["d10_ex300_fresh"]), 4),
        "mean_diff_d5_ex300_fresh_minus_82": clean_num((m_chk["d5_ex300_fresh"] - m_chk["d5_ex300_82"]).mean(), 3),
    }

    report = {
        "track_id": "W6",
        "title": "RD085 W6 Macro Tape & Regime Interactions (Strict PIT, 2Y 2025-2026)",
        "iron_laws_verified": {
            "yfinance_not_in_sys_modules": ("yfinance" not in sys.modules),
            "zero_valuation_or_profit_filters": True,
            "delisted_daily_included": True,
            "st_and_yizi_excluded": True,
            "strict_pit_td_and_0925_only": True,
            "default_roundtrip_friction_bps": 120,
            "sensitivity_friction_bps": [0, 30, 120],
        },
        "data_audit": {
            "pools": pool_audit,
            "daily_db": daily_meta,
            "day_panel": day_audit,
            "stock_panel": stk_audit,
            "rd084_shape": [int(rd84_df.shape[0]), int(rd84_df.shape[1])],
            "rd084_unique_bd": int(rd84_df["bd"].nunique()),
            "rd082_vs_fresh_pool_parity": parity,
        },
        "baseline": {
            "all_valid_days_473_rd82": _block_summary(dp_v),
            "c1_buy_263_rd82": _block_summary(c1_d),
            "c1_buy_263_fresh_pool_st_yizi_excl": _block_summary(c1_s),
        },
        "pillar1_turnover_regime": analyze_pillar1_turnover(day_panel, stk_panel, rd84_df),
        "pillar2_csi300_and_morning_gap": analyze_pillar2_csi_and_gap(day_panel, stk_panel),
        "pillar3_consecutive_hot_streak": analyze_pillar3_streak(day_panel, stk_panel),
        "pillar4_stier_extreme_gap_audit": analyze_pillar4_stier(day_panel, stk_panel),
        "confounder_audits": analyze_confounder_audits(day_panel, stk_panel),
    }

    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported"
    OUT_JSON.write_text(json.dumps(sanitize_json(report), ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact stdout summary (<= 3KB)
    b = report["baseline"]["c1_buy_263_rd82"]
    print(f"W6 DONE -> {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print(f"Audit: SSOT={day_audit['ssot_rows']} C1={day_audit['ssot_c1_buy_true']} (25:{day_audit['ssot_c1_buy_2025']},26:{day_audit['ssot_c1_buy_2026']}), RD82={day_audit['rd82_rows_merged']}, stk_C1={stk_audit['c1_stock_rows']}/{stk_audit['c1_unique_days']}d, delisted_kept={daily_meta['delisted_rows_kept']}, st_skip={stk_audit['c1_skipped_st']}, yizi_skip={stk_audit['c1_skipped_yizi_lu_open']}")
    print(f"Parity RD82 vs Fresh: corr_d1={parity['corr_d1_ex300_rd82_vs_fresh']} corr_d5={parity['corr_d5_ex300_rd82_vs_fresh']} corr_d10={parity['corr_d10_ex300_rd82_vs_fresh']} diff_d5={parity['mean_diff_d5_ex300_fresh_minus_82']}")
    print(f"Baseline C1(263) D5 net120={b['D5_tradable']['csi300_net_120bps']['mean']}% (t={b['D5_tradable']['csi300_net_120bps']['clustered_t']}), D10 net120={b['D10_tradable']['csi300_net_120bps']['mean']}% (t={b['D10_tradable']['csi300_net_120bps']['clustered_t']}), D1={b['D1_intraday_mtm_T1_untradable']['raw_mean']}%")
    print(f"Pools: 20261215={pool_audit['covered_by_20261215']}/{pool_audit['ssot_unique_l3_names']}, latest={pool_audit['covered_by_latest_20261223']}/{pool_audit['ssot_unique_l3_names']}")
    print(f"S-tier C1 >=2%: n={report['pillar4_stier_extreme_gap_audit']['stier_c1_ge_2pct_count']}, >=3%: n={report['pillar4_stier_extreme_gap_audit']['stier_c1_ge_3pct_count']}")


if __name__ == "__main__":
    main()

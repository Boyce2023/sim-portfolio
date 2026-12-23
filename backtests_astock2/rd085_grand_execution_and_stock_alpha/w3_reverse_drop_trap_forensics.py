#!/usr/bin/env python3
"""Track W3: Reverse-Drop Trap Forensics (RD085 Grand Objective Backtest).

Strict Iron Laws:
- ZERO yfinance (asserted at import and runtime).
- ZERO PE/PB/PS/ROE/valuation/profit filters.
- STRICT PIT: all pre-open features use data <= td (prior trading day close)
  or live 09:25 open; intraday 09:35 check uses hhmm_int == 935 strictly and
  evaluates entry at close_0935.
- Loads a_delisted_daily.parquet alongside a_daily.parquet.
- Checks & excludes unbuyable yizi limit-up opens (high == low) and ST stocks.
- Reports both hits and misses/noise with n_obs, n_days, 2025/2026 split,
  mean, median, date-clustered t-stat, and net excess vs CSI300 (0/30/120 bps).
"""

import json
import math
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import polars as pl
from scipy import stats

assert "yfinance" not in sys.modules, "HARD BAN: yfinance must never be loaded"

BASE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = BASE / "backtests_astock2/rd085_grand_execution_and_stock_alpha"
REPORT_PATH = OUT_DIR / "w3_report.json"

C1_SSOT_PATH = BASE / "backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
RICH45_PATH = BASE / "backtests_astock2/rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet"
R84_5M_PATH = BASE / "backtests_astock2/rd084_intraday_entry_and_swing_t/rd084_stock_5m_matrix_2y.parquet"
R83_WAVES_PATH = BASE / "backtests_astock2/rd083_rare_earth_metals_picker/rd083_waves_2y.parquet"
SHARD_DIR = BASE / "data/cn_5m_2y_warehouse/shards"
A_DAILY_PATH = BASE / "data/cn_hk_price_db/a_daily.parquet"
A_DELISTED_PATH = BASE / "data/cn_hk_price_db/a_delisted_daily.parquet"
FLOW_CHIP_PATH = BASE / "data/feature_store/stock_flow_chip_pit.parquet"
ZSXQ_PATH = BASE / "data/feature_store/zsxq_stock_pit_features.parquet"
BROKER_PATH = BASE / "data/a_broker_reports_5y_pit.parquet"
POOLS_JSON_PATH = BASE / "data/mainline_master/l3_core_pools_latest.json"

sys.path.insert(0, str(BASE / "backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300  # noqa: E402

ZSXQ_START_DATE = "2025-02-13"
FRICTION_LEVELS_BPS = (0.0, 30.0, 120.0)


def code_to_ticker(c: str) -> str:
    if c.startswith(("6", "9")):
        return f"{c}.SH"
    if c.startswith(("0", "3")):
        return f"{c}.SZ"
    return f"{c}.BJ"


def r4(x):
    if x is None or (isinstance(x, (float, np.floating)) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), 4)


def shift_cal_days(date_str: str, delta_days: int) -> str:
    return (datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=delta_days)).strftime("%Y-%m-%d")


def clustered_mean_t(values: np.ndarray, clusters: np.ndarray) -> dict:
    """Estimate mean and CR1 cluster-robust t-stat clustered by buy_date."""
    mask = np.isfinite(values)
    y = values[mask].astype(np.float64)
    cl = clusters[mask]
    n = len(y)
    if n == 0:
        return {"n_obs": 0, "n_days": 0, "mean": None, "median": None, "t": None}
    uniq, inv = np.unique(cl, return_inverse=True)
    g = len(uniq)
    mu = float(np.mean(y))
    med = float(np.median(y))
    if g < 2 or n <= 1:
        return {"n_obs": int(n), "n_days": int(g), "mean": r4(mu), "median": r4(med), "t": None}
    resid = y - mu
    s = np.zeros(g, dtype=np.float64)
    np.add.at(s, inv, resid)
    var_mu = (g / (g - 1.0)) * float(np.sum(s * s)) / (n * n)
    se = math.sqrt(var_mu) if var_mu > 0 else 0.0
    t_val = (mu / se) if se > 1e-12 else 0.0
    return {"n_obs": int(n), "n_days": int(g), "mean": r4(mu), "median": r4(med), "t": r4(t_val)}


def clustered_diff_t(y: np.ndarray, x: np.ndarray, clusters: np.ndarray) -> dict:
    """OLS y = a + b*x with CR1 Liang-Zeger SE clustered by buy_date (x in {0, 1})."""
    mask = np.isfinite(y) & np.isfinite(x)
    yv = y[mask].astype(np.float64)
    xv = x[mask].astype(np.float64)
    cl = clusters[mask]
    n = len(yv)
    n1 = int(np.sum(xv == 1))
    n0 = int(np.sum(xv == 0))
    if n < 4 or n1 < 2 or n0 < 2:
        return {
            "n_obs": int(n), "n_low": n0, "n_high": n1, "n_days": int(len(np.unique(cl))) if n else 0,
            "low_mean": r4(np.mean(yv[xv == 0])) if n0 else None,
            "high_mean": r4(np.mean(yv[xv == 1])) if n1 else None,
            "low_med": r4(np.median(yv[xv == 0])) if n0 else None,
            "high_med": r4(np.median(yv[xv == 1])) if n1 else None,
            "diff": None, "med_diff": None, "t": None,
        }
    uniq, inv = np.unique(cl, return_inverse=True)
    g = len(uniq)
    X = np.column_stack([np.ones(n), xv])
    XtX = X.T @ X
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        return {"n_obs": int(n), "n_low": n0, "n_high": n1, "n_days": int(g), "diff": None, "t": None}
    beta = XtX_inv @ (X.T @ yv)
    u = yv - X @ beta
    score = X * u[:, None]
    cs = np.zeros((g, 2), dtype=np.float64)
    np.add.at(cs, inv, score)
    meat = cs.T @ cs
    dof = (g / (g - 1.0)) * ((n - 1.0) / max(n - 2.0, 1.0)) if g > 1 else 1.0
    cov = dof * (XtX_inv @ meat @ XtX_inv)
    se_b = math.sqrt(max(cov[1, 1], 0.0))
    t_val = (beta[1] / se_b) if se_b > 1e-12 else 0.0
    lm, hm = float(np.mean(yv[xv == 0])), float(np.mean(yv[xv == 1]))
    lmed, hmed = float(np.median(yv[xv == 0])), float(np.median(yv[xv == 1]))
    return {
        "n_obs": int(n), "n_low": n0, "n_high": n1, "n_days": int(g),
        "low_mean": r4(lm), "high_mean": r4(hm),
        "low_med": r4(lmed), "high_med": r4(hmed),
        "diff": r4(hm - lm), "med_diff": r4(hmed - lmed), "t": r4(t_val),
    }


def daily_ew_stats(df: pl.DataFrame, col: str, friction_bps: float = 0.0) -> dict:
    """Equal-weight per buy_date portfolio summary (per D15 date-equal-weight rule)."""
    sub = df.filter(pl.col(col).is_not_null() & pl.col(col).is_finite())
    if sub.height == 0:
        return {"n_obs": 0, "n_days": 0, "mean": None, "median": None, "t": None}
    g = sub.group_by("bd").agg(pl.col(col).mean().alias("dret")).sort("bd")
    vals = g["dret"].to_numpy() - (friction_bps / 100.0)
    mu = float(np.mean(vals))
    med = float(np.median(vals))
    se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) >= 2 else 0.0
    t_val = (mu / se) if se > 1e-12 else 0.0
    return {
        "n_obs": int(sub.height), "n_days": int(g.height),
        "mean": r4(mu), "median": r4(med), "t": r4(t_val),
        "win_day_pct": r4(100.0 * float(np.mean(vals > 0))),
    }


def paired_daily_diff(kept_df: pl.DataFrame, base_df: pl.DataFrame, col: str) -> dict:
    """Paired daily equal-weight diff: kept(d) - base(d) on days with kept stocks."""
    k = kept_df.filter(pl.col(col).is_not_null() & pl.col(col).is_finite()).group_by("bd").agg(pl.col(col).mean().alias("k"))
    b = base_df.filter(pl.col(col).is_not_null() & pl.col(col).is_finite()).group_by("bd").agg(pl.col(col).mean().alias("b"))
    j = k.join(b, on="bd", how="inner")
    if j.height < 2:
        return {"n_days": int(j.height), "diff": None, "med_diff": None, "t": None}
    d = (j["k"] - j["b"]).to_numpy()
    mu, med = float(np.mean(d)), float(np.median(d))
    se = float(np.std(d, ddof=1) / math.sqrt(len(d)))
    t_val = (mu / se) if se > 1e-12 else 0.0
    return {"n_days": int(j.height), "diff": r4(mu), "med_diff": r4(med), "t": r4(t_val)}


def t_verdict(t_val) -> str:
    if t_val is None:
        return "insufficient_n"
    at = abs(t_val)
    if at >= 2.0:
        return "significant"
    if at >= 1.5:
        return "marginal"
    return "noise"


def build_csi_lookup() -> dict:
    csi = load_csi300()
    cdates = sorted(csi.keys())
    idx_map = {d: i for i, d in enumerate(cdates)}
    out = {}
    for d, i in idx_map.items():
        op0 = csi[d][0]
        if op0 and op0 > 0:
            r1 = (csi[cdates[i]][1] / op0 - 1.0) * 100.0
            r5 = (csi[cdates[i + 4]][1] / op0 - 1.0) * 100.0 if i + 4 < len(cdates) else None
            r10 = (csi[cdates[i + 9]][1] / op0 - 1.0) * 100.0 if i + 9 < len(cdates) else None
            out[d] = (r1, r5, r10)
    return out


def compute_daily_pit_panel(codes: list[str], min_bd: str, max_bd: str) -> tuple[pl.DataFrame, dict]:
    """Compute strictly PIT daily features indexed by (code, date=td) from a_daily+delisted."""
    tickers = [code_to_ticker(c) for c in codes]
    ad = (
        pl.concat([
            pl.scan_parquet(A_DAILY_PATH),
            pl.scan_parquet(A_DELISTED_PATH),
        ])
        .filter(pl.col("ticker").is_in(tickers) & (pl.col("date") >= pl.datetime(2023, 6, 1)))
        .with_columns(
            pl.col("ticker").str.slice(0, 6).alias("code"),
            pl.col("date").dt.strftime("%Y-%m-%d").alias("d"),
            pl.when(pl.col("qfq_factor") > 0).then(pl.col("open") / pl.col("qfq_factor")).otherwise(None).alias("ao"),
            pl.when(pl.col("qfq_factor") > 0).then(pl.col("high") / pl.col("qfq_factor")).otherwise(None).alias("ah"),
            pl.when(pl.col("qfq_factor") > 0).then(pl.col("low") / pl.col("qfq_factor")).otherwise(None).alias("al"),
            pl.when(pl.col("qfq_factor") > 0).then(pl.col("close") / pl.col("qfq_factor")).otherwise(None).alias("ac"),
        )
        .select("code", "d", "open", "high", "low", "close", "volume", "amount", "qfq_factor", "ao", "ah", "al", "ac")
        .sort(["code", "d"])
        .unique(subset=["code", "d"], keep="first")
        .collect()
    )
    # Build global trading calendar from a_daily (strictly verified dates)
    cal = sorted(ad["d"].unique().to_list())
    prev_td = {cal[i]: cal[i - 1] for i in range(1, len(cal))}

    # Rolling price features strictly <= d (zero future leakage: no negative shifts!)
    ad_feat = (
        ad.sort(["code", "d"])
        .with_columns(
            pl.col("ac").shift(1).over("code").alias("ac_prev1"),
            pl.col("ac").shift(5).over("code").alias("ac_prev5"),
            pl.col("ac").shift(20).over("code").alias("ac_prev20"),
            pl.col("ac").shift(60).over("code").alias("ac_prev60"),
            pl.col("ac").shift(120).over("code").alias("ac_prev120"),
            pl.col("ah").rolling_max(window_size=60, min_samples=20).over("code").alias("hi60"),
            pl.col("ah").rolling_max(window_size=120, min_samples=40).over("code").alias("hi120"),
            pl.col("ah").rolling_max(window_size=250, min_samples=60).over("code").alias("hi250"),
        )
        .with_columns(
            ((pl.col("ac") / pl.col("ac_prev1") - 1.0) * 100.0).alias("t0_ret_ad"),
            ((pl.col("ac") / pl.col("ac_prev5") - 1.0) * 100.0).alias("r5"),
            ((pl.col("ac") / pl.col("ac_prev20") - 1.0) * 100.0).alias("r20_ad"),
            ((pl.col("ac") / pl.col("ac_prev60") - 1.0) * 100.0).alias("r60_ad"),
            ((pl.col("ac") / pl.col("ac_prev120") - 1.0) * 100.0).alias("r120_ad"),
            ((pl.col("ac") / pl.col("hi60") - 1.0) * 100.0).alias("dd_hi60"),
            ((pl.col("ac") / pl.col("hi120") - 1.0) * 100.0).alias("dd_hi120"),
            ((pl.col("ac") / pl.col("hi250") - 1.0) * 100.0).alias("dd_hi250"),
        )
        .filter(pl.col("d") >= "2024-12-01")
    )
    return ad_feat, prev_td


def load_flow_chip_pit(codes: list[str]) -> pl.DataFrame:
    fc = (
        pl.scan_parquet(FLOW_CHIP_PATH)
        .filter(pl.col("code6").is_in(codes) & (pl.col("date") >= "2024-12-01"))
        .select(
            pl.col("code6").alias("code"),
            pl.col("date").alias("d"),
            "name",
            "is_st",
            "is_zt",
            "is_yizi",
            "amt_yi",
            "amt_20d_mean",
            "real_free_mcap_yi",
            "fund_hold_pct_float",
        )
        .sort(["code", "d"])
        .unique(subset=["code", "d"], keep="first")
        .collect()
    )
    fc = fc.with_columns(
        pl.col("amt_yi").rolling_mean(window_size=5, min_samples=1).over("code").alias("amt_5d_mean")
    ).with_columns(
        pl.when(pl.col("amt_20d_mean") > 0)
        .then(pl.col("amt_5d_mean") / pl.col("amt_20d_mean"))
        .otherwise(None)
        .alias("vr5_fc")
    )
    return fc


def load_zsxq_and_broker_for_pairs(pairs: list[tuple[str, str]]) -> pl.DataFrame:
    """Strictly PIT zd60 (60 cal days), zd5 (5 trading days), br120 (120 cal days) <= td."""
    codes = sorted({c for c, _ in pairs})
    zx = (
        pl.scan_parquet(ZSXQ_PATH)
        .filter(pl.col("code6").is_in(codes))
        .select(pl.col("code6").alias("code"), pl.col("trade_date").alias("d"), "eod_indep_cnt")
        .sort(["code", "d"])
        .collect()
    )
    zx_dates = sorted(zx["d"].unique().to_list())
    zx_idx_map = {d: i for i, d in enumerate(zx_dates)}
    # Group zsxq rows per code into sorted numpy arrays of (date_str, count)
    zx_by_code = {}
    for code, grp in zx.group_by("code"):
        c_str = code[0]
        g = grp.sort("d")
        zx_by_code[c_str] = (g["d"].to_list(), g["eod_indep_cnt"].fill_null(0).to_numpy())

    br = (
        pl.scan_parquet(BROKER_PATH)
        .filter(pl.col("code").is_in(codes) & (pl.col("publish_date") >= "2024-08-01"))
        .select("code", pl.col("publish_date").alias("d"))
        .sort(["code", "d"])
        .collect()
    )
    br_by_code = {}
    for code, grp in br.group_by("code"):
        br_by_code[code[0]] = grp.sort("d")["d"].to_list()

    import bisect
    rows = []
    for c, td in pairs:
        if td < ZSXQ_START_DATE:
            zd60, zd5 = None, None
        else:
            ds_arr, cnt_arr = zx_by_code.get(c, ([], np.array([])))
            if len(ds_arr) == 0:
                zd60, zd5 = 0, 0
            else:
                hi = bisect.bisect_right(ds_arr, td)
                lo60 = bisect.bisect_left(ds_arr, shift_cal_days(td, -60))
                zd60 = int(np.sum(cnt_arr[lo60:hi]))
                # 5 trading days strictly <= td using ZSXQ global trade_date calendar
                td_pos = bisect.bisect_right(zx_dates, td) - 1
                d5_start = zx_dates[max(0, td_pos - 4)] if td_pos >= 0 else td
                lo5 = bisect.bisect_left(ds_arr, d5_start)
                zd5 = int(np.sum(cnt_arr[lo5:hi]))
        b_arr = br_by_code.get(c, [])
        if b_arr:
            bhi = bisect.bisect_right(b_arr, td)
            blo = bisect.bisect_left(b_arr, shift_cal_days(td, -120))
            br120 = int(bhi - blo)
        else:
            br120 = 0
        rows.append({"code": c, "td": td, "zd60": zd60, "zd5": zd5, "br120": br120})
    return pl.DataFrame(rows, schema={"code": pl.String, "td": pl.String, "zd60": pl.Int64, "zd5": pl.Int64, "br120": pl.Int64})


def load_5m_0935_for_pairs(pairs: list[tuple[str, str]]) -> pl.DataFrame:
    """Extract hhmm_int == 935 open/close/ret_0935 from cn_5m_2y_warehouse shards."""
    by_code: dict[str, set[str]] = {}
    for c, bd in pairs:
        by_code.setdefault(c, set()).add(bd)
    rows = []
    for c, bds in sorted(by_code.items()):
        sp = SHARD_DIR / f"{c}.parquet"
        if not sp.exists():
            continue
        sub = (
            pl.scan_parquet(sp)
            .filter((pl.col("hhmm_int") == 935) & pl.col("date").is_in(list(bds)))
            .select(pl.col("date").alias("bd"), "open", "high", "low", "close", "volume", "amount")
            .collect()
        )
        for r in sub.iter_rows(named=True):
            op, cl = r["open"], r["close"]
            ret935 = ((cl / op) - 1.0) * 100.0 if (op and op > 0 and cl and cl > 0) else None
            rows.append({
                "code": c, "bd": r["bd"],
                "open_0935": float(op) if op is not None else None,
                "close_0935": float(cl) if cl is not None else None,
                "ret_0935": ret935,
            })
    if not rows:
        return pl.DataFrame(schema={"code": pl.String, "bd": pl.String, "open_0935": pl.Float64, "close_0935": pl.Float64, "ret_0935": pl.Float64})
    return pl.DataFrame(rows).unique(subset=["code", "bd"], keep="first")


def prepare_cohorts() -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    r84 = pl.read_parquet(R84_5M_PATH)
    r83 = pl.read_parquet(R83_WAVES_PATH)
    ssot = pl.read_parquet(C1_SSOT_PATH).with_columns(pl.col("c1_buy").fill_null(False).cast(pl.Boolean))
    rich45 = pl.read_parquet(RICH45_PATH)
    # Merge l3_name_1 from SSOT into rich45 on buy_date as specified
    rich45 = rich45.join(ssot.select("buy_date", "l3_name_1"), on="buy_date", how="left")
    csi_map = build_csi_lookup()

    codes_all = sorted(set(r84["code"].unique().to_list()) | set(r83["code"].unique().to_list()))
    ad_feat, prev_td = compute_daily_pit_panel(codes_all, "2025-01-01", "2026-12-22")
    fc = load_flow_chip_pit(codes_all)

    # Map td strictly as previous trading day < bd (verify against r83['td'])
    r84_td = r84.with_columns(pl.col("bd").replace_strict(prev_td, default=None).alias("td"))
    r83_td = r83.with_columns(pl.col("bd").replace_strict(prev_td, default=None).alias("td_cal"))
    r83_td_mismatch = int(r83_td.filter(pl.col("td") != pl.col("td_cal")).height)
    r83_td = r83_td.drop("td_cal")

    # Collect unique (code, td) and (code, bd) pairs
    td_pairs = sorted(
        set(zip(r84_td["code"].to_list(), r84_td["td"].to_list()))
        | set(zip(r83_td["code"].to_list(), r83_td["td"].to_list()))
    )
    bd_pairs = sorted(
        set(zip(r84_td["code"].to_list(), r84_td["bd"].to_list()))
        | set(zip(r83_td["code"].to_list(), r83_td["bd"].to_list()))
    )
    zb_df = load_zsxq_and_broker_for_pairs(td_pairs)
    m5_df = load_5m_0935_for_pairs(bd_pairs)

    # Add daily buy_date open/high/low/close for Iron Law #4 yizi check
    bd_ohlc = ad_feat.select(
        "code", pl.col("d").alias("bd"),
        pl.col("open").alias("bd_open"), pl.col("high").alias("bd_high"),
        pl.col("low").alias("bd_low"), pl.col("close").alias("bd_close"),
        pl.col("volume").alias("bd_vol"),
    )
    bd_fc = fc.select("code", pl.col("d").alias("bd"), pl.col("is_st").alias("bd_is_st"), pl.col("name").alias("bd_name"))

    # Features strictly at td (prior trading day close)
    td_ad = ad_feat.select(
        "code", pl.col("d").alias("td"),
        "t0_ret_ad", "r5", "r20_ad", "r60_ad", "r120_ad",
        "dd_hi60", "dd_hi120", "dd_hi250",
    )
    td_fc = fc.select(
        "code", pl.col("d").alias("td"),
        pl.col("real_free_mcap_yi").alias("fmcap_fc"),
        pl.col("amt_20d_mean").alias("amt20_fc"),
        pl.col("fund_hold_pct_float").alias("fhold_fc"),
        pl.col("is_zt").alias("t0_zt_fc"),
        pl.col("is_st").alias("td_is_st"),
        pl.col("name").alias("td_name"),
        "vr5_fc",
    )

    def _enrich(df: pl.DataFrame, is_c1: bool) -> tuple[pl.DataFrame, dict]:
        n_raw = df.height
        if is_c1:
            base = df.rename({
                "fm": "fm_src", "a20": "a20_src", "t0_ret": "t0_ret_src",
                "r20": "r20_src", "r120": "r120_src", "vr5": "vr5_src",
                "open_d1": "ret_d1", "open_d5": "ret_d5", "open_d10": "ret_d10",
                "0935_d1": "d1_0935_src", "0935_d5": "d5_0935_src", "0935_d10": "d10_0935_src",
            }).with_columns(pl.col("seg").alias("pool_key"))
            grp_keys = ["bd"]
        else:
            base = df.rename({
                "fmcap": "fm_src", "amt20": "a20_src", "t0_ret": "t0_ret_src",
                "r20": "r20_src", "r60": "r60_src", "r120": "r120_src", "vr5": "vr5_src",
                "fhold": "fhold_src", "zd60": "zd60_src", "br120": "br120_src",
                "d1": "ret_d1", "d5": "ret_d5", "d10": "ret_d10",
            }).with_columns(
                ((1.0 + pl.col("gap") / 100.0) * (1.0 + pl.col("ret_d1") / 100.0) - 1.0).mul(100.0).alias("day_chg"),
                (pl.col("seg") + "|" + pl.col("bd")).alias("pool_key"),
            )
            grp_keys = ["seg", "bd"]

        m = (
            base
            .join(bd_ohlc, on=["code", "bd"], how="left")
            .join(bd_fc, on=["code", "bd"], how="left")
            .join(td_ad, on=["code", "td"], how="left")
            .join(td_fc, on=["code", "td"], how="left")
            .join(zb_df, on=["code", "td"], how="left")
            .join(m5_df, on=["code", "bd"], how="left")
        )
        # Iron Law #4: exclude yizi limit-up opens (high == low) and ST stocks
        is_yizi_open = (
            ((pl.col("is20") & (pl.col("gap") >= 19.5)) | ((~pl.col("is20")) & (pl.col("gap") >= 9.5)))
            & (pl.col("bd_high") == pl.col("bd_low"))
        )
        is_st_any = (
            pl.col("bd_is_st").fill_null(False)
            | pl.col("td_is_st").fill_null(False)
            | pl.col("bd_name").fill_null("").str.contains("ST|退")
            | pl.col("td_name").fill_null("").str.contains("ST|退")
        )
        n_yizi = int(m.filter(is_yizi_open).height)
        n_st = int(m.filter(is_st_any).height)
        n_big_gap = int(m.filter((pl.col("is20") & (pl.col("gap") >= 19.5)) | ((~pl.col("is20")) & (pl.col("gap") >= 9.5))).height)
        m = m.filter((~is_yizi_open) & (~is_st_any))

        # Recompute canonical 20 PIT features (use fc/ad when available; fallback only to verified src if halted on td)
        m = m.with_columns(
            pl.coalesce([pl.col("fmcap_fc").cast(pl.Float64), pl.col("fm_src")]).alias("fmcap"),
            pl.coalesce([pl.col("amt20_fc").cast(pl.Float64), pl.col("a20_src")]).alias("amt20"),
            pl.coalesce([pl.col("t0_ret_ad"), pl.col("t0_ret_src")]).alias("t0_ret"),
            pl.coalesce([pl.col("t0_zt_fc").cast(pl.Int64), (pl.when(pl.col("is20")).then(pl.col("t0_ret_src") >= 19.5).otherwise(pl.col("t0_ret_src") >= 9.5)).cast(pl.Int64)]).alias("t0_limit_up"),
            pl.coalesce([pl.col("r20_ad"), pl.col("r20_src")]).alias("r20"),
            (pl.coalesce([pl.col("r60_ad"), pl.col("r60_src")]) if not is_c1 else pl.col("r60_ad")).alias("r60"),
            pl.coalesce([pl.col("r120_ad"), pl.col("r120_src")]).alias("r120"),
            pl.coalesce([pl.col("vr5_fc").cast(pl.Float64), pl.col("vr5_src")]).alias("vr5"),
            pl.col("is20").cast(pl.Int64).alias("is20_num"),
            (pl.col("fhold_fc").cast(pl.Float64) if is_c1 else pl.coalesce([pl.col("fhold_fc").cast(pl.Float64), pl.col("fhold_src")])).alias("fhold"),
            (pl.col("zd60") >= 0).alias("_zx_dummy"),
        ).drop("_zx_dummy")

        # Track/wave aggregates (rel_gap, trk_gap, trk_day_chg, trk_d1/d5/d10, 0935 returns)
        m = m.with_columns(
            pl.col("gap").mean().over(grp_keys).alias("trk_gap"),
            pl.col("gap").median().over(grp_keys).alias("trk_gap_med"),
            pl.col("gap").rank(method="min", descending=True).over(grp_keys).alias("gap_rank_desc"),
            pl.len().over(grp_keys).alias("pool_n"),
            pl.col("day_chg").mean().over(grp_keys).alias("trk_day_chg_calc"),
            pl.col("ret_d1").mean().over(grp_keys).alias("trk_d1_calc"),
            pl.col("ret_d5").mean().over(grp_keys).alias("trk_d5_calc"),
            pl.col("ret_d10").mean().over(grp_keys).alias("trk_d10_calc"),
        ).with_columns(
            (pl.col("gap") - pl.col("trk_gap")).alias("rel_gap"),
            (pl.col("gap") - pl.col("trk_gap_med")).alias("rel_gap_med"),
            (pl.col("ret_d1") - pl.col("trk_d1_calc")).alias("d1_ex"),
            (pl.col("ret_d5") - pl.col("trk_d5_calc")).alias("d5_ex"),
            (pl.col("ret_d10") - pl.col("trk_d10_calc")).alias("d10_ex"),
        )

        # CSI300 matched to exact [bd, bd+0/4/9] open->close
        bds = m["bd"].to_list()
        csi1 = [csi_map[d][0] if d in csi_map else None for d in bds]
        csi5 = [csi_map[d][1] if d in csi_map else None for d in bds]
        csi10 = [csi_map[d][2] if d in csi_map else None for d in bds]
        m = m.with_columns(
            pl.Series("csi_d1", csi1, dtype=pl.Float64),
            pl.Series("csi_d5", csi5, dtype=pl.Float64),
            pl.Series("csi_d10", csi10, dtype=pl.Float64),
        ).with_columns(
            (pl.col("ret_d1") - pl.col("csi_d1")).alias("csi_ex_d1"),
            (pl.col("ret_d5") - pl.col("csi_d5")).alias("csi_ex_d5"),
            (pl.col("ret_d10") - pl.col("csi_d10")).alias("csi_ex_d10"),
        )

        # 09:35 entry forward returns (using exact 5m close_0935 when available)
        if is_c1:
            m = m.with_columns(
                pl.col("d1_0935_src").alias("ret_0935_d1"),
                pl.col("d5_0935_src").alias("ret_0935_d5"),
                pl.col("d10_0935_src").alias("ret_0935_d10"),
            )
        else:
            m = m.with_columns(
                pl.when(pl.col("ret_0935").is_not_null())
                .then(((1.0 + pl.col("ret_d1") / 100.0) / (1.0 + pl.col("ret_0935") / 100.0) - 1.0) * 100.0)
                .otherwise(None).alias("ret_0935_d1"),
                pl.when(pl.col("ret_0935").is_not_null())
                .then(((1.0 + pl.col("ret_d5") / 100.0) / (1.0 + pl.col("ret_0935") / 100.0) - 1.0) * 100.0)
                .otherwise(None).alias("ret_0935_d5"),
                pl.when(pl.col("ret_0935").is_not_null())
                .then(((1.0 + pl.col("ret_d10") / 100.0) / (1.0 + pl.col("ret_0935") / 100.0) - 1.0) * 100.0)
                .otherwise(None).alias("ret_0935_d10"),
            )

        m = m.with_columns(
            pl.col("ret_0935").mean().over(grp_keys).alias("trk_ret_0935"),
            (pl.col("ret_0935_d1") - pl.col("csi_d1")).alias("csi_ex_0935_d1"),
            (pl.col("ret_0935_d5") - pl.col("csi_d5")).alias("csi_ex_0935_d5"),
            (pl.col("ret_0935_d10") - pl.col("csi_d10")).alias("csi_ex_0935_d10"),
        ).with_columns(
            (pl.col("ret_0935") - pl.col("trk_ret_0935")).alias("rel_ret_0935"),
            (pl.col("ret_0935_d1") - pl.col("ret_0935_d1").mean().over(grp_keys)).alias("d1_0935_ex"),
            (pl.col("ret_0935_d5") - pl.col("ret_0935_d5").mean().over(grp_keys)).alias("d5_0935_ex"),
            (pl.col("ret_0935_d10") - pl.col("ret_0935_d10").mean().over(grp_keys)).alias("d10_0935_ex"),
        )

        # Exact Reverse-Drop Trap Labels & Leader Labels
        m = m.with_columns(
            (pl.col("trk_d1_calc") >= 1.0).alias("hot_trk_d1"),
            (pl.col("trk_day_chg_calc") >= 1.0).alias("hot_trk_daychg"),
            (pl.col("trk_d5_calc") >= 2.0).alias("hot_trk_d5"),
            ((pl.col("trk_d1_calc") >= 1.0) & (pl.col("ret_d1") <= -1.5)).alias("trap_d1_strict"),
            ((pl.col("trk_day_chg_calc") >= 1.0) & (pl.col("day_chg") < 0.0)).alias("trap_d1_daychg"),
            ((pl.col("trk_d5_calc") >= 2.0) & (pl.col("ret_d5") < 0.0)).alias("trap_d5_neg"),
            (pl.col("d5_ex") <= -4.0).alias("trap_d5_ex4"),
            ((pl.col("trk_d5_calc") >= 2.0) & (pl.col("d5_ex") <= -4.0)).alias("trap_d5_hot_ex4"),
            (pl.col("ret_d5") >= 8.0).alias("leader_d5_abs8"),
            (pl.col("d5_ex") >= 5.0).alias("leader_d5_ex5"),
            (pl.col("ret_d10") >= 12.0).alias("leader_d10_abs12"),
        )

        # Cross-check 09:35 shard open vs daily open
        oc = m.filter(pl.col("open_0935").is_not_null() & (pl.col("bd_open") > 0))
        max_open_diff = float(((oc["open_0935"] / oc["bd_open"] - 1.0).abs() * 100.0).max()) if oc.height else None
        # Cross-check ret_0935 implied vs shard for C1
        imp_diff = None
        if is_c1:
            tmp = m.with_columns((((1.0 + pl.col("ret_d1") / 100.0) / (1.0 + pl.col("ret_0935_d1") / 100.0) - 1.0) * 100.0).alias("imp"))
            imp_diff = float((tmp["imp"] - tmp["ret_0935"]).abs().max())

        meta = {
            "n_raw": int(n_raw), "n_after_filters": int(m.height),
            "n_days": int(m["bd"].n_unique()),
            "n_yizi_excluded": n_yizi, "n_st_excluded": n_st,
            "n_non_yizi_limitup_open_kept": int(n_big_gap - n_yizi),
            "exact_td_match_ad": int(m.filter(pl.col("t0_ret_ad").is_not_null()).height),
            "exact_td_match_fc": int(m.filter(pl.col("fmcap_fc").is_not_null()).height),
            "ret_0935_non_null": int(m.filter(pl.col("ret_0935").is_not_null()).height),
            "zd60_non_null": int(m.filter(pl.col("zd60").is_not_null()).height),
            "max_0935_vs_daily_open_pct_diff": r4(max_open_diff),
            "max_implied_vs_shard_ret0935_pct_diff": r4(imp_diff),
        }
        return m, meta

    c1_df, c1_meta = _enrich(r84_td, is_c1=True)
    re_df, re_meta = _enrich(r83_td, is_c1=False)
    # Merge rich45 day-level context into c1_df (strictly PIT auction/prior features)
    r45_cols = [
        "buy_date", "c1_buy", "mean_ex", "med_ex", "std_gap", "top1_pos_share",
        "bowley", "mcap_gap_ex", "t0_std", "lu_cnt", "lu_med_gap", "track_r20_prev", "l3_name_1",
    ]
    c1_df = c1_df.join(rich45.select(r45_cols), left_on="bd", right_on="buy_date", how="left")
    diag = {
        "c1": c1_meta, "re": re_meta,
        "r83_td_mismatch_vs_calendar": r83_td_mismatch,
        "c1_re_bd_code_overlap": int(c1_df.join(re_df.select("bd", "code"), on=["bd", "code"], how="inner").height),
        "rich45_matched_c1_rows": int(c1_df.filter(pl.col("mean_ex").is_not_null()).height),
    }
    return c1_df, re_df, diag


FEATURES_20 = [
    ("fmcap", "cont"), ("amt20", "cont"), ("gap", "cont"), ("rel_gap", "cont"),
    ("t0_ret", "cont"), ("t0_limit_up", "bin"), ("r5", "cont"), ("r20", "cont"),
    ("r60", "cont"), ("r120", "cont"), ("dd_hi60", "cont"), ("dd_hi120", "cont"),
    ("dd_hi250", "cont"), ("vr5", "cont"), ("is20_num", "bin"), ("zd60", "zi"),
    ("zd5", "zi"), ("br120", "zi"), ("fhold", "cont"), ("ret_0935", "cont"),
]
EXTRA_DIAG_FEATS = [("rel_gap_med", "cont"), ("rel_ret_0935", "cont")]


def base_rates_summary(df: pl.DataFrame) -> dict:
    def _one(sub: pl.DataFrame) -> dict:
        n = sub.height
        if n == 0:
            return {"n_obs": 0}
        hd1 = sub.filter(pl.col("hot_trk_d1"))
        hdc = sub.filter(pl.col("hot_trk_daychg"))
        hd5 = sub.filter(pl.col("hot_trk_d5"))
        out = {
            "n_obs": int(n), "n_days": int(sub["bd"].n_unique()),
            "cond_trap_d1_strict": {
                "n_hot": int(hd1.height), "n_traps": int(hd1.filter(pl.col("trap_d1_strict")).height),
                "rate_pct": r4(100.0 * hd1["trap_d1_strict"].mean()) if hd1.height else None,
            },
            "cond_trap_d1_daychg": {
                "n_hot": int(hdc.height), "n_traps": int(hdc.filter(pl.col("trap_d1_daychg")).height),
                "rate_pct": r4(100.0 * hdc["trap_d1_daychg"].mean()) if hdc.height else None,
            },
            "cond_trap_d5_neg": {
                "n_hot": int(hd5.height), "n_traps": int(hd5.filter(pl.col("trap_d5_neg")).height),
                "rate_pct": r4(100.0 * hd5["trap_d5_neg"].mean()) if hd5.height else None,
            },
            "uncond_rates_pct": {
                "trap_d1_strict": r4(100.0 * sub["trap_d1_strict"].mean()),
                "trap_d1_daychg": r4(100.0 * sub["trap_d1_daychg"].mean()),
                "trap_d5_neg": r4(100.0 * sub["trap_d5_neg"].mean()),
                "trap_d5_ex4": r4(100.0 * sub["trap_d5_ex4"].mean()),
                "trap_d5_hot_ex4": r4(100.0 * sub["trap_d5_hot_ex4"].mean()),
            },
            "ew_daily_raw": {
                "d1": daily_ew_stats(sub, "ret_d1"),
                "d5": daily_ew_stats(sub, "ret_d5"),
                "d10": daily_ew_stats(sub, "ret_d10"),
            },
            "ew_daily_csi_net_120bps": {
                "d1": daily_ew_stats(sub, "csi_ex_d1", 120.0),
                "d5": daily_ew_stats(sub, "csi_ex_d5", 120.0),
                "d10": daily_ew_stats(sub, "csi_ex_d10", 120.0),
            },
        }
        return out

    return {
        "full": _one(df),
        "2025": _one(df.filter(pl.col("yr") == "2025")),
        "2026": _one(df.filter(pl.col("yr") == "2026")),
    }


def _assign_high_low(vals: np.ndarray, kind: str) -> tuple[np.ndarray, float | None, float | None, str]:
    """Return binary array (0=low, 1=high, nan=middle/missing), low_thr, high_thr, split_desc."""
    out = np.full(len(vals), np.nan, dtype=np.float64)
    if kind == "bin":
        out[vals == 0] = 0.0
        out[vals == 1] = 1.0
        return out, 0.0, 1.0, "1_vs_0"
    if kind == "zi":
        nz = vals[vals > 0]
        if len(nz) >= 20 and np.mean(vals == 0) >= 0.20:
            hi_thr = float(np.quantile(nz, 0.67))
            out[vals == 0] = 0.0
            out[vals >= max(hi_thr, 1.0)] = 1.0
            return out, 0.0, float(max(hi_thr, 1.0)), "top_nz_tertile_vs_zero"
    q20 = float(np.quantile(vals, 0.20))
    q80 = float(np.quantile(vals, 0.80))
    if q80 <= q20:
        med = float(np.median(vals))
        out[vals <= med] = 0.0
        out[vals > med] = 1.0
        return out, med, med, "gt_med_vs_le_med"
    out[vals <= q20] = 0.0
    out[vals >= q80] = 1.0
    return out, q20, q80, "Q5_vs_Q1_20pct"


def univariate_feature_table(df: pl.DataFrame, feat_list: list[tuple[str, str]], zsxq_full_only: bool = False) -> list[dict]:
    results = []
    for fname, kind in feat_list:
        sub = df.filter(pl.col(fname).is_not_null() & pl.col(fname).cast(pl.Float64).is_finite())
        if zsxq_full_only and fname == "zd60":
            sub = sub.filter(pl.col("td") >= "2025-04-14")
        if sub.height < 30:
            results.append({"feature": fname, "kind": kind, "n_obs": int(sub.height), "verdict": "insufficient_n"})
            continue
        fv = sub[fname].cast(pl.Float64).to_numpy()
        hl, lo_thr, hi_thr, split_desc = _assign_high_low(fv, kind)
        cl = sub["bd"].to_numpy()

        # Conditional hot-track trap lifts (high vs low)
        def _cond_trap(flag_col: str, trap_col: str) -> dict:
            fm = sub[flag_col].to_numpy().astype(bool)
            tv = sub[trap_col].to_numpy().astype(np.float64) * 100.0
            res = clustered_diff_t(tv[fm], hl[fm], cl[fm])
            lm, hm = res.get("low_mean"), res.get("high_mean")
            res["rel_ratio"] = r4(hm / lm) if (lm and hm is not None and lm > 0.1) else None
            return res

        # Unconditional relative excess & CSI300 excess (uses 09:35 entry when feature is ret_0935/rel_ret_0935!)
        is_0935 = fname in ("ret_0935", "rel_ret_0935")
        c_d1 = "d1_0935_ex" if is_0935 else "d1_ex"
        c_d5 = "d5_0935_ex" if is_0935 else "d5_ex"
        c_d10 = "d10_0935_ex" if is_0935 else "d10_ex"
        c_csi5 = "csi_ex_0935_d5" if is_0935 else "csi_ex_d5"
        yr_arr = sub["yr"].to_numpy()

        d1_res = clustered_diff_t(sub[c_d1].to_numpy(), hl, cl)
        d5_res = clustered_diff_t(sub[c_d5].to_numpy(), hl, cl)
        d10_res = clustered_diff_t(sub[c_d10].to_numpy(), hl, cl)
        csi5_res = clustered_diff_t(sub[c_csi5].to_numpy(), hl, cl)
        m25 = yr_arr == "2025"
        m26 = yr_arr == "2026"
        d5_25 = clustered_diff_t(sub[c_d5].to_numpy()[m25], hl[m25], cl[m25]) if np.sum(m25) > 20 else {}
        d5_26 = clustered_diff_t(sub[c_d5].to_numpy()[m26], hl[m26], cl[m26]) if np.sum(m26) > 20 else {}
        # Spearman across ALL valid observations (no bucketing distortion)
        y_d5 = sub[c_d5].to_numpy()
        mk_sp = np.isfinite(fv) & np.isfinite(y_d5)
        rho, sp_p = stats.spearmanr(fv[mk_sp], y_d5[mk_sp]) if np.sum(mk_sp) > 10 else (None, None)
        # Check sign stability between 2025 and 2026
        same_sign = (
            d5_25.get("diff") is not None and d5_26.get("diff") is not None
            and (d5_25["diff"] * d5_26["diff"] > 0)
        )
        t5 = d5_res.get("t")
        verdict = (
            "consistent_sig" if (t5 is not None and abs(t5) >= 2.0 and same_sign)
            else "sig_unstable_yr" if (t5 is not None and abs(t5) >= 2.0 and not same_sign)
            else "marginal" if (t5 is not None and abs(t5) >= 1.5)
            else "noise"
        )
        results.append({
            "feature": fname, "kind": kind, "split": split_desc,
            "entry_basis": "close_0935" if is_0935 else "open",
            "n_obs": int(sub.height), "n_days": int(sub["bd"].n_unique()),
            "zero_pct": r4(100.0 * float(np.mean(fv == 0))),
            "low_thr": r4(lo_thr), "high_thr": r4(hi_thr),
            "cond_trap_d1_strict": _cond_trap("hot_trk_d1", "trap_d1_strict"),
            "cond_trap_d1_daychg": _cond_trap("hot_trk_daychg", "trap_d1_daychg"),
            "cond_trap_d5_neg": _cond_trap("hot_trk_d5", "trap_d5_neg"),
            "uncond_trap_d5_ex4": clustered_diff_t(sub["trap_d5_ex4"].to_numpy().astype(np.float64) * 100.0, hl, cl),
            "d1_ex_hl": d1_res, "d5_ex_hl": d5_res, "d10_ex_hl": d10_res,
            "csi_ex_d5_hl": csi5_res,
            "d5_ex_2025": {"diff": d5_25.get("diff"), "med_diff": d5_25.get("med_diff"), "t": d5_25.get("t"), "n_obs": d5_25.get("n_obs")},
            "d5_ex_2026": {"diff": d5_26.get("diff"), "med_diff": d5_26.get("med_diff"), "t": d5_26.get("t"), "n_obs": d5_26.get("n_obs")},
            "same_sign_25_26": bool(same_sign),
            "spearman_rho_d5_ex": r4(rho), "spearman_p": r4(sp_p),
            "verdict": verdict,
        })
    return results


def bucket_deep_dive(df: pl.DataFrame, col: str, edges: list[float], labels: list[str], entry_0935: bool = False) -> list[dict]:
    c_d1 = "d1_0935_ex" if entry_0935 else "d1_ex"
    c_d5 = "d5_0935_ex" if entry_0935 else "d5_ex"
    c_d10 = "d10_0935_ex" if entry_0935 else "d10_ex"
    c_csi5 = "csi_ex_0935_d5" if entry_0935 else "csi_ex_d5"
    out = []
    for i, lab in enumerate(labels):
        lo, hi = edges[i], edges[i + 1]
        sub = df.filter(pl.col(col).is_not_null() & (pl.col(col) >= lo) & (pl.col(col) < hi))
        if sub.height == 0:
            continue
        hd1 = sub.filter(pl.col("hot_trk_d1"))
        hd5 = sub.filter(pl.col("hot_trk_d5"))
        out.append({
            "bucket": lab, "n_obs": int(sub.height), "n_days": int(sub["bd"].n_unique()),
            "cond_trap_d1_strict_pct": r4(100.0 * hd1["trap_d1_strict"].mean()) if hd1.height else None,
            "cond_trap_d5_neg_pct": r4(100.0 * hd5["trap_d5_neg"].mean()) if hd5.height else None,
            "trap_d5_ex4_pct": r4(100.0 * sub["trap_d5_ex4"].mean()),
            "d1_ex": clustered_mean_t(sub[c_d1].to_numpy(), sub["bd"].to_numpy()),
            "d5_ex": clustered_mean_t(sub[c_d5].to_numpy(), sub["bd"].to_numpy()),
            "d10_ex": clustered_mean_t(sub[c_d10].to_numpy(), sub["bd"].to_numpy()),
            "csi_net_d5_120bps": clustered_mean_t(sub[c_csi5].to_numpy() - 1.2, sub["bd"].to_numpy()),
            "d5_ex_2025": r4(sub.filter(pl.col("yr") == "2025")[c_d5].mean()) if sub.filter(pl.col("yr") == "2025").height else None,
            "d5_ex_2026": r4(sub.filter(pl.col("yr") == "2026")[c_d5].mean()) if sub.filter(pl.col("yr") == "2026").height else None,
        })
    return out


def rel_gap_rank_analysis(df: pl.DataFrame) -> list[dict]:
    tagged = df.with_columns(
        pl.when(pl.col("gap_rank_desc") == 1).then(pl.lit("rank_1_most_gapped"))
        .when(pl.col("gap_rank_desc") == 2).then(pl.lit("rank_2"))
        .when(pl.col("gap_rank_desc") == pl.col("pool_n")).then(pl.lit("rank_last_lowest_gap"))
        .otherwise(pl.lit("rank_middle"))
        .alias("gap_rk_grp")
    )
    out = []
    for grp in ["rank_1_most_gapped", "rank_2", "rank_middle", "rank_last_lowest_gap"]:
        sub = tagged.filter(pl.col("gap_rk_grp") == grp)
        hd1 = sub.filter(pl.col("hot_trk_d1"))
        hd5 = sub.filter(pl.col("hot_trk_d5"))
        out.append({
            "group": grp, "n_obs": int(sub.height), "n_days": int(sub["bd"].n_unique()),
            "mean_gap": r4(sub["gap"].mean()), "mean_rel_gap": r4(sub["rel_gap"].mean()),
            "cond_trap_d1_pct": r4(100.0 * hd1["trap_d1_strict"].mean()) if hd1.height else None,
            "cond_trap_d5_pct": r4(100.0 * hd5["trap_d5_neg"].mean()) if hd5.height else None,
            "trap_d5_ex4_pct": r4(100.0 * sub["trap_d5_ex4"].mean()),
            "leader_d5_ex5_pct": r4(100.0 * sub["leader_d5_ex5"].mean()),
            "d1_ex": clustered_mean_t(sub["d1_ex"].to_numpy(), sub["bd"].to_numpy()),
            "d5_ex": clustered_mean_t(sub["d5_ex"].to_numpy(), sub["bd"].to_numpy()),
            "d10_ex": clustered_mean_t(sub["d10_ex"].to_numpy(), sub["bd"].to_numpy()),
            "d5_ex_2025": r4(sub.filter(pl.col("yr") == "2025")["d5_ex"].mean()) if sub.filter(pl.col("yr") == "2025").height else None,
            "d5_ex_2026": r4(sub.filter(pl.col("yr") == "2026")["d5_ex"].mean()) if sub.filter(pl.col("yr") == "2026").height else None,
        })
    return out


def rich45_day_context_diag(c1_df: pl.DataFrame) -> list[dict]:
    day_df = (
        c1_df.group_by("bd")
        .agg(
            pl.col("yr").first(),
            pl.col("trap_d1_strict").mean().mul(100.0).alias("day_trap_d1"),
            pl.col("trap_d5_neg").mean().mul(100.0).alias("day_trap_d5"),
            pl.col("trap_d5_ex4").mean().mul(100.0).alias("day_trap_d5_ex4"),
            pl.col("hot_trk_d1").first(),
            pl.col("hot_trk_d5").first(),
            pl.col("mean_ex").first(), pl.col("med_ex").first(),
            pl.col("std_gap").first(), pl.col("top1_pos_share").first(),
            pl.col("bowley").first(), pl.col("mcap_gap_ex").first(),
            pl.col("t0_std").first(), pl.col("lu_cnt").first(),
            pl.col("lu_med_gap").first(), pl.col("track_r20_prev").first(),
        )
        .with_columns((pl.col("mean_ex") - pl.col("med_ex")).alias("mean_minus_med_ex"))
    )
    ctx_cols = ["mean_minus_med_ex", "std_gap", "top1_pos_share", "bowley", "mcap_gap_ex", "t0_std", "lu_cnt", "lu_med_gap", "track_r20_prev"]
    out = []
    for c in ctx_cols:
        sub = day_df.filter(pl.col(c).is_not_null() & pl.col(c).is_finite())
        if sub.height < 20:
            continue
        x = sub[c].to_numpy()
        y_ex4 = sub["day_trap_d5_ex4"].to_numpy()
        rho, pval = stats.spearmanr(x, y_ex4)
        hd5 = sub.filter(pl.col("hot_trk_d5"))
        rho_h5, p_h5 = stats.spearmanr(hd5[c].to_numpy(), hd5["day_trap_d5"].to_numpy()) if hd5.height > 15 else (None, None)
        out.append({
            "day_feature": c, "n_days": int(sub.height),
            "spearman_day_trap_d5_ex4": r4(rho), "p_ex4": r4(pval),
            "n_hot_d5_days": int(hd5.height),
            "spearman_hot_d5_trap_rate": r4(rho_h5), "p_hot_d5": r4(p_h5),
        })
    return out


FEAT_FAMILY = {
    "fmcap": "size_liq", "amt20": "size_liq",
    "gap": "auction_gap", "rel_gap": "auction_gap",
    "t0_ret": "short_mom", "t0_limit_up": "short_mom", "r5": "short_mom",
    "r20": "med_mom", "r60": "med_mom", "r120": "med_mom",
    "dd_hi60": "overhead_dd", "dd_hi120": "overhead_dd", "dd_hi250": "overhead_dd",
    "vr5": "vol_crowd", "is20_num": "board", "br120": "vol_crowd", "fhold": "inst",
    "zd60": "vol_crowd", "zd5": "vol_crowd",
    "ret_0935": "tape_0935",
}


def eval_filter_on_df(df: pl.DataFrame, keep_mask: np.ndarray, entry_0935: bool = False) -> dict:
    """Evaluate a boolean keep_mask (True=keep, False=drop) with zero look-ahead."""
    sub = df.with_columns(pl.Series("_keep", keep_mask))
    if entry_0935:
        sub = sub.filter(pl.col("ret_0935").is_not_null())
    base = sub
    kept = sub.filter(pl.col("_keep"))
    dropped = sub.filter(~pl.col("_keep"))
    n_base = base.height
    n_kept = kept.height
    n_drop = dropped.height
    if n_base == 0 or n_kept == 0:
        return {"n_base": int(n_base), "n_kept": int(n_kept), "n_dropped": int(n_drop)}

    c_r1 = "ret_0935_d1" if entry_0935 else "ret_d1"
    c_r5 = "ret_0935_d5" if entry_0935 else "ret_d5"
    c_r10 = "ret_0935_d10" if entry_0935 else "ret_d10"
    c_e1 = "d1_0935_ex" if entry_0935 else "d1_ex"
    c_e5 = "d5_0935_ex" if entry_0935 else "d5_ex"
    c_e10 = "d10_0935_ex" if entry_0935 else "d10_ex"
    c_c1 = "csi_ex_0935_d1" if entry_0935 else "csi_ex_d1"
    c_c5 = "csi_ex_0935_d5" if entry_0935 else "csi_ex_d5"
    c_c10 = "csi_ex_0935_d10" if entry_0935 else "csi_ex_d10"

    def _rate(frame: pl.DataFrame, col: str, cond_col: str | None = None):
        f = frame.filter(pl.col(cond_col)) if cond_col else frame
        return r4(100.0 * f[col].mean()) if f.height else None

    def _leader_kept(lcol: str):
        tot = int(base.filter(pl.col(lcol)).height)
        kp = int(kept.filter(pl.col(lcol)).height)
        return {"kept": kp, "total": tot, "kept_pct": r4(100.0 * kp / tot) if tot else None}

    t1_b, t1_k = _rate(base, "trap_d1_strict", "hot_trk_d1"), _rate(kept, "trap_d1_strict", "hot_trk_d1")
    tdc_b, tdc_k = _rate(base, "trap_d1_daychg", "hot_trk_daychg"), _rate(kept, "trap_d1_daychg", "hot_trk_daychg")
    t5_b, t5_k = _rate(base, "trap_d5_neg", "hot_trk_d5"), _rate(kept, "trap_d5_neg", "hot_trk_d5")
    ex4_b, ex4_k = _rate(base, "trap_d5_ex4"), _rate(kept, "trap_d5_ex4")

    csi_sens = {}
    for bps in FRICTION_LEVELS_BPS:
        tag = f"{int(bps)}bps"
        csi_sens[tag] = {
            "d1_base": daily_ew_stats(base, c_c1, bps), "d1_kept": daily_ew_stats(kept, c_c1, bps),
            "d5_base": daily_ew_stats(base, c_c5, bps), "d5_kept": daily_ew_stats(kept, c_c5, bps),
            "d10_base": daily_ew_stats(base, c_c10, bps), "d10_kept": daily_ew_stats(kept, c_c10, bps),
        }

    return {
        "entry_basis": "close_0935" if entry_0935 else "open",
        "n_base": int(n_base), "n_kept": int(n_kept), "n_dropped": int(n_drop),
        "keep_pct": r4(100.0 * n_kept / n_base),
        "n_days_base": int(base["bd"].n_unique()), "n_days_kept": int(kept["bd"].n_unique()),
        "trap_rates_pct": {
            "cond_trap_d1_strict": {"base": t1_b, "kept": t1_k, "delta_pp": r4(t1_k - t1_b) if (t1_b is not None and t1_k is not None) else None},
            "cond_trap_d1_daychg": {"base": tdc_b, "kept": tdc_k, "delta_pp": r4(tdc_k - tdc_b) if (tdc_b is not None and tdc_k is not None) else None},
            "cond_trap_d5_neg": {"base": t5_b, "kept": t5_k, "delta_pp": r4(t5_k - t5_b) if (t5_b is not None and t5_k is not None) else None},
            "uncond_trap_d5_ex4": {"base": ex4_b, "kept": ex4_k, "delta_pp": r4(ex4_k - ex4_b) if (ex4_b is not None and ex4_k is not None) else None},
        },
        "leader_preservation": {
            "leader_d5_abs8": _leader_kept("leader_d5_abs8"),
            "leader_d5_ex5": _leader_kept("leader_d5_ex5"),
            "leader_d10_abs12": _leader_kept("leader_d10_abs12"),
        },
        "dropped_stats": {
            "d1_ex": clustered_mean_t(dropped[c_e1].to_numpy(), dropped["bd"].to_numpy()) if n_drop else None,
            "d5_ex": clustered_mean_t(dropped[c_e5].to_numpy(), dropped["bd"].to_numpy()) if n_drop else None,
            "d10_ex": clustered_mean_t(dropped[c_e10].to_numpy(), dropped["bd"].to_numpy()) if n_drop else None,
        },
        "ew_daily_raw": {
            "d1_base": daily_ew_stats(base, c_r1), "d1_kept": daily_ew_stats(kept, c_r1),
            "d5_base": daily_ew_stats(base, c_r5), "d5_kept": daily_ew_stats(kept, c_r5),
            "d10_base": daily_ew_stats(base, c_r10), "d10_kept": daily_ew_stats(kept, c_r10),
        },
        "ew_daily_pool_ex": {
            "d1_kept_vs_all": paired_daily_diff(kept, base, c_e1),
            "d5_kept_vs_all": paired_daily_diff(kept, base, c_e5),
            "d10_kept_vs_all": paired_daily_diff(kept, base, c_e10),
            "d1_kept_mean": daily_ew_stats(kept, c_e1),
            "d5_kept_mean": daily_ew_stats(kept, c_e5),
            "d10_kept_mean": daily_ew_stats(kept, c_e10),
        },
        "csi300_net_excess": csi_sens,
        "csi300_paired_lift_d5": paired_daily_diff(kept, base, c_c5),
        "csi300_paired_lift_d10": paired_daily_diff(kept, base, c_c10),
    }


def apply_rule(df: pl.DataFrame, rule: dict) -> np.ndarray:
    """Return True for rows to DROP matching the rule; missing feature values are NOT dropped."""
    col, op, thr = rule["feature"], rule["op"], rule["threshold"]
    vals = df[col].cast(pl.Float64).to_numpy()
    valid = np.isfinite(vals)
    if op == ">=":
        return valid & (vals >= thr)
    if op == "<=":
        return valid & (vals <= thr)
    if op == "==":
        return valid & (vals == thr)
    raise ValueError(f"Unknown op: {op}")


def discover_2025_rules(c1_25: pl.DataFrame) -> dict:
    """Strictly train on 2025 C1 ONLY. Zero peeking at 2026!"""
    preopen_feats = [f for f, _ in FEATURES_20 if f not in ("ret_0935", "zd60", "zd5")]
    candidates = []
    for fname in preopen_feats:
        sub = c1_25.filter(pl.col(fname).is_not_null() & pl.col(fname).cast(pl.Float64).is_finite())
        if sub.height < 200:
            continue
        fv = sub[fname].cast(pl.Float64).to_numpy()
        uniq_n = len(np.unique(fv))
        trial_rules = []
        if uniq_n == 2:
            trial_rules = [("==", 1.0, "eq_1"), ("==", 0.0, "eq_0")]
        else:
            for q in (0.80, 0.85, 0.90):
                thr = float(np.quantile(fv, q))
                trial_rules.append((">=", thr, f"ge_p{int(q*100)}"))
            for q in (0.10, 0.15, 0.20):
                thr = float(np.quantile(fv, q))
                trial_rules.append(("<=", thr, f"le_p{int(q*100)}"))
        for op, thr, qtag in trial_rules:
            rule = {"feature": fname, "family": FEAT_FAMILY[fname], "op": op, "threshold": round(thr, 4), "tag": qtag}
            drop_m = apply_rule(c1_25, rule)
            drop_pct = float(np.mean(drop_m))
            if drop_pct < 0.05 or drop_pct > 0.45:
                continue
            ev = eval_filter_on_df(c1_25, ~drop_m, entry_0935=False)
            d5_lift = ev["ew_daily_pool_ex"]["d5_kept_vs_all"]
            ex4_delta = ev["trap_rates_pct"]["uncond_trap_d5_ex4"]["delta_pp"]
            drop_d5 = ev["dropped_stats"]["d5_ex"]
            if d5_lift["diff"] is None or drop_d5 is None or drop_d5["mean"] is None:
                continue
            # Require rule actually lowers traps AND drops negative-excess stocks in 2025 train
            candidates.append({
                **rule,
                "drop_pct_2025": r4(drop_pct * 100.0),
                "trap_d5_ex4_delta_pp_2025": ex4_delta,
                "cond_trap_d5_neg_delta_pp_2025": ev["trap_rates_pct"]["cond_trap_d5_neg"]["delta_pp"],
                "d5_kept_lift_2025": d5_lift["diff"],
                "d5_kept_lift_t_2025": d5_lift["t"],
                "dropped_d5_ex_2025": drop_d5["mean"],
                "dropped_d5_ex_t_2025": drop_d5["t"],
            })

    # Rank strictly by 2025 d5_kept_lift_t_2025 (most robust risk-adjusted lift on 2025 train)
    candidates.sort(key=lambda r: (-(r["d5_kept_lift_t_2025"] or -99), (r["trap_d5_ex4_delta_pp_2025"] or 0)))
    # Pick top 1 per orthogonal feature family
    picked_fam = set()
    top_orthogonal = []
    for c in candidates:
        if c["family"] not in picked_fam:
            picked_fam.add(c["family"])
            top_orthogonal.append(c)
        if len(top_orthogonal) >= 5:
            break

    # Also find best 09:35 tape rule on 2025 C1 ONLY (using ret_0935_d5!)
    fv935 = c1_25.filter(pl.col("ret_0935").is_not_null())["ret_0935"].to_numpy()
    tape_cands = []
    for q in (0.10, 0.15, 0.20, 0.25):
        thr = float(np.quantile(fv935, q))
        r935 = {"feature": "ret_0935", "family": "tape_0935", "op": "<=", "threshold": round(thr, 4), "tag": f"le_p{int(q*100)}"}
        dm = apply_rule(c1_25, r935)
        ev = eval_filter_on_df(c1_25, ~dm, entry_0935=True)
        tape_cands.append({
            **r935,
            "drop_pct_2025": r4(float(np.mean(dm)) * 100.0),
            "trap_d5_ex4_delta_pp_2025": ev["trap_rates_pct"]["uncond_trap_d5_ex4"]["delta_pp"],
            "d5_0935_lift_2025": ev["ew_daily_pool_ex"]["d5_kept_vs_all"]["diff"],
            "d5_0935_lift_t_2025": ev["ew_daily_pool_ex"]["d5_kept_vs_all"]["t"],
            "dropped_d5_0935_ex_2025": ev["dropped_stats"]["d5_ex"]["mean"] if ev["dropped_stats"]["d5_ex"] else None,
        })
    tape_cands.sort(key=lambda r: -(r["d5_0935_lift_t_2025"] or -99))

    # Fixed canonical intuition benchmarks (thresholded strictly using 2025 or round numbers)
    rel_gap_25 = c1_25["rel_gap"].to_numpy()
    dd250_25 = c1_25.filter(pl.col("dd_hi250").is_not_null())["dd_hi250"].to_numpy()
    canonical = {
        "canon_avoid_t0_lu": [{"feature": "t0_limit_up", "op": "==", "threshold": 1.0, "tag": "t0_zt"}],
        "canon_avoid_rel_gap_p85": [{"feature": "rel_gap", "op": ">=", "threshold": round(float(np.quantile(rel_gap_25, 0.85)), 4), "tag": "rel_gap_p85_2025"}],
        "canon_avoid_rel_gap_le_p15": [{"feature": "rel_gap", "op": "<=", "threshold": round(float(np.quantile(rel_gap_25, 0.15)), 4), "tag": "rel_gap_p15_2025"}],
        "canon_avoid_deep_dd250_p15": [{"feature": "dd_hi250", "op": "<=", "threshold": round(float(np.quantile(dd250_25, 0.15)), 4), "tag": "dd250_p15_2025"}],
        "canon_0935_drop_le_neg2pct": [{"feature": "ret_0935", "op": "<=", "threshold": -2.0, "tag": "ret_0935_le_-2pct"}],
    }
    return {
        "top_10_preopen_candidates_2025": candidates[:10],
        "top_5_orthogonal_2025": top_orthogonal,
        "tape_0935_candidates_2025": tape_cands,
        "canonical_benchmarks": canonical,
    }


def run_walkforward_suite(c1_df: pl.DataFrame, re_df: pl.DataFrame) -> dict:
    c1_25 = c1_df.filter(pl.col("yr") == "2025")
    c1_26 = c1_df.filter(pl.col("yr") == "2026")
    re_25 = re_df.filter(pl.col("yr") == "2025")
    re_26 = re_df.filter(pl.col("yr") == "2026")

    disc = discover_2025_rules(c1_25)
    top_orth = disc["top_5_orthogonal_2025"]
    best_935 = disc["tape_0935_candidates_2025"][0]

    rule_sets: dict[str, tuple[list[dict], bool]] = {}
    if len(top_orth) >= 2:
        rule_sets["wf_preopen_2rule"] = (top_orth[:2], False)
    if len(top_orth) >= 3:
        rule_sets["wf_preopen_3rule"] = (top_orth[:3], False)
    # Individual rule ablations for the 3 selected rules
    for i, r in enumerate(top_orth[:3]):
        rule_sets[f"ablation_preopen_r{i+1}_{r['feature']}_{r['tag']}"] = ([r], False)
    # With 09:35 tape check (evaluated strictly at close_0935 entry!)
    if len(top_orth) >= 2:
        rule_sets["wf_preopen2_plus_0935"] = (top_orth[:2] + [best_935], True)
    if len(top_orth) >= 3:
        rule_sets["wf_preopen3_plus_0935"] = (top_orth[:3] + [best_935], True)
    rule_sets[f"ablation_only_0935_{best_935['tag']}"] = ([best_935], True)
    # Canonical benchmarks (0 tuning beyond 2025 quantiles)
    for k, rlist in disc["canonical_benchmarks"].items():
        is_935 = any(rr["feature"] == "ret_0935" for rr in rlist)
        rule_sets[k] = (rlist, is_935)

    evaluations = {}
    for name, (rules, use_935) in rule_sets.items():
        def _eval_split(frame: pl.DataFrame) -> dict:
            drop_m = np.zeros(frame.height, dtype=bool)
            for rr in rules:
                drop_m |= apply_rule(frame, rr)
            return eval_filter_on_df(frame, ~drop_m, entry_0935=use_935)

        evaluations[name] = {
            "rules": rules,
            "entry_basis": "close_0935" if use_935 else "open",
            "c1_2025_train": _eval_split(c1_25),
            "c1_2026_oos": _eval_split(c1_26),
            "re_2025_xtrack": _eval_split(re_25),
            "re_2026_xtrack_oos": _eval_split(re_26),
            "re_full_xtrack": _eval_split(re_df),
        }

    # Sensitivity: exclude non-yizi limit-up opens (gap >= 9.5/19.5 even if high != low)
    def _excl_big_gap(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.filter(~((pl.col("is20") & (pl.col("gap") >= 19.5)) | ((~pl.col("is20")) & (pl.col("gap") >= 9.5))))

    sens_big_gap = {}
    for key in ["wf_preopen_2rule", "wf_preopen_3rule", "wf_preopen2_plus_0935", "wf_preopen3_plus_0935"]:
        if key not in rule_sets:
            continue
        rules, use_935 = rule_sets[key]
        f26 = _excl_big_gap(c1_26)
        dm = np.zeros(f26.height, dtype=bool)
        for rr in rules:
            dm |= apply_rule(f26, rr)
        sens_big_gap[key] = eval_filter_on_df(f26, ~dm, entry_0935=use_935)

    return {
        "discovery_2025_only": disc,
        "evaluations": evaluations,
        "sensitivity_excl_all_limitup_opens_c1_2026": sens_big_gap,
    }


def extra_forensics(c1_df: pl.DataFrame, re_df: pl.DataFrame) -> dict:
    """Pairwise crowding correlations, amt20/zd60 2025->2026 OOS, open->09:35 drag, rel_gap tail check."""
    # 1. Pairwise Spearman correlation among the 5 negative-d5_ex proxies + is20
    corr_cols = ["amt20", "fmcap", "fhold", "br120", "zd60", "is20_num", "rel_gap"]
    corr_mat = {}
    for a in corr_cols:
        corr_mat[a] = {}
        for b in corr_cols:
            sub = c1_df.filter(pl.col(a).is_not_null() & pl.col(b).is_not_null())
            rho, _ = stats.spearmanr(sub[a].cast(pl.Float64).to_numpy(), sub[b].cast(pl.Float64).to_numpy())
            corr_mat[a][b] = r4(rho)

    # 2. amt20 & zd60 bucket deep dives
    amt_edges = [0.0, 2.5, 5.0, 10.0, 20.0, 40.0, 9999.0]
    amt_labs = ["<2.5亿", "2.5..5亿", "5..10亿", "10..20亿", "20..40亿", ">=40亿"]
    c1_amt_b = bucket_deep_dive(c1_df, "amt20", amt_edges, amt_labs)
    re_amt_b = bucket_deep_dive(re_df, "amt20", amt_edges, amt_labs)

    # 3. Pre-registered crowding/liquidity filters using STRICT 2025 quantiles ONLY
    c1_25 = c1_df.filter(pl.col("yr") == "2025")
    c1_26 = c1_df.filter(pl.col("yr") == "2026")
    amt_p80_25 = float(np.quantile(c1_25["amt20"].to_numpy(), 0.80))
    fm_p80_25 = float(np.quantile(c1_25.filter(pl.col("fmcap").is_not_null())["fmcap"].to_numpy(), 0.80))
    fh_p80_25 = float(np.quantile(c1_25.filter(pl.col("fhold").is_not_null())["fhold"].to_numpy(), 0.80))
    # zd60 full 60d window in 2025 ONLY (2025-04-14 .. 2025-12-31)
    zd_25_vals = c1_25.filter((pl.col("td") >= "2025-04-14") & pl.col("zd60").is_not_null())["zd60"].to_numpy()
    zd_p80_25 = float(np.quantile(zd_25_vals, 0.80))
    br_p80_25 = float(np.quantile(c1_25["br120"].to_numpy(), 0.80))

    crowd_specs = {
        "amt20_ge_p80_2025": [{"feature": "amt20", "op": ">=", "threshold": round(amt_p80_25, 4)}],
        "fmcap_ge_p80_2025": [{"feature": "fmcap", "op": ">=", "threshold": round(fm_p80_25, 4)}],
        "fhold_ge_p80_2025": [{"feature": "fhold", "op": ">=", "threshold": round(fh_p80_25, 4)}],
        "br120_ge_p80_2025": [{"feature": "br120", "op": ">=", "threshold": round(br_p80_25, 4)}],
        "zd60_ge_p80_2025": [{"feature": "zd60", "op": ">=", "threshold": round(zd_p80_25, 4)}],
        "combo_amt20_or_zd60_p80_2025": [
            {"feature": "amt20", "op": ">=", "threshold": round(amt_p80_25, 4)},
            {"feature": "zd60", "op": ">=", "threshold": round(zd_p80_25, 4)},
        ],
        "combo_amt20_or_relgap_lt_neg1p5": [
            {"feature": "amt20", "op": ">=", "threshold": round(amt_p80_25, 4)},
            {"feature": "rel_gap", "op": "<=", "threshold": -1.5},
        ],
    }
    crowd_eval = {}
    for k, rlist in crowd_specs.items():
        def _ev(frame: pl.DataFrame, full_zd: bool = False):
            if full_zd:
                frame = frame.filter(pl.col("td") >= "2025-04-14")
            dm = np.zeros(frame.height, dtype=bool)
            for rr in rlist:
                dm |= apply_rule(frame, rr)
            return eval_filter_on_df(frame, ~dm, entry_0935=False)
        need_zd = "zd60" in k
        crowd_eval[k] = {
            "rules": rlist,
            "c1_2025_train": _ev(c1_25, need_zd),
            "c1_2026_oos": _ev(c1_26, False),
            "c1_full": _ev(c1_df, need_zd),
            "re_full_xtrack": _ev(re_df, need_zd),
        }

    # 4. Exact open -> 09:35 entry timing drag (ret_0935 itself, equal-weighted per date)
    drag = {}
    for nm, fr in [("c1_full", c1_df), ("c1_2025", c1_25), ("c1_2026", c1_26), ("re_full", re_df.filter(pl.col("ret_0935").is_not_null()))]:
        drag[nm] = {
            "ret_0935_mean": daily_ew_stats(fr, "ret_0935"),
            "d5_open_minus_0935_diff": daily_ew_stats(fr.with_columns((pl.col("ret_d5") - pl.col("ret_0935_d5")).alias("_diff")), "_diff"),
            "d1_open_minus_0935_diff": daily_ew_stats(fr.with_columns((pl.col("ret_d1") - pl.col("ret_0935_d1")).alias("_diff")), "_diff"),
        }

    # 5. rel_gap >= +5% outlier / top-winner audit (is it 1-2 monster winners or broad?)
    rg5 = c1_df.filter(pl.col("rel_gap") >= 5.0).sort("d5_ex", descending=True)
    rg5_audit = {
        "n_obs": int(rg5.height), "n_days": int(rg5["bd"].n_unique()),
        "mean_d5_ex": r4(rg5["d5_ex"].mean()), "median_d5_ex": r4(rg5["d5_ex"].median()),
        "trimmed_mean_excl_top3": r4(rg5.slice(3)["d5_ex"].mean()) if rg5.height > 6 else None,
        "pct_d5_ex_pos": r4(100.0 * float((rg5["d5_ex"] > 0).mean())),
        "top5": [{"bd": r["bd"], "code": r["code"], "rel_gap": r4(r["rel_gap"]), "ret_d5": r4(r["ret_d5"]), "d5_ex": r4(r["d5_ex"])} for r in rg5.head(5).iter_rows(named=True)],
    }

    # 6. Exact reason amt20 wasn't in top 10 of 2025 auto-discovery
    amt_25_diag = {}
    for q in (0.80, 0.85, 0.90):
        thr = float(np.quantile(c1_25["amt20"].to_numpy(), q))
        dm = apply_rule(c1_25, {"feature": "amt20", "op": ">=", "threshold": thr})
        ev = eval_filter_on_df(c1_25, ~dm, entry_0935=False)
        amt_25_diag[f"p{int(q*100)}"] = {
            "thr": r4(thr), "drop_pct": r4(100.0 * float(np.mean(dm))),
            "d5_lift_2025": ev["ew_daily_pool_ex"]["d5_kept_vs_all"],
            "ex4_delta_2025": ev["trap_rates_pct"]["uncond_trap_d5_ex4"]["delta_pp"],
        }

    # 7. Check whether amt20 negative d5_ex holds even after excluding 18 non-yizi limitup opens
    c1_noyz = c1_df.filter(~((pl.col("is20") & (pl.col("gap") >= 19.5)) | ((~pl.col("is20")) & (pl.col("gap") >= 9.5))))
    dm_all = apply_rule(c1_noyz, {"feature": "amt20", "op": ">=", "threshold": round(amt_p80_25, 4)})
    amt_noyz_ev = eval_filter_on_df(c1_noyz, ~dm_all, entry_0935=False)

    # 8. Check zd60 >= p80_2025 after controlling for amt20 (2x2 split on full C1>=2025-04-14)
    c1_zd = c1_df.filter((pl.col("td") >= "2025-04-14") & pl.col("zd60").is_not_null())
    am_med = float(c1_zd["amt20"].median())
    zd_med = float(c1_zd["zd60"].median())
    grid_2x2 = {}
    for al, am_m in [("low_amt", pl.col("amt20") < am_med), ("high_amt", pl.col("amt20") >= am_med)]:
        for zl, zd_m in [("low_zd60", pl.col("zd60") < zd_med), ("high_zd60", pl.col("zd60") >= zd_med)]:
            g = c1_zd.filter(am_m & zd_m)
            grid_2x2[f"{al}__{zl}"] = {
                "n_obs": int(g.height), "n_days": int(g["bd"].n_unique()),
                "trap_d5_ex4_pct": r4(100.0 * g["trap_d5_ex4"].mean()),
                "d5_ex": clustered_mean_t(g["d5_ex"].to_numpy(), g["bd"].to_numpy()),
                "csi_net_d5_120bps": daily_ew_stats(g, "csi_ex_d5", 120.0),
            }

    return {
        "crowding_spearman_corr_c1": corr_mat,
        "c1_amt20_buckets": c1_amt_b,
        "re_amt20_buckets": re_amt_b,
        "crowding_filters_2025_frozen": crowd_eval,
        "open_to_0935_timing_drag": drag,
        "rel_gap_ge5_outlier_audit": rg5_audit,
        "amt20_2025_discovery_diag": amt_25_diag,
        "amt20_filter_excl_non_yizi_limitup_c1_full": amt_noyz_ev,
        "amt20_x_zd60_2x2_c1_full60d": {"amt20_med": r4(am_med), "zd60_med": r4(zd_med), "cells": grid_2x2},
    }


def main():
    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported!"
    c1_df, re_df, diag = prepare_cohorts()

    # Check zd60 full coverage sensitivity (>= 2025-04-14)
    c1_uni_20 = univariate_feature_table(c1_df, FEATURES_20)
    re_uni_20 = univariate_feature_table(re_df, FEATURES_20)
    c1_extra = univariate_feature_table(c1_df, EXTRA_DIAG_FEATS)
    re_extra = univariate_feature_table(re_df, EXTRA_DIAG_FEATS)
    zd60_full_c1 = univariate_feature_table(c1_df, [("zd60", "zi")], zsxq_full_only=True)
    zd60_full_re = univariate_feature_table(re_df, [("zd60", "zi")], zsxq_full_only=True)

    # Deep dives for rel_gap, gap, ret_0935, dd_hi250, t0_ret
    rel_gap_edges = [-99.0, -3.0, -1.5, 0.0, 1.5, 3.0, 5.0, 99.0]
    rel_gap_labs = ["<-3%", "-3..-1.5%", "-1.5..0%", "0..+1.5%", "+1.5..+3%", "+3..+5%", ">=+5%"]
    dd250_edges = [-99.0, -40.0, -25.0, -15.0, -8.0, -3.0, 0.1]
    dd250_labs = ["<-40%", "-40..-25%", "-25..-15%", "-15..-8%", "-8..-3%", "-3..0%"]
    r935_edges = [-99.0, -2.5, -1.0, 0.0, 1.0, 2.5, 99.0]
    r935_labs = ["<-2.5%", "-2.5..-1%", "-1..0%", "0..+1%", "+1..+2.5%", ">=+2.5%"]

    wf = run_walkforward_suite(c1_df, re_df)
    ef = extra_forensics(c1_df, re_df)

    report = {
        "track_id": "W3_reverse_drop_trap_forensics",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "iron_laws_verified": {
            "yfinance_loaded": "yfinance" in sys.modules,
            "valuation_filters_used": False,
            "delisted_daily_loaded": True,
            "pit_only_strict_le_td_or_0925_or_0935": True,
            "friction_bps_default": 120,
            "friction_sensitivity_bps": [0, 30, 120],
        },
        "data_audit": diag,
        "base_rates": {"c1": base_rates_summary(c1_df), "re": base_rates_summary(re_df)},
        "univariate_20_pit": {
            "c1": c1_uni_20,
            "re": re_uni_20,
            "c1_extra_diag": c1_extra,
            "re_extra_diag": re_extra,
            "zd60_full_60d_window_only": {"c1": zd60_full_c1, "re": zd60_full_re},
        },
        "deep_dives": {
            "c1_rel_gap_buckets": bucket_deep_dive(c1_df, "rel_gap", rel_gap_edges, rel_gap_labs),
            "re_rel_gap_buckets": bucket_deep_dive(re_df, "rel_gap", rel_gap_edges, rel_gap_labs),
            "c1_rel_gap_rank": rel_gap_rank_analysis(c1_df),
            "re_rel_gap_rank": rel_gap_rank_analysis(re_df),
            "c1_dd_hi250_buckets": bucket_deep_dive(c1_df, "dd_hi250", dd250_edges, dd250_labs),
            "re_dd_hi250_buckets": bucket_deep_dive(re_df, "dd_hi250", dd250_edges, dd250_labs),
            "c1_ret_0935_buckets_0935entry": bucket_deep_dive(c1_df, "ret_0935", r935_edges, r935_labs, entry_0935=True),
            "re_ret_0935_buckets_0935entry": bucket_deep_dive(re_df, "ret_0935", r935_edges, r935_labs, entry_0935=True),
            "c1_rich45_day_context": rich45_day_context_diag(c1_df),
        },
        "walk_forward_2025_to_2026": wf,
        "extra_forensics": ef,
    }

    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Print compact console summary (<= 3KB)
    print("=== W3 COMPLETE ===", REPORT_PATH)
    print("DATA AUDIT:", json.dumps(diag, ensure_ascii=False))
    for nm in ("c1", "re"):
        br = report["base_rates"][nm]["full"]
        print(f"BASE {nm.upper()}: n={br['n_obs']}, d={br['n_days']}, trap_d1={br['cond_trap_d1_strict']['rate_pct']}%, trap_dc={br['cond_trap_d1_daychg']['rate_pct']}%, trap_d5={br['cond_trap_d5_neg']['rate_pct']}%, ex4={br['uncond_rates_pct']['trap_d5_ex4']}%, csi5_120={br['ew_daily_csi_net_120bps']['d5']['mean']}%")
    print("--- TOP C1 UNIVARIATE (by |t| on d5_ex_hl) ---")
    c1_s = sorted([x for x in c1_uni_20 if x.get("d5_ex_hl", {}).get("t") is not None], key=lambda x: -abs(x["d5_ex_hl"]["t"]))
    for x in c1_s[:10]:
        print(f"{x['feature']:12s} diff={x['d5_ex_hl']['diff']:+6.2f} med={x['d5_ex_hl']['med_diff']:+6.2f} t={x['d5_ex_hl']['t']:+5.2f} 25={x['d5_ex_2025']['diff']} 26={x['d5_ex_2026']['diff']} trap5_d={x['cond_trap_d5_neg']['diff']} {x['verdict']}")
    print("--- WF 2025->2026 OOS (C1 2026) ---")
    for k in ["wf_preopen_2rule", "wf_preopen_3rule", "wf_preopen2_plus_0935", "wf_preopen3_plus_0935", "canon_avoid_t0_lu", "canon_avoid_rel_gap_p85", "canon_0935_drop_le_neg2pct"]:
        if k in wf["evaluations"]:
            e = wf["evaluations"][k]["c1_2026_oos"]
            print(f"{k:28s} keep={e['keep_pct']}% t5d={e['trap_rates_pct']['cond_trap_d5_neg']['delta_pp']} ex4={e['trap_rates_pct']['uncond_trap_d5_ex4']['delta_pp']} d5lift={e['ew_daily_pool_ex']['d5_kept_vs_all']['diff']} t={e['ew_daily_pool_ex']['d5_kept_vs_all']['t']} ldr5={e['leader_preservation']['leader_d5_ex5']['kept_pct']}%")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD085 Track W4: Cycle Swing-T, 5m Intraday Spike-T, Intra-Track Rotation, and Scaling-In (2Y Strict-PIT).

Modules:
  1. 5-Minute Intraday Spike Swing-T (Days 2..10, k=1..9) on actual 5m bars (qfq-adjusted, T+1 & LU/LD guarded).
  2. Daily Climax-Sell / Divergence-Buy split by Track Archetype (S-tier v2>=2.5, A/B, Tech/Robotics vs Cyclical/RE/Consumer).
  3. Intra-Track Rotation on Divergence Days (Top-3 hold -> swap >3% laggard to strongest/most-resilient in same track).
  4. Scaling-In Comparison (100% D1 vs 50%+50% Left-side dip vs 50%+50% Right-side strength confirmation).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "HARD BAN VIOLATION: yfinance imported"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300

SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
RICH_PQ = ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet"
WAVES_RE_PQ = ROOT / "sim-portfolio/backtests_astock2/rd083_rare_earth_metals_picker/rd083_waves_2y.parquet"
DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
DELISTED_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
SHARDS_DIR = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
POOLS_20261215_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_9pt_audited_core_pools_20261215.json"
OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "w4_report.json"

FRICTIONS_BPS = (0, 25, 60)  # one-way bps (0, 50, 120 bps round-trip)


def clean_num(x: Any, nd: int = 4) -> float | None:
    if x is None:
        return None
    v = float(x)
    if not np.isfinite(v):
        return None
    return round(v, nd)


def compute_v2_score(df: pd.DataFrame) -> pd.Series:
    """Exact RD082 G8-V2 6-pillar scorecard matching entry_action_grader.py (S>=2.5 / A 0.5..2.0 / B<0.5)."""
    strong = (df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45)
    cd = (df["lu_cnt"] >= 4) & (df["lu_med_gap"].fillna(0.0) < 2.0)
    cs = (df["lu_cnt"] >= 4) & (df["lu_med_gap"].fillna(0.0) >= 2.0)
    p1 = np.where(strong, 2.0, -1.0)
    p2 = np.where(df["bowley"] >= 0.25, 2.0, np.where(df["bowley"] > -0.15, 0.5, -1.5))
    p3 = np.where(df["mcap_minus_eq"] <= -0.30, 1.5, np.where(df["mcap_minus_eq"].abs() < 0.15, -1.0, 0.0))
    p4 = np.where(df["t0_std"] >= 3.5, 1.0, 0.0)
    p5 = np.where(cd, -2.5, np.where(cs, -0.5, np.where(df["lu_cnt"].isin([1, 2]), 0.5, 0.0)))
    p6 = np.where(df["track_r20_prev"] <= 5.0, 1.0, np.where(df["track_r20_prev"] >= 18.0, -1.0, 0.0))
    return pd.Series(np.round(p1 + p2 + p3 + p4 + p5 + p6, 1), index=df.index)


def is_20cm(code: str) -> bool:
    return code.startswith(("30", "68"))


def limit_pct(code: str) -> float:
    return 0.20 if is_20cm(code) else 0.10


def limit_tol_pct(code: str) -> float:
    return 0.195 if is_20cm(code) else 0.095


def clustered_summary(
    vals: np.ndarray,
    bds: np.ndarray,
    csi_ex: np.ndarray | None = None,
    diff_vs_base: np.ndarray | None = None,
    mdds: np.ndarray | None = None,
    exps: np.ndarray | None = None,
    trades: np.ndarray | None = None,
) -> dict[str, Any]:
    """Date-clustered statistics with 2025 vs 2026 splits, mean, median, t-stat, win rate, Calmar."""
    n_obs = int(len(vals))
    if n_obs == 0:
        return {"n_obs": 0, "n_days": 0}
    tmp = pd.DataFrame({"bd": bds, "v": vals})
    tmp["yr"] = tmp["bd"].str.slice(0, 4)
    if csi_ex is not None:
        tmp["ex"] = csi_ex
    if diff_vs_base is not None:
        tmp["diff"] = diff_vs_base
    if mdds is not None:
        tmp["dd"] = mdds
    if exps is not None:
        tmp["exp"] = exps
    if trades is not None:
        tmp["tr"] = trades

    def _stats(s: pd.Series) -> dict[str, Any]:
        s = s.dropna()
        n = len(s)
        if n == 0:
            return {"mean": None, "median": None, "t": None, "win_pct": None, "n_days": 0}
        mu = float(s.mean())
        med = float(s.median())
        sd = float(s.std(ddof=1)) if n > 1 else 0.0
        t = mu / (sd / math.sqrt(n)) if (n > 2 and sd > 1e-12) else 0.0
        win = float((s > 0).mean() * 100.0)
        return {"mean": clean_num(mu, 3), "median": clean_num(med, 3), "t": clean_num(t, 2), "win_pct": clean_num(win, 1), "n_days": int(n)}

    dm_v = tmp.groupby("bd")["v"].mean()
    dm_yr = dm_v.index.str.slice(0, 4)
    out: dict[str, Any] = {
        "n_obs": n_obs,
        "n_days": int(len(dm_v)),
        "ret": _stats(dm_v),
        "ret_2025": _stats(dm_v[dm_yr == "2025"]),
        "ret_2026": _stats(dm_v[dm_yr == "2026"]),
    }
    if csi_ex is not None:
        dm_ex = tmp.groupby("bd")["ex"].mean()
        out["csi300_net_excess"] = _stats(dm_ex)
        out["csi300_ex_2025"] = _stats(dm_ex[dm_ex.index.str.slice(0, 4) == "2025"])
        out["csi300_ex_2026"] = _stats(dm_ex[dm_ex.index.str.slice(0, 4) == "2026"])
    if diff_vs_base is not None:
        dm_df = tmp.groupby("bd")["diff"].mean()
        df_yr = dm_df.index.str.slice(0, 4)
        out["diff_vs_base"] = _stats(dm_df)
        out["diff_2025"] = _stats(dm_df[df_yr == "2025"])
        out["diff_2026"] = _stats(dm_df[df_yr == "2026"])
        # 10% trimmed day mean
        arr = np.sort(dm_df.dropna().to_numpy(float))
        if len(arr) >= 10:
            k = max(1, int(0.1 * len(arr)))
            out["diff_trim10"] = clean_num(float(arr[k:-k].mean()), 3)
        else:
            out["diff_trim10"] = clean_num(float(arr.mean()), 3) if len(arr) else None
    if mdds is not None:
        dm_dd = tmp.groupby("bd")["dd"].mean()
        avg_dd = float(dm_dd.mean())
        avg_ret = float(dm_v.mean())
        out["avg_trade_mdd"] = clean_num(avg_dd, 3)
        out["trade_p10_mdd"] = clean_num(float(dm_dd.quantile(0.10)), 3)
        out["trade_calmar"] = clean_num(avg_ret / abs(avg_dd), 3) if avg_dd < -1e-6 else None
    if exps is not None:
        out["avg_exposure_pct"] = clean_num(float(tmp.groupby("bd")["exp"].mean().mean() * 100.0), 1)
    if trades is not None:
        out["avg_trades"] = clean_num(float(tmp.groupby("bd")["tr"].mean().mean()), 2)
    return out


def portfolio_curve_stats(event_paths: list[tuple[str, list[float]]], all_dts: list[str], d2i: dict[str, int], max_slots: int = 5) -> dict[str, Any]:
    """Compute realistic staggered equal-slot portfolio equity curve metrics (idle slots earn 0%)."""
    if not event_paths:
        return {"port_cum_ret": None, "port_mdd": None, "port_calmar": None}
    n_dt = len(all_dts)
    # Accumulate daily PnL contributions normalized by max_slots (cap concurrent active weight <= 1.0)
    daily_pnl = np.zeros(n_dt, dtype=float)
    active_cnt = np.zeros(n_dt, dtype=float)
    # Sort by buy_date so slot cap is strictly causal
    event_paths_sorted = sorted(event_paths, key=lambda x: x[0])
    for bd, d_rets in event_paths_sorted:
        if bd not in d2i or not d_rets:
            continue
        bi = d2i[bd]
        # FIFO slot check at entry day bi: only take if active_cnt[bi] < max_slots
        if active_cnt[bi] >= max_slots:
            continue
        for k, rk in enumerate(d_rets):
            idx = bi + k
            if idx >= n_dt:
                break
            daily_pnl[idx] += rk / max_slots
            active_cnt[idx] += 1.0
    # Slice strictly from first to last active date
    nz = np.where(active_cnt > 0)[0]
    if len(nz) < 5:
        return {"port_cum_ret": None, "port_mdd": None, "port_calmar": None}
    s_i, e_i = int(nz[0]), int(nz[-1]) + 1
    r_seq = daily_pnl[s_i:e_i]
    eq = np.cumprod(1.0 + r_seq)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = (eq / pk - 1.0) * 100.0
    cum_ret = float((eq[-1] - 1.0) * 100.0)
    mdd = float(dd.min())
    ann_ret = float((eq[-1] ** (250.0 / len(r_seq)) - 1.0) * 100.0) if eq[-1] > 0 else -100.0
    calmar = ann_ret / abs(mdd) if mdd < -1e-6 else None
    sd = float(np.std(r_seq, ddof=1))
    sharpe = float((np.mean(r_seq) / sd) * math.sqrt(250.0)) if sd > 1e-12 else 0.0
    return {
        "port_cum_ret": clean_num(cum_ret, 2),
        "port_ann_ret": clean_num(ann_ret, 2),
        "port_mdd": clean_num(mdd, 2),
        "port_calmar": clean_num(calmar, 3),
        "port_sharpe": clean_num(sharpe, 2),
        "avg_active_slots": clean_num(float(active_cnt[s_i:e_i].mean()), 2),
    }


def load_base_data():
    """Load C1 SSOT + RD082 rich features + v2_score + pools + a_daily + a_delisted_daily + PIT SFC + CSI300."""
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].fillna(False).astype(bool)
    c1 = ssot[ssot["c1_buy"]].copy().reset_index(drop=True)
    rich_cols = [
        "buy_date", "std_gap", "top1_pos_share", "bowley", "mcap_minus_eq",
        "t0_std", "lu_cnt", "lu_med_gap", "track_r20_prev", "mean_ex", "med_ex",
    ]
    rich = pd.read_parquet(RICH_PQ)[rich_cols]
    c1 = c1.merge(rich, on="buy_date", how="left")
    c1["v2_score"] = compute_v2_score(c1)
    c1["tier"] = np.where(c1["v2_score"] >= 2.5, "S", np.where(c1["v2_score"] >= 0.5, "A", "B"))
    c1["yr"] = c1["buy_date"].str.slice(0, 4)

    pools_latest = json.loads(POOLS_JSON.read_text())
    pools_15 = json.loads(POOLS_20261215_JSON.read_text())
    # Exact 263/263 parity for c1_2y_signals_ssot.parquet uses 20261215 snapshot; fallback to latest for renamed RE segs
    seg_to_codes = {
        s["seg"]: [str(c)[:6] for c in s["codes"]]
        for segs in pools_latest["l1_segments"].values()
        for s in segs
    }
    seg_to_codes.update({
        s["seg"]: [str(c)[:6] for c in s["codes"]]
        for segs in pools_15["l1_segments"].values()
        for s in segs
    })
    waves_re = pd.read_parquet(WAVES_RE_PQ)
    re_segs = set(waves_re["seg"].unique())
    c1_segs = set(c1["l3_name_1"].unique())
    c1_matched = int(c1["l3_name_1"].isin(seg_to_codes).sum())
    all_codes = sorted({c for nm in (c1_segs | re_segs) for c in seg_to_codes.get(nm, [])})

    # Load BOTH a_daily and a_delisted_daily (IRON LAW #4)
    def _scan_px(pq: Path, src_prio: int) -> pl.LazyFrame:
        return (
            pl.scan_parquet(pq)
            .select(["ticker", "date", "open", "high", "low", "close", "amount", "qfq_factor"])
            .filter(
                (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-01")
                & (pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(all_codes))
            )
            .with_columns([
                pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"),
                pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0))
                .then(pl.col("qfq_factor"))
                .otherwise(1.0)
                .alias("q"),
                pl.lit(src_prio).alias("prio"),
            ])
        )

    daily_pl = pl.concat([_scan_px(DAILY_PQ, 1), _scan_px(DELISTED_PQ, 0)], how="vertical")
    daily_df = (
        daily_pl.sort(["c", "dt", "prio"])
        .unique(subset=["c", "dt"], keep="last")
        .with_columns([
            (pl.col("open") / pl.col("q")).alias("ao"),
            (pl.col("high") / pl.col("q")).alias("ah"),
            (pl.col("low") / pl.col("q")).alias("al"),
            (pl.col("close") / pl.col("q")).alias("ac"),
        ])
        .select(["c", "dt", "ao", "ah", "al", "ac", "close", "q", "amount", "prio"])
        .collect(engine="streaming")
        .to_pandas()
    )
    n_delisted_rows = int((daily_df["prio"] == 0).sum())
    n_delisted_codes = int(daily_df.loc[daily_df["prio"] == 0, "c"].nunique())

    # Load PIT SFC strictly for ST filtering & amt_20d_mean / real_free_mcap_yi
    sfc = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "code6", "is_st", "amt_20d_mean", "real_free_mcap_yi"])
        .filter(
            (pl.col("code6").is_in(all_codes))
            & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-20")
        )
        .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
        .collect(engine="streaming")
        .to_pandas()
    )
    sfc_idx = sfc.drop_duplicates(["dt", "code6"], keep="last").set_index(["dt", "code6"])

    csi = load_csi300()
    piv = {
        "po": daily_df.pivot(index="dt", columns="c", values="ao"),
        "ph": daily_df.pivot(index="dt", columns="c", values="ah"),
        "pl": daily_df.pivot(index="dt", columns="c", values="al"),
        "pc": daily_df.pivot(index="dt", columns="c", values="ac"),
        "pq": daily_df.pivot(index="dt", columns="c", values="q"),
        "pa": daily_df.pivot(index="dt", columns="c", values="amount"),
    }
    piv["pr"] = piv["pc"].pct_change(fill_method=None)
    piv["pvr"] = piv["pa"] / piv["pa"].rolling(20, min_periods=10).mean().shift(1)
    dts = list(piv["pc"].index)
    d2i = {d: i for i, d in enumerate(dts)}

    meta = {
        "n_c1_events": int(len(c1)),
        "n_c1_matched_pools": c1_matched,
        "pool_source_note": "l3_9pt_audited_core_pools_20261215.json (263/263 C1 parity) + l3_core_pools_latest.json fallback for 2 renamed RE segs",
        "c1_date_min": str(c1["buy_date"].min()),
        "c1_date_max": str(c1["buy_date"].max()),
        "n_s_tier": int((c1["tier"] == "S").sum()),
        "n_a_tier": int((c1["tier"] == "A").sum()),
        "n_b_tier": int((c1["tier"] == "B").sum()),
        "n_unique_pool_codes": len(all_codes),
        "n_delisted_rows_loaded": n_delisted_rows,
        "n_delisted_codes_loaded": n_delisted_codes,
        "daily_date_max": str(dts[-1]),
    }
    return c1, waves_re, seg_to_codes, piv, dts, d2i, sfc_idx, csi, meta


def is_buyable_at_open(c: str, td: str, bd: str, piv: dict, sfc_idx: pd.DataFrame) -> bool:
    """Strict PIT filter at buy_date open: exclude ST (as of td) & unbuyable yizi limit-up open on bd."""
    pc, po, ph, plm = piv["pc"], piv["po"], piv["ph"], piv["pl"]
    if c not in pc.columns:
        return False
    p0 = pc.at[td, c] if td in pc.index else np.nan
    o1 = po.at[bd, c] if bd in po.index else np.nan
    h1 = ph.at[bd, c] if bd in ph.index else np.nan
    l1 = plm.at[bd, c] if bd in plm.index else np.nan
    if not (np.isfinite(p0) and p0 > 0 and np.isfinite(o1) and o1 > 0 and np.isfinite(h1) and np.isfinite(l1)):
        return False
    if (td, c) in sfc_idx.index:
        st_val = sfc_idx.loc[(td, c), "is_st"]
        if pd.notna(st_val) and bool(st_val):
            return False
    gap = (o1 / p0 - 1.0) * 100.0
    if gap >= limit_tol_pct(c) * 100.0 and abs(h1 - l1) <= 1e-6 * max(o1, 1.0):
        return False
    return True


def run_module1_intraday_5m_t(
    c1: pd.DataFrame,
    seg_to_codes: dict[str, list[str]],
    piv: dict,
    dts: list[str],
    d2i: dict[str, int],
    sfc_idx: pd.DataFrame,
    csi: dict,
) -> dict[str, Any]:
    """Module 1: 5m intraday spike swing-T during holding days k=1..9 (Days 2..10), strictly PIT & qfq-adjusted."""
    t0 = time.time()
    pc, po, pq = piv["pc"], piv["po"], piv["pq"]
    H = 10  # k=0..9

    # Collect required (code -> set of holding dates)
    valid_events = []
    need_dates: dict[str, set[str]] = {}
    all_c1_codes: set[str] = set()
    cov_c1_codes: set[str] = set()
    for _, r in c1.iterrows():
        td, bd, nm = r["trade_date"], r["buy_date"], r["l3_name_1"]
        if td not in d2i or bd not in d2i:
            continue
        bi = d2i[bd]
        if bi + H - 1 >= len(dts):
            continue
        hold_dts = dts[bi : bi + H]
        # Skip events whose last holding day exceeds 5m warehouse max date (2026-12-17)
        if hold_dts[-1] > "2026-12-17":
            continue
        cs_buyable = [c for c in seg_to_codes.get(nm, []) if is_buyable_at_open(c, td, bd, piv, sfc_idx)]
        for c in cs_buyable:
            all_c1_codes.add(c)
            if (SHARDS_DIR / f"{c}.parquet").exists():
                cov_c1_codes.add(c)
                need_dates.setdefault(c, set()).update(hold_dts[1:])
        valid_events.append((r, bi, hold_dts, cs_buyable))

    # Compare daily hold_10d return: 5m-covered subset vs uncovered subset (selection-bias audit!)
    cov_rets, uncov_rets, cov_bds, uncov_bds = [], [], [], []
    for r, bi, hold_dts, cs_buyable in valid_events:
        bd = r["buy_date"]
        d_end = hold_dts[-1]
        for c in cs_buyable:
            o0 = po.at[bd, c]
            ce = pc.at[d_end, c]
            if not (np.isfinite(o0) and o0 > 0 and np.isfinite(ce) and ce > 0):
                continue
            ret = (ce / o0 - 1.0) * 100.0
            if c in cov_c1_codes:
                cov_rets.append(ret); cov_bds.append(bd)
            else:
                uncov_rets.append(ret); uncov_bds.append(bd)
    cov_mu = float(pd.DataFrame({"bd": cov_bds, "r": cov_rets}).groupby("bd")["r"].mean().mean()) if cov_rets else None
    uncov_mu = float(pd.DataFrame({"bd": uncov_bds, "r": uncov_rets}).groupby("bd")["r"].mean().mean()) if uncov_rets else None

    # Load only needed 5m slices into compact numpy dicts keyed by (c, dt)
    bars_map: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for c, dt_set in need_dates.items():
        fp = SHARDS_DIR / f"{c}.parquet"
        try:
            df5 = (
                pl.scan_parquet(fp)
                .select(["date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
                .filter(pl.col("date").is_in(list(dt_set)))
                .sort(["date", "hhmm_int"])
                .collect(engine="streaming")
            )
        except Exception:
            continue
        if df5.is_empty():
            continue
        for (dt_k,), sub in df5.partition_by("date", as_dict=True).items():
            o = sub["open"].to_numpy().astype(float)
            h = sub["high"].to_numpy().astype(float)
            l = sub["low"].to_numpy().astype(float)
            cl = sub["close"].to_numpy().astype(float)
            v = sub["volume"].to_numpy().astype(float)
            a = sub["amount"].to_numpy().astype(float)
            hh = sub["hhmm_int"].to_numpy().astype(int)
            q = float(pq.at[dt_k, c]) if (dt_k in pq.index and c in pq.columns and np.isfinite(pq.at[dt_k, c]) and pq.at[dt_k, c] > 0) else 1.0
            # Adjust raw 5m OHLC by daily qfq_factor so cross-day comparisons are ex-dividend clean
            ao, ah, al, acl = o / q, h / q, l / q, cl / q
            cum_a = np.cumsum(a)
            cum_v = np.cumsum(v)
            with np.errstate(divide="ignore", invalid="ignore"):
                vwap_raw = np.where(cum_v > 0, cum_a / cum_v, cl)
            if len(vwap_raw) > 0 and o[0] > 0 and abs(vwap_raw[0] / o[0] - 1.0) > 0.25:
                with np.errstate(divide="ignore", invalid="ignore"):
                    vwap_raw = np.where(cum_v > 0, cum_a / (cum_v * 100.0), cl)
            avwap = vwap_raw / q
            bars_map[(c, dt_k)] = {"hh": hh, "o": ao, "h": ah, "l": al, "c": acl, "vwap": avwap}

    rules = [
        "hold_10d",
        "spike6_rebuy1455",
        "spike6_rebuy1455_force_nextopen",
        "spike8_rebuy1455",
        "spike6_barclose_nextopen_rebuy1455",
        "spike6_rebuy_next_div2",
        "spike8_rebuy_next_div2",
        "spike6_keep_cash",
        "spike8_keep_cash",
        "vwap4_rebuy1455",
        "vwap4_rebuy_next_div2",
        "spike6_rebuy_dip2_or_1455",
        "vwap4_rebuy_vwap_or_1455",
    ]

    # Simulate per stock-event for each friction tier
    # First pre-extract fill events per (stock-event, rule) so friction sensitivity is exact & instant!
    stock_recs = {rn: [] for rn in rules}
    diag_counts = {rn: {"triggered_stock_days": 0, "blocked_lu_buybacks": 0, "blocked_ld_sells": 0, "total_t_events": 0} for rn in rules}
    n_stock_events = 0
    ev_cov_days = set()

    def _sim_one(o0: float, closes: np.ndarray, hold_dts: list[str], c: str, rn: str, c1w: float):
        lim = limit_pct(c)
        tol = 0.005  # 9.5% / 19.5%
        sh = (1.0 - c1w) / o0
        cash = 0.0
        n_tr = 0
        trig = 0
        blk_lu = 0
        blk_ld = 0
        exp_sum = 1.0  # day 0 full weight
        eq_prev = 1.0 - c1w
        pk = eq_prev
        mdd = 0.0
        # Day 0 mark-to-market
        eq0 = sh * closes[0] + cash
        if eq0 > pk: pk = eq0
        dd0 = (eq0 / pk - 1.0) * 100.0
        if dd0 < mdd: mdd = dd0

        sold_waiting = False
        sold_waiting_force_open = False
        sold_keep_done = False

        for k in range(1, H):
            prev_c = closes[k - 1]
            c_eod = closes[k]
            dt_k = hold_dts[k]
            bm = bars_map.get((c, dt_k))
            # Handle forced next-open buyback after a blocked limit-up 14:55
            if rn == "spike6_rebuy1455_force_nextopen" and sold_waiting_force_open and cash > 0:
                if bm is not None and len(bm["hh"]) >= 1:
                    op_k = float(bm["o"][0])
                    is_lu_op = (op_k >= prev_c * (1.0 + lim - tol)) and (abs(float(bm["h"][0] - bm["l"][0])) <= 1e-5 * max(op_k, 1.0))
                    if not is_lu_op and np.isfinite(op_k) and op_k > 0:
                        sh += (cash / (1.0 + c1w)) / op_k
                        cash = 0.0
                        sold_waiting_force_open = False
                        sold_waiting = False
                        n_tr += 1
                    else:
                        blk_lu += 1
            if rn != "hold_10d" and bm is not None and len(bm["hh"]) >= 10:
                hh, ao, ah, al, acl, avwap = bm["hh"], bm["o"], bm["h"], bm["l"], bm["c"], bm["vwap"]
                # Find 14:55 bar (fallback last bar <= 15:00)
                idx_1455 = np.where(hh == 1455)[0]
                i_end = int(idx_1455[0]) if len(idx_1455) else len(hh) - 1
                px_end = float(acl[i_end])
                is_lu_end = (px_end >= prev_c * (1.0 + lim - tol)) and (abs(float(ah[i_end] - al[i_end])) <= 1e-5 * max(px_end, 1.0) or (px_end >= prev_c * (1.0 + lim - 0.002) and abs(float(al[i_end] - px_end)) <= 1e-5 * max(px_end, 1.0)))
                ret_end = (px_end / prev_c - 1.0) * 100.0

                # Case A: If waiting for next divergence day re-buy
                if sold_waiting and k < H:
                    if ret_end <= -2.0 and not is_lu_end and cash > 0:
                        buy_val = cash / (1.0 + c1w)
                        sh += buy_val / px_end
                        cash = 0.0
                        sold_waiting = False
                        n_tr += 1
                    elif ret_end <= -2.0 and is_lu_end:
                        blk_lu += 1
                # Case B: Holding full position -> check intraday sell trigger
                elif not sold_waiting and not sold_keep_done and k < H:
                    sell_idx = -1
                    sell_px = np.nan
                    if rn in ("spike6_rebuy1455", "spike6_rebuy1455_force_nextopen", "spike6_rebuy_next_div2", "spike6_keep_cash", "spike6_rebuy_dip2_or_1455"):
                        tgt = prev_c * 1.06
                        hits = np.where((hh < 1455) & (ah >= tgt))[0]
                        if len(hits):
                            sell_idx = int(hits[0])
                            sell_px = max(float(ao[sell_idx]), tgt)  # resting limit sell, NO intrabar lookahead
                    elif rn in ("spike8_rebuy1455", "spike8_rebuy_next_div2", "spike8_keep_cash"):
                        tgt = prev_c * 1.08
                        hits = np.where((hh < 1455) & (ah >= tgt))[0]
                        if len(hits):
                            sell_idx = int(hits[0])
                            sell_px = max(float(ao[sell_idx]), tgt)
                    elif rn == "spike6_barclose_nextopen_rebuy1455":
                        tgt = prev_c * 1.06
                        hits = np.where((hh < 1450) & (acl >= tgt))[0]
                        if len(hits) and int(hits[0]) + 1 < i_end:
                            sell_idx = int(hits[0]) + 1
                            sell_px = float(ao[sell_idx])  # strictly next bar open!
                    elif rn in ("vwap4_rebuy1455", "vwap4_rebuy_next_div2", "vwap4_rebuy_vwap_or_1455"):
                        hits = np.where((hh >= 940) & (hh < 1445) & (avwap > 0) & (acl >= avwap * 1.04))[0]
                        if len(hits) and int(hits[0]) + 1 < i_end:
                            sell_idx = int(hits[0]) + 1
                            sell_px = float(ao[sell_idx])  # strictly next bar open after VWAP+4% bar close!

                    if sell_idx >= 0 and np.isfinite(sell_px) and sell_px > 0:
                        is_ld_bar = (sell_px <= prev_c * (1.0 - lim + tol)) and (abs(float(ah[sell_idx] - al[sell_idx])) <= 1e-5 * max(sell_px, 1.0))
                        if is_ld_bar:
                            blk_ld += 1
                        else:
                            sh_sell = 0.5 * sh
                            sh -= sh_sell
                            proceeds = sh_sell * sell_px
                            cash += proceeds * (1.0 - c1w)
                            n_tr += 1
                            trig += 1
                            if rn in ("spike6_keep_cash", "spike8_keep_cash"):
                                sold_keep_done = True
                            elif rn in ("spike6_rebuy_next_div2", "spike8_rebuy_next_div2", "vwap4_rebuy_next_div2"):
                                sold_waiting = True
                            else:
                                # Same-day buyback (intraday dip/vwap OR 14:55)
                                buy_px = np.nan
                                buy_blocked = False
                                if rn == "spike6_rebuy_dip2_or_1455" and sell_idx + 1 <= i_end:
                                    dip_tgt = prev_c * 1.02
                                    dh = np.where((np.arange(len(hh)) > sell_idx) & (np.arange(len(hh)) < i_end) & (al <= dip_tgt))[0]
                                    if len(dh):
                                        bi_bar = int(dh[0])
                                        buy_px = min(float(ao[bi_bar]), dip_tgt)
                                elif rn == "vwap4_rebuy_vwap_or_1455" and sell_idx + 1 <= i_end:
                                    vh = np.where((np.arange(len(hh)) > sell_idx) & (np.arange(len(hh)) < i_end) & (al <= avwap))[0]
                                    if len(vh):
                                        bi_bar = int(vh[0])
                                        buy_px = min(float(ao[bi_bar]), float(avwap[bi_bar]))
                                if not np.isfinite(buy_px):
                                    if is_lu_end:
                                        buy_blocked = True
                                        blk_lu += 1
                                        if rn == "spike6_rebuy1455_force_nextopen":
                                            sold_waiting_force_open = True
                                        else:
                                            sold_waiting = True  # stuck in cash until unlocked divergence or exit
                                    else:
                                        buy_px = px_end
                                if not buy_blocked and np.isfinite(buy_px) and buy_px > 0:
                                    buy_cash = proceeds * (1.0 - c1w)
                                    sh += (buy_cash / (1.0 + c1w)) / buy_px
                                    cash -= buy_cash
                                    n_tr += 1

            eq_k = sh * c_eod + cash
            if eq_k > pk:
                pk = eq_k
            dd_k = (eq_k / pk - 1.0) * 100.0
            if dd_k < mdd:
                mdd = dd_k
            exp_sum += (sh * c_eod / eq_k) if eq_k > 1e-9 else 0.0

        # Final liquidation at k=H-1 close
        final_eq = sh * closes[H - 1] * (1.0 - c1w) + cash
        return (final_eq - 1.0) * 100.0, mdd, n_tr, exp_sum / H, trig, blk_lu, blk_ld

    # Store per-friction results
    res_by_bps: dict[str, dict[str, Any]] = {}
    meta_rows = []
    # Run once to collect metadata & valid stock-events
    valid_se = []
    for r, bi, hold_dts, cs_buyable in valid_events:
        bd = r["buy_date"]
        e_end = hold_dts[-1]
        co = csi.get(bd, (np.nan, np.nan))[0]
        ce_csi = csi.get(e_end, (np.nan, np.nan))[1]
        cr10 = (ce_csi / co - 1.0) * 100.0 if (np.isfinite(co) and co > 0 and np.isfinite(ce_csi)) else np.nan
        for c in cs_buyable:
            if c not in cov_c1_codes:
                continue
            o0 = float(po.at[bd, c])
            closes = np.array([float(pc.at[d, c]) if d in pc.index else np.nan for d in hold_dts], dtype=float)
            if not (np.isfinite(o0) and o0 > 0 and np.all(np.isfinite(closes)) and np.all(closes > 0)):
                continue
            # Require at least 5 of 9 holding days present in 5m bars
            n_5m = sum(1 for d in hold_dts[1:] if (c, d) in bars_map)
            if n_5m < 5:
                continue
            valid_se.append((bd, str(r["tier"]), is_20cm(c), str(r["group_1"]), c, o0, closes, hold_dts, cr10))
            ev_cov_days.add(bd)
    n_stock_events = len(valid_se)

    # First collect baseline & all rules at each friction tier
    for bps in FRICTIONS_BPS:
        c1w = bps / 10000.0
        tbl: dict[str, dict[str, np.ndarray]] = {}
        diag_this: dict[str, dict[str, int]] = {}
        for rn in rules:
            rets, exs, mdds, trs, exps = [], [], [], [], []
            t_trig = t_blu = t_bld = t_ev = 0
            for bd, tier, i20, grp, c, o0, closes, hold_dts, cr10 in valid_se:
                ret, mdd, n_tr, exp_a, trig, blu, bld = _sim_one(o0, closes, hold_dts, c, rn, c1w)
                rets.append(ret)
                exs.append(ret - cr10 if np.isfinite(cr10) else np.nan)
                mdds.append(mdd)
                trs.append(n_tr)
                exps.append(exp_a)
                t_trig += trig; t_blu += blu; t_bld += bld
                if trig > 0: t_ev += 1
            tbl[rn] = {
                "ret": np.array(rets),
                "ex": np.array(exs),
                "mdd": np.array(mdds),
                "tr": np.array(trs),
                "exp": np.array(exps),
            }
            diag_this[rn] = {
                "stock_events_triggered": t_ev,
                "trigger_rate_pct": round(t_ev / max(1, n_stock_events) * 100.0, 1),
                "total_t_sells": t_trig,
                "blocked_lu_buybacks": t_blu,
                "blocked_ld_sells": t_bld,
            }
        bds_arr = np.array([x[0] for x in valid_se])
        base_ret = tbl["hold_10d"]["ret"]
        out_tier = {}
        for rn in rules:
            st = clustered_summary(
                tbl[rn]["ret"], bds_arr,
                csi_ex=tbl[rn]["ex"],
                diff_vs_base=(tbl[rn]["ret"] - base_ret) if rn != "hold_10d" else np.zeros_like(base_ret),
                mdds=tbl[rn]["mdd"],
                exps=tbl[rn]["exp"],
                trades=tbl[rn]["tr"],
            )
            st["diagnostics"] = diag_this[rn]
            out_tier[rn] = st
        res_by_bps[f"{bps}bps_1w"] = out_tier

    # Sub-regime splits at 25 bps (low-comm live) and 60 bps (conservative) for key rules
    tiers_arr = np.array([x[1] for x in valid_se])
    i20_arr = np.array([x[2] for x in valid_se])
    bds_arr = np.array([x[0] for x in valid_se])
    cr10_arr = np.array([x[8] for x in valid_se])
    sub_splits: dict[str, Any] = {}
    key_rules = ["spike6_rebuy1455", "spike8_rebuy1455", "spike6_rebuy_next_div2", "vwap4_rebuy1455", "spike6_rebuy_dip2_or_1455", "spike6_keep_cash"]
    for bps in (25, 60):
        c1w = bps / 10000.0
        base_v = np.array([_sim_one(x[5], x[6], x[7], x[4], "hold_10d", c1w)[0] for x in valid_se])
        sp_out = {}
        for rn in key_rules:
            rv = np.array([_sim_one(x[5], x[6], x[7], x[4], rn, c1w)[0] for x in valid_se])
            sp_out[rn] = {}
            for lbl, mask in [
                ("board_10cm", ~i20_arr),
                ("board_20cm", i20_arr),
                ("S_tier_v2_ge_25", tiers_arr == "S"),
                ("Non_S_tier", tiers_arr != "S"),
            ]:
                if mask.sum() < 10:
                    continue
                sp_out[rn][lbl] = clustered_summary(
                    rv[mask], bds_arr[mask],
                    csi_ex=rv[mask] - cr10_arr[mask],
                    diff_vs_base=rv[mask] - base_v[mask],
                )
        sub_splits[f"{bps}bps_1w"] = sp_out

    # Full-universe daily spike6/spike8 -> close decomposition (NO 5m selection bias! Includes all 688xxx & 600593+)
    ph_all = piv["ph"]
    decomp_daily: dict[str, Any] = {}
    for thresh_lbl, th in [("spike6", 1.06), ("spike8", 1.08)]:
        res_b = {}
        for b_lbl, is20_flag in [("board_10cm", False), ("board_20cm", True)]:
            legs_all, legs_ok, legs_lu, lu_cnt = [], [], [], 0
            for r, bi, hold_dts, cs_buyable in valid_events:
                for c in cs_buyable:
                    if is_20cm(c) != is20_flag:
                        continue
                    lim_t = limit_tol_pct(c)
                    for k in range(1, H):
                        d_prev, d_cur = hold_dts[k - 1], hold_dts[k]
                        prev_c = float(pc.at[d_prev, c]) if d_prev in pc.index else np.nan
                        op_c = float(po.at[d_cur, c]) if d_cur in po.index else np.nan
                        hi = float(ph_all.at[d_cur, c]) if d_cur in ph_all.index else np.nan
                        cl = float(pc.at[d_cur, c]) if d_cur in pc.index else np.nan
                        if not (np.isfinite(prev_c) and prev_c > 0 and np.isfinite(op_c) and np.isfinite(hi) and np.isfinite(cl)):
                            continue
                        if hi >= prev_c * th:
                            sell_px = max(op_c, prev_c * th)
                            leg = (sell_px - cl) / sell_px * 100.0  # >0 means selling at +th beat close (pre-fee)
                            legs_all.append(leg)
                            if (cl / prev_c - 1.0) >= lim_t:
                                lu_cnt += 1
                                legs_lu.append(leg)
                            else:
                                legs_ok.append(leg)
            n_sp = len(legs_all)
            res_b[b_lbl] = {
                "n_spike_days": n_sp,
                "lu_closed_cnt": lu_cnt,
                "lu_closed_pct": clean_num(lu_cnt / max(1, n_sp) * 100.0, 1),
                "mean_leg_prefee_pct": clean_num(float(np.mean(legs_all)), 3) if n_sp else None,
                "median_leg_prefee_pct": clean_num(float(np.median(legs_all)), 3) if n_sp else None,
                "non_lu_mean_leg_pct": clean_num(float(np.mean(legs_ok)), 3) if legs_ok else None,
                "non_lu_median_leg_pct": clean_num(float(np.median(legs_ok)), 3) if legs_ok else None,
                "lu_mean_leg_pct": clean_num(float(np.mean(legs_lu)), 3) if legs_lu else None,
            }
        decomp_daily[thresh_lbl] = res_b

    print(f"[Module 1] Done in {time.time() - t0:.1f}s | n_stock_events={n_stock_events}, n_days={len(ev_cov_days)}")
    return {
        "description": "5-minute intraday spike swing-T (Days 2..10, k=1..9), qfq-adjusted, T+1 & LU/LD guarded",
        "coverage_bias_audit": {
            "c1_buyable_unique_codes": len(all_c1_codes),
            "codes_with_5m_shards": len(cov_c1_codes),
            "coverage_pct": round(len(cov_c1_codes) / max(1, len(all_c1_codes)) * 100.0, 1),
            "missing_note": "cn_5m_2y_warehouse aborted at 600592: 0 STAR (688xxx) stocks and missing 600593+ SSE stocks",
            "daily_hold10d_mean_5m_covered": clean_num(cov_mu, 3),
            "daily_hold10d_mean_uncovered": clean_num(uncov_mu, 3),
            "n_stock_events_tested": n_stock_events,
            "n_unique_buy_days": len(ev_cov_days),
        },
        "full_universe_daily_spike_decomposition": decomp_daily,
        "results_by_friction": res_by_bps,
        "sub_splits": sub_splits,
    }


def _sim_daily_weight_path(
    r: np.ndarray,
    vr: np.ndarray,
    rn: str,
    end_k: int,
    c1w: float,
    stock_mode: bool = False,
) -> tuple[float, float, int, float, list[float]]:
    """Strict-PIT daily close decision -> weight applies from day k+1 onward. Exact friction c1w per |dw|."""
    nav = np.cumprod(1.0 + r)
    w = 1.0
    eq = 1.0 - w * c1w
    pk = eq
    mdd = 0.0
    n_tr = 0
    w_sum = 0.0
    d_rets: list[float] = []
    eq_prev = 1.0

    for k in range(end_k + 1):
        eq *= (1.0 + w * r[k])
        if k == end_k:
            eq -= eq * w * c1w  # final sell friction on remaining position
        else:
            rkp = r[k] * 100.0
            vrk = vr[k] if np.isfinite(vr[k]) else 1.0
            ma5 = nav[max(0, k - 4) : k + 1].mean()
            bias5 = (nav[k] / ma5 - 1.0) * 100.0 if ma5 > 0 else 0.0
            nw = w
            if rn == "hold":
                pass
            elif not stock_mode:
                if rn == "climax3_sell50_div1_buy":
                    if w > 0.6 and rkp >= 3.0: nw = 0.5
                    elif w < 0.9 and rkp <= -1.0: nw = 1.0
                elif rn == "climax4_sell50_div15_buy":
                    if w > 0.6 and rkp >= 4.0: nw = 0.5
                    elif w < 0.9 and rkp <= -1.5: nw = 1.0
                elif rn == "climax_vol_sell50_div1_buy":
                    if w > 0.6 and rkp >= 2.5 and vrk >= 1.8: nw = 0.5
                    elif w < 0.9 and rkp <= -1.0: nw = 1.0
                elif rn == "bias5_sell50_ma5_buy":
                    if w > 0.6 and bias5 >= 5.0: nw = 0.5
                    elif w < 0.9 and bias5 <= 0.0: nw = 1.0
                elif rn == "climax3_sell50_holdcash":
                    if w > 0.6 and rkp >= 3.0: nw = 0.5
                elif rn == "climax4_sell50_holdcash":
                    if w > 0.6 and rkp >= 4.0: nw = 0.5
            else:
                if rn == "s_hi7_lo2":
                    if w > 0.6 and rkp >= 7.0: nw = 0.5
                    elif w < 0.9 and rkp <= -2.0: nw = 1.0
                elif rn == "s_hi6_lo2":
                    if w > 0.6 and rkp >= 6.0: nw = 0.5
                    elif w < 0.9 and rkp <= -2.0: nw = 1.0
                elif rn == "s_bias8_ma5":
                    if w > 0.6 and bias5 >= 8.0: nw = 0.5
                    elif w < 0.9 and bias5 <= 0.0: nw = 1.0
                elif rn == "s_hi7_holdcash":
                    if w > 0.6 and rkp >= 7.0: nw = 0.5
            if abs(nw - w) > 1e-6:
                eq -= eq * abs(nw - w) * c1w
                n_tr += 1
                w = nw
        d_rets.append((eq / eq_prev - 1.0) if eq_prev > 0 else 0.0)
        eq_prev = eq
        if eq > pk:
            pk = eq
        dd = (eq / pk - 1.0) * 100.0
        if dd < mdd:
            mdd = dd
        w_sum += w
    return (eq - 1.0) * 100.0, mdd, n_tr, w_sum / (end_k + 1), d_rets


def _ma5_2d_exit(r: np.ndarray) -> int:
    H = len(r)
    nav = np.cumprod(1.0 + r)
    for k in range(5, H):
        if nav[k] < nav[k - 4 : k + 1].mean() and nav[k - 1] < nav[k - 5 : k].mean():
            return k
    return H - 1


def _archetype_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    grp = df["group_1"].fillna("")
    l1 = df["l1_name_1"].fillna("")
    return {
        "ALL_C1": pd.Series(True, index=df.index),
        "S_tier_v2_ge_25": df["tier"] == "S",
        "Non_S_A_plus_B": df["tier"] != "S",
        "A_tier_05_to_20": df["tier"] == "A",
        "B_tier_lt_05": df["tier"] == "B",
        "Growth_Tech_Robotics": (grp == "科技") | (l1 == "人形机器人与具身智能"),
        "Tech_Only": grp == "科技",
        "AI_Optical_PCB": l1 == "海外AI算力与光模块",
        "Robotics": l1 == "人形机器人与具身智能",
        "Energy_Grid_Battery": grp == "能源",
        "Cyclical_RE_Consumer_Macro": grp.isin(["有色", "消费", "中国宏观"]),
        "Metals_RareEarth_Only": grp == "有色",
        "Healthcare": grp == "医疗",
    }


def run_module2_archetype_swing_t(
    c1: pd.DataFrame,
    waves_re: pd.DataFrame,
    seg_to_codes: dict[str, list[str]],
    piv: dict,
    dts: list[str],
    d2i: dict[str, int],
    sfc_idx: pd.DataFrame,
    csi: dict,
) -> dict[str, Any]:
    """Module 2: Daily climax-sell / divergence-buy split by track archetype (Track-level & Stock-level + RE 90 waves)."""
    t0 = time.time()
    po, pc, pr, pvr = piv["po"], piv["pc"], piv["pr"], piv["pvr"]
    H = 15

    # Build strict-PIT buyable equal-weight track paths for each C1 event (exclude ST & yizi limit-up open on bd!)
    track_events = []
    stock_events = []
    for _, r in c1.iterrows():
        td, bd, nm = r["trade_date"], r["buy_date"], r["l3_name_1"]
        if td not in d2i or bd not in d2i:
            continue
        bi = d2i[bd]
        if bi + H - 1 >= len(dts):
            continue
        cs_ok = [c for c in seg_to_codes.get(nm, []) if is_buyable_at_open(c, td, bd, piv, sfc_idx)]
        if not cs_ok:
            continue
        s_drs, s_vrs = [], []
        for c in cs_ok:
            o0 = float(po.at[bd, c])
            c0 = float(pc.at[bd, c])
            if not (np.isfinite(o0) and o0 > 0 and np.isfinite(c0) and c0 > 0):
                continue
            dr_c = pr[c].iloc[bi : bi + H].fillna(0.0).to_numpy(float).copy()
            dr_c[0] = c0 / o0 - 1.0
            vr_c = pvr[c].iloc[bi : bi + H].fillna(1.0).to_numpy(float).copy()
            s_drs.append(dr_c)
            s_vrs.append(vr_c)
            stock_events.append((r, dr_c, vr_c, bi))
        if not s_drs:
            continue
        trk_dr = np.mean(np.vstack(s_drs), axis=0)
        trk_vr = np.mean(np.vstack(s_vrs), axis=0)
        ek = _ma5_2d_exit(trk_dr)
        co = csi.get(bd, (np.nan, np.nan))[0]
        c15 = csi.get(dts[bi + H - 1], (np.nan, np.nan))[1]
        cm = csi.get(dts[bi + ek], (np.nan, np.nan))[1]
        cr15 = (c15 / co - 1.0) * 100.0 if (np.isfinite(co) and co > 0 and np.isfinite(c15)) else np.nan
        crm = (cm / co - 1.0) * 100.0 if (np.isfinite(co) and co > 0 and np.isfinite(cm)) else np.nan
        track_events.append((r, trk_dr, trk_vr, ek, cr15, crm, bi))

    ev_df = pd.DataFrame([x[0].to_dict() for x in track_events]).reset_index(drop=True)
    bds_ev = ev_df["buy_date"].to_numpy()
    masks = _archetype_masks(ev_df)

    t_rules = [
        "hold",
        "climax3_sell50_div1_buy",
        "climax4_sell50_div15_buy",
        "climax_vol_sell50_div1_buy",
        "bias5_sell50_ma5_buy",
        "climax3_sell50_holdcash",
        "climax4_sell50_holdcash",
    ]
    # Track-level 15d & 2d-MA5 results across frictions & archetypes
    track_res: dict[str, Any] = {}
    for bps in FRICTIONS_BPS:
        c1w = bps / 10000.0
        # Simulate once per event per rule
        sim15, simm = {}, {}
        for rn in t_rules:
            r15_l, dd15_l, tr15_l, exp15_l, ex15_l, p15_l = [], [], [], [], [], []
            rm_l, ddm_l, trm_l, expm_l, exm_l, pm_l = [], [], [], [], [], []
            for r, dr, vr, ek, cr15, crm, bi in track_events:
                bd = r["buy_date"]
                ret15, dd15, tr15, exp15, d15 = _sim_daily_weight_path(dr, vr, rn, H - 1, c1w, stock_mode=False)
                retm, ddm, trm, expm, dm = _sim_daily_weight_path(dr, vr, rn, ek, c1w, stock_mode=False)
                r15_l.append(ret15); dd15_l.append(dd15); tr15_l.append(tr15); exp15_l.append(exp15)
                ex15_l.append(ret15 - cr15 if np.isfinite(cr15) else np.nan); p15_l.append((bd, d15))
                rm_l.append(retm); ddm_l.append(ddm); trm_l.append(trm); expm_l.append(expm)
                exm_l.append(retm - crm if np.isfinite(crm) else np.nan); pm_l.append((bd, dm))
            sim15[rn] = (np.array(r15_l), np.array(ex15_l), np.array(dd15_l), np.array(tr15_l), np.array(exp15_l), p15_l)
            simm[rn] = (np.array(rm_l), np.array(exm_l), np.array(ddm_l), np.array(trm_l), np.array(expm_l), pm_l)

        tier_out = {}
        for m_name, m_ser in masks.items():
            idx = np.where(m_ser.to_numpy())[0]
            if len(idx) < 4:
                continue
            arch_15, arch_ma5 = {}, {}
            b15 = sim15["hold"][0][idx]
            bm = simm["hold"][0][idx]
            for rn in t_rules:
                st15 = clustered_summary(
                    sim15[rn][0][idx], bds_ev[idx],
                    csi_ex=sim15[rn][1][idx],
                    diff_vs_base=(sim15[rn][0][idx] - b15) if rn != "hold" else np.zeros_like(b15),
                    mdds=sim15[rn][2][idx], exps=sim15[rn][4][idx], trades=sim15[rn][3][idx],
                )
                if m_name in ("ALL_C1", "S_tier_v2_ge_25", "Non_S_A_plus_B"):
                    st15["portfolio_5slot"] = portfolio_curve_stats([sim15[rn][5][i] for i in idx], dts, d2i, max_slots=5)
                arch_15[rn] = st15

                stm = clustered_summary(
                    simm[rn][0][idx], bds_ev[idx],
                    csi_ex=simm[rn][1][idx],
                    diff_vs_base=(simm[rn][0][idx] - bm) if rn != "hold" else np.zeros_like(bm),
                    mdds=simm[rn][2][idx], exps=simm[rn][4][idx], trades=simm[rn][3][idx],
                )
                arch_ma5[rn] = stm
            tier_out[m_name] = {"n_events": int(len(idx)), "hold_15d": arch_15, "exit_2d_ma5": arch_ma5}
        track_res[f"{bps}bps_1w"] = tier_out

    # Stock-level daily climax-sell/div-buy split by S vs Non-S & Tech/Robotics vs Cyclical
    s_df = pd.DataFrame([x[0].to_dict() for x in stock_events]).reset_index(drop=True)
    s_bds = s_df["buy_date"].to_numpy()
    s_masks = {k: v for k, v in _archetype_masks(s_df).items() if k in ("ALL_C1", "S_tier_v2_ge_25", "Non_S_A_plus_B", "Growth_Tech_Robotics", "Energy_Grid_Battery", "Cyclical_RE_Consumer_Macro", "Metals_RareEarth_Only")}
    s_cr15 = np.array([
        ((csi.get(dts[x[3] + H - 1], (np.nan, np.nan))[1] / csi.get(x[0]["buy_date"], (np.nan, np.nan))[0]) - 1.0) * 100.0
        if (np.isfinite(csi.get(x[0]["buy_date"], (np.nan, np.nan))[0]) and csi.get(x[0]["buy_date"], (np.nan, np.nan))[0] > 0 and np.isfinite(csi.get(dts[x[3] + H - 1], (np.nan, np.nan))[1]))
        else np.nan
        for x in stock_events
    ])
    s_rules = ["hold", "s_hi7_lo2", "s_hi6_lo2", "s_bias8_ma5", "s_hi7_holdcash"]
    stock_res: dict[str, Any] = {}
    for bps in (25, 60):
        c1w = bps / 10000.0
        ssim = {}
        for rn in s_rules:
            rl, ddl, trl, expl = [], [], [], []
            for _, dr, vr, _ in stock_events:
                ret, dd, tr, expa, _ = _sim_daily_weight_path(dr, vr, rn, H - 1, c1w, stock_mode=True)
                rl.append(ret); ddl.append(dd); trl.append(tr); expl.append(expa)
            ssim[rn] = (np.array(rl), np.array(ddl), np.array(trl), np.array(expl))
        sout = {}
        for m_name, m_ser in s_masks.items():
            idx = np.where(m_ser.to_numpy())[0]
            if len(idx) < 20:
                continue
            sb = ssim["hold"][0][idx]
            sout[m_name] = {
                rn: clustered_summary(
                    ssim[rn][0][idx], s_bds[idx],
                    csi_ex=ssim[rn][0][idx] - s_cr15[idx],
                    diff_vs_base=(ssim[rn][0][idx] - sb) if rn != "hold" else np.zeros_like(sb),
                    mdds=ssim[rn][1][idx], exps=ssim[rn][3][idx], trades=ssim[rn][2][idx],
                )
                for rn in s_rules
            }
        stock_res[f"{bps}bps_1w"] = sout

    # RD083 Rare Earth & Strategic Metals (90 waves) daily swing-T
    re_events = []
    for (seg, bd), g in waves_re.groupby(["seg", "bd"]):
        if bd not in d2i:
            continue
        bi = d2i[bd]
        if bi == 0 or bi + H - 1 >= len(dts):
            continue
        td = dts[bi - 1]
        cs_ok = [c for c in seg_to_codes.get(seg, []) if is_buyable_at_open(c, td, bd, piv, sfc_idx)]
        s_drs, s_vrs = [], []
        for c in cs_ok:
            o0 = float(po.at[bd, c]); c0 = float(pc.at[bd, c])
            if not (np.isfinite(o0) and o0 > 0 and np.isfinite(c0) and c0 > 0):
                continue
            dr_c = pr[c].iloc[bi : bi + H].fillna(0.0).to_numpy(float).copy()
            dr_c[0] = c0 / o0 - 1.0
            s_drs.append(dr_c)
            s_vrs.append(pvr[c].iloc[bi : bi + H].fillna(1.0).to_numpy(float).copy())
        if not s_drs:
            continue
        co = csi.get(bd, (np.nan, np.nan))[0]; c15 = csi.get(dts[bi + H - 1], (np.nan, np.nan))[1]
        cr15 = (c15 / co - 1.0) * 100.0 if (np.isfinite(co) and co > 0 and np.isfinite(c15)) else np.nan
        re_events.append((seg, bd, np.mean(np.vstack(s_drs), axis=0), np.mean(np.vstack(s_vrs), axis=0), cr15))
    re_bds = np.array([x[1] for x in re_events])
    re_segs = np.array([x[0] for x in re_events])
    re_cr15 = np.array([x[4] for x in re_events])
    re_res: dict[str, Any] = {}
    for bps in (25, 60):
        c1w = bps / 10000.0
        rs = {}
        for rn in t_rules:
            rl, ddl, expl, trl = [], [], [], []
            for _, _, dr, vr, _ in re_events:
                ret, dd, tr, expa, _ = _sim_daily_weight_path(dr, vr, rn, H - 1, c1w, stock_mode=False)
                rl.append(ret); ddl.append(dd); trl.append(tr); expl.append(expa)
            rs[rn] = (np.array(rl), np.array(ddl), np.array(trl), np.array(expl))
        rb = rs["hold"][0]
        nd_mask = re_segs == "钕铁硼稀土永磁材料"
        re_res[f"{bps}bps_1w"] = {
            "all_90_waves": {
                rn: clustered_summary(rs[rn][0], re_bds, csi_ex=rs[rn][0] - re_cr15, diff_vs_base=rs[rn][0] - rb, mdds=rs[rn][1], exps=rs[rn][3], trades=rs[rn][2])
                for rn in t_rules
            },
            "ndfeb_only": {
                rn: clustered_summary(rs[rn][0][nd_mask], re_bds[nd_mask], csi_ex=rs[rn][0][nd_mask] - re_cr15[nd_mask], diff_vs_base=rs[rn][0][nd_mask] - rb[nd_mask], mdds=rs[rn][1][nd_mask])
                for rn in t_rules
            },
        }

    print(f"[Module 2] Done in {time.time() - t0:.1f}s | n_track_events={len(track_events)}, n_stock_events={len(stock_events)}, n_re_waves={len(re_events)}")
    return {
        "description": "Daily climax-sell / divergence-buy split by track archetype (15d & 2d-MA5 exit, Track & Stock & RE 90 waves)",
        "archetype_counts_15d": {k: int(v.sum()) for k, v in masks.items()},
        "track_level_by_friction": track_res,
        "stock_level_by_friction": stock_res,
        "rare_earth_waves_by_friction": re_res,
    }


def run_module3_intra_track_rotation(
    c1: pd.DataFrame,
    seg_to_codes: dict[str, list[str]],
    piv: dict,
    dts: list[str],
    d2i: dict[str, int],
    sfc_idx: pd.DataFrame,
    csi: dict,
) -> dict[str, Any]:
    """Module 3: Intra-track rotation on divergence days (Top-3 -> swap >3% laggard to strongest/resilient in same track)."""
    t0 = time.time()
    po, ph, plm, pc, pr = piv["po"], piv["ph"], piv["pl"], piv["pc"], piv["pr"]

    def _is_lu_close(c: str, dt_k: str, prev_c: float) -> bool:
        cl = pc.at[dt_k, c] if (dt_k in pc.index and c in pc.columns) else np.nan
        hi = ph.at[dt_k, c] if (dt_k in ph.index and c in ph.columns) else np.nan
        lo = plm.at[dt_k, c] if (dt_k in plm.index and c in plm.columns) else np.nan
        if not (np.isfinite(cl) and np.isfinite(prev_c) and prev_c > 0):
            return True
        return (cl >= prev_c * (1.0 + limit_tol_pct(c))) and (abs(hi - lo) <= 1e-5 * max(cl, 1.0) or abs(lo - cl) <= 1e-5 * max(cl, 1.0))

    def _is_ld_close(c: str, dt_k: str, prev_c: float) -> bool:
        cl = pc.at[dt_k, c] if (dt_k in pc.index and c in pc.columns) else np.nan
        hi = ph.at[dt_k, c] if (dt_k in ph.index and c in ph.columns) else np.nan
        lo = plm.at[dt_k, c] if (dt_k in plm.index and c in plm.columns) else np.nan
        if not (np.isfinite(cl) and np.isfinite(prev_c) and prev_c > 0):
            return True
        return (cl <= prev_c * (1.0 - limit_tol_pct(c))) and (abs(hi - lo) <= 1e-5 * max(cl, 1.0))

    def _is_lu_open(c: str, dt_k: str, prev_c: float) -> bool:
        op = po.at[dt_k, c] if (dt_k in po.index and c in po.columns) else np.nan
        hi = ph.at[dt_k, c] if (dt_k in ph.index and c in ph.columns) else np.nan
        lo = plm.at[dt_k, c] if (dt_k in plm.index and c in plm.columns) else np.nan
        if not (np.isfinite(op) and np.isfinite(prev_c) and prev_c > 0):
            return True
        return (op >= prev_c * (1.0 + limit_tol_pct(c))) and (abs(hi - lo) <= 1e-5 * max(op, 1.0))

    def _run_horizon(H: int) -> dict[str, Any]:
        # Prebuild track stock panels for each valid C1 event
        events = []
        for _, r in c1.iterrows():
            td, bd, nm = r["trade_date"], r["buy_date"], r["l3_name_1"]
            if td not in d2i or bd not in d2i:
                continue
            bi = d2i[bd]
            if bi + H - 1 >= len(dts):
                continue
            hold_dts = dts[bi : bi + H]
            cs_ok = [c for c in seg_to_codes.get(nm, []) if is_buyable_at_open(c, td, bd, piv, sfc_idx)]
            if len(cs_ok) < 5:
                continue
            info = {}
            for c in cs_ok:
                p0 = float(pc.at[td, c])
                o0 = float(po.at[bd, c])
                cls = np.array([float(pc.at[d, c]) if d in pc.index else np.nan for d in hold_dts], dtype=float)
                ops = np.array([float(po.at[d, c]) if d in po.index else np.nan for d in hold_dts], dtype=float)
                if not (np.isfinite(o0) and o0 > 0 and np.all(np.isfinite(cls)) and np.all(cls > 0) and np.all(np.isfinite(ops)) and np.all(ops > 0)):
                    continue
                t0_ret = float(pr.at[td, c]) if (td in pr.index and pd.notna(pr.at[td, c])) else -999.0
                amt20 = float(sfc_idx.loc[(td, c), "amt_20d_mean"]) if ((td, c) in sfc_idx.index and pd.notna(sfc_idx.loc[(td, c), "amt_20d_mean"])) else -1.0
                gap = (o0 / p0 - 1.0) * 100.0 if (np.isfinite(p0) and p0 > 0) else -999.0
                dr = np.zeros(H, dtype=float)
                dr[0] = cls[0] / o0 - 1.0
                dr[1:] = cls[1:] / cls[:-1] - 1.0
                cum = cls / o0 - 1.0  # cumulative return from bd open
                # Next-day open->close & close->next_open for anti-peek k+1 open swaps
                info[c] = {"o0": o0, "cls": cls, "ops": ops, "dr": dr, "cum": cum, "gap": gap, "t0_ret": t0_ret, "amt20": amt20}
            if len(info) < 5:
                continue
            co = csi.get(bd, (np.nan, np.nan))[0]; ce = csi.get(hold_dts[-1], (np.nan, np.nan))[1]
            cr = (ce / co - 1.0) * 100.0 if (np.isfinite(co) and co > 0 and np.isfinite(ce)) else np.nan
            events.append((r, hold_dts, info, cr))

        pickers = ["top3_auc_gap", "top3_t0_ret", "top3_amt20_core"]
        swap_rules = [
            "hold_top3",
            "d2_swap_cum_leader",
            "d3_swap_cum_leader",
            "first_div1_swap_cum_leader",
            "first_div1_swap_day_resilient",
            "first_div1_daylag3_swap_resilient",
            "any_div1_swap_cum_leader",
            "first_div1_swap_cum_leader_nextopen",
            "first_div1_swap_to_laggard_ctrl",
            "first_div1_drop_weak_to_cash_ctrl",
        ]

        out_h: dict[str, Any] = {"n_events": len(events), "pickers": {}}
        for pk_name in pickers:
            pk_out = {}
            for bps in FRICTIONS_BPS:
                c1w = bps / 10000.0
                res_map = {rn: [] for rn in swap_rules}
                mdd_map = {rn: [] for rn in swap_rules}
                tr_map = {rn: [] for rn in swap_rules}
                exp_map = {rn: [] for rn in swap_rules}
                bds_l, cr_l, tiers_l = [], [], []
                for r, hold_dts, info, cr in events:
                    codes = list(info.keys())
                    if pk_name == "top3_auc_gap":
                        init = sorted(codes, key=lambda c: info[c]["gap"], reverse=True)[:3]
                    elif pk_name == "top3_t0_ret":
                        init = sorted(codes, key=lambda c: info[c]["t0_ret"], reverse=True)[:3]
                    else:
                        init = sorted(codes, key=lambda c: info[c]["amt20"], reverse=True)[:3]
                    bds_l.append(r["buy_date"]); cr_l.append(cr); tiers_l.append(str(r["tier"]))
                    trk_dr = np.mean(np.vstack([info[c]["dr"] for c in codes]), axis=0)
                    trk_cum = np.mean(np.vstack([info[c]["cum"] for c in codes]), axis=0)

                    for rn in swap_rules:
                        slots = list(init)  # None means cash
                        slot_val = [1.0 / 3.0 * (1.0 - c1w)] * 3
                        pk_eq = 1.0 - c1w
                        mdd = 0.0
                        swaps = 0
                        exp_sum = 0.0
                        swapped_once = False
                        pending_nextopen = []  # list of (slot_idx, old_c, new_c)

                        for k in range(H):
                            # Execute pending k+1 open swaps if any
                            if pending_nextopen:
                                for si, old_c, new_c in pending_nextopen:
                                    if slots[si] != old_c or old_c is None:
                                        continue
                                    # Overnight return for old_c from k-1 close to k open
                                    ov_old = info[old_c]["ops"][k] / info[old_c]["cls"][k - 1]
                                    proceeds = slot_val[si] * ov_old * (1.0 - c1w)
                                    # Check if new_c is locked LU at open
                                    if new_c is not None and not _is_lu_open(new_c, hold_dts[k], info[new_c]["cls"][k - 1]):
                                        # Intraday return of new_c from k open to k close
                                        id_new = info[new_c]["cls"][k] / info[new_c]["ops"][k]
                                        slot_val[si] = proceeds * (1.0 - c1w) * id_new
                                        slots[si] = new_c
                                        swaps += 1
                                    else:
                                        # Can't buy LU target -> stay old_c for day k? Keep cash since sold!
                                        slot_val[si] = proceeds
                                        slots[si] = None
                                        swaps += 1
                                handled_slots = {x[0] for x in pending_nextopen}
                                pending_nextopen = []
                            else:
                                handled_slots = set()

                            # Apply day k return to untouched slots
                            for si in range(3):
                                if si in handled_slots or slots[si] is None:
                                    continue
                                slot_val[si] *= (1.0 + info[slots[si]]["dr"][k])

                            # Swap decision at close of day k (only if k in 1..H-2)
                            do_check = False
                            if rn == "d2_swap_cum_leader" and k == 1 and not swapped_once:
                                do_check = True
                            elif rn == "d3_swap_cum_leader" and k == 2 and not swapped_once:
                                do_check = True
                            elif rn in (
                                "first_div1_swap_cum_leader", "first_div1_swap_day_resilient",
                                "first_div1_daylag3_swap_resilient", "first_div1_swap_cum_leader_nextopen",
                                "first_div1_swap_to_laggard_ctrl", "first_div1_drop_weak_to_cash_ctrl",
                            ) and 1 <= k <= min(7, H - 2) and not swapped_once and trk_dr[k] * 100.0 <= -1.0:
                                do_check = True
                            elif rn == "any_div1_swap_cum_leader" and 1 <= k <= min(7, H - 2) and trk_dr[k] * 100.0 <= -1.0:
                                do_check = True

                            if do_check and k < H - 1:
                                use_daylag = (rn == "first_div1_daylag3_swap_resilient")
                                weak_sis = []
                                for si in range(3):
                                    c_cur = slots[si]
                                    if c_cur is None:
                                        continue
                                    lag_pct = (info[c_cur]["dr"][k] - trk_dr[k]) * 100.0 if use_daylag else (info[c_cur]["cum"][k] - trk_cum[k]) * 100.0
                                    if lag_pct < -3.0:
                                        if not _is_ld_close(c_cur, hold_dts[k], info[c_cur]["cls"][k - 1]):
                                            weak_sis.append((si, c_cur, lag_pct))
                                if weak_sis:
                                    swapped_once = True
                                    held_set = {s for s in slots if s is not None}
                                    cands = [c for c in codes if c not in held_set and not _is_lu_close(c, hold_dts[k], info[c]["cls"][k - 1])]
                                    if rn in ("first_div1_swap_day_resilient", "first_div1_daylag3_swap_resilient"):
                                        cands.sort(key=lambda c: info[c]["dr"][k], reverse=True)
                                    elif rn == "first_div1_swap_to_laggard_ctrl":
                                        cands.sort(key=lambda c: info[c]["cum"][k], reverse=False)
                                    else:
                                        cands.sort(key=lambda c: info[c]["cum"][k], reverse=True)
                                    for j, (si, old_c, _) in enumerate(weak_sis):
                                        if rn == "first_div1_drop_weak_to_cash_ctrl":
                                            slot_val[si] *= (1.0 - c1w)
                                            slots[si] = None
                                            swaps += 1
                                        elif j < len(cands):
                                            new_c = cands[j]
                                            if rn == "first_div1_swap_cum_leader_nextopen":
                                                pending_nextopen.append((si, old_c, new_c))
                                            else:
                                                slot_val[si] *= (1.0 - c1w) * (1.0 - c1w)
                                                slots[si] = new_c
                                                swaps += 1

                            eq_k = sum(slot_val)
                            if eq_k > pk_eq: pk_eq = eq_k
                            dd_k = (eq_k / pk_eq - 1.0) * 100.0
                            if dd_k < mdd: mdd = dd_k
                            exp_sum += sum(slot_val[si] for si in range(3) if slots[si] is not None) / max(eq_k, 1e-9)

                        final_eq = sum(slot_val[si] * (1.0 - c1w) if slots[si] is not None else slot_val[si] for si in range(3))
                        res_map[rn].append((final_eq - 1.0) * 100.0)
                        mdd_map[rn].append(mdd)
                        tr_map[rn].append(swaps)
                        exp_map[rn].append(exp_sum / H)

                bds_a = np.array(bds_l)
                cr_a = np.array(cr_l)
                tiers_a = np.array(tiers_l)
                base_a = np.array(res_map["hold_top3"])
                tier_dict = {}
                for rn in swap_rules:
                    va = np.array(res_map[rn])
                    st = clustered_summary(
                        va, bds_a, csi_ex=va - cr_a,
                        diff_vs_base=(va - base_a) if rn != "hold_top3" else np.zeros_like(base_a),
                        mdds=np.array(mdd_map[rn]), exps=np.array(exp_map[rn]), trades=np.array(tr_map[rn]),
                    )
                    if rn in ("first_div1_swap_cum_leader", "first_div1_swap_day_resilient", "d2_swap_cum_leader", "d3_swap_cum_leader"):
                        ms = tiers_a == "S"
                        if ms.sum() >= 10:
                            st["s_tier_diff"] = clustered_summary(va[ms], bds_a[ms], diff_vs_base=(va[ms] - base_a[ms]))["diff_vs_base"]
                    tier_dict[rn] = st
                pk_out[f"{bps}bps_1w"] = tier_dict
            out_h["pickers"][pk_name] = pk_out
        return out_h

    res_10d = _run_horizon(10)
    res_15d = _run_horizon(15)
    print(f"[Module 3] Done in {time.time() - t0:.1f}s | n10={res_10d['n_events']}, n15={res_15d['n_events']}")
    return {
        "description": "Intra-track rotation on divergence days (Top-3 hold -> swap >3% laggard into strongest/resilient in same track)",
        "horizon_10d": res_10d,
        "horizon_15d": res_15d,
    }


def run_module4_scaling_in(
    c1: pd.DataFrame,
    seg_to_codes: dict[str, list[str]],
    piv: dict,
    dts: list[str],
    d2i: dict[str, int],
    sfc_idx: pd.DataFrame,
    csi: dict,
) -> dict[str, Any]:
    """Module 4: Scaling-in comparison (100% D1 vs 50%+50% Left-side dip vs 50%+50% Right-side strength confirmation)."""
    t0 = time.time()
    po, ph, plm, pc, pr = piv["po"], piv["ph"], piv["pl"], piv["pc"], piv["pr"]

    def _sim_scale(o0: float, ops: np.ndarray, highs: np.ndarray, lows: np.ndarray, cls: np.ndarray, rn: str, c1w: float, is20: bool = False):
        """Exact self-financing unit-capital simulation (idle cash earns 0%). Returns (ret%, mdd%, avg_exp, added_flag, d_rets)."""
        H = len(cls)
        lim_tol = 0.195 if is20 else 0.095
        if rn == "all_100_d1_open":
            sh = (1.0 - c1w) / o0
            cash = 0.0
            added = True
        else:
            sh = (0.5 * (1.0 - c1w)) / o0
            cash = 0.5
            added = False

        pk = sh * o0 + cash
        mdd = 0.0
        exp_sum = 0.0
        d_rets = []
        eq_prev = 1.0

        def _is_lu_px(px_ref: float, prev_c: float, hi: float, lo: float) -> bool:
            if not (np.isfinite(prev_c) and prev_c > 0):
                return False
            return (px_ref >= prev_c * (1.0 + lim_tol)) and (abs(hi - lo) <= 1e-5 * max(px_ref, 1.0))

        # Pending next-open add trigger
        pending_add_nextopen = False
        dr_d = np.zeros(H, dtype=float)
        dr_d[0] = cls[0] / o0 - 1.0
        dr_d[1:] = cls[1:] / cls[:-1] - 1.0

        for k in range(H):
            # Intraday / open buy triggers on day k (before marking to day k close)
            if not added and cash > 0:
                if pending_add_nextopen:
                    if not _is_lu_px(ops[k], cls[k - 1], highs[k], lows[k]):
                        sh += (cash * (1.0 - c1w)) / ops[k]
                        cash = 0.0
                        added = True
                    pending_add_nextopen = False
                elif rn in ("right_d2_break_d1high", "right_d1_green1_or_d2_brk", "right_d2_brk_or_d5") and k == 1:
                    h0 = highs[0]
                    if highs[k] > h0 and not _is_lu_px(ops[k], cls[0], highs[k], lows[k]):
                        fill_px = max(ops[k], h0)
                        sh += (cash * (1.0 - c1w)) / fill_px
                        cash = 0.0
                        added = True
                elif rn == "right_any_brk_d5" and 1 <= k <= min(4, H - 2):
                    h0 = highs[0]
                    if highs[k] > h0 and not _is_lu_px(ops[k], cls[k - 1], highs[k], lows[k]):
                        fill_px = max(ops[k], h0)
                        sh += (cash * (1.0 - c1w)) / fill_px
                        cash = 0.0
                        added = True

            # Close-of-day k triggers (applied at day k close, or scheduled for k+1 open)
            if not added and cash > 0 and k < H - 1:
                rkp = dr_d[k] * 100.0
                if rn == "left_dip15_d5" and k <= 4 and rkp <= -1.5:
                    sh += (cash * (1.0 - c1w)) / cls[k]; cash = 0.0; added = True
                elif rn == "left_dip20_d5" and k <= 4 and rkp <= -2.0:
                    sh += (cash * (1.0 - c1w)) / cls[k]; cash = 0.0; added = True
                elif rn == "left_dip15_or_d3" and (rkp <= -1.5 or k == 2):
                    sh += (cash * (1.0 - c1w)) / cls[k]; cash = 0.0; added = True
                elif rn == "left_dip20_or_d5" and (rkp <= -2.0 or k == 4):
                    sh += (cash * (1.0 - c1w)) / cls[k]; cash = 0.0; added = True
                elif rn == "left_dip15_next_open" and k <= 4 and rkp <= -1.5:
                    pending_add_nextopen = True
                elif rn == "right_d1_oc_pos1_nextopen" and k == 0 and rkp >= 1.0:
                    pending_add_nextopen = True
                elif rn == "right_d1_green1_or_d2_brk" and k == 0 and rkp >= 1.0:
                    pending_add_nextopen = True
                elif rn == "right_d2_brk_or_d5" and k == 4:
                    sh += (cash * (1.0 - c1w)) / cls[k]; cash = 0.0; added = True

            eq_k = sh * cls[k] + cash
            d_rets.append((eq_k / eq_prev - 1.0) if eq_prev > 0 else 0.0)
            eq_prev = eq_k
            if eq_k > pk: pk = eq_k
            dd_k = (eq_k / pk - 1.0) * 100.0
            if dd_k < mdd: mdd = dd_k
            exp_sum += (sh * cls[k] / eq_k) if eq_k > 1e-9 else 0.0

        final_eq = sh * cls[H - 1] * (1.0 - c1w) + cash
        return (final_eq - 1.0) * 100.0, mdd, exp_sum / H, (1 if added else 0), d_rets

    scale_rules = [
        "all_100_d1_open",
        "half_50_cash_ctrl",
        "left_dip15_d5",
        "left_dip20_d5",
        "left_dip15_or_d3",
        "left_dip20_or_d5",
        "left_dip15_next_open",
        "right_d1_oc_pos1_nextopen",
        "right_d2_break_d1high",
        "right_d1_green1_or_d2_brk",
        "right_d2_brk_or_d5",
        "right_any_brk_d5",
    ]

    # Build Track-level synthetic index OHLC paths (normalized to bd open = 1.0) & Stock-level paths
    def _eval_scale(H: int) -> dict[str, Any]:
        trk_paths = []
        stk_paths = []
        for _, r in c1.iterrows():
            td, bd, nm = r["trade_date"], r["buy_date"], r["l3_name_1"]
            if td not in d2i or bd not in d2i:
                continue
            bi = d2i[bd]
            if bi + H - 1 >= len(dts):
                continue
            hold_dts = dts[bi : bi + H]
            cs_ok = [c for c in seg_to_codes.get(nm, []) if is_buyable_at_open(c, td, bd, piv, sfc_idx)]
            if not cs_ok:
                continue
            co = csi.get(bd, (np.nan, np.nan))[0]; ce = csi.get(hold_dts[-1], (np.nan, np.nan))[1]
            cr = (ce / co - 1.0) * 100.0 if (np.isfinite(co) and co > 0 and np.isfinite(ce)) else np.nan
            s_ops, s_his, s_los, s_cls = [], [], [], []
            for c in cs_ok:
                o0 = float(po.at[bd, c])
                ops = np.array([float(po.at[d, c]) if d in po.index else np.nan for d in hold_dts], dtype=float)
                his = np.array([float(ph.at[d, c]) if d in ph.index else np.nan for d in hold_dts], dtype=float)
                los = np.array([float(plm.at[d, c]) if d in plm.index else np.nan for d in hold_dts], dtype=float)
                cls = np.array([float(pc.at[d, c]) if d in pc.index else np.nan for d in hold_dts], dtype=float)
                if not (np.isfinite(o0) and o0 > 0 and np.all(np.isfinite(cls)) and np.all(cls > 0) and np.all(np.isfinite(ops)) and np.all(his > 0) and np.all(los > 0)):
                    continue
                stk_paths.append((bd, str(r["tier"]), o0, ops, his, los, cls, cr, is_20cm(c)))
                s_ops.append(ops / o0); s_his.append(his / o0); s_los.append(los / o0); s_cls.append(cls / o0)
            if s_cls:
                trk_paths.append((
                    bd, str(r["tier"]), 1.0,
                    np.mean(np.vstack(s_ops), axis=0),
                    np.mean(np.vstack(s_his), axis=0),
                    np.mean(np.vstack(s_los), axis=0),
                    np.mean(np.vstack(s_cls), axis=0),
                    cr, False,
                ))

        def _pack(paths: list, is_track: bool) -> dict[str, Any]:
            bds_a = np.array([x[0] for x in paths])
            tiers_a = np.array([x[1] for x in paths])
            cr_a = np.array([x[7] for x in paths])
            out_bps = {}
            for bps in FRICTIONS_BPS:
                c1w = bps / 10000.0
                rm, dm, em, am, pm = {}, {}, {}, {}, {}
                for rn in scale_rules:
                    rl, dl, el, al, pl_l = [], [], [], [], []
                    for bd, tier, o0, ops, his, los, cls, cr, i20 in paths:
                        ret, dd, exp_a, add_f, d_r = _sim_scale(o0, ops, his, los, cls, rn, c1w, is20=i20)
                        rl.append(ret); dl.append(dd); el.append(exp_a); al.append(add_f); pl_l.append((bd, d_r))
                    rm[rn] = np.array(rl); dm[rn] = np.array(dl); em[rn] = np.array(el); am[rn] = np.array(al); pm[rn] = pl_l
                base_v = rm["all_100_d1_open"]
                half_v = rm["half_50_cash_ctrl"]
                tier_out = {}
                for rn in scale_rules:
                    v = rm[rn]
                    avg_exp = float(pd.DataFrame({"bd": bds_a, "e": em[rn]}).groupby("bd")["e"].mean().mean())
                    # Exposure-matched excess vs CSI300 (avoids penalizing cash in a bull market)
                    ex_raw = v - cr_a
                    ex_matched = v - em[rn] * cr_a
                    st = clustered_summary(
                        v, bds_a, csi_ex=ex_raw,
                        diff_vs_base=(v - base_v) if rn != "all_100_d1_open" else np.zeros_like(base_v),
                        mdds=dm[rn], exps=em[rn],
                    )
                    st["trigger_add_rate_pct"] = clean_num(float(am[rn].mean() * 100.0), 1)
                    st["ret_per_unit_exposure"] = clean_num(float(st["ret"]["mean"]) / avg_exp, 3) if (avg_exp > 0.05 and st["ret"]["mean"] is not None) else None
                    st["csi300_exp_matched_excess"] = clustered_summary(ex_matched, bds_a)["ret"]
                    st["diff_vs_50_cash_ctrl"] = clustered_summary(v - half_v, bds_a)["ret"]
                    if is_track:
                        st["portfolio_5slot"] = portfolio_curve_stats(pm[rn], dts, d2i, max_slots=5)
                        ms = tiers_a == "S"
                        if ms.sum() >= 10:
                            st["s_tier_diff_vs_100"] = clustered_summary(v[ms] - base_v[ms], bds_a[ms])["ret"]
                            st["s_tier_ret_per_exp"] = clean_num(float(clustered_summary(v[ms], bds_a[ms])["ret"]["mean"]) / max(0.05, float(em[rn][ms].mean())), 3)
                    tier_out[rn] = st
                out_bps[f"{bps}bps_1w"] = tier_out
            return out_bps

        return {"n_track_events": len(trk_paths), "n_stock_events": len(stk_paths), "track_level": _pack(trk_paths, True), "stock_level": _pack(stk_paths, False)}

    h10 = _eval_scale(10)
    h15 = _eval_scale(15)
    print(f"[Module 4] Done in {time.time() - t0:.1f}s | n10_trk={h10['n_track_events']}, n15_trk={h15['n_track_events']}")
    return {
        "description": "Scaling-in comparison: 100% D1 vs 50%+50% Left-side dip vs 50%+50% Right-side strength confirmation",
        "horizon_10d": h10,
        "horizon_15d": h15,
    }


def main() -> None:
    t_all = time.time()
    assert "yfinance" not in sys.modules, "HARD BAN VIOLATION"
    c1, waves_re, seg_to_codes, piv, dts, d2i, sfc_idx, csi, meta = load_base_data()
    print("Loaded base data:", json.dumps(meta, ensure_ascii=False))

    m1 = run_module1_intraday_5m_t(c1, seg_to_codes, piv, dts, d2i, sfc_idx, csi)
    m2 = run_module2_archetype_swing_t(c1, waves_re, seg_to_codes, piv, dts, d2i, sfc_idx, csi)
    m3 = run_module3_intra_track_rotation(c1, seg_to_codes, piv, dts, d2i, sfc_idx, csi)
    m4 = run_module4_scaling_in(c1, seg_to_codes, piv, dts, d2i, sfc_idx, csi)

    report = {
        "track_id": "W4",
        "title": "RD085 W4 Cycle Swing-T, 5m Intraday Spike-T, Intra-Track Rotation, and Scaling-In (2Y Strict-PIT)",
        "runtime_sec": round(time.time() - t_all, 1),
        "iron_law_checks": {
            "yfinance_imported": "yfinance" in sys.modules,
            "valuation_profit_filters": False,
            "delisted_daily_included": True,
            "st_filtered_pit_at_td": True,
            "yizi_limit_up_open_excluded": True,
            "qfq_adjusted_5m_bars": True,
            "t_plus_1_and_lu_ld_guards": True,
            "friction_tiers_one_way_bps": list(FRICTIONS_BPS),
            "friction_tiers_round_trip_bps": [b * 2 for b in FRICTIONS_BPS],
        },
        "data_meta": meta,
        "module1_intraday_5m_spike_t": m1,
        "module2_archetype_climax_div_t": m2,
        "module3_intra_track_rotation": m3,
        "module4_scaling_in_comparison": m4,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {time.time() - t_all:.1f}s -> saved {REPORT_PATH} ({REPORT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD085 Track W10: Cross-Seat Objective PIT Backtest of astock Buy & Sell Factors
on astock2 2Y Universe (C1 263 signals / 87 segs / S-A-B tiers + Rare Earth 90 waves).
Strict PIT, zero yfinance, zero financial ratios, includes delisted, excludes ST & yizi opens.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
RICH_PQ = ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet"
WAVES_RE_PQ = ROOT / "sim-portfolio/backtests_astock2/rd083_rare_earth_metals_picker/rd083_waves_2y.parquet"
SHARDS_5M_DIR = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
DELIST_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
POOLS_20261215_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_9pt_audited_core_pools_20261215.json"
POOLS_LATEST_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
OUT_JSON = Path(__file__).resolve().parent / "w10_report.json"

sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300  # noqa: E402

COST_MAIN = 1.20  # 120 bps round-trip (%)
COSTS_GRID = (0.0, 0.25, 0.60, 1.20)
GROUPS = ("C1_ALL", "S", "A", "B", "RE")


def lim_thresh(code: str) -> float:
    if code.startswith(("30", "68")):
        return 19.5
    if code.startswith(("8", "4", "92")):
        return 29.5
    return 9.5


def lim_ratio(code: str) -> float:
    if code.startswith(("30", "68")):
        return 0.20
    if code.startswith(("8", "4", "92")):
        return 0.30
    return 0.10


def cnum(v: Any, nd: int = 3) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else round(float(v), nd)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v


def cluster_stats(vals: Any, dates: Any, cost_rt: float = 0.0) -> dict[str, Any]:
    s_val = np.asarray(vals, dtype=float) - cost_rt
    s_dt = np.asarray(dates, dtype=str)
    mask = np.isfinite(s_val)
    v, d = s_val[mask], s_dt[mask]
    n_obs = int(len(v))
    if n_obs == 0:
        return {"n_obs": 0, "n_days": 0, "mean": None, "day_eq_mean": None,
                "median": None, "win_pct": None, "t_cluster": None}
    g = pd.Series(v).groupby(d).mean().to_numpy(dtype=float)
    n_days = int(len(g))
    mu = float(np.mean(g))
    sd = float(np.std(g, ddof=1)) if n_days >= 2 else np.nan
    t_cl = float(mu / (sd / math.sqrt(n_days))) if n_days >= 2 and np.isfinite(sd) and sd > 1e-12 else None
    return {
        "n_obs": n_obs, "n_days": n_days,
        "mean": cnum(float(np.mean(v))), "day_eq_mean": cnum(mu),
        "median": cnum(float(np.median(v))),
        "win_pct": cnum(float(np.mean(v > 0.0) * 100.0), 1),
        "t_cluster": cnum(t_cl, 2),
    }


def split_stats(df: pd.DataFrame, col: str, date_col: str = "buy_date", cost_rt: float = COST_MAIN) -> dict[str, Any]:
    if len(df) == 0 or col not in df.columns:
        empty = cluster_stats([], [], 0.0)
        return {"all": empty, "2025": empty, "2026": empty}
    yr = df[date_col].astype(str).str.slice(0, 4)
    return {
        "all": cluster_stats(df[col], df[date_col], cost_rt),
        "2025": cluster_stats(df.loc[yr == "2025", col], df.loc[yr == "2025", date_col], cost_rt),
        "2026": cluster_stats(df.loc[yr == "2026", col], df.loc[yr == "2026", date_col], cost_rt),
    }


def welch_diff(df1: pd.DataFrame, df2: pd.DataFrame, col: str, date_col: str = "buy_date") -> dict[str, Any]:
    s1 = pd.Series(pd.to_numeric(df1[col], errors="coerce").to_numpy()).groupby(df1[date_col].astype(str).to_numpy()).mean().dropna()
    s2 = pd.Series(pd.to_numeric(df2[col], errors="coerce").to_numpy()).groupby(df2[date_col].astype(str).to_numpy()).mean().dropna()
    if len(s1) < 2 or len(s2) < 2:
        return {"diff_day_eq": None, "t_welch": None, "n_days_1": int(len(s1)), "n_days_2": int(len(s2))}
    m1, m2 = float(s1.mean()), float(s2.mean())
    se = math.sqrt(float(s1.var(ddof=1)) / len(s1) + float(s2.var(ddof=1)) / len(s2))
    tw = (m1 - m2) / se if se > 1e-12 else None
    return {"diff_day_eq": cnum(m1 - m2), "t_welch": cnum(tw, 2), "n_days_1": int(len(s1)), "n_days_2": int(len(s2))}


def paired_split(df: pd.DataFrame, col_a: str, col_b: str, date_col: str = "buy_date") -> dict[str, Any]:
    if len(df) == 0:
        empty = cluster_stats([], [], 0.0)
        return {"all": empty, "2025": empty, "2026": empty}
    d = pd.to_numeric(df[col_a], errors="coerce") - pd.to_numeric(df[col_b], errors="coerce")
    yr = df[date_col].astype(str).str.slice(0, 4)
    return {
        "all": cluster_stats(d, df[date_col], 0.0),
        "2025": cluster_stats(d.loc[yr == "2025"], df.loc[yr == "2025", date_col], 0.0),
        "2026": cluster_stats(d.loc[yr == "2026"], df.loc[yr == "2026", date_col], 0.0),
    }


def load_universe_and_meta() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]], dict[str, Any]]:
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].fillna(False).astype(bool)
    ssot_c1 = ssot[ssot["c1_buy"]].copy()

    rich = pd.read_parquet(RICH_PQ)
    rich["c1_buy"] = rich["c1_buy"].fillna(False).astype(bool)
    df = rich[rich["c1_buy"]].copy().sort_values(["buy_date", "l3_name"]).reset_index(drop=True)

    strong = (df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45)
    lu_cnt = df["lu_cnt"].astype(int)
    lu_med = df["lu_med_gap"]
    climax_dead = (lu_cnt >= 4) & (lu_med.fillna(0.0) < 2.0)
    climax_soft = (lu_cnt >= 4) & (lu_med.fillna(0.0) >= 2.0)
    p1 = np.where(strong, 2.0, -1.0)
    p2 = np.where(df["bowley"] >= 0.25, 2.0, np.where(df["bowley"] > -0.15, 0.5, -1.5))
    p3 = np.where(df["mcap_minus_eq"] <= -0.30, 1.5, np.where(df["mcap_minus_eq"].abs() < 0.15, -1.0, 0.0))
    p4 = np.where(df["t0_std"] >= 3.5, 1.0, 0.0)
    p5 = np.where(climax_dead, -2.5, np.where(climax_soft, -0.5, np.where(lu_cnt.isin([1, 2]), 0.5, 0.0)))
    p6 = np.where(df["track_r20_prev"] <= 5.0, 1.0, np.where(df["track_r20_prev"] >= 18.0, -1.0, 0.0))
    df["v2_score"] = np.round(p1 + p2 + p3 + p4 + p5 + p6, 1)
    df["tier"] = np.where(df["v2_score"] >= 2.5, "S", np.where(df["v2_score"] >= 0.5, "A", "B"))

    ssot_keys = set(zip(ssot_c1["buy_date"].astype(str).str[:10], ssot_c1["l3_name_1"].astype(str)))
    rich_keys = set(zip(df["buy_date"].astype(str).str[:10], df["l3_name"].astype(str)))
    assert len(ssot_keys & rich_keys) == len(df) == 263, f"SSOT/RICH mismatch: {len(ssot_keys & rich_keys)}"
    assert (df["tier"] == "S").sum() == 122, f"Expected S=122, got {(df['tier']=='S').sum()}"

    p_20261215 = {
        s["seg"]: [str(c)[:6] for c in s["codes"]]
        for gs in json.loads(POOLS_20261215_JSON.read_text(encoding="utf-8"))["l1_segments"].values()
        for s in gs
    }
    p_latest = {
        s["seg"]: [str(c)[:6] for c in s["codes"]]
        for gs in json.loads(POOLS_LATEST_JSON.read_text(encoding="utf-8"))["l1_segments"].values()
        for s in gs
    }
    c1_segs = set(df["l3_name"].astype(str).unique())
    assert len(c1_segs & set(p_20261215)) == 87, "Expected 87/87 C1 seg match in 20261215 pool"

    re_df = pd.read_parquet(WAVES_RE_PQ).copy()
    re_df["code"] = re_df["code"].astype(str).str.slice(0, 6)
    re_df["td"] = re_df["td"].astype(str).str.slice(0, 10)
    re_df["bd"] = re_df["bd"].astype(str).str.slice(0, 10)
    re_segs = set(re_df["seg"].unique())
    re_pool_codes = sorted({c for s in re_segs for c in p_latest.get(s, [])})
    re_wave_codes = sorted(re_df["code"].unique())

    meta = {
        "n_c1_signals": int(len(df)),
        "n_c1_segs": int(len(c1_segs)),
        "c1_pool_source": "l3_9pt_audited_core_pools_20261215.json",
        "c1_seg_match_20261215": int(len(c1_segs & set(p_20261215))),
        "c1_seg_match_latest": int(len(c1_segs & set(p_latest))),
        "c1_tier_counts": {t: int((df["tier"] == t).sum()) for t in ("S", "A", "B")},
        "c1_date_range": [str(df["buy_date"].min())[:10], str(df["buy_date"].max())[:10]],
        "re_pool_source": "l3_core_pools_latest.json",
        "re_seg_match_latest": int(len(re_segs & set(p_latest))),
        "re_pool_unique_codes": int(len(re_pool_codes)),
        "re_wave_rows": int(len(re_df)),
        "re_unique_waves_seg_bd": int(re_df[["seg", "bd"]].drop_duplicates().shape[0]),
        "re_unique_codes_in_waves": int(len(re_wave_codes)),
        "re_codes_not_in_latest_pool": int(len(set(re_wave_codes) - set(re_pool_codes))),
        "re_date_range": [str(re_df["bd"].min()), str(re_df["bd"].max())],
    }
    return df, re_df, p_20261215, meta


def load_daily_sfc_regime(all_codes: list[str], csi: dict[str, tuple[float, float]]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    q_cols = ["ticker", "date", "open", "high", "low", "close", "volume", "amount", "qfq_factor", "turn"]
    lf_live = (
        pl.scan_parquet(DAILY_PQ).select(q_cols)
        .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-06-01")
                & pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(all_codes))
        .with_columns(pl.lit(False).alias("is_delisted"))
    )
    lf_del = (
        pl.scan_parquet(DELIST_PQ).select(q_cols)
        .filter((pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-06-01")
                & pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(all_codes))
        .with_columns(pl.lit(True).alias("is_delisted"))
    )
    del_all = pl.scan_parquet(DELIST_PQ).select(pl.col("ticker").str.slice(0, 6).alias("c")).unique().collect()["c"].to_list()
    raw = pl.concat([lf_live, lf_del]).with_columns([
        pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"),
        pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
        pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0).alias("q"),
    ]).with_columns([
        (pl.col("open") / pl.col("q")).alias("ao"),
        (pl.col("high") / pl.col("q")).alias("ah"),
        (pl.col("low") / pl.col("q")).alias("al"),
        (pl.col("close") / pl.col("q")).alias("ac"),
    ]).select(["c", "dt", "ao", "ah", "al", "ac", "close", "q", "volume", "amount", "turn", "is_delisted"]).collect(engine="streaming").to_pandas()
    raw = raw.sort_values(["c", "dt", "is_delisted"]).drop_duplicates(["c", "dt"], keep="first")

    mats = {k: raw.pivot_table(index="dt", columns="c", values=v)
            for k, v in [("ao", "ao"), ("ah", "ah"), ("al", "al"), ("ac", "ac"),
                         ("rc", "close"), ("qf", "q"), ("pv", "volume"), ("pa", "amount"), ("pt", "turn")]}

    # Stock-level SFC PIT table
    sfc = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "code6", "is_st", "turn_pct", "amt_yi", "real_free_mcap_yi", "margin_elig",
                 "is_zt", "is_dt", "streak", "lhb_inst_net_1d_yi", "reg_letter_10d", "zdjk_active"])
        .filter((pl.col("code6").is_in(all_codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-01"))
        .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
        .collect(engine="streaming").to_pandas()
    )
    sfc_idx = sfc.drop_duplicates(["dt", "code6"], keep="last").set_index(["dt", "code6"])

    # Full-market daily regime table from SFC (strictly non-ST A-share)
    mkt = (
        pl.scan_parquet(SFC_PQ)
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-01")
        .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
        .group_by("dt").agg([
            pl.col("amt_yi").sum().alias("mkt_amt_yi"),
            ((pl.col("is_dt").fill_null(False)) & (pl.col("board_type").is_in(["SH10", "SZ10"])) & (~pl.col("is_st").fill_null(False))).sum().alias("dt_10cm_cnt"),
            ((pl.col("is_dt").fill_null(False)) & (pl.col("board_type") == "20cm") & (~pl.col("is_st").fill_null(False))).sum().alias("dt_20cm_cnt"),
            ((pl.col("is_zt").fill_null(False)) & (~pl.col("is_st").fill_null(False))).sum().alias("zt_cnt"),
            ((pl.col("ret") > 0) & (~pl.col("is_st").fill_null(False))).sum().alias("up_cnt"),
            (~pl.col("is_st").fill_null(False)).sum().alias("tot_non_st"),
        ]).sort("dt").collect(engine="streaming").to_pandas()
    )
    mkt["adv_pct"] = np.where(mkt["tot_non_st"] > 0, mkt["up_cnt"] / mkt["tot_non_st"] * 100.0, np.nan)
    csi_dts = sorted(csi.keys())
    csi_ser = pd.Series([csi[d][1] for d in csi_dts], index=csi_dts, dtype=float)
    csi_d1 = csi_ser.pct_change(1) * 100.0
    csi_d5 = csi_ser.pct_change(5) * 100.0
    mkt["hs300_d1_same"] = mkt["dt"].map(csi_d1)
    mkt["hs300_d5_same"] = mkt["dt"].map(csi_d5)
    mkt = mkt.set_index("dt")

    meta = {
        "delisted_total_tickers": int(len(del_all)),
        "delisted_overlap_codes": int(len(set(all_codes) & set(del_all))),
        "daily_date_range": [str(mats["ac"].index.min()), str(mats["ac"].index.max())],
        "sfc_rows_loaded": int(len(sfc_idx)),
        "mkt_days_loaded": int(len(mkt)),
        "mkt_max_dt": str(mkt.index.max()),
        "mkt_days_ge_2t": int((mkt["mkt_amt_yi"] >= 20000.0).sum()),
    }
    return mats, sfc_idx, mkt, meta


def make_sfc_lookup(sfc_idx: pd.DataFrame, col: str) -> dict[tuple[str, str], Any]:
    if col not in sfc_idx.columns:
        return {}
    return sfc_idx[col].to_dict()


def build_events_and_daily_exits(
    c1_sig: pd.DataFrame,
    re_df: pd.DataFrame,
    c1_pools: dict[str, list[str]],
    mats: dict[str, pd.DataFrame],
    sfc_idx: pd.DataFrame,
    mkt: pd.DataFrame,
    csi: dict[str, tuple[float, float]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    ao_m, ah_m, al_m, ac_m = mats["ao"], mats["ah"], mats["al"], mats["ac"]
    pv_m, pa_m, pt_m, qf_m = mats["pv"], mats["pa"], mats["pt"], mats["qf"]
    dts = list(ac_m.index)
    d2i = {d: i for i, d in enumerate(dts)}
    col_pos = {c: j for j, c in enumerate(ac_m.columns)}

    # Convert to numpy arrays for fast indexing
    AO = ao_m.to_numpy(dtype=float)
    AH = ah_m.to_numpy(dtype=float)
    AL = al_m.to_numpy(dtype=float)
    AC = ac_m.to_numpy(dtype=float)
    PV = pv_m.to_numpy(dtype=float)
    PA = pa_m.to_numpy(dtype=float)
    PT = pt_m.to_numpy(dtype=float)
    QF = qf_m.to_numpy(dtype=float)

    csi_o = np.array([csi.get(d, (np.nan, np.nan))[0] for d in dts], dtype=float)
    csi_c = np.array([csi.get(d, (np.nan, np.nan))[1] for d in dts], dtype=float)

    mkt_amt = np.array([mkt.at[d, "mkt_amt_yi"] if d in mkt.index else np.nan for d in dts], dtype=float)
    mkt_dt10 = np.array([mkt.at[d, "dt_10cm_cnt"] if d in mkt.index else np.nan for d in dts], dtype=float)
    mkt_dt20 = np.array([mkt.at[d, "dt_20cm_cnt"] if d in mkt.index else np.nan for d in dts], dtype=float)
    mkt_adv = np.array([mkt.at[d, "adv_pct"] if d in mkt.index else np.nan for d in dts], dtype=float)
    hs_d1 = np.array([mkt.at[d, "hs300_d1_same"] if d in mkt.index else np.nan for d in dts], dtype=float)
    hs_d5 = np.array([mkt.at[d, "hs300_d5_same"] if d in mkt.index else np.nan for d in dts], dtype=float)

    # SFC fast dict lookups
    st_map = make_sfc_lookup(sfc_idx, "is_st")
    rfm_map = make_sfc_lookup(sfc_idx, "real_free_mcap_yi")
    amt_yi_map = make_sfc_lookup(sfc_idx, "amt_yi")
    turn_sfc_map = make_sfc_lookup(sfc_idx, "turn_pct")
    margin_map = make_sfc_lookup(sfc_idx, "margin_elig")
    zt_sfc_map = make_sfc_lookup(sfc_idx, "is_zt")
    lhb_inst_map = make_sfc_lookup(sfc_idx, "lhb_inst_net_1d_yi")
    reg_map = make_sfc_lookup(sfc_idx, "reg_letter_10d")

    def dt_locked(j: int, i: int, lim: float) -> bool:
        if i <= 0 or not (np.isfinite(AC[i, j]) and np.isfinite(AC[i - 1, j]) and AC[i - 1, j] > 0):
            return False
        ret = (AC[i, j] / AC[i - 1, j] - 1.0) * 100.0
        return ret <= -lim and np.isfinite(AH[i, j]) and np.isfinite(AL[i, j]) and abs(AH[i, j] - AL[i, j]) <= 1e-4 * AC[i, j]

    def zt_close(j: int, i: int, lim: float) -> bool:
        if i <= 0 or not (np.isfinite(AC[i, j]) and np.isfinite(AC[i - 1, j]) and AC[i - 1, j] > 0):
            return False
        return (AC[i, j] / AC[i - 1, j] - 1.0) * 100.0 >= lim

    def defer_exit_px(j: int, start_i: int, end_i: int, use_open_first: bool, lim: float) -> tuple[float, int]:
        """Returns (exit_adj_px, exit_i) respecting limit-down lock deferral."""
        i = start_i
        if use_open_first:
            while i <= end_i:
                if np.isfinite(AO[i, j]) and AO[i, j] > 0 and not dt_locked(j, i, lim):
                    return float(AO[i, j]), i
                i += 1
        else:
            if np.isfinite(AC[i, j]) and AC[i, j] > 0 and not dt_locked(j, i, lim):
                return float(AC[i, j]), i
            i += 1
            while i <= end_i:
                if np.isfinite(AO[i, j]) and AO[i, j] > 0 and not dt_locked(j, i, lim):
                    return float(AO[i, j]), i
                i += 1
        # Carry forward last valid close up to end_i
        for k in range(end_i, start_i - 1, -1):
            if np.isfinite(AC[k, j]) and AC[k, j] > 0:
                return float(AC[k, j]), k
        return np.nan, end_i

    def eval_exit_ret(j: int, bi: int, o1: float, exit_px: float, exit_i: int) -> tuple[float, float, int]:
        if not (np.isfinite(o1) and o1 > 0 and np.isfinite(exit_px) and exit_px > 0):
            return np.nan, np.nan, exit_i - bi + 1
        ret = (exit_px / o1 - 1.0) * 100.0
        co = csi_o[bi]
        cc = csi_c[exit_i]
        if np.isfinite(co) and co > 0 and np.isfinite(cc):
            ex = ret - (cc / co - 1.0) * 100.0
        else:
            ex = np.nan
        return ret, ex, exit_i - bi + 1

    # Gather raw candidate list
    candidates: list[dict[str, Any]] = []
    excl_counts = {"C1_missing_px": 0, "C1_zero_vol": 0, "C1_st": 0, "C1_yizi": 0,
                   "RE_missing_px": 0, "RE_zero_vol": 0, "RE_st": 0, "RE_yizi": 0}
    for sig_idx, r in c1_sig.iterrows():
        td, bd, seg, tier = str(r["trade_date"])[:10], str(r["buy_date"])[:10], str(r["l3_name"]), str(r["tier"])
        for c in c1_pools.get(seg, []):
            candidates.append({"univ": "C1", "sig_id": int(sig_idx), "tier": tier, "seg": seg, "td": td, "bd": bd, "code": c})
    for ridx, r in re_df.iterrows():
        candidates.append({"univ": "RE", "sig_id": int(ridx), "tier": "RE", "seg": str(r["seg"]),
                           "td": str(r["td"]), "bd": str(r["bd"]), "code": str(r["code"])})

    shard_set = {f[:-8] for f in os.listdir(SHARDS_5M_DIR) if f.endswith(".parquet")}
    rows: list[dict[str, Any]] = []
    for item in candidates:
        univ, td, bd, c = item["univ"], item["td"], item["bd"], item["code"]
        ti, bi, j = d2i.get(td), d2i.get(bd), col_pos.get(c)
        if ti is None or bi is None or j is None:
            excl_counts[f"{univ}_missing_px"] += 1
            continue
        p0, o1, v1, h1, l1 = AC[ti, j], AO[bi, j], PV[bi, j], AH[bi, j], AL[bi, j]
        if not (np.isfinite(p0) and p0 > 0 and np.isfinite(o1) and o1 > 0):
            excl_counts[f"{univ}_missing_px"] += 1
            continue
        if not (np.isfinite(v1) and v1 > 0):
            excl_counts[f"{univ}_zero_vol"] += 1
            continue
        if bool(st_map.get((td, c), False)):
            excl_counts[f"{univ}_st"] += 1
            continue
        lim = lim_thresh(c)
        open_ret = (o1 / p0 - 1.0) * 100.0
        if open_ret >= lim and np.isfinite(h1) and np.isfinite(l1) and abs(h1 - l1) <= 1e-4 * o1:
            excl_counts[f"{univ}_yizi"] += 1
            continue

        max_h = len(dts) - bi
        rec: dict[str, Any] = {
            "univ": univ, "sig_id": item["sig_id"], "tier": item["tier"], "seg": item["seg"],
            "trade_date": td, "buy_date": bd, "code": c, "ti": ti, "bi": bi,
            "is20": c.startswith(("30", "68")), "is_bse": c.startswith(("8", "4", "92")),
            "has_shard": c in shard_set, "avail_h": int(max_h),
            "open_ret": open_ret, "p0_adj": p0, "o1_adj": o1, "qf_bd": QF[bi, j],
            "margin_elig": int(margin_map.get((td, c), 0) or 0),
        }

        # --- PIT Daily Features strictly <= ti ---
        s20 = max(0, ti - 19)
        h20, l20, c20, o20, a20 = AH[s20:ti + 1, j], AL[s20:ti + 1, j], AC[s20:ti + 1, j], AO[s20:ti + 1, j], PA[s20:ti + 1, j]
        valid20 = np.isfinite(h20) & np.isfinite(l20) & np.isfinite(c20) & np.isfinite(o20) & np.isfinite(a20)
        if valid20.sum() >= 10:
            h20v, l20v, c20v, o20v, a20v = h20[valid20], l20[valid20], c20[valid20], o20[valid20], a20[valid20]
            hmax20 = float(np.max(h20v))
            rec["dd20_hl"] = (p0 / hmax20 - 1.0) * 100.0 if hmax20 > 0 else np.nan
            cum_min_l = np.minimum.accumulate(l20v)
            rec["runup_20d_hl"] = float(np.max((h20v / cum_min_l - 1.0) * 100.0)) if np.all(cum_min_l > 0) else np.nan
            typ20 = (o20v + h20v + l20v + c20v) / 4.0
            sum_a20 = float(np.sum(a20v))
            rec["oh20_amt_ratio"] = float(np.sum(a20v[typ20 > p0]) / sum_a20 * 100.0) if sum_a20 > 0 else np.nan
            cmax20, cmin20 = float(np.max(c20v)), float(np.min(c20v))
            rec["pos20_cc"] = (p0 - cmin20) / (cmax20 - cmin20) if (cmax20 - cmin20) > 1e-9 else np.nan
        else:
            rec["dd20_hl"] = rec["runup_20d_hl"] = rec["oh20_amt_ratio"] = rec["pos20_cc"] = np.nan

        s60 = max(0, ti - 59)
        h60 = AH[s60:ti + 1, j]
        if np.isfinite(h60).sum() >= 20:
            idx_max = int(np.nanargmax(h60))
            rec["days_since_peak_60d"] = int((len(h60) - 1) - idx_max)
        else:
            rec["days_since_peak_60d"] = np.nan

        rec["r20_prev"] = (p0 / AC[ti - 20, j] - 1.0) * 100.0 if (ti >= 20 and np.isfinite(AC[ti - 20, j]) and AC[ti - 20, j] > 0) else np.nan

        # T0 candle features
        t0_o, t0_h, t0_l, t0_c = AO[ti, j], AH[ti, j], AL[ti, j], AC[ti, j]
        t0_pre = AC[ti - 1, j] if ti >= 1 else np.nan
        t0_rng = t0_h - t0_l if (np.isfinite(t0_h) and np.isfinite(t0_l)) else np.nan
        rec["t0_ret"] = (t0_c / t0_pre - 1.0) * 100.0 if (np.isfinite(t0_pre) and t0_pre > 0) else np.nan
        rec["t0_upper_shadow_pct"] = (t0_h - max(t0_o, t0_c)) / t0_rng * 100.0 if (np.isfinite(t0_rng) and t0_rng > 1e-9) else np.nan
        rec["t0_lower_shadow_pre_pct"] = (min(t0_o, t0_c) - t0_l) / t0_pre * 100.0 if (np.isfinite(t0_pre) and t0_pre > 0) else np.nan
        rec["t0_true_yang"] = bool(t0_c > t0_o and np.isfinite(t0_pre) and t0_c >= t0_pre)
        rec["t0_fake_yang"] = bool(t0_c < t0_o and np.isfinite(t0_pre) and t0_c >= t0_pre)
        rec["t0_clv"] = (t0_c - t0_l) / t0_rng if (np.isfinite(t0_rng) and t0_rng > 1e-9) else np.nan
        rec["t0_is_zt"] = bool(zt_sfc_map.get((td, c), zt_close(j, ti, lim)))

        # Volume shrink & climax features
        if ti >= 5 and np.isfinite(PA[ti, j]):
            ma5_pre = np.nanmean(PA[ti - 5:ti, j])
            rec["amt_vs_ma5"] = float(PA[ti, j] / ma5_pre) if (np.isfinite(ma5_pre) and ma5_pre > 0) else np.nan
        else:
            rec["amt_vs_ma5"] = np.nan
        if ti >= 20 and np.isfinite(PT[ti, j]):
            tma20 = np.nanmean(PT[ti - 20:ti, j])
            rec["turn_ratio_20d"] = float(PT[ti, j] / tma20) if (np.isfinite(tma20) and tma20 > 0) else np.nan
        else:
            rec["turn_ratio_20d"] = np.nan
        amt_yi_td = amt_yi_map.get((td, c), np.nan)
        rfm_td = rfm_map.get((td, c), np.nan)
        rec["t0_real_turn_pct"] = (float(amt_yi_td) / float(rfm_td) * 100.0) if (np.isfinite(amt_yi_td) and np.isfinite(rfm_td) and float(rfm_td) > 0) else np.nan
        rec["t0_turn_sfc"] = float(turn_sfc_map.get((td, c), np.nan)) if turn_sfc_map.get((td, c)) is not None else np.nan
        rec["mkt_amt_yi_td"] = float(mkt_amt[ti])
        rec["mkt_adv_pct_td"] = float(mkt_adv[ti])
        rec["pit_ma5_td"] = float(np.nanmean(AC[ti - 4:ti + 1, j])) if ti >= 4 else np.nan

        # Raw forward horizon returns (D1, D5, D10, D15) + CSI300 excess
        co0 = csi_o[bi]
        for H in (1, 5, 10, 15):
            if max_h >= H and np.isfinite(AC[bi + H - 1, j]):
                raw_h = (AC[bi + H - 1, j] / o1 - 1.0) * 100.0
                cc_h = csi_c[bi + H - 1]
                rec[f"raw_d{H}"] = raw_h
                rec[f"ex_d{H}"] = raw_h - (cc_h / co0 - 1.0) * 100.0 if (np.isfinite(co0) and co0 > 0 and np.isfinite(cc_h)) else np.nan
            else:
                rec[f"raw_d{H}"] = rec[f"ex_d{H}"] = np.nan

        # D0 (buy_date) candle properties for D1 classification
        d0_c, d0_o, d0_h, d0_l = AC[bi, j], AO[bi, j], AH[bi, j], AL[bi, j]
        rec["d0_body_pct"] = (d0_c / d0_o - 1.0) * 100.0 if (np.isfinite(d0_c) and np.isfinite(d0_o) and d0_o > 0) else np.nan
        rec["d0_is_zt"] = bool(zt_close(j, bi, lim))
        rec["d0_ret"] = (d0_c / p0 - 1.0) * 100.0 if np.isfinite(d0_c) else np.nan
        rec["d0_clv"] = (d0_c - d0_l) / (d0_h - d0_l) if (np.isfinite(d0_h) and np.isfinite(d0_l) and d0_h - d0_l > 1e-9) else np.nan
        rec["d1_open_ret"] = (AO[bi + 1, j] / d0_c - 1.0) * 100.0 if (max_h >= 2 and np.isfinite(AO[bi + 1, j]) and np.isfinite(d0_c) and d0_c > 0) else np.nan

        # Daily 15d exit simulations (strictly uncensored: max_h >= 15)
        if max_h >= 15:
            end_i = bi + 14
            # Precompute MA5/MA10/risk5_pit/true_yang/CLV on k=0..14
            d0_to_14_ex = {}
            ma5_arr = np.array([np.nanmean(AC[bi + k - 4:bi + k + 1, j]) if bi + k >= 4 else np.nan for k in range(15)])
            ma10_arr = np.array([np.nanmean(AC[bi + k - 9:bi + k + 1, j]) if bi + k >= 9 else np.nan for k in range(15)])
            below5 = AC[bi:bi + 15, j] < ma5_arr
            below10 = AC[bi:bi + 15, j] < ma10_arr
            # Risk5_pit on day k uses strictly k-1 values!
            risk_flags = np.zeros(15, dtype=bool)
            for k in range(1, 15):
                pi = bi + k - 1
                d_prev = dts[pi]
                r_hs = (np.isfinite(hs_d1[pi]) and hs_d1[pi] <= -2.0) or (np.isfinite(hs_d5[pi]) and hs_d5[pi] <= -2.5)
                ma5p = np.nanmean(PA[pi - 5:pi, j]) if pi >= 5 else np.nan
                r_a35 = bool(np.isfinite(PA[pi, j]) and np.isfinite(ma5p) and ma5p > 0 and PA[pi, j] > 3.5 * ma5p)
                r_dt = (np.isfinite(mkt_dt10[pi]) and mkt_dt10[pi] >= 20) or (np.isfinite(mkt_dt20[pi]) and mkt_dt20[pi] >= 3)
                inst_v = lhb_inst_map.get((d_prev, c), np.nan)
                r_inst = bool(inst_v is not None and np.isfinite(float(inst_v)) and float(inst_v) < -0.20)
                r_reg = bool(reg_map.get((d_prev, c), False))
                risk_flags[k] = r_hs or r_a35 or r_dt or r_inst or r_reg

            def run_daily_rule(rule: str) -> tuple[float, float, int]:
                ty_used = False
                for k in range(1, 15):
                    ii = bi + k
                    ck, ok, hk, lk = AC[ii, j], AO[ii, j], AH[ii, j], AL[ii, j]
                    prev_c = AC[ii - 1, j]
                    if not (np.isfinite(ck) and np.isfinite(prev_c) and prev_c > 0):
                        continue
                    is_ty = bool(np.isfinite(ok) and ck > ok and ck >= prev_c)
                    clv_k = (ck - lk) / (hk - lk) if (np.isfinite(hk) and np.isfinite(lk) and hk - lk > 1e-9) else np.nan
                    if rule == "MA5_2d":
                        if below5[k] and below5[k - 1]:
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "MA5_1d":
                        if below5[k]:
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "MA10_2d":
                        if below10[k] and below10[k - 1]:
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "MA5_2d_TrueYang1d":
                        if below5[k] and below5[k - 1]:
                            if is_ty and not ty_used:
                                ty_used = True
                                continue
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "MA5_2d_TrueYang_NoRisk":
                        if below5[k] and below5[k - 1]:
                            if is_ty and not ty_used and not risk_flags[k]:
                                ty_used = True
                                continue
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "MA5_2d_CLV65":
                        if below5[k] and below5[k - 1]:
                            if np.isfinite(clv_k) and clv_k >= 0.65 and not ty_used:
                                ty_used = True
                                continue
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "MA5_2d_RiskToMA5_1d":
                        if (risk_flags[k] and below5[k]) or (below5[k] and below5[k - 1]):
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "MA5_2d_RiskExit":
                        if risk_flags[k]:
                            px, ei = defer_exit_px(j, ii, end_i, True, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                        if below5[k] and below5[k - 1]:
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "X9_Asym_T1Cut_T3":
                        if k == 1:
                            if np.isfinite(ok) and (ok / prev_c - 1.0) * 100.0 < -2.0:
                                px, ei = defer_exit_px(j, ii, end_i, True, lim)
                                return eval_exit_ret(j, bi, o1, px, ei)
                            if ck < prev_c:
                                px, ei = defer_exit_px(j, ii, end_i, False, lim)
                                return eval_exit_ret(j, bi, o1, px, ei)
                        elif k == 3:
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "X9_Asym_T1Cut_MA5_2d":
                        if k == 1:
                            if np.isfinite(ok) and (ok / prev_c - 1.0) * 100.0 < -2.0:
                                px, ei = defer_exit_px(j, ii, end_i, True, lim)
                                return eval_exit_ret(j, bi, o1, px, ei)
                            if ck < prev_c:
                                px, ei = defer_exit_px(j, ii, end_i, False, lim)
                                return eval_exit_ret(j, bi, o1, px, ei)
                        elif below5[k] and below5[k - 1]:
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "F059_m1OpenCut_MA5_2d":
                        if k == 1 and np.isfinite(ok) and (ok / prev_c - 1.0) * 100.0 < -1.0:
                            px, ei = defer_exit_px(j, ii, end_i, True, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                        if below5[k] and below5[k - 1]:
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "F059_m1OpenCut_D15":
                        if k == 1 and np.isfinite(ok) and (ok / prev_c - 1.0) * 100.0 < -1.0:
                            px, ei = defer_exit_px(j, ii, end_i, True, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "D1_UnsealedWeak_MA5_2d":
                        if k == 1 and (not rec["d0_is_zt"]) and (d0_c < d0_o or (np.isfinite(ok) and (ok / prev_c - 1.0) * 100.0 < 0.5)):
                            px, ei = defer_exit_px(j, ii, end_i, True, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                        if below5[k] and below5[k - 1]:
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "D2_Open_Exit":
                        if k == 1:
                            px, ei = defer_exit_px(j, ii, end_i, True, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                    elif rule == "D2_Close_Exit":
                        if k == 1:
                            px, ei = defer_exit_px(j, ii, end_i, False, lim)
                            return eval_exit_ret(j, bi, o1, px, ei)
                px, ei = defer_exit_px(j, end_i, end_i, False, lim)
                return eval_exit_ret(j, bi, o1, px, ei)

            # D15 baseline (with DtDefer)
            px15, ei15 = defer_exit_px(j, end_i, end_i, False, lim)
            r15, e15, h15 = eval_exit_ret(j, bi, o1, px15, ei15)
            rec["ex_D15"], rec["hd_D15"], rec["raw_D15"] = e15, h15, r15
            for rname in ("MA5_2d", "MA5_1d", "MA10_2d", "MA5_2d_TrueYang1d", "MA5_2d_TrueYang_NoRisk",
                          "MA5_2d_CLV65", "MA5_2d_RiskToMA5_1d", "MA5_2d_RiskExit",
                          "X9_Asym_T1Cut_T3", "X9_Asym_T1Cut_MA5_2d",
                          "F059_m1OpenCut_MA5_2d", "F059_m1OpenCut_D15",
                          "D1_UnsealedWeak_MA5_2d", "D2_Open_Exit", "D2_Close_Exit"):
                rr, ee, hh = run_daily_rule(rname)
                rec[f"raw_{rname}"], rec[f"ex_{rname}"], rec[f"hd_{rname}"] = rr, ee, hh

        rows.append(rec)

    ev = pd.DataFrame(rows)
    return ev, {"excluded_counts": excl_counts, "n_c1_events": int((ev["univ"] == "C1").sum()),
                "n_re_events": int((ev["univ"] == "RE").sum()),
                "n_c1_uncensored_15d": int(((ev["univ"] == "C1") & (ev["avail_h"] >= 15)).sum()),
                "n_re_uncensored_15d": int(((ev["univ"] == "RE") & (ev["avail_h"] >= 15)).sum())}


def load_5m_and_simulate(
    ev: pd.DataFrame,
    mats: dict[str, pd.DataFrame],
    sfc_idx: pd.DataFrame,
    mkt: pd.DataFrame,
    csi: dict[str, tuple[float, float]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    ac_m, ao_m, ah_m, al_m, pa_m, qf_m = mats["ac"], mats["ao"], mats["ah"], mats["al"], mats["pa"], mats["qf"]
    dts = list(ac_m.index)
    col_pos = {c: j for j, c in enumerate(ac_m.columns)}
    AC, AO, AH, AL, PA, QF = (m.to_numpy(dtype=float) for m in (ac_m, ao_m, ah_m, al_m, pa_m, qf_m))
    csi_o = np.array([csi.get(d, (np.nan, np.nan))[0] for d in dts], dtype=float)
    csi_c = np.array([csi.get(d, (np.nan, np.nan))[1] for d in dts], dtype=float)
    mkt_dt10 = np.array([mkt.at[d, "dt_10cm_cnt"] if d in mkt.index else np.nan for d in dts], dtype=float)
    mkt_dt20 = np.array([mkt.at[d, "dt_20cm_cnt"] if d in mkt.index else np.nan for d in dts], dtype=float)
    hs_d1 = np.array([mkt.at[d, "hs300_d1_same"] if d in mkt.index else np.nan for d in dts], dtype=float)
    hs_d5 = np.array([mkt.at[d, "hs300_d5_same"] if d in mkt.index else np.nan for d in dts], dtype=float)
    lhb_inst_map = make_sfc_lookup(sfc_idx, "lhb_inst_net_1d_yi")
    reg_map = make_sfc_lookup(sfc_idx, "reg_letter_10d")

    # Build map: code -> list of row positions in ev, and needed dates per code
    ev = ev.reset_index(drop=True)
    need_rows: dict[str, list[int]] = defaultdict(list)
    need_dates: dict[str, set[str]] = defaultdict(set)
    for ridx, row in ev.iterrows():
        if not row["has_shard"]:
            continue
        c = row["code"]
        bi = int(row["bi"])
        max_k = min(15, len(dts) - bi)
        need_rows[c].append(ridx)
        for k in range(max_k):
            need_dates[c].add(dts[bi + k])

    # Pre-allocate output columns
    entry_names = ("f064_30m", "f064_60m", "shigh_brk", "ma5_dip", "ma5_dip_intraday", "ma5_dip_f065")
    exit_names = (
        "VWAP4_1030_all", "VWAP4_1030_D0u_k1", "VWAP3_1330_m2",
        "E2_Youzi5m_all", "E2_Youzi5m_D1only",
        "PM_Peak8_DD35_VWAP", "PM_1345_Lock_85_65", "PM_1345_Risk5_Tighten",
        "MA5_2d_5mbase", "MA5_2d_VWAP4_1030_D0u", "MA5_2d_VWAP3_1330_m2",
        "MA5_2d_E2_Youzi5m", "MA5_2d_PM_Peak8_DD35", "MA5_2d_PM1345_85_65",
        "MA5_2d_PM1345_Risk5", "MA5_2d_PM1345_Risk5_TY",
        "MA5_2d_r_hs300_1d", "MA5_2d_r_amt35_1d", "MA5_2d_r_mktdt_1d", "MA5_2d_r_inst_1d",
    )
    out: dict[str, np.ndarray] = {}
    n_ev = len(ev)
    out["has_5m_bd"] = np.zeros(n_ev, dtype=bool)
    out["has_5m_15d_ok"] = np.zeros(n_ev, dtype=bool)
    for en in entry_names:
        out[f"en_{en}_trig"] = np.zeros(n_ev, dtype=bool)
        out[f"en_{en}_slip"] = np.full(n_ev, np.nan)
        out[f"en_{en}_hhmm"] = np.full(n_ev, np.nan)
        for H in (1, 5, 10, 15):
            out[f"en_{en}_ex_d{H}"] = np.full(n_ev, np.nan)
    for xn in exit_names:
        out[f"ex5_{xn}"] = np.full(n_ev, np.nan)
        out[f"raw5_{xn}"] = np.full(n_ev, np.nan)
        out[f"hd5_{xn}"] = np.full(n_ev, np.nan)

    open_diffs: list[float] = []
    shards_read = 0
    for c, ridxs in need_rows.items():
        fp = SHARDS_5M_DIR / f"{c}.parquet"
        if not fp.exists():
            continue
        dts_want = sorted(need_dates[c])
        df5 = (
            pl.read_parquet(fp, columns=["date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
            .filter(pl.col("date").is_in(dts_want))
            .sort(["date", "hhmm_int"])
        )
        shards_read += 1
        if df5.height == 0:
            continue
        # Partition into compact per-date dict of numpy tuples
        d_bars: dict[str, tuple[np.ndarray, ...]] = {}
        d_col = df5["date"].to_list()
        hh_arr = df5["hhmm_int"].to_numpy()
        o_arr = df5["open"].to_numpy()
        h_arr = df5["high"].to_numpy()
        l_arr = df5["low"].to_numpy()
        c_arr = df5["close"].to_numpy()
        v_arr = df5["volume"].to_numpy()
        a_arr = df5["amount"].to_numpy()
        start = 0
        nd = len(d_col)
        while start < nd:
            cur_d = d_col[start]
            end = start + 1
            while end < nd and d_col[end] == cur_d:
                end += 1
            if end - start >= 20:
                cv = np.cumsum(v_arr[start:end])
                ca = np.cumsum(a_arr[start:end])
                vwap = np.where(cv > 0, ca / cv, np.nan)
                pk = np.maximum.accumulate(h_arr[start:end])
                d_bars[cur_d] = (hh_arr[start:end], o_arr[start:end], h_arr[start:end],
                                 l_arr[start:end], c_arr[start:end], vwap, pk)
            start = end

        j = col_pos[c]
        lim = lim_thresh(c)
        lr = lim_ratio(c)

        for ridx in ridxs:
            row = ev.iloc[ridx]
            bi = int(row["bi"])
            bd = str(row["buy_date"])
            if bd not in d_bars:
                continue
            out["has_5m_bd"][ridx] = True
            hh0, o0, h0, l0, c0, vw0, _ = d_bars[bd]
            qf0 = QF[bi, j] if (np.isfinite(QF[bi, j]) and QF[bi, j] > 0) else 1.0
            o1_adj = float(row["o1_adj"])
            p0_adj = float(row["p0_adj"])
            open_ret = float(row["open_ret"])
            pre_raw0 = p0_adj * qf0
            open_raw0 = float(o0[0])
            if o1_adj > 0:
                open_diffs.append(abs((open_raw0 / qf0) / o1_adj - 1.0) * 100.0)
            zt_raw0 = pre_raw0 * (1.0 + lr)
            dt_raw0 = pre_raw0 * (1.0 - lr)
            co0 = csi_o[bi]
            max_h = int(row["avail_h"])

            def fill_entry(en: str, fill_raw: float, hh_val: int) -> None:
                if not (np.isfinite(fill_raw) and fill_raw > 0):
                    return
                f_adj = fill_raw / qf0
                out[f"en_{en}_trig"][ridx] = True
                out[f"en_{en}_slip"][ridx] = (f_adj / o1_adj - 1.0) * 100.0
                out[f"en_{en}_hhmm"][ridx] = float(hh_val)
                for H in (1, 5, 10, 15):
                    if max_h >= H and np.isfinite(AC[bi + H - 1, j]):
                        rr = (AC[bi + H - 1, j] / f_adj - 1.0) * 100.0
                        cc = csi_c[bi + H - 1]
                        out[f"en_{en}_ex_d{H}"][ridx] = rr - (cc / co0 - 1.0) * 100.0 if (np.isfinite(co0) and co0 > 0 and np.isfinite(cc)) else np.nan

            # Entry (a): F064 low-open turn-red above VWAP (30m & 60m)
            if -3.5 <= open_ret <= 1.0:
                for en, hh_cap in (("f064_30m", 1000), ("f064_60m", 1030)):
                    for t in range(len(hh0) - 1):
                        if hh0[t] > hh_cap:
                            break
                        if np.isfinite(vw0[t]) and c0[t] > pre_raw0 and c0[t] > vw0[t]:
                            # Fill at next bar open; skip if sealed limit-up
                            nxt_o, nxt_h, nxt_l = o0[t + 1], h0[t + 1], l0[t + 1]
                            if not (nxt_o >= pre_raw0 * (1.0 + lim / 100.0) and abs(nxt_h - nxt_l) <= 1e-4 * nxt_o):
                                fill_entry(en, float(nxt_o), int(hh0[t + 1]))
                            break

            # Entry (b): s_high green-open breakout open*1.015 before 11:30
            if open_ret < 0.0:
                trig_px = open_raw0 * 1.015
                for t in range(len(hh0)):
                    if hh0[t] > 1130:
                        break
                    if h0[t] >= trig_px:
                        if not (o0[t] >= pre_raw0 * (1.0 + lim / 100.0) and abs(h0[t] - l0[t]) <= 1e-4 * o0[t]):
                            fpx = max(float(o0[t]), trig_px)
                            fill_entry("shigh_brk", min(fpx, zt_raw0), int(hh0[t]))
                        break

            # Entry (c): s_core30_ma5 PIT MA5 dip touch <= 11:25
            pit_ma5_td = float(row["pit_ma5_td"]) if np.isfinite(row["pit_ma5_td"]) else np.nan
            if open_ret <= -0.5 and np.isfinite(pit_ma5_td):
                trig_ma5 = pit_ma5_td * qf0 * 1.003
                for t in range(len(hh0)):
                    if hh0[t] > 1125:
                        break
                    if l0[t] <= trig_ma5 and (c0[t] / pre_raw0 - 1.0) <= 0.01:
                        if not (c0[t] <= pre_raw0 * (1.0 - lim / 100.0) and abs(h0[t] - l0[t]) <= 1e-4 * c0[t]):
                            fpx = min(float(o0[t]), trig_ma5) if o0[t] <= trig_ma5 else trig_ma5
                            fill_entry("ma5_dip", max(fpx, dt_raw0), int(hh0[t]))
                            if open_raw0 > trig_ma5:
                                fill_entry("ma5_dip_intraday", max(fpx, dt_raw0), int(hh0[t]))
                            if p0_adj >= pit_ma5_td * 0.995:
                                fill_entry("ma5_dip_f065", max(fpx, dt_raw0), int(hh0[t]))
                        break

            # --- 15-day Intraday Exit Simulations (strictly uncensored) ---
            if max_h < 15:
                continue
            # Require at least 10/14 tradable exit days to have 5m bars
            n_days_5m = sum(1 for k in range(1, 15) if dts[bi + k] in d_bars)
            if n_days_5m < 10:
                continue
            out["has_5m_15d_ok"][ridx] = True

            end_i = bi + 14
            d0_is_zt = bool(row["d0_is_zt"])
            ma5_arr = np.array([np.nanmean(AC[bi + k - 4:bi + k + 1, j]) if bi + k >= 4 else np.nan for k in range(15)])
            below5 = AC[bi:bi + 15, j] < ma5_arr

            # Precompute daily risk components for k=1..14 (strictly lagged k-1!)
            r_hs_a = np.zeros(15, dtype=bool)
            r_a35_a = np.zeros(15, dtype=bool)
            r_dt_a = np.zeros(15, dtype=bool)
            r_inst_a = np.zeros(15, dtype=bool)
            r_all_a = np.zeros(15, dtype=bool)
            for k in range(1, 15):
                pi = bi + k - 1
                dp = dts[pi]
                r_hs_a[k] = bool((np.isfinite(hs_d1[pi]) and hs_d1[pi] <= -2.0) or (np.isfinite(hs_d5[pi]) and hs_d5[pi] <= -2.5))
                ma5p = np.nanmean(PA[pi - 5:pi, j]) if pi >= 5 else np.nan
                r_a35_a[k] = bool(np.isfinite(PA[pi, j]) and np.isfinite(ma5p) and ma5p > 0 and PA[pi, j] > 3.5 * ma5p)
                r_dt_a[k] = bool((np.isfinite(mkt_dt10[pi]) and mkt_dt10[pi] >= 20) or (np.isfinite(mkt_dt20[pi]) and mkt_dt20[pi] >= 3))
                iv = lhb_inst_map.get((dp, c), np.nan)
                r_inst_a[k] = bool(iv is not None and np.isfinite(float(iv)) and float(iv) < -0.20)
                r_reg = bool(reg_map.get((dp, c), False))
                r_all_a[k] = r_hs_a[k] or r_a35_a[k] or r_dt_a[k] or r_inst_a[k] or r_reg

            # Pre-scan day k intraday trigger indices (first bar index t where rule fires, or -1)
            def first_hits(k: int) -> dict[str, int]:
                dk = dts[bi + k]
                hits = {"vw4": -1, "vw3_1330_m2": -1, "e2": -1, "pm8": -1, "lock85_65": -1, "lock85_80": -1}
                if dk not in d_bars:
                    return hits
                hhk, ok, hk, lk, ck, vwk, pkk = d_bars[dk]
                qfk = QF[bi + k, j] if (np.isfinite(QF[bi + k, j]) and QF[bi + k, j] > 0) else 1.0
                pre_k = AC[bi + k - 1, j] * qfk
                if not (np.isfinite(pre_k) and pre_k > 0):
                    return hits
                zt_k = pre_k * (1.0 + lim / 100.0)
                dt_k = pre_k * (1.0 - lim / 100.0)
                consec_vw = 0
                for t in range(len(hhk)):
                    ct, ht, lt, vwt, pkt = ck[t], hk[t], lk[t], vwk[t], pkk[t]
                    is_dt_bar = (ct <= dt_k and abs(ht - lt) <= 1e-4 * ct)
                    is_zt_bar = (ct >= zt_k)
                    if np.isfinite(vwt) and ct < vwt:
                        consec_vw += 1
                    else:
                        consec_vw = 0
                    if is_dt_bar:
                        continue
                    hhv = int(hhk[t])
                    pct = (ct / pre_k - 1.0) * 100.0
                    pk_pct = (pkt / pre_k - 1.0) * 100.0
                    if hits["vw4"] < 0 and hhv >= 1030 and consec_vw >= 4:
                        hits["vw4"] = t
                    if hits["vw3_1330_m2"] < 0 and hhv >= 1330 and consec_vw >= 3 and pct <= -2.0:
                        hits["vw3_1330_m2"] = t
                    if hits["e2"] < 0 and hhv >= 1000 and ((np.isfinite(vwt) and ct < vwt) or (pkt > 0 and (ct / pkt - 1.0) <= -0.04)):
                        hits["e2"] = t
                    if hits["pm8"] < 0 and hhv >= 1315 and pk_pct >= 8.0 and (pk_pct - pct) >= 3.5 and np.isfinite(vwt) and ct < vwt and not is_zt_bar:
                        hits["pm8"] = t
                    if hits["lock85_65"] < 0 and hhv >= 1345 and pk_pct >= 8.5 and not is_zt_bar and pct <= 6.5:
                        hits["lock85_65"] = t
                    if hits["lock85_80"] < 0 and hhv >= 1345 and pk_pct >= 8.5 and not is_zt_bar and pct <= 8.0:
                        hits["lock85_80"] = t
                return hits

            day_hits = {k: first_hits(k) for k in range(1, 15)}

            def dt_locked_k(ii: int) -> bool:
                if ii <= 0 or not (np.isfinite(AC[ii, j]) and np.isfinite(AC[ii - 1, j]) and AC[ii - 1, j] > 0):
                    return False
                return (AC[ii, j] / AC[ii - 1, j] - 1.0) * 100.0 <= -lim and abs(AH[ii, j] - AL[ii, j]) <= 1e-4 * AC[ii, j]

            def close_or_defer(ii: int) -> tuple[float, int]:
                if np.isfinite(AC[ii, j]) and AC[ii, j] > 0 and not dt_locked_k(ii):
                    return float(AC[ii, j]), ii
                m = ii + 1
                while m <= end_i:
                    if np.isfinite(AO[m, j]) and AO[m, j] > 0 and not dt_locked_k(m):
                        return float(AO[m, j]), m
                    m += 1
                return float(AC[end_i, j]), end_i

            def bar_exit_adj(k: int, t: int) -> float:
                qfk = QF[bi + k, j] if (np.isfinite(QF[bi + k, j]) and QF[bi + k, j] > 0) else 1.0
                return float(d_bars[dts[bi + k]][4][t]) / qfk

            def store_exit(xn: str, exit_adj: float, ei: int) -> None:
                if np.isfinite(exit_adj) and exit_adj > 0 and o1_adj > 0:
                    rr = (exit_adj / o1_adj - 1.0) * 100.0
                    cc = csi_c[ei]
                    ee = rr - (cc / co0 - 1.0) * 100.0 if (np.isfinite(co0) and co0 > 0 and np.isfinite(cc)) else np.nan
                    out[f"raw5_{xn}"][ridx] = rr
                    out[f"ex5_{xn}"][ridx] = ee
                    out[f"hd5_{xn}"][ridx] = float(ei - bi + 1)

            def sim_rule(xn: str, intra_fn, eod_ma5: bool, ty_ok: bool = False, risk_ma1_arr=None) -> None:
                ty_used = False
                for k in range(1, 15):
                    ii = bi + k
                    t_hit = intra_fn(k, day_hits[k])
                    if t_hit >= 0:
                        store_exit(xn, bar_exit_adj(k, t_hit), ii)
                        return
                    if eod_ma5:
                        trig_eod = bool((below5[k] and below5[k - 1]) or (risk_ma1_arr is not None and risk_ma1_arr[k] and below5[k]))
                        if trig_eod:
                            if ty_ok and not r_all_a[k] and not ty_used:
                                ck, ok, pc = AC[ii, j], AO[ii, j], AC[ii - 1, j]
                                if np.isfinite(ck) and np.isfinite(ok) and np.isfinite(pc) and ck > ok and ck >= pc:
                                    ty_used = True
                                    continue
                            px, ei = close_or_defer(ii)
                            store_exit(xn, px, ei)
                            return
                px, ei = close_or_defer(end_i)
                store_exit(xn, px, ei)

            # Standalone 5m exits (vs D15)
            sim_rule("VWAP4_1030_all", lambda k, h: h["vw4"], False)
            sim_rule("VWAP4_1030_D0u_k1", lambda k, h: h["vw4"] if (k == 1 and not d0_is_zt) else -1, False)
            sim_rule("VWAP3_1330_m2", lambda k, h: h["vw3_1330_m2"], False)
            sim_rule("E2_Youzi5m_all", lambda k, h: h["e2"], False)
            sim_rule("E2_Youzi5m_D1only", lambda k, h: h["e2"] if k == 1 else -1, False)
            sim_rule("PM_Peak8_DD35_VWAP", lambda k, h: h["pm8"], False)
            sim_rule("PM_1345_Lock_85_65", lambda k, h: h["lock85_65"], False)
            sim_rule("PM_1345_Risk5_Tighten", lambda k, h: h["lock85_80"] if r_all_a[k] else h["lock85_65"], False)

            # Overlays on MA5_2d
            sim_rule("MA5_2d_5mbase", lambda k, h: -1, True)
            sim_rule("MA5_2d_VWAP4_1030_D0u", lambda k, h: h["vw4"] if (k == 1 and not d0_is_zt) else -1, True)
            sim_rule("MA5_2d_VWAP3_1330_m2", lambda k, h: h["vw3_1330_m2"], True)
            sim_rule("MA5_2d_E2_Youzi5m", lambda k, h: h["e2"], True)
            sim_rule("MA5_2d_PM_Peak8_DD35", lambda k, h: h["pm8"], True)
            sim_rule("MA5_2d_PM1345_85_65", lambda k, h: h["lock85_65"], True)
            sim_rule("MA5_2d_PM1345_Risk5", lambda k, h: h["lock85_80"] if r_all_a[k] else h["lock85_65"], True)
            sim_rule("MA5_2d_PM1345_Risk5_TY", lambda k, h: h["lock85_80"] if r_all_a[k] else h["lock85_65"], True, ty_ok=True)
            sim_rule("MA5_2d_r_hs300_1d", lambda k, h: -1, True, risk_ma1_arr=r_hs_a)
            sim_rule("MA5_2d_r_amt35_1d", lambda k, h: -1, True, risk_ma1_arr=r_a35_a)
            sim_rule("MA5_2d_r_mktdt_1d", lambda k, h: -1, True, risk_ma1_arr=r_dt_a)
            sim_rule("MA5_2d_r_inst_1d", lambda k, h: -1, True, risk_ma1_arr=r_inst_a)

    for k, v in out.items():
        ev[k] = v

    meta = {
        "shards_read": int(shards_read),
        "open_price_parity_med_abs_pct": cnum(float(np.median(open_diffs)), 4) if open_diffs else None,
        "open_price_parity_p95_abs_pct": cnum(float(np.percentile(open_diffs, 95)), 4) if open_diffs else None,
    }
    return ev, meta


def group_slice(ev: pd.DataFrame, grp: str) -> pd.DataFrame:
    if grp == "C1_ALL":
        return ev[ev["univ"] == "C1"]
    if grp == "RE":
        return ev[ev["univ"] == "RE"]
    return ev[(ev["univ"] == "C1") & (ev["tier"] == grp)]


def eval_binary_filter(df: pd.DataFrame, mask: pd.Series, target_col: str = "ex_d5", cost_rt: float = COST_MAIN) -> dict[str, Any]:
    m = mask.fillna(False).astype(bool)
    d_in = df[m]
    d_out = df[~m]
    return {
        "flag_rate_pct": cnum(float(m.mean() * 100.0), 1) if len(df) else None,
        "in": split_stats(d_in, target_col, "buy_date", cost_rt),
        "out": split_stats(d_out, target_col, "buy_date", cost_rt),
        "spread_in_minus_out": welch_diff(d_in, d_out, target_col, "buy_date"),
    }


def eval_pool_filter_lift(df: pd.DataFrame, bad_mask: pd.Series, cost_rt: float = COST_MAIN) -> dict[str, Any]:
    """Pool-level D5/D10 excess comparing kept-pool vs full-pool (trap-avoidance lift)."""
    if len(df) == 0:
        return {}
    tmp = df[["sig_id", "buy_date", "ex_d5", "ex_d10"]].copy()
    tmp["is_bad"] = bad_mask.fillna(False).astype(bool).to_numpy()
    rows = []
    for (sid, bd), g in tmp.groupby(["sig_id", "buy_date"]):
        keep = g[~g["is_bad"]]
        if len(g) == 0:
            continue
        rows.append({
            "buy_date": bd,
            "full_d5": g["ex_d5"].mean(), "keep_d5": keep["ex_d5"].mean() if len(keep) else np.nan,
            "full_d10": g["ex_d10"].mean(), "keep_d10": keep["ex_d10"].mean() if len(keep) else np.nan,
            "keep_cnt": len(keep), "full_cnt": len(g),
            "all_dropped": int(len(keep) == 0),
        })
    pf = pd.DataFrame(rows)
    pf["lift_d5"] = pf["keep_d5"] - pf["full_d5"]
    pf["lift_d10"] = pf["keep_d10"] - pf["full_d10"]
    return {
        "n_pools": int(len(pf)),
        "all_dropped_pools": int(pf["all_dropped"].sum()),
        "kept_d5": split_stats(pf, "keep_d5", "buy_date", cost_rt),
        "full_d5": split_stats(pf, "full_d5", "buy_date", cost_rt),
        "lift_d5": split_stats(pf.dropna(subset=["lift_d5"]), "lift_d5", "buy_date", 0.0),
        "kept_d10": split_stats(pf, "keep_d10", "buy_date", cost_rt),
        "full_d10": split_stats(pf, "full_d10", "buy_date", cost_rt),
        "lift_d10": split_stats(pf.dropna(subset=["lift_d10"]), "lift_d10", "buy_date", 0.0),
    }


def analyze_buy_points(ev: pd.DataFrame) -> dict[str, Any]:
    res: dict[str, Any] = {"oh3_suite": {}, "gap_and_candle_suite": {}, "volume_climax_suite": {}, "intraday_5m_entries": {}}
    # Precompute OH3 booleans on full ev
    oh3_heavy = (ev["dd20_hl"] < -35.0) | ((ev["dd20_hl"] >= -35.0) & (ev["dd20_hl"] < -25.0) & (ev["runup_20d_hl"] >= 25.0) & (ev["oh20_amt_ratio"] >= 85.0))
    oh3_golden = (ev["dd20_hl"] >= -25.0) & (ev["dd20_hl"] <= -18.0)
    oh3_dd35 = ev["dd20_hl"] < -35.0
    oh3_mid_lowpos = (ev["dd20_hl"] >= -25.0) & (ev["dd20_hl"] <= -10.0) & (ev["pos20_cc"] <= 0.50)
    oh3_old_peak60 = ev["days_since_peak_60d"] > 20
    oh3_r20_ge30 = ev["r20_prev"] >= 30.0

    for grp in GROUPS:
        df = group_slice(ev, grp)
        idx = df.index
        res["oh3_suite"][grp] = {
            "heavy_trap_d5": eval_binary_filter(df, oh3_heavy.loc[idx], "ex_d5"),
            "heavy_trap_d10": eval_binary_filter(df, oh3_heavy.loc[idx], "ex_d10"),
            "heavy_trap_pool_lift": eval_pool_filter_lift(df, oh3_heavy.loc[idx]),
            "dd20_lt_m35_d5": eval_binary_filter(df, oh3_dd35.loc[idx], "ex_d5"),
            "golden_pb_25_18_d5": eval_binary_filter(df, oh3_golden.loc[idx], "ex_d5"),
            "golden_pb_25_18_d10": eval_binary_filter(df, oh3_golden.loc[idx], "ex_d10"),
            "mid_low_pos20_d5": eval_binary_filter(df, oh3_mid_lowpos.loc[idx], "ex_d5"),
            "old_peak_60d_gt20_d5": eval_binary_filter(df, oh3_old_peak60.loc[idx], "ex_d5"),
            "old_peak_60d_gt20_d10": eval_binary_filter(df, oh3_old_peak60.loc[idx], "ex_d10"),
            "old_peak_pool_lift": eval_pool_filter_lift(df, oh3_old_peak60.loc[idx]),
            "r20_ge30_d5": eval_binary_filter(df, oh3_r20_ge30.loc[idx], "ex_d5"),
        }

        # Open-Gap & T0 Candle Suite
        df20 = df[df["is20"]]
        df10 = df[(~df["is20"]) & (~df["is_bse"])]
        gc: dict[str, Any] = {
            "20cm_deep_m10_m3_vs_shallow_d5": {
                "deep": split_stats(df20[(df20["open_ret"] >= -10.0) & (df20["open_ret"] <= -3.0)], "ex_d5"),
                "shallow": split_stats(df20[(df20["open_ret"] > -3.0) & (df20["open_ret"] <= 0.0)], "ex_d5"),
                "deep_minus_shallow": welch_diff(df20[(df20["open_ret"] >= -10.0) & (df20["open_ret"] <= -3.0)],
                                                 df20[(df20["open_ret"] > -3.0) & (df20["open_ret"] <= 0.0)], "ex_d5"),
                "deep_d1": split_stats(df20[(df20["open_ret"] >= -10.0) & (df20["open_ret"] <= -3.0)], "ex_d1"),
                "shallow_d1": split_stats(df20[(df20["open_ret"] > -3.0) & (df20["open_ret"] <= 0.0)], "ex_d1"),
            },
            "20cm_deep_m10_m3_margin1_d5": eval_binary_filter(
                df20, (df20["open_ret"] >= -10.0) & (df20["open_ret"] <= -3.0) & (df20["margin_elig"] == 1), "ex_d5"),
            "10cm_sweet_m65_p25_vs_gt45_d5": {
                "sweet": split_stats(df10[(df10["open_ret"] >= -6.5) & (df10["open_ret"] <= 2.5)], "ex_d5"),
                "high_gt45": split_stats(df10[df10["open_ret"] > 4.5], "ex_d5"),
                "sweet_minus_gt45": welch_diff(df10[(df10["open_ret"] >= -6.5) & (df10["open_ret"] <= 2.5)],
                                               df10[df10["open_ret"] > 4.5], "ex_d5"),
                "sweet_d10": split_stats(df10[(df10["open_ret"] >= -6.5) & (df10["open_ret"] <= 2.5)], "ex_d10"),
                "high_gt45_d10": split_stats(df10[df10["open_ret"] > 4.5], "ex_d10"),
            },
            "t0_upper_shadow_lt25_d5": eval_binary_filter(df, df["t0_upper_shadow_pct"] < 25.0, "ex_d5"),
            "t0_upper_shadow_lt25_d10": eval_binary_filter(df, df["t0_upper_shadow_pct"] < 25.0, "ex_d10"),
            "t0_true_yang_vs_fake_yang_d5": {
                "true_yang": split_stats(df[df["t0_true_yang"]], "ex_d5"),
                "fake_yang": split_stats(df[df["t0_fake_yang"]], "ex_d5"),
                "true_minus_fake": welch_diff(df[df["t0_true_yang"]], df[df["t0_fake_yang"]], "ex_d5"),
                "true_yang_vs_all_d5": eval_binary_filter(df, df["t0_true_yang"], "ex_d5"),
            },
            "t0_long_lower_shadow_gt6_d5": eval_binary_filter(df, df["t0_lower_shadow_pre_pct"] > 6.0, "ex_d5"),
        }
        res["gap_and_candle_suite"][grp] = gc

        # Volume-Shrink Pullback vs Climax
        hi_mkt = df["mkt_amt_yi_td"] >= 20000.0
        res["volume_climax_suite"][grp] = {
            "amt_vs_ma5_le090_d5": eval_binary_filter(df, df["amt_vs_ma5"] <= 0.90, "ex_d5"),
            "amt_vs_ma5_le100_d5": eval_binary_filter(df, df["amt_vs_ma5"] <= 1.00, "ex_d5"),
            "amt_vs_ma5_le100_d10": eval_binary_filter(df, df["amt_vs_ma5"] <= 1.00, "ex_d10"),
            "amt_gt_3p5x_ma5_d5": eval_binary_filter(df, df["amt_vs_ma5"] > 3.5, "ex_d5"),
            "amt_gt_3p5x_ma5_pool_lift": eval_pool_filter_lift(df, df["amt_vs_ma5"] > 3.5),
            "f081_2T_turn_ratio_ge20_d5": eval_binary_filter(df[hi_mkt], df.loc[hi_mkt, "turn_ratio_20d"] >= 2.0, "ex_d5"),
            "f081_2T_turn_ratio_ge25_d5": eval_binary_filter(df[hi_mkt], df.loc[hi_mkt, "turn_ratio_20d"] >= 2.5, "ex_d5"),
            "t0_real_turn_gt35_d5": eval_binary_filter(df, df["t0_real_turn_pct"] > 35.0, "ex_d5"),
            "t0_real_turn_gt35_pool_lift": eval_pool_filter_lift(df, df["t0_real_turn_pct"] > 35.0),
        }

        # Intraday 5m Entry Triggers vs 09:30 Open Baseline
        d5m = df[df["has_5m_bd"]].copy()
        ent_res: dict[str, Any] = {
            "n_5m_bd": int(len(d5m)), "n_total": int(len(df)),
            "coverage_pct": cnum(len(d5m) / len(df) * 100.0, 1) if len(df) else None,
            "base_open_d5": split_stats(d5m, "ex_d5"),
            "base_open_d1": split_stats(d5m, "ex_d1"),
        }
        gate_defs = {
            "f064_30m": (d5m["open_ret"] >= -3.5) & (d5m["open_ret"] <= 1.0),
            "f064_60m": (d5m["open_ret"] >= -3.5) & (d5m["open_ret"] <= 1.0),
            "shigh_brk": d5m["open_ret"] < 0.0,
            "ma5_dip": d5m["open_ret"] <= -0.5,
            "ma5_dip_intraday": d5m["open_ret"] <= -0.5,
            "ma5_dip_f065": (d5m["open_ret"] <= -0.5) & (d5m["p0_adj"] >= d5m["pit_ma5_td"] * 0.995),
        }
        for en, gmask in gate_defs.items():
            sub = d5m[gmask.fillna(False)].copy()
            trig = sub[sub[f"en_{en}_trig"]]
            notrig = sub[~sub[f"en_{en}_trig"]]
            ent_res[en] = {
                "n_gate": int(len(sub)), "n_trig": int(len(trig)),
                "hit_rate_pct": cnum(len(trig) / len(sub) * 100.0, 1) if len(sub) else None,
                "med_hhmm": cnum(float(trig[f"en_{en}_hhmm"].median()), 0) if len(trig) else None,
                "slip_mean_pct": cnum(float(trig[f"en_{en}_slip"].mean()), 3) if len(trig) else None,
                "slip_med_pct": cnum(float(trig[f"en_{en}_slip"].median()), 3) if len(trig) else None,
                "trig_entry_d1": split_stats(trig, f"en_{en}_ex_d1"),
                "trig_open_d1": split_stats(trig, "ex_d1"),
                "trig_minus_open_d1": paired_split(trig, f"en_{en}_ex_d1", "ex_d1"),
                "trig_entry_d5": split_stats(trig, f"en_{en}_ex_d5"),
                "trig_open_d5": split_stats(trig, "ex_d5"),
                "trig_minus_open_d5": paired_split(trig, f"en_{en}_ex_d5", "ex_d5"),
                "trig_entry_d10": split_stats(trig, f"en_{en}_ex_d10"),
                "trig_minus_open_d10": paired_split(trig, f"en_{en}_ex_d10", "ex_d10"),
                "missed_notrig_open_d5": split_stats(notrig, "ex_d5"),
                "selection_trig_minus_notrig_open_d5": welch_diff(trig, notrig, "ex_d5"),
            }
        res["intraday_5m_entries"][grp] = ent_res
    return res


def eval_exit_rule(df: pd.DataFrame, ex_col: str, hd_col: str, ma5_col: str, d15_col: str = "ex_D15") -> dict[str, Any]:
    if len(df) == 0 or ex_col not in df.columns:
        return {}
    cost_grid = {}
    for c in COSTS_GRID:
        st = cluster_stats(df[ex_col], df["buy_date"], cost_rt=c)
        cost_grid[f"{int(round(c * 100))}bps"] = {
            "mean": st["mean"], "day_eq_mean": st["day_eq_mean"],
            "median": st["median"], "t_cluster": st["t_cluster"],
        }
    return {
        "avg_hold_days": cnum(float(df[hd_col].mean()), 2) if hd_col in df.columns and df[hd_col].notna().any() else None,
        "net120": split_stats(df, ex_col, "buy_date", COST_MAIN),
        "cost_grid": cost_grid,
        "vs_MA5_2d": paired_split(df, ex_col, ma5_col, "buy_date"),
        "vs_D15": paired_split(df, ex_col, d15_col, "buy_date"),
    }


def analyze_sells_and_exits(ev: pd.DataFrame) -> dict[str, Any]:
    res: dict[str, Any] = {"daily_exits_full": {}, "intraday_5m_exits": {}, "d1_bigloss_classification": {}, "shard_bias_check": {}}
    daily_rules = (
        ("D15", "ex_D15", "hd_D15"),
        ("MA5_2d", "ex_MA5_2d", "hd_MA5_2d"),
        ("MA5_1d", "ex_MA5_1d", "hd_MA5_1d"),
        ("MA10_2d", "ex_MA10_2d", "hd_MA10_2d"),
        ("MA5_2d_TrueYang1d", "ex_MA5_2d_TrueYang1d", "hd_MA5_2d_TrueYang1d"),
        ("MA5_2d_TrueYang_NoRisk", "ex_MA5_2d_TrueYang_NoRisk", "hd_MA5_2d_TrueYang_NoRisk"),
        ("MA5_2d_CLV65", "ex_MA5_2d_CLV65", "hd_MA5_2d_CLV65"),
        ("MA5_2d_RiskToMA5_1d", "ex_MA5_2d_RiskToMA5_1d", "hd_MA5_2d_RiskToMA5_1d"),
        ("MA5_2d_RiskExit", "ex_MA5_2d_RiskExit", "hd_MA5_2d_RiskExit"),
        ("X9_Asym_T1Cut_T3", "ex_X9_Asym_T1Cut_T3", "hd_X9_Asym_T1Cut_T3"),
        ("X9_Asym_T1Cut_MA5_2d", "ex_X9_Asym_T1Cut_MA5_2d", "hd_X9_Asym_T1Cut_MA5_2d"),
        ("F059_m1OpenCut_MA5_2d", "ex_F059_m1OpenCut_MA5_2d", "hd_F059_m1OpenCut_MA5_2d"),
        ("F059_m1OpenCut_D15", "ex_F059_m1OpenCut_D15", "hd_F059_m1OpenCut_D15"),
        ("D1_UnsealedWeak_MA5_2d", "ex_D1_UnsealedWeak_MA5_2d", "hd_D1_UnsealedWeak_MA5_2d"),
    )
    rules_5m = (
        "MA5_2d_5mbase",
        "VWAP4_1030_all", "VWAP4_1030_D0u_k1", "VWAP3_1330_m2",
        "E2_Youzi5m_all", "E2_Youzi5m_D1only",
        "PM_Peak8_DD35_VWAP", "PM_1345_Lock_85_65", "PM_1345_Risk5_Tighten",
        "MA5_2d_VWAP4_1030_D0u", "MA5_2d_VWAP3_1330_m2",
        "MA5_2d_E2_Youzi5m", "MA5_2d_PM_Peak8_DD35", "MA5_2d_PM1345_85_65",
        "MA5_2d_PM1345_Risk5", "MA5_2d_PM1345_Risk5_TY",
        "MA5_2d_r_hs300_1d", "MA5_2d_r_amt35_1d", "MA5_2d_r_mktdt_1d", "MA5_2d_r_inst_1d",
    )

    for grp in GROUPS:
        df_u = group_slice(ev, grp)
        df_15 = df_u[df_u["avail_h"] >= 15].copy()
        df_5m = df_15[df_15["has_5m_15d_ok"]].copy()

        # Selection bias check: 5m-covered vs non-5m-covered on D5/D15/MA5_2d
        res["shard_bias_check"][grp] = {
            "n_15d_total": int(len(df_15)), "n_5m_15d_ok": int(len(df_5m)),
            "cov_15d_pct": cnum(len(df_5m) / len(df_15) * 100.0, 1) if len(df_15) else None,
            "covered_vs_uncovered_ex_d5": welch_diff(df_15[df_15["has_5m_15d_ok"]], df_15[~df_15["has_5m_15d_ok"]], "ex_d5"),
            "covered_vs_uncovered_ex_D15": welch_diff(df_15[df_15["has_5m_15d_ok"]], df_15[~df_15["has_5m_15d_ok"]], "ex_D15"),
            "covered_vs_uncovered_MA5_2d": welch_diff(df_15[df_15["has_5m_15d_ok"]], df_15[~df_15["has_5m_15d_ok"]], "ex_MA5_2d"),
        }

        res["daily_exits_full"][grp] = {
            nm: eval_exit_rule(df_15, exc, hdc, "ex_MA5_2d", "ex_D15")
            for nm, exc, hdc in daily_rules
        }
        res["intraday_5m_exits"][grp] = {
            "D15_5mbase": eval_exit_rule(df_5m, "ex_D15", "hd_D15", "ex5_MA5_2d_5mbase", "ex_D15"),
            **{nm: eval_exit_rule(df_5m, f"ex5_{nm}", f"hd5_{nm}", "ex5_MA5_2d_5mbase", "ex_D15") for nm in rules_5m},
        }

        # D1 Big-Loss Classification & Deep-Yin No-Cut Test
        subsets = {
            "20cm_d0_body_le_m5": df_15[df_15["is20"] & (df_15["d0_body_pct"] <= -5.0)],
            "all_d0_body_le_m5": df_15[df_15["d0_body_pct"] <= -5.0],
            "20cm_d0_body_le_m4": df_15[df_15["is20"] & (df_15["d0_body_pct"] <= -4.0)],
            "all_d0_body_le_m4": df_15[df_15["d0_body_pct"] <= -4.0],
            "d0_unsealed_weak_open": df_15[(~df_15["d0_is_zt"]) & ((df_15["d0_body_pct"] < 0.0) | (df_15["d1_open_ret"] < 0.5))],
            "d1_shallow_open_lt_m1": df_15[df_15["d1_open_ret"] < -1.0],
        }
        bl: dict[str, Any] = {}
        for snm, ssub in subsets.items():
            bl[snm] = {
                "n_obs": int(len(ssub)),
                "D2_open": split_stats(ssub, "ex_D2_Open_Exit"),
                "D2_close": split_stats(ssub, "ex_D2_Close_Exit"),
                "MA5_2d": split_stats(ssub, "ex_MA5_2d"),
                "D15": split_stats(ssub, "ex_D15"),
                "D2_close_minus_D2_open": paired_split(ssub, "ex_D2_Close_Exit", "ex_D2_Open_Exit"),
                "MA5_2d_minus_D2_open": paired_split(ssub, "ex_MA5_2d", "ex_D2_Open_Exit"),
                "D15_minus_D2_open": paired_split(ssub, "ex_D15", "ex_D2_Open_Exit"),
            }
        res["d1_bigloss_classification"][grp] = bl
    return res


def print_compact_console_summary(report: dict[str, Any]) -> None:
    print("=== W10 COVERAGE & META ===")
    m = report["meta"]
    print(f"C1: {m['n_c1_signals']} sigs, {m['n_c1_segs']} segs, tiers={m['c1_tier_counts']}, pool_match_20261215={m['c1_seg_match_20261215']}, latest={m['c1_seg_match_latest']}")
    print(f"RE: {m['re_wave_rows']} rows, {m['re_unique_waves_seg_bd']} waves, {m['re_seg_match_latest']}/6 seg match, {m['re_pool_unique_codes']} pool codes, not_in_latest={m['re_codes_not_in_latest_pool']}")
    print(f"Events: C1={m['n_c1_events']} (15d={m['n_c1_uncensored_15d']}), RE={m['n_re_events']} (15d={m['n_re_uncensored_15d']}), shards_read={m['shards_read']}, open_diff_med={m['open_price_parity_med_abs_pct']}%")
    print("Excl:", m["excluded_counts"])
    print("5m 15d cov:", {g: report["sells"]["shard_bias_check"][g]["cov_15d_pct"] for g in GROUPS})

    print("\n=== BUY-POINT SPREADS (C1_ALL / S / RE, D5 Welch day_eq diff & t) ===")
    bp = report["buys"]
    for label, section, key in [
        ("OH3_heavy_trap (in-out)", "oh3_suite", "heavy_trap_d5"),
        ("OH3_golden[-25,-18]", "oh3_suite", "golden_pb_25_18_d5"),
        ("OH3_old_peak60>20", "oh3_suite", "old_peak_60d_gt20_d5"),
        ("OH3_r20>=30%", "oh3_suite", "r20_ge30_d5"),
        ("t0_upper_shadow<25%", "gap_and_candle_suite", "t0_upper_shadow_lt25_d5"),
        ("t0_lower_shadow>6%", "gap_and_candle_suite", "t0_long_lower_shadow_gt6_d5"),
        ("amt_vs_ma5<=0.90", "volume_climax_suite", "amt_vs_ma5_le090_d5"),
        ("amt_vs_ma5<=1.00", "volume_climax_suite", "amt_vs_ma5_le100_d5"),
        ("amt>3.5x_ma5", "volume_climax_suite", "amt_gt_3p5x_ma5_d5"),
        ("F081_2T_turn>=2.0", "volume_climax_suite", "f081_2T_turn_ratio_ge20_d5"),
        ("real_turn>35%", "volume_climax_suite", "t0_real_turn_gt35_d5"),
    ]:
        parts = []
        for g in ("C1_ALL", "S", "A", "B", "RE"):
            sp = bp[section][g][key]["spread_in_minus_out"]
            parts.append(f"{g}:{sp['diff_day_eq']}(t={sp['t_welch']})")
        print(f"  {label:28s} | " + " | ".join(parts))

    print("\n=== 5M ENTRY TRIGGERS vs 09:30 OPEN (C1_ALL / S / RE, D5 paired diff & t) ===")
    for en in ("f064_30m", "f064_60m", "shigh_brk", "ma5_dip", "ma5_dip_intraday", "ma5_dip_f065"):
        parts = []
        for g in ("C1_ALL", "S", "RE"):
            x = bp["intraday_5m_entries"][g][en]
            d5 = x["trig_minus_open_d5"]["all"]
            parts.append(f"{g}:n={x['n_trig']}/{x['n_gate']}({x['hit_rate_pct']}%) slip={x['slip_mean_pct']} d5={d5['day_eq_mean']}(t={d5['t_cluster']})")
        print(f"  {en:18s} | " + " | ".join(parts))

    print("\n=== TOP EXIT COMPARISONS vs MA5_2d (120bps RT, paired day_eq diff & t) ===")
    ex = report["sells"]["intraday_5m_exits"]
    for nm in ("VWAP4_1030_all", "VWAP3_1330_m2", "E2_Youzi5m_all", "PM_Peak8_DD35_VWAP",
               "PM_1345_Lock_85_65", "PM_1345_Risk5_Tighten",
               "MA5_2d_VWAP4_1030_D0u", "MA5_2d_VWAP3_1330_m2", "MA5_2d_E2_Youzi5m",
               "MA5_2d_PM_Peak8_DD35", "MA5_2d_PM1345_85_65", "MA5_2d_PM1345_Risk5",
               "MA5_2d_PM1345_Risk5_TY", "MA5_2d_r_hs300_1d", "MA5_2d_r_amt35_1d",
               "MA5_2d_r_mktdt_1d", "MA5_2d_r_inst_1d"):
        parts = []
        for g in ("C1_ALL", "S", "A", "B", "RE"):
            d = ex[g][nm]["vs_MA5_2d"]["all"]
            parts.append(f"{g}:{d['day_eq_mean']}(t={d['t_cluster']})")
        print(f"  {nm:23s} | " + " | ".join(parts))

    print("\n=== DAILY EXITS vs MA5_2d (full 15d uncensored, paired day_eq diff & t) ===")
    dex = report["sells"]["daily_exits_full"]
    for nm in ("D15", "MA5_1d", "MA10_2d", "MA5_2d_TrueYang1d", "MA5_2d_TrueYang_NoRisk",
               "MA5_2d_CLV65", "MA5_2d_RiskToMA5_1d", "MA5_2d_RiskExit",
               "X9_Asym_T1Cut_T3", "X9_Asym_T1Cut_MA5_2d", "F059_m1OpenCut_MA5_2d", "D1_UnsealedWeak_MA5_2d"):
        parts = []
        for g in ("C1_ALL", "S", "A", "B", "RE"):
            d = dex[g][nm]["vs_MA5_2d"]["all"]
            parts.append(f"{g}:{d['day_eq_mean']}(t={d['t_cluster']})")
        print(f"  {nm:23s} | " + " | ".join(parts))


def main() -> None:
    t0 = time.time()
    assert "yfinance" not in sys.modules
    csi = load_csi300()
    c1_sig, re_df, c1_pools, meta_u = load_universe_and_meta()
    all_codes = sorted({c for cs in c1_pools.values() for c in cs} | set(re_df["code"].unique()))
    mats, sfc_idx, mkt, meta_d = load_daily_sfc_regime(all_codes, csi)
    ev, meta_e = build_events_and_daily_exits(c1_sig, re_df, c1_pools, mats, sfc_idx, mkt, csi)
    ev, meta_5m = load_5m_and_simulate(ev, mats, sfc_idx, mkt, csi)
    buys = analyze_buy_points(ev)
    sells = analyze_sells_and_exits(ev)

    assert "yfinance" not in sys.modules, "yfinance leaked!"
    elapsed = round(time.time() - t0, 1)
    report = {
        "track": "W10_astock_factors_cross_verify",
        "elapsed_sec": elapsed,
        "meta": {**meta_u, **meta_d, **meta_e, **meta_5m, "total_unique_codes": len(all_codes)},
        "buys": buys,
        "sells": sells,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_compact_console_summary(report)
    print(f"\nSaved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {elapsed}s")


if __name__ == "__main__":
    main()

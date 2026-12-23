#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD085 Track W9: Full S/A/B Stratified Objective Audit (2Y, strict PIT, 120bps RT)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
RICH_PQ = ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet"
MAT5M_PQ = ROOT / "sim-portfolio/backtests_astock2/rd084_intraday_entry_and_swing_t/rd084_stock_5m_matrix_2y.parquet"
SHARDS_5M_DIR = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
DELIST_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
POOLS_LATEST_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
POOLS_20261215_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_9pt_audited_core_pools_20261215.json"
OUT_JSON = Path(__file__).resolve().parent / "w9_report.json"

sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300  # noqa: E402

COST_RT_MAIN = 1.20  # 120 bps round-trip (%)
COST_ONE_WAY = 0.0060  # 60 bps one-way


def lim_thresh(code: str) -> float:
    if code.startswith(("30", "68")):
        return 19.5
    if code.startswith(("8", "4", "92")):
        return 29.5
    return 9.5


def clean_num(v: Any, nd: int = 3) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else round(float(v), nd)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v


def cluster_stats(vals: np.ndarray | pd.Series, dates: np.ndarray | pd.Series, cost_rt: float = 0.0) -> dict[str, Any]:
    s_val = np.asarray(vals, dtype=float) - cost_rt
    s_dt = np.asarray(dates, dtype=str)
    mask = np.isfinite(s_val)
    v = s_val[mask]
    d = s_dt[mask]
    n_obs = int(len(v))
    if n_obs == 0:
        return {"n_obs": 0, "n_days": 0, "mean": None, "median": None, "win_pct": None, "t_cluster": None}
    g = pd.Series(v).groupby(d).mean().to_numpy(dtype=float)
    n_days = int(len(g))
    mu = float(np.mean(g))
    sd = float(np.std(g, ddof=1)) if n_days >= 2 else np.nan
    t_cl = float(mu / (sd / math.sqrt(n_days))) if n_days >= 2 and np.isfinite(sd) and sd > 1e-12 else None
    return {
        "n_obs": n_obs,
        "n_days": n_days,
        "mean": clean_num(float(np.mean(v))),
        "day_eq_mean": clean_num(mu),
        "median": clean_num(float(np.median(v))),
        "win_pct": clean_num(float(np.mean(v > 0.0) * 100.0), 1),
        "t_cluster": clean_num(t_cl, 2),
    }


def welch_spread(v1: np.ndarray, d1: np.ndarray, v2: np.ndarray, d2: np.ndarray) -> dict[str, Any]:
    s1 = pd.Series(np.asarray(v1, float)).groupby(np.asarray(d1, str)).mean().dropna()
    s2 = pd.Series(np.asarray(v2, float)).groupby(np.asarray(d2, str)).mean().dropna()
    if len(s1) < 2 or len(s2) < 2:
        return {"diff": None, "t_welch": None, "n_days_1": int(len(s1)), "n_days_2": int(len(s2))}
    m1, m2 = float(s1.mean()), float(s2.mean())
    var1, var2 = float(s1.var(ddof=1)), float(s2.var(ddof=1))
    se = math.sqrt(var1 / len(s1) + var2 / len(s2))
    t_w = (m1 - m2) / se if se > 1e-12 else None
    return {"diff": clean_num(m1 - m2), "t_welch": clean_num(t_w, 2), "n_days_1": int(len(s1)), "n_days_2": int(len(s2))}


def paired_cluster_diff(a: np.ndarray, b: np.ndarray, dates: np.ndarray) -> dict[str, Any]:
    diff = np.asarray(a, float) - np.asarray(b, float)
    return cluster_stats(diff, dates, cost_rt=0.0)


def split_25_26(df: pd.DataFrame, col: str, date_col: str = "buy_date", cost_rt: float = COST_RT_MAIN) -> dict[str, Any]:
    yr_s = df[date_col].astype(str).str.slice(0, 4)
    return {
        "all": cluster_stats(df[col], df[date_col], cost_rt),
        "2025": cluster_stats(df.loc[yr_s == "2025", col], df.loc[yr_s == "2025", date_col], cost_rt),
        "2026": cluster_stats(df.loc[yr_s == "2026", col], df.loc[yr_s == "2026", date_col], cost_rt),
    }


def load_signals_and_tiers() -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, Any]]:
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].fillna(False).astype(bool)
    rich = pd.read_parquet(RICH_PQ)
    rich["c1_buy"] = rich["c1_buy"].fillna(False).astype(bool)
    df = rich[rich["c1_buy"]].copy().sort_values("buy_date").reset_index(drop=True)

    # Reconstruct exact v2_score and eq5_score matching entry_action_grader.py
    strong = (df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45)
    lu_cnt = df["lu_cnt"].astype(int)
    lu_med = df["lu_med_gap"]
    climax_dead = (lu_cnt >= 4) & (lu_med.fillna(0.0) < 2.0)
    climax_soft = (lu_cnt >= 4) & (lu_med.fillna(0.0) >= 2.0)
    df["p1"] = np.where(strong, 2.0, -1.0)
    df["p2"] = np.where(df["bowley"] >= 0.25, 2.0, np.where(df["bowley"] > -0.15, 0.5, -1.5))
    df["p3"] = np.where(df["mcap_minus_eq"] <= -0.30, 1.5, np.where(df["mcap_minus_eq"].abs() < 0.15, -1.0, 0.0))
    df["p4"] = np.where(df["t0_std"] >= 3.5, 1.0, 0.0)
    df["p5"] = np.where(climax_dead, -2.5, np.where(climax_soft, -0.5, np.where(lu_cnt.isin([1, 2]), 0.5, 0.0)))
    df["p6"] = np.where(df["track_r20_prev"] <= 5.0, 1.0, np.where(df["track_r20_prev"] >= 18.0, -1.0, 0.0))
    df["v2_score"] = np.round(df["p1"] + df["p2"] + df["p3"] + df["p4"] + df["p5"] + df["p6"], 1)
    df["tier"] = np.where(df["v2_score"] >= 2.5, "S", np.where(df["v2_score"] >= 0.5, "A", "B"))
    df["eq5_score"] = (
        np.where(strong, 1, -1)
        + np.where(df["bowley"] >= 0.20, 1, np.where(df["bowley"] <= -0.15, -1, 0))
        + np.where(df["mcap_minus_eq"] <= -0.25, 1, np.where(df["mcap_minus_eq"].abs() < 0.15, -1, 0))
        + np.where(df["t0_std"] >= 3.5, 1, np.where(df["t0_std"] < 2.2, -1, 0))
        + np.where(climax_dead, -1, np.where(lu_cnt.isin([1, 2]), 1, 0))
    ).astype(int)
    df["qtr"] = pd.to_datetime(df["buy_date"]).dt.to_period("Q").astype(str)

    # Verify alignment with SSOT
    ssot_c1 = ssot[ssot["c1_buy"]].copy()
    ssot_keys = set(zip(ssot_c1["buy_date"], ssot_c1["l3_name_1"]))
    rich_keys = set(zip(df["buy_date"], df["l3_name"]))
    assert len(ssot_keys & rich_keys) == len(df) == 263, f"SSOT/RICH mismatch: {len(ssot_keys & rich_keys)}"
    assert (df["tier"] == "S").sum() == 122, f"Expected S=122, got {(df['tier']=='S').sum()}"

    # Pool loading: latest vs 2026-12-15 snapshot audit
    p_latest = {s["seg"]: [str(c)[:6] for c in s["codes"]]
                for gs in json.loads(POOLS_LATEST_JSON.read_text(encoding="utf-8"))["l1_segments"].values() for s in gs}
    p_20261215 = {s["seg"]: [str(c)[:6] for c in s["codes"]]
                  for gs in json.loads(POOLS_20261215_JSON.read_text(encoding="utf-8"))["l1_segments"].values() for s in gs}
    c1_segs = set(df["l3_name"].unique())
    meta = {
        "n_ssot_c1": int(len(ssot_c1)),
        "n_rich_c1": int(len(df)),
        "unique_c1_segs": int(len(c1_segs)),
        "pools_latest_seg_match": int(len(c1_segs & set(p_latest))),
        "pools_20261215_seg_match": int(len(c1_segs & set(p_20261215))),
        "pool_used_for_stock_reconstruction": "l3_9pt_audited_core_pools_20261215.json (87/87 seg match; latest 2026-12-22 reorg only matches 63/87)",
        "tier_counts": {t: int((df["tier"] == t).sum()) for t in ["S", "A", "B"]},
        "date_range": [str(df["buy_date"].min()), str(df["buy_date"].max())],
    }
    return df, p_20261215, meta


def load_daily_and_sfc(all_codes: list[str]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, Any]]:
    c_set = set(all_codes)
    q_cols = ["ticker", "date", "open", "high", "low", "close", "volume", "amount", "qfq_factor"]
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
    del_overlap = len(c_set & set(del_all))

    raw = pl.concat([lf_live, lf_del]).with_columns([
        pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("c"),
        pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
        pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0).alias("q"),
    ]).with_columns([
        (pl.col("open") / pl.col("q")).alias("ao"),
        (pl.col("high") / pl.col("q")).alias("ah"),
        (pl.col("low") / pl.col("q")).alias("al"),
        (pl.col("close") / pl.col("q")).alias("ac"),
    ]).select(["c", "dt", "ao", "ah", "al", "ac", "volume", "amount", "is_delisted"]).collect(engine="streaming").to_pandas()
    # Deduplicate keeping live bar if duplicate
    raw = raw.sort_values(["c", "dt", "is_delisted"]).drop_duplicates(["c", "dt"], keep="first")

    mats = {
        "po": raw.pivot_table(index="dt", columns="c", values="ao"),
        "ph": raw.pivot_table(index="dt", columns="c", values="ah"),
        "pl": raw.pivot_table(index="dt", columns="c", values="al"),
        "pc": raw.pivot_table(index="dt", columns="c", values="ac"),
        "pv": raw.pivot_table(index="dt", columns="c", values="volume"),
        "pa": raw.pivot_table(index="dt", columns="c", values="amount"),
    }
    sfc = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "code6", "is_st", "real_free_mcap_yi", "amt_20d_mean"])
        .filter((pl.col("code6").is_in(all_codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-20"))
        .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
        .collect(engine="streaming").to_pandas()
    )
    sfc_idx = sfc.drop_duplicates(["dt", "code6"], keep="last").set_index(["dt", "code6"])
    meta = {
        "delisted_total_tickers": int(len(del_all)),
        "delisted_pool_overlap": int(del_overlap),
        "daily_max_dt": str(mats["pc"].index.max()),
        "daily_rows_loaded": int(len(raw)),
        "sfc_rows_loaded": int(len(sfc_idx)),
    }
    return mats, sfc_idx, meta


def build_track_paths(
    sig: pd.DataFrame, pools: dict[str, list[str]], mats: dict[str, pd.DataFrame],
    sfc_idx: pd.DataFrame, csi: dict[str, tuple[float, float]]
) -> tuple[pd.DataFrame, dict[int, dict[str, Any]]]:
    po, ph, plm, pc, pv, pa = mats["po"], mats["ph"], mats["pl"], mats["pc"], mats["pv"], mats["pa"]
    dts = list(pc.index)
    d2i = {d: i for i, d in enumerate(dts)}
    pa_ma20 = pa.rolling(20, min_periods=10).mean()
    pa_vr = pa / pa_ma20
    # Vectorized CSI300 series aligned to dts
    csi_o = np.array([csi.get(d, (np.nan, np.nan))[0] for d in dts], dtype=float)
    csi_c = np.array([csi.get(d, (np.nan, np.nan))[1] for d in dts], dtype=float)

    rows = []
    paths: dict[int, dict[str, Any]] = {}
    for idx, r in sig.iterrows():
        td, bd, nm = str(r["trade_date"])[:10], str(r["buy_date"])[:10], str(r["l3_name"])
        ti, bi = d2i.get(td), d2i.get(bd)
        cs = [c for c in pools.get(nm, []) if c in pc.columns]
        if ti is None or bi is None or not cs:
            continue
        buyable = []
        yizi_excl = 0
        st_excl = 0
        for c in cs:
            p0, o1, v1, h1, l1 = pc.at[td, c], po.at[bd, c], pv.at[bd, c], ph.at[bd, c], plm.at[bd, c]
            if not (np.isfinite(p0) and p0 > 0 and np.isfinite(o1) and o1 > 0 and np.isfinite(v1) and v1 > 0):
                continue
            if (td, c) in sfc_idx.index and bool(sfc_idx.loc[(td, c), "is_st"]):
                st_excl += 1
                continue
            gap = (o1 / p0 - 1.0) * 100.0
            if gap >= lim_thresh(c) and np.isfinite(h1) and np.isfinite(l1) and abs(h1 - l1) < 1e-6:
                yizi_excl += 1
                continue
            buyable.append(c)
        if not buyable:
            continue
        # Track equal-weight buy-and-hold portfolio from D1 open up to 20 trading days
        max_h = min(20, len(dts) - bi)
        o_buy = po.loc[bd, buyable].to_numpy(dtype=float)
        sub_c = pc.iloc[bi:bi + max_h][buyable].to_numpy(dtype=float)
        # Handle missing/delisted tail cleanly with last valid price carry-forward
        sub_c_df = pd.DataFrame(sub_c).ffill()
        rel_mat = sub_c_df.to_numpy(dtype=float) / o_buy[None, :]
        nav_arr = np.nanmean(rel_mat, axis=1)
        # Daily step return: r[0] = open->close of buy_date, r[k] = close(k-1)->close(k)
        daily_r = np.zeros(max_h, dtype=float)
        daily_r[0] = nav_arr[0] - 1.0
        for k in range(1, max_h):
            daily_r[k] = (nav_arr[k] / nav_arr[k - 1] - 1.0) if nav_arr[k - 1] > 0 else 0.0
        # Track volume ratio (T+k vs prior 20d avg)
        vr_mat = pa_vr.iloc[bi:bi + max_h][buyable].to_numpy(dtype=float)
        vr_arr = np.nanmedian(vr_mat, axis=1)
        # CSI300 cumulative return from buy_date open to day k close
        co0 = csi_o[bi]
        csi_cum = np.array([
            ((csi_c[bi + k] / co0 - 1.0) * 100.0) if (np.isfinite(co0) and co0 > 0 and np.isfinite(csi_c[bi + k])) else np.nan
            for k in range(max_h)
        ], dtype=float)
        csi_dr = np.zeros(max_h, dtype=float)
        csi_dr[0] = (csi_c[bi] / co0 - 1.0) if (np.isfinite(co0) and co0 > 0 and np.isfinite(csi_c[bi])) else np.nan
        for k in range(1, max_h):
            csi_dr[k] = (csi_c[bi + k] / csi_c[bi + k - 1] - 1.0) if (np.isfinite(csi_c[bi + k - 1]) and csi_c[bi + k - 1] > 0 and np.isfinite(csi_c[bi + k])) else np.nan

        rec: dict[str, Any] = {
            "sig_idx": int(idx), "n_buyable": len(buyable), "st_excl": st_excl, "yizi_excl": yizi_excl,
            "avail_h": int(max_h),
        }
        for H in (1, 3, 5, 10, 15):
            if max_h >= H:
                ret_h = (nav_arr[H - 1] - 1.0) * 100.0
                cr_h = csi_cum[H - 1]
                rec[f"rc_d{H}"] = ret_h
                rec[f"rc_cr{H}"] = cr_h
                rec[f"rc_ex{H}"] = ret_h - cr_h if np.isfinite(cr_h) else np.nan
            else:
                rec[f"rc_d{H}"] = rec[f"rc_cr{H}"] = rec[f"rc_ex{H}"] = np.nan
        if max_h >= 15:
            nav15 = nav_arr[:15]
            rec["rc_max15"] = (float(np.max(nav15)) - 1.0) * 100.0
            peaks = np.maximum.accumulate(nav15)
            rec["rc_dd15"] = float(np.min((nav15 / peaks - 1.0) * 100.0))
        else:
            rec["rc_max15"] = rec["rc_dd15"] = np.nan
        rows.append(rec)
        paths[int(idx)] = {
            "dts": dts[bi:bi + max_h], "nav": nav_arr, "daily_r": daily_r,
            "vr": vr_arr, "csi_cum": csi_cum, "csi_dr": csi_dr,
            "csi_o": csi_o[bi:bi + max_h], "csi_c": csi_c[bi:bi + max_h],
            "buyable": buyable, "bi": bi,
        }
    out_df = sig.reset_index().rename(columns={"index": "sig_idx"}).merge(pd.DataFrame(rows), on="sig_idx", how="inner")
    return out_df, paths


def section1_core_audit(df: pd.DataFrame) -> dict[str, Any]:
    res: dict[str, Any] = {}
    # Parity check between RICH_PQ (d1/d5/d10/max15/dd15) and freshly recomputed a_daily+delisted+ST/yizi-filtered
    parity = {}
    for col_rc, col_rich in [("rc_d1", "d1"), ("rc_d5", "d5"), ("rc_d10", "d10"), ("rc_ex5", "d5_ex300")]:
        m = df[col_rc].notna() & df[col_rich].notna()
        diff = df.loc[m, col_rc] - df.loc[m, col_rich]
        parity[col_rich] = {
            "n": int(m.sum()), "mean_diff": clean_num(float(diff.mean())),
            "med_abs_diff": clean_num(float(diff.abs().median())),
            "corr": clean_num(float(df.loc[m, col_rc].corr(df.loc[m, col_rich])), 4),
        }
    res["parity_recomputed_vs_rich"] = parity
    res["st_excl_total"] = int(df["st_excl"].sum())
    res["yizi_excl_total"] = int(df["yizi_excl"].sum())

    # Tier tables across D1/D3/D5/D10/D15 (recomputed ex CSI300) + raw + Max15/DD15 + multi-cost bps
    tiers_out = {}
    for grp_nm, sub in [("ALL", df), ("S", df[df["tier"] == "S"]), ("A", df[df["tier"] == "A"]), ("B", df[df["tier"] == "B"])]:
        h_stats = {}
        for H in (1, 3, 5, 10, 15):
            h_stats[f"D{H}_raw_0bps"] = split_25_26(sub, f"rc_d{H}", cost_rt=0.0)
            h_stats[f"D{H}_ex300_120bps"] = split_25_26(sub, f"rc_ex{H}", cost_rt=1.20)
            if H in (5, 10, 15):
                h_stats[f"D{H}_ex300_bps_grid"] = {
                    f"{bps}bps": clean_num(float((sub[f"rc_ex{H}"].dropna() - bps / 100.0).mean()))
                    for bps in (0, 25, 60, 120)
                }
        h_stats["Max15_raw"] = split_25_26(sub, "rc_max15", cost_rt=0.0)
        h_stats["DD15_raw"] = split_25_26(sub, "rc_dd15", cost_rt=0.0)
        h_stats["RICH_D5_ref_0bps"] = split_25_26(sub, "d5", cost_rt=0.0)
        h_stats["RICH_D5_ex300_120bps"] = split_25_26(sub, "d5_ex300", cost_rt=1.20)
        tiers_out[grp_nm] = h_stats
    res["tiers"] = tiers_out

    # Spreads: S vs B, S vs A, A vs B on ex300_120bps (same fixed cost cancels in difference)
    s_df, a_df, b_df = df[df["tier"] == "S"], df[df["tier"] == "A"], df[df["tier"] == "B"]
    spreads = {}
    for H in (1, 3, 5, 10, 15):
        col = f"rc_ex{H}"
        spreads[f"D{H}_ex300"] = {
            "S_minus_B_all": welch_spread(s_df[col], s_df["buy_date"], b_df[col], b_df["buy_date"]),
            "S_minus_A_all": welch_spread(s_df[col], s_df["buy_date"], a_df[col], a_df["buy_date"]),
            "A_minus_B_all": welch_spread(a_df[col], a_df["buy_date"], b_df[col], b_df["buy_date"]),
            "S_minus_B_2025": welch_spread(s_df[s_df["yr"] == "2025"][col], s_df[s_df["yr"] == "2025"]["buy_date"], b_df[b_df["yr"] == "2025"][col], b_df[b_df["yr"] == "2025"]["buy_date"]),
            "S_minus_B_2026": welch_spread(s_df[s_df["yr"] == "2026"][col], s_df[s_df["yr"] == "2026"]["buy_date"], b_df[b_df["yr"] == "2026"][col], b_df[b_df["yr"] == "2026"]["buy_date"]),
        }
    res["spreads"] = spreads

    # 8-quarter consistency
    qtrs = {}
    for q, g in df.groupby("qtr"):
        q_row = {"ALL": cluster_stats(g["rc_ex5"], g["buy_date"], 1.20)}
        for t in ("S", "A", "B"):
            gt = g[g["tier"] == t]
            q_row[t] = cluster_stats(gt["rc_ex5"], gt["buy_date"], 1.20)
        q_row["S_beats_B"] = (
            bool(q_row["S"]["mean"] > q_row["B"]["mean"])
            if (q_row["S"]["mean"] is not None and q_row["B"]["mean"] is not None) else None
        )
        qtrs[q] = q_row
    res["quarters_d5_ex300_120bps"] = qtrs

    # Eq5 comparison (zero-R20 parallel tracker)
    eq5_buckets = {
        "eq5_ge3": df["eq5_score"] >= 3,
        "eq5_eq2": df["eq5_score"] == 2,
        "eq5_0to1": (df["eq5_score"] >= 0) & (df["eq5_score"] <= 1),
        "eq5_le_neg1": df["eq5_score"] <= -1,
        "eq5_ge2_vs_S": df["eq5_score"] >= 2,
    }
    eq5_out = {}
    for nm, m in eq5_buckets.items():
        sub = df[m]
        eq5_out[nm] = {
            "D5_ex300_120bps": split_25_26(sub, "rc_ex5", cost_rt=1.20),
            "D10_ex300_120bps": split_25_26(sub, "rc_ex10", cost_rt=1.20),
            "D15_ex300_120bps": split_25_26(sub, "rc_ex15", cost_rt=1.20),
            "DD15_mean": clean_num(float(sub["rc_dd15"].mean())),
        }
    res["eq5_comparison"] = eq5_out

    # Drop-one-pillar sensitivity for v2_score (check overfitting / pillar reliance)
    ablation = {}
    for pcol in ("p1", "p2", "p3", "p4", "p5", "p6"):
        v2_drop = df["v2_score"] - df[pcol]
        # Keep comparable S cutoff scaled to drop-one
        sm = v2_drop >= 2.0
        bm = v2_drop < 0.0
        ablation[f"drop_{pcol}"] = {
            "S_ge2": split_25_26(df[sm], "rc_ex5", cost_rt=1.20),
            "B_lt0": split_25_26(df[bm], "rc_ex5", cost_rt=1.20),
            "S_minus_B": welch_spread(df.loc[sm, "rc_ex5"], df.loc[sm, "buy_date"], df.loc[bm, "rc_ex5"], df.loc[bm, "buy_date"]),
        }
    res["v2_drop_one_pillar_ablation"] = ablation
    return res


def build_fresh_5m_stock_matrix(
    sig_df: pd.DataFrame, pools: dict[str, list[str]], mats: dict[str, pd.DataFrame],
    sfc_idx: pd.DataFrame, csi: dict[str, tuple[float, float]]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    po, ph, plm, pc, pv = mats["po"], mats["ph"], mats["pl"], mats["pc"], mats["pv"]
    dts = list(pc.index)
    d2i = {d: i for i, d in enumerate(dts)}
    r20_m = (pc / pc.shift(20) - 1.0) * 100.0
    r40_m = (pc / pc.shift(40) - 1.0) * 100.0
    pr_m = pc.pct_change(fill_method=None) * 100.0

    need_by_code: dict[str, set[str]] = {}
    for r in sig_df.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        for c in pools.get(str(r.l3_name), []):
            if c in pc.columns:
                need_by_code.setdefault(c, set()).add(bd)

    intra: dict[tuple[str, str], dict[str, Any]] = {}
    shards_found = 0
    for c, bds in need_by_code.items():
        fp = SHARDS_5M_DIR / f"{c}.parquet"
        if not fp.exists():
            continue
        shards_found += 1
        try:
            df5 = (
                pl.scan_parquet(fp)
                .select(["date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
                .filter(pl.col("date").is_in(list(bds)))
                .collect(engine="streaming").to_pandas()
            )
        except Exception:
            continue
        if df5.empty:
            continue
        for bd, g in df5.groupby("date"):
            g = g.sort_values("hhmm_int")
            o0 = float(g["open"].iloc[0])
            if not np.isfinite(o0) or o0 <= 0:
                continue
            m: dict[str, Any] = {}
            for hh_i, hh_s in [(935, "0935"), (945, "0945"), (1000, "1000"), (1430, "1430")]:
                sub = g[g["hhmm_int"] == hh_i]
                if len(sub):
                    m[hh_s] = float(sub["close"].iloc[0]) / o0
            m["close"] = float(g["close"].iloc[-1]) / o0
            m["s0935_above"] = bool(m["0935"] > 1.0) if "0935" in m else None
            # Running VWAP (fix lot x100 scaling automatically if needed)
            cum_a = g["amount"].cumsum().to_numpy(float)
            cum_v = g["volume"].cumsum().to_numpy(float)
            vw = np.where(cum_v > 0, cum_a / cum_v, g["close"].to_numpy(float))
            if abs(vw[0] / o0 - 1.0) > 0.25:
                vw = np.where(cum_v > 0, cum_a / (cum_v * 100.0), g["close"].to_numpy(float))
            lows = g["low"].to_numpy(float)
            hhs = g["hhmm_int"].to_numpy(int)
            vh = np.where((hhs >= 940) & (lows <= vw))[0]
            m["hit_vwap"] = float(vw[vh[0]]) / o0 if len(vh) else m["close"]
            # Check dip -2% / -3% strictly after bar 0 open (all bars of day 0)
            fb_px = m.get("1430", m["close"])
            for dk, dv in [("d2", 0.98), ("d3", 0.97)]:
                hit = g[g["low"] <= o0 * dv]
                m[f"{dk}_hit"] = bool(len(hit) > 0)
                m[f"{dk}_fb"] = dv if len(hit) else fb_px
            # Sanity ratio check against daily open (warn/drop extreme split/scale mismatch > 8%)
            intra[(c, str(bd)[:10])] = (o0, m)
    meta_5m = {"codes_requested": len(need_by_code), "shards_found": shards_found, "stock_days_5m": len(intra)}
    return _assemble_stock_matrix(sig_df, pools, mats, sfc_idx, csi, intra, r20_m, r40_m, pr_m, dts, d2i, meta_5m)


def _assemble_stock_matrix(
    sig_df: pd.DataFrame, pools: dict[str, list[str]], mats: dict[str, pd.DataFrame],
    sfc_idx: pd.DataFrame, csi: dict[str, tuple[float, float]],
    intra: dict[tuple[str, str], tuple[float, dict[str, Any]]],
    r20_m: pd.DataFrame, r40_m: pd.DataFrame, pr_m: pd.DataFrame,
    dts: list[str], d2i: dict[str, int], meta_5m: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    po, ph, plm, pc, pv = mats["po"], mats["ph"], mats["pl"], mats["pc"], mats["pv"]
    frames = []
    mismatch_cnt = 0
    for r in sig_df.itertuples(index=False):
        td, bd, nm = str(r.trade_date)[:10], str(r.buy_date)[:10], str(r.l3_name)
        if td not in d2i or bd not in d2i:
            continue
        bi = d2i[bd]
        co0 = csi.get(bd, (np.nan, np.nan))[0]
        def _csi_r(h: int) -> float:
            if bi + h - 1 >= len(dts) or not (np.isfinite(co0) and co0 > 0):
                return np.nan
            c_h = csi.get(dts[bi + h - 1], (np.nan, np.nan))[1]
            return (c_h / co0 - 1.0) * 100.0 if np.isfinite(c_h) else np.nan
        cr1, cr5, cr10, cr15 = _csi_r(1), _csi_r(5), _csi_r(10), _csi_r(15)
        # CSI300 forward from D2 open (for Day-1 loss recovery D2_open -> D5/D10)
        d2_co = csi.get(dts[bi + 1], (np.nan, np.nan))[0] if bi + 1 < len(dts) else np.nan
        def _csi_d2_r(h: int) -> float:
            if bi + h - 1 >= len(dts) or not (np.isfinite(d2_co) and d2_co > 0):
                return np.nan
            c_h = csi.get(dts[bi + h - 1], (np.nan, np.nan))[1]
            return (c_h / d2_co - 1.0) * 100.0 if np.isfinite(c_h) else np.nan
        cr_d2_5, cr_d2_10 = _csi_d2_r(5), _csi_d2_r(10)

        s_rows = []
        for c in pools.get(nm, []):
            if c not in pc.columns or (c, bd) not in intra:
                continue
            p0, o1, v1, h1, l1, c1p = pc.at[td, c], po.at[bd, c], pv.at[bd, c], ph.at[bd, c], plm.at[bd, c], pc.at[bd, c]
            if not (np.isfinite(p0) and p0 > 0 and np.isfinite(o1) and o1 > 0 and np.isfinite(v1) and v1 > 0 and np.isfinite(c1p)):
                continue
            if (td, c) in sfc_idx.index:
                sr = sfc_idx.loc[(td, c)]
                if bool(sr["is_st"]):
                    continue
                fm = float(sr["real_free_mcap_yi"]) if pd.notna(sr["real_free_mcap_yi"]) else np.nan
                a20 = float(sr["amt_20d_mean"]) if pd.notna(sr["amt_20d_mean"]) else np.nan
            else:
                fm, a20 = np.nan, np.nan
            gap = (o1 / p0 - 1.0) * 100.0
            if gap >= lim_thresh(c) and np.isfinite(h1) and np.isfinite(l1) and abs(h1 - l1) < 1e-6:
                continue
            _, im = intra[(c, bd)]
            if abs(im["close"] - (c1p / o1)) > 0.03:
                mismatch_cnt += 1
                continue
            c5p = pc.at[dts[bi + 4], c] if bi + 4 < len(dts) else np.nan
            c10p = pc.at[dts[bi + 9], c] if bi + 9 < len(dts) else np.nan
            c15p = pc.at[dts[bi + 14], c] if bi + 14 < len(dts) else np.nan
            o2p = po.at[dts[bi + 1], c] if bi + 1 < len(dts) else np.nan
            rec: dict[str, Any] = {
                "yr": bd[:4], "buy_date": bd, "seg": nm, "tier": r.tier,
                "mean_ex": float(r.mean_ex), "code": c, "is20": c.startswith(("30", "68")),
                "gap": gap, "fm": fm, "a20": a20,
                "t0_ret": float(pr_m.at[td, c]) if pd.notna(pr_m.at[td, c]) else np.nan,
                "r20": float(r20_m.at[td, c]) if pd.notna(r20_m.at[td, c]) else np.nan,
                "r40": float(r40_m.at[td, c]) if pd.notna(r40_m.at[td, c]) else np.nan,
                "open_d1": (c1p / o1 - 1.0) * 100.0,
                "open_d5": (c5p / o1 - 1.0) * 100.0 if np.isfinite(c5p) else np.nan,
                "open_d10": (c10p / o1 - 1.0) * 100.0 if np.isfinite(c10p) else np.nan,
                "open_d15": (c15p / o1 - 1.0) * 100.0 if np.isfinite(c15p) else np.nan,
                "d2o_d5": (c5p / o2p - 1.0) * 100.0 if (np.isfinite(c5p) and np.isfinite(o2p) and o2p > 0) else np.nan,
                "d2o_d10": (c10p / o2p - 1.0) * 100.0 if (np.isfinite(c10p) and np.isfinite(o2p) and o2p > 0) else np.nan,
                "cr1": cr1, "cr5": cr5, "cr10": cr10, "cr15": cr15,
                "cr_d2_5": cr_d2_5, "cr_d2_10": cr_d2_10,
                "s0935_above": im.get("s0935_above"),
                "d2_hit": im.get("d2_hit"), "d3_hit": im.get("d3_hit"),
            }
            for k in ("0935", "0945", "1000", "1430", "hit_vwap", "d2_fb", "d3_fb"):
                rat = im.get(k, np.nan)
                if np.isfinite(rat) and rat > 0:
                    ep = o1 * rat
                    rec[f"{k}_d1"] = (c1p / ep - 1.0) * 100.0
                    rec[f"{k}_d5"] = (c5p / ep - 1.0) * 100.0 if np.isfinite(c5p) else np.nan
                    rec[f"{k}_d10"] = (c10p / ep - 1.0) * 100.0 if np.isfinite(c10p) else np.nan
                else:
                    rec[f"{k}_d1"] = rec[f"{k}_d5"] = rec[f"{k}_d10"] = np.nan
            s_rows.append(rec)
        if not s_rows:
            continue
        sdf = pd.DataFrame(s_rows)
        sdf["trk_d5_5m"] = sdf["open_d5"].mean()
        sdf["trk_d10_5m"] = sdf["open_d10"].mean()
        sdf["d5_vs_trk"] = sdf["open_d5"] - sdf["trk_d5_5m"]
        sdf["d10_vs_trk"] = sdf["open_d10"] - sdf["trk_d10_5m"]
        sdf["open_d5_ex"] = sdf["open_d5"] - sdf["cr5"]
        sdf["open_d10_ex"] = sdf["open_d10"] - sdf["cr10"]
        frames.append(sdf)
    stk = pd.concat(frames, ignore_index=True)
    # Cross-check parity with MAT5M_PQ (RD084)
    mat_old = pd.read_parquet(MAT5M_PQ)
    ov = stk.merge(mat_old[["bd", "seg", "code", "open_d5", "0935_d5"]], left_on=["buy_date", "seg", "code"], right_on=["bd", "seg", "code"], suffixes=("", "_rd084"))
    meta_5m.update({
        "stock_days_final": int(len(stk)),
        "unique_tracks_covered": int(stk[["buy_date", "seg"]].drop_duplicates().shape[0]),
        "tracks_by_tier": {t: int(stk[stk["tier"] == t][["buy_date", "seg"]].drop_duplicates().shape[0]) for t in ("S", "A", "B")},
        "mismatch_dropped_gt3pct": int(mismatch_cnt),
        "rd084_overlap_rows": int(len(ov)),
        "rd084_open_d5_corr": clean_num(float(ov["open_d5"].corr(ov["open_d5_rd084"])), 4) if len(ov) > 10 else None,
        "rd084_0935_d5_corr": clean_num(float(ov["0935_d5"].corr(ov["0935_d5_rd084"])), 4) if len(ov) > 10 else None,
    })
    return stk, meta_5m


def _eval_entry_subset(sub: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"n_obs": int(len(sub)), "n_days": int(sub["buy_date"].nunique())}
    if len(sub) == 0:
        return out
    out["d2_fill_pct"] = clean_num(float(sub["d2_hit"].mean() * 100.0), 1)
    out["d3_fill_pct"] = clean_num(float(sub["d3_hit"].mean() * 100.0), 1)
    out["s0935_above_pct"] = clean_num(float(sub["s0935_above"].dropna().mean() * 100.0), 1)
    # 09:30 baseline net_120 ex300
    base_d5 = sub["open_d5"] - sub["cr5"]
    out["open_0930"] = {
        "d1_raw": clean_num(float(sub["open_d1"].mean())),
        "d5_ex300_120": split_25_26(sub.assign(_v=base_d5), "_v", cost_rt=1.20),
        "d10_ex300_120": clean_num(float((sub["open_d10"] - sub["cr10"]).dropna().mean() - 1.20)),
    }
    timings = {}
    for k in ("0935", "0945", "1000", "1430", "hit_vwap", "d2_fb", "d3_fb"):
        m = sub[f"{k}_d5"].notna() & sub["open_d5"].notna()
        s = sub[m]
        d5_delta = s[f"{k}_d5"] - s["open_d5"]
        s_d = s.assign(_dl=d5_delta, _ex=s[f"{k}_d5"] - s["cr5"])
        timings[k] = {
            "d5_ex300_120_mean": clean_num(float(s_d["_ex"].mean() - 1.20)) if len(s_d) else None,
            "d5_delta_vs_open": split_25_26(s_d, "_dl", cost_rt=0.0),
            "d1_delta_mean": clean_num(float((s[f"{k}_d1"] - s["open_d1"]).mean())) if len(s) else None,
            "d10_delta_mean": clean_num(float((s[f"{k}_d10"] - s["open_d10"]).dropna().mean())) if len(s) else None,
        }
    # 09:35 stand-above-open filter: (a) keep & buy at 09:35 else skip; (b) buy 09:35 else 14:30
    mv = sub["s0935_above"].notna() & sub["0935_d5"].notna() & sub["open_d5"].notna() & sub["cr5"].notna()
    sv = sub[mv].copy()
    if len(sv):
        keep = sv["s0935_above"].astype(bool)
        kept = sv[keep]
        timings["s0935_above_skip"] = {
            "kept_pct": clean_num(float(keep.mean() * 100.0), 1),
            "kept_d5_ex300_120": split_25_26(kept.assign(_v=kept["0935_d5"] - kept["cr5"]), "_v", cost_rt=1.20) if len(kept) else None,
            "kept_vs_open_unpaired": welch_spread(kept["0935_d5"] - kept["cr5"], kept["buy_date"], sv["open_d5"] - sv["cr5"], sv["buy_date"]) if len(kept) else None,
            # Unconditional cash-when-skipped portfolio delta (paid 120bps only when traded!)
            "uncond_d5_net120_delta": clean_num(float(
                np.where(keep, sv["0935_d5"] - sv["cr5"] - 1.20, 0.0).mean()
                - (sv["open_d5"] - sv["cr5"] - 1.20).mean()
            )),
        }
        r_or1430 = np.where(keep, sv["0935_d5"], sv["1430_d5"])
        timings["s0935_above_or_1430"] = {
            "d5_delta_vs_open": split_25_26(sv.assign(_dl=r_or1430 - sv["open_d5"]), "_dl", cost_rt=0.0),
        }
    out["timings"] = timings
    return out


def section2_intraday_entry(stk: pd.DataFrame) -> dict[str, Any]:
    res: dict[str, Any] = {"by_tier": {}, "by_tier_x_track_mean_ex": {}, "by_tier_x_stock_gap": {}}
    for t in ("S", "A", "B"):
        st = stk[stk["tier"] == t]
        res["by_tier"][t] = _eval_entry_subset(st)
        res["by_tier_x_track_mean_ex"][t] = {
            "trk_ex_lt2": _eval_entry_subset(st[st["mean_ex"] < 2.0]),
            "trk_ex_ge2": _eval_entry_subset(st[st["mean_ex"] >= 2.0]),
        }
        res["by_tier_x_stock_gap"][t] = {
            "gap_lt2": _eval_entry_subset(st[st["gap"] < 2.0]),
            "gap_2to3": _eval_entry_subset(st[(st["gap"] >= 2.0) & (st["gap"] < 3.0)]),
            "gap_ge3": _eval_entry_subset(st[st["gap"] >= 3.0]),
        }
    return res


def _factor_bucket_stats(df: pd.DataFrame, mask: pd.Series) -> dict[str, Any]:
    s = df[mask]
    return {
        "d5_ex300_120bps": split_25_26(s, "open_d5_ex", cost_rt=1.20),
        "d5_vs_track": split_25_26(s, "d5_vs_trk", cost_rt=0.0),
        "d10_vs_track_mean": clean_num(float(s["d10_vs_trk"].dropna().mean())) if len(s) else None,
        "d1_raw_mean": clean_num(float(s["open_d1"].dropna().mean())) if len(s) else None,
    }


def section3_stock_factors(stk: pd.DataFrame) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for t in ("S", "A", "B"):
        st = stk[stk["tier"] == t].copy()
        out_t: dict[str, Any] = {}
        out_t["mcap_yi"] = {
            "lt40": _factor_bucket_stats(st, st["fm"] < 40),
            "40to120": _factor_bucket_stats(st, (st["fm"] >= 40) & (st["fm"] < 120)),
            "ge120": _factor_bucket_stats(st, st["fm"] >= 120),
        }
        out_t["gap_pct"] = {
            "lt0": _factor_bucket_stats(st, st["gap"] < 0),
            "0to2": _factor_bucket_stats(st, (st["gap"] >= 0) & (st["gap"] < 2)),
            "2to4": _factor_bucket_stats(st, (st["gap"] >= 2) & (st["gap"] < 4)),
            "ge4": _factor_bucket_stats(st, st["gap"] >= 4),
        }
        out_t["amt20_yi"] = {
            "lt2": _factor_bucket_stats(st, st["a20"] < 2),
            "2to8": _factor_bucket_stats(st, (st["a20"] >= 2) & (st["a20"] < 8)),
            "ge8": _factor_bucket_stats(st, st["a20"] >= 8),
        }
        out_t["r20_1m_pct"] = {
            "lt0": _factor_bucket_stats(st, st["r20"] < 0),
            "0to15": _factor_bucket_stats(st, (st["r20"] >= 0) & (st["r20"] < 15)),
            "ge15": _factor_bucket_stats(st, st["r20"] >= 15),
        }
        out_t["r40_2m_pct"] = {
            "lt0": _factor_bucket_stats(st, st["r40"] < 0),
            "0to20": _factor_bucket_stats(st, (st["r40"] >= 0) & (st["r40"] < 20)),
            "ge20": _factor_bucket_stats(st, st["r40"] >= 20),
        }
        out_t["board_20cm"] = {
            "10cm": _factor_bucket_stats(st, ~st["is20"]),
            "20cm": _factor_bucket_stats(st, st["is20"]),
        }
        # Key cross: mcap x gap (small high-open vs large low/mild-open)
        cross = {}
        for ml, mm in [("small_lt40", st["fm"] < 40), ("mid_40_120", (st["fm"] >= 40) & (st["fm"] < 120)), ("large_ge120", st["fm"] >= 120)]:
            for gl, gm in [("gap_lt2", st["gap"] < 2), ("gap_ge2", st["gap"] >= 2), ("gap_ge3", st["gap"] >= 3)]:
                cross[f"{ml}_x_{gl}"] = _factor_bucket_stats(st, mm & gm)
        out_t["mcap_x_gap"] = cross
        # Factor correlations (d5_vs_trk) for quick comparison across tiers
        corrs = {}
        for fc in ("fm", "gap", "a20", "r20", "r40", "t0_ret"):
            m = st[fc].notna() & st["d5_vs_trk"].notna()
            corrs[fc] = {
                "all": clean_num(float(st.loc[m, fc].corr(st.loc[m, "d5_vs_trk"])), 3) if m.sum() > 20 else None,
                "2025": clean_num(float(st.loc[m & (st["yr"] == "2025"), fc].corr(st.loc[m & (st["yr"] == "2025"), "d5_vs_trk"])), 3) if (m & (st["yr"] == "2025")).sum() > 20 else None,
                "2026": clean_num(float(st.loc[m & (st["yr"] == "2026"), fc].corr(st.loc[m & (st["yr"] == "2026"), "d5_vs_trk"])), 3) if (m & (st["yr"] == "2026")).sum() > 20 else None,
            }
        out_t["corr_with_d5_vs_trk"] = corrs
        res[t] = out_t
    return res


def _sim_swing_rule(daily_r: np.ndarray, vr_arr: np.ndarray, rule: str, end_k: int, cost_ow: float) -> tuple[float, float, int]:
    w = 0.5 if rule.startswith("split50_") else 1.0
    eq = 1.0 - w * cost_ow
    peak = eq
    mdd = 0.0
    trades = 0
    nav = np.cumprod(1.0 + daily_r[:end_k + 1])
    for k in range(end_k + 1):
        eq *= (1.0 + w * daily_r[k])
        if eq > peak:
            peak = eq
        dd = (eq / peak - 1.0) * 100.0
        if dd < mdd:
            mdd = dd
        if k == end_k:
            eq -= w * cost_ow
            break
        rk = daily_r[k] * 100.0
        vrk = vr_arr[k] if np.isfinite(vr_arr[k]) else 1.0
        ma5_k = nav[max(0, k - 4):k + 1].mean()
        bias5 = (nav[k] / ma5_k - 1.0) * 100.0 if ma5_k > 0 else 0.0
        nw = w
        if rule == "hold":
            pass
        elif rule == "climax3_sell50_div1_buy":
            if w > 0.6 and rk >= 3.0:
                nw = 0.5
            elif w < 0.9 and rk <= -1.0:
                nw = 1.0
        elif rule == "climax4_sell50_div15_buy":
            if w > 0.6 and rk >= 4.0:
                nw = 0.5
            elif w < 0.9 and rk <= -1.5:
                nw = 1.0
        elif rule == "climax_vol_sell50_div1_buy":
            if w > 0.6 and rk >= 2.5 and vrk >= 1.8:
                nw = 0.5
            elif w < 0.9 and rk <= -1.0:
                nw = 1.0
        elif rule == "bias5_sell50_ma5_buy":
            if w > 0.6 and bias5 >= 5.0:
                nw = 0.5
            elif w < 0.9 and bias5 <= 0.0:
                nw = 1.0
        elif rule == "climax3_sell50_holdcash":
            if w > 0.6 and rk >= 3.0:
                nw = 0.5
        elif rule == "split50_div1_add":
            if w < 0.9 and k <= 5 and rk <= -1.0:
                nw = 1.0
        if abs(nw - w) > 1e-6:
            eq -= abs(nw - w) * cost_ow
            trades += 1
            w = nw
    return (eq - 1.0) * 100.0, mdd, trades


def _find_exit_k(nav: np.ndarray, rule: str, max_h: int = 15) -> int:
    end_lim = min(max_h, len(nav)) - 1
    if rule == "D5":
        return min(4, end_lim)
    if rule == "D10":
        return min(9, end_lim)
    if rule == "D15":
        return min(14, end_lim)
    if rule == "MA5_1d":
        for k in range(4, end_lim + 1):
            if nav[k] < nav[k - 4:k + 1].mean():
                return k
        return end_lim
    if rule == "MA5_2d":
        for k in range(5, end_lim + 1):
            if nav[k] < nav[k - 4:k + 1].mean() and nav[k - 1] < nav[k - 5:k].mean():
                return k
        return end_lim
    if rule == "MA10_2d":
        for k in range(10, end_lim + 1):
            if nav[k] < nav[k - 9:k + 1].mean() and nav[k - 1] < nav[k - 10:k].mean():
                return k
        return end_lim
    return end_lim


def section4_swing_t_and_recovery(
    sig_df: pd.DataFrame, paths: dict[int, dict[str, Any]], stk: pd.DataFrame
) -> dict[str, Any]:
    res: dict[str, Any] = {"day1_loss_stock": {}, "day1_loss_track": {}, "swing_t": {}, "exit_rules": {}}
    # 4A. Stock-level Day-1 loss recovery (strict D2 open decision)
    for t in ("S", "A", "B"):
        st = stk[stk["tier"] == t]
        out_s = {}
        for lbl, m in [("d1_le_neg2", st["open_d1"] <= -2.0), ("d1_le_neg3", st["open_d1"] <= -3.0), ("d1_gt_neg2", st["open_d1"] > -2.0)]:
            sub = st[m]
            d5_ok, d10_ok = sub["open_d5"].dropna(), sub["open_d10"].dropna()
            out_s[lbl] = {
                "n_obs": int(len(sub)), "n_days": int(sub["buy_date"].nunique()),
                "d5_cum_recover_pct": clean_num(float((d5_ok > 0).mean() * 100.0), 1) if len(d5_ok) else None,
                "d10_cum_recover_pct": clean_num(float((d10_ok > 0).mean() * 100.0), 1) if len(d10_ok) else None,
                "d5_cum_ex300_120bps": split_25_26(sub.assign(_v=sub["open_d5"] - sub["cr5"]), "_v", cost_rt=1.20),
                "fwd_d2o_to_d5_raw": split_25_26(sub, "d2o_d5", cost_rt=0.0),
                "fwd_d2o_to_d5_ex300": split_25_26(sub.assign(_v=sub["d2o_d5"] - sub["cr_d2_5"]), "_v", cost_rt=0.0),
                "fwd_d2o_to_d10_ex300": split_25_26(sub.assign(_v=sub["d2o_d10"] - sub["cr_d2_10"]), "_v", cost_rt=0.0),
            }
        res["day1_loss_stock"][t] = out_s

    # 4A-track. Track-level Day-1 loss recovery (decision at D1 close, forward D1c -> D5c/D10c)
    for t in ("S", "A", "B"):
        st = sig_df[sig_df["tier"] == t]
        out_tr = {}
        for lbl, m in [("d1_le_neg2", st["rc_d1"] <= -2.0), ("d1_le_neg3", st["rc_d1"] <= -3.0), ("d1_gt_neg2", st["rc_d1"] > -2.0)]:
            sub = st[m]
            f_d2_5_ex, f_d2_10_ex = [], []
            for r in sub.itertuples(index=False):
                p = paths[int(r.sig_idx)]
                nav, cc = p["nav"], p["csi_c"]
                if len(nav) >= 5 and np.isfinite(cc[0]) and cc[0] > 0 and np.isfinite(cc[4]):
                    f_d2_5_ex.append((nav[4] / nav[0] - 1.0) * 100.0 - (cc[4] / cc[0] - 1.0) * 100.0)
                else:
                    f_d2_5_ex.append(np.nan)
                if len(nav) >= 10 and np.isfinite(cc[0]) and cc[0] > 0 and np.isfinite(cc[9]):
                    f_d2_10_ex.append((nav[9] / nav[0] - 1.0) * 100.0 - (cc[9] / cc[0] - 1.0) * 100.0)
                else:
                    f_d2_10_ex.append(np.nan)
            out_tr[lbl] = {
                "n_obs": int(len(sub)), "n_days": int(sub["buy_date"].nunique()),
                "d5_cum_recover_pct": clean_num(float((sub["rc_d5"].dropna() > 0).mean() * 100.0), 1) if sub["rc_d5"].notna().any() else None,
                "d10_cum_recover_pct": clean_num(float((sub["rc_d10"].dropna() > 0).mean() * 100.0), 1) if sub["rc_d10"].notna().any() else None,
                "d5_cum_ex300_120bps": split_25_26(sub, "rc_ex5", cost_rt=1.20),
                "fwd_d1c_to_d5_ex300": split_25_26(sub.assign(_v=f_d2_5_ex), "_v", cost_rt=0.0),
                "fwd_d1c_to_d10_ex300": split_25_26(sub.assign(_v=f_d2_10_ex), "_v", cost_rt=0.0),
            }
        res["day1_loss_track"][t] = out_tr

    # 4B. Swing-T across S / A / B (full 15-day tracks only)
    rules = ["hold", "climax3_sell50_div1_buy", "climax4_sell50_div15_buy", "climax_vol_sell50_div1_buy",
             "bias5_sell50_ma5_buy", "climax3_sell50_holdcash", "split50_div1_add"]
    for t in ("S", "A", "B"):
        st = sig_df[(sig_df["tier"] == t) & (sig_df["avail_h"] >= 15)].copy()
        out_sw: dict[str, Any] = {"n_obs": int(len(st))}
        cache: dict[str, list[list[float]]] = {rn: [[], [], [], [], []] for rn in rules}
        for r in st.itertuples(index=False):
            p = paths[int(r.sig_idx)]
            ek_m = _find_exit_k(p["nav"], "MA5_2d", 15)
            for rn in rules:
                r15, dd15, tr15 = _sim_swing_rule(p["daily_r"], p["vr"], rn, 14, COST_ONE_WAY)
                rm, ddm, _ = _sim_swing_rule(p["daily_r"], p["vr"], rn, ek_m, COST_ONE_WAY)
                cache[rn][0].append(r15); cache[rn][1].append(dd15); cache[rn][2].append(tr15)
                cache[rn][3].append(rm); cache[rn][4].append(ddm)
        bds, yrs = st["buy_date"].to_numpy(), st["yr"].to_numpy()
        base15, basem = np.array(cache["hold"][0]), np.array(cache["hold"][3])
        for rn in rules:
            r15_a, dd15_a, tr15_a, rm_a, ddm_a = [np.array(x) for x in cache[rn]]
            out_sw[rn] = {
                "d15_net120_mean": clean_num(float(r15_a.mean())), "d15_dd_mean": clean_num(float(dd15_a.mean())),
                "d15_trades_mean": clean_num(float(tr15_a.mean()), 2),
                "d15_delta_vs_hold": paired_cluster_diff(r15_a, base15, bds),
                "d15_delta_2025": clean_num(float((r15_a[yrs == "2025"] - base15[yrs == "2025"]).mean())) if (yrs == "2025").any() else None,
                "d15_delta_2026": clean_num(float((r15_a[yrs == "2026"] - base15[yrs == "2026"]).mean())) if (yrs == "2026").any() else None,
                "ma5_2d_net120_mean": clean_num(float(rm_a.mean())), "ma5_2d_dd_mean": clean_num(float(ddm_a.mean())),
                "ma5_2d_delta_vs_hold": paired_cluster_diff(rm_a, basem, bds),
            }
        res["swing_t"][t] = out_sw
    return _section4c_exits(sig_df, paths, res)


def _section4c_exits(sig_df: pd.DataFrame, paths: dict[int, dict[str, Any]], res: dict[str, Any]) -> dict[str, Any]:
    exit_names = ["D5", "D10", "D15", "MA5_1d", "MA5_2d", "MA10_2d"]
    for t in ("S", "A", "B"):
        st = sig_df[(sig_df["tier"] == t) & (sig_df["avail_h"] >= 15)].copy()
        out_ex: dict[str, Any] = {"n_obs": int(len(st)), "exit_exec": "close_of_trigger_day"}
        bds, yrs = st["buy_date"].to_numpy(), st["yr"].to_numpy()
        d15_arr = None
        store: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for en in exit_names:
            rets_ex, rets_raw, dds, holds = [], [], [], []
            for r in st.itertuples(index=False):
                p = paths[int(r.sig_idx)]
                ek = _find_exit_k(p["nav"], en, 15)
                gross = (p["nav"][ek] - 1.0) * 100.0
                cr = p["csi_cum"][ek]
                net_ex = (gross - cr - COST_RT_MAIN) if np.isfinite(cr) else np.nan
                sub_nav = p["nav"][:ek + 1]
                pk = np.maximum.accumulate(sub_nav)
                dd = float(np.min((sub_nav / pk - 1.0) * 100.0))
                rets_ex.append(net_ex); rets_raw.append(gross - COST_RT_MAIN); dds.append(dd); holds.append(ek + 1)
            store[en] = (np.array(rets_ex, float), np.array(dds, float), np.array(holds, float))
            if en == "D15":
                d15_arr = store[en][0]
        for en in exit_names:
            ex_a, dd_a, h_a = store[en]
            out_ex[en] = {
                "all": cluster_stats(ex_a, bds, 0.0),
                "2025": cluster_stats(ex_a[yrs == "2025"], bds[yrs == "2025"], 0.0),
                "2026": cluster_stats(ex_a[yrs == "2026"], bds[yrs == "2026"], 0.0),
                "avg_hold_days": clean_num(float(h_a.mean()), 2),
                "avg_mdd_pct": clean_num(float(dd_a.mean()), 2),
                "delta_vs_D15": paired_cluster_diff(ex_a, d15_arr, bds),
            }
        res["exit_rules"][t] = out_ex
    return res


def section5_failure_pockets(sig_df: pd.DataFrame) -> dict[str, Any]:
    s = sig_df[sig_df["tier"] == "S"].copy().sort_values("buy_date").reset_index(drop=True)
    dts = pd.to_datetime(s["buy_date"])
    s["days_prev_S"] = dts.diff().dt.days
    pockets: dict[str, Any] = {}
    conds = {
        "mkt_t0_ret_lt0": s["mkt_t0_ret"] < 0.0,
        "mkt_t0_ret_ge0": s["mkt_t0_ret"] >= 0.0,
        "mkt_up_ratio_lt040": s["mkt_up_ratio"] < 0.40,
        "mkt_up_ratio_ge040": s["mkt_up_ratio"] >= 0.40,
        "csi_vs_ma20_lt0": s["csi_vs_ma20"] < 0.0,
        "csi_vs_ma20_ge0": s["csi_vs_ma20"] >= 0.0,
        "csi_r5_lt0": s["csi_r5"] < 0.0,
        "csi_r20_lt0": s["csi_r20"] < 0.0,
        "mk_vr_shrink_lt090": s["mk_vr"] < 0.90,
        "mk_vr_mid_090_115": (s["mk_vr"] >= 0.90) & (s["mk_vr"] < 1.15),
        "mk_vr_expand_ge115": s["mk_vr"] >= 1.15,
        "mean_ex_ge2": s["mean_ex"] >= 2.0,
        "mean_ex_ge3": s["mean_ex"] >= 3.0,
        "mean_ex_lt1": s["mean_ex"] < 1.0,
        "top1_gap_ge7": s["top1_gap"] >= 7.0,
        "mkt_t1_gap_lt_neg05": s["mkt_t1_gap"] < -0.5,
        "mkt_t1_gap_ge05": s["mkt_t1_gap"] >= 0.5,
        "l1_streak_ge2": s["l1_streak"] >= 2,
        "l3_streak_ge2": s["l3_streak"] >= 2,
        "l1_cnt5_ge3": s["l1_cnt5"] >= 3,
        "l1_cnt10_ge5": s["l1_cnt10"] >= 5,
        "l3_cnt10_ge3": s["l3_cnt10"] >= 3,
        "track_r20_ge18": s["track_r20_prev"] >= 18.0,
        "track_r20_le5": s["track_r20_prev"] <= 5.0,
        "track_pos60_ge085": s["track_pos60"] >= 0.85,
        "lu_cnt_ge4": s["lu_cnt"] >= 4,
        "lu_cnt_0": s["lu_cnt"] == 0,
        "prev_S_le3d": s["days_prev_S"] <= 3,
        "prev_S_le5d": s["days_prev_S"] <= 5,
        "pre_alert_true": s["pre_alert"].astype(bool),
        "pre_alert_false": ~s["pre_alert"].astype(bool),
        "rel_vr_ge20": s["rel_vr"] >= 2.0,
        "rel_vr_lt12": s["rel_vr"] < 1.2,
        "has_zsxq_true": s["has_zsxq"].astype(bool),
        "mcap_minus_eq_pos": s["mcap_minus_eq"] > 0.0,
        "bowley_lt0": s["bowley"] < 0.0,
    }
    for nm, m in conds.items():
        sub = s[m]
        pockets[nm] = {
            "D5_ex300_120bps": split_25_26(sub, "rc_ex5", cost_rt=1.20),
            "D10_ex300_120bps": split_25_26(sub, "rc_ex10", cost_rt=1.20),
            "DD15_mean": clean_num(float(sub["rc_dd15"].mean())) if len(sub) else None,
        }
    by_grp = {}
    for g, sub in s.groupby("group"):
        by_grp[str(g)] = split_25_26(sub, "rc_ex5", cost_rt=1.20)
    by_l1 = {}
    for l1, sub in s.groupby("l1_name"):
        if len(sub) >= 3:
            by_l1[str(l1)] = split_25_26(sub, "rc_ex5", cost_rt=1.20)
    # Also check A and B failure in shrink market / csi_vs_ma20 < 0 for contrast
    ab_ctx = {}
    for t in ("A", "B"):
        st = sig_df[sig_df["tier"] == t]
        ab_ctx[t] = {
            "csi_vs_ma20_lt0": split_25_26(st[st["csi_vs_ma20"] < 0], "rc_ex5", cost_rt=1.20),
            "csi_vs_ma20_ge0": split_25_26(st[st["csi_vs_ma20"] >= 0], "rc_ex5", cost_rt=1.20),
            "mk_vr_lt090": split_25_26(st[st["mk_vr"] < 0.90], "rc_ex5", cost_rt=1.20),
            "mk_vr_ge090": split_25_26(st[st["mk_vr"] >= 0.90], "rc_ex5", cost_rt=1.20),
        }
    return {"S_pockets": pockets, "S_by_group": by_grp, "S_by_l1_ge3": by_l1, "AB_regime_contrast": ab_ctx}


def _run_portfolio(
    sig_df: pd.DataFrame, paths: dict[int, dict[str, Any]], all_dts: list[str],
    csi: dict[str, tuple[float, float]], max_slots: int, weights: dict[str, float],
    exit_rule: str, cost_rt_bps: float = 120.0
) -> dict[str, Any]:
    cost_ow = (cost_rt_bps / 10000.0) / 2.0
    by_dt: dict[str, list[Any]] = {}
    for r in sig_df.itertuples(index=False):
        by_dt.setdefault(str(r.buy_date)[:10], []).append(r)
    cash = 1.0
    active: list[dict[str, Any]] = []
    eq_hist, dt_hist, exp_hist = [], [], []
    n_trades = 0
    for d in all_dts:
        # Enter new signals at today's open if slot + cash allow
        eq_pre = cash + sum(p["val"] for p in active)
        for r in by_dt.get(d, []):
            wf = weights.get(str(r.tier), 0.0)
            if wf <= 0.0 or len(active) >= max_slots:
                continue
            if any(p["seg"] == r.l3_name for p in active):
                continue
            notional = min(eq_pre * wf / max_slots, cash)
            if notional <= eq_pre * 0.01:
                continue
            p_data = paths[int(r.sig_idx)]
            ek = _find_exit_k(p_data["nav"], exit_rule, 15)
            cash -= notional
            active.append({
                "seg": r.l3_name, "tier": r.tier, "val": notional * (1.0 - cost_ow),
                "k": 0, "end_k": ek, "daily_r": p_data["daily_r"],
            })
            n_trades += 1
        # Mark-to-market through today's close & exit triggered positions
        keep = []
        invested = 0.0
        for p in active:
            k = p["k"]
            rk = p["daily_r"][k] if k < len(p["daily_r"]) else 0.0
            p["val"] *= (1.0 + rk)
            if k >= p["end_k"] or d == all_dts[-1]:
                cash += p["val"] * (1.0 - cost_ow)
            else:
                p["k"] = k + 1
                invested += p["val"]
                keep.append(p)
        active = keep
        eq = cash + invested
        eq_hist.append(eq); dt_hist.append(d); exp_hist.append(invested / eq if eq > 0 else 0.0)

    eq_a = np.array(eq_hist, float)
    dr_a = np.diff(np.concatenate([[1.0], eq_a])) / np.concatenate([[1.0], eq_a[:-1]])
    tot_ret = (eq_a[-1] - 1.0) * 100.0
    n_days = len(eq_a)
    ann_ret = ((eq_a[-1]) ** (252.0 / n_days) - 1.0) * 100.0
    pk = np.maximum.accumulate(eq_a)
    mdd = float(np.min((eq_a / pk - 1.0) * 100.0))
    sharpe = float(np.mean(dr_a) / np.std(dr_a, ddof=1) * math.sqrt(252.0)) if np.std(dr_a, ddof=1) > 1e-12 else 0.0
    calmar = ann_ret / abs(mdd) if abs(mdd) > 1e-6 else None
    # Yearly returns
    yrs = np.array([d[:4] for d in dt_hist])
    def _yr_ret(y: str) -> float | None:
        ix = np.where(yrs == y)[0]
        if not len(ix):
            return None
        base = eq_a[ix[0] - 1] if ix[0] > 0 else 1.0
        return (eq_a[ix[-1]] / base - 1.0) * 100.0
    # CSI300 buy-and-hold exact window
    cc = np.array([csi.get(d, (np.nan, np.nan))[1] for d in all_dts], float)
    cc_ok = pd.Series(cc).ffill().bfill().to_numpy(float)
    csi_eq = cc_ok / cc_ok[0]
    csi_tot = (csi_eq[-1] - 1.0) * 100.0
    def _csi_yr(y: str) -> float | None:
        ix = np.where(yrs == y)[0]
        if not len(ix):
            return None
        base = csi_eq[ix[0] - 1] if ix[0] > 0 else 1.0
        return (csi_eq[ix[-1]] / base - 1.0) * 100.0
    r25, r26 = _yr_ret("2025"), _yr_ret("2026")
    c25, c26 = _csi_yr("2025"), _csi_yr("2026")
    return {
        "n_trades": int(n_trades), "tot_ret_pct": clean_num(tot_ret, 2), "ann_ret_pct": clean_num(ann_ret, 2),
        "mdd_pct": clean_num(mdd, 2), "sharpe": clean_num(sharpe, 2), "calmar": clean_num(calmar, 2),
        "avg_exp_pct": clean_num(float(np.mean(exp_hist) * 100.0), 1),
        "csi_tot_pct": clean_num(csi_tot, 2), "net_ex_tot_pct": clean_num(tot_ret - csi_tot, 2),
        "r2025": clean_num(r25, 2), "ex2025": clean_num(r25 - c25 if (r25 is not None and c25 is not None) else None, 2),
        "r2026": clean_num(r26, 2), "ex2026": clean_num(r26 - c26 if (r26 is not None and c26 is not None) else None, 2),
    }


def section5_portfolio_sim(
    sig_df: pd.DataFrame, paths: dict[int, dict[str, Any]], mats: dict[str, pd.DataFrame],
    csi: dict[str, tuple[float, float]]
) -> dict[str, Any]:
    d_start = str(sig_df["buy_date"].min())
    csi_max = max(csi.keys())
    all_dts = [d for d in mats["pc"].index if d_start <= d <= csi_max]
    schemes = {
        "All_100_100_100": {"S": 1.0, "A": 1.0, "B": 1.0},
        "SA_100_100_0": {"S": 1.0, "A": 1.0, "B": 0.0},
        "Tiered_100_75_0": {"S": 1.0, "A": 0.75, "B": 0.0},
        "Tiered_100_50_0": {"S": 1.0, "A": 0.5, "B": 0.0},
        "Tiered_100_50_25": {"S": 1.0, "A": 0.5, "B": 0.25},
        "S_Only_100_0_0": {"S": 1.0, "A": 0.0, "B": 0.0},
    }
    out: dict[str, Any] = {"calendar": [all_dts[0], all_dts[-1], len(all_dts)], "sims_120bps": {}, "cost_sens_2slot_MA5_2d": {}}
    for ex_rule in ("D5", "D10", "MA5_2d", "D15"):
        out["sims_120bps"][ex_rule] = {}
        for slots in (1, 2, 3):
            out["sims_120bps"][ex_rule][f"{slots}slot"] = {
                sn: _run_portfolio(sig_df, paths, all_dts, csi, slots, w, ex_rule, 120.0)
                for sn, w in schemes.items()
            }
    for bps in (0.0, 25.0, 60.0, 120.0):
        out["cost_sens_2slot_MA5_2d"][f"{int(bps)}bps"] = {
            sn: _run_portfolio(sig_df, paths, all_dts, csi, 2, schemes[sn], "MA5_2d", bps)
            for sn in ("All_100_100_100", "Tiered_100_50_0", "S_Only_100_0_0")
        }
    return out


def main() -> None:
    t0 = time.time()
    assert "yfinance" not in sys.modules
    sig_raw, pools, sig_meta = load_signals_and_tiers()
    all_codes = sorted({c for nm in sig_raw["l3_name"].unique() for c in pools.get(nm, [])})
    csi = load_csi300()
    mats, sfc_idx, daily_meta = load_daily_and_sfc(all_codes)
    sig_df, paths = build_track_paths(sig_raw, pools, mats, sfc_idx, csi)
    print(f"[W9] Loaded signals={len(sig_df)} codes={len(all_codes)} in {time.time()-t0:.1f}s", flush=True)

    sec1 = section1_core_audit(sig_df)
    print(f"[W9] Sec1 done ({time.time()-t0:.1f}s)", flush=True)

    stk, meta_5m = build_fresh_5m_stock_matrix(sig_df, pools, mats, sfc_idx, csi)
    print(f"[W9] 5m matrix rows={len(stk)} tracks={meta_5m['unique_tracks_covered']} ({time.time()-t0:.1f}s)", flush=True)

    sec2 = section2_intraday_entry(stk)
    sec3 = section3_stock_factors(stk)
    sec4 = section4_swing_t_and_recovery(sig_df, paths, stk)
    sec5_fail = section5_failure_pockets(sig_df)
    sec5_port = section5_portfolio_sim(sig_df, paths, mats, csi)
    print(f"[W9] All sections done in {time.time()-t0:.1f}s", flush=True)

    report = {
        "track": "RD085_W9_SAB_Full_Stratified_Audit",
        "runtime_sec": round(time.time() - t0, 1),
        "meta": {
            "signals": sig_meta, "daily_sfc": daily_meta, "matrix_5m": meta_5m,
            "iron_laws": {
                "yfinance_loaded": "yfinance" in sys.modules,
                "financial_filters": False,
                "cost_rt_main_bps": 120,
                "pit_strict": True,
                "caveats": [
                    "l3_9pt_audited_core_pools_20261215.json used for 87/87 seg match (latest 2026-12-22 reorg matches 63/87 & changed 57/63 pools)",
                    "delisted_pool_overlap=0 because pool JSON is a static 2026-12 snapshot (residual survivorship bias caveat; delisted parquet was still loaded & concatenated)",
                    "v2_score was tuned on this same 2Y window in RD082 (Part 7); S/A/B spread reflects in-sample discovery unless verified by Eq5/live OOS",
                ],
            },
        },
        "section1_core_2y_audit": sec1,
        "section2_intraday_5m_entry": sec2,
        "section3_stock_factors": sec3,
        "section4_swing_t_recovery_exits": sec4,
        "section5_failure_pockets": sec5_fail,
        "section5_portfolio_sim": sec5_port,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[W9] Wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()

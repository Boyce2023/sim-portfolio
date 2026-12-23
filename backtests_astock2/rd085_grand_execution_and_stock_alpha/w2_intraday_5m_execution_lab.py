#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD085 Track W2: Full 2Y 5m Intraday Execution Lab.
Covers:
  1. Early tape confirmation (09:35 & 09:45) vs 09:30 Open blindly.
  2. First 5m / 15m volume climax vs healthy support (2x2 + OLS).
  3. Exact limit-order dip analysis (-1/-1.5/-2/-3%) + PIT-safe fallback timing
     (10:00 / 11:30 / 14:30 / skip) + (fmcap x stock_gap x track_gap) cells.
  4. Same full 5m tests on Rare Earth & Strategic Metals (90 waves) and NdFeB (15 waves).

Strict laws: zero yfinance, zero PE/PB/PS/ROE/loss filter, strict PIT <= td or
hhmm_int <= decision_time, includes a_delisted_daily, excludes ST & yizi limit-up opens.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "w2_report.json"

SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
RD082_PQ = ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet"
RD083_PQ = ROOT / "sim-portfolio/backtests_astock2/rd083_rare_earth_metals_picker/rd083_waves_2y.parquet"
POOLS_JSON = DATA / "mainline_master/l3_core_pools_latest.json"
DAILY_PQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELIST_PQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = DATA / "feature_store/stock_flow_chip_pit.parquet"
SHARDS_DIR = DATA / "cn_5m_2y_warehouse/shards"

sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300  # noqa: E402

COST_DEFAULT = 1.20  # 120 bps round-trip
COST_SENS = (0.0, 0.30, 1.20)
DIPS = (1.0, 1.5, 2.0, 3.0)
FALLBACKS = ("1000", "1130", "1430", "skip")


def _r(x: Any, nd: int = 4) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def lim_thresh(code: str) -> float:
    if code.startswith(("30", "68")):
        return 19.5
    if code.startswith(("8", "4", "92")):
        return 29.5
    return 9.5


def clustered_mean_t(vals: np.ndarray, clusters: np.ndarray) -> tuple[float, float, float]:
    """Return (mean, se, t_stat) clustered on clusters with G/(G-1) correction."""
    m = np.isfinite(vals)
    y = vals[m].astype(float)
    cl = clusters[m]
    n = len(y)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    mu = float(y.mean())
    uniq, inv = np.unique(cl, return_inverse=True)
    g = len(uniq)
    if g < 2:
        return (mu, np.nan, np.nan)
    s_g = np.bincount(inv, weights=y - mu, minlength=g)
    var = (g / (g - 1.0)) * float(np.sum(s_g * s_g)) / (n * n)
    se = math.sqrt(var) if var > 0 else np.nan
    t = (mu / se) if (np.isfinite(se) and se > 0) else np.nan
    return (mu, se, t)


def clustered_ols(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> dict[str, Any]:
    """OLS with Liang-Zeger cluster-robust SE and G/(G-1)*(N-1)/(N-k) correction."""
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    yv = y[m].astype(float)
    Xv = X[m].astype(float)
    cl = clusters[m]
    n, k = Xv.shape
    uniq, inv = np.unique(cl, return_inverse=True)
    g = len(uniq)
    if n <= k + 1 or g < 2:
        return {"n_obs": int(n), "n_days": int(g), "beta": None, "se": None, "t": None}
    xtx_inv = np.linalg.pinv(Xv.T @ Xv)
    beta = xtx_inv @ (Xv.T @ yv)
    resid = yv - Xv @ beta
    meat = np.zeros((k, k), dtype=float)
    for j in range(g):
        idx = inv == j
        score_g = Xv[idx].T @ resid[idx]
        meat += np.outer(score_g, score_g)
    dof = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
    cov = dof * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t = np.where(se > 0, beta / se, np.nan)
    return {
        "n_obs": int(n),
        "n_days": int(g),
        "beta": [_r(b, 4) for b in beta],
        "se": [_r(s, 4) for s in se],
        "t": [_r(tv, 3) for tv in t],
    }


def two_group_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, col: str, cost_ex: str | None = None) -> dict[str, Any]:
    """Clustered OLS difference: mean(A) - mean(B), handling shared dates properly."""
    if len(df_a) == 0 or len(df_b) == 0:
        return {"n_a": len(df_a), "n_b": len(df_b), "diff": None, "t": None}
    ya = df_a[col].to_numpy(float)
    yb = df_b[col].to_numpy(float)
    ca = df_a["bd"].to_numpy(str)
    cb = df_b["bd"].to_numpy(str)
    y = np.concatenate([ya, yb])
    d = np.concatenate([np.ones(len(ya)), np.zeros(len(yb))])
    cl = np.concatenate([ca, cb])
    X = np.column_stack([np.ones(len(y)), d])
    res = clustered_ols(y, X, cl)
    out = {
        "n_a": int(np.isfinite(ya).sum()),
        "n_b": int(np.isfinite(yb).sum()),
        "mean_a": _r(np.nanmean(ya), 3) if np.isfinite(ya).any() else None,
        "mean_b": _r(np.nanmean(yb), 3) if np.isfinite(yb).any() else None,
        "diff": res["beta"][1] if res["beta"] else None,
        "se": res["se"][1] if res["se"] else None,
        "t": res["t"][1] if res["t"] else None,
        "n_days_union": res["n_days"],
    }
    if cost_ex and cost_ex in df_a.columns and cost_ex in df_b.columns:
        ea = df_a[cost_ex].to_numpy(float)
        eb = df_b[cost_ex].to_numpy(float)
        ye = np.concatenate([ea, eb])
        re = clustered_ols(ye, X, cl)
        out["ex300_diff"] = re["beta"][1] if re["beta"] else None
        out["ex300_t"] = re["t"][1] if re["t"] else None
    return out


def summarize(df: pd.DataFrame, ret_col: str, csi_col: str | None = None,
              open_col: str | None = None, cost_arr_col: str | None = None) -> dict[str, Any]:
    """Full stats dict with n_obs, n_days, mean, med, clustered_t, 2025/2026, CSI300 net excess."""
    if len(df) == 0 or ret_col not in df.columns:
        return {"n_obs": 0, "n_days": 0}
    sub = df[np.isfinite(df[ret_col].to_numpy(float))]
    if len(sub) == 0:
        return {"n_obs": 0, "n_days": 0}
    y = sub[ret_col].to_numpy(float)
    cl = sub["bd"].to_numpy(str)
    mu, se, t = clustered_mean_t(y, cl)
    out: dict[str, Any] = {
        "n_obs": int(len(sub)),
        "n_days": int(sub["bd"].nunique()),
        "mean": _r(mu, 3),
        "median": _r(np.median(y), 3),
        "win_pct": _r((y > 0).mean() * 100.0, 2),
        "clustered_t": _r(t, 3),
    }
    if "wave_key" in sub.columns:
        out["n_waves"] = int(sub["wave_key"].nunique())
    for yr in ("2025", "2026"):
        sy = sub[sub["yr"] == yr]
        if len(sy):
            yy = sy[ret_col].to_numpy(float)
            my, _, ty = clustered_mean_t(yy, sy["bd"].to_numpy(str))
            out[f"n_{yr}"] = int(len(sy))
            out[f"days_{yr}"] = int(sy["bd"].nunique())
            out[f"mean_{yr}"] = _r(my, 3)
            out[f"med_{yr}"] = _r(np.median(yy), 3)
            out[f"t_{yr}"] = _r(ty, 3)
        else:
            out[f"n_{yr}"] = 0
            out[f"mean_{yr}"] = out[f"med_{yr}"] = out[f"t_{yr}"] = None
    if csi_col and csi_col in sub.columns:
        cs = sub[csi_col].to_numpy(float)
        mc = np.isfinite(cs)
        if mc.any():
            ex0 = y[mc] - cs[mc]
            if cost_arr_col and cost_arr_col in sub.columns:
                cf = sub[cost_arr_col].to_numpy(float)[mc]  # 1.0 if traded, 0.0 if cash
            else:
                cf = np.ones(int(mc.sum()), dtype=float)
            ex120 = ex0 - COST_DEFAULT * cf
            ex30 = ex0 - 0.30 * cf
            cl_c = cl[mc]
            m120, _, t120 = clustered_mean_t(ex120, cl_c)
            m0, _, t0 = clustered_mean_t(ex0, cl_c)
            out["csi300_n_obs"] = int(mc.sum())
            out["ex300_net0_mean"] = _r(m0, 3)
            out["ex300_net0_t"] = _r(t0, 3)
            out["ex300_net30_mean"] = _r(ex30.mean(), 3)
            out["ex300_net120_mean"] = _r(m120, 3)
            out["ex300_net120_med"] = _r(np.median(ex120), 3)
            out["ex300_net120_t"] = _r(t120, 3)
            yr_c = sub["yr"].to_numpy(str)[mc]
            for yr in ("2025", "2026"):
                my_mask = yr_c == yr
                if my_mask.any():
                    my_e, _, ty_e = clustered_mean_t(ex120[my_mask], cl_c[my_mask])
                    out[f"ex300_net120_{yr}"] = _r(my_e, 3)
                    out[f"ex300_net120_t_{yr}"] = _r(ty_e, 3)
    if open_col and open_col in sub.columns:
        ov = sub[open_col].to_numpy(float)
        mo = np.isfinite(ov)
        if mo.any():
            dv = y[mo] - ov[mo]
            if cost_arr_col and cost_arr_col in sub.columns:
                # net diff vs always-trading open (saves 120bps when skipped)
                cf = sub[cost_arr_col].to_numpy(float)[mo]
                dv_net = dv + COST_DEFAULT * (1.0 - cf)
                mn, _, tn = clustered_mean_t(dv_net, cl[mo])
                out["diff_open_net120_mean"] = _r(mn, 3)
                out["diff_open_net120_t"] = _r(tn, 3)
            md, _, td = clustered_mean_t(dv, cl[mo])
            out["diff_open_mean"] = _r(md, 3)
            out["diff_open_med"] = _r(np.median(dv), 3)
            out["diff_open_t"] = _r(td, 3)
            yr_o = sub["yr"].to_numpy(str)[mo]
            for yr in ("2025", "2026"):
                my_mask = yr_o == yr
                if my_mask.any():
                    m_dy, _, t_dy = clustered_mean_t(dv[my_mask], cl[mo][my_mask])
                    out[f"diff_open_{yr}"] = _r(m_dy, 3)
                    out[f"diff_open_t_{yr}"] = _r(t_dy, 3)
    return out


def load_daily_and_pit(codes: set[str]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, list[str], dict[str, int]]:
    c_list = sorted(codes)
    cols = ["ticker", "date", "open", "high", "low", "close", "amount", "qfq_factor"]
    dfs = []
    counts = {}
    for label, pq in (("active", DAILY_PQ), ("delisted", DELIST_PQ)):
        d = (
            pl.scan_parquet(pq)
            .select(cols)
            .filter(
                (pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(c_list))
                & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-10-01")
            )
            .with_columns([
                pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
                pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0))
                  .then(pl.col("qfq_factor")).otherwise(1.0).alias("qf"),
            ])
            .with_columns([
                (pl.col("open") / pl.col("qf")).alias("ao"),
                (pl.col("high") / pl.col("qf")).alias("ah"),
                (pl.col("low") / pl.col("qf")).alias("al"),
                (pl.col("close") / pl.col("qf")).alias("ac"),
            ])
            .select(["code", "dt", "open", "ao", "ah", "al", "ac", "amount"])
            .collect(engine="streaming").to_pandas()
        )
        counts[label] = int(len(d))
        dfs.append(d)
    px = pd.concat(dfs, ignore_index=True).drop_duplicates(["code", "dt"], keep="first").sort_values(["code", "dt"])
    all_dts = sorted(px["dt"].unique())
    piv = {
        k: px.pivot(index="dt", columns="code", values=v)
        for k, v in [("raw_o", "open"), ("ao", "ao"), ("ah", "ah"), ("al", "al"), ("ac", "ac"), ("amt", "amount")]
    }
    piv["amt20_yuan"] = piv["amt"].rolling(20, min_periods=10).mean()  # strictly <= dt
    sfc = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "code6", "name", "is_st", "amt_20d_mean", "real_free_mcap_yi"])
        .filter((pl.col("code6").is_in(c_list)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-12-01"))
        .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
        .collect(engine="streaming").to_pandas()
    )
    sfc_idx = sfc.drop_duplicates(["dt", "code6"], keep="last").set_index(["dt", "code6"])
    return piv, sfc_idx, all_dts, counts


def extract_5m_features(need_by_code: dict[str, set[str]]) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, int]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    diag = {"shards_missing": 0, "hands_scale_fix": 0, "bad_o0": 0, "extracted": 0, "short_days_lt40": 0}
    for code, bds in need_by_code.items():
        fp = SHARDS_DIR / f"{code}.parquet"
        if not fp.exists():
            diag["shards_missing"] += 1
            continue
        df5 = (
            pl.scan_parquet(fp)
            .select(["date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
            .filter(pl.col("date").is_in(sorted(bds)))
            .collect(engine="streaming").to_pandas()
        )
        if df5.empty:
            continue
        # Strictly PIT same-bar 20d baseline (date < bd) for 09:35 and 09:45
        sb935_map: dict[str, float] = {}
        sb945_map: dict[str, float] = {}
        full_sb = (
            pl.scan_parquet(fp)
            .filter(pl.col("hhmm_int") <= 945)
            .group_by("date")
            .agg([
                pl.col("amount").filter(pl.col("hhmm_int") == 935).sum().alias("a35"),
                pl.col("amount").sum().alias("a45"),
            ])
            .sort("date")
            .collect(engine="streaming").to_pandas()
        )
        if not full_sb.empty:
            full_sb["m35"] = full_sb["a35"].shift(1).rolling(20, min_periods=10).mean()
            full_sb["m45"] = full_sb["a45"].shift(1).rolling(20, min_periods=10).mean()
            sub_sb = full_sb[full_sb["date"].isin(bds)]
            for rsb in sub_sb.itertuples(index=False):
                if pd.notna(rsb.m35) and rsb.m35 > 0:
                    sb935_map[str(rsb.date)] = float(rsb.m35)
                if pd.notna(rsb.m45) and rsb.m45 > 0:
                    sb945_map[str(rsb.date)] = float(rsb.m45)
        for bd, g in df5.groupby("date"):
            g = g.sort_values("hhmm_int")
            if len(g) < 40:
                diag["short_days_lt40"] += 1
            hhs = g["hhmm_int"].to_numpy(int)
            if hhs[0] != 935:
                diag["bad_o0"] += 1
                continue
            opens = g["open"].to_numpy(float)
            highs = g["high"].to_numpy(float)
            lows = g["low"].to_numpy(float)
            closes = g["close"].to_numpy(float)
            vols = g["volume"].to_numpy(float)
            amts = g["amount"].to_numpy(float)
            o0 = opens[0]
            if not (math.isfinite(o0) and o0 > 0):
                diag["bad_o0"] += 1
                continue
            # Scale check: amount/volume vs price (shares vs hands)
            vpos = vols > 0
            scale_div = 1.0
            if vpos.any():
                med_rat = float(np.nanmedian(amts[vpos] / vols[vpos] / closes[vpos]))
                if math.isfinite(med_rat) and abs(med_rat - 100.0) < 25.0:
                    scale_div = 100.0
                    diag["hands_scale_fix"] += 1
            cum_a = np.cumsum(amts)
            cum_v = np.cumsum(vols) * scale_div
            vwap_arr = np.where(cum_v > 0, cum_a / cum_v, closes)

            def _at(hh_cut: int, exact: bool = False) -> tuple[float, float, float, float, float]:
                if exact:
                    ix = np.where(hhs == hh_cut)[0]
                else:
                    ix = np.where(hhs <= hh_cut)[0]
                if len(ix) == 0:
                    return (np.nan, np.nan, np.nan, np.nan, np.nan)
                k = int(ix[-1])
                return (float(closes[k]), float(vwap_arr[k]), float(cum_a[k]), float(highs[k]), float(lows[k]))

            c35, vw35, a35, h35, l35 = _at(935, exact=True)
            c45, vw45, a45, _, _ = _at(945, exact=False)
            c1000, _, _, _, _ = _at(1000, exact=False)
            c1030, _, _, _, _ = _at(1030, exact=False)
            c1130, _, _, _, _ = _at(1130, exact=False)
            c1430, _, _, _, _ = _at(1430, exact=False)
            c1500 = float(closes[-1])
            m: dict[str, Any] = {
                "o0": o0,
                "r_0935": c35 / o0 if math.isfinite(c35) else np.nan,
                "vw_0935": vw35 / o0 if math.isfinite(vw35) else np.nan,
                "a_0935": a35,
                "sb_m35": sb935_map.get(str(bd), np.nan),
                "h35_eq_l35": bool(math.isfinite(h35) and math.isfinite(l35) and h35 == l35),
                "r_0945": c45 / o0 if math.isfinite(c45) else np.nan,
                "vw_0945": vw45 / o0 if math.isfinite(vw45) else np.nan,
                "a_0945": a45,
                "sb_m45": sb945_map.get(str(bd), np.nan),
                "r_1000": c1000 / o0 if math.isfinite(c1000) else np.nan,
                "r_1030": c1030 / o0 if math.isfinite(c1030) else np.nan,
                "r_1130": c1130 / o0 if math.isfinite(c1130) else np.nan,
                "r_1430": c1430 / o0 if math.isfinite(c1430) else np.nan,
                "r_1500": c1500 / o0 if math.isfinite(c1500) else np.nan,
            }
            # Exact strictly-PIT dip checks per cutoff window
            for d_pct in DIPS:
                dk = f"d{str(d_pct).replace('.', '_')}"
                lvl = o0 * (1.0 - d_pct / 100.0)
                for ck, hcut in (("1000", 1000), ("1130", 1130), ("1430", 1430), ("day", 1500)):
                    wmask = hhs <= hcut
                    if wmask.any():
                        wmin = float(np.min(lows[wmask]))
                        m[f"hit_{dk}_{ck}"] = bool(wmin <= lvl + 1e-9)
                        m[f"pen_{dk}_{ck}"] = bool(wmin < lvl - 1e-9)
                    else:
                        m[f"hit_{dk}_{ck}"] = False
                        m[f"pen_{dk}_{ck}"] = False
            out[(code, str(bd))] = m
            diag["extracted"] += 1
    return out, diag


def build_panel(
    events: list[dict[str, Any]],
    piv: dict[str, pd.DataFrame],
    sfc_idx: pd.DataFrame,
    all_dts: list[str],
    intra: dict[tuple[str, str], dict[str, Any]],
    csi: dict[str, tuple[float, float]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    d2i = {d: i for i, d in enumerate(all_dts)}
    rows: list[dict[str, Any]] = []
    drop_counts = {"no_dt": 0, "no_px": 0, "yizi_lu": 0, "is_st": 0, "no_5m": 0, "bad_o0_match": 0, "kept": 0}
    amt_ratios = []
    for ev in events:
        td, bd, code = ev["td"], ev["bd"], ev["code"]
        if td not in d2i or bd not in d2i:
            drop_counts["no_dt"] += 1
            continue
        ti, bi = d2i[td], d2i[bd]
        if code not in piv["ac"].columns:
            drop_counts["no_px"] += 1
            continue
        p0 = piv["ac"].at[td, code]
        o1_adj = piv["ao"].at[bd, code]
        o1_raw = piv["raw_o"].at[bd, code]
        h1_adj = piv["ah"].at[bd, code]
        l1_adj = piv["al"].at[bd, code]
        c1_adj = piv["ac"].at[bd, code]
        if not all(pd.notna(v) and float(v) > 0 for v in (p0, o1_adj, o1_raw, c1_adj)):
            drop_counts["no_px"] += 1
            continue
        p0, o1_adj, o1_raw, c1_adj = float(p0), float(o1_adj), float(o1_raw), float(c1_adj)
        gap = (o1_adj / p0 - 1.0) * 100.0
        lim = lim_thresh(code)
        if gap >= lim and pd.notna(h1_adj) and pd.notna(l1_adj) and float(h1_adj) == float(l1_adj):
            drop_counts["yizi_lu"] += 1
            continue
        fm, a20_sfc_yi, st_flag = np.nan, np.nan, False
        if (td, code) in sfc_idx.index:
            sr = sfc_idx.loc[(td, code)]
            if isinstance(sr, pd.DataFrame):
                sr = sr.iloc[-1]
            st_flag = bool(sr["is_st"]) if pd.notna(sr["is_st"]) else False
            if not st_flag and pd.notna(sr["name"]) and "ST" in str(sr["name"]).upper():
                st_flag = True
            fm = float(sr["real_free_mcap_yi"]) if pd.notna(sr["real_free_mcap_yi"]) else np.nan
            a20_sfc_yi = float(sr["amt_20d_mean"]) if pd.notna(sr["amt_20d_mean"]) else np.nan
        if st_flag:
            drop_counts["is_st"] += 1
            continue
        im = intra.get((code, bd))
        if im is None:
            drop_counts["no_5m"] += 1
            continue
        if abs(im["o0"] / o1_raw - 1.0) > 0.03:
            drop_counts["bad_o0_match"] += 1
            continue
        a20_d = piv["amt20_yuan"].at[td, code] if td in piv["amt20_yuan"].index else np.nan
        a20_yuan = float(a20_d) if pd.notna(a20_d) and float(a20_d) > 0 else (a20_sfc_yi * 1e8 if math.isfinite(a20_sfc_yi) and a20_sfc_yi > 0 else np.nan)
        if math.isfinite(a20_sfc_yi) and a20_sfc_yi > 0 and pd.notna(a20_d) and float(a20_d) > 0:
            amt_ratios.append((a20_sfc_yi * 1e8) / float(a20_d))
        e5 = all_dts[bi + 4] if bi + 4 < len(all_dts) else None
        e10 = all_dts[bi + 9] if bi + 9 < len(all_dts) else None
        c5_adj = float(piv["ac"].at[e5, code]) if e5 and pd.notna(piv["ac"].at[e5, code]) else np.nan
        c10_adj = float(piv["ac"].at[e10, code]) if e10 and pd.notna(piv["ac"].at[e10, code]) else np.nan
        co = csi.get(bd, (np.nan, np.nan))[0]
        cc1 = csi.get(bd, (np.nan, np.nan))[1]
        cc5 = csi.get(e5, (np.nan, np.nan))[1] if e5 else np.nan
        cc10 = csi.get(e10, (np.nan, np.nan))[1] if e10 else np.nan
        csi_d1 = (cc1 / co - 1.0) * 100.0 if math.isfinite(co) and co > 0 and math.isfinite(cc1) else np.nan
        csi_d5 = (cc5 / co - 1.0) * 100.0 if math.isfinite(co) and co > 0 and math.isfinite(cc5) else np.nan
        csi_d10 = (cc10 / co - 1.0) * 100.0 if math.isfinite(co) and co > 0 and math.isfinite(cc10) else np.nan
        rec: dict[str, Any] = {
            **ev,
            "yr": bd[:4],
            "gap": gap,
            "fmcap": fm,
            "a20_yi": a20_yuan / 1e8 if math.isfinite(a20_yuan) else np.nan,
            "csi_d1": csi_d1,
            "csi_d5": csi_d5,
            "csi_d10": csi_d10,
            "ret_0930_0935": (im["r_0935"] - 1.0) * 100.0 if math.isfinite(im["r_0935"]) else np.nan,
            "ret_0930_0945": (im["r_0945"] - 1.0) * 100.0 if math.isfinite(im["r_0945"]) else np.nan,
            "vs_vwap_0935": (im["r_0935"] / im["vw_0935"] - 1.0) * 100.0 if math.isfinite(im["r_0935"]) and math.isfinite(im["vw_0935"]) and im["vw_0935"] > 0 else np.nan,
            "vs_vwap_0945": (im["r_0945"] / im["vw_0945"] - 1.0) * 100.0 if math.isfinite(im["r_0945"]) and math.isfinite(im["vw_0945"]) and im["vw_0945"] > 0 else np.nan,
            "vol_ratio_0935": (im["a_0935"] / (a20_yuan / 48.0)) if math.isfinite(im["a_0935"]) and math.isfinite(a20_yuan) and a20_yuan > 0 else np.nan,
            "vol_ratio_0945": (im["a_0945"] / (a20_yuan / 16.0)) if math.isfinite(im["a_0945"]) and math.isfinite(a20_yuan) and a20_yuan > 0 else np.nan,
            "sb_vr_0935": (im["a_0935"] / im["sb_m35"]) if math.isfinite(im["a_0935"]) and math.isfinite(im["sb_m35"]) and im["sb_m35"] > 0 else np.nan,
            "sb_vr_0945": (im["a_0945"] / im["sb_m45"]) if math.isfinite(im["a_0945"]) and math.isfinite(im["sb_m45"]) and im["sb_m45"] > 0 else np.nan,
            "held_strong_0935": bool(math.isfinite(im["r_0935"]) and math.isfinite(im["vw_0935"]) and im["r_0935"] >= 1.0 - 1e-9 and im["r_0935"] >= im["vw_0935"] - 1e-9),
            "held_strong_0945": bool(math.isfinite(im["r_0945"]) and math.isfinite(im["vw_0945"]) and im["r_0945"] >= 1.0 - 1e-9 and im["r_0945"] >= im["vw_0945"] - 1e-9),
            "locked_0935": bool(math.isfinite(im["r_0935"]) and im["h35_eq_l35"] and ((o1_adj * im["r_0935"]) / p0 - 1.0) * 100.0 >= lim - 0.25),
            "locked_0945": bool(math.isfinite(im["r_0945"]) and ((o1_adj * im["r_0945"]) / p0 - 1.0) * 100.0 >= lim - 0.25),
        }
        # Fixed timestamp entries
        for ek, rat in [
            ("open", 1.0), ("0935", im["r_0935"]), ("0945", im["r_0945"]),
            ("1000", im["r_1000"]), ("1030", im["r_1030"]), ("1130", im["r_1130"]),
            ("1430", im["r_1430"]), ("close", im["r_1500"]),
        ]:
            if math.isfinite(rat) and rat > 0:
                ep = o1_adj * rat
                rec[f"{ek}_d1"] = (c1_adj / ep - 1.0) * 100.0
                rec[f"{ek}_d5"] = (c5_adj / ep - 1.0) * 100.0 if math.isfinite(c5_adj) else np.nan
                rec[f"{ek}_d10"] = (c10_adj / ep - 1.0) * 100.0 if math.isfinite(c10_adj) else np.nan
            else:
                rec[f"{ek}_d1"] = rec[f"{ek}_d5"] = rec[f"{ek}_d10"] = np.nan
        # Dip limit orders (-1/-1.5/-2/-3%) & strictly-PIT fallbacks
        for d_pct in DIPS:
            dk = f"d{str(d_pct).replace('.', '_')}"
            lv_rat = 1.0 - d_pct / 100.0
            for ck in ("1000", "1130", "1430", "day"):
                rec[f"hit_{dk}_{ck}"] = im[f"hit_{dk}_{ck}"]
                rec[f"pen_{dk}_{ck}"] = im[f"pen_{dk}_{ck}"]
            for fb in FALLBACKS:
                if fb == "skip":
                    hit = im[f"hit_{dk}_day"]
                    rec[f"cost_{dk}_skip"] = 1.0 if hit else 0.0
                    ep = o1_adj * lv_rat
                    for hk, cp in (("d1", c1_adj), ("d5", c5_adj), ("d10", c10_adj)):
                        r_hit = (cp / ep - 1.0) * 100.0 if math.isfinite(cp) else np.nan
                        rec[f"{dk}_skip_cond_{hk}"] = r_hit if hit else np.nan
                        rec[f"{dk}_skip_cash_{hk}"] = r_hit if hit else (0.0 if math.isfinite(cp) else np.nan)
                else:
                    hit = im[f"hit_{dk}_{fb}"]
                    rat = lv_rat if hit else im[f"r_{fb}"]
                    ep = o1_adj * rat if (math.isfinite(rat) and rat > 0) else np.nan
                    for hk, cp in (("d1", c1_adj), ("d5", c5_adj), ("d10", c10_adj)):
                        rec[f"{dk}_fb_{fb}_{hk}"] = (cp / ep - 1.0) * 100.0 if (math.isfinite(ep) and math.isfinite(cp)) else np.nan
        # Practical 50/50 split orders
        for sk, r_leg2 in [
            ("split_d2_1430", (0.98 if im["hit_d2_0_1430"] else im["r_1430"])),
            ("split_d15_1130", (0.985 if im["hit_d1_5_1130"] else im["r_1130"])),
            ("split_1000", im["r_1000"]),
        ]:
            rat = 0.5 * 1.0 + 0.5 * r_leg2 if math.isfinite(r_leg2) else np.nan
            ep = o1_adj * rat if (math.isfinite(rat) and rat > 0) else np.nan
            for hk, cp in (("d1", c1_adj), ("d5", c5_adj), ("d10", c10_adj)):
                rec[f"{sk}_{hk}"] = (cp / ep - 1.0) * 100.0 if (math.isfinite(ep) and math.isfinite(cp)) else np.nan
        rows.append(rec)
        drop_counts["kept"] += 1
    df = pd.DataFrame(rows)
    if len(df):
        df["track_gap_mean"] = df.groupby(["bd", "seg"])["gap"].transform("mean")
    diag = {"drops": drop_counts, "sfc_vs_daily_amt20_med_ratio": _r(np.median(amt_ratios), 4) if amt_ratios else None}
    return df, diag


def analyze_early_tape(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"timing_curve": {}, "splits": {}, "diffs": {}, "day_portfolio": {}, "by_gap": {}, "by_fmcap": {}, "reverse_drop_trap": {}}
    # 1. Fixed timing curve across all buyable stocks
    for ek in ("open", "0935", "0945", "1000", "1030", "1130", "1430", "close"):
        out["timing_curve"][ek] = {
            h: summarize(df, f"{ek}_{h}", f"csi_{h}", f"open_{h}" if ek != "open" else None)
            for h in ("d1", "d5", "d10")
        }
    # 2. Early tape confirmation buckets at 09:35 and 09:45
    for tk, hcol, vwcol, lckcol in (
        ("0935", "held_strong_0935", "ret_0930_0935", "locked_0935"),
        ("0945", "held_strong_0945", "ret_0930_0945", "locked_0945"),
    ):
        valid = df[np.isfinite(df[vwcol]) & np.isfinite(df[f"{tk}_d1"])].copy()
        valid["ex300_d5"] = valid[f"{tk}_d5"] - valid["csi_d5"] - COST_DEFAULT
        valid["ex300_d10"] = valid[f"{tk}_d10"] - valid["csi_d10"] - COST_DEFAULT
        m_lck = valid[lckcol]
        m_strong = valid[hcol] & (~m_lck)
        m_mild = (~valid[hcol]) & (valid[vwcol] >= -1.0) & (~m_lck)
        m_wm1 = (valid[vwcol] < -1.0) & (~m_lck)
        m_wm2 = (valid[vwcol] < -2.0) & (~m_lck)
        buckets = {
            "held_strong_buyable": valid[m_strong],
            "locked_limit_up": valid[m_lck],
            "mild_soft_ge_m1": valid[m_mild],
            "weak_lt_m1": valid[m_wm1],
            "weak_lt_m2": valid[m_wm2],
        }
        sp: dict[str, Any] = {}
        for bk, sub in buckets.items():
            sp[bk] = {
                "share_pct": _r(len(sub) / len(valid) * 100.0, 2) if len(valid) else None,
                "ret_0930_to_t_mean": _r(sub[vwcol].mean(), 3) if len(sub) else None,
                "ret_0930_to_t_med": _r(sub[vwcol].median(), 3) if len(sub) else None,
                f"at_{tk}": {h: summarize(sub, f"{tk}_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")},
                "at_open": {h: summarize(sub, f"open_{h}", f"csi_{h}") for h in ("d1", "d5", "d10")},
            }
        out["splits"][tk] = sp
        # Unpaired OLS clustered diffs (post-confirmation entry at tk!)
        out["diffs"][tk] = {
            "strong_minus_weak_m1": {h: two_group_diff(buckets["held_strong_buyable"], buckets["weak_lt_m1"], f"{tk}_{h}", f"ex300_{h}" if h in ("d5", "d10") else None) for h in ("d1", "d5", "d10")},
            "strong_minus_weak_m2": {h: two_group_diff(buckets["held_strong_buyable"], buckets["weak_lt_m2"], f"{tk}_{h}", f"ex300_{h}" if h in ("d5", "d10") else None) for h in ("d1", "d5", "d10")},
            "strong_minus_mild": {h: two_group_diff(buckets["held_strong_buyable"], buckets["mild_soft_ge_m1"], f"{tk}_{h}", f"ex300_{h}" if h in ("d5", "d10") else None) for h in ("d1", "d5", "d10")},
        }
        # Day-level equal-weight portfolio: strong@tk vs ALL buyable@09:30 Open
        all_days = sorted(valid["bd"].unique())
        p_rows = []
        for bd in all_days:
            dv = valid[valid["bd"] == bd]
            ds = dv[dv[hcol] & (~dv[lckcol])]
            rec = {"bd": bd, "yr": bd[:4], "has_strong": len(ds) > 0, "n_strong": len(ds), "n_all": len(dv)}
            for h in ("d1", "d5", "d10"):
                rec[f"csi_{h}"] = float(dv[f"csi_{h}"].dropna().iloc[0]) if dv[f"csi_{h}"].notna().any() else np.nan
                rec[f"open_all_{h}"] = float(dv[f"open_{h}"].mean()) if dv[f"open_{h}"].notna().any() else np.nan
                s_val = float(ds[f"{tk}_{h}"].mean()) if len(ds) and ds[f"{tk}_{h}"].notna().any() else np.nan
                rec[f"strong_act_{h}"] = s_val
                rec[f"strong_cash_{h}"] = s_val if math.isfinite(s_val) else (0.0 if math.isfinite(rec[f"open_all_{h}"]) else np.nan)
                rec[f"strong_cost_{h}"] = 1.0 if math.isfinite(s_val) else 0.0
            p_rows.append(rec)
        pdf = pd.DataFrame(p_rows)
        out["day_portfolio"][tk] = {
            "days_with_strong": int(pdf["has_strong"].sum()),
            "total_days": int(len(pdf)),
            "all_open_eq": {h: summarize(pdf, f"open_all_{h}", f"csi_{h}") for h in ("d1", "d5", "d10")},
            "strong_active_only": {h: summarize(pdf, f"strong_act_{h}", f"csi_{h}", f"open_all_{h}") for h in ("d1", "d5", "d10")},
            "strong_cash_weighted": {h: summarize(pdf, f"strong_cash_{h}", f"csi_{h}", f"open_all_{h}", f"strong_cost_{h}") for h in ("d1", "d5", "d10")},
        }
    # 3. Reverse-drop trap (sector gap >= 1.0% or > 0%, stock weak at 09:35)
    for lbl, m in [
        ("trk_gt0_stk_gap_lt0", (df["track_gap_mean"] > 0) & (df["gap"] < 0)),
        ("trk_ge1_stk_gap_lt0", (df["track_gap_mean"] >= 1.0) & (df["gap"] < 0)),
        ("trk_gt0_fade_lt_m1_0935", (df["track_gap_mean"] > 0) & (df["ret_0930_0935"] < -1.0)),
        ("trk_ge1_strong_0935", (df["track_gap_mean"] >= 1.0) & df["held_strong_0935"] & (~df["locked_0935"])),
        ("trk_ge1_fade_lt_m1_0935", (df["track_gap_mean"] >= 1.0) & (df["ret_0930_0935"] < -1.0) & (~df["locked_0935"])),
    ]:
        out["reverse_drop_trap"][lbl] = {h: summarize(df[m], f"0935_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")}
    # 4. 09:35 confirmation spread across gap & fmcap buckets
    for lbl, m in [("<0%", df["gap"] < 0), ("0-2%", (df["gap"] >= 0) & (df["gap"] < 2.0)), ("2-5%", (df["gap"] >= 2.0) & (df["gap"] < 5.0)), (">=5%", df["gap"] >= 5.0)]:
        sub = df[m & (~df["locked_0935"])]
        out["by_gap"][lbl] = {
            "strong_0935": {h: summarize(sub[sub["held_strong_0935"]], f"0935_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")},
            "weak_m1_0935": {h: summarize(sub[sub["ret_0930_0935"] < -1.0], f"0935_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")},
            "diff_d5": two_group_diff(sub[sub["held_strong_0935"]], sub[sub["ret_0930_0935"] < -1.0], "0935_d5"),
        }
    for lbl, m in [("<100yi", df["fmcap"] < 100), ("100-300yi", (df["fmcap"] >= 100) & (df["fmcap"] < 300)), (">=300yi", df["fmcap"] >= 300)]:
        sub = df[m & (~df["locked_0935"])]
        out["by_fmcap"][lbl] = {
            "strong_0935": {h: summarize(sub[sub["held_strong_0935"]], f"0935_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")},
            "weak_m1_0935": {h: summarize(sub[sub["ret_0930_0935"] < -1.0], f"0935_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")},
            "diff_d5": two_group_diff(sub[sub["held_strong_0935"]], sub[sub["ret_0930_0935"] < -1.0], "0935_d5"),
        }
    return out


def analyze_vol_climax(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tk, vcol, rcol, hcol, lckcol in (
        ("0935", "vol_ratio_0935", "ret_0930_0935", "held_strong_0935", "locked_0935"),
        ("0945", "vol_ratio_0945", "ret_0930_0945", "held_strong_0945", "locked_0945"),
    ):
        v = df[np.isfinite(df[vcol]) & np.isfinite(df[rcol]) & np.isfinite(df[f"{tk}_d1"]) & (~df[lckcol])].copy()
        if len(v) < 10:
            out[tk] = {"n_obs": int(len(v)), "note": "insufficient_sample"}
            continue
        v["ex300_d5"] = v[f"{tk}_d5"] - v["csi_d5"] - COST_DEFAULT
        v["ex300_d10"] = v[f"{tk}_d10"] - v["csi_d10"] - COST_DEFAULT
        qs = np.nanpercentile(v[vcol], [10, 25, 50, 75, 90, 95])
        sec: dict[str, Any] = {
            "n_obs": int(len(v)),
            "n_days": int(v["bd"].nunique()),
            "pcts": {k: _r(q, 3) for k, q in zip(("p10", "p25", "p50", "p75", "p90", "p95"), qs)},
            "vol_buckets": {},
            "matrix_2x2_3x": {},
            "climax_tests": {},
            "ols_interaction": {},
        }
        for lbl, lo, hi in [("<1.5x", -1, 1.5), ("1.5-3x", 1.5, 3.0), ("3-5x", 3.0, 5.0), (">=5x", 5.0, 1e9)]:
            sub = v[(v[vcol] >= lo) & (v[vcol] < hi)]
            sec["vol_buckets"][lbl] = {h: summarize(sub, f"{tk}_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")}
        # 2x2 Matrix at 3.0x volume cutoff
        cells = {
            "hi_vol3_weak": v[(v[vcol] >= 3.0) & (v[rcol] < 0.0)],
            "hi_vol3_strong": v[(v[vcol] >= 3.0) & v[hcol]],
            "hi_vol3_mixed": v[(v[vcol] >= 3.0) & (v[rcol] >= 0.0) & (~v[hcol])],
            "lo_vol3_weak": v[(v[vcol] < 3.0) & (v[rcol] < 0.0)],
            "lo_vol3_strong": v[(v[vcol] < 3.0) & v[hcol]],
            "lo_vol3_mixed": v[(v[vcol] < 3.0) & (v[rcol] >= 0.0) & (~v[hcol])],
        }
        for ck, sub in cells.items():
            sec["matrix_2x2_3x"][ck] = {h: summarize(sub, f"{tk}_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")}
        # Specific climax-dump hypotheses vs rest & vs healthy support
        tests = {
            "hi3_weak_vs_lo3_strong": (cells["hi_vol3_weak"], cells["lo_vol3_strong"]),
            "hi3_weak_vs_hi3_strong": (cells["hi_vol3_weak"], cells["hi_vol3_strong"]),
            "hi3_weak_vs_rest": (cells["hi_vol3_weak"], v[~((v[vcol] >= 3.0) & (v[rcol] < 0.0))]),
            "hi4_weak_vs_rest": (v[(v[vcol] >= 4.0) & (v[rcol] < 0.0)], v[~((v[vcol] >= 4.0) & (v[rcol] < 0.0))]),
            "hi5_weak_vs_rest": (v[(v[vcol] >= 5.0) & (v[rcol] < 0.0)], v[~((v[vcol] >= 5.0) & (v[rcol] < 0.0))]),
            "hi3_weak_gap_ge2_vs_rest": (v[(v[vcol] >= 3.0) & (v[rcol] < 0.0) & (v["gap"] >= 2.0)], v[~((v[vcol] >= 3.0) & (v[rcol] < 0.0) & (v["gap"] >= 2.0))]),
            "hi5_weak_m1_vs_rest": (v[(v[vcol] >= 5.0) & (v[rcol] < -1.0)], v[~((v[vcol] >= 5.0) & (v[rcol] < -1.0))]),
        }
        for tn, (ga, gb) in tests.items():
            sec["climax_tests"][tn] = {
                "a_stats": {h: summarize(ga, f"{tk}_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")},
                "diff": {h: two_group_diff(ga, gb, f"{tk}_{h}", f"ex300_{h}" if h in ("d5", "d10") else None) for h in ("d1", "d5", "d10")},
            }
        # Continuous OLS: y = b0 + b1*log1p(vr) + b2*ret_0930_t + b3*weak + b4*(log1p(vr)*weak)
        lvr = np.log1p(np.maximum(v[vcol].to_numpy(float), 0.0))
        wk = (v[rcol].to_numpy(float) < 0.0).astype(float)
        rt = v[rcol].to_numpy(float)
        X = np.column_stack([np.ones(len(v)), lvr, rt, wk, lvr * wk])
        cl = v["bd"].to_numpy(str)
        for h in ("d1", "d5", "d10"):
            res = clustered_ols(v[f"{tk}_{h}"].to_numpy(float), X, cl)
            res["terms"] = ["intercept", "log1p_vr", f"ret_0930_{tk}", "is_weak_lt0", "log1p_vr_x_weak"]
            sec["ols_interaction"][h] = res
        # True extreme tail tests on raw vol_ratio (10x/15x/20x/28x/40x)
        sec["tail_climax_tests"] = {}
        for thr in (10.0, 15.0, 20.0, 28.0, 40.0):
            mk = (v[vcol] >= thr) & (v[rcol] < 0.0)
            ga, gb = v[mk], v[~mk]
            sec["tail_climax_tests"][f"vr_ge{int(thr)}_weak"] = {
                "at_t": {h: summarize(ga, f"{tk}_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")},
                "at_open": {h: summarize(ga, f"open_{h}", f"csi_{h}") for h in ("d1", "d5", "d10")},
                "at_close": {h: summarize(ga, f"close_{h}", f"csi_{h}") for h in ("d5", "d10")},
                "diff_vs_rest": {h: two_group_diff(ga, gb, f"{tk}_{h}", f"ex300_{h}" if h in ("d5", "d10") else None) for h in ("d1", "d5", "d10")},
            }
        # Strictly PIT same-bar 20d volume ratio tests (sb_vr_0935 / sb_vr_0945)
        sbcol = f"sb_vr_{tk}"
        vs = v[np.isfinite(v[sbcol])].copy()
        if len(vs) >= 15:
            sqs = np.nanpercentile(vs[sbcol], [10, 25, 50, 75, 90, 95])
            sb_out: dict[str, Any] = {
                "n_obs": int(len(vs)), "n_days": int(vs["bd"].nunique()),
                "pcts": {k: _r(q, 3) for k, q in zip(("p10", "p25", "p50", "p75", "p90", "p95"), sqs)},
                "tests": {},
            }
            for lbl, mk in [
                ("sb_ge2_weak", (vs[sbcol] >= 2.0) & (vs[rcol] < 0.0)),
                ("sb_ge3_weak", (vs[sbcol] >= 3.0) & (vs[rcol] < 0.0)),
                ("sb_ge4_weak", (vs[sbcol] >= 4.0) & (vs[rcol] < 0.0)),
                ("sb_ge5_weak", (vs[sbcol] >= 5.0) & (vs[rcol] < 0.0)),
                ("sb_ge3_weak_m1", (vs[sbcol] >= 3.0) & (vs[rcol] < -1.0)),
                ("sb_ge3_strong", (vs[sbcol] >= 3.0) & vs[hcol]),
                ("sb_lt2_strong", (vs[sbcol] < 2.0) & vs[hcol]),
                ("sb_ge3_weak_gap_ge2", (vs[sbcol] >= 3.0) & (vs[rcol] < 0.0) & (vs["gap"] >= 2.0)),
            ]:
                ga, gb = vs[mk], vs[~mk]
                ent: dict[str, Any] = {
                    "at_t": {h: summarize(ga, f"{tk}_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")},
                    "at_open": {h: summarize(ga, f"open_{h}", f"csi_{h}") for h in ("d5", "d10")},
                    "at_close": {h: summarize(ga, f"close_{h}", f"csi_{h}") for h in ("d5", "d10")},
                    "diff_vs_rest": {h: two_group_diff(ga, gb, f"{tk}_{h}", f"ex300_{h}" if h in ("d5", "d10") else None) for h in ("d1", "d5", "d10")},
                }
                if lbl in ("sb_ge3_weak", "sb_ge3_weak_m1", "sb_ge3_weak_gap_ge2") and len(ga) >= 20:
                    d_means = ga.groupby("bd")[f"{tk}_d5"].mean().sort_values(ascending=False)
                    drop2 = set(d_means.head(2).index)
                    ga2 = ga[~ga["bd"].isin(drop2)]
                    ent["drop_top2_dates_d5"] = {
                        "dropped": {str(k): _r(val, 2) for k, val in d_means.head(2).items()},
                        "stats": summarize(ga2, f"{tk}_d5", "csi_d5", "open_d5"),
                    }
                sb_out["tests"][lbl] = ent
            # Controlled OLS: does sb>=3 & weak survive gap, log1p(fmcap), track_gap_mean?
            vc = vs[np.isfinite(vs["fmcap"]) & np.isfinite(vs["gap"]) & np.isfinite(vs["track_gap_mean"])].copy()
            if len(vc) >= 30:
                ind = ((vc[sbcol] >= 3.0) & (vc[rcol] < 0.0)).astype(float).to_numpy()
                Xc = np.column_stack([
                    np.ones(len(vc)), ind, vc["gap"].to_numpy(float),
                    np.log1p(np.maximum(vc["fmcap"].to_numpy(float), 0.0)),
                    vc["track_gap_mean"].to_numpy(float),
                ])
                sb_out["ols_ctrl_sb3_weak"] = {}
                for h in ("d1", "d5", "d10"):
                    rc = clustered_ols(vc[f"{tk}_{h}"].to_numpy(float), Xc, vc["bd"].to_numpy(str))
                    rc["terms"] = ["intercept", "sb_ge3_weak", "gap", "log1p_fmcap", "track_gap_mean"]
                    sb_out["ols_ctrl_sb3_weak"][h] = rc
                sb_out["ols_ctrl_close_d5"] = clustered_ols(vc["close_d5"].to_numpy(float), Xc, vc["bd"].to_numpy(str))
                sb_out["ols_ctrl_close_d5"]["terms"] = ["intercept", "sb_ge3_weak", "gap", "log1p_fmcap", "track_gap_mean"]
            sec["same_bar_20d"] = sb_out
        out[tk] = sec
    return out


def analyze_dip_orders(df: pd.DataFrame, include_3d: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"fill_rates": {}, "filled_vs_unfilled_at_open": {}, "grid": {}, "splits_50_50": {}, "cells_2d": {}, "cells_3d": []}
    for d_pct in DIPS:
        dk = f"d{str(d_pct).replace('.', '_')}"
        lbl = f"-{d_pct:.1f}%"
        fr: dict[str, Any] = {}
        fvu: dict[str, Any] = {}
        for ck in ("1000", "1130", "1430", "day"):
            hm = df[f"hit_{dk}_{ck}"].to_numpy(bool)
            pm = df[f"pen_{dk}_{ck}"].to_numpy(bool)
            fr[ck] = {
                "hit_pct": _r(hm.mean() * 100.0, 2) if len(hm) else None,
                "strict_pen_pct": _r(pm.mean() * 100.0, 2) if len(pm) else None,
                "n_hit": int(hm.sum()),
                "n_total": int(len(hm)),
            }
            if ck in ("1000", "1130", "day"):
                filled_df = df[hm]
                unfilled_df = df[~hm]
                fvu[ck] = {
                    "filled_open": {h: summarize(filled_df, f"open_{h}", f"csi_{h}") for h in ("d1", "d5", "d10")},
                    "unfilled_open": {h: summarize(unfilled_df, f"open_{h}", f"csi_{h}") for h in ("d1", "d5", "d10")},
                    "filled_minus_unfilled_open": {h: two_group_diff(filled_df, unfilled_df, f"open_{h}") for h in ("d1", "d5", "d10")},
                }
        out["fill_rates"][lbl] = fr
        out["filled_vs_unfilled_at_open"][lbl] = fvu
        g: dict[str, Any] = {}
        for fb in FALLBACKS:
            if fb == "skip":
                g["skip_cond"] = {h: summarize(df, f"{dk}_skip_cond_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")}
                g["skip_cash"] = {h: summarize(df, f"{dk}_skip_cash_{h}", f"csi_{h}", f"open_{h}", f"cost_{dk}_skip") for h in ("d1", "d5", "d10")}
            else:
                g[f"fb_{fb}"] = {h: summarize(df, f"{dk}_fb_{fb}_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")}
        out["grid"][lbl] = g
    for sk in ("split_d2_1430", "split_d15_1130", "split_1000"):
        out["splits_50_50"][sk] = {h: summarize(df, f"{sk}_{h}", f"csi_{h}", f"open_{h}") for h in ("d1", "d5", "d10")}

    # Binning helpers for (fmcap x stock_gap x track_gap)
    w = df.copy()
    w["fm_b"] = np.where(w["fmcap"].isna(), "NA", np.where(w["fmcap"] < 100, "<100", np.where(w["fmcap"] < 300, "100-300", ">=300")))
    w["sg_b"] = np.where(w["gap"] < 0, "<0%", np.where(w["gap"] < 2.0, "0-2%", ">=2%"))
    w["tg_b"] = np.where(w["track_gap_mean"] < 0.5, "<0.5%", np.where(w["track_gap_mean"] < 2.0, "0.5-2%", ">=2%"))

    def _cell_pack(sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "n_obs": int(len(sub)),
            "n_days": int(sub["bd"].nunique()),
            "hit_d2_day_pct": _r(sub["hit_d2_0_day"].mean() * 100.0, 1),
            "hit_d2_1130_pct": _r(sub["hit_d2_0_1130"].mean() * 100.0, 1),
            "open_d5": summarize(sub, "open_d5", "csi_d5"),
            "d1_fb1430_d5": summarize(sub, "d1_0_fb_1430_d5", "csi_d5", "open_d5"),
            "d2_fb1000_d5": summarize(sub, "d2_0_fb_1000_d5", "csi_d5", "open_d5"),
            "d2_fb1130_d5": summarize(sub, "d2_0_fb_1130_d5", "csi_d5", "open_d5"),
            "d2_fb1430_d5": summarize(sub, "d2_0_fb_1430_d5", "csi_d5", "open_d5"),
            "d2_skip_cash_d5": summarize(sub, "d2_0_skip_cash_d5", "csi_d5", "open_d5", "cost_d2_0_skip"),
            "d3_fb1430_d5": summarize(sub, "d3_0_fb_1430_d5", "csi_d5", "open_d5"),
            "d2_fb1430_d10": summarize(sub, "d2_0_fb_1430_d10", "csi_d10", "open_d10"),
        }

    for dim_lbl, c1, c2 in (("fmcap_x_stock_gap", "fm_b", "sg_b"), ("stock_gap_x_track_gap", "sg_b", "tg_b"), ("fmcap_x_track_gap", "fm_b", "tg_b")):
        d2m: dict[str, Any] = {}
        for (v1, v2), sub in w[(w[c1] != "NA") & (w[c2] != "NA")].groupby([c1, c2]):
            if len(sub) >= 10:
                d2m[f"{v1}|{v2}"] = _cell_pack(sub)
        out["cells_2d"][dim_lbl] = d2m
    if include_3d:
        for (v1, v2, v3), sub in w[w["fm_b"] != "NA"].groupby(["fm_b", "sg_b", "tg_b"]):
            if len(sub) >= 10:
                cp = _cell_pack(sub)
                cp.update({"fmcap": v1, "stock_gap": v2, "track_gap": v3, "low_sample": bool(len(sub) < 25)})
                out["cells_3d"].append(cp)
        out["cells_3d"].sort(key=lambda x: -x["n_obs"])
    return out


def run_suite(df: pd.DataFrame, include_3d: bool = True) -> dict[str, Any]:
    return {
        "meta": {
            "n_obs": int(len(df)),
            "n_days": int(df["bd"].nunique()) if len(df) else 0,
            "n_waves": int(df["wave_key"].nunique()) if ("wave_key" in df.columns and len(df)) else 0,
            "n_codes": int(df["code"].nunique()) if len(df) else 0,
            "n_2025": int((df["yr"] == "2025").sum()) if len(df) else 0,
            "n_2026": int((df["yr"] == "2026").sum()) if len(df) else 0,
            "date_min": str(df["bd"].min()) if len(df) else None,
            "date_max": str(df["bd"].max()) if len(df) else None,
        },
        "early_tape": analyze_early_tape(df),
        "vol_climax": analyze_vol_climax(df),
        "dip_orders": analyze_dip_orders(df, include_3d=include_3d),
    }


def main() -> None:
    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported"
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].astype("boolean").fillna(False).astype(bool)
    c1 = ssot[ssot["c1_buy"]].copy().reset_index(drop=True)

    rd082 = pd.read_parquet(RD082_PQ)
    rd082["c1_buy"] = rd082["c1_buy"].astype("boolean").fillna(False).astype(bool)
    r82_cols = [c for c in ("buy_date", "mean_ex", "med_ex", "std_gap", "bowley", "top1_pos_share", "t0_lu_cnt", "lu_med_gap", "track_r20_prev") if c in rd082.columns]
    c1 = c1.merge(rd082[r82_cols].drop_duplicates("buy_date"), on="buy_date", how="left")

    pools = json.loads(POOLS_JSON.read_text(encoding="utf-8"))
    seg_to_codes = {s["seg"]: [str(c)[:6].zfill(6) for c in s["codes"]] for segs in pools["l1_segments"].values() for s in segs}

    rd083 = pd.read_parquet(RD083_PQ)
    rd083["code"] = rd083["code"].astype(str).str.zfill(6)

    # Build event lists
    c1_events: list[dict[str, Any]] = []
    need_by_code: dict[str, set[str]] = {}
    all_codes: set[str] = set()
    c1_raw_pool_pairs = 0
    for r in c1.itertuples(index=False):
        td, bd, nm = str(r.trade_date)[:10], str(r.buy_date)[:10], str(r.l3_name_1)
        cs = seg_to_codes.get(nm, [])
        c1_raw_pool_pairs += len(cs)
        for c in cs:
            all_codes.add(c)
            need_by_code.setdefault(c, set()).add(bd)
            c1_events.append({
                "td": td, "bd": bd, "seg": nm, "code": c, "wave_key": f"{nm}|{bd}",
                "rd082_mean_ex": float(r.mean_ex) if pd.notna(r.mean_ex) else np.nan,
                "ssot_t1_gap": float(r.t1_gap) if pd.notna(r.t1_gap) else np.nan,
            })

    re_events: list[dict[str, Any]] = []
    for r in rd083.itertuples(index=False):
        td, bd, nm, c = str(r.td)[:10], str(r.bd)[:10], str(r.seg), str(r.code)
        all_codes.add(c)
        need_by_code.setdefault(c, set()).add(bd)
        re_events.append({
            "td": td, "bd": bd, "seg": nm, "code": c, "wave_key": f"{nm}|{bd}",
            "name": str(r.name),
        })

    print(f"[W2] Loading daily+delisted & PIT SFC for {len(all_codes)} unique codes...")
    piv, sfc_idx, all_dts, daily_counts = load_daily_and_pit(all_codes)
    print(f"[W2] Daily rows: active={daily_counts['active']}, delisted={daily_counts['delisted']}, dts={len(all_dts)} ({all_dts[0]}..{all_dts[-1]})")
    csi = load_csi300()
    print(f"[W2] Extracting 5m features for {len(need_by_code)} codes...")
    intra, intra_diag = extract_5m_features(need_by_code)
    print(f"[W2] 5m diag: {intra_diag}")

    df_c1, c1_diag = build_panel(c1_events, piv, sfc_idx, all_dts, intra, csi)
    df_re, re_diag = build_panel(re_events, piv, sfc_idx, all_dts, intra, csi)
    df_nd = df_re[df_re["seg"] == "钕铁硼稀土永磁材料"].copy().reset_index(drop=True)
    # Cross-check rd084 >=4 5m stocks per day subset
    cnt_by_bd = df_c1.groupby("bd")["code"].transform("count")
    df_c1_ge4 = df_c1[cnt_by_bd >= 4].copy().reset_index(drop=True)
    print(f"[W2] Panels: C1={len(df_c1)} ({df_c1['bd'].nunique()}d), C1_ge4={len(df_c1_ge4)} ({df_c1_ge4['bd'].nunique()}d), RE={len(df_re)} ({df_re['wave_key'].nunique()}w/{df_re['bd'].nunique()}d), NdFeB={len(df_nd)} ({df_nd['wave_key'].nunique()}w/{df_nd['bd'].nunique()}d)")
    print(f"[W2] C1 diag: {c1_diag}")
    print(f"[W2] RE diag: {re_diag}")

    # Auction high-open subset check on C1 (rd082_mean_ex >= 1.5% vs < 1.5%)
    hi_auc = df_c1[df_c1["rd082_mean_ex"] >= 1.5]
    lo_auc = df_c1[df_c1["rd082_mean_ex"] < 1.5]

    report: dict[str, Any] = {
        "track_id": "W2",
        "title": "RD085 W2 Full 2Y 5m Intraday Execution Lab",
        "methodology": {
            "yfinance_imported": "yfinance" in sys.modules,
            "cost_default_bps": 120,
            "cost_sensitivity_bps": [0, 30, 120],
            "exit_convention": "D1=bd close, D5=bd+4 close, D10=bd+9 close; CSI300 window=csi_open(bd)->csi_close(exit)",
            "t_stat_method": "OLS intercept / Liang-Zeger clustered SE by buy_date with G/(G-1) correction",
            "dip_fill_rule": "PIT-strict window <= fallback_time; conservative fill_px = limit level; strict penetration (low < lvl) also reported",
            "vol_ratio_formula": "vol_ratio_0935 = amt_0935 / (amt_20d_mean_td / 48); vol_ratio_0945 = amt_0945 / (amt_20d_mean_td / 16)",
            "unbuyable_filter": "ST excluded via flow_chip_pit.is_st/name; yizi limit-up open (gap>=9.5%/19.5%/29.5% & high==low) excluded; zero PE/PB/PS/ROE/loss filter",
            "daily_sources": ["a_daily.parquet", "a_delisted_daily.parquet"],
            "daily_row_counts": daily_counts,
            "intra_diag": intra_diag,
            "c1_ssot_buy_dates": int(len(c1)),
            "c1_raw_pool_pairs": int(c1_raw_pool_pairs),
            "c1_diag": c1_diag,
            "c1_ge4_obs": int(len(df_c1_ge4)),
            "c1_ge4_days": int(df_c1_ge4["bd"].nunique()),
            "re_raw_rows": int(len(rd083)),
            "re_raw_waves": int(rd083[["seg", "bd"]].drop_duplicates().shape[0]),
            "re_diag": re_diag,
            "ndfeb_raw_rows": int((rd083["seg"] == "钕铁硼稀土永磁材料").sum()),
            "csi300_max_date": max(csi.keys()) if csi else None,
        },
        "c1_all": run_suite(df_c1, include_3d=True),
        "c1_hi_auction_ge15": {
            "n_obs": int(len(hi_auc)),
            "n_days": int(hi_auc["bd"].nunique()),
            "early_tape_0935": analyze_early_tape(hi_auc)["splits"]["0935"] if len(hi_auc) >= 20 else {},
            "early_tape_0935_diff": analyze_early_tape(hi_auc)["diffs"]["0935"] if len(hi_auc) >= 20 else {},
            "dip_grid": analyze_dip_orders(hi_auc, include_3d=False)["grid"] if len(hi_auc) >= 20 else {},
        },
        "c1_lo_auction_lt15": {
            "n_obs": int(len(lo_auc)),
            "n_days": int(lo_auc["bd"].nunique()),
            "dip_d2_fb1430_d5": summarize(lo_auc, "d2_0_fb_1430_d5", "csi_d5", "open_d5"),
            "dip_d2_fb1130_d5": summarize(lo_auc, "d2_0_fb_1130_d5", "csi_d5", "open_d5"),
        },
        "c1_ge4_sensitivity": {
            "early_tape_diff_0935_d5": analyze_early_tape(df_c1_ge4)["diffs"]["0935"]["strong_minus_weak_m1"]["d5"],
            "early_tape_diff_0935_d10": analyze_early_tape(df_c1_ge4)["diffs"]["0935"]["strong_minus_weak_m1"]["d10"],
            "open_d5": summarize(df_c1_ge4, "open_d5", "csi_d5"),
            "d2_fb1430_d5": summarize(df_c1_ge4, "d2_0_fb_1430_d5", "csi_d5", "open_d5"),
        },
        "rare_earth_all_90w": run_suite(df_re, include_3d=False),
        "ndfeb_15w": run_suite(df_nd, include_3d=False),
    }

    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported at end"
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[W2] Saved {REPORT_PATH} ({REPORT_PATH.stat().st_size} bytes)")
    # Compact console summary (<= 3KB)
    c1e = report["c1_all"]["early_tape"]
    print("=== C1 09:35 early tape D1/D5/D10 diff (strong - weak<-1%) ===")
    for h in ("d1", "d5", "d10"):
        print(h, c1e["diffs"]["0935"]["strong_minus_weak_m1"][h])
    print("=== C1 09:35 day portfolio D5 (strong_active vs open_all vs strong_cash) ===")
    for k in ("all_open_eq", "strong_active_only", "strong_cash_weighted"):
        d = c1e["day_portfolio"]["0935"][k]["d5"]
        print(k, d.get("n_days"), "mean=", d.get("mean"), "ex120=", d.get("ex300_net120_mean"), "diff_open=", d.get("diff_open_mean"), "t=", d.get("diff_open_t"))
    print("=== C1 vol climax 09:35 (hi3_weak vs lo3_strong / vs rest) D5 ===")
    vc = report["c1_all"]["vol_climax"]["0935"]["climax_tests"]
    for tn in ("hi3_weak_vs_lo3_strong", "hi3_weak_vs_rest", "hi5_weak_vs_rest", "hi3_weak_gap_ge2_vs_rest"):
        print(tn, "n=", vc[tn]["a_stats"]["d5"].get("n_obs"), "d5=", vc[tn]["a_stats"]["d5"].get("mean"), "diff=", vc[tn]["diff"]["d5"].get("diff"), "t=", vc[tn]["diff"]["d5"].get("t"))
    print("=== C1 vol climax 09:35 (same-bar 20d) D5 ===")
    sb = report["c1_all"]["vol_climax"]["0935"].get("same_bar_20d", {})
    for tn in ("sb_ge3_weak", "sb_ge3_weak_m1", "sb_ge3_strong", "sb_ge3_weak_gap_ge2"):
        tt = sb.get("tests", {}).get(tn, {})
        if tt:
            print(tn, "n=", tt["at_t"]["d5"].get("n_obs"), "d5@35=", tt["at_t"]["d5"].get("mean"), "med=", tt["at_t"]["d5"].get("median"), "d5@close=", tt["at_close"]["d5"].get("mean"), "diff=", tt["diff_vs_rest"]["d5"].get("diff"), "t=", tt["diff_vs_rest"]["d5"].get("t"))
    if sb.get("ols_ctrl_sb3_weak", {}).get("d5"):
        o = sb["ols_ctrl_sb3_weak"]["d5"]
        print("OLS ctrl d5@35:", list(zip(o["terms"], o["beta"], o["t"])))
    if sb.get("ols_ctrl_close_d5"):
        o = sb["ols_ctrl_close_d5"]
        print("OLS ctrl d5@close:", list(zip(o["terms"], o["beta"], o["t"])))
    print("=== C1 dip fill rates & D5 diff vs open ===")
    dp = report["c1_all"]["dip_orders"]
    for dl in ("-1.0%", "-1.5%", "-2.0%", "-3.0%"):
        print(dl, "hit_day=", dp["fill_rates"][dl]["day"]["hit_pct"], "hit_1130=", dp["fill_rates"][dl]["1130"]["hit_pct"], "fb1430_diff=", dp["grid"][dl]["fb_1430"]["d5"].get("diff_open_mean"), "t=", dp["grid"][dl]["fb_1430"]["d5"].get("diff_open_t"))


if __name__ == "__main__":
    main()

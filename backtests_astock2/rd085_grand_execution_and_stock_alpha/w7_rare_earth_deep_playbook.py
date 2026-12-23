#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD085 Track W7: Complete, Zero-Bias Quantitative Playbook for Rare Earth & Strategic Metals.
Strict PIT, zero PE/PB/PS/ROE/valuation filters, zero yfinance, delisted included, date-clustered t-stats.
Outputs structured JSON to w7_report.json.
"""
from __future__ import annotations

import bisect
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "w7_report.json"

WAVES_PQ = ROOT / "sim-portfolio/backtests_astock2/rd083_rare_earth_metals_picker/rd083_waves_2y.parquet"
SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
SHARDS_DIR = DATA / "cn_5m_2y_warehouse/shards"
DAILY_PQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELIST_PQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = DATA / "feature_store/stock_flow_chip_pit.parquet"
ZSXQ_PQ = DATA / "feature_store/zsxq_stock_pit_features.parquet"
BROKER_PQ = DATA / "a_broker_reports_5y_pit.parquet"
POOLS_JSON = DATA / "mainline_master/l3_core_pools_latest.json"

sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300  # noqa: E402

COST_DEFAULT = 1.20  # 120 bps round-trip in %
COST_LEVELS = (0.0, 0.30, 1.20)
L1_NAME = "稀土永磁与战略小金属"
NDFEB_SEG = "钕铁硼稀土永磁材料"
TUNGSTEN_SEG = "钨矿与硬质合金"
ALL_SEGS_SHORT = {
    "钕铁硼稀土永磁材料": "NdFeB",
    "钨矿与硬质合金": "Tungsten",
    "稀土采选与配额集团": "RE_Mining",
    "锑钼锡战略小金属": "Sb_Mo_Sn",
    "稀散半导体与铂族贵金属材料": "Rare_Semi",
    "钛镁锆钒特种轻金属": "Ti_Mg_Zr_V",
}


def clean_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): clean_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_obj(x) for x in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not np.isfinite(v):
            return None
        return round(v, 4)
    return obj


def sig_label(t: float | None, n_days: int) -> str:
    if t is None or not np.isfinite(t) or n_days < 3:
        return "INSUFFICIENT"
    at = abs(t)
    if at >= 2.0:
        return "SIGNIFICANT(|t|>=2)"
    if at >= 1.5:
        return "MARGINAL(1.5<=|t|<2)"
    return "NOISE(|t|<1.5)"


def cstats_from_series(s: pd.Series, date_s: pd.Series) -> dict[str, Any]:
    tmp = pd.DataFrame({"d": date_s.values, "v": pd.to_numeric(s, errors="coerce").values}).dropna()
    if tmp.empty:
        return {"n_obs": 0, "n_days": 0, "mean": None, "median": None, "trim10": None,
                "std_day": None, "win_day_pct": None, "clustered_t": None, "sig": "INSUFFICIENT"}
    dm = tmp.groupby("d")["v"].mean()
    n_days = int(len(dm))
    mu = float(dm.mean())
    med = float(dm.median())
    sd = float(dm.std(ddof=1)) if n_days >= 2 else np.nan
    t = float(mu / (sd / np.sqrt(n_days))) if (n_days >= 3 and np.isfinite(sd) and sd > 1e-12) else (0.0 if n_days >= 3 else np.nan)
    vals = np.sort(dm.to_numpy(float))
    k = max(1, int(0.1 * n_days))
    trim = float(vals[k:-k].mean()) if n_days >= 10 else mu
    return {
        "n_obs": int(len(tmp)),
        "n_days": n_days,
        "mean": mu,
        "median": med,
        "trim10": trim,
        "std_day": sd if np.isfinite(sd) else None,
        "win_day_pct": float((dm > 0).mean() * 100.0),
        "clustered_t": t if np.isfinite(t) else None,
        "sig": sig_label(t if np.isfinite(t) else None, n_days),
    }


def cstats_split(df: pd.DataFrame, val_col: str, date_col: str = "bd", yr_col: str = "yr") -> dict[str, Any]:
    return {
        "all": cstats_from_series(df[val_col], df[date_col]),
        "y2025": cstats_from_series(df.loc[df[yr_col] == "2025", val_col], df.loc[df[yr_col] == "2025", date_col]),
        "y2026": cstats_from_series(df.loc[df[yr_col] == "2026", val_col], df.loc[df[yr_col] == "2026", date_col]),
    }


def load_all_data():
    pools = json.loads(POOLS_JSON.read_text(encoding="utf-8"))
    segs = pools["l1_segments"][L1_NAME]
    seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for s in segs}
    all_codes = sorted({c for cs in seg_to_codes.values() for c in cs})
    ndfeb_codes = seg_to_codes[NDFEB_SEG]

    waves = pd.read_parquet(WAVES_PQ)
    waves["code"] = waves["code"].astype(str).str[:6]
    waves["bd"] = waves["bd"].astype(str).str[:10]
    waves["td"] = waves["td"].astype(str).str[:10]
    waves["yr"] = waves["bd"].str[:4]

    csi = load_csi300()

    # Daily prices (active + delisted) from 2024-06-01 for PIT lookbacks
    cols = ["ticker", "date", "open", "high", "low", "close", "volume", "amount", "qfq_factor"]
    dfs = []
    for p in (DAILY_PQ, DELIST_PQ):
        if not p.exists():
            continue
        d = (
            pl.scan_parquet(p)
            .select(cols)
            .filter(
                pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(all_codes)
                & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-06-01")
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
            .select(["code", "dt", "open", "high", "low", "close", "ao", "ah", "al", "ac", "amount"])
            .collect(engine="streaming").to_pandas()
        )
        dfs.append(d)
    px = pd.concat(dfs, ignore_index=True).drop_duplicates(["code", "dt"], keep="first").sort_values(["code", "dt"])

    pv_ao = px.pivot_table(index="dt", columns="code", values="ao")
    pv_ah = px.pivot_table(index="dt", columns="code", values="ah")
    pv_al = px.pivot_table(index="dt", columns="code", values="al")
    pv_ac = px.pivot_table(index="dt", columns="code", values="ac")
    pv_ro = px.pivot_table(index="dt", columns="code", values="open")
    pv_rc = px.pivot_table(index="dt", columns="code", values="close")
    pv_amt = px.pivot_table(index="dt", columns="code", values="amount")
    dts = list(pv_ac.index)
    d2i = {d: i for i, d in enumerate(dts)}

    ma5_m = pv_ac.rolling(5, min_periods=5).mean()
    ma10_m = pv_ac.rolling(10, min_periods=10).mean()
    r40_m = (pv_ac / pv_ac.shift(40) - 1.0) * 100.0

    # PIT flow/chip, ZSXQ, Broker
    sfc = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "code6", "name", "is_st", "listed_days", "amt_yi", "amt_20d_mean", "real_free_mcap_yi", "fund_hold_pct_float"])
        .filter(pl.col("code6").is_in(all_codes) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-01"))
        .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
        .sort(["code6", "dt"]).collect(engine="streaming").to_pandas()
    )
    zf = (
        pl.scan_parquet(ZSXQ_PQ)
        .select(["trade_date", "code6", "eod_indep_cnt"])
        .filter(pl.col("code6").is_in(all_codes) & (pl.col("trade_date") >= "2024-09-01"))
        .collect(engine="streaming").to_pandas()
    )
    br = (
        pl.scan_parquet(BROKER_PQ)
        .select(["publish_date", "code"])
        .filter(pl.col("code").is_in(all_codes) & (pl.col("publish_date") >= "2024-06-01"))
        .collect(engine="streaming").to_pandas()
    )

    # Recompute UNCENSORED forward returns & exit lines from daily qfq prices
    def exit_info(code: str, bi: int, rule: str) -> tuple[float, int | None, bool]:
        """Returns (ret_pct_from_o1, hold_days, censored_flag)."""
        if bi not in range(len(dts)) or code not in pv_ao.columns:
            return np.nan, None, True
        ci = pv_ac.columns.get_loc(code)
        o1 = pv_ao.iat[bi, ci]
        if not (np.isfinite(o1) and o1 > 0):
            return np.nan, None, True
        max_avail = min(20, len(dts) - bi)
        streak = 0
        for k in range(max_avail):
            idx = bi + k
            cv = pv_ac.iat[idx, ci]
            if not np.isfinite(cv):
                continue
            if rule == "MA5_1d":
                m = ma5_m.iat[idx, ci]
                if k >= 1 and np.isfinite(m) and cv < m:
                    return (cv / o1 - 1.0) * 100.0, k + 1, False
            elif rule == "MA5_2d":
                m = ma5_m.iat[idx, ci]
                streak = streak + 1 if (np.isfinite(m) and cv < m) else 0
                if k >= 2 and streak >= 2:
                    return (cv / o1 - 1.0) * 100.0, k + 1, False
            elif rule == "MA10_1d":
                m = ma10_m.iat[idx, ci]
                if k >= 1 and np.isfinite(m) and cv < m:
                    return (cv / o1 - 1.0) * 100.0, k + 1, False
            elif rule == "MA10_2d":
                m = ma10_m.iat[idx, ci]
                streak = streak + 1 if (np.isfinite(m) and cv < m) else 0
                if k >= 2 and streak >= 2:
                    return (cv / o1 - 1.0) * 100.0, k + 1, False
        if max_avail < 20:
            # Did not trigger before sample end -> censored!
            return np.nan, None, True
        end_c = pv_ac.iat[bi + 19, ci]
        return ((end_c / o1 - 1.0) * 100.0, 20, False) if np.isfinite(end_c) else (np.nan, None, True)


    # Compute exact uncensored metrics & r40 (strictly at td) on waves
    extra_rows = []
    for _, r in waves.iterrows():
        c, td, bd = r["code"], r["td"], r["bd"]
        bi = d2i.get(bd)
        ti = d2i.get(td)
        rec: dict[str, Any] = {
            "r40_pit": float(r40_m.at[td, c]) if (ti is not None and c in r40_m.columns and pd.notna(r40_m.at[td, c])) else np.nan,
            "full_20d_win": False,
        }
        if bi is not None and c in pv_ao.columns:
            o1 = pv_ao.at[bd, c]
            co = csi.get(bd, (np.nan, np.nan))[0]
            rec["full_20d_win"] = (bi + 19 < len(dts)) and (dts[bi + 19] in csi)
            for h in (1, 5, 10, 20):
                ei = bi + h - 1
                if ei < len(dts):
                    ed = dts[ei]
                    ev = pv_ac.at[ed, c]
                    cc = csi.get(ed, (np.nan, np.nan))[1]
                    rec[f"u_d{h}"] = (ev / o1 - 1.0) * 100.0 if (np.isfinite(o1) and o1 > 0 and np.isfinite(ev)) else np.nan
                    rec[f"u_csi_d{h}"] = (cc / co - 1.0) * 100.0 if (np.isfinite(co) and co > 0 and np.isfinite(cc)) else np.nan
                else:
                    rec[f"u_d{h}"] = np.nan
                    rec[f"u_csi_d{h}"] = np.nan
            # Max/Min over first 10d (for recovery check) and 20d
            if bi + 9 < len(dts):
                win_c10 = pv_ac.iloc[bi + 1:bi + 10][c].dropna()
                win_h10 = pv_ah.iloc[bi + 1:bi + 10][c].dropna()
                rec["touch_h10_ge_o1"] = bool((win_h10 >= o1).any()) if (len(win_h10) and np.isfinite(o1)) else np.nan
                rec["max_c10_pct"] = float((win_c10.max() / o1 - 1.0) * 100.0) if (len(win_c10) and np.isfinite(o1)) else np.nan
            else:
                rec["touch_h10_ge_o1"] = np.nan
                rec["max_c10_pct"] = np.nan
            # Exit lines strictly evaluated only when full_20d_win is True (zero right-censoring bias)
            for rk, rnm in (("ma5_1d", "MA5_1d"), ("ma5_2d", "MA5_2d"), ("ma10_1d", "MA10_1d"), ("ma10_2d", "MA10_2d")):
                if rec["full_20d_win"]:
                    er, hd, _ = exit_info(c, bi, rnm)
                    ed = dts[bi + hd - 1] if hd is not None else None
                    cc = csi.get(ed, (np.nan, np.nan))[1] if ed else np.nan
                    cr = (cc / co - 1.0) * 100.0 if (np.isfinite(co) and co > 0 and np.isfinite(cc)) else np.nan
                    rec[f"u_{rk}"] = er
                    rec[f"u_{rk}_hd"] = hd
                    rec[f"u_{rk}_csi"] = cr
                    rec[f"u_{rk}_net120"] = er - COST_DEFAULT - cr if (np.isfinite(er) and np.isfinite(cr)) else np.nan
                else:
                    rec[f"u_{rk}"] = np.nan
                    rec[f"u_{rk}_hd"] = np.nan
                    rec[f"u_{rk}_csi"] = np.nan
                    rec[f"u_{rk}_net120"] = np.nan
        extra_rows.append(rec)
    waves = pd.concat([waves.reset_index(drop=True), pd.DataFrame(extra_rows)], axis=1)

    # Recompute pool EW relative excess strictly from uncensored u_d*
    for col in ("u_d1", "u_d5", "u_d10", "u_d20", "u_ma5_1d", "u_ma5_2d", "u_ma10_1d", "u_ma10_2d"):
        waves[f"{col}_ex_pool"] = waves[col] - waves.groupby(["seg", "bd"])[col].transform("mean")
    for h in (1, 5, 10, 20):
        waves[f"u_d{h}_net120"] = waves[f"u_d{h}"] - COST_DEFAULT - waves[f"u_csi_d{h}"]

    # Load 5m intraday metrics for wave dates (all 33 shards) and ALL 2025-2026 days for 7 NdFeB shards
    need_bds_by_code = waves.groupby("code")["bd"].apply(lambda s: sorted(set(s))).to_dict()
    wave_5m: dict[tuple[str, str], dict[str, Any]] = {}
    ndfeb_5m_all: dict[str, pd.DataFrame] = {}
    codes_with_5m = []
    codes_missing_5m = []
    o_check_diffs = []

    for c in all_codes:
        fp = SHARDS_DIR / f"{c}.parquet"
        if not fp.exists():
            codes_missing_5m.append(c)
            continue
        codes_with_5m.append(c)
        df5 = (
            pl.scan_parquet(fp)
            .select(["date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
            .filter(pl.col("date") >= "2025-01-01")
            .collect(engine="streaming").to_pandas()
        )
        if c in ndfeb_codes:
            ndfeb_5m_all[c] = df5
        bds = set(need_bds_by_code.get(c, []))
        sub_w = df5[df5["date"].isin(bds)]
        for bd, g in sub_w.groupby("date"):
            g = g.sort_values("hhmm_int")
            if g.empty:
                continue
            o0 = float(g["open"].iloc[0])
            if not (np.isfinite(o0) and o0 > 0):
                continue
            if bd in pv_ro.index and c in pv_ro.columns and np.isfinite(pv_ro.at[bd, c]) and pv_ro.at[bd, c] > 0:
                o_check_diffs.append(abs(o0 / float(pv_ro.at[bd, c]) - 1.0) * 100.0)
            m: dict[str, Any] = {"o0": o0, "first_hhmm": int(g["hhmm_int"].iloc[0])}
            for hhi, lbl in ((935, "0935"), (945, "0945"), (1000, "1000"), (1030, "1030"), (1130, "1130"), (1430, "1430"), (1500, "1500")):
                sg = g[g["hhmm_int"] == hhi]
                m[lbl] = float(sg["close"].iloc[0]) / o0 if len(sg) else np.nan
            m["close1500"] = float(g["close"].iloc[-1]) / o0
            vol_sum = float(g["volume"].sum())
            amt_sum = float(g["amount"].sum())
            m["vwap_ratio"] = (amt_sum / vol_sum) / o0 if vol_sum > 0 else np.nan
            # Dip checks (strictly bar low <= target; full day vs <=1430)
            g_1430 = g[g["hhmm_int"] <= 1430]
            min_all = float(g["low"].min()) / o0
            min_1430 = float(g_1430["low"].min()) / o0 if len(g_1430) else np.nan
            m["day_min_ratio"] = min_all
            m["hit_dip2"] = bool(min_all <= 0.98)
            m["hit_dip3"] = bool(min_all <= 0.97)
            m["hit_dip2_1430"] = bool(np.isfinite(min_1430) and min_1430 <= 0.98)
            m["hit_dip3_1430"] = bool(np.isfinite(min_1430) and min_1430 <= 0.97)
            m["hit_vwap"] = bool(np.isfinite(m["vwap_ratio"]))
            m["c_0935_ge_open"] = bool(np.isfinite(m["0935"]) and m["0935"] >= 1.0)
            m["c_0935_gt_open"] = bool(np.isfinite(m["0935"]) and m["0935"] > 1.0)
            m["c_0935_ge_p05"] = bool(np.isfinite(m["0935"]) and m["0935"] >= 1.005)
            wave_5m[(c, bd)] = m

    # Attach 5m ratios & entry-adjusted D1/D5/D10 returns to waves
    m_rows = []
    for _, r in waves.iterrows():
        c, bd = r["code"], r["bd"]
        m = wave_5m.get((c, bd))
        rec: dict[str, Any] = {"has_5m": m is not None}
        if m is not None:
            rec["r_0935"] = m["0935"]
            rec["r_1000"] = m["1000"]
            rec["r_1430"] = m["1430"]
            rec["r_close1500"] = m["close1500"]
            rec["c_0935_ge_open"] = m["c_0935_ge_open"]
            rec["c_0935_gt_open"] = m["c_0935_gt_open"]
            rec["c_0935_ge_p05"] = m["c_0935_ge_p05"]
            rec["hit_dip2"] = m["hit_dip2"]
            rec["hit_dip3"] = m["hit_dip3"]
            rec["morning_crash_2pct"] = bool(np.isfinite(m["1000"]) and m["1000"] <= 0.98)
            ratios = {
                "open": 1.0,
                "0935_all": m["0935"],
                "0935_strong_ge0": m["0935"] if m["c_0935_ge_open"] else np.nan,
                "0935_strong_gt0": m["0935"] if m["c_0935_gt_open"] else np.nan,
                "0935_strong_ge05": m["0935"] if m["c_0935_ge_p05"] else np.nan,
                "0945": m["0945"],
                "1000": m["1000"],
                "1030": m["1030"],
                "1430": m["1430"],
                "close1500": m["close1500"],
                "dip2_only": 0.98 if m["hit_dip2"] else np.nan,
                "dip2_fb_close": 0.98 if m["hit_dip2"] else m["close1500"],
                "dip2_fb_1430": 0.98 if m["hit_dip2_1430"] else m["1430"],
                "dip3_only": 0.97 if m["hit_dip3"] else np.nan,
                "dip3_fb_close": 0.97 if m["hit_dip3"] else m["close1500"],
                "dip3_fb_1430": 0.97 if m["hit_dip3_1430"] else m["1430"],
                "vwap": m["vwap_ratio"],
            }
            for k, rat in ratios.items():
                if rat is not None and np.isfinite(rat) and rat > 0:
                    for h in (1, 5, 10):
                        uh = r[f"u_d{h}"]
                        rec[f"e_{k}_d{h}"] = ((1.0 + uh / 100.0) / rat - 1.0) * 100.0 if np.isfinite(uh) else np.nan
                    # MA exit adjustments from non-open entry
                    for rk in ("ma5_2d", "ma10_2d"):
                        um = r[f"u_{rk}"]
                        rec[f"e_{k}_{rk}"] = ((1.0 + um / 100.0) / rat - 1.0) * 100.0 if np.isfinite(um) else np.nan
                else:
                    for h in (1, 5, 10):
                        rec[f"e_{k}_d{h}"] = np.nan
                    for rk in ("ma5_2d", "ma10_2d"):
                        rec[f"e_{k}_{rk}"] = np.nan
            # Cash=0 portfolio-level variants for selective/limit-only entries
            for k in ("0935_strong_ge0", "0935_strong_gt0", "0935_strong_ge05", "dip2_only", "dip3_only"):
                for h in (1, 5, 10):
                    v = rec[f"e_{k}_d{h}"]
                    rec[f"e_{k}_cash0_d{h}"] = v if np.isfinite(v) else 0.0
        m_rows.append(rec)

    waves = pd.concat([waves.reset_index(drop=True), pd.DataFrame(m_rows)], axis=1)
    meta = {
        "l1_name": L1_NAME,
        "total_pool_stocks": len(all_codes),
        "codes_with_5m": len(codes_with_5m),
        "codes_missing_5m": codes_missing_5m,
        "total_wave_rows": int(len(waves)),
        "wave_rows_with_5m": int(waves["has_5m"].sum()),
        "total_waves_seg_bd": int(waves.groupby(["seg", "bd"]).ngroups),
        "unique_buy_dates": int(waves["bd"].nunique()),
        "unique_buy_dates_2025": int(waves.loc[waves["yr"] == "2025", "bd"].nunique()),
        "unique_buy_dates_2026": int(waves.loc[waves["yr"] == "2026", "bd"].nunique()),
        "bd_min": str(waves["bd"].min()),
        "bd_max": str(waves["bd"].max()),
        "daily_max_date": str(dts[-1]),
        "csi300_max_date": str(max(csi.keys())),
        "full_20d_waves_count": int(waves.loc[waves["full_20d_win"], ["seg", "bd"]].drop_duplicates().shape[0]),
        "o5_vs_daily_open_max_diff_pct": float(max(o_check_diffs)) if o_check_diffs else None,
        "seg_coverage": [],
    }
    for seg, cs in seg_to_codes.items():
        g = waves[waves["seg"] == seg]
        miss = [c for c in cs if c in codes_missing_5m]
        meta["seg_coverage"].append({
            "seg": seg, "short": ALL_SEGS_SHORT.get(seg, seg),
            "pool_stocks": len(cs), "stocks_with_5m": len(cs) - len(miss), "missing_5m_codes": miss,
            "waves": int(g["bd"].nunique()), "waves_2025": int(g.loc[g["yr"] == "2025", "bd"].nunique()),
            "waves_2026": int(g.loc[g["yr"] == "2026", "bd"].nunique()),
            "rows": int(len(g)), "rows_with_5m": int(g["has_5m"].sum()),
        })
    return seg_to_codes, ndfeb_codes, waves, pv_ao, pv_ah, pv_al, pv_ac, pv_amt, dts, sfc, zf, br, ndfeb_5m_all, csi, meta


def eval_timing_block(sub: pd.DataFrame, timings: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "total_rows": int(len(sub)),
        "total_waves": int(sub.groupby(["seg", "bd"]).ngroups) if len(sub) else 0,
        "unique_days": int(sub["bd"].nunique()) if len(sub) else 0,
        "timings": {},
    }
    if len(sub) == 0:
        return out
    for k in timings:
        col5 = f"e_{k}_d5"
        col1 = f"e_{k}_d1"
        col10 = f"e_{k}_d10"
        if col5 not in sub.columns:
            continue
        filled = sub[sub[col5].notna()].copy()
        fill_rate = float(len(filled) / len(sub) * 100.0) if len(sub) else 0.0
        if filled.empty:
            out["timings"][k] = {"fill_rate_pct": 0.0, "n_obs": 0}
            continue
        filled["diff_open_d1"] = filled[col1] - filled["e_open_d1"]
        filled["diff_open_d5"] = filled[col5] - filled["e_open_d5"]
        filled["diff_open_d10"] = filled[col10] - filled["e_open_d10"]
        filled["d5_net120"] = filled[col5] - COST_DEFAULT - filled["u_csi_d5"]
        filled["d5_net30"] = filled[col5] - 0.30 - filled["u_csi_d5"]
        filled["d5_net0"] = filled[col5] - filled["u_csi_d5"]
        filled["d10_net120"] = filled[col10] - COST_DEFAULT - filled["u_csi_d10"]
        entry: dict[str, Any] = {
            "fill_rate_pct": fill_rate,
            "d1_raw": cstats_split(filled, col1),
            "d5_raw": cstats_split(filled, col5),
            "d10_raw": cstats_split(filled, col10),
            "diff_vs_open_d1": cstats_split(filled, "diff_open_d1"),
            "diff_vs_open_d5": cstats_split(filled, "diff_open_d5"),
            "diff_vs_open_d10": cstats_split(filled, "diff_open_d10"),
            "d5_net_csi300_120bps": cstats_split(filled, "d5_net120"),
            "d5_net_csi300_30bps": cstats_split(filled, "d5_net30"),
            "d5_net_csi300_0bps": cstats_split(filled, "d5_net0"),
            "d10_net_csi300_120bps": cstats_split(filled, "d10_net120"),
        }
        # Portfolio-level cash=0 accounting (no cherry-picking unfilled rows; friction only on filled!)
        if k in ("0935_strong_ge0", "0935_strong_gt0", "0935_strong_ge05", "dip2_only", "dip3_only"):
            pf = sub.copy()
            is_fill = pf[col5].notna()
            pf["pf_d5"] = np.where(is_fill, pf[col5], 0.0)
            pf["pf_diff_open_d5"] = pf["pf_d5"] - pf["e_open_d5"]
            pf["pf_net120_d5"] = np.where(is_fill, pf[col5] - COST_DEFAULT, 0.0) - pf["u_csi_d5"]
            unfilled = pf[~is_fill]
            entry["portfolio_cash0_vs_open_d5"] = cstats_split(pf, "pf_diff_open_d5")
            entry["portfolio_cash0_net120_d5"] = cstats_split(pf, "pf_net120_d5")
            entry["missed_winner_audit"] = {
                "filled_open_d5_mean": float(filled["e_open_d5"].mean()) if len(filled) else None,
                "unfilled_open_d5_mean": float(unfilled["e_open_d5"].mean()) if len(unfilled) else None,
                "unfilled_n": int(len(unfilled)),
                "filled_minus_unfilled_open_d5": float(filled["e_open_d5"].mean() - unfilled["e_open_d5"].mean()) if (len(filled) and len(unfilled)) else None,
            }
        out["timings"][k] = entry
    return out


def run_section1_intraday_audit(waves: pd.DataFrame) -> dict[str, Any]:
    w5 = waves[waves["has_5m"] & waves["e_open_d5"].notna()].copy()
    core_timings = [
        "open", "0935_all", "0935_strong_ge0", "0935_strong_gt0", "0935_strong_ge05",
        "0945", "1000", "1030", "1430", "close1500",
        "dip2_only", "dip2_fb_1430", "dip2_fb_close",
        "dip3_only", "dip3_fb_1430", "dip3_fb_close",
        "vwap",
    ]
    headline_timings = ["open", "0935_all", "0935_strong_ge0", "0945", "1000", "1430", "close1500", "dip2_only", "dip2_fb_close", "dip3_only", "dip3_fb_close"]

    res: dict[str, Any] = {
        "coverage": {
            "total_wave_rows": int(len(waves)),
            "rows_with_5m": int(len(w5)),
            "pct_rows_with_5m": float(len(w5) / len(waves) * 100.0) if len(waves) else 0.0,
            "total_waves": int(w5.groupby(["seg", "bd"]).ngroups),
            "unique_days": int(w5["bd"].nunique()),
        },
        "overall": eval_timing_block(w5, core_timings),
        "by_gap_split": {
            "gap_ge_2pct": eval_timing_block(w5[w5["gap"] >= 2.0], core_timings),
            "gap_lt_2pct": eval_timing_block(w5[w5["gap"] < 2.0], core_timings),
        },
        "by_gap_fine_bins": {
            "lt_0": eval_timing_block(w5[w5["gap"] < 0.0], headline_timings),
            "0_to_2": eval_timing_block(w5[(w5["gap"] >= 0.0) & (w5["gap"] < 2.0)], headline_timings),
            "2_to_4": eval_timing_block(w5[(w5["gap"] >= 2.0) & (w5["gap"] < 4.0)], headline_timings),
            "ge_4": eval_timing_block(w5[w5["gap"] >= 4.0], headline_timings),
        },
        "by_segment": {},
        "by_segment_x_gap": {},
        "gap_freq_by_segment": {},
    }
    for seg in sorted(w5["seg"].unique()):
        sg = w5[w5["seg"] == seg]
        sh = ALL_SEGS_SHORT.get(seg, seg)
        res["by_segment"][sh] = eval_timing_block(sg, headline_timings)
        res["by_segment_x_gap"][sh] = {
            "gap_ge_2pct": eval_timing_block(sg[sg["gap"] >= 2.0], headline_timings),
            "gap_lt_2pct": eval_timing_block(sg[sg["gap"] < 2.0], headline_timings),
        }
        res["gap_freq_by_segment"][sh] = {
            "seg_zh": seg,
            "n_5m": int(len(sg)),
            "gap_ge_2_n": int((sg["gap"] >= 2.0).sum()),
            "gap_ge_2_pct": float((sg["gap"] >= 2.0).mean() * 100.0),
            "dip2_fill_rate_all": float(sg["hit_dip2"].mean() * 100.0),
            "dip2_fill_rate_hi_gap": float(sg.loc[sg["gap"] >= 2.0, "hit_dip2"].mean() * 100.0) if (sg["gap"] >= 2.0).any() else None,
            "dip3_fill_rate_all": float(sg["hit_dip3"].mean() * 100.0),
            "morning_crash_2pct_rate": float(sg["morning_crash_2pct"].mean() * 100.0),
        }
    return res


def compute_stock_daily_recovery(ao_s: pd.Series, ah_s: pd.Series, ac_s: pd.Series, dts: list[str], gap_min: float | None = None, loss_thr: float = 0.0) -> dict[str, Any]:
    ao = ao_s.to_numpy(float)
    ah = ah_s.to_numpy(float)
    ac = ac_s.to_numpy(float)
    n = len(dts)
    d1_list, d5_list, d10_list, rec5, rec10, touch10 = [], [], [], [], [], []
    for i in range(1, n - 9):
        if dts[i] < "2025-01-02":
            continue
        pc, o0, c0, c5, c10 = ac[i - 1], ao[i], ac[i], ac[i + 4], ac[i + 9]
        if not (np.isfinite(pc) and pc > 0 and np.isfinite(o0) and o0 > 0 and np.isfinite(c0) and np.isfinite(c5) and np.isfinite(c10)):
            continue
        gap = (o0 / pc - 1.0) * 100.0
        if gap_min is not None and gap < gap_min:
            continue
        d1 = (c0 / o0 - 1.0) * 100.0
        if d1 >= loss_thr:
            continue
        wh = ah[i + 1:i + 10]
        d1_list.append(d1)
        d5_list.append((c5 / o0 - 1.0) * 100.0)
        d10_list.append((c10 / o0 - 1.0) * 100.0)
        rec5.append(c5 >= o0)
        rec10.append(c10 >= o0)
        touch10.append(bool(np.nanmax(wh) >= o0) if np.isfinite(wh).any() else False)
    if not d1_list:
        return {"n_neg": 0, "rec_d5_pct": None, "rec_d10_pct": None, "touch_h10_pct": None, "d5_mean": None, "d10_mean": None}
    return {
        "n_neg": int(len(d1_list)),
        "d1_mean": float(np.mean(d1_list)),
        "rec_d5_pct": float(np.mean(rec5) * 100.0),
        "rec_d10_pct": float(np.mean(rec10) * 100.0),
        "touch_h10_pct": float(np.mean(touch10) * 100.0),
        "d5_mean": float(np.mean(d5_list)),
        "d5_med": float(np.median(d5_list)),
        "d10_mean": float(np.mean(d10_list)),
        "d10_med": float(np.median(d10_list)),
    }


def compute_5m_morning_crash_profile(df5: pd.DataFrame, prev_close_map: dict[str, float], d_1m: str, d_2m: str, d_6m: str, wave_bds: set[str]) -> dict[str, Any]:
    d = df5.sort_values(["date", "hhmm_int"])
    open_s = d.groupby("date")["open"].first()
    b0935 = d[d["hhmm_int"] == 935].set_index("date")["close"]
    b1000 = d[d["hhmm_int"] == 1000].set_index("date")["close"]
    b1500 = d.groupby("date")["close"].last()
    tbl = pd.DataFrame({"o": open_s, "c0935": b0935, "c1000": b1000, "c1500": b1500}).dropna(subset=["o", "c1000"])
    tbl = tbl[tbl["o"] > 0].copy()
    tbl["r0935"] = (tbl["c0935"] / tbl["o"] - 1.0) * 100.0
    tbl["r1000"] = (tbl["c1000"] / tbl["o"] - 1.0) * 100.0
    tbl["r1500"] = (tbl["c1500"] / tbl["o"] - 1.0) * 100.0
    # Strict daily gap using prior close from qfq? Raw open/prev_close could distort on ex-div, so use wave gap on wave_bds; approximate elsewhere via raw pct
    tbl["prev_c1500"] = tbl["c1500"].shift(1)
    tbl["gap_approx"] = (tbl["o"] / tbl["prev_c1500"] - 1.0) * 100.0
    # Keep only reasonable non-split gaps for the all-day gap>=2 bucket
    def summarize(s: pd.DataFrame) -> dict[str, Any]:
        if s.empty:
            return {"n_days": 0, "crash_1000_le_m2_pct": None, "crash_1000_le_m3_pct": None, "crash_0935_le_m2_pct": None, "mean_o_to_1000": None, "mean_o_to_1500": None}
        return {
            "n_days": int(len(s)),
            "crash_1000_le_m2_pct": float((s["r1000"] <= -2.0).mean() * 100.0),
            "crash_1000_le_m3_pct": float((s["r1000"] <= -3.0).mean() * 100.0),
            "crash_0935_le_m2_pct": float((s["r0935"].dropna() <= -2.0).mean() * 100.0) if s["r0935"].notna().any() else None,
            "mean_o_to_1000": float(s["r1000"].mean()),
            "med_o_to_1000": float(s["r1000"].median()),
            "mean_o_to_1500": float(s["r1500"].mean()),
        }
    return {
        "y2_all_days": summarize(tbl),
        "m6_days": summarize(tbl[tbl.index >= d_6m]),
        "m2_days": summarize(tbl[tbl.index >= d_2m]),
        "m1_days": summarize(tbl[tbl.index >= d_1m]),
        "y2_hi_gap_ge2_days": summarize(tbl[(tbl["gap_approx"] >= 2.0) & (tbl["gap_approx"] <= 21.0)]),
        "ndfeb_wave_days": summarize(tbl[tbl.index.isin(wave_bds)]),
    }


def run_section2_ndfeb_dossier(
    ndfeb_codes: list[str], waves: pd.DataFrame, pv_ao: pd.DataFrame, pv_ah: pd.DataFrame,
    pv_ac: pd.DataFrame, pv_amt: pd.DataFrame, dts: list[str], sfc: pd.DataFrame,
    zf: pd.DataFrame, br: pd.DataFrame, ndfeb_5m_all: dict[str, pd.DataFrame], csi: dict[str, tuple[float, float]]
) -> dict[str, Any]:
    # Align multi-horizon returns to latest common date in BOTH a_daily and CSI300
    common_dts = [d for d in dts if d in csi]
    as_of = common_dts[-1]
    ai = dts.index(as_of)
    idx_1m = max(0, ai - 20)
    idx_2m = max(0, ai - 40)
    idx_6m = max(0, ai - 120)
    dts_2y = [d for d in common_dts if d >= "2025-01-02"]
    d_2y0 = dts_2y[0]
    d_6m, d_2m, d_1m = dts[idx_6m], dts[idx_2m], dts[idx_1m]

    def csi_ret(d0: str, d1: str) -> float:
        c0 = csi.get(d0, (np.nan, np.nan))[1]
        c1 = csi.get(d1, (np.nan, np.nan))[1]
        return float((c1 / c0 - 1.0) * 100.0) if (np.isfinite(c0) and c0 > 0 and np.isfinite(c1)) else np.nan

    csi_h = {"2Y": csi_ret(d_2y0, as_of), "6M": csi_ret(d_6m, as_of), "2M": csi_ret(d_2m, as_of), "1M": csi_ret(d_1m, as_of)}
    # NdFeB 11-stock equal-weight benchmark returns for each horizon
    h_dates = {"2Y": d_2y0, "6M": d_6m, "2M": d_2m, "1M": d_1m}
    ew_h: dict[str, float] = {}
    for hk, d0 in h_dates.items():
        rs = []
        for c in ndfeb_codes:
            if c in pv_ac.columns and d0 in pv_ac.index and as_of in pv_ac.index:
                v0, v1 = pv_ac.at[d0, c], pv_ac.at[as_of, c]
                if np.isfinite(v0) and v0 > 0 and np.isfinite(v1):
                    rs.append((v1 / v0 - 1.0) * 100.0)
        ew_h[hk] = float(np.mean(rs)) if rs else np.nan

    sfc_last = sfc.groupby("code6").last()
    zf_pos = zf[zf["eod_indep_cnt"].fillna(0) > 0]
    lo60 = dts[max(0, ai - 59)]
    lo180 = (pd.Timestamp(as_of) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    z_dates = {c: sorted(g["trade_date"].unique().tolist()) for c, g in zf_pos.groupby("code6")}
    b_dates = {c: sorted(g["publish_date"].tolist()) for c, g in br.groupby("code")}

    def cnt_win(arr: list[str], lo: str, hi: str) -> int:
        return bisect.bisect_right(arr, hi) - bisect.bisect_left(arr, lo) if arr else 0

    nd_w = waves[waves["seg"] == NDFEB_SEG].copy()
    nd_w_bds = set(nd_w["bd"].unique())

    stocks_out = []
    for c in ndfeb_codes:
        gw = nd_w[nd_w["code"] == c].copy()
        sr = sfc_last.loc[c] if c in sfc_last.index else None
        nm = str(sr["name"]) if sr is not None else c
        # Horizon returns
        hz = {}
        for hk, d0 in h_dates.items():
            v0, v1 = pv_ac.at[d0, c], pv_ac.at[as_of, c]
            rr = float((v1 / v0 - 1.0) * 100.0) if (np.isfinite(v0) and v0 > 0 and np.isfinite(v1)) else np.nan
            win_c = pv_ac.loc[d0:as_of, c].dropna()
            mdd = float((win_c / win_c.cummax() - 1.0).min() * 100.0) if len(win_c) else np.nan
            amt_yi = float(pv_amt.loc[d0:as_of, c].mean() / 1e8) if (c in pv_amt.columns and len(win_c)) else np.nan
            hz[hk] = {
                "start_date": d0, "end_date": as_of, "raw_ret_pct": rr,
                "ex_ndfeb_ew_pct": rr - ew_h[hk] if np.isfinite(rr) and np.isfinite(ew_h[hk]) else None,
                "ex_csi300_pct": rr - csi_h[hk] if np.isfinite(rr) and np.isfinite(csi_h[hk]) else None,
                "max_dd_pct": mdd, "avg_amt_yi": amt_yi,
            }
        # Wave 2Y performance
        gw_hi = gw[gw["gap"] >= 2.0]
        gw_lo = gw[gw["gap"] < 2.0]
        gw_25 = gw[gw["yr"] == "2025"]
        gw_26 = gw[gw["yr"] == "2026"]
        # Exit lines strictly on uncensored full_20d_win waves
        gw_e = gw[gw["full_20d_win"]].copy()
        exits = {}
        best_rule, best_val = None, -1e9
        for rk, lbl in (("ma5_1d", "MA5_1d"), ("ma5_2d", "MA5_2d"), ("ma10_1d", "MA10_1d"), ("ma10_2d", "MA10_2d")):
            s = gw_e[f"u_{rk}"].dropna()
            sn = gw_e[f"u_{rk}_net120"].dropna()
            hd = gw_e[f"u_{rk}_hd"].dropna()
            mu_n = float(sn.mean()) if len(sn) else np.nan
            exits[lbl] = {
                "n_waves": int(len(s)),
                "mean_ret": float(s.mean()) if len(s) else None,
                "med_ret": float(s.median()) if len(s) else None,
                "net_csi300_120bps": mu_n if np.isfinite(mu_n) else None,
                "win_pct": float((s > 0).mean() * 100.0) if len(s) else None,
                "avg_hold_days": float(hd.mean()) if len(hd) else None,
                "y2025_mean": float(gw_e.loc[gw_e["yr"] == "2025", f"u_{rk}"].mean()) if len(gw_e[gw_e["yr"] == "2025"]) else None,
                "y2026_mean": float(gw_e.loc[gw_e["yr"] == "2026", f"u_{rk}"].mean()) if len(gw_e[gw_e["yr"] == "2026"]) else None,
            }
            if np.isfinite(mu_n) and mu_n > best_val:
                best_val = mu_n
                best_rule = lbl
        # Day-1 loss recovery (both all 2Y days AND wave days!)
        rec_wave_neg = gw[gw["u_d1"] < 0]
        wave_rec = {
            "n_neg": int(len(rec_wave_neg)),
            "rec_d5_pct": float((rec_wave_neg["u_d5"] >= 0).mean() * 100.0) if len(rec_wave_neg) else None,
            "rec_d10_pct": float((rec_wave_neg["u_d10"] >= 0).mean() * 100.0) if len(rec_wave_neg) else None,
            "touch_h10_pct": float(rec_wave_neg["touch_h10_ge_o1"].dropna().mean() * 100.0) if rec_wave_neg["touch_h10_ge_o1"].notna().any() else None,
            "d5_mean_after_d1_neg": float(rec_wave_neg["u_d5"].mean()) if len(rec_wave_neg) else None,
            "d10_mean_after_d1_neg": float(rec_wave_neg["u_d10"].mean()) if len(rec_wave_neg) else None,
        }
        all_rec = compute_stock_daily_recovery(pv_ao[c], pv_ah[c], pv_ac[c], dts, gap_min=None, loss_thr=0.0)
        hi_rec = compute_stock_daily_recovery(pv_ao[c], pv_ah[c], pv_ac[c], dts, gap_min=2.0, loss_thr=0.0)
        # 5m crash profile
        if c in ndfeb_5m_all:
            crash = compute_5m_morning_crash_profile(ndfeb_5m_all[c], {}, d_1m, d_2m, d_6m, nd_w_bds)
            has_5m = True
        else:
            crash = {"note": "missing_5m_shard_in_cn_5m_2y_warehouse"}
            has_5m = False
        stocks_out.append({
            "code": c, "name": nm, "is20": c.startswith(("30", "68")),
            "has_5m_shard": has_5m,
            "latest_fmcap_yi": float(sr["real_free_mcap_yi"]) if (sr is not None and pd.notna(sr["real_free_mcap_yi"])) else None,
            "wave_med_fmcap_yi": float(gw["fmcap"].median()) if len(gw) else None,
            "latest_amt20_yi": float(sr["amt_20d_mean"]) if (sr is not None and pd.notna(sr["amt_20d_mean"])) else None,
            "latest_fhold_pct": float(sr["fund_hold_pct_float"]) if (sr is not None and pd.notna(sr["fund_hold_pct_float"])) else None,
            "listed_days_latest": int(sr["listed_days"]) if (sr is not None and pd.notna(sr["listed_days"])) else None,
            "zd60_latest": cnt_win(z_dates.get(c, []), lo60, as_of),
            "br120_latest": cnt_win(b_dates.get(c, []), lo180, as_of),
            "horizons": hz,
            "wave_2y": {
                "n_waves": int(len(gw)),
                "d1_mean": float(gw["u_d1"].mean()), "d1_med": float(gw["u_d1"].median()),
                "d5_mean": float(gw["u_d5"].mean()), "d5_med": float(gw["u_d5"].median()),
                "d10_mean": float(gw["u_d10"].mean()), "d10_med": float(gw["u_d10"].median()),
                "d20_uncensored_n": int(gw["u_d20"].notna().sum()),
                "d20_uncensored_mean": float(gw["u_d20"].dropna().mean()) if gw["u_d20"].notna().any() else None,
                "d5_ex_pool": cstats_from_series(gw["u_d5_ex_pool"], gw["bd"]),
                "d10_ex_pool": cstats_from_series(gw["u_d10_ex_pool"], gw["bd"]),
                "d5_net_csi300_120bps": cstats_from_series(gw["u_d5_net120"], gw["bd"]),
                "d10_net_csi300_120bps": cstats_from_series(gw["u_d10_net120"], gw["bd"]),
                "win_pool_d5_pct": float((gw["u_d5_ex_pool"] > 0).mean() * 100.0),
                "win_pool_d10_pct": float((gw["u_d10_ex_pool"] > 0).mean() * 100.0),
                "y2025_d5_ex": float(gw_25["u_d5_ex_pool"].mean()) if len(gw_25) else None,
                "y2026_d5_ex": float(gw_26["u_d5_ex_pool"].mean()) if len(gw_26) else None,
                "y2025_d10_ex": float(gw_25["u_d10_ex_pool"].mean()) if len(gw_25) else None,
                "y2026_d10_ex": float(gw_26["u_d10_ex_pool"].mean()) if len(gw_26) else None,
                "hi_gap_n": int(len(gw_hi)),
                "hi_gap_d1_mean": float(gw_hi["u_d1"].mean()) if len(gw_hi) else None,
                "hi_gap_d5_mean": float(gw_hi["u_d5"].mean()) if len(gw_hi) else None,
                "lo_gap_n": int(len(gw_lo)),
                "lo_gap_d1_mean": float(gw_lo["u_d1"].mean()) if len(gw_lo) else None,
                "lo_gap_d5_mean": float(gw_lo["u_d5"].mean()) if len(gw_lo) else None,
            },
            "morning_crash_5m": crash,
            "day1_loss_recovery": {
                "all_2y_days_d1_lt_0": all_rec,
                "all_2y_hi_gap_ge2_d1_lt_0": hi_rec,
                "ndfeb_wave_days_d1_lt_0": wave_rec,
            },
            "exit_lines_uncensored": exits,
            "best_exit_line_by_net120": best_rule,
        })

    # Pooled NdFeB exit line comparison (strictly uncensored full_20d_win) + all-6-segment exit comparison
    nd_e = nd_w[nd_w["full_20d_win"]].copy()
    nd_exit_pooled = {}
    for rk, lbl in (("ma5_1d", "MA5_1d"), ("ma5_2d", "MA5_2d"), ("ma10_1d", "MA10_1d"), ("ma10_2d", "MA10_2d")):
        nd_exit_pooled[lbl] = {
            "raw": cstats_split(nd_e, f"u_{rk}"),
            "net_csi300_120bps": cstats_split(nd_e, f"u_{rk}_net120"),
            "avg_hold_days": float(nd_e[f"u_{rk}_hd"].mean()),
        }
    for nm_p, ca, cb in [
        ("MA5_2d_minus_MA5_1d", "u_ma5_2d_net120", "u_ma5_1d_net120"),
        ("MA10_2d_minus_MA5_1d", "u_ma10_2d_net120", "u_ma5_1d_net120"),
        ("MA10_2d_minus_MA5_2d", "u_ma10_2d_net120", "u_ma5_2d_net120"),
        ("MA10_1d_minus_MA5_1d", "u_ma10_1d_net120", "u_ma5_1d_net120"),
        ("MA5_2d_minus_fixed_D5", "u_ma5_2d_net120", "u_d5_net120"),
        ("MA10_2d_minus_fixed_D10", "u_ma10_2d_net120", "u_d10_net120"),
    ]:
        nd_exit_pooled[nm_p] = cstats_from_series(nd_e[ca] - nd_e[cb], nd_e["bd"])

    all_e = waves[waves["full_20d_win"]].copy()
    all_seg_exits = {}
    for seg in sorted(all_e["seg"].unique()):
        sg = all_e[all_e["seg"] == seg]
        sh = ALL_SEGS_SHORT.get(seg, seg)
        all_seg_exits[sh] = {
            lbl: {
                "net120_mean": float(sg[f"u_{rk}_net120"].mean()),
                "raw_mean": float(sg[f"u_{rk}"].mean()),
                "avg_hold_days": float(sg[f"u_{rk}_hd"].mean()),
                "y2025_net120": float(sg.loc[sg["yr"] == "2025", f"u_{rk}_net120"].mean()) if len(sg[sg["yr"] == "2025"]) else None,
                "y2026_net120": float(sg.loc[sg["yr"] == "2026", f"u_{rk}_net120"].mean()) if len(sg[sg["yr"] == "2026"]) else None,
            }
            for rk, lbl in (("ma5_1d", "MA5_1d"), ("ma5_2d", "MA5_2d"), ("ma10_1d", "MA10_1d"), ("ma10_2d", "MA10_2d"))
        }

    stocks_out.sort(key=lambda x: -(x["wave_2y"]["d10_ex_pool"]["mean"] or -999))
    return {
        "as_of_common_date": as_of,
        "horizon_dates": h_dates,
        "csi300_horizons_pct": csi_h,
        "ndfeb_ew_horizons_pct": ew_h,
        "stocks": stocks_out,
        "ndfeb_exit_lines_pooled": nd_exit_pooled,
        "all_segments_exit_lines_comparison": all_seg_exits,
    }


def spearman_wave_ic(df: pd.DataFrame, feat: str, target: str) -> dict[str, Any]:
    rows = []
    for (seg, bd), g in df.groupby(["seg", "bd"]):
        sub = g[[feat, target]].dropna()
        if len(sub) < 4 or sub[feat].nunique() < 2 or sub[target].nunique() < 2:
            continue
        r1 = sub[feat].rank(method="average")
        r2 = sub[target].rank(method="average")
        ic = float(r1.corr(r2))
        if np.isfinite(ic):
            rows.append({"seg": seg, "bd": bd, "yr": bd[:4], "ic": ic})
    if not rows:
        return {"all": {"n_waves": 0}, "y2025": {"n_waves": 0}, "y2026": {"n_waves": 0}, "sign_flip": None}
    rdf = pd.DataFrame(rows)
    st = cstats_split(rdf, "ic")
    m25 = st["y2025"]["mean"]
    m26 = st["y2026"]["mean"]
    flip = bool(m25 is not None and m26 is not None and (m25 * m26 < 0))
    return {"all": st["all"], "y2025": st["y2025"], "y2026": st["y2026"], "sign_flip": flip}


def eval_picker_wave_df(wdf: pd.DataFrame, name: str, rules_desc: list[str], wf_note: str, entry_type: str) -> dict[str, Any]:
    """wdf has 1 row per evaluated wave (seg, bd, yr) with cols: active, n_pick, p_d5, p_d10, p_ma5_2d, p_ma10_2d,
    pool_d5, pool_d10, pool_ma5_2d, pool_ma10_2d, csi_d5, csi_d10, csi_ma5_2d, csi_ma10_2d."""
    active = wdf[wdf["active"]].copy()
    horizons: dict[str, Any] = {}
    for hk, c_p, c_pool, c_csi in [
        ("D5", "p_d5", "pool_d5", "csi_d5"),
        ("D10", "p_d10", "pool_d10", "csi_d10"),
        ("MA5_2d", "p_ma5_2d", "pool_ma5_2d", "csi_ma5_2d"),
        ("MA10_2d", "p_ma10_2d", "pool_ma10_2d", "csi_ma10_2d"),
    ]:
        a = active.dropna(subset=[c_p, c_pool, c_csi]).copy()
        a["raw"] = a[c_p]
        a["alpha_pool"] = a[c_p] - a[c_pool]
        a["net_csi_120"] = a[c_p] - COST_DEFAULT - a[c_csi]
        a["net_csi_30"] = a[c_p] - 0.30 - a[c_csi]
        a["net_csi_0"] = a[c_p] - a[c_csi]
        # Cash=0 portfolio accounting across all eligible waves (untriggered waves = 0% return, 0 friction, still vs CSI300 opp cost)
        all_h = wdf.dropna(subset=[c_pool, c_csi]).copy()
        all_h["pf_ret"] = np.where(all_h["active"] & all_h[c_p].notna(), all_h[c_p], 0.0)
        all_h["pf_net120"] = np.where(all_h["active"] & all_h[c_p].notna(), all_h[c_p] - COST_DEFAULT, 0.0) - all_h[c_csi]
        all_h["pf_alpha_pool"] = all_h["pf_ret"] - all_h[c_pool]
        net120_s = cstats_split(a, "net_csi_120")
        alpha_s = cstats_split(a, "alpha_pool")
        t_n25, t_n26 = net120_s["y2025"]["clustered_t"], net120_s["y2026"]["clustered_t"]
        t_a25, t_a26 = alpha_s["y2025"]["clustered_t"], alpha_s["y2026"]["clustered_t"]
        horizons[hk] = {
            "active_waves": int(len(a)),
            "active_waves_2025": int((a["yr"] == "2025").sum()),
            "active_waves_2026": int((a["yr"] == "2026").sum()),
            "avg_picks": float(a["n_pick"].mean()) if len(a) else 0.0,
            "raw": cstats_split(a, "raw"),
            "alpha_vs_pool_ew": alpha_s,
            "net_csi300_120bps": net120_s,
            "net_csi300_30bps": cstats_split(a, "net_csi_30"),
            "net_csi300_0bps": cstats_split(a, "net_csi_0"),
            "all_eligible_cash0_net120": cstats_split(all_h, "pf_net120"),
            "all_eligible_cash0_alpha_pool": cstats_split(all_h, "pf_alpha_pool"),
            "gates": {
                "pass_net_csi_120_both_yr_t15": bool(t_n25 is not None and t_n26 is not None and t_n25 >= 1.5 and t_n26 >= 1.5),
                "pass_alpha_pool_both_yr_t15": bool(t_a25 is not None and t_a26 is not None and t_a25 >= 1.5 and t_a26 >= 1.5),
                "pass_both_net_and_alpha_t15": bool(
                    t_n25 is not None and t_n26 is not None and t_n25 >= 1.5 and t_n26 >= 1.5
                    and t_a25 is not None and t_a26 is not None and t_a25 >= 1.5 and t_a26 >= 1.5
                ),
            },
        }
    return {
        "name": name,
        "rules": rules_desc,
        "walk_forward_type": wf_note,
        "entry_type": entry_type,
        "eligible_waves": int(len(wdf)),
        "active_waves": int(len(active)),
        "skip_rate_pct": float((1.0 - len(active) / len(wdf)) * 100.0) if len(wdf) else None,
        "horizons": horizons,
    }


def build_picker_rows(waves: pd.DataFrame, picker_fn, pool_subset_mask=None, use_0935_entry: bool = False) -> pd.DataFrame:
    rows = []
    for (seg, bd), g in waves.groupby(["seg", "bd"], sort=True):
        yr = str(bd)[:4]
        pool_g = g[pool_subset_mask.loc[g.index]] if pool_subset_mask is not None else g
        if pool_g.empty:
            continue
        pref = "e_0935_all" if use_0935_entry else "u"
        if use_0935_entry:
            pool_d5 = pool_g["e_0935_all_d5"].mean()
            pool_d10 = pool_g["e_0935_all_d10"].mean()
            pool_m5 = pool_g["e_0935_all_ma5_2d"].mean()
            pool_m10 = pool_g["e_0935_all_ma10_2d"].mean()
        else:
            pool_d5 = pool_g["u_d5"].mean()
            pool_d10 = pool_g["u_d10"].mean()
            pool_m5 = pool_g["u_ma5_2d"].mean()
            pool_m10 = pool_g["u_ma10_2d"].mean()
        csi_d5 = g["u_csi_d5"].mean()
        csi_d10 = g["u_csi_d10"].mean()
        # For MA exits, use mean csi over full_20d_win wave pool if available
        f20 = g["full_20d_win"].all()
        csi_m5 = g["u_ma5_2d_csi"].mean() if f20 else np.nan
        csi_m10 = g["u_ma10_2d_csi"].mean() if f20 else np.nan

        picks = picker_fn(seg, bd, yr, g)
        if picks is None or len(picks) == 0:
            rows.append({
                "seg": seg, "bd": bd, "yr": yr, "active": False, "n_pick": 0,
                "p_d5": np.nan, "p_d10": np.nan, "p_ma5_2d": np.nan, "p_ma10_2d": np.nan,
                "pool_d5": pool_d5, "pool_d10": pool_d10, "pool_ma5_2d": pool_m5, "pool_ma10_2d": pool_m10,
                "csi_d5": csi_d5, "csi_d10": csi_d10, "csi_ma5_2d": csi_m5, "csi_ma10_2d": csi_m10,
            })
        else:
            if use_0935_entry:
                pd5 = picks["e_0935_all_d5"].mean()
                pd10 = picks["e_0935_all_d10"].mean()
                pm5 = picks["e_0935_all_ma5_2d"].mean() if f20 else np.nan
                pm10 = picks["e_0935_all_ma10_2d"].mean() if f20 else np.nan
            else:
                pd5 = picks["u_d5"].mean()
                pd10 = picks["u_d10"].mean()
                pm5 = picks["u_ma5_2d"].mean() if f20 else np.nan
                pm10 = picks["u_ma10_2d"].mean() if f20 else np.nan
            p_cm5 = picks["u_ma5_2d_csi"].mean() if (f20 and not use_0935_entry) else csi_m5
            p_cm10 = picks["u_ma10_2d_csi"].mean() if (f20 and not use_0935_entry) else csi_m10
            rows.append({
                "seg": seg, "bd": bd, "yr": yr, "active": True, "n_pick": int(len(picks)),
                "p_d5": pd5, "p_d10": pd10, "p_ma5_2d": pm5, "p_ma10_2d": pm10,
                "pool_d5": pool_d5, "pool_d10": pool_d10, "pool_ma5_2d": pool_m5, "pool_ma10_2d": pool_m10,
                "csi_d5": csi_d5, "csi_d10": csi_d10, "csi_ma5_2d": p_cm5, "csi_ma10_2d": p_cm10,
            })
    return pd.DataFrame(rows)


def run_section3_walkforward_oos(waves: pd.DataFrame) -> dict[str, Any]:
    # 1. Baseline Pool EW (all 90 waves) & 6-segment 2025 vs 2026 breakdown
    w_eq = waves.groupby(["seg", "bd", "yr"], as_index=False).agg({
        "u_d1": "mean", "u_d5": "mean", "u_d10": "mean", "u_d20": "mean",
        "u_csi_d1": "mean", "u_csi_d5": "mean", "u_csi_d10": "mean", "u_csi_d20": "mean",
        "u_ma5_2d": "mean", "u_ma5_2d_csi": "mean", "u_ma10_2d": "mean", "u_ma10_2d_csi": "mean",
    })
    for h in (1, 5, 10, 20):
        w_eq[f"d{h}_net120"] = w_eq[f"u_d{h}"] - COST_DEFAULT - w_eq[f"u_csi_d{h}"]
        w_eq[f"d{h}_net30"] = w_eq[f"u_d{h}"] - 0.30 - w_eq[f"u_csi_d{h}"]
        w_eq[f"d{h}_net0"] = w_eq[f"u_d{h}"] - w_eq[f"u_csi_d{h}"]
    w_eq["ma5_2d_net120"] = w_eq["u_ma5_2d"] - COST_DEFAULT - w_eq["u_ma5_2d_csi"]
    w_eq["ma10_2d_net120"] = w_eq["u_ma10_2d"] - COST_DEFAULT - w_eq["u_ma10_2d_csi"]

    baseline = {
        "d1_raw": cstats_split(w_eq, "u_d1"),
        "d5_raw": cstats_split(w_eq, "u_d5"),
        "d5_net120": cstats_split(w_eq, "d5_net120"),
        "d5_net30": cstats_split(w_eq, "d5_net30"),
        "d5_net0": cstats_split(w_eq, "d5_net0"),
        "d10_raw": cstats_split(w_eq, "u_d10"),
        "d10_net120": cstats_split(w_eq, "d10_net120"),
        "d10_net30": cstats_split(w_eq, "d10_net30"),
        "d10_net0": cstats_split(w_eq, "d10_net0"),
        "d20_uncensored_net120": cstats_split(w_eq, "d20_net120"),
        "ma5_2d_net120": cstats_split(w_eq, "ma5_2d_net120"),
        "ma10_2d_net120": cstats_split(w_eq, "ma10_2d_net120"),
    }

    seg_summary = {}
    seg_25_rank = []
    for seg, sg in w_eq.groupby("seg"):
        sh = ALL_SEGS_SHORT.get(seg, seg)
        st5 = cstats_split(sg, "d5_net120")
        st10 = cstats_split(sg, "d10_net120")
        seg_summary[sh] = {"seg_zh": seg, "d5_net120": st5, "d10_net120": st10, "d5_raw": cstats_split(sg, "u_d5"), "d10_raw": cstats_split(sg, "u_d10")}
        seg_25_rank.append((seg, sh, st10["y2025"]["mean"] or -999.0))
    seg_25_rank.sort(key=lambda x: -x[2])
    wf_top2_segs = [x[0] for x in seg_25_rank[:2]]

    # 2. Single-factor walk-forward Rank-IC (2025 vs 2026)
    feats = ["r20", "r40_pit", "r60", "r120", "fmcap", "amt20", "fhold", "zd60", "br120", "gap", "t0_ret", "vr5", "is20"]
    factor_ic = {
        f: {
            "vs_d5_ex_pool": spearman_wave_ic(waves, f, "u_d5_ex_pool"),
            "vs_d10_ex_pool": spearman_wave_ic(waves, f, "u_d10_ex_pool"),
        }
        for f in feats
    }

    # Precompute within-wave percentile rank of (r20 + r60) strictly <= td
    w = waves.copy()
    w["r20_rk"] = w.groupby(["seg", "bd"])["r20"].rank(pct=True)
    w["r60_rk"] = w.groupby(["seg", "bd"])["r60"].rank(pct=True)
    w["mom12_score"] = 0.5 * w["r20_rk"].fillna(0.5) + 0.5 * w["r60_rk"].fillna(0.5)
    w["is20_int"] = w["is20"].astype(int)

    # 3. Define 5 clean pre-registered candidate Top-3 pickers (<=3 rules each, zero grid search!)
    def p1_fn(seg, bd, yr, g):
        sub = g[g["has_5m"] & ~((g["fmcap"] >= 80.0) & (g["gap"] >= 2.0)) & (g["c_0935_ge_open"].fillna(False).astype(bool))]
        return sub.sort_values("mom12_score", ascending=False).head(3) if len(sub) else None

    def p2_fn(seg, bd, yr, g):
        sub = g[(g["gap"] < 2.0) & (g["fmcap"] < 80.0)]
        return sub.sort_values(["is20_int", "gap"], ascending=[False, True]).head(3) if len(sub) else None

    def p3_wf_fn(seg, bd, yr, g):
        if seg not in wf_top2_segs:
            return None
        sub = g[g["gap"] < 2.0].dropna(subset=["r60"])
        return sub.sort_values("r60", ascending=False).head(3) if len(sub) else None

    def p4_fn(seg, bd, yr, g):
        sub = g[(g["r120"] >= 0.0) & (g["gap"] < 2.0)].dropna(subset=["vr5"])
        return sub.sort_values("vr5", ascending=False).head(3) if len(sub) else None

    def p5_fn(seg, bd, yr, g):
        sub = g[(g["gap"] < 3.0) & (g["t0_ret"] < 9.5)]
        return sub.sort_values("mom12_score", ascending=False).head(3) if len(sub) else None

    # Ablations & descriptive non-WF references (clearly labeled!)
    def p1_no0935_fn(seg, bd, yr, g):
        sub = g[~((g["fmcap"] >= 80.0) & (g["gap"] >= 2.0))]
        return sub.sort_values("mom12_score", ascending=False).head(3) if len(sub) else None

    def ref_tungsten_fn(seg, bd, yr, g):
        if seg != TUNGSTEN_SEG:
            return None
        sub = g[g["gap"] < 2.0].dropna(subset=["r60"])
        return sub.sort_values("r60", ascending=False).head(3) if len(sub) else None

    def ref_ndfeb_fn(seg, bd, yr, g):
        if seg != NDFEB_SEG:
            return None
        sub = g[g["gap"] < 2.0].dropna(subset=["r60"])
        return sub.sort_values("r60", ascending=False).head(3) if len(sub) else None

    mask_5m = w["has_5m"]
    candidates = {
        "P1_mom_nobigcap_hi_0935": eval_picker_wave_df(
            build_picker_rows(w, p1_fn, pool_subset_mask=mask_5m, use_0935_entry=True),
            "P1_mom_nobigcap_hi_0935",
            ["R1: exclude (fmcap>=80yi & gap>=2%)", "R2: 09:35 close >= 09:30 open (5m subset, enter @09:35)", "R3: Top-3 by 0.5*rank(r20)+0.5*rank(r60)"],
            "PRE_REGISTERED_FROZEN_RULES_5M_SUBSET", "09:35_close",
        ),
        "P2_20cm_midcap_lowgap": eval_picker_wave_df(
            build_picker_rows(w, p2_fn),
            "P2_20cm_midcap_lowgap",
            ["R1: gap < 2.0%", "R2: fmcap < 80yi", "R3: Top-3 prioritize 20cm (30/68), tie-break lowest gap"],
            "PRE_REGISTERED_FROZEN_RULES_FULL_43", "09:30_open",
        ),
        "P3_wf_top2seg_lowgap_r60": eval_picker_wave_df(
            build_picker_rows(w, p3_wf_fn),
            "P3_wf_top2seg_lowgap_r60",
            [f"R1: WF Top-2 segments from 2025 Train D10 net120 ({[ALL_SEGS_SHORT[s] for s in wf_top2_segs]})", "R2: gap < 2.0%", "R3: Top-3 by r60 descending"],
            "STRICT_WALK_FORWARD_2025_TO_2026", "09:30_open",
        ),
        "P4_clean6m_lowgap_vr5": eval_picker_wave_df(
            build_picker_rows(w, p4_fn),
            "P4_clean6m_lowgap_vr5",
            ["R1: r120 >= 0% (no 6M overhang)", "R2: gap < 2.0%", "R3: Top-3 by 5d volume surge vr5"],
            "PRE_REGISTERED_FROZEN_RULES_FULL_43", "09:30_open",
        ),
        "P5_pure_1_2m_mom_gapcap": eval_picker_wave_df(
            build_picker_rows(w, p5_fn),
            "P5_pure_1_2m_mom_gapcap",
            ["R1: gap < 3.0%", "R2: t0_ret < 9.5% (skip T0 limit-up)", "R3: Top-3 by 0.5*rank(r20)+0.5*rank(r60)"],
            "PRE_REGISTERED_FROZEN_RULES_FULL_43", "09:30_open",
        ),
    }
    diagnostics = {
        "D1_P1_without_0935_full43": eval_picker_wave_df(
            build_picker_rows(w, p1_no0935_fn),
            "D1_P1_without_0935_full43",
            ["R1: exclude (fmcap>=80yi & gap>=2%)", "R2: Top-3 by 0.5*rank(r20)+0.5*rank(r60) @09:30 open"],
            "ABLATION_DIAGNOSTIC", "09:30_open",
        ),
        "REF_tungsten_only_lowgap_r60": eval_picker_wave_df(
            build_picker_rows(w, ref_tungsten_fn),
            "REF_tungsten_only_lowgap_r60",
            ["Tungsten segment only", "gap < 2.0%", "Top-3 by r60"],
            "NON_WF_SEGMENT_REFERENCE", "09:30_open",
        ),
        "REF_ndfeb_only_lowgap_r60": eval_picker_wave_df(
            build_picker_rows(w, ref_ndfeb_fn),
            "REF_ndfeb_only_lowgap_r60",
            ["NdFeB segment only", "gap < 2.0%", "Top-3 by r60"],
            "NON_WF_SEGMENT_REFERENCE", "09:30_open",
        ),
    }

    # Check strict deployment gate across P1..P5
    primary_passed_alpha = []
    primary_passed_net_csi = []
    primary_passed_both = []
    for k, v in candidates.items():
        for hk in ("D5", "D10", "MA5_2d", "MA10_2d"):
            gt = v["horizons"][hk]["gates"]
            if gt["pass_alpha_pool_both_yr_t15"]:
                primary_passed_alpha.append(f"{k}:{hk}")
            if gt["pass_net_csi_120_both_yr_t15"]:
                primary_passed_net_csi.append(f"{k}:{hk}")
            if gt["pass_both_net_and_alpha_t15"]:
                primary_passed_both.append(f"{k}:{hk}")

    # Blind 2025 Train #1 picker -> untouched 2026 OOS report
    def best_in_2025(hk: str, metric: str) -> dict[str, Any]:
        best_k, best_t = None, -1e9
        for k, v in candidates.items():
            t25 = v["horizons"][hk][metric]["y2025"]["clustered_t"]
            if t25 is not None and t25 > best_t:
                best_t = t25
                best_k = k
        if best_k is None:
            return {"winner": None}
        hv = candidates[best_k]["horizons"][hk][metric]
        return {"winner_2025": best_k, "y2025": hv["y2025"], "y2026_oos": hv["y2026"]}

    verdict_code = "PASS" if primary_passed_both else "FAIL - DO NOT DEPLOY PLUGIN"
    return {
        "baseline_pool_ew_90waves": baseline,
        "wf_top2_segments_selected_by_2025_d10_net120": [
            {"seg": s, "short": ALL_SEGS_SHORT[s], "y2025_d10_net120_mean": m}
            for s, _, m in seg_25_rank[:2]
        ],
        "segment_2025_vs_2026": seg_summary,
        "single_factor_rank_ic_wf": factor_ic,
        "candidates_top3": candidates,
        "diagnostics_and_references": diagnostics,
        "blind_2025_winner_to_2026_oos": {
            "D5_alpha_pool": best_in_2025("D5", "alpha_vs_pool_ew"),
            "D5_net_csi120": best_in_2025("D5", "net_csi300_120bps"),
            "D10_alpha_pool": best_in_2025("D10", "alpha_vs_pool_ew"),
            "D10_net_csi120": best_in_2025("D10", "net_csi300_120bps"),
        },
        "plugin_feasibility_verdict": {
            "verdict": verdict_code,
            "strict_gate_definition": "Both 2025 and 2026 date-clustered t >= 1.5 on BOTH net excess vs CSI300 (120bps RT) AND stock-picker alpha vs segment EW pool",
            "passed_alpha_both_yr_t15": primary_passed_alpha,
            "passed_net_csi120_both_yr_t15": primary_passed_net_csi,
            "passed_both_net_and_alpha_t15": primary_passed_both,
        },
    }


def get_c1_ssot_overlap(seg_to_codes: dict[str, list[str]]) -> dict[str, Any]:
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].fillna(False).astype(bool)
    re_segs = set(seg_to_codes.keys())
    sub = ssot[ssot["l3_name_1"].isin(re_segs)]
    b = sub[sub["c1_buy"]]
    return {
        "total_c1_rows_in_ssot": int(len(ssot)),
        "re_l3_name1_triggers": int(len(sub)),
        "re_c1_buy_true": int(len(b)),
        "re_c1_buy_dates": sorted(b["buy_date"].astype(str).str[:10].tolist()),
        "re_c1_buy_by_seg": b["l3_name_1"].value_counts().to_dict(),
    }


def fmt(v: float | None, p: str = "+.2f") -> str:
    return "  N/A" if v is None else format(v, p)


def print_summary(rep: dict[str, Any]) -> None:
    m = rep["meta"]
    print(f"=== W7 META: {m['total_waves_seg_bd']} waves | {m['unique_buy_dates']} unique bd ({m['unique_buy_dates_2025']} in 2025, {m['unique_buy_dates_2026']} in 2026) | 5m: {m['wave_rows_with_5m']}/{m['total_wave_rows']} rows ({m['codes_with_5m']}/{m['total_pool_stocks']} stocks) ===")
    print(f"  o5 vs daily_open max diff: {m['o5_vs_daily_open_max_diff_pct']:.4f}% | full_20d_waves: {m['full_20d_waves_count']} | missing 5m: {m['codes_missing_5m']}")

    print("\n=== SEC 1: 5m INTRADAY ENTRY AUDIT (diff vs 09:30 Open D5, clustered by unique bd) ===")
    s1 = rep["section1_intraday_audit"]
    for bnm, blk in [("OVERALL", s1["overall"]), ("GAP >= +2%", s1["by_gap_split"]["gap_ge_2pct"]), ("GAP < +2%", s1["by_gap_split"]["gap_lt_2pct"])]:
        print(f"  -- {bnm} (rows={blk['total_rows']}, waves={blk['total_waves']}, days={blk['unique_days']}) --")
        for k in ("open", "0935_all", "0935_strong_ge0", "0945", "1000", "1430", "close1500", "dip2_only", "dip2_fb_close", "dip3_only", "dip3_fb_close", "vwap"):
            t = blk["timings"].get(k)
            if not t or t.get("n_obs") == 0:
                continue
            d5 = t["d5_raw"]["all"]
            df5 = t["diff_vs_open_d5"]["all"]
            n5 = t["d5_net_csi300_120bps"]["all"]
            d25 = t["diff_vs_open_d5"]["y2025"]["mean"]
            d26 = t["diff_vs_open_d5"]["y2026"]["mean"]
            pf_s = ""
            if "portfolio_cash0_vs_open_d5" in t:
                pa = t["portfolio_cash0_vs_open_d5"]["all"]
                pf_s = f" | cash0_vs_open={fmt(pa['mean'])}%(t={fmt(pa['clustered_t'])})"
            print(f"    {k:16} fill={t['fill_rate_pct']:5.1f}% n={d5['n_obs']:3d}/{d5['n_days']:2d}d | D5={fmt(d5['mean'])}%(med {fmt(d5['median'])}) net120={fmt(n5['mean'])}(t={fmt(n5['clustered_t'])}) | vsOpen={fmt(df5['mean'])}(med {fmt(df5['median'])},t={fmt(df5['clustered_t'])}) [25:{fmt(d25)} 26:{fmt(d26)}]{pf_s}")

    print("\n  -- BY SEGMENT (diff vs 09:30 Open D5 & fill rate of dip2) --")
    for sh, blk in s1["by_segment"].items():
        gf = s1["gap_freq_by_segment"][sh]
        op_n = blk["timings"]["open"]["d5_net_csi300_120bps"]["all"]
        d2fb = blk["timings"]["dip2_fb_close"]["diff_vs_open_d5"]["all"]
        t1430 = blk["timings"]["1430"]["diff_vs_open_d5"]["all"]
        t0935s = blk["timings"]["0935_strong_ge0"]
        print(f"    {sh:10} n={blk['total_rows']:3d} gap>=2%:{gf['gap_ge_2_pct']:4.1f}% dip2fill:{gf['dip2_fill_rate_all']:4.1f}% | Open_net120={fmt(op_n['mean'])}(t={fmt(op_n['clustered_t'])}) | 1430_vsO={fmt(t1430['mean'])}(t={fmt(t1430['clustered_t'])}) | dip2fb_vsO={fmt(d2fb['mean'])}(t={fmt(d2fb['clustered_t'])}) | 0935s_fill={t0935s['fill_rate_pct']:4.1f}% cash0_vsO={fmt(t0935s['portfolio_cash0_vs_open_d5']['all']['mean'])}")

    print("\n=== SEC 2: 11 NdFeB STOCK DOSSIER ===")
    s2 = rep["section2_ndfeb_dossier"]
    print(f"  as_of={s2['as_of_common_date']} | NdFeB_EW: 1M={fmt(s2['ndfeb_ew_horizons_pct']['1M'])} 2M={fmt(s2['ndfeb_ew_horizons_pct']['2M'])} 6M={fmt(s2['ndfeb_ew_horizons_pct']['6M'])} 2Y={fmt(s2['ndfeb_ew_horizons_pct']['2Y'])} | CSI300: 1M={fmt(s2['csi300_horizons_pct']['1M'])} 2M={fmt(s2['csi300_horizons_pct']['2M'])} 6M={fmt(s2['csi300_horizons_pct']['6M'])} 2Y={fmt(s2['csi300_horizons_pct']['2Y'])}")
    for st in s2["stocks"]:
        w2 = st["wave_2y"]
        mc = st["morning_crash_5m"].get("y2_all_days", {}).get("crash_1000_le_m2_pct") if st["has_5m_shard"] else None
        mc_w = st["morning_crash_5m"].get("ndfeb_wave_days", {}).get("crash_1000_le_m2_pct") if st["has_5m_shard"] else None
        ar = st["day1_loss_recovery"]["all_2y_days_d1_lt_0"]
        wr = st["day1_loss_recovery"]["ndfeb_wave_days_d1_lt_0"]
        print(f"  {st['code']} {st['name']:4} {'20cm' if st['is20'] else '10cm'} 5m={str(st['has_5m_shard'])[0]} fm={fmt(st['latest_fmcap_yi'],'.0f')}yi | 1M={fmt(st['horizons']['1M']['raw_ret_pct'])} 2M={fmt(st['horizons']['2M']['raw_ret_pct'])} 6M={fmt(st['horizons']['6M']['raw_ret_pct'])} 2Y={fmt(st['horizons']['2Y']['raw_ret_pct'])} | W(n={w2['n_waves']}): D1={fmt(w2['d1_mean'])} D5ex={fmt(w2['d5_ex_pool']['mean'])} D10ex={fmt(w2['d10_ex_pool']['mean'])}(t={fmt(w2['d10_ex_pool']['clustered_t'])}) [25:{fmt(w2['y2025_d10_ex'])} 26:{fmt(w2['y2026_d10_ex'])}] | crash2%={fmt(mc,'.1f')}/{fmt(mc_w,'.1f')}% | rec5/10(all n={ar['n_neg']})={fmt(ar['rec_d5_pct'],'.0f')}/{fmt(ar['rec_d10_pct'],'.0f')}% wav(n={wr['n_neg']})={fmt(wr['rec_d5_pct'],'.0f')}/{fmt(wr['rec_d10_pct'],'.0f')}% | best={st['best_exit_line_by_net120']}")
    ep = s2["ndfeb_exit_lines_pooled"]
    print("  NdFeB pooled exits (net CSI300 120bps):")
    for lbl in ("MA5_1d", "MA5_2d", "MA10_1d", "MA10_2d"):
        x = ep[lbl]["net_csi300_120bps"]["all"]
        print(f"    {lbl:8} hd={ep[lbl]['avg_hold_days']:.1f}d | net120={fmt(x['mean'])}(med {fmt(x['median'])},t={fmt(x['clustered_t'])}) | 25={fmt(ep[lbl]['net_csi300_120bps']['y2025']['mean'])} 26={fmt(ep[lbl]['net_csi300_120bps']['y2026']['mean'])}")
    for pn in ("MA5_2d_minus_MA5_1d", "MA10_2d_minus_MA5_1d", "MA10_2d_minus_MA5_2d", "MA5_2d_minus_fixed_D5", "MA10_2d_minus_fixed_D10"):
        x = ep[pn]
        print(f"    {pn:24}: mean={fmt(x['mean'])}(med {fmt(x['median'])},t={fmt(x['clustered_t'])},sig={x['sig']})")

    print("\n=== SEC 3: WALK-FORWARD OOS TOP-3 PICKERS (2025 -> 2026) ===")
    s3 = rep["section3_walkforward_oos"]
    b = s3["baseline_pool_ew_90waves"]
    for hk in ("d5_net120", "d10_net120", "ma5_2d_net120", "ma10_2d_net120"):
        x = b[hk]
        print(f"  BASE_EW {hk:14}: 2Y={fmt(x['all']['mean'])}(t={fmt(x['all']['clustered_t'])}) | 25={fmt(x['y2025']['mean'])}(t={fmt(x['y2025']['clustered_t'])}) | 26={fmt(x['y2026']['mean'])}(t={fmt(x['y2026']['clustered_t'])})")
    print(f"  WF Top-2 segments from 2025 D10 net120: {s3['wf_top2_segments_selected_by_2025_d10_net120']}")
    for cname, cv in {**s3["candidates_top3"], **s3["diagnostics_and_references"]}.items():
        print(f"  [{cname}] ({cv['walk_forward_type']}, active={cv['active_waves']}/{cv['eligible_waves']})")
        for hk in ("D5", "D10"):
            h = cv["horizons"][hk]
            nc = h["net_csi300_120bps"]
            ap = h["alpha_vs_pool_ew"]
            gt = h["gates"]
            print(f"    {hk:3}: net120 2Y={fmt(nc['all']['mean'])}(t={fmt(nc['all']['clustered_t'])}) 25={fmt(nc['y2025']['mean'])}(t={fmt(nc['y2025']['clustered_t'])}) 26={fmt(nc['y2026']['mean'])}(t={fmt(nc['y2026']['clustered_t'])}) | alpha_pool 2Y={fmt(ap['all']['mean'])}(t={fmt(ap['all']['clustered_t'])}) 25={fmt(ap['y2025']['mean'])}(t={fmt(ap['y2025']['clustered_t'])}) 26={fmt(ap['y2026']['mean'])}(t={fmt(ap['y2026']['clustered_t'])}) | gates={gt}")
    print("\n  FINAL VERDICT:", s3["plugin_feasibility_verdict"])


def main() -> None:
    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported"
    seg_to_codes, ndfeb_codes, waves, pv_ao, pv_ah, pv_al, pv_ac, pv_amt, dts, sfc, zf, br, ndfeb_5m_all, csi, meta = load_all_data()
    meta["c1_ssot_overlap"] = get_c1_ssot_overlap(seg_to_codes)
    sec1 = run_section1_intraday_audit(waves)
    sec2 = run_section2_ndfeb_dossier(ndfeb_codes, waves, pv_ao, pv_ah, pv_ac, pv_amt, dts, sfc, zf, br, ndfeb_5m_all, csi)
    sec3 = run_section3_walkforward_oos(waves)
    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported"
    report = {
        "track_id": "W7",
        "title": "Rare Earth & Strategic Metals Full Playbook (RD085)",
        "iron_laws_checked": {
            "yfinance_imported": False,
            "pe_pb_ps_roe_filters_used": False,
            "delisted_daily_loaded": True,
            "yizi_and_st_excluded": True,
            "strict_pit_only": True,
            "round_trip_cost_default_bps": 120,
            "cost_sensitivity_bps": [0, 30, 120],
            "t_stat_clustering": "date-clustered by unique buy_date (bd)",
        },
        "meta": meta,
        "section1_intraday_audit": sec1,
        "section2_ndfeb_dossier": sec2,
        "section3_walkforward_oos": sec3,
    }
    REPORT_PATH.write_text(json.dumps(clean_obj(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(clean_obj(report))
    print(f"\nSaved JSON report: {REPORT_PATH} ({REPORT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

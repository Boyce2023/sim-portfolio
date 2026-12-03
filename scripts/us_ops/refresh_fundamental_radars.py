#!/usr/bin/env python3
"""Daily US Fundamental Live Radar Refresher (4-Active + B4_6 & Sleeves).
Local-first deterministic pricing from all_daily.parquet + PIT SEC financials from
us_30y_master_pit_clean.parquet + throttled yfinance .info verification on final hits.
Zero modifications to pick's locked strategy parameters; 100% isolated from A-share.
"""
from __future__ import annotations

import argparse, json, os, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, yfinance as yf

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
ALL_DAILY = ROOT / "sim-portfolio/data/us_price_db/all_daily.parquet"
SPY_PATH = ROOT / "sim-portfolio/data/us_price_db/benchmarks/SPY.parquet"
PIT_PANEL = ROOT / "output/us_deep_sector_growth_30y_20261126/data/us_30y_master_pit_clean.parquet"
OUT_4ACT_DIR = ROOT / "output/us_strategy_meta_audit_30y_20261123"
OUT_B46_DIR = ROOT / "output/us_deep_sector_growth_30y_20261126/wave3_redteam"

_ASHARE_RE = re.compile(r"^(\d{6}(\.(SS|SZ|BJ))?|(sh|sz)\d{6})$", re.IGNORECASE)
PERM_BLACKLIST = {
    "GLW", "IBKR", "SMR", "OKLO", "CCJ", "CRWV", "IREN", "NBIS", "MU", "SNDK", "WDC",
    "STX", "CLS", "TSM", "ASML", "BABA", "PDD", "JD", "BIDU", "NIO", "XPEV", "LI",
    "TME", "NTES", "MUFG", "PBR", "EQNR", "UMC", "EC", "SONY", "SAP", "NVO", "AZN",
    "NVS", "SHEL", "BP", "RIO", "BHP", "SNY", "GSK", "SHOP", "SE", "MELI", "NU",
    "GRAB", "CPNG", "SPOT", "ARM", "TEAM",
}
BAD_COUNTRIES = {
    "China", "Hong Kong", "Taiwan", "Canada", "United Kingdom", "Germany", "France",
    "Japan", "Brazil", "Norway", "Colombia", "Israel", "Singapore", "Switzerland",
    "Netherlands", "Denmark", "Australia",
}


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _latest_spy_date() -> str:
    spy = pd.read_parquet(SPY_PATH)
    spy.index = pd.to_datetime(spy.index).tz_localize(None)
    return str(spy.index.max().date())


def _yf_verify_info(tk: str) -> tuple[str, dict]:
    if _ASHARE_RE.match(tk):
        raise ValueError(f"D12 VIOLATION: {tk}")
    time.sleep(0.12)
    try:
        inf = yf.Ticker(tk).info or {}
        mc = inf.get("marketCap")
        mcap_b = round(float(mc) / 1e9, 2) if mc and np.isfinite(mc) else np.nan
        return tk, {
            "yf_country": str(inf.get("country") or ""),
            "yf_mcap_b": mcap_b,
            "yf_pe": round(float(inf["trailingPE"]), 1) if inf.get("trailingPE") and np.isfinite(inf["trailingPE"]) else np.nan,
            "yf_ps": round(float(inf["priceToSalesTrailing12Months"]), 2) if inf.get("priceToSalesTrailing12Months") and np.isfinite(inf["priceToSalesTrailing12Months"]) else np.nan,
            "yf_name": str(inf.get("shortName") or ""),
        }
    except Exception:
        return tk, {"yf_country": "", "yf_mcap_b": np.nan, "yf_pe": np.nan, "yf_ps": np.nan, "yf_name": ""}


def run_refresh(target_date: str | None = None, verify_yf: bool = True) -> dict:
    t0 = time.time()
    as_of = target_date or _latest_spy_date()
    as_of_ts = pd.Timestamp(as_of)
    ymd = as_of.replace("-", "")

    # 1. Compute live prices & 1Y/2Y drawdowns from all_daily.parquet (zero HTTP)
    px_df = pd.read_parquet(ALL_DAILY, columns=["date", "ticker", "close"])
    px_df["date"] = pd.to_datetime(px_df["date"])
    cut_2y = as_of_ts - pd.Timedelta(days=740)
    px_df = px_df[(px_df["date"] >= cut_2y) & (px_df["date"] <= as_of_ts) & px_df["close"].notna()].sort_values(["ticker", "date"])
    cut_1y = as_of_ts - pd.Timedelta(days=370)
    last_px = px_df.groupby("ticker", sort=False).last().rename(columns={"close": "px", "date": "px_dt"})
    hi_2y = px_df.groupby("ticker", sort=False)["close"].max().rename("hi_2y")
    hi_1y = px_df[px_df["date"] >= cut_1y].groupby("ticker", sort=False)["close"].max().rename("hi_1y")
    px_snap = pd.concat([last_px, hi_2y, hi_1y], axis=1).reset_index()
    px_snap["px_dt"] = px_snap["px_dt"].dt.strftime("%Y-%m-%d")
    px_snap["dd_1y_pct"] = ((px_snap["px"] / px_snap["hi_1y"] - 1.0) * 100.0).round(1)
    px_snap["dd_2y_pct"] = ((px_snap["px"] / px_snap["hi_2y"] - 1.0) * 100.0).round(1)

    # 2. Load latest PIT fundamentals per active ticker from us_30y_master_pit_clean.parquet
    cols = [
        "ticker", "name", "sub16", "sector", "industry", "entry_dt", "filed_dt", "is_blacklisted",
        "ad_close", "mcap_usd_b_clean", "shares_split_adj_2026", "rev_ttm", "gp_ttm", "opinc_ttm",
        "ni_ttm", "fcf_ttm", "cash", "total_debt", "gm_use", "opm_use", "fcf_margin_clean",
        "rev_yoy_ttm", "rev_q_yoy", "rev_q_vs_ttm_accel", "opm_yoy_chg_ttm", "opm_yoy_chg_q",
        "gm_yoy_chg_q", "deferred_rev_yoy", "opm_5y_pct_causal", "roic_ttm", "dilution_yoy_clean",
        "gm_5y_std_causal", "is_neg_ni_ttm",
    ]
    pit = pd.read_parquet(PIT_PANEL, columns=cols)
    pit["entry_dt"] = pd.to_datetime(pit["entry_dt"])
    pit = pit[(~pit["is_blacklisted"]) & (~pit["ticker"].isin(PERM_BLACKLIST)) & pit["sub16"].notna()].sort_values(["ticker", "entry_dt"])
    latest = pit.groupby("ticker", sort=False).last().reset_index()
    latest = latest[latest["entry_dt"] >= pd.Timestamp("2025-07-01")].copy()

    df = latest.merge(px_snap, on="ticker", how="inner")
    # Price-updated market cap, PE, PS, EV/Sales anchored on exact as_of close
    scale = np.where((df["ad_close"] > 0) & df["ad_close"].notna(), df["px"] / df["ad_close"], np.nan)
    mc_scaled = df["mcap_usd_b_clean"] * scale
    mc_sh = (df["shares_split_adj_2026"] * df["px"]) / 1e9
    df["mcap_b"] = mc_scaled.combine_first(mc_sh).round(1)
    df = df[df["mcap_b"] >= 23.0].copy()

    df["pe"] = np.where((df["ni_ttm"] > 0) & (~df["is_neg_ni_ttm"].fillna(False)), (df["mcap_b"] * 1e9 / df["ni_ttm"]).round(1), np.nan)
    df["ps"] = np.where(df["rev_ttm"] > 0, (df["mcap_b"] * 1e9 / df["rev_ttm"]).round(2), np.nan)
    ev_usd = df["mcap_b"] * 1e9 + df["total_debt"].fillna(0.0) - df["cash"].fillna(0.0)
    df["ev_sales"] = np.where((ev_usd > 0) & (df["rev_ttm"] > 0), (ev_usd / df["rev_ttm"]).round(2), np.nan)
    df["gm_pct"] = (df["gm_use"] * 100.0).round(1)
    df["opm_pct"] = (df["opm_use"] * 100.0).round(1)
    df["fcf_margin_pct"] = (df["fcf_margin_clean"] * 100.0).round(1)
    df["rev_g3"] = (df["rev_yoy_ttm"].combine_first(df["rev_q_yoy"]) * 100.0).round(1)
    df["peg_g3_rev"] = np.where((df["pe"] > 0) & (df["rev_g3"] > 1.0), (df["pe"] / df["rev_g3"]).round(2), np.nan)
    df["rule45"] = (df["rev_g3"] + df["opm_pct"]).round(1)
    df["pit_roic"] = (df["roic_ttm"] * 100.0).round(1)
    df["pit_dil"] = (df["dilution_yoy_clean"] * 100.0).round(2)
    df["pit_gm_std"] = (df["gm_5y_std_causal"] * 100.0).round(2)

    # Exact locked 4-Active + 06_3 defensive rules (ZERO parameter modifications)
    df["hit_06_1"] = (df["sub16"] == "01_半导体与设备") & (df["pe"] > 0) & (df["ps"] >= 8.0) & (df["gm_pct"].between(40.0, 65.0))
    df["hit_06_2"] = (df["sub16"] == "09_电网电气暖通与机电") & (df["pe"] > 0) & (df["ps"] < 3.0) & (df["opm_pct"] < 15.0)
    df["hit_06_3"] = (df["sub16"] == "15_支付交易所与金融数据") & (df["pe"] > 0) & (df["ps"].between(3.0, 8.0)) & (df["opm_pct"] >= 30.0)
    df["hit_S05a"] = (df["rule45"] >= 45.0) & (df["pit_dil"] < 0) & (df["pit_gm_std"] < 6.5) & (df["pe"] > 0) & (df["pe"] <= 50.0)
    df["hit_F01"] = (df["pe"].between(15.0, 45.0)) & (df["peg_g3_rev"] <= 1.2) & (df["pit_roic"] >= 15.0) & (df["opm_pct"] > 0) & (~df["ticker"].isin(["GEV", "STX"]))
    df["n_core"] = df[["hit_06_1", "hit_06_2", "hit_S05a", "hit_F01"]].sum(axis=1)
    df["n_all5"] = df[["hit_06_1", "hit_06_2", "hit_S05a", "hit_F01", "hit_06_3"]].sum(axis=1)

    # Exact locked B4_6 + Approved New Fundamental Strategies
    trough_ok = (df["opm_5y_pct_causal"] <= 0.50) | (df["dd_2y_pct"] <= -15.0)
    m_up_ok = (df["opm_yoy_chg_q"] > 0) | (df["gm_yoy_chg_q"] > 0)
    opm_chg = df["opm_yoy_chg_ttm"].combine_first(df["opm_yoy_chg_q"])
    df["hit_B4_6"] = df["sub16"].isin({"01_半导体与设备", "02_硬件通信与算力基建", "09_电网电气暖通与机电", "10_工业机械运输与分销"}) & trough_ok & (df["rev_q_vs_ttm_accel"] >= 0.04) & m_up_ok & (df["fcf_margin_clean"] > 0)
    df["hit_B1_5"] = (df["sub16"] == "01_半导体与设备") & ((df["pe"] > 25.0) | df["is_neg_ni_ttm"].fillna(False)) & ((df["rev_q_vs_ttm_accel"] >= 0.02) | (df["opm_yoy_chg_q"] > 0) | (df["dd_2y_pct"] <= -15.0))
    df["hit_B4_5"] = df["sub16"].isin({"01_半导体与设备", "02_硬件通信与算力基建"}) & trough_ok & (df["rev_q_vs_ttm_accel"] >= 0.03) & m_up_ok
    df["hit_A2_4"] = df["sub16"].isin({"03_企业软件与网安", "04_互联网平台与数字媒体"}) & ((df["deferred_rev_yoy"] >= 0.15) | (df["rev_q_yoy"] >= 0.20)) & (opm_chg >= 0.02) & (df["ev_sales"] <= 12.0)
    df["n_new_hits"] = df[["hit_B4_6", "hit_B1_5", "hit_B4_5", "hit_A2_4"]].sum(axis=1)

    # Throttled yfinance live mcap & country verification strictly on candidate hits (~60 stocks)
    hit_tkrs = sorted(df.loc[(df["n_all5"] >= 1) | (df["n_new_hits"] >= 1), "ticker"].unique())
    yf_ver = {}
    if verify_yf and hit_tkrs:
        with ThreadPoolExecutor(max_workers=2) as ex:
            yf_ver = dict(ex.map(_yf_verify_info, hit_tkrs))
    df["country"] = df["ticker"].map(lambda x: yf_ver.get(x, {}).get("yf_country", ""))
    df["yf_mcap_b"] = df["ticker"].map(lambda x: yf_ver.get(x, {}).get("yf_mcap_b", np.nan))
    df["mcap_b"] = df["yf_mcap_b"].combine_first(df["mcap_b"]).round(1)
    df = df[(df["mcap_b"] >= 25.0) & (~df["country"].isin(BAD_COUNTRIES)) & (~df["ticker"].isin(PERM_BLACKLIST))].copy()

    lbl4 = [("hit_06_1", "06_1半导体"), ("hit_06_2", "06_2电网机电"), ("hit_S05a", "S05a 45法则"), ("hit_F01", "F01低PEG"), ("hit_06_3", "06_3支付防守")]
    df["strategies"] = df.apply(lambda r: "+".join(v for k, v in lbl4 if r[k]), axis=1)
    lbln = [("hit_B4_6", "B4_6(IRON_PASS)"), ("hit_B1_5", "B1_5(SLEEVE)"), ("hit_B4_5", "B4_5(SLEEVE)"), ("hit_A2_4", "A2_4(SLEEVE)")]
    df["new_strategies_hit"] = df.apply(lambda r: "+".join(v for k, v in lbln if r[k]), axis=1)

    df_4act = df[df["n_all5"] >= 1].sort_values(["n_core", "n_all5", "mcap_b"], ascending=[False, False, False]).reset_index(drop=True)
    f4_set = set(df_4act["ticker"])
    df_new = df[df["n_new_hits"] >= 1].copy()
    df_new["in_existing_4active"] = df_new["ticker"].isin(f4_set)
    df_new["is_brand_new_pick"] = ~df_new["in_existing_4active"]
    df_new = df_new.sort_values(["hit_B4_6", "n_new_hits", "mcap_b"], ascending=[False, False, False]).reset_index(drop=True)

    p4, p4l = OUT_4ACT_DIR / f"live_4active_verified_{ymd}.csv", OUT_4ACT_DIR / "live_4active_verified_latest.csv"
    pb, pbl = OUT_B46_DIR / f"live_new_strategies_{ymd}.csv", OUT_B46_DIR / "live_new_strategies_latest.csv"
    _atomic_csv(df_4act, p4); _atomic_csv(df_4act, p4l)
    _atomic_csv(df_new, pb); _atomic_csv(df_new, pbl)

    yf_ok = int(df.loc[df["ticker"].isin(hit_tkrs), "yf_mcap_b"].notna().sum())
    return {
        "as_of_date": as_of, "elapsed_s": round(time.time() - t0, 1),
        "yf_mcap_verified": f"{yf_ok}/{len(hit_tkrs)}",
        "4active": {"path": str(p4), "latest_path": str(p4l), "n_hits": int(len(df_4act)), "n_core_ge2": int((df_4act["n_core"] >= 2).sum()), "max_px_dt": str(df_4act["px_dt"].max()) if len(df_4act) else None},
        "b4_6_new": {"path": str(pb), "latest_path": str(pbl), "n_hits": int(len(df_new)), "n_b4_6": int(df_new["hit_B4_6"].sum()), "max_px_dt": str(df_new["px_dt"].max()) if len(df_new) else None},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--no-yf", action="store_true")
    a = ap.parse_args()
    print(json.dumps(run_refresh(a.date, verify_yf=not a.no_yf), ensure_ascii=False, indent=2))

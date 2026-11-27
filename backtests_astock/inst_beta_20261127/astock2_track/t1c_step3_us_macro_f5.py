#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1C Step 3 (Strict PIT us_date < cn_trade_date, filed_dt < cn_trade_date, FRED PIT lags):
Build Family F5 (US Industry Leader Mapping + Big4/5 Cloud CapEx + FRED Macro Switches, ~55 factors).
Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TRACK_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track")
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

import t1c_common as cm

US_DB = cm.DATA_DIR / "us_price_db"
MACRO_DIR = cm.ROOT / "output/macro_valuation_framework_20261125"
FRED_DIR = MACRO_DIR / "data/raw/fred"


def load_us_price_panel(cal_dates: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """
    Load all US leader stocks, sector ETFs, and commodities strictly us_date < cutoff,
    compute causal returns & MA200/52w-high indicators, and align to A-share cal_dates via us_dt < cn_date.
    """
    n_cal = len(cal_dates)
    stk_list = [
        "NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT",
        "ASML", "AMAT", "LRCX", "KLAC", "MU", "ADI", "TXN", "MCHP", "MPWR",
        "ETN", "PWR", "EME", "FIX", "GEV",
        "TSLA", "ENPH", "FSLR", "AAPL",
        "LLY", "NVO", "VRTX", "REGN",
        "FCX", "SCCO", "NEM", "XOM", "CVX",
    ]
    all_us = pd.read_parquet(
        US_DB / "all_daily.parquet",
        columns=["date", "ticker", "adj_close"],
        filters=[("ticker", "in", stk_list), ("date", ">=", pd.Timestamp("2013-06-01")), ("date", "<", pd.Timestamp(cutoff))],
    )
    all_us["us_dt"] = pd.to_datetime(all_us["date"]).dt.strftime("%Y-%m-%d")
    frames = [all_us[["us_dt", "ticker", "adj_close"]]]
    del all_us

    # Benchmarks (SPY, QQQ, GC_F, CL_F)
    for tk in ("SPY", "QQQ", "GC_F", "CL_F"):
        b = pd.read_parquet(US_DB / "benchmarks" / f"{tk}.parquet").reset_index()
        dc = "date" if "date" in b.columns else ("Date" if "Date" in b.columns else b.columns[0])
        sdt = pd.to_datetime(b[dc])
        if isinstance(sdt.dtype, pd.DatetimeTZDtype):
            sdt = sdt.dt.tz_localize(None)
        b["us_dt"] = sdt.dt.strftime("%Y-%m-%d")
        b = b[(b["us_dt"] >= "2013-06-01") & (b["us_dt"] < cutoff)].copy()
        pxc = "adj_close" if "adj_close" in b.columns else "close"
        b["ticker"] = tk
        frames.append(b[["us_dt", "ticker", pxc]].rename(columns={pxc: "adj_close"}))

    # Sector ETFs (SMH, XLI, XLV)
    etf = pd.read_parquet(MACRO_DIR / "data/v3c_etf_prices_1998_20261124.parquet")
    sdt = pd.to_datetime(etf.index)
    if isinstance(sdt.dtype, pd.DatetimeTZDtype):
        sdt = sdt.dt.tz_localize(None)
    etf_dt = sdt.strftime("%Y-%m-%d")
    mask_e = (etf_dt >= "2013-06-01") & (etf_dt < cutoff)
    for tk in ("SMH", "XLI", "XLV"):
        if tk in etf.columns:
            sub = pd.DataFrame({"us_dt": etf_dt[mask_e], "ticker": tk, "adj_close": etf[tk].to_numpy()[mask_e]}).dropna()
            frames.append(sub)
    del etf

    us_df = pd.concat(frames, ignore_index=True).sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"])
    del frames

    # Compute per-US-ticker causal indicators
    g = us_df.groupby("ticker", sort=False)
    ac = us_df["adj_close"].astype(np.float64)
    us_df["r1"] = g["adj_close"].pct_change(fill_method=None)
    us_df["r5"] = ac / g["adj_close"].shift(5) - 1.0
    us_df["r20"] = ac / g["adj_close"].shift(20) - 1.0
    us_df["r60"] = ac / g["adj_close"].shift(60) - 1.0
    ma200 = g["adj_close"].transform(lambda s: s.rolling(200, min_periods=100).mean())
    hi252 = g["adj_close"].transform(lambda s: s.rolling(252, min_periods=60).max())
    us_df["abv200"] = (ac > ma200).astype(np.float32)
    us_df["dist52w"] = (ac / hi252.replace(0, np.nan)).astype(np.float32)

    cal_df = pd.DataFrame({"dt": cal_dates})
    cal_df["us_max_ts"] = pd.to_datetime(cal_df["dt"]) - pd.Timedelta(days=1)

    all_tks = sorted(us_df["ticker"].unique().tolist())
    aligned = {}
    for tk in all_tks:
        sub = us_df[us_df["ticker"] == tk].sort_values("us_dt").copy()
        sub["us_ts"] = pd.to_datetime(sub["us_dt"])
        m = pd.merge_asof(
            cal_df[["us_max_ts"]],
            sub[["us_ts", "r1", "r5", "r20", "r60", "abv200", "dist52w"]],
            left_on="us_max_ts", right_on="us_ts", direction="backward",
        )
        aligned[tk] = {k: m[k].to_numpy(dtype=np.float32) for k in ("r1", "r5", "r20", "r60", "abv200", "dist52w")}
    return aligned


def build_chain_baskets(aligned: dict[str, dict[str, np.ndarray]], n_cal: int) -> dict[str, np.ndarray]:
    """Construct equal-weight active US basket indicators for 7 chains + special sub-baskets."""
    spy = aligned["SPY"]
    qqq = aligned["QQQ"]

    def ew_basket(members: list[str], key: str) -> np.ndarray:
        mats = [aligned[t][key] for t in members if t in aligned]
        arr = np.vstack(mats)
        with np.errstate(all="ignore"):
            return np.nanmean(arr, axis=0).astype(np.float32)

    chains = {
        0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
        1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
        2: ["ETN", "PWR", "EME", "FIX", "GEV"],
        3: ["TSLA", "ENPH", "FSLR"],
        4: ["AAPL"],
        5: ["LLY", "NVO", "VRTX", "REGN"],
        6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
    }

    cube = {k: np.full((n_cal, 7), np.nan, dtype=np.float32) for k in ("r1", "r5", "r20", "r60", "ex_spy_5", "ex_spy_20", "ex_spy_60", "abv200", "dist52w", "r20_pct252")}
    for cid, mbs in chains.items():
        for k in ("r1", "r5", "r20", "r60", "abv200", "dist52w"):
            cube[k][:, cid] = ew_basket(mbs, k)
        cube["ex_spy_5"][:, cid] = cube["r5"][:, cid] - spy["r5"]
        cube["ex_spy_20"][:, cid] = cube["r20"][:, cid] - spy["r20"]
        cube["ex_spy_60"][:, cid] = cube["r60"][:, cid] - spy["r60"]
        # Causal 252d percentile of r20
        s = pd.Series(cube["r20"][:, cid])
        cube["r20_pct252"][:, cid] = s.rolling(252, min_periods=60).rank(pct=True).to_numpy(dtype=np.float32)

    # Extra special signals from pick blueprint
    analog_r20 = ew_basket(["ADI", "TXN", "MCHP", "MPWR"], "r20")
    analog_r60 = ew_basket(["ADI", "TXN", "MCHP", "MPWR"], "r60")
    ai_optic_ex20 = ew_basket(["NVDA", "AVGO", "ANET", "COHR", "LITE", "VRT"], "r20") - spy["r20"]
    semi_equip_r5 = ew_basket(["ASML", "AMAT", "LRCX", "KLAC"], "r5")
    grid_ex20 = ew_basket(["ETN", "PWR", "EME", "FIX"], "r20") - spy["r20"]
    tsla_solar_ex20 = ew_basket(["TSLA", "ENPH", "FSLR"], "r20") - qqq["r20"]
    cu_r5 = ew_basket(["FCX", "SCCO"], "r5")
    au_r5 = ew_basket(["NEM", "GC_F"], "r5")
    cu_au_r20 = ew_basket(["FCX", "SCCO"], "r20") - ew_basket(["NEM", "GC_F"], "r20")
    smh_r20 = aligned["SMH"]["r20"] - spy["r20"]

    return {
        "cube": cube,
        "analog_rev_20d": (analog_r20 - analog_r60 / 3.0).astype(np.float32),
        "analog_r20": analog_r20,
        "ai_optic_ex20": ai_optic_ex20.astype(np.float32),
        "semi_equip_r5": semi_equip_r5,
        "grid_ex20": grid_ex20.astype(np.float32),
        "tsla_solar_ex20": tsla_solar_ex20.astype(np.float32),
        "cu_r5": cu_r5,
        "au_r5": au_r5,
        "cu_au_r20": cu_au_r20.astype(np.float32),
        "smh_ex20": smh_r20.astype(np.float32),
        "cl_r5": aligned["CL_F"]["r5"],
        "gc_r5": aligned["GC_F"]["r5"],
    }


def build_cloud_capex_pit(cal_dates: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """
    Strictly PIT filed_dt < cn_trade_date Big 4 Cloud (MSFT, META, AMZN, GOOG) + ORCL CapEx,
    plus NVDA/AVGO/TSLA latest filed rev_q_yoy & earn_jump_2d.
    """
    n_cal = len(cal_dates)
    u30 = pd.read_parquet(
        cm.ROOT / "output/us_deep_sector_growth_30y_20261126/data/us_30y_master_pit_clean.parquet",
        columns=["ticker", "end_dt", "filed_dt", "capex", "capex_ttm", "rev_q_yoy", "earn_jump_2d"],
    )
    u30["fdt"] = pd.to_datetime(u30["filed_dt"]).dt.strftime("%Y-%m-%d")
    u30 = u30[(u30["fdt"] >= "2012-01-01") & (u30["fdt"] < cutoff)].sort_values(["ticker", "fdt", "end_dt"]).copy()

    cal_df = pd.DataFrame({"dt": cal_dates})
    cal_df["us_max_ts"] = pd.to_datetime(cal_df["dt"]) - pd.Timedelta(days=1)

    cloud_tks = ["MSFT", "META", "AMZN", "GOOG"]
    capex_ttm_sum = np.zeros(n_cal, dtype=np.float64)
    capex_q_sum = np.zeros(n_cal, dtype=np.float64)
    for tk in cloud_tks:
        sub = u30[u30["ticker"] == tk].drop_duplicates("fdt", keep="last").sort_values("fdt").copy()
        sub["fdt_ts"] = pd.to_datetime(sub["fdt"])
        m = pd.merge_asof(cal_df[["us_max_ts"]], sub[["fdt_ts", "capex", "capex_ttm"]], left_on="us_max_ts", right_on="fdt_ts", direction="backward")
        capex_ttm_sum += m["capex_ttm"].ffill().fillna(0.0).to_numpy(dtype=np.float64)
        capex_q_sum += m["capex"].ffill().fillna(0.0).to_numpy(dtype=np.float64)

    # YoY change vs 243 trading days ago (~1 CN calendar year)
    s_ttm = pd.Series(capex_ttm_sum)
    s_q = pd.Series(capex_q_sum)
    capex_ttm_yoy = (s_ttm / s_ttm.shift(243).replace(0, np.nan) - 1.0).to_numpy(dtype=np.float32)
    capex_q_yoy = (s_q / s_q.shift(243).replace(0, np.nan) - 1.0).to_numpy(dtype=np.float32)
    capex_accel = (pd.Series(capex_ttm_yoy) - pd.Series(capex_ttm_yoy).shift(63)).to_numpy(dtype=np.float32)

    # NVDA + AVGO + TSLA latest filed rev_q_yoy & recent 10d earn_jump
    tech_rev_yoy = np.zeros(n_cal, dtype=np.float32)
    nvda_jump10 = np.zeros(n_cal, dtype=np.float32)
    for tk in ("NVDA", "AVGO"):
        sub = u30[u30["ticker"] == tk].drop_duplicates("fdt", keep="last").sort_values("fdt").copy()
        sub["fdt_ts"] = pd.to_datetime(sub["fdt"])
        m = pd.merge_asof(cal_df[["us_max_ts"]], sub[["fdt_ts", "rev_q_yoy", "earn_jump_2d"]], left_on="us_max_ts", right_on="fdt_ts", direction="backward")
        tech_rev_yoy += 0.5 * m["rev_q_yoy"].fillna(0.0).to_numpy(dtype=np.float32)
        if tk == "NVDA":
            age_j = (pd.to_datetime(cal_df["dt"]) - m["fdt_ts"]).dt.days.fillna(999).to_numpy()
            nvda_jump10 = np.where(age_j <= 14, m["earn_jump_2d"].fillna(0.0).to_numpy(dtype=np.float32), 0.0).astype(np.float32)

    return {
        "cloud4_capex_ttm_yoy": capex_ttm_yoy,
        "cloud4_capex_q_yoy": capex_q_yoy,
        "cloud4_capex_accel": capex_accel,
        "us_ai_rev_q_yoy": tech_rev_yoy,
        "nvda_earn_jump_10d": nvda_jump10,
    }


def load_fred_pit_daily(cal_dates: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """
    Strictly PIT FRED macro signals aligned to cal_dates:
    - Daily: obs_dt < cn_trade_date
    - Weekly (WALCL, NFCI): obs_dt + 7 days <= cn_trade_date
    - Monthly (BAA10YM, CPILFESL, PCEPILFE, INDPRO): obs_dt + 45 days <= cn_trade_date
    """
    cal_df = pd.DataFrame({"dt": cal_dates})
    cal_ts = pd.to_datetime(cal_df["dt"])
    cal_df["target_ts"] = cal_ts
    prev_ts = cal_ts - pd.Timedelta(days=1)

    def read_fred(name: str, lag_days: int) -> np.ndarray:
        df = pd.read_parquet(FRED_DIR / f"{name}.parquet").reset_index()
        dc = "date" if "date" in df.columns else df.columns[0]
        df["obs_dt"] = pd.to_datetime(df[dc])
        df["avail_ts"] = df["obs_dt"] + pd.Timedelta(days=lag_days)
        df = df[df["avail_ts"] <= pd.Timestamp(cutoff)].sort_values("avail_ts")[["avail_ts", "value"]].dropna()
        m = pd.merge_asof(cal_df[["target_ts"]], df, left_on="target_ts", right_on="avail_ts", direction="backward")
        return m["value"].ffill().to_numpy(dtype=np.float64)

    dgs10 = read_fred("DGS10", 1)
    dgs2 = read_fred("DGS2", 1)
    dfii10 = read_fred("DFII10", 1)
    vix = read_fred("VIXCLS", 1)
    dtwex = read_fred("DTWEXBGS", 1)
    dexch = read_fred("DEXCHUS", 1)
    rrp = read_fred("RRPONTSYD", 1)
    dbaa = read_fred("DBAA", 1)

    walcl = read_fred("WALCL", 7)   # Thu US release -> +7d PIT
    nfci = read_fred("NFCI", 7)     # Wed US release -> +7d PIT

    baa10ym = read_fred("BAA10YM", 45)
    cpilfe = read_fred("CPILFESL", 45)
    indpro = read_fred("INDPRO", 45)

    # Core CPI YoY (243 trading days = 12 months)
    cpi_yoy = (pd.Series(cpilfe) / pd.Series(cpilfe).shift(243) - 1.0) * 100.0
    indpro_yoy = (pd.Series(indpro) / pd.Series(indpro).shift(243) - 1.0) * 100.0

    # Net Liquidity = WALCL (millions) / 1e3 - RRP (billions) -> in $B
    net_liq = walcl / 1000.0 - rrp
    net_liq_chg13w = (pd.Series(net_liq) / pd.Series(net_liq).shift(63).replace(0, np.nan) - 1.0).to_numpy(dtype=np.float32)

    # Credit spread BAA - 10Y daily + VIX stress gate
    baa_spread = dbaa - dgs10
    baa_chg20 = (pd.Series(baa_spread) - pd.Series(baa_spread).shift(20)).to_numpy(dtype=np.float32)
    vix_chg5 = (pd.Series(vix) / pd.Series(vix).shift(5).replace(0, np.nan) - 1.0).to_numpy(dtype=np.float32)
    credit_stress = ((baa_chg20 > 0.15) | ((vix > 25.0) & (vix_chg5 > 0.15))).astype(np.float32)

    # Real rate & nominal rate 60d slope, RMB & DXY 20d impulse
    dfii10_chg60 = (pd.Series(dfii10) - pd.Series(dfii10).shift(60)).to_numpy(dtype=np.float32)
    dgs10_chg60 = (pd.Series(dgs10) - pd.Series(dgs10).shift(60)).to_numpy(dtype=np.float32)
    rmb_apprec20 = (-(pd.Series(dexch) / pd.Series(dexch).shift(20) - 1.0)).to_numpy(dtype=np.float32)
    usd_weak20 = (-(pd.Series(dtwex) / pd.Series(dtwex).shift(20) - 1.0)).to_numpy(dtype=np.float32)

    # Polymarket 6M hike prob (monthly ledger strictly date < cn_trade_date)
    pm = pd.read_parquet(MACRO_DIR / "v3_combat/v3b_polymarket_monthly_ledger.parquet")
    pm = pm[pm["contract_id"] == "C2_FED_HIKE_25BP_6M"].copy()
    pm["pdt"] = pd.to_datetime(pm["date"]).dt.strftime("%Y-%m-%d")
    pm = pm[pm["pdt"] < cutoff].sort_values("pdt").copy()
    pm["pdt_ts"] = pd.to_datetime(pm["pdt"])
    m_pm = pd.merge_asof(pd.DataFrame({"prev_ts": prev_ts}), pm[["pdt_ts", "p_model2_ens"]], left_on="prev_ts", right_on="pdt_ts", direction="backward")
    fed_hike_6m = m_pm["p_model2_ens"].ffill().fillna(0.2).to_numpy(dtype=np.float32)

    return {
        "credit_stress": credit_stress,
        "baa_chg20": baa_chg20,
        "vix_level": vix.astype(np.float32),
        "dfii10_chg60": dfii10_chg60,
        "dgs10_chg60": dgs10_chg60,
        "rmb_apprec20": rmb_apprec20,
        "usd_weak20": usd_weak20,
        "net_liq_chg13w": net_liq_chg13w,
        "nfci": nfci.astype(np.float32),
        "core_cpi_yoy": cpi_yoy.to_numpy(dtype=np.float32),
        "core_cpi_gt25": (cpi_yoy.to_numpy(dtype=np.float32) > 2.5).astype(np.float32),
        "indpro_yoy": indpro_yoy.to_numpy(dtype=np.float32),
        "fed_hike_6m": fed_hike_6m,
        "yield_curve_10_2": (dgs10 - dgs2).astype(np.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    args = ap.parse_args()
    cutoff = args.cutoff
    tag = cm.tag_for_cutoff(cutoff)
    t0 = time.time()

    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    n_cal = len(cal_dates)

    aligned_us = load_us_price_panel(cal_dates, cutoff)
    baskets = build_chain_baskets(aligned_us, n_cal)
    cloud = build_cloud_capex_pit(cal_dates, cutoff)
    fred = load_fred_pit_daily(cal_dates, cutoff)
    del aligned_us
    gc.collect()
    cm.check_mem_guard("Step3 built US/Cloud/FRED daily grids")

    u_path = cm.CACHE_DIR / f"univ_{tag}.parquet"
    f1_p = cm.CACHE_DIR / f"fam_f1_{tag}.parquet"
    f2_p = cm.CACHE_DIR / f"fam_f2_{tag}.parquet"
    f3_p = cm.CACHE_DIR / f"fam_f3_{tag}.parquet"
    u_cols = ["dt", "date_idx", "c6", "is_20cm", "mcap_pct_t1", "ret_1d_t1", "ret_5d_t1", "ret_20d_t1", "ret_60d_t1", "us_chain_id"]
    cube = baskets["cube"]
    out_p = cm.CACHE_DIR / f"fam_f5_{tag}.parquet"
    writer = None
    n_f5 = 0

    for yr in range(2015, int(cutoff[:4]) + 1):
        flt = [("dt", ">=", f"{yr}-01-01"), ("dt", "<=", f"{yr}-12-31")]
        univ = pd.read_parquet(u_path, columns=u_cols, filters=flt).reset_index(drop=True)
        if univ.empty:
            continue
        ep_arr = pd.read_parquet(f3_p, columns=["f3_ep_ttm"], filters=flt)["f3_ep_ttm"].to_numpy(dtype=np.float32)
        rg_arr = pd.read_parquet(f1_p, columns=["f1_rev_q_yoy"], filters=flt)["f1_rev_q_yoy"].to_numpy(dtype=np.float32)
        w40_sw2 = pd.read_parquet(f2_p, columns=["f2_pick_peer_washout_52w"], filters=flt)["f2_pick_peer_washout_52w"].to_numpy(dtype=np.float32)

        u_di = univ["date_idx"].to_numpy(dtype=np.int32)
        u_cid = univ["us_chain_id"].to_numpy(dtype=np.int8)
        has_c = u_cid >= 0
        cidx = np.maximum(u_cid, 0)

        df5 = pd.DataFrame({"dt": univ["dt"].to_numpy(), "c6": univ["c6"].to_numpy()})
        for k, cname in [
            ("r1", "f5_us_chain_ret_1d"), ("r5", "f5_us_chain_ret_5d"), ("r20", "f5_us_chain_ret_20d"), ("r60", "f5_us_chain_ret_60d"),
            ("ex_spy_5", "f5_us_chain_ex_spy_5d"), ("ex_spy_20", "f5_us_chain_ex_spy_20d"), ("ex_spy_60", "f5_us_chain_ex_spy_60d"),
            ("abv200", "f5_us_chain_abv200_pct"), ("dist52w", "f5_us_chain_52w_dist"), ("r20_pct252", "f5_us_chain_r20_pct252"),
        ]:
            df5[cname] = np.where(has_c, cube[k][u_di, cidx], np.nan).astype(np.float32)

        cn_r5 = univ["ret_5d_t1"].to_numpy(dtype=np.float32)
        cn_r20 = univ["ret_20d_t1"].to_numpy(dtype=np.float32)
        cn_r60 = univ["ret_60d_t1"].to_numpy(dtype=np.float32)
        df5["f5_us_lag_scissor_5d"] = (df5["f5_us_chain_ret_5d"] - cn_r5).astype(np.float32)
        df5["f5_us_lag_scissor_20d"] = (df5["f5_us_chain_ret_20d"] - cn_r20).astype(np.float32)
        df5["f5_us_lag_scissor_60d"] = (df5["f5_us_chain_ret_60d"] - cn_r60).astype(np.float32)
        df5["f5_us_breakout_cn_lag_20d"] = np.where(
            has_c & (df5["f5_us_chain_r20_pct252"] >= 0.85) & (df5["f5_us_lag_scissor_20d"] > 0.08) & (cn_r5 < 0.15),
            df5["f5_us_lag_scissor_20d"], 0.0,
        ).astype(np.float32)
        df5["f5_us_breakout_flag"] = (has_c & (df5["f5_us_chain_r20_pct252"] >= 0.85)).astype(np.float32)

        is_ai = (u_cid == 0).astype(np.float32)
        is_semi = (u_cid == 1).astype(np.float32)
        is_grid = (u_cid == 2).astype(np.float32)
        is_ev = (u_cid == 3).astype(np.float32)
        is_pharma = (u_cid == 5).astype(np.float32)
        is_res = (u_cid == 6).astype(np.float32)
        is_tech_all = np.isin(u_cid, [0, 1, 4]).astype(np.float32)

        semi_eq_r5 = baskets["semi_equip_r5"][u_di]
        df5["f5_semi_domestic_sub_div"] = np.where((u_cid == 1) & (semi_eq_r5 <= -0.05) & (cn_r5 > 0.0), -semi_eq_r5 + cn_r5, 0.0).astype(np.float32)
        df5["f5_analog_cycle_rev_x_semi"] = (baskets["analog_rev_20d"][u_di] * is_semi).astype(np.float32)
        df5["f5_ai_optic_ex20_x_ai"] = (baskets["ai_optic_ex20"][u_di] * (is_ai + 0.5 * is_semi)).astype(np.float32)
        df5["f5_smh_ex20_x_tech"] = (baskets["smh_ex20"][u_di] * is_tech_all).astype(np.float32)
        df5["f5_grid_rs20_x_grid"] = (baskets["grid_ex20"][u_di] * is_grid).astype(np.float32)
        df5["f5_tsla_solar_ex20_x_ev"] = (baskets["tsla_solar_ex20"][u_di] * is_ev).astype(np.float32)
        df5["f5_cu_r5_x_res"] = (baskets["cu_r5"][u_di] * is_res).astype(np.float32)
        df5["f5_cu_au_20d_x_res"] = (baskets["cu_au_r20"][u_di] * is_res).astype(np.float32)
        df5["f5_oil_r5_x_res"] = (baskets["cl_r5"][u_di] * is_res).astype(np.float32)
        df5["f5_gold_r5_x_res"] = (baskets["gc_r5"][u_di] * is_res).astype(np.float32)
        df5["f5_pharma_us_ex20_x_med"] = (cube["ex_spy_20"][u_di, 5] * is_pharma).astype(np.float32)

        c4_yoy = cloud["cloud4_capex_ttm_yoy"][u_di]
        c4_qyoy = cloud["cloud4_capex_q_yoy"][u_di]
        c4_acc = cloud["cloud4_capex_accel"][u_di]
        us_ai_rev = cloud["us_ai_rev_q_yoy"][u_di]
        nv_jmp = cloud["nvda_earn_jump_10d"][u_di]
        df5["f5_cloud4_capex_yoy_x_ai"] = (c4_yoy * is_ai).astype(np.float32)
        df5["f5_cloud4_capex_qyoy_x_ai"] = (c4_qyoy * is_ai).astype(np.float32)
        df5["f5_cloud4_capex_accel_x_ai"] = (c4_acc * is_ai).astype(np.float32)
        df5["f5_cloud4_capex_accel_x_tech"] = (c4_acc * is_tech_all).astype(np.float32)
        df5["f5_cloud4_capex_yoy_x_lag"] = (c4_yoy * is_ai * (-np.clip(cn_r20, -0.5, 0.8))).astype(np.float32)
        df5["f5_us_ai_rev_yoy_x_tech"] = (us_ai_rev * is_tech_all).astype(np.float32)
        df5["f5_nvda_jump10d_x_ai"] = (nv_jmp * is_ai).astype(np.float32)
        df5["f5_nvda_jump10d_x_tech"] = (nv_jmp * is_tech_all).astype(np.float32)

        m_pct = univ["mcap_pct_t1"].to_numpy(dtype=np.float32)
        is20 = univ["is_20cm"].to_numpy(dtype=np.float32)
        ep_clean = np.nan_to_num(ep_arr, nan=0.0)
        is_growth = (np.nan_to_num(rg_arr, nan=0.0) >= 20.0).astype(np.float32)

        cs_gate = fred["credit_stress"][u_di]; baa_c20 = fred["baa_chg20"][u_di]; vix_l = fred["vix_level"][u_di]
        df5["f5_macro_credit_stress_x_20cm"] = (cs_gate * is20).astype(np.float32)
        df5["f5_macro_credit_stress_x_size"] = (cs_gate * (m_pct - 0.5)).astype(np.float32)
        df5["f5_macro_baa_chg20_x_ep"] = (baa_c20 * ep_clean).astype(np.float32)
        df5["f5_macro_vix_x_tech"] = (vix_l * is_tech_all).astype(np.float32)

        dr10 = fred["dfii10_chg60"][u_di]; dn10 = fred["dgs10_chg60"][u_di]
        df5["f5_macro_real10y_chg60_x_tech"] = (dr10 * is_tech_all).astype(np.float32)
        df5["f5_macro_real10y_chg60_x_growth"] = (dr10 * is_growth).astype(np.float32)
        df5["f5_macro_real10y_chg60_x_ep"] = (dr10 * ep_clean).astype(np.float32)
        df5["f5_macro_dgs10_chg60_x_20cm"] = (dn10 * is20).astype(np.float32)

        rmb20 = fred["rmb_apprec20"][u_di]; usdw20 = fred["usd_weak20"][u_di]
        df5["f5_macro_rmb_apprec20_x_size"] = (rmb20 * m_pct).astype(np.float32)
        df5["f5_macro_rmb_apprec20_x_tech"] = (rmb20 * is_tech_all).astype(np.float32)
        df5["f5_macro_usd_weak20_x_res"] = (usdw20 * is_res).astype(np.float32)
        df5["f5_macro_usd_weak20_x_size"] = (usdw20 * m_pct).astype(np.float32)

        nliq = fred["net_liq_chg13w"][u_di]; nfci = fred["nfci"][u_di]
        df5["f5_macro_netliq_13w_x_20cm"] = (nliq * is20).astype(np.float32)
        df5["f5_macro_netliq_13w_x_tech"] = (nliq * is_tech_all).astype(np.float32)
        df5["f5_macro_netliq_13w_x_size"] = (nliq * m_pct).astype(np.float32)
        df5["f5_macro_nfci_x_growth"] = (nfci * is_growth).astype(np.float32)

        cu_au = baskets["cu_au_r20"][u_di]
        df5["f5_macro_cu_au_20d_x_cyc"] = (cu_au * (is_res + is_grid)).astype(np.float32)
        df5["f5_macro_cu_au_20d_x_size"] = (cu_au * m_pct).astype(np.float32)

        cpi25 = fred["core_cpi_gt25"][u_di]; hike6m = fred["fed_hike_6m"][u_di]; indp = fred["indpro_yoy"][u_di]; yc = fred["yield_curve_10_2"][u_di]
        df5["f5_macro_corecpi_gt25_x_ep"] = (cpi25 * ep_clean).astype(np.float32)
        df5["f5_macro_corecpi_gt25_x_tech"] = (cpi25 * is_tech_all).astype(np.float32)
        df5["f5_macro_fed_hike6m_x_tech"] = (hike6m * is_tech_all).astype(np.float32)
        df5["f5_macro_fed_hike6m_x_ep"] = (hike6m * ep_clean).astype(np.float32)
        df5["f5_macro_indpro_yoy_x_cyc"] = (indp * (is_res + is_grid)).astype(np.float32)
        df5["f5_macro_yc10_2_x_size"] = (yc * m_pct).astype(np.float32)
        df5["f5_pick_washout_x_us_ignit5d"] = (w40_sw2 * np.maximum(np.nan_to_num(df5["f5_us_chain_ret_5d"], nan=0.0), 0.0)).astype(np.float32)

        n_f5 = df5.shape[1] - 2
        tbl = pa.Table.from_pandas(df5, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_p, tbl.schema, compression="snappy")
        writer.write_table(tbl, row_group_size=150_000)
        del univ, ep_arr, rg_arr, w40_sw2, df5, tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    if writer:
        writer.close()
    cm.check_mem_guard("Step3 saved F5")
    print(f"[1C-Step3] ALL DONE ({n_f5} factors) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

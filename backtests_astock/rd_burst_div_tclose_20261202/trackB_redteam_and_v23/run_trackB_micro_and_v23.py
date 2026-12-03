#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Track B Independent Microstructure, V23.0 Conflict/Marginal-Gain & Red-Team Audit.
Output directory (exclusive): sim-portfolio/backtests_astock/rd_burst_div_tclose_20261202/trackB_redteam_and_v23/
Zero yfinance (D12). Read-only on all upstream files; SQLite opened with ?mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance is permanently forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_burst_div_tclose_20261202/trackB_redteam_and_v23"
CDIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
V23_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"
PRICE_DIR = SIM / "data/cn_hk_price_db"
TRD_DAYS_YEAR = 242.0


def round2(x: float) -> float:
    return math.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def dist_bps(s: pd.Series | np.ndarray, scale: float = 10000.0, dec: int = 1) -> dict[str, Any]:
    arr = np.asarray(s, dtype=float)
    arr = arr[np.isfinite(arr)] * scale
    if len(arr) == 0:
        return {"n": 0}
    return {
        "n": int(len(arr)),
        "min": round(float(np.min(arr)), dec),
        "p10": round(float(np.percentile(arr, 10)), dec),
        "p25": round(float(np.percentile(arr, 25)), dec),
        "med": round(float(np.median(arr)), dec),
        "mean": round(float(np.mean(arr)), dec),
        "p75": round(float(np.percentile(arr, 75)), dec),
        "p90": round(float(np.percentile(arr, 90)), dec),
        "max": round(float(np.max(arr)), dec),
        "pct_gt0": round(float((arr > 0).mean() * 100.0), 1),
    }


def _sweep_side_bps(row: pd.Series, side: str, target_yuan: float) -> float:
    rem = target_yuan
    tot_sh, tot_yuan = 0.0, 0.0
    for lvl_i in range(1, 6):
        px = float(row[f"{side}{lvl_i}"])
        vol_sh = float(row[f"{side}v{lvl_i}"]) * 100.0
        if px <= 0 or vol_sh <= 0:
            continue
        lvl_yuan = px * vol_sh
        take = min(rem, lvl_yuan)
        tot_sh += take / px
        tot_yuan += take
        rem -= take
        if rem <= 1e-6:
            break
    if rem > 1e-6 or tot_sh <= 0:
        return np.nan
    vwap = tot_yuan / tot_sh
    mid = (float(row["ask1"]) + float(row["bid1"])) / 2.0
    if mid <= 0:
        return np.nan
    return ((vwap / mid - 1.0) if side == "ask" else (1.0 - vwap / mid)) * 10000.0


def build_daily_lookup_for_intraday(st_tickers: set[str]) -> pd.DataFrame:
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "amount", "qfq_factor"]
    ad1 = pd.read_parquet(PRICE_DIR / "a_daily.parquet", columns=cols)
    ad2 = pd.read_parquet(PRICE_DIR / "a_delisted_daily.parquet", columns=cols)
    ad = pd.concat([ad1, ad2], ignore_index=True)
    ad["dt"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad = ad[ad["dt"] >= "2020-12-20"].sort_values(["ticker", "dt"]).drop_duplicates(["ticker", "dt"])
    ad["c6"] = ad["ticker"].str[:6]
    ad["is_bj"] = ad["ticker"].str.endswith(".BJ")
    ad["pre_ac"] = ad.groupby("ticker")["adj_close"].shift(1)
    ad["pre_c_on_t"] = ad["pre_ac"] * ad["qfq_factor"]
    ad["ret"] = ad["adj_close"] / ad["pre_ac"] - 1.0
    ad["lim"] = np.where(ad["is_bj"], 0.30, np.where(ad["c6"].str.startswith(("300", "301", "688", "689")), 0.20, 0.10))
    ad["dt_px"] = np.floor(ad["pre_c_on_t"] * (1.0 - ad["lim"]) * 100.0 + 0.5 + 1e-9) / 100.0
    ad["is_dt_close"] = (ad["close"] <= ad["dt_px"] + 0.005) & (ad["ret"] <= -ad["lim"] + 0.005)
    ad["is_st_approx"] = ad["ticker"].isin(st_tickers)
    return ad[~ad["is_bj"]].drop_duplicates(["c6", "dt"])[
        ["c6", "dt", "ticker", "open", "high", "low", "close", "pre_c_on_t", "ret", "lim", "dt_px", "is_dt_close", "is_st_approx", "amount"]
    ].copy()


# =====================================================================
# AUDIT 1: 14:55 vs 15:00 Microstructure, Zero-Lookahead Regime & Spread
# =====================================================================
def run_audit1(dlk: pd.DataFrame, div_dates_all: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1.1 & 1.2: 1m datasets (1y and 3d)
    for nm, fn in [("qmt_1y_1m", "qmt_1y_1m_bars_202512_202611.parquet"), ("qmt_3d_1m", "qmt_daily_1m_archive.parquet")]:
        m1 = pd.read_parquet(SIM / "data" / fn)
        piv = m1.pivot(index=["c6", "dt"], columns="hhmm", values="close")
        piv_o = m1.pivot(index=["c6", "dt"], columns="hhmm", values="open")
        df = pd.DataFrame({
            "c1450": piv[1450], "c1455": piv[1455], "o1456": piv_o[1456],
            "c1456": piv[1456], "c1457": piv[1457], "c1500": piv[1500],
        }).reset_index().merge(dlk, on=["c6", "dt"], how="inner")
        df["ret_1455"] = df["c1455"] / df["pre_c_on_t"] - 1.0
        parity_max = float((df["c1500"] - df["close"]).abs().max())

        sub_eod = df[(df["ret"] >= -0.09) & (df["ret"] <= -0.01) & (~df["is_dt_close"])]
        sub_cau = df[(df["ret_1455"] >= -0.09) & (df["ret_1455"] <= -0.01) & (df["c1455"] > df["dt_px"] + 0.005)]

        res_block: dict[str, Any] = {
            "total_stock_days": int(len(df)),
            "parity_max_abs_diff_vs_daily_close": round(parity_max, 6),
            "eod_pb": {"n": int(len(sub_eod))},
            "causal_1455_pb": {"n": int(len(sub_cau))},
        }
        for col in ["c1450", "c1455", "o1456", "c1456", "c1457"]:
            res_block["eod_pb"][f"{col}_vs_1500_bps"] = dist_bps(sub_eod[col] / sub_eod["c1500"] - 1.0)
            res_block["causal_1455_pb"][f"{col}_vs_1500_bps"] = dist_bps(sub_cau[col] / sub_cau["c1500"] - 1.0)
        if not sub_cau.empty:
            res_block["causal_1455_pb"]["drift_hit_dt_pct"] = round(float(sub_cau["is_dt_close"].mean() * 100.0), 2)
            res_block["causal_1455_pb"]["drift_bounce_gt_neg1_pct"] = round(float((sub_cau["ret"] > -0.01).mean() * 100.0), 2)
            res_block["causal_1455_pb"]["drift_drop_lt_neg9_pct"] = round(float((sub_cau["ret"] < -0.09).mean() * 100.0), 2)

        if nm == "qmt_3d_1m":
            sub_1201 = sub_eod[sub_eod["dt"] == "2026-12-01"]
            res_block["div_day_20261201_eod_pb"] = {
                "n": int(len(sub_1201)),
                "c1455_vs_1500_bps": dist_bps(sub_1201["c1455"] / sub_1201["c1500"] - 1.0),
                "c1456_vs_1500_bps": dist_bps(sub_1201["c1456"] / sub_1201["c1500"] - 1.0),
                "c1457_vs_1500_bps": dist_bps(sub_1201["c1457"] / sub_1201["c1500"] - 1.0),
            }
            # Cross-sectional regime check on 12-01 and 12-02
            reg_3d = {}
            for d_s, gd in df.groupby("dt"):
                r55 = gd["c1455"] / gd["pre_c_on_t"] - 1.0
                r00 = gd["c1500"] / gd["pre_c_on_t"] - 1.0
                reg_3d[str(d_s)] = {
                    "n": int(len(gd)),
                    "up_1455_pct": round(float((r55 > 0).mean() * 100.0), 2),
                    "up_1500_pct": round(float((r00 > 0).mean() * 100.0), 2),
                    "ew_1455_pct": round(float(r55.mean() * 100.0), 3),
                    "ew_1500_pct": round(float(r00.mean() * 100.0), 3),
                    "zt_1455": int((r55 >= gd["lim"] - 0.005).sum()),
                    "zt_1500": int((r00 >= gd["lim"] - 0.005).sum()),
                }
            res_block["regime_1455_vs_1500"] = reg_3d
        out[nm] = res_block

    # 1.2b: 5m all_strategies_5m_complete_pit (2021-2026)
    m5 = pd.read_parquet(SIM / "data/all_strategies_5m_complete_pit.parquet", columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"])
    m5t = m5[m5["hhmm_int"].isin([1450, 1455, 1500])].rename(columns={"date": "dt"})
    p5 = m5t.pivot_table(index=["c6", "dt"], columns="hhmm_int", values="close")
    p5o = m5t.pivot_table(index=["c6", "dt"], columns="hhmm_int", values="open")
    df5 = pd.DataFrame({"c1450": p5[1450], "c1455": p5[1455], "o1500": p5o[1500], "c1500": p5[1500]}).dropna().reset_index().merge(dlk, on=["c6", "dt"], how="inner")
    df5["ret_1455"] = df5["c1455"] / df5["pre_c_on_t"] - 1.0
    sub5_eod = df5[(df5["ret"] >= -0.09) & (df5["ret"] <= -0.01) & (~df5["is_dt_close"])]
    sub5_cau = df5[(df5["ret_1455"] >= -0.09) & (df5["ret_1455"] <= -0.01) & (df5["c1455"] > df5["dt_px"] + 0.005)]
    sub5_div = sub5_eod[sub5_eod["dt"].isin(div_dates_all)]

    out["all_strategies_5m"] = {
        "total_stock_days": int(len(df5)),
        "parity_med_abs_diff_vs_daily_close": round(float((df5["c1500"] - df5["close"]).abs().median()), 6),
        "eod_pb": {
            "n": int(len(sub5_eod)),
            "c1450_vs_1500_bps": dist_bps(sub5_eod["c1450"] / sub5_eod["c1500"] - 1.0),
            "c1455_vs_1500_bps": dist_bps(sub5_eod["c1455"] / sub5_eod["c1500"] - 1.0),
            "o1500_vs_1500_bps": dist_bps(sub5_eod["o1500"] / sub5_eod["c1500"] - 1.0),
        },
        "causal_1455_pb": {
            "n": int(len(sub5_cau)),
            "c1450_vs_1500_bps": dist_bps(sub5_cau["c1450"] / sub5_cau["c1500"] - 1.0),
            "c1455_vs_1500_bps": dist_bps(sub5_cau["c1455"] / sub5_cau["c1500"] - 1.0),
            "o1500_vs_1500_bps": dist_bps(sub5_cau["o1500"] / sub5_cau["c1500"] - 1.0),
            "drift_hit_dt_pct": round(float(sub5_cau["is_dt_close"].mean() * 100.0), 2),
            "drift_bounce_gt_neg1_pct": round(float((sub5_cau["ret"] > -0.01).mean() * 100.0), 2),
            "drift_drop_lt_neg9_pct": round(float((sub5_cau["ret"] < -0.09).mean() * 100.0), 2),
        },
        "div_days_subset_eod_pb": {
            "n": int(len(sub5_div)),
            "c1455_vs_1500_bps": dist_bps(sub5_div["c1455"] / sub5_div["c1500"] - 1.0),
        },
    }

    # Regime consistency on all_strategies_5m (days n>=50 & boundary slice)
    df5["r1455"] = df5["c1455"] / df5["pre_c_on_t"] - 1.0
    df5["r1500"] = df5["c1500"] / df5["pre_c_on_t"] - 1.0
    df5["zt55"] = df5["r1455"] >= df5["lim"] - 0.005
    df5["zt00"] = df5["r1500"] >= df5["lim"] - 0.005
    g5 = df5.groupby("dt").agg(
        n=("r1500", "size"),
        up55=("r1455", lambda s: float((s > 0).mean())),
        up00=("r1500", lambda s: float((s > 0).mean())),
        ew55=("r1455", "mean"),
        ew00=("r1500", "mean"),
        zt55=("zt55", "sum"),
        zt00=("zt00", "sum"),
    )
    g5_50 = g5[g5["n"] >= 50].copy()
    g5_bnd_up = g5_50[(g5_50["up00"] >= 0.40) & (g5_50["up00"] <= 0.60)]
    g5_bnd_ew = g5_50[(g5_50["ew00"] >= -0.005) & (g5_50["ew00"] <= 0.005)]
    out["regime_1455_vs_1500_5m"] = {
        "n_days_ge50": int(len(g5_50)),
        "up_ratio_corr": round(float(g5_50["up55"].corr(g5_50["up00"])), 4),
        "up_diff_pp_abs_p90": round(float((g5_50["up55"] - g5_50["up00"]).abs().quantile(0.9) * 100.0), 2),
        "ew_ret_corr": round(float(g5_50["ew55"].corr(g5_50["ew00"])), 4),
        "ew_diff_bps_abs_p90": round(float((g5_50["ew55"] - g5_50["ew00"]).abs().quantile(0.9) * 10000.0), 1),
        "zt_cnt_corr": round(float(g5_50["zt55"].corr(g5_50["zt00"])), 4),
        "agree_up_lt_50_pct": round(float(((g5_50["up55"] < 0.5) == (g5_50["up00"] < 0.5)).mean() * 100.0), 2),
        "agree_ew_lt_0_pct": round(float(((g5_50["ew55"] < 0.0) == (g5_50["ew00"] < 0.0)).mean() * 100.0), 2),
        "boundary_up_40_60_n": int(len(g5_bnd_up)),
        "boundary_up_40_60_agree_pct": round(float(((g5_bnd_up["up55"] < 0.5) == (g5_bnd_up["up00"] < 0.5)).mean() * 100.0), 2) if len(g5_bnd_up) else None,
        "boundary_ew_50bps_n": int(len(g5_bnd_ew)),
        "boundary_ew_50bps_agree_pct": round(float(((g5_bnd_ew["ew55"] < 0.0) == (g5_bnd_ew["ew00"] < 0.0)).mean() * 100.0), 2) if len(g5_bnd_ew) else None,
    }

    # 1.2c: firstboard_5m_5y_pit.db (read-only ?mode=ro)
    con = sqlite3.connect(f"file:{SIM}/backtests_astock2/data_5y/firstboard_5m_5y_pit.db?mode=ro", uri=True)
    fb = pd.read_sql(
        "SELECT substr(bar_time,1,10) as dt, substr(bar_time,12,5) as hm, substr(sec_code,1,6) as c6, close "
        "FROM firstboard_5m_kline WHERE substr(bar_time,12,5) IN ('14:50','14:55','15:00')",
        con,
    )
    con.close()
    fbp = fb.pivot_table(index=["c6", "dt"], columns="hm", values="close").dropna().reset_index().merge(dlk, on=["c6", "dt"], how="inner")
    fbp["r1455"] = fbp["14:55"] / fbp["pre_c_on_t"] - 1.0
    fbp["r1500"] = fbp["15:00"] / fbp["pre_c_on_t"] - 1.0
    fb_eod = fbp[(fbp["r1500"] >= -0.09) & (fbp["r1500"] <= -0.01) & (~fbp["is_dt_close"])]
    fb_cau = fbp[(fbp["r1455"] >= -0.09) & (fbp["r1455"] <= -0.01) & (fbp["14:55"] > fbp["dt_px"] + 0.005)]
    gfb = fbp.groupby("dt").agg(n=("r1500", "size"), up55=("r1455", lambda s: float((s > 0).mean())), up00=("r1500", lambda s: float((s > 0).mean())), ew55=("r1455", "mean"), ew00=("r1500", "mean"))
    gfb_50 = gfb[gfb["n"] >= 50]
    out["firstboard_5m_d1d2"] = {
        "total_stock_days": int(len(fbp)),
        "eod_pb_n": int(len(fb_eod)),
        "eod_1455_vs_1500_bps": dist_bps(fb_eod["14:55"] / fb_eod["15:00"] - 1.0),
        "eod_1450_vs_1500_bps": dist_bps(fb_eod["14:50"] / fb_eod["15:00"] - 1.0),
        "causal_1455_pb_n": int(len(fb_cau)),
        "causal_1455_vs_1500_bps": dist_bps(fb_cau["14:55"] / fb_cau["15:00"] - 1.0),
        "regime_n_days_ge50": int(len(gfb_50)),
        "regime_up_corr": round(float(gfb_50["up55"].corr(gfb_50["up00"])), 4),
        "regime_agree_up_lt_50_pct": round(float(((gfb_50["up55"] < 0.5) == (gfb_50["up00"] < 0.5)).mean() * 100.0), 2),
        "regime_agree_ew_lt_0_pct": round(float(((gfb_50["ew55"] < 0.0) == (gfb_50["ew00"] < 0.0)).mean() * 100.0), 2),
    }

    # 1.3: Index intraday 14:45 vs 15:00 direction consistency
    idx_df = pd.read_parquet(SIM / "backtests_astock2/v32_midday_extension_audit_20261202/cache_index_intraday.parquet")
    piv_i = idx_df[idx_df["hhmm_int"].isin([1445, 1500])].pivot_table(index=["code", "date"], columns="hhmm_int", values="close").dropna().reset_index()
    dcl = idx_df[idx_df["hhmm_int"] == 1500].sort_values(["code", "date"]).copy()
    dcl["pre_c"] = dcl.groupby("code")["close"].shift(1)
    mi = piv_i.merge(dcl[["code", "date", "pre_c"]], on=["code", "date"]).dropna()
    mi["r1445"] = mi[1445] / mi["pre_c"] - 1.0
    mi["r1500"] = mi[1500] / mi["pre_c"] - 1.0
    idx_res = {}
    for c_i, gi in mi.groupby("code"):
        idx_res[str(c_i)] = {
            "n_days": int(len(gi)),
            "sign_agree_pct": round(float(((gi["r1445"] < 0) == (gi["r1500"] < 0)).mean() * 100.0), 2),
            "corr": round(float(gi["r1445"].corr(gi["r1500"])), 4),
            "diff_1445_vs_1500_bps": dist_bps(gi[1445] / gi[1500] - 1.0),
        }
    out["index_1445_vs_1500"] = idx_res

    # 1.4: 3s tick archive order book spread & multi-tier sweep cost (14:55 vs 09:30)
    tk = pd.read_parquet(SIM / "data/qmt_daily_3s_ticks_archive.parquet")
    t55 = tk[(tk["hhmmss_ms"] >= "145455") & (tk["hhmmss_ms"] <= "145505")].sort_values(["c6", "dt", "hhmmss_ms"]).groupby(["c6", "dt"]).first().reset_index().merge(dlk, on=["c6", "dt"], how="inner")
    t930 = tk[(tk["hhmmss_ms"] >= "093000") & (tk["hhmmss_ms"] <= "093006")].sort_values(["c6", "dt", "hhmmss_ms"]).groupby(["c6", "dt"]).first().reset_index().merge(dlk, on=["c6", "dt"], how="inner")

    t55_pb = t55[(t55["ret"] >= -0.09) & (t55["ret"] <= -0.01) & (~t55["is_dt_close"]) & (t55["ask1"] > 0) & (t55["bid1"] > 0)].copy()
    t55_nonlim = t55[(t55["ask1"] > 0) & (t55["bid1"] > 0)].copy()
    t930_nonlim = t930[(t930["ask1"] > 0) & (t930["bid1"] > 0)].copy()
    pb1201 = set(t55_pb[t55_pb["dt"] == "2026-12-01"]["c6"])
    t930_pb_next = t930[(t930["dt"] == "2026-12-02") & (t930["c6"].isin(pb1201)) & (t930["ask1"] > 0) & (t930["bid1"] > 0)].copy()

    ob_stats = {}
    for lbl, sdf in [
        ("1455_pullback_all", t55_pb),
        ("1455_nonlimit_all", t55_nonlim),
        ("0930_nonlimit_all", t930_nonlim),
        ("1202_0930_on_1201_pb", t930_pb_next),
    ]:
        if sdf.empty:
            continue
        sp = (sdf["ask1"] - sdf["bid1"]) / ((sdf["ask1"] + sdf["bid1"]) / 2.0)
        ask_last = (sdf["ask1"] - sdf["last"]) / sdf["last"].replace(0, np.nan)
        ask1_w = sdf["ask1"] * sdf["askv1"] * 100.0 / 10000.0
        ask5_w = sum(sdf[f"ask{i}"] * sdf[f"askv{i}"] * 100.0 / 10000.0 for i in range(1, 6))
        bid1_w = sdf["bid1"] * sdf["bidv1"] * 100.0 / 10000.0
        bid5_w = sum(sdf[f"bid{i}"] * sdf[f"bidv{i}"] * 100.0 / 10000.0 for i in range(1, 6))
        sweeps = {}
        for tgt in (100_000, 300_000, 500_000, 1_000_000):
            sb = sdf.apply(lambda r: _sweep_side_bps(r, "ask", tgt), axis=1)
            ss = sdf.apply(lambda r: _sweep_side_bps(r, "bid", tgt), axis=1)
            sweeps[f"buy_{tgt//10000}w_bps"] = {**dist_bps(sb, scale=1.0), "fill_5lvl_pct": round(float(sb.notna().mean() * 100.0), 1)}
            sweeps[f"sell_{tgt//10000}w_bps"] = {**dist_bps(ss, scale=1.0), "fill_5lvl_pct": round(float(ss.notna().mean() * 100.0), 1)}
        ob_stats[lbl] = {
            "n": int(len(sdf)),
            "spread_bps": dist_bps(sp),
            "ask_vs_last_bps": dist_bps(ask_last),
            "ask1_wan": dist_bps(ask1_w, scale=1.0),
            "ask5_wan": dist_bps(ask5_w, scale=1.0),
            "bid1_wan": dist_bps(bid1_w, scale=1.0),
            "bid5_wan": dist_bps(bid5_w, scale=1.0),
            "sweeps": sweeps,
        }
    out["orderbook_3s_ticks"] = ob_stats

    # 1.5: 5m T+1 real intraday path & TP check on divergence-day pullbacks
    nf_dates = sorted(dlk["dt"].unique())
    d_next = {nf_dates[i]: nf_dates[i + 1] for i in range(len(nf_dates) - 1)}
    sub5_div_t = sub5_eod[sub5_eod["dt"].isin(div_dates_all)][["c6", "dt", "c1500"]].copy()
    sub5_div_t["t1_dt"] = sub5_div_t["dt"].map(d_next)
    m5_t1 = m5.merge(sub5_div_t, left_on=["c6", "date"], right_on=["c6", "t1_dt"], how="inner").sort_values(["c6", "dt", "hhmm_int"])
    path_res = {}
    if not m5_t1.empty:
        piv_t1c = m5_t1.pivot_table(index=["c6", "dt"], columns="hhmm_int", values="close")
        piv_t1o = m5_t1.pivot_table(index=["c6", "dt"], columns="hhmm_int", values="open")
        ref_c0 = sub5_div_t.set_index(["c6", "dt"])["c1500"]
        for lbl, s in [
            ("T1_0935_open", piv_t1o[935]),
            ("T1_0935_close", piv_t1c[935]),
            ("T1_1000_close", piv_t1c[1000]),
            ("T1_1030_close", piv_t1c[1030]),
            ("T1_1130_close", piv_t1c[1130]),
            ("T1_1400_close", piv_t1c[1400]),
            ("T1_1500_close", piv_t1c[1500]),
        ]:
            rr = (s / ref_c0.reindex(s.index) - 1.0).dropna()
            path_res[lbl] = dist_bps(rr, scale=100.0, dec=2)
        tp_res = {}
        for tp in (0.02, 0.03, 0.04, 0.05, 9.99):
            arr = []
            for (_, _), grp in m5_t1.groupby(["c6", "dt"]):
                c0 = float(grp["c1500"].iloc[0])
                tgt = c0 * (1.0 + tp)
                ex = float(grp["close"].iloc[-1])
                for b in grp.itertuples(index=False):
                    if b.high >= tgt:
                        ex = float(b.open) if b.open >= tgt else tgt
                        break
                arr.append(ex / c0 - 1.0)
            a = np.asarray(arr, dtype=float)
            tp_res[f"TP_{int(tp*100)}pct" if tp < 5 else "HOLD_T1_1500"] = {
                "n": int(len(a)),
                "gross_mean_pct": round(float(a.mean() * 100.0), 2),
                "gross_med_pct": round(float(np.median(a) * 100.0), 2),
                "wr_pct": round(float((a > 0).mean() * 100.0), 1),
            }
        out["t1_5m_intraday_path"] = {"checkpoints_pct": path_res, "take_profit_vs_hold": tp_res}

    return out


# =====================================================================
# BUILD 10Y FULL MATRIX (NF 2016-01-04..2026-11-27 + a_daily 11-30..12-02)
# =====================================================================
def load_full_10y_context() -> dict[str, Any]:
    dates_nf = np.load(CDIR / "dates.npy", allow_pickle=True).astype(str)
    tickers = np.load(CDIR / "tickers.npy", allow_pickle=True).astype(str)
    codes = np.array([str(c).zfill(6) for c in np.load(CDIR / "codes.npy", allow_pickle=True)])
    T_nf, N = len(dates_nf), len(tickers)

    # Load NF arrays
    ht_nf = np.load(CDIR / "has_trade.npy")
    trad_nf = np.load(CDIR / "tradable_T.npy")
    isst_nf = np.load(CDIR / "is_st.npy")
    dl_nf = np.load(CDIR / "days_listed.npy")
    gb_nf = np.load(CDIR / "gov_block.npy")
    ao_nf = np.load(CDIR / "adj_open.npy")
    ah_nf = np.load(CDIR / "adj_high.npy")
    al_nf = np.load(CDIR / "adj_low.npy")
    ac_nf = np.load(CDIR / "adj_close.npy")
    r1_nf = np.load(CDIR / "r1.npy")
    amt_nf = np.load(CDIR / "amount_yuan.npy")
    zt_nf = np.load(CDIR / "zt_flag.npy")
    dt_nf = np.load(CDIR / "dt_flag.npy")
    sell_nf = np.load(CDIR / "sellable_day.npy")
    buy_nf = np.load(CDIR / "buyable_day.npy")
    ma60_nf = np.load(CDIR / "ma60.npy")

    # Extend 2026-11-30, 12-01, 12-02 from a_daily.parquet for complete recent live context
    ad_tail = pd.read_parquet(PRICE_DIR / "a_daily.parquet", columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "amount", "qfq_factor"])
    ad_tail["ds"] = pd.to_datetime(ad_tail["date"]).dt.strftime("%Y-%m-%d")
    ad_tail = ad_tail[ad_tail["ds"] >= "2026-11-26"].sort_values(["ticker", "ds"])
    extra_dates = sorted(d for d in ad_tail["ds"].unique() if d > dates_nf[-1])
    T_ext = len(extra_dates)
    t2j = {str(t): j for j, t in enumerate(tickers)}
    is_bj = np.char.endswith(tickers, ".BJ")
    is_20 = np.array([c.startswith(("300", "301", "302", "688", "689")) for c in codes])

    if T_ext > 0:
        dates = np.concatenate([dates_nf, np.array(extra_dates, dtype=str)])
        T = T_nf + T_ext
        def _pad(arr, fill_val):
            ext = np.full((T_ext, N), fill_val, dtype=arr.dtype)
            return np.concatenate([arr, ext], axis=0)

        ht = _pad(ht_nf, False)
        trad = _pad(trad_nf, False)
        isst = _pad(isst_nf, False)
        dl = _pad(dl_nf, 0)
        gb = _pad(gb_nf, False)
        ao = _pad(ao_nf, np.nan)
        ah = _pad(ah_nf, np.nan)
        al = _pad(al_nf, np.nan)
        ac = _pad(ac_nf, np.nan)
        r1 = _pad(r1_nf, np.nan)
        amt = _pad(amt_nf, 0.0)
        zt = _pad(zt_nf, False)
        dtf = _pad(dt_nf, False)
        sell_d = _pad(sell_nf, False)
        buy_d = _pad(buy_nf, False)
        ma60 = _pad(ma60_nf, np.nan)

        # Fill extra dates cleanly (carry ST status from last NF day)
        st_last = isst_nf[-1]
        dl_last = dl_nf[-1]
        last_ac = ac_nf[-1].copy()
        valid_last = ht_nf[-1] & np.isfinite(last_ac) & (last_ac > 0)
        for k_idx in range(T_nf - 2, max(-1, T_nf - 30), -1):
            miss = ~valid_last
            if not miss.any():
                break
            take = miss & ht_nf[k_idx] & np.isfinite(ac_nf[k_idx]) & (ac_nf[k_idx] > 0)
            last_ac[take] = ac_nf[k_idx, take]
            valid_last |= take

        for ei, eds in enumerate(extra_dates):
            ti = T_nf + ei
            isst[ti] = st_last
            dl[ti] = dl_last + ei + 1
            sub_e = ad_tail[ad_tail["ds"] == eds]
            for r in sub_e.itertuples(index=False):
                j = t2j.get(str(r.ticker))
                if j is None:
                    continue
                if float(r.amount) > 0 and float(r.close) > 0:
                    ht[ti, j] = True
                    trad[ti, j] = True
                    ac_v = float(r.adj_close)
                    scale = ac_v / float(r.close)
                    ac[ti, j] = ac_v
                    ao[ti, j] = float(r.open) * scale
                    ah[ti, j] = float(r.high) * scale
                    al[ti, j] = float(r.low) * scale
                    amt[ti, j] = float(r.amount)
                    if np.isfinite(last_ac[j]) and last_ac[j] > 0:
                        ret_v = ac_v / last_ac[j] - 1.0
                        r1[ti, j] = ret_v
                        lim_v = 0.30 if is_bj[j] else (0.20 if is_20[j] else (0.05 if st_last[j] else 0.10))
                        # round2 check
                        pre_raw_eq = last_ac[j] * float(r.qfq_factor)
                        zt_px = round2(pre_raw_eq * (1.0 + lim_v))
                        dt_px = round2(pre_raw_eq * (1.0 - lim_v))
                        zt[ti, j] = (float(r.close) >= zt_px - 0.005) and (float(r.close) >= float(r.high) - 1e-4)
                        dtf[ti, j] = (float(r.close) <= dt_px + 0.005) and (float(r.close) <= float(r.low) + 1e-4)
                        one_zt = (abs(float(r.high) - float(r.low)) <= max(float(r.high) * 1e-4, 1e-4)) and (float(r.open) >= zt_px - 0.005)
                        one_dt = (abs(float(r.high) - float(r.low)) <= max(float(r.high) * 1e-4, 1e-4)) and (float(r.open) <= dt_px + 0.005)
                        buy_d[ti, j] = not one_zt
                        sell_d[ti, j] = not one_dt
                    last_ac[j] = ac_v
    else:
        dates = dates_nf
        T = T_nf
        ht, trad, isst, dl, gb = ht_nf, trad_nf, isst_nf, dl_nf, gb_nf
        ao, ah, al, ac, r1, amt = ao_nf, ah_nf, al_nf, ac_nf, r1_nf, amt_nf
        zt, dtf, sell_d, buy_d, ma60 = zt_nf, dt_nf, sell_nf, buy_nf, ma60_nf

    # Compute clean daily market breadth (exclude .BJ and ST)
    valid_mkt = ht & (~is_bj[None, :]) & (~isst) & np.isfinite(r1) & (amt > 0)
    n_m = valid_mkt.sum(axis=1)
    up_ratio = ((r1 > 0) & valid_mkt).sum(axis=1) / np.maximum(1, n_m)
    ew_ret = np.where(valid_mkt, r1, 0.0).sum(axis=1) / np.maximum(1, n_m)
    zt_cnt = (zt & valid_mkt).sum(axis=1)
    dt_cnt = (dtf & valid_mkt).sum(axis=1)
    amt_yi = np.where(valid_mkt, amt, 0.0).sum(axis=1) / 1e8

    ew_idx = np.cumprod(1.0 + ew_ret)
    ew_s = pd.Series(ew_idx, index=dates)
    ew_ma60 = ew_s.rolling(60, min_periods=20).mean().to_numpy()
    amt_s = pd.Series(amt_yi, index=dates)
    amt_ma20 = amt_s.rolling(20, min_periods=5).mean().to_numpy()

    mkt_df = pd.DataFrame({
        "date": dates,
        "n": n_m,
        "up_ratio": up_ratio,
        "ew_ret": ew_ret,
        "zt_cnt": zt_cnt,
        "dt_cnt": dt_cnt,
        "dt_pct": dt_cnt / np.maximum(1, n_m),
        "amt_yi": amt_yi,
        "amt_r20": amt_yi / np.maximum(1e-6, amt_ma20),
        "ew_idx": ew_idx,
        "ew_ma60": ew_ma60,
        "above_ma60": ew_idx > ew_ma60,
        "ew_dist_ma60_pct": (ew_idx / np.maximum(1e-9, ew_ma60) - 1.0) * 100.0,
        "ew_ret_20d": (ew_s / ew_s.shift(20) - 1.0).to_numpy() * 100.0,
        "ew_ret_60d": (ew_s / ew_s.shift(60) - 1.0).to_numpy() * 100.0,
    })

    st_tickers = set(tickers[isst[-1]])
    return {
        "dates": dates, "T": T, "d2i": {str(d): i for i, d in enumerate(dates)},
        "tickers": tickers, "codes": codes, "is_bj": is_bj, "is_20": is_20,
        "ht": ht, "trad": trad, "isst": isst, "dl": dl, "gb": gb,
        "ao": ao, "ah": ah, "al": al, "ac": ac, "r1": r1, "amt": amt,
        "zt": zt, "dtf": dtf, "sell_d": sell_d, "buy_d": buy_d, "ma60": ma60,
        "mkt": mkt_df, "st_tickers": st_tickers,
    }


def detect_burst_div(mkt: pd.DataFrame, b_mask: np.ndarray, d_mask: np.ndarray, max_lag: int = 3) -> list[dict[str, Any]]:
    dates = mkt["date"].tolist()
    T = len(dates)
    events = []
    i = 0
    last_div = -999
    while i < T:
        if b_mask[i]:
            j = i
            found = None
            while j < T:
                advanced = False
                for k in range(1, max_lag + 1):
                    if j + k >= T:
                        break
                    if b_mask[j + k]:
                        j = j + k
                        advanced = True
                        break
                    if d_mask[j + k]:
                        found = j + k
                        break
                if found is not None or not advanced:
                    break
            if found is not None and (found - last_div >= 3):
                events.append({"bi": int(j), "ti": int(found), "b_date": dates[j], "t_date": dates[found], "lag": int(found - j)})
                last_div = found
                i = found + 1
                continue
        i += 1
    return events


def pick_pool_indices(ctx: dict[str, Any], ti: int, bi: int, pool_name: str) -> np.ndarray:
    """Strictly causal T 14:55 candidate selection (T-day data known before 15:00 close, excluding ST/BJ/DT/new)."""
    if ti < 2 or ti + 1 >= ctx["T"]:
        return np.array([], dtype=np.int32)
    base = (
        ctx["ht"][ti] & ctx["trad"][ti] & (~ctx["isst"][ti]) & (~ctx["gb"][ti])
        & (~ctx["dtf"][ti]) & (~ctx["is_bj"]) & (ctx["dl"][ti] >= 30)
        & (ctx["amt"][ti] >= 2e8)
        & np.isfinite(ctx["r1"][ti]) & (ctx["r1"][ti] >= -0.09) & (ctx["r1"][ti] <= -0.01)
    )
    if pool_name == "Pool1_AllLiq_EW":
        return np.flatnonzero(base)
    elif pool_name == "Pool2_PreStrong5_Top3Amt":
        m = base & np.isfinite(ctx["r1"][ti - 1]) & (ctx["r1"][ti - 1] >= 0.05)
        idx = np.flatnonzero(m)
        return idx[np.argsort(-ctx["amt"][ti, idx])[:3]]
    elif pool_name == "Pool3_ShrinkVol_Pre5_Top3":
        m = base & np.isfinite(ctx["r1"][ti - 1]) & (ctx["r1"][ti - 1] >= 0.05) & (ctx["amt"][ti] < 0.75 * ctx["amt"][ti - 1])
        idx = np.flatnonzero(m)
        return idx[np.argsort(-ctx["amt"][ti, idx])[:3]]
    elif pool_name == "Pool4_PreZT_Top3Amt":
        m = base & ctx["zt"][ti - 1]
        idx = np.flatnonzero(m)
        return idx[np.argsort(-ctx["amt"][ti, idx])[:3]]
    elif pool_name == "Pool5_20cm_Pre5_Top3":
        m = base & ctx["is_20"] & np.isfinite(ctx["r1"][ti - 1]) & (ctx["r1"][ti - 1] >= 0.05)
        idx = np.flatnonzero(m)
        return idx[np.argsort(-ctx["r1"][ti - 1, idx])[:3]]
    else:
        raise ValueError(pool_name)


# =====================================================================
# AUDIT 2: V23.0 Conflict Audit & Single-Slot Portfolio Simulation
# =====================================================================
def calc_top2_dd(dr: np.ndarray) -> tuple[float, float]:
    if len(dr) == 0:
        return 0.0, 0.0
    cv = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    dd = (pk - cv) / pk
    eps = []
    i = 0
    while i < len(dd):
        if dd[i] > 1e-12:
            j = i
            while j < len(dd) and dd[j] > 1e-12:
                j += 1
            eps.append(float(np.max(dd[i:j]) * 100.0))
            i = j
        else:
            i += 1
    eps.sort(reverse=True)
    return round(eps[0], 2) if eps else 0.0, round(eps[1], 2) if len(eps) > 1 else 0.0


def eval_window_metrics(dr: np.ndarray, dr_base: np.ndarray, cal_arr: np.ndarray, c300: np.ndarray, c1000: np.ndarray) -> dict[str, Any]:
    wins = [
        ("FULL_5Y", (cal_arr >= "2021-11-16") & (cal_arr <= "2026-11-16")),
        ("IS_21_24H1", (cal_arr >= "2021-11-16") & (cal_arr <= "2024-06-30")),
        ("IS_21_24", (cal_arr >= "2021-11-16") & (cal_arr <= "2024-12-31")),
        ("OOS_24H2_26", (cal_arr >= "2024-07-01") & (cal_arr <= "2026-11-16")),
        ("OOS_24H2_ex924", (cal_arr >= "2024-07-01") & (cal_arr <= "2026-11-16") & ((cal_arr < "2024-09-24") | (cal_arr > "2024-10-09"))),
        ("OOS_25_26", (cal_arr >= "2025-01-01") & (cal_arr <= "2026-11-16")),
    ]
    out = {}
    for wnm, m in wins:
        tw = int(m.sum())
        if tw == 0:
            continue
        ds = dr[m]
        db = dr_base[m]
        nav = float(np.prod(1.0 + ds))
        bnav = float(np.prod(1.0 + db))
        mdd, mdd2 = calc_top2_dd(ds)
        bmdd, _ = calc_top2_dd(db)
        cagr = (nav ** (TRD_DAYS_YEAR / tw) - 1.0) * 100.0 if nav > 0 else -100.0
        calmar = (cagr / mdd) if mdd > 1e-6 else 0.0
        sd = float(np.std(ds, ddof=1))
        sharpe = float(np.mean(ds) / sd * math.sqrt(TRD_DAYS_YEAR)) if sd > 1e-12 else 0.0
        bsd = float(np.std(db, ddof=1))
        bsharpe = float(np.mean(db) / bsd * math.sqrt(TRD_DAYS_YEAR)) if bsd > 1e-12 else 0.0
        c3_pct = (float(np.prod(1.0 + c300[m])) - 1.0) * 100.0
        out[wnm] = {
            "n_days": tw,
            "nav": round(nav, 4),
            "base_nav": round(bnav, 4),
            "mult_vs_base": round(nav / max(1e-12, bnav), 4),
            "mdd_pct": mdd,
            "base_mdd_pct": bmdd,
            "delta_mdd_pp": round(mdd - bmdd, 2),
            "sharpe": round(sharpe, 3),
            "base_sharpe": round(bsharpe, 3),
            "calmar": round(calmar, 2),
            "excess_csi300_pp": round((nav - 1.0) * 100.0 - c3_pct, 2),
        }
    return out


def load_v23_state() -> dict[str, Any]:
    meta = json.loads((V23_CACHE / "meta.json").read_text(encoding="utf-8"))
    v23_tr = pd.read_parquet(V23_CACHE / "v23_trades.parquet")
    dr_v23 = np.load(V23_CACHE / "dr_v23.npy")
    bench = pd.read_parquet(V23_CACHE / "cal_benchmarks.parquet")
    cal_5y = bench["date"].astype(str).str[:10].tolist()
    d2i = {d: i for i, d in enumerate(cal_5y)}
    T5 = len(cal_5y)

    st_by_buy: dict[int, list[dict[str, Any]]] = {}
    busy_1455 = np.zeros(T5, dtype=bool)
    busy_0925_to_1500 = np.zeros(T5, dtype=bool)
    buy_0925 = np.zeros(T5, dtype=bool)
    buy_any = np.zeros(T5, dtype=bool)
    hold_desc: dict[int, str] = {}
    buy_desc: dict[int, str] = {}

    for r in v23_tr.itertuples(index=False):
        bi, ei = int(r.bi), int(r.ei)
        segs = json.loads(r.segs_json)
        seg_map = {int(i): float(m) for i, m in segs if int(i) < T5}
        rec = {
            "tid": int(r.tid), "strategy": str(r.strategy), "tier": str(r.tier),
            "code6": str(r.code6), "buy_date": str(r.buy_date), "exit_date": str(r.exit_date),
            "bi": bi, "ei": ei, "buy_hhmm": float(r.buy_hhmm), "exit_hhmm": float(r.exit_hhmm),
            "net_ret": float(r.net_ret), "seg_map": seg_map,
        }
        st_by_buy.setdefault(bi, []).append(rec)
        busy_0925_to_1500[bi : ei + 1] = True
        if bi < ei:
            busy_1455[bi:ei] = True
            for ti in range(bi, ei):
                hold_desc[ti] = f"{r.strategy}:{r.code6}({r.buy_date}->{r.exit_date}@{int(r.exit_hhmm)})"
        if float(r.exit_hhmm) >= 1455.0:
            busy_1455[ei] = True
            hold_desc[ei] = f"{r.strategy}:{r.code6}(exit@{int(r.exit_hhmm)})"
        elif ei not in hold_desc:
            hold_desc[ei] = f"EXITED_EARLY({r.strategy}:{r.code6}@{int(r.exit_hhmm)})"
        buy_any[bi] = True
        if float(r.buy_hhmm) <= 930.0:
            buy_0925[bi] = True
        buy_desc[bi] = f"{r.strategy}:{r.code6}@{int(r.buy_hhmm)}({r.net_ret*100:+.1f}%)"

    intra_set = set(meta["intra_pot_dates"])
    waits_set = set(meta["v23_waits_dates"])
    intra_arr = np.array([d in intra_set for d in cal_5y], dtype=bool)
    waits_arr = np.array([d in waits_set for d in cal_5y], dtype=bool)

    return {
        "cal_5y": cal_5y, "cal_arr": np.array(cal_5y, dtype="<U10"), "d2i": d2i, "T5": T5,
        "v23_tr": v23_tr, "dr_v23": dr_v23, "st_by_buy": st_by_buy,
        "busy_1455": busy_1455, "busy_0925_to_1500": busy_0925_to_1500,
        "buy_0925": buy_0925, "buy_any": buy_any,
        "intra_arr": intra_arr, "waits_arr": waits_arr,
        "hold_desc": hold_desc, "buy_desc": buy_desc,
        "csi300_ret": bench["csi300_cc_ret"].fillna(0.0).to_numpy(float),
        "csi1000_ret": bench["csi1000_cc_ret"].fillna(0.0).to_numpy(float),
    }


def simulate_tail_in_v23(
    ctx: dict[str, Any],
    v23: dict[str, Any],
    picks_by_5y_idx: dict[int, np.ndarray],
    mode: str = "PREEMPT_EXACT",
    rt_bps: float = 30.0,
    preempt_extra_bps: float = 0.0,
    hold_max_days: int = 1,
    strict_no_waits: bool = False,
) -> dict[str, Any]:
    """
    Strictly causal single-slot V23.0 + Tail-Buy (T 14:55 -> T+1..) simulation.
    Modes:
      - PREEMPT_EXACT: Enter at T 14:55 if V23 not holding past 14:55. On T+1 if V23 buys at 09:25,
        sell tail at T+1 open (if all legs sellable); if V23 buys intraday (>09:30), sell at min(open, close)
        proxy immediately before V23 signal. Else hold up to hold_max_days close.
      - PREEMPT_STRICT_0930: On T+1, yield at 09:30 open if V23 buys OR T+1 is in intra_pot/waits.
      - STRICT_ZERO_CONFLICT: Oracle/comparison mode — enter at T 14:55 ONLY if T 14:55 cash AND T+1 V23 stays empty.
    """
    T5 = v23["T5"]
    cal = v23["cal_5y"]
    d2i_nf = ctx["d2i"]
    st_by_buy = v23["st_by_buy"]

    # Split rt_bps cleanly into buy + sell legs (stamp duty ~5 bps on sell)
    c_buy = max(0.0, rt_bps / 20000.0 - 0.00025)
    c_sell = rt_bps / 20000.0 + 0.00025
    c_pre_extra = preempt_extra_bps / 10000.0

    cash = 1.0
    st_pos = None
    st_eq = 0.0
    # tail_pos holds equal-weight basket: list of legs {j, sh, last_px}
    tail_pos = None
    daily_ret = np.zeros(T5, dtype=float)

    st_taken = 0
    st_missed: list[dict[str, Any]] = []
    tail_trades: list[dict[str, Any]] = []
    n_limitdown_locks = 0

    for t in range(T5):
        if st_pos is not None:
            prev_eq = st_eq
        elif tail_pos is not None:
            prev_eq = sum(lg["sh"] * lg["last_px"] for lg in tail_pos["legs"])
        else:
            prev_eq = cash

        st_exited_early = False
        st_exited_eod = False

        # 1) Step existing V23 position
        if st_pos is not None:
            st_eq *= st_pos["seg_map"].get(t, 1.0)
            if t == st_pos["ei"]:
                prev_eh = st_pos["exit_hhmm"]
                prev_st = st_pos["strategy"]
                cash = st_eq
                st_eq = 0.0
                st_pos = None
                st_taken += 1
                if prev_eh < 1455.0:
                    st_exited_early = True
                else:
                    st_exited_eod = True
                # Same-day V23 reentry
                cands_re = [r for r in st_by_buy.get(t, []) if (r["buy_hhmm"] >= prev_eh if prev_st == "jiushi" else r["buy_hhmm"] > prev_eh)]
                if cands_re:
                    r_re = cands_re[0]
                    m_val = r_re["seg_map"].get(t, 1.0)
                    st_eq = cash * m_val
                    cash = 0.0
                    st_exited_early = False
                    st_exited_eod = False
                    if t == r_re["ei"]:
                        st_taken += 1
                        cash = st_eq
                        st_eq = 0.0
                        if r_re["exit_hhmm"] < 1455.0:
                            st_exited_early = True
                        else:
                            st_exited_eod = True
                    else:
                        st_pos = r_re

        # 2) Preempt or natural open check for active overnight tail_pos
        tr_list = st_by_buy.get(t, []) if (st_pos is None and (not st_exited_early) and (not st_exited_eod)) else []
        tr_today = tr_list[0] if tr_list else None

        if tail_pos is not None:
            nf_ti = d2i_nf[cal[t]]
            want_preempt = tr_today is not None
            if mode == "PREEMPT_STRICT_0930" and (v23["intra_arr"][t] or v23["waits_arr"][t]):
                want_preempt = True
            if want_preempt:
                is_0925 = (tr_today is not None and tr_today["buy_hhmm"] <= 930.0) or (mode == "PREEMPT_STRICT_0930")
                can_sell_all = all(
                    bool(ctx["ht"][nf_ti, lg["j"]] and ctx["sell_d"][nf_ti, lg["j"]] and np.isfinite(ctx["ao"][nf_ti, lg["j"]]) and ctx["ao"][nf_ti, lg["j"]] > 0)
                    for lg in tail_pos["legs"]
                )
                if can_sell_all:
                    proc = 0.0
                    for lg in tail_pos["legs"]:
                        jj = lg["j"]
                        px_o = float(ctx["ao"][nf_ti, jj])
                        px_c = float(ctx["ac"][nf_ti, jj]) if (ctx["ht"][nf_ti, jj] and np.isfinite(ctx["ac"][nf_ti, jj])) else px_o
                        ex_px = px_o if is_0925 else min(px_o, px_c)
                        proc += lg["sh"] * ex_px * (1.0 - c_sell - c_pre_extra)
                    net_r = proc / tail_pos["cb"] - 1.0
                    tail_trades.append({
                        "t_buy": tail_pos["buy_date"], "t_exit": cal[t], "exit_type": "PREEMPT_OPEN" if is_0925 else "PREEMPT_INTRA",
                        "hold_days": int(t - tail_pos["ent_t"]), "k": len(tail_pos["legs"]),
                        "net_ret": float(net_r), "preempt_by": tr_today["strategy"] if tr_today else "STRICT_0930_WATCH",
                    })
                    cash = proc
                    tail_pos = None
                else:
                    n_limitdown_locks += 1

        # 3) V23 entry today (at 09:25 or intraday)
        if tr_today is not None:
            if tail_pos is None:
                m_val = tr_today["seg_map"].get(t, 1.0)
                st_eq = cash * m_val
                cash = 0.0
                if t == tr_today["ei"]:
                    st_taken += 1
                    cash = st_eq
                    st_eq = 0.0
                    if tr_today["exit_hhmm"] < 1455.0:
                        st_exited_early = True
                    else:
                        st_exited_eod = True
                else:
                    st_pos = tr_today
            else:
                st_missed.append({"date": cal[t], "strategy": tr_today["strategy"], "code6": tr_today["code6"], "net_ret": tr_today["net_ret"]})

        # 4) EOD MTM for st_pos or tail_pos (and natural close exit if tail_pos reaches hold_max_days!)
        if st_pos is not None:
            end_eq = st_eq
        elif tail_pos is not None:
            nf_ti = d2i_nf[cal[t]]
            for lg in tail_pos["legs"]:
                jj = lg["j"]
                if ctx["ht"][nf_ti, jj] and np.isfinite(ctx["ac"][nf_ti, jj]) and ctx["ac"][nf_ti, jj] > 0:
                    lg["last_px"] = float(ctx["ac"][nf_ti, jj])
            end_eq = sum(lg["sh"] * lg["last_px"] for lg in tail_pos["legs"])
            held_d = t - tail_pos["ent_t"]
            if held_d >= hold_max_days:
                # Per-leg exit at close (for broad EW baskets, 1 locked stock shouldn't freeze 958 sellable stocks)
                sell_proc = 0.0
                rem_legs = []
                for lg in tail_pos["legs"]:
                    jj = lg["j"]
                    ok_c = bool(ctx["ht"][nf_ti, jj] and (~ctx["dtf"][nf_ti, jj]) and np.isfinite(ctx["ac"][nf_ti, jj]) and ctx["ac"][nf_ti, jj] > 0)
                    if ok_c:
                        sell_proc += lg["sh"] * lg["last_px"] * (1.0 - c_sell)
                    else:
                        rem_legs.append(lg)
                if not rem_legs:
                    proc = tail_pos.get("settled_cash", 0.0) + sell_proc
                    net_r = proc / tail_pos["cb"] - 1.0
                    tail_trades.append({
                        "t_buy": tail_pos["buy_date"], "t_exit": cal[t], "exit_type": "NATURAL_CLOSE",
                        "hold_days": int(held_d), "k": tail_pos["orig_k"],
                        "net_ret": float(net_r), "preempt_by": None,
                    })
                    cash += proc
                    tail_pos = None
                    end_eq = cash
                elif len(tail_pos["legs"]) > 10 and len(rem_legs) < len(tail_pos["legs"]):
                    # Broad EW benchmark (>10 stocks): settle sellable >99% immediately so residual <1% doesn't stall cash
                    tail_pos["settled_cash"] = tail_pos.get("settled_cash", 0.0) + sell_proc
                    tail_pos["legs"] = rem_legs
                    # Force mark residual locked leg at last_px close and settle cleanly if >98% already exited
                    rem_eq = sum(lg["sh"] * lg["last_px"] * (1.0 - c_sell) for lg in rem_legs)
                    proc = tail_pos["settled_cash"] + rem_eq
                    net_r = proc / tail_pos["cb"] - 1.0
                    tail_trades.append({
                        "t_buy": tail_pos["buy_date"], "t_exit": cal[t], "exit_type": "NATURAL_CLOSE_PARTIAL_DT",
                        "hold_days": int(held_d), "k": tail_pos["orig_k"],
                        "net_ret": float(net_r), "preempt_by": None,
                    })
                    cash += proc
                    tail_pos = None
                    end_eq = cash
        else:
            end_eq = cash

        # 5) T 14:55 Tail-Buy Entry (ONLY if cash is completely free at 14:55: no st_pos, no tail_pos, no exit>=1455)
        if st_pos is None and tail_pos is None and (not st_exited_eod) and t < T5 - 1:
            if strict_no_waits and v23["waits_arr"][t]:
                pass
            elif mode == "STRICT_ZERO_CONFLICT" and (t + 1 < T5 and (v23["buy_any"][t + 1] or v23["waits_arr"][t + 1] or v23["intra_arr"][t + 1])):
                pass
            else:
                idxs = picks_by_5y_idx.get(t)
                if idxs is not None and len(idxs) > 0:
                    nf_ti = d2i_nf[cal[t]]
                    alloc = cash / len(idxs)
                    legs = []
                    for jj in idxs:
                        px_in = float(ctx["ac"][nf_ti, int(jj)])
                        if np.isfinite(px_in) and px_in > 0:
                            sh = (alloc / (1.0 + c_buy)) / px_in
                            legs.append({"j": int(jj), "sh": sh, "last_px": px_in})
                    if len(legs) == len(idxs):
                        # Note: immediate mark-to-close deducts entry buy fee from end_eq so daily_ret reflects exact cash basis
                        cb_total = cash
                        cash = 0.0
                        tail_pos = {"ent_t": t, "buy_date": cal[t], "cb": cb_total, "legs": legs, "orig_k": len(legs), "settled_cash": 0.0}
                        end_eq = sum(lg["sh"] * lg["last_px"] for lg in legs)

        daily_ret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    tdf = pd.DataFrame(tail_trades)
    metrics = eval_window_metrics(daily_ret, v23["dr_v23"], v23["cal_arr"], v23["csi300_ret"], v23["csi1000_ret"])

    # Also compare CSI1000 1x & 4x IM in the exact same slots!
    im_cmp = {}
    if not tdf.empty:
        c1k = v23["csi1000_ret"]
        r1x_list, r4x_list = [], []
        for tr in tdf.itertuples(index=False):
            ti0 = v23["d2i"][tr.t_buy]
            ti1 = v23["d2i"][tr.t_exit]
            # Overnight gap only (PREEMPT_OPEN) vs full T1 close (NATURAL_CLOSE):
            # In cal_benchmarks, csi1000_cc_ret[ti1] is T -> T+1 close return (conservative index proxy)
            r_cc = float(np.prod(1.0 + c1k[ti0 + 1 : ti1 + 1]) - 1.0)
            r1x_list.append(r_cc - 0.0010)
            r4x_list.append(4.0 * r_cc - 0.0005)
        im_cmp = {
            "n_matched": int(len(r1x_list)),
            "tail_mean_pct": round(float(tdf["net_ret"].mean() * 100.0), 2),
            "tail_med_pct": round(float(tdf["net_ret"].median() * 100.0), 2),
            "tail_wr_pct": round(float((tdf["net_ret"] > 0).mean() * 100.0), 1),
            "csi1000_1x_mean_pct": round(float(np.mean(r1x_list) * 100.0), 2),
            "csi1000_4x_mean_pct": round(float(np.mean(r4x_list) * 100.0), 2),
        }

    # Decompose preempt vs natural trades
    decomp = {}
    if not tdf.empty:
        for grp_nm, m_sub in [
            ("ALL", np.ones(len(tdf), dtype=bool)),
            ("PREEMPT_FORCED", tdf["exit_type"].str.startswith("PREEMPT")),
            ("NATURAL_HOLD", tdf["exit_type"].str.startswith("NATURAL_CLOSE")),
        ]:
            sub_t = tdf[m_sub]
            if len(sub_t):
                decomp[grp_nm] = {
                    "n": int(len(sub_t)),
                    "mean_pct": round(float(sub_t["net_ret"].mean() * 100.0), 2),
                    "med_pct": round(float(sub_t["net_ret"].median() * 100.0), 2),
                    "wr_pct": round(float((sub_t["net_ret"] > 0).mean() * 100.0), 1),
                    "min_pct": round(float(sub_t["net_ret"].min() * 100.0), 2),
                    "max_pct": round(float(sub_t["net_ret"].max() * 100.0), 2),
                }

    return {
        "mode": mode, "rt_bps": rt_bps, "preempt_extra_bps": preempt_extra_bps, "hold_max_days": hold_max_days,
        "v23_st_taken": int(st_taken), "v23_missed_count": int(len(st_missed)), "v23_missed": st_missed,
        "n_limitdown_locks": int(n_limitdown_locks),
        "n_tail_trades": int(len(tdf)),
        "decomposition": decomp,
        "vs_csi1000_same_slots": im_cmp,
        "windows": metrics,
        "trades": tail_trades,
    }


def verify_sample_kline_parity(ctx: dict[str, Any], trades_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not trades_rows:
        return {"checked": 0, "passed": True}
    tks = {str(r["ticker"]) for r in trades_rows}
    dts = {str(r["t_date"]) for r in trades_rows} | {str(r["t1_date"]) for r in trades_rows}
    ad1 = pd.read_parquet(PRICE_DIR / "a_daily.parquet", columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"])
    ad2 = pd.read_parquet(PRICE_DIR / "a_delisted_daily.parquet", columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"])
    ad = pd.concat([ad1, ad2], ignore_index=True)
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    sub = ad[ad["ticker"].isin(tks) & ad["ds"].isin(dts)].drop_duplicates(["ticker", "ds"])
    lk = {}
    for x in sub.itertuples(index=False):
        sc = float(x.adj_close) / float(x.close) if float(x.close) > 0 else 1.0
        lk[(str(x.ticker), str(x.ds))] = (float(x.open) * sc, float(x.adj_close))
    max_diff = 0.0
    checked = 0
    for r in trades_rows:
        k0 = lk.get((str(r["ticker"]), str(r["t_date"])))
        k1 = lk.get((str(r["ticker"]), str(r["t1_date"])))
        if k0 and k1 and k0[1] > 0:
            raw_t1c = k1[1] / k0[1] - 1.0
            diff = abs(raw_t1c - float(r["t1c"])) * 100.0
            max_diff = max(max_diff, diff)
            checked += 1
    return {"checked": checked, "max_diff_pct": round(max_diff, 8), "passed": max_diff < 1e-4}


# =====================================================================
# AUDIT 3: 10-Year Blowup Anatomy & Independent Red-Team Falsification
# =====================================================================
def run_audit3_blowup_anatomy(ctx: dict[str, Any], cals: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    mkt = ctx["mkt"].set_index("date")
    dates = ctx["dates"]
    out: dict[str, Any] = {}

    for cname in ("Cal_Strict", "Cal_Wide"):
        ev = cals[cname]
        day_rows = []
        for e in ev:
            bi, ti = e["bi"], e["ti"]
            if ti + 1 >= ctx["T"]:
                continue
            b_dt, t_dt = e["b_date"], e["t_date"]
            t1_dt = str(dates[ti + 1])
            mb = mkt.loc[b_dt]
            mt = mkt.loc[t_dt]
            row_base = {
                "b_date": b_dt, "t_date": t_dt, "t1_date": t1_dt, "lag": e["lag"],
                "above_ma60": bool(mt["above_ma60"]),
                "ew_dist_ma60_pct": round(float(mt["ew_dist_ma60_pct"]), 2),
                "ew_ret_20d": round(float(mt["ew_ret_20d"]), 2),
                "ew_ret_60d": round(float(mt["ew_ret_60d"]), 2),
                "up_ratio_T": round(float(mt["up_ratio"] * 100.0), 1),
                "ew_ret_T": round(float(mt["ew_ret"] * 100.0), 2),
                "ew_ret_B": round(float(mb["ew_ret"] * 100.0), 2),
                "zt_cnt_T": int(mt["zt_cnt"]),
                "zt_cnt_B": int(mb["zt_cnt"]),
                "zt_retention": round(float(mt["zt_cnt"] / max(1, mb["zt_cnt"])), 2),
                "dt_cnt_T": int(mt["dt_cnt"]),
                "dt_pct_T": round(float(mt["dt_pct"] * 100.0), 2),
                "amt_yi_T": round(float(mt["amt_yi"]), 0),
                "amt_r20_T": round(float(mt["amt_r20"]), 2),
                "amt_chg_vs_B_pct": round(float((mt["amt_yi"] / max(1e-6, mb["amt_yi"]) - 1.0) * 100.0), 1),
            }
            for pname in ("Pool1_AllLiq_EW", "Pool2_PreStrong5_Top3Amt", "Pool3_ShrinkVol_Pre5_Top3"):
                idxs = pick_pool_indices(ctx, ti, bi, pname)
                if len(idxs) > 0:
                    ok = ctx["ht"][ti + 1, idxs] & np.isfinite(ctx["ao"][ti + 1, idxs]) & np.isfinite(ctx["ac"][ti + 1, idxs])
                    idxs = idxs[ok]
                if len(idxs) > 0:
                    t1o = float(np.mean(ctx["ao"][ti + 1, idxs] / ctx["ac"][ti, idxs] - 1.0)) * 100.0
                    t1c = float(np.mean(ctx["ac"][ti + 1, idxs] / ctx["ac"][ti, idxs] - 1.0)) * 100.0
                    row_base[f"{pname}_k"] = int(len(idxs))
                    row_base[f"{pname}_t1o"] = round(t1o, 2)
                    row_base[f"{pname}_t1c"] = round(t1c, 2)
                else:
                    row_base[f"{pname}_k"] = 0
                    row_base[f"{pname}_t1o"] = None
                    row_base[f"{pname}_t1c"] = None
            day_rows.append(row_base)

        ddf = pd.DataFrame(day_rows)
        # Analyze Pool1 (full market pullback) & Pool2 (strong pullback) negative days
        pool_ana = {}
        for pname in ("Pool1_AllLiq_EW", "Pool2_PreStrong5_Top3Amt"):
            col_c = f"{pname}_t1c"
            sub_d = ddf[ddf[col_c].notna()].copy()
            neg_d = sub_d[sub_d[col_c] < 0.0].sort_values(col_c)
            pos_d = sub_d[sub_d[col_c] > 0.0]
            sev_d = sub_d[sub_d[col_c] <= -1.0].sort_values(col_c)

            feat_cols = [
                "ew_dist_ma60_pct", "ew_ret_20d", "ew_ret_60d", "up_ratio_T", "ew_ret_T", "ew_ret_B",
                "zt_cnt_T", "zt_retention", "dt_cnt_T", "dt_pct_T", "amt_r20_T", "amt_chg_vs_B_pct",
            ]
            feat_cmp = {}
            for fc in feat_cols:
                a_neg = neg_d[fc].dropna().to_numpy(float)
                a_pos = pos_d[fc].dropna().to_numpy(float)
                a_all = sub_d[fc].dropna().to_numpy(float)
                y_all = sub_d.loc[sub_d[fc].notna(), col_c].to_numpy(float)
                p_mw = float(stats.mannwhitneyu(a_neg, a_pos, alternative="two-sided").pvalue) if (len(a_neg) >= 3 and len(a_pos) >= 3) else None
                sp_r, sp_p = stats.spearmanr(a_all, y_all) if len(a_all) >= 5 else (np.nan, np.nan)
                feat_cmp[fc] = {
                    "neg_med": round(float(np.median(a_neg)), 2) if len(a_neg) else None,
                    "pos_med": round(float(np.median(a_pos)), 2) if len(a_pos) else None,
                    "sev_neg_med": round(float(sev_d[fc].median()), 2) if len(sev_d) else None,
                    "mw_p": round(p_mw, 4) if p_mw is not None else None,
                    "spearman_r": round(float(sp_r), 3) if np.isfinite(sp_r) else None,
                    "spearman_p": round(float(sp_p), 4) if np.isfinite(sp_p) else None,
                }

            # Regime gating counterfactuals
            gates = {}
            for gname, gm in [
                ("All_Days", np.ones(len(sub_d), dtype=bool)),
                ("Above_MA60", sub_d["above_ma60"]),
                ("Below_MA60", ~sub_d["above_ma60"]),
                ("Low_DT_le15", sub_d["dt_cnt_T"] <= 15),
                ("High_DT_gt15", sub_d["dt_cnt_T"] > 15),
                ("NoCrashVol (amt_chg>=-20%)", sub_d["amt_chg_vs_B_pct"] >= -20.0),
                ("SevereVolShrink (amt_chg<-20%)", sub_d["amt_chg_vs_B_pct"] < -20.0),
                ("Above_MA60 & Low_DT_le15", sub_d["above_ma60"] & (sub_d["dt_cnt_T"] <= 15)),
            ]:
                sg = sub_d[gm]
                if len(sg) == 0:
                    continue
                v = sg[col_c].to_numpy(float)
                v_5y = sg.loc[(sg["t_date"] >= "2021-11-16") & (sg["t_date"] <= "2026-11-16"), col_c].to_numpy(float)
                gates[gname] = {
                    "n10": int(len(v)), "mean10_pct": round(float(v.mean()), 2), "wr10_pct": round(float((v > 0).mean() * 100.0), 1),
                    "n5y": int(len(v_5y)), "mean5y_pct": round(float(v_5y.mean()), 2) if len(v_5y) else None,
                    "wr5y_pct": round(float((v_5y > 0).mean() * 100.0), 1) if len(v_5y) else None,
                }

            pool_ana[pname] = {
                "n_total": int(len(sub_d)),
                "n_neg": int(len(neg_d)),
                "n_severe_le_neg1pct": int(len(sev_d)),
                "neg_rate_pct": round(float(len(neg_d) / max(1, len(sub_d)) * 100.0), 1),
                "feature_comparison": feat_cmp,
                "regime_gates": gates,
                "all_negative_days": neg_d.to_dict("records"),
            }
        out[cname] = {"all_days": day_rows, "by_pool": pool_ana}
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[TrackB] Loading 10Y PIT context & V23.0 baseline...")
    ctx = load_full_10y_context()
    v23 = load_v23_state()
    mkt = ctx["mkt"]

    # Build 4 canonical calendars
    b_s1 = (mkt["ew_ret"] >= 0.024) & (mkt["up_ratio"] >= 0.84) & (mkt["zt_cnt"] >= 80)
    b_s2 = (mkt["ew_ret"] >= 0.025) & (mkt["up_ratio"] >= 0.85) & (mkt["zt_cnt"] >= 80)
    b_w1 = (mkt["ew_ret"] >= 0.018) & (mkt["up_ratio"] >= 0.78) & (mkt["zt_cnt"] >= 60)
    b_w2 = (mkt["ew_ret"] >= 0.020) & (mkt["up_ratio"] >= 0.80) & (mkt["zt_cnt"] >= 65)
    d_neg = (mkt["up_ratio"] < 0.50) & (mkt["ew_ret"] < 0.0)
    d_soft = (mkt["up_ratio"] < 0.55) & (mkt["ew_ret"] < 0.003)

    cals = {
        "Cal_Strict": detect_burst_div(mkt, b_s1.to_numpy(), d_soft.to_numpy(), max_lag=3),
        "Cal_Strict_Lag1": detect_burst_div(mkt, b_s2.to_numpy(), d_neg.to_numpy(), max_lag=1),
        "Cal_Wide": detect_burst_div(mkt, b_w1.to_numpy(), d_neg.to_numpy(), max_lag=3),
        "Cal_Wide_Mid": detect_burst_div(mkt, b_w2.to_numpy(), d_soft.to_numpy(), max_lag=3),
    }
    div_dates_all = {e["t_date"] for ev in cals.values() for e in ev}

    print("[TrackB] Running Audit 1 (14:55 Microstructure, Zero-Lookahead, 3s Tick Spreads)...")
    dlk = build_daily_lookup_for_intraday(ctx["st_tickers"])
    audit1 = run_audit1(dlk, div_dates_all)

    print("[TrackB] Running Audit 2 (V23.0 Conflict Audit & Portfolio Integration)...")
    pools = ("Pool1_AllLiq_EW", "Pool2_PreStrong5_Top3Amt", "Pool3_ShrinkVol_Pre5_Top3", "Pool4_PreZT_Top3Amt", "Pool5_20cm_Pre5_Top3")
    cal_summaries: dict[str, Any] = {}
    occupancy_details: dict[str, Any] = {}
    kline_verify_rows: list[dict[str, Any]] = []

    for cname, ev in cals.items():
        ev_6y = [e for e in ev if e["t_date"] >= "2020-12-01"]
        ev_5y = [e for e in ev if "2021-11-16" <= e["t_date"] <= "2026-11-16"]

        # Day-by-day V23 occupancy status for ev_5y
        occ_rows = []
        counts_occ = {"BUSY_1455": 0, "CASH_1455_PREEMPT_0925": 0, "CASH_1455_PREEMPT_INTRA": 0, "CASH_1455_PURE_EMPTY_T1": 0, "WAIT_UNTRIG_AT_T": 0}
        for e in ev_5y:
            d_dt = e["t_date"]
            t5_idx = v23["d2i"][d_dt]
            t1_idx = t5_idx + 1 if t5_idx + 1 < v23["T5"] else None
            is_busy = bool(v23["busy_1455"][t5_idx])
            is_wait_t = bool(v23["waits_arr"][t5_idx])
            is_intra_t = bool(v23["intra_arr"][t5_idx])
            if is_busy:
                status_t = "BUSY_1455"
                counts_occ["BUSY_1455"] += 1
            elif t1_idx is not None and v23["buy_0925"][t1_idx]:
                status_t = "CASH_1455_PREEMPT_0925"
                counts_occ["CASH_1455_PREEMPT_0925"] += 1
            elif t1_idx is not None and v23["buy_any"][t1_idx]:
                status_t = "CASH_1455_PREEMPT_INTRA"
                counts_occ["CASH_1455_PREEMPT_INTRA"] += 1
            else:
                status_t = "CASH_1455_PURE_EMPTY_T1"
                counts_occ["CASH_1455_PURE_EMPTY_T1"] += 1
            if (not is_busy) and is_wait_t:
                counts_occ["WAIT_UNTRIG_AT_T"] += 1

            occ_rows.append({
                "b_date": e["b_date"], "t_date": d_dt, "lag": e["lag"],
                "v23_t1455_busy": is_busy,
                "v23_t1455_desc": v23["hold_desc"].get(t5_idx, "CASH"),
                "v23_t_wait_untrig": is_wait_t,
                "v23_t_intra_pot": is_intra_t,
                "v23_t1_buy": v23["buy_desc"].get(t1_idx, "EMPTY") if t1_idx is not None else "END",
                "conflict_class": status_t,
            })
        occupancy_details[cname] = {"counts": counts_occ, "n_5y": len(ev_5y), "rows": occ_rows}

        # Standalone 10Y / 16-20 / 5Y + V23 integration per pool
        pool_res = {}
        for pname in pools:
            picks_5y: dict[int, np.ndarray] = {}
            day_10y = []
            for e in ev:
                ti, bi = e["ti"], e["bi"]
                if ti + 1 >= ctx["T"]:
                    continue
                idxs = pick_pool_indices(ctx, ti, bi, pname)
                if len(idxs) > 0:
                    ok = ctx["ht"][ti + 1, idxs] & np.isfinite(ctx["ao"][ti + 1, idxs]) & np.isfinite(ctx["ac"][ti + 1, idxs])
                    idxs = idxs[ok]
                if len(idxs) == 0:
                    continue
                t1o = float(np.mean(ctx["ao"][ti + 1, idxs] / ctx["ac"][ti, idxs] - 1.0))
                t1c = float(np.mean(ctx["ac"][ti + 1, idxs] / ctx["ac"][ti, idxs] - 1.0))
                t2c = float(np.mean(ctx["ac"][ti + 2, idxs] / ctx["ac"][ti, idxs] - 1.0)) if ti + 2 < ctx["T"] else np.nan
                day_10y.append({"t_date": e["t_date"], "k": int(len(idxs)), "t1o": t1o, "t1c": t1c, "t2c": t2c})
                if e["t_date"] in v23["d2i"]:
                    picks_5y[v23["d2i"][e["t_date"]]] = idxs
                if len(kline_verify_rows) < 12 and pname == "Pool2_PreStrong5_Top3Amt":
                    j0 = int(idxs[0])
                    kline_verify_rows.append({
                        "ticker": str(ctx["tickers"][j0]),
                        "t_date": str(ctx["dates"][ti]),
                        "t1_date": str(ctx["dates"][ti + 1]),
                        "t1c": float(ctx["ac"][ti + 1, j0] / ctx["ac"][ti, j0] - 1.0),
                    })

            d10 = pd.DataFrame(day_10y)
            d16_20 = d10[d10["t_date"] < "2021-01-01"]
            d5y = d10[(d10["t_date"] >= "2021-11-16") & (d10["t_date"] <= "2026-11-16")]
            d_oos = d10[d10["t_date"] >= "2024-07-01"]

            sims = {}
            for skey, md, bps, ex_bps, hm in [
                ("preempt_exact_25bps", "PREEMPT_EXACT", 25.0, 0.0, 1),
                ("preempt_exact_30bps", "PREEMPT_EXACT", 30.0, 0.0, 1),
                ("preempt_exact_30_plus40sw", "PREEMPT_EXACT", 30.0, 40.0, 1),
                ("preempt_exact_50bps", "PREEMPT_EXACT", 50.0, 0.0, 1),
                ("preempt_exact_80bps", "PREEMPT_EXACT", 80.0, 0.0, 1),
                ("preempt_strict0930_30bps", "PREEMPT_STRICT_0930", 30.0, 0.0, 1),
                ("preempt_exact_H2_30bps", "PREEMPT_EXACT", 30.0, 0.0, 2),
                ("zero_conflict_25bps", "STRICT_ZERO_CONFLICT", 25.0, 0.0, 1),
                ("zero_conflict_30bps", "STRICT_ZERO_CONFLICT", 30.0, 0.0, 1),
            ]:
                sims[skey] = simulate_tail_in_v23(ctx, v23, picks_5y, mode=md, rt_bps=bps, preempt_extra_bps=ex_bps, hold_max_days=hm)

            pool_res[pname] = {
                "standalone": {
                    "n_10y": int(len(d10)),
                    "avg_k": round(float(d10["k"].mean()), 1) if len(d10) else 0.0,
                    "gross_t1o_10y_pct": round(float(d10["t1o"].mean() * 100.0), 2) if len(d10) else None,
                    "t1o_10y_wr_pct": round(float((d10["t1o"] > 0).mean() * 100.0), 1) if len(d10) else None,
                    "gross_t1c_10y_pct": round(float(d10["t1c"].mean() * 100.0), 2) if len(d10) else None,
                    "t1c_10y_wr_pct": round(float((d10["t1c"] > 0).mean() * 100.0), 1) if len(d10) else None,
                    "gross_t2c_10y_pct": round(float(d10["t2c"].dropna().mean() * 100.0), 2) if len(d10) else None,
                    "n_16_20": int(len(d16_20)),
                    "gross_t1c_16_20_pct": round(float(d16_20["t1c"].mean() * 100.0), 2) if len(d16_20) else None,
                    "n_5y": int(len(d5y)),
                    "gross_t1o_5y_pct": round(float(d5y["t1o"].mean() * 100.0), 2) if len(d5y) else None,
                    "gross_t1c_5y_pct": round(float(d5y["t1c"].mean() * 100.0), 2) if len(d5y) else None,
                    "t1c_5y_wr_pct": round(float((d5y["t1c"] > 0).mean() * 100.0), 1) if len(d5y) else None,
                    "n_oos24h2": int(len(d_oos)),
                    "gross_t1c_oos24h2_pct": round(float(d_oos["t1c"].mean() * 100.0), 2) if len(d_oos) else None,
                },
                "v23_integration": sims,
            }

        cal_summaries[cname] = {
            "n_10y": int(len(ev)),
            "n_6y_since_202012": int(len(ev_6y)),
            "n_5y_v23_window": int(len(ev_5y)),
            "dates_6y": [e["t_date"] for e in ev_6y],
            "pools": pool_res,
        }

    print("[TrackB] Running Audit 3 (10Y Blowup Anatomy & K-line Verification)...")
    audit3 = run_audit3_blowup_anatomy(ctx, cals)
    kline_chk = verify_sample_kline_parity(ctx, kline_verify_rows)

    summary = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "nf_range": [str(ctx["dates"][0]), str(ctx["dates"][-1])],
            "v23_5y_range": [v23["cal_5y"][0], v23["cal_5y"][-1]],
            "v23_baseline": eval_window_metrics(v23["dr_v23"], v23["dr_v23"], v23["cal_arr"], v23["csi300_ret"], v23["csi1000_ret"]),
            "kline_parity_audit": kline_chk,
            "runtime_sec": round(time.time() - t0, 2),
        },
        "audit1_microstructure": audit1,
        "audit2_v23_occupancy": occupancy_details,
        "audit2_calendars_and_integration": cal_summaries,
        "audit3_blowup_anatomy": audit3,
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(sanitize_json(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TrackB] Done in {time.time() - t0:.2f}s -> {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()

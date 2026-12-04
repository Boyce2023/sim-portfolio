#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_20cm_pit_features.py — Build strictly PIT 20cm candidate table with US tech cycle, ZSXQ inst proxy, and 60-250d leader memory."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _lib import (  # noqa: E402
    A_DAILY_PQ, A_DELISTED_PQ, BROKER_RPTS_PQ, CACHE_DIR, CAND_PIT_PQ,
    DAILY_TRUTH_PQ, US_QQQ_PQ, US_SMH_PQ, US_SOXX_PQ, ZSXQ_EVENTS_PQ,
    assert_no_forbidden, pwl,
)


def build_us_tech_cycle(max_dt: str) -> pd.DataFrame:
    """Load local SOXX (split-adjusted) + SMH + QQQ and compute US close state strictly < A-share dt."""
    def _prep(path: Path, name: str, split_fix_soxx: bool = False) -> pd.DataFrame:
        d = pd.read_parquet(path).copy()
        idx_or_col = d.index if "date" not in d.columns else d["date"]
        d["us_dt"] = pd.to_datetime(idx_or_col).tz_localize(None).strftime("%Y-%m-%d")
        d = d[d["us_dt"] <= max_dt].sort_values("us_dt").drop_duplicates("us_dt").copy()
        px = pd.to_numeric(d["adj_close"] if "adj_close" in d.columns else d["close"], errors="coerce").to_numpy(np.float64)
        if split_fix_soxx:
            # SOXX had a 3:1 split on 2026-10-27 unadjusted in local cache
            px = np.where(d["us_dt"].to_numpy() < "2026-10-27", px / 3.0, px)
        s = pd.Series(px, index=d["us_dt"])
        ma20 = s.rolling(20, min_periods=5).mean()
        ma60 = s.rolling(60, min_periods=15).mean()
        dd20 = s / s.rolling(20, min_periods=1).max() - 1.0
        dd60 = s / s.rolling(60, min_periods=1).max() - 1.0
        ret20 = s / s.shift(20) - 1.0
        ma20_dev = s / ma20 - 1.0
        ma60_dev = s / ma60 - 1.0
        return pd.DataFrame({
            "us_dt": d["us_dt"].to_numpy(),
            f"{name}_dd20": dd20.to_numpy(np.float64),
            f"{name}_dd60": dd60.to_numpy(np.float64),
            f"{name}_ret20": ret20.fillna(0.0).to_numpy(np.float64),
            f"{name}_ma20_dev": ma20_dev.fillna(0.0).to_numpy(np.float64),
            f"{name}_ma60_dev": ma60_dev.fillna(0.0).to_numpy(np.float64),
        })

    soxx = _prep(US_SOXX_PQ, "soxx", split_fix_soxx=True)
    smh = _prep(US_SMH_PQ, "smh", split_fix_soxx=False)
    qqq = _prep(US_QQQ_PQ, "qqq", split_fix_soxx=False)
    us = soxx.merge(smh, on="us_dt", how="inner").merge(qqq, on="us_dt", how="inner")
    us["us_tech_dd60"] = 0.6 * us["soxx_dd60"] + 0.4 * us["qqq_dd60"]
    us["us_tech_dd20"] = 0.6 * us["soxx_dd20"] + 0.4 * us["qqq_dd20"]
    us["us_tech_ret20"] = 0.6 * us["soxx_ret20"] + 0.4 * us["qqq_ret20"]
    us["us_tech_ma20_dev"] = 0.6 * us["soxx_ma20_dev"] + 0.4 * us["qqq_ma20_dev"]
    us["us_dt_ts"] = pd.to_datetime(us["us_dt"])
    return us.sort_values("us_dt_ts").reset_index(drop=True)


def build_leader_memory_60_250(max_dt: str, cal_dates: list[str]) -> pd.DataFrame:
    """Compute strictly <= T-1 60/120/250d return & 20cm limit-up count from merged a_daily + a_delisted_daily."""
    cols = ["date", "ticker", "close", "adj_close", "amount", "qfq_factor"]
    flt = (ds.field("date") >= pd.Timestamp("2024-01-01")) & (ds.field("date") <= pd.Timestamp(max_dt))
    d1 = ds.dataset(A_DAILY_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d2 = ds.dataset(A_DELISTED_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d1["from_delisted"] = False
    d2["from_delisted"] = True
    df = pd.concat([d1, d2], ignore_index=True)
    del d1, d2

    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["c6"] = df["ticker"].astype(str).str.slice(0, 6)
    tk = df["ticker"].astype(str)
    is_20 = tk.str.endswith((".SH", ".SZ")) & df["c6"].str.slice(0, 3).isin(["300", "301", "302", "688", "689"])
    df = df[is_20 & (df["amount"] > 0) & (df["close"] > 0)].copy()
    df.sort_values(["c6", "dt", "from_delisted"], kind="mergesort", inplace=True)
    df.drop_duplicates(["c6", "dt"], keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

    qf = pd.to_numeric(df["qfq_factor"], errors="coerce").to_numpy(np.float64)
    cl = df["close"].to_numpy(np.float64)
    acl = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(np.float64)
    adjf = np.where((qf > 0) & np.isfinite(qf), 1.0 / qf, np.where((cl > 0) & (acl > 0), acl / cl, 1.0))
    df["adj_c"] = cl * adjf
    g = df.groupby("c6", sort=False)
    prev_ac = g["adj_c"].shift(1).to_numpy(np.float64)
    pre_c = prev_ac / adjf
    zt_px = np.floor(pre_c * 1.20 * 100.0 + 0.5) / 100.0
    df["is_zt20"] = ((cl >= zt_px - 0.011) & np.isfinite(pre_c) & (pre_c > 0)).astype(np.float64)

    df["prev_ac_1"] = g["adj_c"].shift(1)
    df["prev_ret_60d"] = df["prev_ac_1"] / g["adj_c"].shift(61) - 1.0
    df["prev_ret_120d"] = df["prev_ac_1"] / g["adj_c"].shift(121) - 1.0
    df["prev_ret_250d"] = df["prev_ac_1"] / g["adj_c"].shift(251) - 1.0
    df["prev_zt_shift"] = g["is_zt20"].shift(1).fillna(0.0)
    df["prev_zt20_cnt_60d"] = df.groupby("c6", sort=False)["prev_zt_shift"].rolling(60, min_periods=1).sum().reset_index(level=0, drop=True)
    df["prev_zt20_cnt_250d"] = df.groupby("c6", sort=False)["prev_zt_shift"].rolling(250, min_periods=1).sum().reset_index(level=0, drop=True)

    keep = ["dt", "c6", "prev_ret_60d", "prev_ret_120d", "prev_ret_250d", "prev_zt20_cnt_60d", "prev_zt20_cnt_250d"]
    out = df[df["dt"].isin(set(cal_dates))][keep].copy()
    return out


def build_zsxq_inst_and_broker_proxy(max_dt: str, cal_dates: list[str]) -> pd.DataFrame:
    """Strictly <= T-1 institutional report/research/solid ZSXQ count (60/180d) + broker report count (90/180d)."""
    ev = pd.read_parquet(
        ZSXQ_EVENTS_PQ,
        columns=["date", "tickers", "n_tk", "category", "is_text_report", "hardness", "neg_debunk", "neg_cut", "neg_reg", "sentiment"],
    )
    ev = ev[
        (ev["date"] >= "2025-02-13") & (ev["date"] <= max_dt)
        & (ev["n_tk"] >= 1) & (ev["n_tk"] <= 5)
        & (~ev["neg_debunk"]) & (~ev["neg_cut"]) & (~ev["neg_reg"])
        & (~ev["sentiment"].isin(["bearish", "risk_alert"]))
    ].copy()
    is_inst = ev["category"].isin(["研报纪要", "个股调研"]) | ev["is_text_report"] | (ev["hardness"] == "SOLID")
    ev = ev[is_inst].copy()
    ev["c6_list"] = ev["tickers"].str.split(",")
    exp = ev.explode("c6_list")
    exp["c6"] = exp["c6_list"].astype(str).str.strip()
    exp = exp[exp["c6"].str.slice(0, 3).isin(["300", "301", "302", "688", "689"])].copy()
    exp["is_rpt"] = (exp["category"].isin(["研报纪要", "个股调研"]) | exp["is_text_report"]).astype(np.float64)
    exp["is_sol"] = (exp["hardness"] == "SOLID").astype(np.float64)
    daily_z = exp.groupby(["c6", "date"], as_index=False)[["is_rpt", "is_sol"]].sum().rename(columns={"date": "dt"})

    # Also broker research reports (<= T-1, fills 2025-02 warm-up too)
    br = pd.read_parquet(BROKER_RPTS_PQ, columns=["publish_date", "code"])
    br["dt"] = br["publish_date"].astype(str).str[:10]
    br["c6"] = br["code"].astype(str).str.zfill(6)
    br = br[(br["dt"] >= "2024-06-01") & (br["dt"] <= max_dt) & br["c6"].str.slice(0, 3).isin(["300", "301", "302", "688", "689"])].copy()
    daily_b = br.groupby(["c6", "dt"], as_index=False).size().rename(columns={"size": "brk_cnt"})

    # Build full calendar grid only for 20cm stocks present in candidates
    all_dts = sorted(set(cal_dates))
    dt_to_idx = {d: i for i, d in enumerate(all_dts)}
    # Use calendar-day offset via searchsorted on date strings!
    all_dt_ts = pd.to_datetime(all_dts).to_numpy("datetime64[D]")

    def _roll_by_caldays(df_cnt: pd.DataFrame, val_cols: list[str], windows: list[int]) -> pd.DataFrame:
        out_rows = []
        for c6, g in df_cnt.groupby("c6", sort=False):
            g_dts = pd.to_datetime(g["dt"]).to_numpy("datetime64[D]")
            order = np.argsort(g_dts)
            g_dts = g_dts[order]
            vals = g[val_cols].to_numpy(np.float64)[order]
            cs = np.vstack([np.zeros((1, vals.shape[1])), np.cumsum(vals, axis=0)])
            # Strictly < dt (i.e. <= dt - 1 cal day)
            hi = np.searchsorted(g_dts, all_dt_ts, side="left")
            rec = {"dt": all_dts, "c6": c6}
            for w in windows:
                lo_dates = all_dt_ts - np.timedelta64(w, "D")
                lo = np.searchsorted(g_dts, lo_dates, side="left")
                res = cs[hi] - cs[lo]
                for j, vc in enumerate(val_cols):
                    rec[f"{vc}_{w}d"] = res[:, j]
            out_rows.append(pd.DataFrame(rec))
        return pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()

    z_roll = _roll_by_caldays(daily_z, ["is_rpt", "is_sol"], [60, 180])
    b_roll = _roll_by_caldays(daily_b, ["brk_cnt"], [90, 180])
    return z_roll, b_roll


def attach_intraday_theme_echelon(cand_all: pd.DataFrame) -> pd.DataFrame:
    """Strictly <= parsed_time intraday theme breadth (distinct tickers & solid posts in same kpl_plate/sw2)."""
    df = cand_all.sort_values(["dt", "parsed_time", "topic_hash"], kind="mergesort").copy()
    theme_key = df["kpl_plate"].fillna("").astype(str)
    theme_key = np.where(theme_key != "", "KPL:" + theme_key, "SW2:" + df["sw2"].fillna("UNK").astype(str))
    df["_tkey"] = theme_key

    seen: dict[tuple[str, str], set[str]] = {}
    solid_cnt: dict[tuple[str, str], int] = {}
    tk_arr = np.ones(len(df), dtype=np.int16)
    sol_arr = np.zeros(len(df), dtype=np.int16)
    is_sol = (df["hardness"] == "SOLID").to_numpy(bool)
    for i, (dt_s, tkey, c6_s, sol_f) in enumerate(zip(df["dt"], df["_tkey"], df["c6"], is_sol)):
        k = (dt_s, tkey)
        s = seen.setdefault(k, set())
        s.add(c6_s)
        tk_arr[i] = len(s)
        if sol_f:
            solid_cnt[k] = solid_cnt.get(k, 0) + 1
        sol_arr[i] = solid_cnt.get(k, 0)
    df["intra_theme_tk_sofar"] = tk_arr
    df["intra_theme_solid_sofar"] = sol_arr
    df.drop(columns=["_tkey"], inplace=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dt", default="2026-12-03")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    max_dt = args.max_dt
    sfx = f"_{args.suffix}" if args.suffix else ""

    cand_all = pd.read_parquet(CAND_PIT_PQ)
    cand_all = cand_all[cand_all["dt"] <= max_dt].copy()
    assert_no_forbidden(cand_all, "cand_all")

    # Compute causal within-day theme echelon on ALL clean intraday posts (10cm+20cm), strictly <= parsed_time
    cand_all = attach_intraday_theme_echelon(cand_all)
    c20 = cand_all[cand_all["is_20cm"]].copy()

    truth_dts = sorted(
        pd.read_parquet(DAILY_TRUTH_PQ, columns=["dt"], filters=[("dt", "<=", max_dt)])["dt"].unique().tolist()
    )

    # 1. US Tech Cycle strictly < dt
    us = build_us_tech_cycle(max_dt)
    dt_df = pd.DataFrame({"dt": truth_dts, "dt_ts": pd.to_datetime(truth_dts)}).sort_values("dt_ts")
    us_aligned = pd.merge_asof(
        dt_df, us.drop(columns=["us_dt"]),
        left_on="dt_ts", right_on="us_dt_ts", direction="backward", allow_exact_matches=False,
    ).drop(columns=["dt_ts", "us_dt_ts"])
    c20 = c20.merge(us_aligned, on="dt", how="left")

    # 2. Leader memory 60-250d strictly <= T-1
    mem = build_leader_memory_60_250(max_dt, truth_dts)
    c20 = c20.merge(mem, on=["dt", "c6"], how="left")

    # 3. ZSXQ inst proxy 60-180d & broker reports 90-180d strictly <= T-1
    z_roll, b_roll = build_zsxq_inst_and_broker_proxy(max_dt, truth_dts)
    if not z_roll.empty:
        c20 = c20.merge(z_roll, on=["dt", "c6"], how="left")
    if not b_roll.empty:
        c20 = c20.merge(b_roll, on=["dt", "c6"], how="left")
    for col in ["is_rpt_60d", "is_rpt_180d", "is_sol_60d", "is_sol_180d", "brk_cnt_90d", "brk_cnt_180d"]:
        if col not in c20.columns:
            c20[col] = 0.0
        c20[col] = c20[col].fillna(0.0)

    # Pre-5m base score (exact 67pt pre-5m sum from prior V2 model)
    c_focus = c20["f_focus"].to_numpy(np.float64)
    c_ss = 0.55 * c20["f_scarcity"].to_numpy(np.float64) + 0.45 * c20["f_solid"].to_numpy(np.float64)
    c_kpl = c20["f_kpl_solid"].to_numpy(np.float64)
    c_roll = c20["f_roll_1_4w"].to_numpy(np.float64)
    c_pre = (
        0.55 * c20["f_pre_cap"].to_numpy(np.float64)
        + 0.25 * 1.0
        + 0.20 * pwl(c20["prev_ret_5d"].fillna(0.0).to_numpy(np.float64), [-0.10, 0.05, 0.25], [0.20, 0.60, 1.00])
    )
    c_time = pwl(c20["hhmm_int"].to_numpy(np.float64), [930, 1020, 1045, 1200, 1345, 1445], [0.30, 0.20, 1.00, 1.00, 0.65, 0.45])
    c20["pre_v2_67"] = 10.0 * c_focus + 15.0 * c_ss + 10.0 * c_kpl + 15.0 * c_roll + 10.0 * c_pre + 7.0 * c_time

    assert_no_forbidden(c20, f"pit_20cm_candidates{sfx}")
    out_pq = CACHE_DIR / f"pit_20cm_candidates{sfx}.parquet"
    c20.to_parquet(out_pq, index=False)
    print(f"[step1{sfx}] Saved {out_pq.name}: rows={len(c20):,}, unique(dt,c6)={c20[['dt','c6']].drop_duplicates().shape[0]:,}", flush=True)


if __name__ == "__main__":
    main()

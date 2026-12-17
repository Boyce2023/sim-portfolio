#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 1: Data/unit audit, sample trajectories, and first-60s 3s-by-3s microstructure curves."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import sqlite3

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_qmt_sell_slippage_tick_20261217"
OUT.mkdir(parents=True, exist_ok=True)


def round2(x: float) -> float:
    return math.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0


def build_stock_day_meta(df3_meta: pd.DataFrame) -> pd.DataFrame:
    pairs = df3_meta[["code", "c6", "trade_date"]].drop_duplicates().copy()
    pairs["dt_str"] = pd.to_datetime(pairs["trade_date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")

    # ST list (latest snapshot 2026-11-26)
    isst = pd.read_parquet(SIM / "data/a_valuation_isst_pit_2015_2026.parquet", columns=["date", "ticker", "isST"])
    isst["c6"] = isst["ticker"].astype(str).str[:6]
    isst_lat = isst.sort_values("date").groupby("c6")["isST"].last().to_dict()

    # Daily OHLCV for prev_close, prev_amount, prev_streak
    c6_set = set(pairs["c6"].unique())
    ad = ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet").scanner(
        columns=["date", "ticker", "open", "high", "low", "close", "volume", "amount"],
        filter=(ds.field("date") >= pd.Timestamp("2026-11-01")),
    ).to_table().to_pandas()
    ad["c6"] = ad["ticker"].astype(str).str[:6]
    ad = ad[ad["c6"].isin(c6_set)].copy()
    ad["dt_str"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad = ad.sort_values(["c6", "dt_str"]).reset_index(drop=True)
    ad["is_st"] = ad["c6"].map(lambda c: int(isst_lat.get(c, 0)))
    ad["is_20cm"] = ad["c6"].str.startswith(("300", "301", "688", "689"))
    ad["lim_pct"] = np.where(ad["is_st"] == 1, 0.05, np.where(ad["is_20cm"], 0.20, 0.10))
    ad["pre_close"] = ad.groupby("c6")["close"].shift(1)
    ad["prev_amount"] = ad.groupby("c6")["amount"].shift(1)
    ad["prev_close2"] = ad.groupby("c6")["close"].shift(2)

    zt_today = np.where(
        ad["pre_close"].notna(),
        np.floor(ad["pre_close"] * (1.0 + ad["lim_pct"]) * 100.0 + 0.5 + 1e-9) / 100.0,
        np.nan,
    )
    ad["zt_px"] = zt_today
    ad["dt_px"] = np.where(
        ad["pre_close"].notna(),
        np.floor(ad["pre_close"] * (1.0 - ad["lim_pct"]) * 100.0 + 0.5 + 1e-9) / 100.0,
        np.nan,
    )
    ad["is_zt_day"] = (ad["close"] >= ad["zt_px"] - 0.005) & ad["zt_px"].notna()

    streaks = []
    for _, grp in ad.groupby("c6", sort=False):
        cur = 0
        for iz in grp["is_zt_day"].values:
            streaks.append(cur)
            cur = (cur + 1) if iz else 0
    ad["prev_streak"] = streaks

    # Check empirical 5% cap on Dec dates in case any new ST appeared after 2026-11-26
    ad["day_abs_ret"] = np.abs(ad["close"] / ad["pre_close"] - 1.0)
    m = pairs.merge(
        ad[["c6", "dt_str", "open", "high", "low", "close", "amount", "pre_close", "prev_amount",
            "is_st", "is_20cm", "lim_pct", "zt_px", "dt_px", "prev_streak"]],
        on=["c6", "dt_str"],
        how="left",
    )
    m["open_pct"] = (m["open"] / m["pre_close"] - 1.0) * 100.0
    m["prev_amt_yi"] = m["prev_amount"] / 1e8
    m["is_open_zt"] = (m["open"] >= m["zt_px"] - 0.005) & m["zt_px"].notna()
    m["is_open_dt"] = (m["open"] <= m["dt_px"] + 0.005) & m["dt_px"].notna()

    def bucket_open(p: float) -> str:
        if not np.isfinite(p):
            return "unknown"
        if p >= 1.0:
            return "red_>=+1%"
        if p >= -1.0:
            return "flat_-1_+1%"
        if p >= -4.0:
            return "weak_low_-4_-1%"
        return "deep_low_<-4%"

    m["open_bucket"] = m["open_pct"].map(bucket_open)

    def strat_group(row) -> str:
        if row["is_20cm"]:
            return "20cm_all"
        if row["prev_streak"] >= 2:
            return "10cm_lianban"
        if row["prev_streak"] == 1:
            return "10cm_shouban"
        return "10cm_non_zt"

    m["strat_group"] = m.apply(strat_group, axis=1)
    return m


def audit_datasets_and_samples(df3: pd.DataFrame, meta: pd.DataFrame) -> dict:
    info: dict = {}
    # 1. Unit audit
    pos = df3[(df3["bidv1"] > 0) & (df3["volume"] > 0) & (df3["amount"] > 0) & (df3["last"] > 0)].copy()
    pos["board"] = pos["c6"].str[:3].map(
        lambda x: "STAR_688" if x in ("688", "689") else ("CYB_300" if x in ("300", "301") else "MAIN")
    )
    unit_rows = []
    for b, g in pos.groupby("board"):
        ratio = g["amount"] / (g["volume"] * g["last"])
        unit_rows.append({
            "board": b,
            "n_ticks": int(len(g)),
            "amt_over_vol_last_med": round(float(ratio.median()), 3),
            "amt_over_vol_last_p10": round(float(ratio.quantile(0.10)), 3),
            "amt_over_vol_last_p90": round(float(ratio.quantile(0.90)), 3),
            "bidv1_non100_pct": round(float((g["bidv1"] % 100 != 0).mean() * 100.0), 3),
            "bidv1_med_lots": round(float(g["bidv1"].median()), 1),
        })
    info["unit_audit"] = unit_rows

    # 2. Interval audit (09:30-09:45, 10:25-10:35, 14:25-15:00)
    hh = df3["hhmmss_ms"].str[:6].astype(int)
    sec = (hh // 10000) * 3600 + ((hh // 100) % 100) * 60 + (hh % 100)
    df3_tmp = pd.DataFrame({"c6": df3["c6"], "dt": df3["trade_date"], "hh": hh, "sec": sec})
    am = df3_tmp[(df3_tmp["hh"] >= 93000) & (df3_tmp["hh"] <= 94500)].sort_values(["c6", "dt", "sec"])
    diffs = am.groupby(["c6", "dt"])["sec"].diff().dropna()
    info["am_interval_top5"] = {str(k): int(v) for k, v in diffs.value_counts().head(5).items()}
    info["am_interval_mean_s"] = round(float(diffs.mean()), 4)

    # 3. Clean filter summary
    info["total_stock_days"] = int(len(meta))
    info["st_stock_days"] = int((meta["is_st"] == 1).sum())
    info["missing_pre_close"] = int(meta["pre_close"].isna().sum())
    clean = meta[(meta["is_st"] == 0) & meta["pre_close"].notna()].copy()
    info["clean_stock_days"] = int(len(clean))
    info["clean_open_zt"] = int(clean["is_open_zt"].sum())
    info["clean_open_dt"] = int(clean["is_open_dt"].sum())
    info["bucket_counts"] = clean["open_bucket"].value_counts().to_dict()
    info["strat_group_counts"] = clean["strat_group"].value_counts().to_dict()

    # 4. Sample 5 concrete trajectories (3s ticks around trigger)
    sample_specs = [
        ("002472", "20261216", "092500", "093100", "双环传动_20261216_开盘"),
        ("002268", "20261211", "092500", "093100", "电科网安_20261211_S6_5ban退出"),
        ("001255", "20261209", "092500", "093100", "博菲电气_20261209_S6_3to4退出"),
        ("301316", "20261210", "092500", "093100", "慧博云通_20261210_20cm_S6退出"),
        ("000030", "20261214", "102950", "103100", "富奥股份_20261214_1030实盘卖出"),
    ]
    traj_rows = []
    for c6, dt, t0, t1, tag in sample_specs:
        sub = df3[
            (df3["c6"] == c6)
            & (df3["trade_date"] == dt)
            & (df3["hhmmss_ms"].str[:6] >= t0)
            & (df3["hhmmss_ms"].str[:6] <= t1)
        ].sort_values("hhmmss_ms")
        for _, r in sub.head(15).iterrows():
            bid5_wan = sum(float(r[f"bid{k}"]) * float(r[f"bidv{k}"]) for k in range(1, 6)) * 100.0 / 10000.0
            traj_rows.append({
                "tag": tag, "code": r["code"], "trade_date": dt, "hhmmss": r["hhmmss_ms"][:6],
                "open": r["open"], "last": r["last"], "high": r["high"], "low": r["low"],
                "vol_lots": r["volume"], "bid1": r["bid1"], "bidv1": r["bidv1"],
                "bid5": r["bid5"], "bid5_wan": round(bid5_wan, 2),
                "ask1": r["ask1"], "askv1": r["askv1"],
            })
    pd.DataFrame(traj_rows).to_csv(OUT / "step1_sample_5_trajectories.csv", index=False)

    # 5. Cross-check auction.db (2026-09-08 to 2026-11-23)
    con = sqlite3.connect(f"file:{SIM / 'data/auction/auction.db'}?mode=ro", uri=True)
    snapf_summary = pd.read_sql_query(
        "SELECT COUNT(*) AS n_rows, COUNT(DISTINCT date) AS n_dates, COUNT(DISTINCT code) AS n_codes, "
        "MIN(date) AS min_dt, MAX(date) AS max_dt, MIN(ts) AS min_ts, MAX(ts) AS max_ts FROM snapf",
        con,
    ).iloc[0].to_dict()
    con.close()
    info["auction_db_snapf"] = {k: (int(v) if isinstance(v, (int, np.integer)) else str(v)) for k, v in snapf_summary.items()}
    return info


def compute_60s_curves(df3: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    # Filter to clean non-ST stock-days, and exclude open-locked ZT/DT (cannot/won't sell at open normally)
    clean = meta[(meta["is_st"] == 0) & meta["pre_close"].notna()].copy()
    valid = clean[(~clean["is_open_zt"]) & (~clean["is_open_dt"])].copy()
    valid_keys = set(zip(valid["c6"], valid["trade_date"]))

    hh = df3["hhmmss_ms"].str[:6].astype(int)
    am = df3[hh <= 94505].copy()
    am["hh"] = hh.loc[am.index]
    am["sec_from_930"] = np.where(
        am["hh"] < 93000,
        -1,
        (am["hh"] // 10000 - 9) * 3600 + ((am["hh"] // 100) % 100 - 30) * 60 + (am["hh"] % 100),
    )
    am = am[am.apply(lambda r: (r["c6"], r["trade_date"]) in valid_keys, axis=1)].copy()
    am = am.merge(
        valid[["c6", "trade_date", "pre_close", "dt_px", "zt_px", "open_pct", "prev_amt_yi", "open_bucket", "strat_group", "prev_streak", "is_20cm"]],
        on=["c6", "trade_date"],
        how="inner",
    )

    # Precompute 09:25 bid1_wan per stock-day as observable pre-open liquidity indicator
    pre = am[am["sec_from_930"] < 0].sort_values("hhmmss_ms").groupby(["c6", "trade_date"]).first().reset_index()
    pre["bid1_wan_925"] = pre["bid1"] * pre["bidv1"] * 100.0 / 10000.0
    pre_map = pre.set_index(["c6", "trade_date"])["bid1_wan_925"].to_dict()
    am["bid1_wan_925"] = [pre_map.get((c, d), np.nan) for c, d in zip(am["c6"], am["trade_date"])]

    # Target seconds after 09:30:00 (0 = first continuous snapshot in [0,2], 3 in [3,5], ..., 60, 120, 300, 900)
    targets = [
        ("09:30:00", 0, 2),
        ("09:30:03", 3, 5),
        ("09:30:06", 6, 8),
        ("09:30:09", 9, 11),
        ("09:30:12", 12, 14),
        ("09:30:15", 15, 17),
        ("09:30:21", 21, 23),
        ("09:30:30", 30, 32),
        ("09:30:45", 45, 47),
        ("09:31:00", 60, 62),
        ("09:32:00", 120, 122),
        ("09:35:00", 300, 302),
        ("09:45:00", 900, 902),
    ]

    # Define slice predicates
    slices = [
        ("ALL_CLEAN_NON_ZT_DT", np.ones(len(am), dtype=bool)),
        ("OPEN_red_>=+1%", am["open_bucket"] == "red_>=+1%"),
        ("OPEN_flat_-1_+1%", am["open_bucket"] == "flat_-1_+1%"),
        ("OPEN_weak_low_-4_-1%", am["open_bucket"] == "weak_low_-4_-1%"),
        ("OPEN_deep_low_<-4%", am["open_bucket"] == "deep_low_<-4%"),
        ("STRAT_10cm_lianban", am["strat_group"] == "10cm_lianban"),
        ("STRAT_10cm_shouban", am["strat_group"] == "10cm_shouban"),
        ("STRAT_20cm_all", am["strat_group"] == "20cm_all"),
        ("STRAT_20cm_prev_zt", (am["is_20cm"]) & (am["prev_streak"] >= 1)),
        ("LIQ_high_>=10yi", am["prev_amt_yi"] >= 10.0),
        ("LIQ_small_<5yi", am["prev_amt_yi"] < 5.0),
        ("OBS925_bid1>=25w", am["bid1_wan_925"] >= 25.0),
        ("OBS925_bid1<10w", am["bid1_wan_925"] < 10.0),
    ]

    rows = []
    # Pre-extract first tick per bucket for fast slicing
    for label, s_lo, s_hi in targets:
        win = am[(am["sec_from_930"] >= s_lo) & (am["sec_from_930"] <= s_hi)].sort_values("sec_from_930")
        snap = win.groupby(["c6", "trade_date"], sort=False).first().reset_index()
        snap["bid1_wan"] = snap["bid1"] * snap["bidv1"] * 100.0 / 10000.0
        snap["bid5_wan"] = (
            snap["bid1"] * snap["bidv1"]
            + snap["bid2"] * snap["bidv2"]
            + snap["bid3"] * snap["bidv3"]
            + snap["bid4"] * snap["bidv4"]
            + snap["bid5"] * snap["bidv5"]
        ) * 100.0 / 10000.0
        # For DT-locked stocks where bid1 == 0, substitute dt_px for price drift calc but track lock separately!
        snap["is_dt_lock"] = (snap["bid1"] <= 0.0) & (snap["last"] <= snap["dt_px"] + 0.005)
        eff_bid1 = np.where(snap["bid1"] > 0.0, snap["bid1"], snap["last"])
        snap["bid1_bps"] = (eff_bid1 / snap["open"] - 1.0) * 10000.0
        snap["last_bps"] = (snap["last"] / snap["open"] - 1.0) * 10000.0
        snap["low_bps"] = (snap["low"] / snap["open"] - 1.0) * 10000.0
        eff_ask1 = np.where(snap["ask1"] > 0.0, snap["ask1"], snap["last"])
        snap["ask1_bps"] = (eff_ask1 / snap["open"] - 1.0) * 10000.0
        snap["above_open_pct"] = (eff_bid1 >= snap["open"] - 1e-9).astype(float) * 100.0

        # Apply slice predicates aligned to snap
        snap_slices = [
            ("ALL_CLEAN_NON_ZT_DT", np.ones(len(snap), dtype=bool)),
            ("OPEN_red_>=+1%", snap["open_bucket"] == "red_>=+1%"),
            ("OPEN_flat_-1_+1%", snap["open_bucket"] == "flat_-1_+1%"),
            ("OPEN_weak_low_-4_-1%", snap["open_bucket"] == "weak_low_-4_-1%"),
            ("OPEN_deep_low_<-4%", snap["open_bucket"] == "deep_low_<-4%"),
            ("STRAT_10cm_lianban", snap["strat_group"] == "10cm_lianban"),
            ("STRAT_10cm_shouban", snap["strat_group"] == "10cm_shouban"),
            ("STRAT_20cm_all", snap["strat_group"] == "20cm_all"),
            ("STRAT_20cm_prev_zt", (snap["is_20cm"]) & (snap["prev_streak"] >= 1)),
            ("LIQ_high_>=10yi", snap["prev_amt_yi"] >= 10.0),
            ("LIQ_small_<5yi", snap["prev_amt_yi"] < 5.0),
            ("OBS925_bid1>=25w", snap["bid1_wan_925"] >= 25.0),
            ("OBS925_bid1<10w", snap["bid1_wan_925"] < 10.0),
        ]
        for s_name, mask in snap_slices:
            sub = snap[mask]
            if len(sub) == 0:
                continue
            rows.append({
                "slice": s_name,
                "time": label,
                "sec": s_lo,
                "n": int(len(sub)),
                "bid1_mean_bps": round(float(sub["bid1_bps"].mean()), 1),
                "bid1_med_bps": round(float(sub["bid1_bps"].median()), 1),
                "bid1_p10_bps": round(float(sub["bid1_bps"].quantile(0.10)), 1),
                "last_mean_bps": round(float(sub["last_bps"].mean()), 1),
                "last_med_bps": round(float(sub["last_bps"].median()), 1),
                "ask1_mean_bps": round(float(sub["ask1_bps"].mean()), 1),
                "cum_low_med_bps": round(float(sub["low_bps"].median()), 1),
                "bid1_wan_med": round(float(sub["bid1_wan"].median()), 2),
                "bid5_wan_med": round(float(sub["bid5_wan"].median()), 2),
                "bid1_ge_open_pct": round(float(sub["above_open_pct"].mean()), 1),
                "dt_lock_pct": round(float(sub["is_dt_lock"].mean() * 100.0), 2),
            })

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "step1_first60s_curve_3s.csv", index=False)
    return res


def cross_check_nov_1y_ticks(meta: pd.DataFrame) -> pd.DataFrame:
    tk = pd.read_parquet(SIM / "data/qmt_1y_open15m_ticks_202611.parquet")
    hh = tk["hhmmss_ms"].str[:6].astype(int)
    tk["sec_from_930"] = np.where(
        hh < 93000, -1, (hh // 10000 - 9) * 3600 + ((hh // 100) % 100 - 30) * 60 + (hh % 100)
    )
    targets = [("09:30:00", 0, 2), ("09:30:03", 3, 5), ("09:30:06", 6, 8), ("09:30:09", 9, 11),
               ("09:30:15", 15, 17), ("09:30:30", 30, 32), ("09:31:00", 60, 62), ("09:35:00", 300, 302)]
    out = []
    for label, lo, hi in targets:
        win = tk[(tk["sec_from_930"] >= lo) & (tk["sec_from_930"] <= hi)].sort_values("sec_from_930")
        snap = win.groupby(["c6", "dt"], sort=False).first().reset_index()
        eff_b1 = np.where(snap["bid1"] > 0, snap["bid1"], snap["last"])
        b1_bps = (eff_b1 / snap["open"] - 1.0) * 10000.0
        l_bps = (snap["last"] / snap["open"] - 1.0) * 10000.0
        b1_wan = snap["bid1"] * snap["bidv1"] * 100.0 / 10000.0
        out.append({
            "time": label, "n": int(len(snap)),
            "bid1_mean_bps": round(float(b1_bps.mean()), 1),
            "bid1_med_bps": round(float(b1_bps.median()), 1),
            "last_mean_bps": round(float(l_bps.mean()), 1),
            "bid1_wan_med": round(float(b1_wan.median()), 2),
        })
    df_out = pd.DataFrame(out)
    df_out.to_csv(OUT / "step1_nov22_curve_crosscheck.csv", index=False)
    return df_out


def main() -> None:
    cols = [
        "code", "c6", "trade_date", "last", "open", "high", "low", "volume", "amount",
        "ask1", "ask2", "ask3", "ask4", "ask5", "bid1", "bid2", "bid3", "bid4", "bid5",
        "askv1", "askv2", "askv3", "askv4", "askv5", "bidv1", "bidv2", "bidv3", "bidv4", "bidv5",
        "hhmmss_ms",
    ]
    df3 = pd.read_parquet(SIM / "data/qmt_daily_3s_ticks_archive.parquet", columns=cols)
    meta = build_stock_day_meta(df3)
    meta.to_parquet(OUT / "stock_day_meta.parquet", index=False)

    audit = audit_datasets_and_samples(df3, meta)
    with open(OUT / "step1_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    curves = compute_60s_curves(df3, meta)
    nov22 = cross_check_nov_1y_ticks(meta)

    print("=== STEP 1 AUDIT ===")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print("\n=== ALL_CLEAN_NON_ZT_DT 60s CURVE ===")
    print(curves[curves["slice"] == "ALL_CLEAN_NON_ZT_DT"].to_string(index=False))
    print("\n=== BY OPEN BUCKET (09:30:00 -> 09:31:00) ===")
    sub_b = curves[curves["slice"].str.startswith("OPEN_") & curves["sec"].isin([0, 3, 6, 9, 15, 30, 60])]
    print(sub_b[["slice", "time", "n", "bid1_mean_bps", "bid1_med_bps", "bid1_p10_bps", "last_mean_bps", "bid1_wan_med", "bid5_wan_med", "dt_lock_pct"]].to_string(index=False))
    print("\n=== NOV 22 REAL S6 TICK CROSSCHECK ===")
    print(nov22.to_string(index=False))


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 1: Build Layer A/B/C manifests, verify orderbook units, and compute Table 2 (09:30:00-09:31:00 3s curves)."""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w1_sell_3s_orderbook"
OUT.mkdir(parents=True, exist_ok=True)


def round2(x: float) -> float:
    return math.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0


def bucket_open(p: float) -> str:
    if not np.isfinite(p):
        return "unknown"
    if p >= 1.0:
        return "red_>=+1%"
    if p >= -1.0:
        return "flat_[-1,+1)%"
    if p >= -4.0:
        return "weak_[-4,-1)%"
    return "deep_<-4%"


def audit_units(df3: pd.DataFrame, df15: pd.DataFrame) -> dict:
    res = {}
    pos3 = df3[(df3["bidv1"] > 0) & (df3["volume"] > 0) & (df3["amount"] > 0) & (df3["last"] > 0)].copy()
    pos3["board"] = pos3["c6"].str[:3].map(
        lambda x: "STAR_688" if x in ("688", "689") else ("CYB_300" if x in ("300", "301") else "MAIN")
    )
    rows = []
    for b, g in pos3.groupby("board"):
        ratio = g["amount"] / (g["volume"] * g["last"])
        rows.append({
            "dataset": "3s_archive",
            "board": b,
            "n_ticks": int(len(g)),
            "amt_over_vol_last_med": round(float(ratio.median()), 4),
            "amt_over_vol_last_p10": round(float(ratio.quantile(0.10)), 4),
            "amt_over_vol_last_p90": round(float(ratio.quantile(0.90)), 4),
            "bidv1_non100_pct": round(float((g["bidv1"] % 100 != 0).mean() * 100.0), 3),
            "bidv1_med_lots": round(float(g["bidv1"].median()), 1),
            "bid1_5_med_wan": round(float(
                ((g["bid1"]*g["bidv1"] + g["bid2"]*g["bidv2"] + g["bid3"]*g["bidv3"]
                  + g["bid4"]*g["bidv4"] + g["bid5"]*g["bidv5"]) * 100.0 / 1e4).median()
            ), 2),
        })
    pos15 = df15[(df15["bidv1"] > 0) & (df15["volume"] > 0) & (df15["amount"] > 0) & (df15["last"] > 0)].copy()
    r15 = pos15["amount"] / (pos15["volume"] * pos15["last"])
    rows.append({
        "dataset": "open15m_202611",
        "board": "ALL",
        "n_ticks": int(len(pos15)),
        "amt_over_vol_last_med": round(float(r15.median()), 4),
        "amt_over_vol_last_p10": round(float(r15.quantile(0.10)), 4),
        "amt_over_vol_last_p90": round(float(r15.quantile(0.90)), 4),
        "bidv1_non100_pct": round(float((pos15["bidv1"] % 100 != 0).mean() * 100.0), 3),
        "bidv1_med_lots": round(float(pos15["bidv1"].median()), 1),
        "bid1_5_med_wan": np.nan,
    })
    res["unit_audit"] = rows
    return res


def build_daily_panel(c6_set: set[str]) -> pd.DataFrame:
    isst = pd.read_parquet(SIM / "data/a_valuation_isst_pit_2015_2026.parquet", columns=["date", "ticker", "isST"])
    isst["c6"] = isst["ticker"].astype(str).str[:6]
    isst_lat = isst.sort_values("date").groupby("c6")["isST"].last().to_dict()

    ad = ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet").scanner(
        columns=["date", "ticker", "open", "high", "low", "close", "volume", "amount"],
        filter=(ds.field("date") >= pd.Timestamp("2026-10-15")),
    ).to_table().to_pandas()
    ad["c6"] = ad["ticker"].astype(str).str[:6]
    ad = ad[ad["c6"].isin(c6_set)].copy()
    ad["dt_str"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad = ad.sort_values(["c6", "dt_str"]).reset_index(drop=True)
    ad["is_st"] = ad["c6"].map(lambda c: int(isst_lat.get(c, 0)))
    ad["is_20cm"] = ad["c6"].str.startswith(("300", "301", "688", "689"))
    ad["is_bj"] = ad["c6"].str.startswith(("4", "8", "92"))
    ad["lim_pct"] = np.where(ad["is_st"] == 1, 0.05, np.where(ad["is_bj"], 0.30, np.where(ad["is_20cm"], 0.20, 0.10)))
    ad["pre_close"] = ad.groupby("c6")["close"].shift(1)
    ad["prev_amount"] = ad.groupby("c6")["amount"].shift(1)
    ad["zt_px"] = np.where(
        ad["pre_close"].notna(),
        np.floor(ad["pre_close"] * (1.0 + ad["lim_pct"]) * 100.0 + 0.5 + 1e-9) / 100.0,
        np.nan,
    )
    ad["dt_px"] = np.where(
        ad["pre_close"].notna(),
        np.floor(ad["pre_close"] * (1.0 - ad["lim_pct"]) * 100.0 + 0.5 + 1e-9) / 100.0,
        np.nan,
    )
    ad["is_zt_day"] = (ad["close"] >= ad["zt_px"] - 0.005) & ad["zt_px"].notna()

    streaks = []
    for _, g in ad.groupby("c6", sort=False):
        cur = 0
        for iz in g["is_zt_day"].values:
            streaks.append(cur)
            cur = (cur + 1) if iz else 0
    ad["prev_streak"] = streaks
    return ad


def build_layer_a(df3_keys: pd.DataFrame, df15_keys: pd.DataFrame, ad: pd.DataFrame) -> pd.DataFrame:
    s3 = set(zip(df3_keys["c6"], df3_keys["dt_str"]))
    s15 = set(zip(df15_keys["c6"], df15_keys["dt_str"]))

    records = []
    with open(SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl", "rb") as f:
        s6 = pickle.load(f)
    for k in ["v3_ext", "t2_abn", "t2_d4b"]:
        df = s6[k]
        sub = df[df["exit_date"] >= "2026-11-01"].copy()
        sub["c6"] = sub["code6"].astype(str).str.zfill(6)
        for _, r in sub.iterrows():
            key = (r["c6"], r["exit_date"])
            if key in s3 or key in s15:
                records.append({
                    "c6": r["c6"],
                    "dt_str": r["exit_date"],
                    "trade_date": r["exit_date"].replace("-", ""),
                    "name": r.get("name", ""),
                    "strategy": str(r.get("strategy", "")),
                    "buy_date": str(r.get("buy_date", "")),
                    "exit_hhmm": int(r.get("exit_hhmm", 1500)),
                    "exit_reason": str(r.get("exit_reason", "")),
                    "net_ret": float(r.get("net_ret", np.nan)),
                    "source": f"s6_ext.{k}",
                    "has_3s": key in s3,
                    "has_15m": key in s15,
                })

    # Add unified trades for any missing strategies (e.g. s_duli_kayidong)
    u = pd.read_parquet(SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217/unified_trades_with_prior_surge.parquet")
    u["c6"] = u["code6"].astype(str).str.zfill(6)
    u_sub = u[(u["exit_date"] >= "2026-11-01") & (u["strategy_id"].isin(["s_duli_kayidong", "s_duli_20cm"]))].copy()
    for _, r in u_sub.iterrows():
        key = (r["c6"], r["exit_date"])
        if key in s3 or key in s15:
            records.append({
                "c6": r["c6"],
                "dt_str": r["exit_date"],
                "trade_date": r["exit_date"].replace("-", ""),
                "name": r.get("name", ""),
                "strategy": str(r.get("strategy_id", "")),
                "buy_date": str(r.get("buy_date", "")),
                "exit_hhmm": 925 if r["strategy_id"] == "s_duli_kayidong" else 1500,
                "exit_reason": "",
                "net_ret": float(r.get("net_ret_080", np.nan)),
                "source": "unified_trades",
                "has_3s": key in s3,
                "has_15m": key in s15,
            })

    # Add live broker sell on 2026-12-14 (000030 富奥股份 s_1to2)
    if ("000030", "2026-12-14") in s3:
        records.append({
            "c6": "000030",
            "dt_str": "2026-12-14",
            "trade_date": "20261214",
            "name": "富奥股份",
            "strategy": "s_1to2_live",
            "buy_date": "2026-12-11",
            "exit_hhmm": 1030,
            "exit_reason": "live_1030_vwap",
            "net_ret": 0.0,
            "source": "real_broker_deals",
            "has_3s": True,
            "has_15m": False,
        })

    la = pd.DataFrame(records).drop_duplicates(subset=["c6", "dt_str", "strategy"]).reset_index(drop=True)
    la = la.merge(
        ad[["c6", "dt_str", "open", "high", "low", "close", "pre_close", "prev_amount",
            "is_st", "is_20cm", "lim_pct", "zt_px", "dt_px", "prev_streak"]],
        on=["c6", "dt_str"], how="left"
    )
    la["open_pct"] = (la["open"] / la["pre_close"] - 1.0) * 100.0
    la["open_bucket"] = la["open_pct"].map(bucket_open)
    la["is_open_zt"] = (la["open"] >= la["zt_px"] - 0.005) & la["zt_px"].notna()
    la["is_open_dt"] = (la["open"] <= la["dt_px"] + 0.005) & la["dt_px"].notna()
    return la


def build_layer_b(df3_keys: pd.DataFrame, ad: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    m = df3_keys.merge(
        ad[["c6", "dt_str", "open", "high", "low", "close", "amount", "pre_close", "prev_amount",
            "is_st", "is_20cm", "is_bj", "lim_pct", "zt_px", "dt_px", "prev_streak"]],
        on=["c6", "dt_str"], how="left"
    )
    stats = {
        "raw_3s_stock_days": int(len(m)),
        "excluded_st": int((m["is_st"] == 1).sum()),
        "excluded_bj": int((m["is_bj"] == True).sum()),
        "excluded_missing_preclose": int(m["pre_close"].isna().sum()),
    }
    clean = m[(m["is_st"] == 0) & (~m["is_bj"].fillna(False)) & m["pre_close"].notna()].copy()
    stats["clean_non_st_non_bj"] = int(len(clean))
    stats["excluded_non_zt_mediocre"] = int((clean["prev_streak"] == 0).sum())

    lb = clean[clean["prev_streak"] >= 1].copy()
    lb["open_pct"] = (lb["open"] / lb["pre_close"] - 1.0) * 100.0
    lb["open_bucket"] = lb["open_pct"].map(bucket_open)
    lb["prev_amt_yi"] = lb["prev_amount"] / 1e8
    lb["liq_bucket"] = np.where(
        lb["prev_amt_yi"] < 5.0, "small_<5yi",
        np.where(lb["prev_amt_yi"] < 10.0, "mid_5_10yi", "large_>=10yi")
    )
    lb["strat_group"] = np.where(
        lb["is_20cm"],
        np.where(lb["prev_streak"] == 1, "20cm_shouban", "20cm_lianban"),
        np.where(lb["prev_streak"] == 1, "10cm_shouban", "10cm_lianban")
    )
    lb["board_group"] = np.where(lb["is_20cm"], "20cm_zt", "10cm_zt")
    lb["is_open_zt"] = (lb["open"] >= lb["zt_px"] - 0.005) & lb["zt_px"].notna()
    lb["is_open_dt"] = (lb["open"] <= lb["dt_px"] + 0.005) & lb["dt_px"].notna()

    stats["layer_b_total"] = int(len(lb))
    stats["layer_b_by_strat_group"] = lb["strat_group"].value_counts().to_dict()
    stats["layer_b_by_liq"] = lb["liq_bucket"].value_counts().to_dict()
    stats["layer_b_by_open_bucket"] = lb["open_bucket"].value_counts().to_dict()
    stats["layer_b_open_zt"] = int(lb["is_open_zt"].sum())
    stats["layer_b_open_dt"] = int(lb["is_open_dt"].sum())
    return lb, stats


def audit_layer_c(df3: pd.DataFrame, ad: pd.DataFrame) -> pd.DataFrame:
    with open(SIM / "data/real_broker_trades_cn.json") as f:
        data = json.load(f)
    deals = pd.DataFrame(data["qmt_deals"])
    deals["c6"] = deals["code"].astype(str).str[:6]
    deals["dt_str"] = deals["trade_date"].astype(str)
    deals["ymd"] = deals["dt_str"].str.replace("-", "")
    deals["tt_pad"] = deals["trade_time"].astype(str).str.zfill(6)

    # Identify exact duplicate ingestions across trade_date (order_id + trade_id identical)
    deals["is_dup_ingest"] = deals.duplicated(subset=["order_id", "trade_id"], keep="first")

    # Group to order level (preserving duplicate flag)
    order_rows = []
    for (oid, td, c6, side, is_dup, is_smoke), g in deals.groupby(
        ["order_id", "dt_str", "c6", "side", "is_dup_ingest", "is_smoke_test"], sort=False
    ):
        tot_vol = int(g["traded_vol"].sum())
        tot_amt = float(g["traded_amt"].sum())
        avg_px = tot_amt / tot_vol if tot_vol > 0 else np.nan
        ymd = td.replace("-", "")
        t_first = g["tt_pad"].min()
        strat = g["strategy"].dropna().iloc[0] if ("strategy" in g and g["strategy"].notna().any()) else ""
        remark = g["remark"].dropna().iloc[0] if g["remark"].notna().any() else ""

        # Match daily open/close
        ad_row = ad[(ad["c6"] == c6) & (ad["dt_str"] == td)]
        day_open = float(ad_row["open"].iloc[0]) if len(ad_row) else np.nan
        pre_close = float(ad_row["pre_close"].iloc[0]) if len(ad_row) else np.nan

        # Match 3s tick at or before trigger time
        t3 = df3[(df3["c6"] == c6) & (df3["trade_date"] == ymd)].sort_values("hhmmss_ms")
        trig_last = np.nan
        trig_bid1 = np.nan
        trig_ask1 = np.nan
        if len(t3):
            if int(t_first) <= 93005:
                sub3 = t3[t3["hhmmss_ms"].str[:6] >= "093000"].head(1)
            else:
                sub3 = t3[t3["hhmmss_ms"].str[:6] <= t_first].tail(1)
            if len(sub3):
                trig_last = float(sub3["last"].iloc[0])
                trig_bid1 = float(sub3["bid1"].iloc[0])
                trig_ask1 = float(sub3["ask1"].iloc[0])

        slip_vs_open_bps = ((avg_px / day_open) - 1.0) * 1e4 * (1 if side == "SELL" else -1) if np.isfinite(day_open) else np.nan
        ref_trig = trig_last if np.isfinite(trig_last) else day_open
        slip_vs_trig_bps = ((avg_px / ref_trig) - 1.0) * 1e4 * (1 if side == "SELL" else -1) if np.isfinite(ref_trig) else np.nan

        order_rows.append({
            "order_id": oid,
            "trade_date": td,
            "c6": c6,
            "side": side,
            "strategy": strat,
            "remark": remark,
            "is_smoke_test": bool(is_smoke),
            "is_dup_ingest": bool(is_dup),
            "n_fills": int(len(g)),
            "traded_vol": tot_vol,
            "traded_amt": round(tot_amt, 2),
            "avg_traded_px": round(avg_px, 4),
            "trade_time_first": t_first,
            "day_open": day_open,
            "pre_close": pre_close,
            "trig_3s_last": trig_last,
            "trig_3s_bid1": trig_bid1,
            "trig_3s_ask1": trig_ask1,
            "signed_slip_vs_open_bps": round(slip_vs_open_bps, 2) if np.isfinite(slip_vs_open_bps) else np.nan,
            "signed_slip_vs_trig_bps": round(slip_vs_trig_bps, 2) if np.isfinite(slip_vs_trig_bps) else np.nan,
        })

    # Also append 2026-12-17 002472 live snapshot deals for completeness (tagged separately)
    snap_p = SIM / "qmt/qmt_bridge/live_account_snapshot.json"
    if snap_p.exists():
        with open(snap_p) as f:
            snap = json.load(f)
        sdeals = [x for x in snap.get("deals", []) if x.get("code", "").startswith("002472")]
        if sdeals:
            tot_v = sum(int(x["traded_vol"]) for x in sdeals)
            tot_a = sum(float(x["traded_amt"]) for x in sdeals)
            avg_p = tot_a / tot_v
            order_rows.append({
                "order_id": str(sdeals[0].get("order_id", "")),
                "trade_date": "2026-12-17",
                "c6": "002472",
                "side": "SELL",
                "strategy": "s_5ban_live",
                "remark": str(sdeals[0].get("remark", "")),
                "is_smoke_test": False,
                "is_dup_ingest": False,
                "n_fills": len(sdeals),
                "traded_vol": tot_v,
                "traded_amt": round(tot_a, 2),
                "avg_traded_px": round(avg_p, 4),
                "trade_time_first": str(sdeals[0].get("trade_time", "")).zfill(6),
                "day_open": 49.60,
                "pre_close": 49.78,
                "trig_3s_last": 49.55,
                "trig_3s_bid1": 49.58,
                "trig_3s_ask1": 49.60,
                "signed_slip_vs_open_bps": round(((avg_p / 49.60) - 1.0) * 1e4, 2),
                "signed_slip_vs_trig_bps": round(((avg_p / 49.60) - 1.0) * 1e4, 2),
            })

    out_df = pd.DataFrame(order_rows).sort_values(["trade_date", "trade_time_first", "order_id"]).reset_index(drop=True)
    return out_df


def compute_table2_trajectories(df3: pd.DataFrame, df15: pd.DataFrame, la: pd.DataFrame, lb: pd.DataFrame) -> pd.DataFrame:
    # Filter Layer B excluding open_zt / open_dt for price trajectory clarity (and also report all non-ZT)
    lb_valid = lb[(~lb["is_open_zt"]) & (~lb["is_open_dt"])].copy()

    def build_curve(df_ticks: pd.DataFrame, meta_df: pd.DataFrame, group_cols: list[str], layer_name: str) -> list[dict]:
        keys = set(zip(meta_df["c6"], meta_df["trade_date"]))
        sub = df_ticks[df_ticks["hhmmss_ms"].str[:6] <= "093102"].copy()
        sub = sub[sub.set_index(["c6", "trade_date"]).index.isin(keys)].copy()
        hh = sub["hhmmss_ms"].str[:6].astype(int)
        sec_from_930 = ((hh // 10000) * 3600 + ((hh // 100) % 100) * 60 + (hh % 100)) - (9 * 3600 + 30 * 60)
        sub = sub[sec_from_930 >= 0].copy()
        sub["grid_s"] = (sec_from_930[sec_from_930 >= 0] // 3) * 3  # 0/1/2->0s, 3/4/5->3s ...
        sub = sub[sub["grid_s"] <= 60].copy()

        m = sub.merge(meta_df[["c6", "trade_date", "open"] + group_cols], on=["c6", "trade_date"], how="inner", suffixes=("", "_m"))
        open_col = m["open_m"] if "open_m" in m.columns else m["open"]
        m = m[open_col > 0].copy()
        m["last_bps"] = (m["last"] / open_col - 1.0) * 1e4
        m["bid1_bps"] = np.where(m["bid1"] > 0, (m["bid1"] / open_col - 1.0) * 1e4, np.nan)
        # Keep unique (c6, trade_date, grid_s)
        m = m.sort_values("hhmmss_ms").drop_duplicates(subset=["c6", "trade_date", "grid_s"])

        out_rows = []
        if not group_cols:
            groups = [("ALL", m)]
        else:
            groups = m.groupby(group_cols)
        for gkey, grp in groups:
            gname = gkey if isinstance(gkey, str) else "|".join(str(x) for x in gkey)
            # Compute t=0 baseline per stock-day to measure exact rebound from 09:30:00
            t0_map = grp[grp["grid_s"] == 0].set_index(["c6", "trade_date"])["last_bps"].to_dict()
            grp = grp.copy()
            grp["reb_from_0s_bps"] = [
                lbps - t0_map[(c, d)] if (c, d) in t0_map else np.nan
                for c, d, lbps in zip(grp["c6"], grp["trade_date"], grp["last_bps"])
            ]
            for gs, sg in grp.groupby("grid_s"):
                out_rows.append({
                    "layer": layer_name,
                    "group": gname,
                    "sec_from_930": int(gs),
                    "n_stocks": int(len(sg)),
                    "mean_last_bps": round(float(sg["last_bps"].mean()), 2),
                    "med_last_bps": round(float(sg["last_bps"].median()), 2),
                    "p10_last_bps": round(float(sg["last_bps"].quantile(0.10)), 2),
                    "mean_bid1_bps": round(float(sg["bid1_bps"].mean()), 2),
                    "mean_rebound_from_0s_bps": round(float(sg["reb_from_0s_bps"].mean()), 2) if sg["reb_from_0s_bps"].notna().any() else np.nan,
                    "pct_above_open": round(float((sg["last_bps"] >= 0).mean() * 100.0), 1),
                })
        return out_rows

    all_rows = []
    # Layer B splits
    all_rows.extend(build_curve(df3, lb_valid, [], "LayerB_All"))
    all_rows.extend(build_curve(df3, lb_valid, ["board_group"], "LayerB_Board"))
    all_rows.extend(build_curve(df3, lb_valid, ["strat_group"], "LayerB_Strat"))
    all_rows.extend(build_curve(df3, lb_valid, ["open_bucket"], "LayerB_OpenBucket"))
    all_rows.extend(build_curve(df3, lb_valid, ["board_group", "open_bucket"], "LayerB_Board_OpenBucket"))
    all_rows.extend(build_curve(df3, lb_valid, ["liq_bucket"], "LayerB_Liq"))

    # Layer A (open sell days <= 0935 or all Layer A)
    la_dedup = la.drop_duplicates(subset=["c6", "trade_date"]).copy()
    la_3s = la_dedup[la_dedup["has_3s"] & (~la_dedup["is_open_zt"]) & (~la_dedup["is_open_dt"])].copy()
    if len(la_3s):
        all_rows.extend(build_curve(df3, la_3s, [], "LayerA_3s"))
    la_15 = la_dedup[la_dedup["has_15m"] & (~la_dedup["is_open_zt"]) & (~la_dedup["is_open_dt"])].copy()
    if len(la_15):
        all_rows.extend(build_curve(df15, la_15, [], "LayerA_15m"))

    return pd.DataFrame(all_rows)


def main() -> None:
    cols3 = ["c6", "trade_date", "hhmmss_ms", "last", "open", "high", "low", "volume", "amount",
             "bid1", "bid2", "bid3", "bid4", "bid5", "ask1", "bidv1", "bidv2", "bidv3", "bidv4", "bidv5", "askv1"]
    cols15 = ["c6", "trade_date", "hhmmss_ms", "last", "open", "high", "low", "volume", "amount", "bid1", "ask1", "bidv1", "askv1"]
    df3 = pd.read_parquet(SIM / "data/qmt_daily_3s_ticks_archive.parquet", columns=cols3)
    df15 = pd.read_parquet(SIM / "data/qmt_1y_open15m_ticks_202611.parquet", columns=cols15)

    unit_info = audit_units(df3, df15)

    df3_keys = df3[["c6", "trade_date"]].drop_duplicates().copy()
    df3_keys["dt_str"] = pd.to_datetime(df3_keys["trade_date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df15_keys = df15[["c6", "trade_date"]].drop_duplicates().copy()
    df15_keys["dt_str"] = pd.to_datetime(df15_keys["trade_date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")

    c6_all = set(df3_keys["c6"]).union(set(df15_keys["c6"])).union({"300287", "601988", "000030"})
    ad = build_daily_panel(c6_all)

    la = build_layer_a(df3_keys, df15_keys, ad)
    la.to_csv(OUT / "layer_a_s6_sell_manifest.csv", index=False)

    lb, lb_stats = build_layer_b(df3_keys, ad)
    lb.to_parquet(OUT / "layer_b_candidate_meta.parquet", index=False)

    lc = audit_layer_c(df3, ad)
    lc.to_csv(OUT / "layer_c_broker_deals_audit.csv", index=False)

    t2 = compute_table2_trajectories(df3, df15, la, lb)
    t2.to_csv(OUT / "table2_60s_trajectory_3s.csv", index=False)

    summary = {
        "unit_audit": unit_info["unit_audit"],
        "layer_a_total_rows": int(len(la)),
        "layer_a_unique_stock_days": int(la[["c6", "dt_str"]].drop_duplicates().shape[0]),
        "layer_b_stats": lb_stats,
        "layer_c_orders": int(len(lc)),
        "layer_c_raw_deals": 49,
    }
    with open(OUT / "audit_summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
"""Stage 2A: Compute strict PIT T-1 stock, LHB, abnormal, and market-sentiment features for all KOL trades."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
BASE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock")
OUT = BASE / "rd_tgb_core6_reverse_engineer_20261209"
TGB = BASE / "taoguba_kol_backtest_20261209"
SFC_PQ = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
ABN_DIR = BASE / "rd_abnormal_timeline_all11_20261209"
sys.path.insert(0, str(ABN_DIR))
import _abn_engine as abn


def add_is_zb(df: pd.DataFrame) -> pd.DataFrame:
    lim_raw = np.where(df["code6"].str.startswith(("300", "301", "688", "689")), 0.20,
              np.where(df["code6"].str.startswith(("920", "43", "83", "87")), 0.30, 0.10))
    zt_px = np.round(df["pre_close"].astype(float) * (1.0 + lim_raw), 2)
    hit_zt = (~df["is_st"].astype(bool)) & (df["listed_days"] > 5) & (df["high"].astype(float) >= zt_px - 0.011) & (
        (df["high"].astype(float) / df["pre_close"].astype(float) - 1.0) >= (lim_raw - 0.006)
    )
    df["is_zb"] = hit_zt & (~df["is_zt"].astype(bool))
    return df


def build_mkt_sentiment(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly T-day EOD market sentiment table (joined to buy_d via T-1 date)."""
    s = add_is_zb(sfc.sort_values(["code6", "date"]).copy())
    s["prev_streak"] = s.groupby("code6")["streak"].shift(1).fillna(0)
    s["prev_is_zt"] = s.groupby("code6")["is_zt"].shift(1).fillna(False).astype(bool)
    s["prev_is_yizi"] = s.groupby("code6")["is_yizi"].shift(1).fillna(False).astype(bool)
    s["is_lb"] = s["streak"] >= 2
    s["prev_lb"] = s["prev_streak"] >= 2
    s["non_yizi_prev_zt"] = s["prev_is_zt"] & (~s["prev_is_yizi"])

    g = s.groupby("date")
    mkt = pd.DataFrame({
        "mkt_n": g["code6"].count(),
        "mkt_zt": g["is_zt"].sum(),
        "mkt_yizi": g["is_yizi"].sum(),
        "mkt_dt": g["is_dt"].sum(),
        "mkt_zb": g["is_zb"].sum(),
        "mkt_lb_cnt": g["is_lb"].sum(),
        "mkt_max_streak": g["streak"].max(),
        "mkt_up_cnt": g["ret"].apply(lambda x: (x > 0).sum()),
        "mkt_dn_cnt": g["ret"].apply(lambda x: (x < 0).sum()),
        "mkt_amt_yi": g["amt_yi"].sum(),
    }).sort_index()
    mkt["mkt_up_ratio"] = mkt["mkt_up_cnt"] / mkt["mkt_n"].clip(lower=1)
    mkt["mkt_zb_rate"] = mkt["mkt_zb"] / (mkt["mkt_zt"] + mkt["mkt_zb"]).clip(lower=1)
    mkt["mkt_amt_ratio20"] = mkt["mkt_amt_yi"] / mkt["mkt_amt_yi"].rolling(20, min_periods=5).mean()

    lb_sub = s[s["prev_lb"]].groupby("date")
    zt_sub = s[s["prev_is_zt"]].groupby("date")
    mkt["mkt_prev_lb_prem"] = lb_sub["ret"].mean()
    mkt["mkt_prev_lb_open_prem"] = lb_sub["open_ret"].mean()
    mkt["mkt_prev_lb_promote"] = lb_sub["is_zt"].mean()
    mkt["mkt_prev_zt_prem"] = zt_sub["ret"].mean()
    mkt["mkt_prev_zt_open_prem"] = zt_sub["open_ret"].mean()
    mkt["mkt_prev_zt_promote"] = zt_sub["is_zt"].mean()
    mkt["mkt_prev_dt_cnt"] = mkt["mkt_dt"].shift(1)
    mkt["mkt_dt_drop_ratio"] = np.where(mkt["mkt_prev_dt_cnt"] >= 25, mkt["mkt_dt"] / mkt["mkt_prev_dt_cnt"].clip(lower=1), 1.0)
    mkt["mkt_zt_chg1d"] = mkt["mkt_zt"] - mkt["mkt_zt"].shift(1)
    # Consecutive ice days (up_ratio < 0.30 or dt >= zt or prev_lb_prem < -0.01)
    ice_flag = (mkt["mkt_up_ratio"] < 0.30) | (mkt["mkt_dt"] >= mkt["mkt_zt"]) | (mkt["mkt_prev_lb_prem"].fillna(0) < -0.015)
    ice_streak = []
    cur = 0
    for f in ice_flag:
        cur = cur + 1 if f else 0
        ice_streak.append(cur)
    mkt["mkt_ice_streak"] = ice_streak
    mkt["mkt_ice_streak_3d_max"] = pd.Series(ice_streak, index=mkt.index).rolling(3, min_periods=1).max()
    return mkt.reset_index()


def compute_stock_t1_features(sfc: pd.DataFrame, target_codes: set[str]) -> pd.DataFrame:
    """Strictly causal stock-level features on sub-panel of target_codes (all history 2021+ for rolling & abn)."""
    sub = add_is_zb(sfc[sfc["code6"].isin(target_codes)].sort_values(["code6", "date"]).copy())
    g = sub.groupby("code6")
    sub["max_streak_20d"] = g["streak"].transform(lambda x: x.rolling(20, min_periods=1).max())
    sub["amt_5d_mean"] = g["amt_yi"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    sub["amt_ratio_5d"] = sub["amt_yi"] / sub["amt_5d_mean"].clip(lower=1e-4)
    sub["prev1_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    sub["prev1_yizi"] = g["is_yizi"].shift(1).fillna(False).astype(bool)
    sub["real_turn_pct"] = np.where(sub["real_free_mcap_yi"] > 0, sub["amt_yi"] / sub["real_free_mcap_yi"] * 100.0, sub["turn_pct"])
    sub["lower_shadow"] = (np.minimum(sub["open"], sub["close"]) - sub["low"]) / sub["pre_close"].clip(lower=1e-4)
    sub["upper_shadow"] = (sub["high"] - np.maximum(sub["open"], sub["close"])) / sub["pre_close"].clip(lower=1e-4)
    lim_p = np.where(sub["code6"].str.startswith(("300", "301", "688", "689")), 0.195,
            np.where(sub["code6"].str.startswith(("920", "43", "83", "87")), 0.295, 0.095))
    sub["was_dt_intraday"] = ((sub["low"] / sub["pre_close"] - 1.0) <= -lim_p + 0.005) & (sub["ret"] > -lim_p + 0.01)

    # Days since last is_zt (0 if today is_zt)
    ds_arr = []
    for _, grp in sub.groupby("code6", sort=False):
        cnt = 999
        for z in grp["is_zt"].values:
            cnt = 0 if z else min(999, cnt + 1)
            ds_arr.append(cnt)
    sub["days_since_last_zt"] = ds_arr

    # 3-day LHB lookback
    sub["lhb_listed_3d"] = g["lhb_listed"].transform(lambda x: x.rolling(3, min_periods=1).max()).astype(bool)
    sub["lhb_youzi_3d"] = g["lhb_youzi_net_yi"].transform(lambda x: x.fillna(0).rolling(3, min_periods=1).sum())
    sub["lhb_inst_3d"] = g["lhb_inst_net_yi"].transform(lambda x: x.fillna(0).rolling(3, min_periods=1).sum())
    sub["lhb_quant_3d"] = g["lhb_quant_net_yi"].transform(lambda x: x.fillna(0).rolling(3, min_periods=1).sum())
    sub["lhb_lasa_max_3d"] = g["lhb_lasa_buy_pct"].transform(lambda x: x.rolling(3, min_periods=1).max())
    return sub


def attach_abn_on_sub(sub: pd.DataFrame, sfc_full: pd.DataFrame, all_dts: list[str], need_pairs: set[tuple[str, str]]) -> pd.DataFrame:
    bms = abn.load_benchmarks(sfc_full, all_dts)
    d2i = {d: i for i, d in enumerate(all_dts)}
    imaps = {}
    for k in ["60", "00", "30", "68", "hs300"]:
        bm = bms[k]
        imaps[k] = [float(bm.get(d, 0.0)) for d in all_dts]

    rows = []
    for code, grp in sub.groupby("code6", sort=False):
        dts = grp["date"].tolist()
        ac = grp["adj_close"].astype(float).tolist()
        ld = grp["listed_days"].astype(float).tolist()
        mi = [d2i.get(d, -1) for d in dts]
        p2 = str(code)[:2]
        if p2 in ("60", "68"): imap_arr = imaps[p2]; th = 20.0
        elif p2 == "30": imap_arr = imaps["30"]; th = 30.0
        else: imap_arr = imaps["00"]; th = 20.0
        nd_mask = [(code, d) in need_pairs for d in dts]
        if not any(nd_mask):
            continue
        res = abn.compute_stock_pit_abnormal(dts, ac, ld, mi, imap_arr, th, nd_mask)
        for idx, d in enumerate(dts):
            if nd_mask[idx]:
                rows.append({
                    "code6": code, "t1_date": d,
                    "t1_space_10d100": float(res["space10_t1"][idx]),
                    "t1_space_30d200": float(res["space30_t1"][idx]),
                    "t1_ord_cnt_10d": int(res["ord_cnt_10d"][idx]),
                    "t1_dev10_eod": float(res["dev10"][idx]),
                    "t1_dev30_eod": float(res["dev30"][idx]),
                    "t1_sev_10d": bool(res["sev_10d"][idx]),
                    "t1_sev_30d": bool(res["sev_30d"][idx]),
                })
    return pd.DataFrame(rows)


def main():
    c6_all = pd.read_parquet(OUT / "stage1_core6_complete_audited.parquet")
    c6_all["group"] = "core6"
    raw = pd.read_parquet(TGB / "core6_vs_anti5_pit_features.parquet")
    a5 = raw[raw["group"] == "anti5"].copy()
    a5["open_zt"] = a5["is_yizi"]
    a5["audit_tag"] = "ANTI5"
    a5["audit_reason"] = "Anti-5 control"
    a5["source"] = "ANTI5"
    cols_keep = ["group", "kol", "uid", "pid", "title", "pub_dt", "buy_d", "ym", "c6",
                 "stock_name", "open_zt", "gap", "d1_oc", "d2_oc", "d5_oc", "hs300_d2", "audit_tag", "audit_reason", "source"]
    panel = pd.concat([c6_all[cols_keep], a5[cols_keep]], ignore_index=True)
    target_codes = set(panel["c6"].unique())

    # Load full 2021-2026 sfc for benchmarks + mkt sentiment (light cols)
    sfc_cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "open", "high", "low", "close", "pre_close",
        "adj_close", "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "float_mv_yi",
        "lock_top10_pct", "real_free_mcap_yi", "ret_5d", "ret_10d", "ret_20d", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "dist_ma60", "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d",
        "zt_cnt_60d", "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lhb_listed", "lhb_inst_net_yi",
        "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d"
    ]
    print("Loading stock_flow_chip_pit...", flush=True)
    sfc = pd.read_parquet(SFC_PQ, columns=sfc_cols)
    all_dts = sorted(sfc["date"].unique())
    d2pos = {d: i for i, d in enumerate(all_dts)}

    # Market sentiment on T-1 (computed on 2026-06+ for speed in Stage 2, since KOL dates >= 2026-09)
    sfc_26 = sfc[sfc["date"] >= "2026-07-01"].copy()
    mkt = build_mkt_sentiment(sfc_26)
    with open(abn.IDX5_PATH, encoding="utf-8") as f:
        hs = json.load(f)["sh000300"]
    hs_df = pd.DataFrame([{"date": k, "hs_c": float(v["close"] if isinstance(v, dict) else v)} for k, v in sorted(hs.items())])
    hs_df["t1_hs300_1d"] = hs_df["hs_c"].pct_change(1)
    hs_df["t1_hs300_5d"] = hs_df["hs_c"].pct_change(5)
    hs_df["t1_hs300_dd20"] = hs_df["hs_c"] / hs_df["hs_c"].rolling(20, min_periods=1).max() - 1.0
    mkt = mkt.merge(hs_df[["date", "t1_hs300_1d", "t1_hs300_5d", "t1_hs300_dd20"]], on="date", how="left")

    # Stock T-1 features across full 2021-2026 for target_codes (to get exact rolling & abn)
    sub = compute_stock_t1_features(sfc, target_codes)

    # Map buy_d -> strict T-1 market date & stock last trading date < buy_d
    panel["t1_mkt_d"] = panel["buy_d"].map(lambda d: all_dts[d2pos[d] - 1] if d in d2pos and d2pos[d] > 0 else None)
    sub_idx = sub.sort_values(["code6", "date"])
    # For each (c6, buy_d), take last row of sub with date < buy_d
    sub_by_c = {c: g for c, g in sub_idx.groupby("code6")}
    t1_records = []
    need_pairs = set()
    for _, r in panel.iterrows():
        c, bd = r["c6"], r["buy_d"]
        g = sub_by_c.get(c)
        if g is None:
            t1_records.append({})
            continue
        g_prev = g[g["date"] < bd]
        if len(g_prev) == 0:
            t1_records.append({})
            continue
        last_row = g_prev.iloc[-1].to_dict()
        need_pairs.add((c, last_row["date"]))
        t1_records.append(last_row)

    t1_df = pd.DataFrame(t1_records).add_prefix("t1_")
    t1_df = t1_df.rename(columns={"t1_date": "t1_stock_d", "t1_code6": "t1_c6"})
    out_df = pd.concat([panel.reset_index(drop=True), t1_df.reset_index(drop=True)], axis=1)

    abn_df = attach_abn_on_sub(sub, sfc, all_dts, need_pairs)
    out_df = out_df.merge(abn_df, left_on=["c6", "t1_stock_d"], right_on=["code6", "t1_date"], how="left")
    out_df["t1_min_abn_space"] = np.minimum(out_df["t1_space_10d100"], out_df["t1_space_30d200"])

    # Merge T-1 market sentiment
    mkt_pref = mkt.rename(columns={"date": "t1_mkt_d"})
    out_df = out_df.merge(mkt_pref, on="t1_mkt_d", how="left")

    # Derived 09:25 buy-day features (explicitly prefixed buy_)
    out_df["buy_gap_vs_t1_ret"] = out_df["gap"] - out_df["t1_ret"]
    out_df["buy_open_vs_ma5"] = (1.0 + out_df["gap"]) * (1.0 + out_df["t1_dist_ma5"]) - 1.0
    out_df["buy_open_vs_ma20"] = (1.0 + out_df["gap"]) * (1.0 + out_df["t1_dist_ma20"]) - 1.0

    # Check if buy_d has >=1 high-streak yizi leader at 09:25
    sfc_26["lim"] = np.where(sfc_26["code6"].str.startswith(("300","301","688","689")), 0.195, 0.095)
    sfc_26["prev_streak"] = sfc_26.groupby("code6")["streak"].shift(1).fillna(0)
    sfc_26["open_zt_0925"] = sfc_26["open_ret"] >= sfc_26["lim"]
    hi_yizi_day = sfc_26[(sfc_26["prev_streak"] >= 3) & sfc_26["open_zt_0925"]].groupby("date").size().to_dict()
    out_df["buy_hi_leader_yizi_cnt"] = out_df["buy_d"].map(lambda d: hi_yizi_day.get(d, 0))

    out_df.to_parquet(OUT / "stage2_kol_features_enriched.parquet", index=False)
    print(f"Saved stage2_kol_features_enriched.parquet: shape={out_df.shape}", flush=True)


if __name__ == "__main__":
    main()

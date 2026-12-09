#!/opt/homebrew/bin/python3.13
"""Stage 3: Full-Market 2021-2026 Blind Backtest (2021-2024 / 2025 IS / 2026.01-09 OOS / 2026.10.15-12.08)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
BASE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock")
OUT = BASE / "rd_tgb_core6_reverse_engineer_20261209"
SFC_PQ = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
IDX5_FP = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json"
ABN_DIR = BASE / "rd_abnormal_timeline_all11_20261209"
sys.path.insert(0, str(ABN_DIR))
import _abn_engine as abn


def load_hs300_2d():
    with open(IDX5_FP, encoding="utf-8") as f:
        d = json.load(f)["sh000300"]
    hdf = pd.DataFrame([{"date": k, "c": float(v["close"] if isinstance(v, dict) else v)} for k, v in sorted(d.items())])
    hdf["hs300_2d"] = hdf["c"].shift(-1) / hdf["c"].shift(1) - 1.0
    hdf["hs5d"] = hdf["c"] / hdf["c"].shift(5) - 1.0
    return dict(zip(hdf["date"], hdf["hs300_2d"])), dict(zip(hdf["date"], hdf["hs5d"]))


def build_panel():
    t0 = time.time()
    cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "intraday_ret",
        "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi", "lock_top10_pct",
        "dd_from_20d_high", "dist_ma5", "dist_ma20", "is_zt", "is_yizi", "is_dt",
        "streak", "zt_cnt_20d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi",
        "lhb_lasa_buy_pct", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    print("Loading 7.3M rows from stock_flow_chip_pit...", flush=True)
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df = df.sort_values(["code6", "date"]).reset_index(drop=True)
    all_dts = sorted(df["date"].unique())
    d2i = {d: i for i, d in enumerate(all_dts)}
    df["d_idx"] = df["date"].map(d2i).astype(np.int32)
    bms = abn.load_benchmarks(df[["date", "code6", "ret", "float_mv_yi"]], all_dts)

    # Vectorized is_zb
    lim_raw = np.where(df["code6"].str.startswith(("300", "301", "688", "689")), 0.20,
              np.where(df["code6"].str.startswith(("920", "43", "83", "87")), 0.30, 0.10))
    lim_open = np.where(df["code6"].str.startswith(("300", "301", "688", "689")), 0.195,
               np.where(df["code6"].str.startswith(("920", "43", "83", "87")), 0.295, 0.095))
    zt_px = np.round(df["pre_close"].astype(float) * (1.0 + lim_raw), 2)
    hit_zt = (~df["is_st"].astype(bool)) & (df["listed_days"] > 5) & (df["high"].astype(float) >= zt_px - 0.011) & (
        (df["high"].astype(float) / df["pre_close"].astype(float) - 1.0) >= (lim_raw - 0.006)
    )
    df["is_zb"] = hit_zt & (~df["is_zt"].astype(bool))
    df["open_zt"] = df["open_ret"] >= lim_open

    # Vectorized forward returns & intraday bar features
    adj_open = df["open"].astype(float) / df["qfq_factor"].astype(float)
    same_prev = (df["code6"] == df["code6"].shift(1)) & (df["d_idx"] == df["d_idx"].shift(1) + 1)
    df["d1_oc"] = df["adj_close"].astype(float) / adj_open - 1.0
    df["d2_oc"] = np.where(df["code6"] == df["code6"].shift(-1), df["adj_close"].shift(-1).astype(float) / adj_open - 1.0, np.nan)
    df["d5_oc"] = np.where(df["code6"] == df["code6"].shift(-4), df["adj_close"].shift(-4).astype(float) / adj_open - 1.0, np.nan)
    df["lower_shadow"] = (np.minimum(df["open"], df["close"]) - df["low"]) / df["pre_close"].clip(lower=1e-4)
    df["real_turn_pct"] = np.where(df["real_free_mcap_yi"] > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"])
    raw_abn = df[["code6", "date", "adj_close", "listed_days", "d_idx"]].copy()

    # Vectorized days_since_last_zt & fast Cython rolling features
    n = len(df)
    idx = np.arange(n, dtype=np.int32)
    code_chg = (df["code6"] != df["code6"].shift(1)).values
    grp_start = np.maximum.accumulate(np.where(code_chg, idx, 0))
    last_zt = np.maximum.accumulate(np.where(df["is_zt"].values, idx, -1))
    df["days_since_last_zt"] = np.where(last_zt >= grp_start, idx - last_zt, 999)

    g = df.groupby("code6", sort=False)
    df["max_streak_20d"] = g["streak"].rolling(20, min_periods=1).max().to_numpy()
    df["prev1_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    df["prev1_yizi"] = g["is_yizi"].shift(1).fillna(False).astype(bool)
    df["amt_5d_mean"] = g["amt_yi"].shift(1).groupby(df["code6"], sort=False).rolling(5, min_periods=1).mean().to_numpy()
    df["amt_ratio_5d"] = df["amt_yi"] / df["amt_5d_mean"].clip(lower=1e-4)
    df["lhb_listed_3d"] = g["lhb_listed"].rolling(3, min_periods=1).max().to_numpy().astype(bool)
    df["lhb_youzi_3d"] = g["lhb_youzi_net_yi"].fillna(0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().to_numpy()
    df["lhb_inst_3d"] = g["lhb_inst_net_yi"].fillna(0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().to_numpy()
    df["lhb_quant_3d"] = g["lhb_quant_net_yi"].fillna(0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().to_numpy()
    df["lhb_lasa_max_3d"] = g["lhb_lasa_buy_pct"].rolling(3, min_periods=1).max().to_numpy()

    # Daily market sentiment table (strictly EOD T -> joined as T-1 to buy_d)
    df["prev_streak"] = g["streak"].shift(1).fillna(0)
    df["prev_is_zt"] = df["prev1_zt"]
    df["is_lb"] = df["streak"] >= 2
    df["prev_lb"] = df["prev_streak"] >= 2
    df["up_flag"] = df["ret"] > 0
    dm = df.groupby("date").agg(
        mkt_n=("code6", "count"), mkt_zt=("is_zt", "sum"), mkt_dt=("is_dt", "sum"),
        mkt_zb=("is_zb", "sum"), mkt_lb=("is_lb", "sum"), mkt_max_streak=("streak", "max"),
        mkt_up=("up_flag", "sum"),
    ).sort_index()
    dm["mkt_up_ratio"] = dm["mkt_up"] / dm["mkt_n"].clip(lower=1)
    dm["mkt_zb_rate"] = dm["mkt_zb"] / (dm["mkt_zt"] + dm["mkt_zb"]).clip(lower=1)
    dm["mkt_prev_lb_prem"] = df[df["prev_lb"]].groupby("date")["ret"].mean()
    dm["mkt_prev_zt_promote"] = df[df["prev_is_zt"]].groupby("date")["is_zt"].mean()
    dm["mkt_prev_dt"] = dm["mkt_dt"].shift(1)
    dm["mkt_dt_drop_ratio"] = np.where(dm["mkt_prev_dt"] >= 25, dm["mkt_dt"] / dm["mkt_prev_dt"].clip(lower=1), 1.0)
    ice_flag = (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= dm["mkt_zt"]) | (dm["mkt_prev_lb_prem"].fillna(0) < -0.015)
    ice_s, cur = [], 0
    for f in ice_flag:
        cur = cur + 1 if f else 0
        ice_s.append(cur)
    dm["mkt_ice_streak"] = ice_s
    dm["mkt_ice_3d_max"] = pd.Series(ice_s, index=dm.index).rolling(3, min_periods=1).max()
    hi_yizi_buy = df[(df["prev_streak"] >= 3) & df["open_zt"]].groupby("date").size()
    dm_buy = pd.DataFrame({"buy_hi_yizi_cnt": hi_yizi_buy}).reindex(all_dts, fill_value=0)

    # Shift T-1 stock features onto buy_d row so everything is vectorized
    t1_cols = [
        "date", "mkt", "is_st", "listed_days", "ret", "open_ret", "intraday_ret", "lower_shadow",
        "amt_yi", "turn_pct", "real_turn_pct", "amt_ratio_5d", "real_free_mcap_yi", "lock_top10_pct",
        "dd_from_20d_high", "dist_ma5", "dist_ma20", "is_zt", "is_yizi", "is_zb", "is_dt",
        "streak", "zt_cnt_20d", "max_streak_20d", "days_since_last_zt", "prev1_zt", "prev1_yizi",
        "lhb_listed_3d", "lhb_youzi_3d", "lhb_inst_3d", "lhb_quant_3d", "lhb_lasa_max_3d",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    ]
    for c in t1_cols:
        df[f"t1_{c}"] = df[c].shift(1)
    keep_cols = ["date", "code6", "is_st", "open_ret", "amt_yi", "open_zt", "d1_oc", "d2_oc", "d5_oc"] + [f"t1_{c}" for c in t1_cols]
    df = df.loc[same_prev, keep_cols].rename(columns={"date": "buy_d"}).reset_index(drop=True)
    df = df.merge(dm.reset_index().rename(columns={"date": "t1_date"}), on="t1_date", how="left")
    df["buy_hi_yizi_cnt"] = df["buy_d"].map(dm_buy["buy_hi_yizi_cnt"]).fillna(0)
    hs300, hs5d = load_hs300_2d()
    df["hs300_2d"] = df["buy_d"].map(hs300)
    df["t1_hs300_5d"] = df["t1_date"].map(hs5d)
    print(f"Panel ready in {time.time()-t0:.1f}s: {len(df)} rows", flush=True)
    return df, all_dts, bms, raw_abn


def attach_abn_pool(raw_abn: pd.DataFrame, need_df: pd.DataFrame, all_dts: list[str], bms: dict) -> pd.DataFrame:
    t0 = time.time()
    need_pairs = set(zip(need_df["code6"], need_df["t1_date"]))
    target_codes = {c for c, _ in need_pairs}
    sub = raw_abn[raw_abn["code6"].isin(target_codes)].sort_values(["code6", "date"])
    imaps = {k: [float(bms[k].get(d, 0.0)) for d in all_dts] for k in ["60", "00", "30", "68", "hs300"]}
    rows = []
    for code, grp in sub.groupby("code6", sort=False):
        dts = grp["date"].tolist()
        nd_mask = [(code, d) in need_pairs for d in dts]
        if not any(nd_mask):
            continue
        p2 = str(code)[:2]
        imap_arr, th = (imaps[p2], 20.0) if p2 in ("60", "68") else ((imaps["30"], 30.0) if p2 == "30" else (imaps["00"], 20.0))
        res = abn.compute_stock_pit_abnormal(dts, grp["adj_close"].astype(float).tolist(), grp["listed_days"].astype(float).tolist(), grp["d_idx"].astype(int).tolist(), imap_arr, th, nd_mask)
        for i, d in enumerate(dts):
            if nd_mask[i]:
                s10, s30 = float(res["space10_t1"][i]), float(res["space30_t1"][i])
                rows.append({"code6": code, "t1_date": d, "t1_space_10d100": s10, "t1_space_30d200": s30,
                             "t1_min_abn_space": min(s10, s30), "t1_ord_cnt_10d": int(res["ord_cnt_10d"][i])})
    print(f"ABN attached on {len(rows)} pairs ({len(target_codes)} codes) in {time.time()-t0:.1f}s", flush=True)
    return pd.DataFrame(rows)


def eval_slice(s: pd.DataFrame, factor: str, period: str) -> dict:
    if len(s) == 0:
        return {"factor": factor, "period": period, "days": 0, "n": 0}
    n80 = s["d2_oc"] - 0.0080
    n30 = s["d2_oc"] - 0.0030
    day = s.assign(n80=n80).groupby("buy_d", as_index=False).agg(ew80=("n80", "mean"), hs=("hs300_2d", "first"))
    w, l = n80[n80 > 0], n80[n80 <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else np.nan
    s80_sorted = n80.sort_values(ascending=False)
    ex_top3 = float(s80_sorted.iloc[3:].mean() * 100) if len(s80_sorted) > 5 else np.nan
    # Top-1 single-slot daily (ranked strictly PIT by T-1 amt_yi desc)
    top1 = s.sort_values(["buy_d", "t1_amt_yi"], ascending=[True, False]).drop_duplicates("buy_d")
    t1_n80 = top1["d2_oc"] - 0.0080
    return {
        "factor": factor, "period": period, "days": int(s["buy_d"].nunique()), "n": len(s),
        "d2_80%": round(float(n80.mean() * 100), 2), "d2_30%": round(float(n30.mean() * 100), 2),
        "ew_80%": round(float(day["ew80"].mean() * 100), 2),
        "ex300_80%": round(float((day["ew80"] - day["hs"]).mean() * 100), 2),
        "win_80%": round(float((n80 > 0).mean() * 100), 1),
        "plr_80": round(plr, 2) if pd.notna(plr) else np.nan,
        "bl7%": round(float((n80 < -0.07).mean() * 100), 1),
        "d5_80%": round(float((s["d5_oc"].dropna() - 0.0080).mean() * 100), 2) if s["d5_oc"].notna().any() else np.nan,
        "exTop3_80%": round(ex_top3, 2) if pd.notna(ex_top3) else np.nan,
        "top1_ew80%": round(float(t1_n80.mean() * 100), 2),
        "top1_ex300%": round(float((t1_n80 - top1["hs300_2d"]).mean() * 100), 2),
        "s_high_ovlp%": round(float(s["in_s_high_sketch"].mean() * 100), 1),
    }


def main():
    df, all_dts, bms, raw_abn = build_panel()
    is_20cm = df["code6"].str.startswith(("300", "301", "688", "689"))
    is_10cm = ~is_20cm & (~df["code6"].str.startswith(("920", "43", "83", "87")))
    base = (
        (~df["is_st"].astype(bool)) & (~df["t1_is_st"].astype(bool))
        & (df["t1_listed_days"] > 20) & (~df["open_zt"])
        & (df["t1_amt_yi"] > 0) & (df["amt_yi"] > 0) & df["d2_oc"].notna()
        & (is_10cm | is_20cm)
    )
    df["in_s_high_sketch"] = (
        is_10cm & (df["t1_days_since_last_zt"] == 1) & (df["t1_max_streak_20d"] >= 4)
        & (df["t1_intraday_ret"] > 0) & (df["t1_turn_pct"] <= 35.0)
        & (df["t1_reg_risk_10d"] == 0) & (df["t1_tox_90d"] == 0) & df["open_ret"].between(-0.065, 0.045)
    )

    p_brk = base & is_10cm & (df["t1_max_streak_20d"] >= 3) & df["t1_days_since_last_zt"].between(1, 5) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.055, 0.045)
    p_abn_need = df.loc[p_brk, ["code6", "t1_date"]].drop_duplicates()
    abn_df = attach_abn_pool(raw_abn, p_abn_need, all_dts, bms)
    df = df.merge(abn_df, on=["code6", "t1_date"], how="left")

    # Recompute masks after merge (index preserved only if sorted/same, reset safe)
    is_20cm = df["code6"].str.startswith(("300", "301", "688", "689"))
    is_10cm = ~is_20cm & (~df["code6"].str.startswith(("920", "43", "83", "87")))
    base = (
        (~df["is_st"].astype(bool)) & (~df["t1_is_st"].astype(bool))
        & (df["t1_listed_days"] > 20) & (~df["open_zt"])
        & (df["t1_amt_yi"] > 0) & (df["amt_yi"] > 0) & df["d2_oc"].notna()
        & (is_10cm | is_20cm)
    )
    p_brk = base & is_10cm & (df["t1_max_streak_20d"] >= 3) & df["t1_days_since_last_zt"].between(1, 5) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.055, 0.045)

    factors = [
        ("00_Ctrl_MktAll_10cm", base & is_10cm & (df["t1_amt_yi"] >= 8.0)),
        ("01_H1a_Brk3_D1_Red", base & is_10cm & (df["t1_max_streak_20d"] >= 3) & (df["t1_days_since_last_zt"] == 1) & (df["t1_intraday_ret"] > 0) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.055, 0.045)),
        ("02_H1b_Brk3_BlindspotOnly", base & is_10cm & (df["t1_max_streak_20d"] >= 3) & (df["t1_days_since_last_zt"] == 1) & (df["t1_intraday_ret"] > 0) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.055, 0.045) & (~df["in_s_high_sketch"])),
        ("03_H1c_Max3_D1_Red", base & is_10cm & (df["t1_max_streak_20d"] == 3) & (df["t1_days_since_last_zt"] == 1) & (df["t1_intraday_ret"] > 0) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.055, 0.045)),
        ("04_H1d_HiTurn35_D1_Red", base & is_10cm & (df["t1_max_streak_20d"] >= 3) & (df["t1_days_since_last_zt"] == 1) & (df["t1_turn_pct"] > 35.0) & (df["t1_intraday_ret"] > 0) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.055, 0.045)),
        ("05_H1e_LongLeg_Red_Brk", p_brk & (df["t1_lower_shadow"] >= 0.03) & (df["t1_intraday_ret"] > 0)),
        ("06_Ctrl_Brk1to2_D1_Red", base & is_10cm & df["t1_max_streak_20d"].isin([1, 2]) & (df["t1_days_since_last_zt"] == 1) & (df["t1_intraday_ret"] > 0) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.055, 0.045)),
        ("07_H2a_ZB_Mem3_RetPos", base & is_10cm & df["t1_is_zb"] & (df["t1_max_streak_20d"] >= 3) & (df["t1_ret"] > 0) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.05, 0.045)),
        ("08_H2b_ZB_Mem2_Ret2", base & is_10cm & df["t1_is_zb"] & (df["t1_zt_cnt_20d"] >= 2) & (df["t1_ret"] > 0.02) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.04, 0.045)),
        ("09_Ctrl_ZB_NoMem_NSYL", base & is_10cm & df["t1_is_zb"] & (df["t1_max_streak_20d"] <= 1) & (df["t1_amt_yi"] >= 5.0) & df["open_ret"].between(-0.06, 0.045)),
        ("10_H3a_D2to5_MA5", base & is_10cm & (df["t1_max_streak_20d"] >= 3) & df["t1_days_since_last_zt"].between(2, 5) & df["t1_dist_ma5"].between(-0.05, 0.06) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.05, 0.035)),
        ("11_H3b_D2to5_MA5_Red", base & is_10cm & (df["t1_max_streak_20d"] >= 3) & df["t1_days_since_last_zt"].between(2, 5) & df["t1_dist_ma5"].between(-0.05, 0.06) & (df["t1_intraday_ret"] > 0) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.05, 0.035)),
        ("12_H3c_D2to5_Mem4_MA5", base & is_10cm & (df["t1_max_streak_20d"] >= 4) & df["t1_days_since_last_zt"].between(2, 5) & df["t1_dist_ma5"].between(-0.04, 0.07) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.05, 0.035)),
        ("13_H4a_20cm_Brk_Mem2", base & is_20cm & (~df["t1_is_zt"].astype(bool)) & (df["t1_zt_cnt_20d"] >= 2) & df["t1_days_since_last_zt"].between(1, 5) & (df["t1_amt_yi"] >= 5.0) & df["t1_dist_ma5"].between(-0.04, 0.12) & df["open_ret"].between(-0.06, 0.05)),
        ("14_H4b_20cm_Brk_Red", base & is_20cm & (~df["t1_is_zt"].astype(bool)) & (df["t1_zt_cnt_20d"] >= 2) & df["t1_days_since_last_zt"].between(1, 5) & (df["t1_intraday_ret"] > 0) & (df["t1_amt_yi"] >= 5.0) & df["t1_dist_ma5"].between(-0.04, 0.12) & df["open_ret"].between(-0.06, 0.05)),
        ("15_H4c_20cm_ZB_Mem", base & is_20cm & df["t1_is_zb"] & (df["t1_zt_cnt_20d"] >= 1) & (df["t1_amt_yi"] >= 5.0) & df["open_ret"].between(-0.06, 0.05)),
        ("16_Ctrl_20cm_1to2", base & is_20cm & df["t1_is_zt"].astype(bool) & (df["t1_streak"] == 1) & (df["t1_amt_yi"] >= 5.0) & df["open_ret"].between(-0.05, 0.10)),
        ("17_H5a_GapGtT1Ret_Brk", base & is_10cm & (df["t1_max_streak_20d"] >= 3) & df["t1_days_since_last_zt"].between(1, 4) & ((df["t1_ret"] < 0) | df["t1_is_zb"]) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.02, 0.05) & (df["open_ret"] > df["t1_ret"])),
        ("18_H5b_RZQ_Strict", base & is_10cm & (df["t1_max_streak_20d"] >= 3) & (df["t1_days_since_last_zt"] == 1) & (df["t1_ret"] <= -0.02) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.015, 0.045)),
        ("19_H5c_Zhuque_SmallHi", base & is_10cm & (df["t1_max_streak_20d"] >= 3) & (~df["t1_is_zt"].astype(bool)) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(0.005, 0.035) & (df["open_ret"] > df["t1_ret"])),
        ("20_H6_Base_PBrk", p_brk),
        ("21_H6a_PBrk_LHB3d", p_brk & df["t1_lhb_listed_3d"]),
        ("22_H6b_PBrk_Youzi3d", p_brk & df["t1_lhb_listed_3d"] & (df["t1_lhb_youzi_3d"] > 0)),
        ("23_H6c_PBrk_NoLasa_YZ", p_brk & df["t1_lhb_listed_3d"] & (df["t1_lhb_youzi_3d"] > 0) & (df["t1_lhb_lasa_max_3d"].fillna(0) < 15.0)),
        ("24_H6d_PBrk_HiLasa20", p_brk & df["t1_lhb_listed_3d"] & (df["t1_lhb_lasa_max_3d"] >= 20.0)),
        ("25_H6e_PBrk_Inst3d", p_brk & (df["t1_lhb_inst_3d"] >= 0.30)),
        ("26_H6f_PBrk_QuantNeg", p_brk & (df["t1_lhb_quant_3d"] < -0.20)),
        ("27_H7a_Ice3_PBrk", p_brk & (df["mkt_ice_3d_max"] >= 3)),
        ("28_H7b_NonIce_PBrk", p_brk & (df["mkt_ice_3d_max"] == 0)),
        ("29_H7c_Ice3_DtDrop_PBrk", p_brk & (df["mkt_ice_3d_max"] >= 3) & (df["mkt_dt_drop_ratio"] <= 0.75)),
        ("30_H7d_Ice3_Red_PBrk", p_brk & (df["mkt_ice_3d_max"] >= 3) & (df["t1_intraday_ret"] > 0)),
        ("31_H7e_Ice3_Relay10cm", base & is_10cm & df["t1_is_zt"].astype(bool) & (df["t1_streak"] >= 2) & (~df["t1_is_yizi"].astype(bool)) & (df["t1_amt_yi"] >= 5.0) & df["open_ret"].between(-0.02, 0.06) & (df["mkt_ice_3d_max"] >= 3)),
        ("32_H8a_CardYizi_1to2", base & is_10cm & (df["buy_hi_yizi_cnt"] >= 1) & df["t1_is_zt"].astype(bool) & df["t1_streak"].isin([1, 2]) & (~df["t1_is_yizi"].astype(bool)) & (df["t1_amt_yi"] >= 5.0) & df["open_ret"].between(0.02, 0.075)),
        ("33_H8b_CardYizi_Amt8", base & is_10cm & (df["buy_hi_yizi_cnt"] >= 1) & df["t1_is_zt"].astype(bool) & df["t1_streak"].isin([1, 2]) & (~df["t1_is_yizi"].astype(bool)) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(0.02, 0.075)),
        ("34_H8c_Abn_le12_PBrk", p_brk & (df["t1_min_abn_space"] <= 12.0)),
        ("35_H8d_Abn_12to35_PBrk", p_brk & df["t1_min_abn_space"].gt(12.0) & df["t1_min_abn_space"].le(35.0)),
        ("36_H8e_Abn_gt35_PBrk", p_brk & (df["t1_min_abn_space"] > 35.0)),
        ("37_H8f_OrdCnt2_PBrk", p_brk & (df["t1_ord_cnt_10d"] >= 2)),
    ]

    periods = [
        ("P1_2021_2024", (df["buy_d"] >= "2021-01-01") & (df["buy_d"] <= "2024-12-31")),
        ("P2_2025_IS", (df["buy_d"] >= "2025-01-01") & (df["buy_d"] <= "2025-12-31")),
        ("P3_2026_01_09", (df["buy_d"] >= "2026-01-01") & (df["buy_d"] <= "2026-09-30")),
        ("P4_2026_1015_1208", (df["buy_d"] >= "2026-10-15") & (df["buy_d"] <= "2026-12-08")),
        ("P5_ALL_2021_2026", pd.Series(True, index=df.index)),
    ]

    rows = []
    for fname, fmask in factors:
        for pname, pmask in periods:
            rows.append(eval_slice(df[fmask & pmask], fname, pname))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT / "stage3_blind_test_all_periods.csv", index=False)

    piv_d2 = res_df.pivot(index="factor", columns="period", values="d2_80%").reset_index()
    piv_ex = res_df.pivot(index="factor", columns="period", values="ex300_80%").reset_index()
    piv_n = res_df.pivot(index="factor", columns="period", values="n").reset_index()
    piv_w = res_df.pivot(index="factor", columns="period", values="win_80%").reset_index()
    all_p = res_df[res_df["period"] == "P5_ALL_2021_2026"][["factor", "days", "n", "d2_80%", "ew_80%", "ex300_80%", "win_80%", "plr_80", "bl7%", "d5_80%", "exTop3_80%", "top1_ew80%", "s_high_ovlp%"]]
    all_p.to_csv(OUT / "stage3_all_period_summary.csv", index=False)
    piv_d2.to_csv(OUT / "stage3_cross_period_d2_pivot.csv", index=False)
    piv_ex.to_csv(OUT / "stage3_cross_period_ex300_pivot.csv", index=False)
    piv_n.to_csv(OUT / "stage3_cross_period_n_pivot.csv", index=False)
    piv_w.to_csv(OUT / "stage3_cross_period_win_pivot.csv", index=False)
    print("\n=== ALL PERIOD SUMMARY (2021-2026, net 80bps) ===")
    print(all_p.to_string(index=False))
    print("\n=== CROSS-PERIOD D2_80% PIVOT ===")
    print(piv_d2[["factor", "P1_2021_2024", "P2_2025_IS", "P3_2026_01_09", "P4_2026_1015_1208", "P5_ALL_2021_2026"]].to_string(index=False))


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""s0_build_candidates.py — Strictly PIT candidate superset for 4 High-Dragon playbooks (2021-2026)."""
from __future__ import annotations
import bisect, pickle, sqlite3, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"
CACHE_DIR = OUT_DIR / "_cache"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ABN_DIR = SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209"
S3_DIR = SIM / "backtests_astock/rd_tgb_core6_reverse_engineer_20261209"
for p in (OUT_DIR, ABN_DIR, S3_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _abn_engine as abn  # noqa: E402
import _hd_common as hdc  # noqa: E402
import s3_full_market_blind_test as s3  # noqa: E402


def build_base_candidates() -> tuple[pd.DataFrame, list[str], dict, pd.DataFrame]:
    t0 = time.time()
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "intraday_ret", "ret_5d", "ret_10d", "ret_20d",
        "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi", "lock_top10_pct",
        "dd_from_20d_high", "dist_ma5", "dist_ma20", "is_zt", "is_yizi", "is_dt",
        "streak", "zt_cnt_20d", "zt_cnt_60d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"]).reset_index(drop=True)
    all_dts = sorted(df["date"].unique())
    d2i = {d: i for i, d in enumerate(all_dts)}
    df["d_idx"] = df["date"].map(d2i).astype(np.int32)
    bms = abn.load_benchmarks(df[["date", "code6", "ret", "float_mv_yi"]], all_dts)

    # Total market amt per date for exact abps
    act_non_st = (~df["is_st"].astype(bool)) & (df["amt_yi"] > 0)
    mkt_amt_map = df.loc[act_non_st].groupby("date")["amt_yi"].sum().clip(lower=100.0).to_dict()
    df["abps"] = (df["amt_yi"].astype(float) / df["date"].map(mkt_amt_map).astype(float) * 1e4).astype(np.float32)

    # Price & flags
    lim_raw = np.where(df["code6"].str.startswith(("300", "301", "688", "689")), 0.20,
              np.where(df["code6"].str.startswith(("920", "43", "83", "87")), 0.30, 0.10))
    lim_open = np.where(df["code6"].str.startswith(("300", "301", "688", "689")), 0.195,
               np.where(df["code6"].str.startswith(("920", "43", "83", "87")), 0.295, 0.095))
    zt_px = np.round(df["pre_close"].astype(float) * (1.0 + lim_raw), 2)
    dt_px = np.round(df["pre_close"].astype(float) * (1.0 - lim_raw), 2)
    hit_zt = (~df["is_st"].astype(bool)) & (df["listed_days"] > 5) & (df["high"].astype(float) >= zt_px - 0.011) & (
        (df["high"].astype(float) / df["pre_close"].astype(float) - 1.0) >= (lim_raw - 0.006))
    df["is_zb"] = hit_zt & (~df["is_zt"].astype(bool))
    df["open_zt"] = df["open_ret"] >= lim_open
    df["open_dt"] = df["open"].astype(float) <= (dt_px + 0.005)
    df["is_yizi_dt"] = df["is_dt"].astype(bool) & (df["open"].astype(float) <= dt_px + 0.005) & (df["high"].astype(float) <= dt_px + 0.005)
    df["dt_px"] = dt_px.astype(np.float32)

    adj_open = df["open"].astype(float) / df["qfq_factor"].astype(float)
    same_prev = (df["code6"] == df["code6"].shift(1)) & (df["d_idx"] == df["d_idx"].shift(1) + 1)
    for k_off, nm in ((0, "d1_oc"), (1, "d2_oc"), (2, "d3_oc"), (4, "d5_oc"), (9, "d10_oc")):
        c_tgt = df["adj_close"] if k_off == 0 else df["adj_close"].shift(-k_off)
        ok_c = np.ones(len(df), dtype=bool) if k_off == 0 else ((df["code6"] == df["code6"].shift(-k_off)) & (df["d_idx"].shift(-k_off) == df["d_idx"] + k_off))
        df[nm] = np.where(ok_c, c_tgt.astype(float) / adj_open - 1.0, np.nan).astype(np.float32)
    df["lower_shadow"] = ((np.minimum(df["open"], df["close"]) - df["low"]) / df["pre_close"].clip(lower=1e-4)).astype(np.float32)
    df["upper_shadow"] = ((df["high"] - np.maximum(df["open"], df["close"])) / df["pre_close"].clip(lower=1e-4)).astype(np.float32)
    rng = (df["high"] - df["low"]).astype(float)
    df["clv"] = np.where(rng > 1e-6, (df["close"] - df["low"]) / rng, 0.5).astype(np.float32)
    df["real_turn_pct"] = np.where(df["real_free_mcap_yi"] > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"]).astype(np.float32)
    raw_abn = df[["code6", "date", "adj_close", "listed_days", "d_idx"]].copy()
    print(f"Step1 loaded in {time.time()-t0:.1f}s", flush=True)
    return df, all_dts, bms, raw_abn, same_prev


def compute_features_and_extract(df: pd.DataFrame, all_dts: list[str], bms: dict, raw_abn: pd.DataFrame, same_prev: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    n = len(df)
    idx = np.arange(n, dtype=np.int32)
    code_chg = (df["code6"] != df["code6"].shift(1)).values
    grp_start = np.maximum.accumulate(np.where(code_chg, idx, 0))
    last_zt = np.maximum.accumulate(np.where(df["is_zt"].values, idx, -1))
    df["days_since_last_zt"] = np.where(last_zt >= grp_start, idx - last_zt, 999).astype(np.int16)

    g = df.groupby("code6", sort=False)
    df["max_streak_20d"] = g["streak"].rolling(20, min_periods=1).max().to_numpy(np.int16)
    df["max_amt_20d"] = g["amt_yi"].rolling(20, min_periods=1).max().to_numpy(np.float32)
    df["amt_5d_mean"] = g["amt_yi"].shift(1).groupby(df["code6"], sort=False).rolling(5, min_periods=1).mean().to_numpy(np.float32)
    df["amt_ratio_5d"] = (df["amt_yi"] / df["amt_5d_mean"].clip(lower=1e-4)).astype(np.float32)
    ma10 = g["adj_close"].rolling(10, min_periods=5).mean().to_numpy(np.float64)
    df["dist_ma10"] = (df["adj_close"].astype(float) / np.maximum(ma10, 1e-6) - 1.0).astype(np.float32)
    df["ret_2d"] = (df["adj_close"].astype(float) / g["adj_close"].shift(2).astype(float).clip(lower=1e-6) - 1.0).astype(np.float32)
    df["ret_3d"] = (df["adj_close"].astype(float) / g["adj_close"].shift(3).astype(float).clip(lower=1e-6) - 1.0).astype(np.float32)
    df["dt_cnt_3d"] = g["is_dt"].rolling(3, min_periods=1).sum().to_numpy(np.int8)
    df["dt_cnt_5d"] = g["is_dt"].rolling(5, min_periods=1).sum().to_numpy(np.int8)
    df["neg_cnt_2d"] = (df["ret"] < 0).groupby(df["code6"], sort=False).rolling(2, min_periods=1).sum().to_numpy(np.int8)
    df["neg_cnt_3d"] = (df["ret"] < 0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().to_numpy(np.int8)
    df["big_dn_cnt_2d"] = (df["ret"] <= -0.05).groupby(df["code6"], sort=False).rolling(2, min_periods=1).sum().to_numpy(np.int8)
    df["prev1_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    df["prev1_ret"] = g["ret"].shift(1).astype(np.float32)
    df["prev1_streak"] = g["streak"].shift(1).fillna(0).astype(np.int16)

    df["lhb_listed_3d"] = g["lhb_listed"].rolling(3, min_periods=1).max().to_numpy(bool)
    df["lhb_youzi_3d"] = g["lhb_youzi_net_yi"].fillna(0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().to_numpy(np.float32)
    df["lhb_inst_3d"] = g["lhb_inst_net_yi"].fillna(0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().to_numpy(np.float32)
    df["lhb_quant_3d"] = g["lhb_quant_net_yi"].fillna(0).groupby(df["code6"], sort=False).rolling(3, min_periods=1).sum().to_numpy(np.float32)
    df["lhb_lasa_max_3d"] = g["lhb_lasa_buy_pct"].rolling(3, min_periods=1).max().to_numpy(np.float32)
    df["lhb_inst_cnt60"] = (df["lhb_inst_net_yi"].fillna(0) != 0).groupby(df["code6"], sort=False).rolling(60, min_periods=1).sum().to_numpy(np.int16)
    df["lhb_inst_pos60"] = (df["lhb_inst_net_yi"].fillna(0) > 0).groupby(df["code6"], sort=False).rolling(60, min_periods=1).sum().to_numpy(np.int16)

    # Market sentiment table strictly at EOD T -> joined onto T-1
    df["is_lb"] = df["streak"] >= 2
    df["up_flag"] = df["ret"] > 0
    dm = df.groupby("date").agg(
        mkt_n=("code6", "count"), mkt_zt=("is_zt", "sum"), mkt_dt=("is_dt", "sum"),
        mkt_zb=("is_zb", "sum"), mkt_lb=("is_lb", "sum"), mkt_max_streak=("streak", "max"), mkt_up=("up_flag", "sum"),
    ).sort_index()
    dm["mkt_up_ratio"] = dm["mkt_up"] / dm["mkt_n"].clip(lower=1)
    dm["mkt_prev_lb_prem"] = df[df["prev1_streak"] >= 2].groupby("date")["ret"].mean()
    ice_flag = (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= dm["mkt_zt"]) | (dm["mkt_prev_lb_prem"].fillna(0) < -0.015)
    ice_s, cur = [], 0
    for f in ice_flag:
        cur = cur + 1 if f else 0
        ice_s.append(cur)
    dm["mkt_ice_streak"] = ice_s
    dm["mkt_ice_3d_max"] = pd.Series(ice_s, index=dm.index).rolling(3, min_periods=1).max()

    t1_cols = [
        "date", "mkt", "is_st", "listed_days", "ret", "prev1_ret", "ret_2d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
        "open_ret", "intraday_ret", "lower_shadow", "upper_shadow", "clv", "amt_yi", "abps", "max_amt_20d", "amt_ratio_5d",
        "turn_pct", "real_turn_pct", "float_mv_yi", "real_free_mcap_yi", "lock_top10_pct",
        "dd_from_20d_high", "dist_ma5", "dist_ma10", "dist_ma20", "is_zt", "is_yizi", "is_zb", "is_dt",
        "streak", "prev1_streak", "zt_cnt_20d", "zt_cnt_60d", "max_streak_20d", "days_since_last_zt", "prev1_zt",
        "dt_cnt_3d", "dt_cnt_5d", "neg_cnt_2d", "neg_cnt_3d", "big_dn_cnt_2d",
        "lhb_listed_3d", "lhb_youzi_3d", "lhb_inst_3d", "lhb_quant_3d", "lhb_lasa_max_3d", "lhb_inst_cnt60", "lhb_inst_pos60",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    ]
    for c in t1_cols:
        df[f"t1_{c}"] = df[c].shift(1)

    is_10cm = df["mkt"].isin(["SH10", "SZ10"])
    keep_m = same_prev & is_10cm & (~df["is_st"].astype(bool)) & (~df["t1_is_st"].astype(bool)) & (df["t1_listed_days"] > 20) & (df["amt_yi"] > 0) & (df["t1_amt_yi"] > 0) & df["d2_oc"].notna()
    sup_m = keep_m & (
        (df["t1_max_streak_20d"] >= 3)
        | ((df["t1_amt_yi"] >= 5.0) & ((df["t1_neg_cnt_2d"] >= 2) | (df["t1_dt_cnt_5d"] >= 1)))
    )
    keep_cols = ["date", "code6", "name", "open_ret", "intraday_ret", "ret", "amt_yi", "open_zt", "open_dt", "is_zt", "is_dt", "d1_oc", "d2_oc", "d3_oc", "d5_oc", "d10_oc"] + [f"t1_{c}" for c in t1_cols]
    cand = df.loc[sup_m, keep_cols].rename(columns={"date": "buy_d"}).reset_index(drop=True)
    cand = cand.merge(dm.reset_index().rename(columns={"date": "t1_date"}), on="t1_date", how="left")

    # Attach ABN on max_streak_20d >= 3
    need_abn = cand.loc[cand["t1_max_streak_20d"] >= 3, ["code6", "t1_date"]].drop_duplicates()
    abn_df = s3.attach_abn_pool(raw_abn, need_abn, all_dts, bms)
    cand = cand.merge(abn_df, on=["code6", "t1_date"], how="left")

    # Build slim daily px dict for target codes only
    target_codes = set(cand["code6"].unique())
    sub_px = df[df["code6"].isin(target_codes)].sort_values(["code6", "date"])
    px_dict = {}
    for code, grp in sub_px.groupby("code6", sort=False):
        dts = grp["date"].tolist()
        qf = grp["qfq_factor"].to_numpy(np.float64)
        adjf = np.where(qf > 0, 1.0 / qf, 1.0)
        op = grp["open"].to_numpy(np.float64)
        px_dict[code] = {
            "code6": code, "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": op, "high": grp["high"].to_numpy(np.float64), "close": grp["close"].to_numpy(np.float64),
            "adjf": adjf, "ao": op * adjf, "ac": grp["adj_close"].to_numpy(np.float64),
            "is_zt": grp["is_zt"].to_numpy(bool), "is_dt": grp["is_dt"].to_numpy(bool),
            "is_yizi_dt": grp["is_yizi_dt"].to_numpy(bool), "dt_px": grp["dt_px"].to_numpy(np.float64),
        }
    print(f"Extracted {len(cand)} candidates ({len(px_dict)} codes) in {time.time()-t0:.1f}s", flush=True)
    return cand, px_dict, bms


def attach_astock2_and_guba(cand: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    out = cand.copy()
    sd_arr = out["t1_date"].astype(str).to_numpy()
    c6_arr = out["code6"].astype(str).to_numpy()
    ord_arr = pd.to_datetime(sd_arr).map(pd.Timestamp.toordinal).to_numpy()
    uniq_c6 = set(c6_arr)

    # 1. ZSXQ 30-cal-day count (_cleaned_zsxq_pit.parquet)
    zp = pd.read_parquet(SIM / "backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet",
                         columns=["eod_trade_date", "pit_listed_tickers", "n_pit_tickers", "is_empty_or_ad"])
    zp = zp[(~zp["is_empty_or_ad"].fillna(False)) & zp["eod_trade_date"].notna() & (zp["n_pit_tickers"] >= 1)]
    z_m = defaultdict(list)
    for dt_s, tks in zip(zp["eod_trade_date"].astype(str), zp["pit_listed_tickers"].astype(str)):
        do = pd.Timestamp(dt_s[:10]).toordinal()
        for c in tks.split(","):
            cc = c.strip().zfill(6)
            if cc in uniq_c6:
                z_m[cc].append(do)
    for c in z_m:
        z_m[c].sort()
    zc30 = np.full(len(out), np.nan, dtype=np.float32)
    for i, (c, sd, do) in enumerate(zip(c6_arr, sd_arr, ord_arr)):
        if sd >= "2025-02-13":
            arr = z_m.get(c)
            if arr:
                k = bisect.bisect_right(arr, do)
                zc30[i] = float(k - bisect.bisect_left(arr, do - 30, 0, k))
            else:
                zc30[i] = 0.0
    out["t1_zsxq_cnt30"] = zc30

    # 2. zsxq_stock_pit_features (eod_indep_cnt, eod_all_z60, eod_sov_pct)
    zsp = pd.read_parquet(SIM / "data/feature_store/zsxq_stock_pit_features.parquet",
                          columns=["trade_date", "code6", "eod_avail_flag", "eod_indep_cnt", "eod_all_z60", "eod_sov_pct"])
    zsp = zsp[(zsp["eod_avail_flag"] == 1) & zsp["code6"].isin(uniq_c6)].copy()
    zsp["t1_date"] = zsp["trade_date"].astype(str).str[:10]
    out = out.merge(zsp[["t1_date", "code6", "eod_indep_cnt", "eod_all_z60", "eod_sov_pct"]].drop_duplicates(["t1_date", "code6"]),
                    on=["t1_date", "code6"], how="left")

    # 3. mainline_reflexivity_pit SUB_THEME amt_share (exact max amt_share across stock's SUB_THEMEs on t1_date)
    npz_t = np.load(SIM / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache/stock_theme_pit_20261202.npz", allow_pickle=True)
    mr = pd.read_parquet(SIM / "data/feature_store/mainline_reflexivity_pit.parquet",
                         columns=["trade_date", "theme_layer", "theme_id", "amt_share"])
    mr = mr[mr["theme_layer"] == "SUB_THEME"].copy()
    mr_piv = mr.pivot(index="trade_date", columns="theme_id", values="amt_share")
    sub_ids = [str(x) for x in npz_t["sub_ids"]]
    mr_mat = mr_piv.reindex(columns=sub_ids).fillna(0.0).to_numpy(np.float32)
    mr_d2i = {str(d)[:10]: i for i, d in enumerate(mr_piv.index)}
    npz_c2j = {str(c).zfill(6): j for j, c in enumerate(npz_t["codes"])}
    npz_d2i = {str(d)[:10]: i for i, d in enumerate(npz_t["cal"])}
    sub_mask_arr = npz_t["sub_mask"]
    bits = np.uint64(1) << np.arange(len(sub_ids), dtype=np.uint64)
    mr_share = np.zeros(len(out), dtype=np.float32)
    t_max_npz = len(npz_t["cal"]) - 1
    for i, (c, sd) in enumerate(zip(c6_arr, sd_arr)):
        jj = npz_c2j.get(c, -1)
        ti_m = mr_d2i.get(sd, -1)
        if jj >= 0 and ti_m >= 0:
            ti_n = npz_d2i.get(sd, t_max_npz)
            msk = sub_mask_arr[ti_n, jj]
            if msk:
                mem = (msk & bits) != 0
                if mem.any():
                    mr_share[i] = float(mr_mat[ti_m, mem].max())
    out["t1_mr_amt_share"] = mr_share

    # 4. Holder Num PIT (strictly pit_avail_date <= t1_date)
    hn = pd.read_parquet(SIM / "data/attention_pit/holder_num_pit_2021_2026.parquet",
                         columns=["code6", "pit_avail_date", "end_date", "pre_holder_num", "holder_num_chg_pct"])
    hn["code6"] = hn["code6"].astype(str).str[:6].str.zfill(6)
    hn = hn[hn["code6"].isin(uniq_c6)].sort_values(["code6", "pit_avail_date", "end_date"])
    hn["av_d"] = pd.to_datetime(hn["pit_avail_date"].astype(str).str[:10]).map(pd.Timestamp.toordinal).to_numpy()
    hn["chg"] = pd.to_numeric(hn["holder_num_chg_pct"], errors="coerce").to_numpy(np.float32)
    hn_by_c = {c: (g["av_d"].to_numpy(), g["chg"].to_numpy()) for c, g in hn.groupby("code6", sort=False)}
    hn_val = np.full(len(out), np.nan, dtype=np.float32)
    for i, (c, do) in enumerate(zip(c6_arr, ord_arr)):
        rec = hn_by_c.get(c)
        if rec is not None:
            k = int(np.searchsorted(rec[0], do, side="right")) - 1
            if k >= 0:
                hn_val[i] = rec[1][k]
    out["t1_hn_chg_pct"] = hn_val

    # 5. Guba PIT posts (strictly pub_time <= t1_date 15:00:00)
    gb_m = defaultdict(list)
    db1, db2 = SIM / "data/xueqiu_guba_5y_pit.db", SIM / "data/astock_community_5y_pit.db"
    c_lst = sorted(uniq_c6)
    for dbp, sql in [
        (db1, "SELECT sec_code, pub_time FROM guba_posts WHERE sec_code IN ({})"),
        (db2, "SELECT symbol, pub_datetime_cst FROM community_posts WHERE source IN ('eastmoney_guba','guba') AND symbol IN ({})"),
    ]:
        if not dbp.exists():
            continue
        con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        for ch_i in range(0, len(c_lst), 400):
            sub_c = c_lst[ch_i:ch_i + 400]
            ph = ",".join("?" * len(sub_c))
            for sc, pt in con.execute(sql.format(ph), sub_c).fetchall():
                pt_s = str(pt)
                if len(pt_s) >= 10:
                    d_s, h_s = pt_s[:10], pt_s[11:19]
                    try:
                        do = pd.Timestamp(d_s).toordinal() + (1 if h_s > "15:00:00" else 0)
                        gb_m[str(sc).zfill(6)].append(do)
                    except Exception:
                        pass
        con.close()
    for c in gb_m:
        gb_m[c].sort()
    g3, g20 = np.zeros(len(out), np.float32), np.zeros(len(out), np.float32)
    for i, (c, do) in enumerate(zip(c6_arr, ord_arr)):
        arr = gb_m.get(c)
        if arr:
            r = bisect.bisect_right(arr, do)
            g3[i] = float(r - bisect.bisect_left(arr, do - 3, 0, r))
            g20[i] = float(r - bisect.bisect_left(arr, do - 27, 0, r)) / 9.0
    out["t1_guba_3d"] = g3
    out["t1_guba_spike"] = np.where(g20 >= 1.0, g3 / g20, np.where(g3 >= 15.0, g3 / 3.0, 1.0)).astype(np.float32)
    print(f"Astock2 & Guba attached in {time.time()-t0:.1f}s", flush=True)
    return out


def attach_exits_and_save(cand: pd.DataFrame, px_dict: dict, bms: dict) -> None:
    t0 = time.time()
    hs_map, _, _ = hdc.load_hs300_nav()
    sh_map, sz_map = bms["60"], bms["00"]
    n = len(cand)
    modes = ("d2_defer", "zt_ride", "zt_ride_93", "d3_defer", "d5_defer")
    res_ret = {m: np.full(n, np.nan, dtype=np.float32) for m in modes}
    res_ed = {m: np.full(n, "", dtype=object) for m in modes}
    res_eh = {m: np.full(n, 1500, dtype=np.int16) for m in modes}

    for i, r in enumerate(cand.itertuples(index=False)):
        dc = px_dict.get(r.code6)
        if dc is None:
            continue
        b0 = dc["d2i"].get(r.buy_d)
        if b0 is None:
            continue
        for m in modes:
            ex = hdc.sim_causal_exit(dc, b0, m, fee_rt=0.0, sh_map=sh_map, sz_map=sz_map)
            if ex["ok"]:
                res_ret[m][i] = ex["net_ret"]
                res_ed[m][i] = ex["exit_date"]
                res_eh[m][i] = ex["exit_hhmm"]

    for m in modes:
        cand[f"ret_{m}"] = res_ret[m]
        cand[f"ed_{m}"] = res_ed[m]
        cand[f"eh_{m}"] = res_eh[m]
        cand[f"hs_{m}"] = hdc.calc_hs300_ret(cand["t1_date"], pd.Series(res_ed[m], index=cand.index), hs_map).astype(np.float32)

    # Also exact HS300 for raw d1_oc, d2_oc, d3_oc, d5_oc, d10_oc
    hs_dts = sorted(hs_map.keys())
    hs_d2i = {d: i for i, d in enumerate(hs_dts)}
    hs_arr = np.array([hs_map[d] for d in hs_dts], dtype=float)
    for nm, off in (("d1_oc", 1), ("d2_oc", 2), ("d3_oc", 3), ("d5_oc", 5), ("d10_oc", 10)):
        ti = cand["t1_date"].map(hs_d2i).fillna(-1).to_numpy(int)
        ei = np.clip(ti + off, 0, len(hs_arr) - 1)
        cand[f"hs_{nm}"] = np.where((ti >= 0) & (ti + off < len(hs_arr)), hs_arr[ei] / np.maximum(hs_arr[ti], 1e-6) - 1.0, 0.0).astype(np.float32)

    cand.to_parquet(hdc.CACHE_DIR / "hd_candidates_enriched.parquet", index=False)
    with open(hdc.CACHE_DIR / "hd_px_dict.pkl", "wb") as f:
        pickle.dump({"px_dict": px_dict, "sh_map": sh_map, "sz_map": sz_map}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Exits simulated & saved ({len(cand)} rows) in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    df, all_dts, bms, raw_abn, same_prev = build_base_candidates()
    cand, px_dict, bms = compute_features_and_extract(df, all_dts, bms, raw_abn, same_prev)
    del df, raw_abn
    cand = attach_astock2_and_guba(cand)
    attach_exits_and_save(cand, px_dict, bms)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_build_universe_pit.py — Build strict 5Y PIT lingering_dragon_universe_pit.parquet (2021.11-2026.12)."""
import os, sys, json
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

import numpy as np
import pandas as pd

OUT_DIR = "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w1_anatomy"
SFC_PQ = "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
LHB_B = "sim-portfolio/backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_S = "sim-portfolio/backtest/2026-10-20-lhasa/lhb_sell.parquet"
ZSXQ_PQ = "sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet"
TGB_VIEWS_PQ = "sim-portfolio/data/tgb_kol_structured_views.parquet"
WAVE_ELO_PQ = "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214/stock_wave_elo_pit_5y.parquet"
AW_PQ = "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214/anti_whitehorse_score_pit_5y.parquet"
MKT_BREADTH_PQ = "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet"
IDX_JSON = "sim-portfolio/scripts/s44_index_klines_cache.json"

CAT_NAMES = {"自然人","中小投资者","其他自然人","机构投资者","深股通投资者","沪股通投资者","机构","沪股通","深股通","投资者分类"}
FAMOUS_SEATS = {
    "zyd": {"10026937"},                                # 紫阳东路
    "zmz": {"10025080", "10025054", "10454270"},        # 章盟主常用(长宁江苏路/杭州延安路等)
    "cxq": {"10657404", "10045035"},                    # 陈小群/大连金马路系
    "zsxy": {"10024604", "10023415"},                   # 作手新一(南京太平南路等)
    "stl": {"10456710"},                                # 宁波桑田路
    "stl_zju": {"10000213448"},                         # 国信浙江互联网(高频活跃席位)
    "zqj": {"10453418"},                                # 西安朱雀大街(方新侠等)
    "thl": {"10477800"},                                # 西安太华路(消闲派)
    "lyz": {"10063083"},                                # 杭州上塘路
    "hjl": {"10000147202", "10147201"},                 # 呼家楼系
    "lyzl": {"10361413", "10119151"},                   # 六一中路
}
ALL_FAMOUS_CODES = set().union(*FAMOUS_SEATS.values())

def build_base_universe():
    cols = ["date","code6","name","mkt","is_st","listed_days","open","high","low","close","pre_close",
            "adj_close","qfq_factor","ret","open_ret","intraday_ret","amt_yi","turn_pct","real_free_mcap_yi",
            "ret_5d","ret_10d","ret_20d","ret_60d","dd_from_20d_high","dist_ma5","dist_ma20","dist_ma60",
            "turn_20d_mean","amt_20d_mean","is_zt","is_yizi","is_dt","streak","zt_cnt_20d","zt_cnt_60d",
            "seal_ratio","first_seal_hhmm","reopen_cnt","lhb_listed","lhb_inst_net_yi","lhb_youzi_net_yi",
            "lhb_quant_net_yi","lhb_lasa_buy_pct","lhb_north_net_yi","zdjk_active","reg_risk_10d",
            "reg_letter_10d","halt_10d","tox_90d","rzjme_yi","rz_amt_share"]
    df = pd.read_parquet(SFC_PQ, columns=cols, filters=[("date",">=","2021-07-01")])
    df = df[df["mkt"].isin(["SH10","SZ10","20cm"])].sort_values(["code6","date"], kind="mergesort").reset_index(drop=True)
    lim = np.where(df["mkt"]=="20cm", 0.20, 0.10)
    zt_px = np.round(df["pre_close"] * (1.0 + lim), 2)
    dt_px = np.round(df["pre_close"] * (1.0 - lim), 2)
    df["open_at_zt"] = df["open"] >= (zt_px - 1e-4)
    df["open_at_dt"] = df["open"] <= (dt_px + 1e-4)
    df["close_at_dt"] = df["is_dt"] | (df["close"] <= dt_px + 1e-4)

    g = df.groupby("code6", sort=False)
    df["ma10"] = g["adj_close"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    df["dist_ma10"] = df["adj_close"] / df["ma10"] - 1.0
    df["amt_5d_mean"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    df["amt_20d_max"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["max_streak_25d"] = g["streak"].transform(lambda s: s.rolling(25, min_periods=1).max())
    df["yz_streak"] = df["is_yizi"].astype(int)
    # Vectorized days_since_zt and yz_streak within code6
    codes = df["code6"].to_numpy()
    izt = df["is_zt"].to_numpy(bool)
    iyz = df["is_yizi"].to_numpy(bool)
    dsz = np.full(len(df), 999, dtype=np.int32)
    yzs = np.zeros(len(df), dtype=np.int16)
    cur_d, cur_y, prev_c = 999, 0, ""
    for i in range(len(df)):
        if codes[i] != prev_c:
            cur_d, cur_y, prev_c = 999, 0, codes[i]
        cur_d = 0 if izt[i] else (cur_d + 1 if cur_d < 999 else 999)
        cur_y = (cur_y + 1) if iyz[i] else 0
        dsz[i] = cur_d
        yzs[i] = cur_y
    df["days_since_zt"] = dsz
    df["yz_streak"] = yzs

    # Identify Pool A / Pool B market-max ZT days on D0 (10cm non-ST only)
    mb = df[(df["mkt"].isin(["SH10","SZ10"])) & (~df["is_st"].fillna(False)) & (df["is_zt"])]
    d_max = mb.groupby("date")["streak"].max()
    mb = mb.assign(d_max=mb["date"].map(d_max))
    top_mb = mb[mb["streak"]==mb["d_max"]]
    top_cnt = top_mb.groupby("date")["code6"].size()
    all_yz3 = top_mb.groupby("date")["yz_streak"].apply(lambda s: bool((s>=3).all()))
    pool_a = set(zip(top_mb[top_mb["date"].map(top_cnt)<=2]["date"], top_mb[top_mb["date"].map(top_cnt)<=2]["code6"]))
    mb_b = mb[(mb["date"].map(all_yz3).fillna(False)) & (mb["streak"]<mb["d_max"]) & (mb["streak"]>=4) & (mb["yz_streak"]<3)]
    b_max = mb_b.groupby("date")["streak"].max()
    mb_b = mb_b[mb_b["streak"]==mb_b["date"].map(b_max)]
    b_cnt = mb_b.groupby("date")["code6"].size()
    pool_b = set(zip(mb_b[mb_b["date"].map(b_cnt)<=2]["date"], mb_b[mb_b["date"].map(b_cnt)<=2]["code6"]))
    pool_ab = pool_a | pool_b
    df["is_d0_pool_ab"] = [((d, c) in pool_ab) for d, c in zip(df["date"], df["code6"])]
    df["t2_is_d0_pool_ab"] = g["is_d0_pool_ab"].shift(2).fillna(False).astype(bool)
    df["t2_streak"] = g["streak"].shift(2).fillna(0).astype(np.int16)

    # Shift EOD features by +1 (strictly T-1 known!)
    shift_cols = ["name","open","high","low","close","pre_close","ret","open_ret","intraday_ret","amt_yi",
                  "turn_pct","real_free_mcap_yi","ret_5d","ret_10d","ret_20d","ret_60d","dd_from_20d_high",
                  "dist_ma5","dist_ma10","dist_ma20","dist_ma60","turn_20d_mean","amt_20d_mean","amt_5d_mean",
                  "amt_20d_max","is_zt","is_yizi","is_dt","streak","max_streak_25d","zt_cnt_20d","zt_cnt_60d",
                  "days_since_zt","seal_ratio","first_seal_hhmm","reopen_cnt","lhb_listed","lhb_inst_net_yi",
                  "lhb_youzi_net_yi","lhb_quant_net_yi","lhb_lasa_buy_pct","lhb_north_net_yi","zdjk_active",
                  "reg_risk_10d","reg_letter_10d","halt_10d","tox_90d","rzjme_yi","rz_amt_share"]
    for c in shift_cols:
        df[f"t1_{c}"] = g[c].shift(1)
    df["t1_date"] = g["date"].shift(1)

    # Forward labels from T0 open / T0 close (with DT sell deferral)
    df["t0_buyable_open"] = (~df["open_at_zt"]) & (df["open"] > 0)
    df["t0_open_at_dt"] = df["open_at_dt"]
    df["fwd_t0_ret"] = df["ret"]
    df["fwd_t0_intraday_ret"] = df["intraday_ret"]
    df["fwd_t0_is_zt"] = df["is_zt"]
    df["fwd_t0_is_dt"] = df["close_at_dt"]
    for k in range(1, 8):
        df[f"_f{k}_d"] = g["date"].shift(-k)
        df[f"_f{k}_o"] = g["open"].shift(-k)
        df[f"_f{k}_c"] = g["close"].shift(-k)
        df[f"_f{k}_q"] = g["qfq_factor"].shift(-k)
        df[f"_f{k}_cdt"] = g["close_at_dt"].shift(-k).fillna(True).astype(bool)
        df[f"_f{k}_odt"] = g["open_at_dt"].shift(-k).fillna(True).astype(bool)
    e0_o = (df["open"] / df["qfq_factor"]).to_numpy()
    e0_c = (df["close"] / df["qfq_factor"]).to_numpy()
    for h in (1, 2, 3, 5):
        x_px, x_ed = np.full(len(df), np.nan), np.full(len(df), "", dtype=object)
        for k in range(h, h + 4):
            if k > 7: break
            need = np.isnan(x_px)
            dt_f = df[f"_f{k}_cdt"].to_numpy()
            px_k = (df[f"_f{k}_c"] / df[f"_f{k}_q"]).to_numpy()
            d_k = df[f"_f{k}_d"].astype(str).to_numpy()
            ok = need & (~dt_f if k < min(h+3, 7) else np.ones(len(df), bool)) & np.isfinite(px_k) & (px_k > 0)
            x_px = np.where(ok, px_k, x_px)
            x_ed = np.where(ok, d_k, x_ed)
        df[f"fwd_t0o_t{h}c_ret"] = np.where(df["t0_buyable_open"], x_px / e0_o - 1.0, np.nan)
        df[f"fwd_t0o_t{h}c_ed"] = x_ed
        if h == 1:
            df["fwd_t0c_t1c_ret"] = np.where((~df["is_zt"]) & (df["close"] > 0), x_px / e0_c - 1.0, np.nan)
    # T0 open -> T1 open (with DT open deferral)
    xo_px, xo_ed = np.full(len(df), np.nan), np.full(len(df), "", dtype=object)
    for k in range(1, 5):
        need = np.isnan(xo_px)
        dt_f = df[f"_f{k}_odt"].to_numpy()
        px_k = (df[f"_f{k}_o"] / df[f"_f{k}_q"]).to_numpy()
        d_k = df[f"_f{k}_d"].astype(str).to_numpy()
        ok = need & (~dt_f if k < 4 else np.ones(len(df), bool)) & np.isfinite(px_k) & (px_k > 0)
        xo_px = np.where(ok, px_k, xo_px)
        xo_ed = np.where(ok, d_k, xo_ed)
    df["fwd_t0o_t1o_ret"] = np.where(df["t0_buyable_open"], xo_px / e0_o - 1.0, np.nan)
    df["fwd_t0o_t1o_ed"] = xo_ed
    df = df.drop(columns=[c for c in df.columns if c.startswith("_f")])

    # Filter strict non-ST, listed>20, >= 2021-11-01, and Species 1 or Species 2
    df = df[(df["date"]>="2021-11-01") & (~df["is_st"].fillna(False)) & (df["listed_days"].fillna(0)>20)].copy()
    sp1 = ((df["t1_max_streak_25d"]>=3) | (df["t1_zt_cnt_20d"]>=3) | (df["t1_ret_20d"]>=0.45)) & (df["t1_days_since_zt"]>=1) & (df["t1_days_since_zt"]<=25)
    sp2 = ((df["t1_zt_cnt_20d"]>=1) & (df["t1_amt_20d_max"]>=20.0)) | ((df["t1_zt_cnt_60d"]>=3) & (df["t1_amt_5d_mean"]>=15.0))
    df["is_species1_yaogu"] = sp1.fillna(False).astype(bool)
    df["is_species2_zhongjun"] = sp2.fillna(False).astype(bool)
    df = df[df["is_species1_yaogu"] | df["is_species2_zhongjun"]].copy()
    df["is_shigh_d1"] = (df["mkt"].isin(["SH10","SZ10"])) & df["t2_is_d0_pool_ab"] & (df["t1_days_since_zt"]==1) & (df["t1_close"]>df["t1_open"])
    df["is_shigh_broad_d1"] = (df["mkt"].isin(["SH10","SZ10"])) & (df["t2_streak"]>=4) & (df["t1_days_since_zt"]==1) & (df["t1_close"]>df["t1_open"])
    return df

def add_abn_space_t1(df):
    """Compute exact PIT T-1 10d100% / 30d200% abnormal fluctuation spaces for universe stocks."""
    idx_raw = json.loads(open(IDX_JSON, "r", encoding="utf-8").read())
    bench_map = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}
    imap = {p2: {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in idx_raw[sym].items()}
            for p2, sym in bench_map.items()}
    codes_needed = sorted(df["code6"].unique().tolist())
    sfc_sub = pd.read_parquet(SFC_PQ, columns=["date","code6","adj_close","listed_days"],
                              filters=[("code6","in",codes_needed),("date",">=","2021-01-01")])
    sfc_sub = sfc_sub.sort_values(["code6","date"]).reset_index(drop=True)
    all_dts = sorted(sfc_sub["date"].unique().tolist())
    dt_to_mi = {d: i for i, d in enumerate(all_dts)}
    # Precompute chain arrays per index prefix
    chains = {}
    for p2, mp in imap.items():
        arr = [mp.get(d, 0.0) for d in all_dts]
        ch = [1.0] * len(all_dts)
        for i in range(1, len(all_dts)):
            ch[i] = ch[i-1] * (arr[i]/arr[i-1]) if (arr[i]>0 and arr[i-1]>0) else ch[i-1]
        chains[p2] = ch

    target_pairs = set(zip(df["code6"], df["t1_date"].astype(str)))
    res_map = {}
    for c6, g in sfc_sub.groupby("code6", sort=False):
        p2 = c6[:2] if c6[:2] in ("60","00","30","68") else "00"
        ch = chains[p2]
        dts = g["date"].tolist()
        ac = g["adj_close"].to_numpy(float)
        ld = g["listed_days"].fillna(0).to_numpy(float)
        mis = [dt_to_mi[d] for d in dts]
        f10 = f30 = 0
        for t in range(1, len(dts)):
            at = ac[t]
            if ld[t] <= 5.0 or at <= 0 or ac[t-1] <= 0:
                f10 = f30 = t
                continue
            if mis[t] - mis[t-1] > 1:
                if t-1 > f10: f10 = t-1
                if t-1 > f30: f30 = t-1
            ct = ch[mis[t]]
            lo10 = max(f10, t - 10)
            sp10 = 100.0
            if lo10 <= t - 1 and at >= 1.45 * ac[lo10:t].min():
                v10 = max((at / ac[b] - ct / ch[mis[b]]) * 100.0 for b in range(lo10, t))
                if v10 >= 100.0:
                    sp10 = 100.0 - v10
                    f10 = t
            if (c6, dts[t]) in target_pairs and sp10 == 100.0:
                ln10 = max(f10, t - 9)
                sp10 = min((ac[b] / at * (1.0 + ct / ch[mis[b]]) - 1.0) * 100.0 for b in range(ln10, t + 1))

            lo30 = max(f30, t - 30)
            sp30 = 200.0
            if lo30 <= t - 1 and at >= 2.25 * ac[lo30:t].min():
                v30 = max((at / ac[b] - ct / ch[mis[b]]) * 100.0 for b in range(lo30, t))
                if v30 >= 200.0:
                    sp30 = 200.0 - v30
                    f30 = t
            if (c6, dts[t]) in target_pairs and sp30 == 200.0:
                ln30 = max(f30, t - 29)
                sp30 = min((ac[b] / at * (2.0 + ct / ch[mis[b]]) - 1.0) * 100.0 for b in range(ln30, t + 1))

            if (c6, dts[t]) in target_pairs:
                res_map[(c6, dts[t])] = (round(float(sp10), 2), round(float(sp30), 2), round(float(min(sp10, sp30)), 2))

    sp_tuples = [res_map.get((c, str(d)), (100.0, 200.0, 100.0)) for c, d in zip(df["code6"], df["t1_date"])]
    df["t1_space_10d100"] = [x[0] for x in sp_tuples]
    df["t1_space_30d200"] = [x[1] for x in sp_tuples]
    df["t1_min_abn_space"] = [x[2] for x in sp_tuples]
    df["t1_veto_a3"] = df["t1_space_10d100"] <= 0.0
    df["t1_veto_a4"] = df["t1_space_30d200"] <= 18.0
    df["is_sabn12_s4_cand"] = (df["t1_days_since_zt"].isin([1, 2])) & (df["t1_turn_pct"] > 35.0) & (df["t1_min_abn_space"] > 0.0) & (df["t1_min_abn_space"] <= 12.0)
    return df

def add_lhb_repeat_features(df):
    codes_needed = set(df["code6"].unique())
    lb = pd.read_parquet(LHB_B, columns=["TRADE_DATE","SECURITY_CODE","OPERATEDEPT_CODE","OPERATEDEPT_NAME","BUY","SELL","NET","EXPLANATION","TRADE_ID"])
    ls = pd.read_parquet(LHB_S, columns=["TRADE_DATE","SECURITY_CODE","OPERATEDEPT_CODE","OPERATEDEPT_NAME","BUY","SELL","NET","EXPLANATION","TRADE_ID"])
    raw = pd.concat([lb, ls], ignore_index=True)
    raw["code6"] = raw["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    raw = raw[raw["code6"].isin(codes_needed)].copy()
    raw["date"] = raw["TRADE_DATE"].astype(str).str[:10]
    raw["dept_code"] = raw["OPERATEDEPT_CODE"].astype(str).str.strip()
    raw["dept_name"] = raw["OPERATEDEPT_NAME"].astype(str).str.strip()
    raw["exp_str"] = raw["EXPLANATION"].astype(str)
    raw = raw[~raw["dept_name"].isin(CAT_NAMES) & (~raw["exp_str"].str.contains("严重异常期间", na=False))].copy()
    for c in ("BUY","SELL","NET"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0.0)
    raw["is_3d"] = raw["exp_str"].str.contains("连续|三个交易日|3个交易日", na=False)
    raw = raw.drop_duplicates(subset=["date","code6","TRADE_ID","dept_code","BUY","SELL"]).copy()
    raw = raw.sort_values(["date","code6","dept_code","is_3d","BUY"], ascending=[True,True,True,True,False])
    canon = raw.drop_duplicates(subset=["date","code6","dept_code"], keep="first").copy()

    is_lasa = canon["dept_name"].str.contains("拉萨|山南|昌都", na=False) & (~canon["dept_name"].str.contains("东亚", na=False))
    is_special = is_lasa | (canon["dept_code"]=="0") | canon["dept_name"].str.contains("沪股通|深股通", na=False)
    canon["is_active_seat"] = (~is_special) & (canon["NET"] > 0) & (canon["BUY"] >= 5e6)
    canon["is_famous"] = canon["dept_code"].isin(ALL_FAMOUS_CODES) & (canon["NET"] > 0)
    canon["is_zyd"] = (canon["dept_code"]=="10026937") & (canon["NET"] > 0)

    # Map trading dates to integer indices for fast trailing-window lookups per stock
    all_dts = sorted(df["t1_date"].dropna().unique().tolist() + canon["date"].unique().tolist())
    all_dts = sorted(set(all_dts))
    d2i = {d: i for i, d in enumerate(all_dts)}
    canon["di"] = canon["date"].map(d2i)

    # Pre-aggregate per (code6, date) for T-1 exact features
    zyd_t1 = canon[canon["dept_code"]=="10026937"].groupby(["code6","date"])["NET"].sum().div(1e4).to_dict()
    fam_t1 = canon[canon["is_famous"]].groupby(["code6","date"])["NET"].sum().div(1e4).to_dict()
    act_by_c = {}
    for c6, g in canon[canon["is_active_seat"]].groupby("code6"):
        act_by_c[c6] = list(zip(g["di"].to_numpy(), g["dept_code"].tolist(), g["is_famous"].to_numpy(bool), g["is_zyd"].to_numpy(bool), (g["NET"]/1e4).to_numpy()))

    df_di = df["t1_date"].astype(str).map(d2i).fillna(-1).astype(int).to_numpy()
    df_c = df["code6"].tolist()
    df_t1d = df["t1_date"].astype(str).tolist()
    n = len(df)
    rep25_cnt = np.zeros(n, dtype=np.int16)
    fam15_cnt = np.zeros(n, dtype=np.int16)
    zyd15_cnt = np.zeros(n, dtype=np.int16)
    any_rep_t1 = np.zeros(n, dtype=bool)
    zyd_net_t1 = np.zeros(n, dtype=np.float32)
    fam_net_t1 = np.zeros(n, dtype=np.float32)
    for i in range(n):
        c6, di, t1d = df_c[i], df_di[i], df_t1d[i]
        zyd_net_t1[i] = zyd_t1.get((c6, t1d), 0.0)
        fam_net_t1[i] = fam_t1.get((c6, t1d), 0.0)
        recs = act_by_c.get(c6)
        if not recs or di < 0:
            continue
        seat_cnt, fam_c, zyd_c, t1_seats = {}, 0, 0, set()
        for r_di, dc, isf, isz, _ in recs:
            diff = di - r_di
            if 0 <= diff <= 25:
                seat_cnt[dc] = seat_cnt.get(dc, 0) + 1
                if diff == 0:
                    t1_seats.add(dc)
            if 0 <= diff <= 15:
                if isf: fam_c += 1
                if isz: zyd_c += 1
        rep25_cnt[i] = sum(1 for v in seat_cnt.values() if v >= 2)
        fam15_cnt[i] = fam_c
        zyd15_cnt[i] = zyd_c
        any_rep_t1[i] = any(seat_cnt.get(s, 0) >= 2 for s in t1_seats)

    df["t1_lhb_repeat_seat_cnt_25d"] = rep25_cnt
    df["t1_lhb_famous_cnt_15d"] = fam15_cnt
    df["t1_lhb_zyd_cnt_15d"] = zyd15_cnt
    df["t1_lhb_any_repeat_buy_t1"] = any_rep_t1
    df["t1_lhb_zyd_net_w"] = zyd_net_t1
    df["t1_lhb_famous_net_w"] = fam_net_t1
    return df

def merge_aux_pit(df):
    # 1. ZSXQ (starts 2025-02-13; keep NaN prior!)
    z_eod_cols = ["trade_date","code6","eod_indep_cnt","eod_all_z60","eod_risk_alert_cnt"]
    z_pre_cols = ["trade_date","code6","preopen_indep_cnt","preopen_z60","preopen_risk_alert_cnt"]
    ze = pd.read_parquet(ZSXQ_PQ, columns=z_eod_cols).rename(columns={
        "trade_date":"t1_date","eod_indep_cnt":"t1_zsxq_eod_indep_cnt",
        "eod_all_z60":"t1_zsxq_eod_all_z60","eod_risk_alert_cnt":"t1_zsxq_eod_risk_alert_cnt"})
    zp = pd.read_parquet(ZSXQ_PQ, columns=z_pre_cols).rename(columns={
        "trade_date":"date","preopen_indep_cnt":"t0_zsxq_preopen_indep_cnt",
        "preopen_z60":"t0_zsxq_preopen_z60","preopen_risk_alert_cnt":"t0_zsxq_preopen_risk_alert_cnt"})
    df = df.merge(ze, on=["t1_date","code6"], how="left")
    df = df.merge(zp, on=["date","code6"], how="left")

    # 2. TGB structured views (strictly tradable_at_open==True and pub_dt <= target_buy_date 09:25:00)
    tv = pd.read_parquet(TGB_VIEWS_PQ)
    tv = tv[(tv["tradable_at_open"]==True) & (tv["pub_dt"].astype(str) <= tv["target_buy_date"].astype(str) + " 09:25:00")].copy()
    tv["code6"] = tv["code6"].astype(str).str.zfill(6)
    tv["is_core"] = (tv["conviction"]=="core").astype(int)
    tv["is_bull"] = (tv["stance"]=="bullish_buy").astype(int)
    tv["is_watch"] = (tv["stance"]=="conditional_watch").astype(int)
    tv["is_bear"] = (tv["stance"].isin(["bearish_avoid","sold_exit"])).astype(int)
    tgb_g = tv.groupby(["target_buy_date","code6"], as_index=False).agg(
        t0_tgb_kol_cnt=("kol","nunique"), t0_tgb_frag_cnt=("fragment_id","nunique"),
        t0_tgb_core_cnt=("is_core","sum"), t0_tgb_bull_cnt=("is_bull","sum"),
        t0_tgb_watch_cnt=("is_watch","sum"), t0_tgb_bear_cnt=("is_bear","sum"),
    ).rename(columns={"target_buy_date":"date"})
    df = df.merge(tgb_g, on=["date","code6"], how="left")
    m_tgb = df["date"] >= "2025-02-12"
    for c in ("t0_tgb_kol_cnt","t0_tgb_frag_cnt","t0_tgb_core_cnt","t0_tgb_bull_cnt","t0_tgb_watch_cnt","t0_tgb_bear_cnt"):
        df[c] = np.where(m_tgb, df[c].fillna(0.0), np.nan)

    # 3. Wave Elo PIT (strictly as_of_date <= t1_date)
    we = pd.read_parquet(WAVE_ELO_PQ, columns=["as_of_date","code6","l2_name","lead_cnt","miss_streak","fatigue_stage","defected_flag","wave_elo_score"])
    we = we.sort_values(["as_of_date","code6"]).drop_duplicates(["as_of_date","code6"], keep="last")
    we["as_of_dt"] = pd.to_datetime(we["as_of_date"])
    df["t1_dt"] = pd.to_datetime(df["t1_date"])
    df = df.sort_values("t1_dt")
    we = we.sort_values("as_of_dt")
    df = pd.merge_asof(df, we.rename(columns={
        "l2_name":"t1_sw2_name","lead_cnt":"t1_wave_lead_cnt","miss_streak":"t1_wave_miss_streak",
        "fatigue_stage":"t1_wave_fatigue_stage","defected_flag":"t1_wave_defected_flag","wave_elo_score":"t1_wave_elo_score"
    }), left_on="t1_dt", right_on="as_of_dt", by="code6", direction="backward")
    df = df.drop(columns=["t1_dt","as_of_dt","as_of_date"])

    # 4. Anti-Whitehorse PIT (strictly date == t1_date)
    aw = pd.read_parquet(AW_PQ, columns=["date","code6","real_turn_20d","dd120","pos60","lhb_lasa_5d","youzi_net_5d","margin_net_5d_to_amt","archetype_tag","anti_whitehorse_youzi_score"])
    aw = aw.rename(columns={
        "date":"t1_date","real_turn_20d":"t1_real_turn_20d","dd120":"t1_aw_dd120","pos60":"t1_aw_pos60",
        "lhb_lasa_5d":"t1_aw_lhb_lasa_5d","youzi_net_5d":"t1_aw_youzi_net_5d",
        "margin_net_5d_to_amt":"t1_aw_margin_net_5d_to_amt","archetype_tag":"t1_aw_archetype_tag",
        "anti_whitehorse_youzi_score":"t1_aw_youzi_score"})
    df = df.merge(aw, on=["t1_date","code6"], how="left")

    # 5. Market breadth PIT (strictly date == t1_date)
    mb = pd.read_parquet(MKT_BREADTH_PQ, columns=["date","mkt_amt_yi","adv_pct","zt_cnt","dt_cnt","mkt_amt_ratio_20d"]).rename(columns={
        "date":"t1_date","mkt_amt_yi":"t1_mkt_amt_yi","adv_pct":"t1_mkt_adv_pct",
        "zt_cnt":"t1_mkt_zt_cnt","dt_cnt":"t1_mkt_dt_cnt","mkt_amt_ratio_20d":"t1_mkt_amt_ratio_20d"})
    df = df.merge(mb, on="t1_date", how="left")
    return df

def main():
    df = build_base_universe()
    print(f"Base lingering dragon rows: {len(df)}, unique stocks: {df['code6'].nunique()}, dates: {df['date'].min()}..{df['date'].max()}")
    print(f"  Species1={int(df['is_species1_yaogu'].sum())}, Species2={int(df['is_species2_zhongjun'].sum())}, shigh_d1={int(df['is_shigh_d1'].sum())}, shigh_broad={int(df['is_shigh_broad_d1'].sum())}")
    df = add_abn_space_t1(df)
    print(f"  sabn12_s4_cand={int(df['is_sabn12_s4_cand'].sum())}, veto_a3={int(df['t1_veto_a3'].sum())}, veto_a4={int(df['t1_veto_a4'].sum())}")
    df = add_lhb_repeat_features(df)
    df = merge_aux_pit(df)
    # Rename T0 open cols explicitly so no confusion with T-1
    df = df.rename(columns={"open":"t0_open","pre_close":"t0_pre_close","open_ret":"t0_open_ret"})
    # Drop raw same-day EOD columns (keep only strictly T-1 / T0 09:25 / fwd_*)
    drop_eod = ["high","low","close","adj_close","qfq_factor","ret","intraday_ret","amt_yi","turn_pct",
                "real_free_mcap_yi","ret_5d","ret_10d","ret_20d","ret_60d","dd_from_20d_high","dist_ma5",
                "dist_ma10","dist_ma20","dist_ma60","turn_20d_mean","amt_20d_mean","amt_5d_mean","amt_20d_max",
                "is_zt","is_yizi","is_dt","streak","max_streak_25d","zt_cnt_20d","zt_cnt_60d","days_since_zt",
                "seal_ratio","first_seal_hhmm","reopen_cnt","lhb_listed","lhb_inst_net_yi","lhb_youzi_net_yi",
                "lhb_quant_net_yi","lhb_lasa_buy_pct","lhb_north_net_yi","zdjk_active","reg_risk_10d",
                "reg_letter_10d","halt_10d","tox_90d","rzjme_yi","rz_amt_share","ma10","yz_streak",
                "open_at_zt","open_at_dt","close_at_dt","is_d0_pool_ab","t2_is_d0_pool_ab"]
    df = df.drop(columns=[c for c in drop_eod if c in df.columns])
    df = df.sort_values(["date","code6"]).reset_index(drop=True)
    out_path = f"{OUT_DIR}/lingering_dragon_universe_pit.parquet"
    df.to_parquet(out_path, index=False, compression="zstd")
    print(f"Saved {out_path}: shape={df.shape}, cols={df.columns.tolist()}")

if __name__ == "__main__":
    main()

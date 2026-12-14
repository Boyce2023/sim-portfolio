#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_seat_audit_5y.py — 5Y PIT audit of Ziyang East Road (10026937) and Top 20 high-beta repeat seats."""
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
IDX_JSON = "sim-portfolio/scripts/s44_index_klines_cache.json"
CAT_NAMES = {"自然人","中小投资者","其他自然人","机构投资者","深股通投资者","沪股通投资者","机构","沪股通","深股通","投资者分类"}

WINDOWS = [
    ("ALL_5Y", "2021-11-01", "2026-12-31"),
    ("P1_21_24", "2021-11-01", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-31"),
    ("P4_26H2", "2026-07-01", "2026-12-31"),
]

def load_hs300():
    raw = json.loads(open(IDX_JSON, "r", encoding="utf-8").read())["sh000300"]
    px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    dts = sorted(px.keys())
    d2prev = {dts[i]: dts[i-1] for i in range(1, len(dts))}
    return px, d2prev

def load_sfc_panel():
    cols = ["date","code6","name","mkt","is_st","open","high","low","close","pre_close","adj_close","qfq_factor",
            "ret","open_ret","intraday_ret","amt_yi","turn_pct","is_zt","is_yizi","is_dt","streak",
            "zt_cnt_20d","zt_cnt_60d","ret_20d","dist_ma5","dist_ma20","lhb_lasa_buy_pct"]
    df = pd.read_parquet(SFC_PQ, columns=cols, filters=[("date",">=","2021-09-01")])
    df = df[(df["mkt"].isin(["SH10","SZ10","20cm"])) & (~df["is_st"].fillna(False))].copy()
    df = df.sort_values(["code6","date"], kind="mergesort").reset_index(drop=True)
    lim = np.where(df["mkt"]=="20cm", 0.20, 0.10)
    zt_px = np.round(df["pre_close"] * (1.0 + lim), 2)
    dt_px = np.round(df["pre_close"] * (1.0 - lim), 2)
    df["open_at_zt"] = df["open"] >= (zt_px - 1e-4)
    df["open_at_dt"] = df["open"] <= (dt_px + 1e-4)
    df["close_at_dt"] = df["is_dt"] | (df["close"] <= dt_px + 1e-4)
    # Compute ma10 from adj_close per stock
    g = df.groupby("code6", sort=False)
    df["ma10"] = g["adj_close"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    df["dist_ma10"] = df["adj_close"] / df["ma10"] - 1.0
    df["prev_streak"] = g["streak"].shift(1).fillna(0)
    df["prev_zt_cnt_20d"] = g["zt_cnt_20d"].shift(1).fillna(0)
    df["prev_ret_20d"] = g["ret_20d"].shift(1).fillna(0)
    # Next-day (T+1) buy at open, sell at T+2 close (with DT deferral up to T+5)
    df["t1_open_ret"] = g["open_ret"].shift(-1)
    for k in range(1, 6):
        df[f"t{k}_date"] = g["date"].shift(-k)
        df[f"t{k}_open"] = g["open"].shift(-k)
        df[f"t{k}_close"] = g["close"].shift(-k)
        df[f"t{k}_qfq"] = g["qfq_factor"].shift(-k)
        df[f"t{k}_open_zt"] = g["open_at_zt"].shift(-k).fillna(True).astype(bool)
        df[f"t{k}_close_dt"] = g["close_at_dt"].shift(-k).fillna(True).astype(bool)
        df[f"t{k}_open_dt"] = g["open_at_dt"].shift(-k).fillna(True).astype(bool)
    return df

def load_lhb_clean():
    lb = pd.read_parquet(LHB_B)
    ls = pd.read_parquet(LHB_S)
    raw = pd.concat([lb, ls], ignore_index=True)
    raw["date"] = raw["TRADE_DATE"].astype(str).str[:10]
    raw["code6"] = raw["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    raw["dept_code"] = raw["OPERATEDEPT_CODE"].astype(str).str.strip()
    raw["dept_name"] = raw["OPERATEDEPT_NAME"].astype(str).str.strip()
    raw["exp_str"] = raw["EXPLANATION"].astype(str)
    raw = raw[~raw["dept_name"].isin(CAT_NAMES) & (~raw["exp_str"].str.contains("严重异常期间", na=False))].copy()
    for c in ("BUY","SELL","NET"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0.0)
    raw["is_3d"] = raw["exp_str"].str.contains("连续|三个交易日|3个交易日", na=False)
    raw = raw.drop_duplicates(subset=["date","code6","TRADE_ID","dept_code","BUY","SELL"]).copy()
    # Canonical per (date, code6, dept_code): prefer 1-day list if present, take max abs(NET) / BUY
    raw["abs_net"] = raw["NET"].abs()
    raw = raw.sort_values(["date","code6","dept_code","is_3d","BUY","abs_net"], ascending=[True,True,True,True,False,False])
    canon = raw.drop_duplicates(subset=["date","code6","dept_code"], keep="first").copy()
    return raw, canon

def calc_t1_open_ret(df, target_col="close"):
    """Compute T+1 open -> T+2 close (or open) gross return with DT deferral up to T+5."""
    e_px = df["t1_open"] / df["t1_qfq"]
    x_px = np.full(len(df), np.nan)
    x_dt = np.full(len(df), "", dtype=object)
    for k in range(2, 6):
        need = np.isnan(x_px)
        if not need.any():
            break
        c_col = f"t{k}_close" if target_col == "close" else f"t{k}_open"
        dt_flag = df[f"t{k}_close_dt" if target_col == "close" else f"t{k}_open_dt"].fillna(True).to_numpy()
        px_k = (df[c_col] / df[f"t{k}_qfq"]).to_numpy()
        d_k = df[f"t{k}_date"].astype(str).to_numpy()
        ok = need & (~dt_flag if k < 5 else np.ones(len(df), dtype=bool)) & np.isfinite(px_k) & (px_k > 0)
        x_px = np.where(ok, px_k, x_px)
        x_dt = np.where(ok, d_k, x_dt)
    ret = x_px / e_px - 1.0
    return ret, df["t1_date"].astype(str).to_numpy(), x_dt

def eval_stats(df, ret_col, buy_date_col, exit_date_col, c300, d2prev, rank_col="amt_yi"):
    sub = df[np.isfinite(df[ret_col])].copy()
    if sub.empty:
        return {"n": 0}
    r = sub[ret_col].to_numpy(float)
    r80, r120 = r - 0.0080, r - 0.0120
    # DEW daily
    sub["r80"] = r80
    sub["r120"] = r120
    dew = sub.groupby(buy_date_col)[["r80","r120"]].mean()
    dew80 = float(np.prod(1.0 + dew["r80"].to_numpy()))
    dew120 = float(np.prod(1.0 + dew["r120"].to_numpy()))
    # 1-slot sequential
    top1 = sub.sort_values([buy_date_col, rank_col], ascending=[True, False]).drop_duplicates(buy_date_col, keep="first")
    taken, cur_ed = [], ""
    for row in top1.itertuples(index=False):
        bd = str(getattr(row, buy_date_col))
        ed = str(getattr(row, exit_date_col))
        if not cur_ed or bd > cur_ed:
            taken.append(getattr(row, ret_col))
            cur_ed = ed
    ts = np.array(taken, dtype=float)
    slot80 = float(np.prod(1.0 + (ts - 0.0080))) if len(ts) else 1.0
    slot120 = float(np.prod(1.0 + (ts - 0.0120))) if len(ts) else 1.0
    # HS300 benchmark over [min_bd, max_ed]
    lo_d, hi_d = str(sub[buy_date_col].min()), str(sub[exit_date_col].max())
    dts = sorted(d for d in c300 if lo_d <= d <= hi_d)
    p0 = d2prev.get(dts[0], dts[0]) if dts else ""
    c3 = (c300[dts[-1]] / c300[p0]) if (len(dts) >= 2 and p0 in c300 and c300[p0] > 0) else 1.0
    # exTop1
    idx_max = int(np.argmax(r))
    r80_ex1 = np.delete(r80, idx_max)
    sub_ex1 = sub.drop(sub.index[idx_max])
    dew80_ex1 = float(np.prod(1.0 + sub_ex1.groupby(buy_date_col)["r80"].mean().to_numpy())) if len(sub_ex1) else 1.0
    return {
        "n": int(len(r)), "days": int(len(dew)), "n_slot": int(len(ts)),
        "wr_gross%": round(float((r > 0).mean()*100), 1),
        "wr_80%": round(float((r80 > 0).mean()*100), 1),
        "mean_gross%": round(float(r.mean()*100), 2),
        "mean_80%": round(float(r80.mean()*100), 2),
        "mean_120%": round(float(r120.mean()*100), 2),
        "med_80%": round(float(np.median(r80)*100), 2),
        "dew80x": round(dew80, 3), "dew120x": round(dew120, 3),
        "slot80x": round(slot80, 3), "slot120x": round(slot120, 3),
        "c300x": round(c3, 3), "ex300_dew80x": round(dew80/max(c3,1e-6), 3),
        "exTop1_mean80%": round(float(r80_ex1.mean()*100), 2) if len(r80_ex1) else 0.0,
        "exTop1_dew80x": round(dew80_ex1, 3),
    }

def classify_buy_day(df):
    ret = df["ret"].to_numpy()
    is_zt = df["is_zt"].to_numpy()
    is_dt = df["is_dt"].to_numpy()
    streak = df["streak"].to_numpy()
    conds = [
        is_dt | (ret <= -0.05),
        (ret > -0.05) & (ret <= 0.0),
        (ret > 0.0) & (~is_zt),
        is_zt & (streak == 1),
        is_zt & (streak >= 2),
    ]
    labels = ["A_Panic_Dip(ret<=-5%)", "B_Mild_Pullback(-5%~0%)", "C_NonZT_Yang(0%~ZT)", "D_ZT_Counter(streak=1)", "E_ZT_Cont(streak>=2)"]
    return np.select(conds, labels, default="Other")

def run_window_table(df, subset_name, ret_col, bd_col, ed_col, c300, d2prev):
    rows = []
    for wname, d0, d1 in WINDOWS:
        sub = df[(df[bd_col] >= d0) & (df[bd_col] <= d1)]
        st = eval_stats(sub, ret_col, bd_col, ed_col, c300, d2prev)
        st["strategy"] = subset_name
        st["window"] = wname
        rows.append(st)
    return rows

def main():
    c300, d2prev = load_hs300()
    sfc = load_sfc_panel()
    raw_lhb, canon = load_lhb_clean()
    # Filter to valid trading dates >= 2021-11-01 on sfc
    ret_t2c, bd_arr, ed_arr = calc_t1_open_ret(sfc, "close")
    ret_t2o, _, ed_o_arr = calc_t1_open_ret(sfc, "open")
    sfc["t1_buyable"] = (~sfc["t1_open_zt"].fillna(True)) & (sfc["t1_open"].fillna(0) > 0)
    sfc["ret_t1o_t2c"] = np.where(sfc["t1_buyable"], ret_t2c, np.nan)
    sfc["ret_t1o_t2o"] = np.where(sfc["t1_buyable"], ret_t2o, np.nan)
    sfc["t1_bd"] = bd_arr
    sfc["t2c_ed"] = ed_arr
    # Also compute T-day close buy -> T+1 close (for M2 "without LHB, buy at T close")
    e_tc = sfc["close"] / sfc["qfq_factor"]
    x_t1c = np.where(~sfc["t1_close_dt"].fillna(True), sfc["t1_close"]/sfc["t1_qfq"],
                     np.where(~sfc["t2_close_dt"].fillna(True), sfc["t2_close"]/sfc["t2_qfq"], sfc["t3_close"]/sfc["t3_qfq"]))
    ed_t1c = np.where(~sfc["t1_close_dt"].fillna(True), sfc["t1_date"].astype(str),
                      np.where(~sfc["t2_close_dt"].fillna(True), sfc["t2_date"].astype(str), sfc["t3_date"].astype(str)))
    sfc["ret_tc_t1c"] = np.where((~sfc["is_zt"]) & (sfc["close"] > 0), x_t1c / e_tc - 1.0, np.nan)
    sfc["tc_ed"] = ed_t1c

    # 1. Ziyang East Road (10026937) audit
    zyd_raw = raw_lhb[raw_lhb["dept_code"]=="10026937"]
    zyd_c = canon[(canon["dept_code"]=="10026937") & (canon["date"]>="2021-11-01")].copy()
    zyd_c = zyd_c.merge(sfc, on=["date","code6"], how="inner")
    zyd_c["archetype"] = classify_buy_day(zyd_c)
    zyd_b = zyd_c[zyd_c["NET"] > 0].copy()
    zyd_b["is_dragon_pool"] = (zyd_b["zt_cnt_20d"] >= 2) | (zyd_b["streak"] >= 2) | (zyd_b["ret_20d"] >= 0.30)
    # Repeat visit on same stock within 30 trading days (using date diff in calendar ~45d or index)
    zyd_c = zyd_c.sort_values(["code6","date"])
    zyd_c["prev_visit_dt"] = zyd_c.groupby("code6")["date"].shift(1)
    zyd_c["days_since_prev"] = (pd.to_datetime(zyd_c["date"]) - pd.to_datetime(zyd_c["prev_visit_dt"])).dt.days
    zyd_b = zyd_c[(zyd_c["NET"] > 0)].copy()
    zyd_b["is_repeat_45cal"] = zyd_b["days_since_prev"].notna() & (zyd_b["days_since_prev"] <= 45)
    zyd_b["is_dragon_pool"] = (zyd_b["zt_cnt_20d"] >= 2) | (zyd_b["streak"] >= 2) | (zyd_b["ret_20d"] >= 0.30)

    print(f"10026937 canonical 2021.11+: total={len(zyd_c)}, NET>0={len(zyd_b)}, BUY>1000w={int((zyd_c['BUY']>=1e7).sum())}")
    print("Archetype counts (NET>0):")
    print(zyd_b.groupby("archetype").agg(n=("code6","size"), avg_buy_w=("BUY", lambda x: x.mean()/1e4),
        avg_ret_T=("ret", lambda x: x.mean()*100), avg_dist_ma5=("dist_ma5", lambda x: x.mean()*100),
        avg_dist_ma10=("dist_ma10", lambda x: x.mean()*100), t1_buyable=("t1_buyable","mean"),
        t1o_t2c_wr=("ret_t1o_t2c", lambda x: (x>0).mean()*100), t1o_t2c_mean=("ret_t1o_t2c", lambda x: x.mean()*100),
        t1o_t2o_mean=("ret_t1o_t2o", lambda x: x.mean()*100)).round(2).to_string())

    res_rows = []
    res_rows += run_window_table(zyd_b, "M1_ZYD_All_NetBuy_T1o_T2c", "ret_t1o_t2c", "t1_bd", "t2c_ed", c300, d2prev)
    res_rows += run_window_table(zyd_b[zyd_b["archetype"]=="A_Panic_Dip(ret<=-5%)"], "M1_ZYD_PanicDip_T1o_T2c", "ret_t1o_t2c", "t1_bd", "t2c_ed", c300, d2prev)
    res_rows += run_window_table(zyd_b[zyd_b["archetype"]=="D_ZT_Counter(streak=1)"], "M1_ZYD_ZTCounter_T1o_T2c", "ret_t1o_t2c", "t1_bd", "t2c_ed", c300, d2prev)
    res_rows += run_window_table(zyd_b[zyd_b["archetype"]=="E_ZT_Cont(streak>=2)"], "M1_ZYD_ZTCont_T1o_T2c", "ret_t1o_t2c", "t1_bd", "t2c_ed", c300, d2prev)
    res_rows += run_window_table(zyd_b[zyd_b["is_repeat_45cal"]], "M3_ZYD_RepeatVisit45d_T1o_T2c", "ret_t1o_t2c", "t1_bd", "t2c_ed", c300, d2prev)
    res_rows += run_window_table(zyd_b[~zyd_b["is_repeat_45cal"]], "M1_ZYD_FirstVisit_T1o_T2c", "ret_t1o_t2c", "t1_bd", "t2c_ed", c300, d2prev)

    # M2: No-LHB Price/Volume rhythm replication on lingering dragons (zt_cnt_20d>=3 or prev_streak>=3)
    drag = sfc[(sfc["date"]>="2021-11-01") & ((sfc["zt_cnt_20d"]>=3) | (sfc["prev_streak"]>=3))].copy()
    m2_panic_t1 = drag[(drag["ret"]<=-0.05) & (drag["dist_ma10"].between(-0.08, 0.08))]
    m2_panic_tc = drag[(drag["ret"]<=-0.05) & (~drag["is_zt"]) & (drag["dist_ma10"].between(-0.08, 0.08))]
    m2_zt_cnt_t1 = drag[(drag["is_zt"]) & (drag["streak"]==1) & (drag["prev_zt_cnt_20d"]>=2)]
    res_rows += run_window_table(m2_panic_t1, "M2_NoLHB_DragonPanicDip_T1o_T2c", "ret_t1o_t2c", "t1_bd", "t2c_ed", c300, d2prev)
    res_rows += run_window_table(m2_panic_tc, "M2_NoLHB_DragonPanicDip_Tc_T1c", "ret_tc_t1c", "date", "tc_ed", c300, d2prev)
    res_rows += run_window_table(m2_zt_cnt_t1, "M2_NoLHB_DragonZTCounter_T1o_T2c", "ret_t1o_t2c", "t1_bd", "t2c_ed", c300, d2prev)

    pd.DataFrame(res_rows).to_csv(f"{OUT_DIR}/zyd_m1_m2_m3_audit.csv", index=False)
    print("\n=== ZYD M1/M2/M3 Summary (ALL_5Y & P3_2026 & P4_26H2) ===")
    rdf = pd.DataFrame(res_rows)
    print(rdf[rdf["window"].isin(["ALL_5Y","P1_21_24","P2_2025","P3_2026","P4_26H2"])][["strategy","window","n","wr_80%","mean_80%","med_80%","dew80x","slot80x","ex300_dew80x","exTop1_mean80%"]].to_string(index=False))

    # 2. All-market Top 20 repeat high-beta seats (group by dept_code only to avoid rename/bracket splits)
    c_high = canon[(canon["date"]>="2021-11-01") & (canon["NET"]>0) & (canon["BUY"]>=5e6)].merge(sfc, on=["date","code6"], how="inner")
    c_high = c_high[(c_high["zt_cnt_20d"]>=2) | (c_high["streak"]>=2) | (c_high["ret_20d"]>=0.30)].copy()
    is_lasa = c_high["dept_name"].str.contains("拉萨|山南|昌都", na=False) & (~c_high["dept_name"].str.contains("东亚", na=False))
    c_high = c_high[(~is_lasa) & (c_high["dept_code"]!="0") & (~c_high["dept_name"].str.contains("沪股通|深股通", na=False))].copy()
    c_high = c_high.sort_values(["dept_code","code6","date"])
    c_high["prev_dt"] = c_high.groupby(["dept_code","code6"])["date"].shift(1)
    c_high["is_rep45"] = (pd.to_datetime(c_high["date"]) - pd.to_datetime(c_high["prev_dt"])).dt.days <= 45
    seat_rank = c_high.groupby("dept_code").agg(
        dept_name=("dept_name","last"),
        n=("code6","size"), n_rep=("is_rep45","sum"), n_stocks=("code6","nunique"),
        mean80=("ret_t1o_t2c", lambda x: (x.dropna()-0.008).mean()*100 if len(x.dropna()) else np.nan)
    ).reset_index().sort_values(["n_rep","n"], ascending=[False,False]).head(25)
    print("\n=== Top 25 Repeat High-Beta Seats (5Y, grouped by dept_code, non-Lasa/Inst/North) ===")
    print(seat_rank.round(2).to_string(index=False))

    # ZYD sub-slice diagnostics: why did ZTCounter slot80x=3.34x while dew80x=0.78x? + sell lag
    zyd_ztc = zyd_b[zyd_b["archetype"]=="D_ZT_Counter(streak=1)"].copy()
    zyd_ztc["amt_bin"] = pd.qcut(zyd_ztc["amt_yi"], 3, labels=["SmallAmt","MidAmt","BigAmt"])
    zyd_ztc["open_bin"] = pd.cut(zyd_ztc["t1_open_ret"], [-0.15, -0.02, 0.02, 0.05, 0.25], labels=["DeepDip<-2%","Flat-2~2%","High2~5%","Gap>5%"])
    print("\n=== ZYD ZTCounter by T0 amt_yi & T+1 open_ret ===")
    print(zyd_ztc.groupby("amt_bin", observed=False)["ret_t1o_t2c"].agg(n="count", wr=lambda x:(x>0).mean()*100, mean80=lambda x:(x-0.008).mean()*100).round(2).to_string())
    print(zyd_ztc.groupby("open_bin", observed=False)["ret_t1o_t2c"].agg(n="count", wr=lambda x:(x>0).mean()*100, mean80=lambda x:(x-0.008).mean()*100).round(2).to_string())
    zyd_s = zyd_c[zyd_c["SELL"] > zyd_c["BUY"]].copy()
    print(f"\nZYD net-sell events (n={len(zyd_s)}): avg ret_T={zyd_s['ret'].mean()*100:.2f}%, ZT_pct={(zyd_s['is_zt']).mean()*100:.1f}%, avg_days_since_prev_appear={zyd_s['days_since_prev'].median():.1f}d")

    top20_rows = []
    for _, sr in seat_rank.head(20).iterrows():
        sub_s = c_high[c_high["dept_code"]==sr["dept_code"]]
        nm_short = sr["dept_name"][:22]
        top20_rows += run_window_table(sub_s, f"{sr['dept_code']}|{nm_short}", "ret_t1o_t2c", "t1_bd", "t2c_ed", c300, d2prev)
        sub_r = sub_s[sub_s["is_rep45"]]
        if len(sub_r) >= 10:
            top20_rows += run_window_table(sub_r, f"{sr['dept_code']}|{nm_short}_REPEAT", "ret_t1o_t2c", "t1_bd", "t2c_ed", c300, d2prev)
    t20_df = pd.DataFrame(top20_rows)
    t20_df.to_csv(f"{OUT_DIR}/top20_seats_5y_audit.csv", index=False)
    print("\n=== Top 20 Seats ALL_5Y & P3_2026 Summary ===")
    print(t20_df[t20_df["window"].isin(["ALL_5Y","P3_2026"]) & (~t20_df["strategy"].str.endswith("_REPEAT"))][["strategy","window","n","wr_80%","mean_80%","med_80%","dew80x","ex300_dew80x","exTop1_mean80%"]].to_string(index=False))
    print("\n=== Top 20 Seats REPEAT (<=45d) ALL_5Y & P3_2026 ===")
    print(t20_df[t20_df["window"].isin(["ALL_5Y","P3_2026"]) & (t20_df["strategy"].str.endswith("_REPEAT"))][["strategy","window","n","wr_80%","mean_80%","med_80%","dew80x","ex300_dew80x","exTop1_mean80%"]].to_string(index=False))

if __name__ == "__main__":
    main()

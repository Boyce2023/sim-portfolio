#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_h1_auction.py — Wave 1A H1 audit: Zhuque 09:25 auc>=max20/15 & full-market auction shrinkage."""
from __future__ import annotations
import pickle, sqlite3, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent.parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
ICE_PQ = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209/mkt_ice_daily_pit.parquet"
for p in (OUT_DIR,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _w1a_common as wc  # noqa: E402


def load_auction_db(valid_dates: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load exact 09:25 auction from auction.db restricted to actual A-share trading dates."""
    con = sqlite3.connect(f"file:{wc.AUC_DB}?mode=ro", uri=True)
    q = """
    SELECT date, substr(code,1,6) as code6,
           MAX(CASE WHEN ts='09:25:06' AND price>0 THEN price END) as p06,
           MAX(CASE WHEN ts='09:25:06' THEN amount END) as a06,
           MAX(CASE WHEN ts='09:25:03' AND price>0 THEN price END) as p03,
           MAX(CASE WHEN ts='09:25:03' THEN amount END) as a03
    FROM snapf
    WHERE ts IN ('09:25:03', '09:25:06')
    GROUP BY date, substr(code,1,6)
    """
    raw = pd.read_sql_query(q, con)
    con.close()
    raw["date"] = raw["date"].astype(str).str[:10]
    raw = raw[raw["date"].isin(valid_dates)].copy()
    raw["code6"] = raw["code6"].astype(str).str.zfill(6)
    # Use 09:25:06 if present, fallback to 09:25:03 (e.g. 2026-11-04 when 09:25:06 missed)
    raw["auc_amt_wan"] = np.where(raw["a06"].fillna(0) > 0, raw["a06"], raw["a03"]).astype(float)
    raw["auc_yi"] = raw["auc_amt_wan"] / 1e4
    raw["auc_px"] = np.where(raw["p06"].fillna(0) > 0, raw["p06"], raw["p03"]).astype(float)

    # Daily market matched ratio (exclude partial day 2026-11-02 with <3500 active stocks)
    act = raw[raw["auc_yi"] > 0][["date", "code6", "auc_yi"]].copy()
    cnt_by_d = act.groupby("date")["code6"].nunique()
    good_dts = sorted([d for d, c in cnt_by_d.items() if c >= 3500])
    m_rows = []
    prev_map: dict[str, float] | None = None
    prev_d = ""
    for d in good_dts:
        cur = act[act["date"] == d].set_index("code6")["auc_yi"].to_dict()
        tot = float(sum(cur.values()))
        ratio_matched = np.nan
        ratio_raw = np.nan
        if prev_map is not None:
            common = set(cur) & set(prev_map)
            if len(common) >= 3500:
                s_cur = sum(cur[k] for k in common)
                s_prv = sum(prev_map[k] for k in common)
                ratio_matched = s_cur / s_prv if s_prv > 0 else np.nan
                ratio_raw = tot / float(sum(prev_map.values()))
        m_rows.append({
            "date": d, "prev_auc_date": prev_d, "n_auc_stk": len(cur),
            "mkt_auc_yi": round(tot, 2), "auc_ratio_matched": ratio_matched, "auc_ratio_raw": ratio_raw,
        })
        prev_map, prev_d = cur, d
    return raw[["date", "code6", "auc_yi", "auc_px"]], pd.DataFrame(m_rows)


def run_h1a_exact(df: pd.DataFrame, auc_df: pd.DataFrame, idx_maps: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H1a exact 09:25 test on 2026-09-08..2026-11-23 + active S4.3 legs."""
    hs_map = idx_maps["sh000300"]
    win_m = (df["date"] >= "2026-09-08") & (df["date"] <= "2026-11-23") & (df["amt_yi"] > 0) & (~df["is_st"].astype(bool)) & (df["t1_listed_days"] > 20)
    is_10_all = df["code6"].str.startswith(("00", "60"))
    elig_all = win_m & is_10_all & (~df["t1_is_st"].astype(bool)) & (~df["open_zt"].astype(bool)) & (~df["open_dt"].astype(bool)) & df["d2_ret"].notna()
    need_zt = elig_all & ((df["t1_is_zt"].astype(bool) & df["t1_streak"].isin([1, 2, 3, 4])) | (df["t1_max_streak_20d"] >= 3))
    ztr, zex = wc.sim_ztride93_rows(df, need_zt.to_numpy(bool), idx_maps)
    sub = df.loc[elig_all].copy()
    sub["zt_ret"] = ztr[elig_all.to_numpy(bool)]
    sub["zt_exdt"] = zex[elig_all.to_numpy(bool)]
    sub = sub.merge(auc_df, on=["date", "code6"], how="inner")
    sub = sub[sub["auc_yi"] > 0].reset_index(drop=True)
    sub["auc_r20"] = sub["auc_yi"] / sub["t1_max_amt_20d"].clip(lower=1e-4)
    sub["auc_rt1"] = sub["auc_yi"] / sub["t1_amt_yi"].clip(lower=1e-4)

    p24 = sub["t1_is_zt"].astype(bool) & sub["t1_streak"].isin([2, 3, 4]) & (sub["t1_amt_yi"] >= 1.0)
    p12 = sub["t1_is_zt"].astype(bool) & (sub["t1_streak"] == 1) & (sub["t1_amt_yi"] >= 1.0)
    p14 = sub["t1_is_zt"].astype(bool) & sub["t1_streak"].isin([1, 2, 3, 4]) & (sub["t1_amt_yi"] >= 1.0)
    pbrk = (sub["t1_max_streak_20d"] >= 3) & (~sub["t1_is_zt"].astype(bool)) & (sub["t1_amt_yi"] >= 5.0)
    sub["hs_d2"] = wc.calc_hs300_ret(sub["t1_date"], sub["d2_exdt"], hs_map)
    sub["hs_zt"] = wc.calc_hs300_ret(sub["t1_date"], sub["zt_exdt"], hs_map)

    rows = []
    pools = [("Relay2to4", p24.values), ("Relay1to2", p12.values), ("Relay1to4", p14.values), ("BrokenHD3", pbrk.values)]
    for pname, pm in pools:
        for th_lbl, cond in [
            ("ALL", np.ones(len(sub), dtype=bool)),
            ("auc>=max20/20", sub["auc_r20"].values >= 1/20),
            ("auc>=max20/15", sub["auc_r20"].values >= 1/15),
            ("auc>=max20/12", sub["auc_r20"].values >= 1/12),
            ("auc>=max20/10", sub["auc_r20"].values >= 1/10),
            ("auc<max20/15", sub["auc_r20"].values < 1/15),
            ("auc>=max20/15&gap>=0", (sub["auc_r20"].values >= 1/15) & (sub["open_ret"].values >= 0)),
            ("auc>=t1_1/10", sub["auc_rt1"].values >= 0.10),
        ]:
            s = sub[pm & cond]
            for rc, hc, htag in [("d2_ret", "hs_d2", "D2"), ("zt_ret", "hs_zt", "ZTRide93")]:
                r = wc.eval_d15(s, rc, hc, f"{pname}|{htag}|{th_lbl}", "2026-09-08_11-23")
                rows.append(r)

    # Active S4.3 candidates in 2026-09-08..2026-11-23
    b = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    d80 = b["df80_9"].copy()
    d80 = d80[~d80["is_untrig"].astype(bool)].copy()
    d80["date"] = d80["buy_date"].astype(str).str[:10]
    d80["code6"] = d80["code6"].astype(str).str.zfill(6)
    s4_sub = d80[(d80["date"] >= "2026-09-08") & (d80["date"] <= "2026-11-23") & d80["sid"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5"])].copy()
    s4_m = s4_sub.merge(sub[["date", "code6", "auc_yi", "t1_max_amt_20d", "auc_r20", "auc_rt1"]], on=["date", "code6"], how="left")
    return pd.DataFrame(rows), s4_m


def run_h1a_5m_proxy(df: pd.DataFrame, idx_maps: dict) -> pd.DataFrame:
    """5-year 09:35 first-5m bar proxy (explicitly NOT pure 09:25) on S4.3 legs & 5m-covered 2-4 boards."""
    hs_map = idx_maps["sh000300"]
    m5 = pq.read_table(wc.M5_PQ, columns=["date", "c6", "hhmm", "amount"]).to_pandas()
    m5 = m5[m5["hhmm"] == "0935"].copy()
    m5["date"] = m5["date"].astype(str).str[:10]
    m5["code6"] = m5["c6"].astype(str).str.zfill(6)
    m5["amt0935_yi"] = m5["amount"].astype(float) / 1e8

    b = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    d80 = b["df80_9"].copy()
    d80 = d80[~d80["is_untrig"].astype(bool)].copy()
    d80["date"] = d80["buy_date"].astype(str).str[:10]
    d80["code6"] = d80["code6"].astype(str).str.zfill(6)
    s4_10 = d80[d80["sid"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high"])].copy()
    s4_10 = s4_10.merge(df[["date", "code6", "t1_date", "t1_max_amt_20d", "t1_amt_yi"]], on=["date", "code6"], how="left")
    s4_10 = s4_10.merge(m5[["date", "code6", "amt0935_yi"]], on=["date", "code6"], how="inner")
    s4_10["r0935_20"] = s4_10["amt0935_yi"] / s4_10["t1_max_amt_20d"].clip(lower=1e-4)
    s4_10["hs_ret"] = wc.calc_hs300_ret(s4_10["t1_date"], s4_10["exit_date"].astype(str).str[:10], hs_map)
    s4_10["gross_ret"] = s4_10["net_ret"].astype(float) + 0.0080

    rows = []
    for sid in ["ALL_COVERED", "s_1to2", "s_3to4", "s_4to5", "s_high"]:
        s_base = s4_10 if sid == "ALL_COVERED" else s4_10[s4_10["sid"] == sid]
        for th_lbl, m in [("ALL", np.ones(len(s_base), dtype=bool)),
                          ("0935>=0.25max20", s_base["r0935_20"] >= 0.25),
                          ("0935>=0.35max20", s_base["r0935_20"] >= 0.35),
                          ("0935>=0.50max20", s_base["r0935_20"] >= 0.50),
                          ("0935<0.35max20", s_base["r0935_20"] < 0.35)]:
            for pn, lo, hi in wc.PERIODS_4:
                pm = (s_base["date"] >= lo) & (s_base["date"] <= hi)
                rows.append(wc.eval_d15(s_base[m & pm], "gross_ret", "hs_ret", f"{sid}|{th_lbl}", pn, rank_col="score"))
    return pd.DataFrame(rows)


def run_h1b_mkt_shrinkage(df: pd.DataFrame, auc_mkt: pd.DataFrame, idx_maps: dict) -> pd.DataFrame:
    """H1b: Full-market 09:25 auction shrinkage (<=0.85/0.80/0.75) after ice & unconditionally."""
    ice = pd.read_parquet(ICE_PQ)
    ice["date"] = ice["date"].astype(str).str[:10]
    ice = ice.sort_values("date").reset_index(drop=True)
    for col in ("mkt_ice_flag", "mkt_ice_streak", "mkt_ice_3d_max", "mkt_zt", "mkt_dt", "mkt_up_ratio"):
        ice[f"t1_{col}"] = ice[col].shift(1)
    hs_map = idx_maps["sh000300"]
    ice["hs_close"] = ice["date"].map(hs_map)
    ice["hs_ret_d1"] = ice["hs_close"] / ice["hs_close"].shift(1) - 1.0
    ice["hs_ret_d2"] = ice["hs_close"].shift(-1) / ice["hs_close"].shift(1) - 1.0

    # Daily market relay 1->2 & 2->4 & S4.3 candidate return
    is_10 = df["code6"].str.startswith(("00", "60")) & (~df["is_st"].astype(bool)) & (~df["t1_is_st"].astype(bool)) & (df["t1_listed_days"] > 20)
    r_sub = df[(df["date"] >= "2026-09-08") & (df["date"] <= "2026-11-23") & is_10 & (~df["open_zt"].astype(bool)) & (~df["open_dt"].astype(bool))].copy()
    p12 = r_sub[r_sub["t1_is_zt"].astype(bool) & (r_sub["t1_streak"] == 1) & (r_sub["t1_amt_yi"] >= 1.0)].groupby("date")["d2_ret"].mean().rename("r12_d2") - 0.0080
    p24 = r_sub[r_sub["t1_is_zt"].astype(bool) & r_sub["t1_streak"].isin([2, 3, 4]) & (r_sub["t1_amt_yi"] >= 1.0)].groupby("date")["d2_ret"].mean().rename("r24_d2") - 0.0080
    pbrk = r_sub[(r_sub["t1_max_streak_20d"] >= 3) & (~r_sub["t1_is_zt"].astype(bool)) & (r_sub["t1_amt_yi"] >= 5.0)].groupby("date")["d2_ret"].mean().rename("rbrk_d2") - 0.0080

    b = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    d80 = b["df80_9"].copy()
    d80 = d80[~d80["is_untrig"].astype(bool)].copy()
    d80["date"] = d80["buy_date"].astype(str).str[:10]
    s4_d = d80.groupby("date")["net_ret"].mean().rename("s4_ew80")

    m = auc_mkt.merge(ice, on="date", how="inner").merge(p12, on="date", how="left").merge(p24, on="date", how="left").merge(pbrk, on="date", how="left").merge(s4_d, on="date", how="left")
    m = m[m["auc_ratio_matched"].notna()].copy()
    # Also exclude 2026-11-03 if prev_auc_date wasn't immediate prior trading day (due to skipping 2026-11-02)
    cal_48 = sorted(ice[ice["date"] >= "2026-09-08"]["date"].tolist())
    prev_cal = {cal_48[i]: cal_48[i - 1] for i in range(1, len(cal_48))}
    m["is_consec"] = m["prev_auc_date"] == m["date"].map(prev_cal)
    m = m[m["is_consec"]].copy()

    rows = []
    conds = [
        ("ALL_VALID_DAYS", pd.Series(True, index=m.index)),
        ("Shrink<=0.85", m["auc_ratio_matched"] <= 0.85),
        ("Shrink<=0.80", m["auc_ratio_matched"] <= 0.80),
        ("Shrink<=0.75", m["auc_ratio_matched"] <= 0.75),
        ("Expand>=1.15", m["auc_ratio_matched"] >= 1.15),
        ("T1_Ice>=1_ALL", m["t1_mkt_ice_streak"] >= 1),
        ("T1_Ice>=1_Shrink<=0.85", (m["t1_mkt_ice_streak"] >= 1) & (m["auc_ratio_matched"] <= 0.85)),
        ("T1_Ice>=1_Shrink<=0.80", (m["t1_mkt_ice_streak"] >= 1) & (m["auc_ratio_matched"] <= 0.80)),
        ("T1_Ice>=1_NoShrink(>0.85)", (m["t1_mkt_ice_streak"] >= 1) & (m["auc_ratio_matched"] > 0.85)),
        ("T1_Ice3d>=2_Shrink<=0.85", (m["t1_mkt_ice_3d_max"] >= 2) & (m["auc_ratio_matched"] <= 0.85)),
        ("T1_Ice3d>=2_NoShrink(>0.85)", (m["t1_mkt_ice_3d_max"] >= 2) & (m["auc_ratio_matched"] > 0.85)),
    ]
    for nm, flg in conds:
        s = m[flg]
        rows.append({
            "regime": nm, "days": len(s),
            "mkt_up%": round(s["mkt_up_ratio"].mean() * 100, 1) if len(s) else np.nan,
            "mkt_zt": round(s["mkt_zt"].mean(), 1) if len(s) else np.nan,
            "mkt_dt": round(s["mkt_dt"].mean(), 1) if len(s) else np.nan,
            "hs_d1%": round(s["hs_ret_d1"].mean() * 100, 2) if len(s) else np.nan,
            "hs_d2%": round(s["hs_ret_d2"].mean() * 100, 2) if len(s) else np.nan,
            "r12_d2_80%": round(s["r12_d2"].mean() * 100, 2) if s["r12_d2"].notna().any() else np.nan,
            "r24_d2_80%": round(s["r24_d2"].mean() * 100, 2) if s["r24_d2"].notna().any() else np.nan,
            "rbrk_d2_80%": round(s["rbrk_d2"].mean() * 100, 2) if s["rbrk_d2"].notna().any() else np.nan,
            "s4_n_days": int(s["s4_ew80"].notna().sum()),
            "s4_ew80%": round(s["s4_ew80"].mean() * 100, 2) if s["s4_ew80"].notna().any() else np.nan,
        })
    return pd.DataFrame(rows), m


def main() -> None:
    t0 = time.time()
    idx_maps = wc.load_index_maps()
    df, all_dts, _ = wc.load_sfc_panel()
    df = wc.attach_exits_and_lags(df)
    df = wc.attach_t1_rolling(df)
    print(f"[H1] Panel loaded: {len(df)} rows ({all_dts[0]}..{all_dts[-1]}) in {time.time()-t0:.1f}s")

    auc_df, auc_mkt = load_auction_db(set(all_dts))
    auc_mkt.to_csv(OUT_DIR / "h1_auction_db_daily_coverage.csv", index=False)

    h1a_ex, s4_m = run_h1a_exact(df, auc_df, idx_maps)
    h1a_ex.to_csv(OUT_DIR / "h1a_exact0925_0908_1123.csv", index=False)
    s4_m[["date", "sid", "code6", "name", "net_ret", "auc_yi", "t1_max_amt_20d", "auc_r20", "auc_rt1"]].to_csv(
        OUT_DIR / "h1a_exact0925_s43_trades.csv", index=False
    )

    h1a_5m = run_h1a_5m_proxy(df, idx_maps)
    h1a_5m.to_csv(OUT_DIR / "h1a_proxy0935_5y_4periods.csv", index=False)

    h1b_df, mkt_day = run_h1b_mkt_shrinkage(df, auc_mkt, idx_maps)
    h1b_df.to_csv(OUT_DIR / "h1b_mkt_shrinkage_0908_1123.csv", index=False)
    mkt_day.to_csv(OUT_DIR / "h1b_mkt_daily_detail.csv", index=False)

    print("\n=== H1a EXACT 09:25 (2026-09-08..2026-11-23) ===")
    print(h1a_ex[["rule", "days", "n", "avg_80%", "ew_80%", "ex300_80%", "win_80%", "top1_80%", "exTop3_80%"]].to_string(index=False))
    print("\n=== H1a EXACT 09:25 ON ACTIVE S4.3 LEGS ===")
    print(s4_m[["date", "sid", "code6", "name", "net_ret", "auc_yi", "t1_max_amt_20d", "auc_r20"]].to_string(index=False))
    print("\n=== H1a PROXY 09:35 5M (P5_ALL & CROSS-PERIOD) ===")
    print(h1a_5m[h1a_5m["period"].isin(["P1_21_24", "P2_2025", "P3_26_01_09", "P4_26_1015", "P5_ALL"]) & h1a_5m["rule"].str.startswith("ALL_COVERED")][["rule", "period", "n", "avg_80%", "ex300_80%", "win_80%", "exTop3_80%"]].to_string(index=False))
    print("\n=== H1b FULL-MARKET 09:25 SHRINKAGE (2026-09-08..2026-11-23) ===")
    print(h1b_df.to_string(index=False))
    print(f"[H1] Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()




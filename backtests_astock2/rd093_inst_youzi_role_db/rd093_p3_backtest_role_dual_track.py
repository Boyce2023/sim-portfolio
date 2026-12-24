#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD093 P3: Strict-PIT 2Y Backtest comparing Dual-Track V1 (simple fhold/20cm) vs V2 (full PIT Inst vs Youzi Classifier)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD092 = ROOT / "sim-portfolio/backtests_astock2/rd092_dadao_zhijian"
if str(RD086) not in sys.path:
    sys.path.insert(0, str(RD086))
from rd086_p1_loader import clustered_t


def fmt(df: pd.DataFrame, lbl: str) -> str:
    d5, t5 = clustered_t(df, "d5"); d10, t10 = clustered_t(df, "d10")
    y25 = df[df.yr == "2025"]["d5"].mean(); y26 = df[df.yr == "2026"]["d5"].mean()
    w5 = (df["d5"] > 0).mean() * 100
    qp = int((df.groupby("qtr")["d5"].mean() > 0).sum())
    return (f"  {lbl:34s} | n={len(df):3d} | D5={d5:+5.2f}%(t={t5:+4.2f},med={df.d5.median():+.2f}) | "
            f"D10={d10:+5.2f}%(t={t10:+4.2f}) | w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/8")


def main() -> None:
    sp = pd.read_parquet(RD092 / "_tmp_sp_enriched.parquet")
    tp = pd.read_parquet(RD092 / "_tmp_track_panel.parquet")[["tdt", "seg", "c5"]].rename(columns={"seg": "l3"})
    sp = sp[sp["trk_rank"] == 1].merge(tp, on=["tdt", "l3"], how="left")
    need_codes = sorted(sp["code"].unique().tolist())

    # Build STRICTLY PIT trailing 1Y Inst-vs-Youzi features (NO lookahead, NO today's Feishu labels!)
    sfc = (
        pl.scan_parquet(DATA / "feature_store/stock_flow_chip_pit.parquet")
        .select(["date", "code6", "is_zt", "streak", "turn_pct", "lhb_youzi_net_yi", "fund_cnt", "real_free_mcap_yi"])
        .filter((pl.col("date") >= "2024-01-01") & (pl.col("code6").is_in(need_codes)))
        .collect(engine="streaming").to_pandas()
    ).sort_values(["code6", "date"]).reset_index(drop=True)
    gg = sfc.groupby("code6", sort=False)
    sfc["zt_240"] = gg["is_zt"].transform(lambda s: s.astype(float).rolling(240, min_periods=20).sum())
    sfc["bd_240"] = gg["streak"].transform(lambda s: s.fillna(0).rolling(240, min_periods=20).max())
    sfc["yzlhb_240"] = gg["lhb_youzi_net_yi"].transform(lambda s: (s.fillna(0).abs() > 0).astype(float).rolling(240, min_periods=20).sum())
    sfc["turn_60"] = gg["turn_pct"].transform(lambda s: s.fillna(0).rolling(60, min_periods=15).mean())
    sfc_use = sfc[sfc["date"].isin(sp["tdt"].unique())][["date", "code6", "zt_240", "bd_240", "yzlhb_240", "turn_60", "real_free_mcap_yi"]].rename(columns={"date": "tdt", "code6": "code"})

    # PIT 180d broker report count
    br = (
        pl.scan_parquet(DATA / "a_broker_reports_5y_pit.parquet")
        .select(["publish_date", "code"])
        .filter((pl.col("publish_date") >= "2024-06-01") & (pl.col("code").is_in(need_codes)))
        .collect(engine="streaming").to_pandas()
    )
    br["pd_dt"] = pd.to_datetime(br["publish_date"])
    br_by_c = {c: g["pd_dt"].sort_values().to_numpy() for c, g in br.groupby("code")}
    sp = sp.merge(sfc_use, on=["tdt", "code"], how="left")
    td_ns = pd.to_datetime(sp["tdt"]).to_numpy()
    td_lo = (pd.to_datetime(sp["tdt"]) - pd.Timedelta(days=180)).to_numpy()
    br_cnts = []
    for c, hi, lo in zip(sp["code"], td_ns, td_lo):
        arr = br_by_c.get(c)
        br_cnts.append(int(np.searchsorted(arr, hi, side="right") - np.searchsorted(arr, lo, side="left")) if arr is not None else 0)
    sp["br_180"] = br_cnts
    sp["cap_yi"] = np.where(sp["real_free_mcap_yi"].fillna(0) > 0, sp["real_free_mcap_yi"].fillna(0), sp["fmv"].fillna(0))

    # Within-pool PIT role_margin = inst_score - youzi_score
    grp = sp.groupby(["tdt", "l3"])
    rk = lambda col: grp[col].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["inst_sc"] = (rk("f_hold") + rk("fund_cnt") + rk("br_180") + rk("cap_yi")) / 4.0
    sp["yz_sc"] = (rk("zt_240") + rk("bd_240") + rk("yzlhb_240") + rk("turn_60") + (1 - rk("cap_yi")) + (1 - rk("br_180"))) / 6.0
    sp["role_m"] = sp["inst_sc"] - sp["yz_sc"]

    r_v1, r_v2a, r_v2b, r_v2c = [], [], [], []
    for (dt, l3), g in sp.groupby(["tdt", "l3"], sort=False):
        if len(g) < 4: continue
        meta = {"tdt": dt, "buy_date": g["buy_date"].iloc[0], "yr": g["yr"].iloc[0], "qtr": g["qtr"].iloc[0], "c5": g["c5"].iloc[0]}
        # V1 (current prod): fhold>=0.5 & amt20>=1.2 & fmv>=25 vs 20cm & amt20>=0.6
        ip1 = g[(g["rk_fhold"] >= 0.5) & (g["amt20"] >= 1.2) & (g["fmv"] >= 25.0)]
        if len(ip1) < 2: ip1 = g.sort_values(["rk_fhold", "rk_amt"], ascending=False).head(max(2, len(g) // 2))
        yp1 = g[(g["is_20cm"]) & (g["amt20"] >= 0.6)]
        if yp1.empty: yp1 = g[(g["rk_fhold"] < 0.5) & (g["amt20"] >= 0.6)]
        if yp1.empty: yp1 = g
        i1 = ip1.assign(_s=ip1["rk_asym40"] + ip1["rk_vr5"]).sort_values("_s", ascending=False).iloc[0]
        yc1 = yp1.assign(_s=(1 - yp1["rk_r20"]) + (1 - yp1["rk_act60"]) + yp1["rk_vr5"]).sort_values("_s", ascending=False)
        y1 = yc1[yc1["code"] != i1["code"]].iloc[0] if (yc1["code"] != i1["code"]).any() else yc1.iloc[0]
        r_v1.append({**meta, "d5": (i1["d5"] + y1["d5"]) / 2, "d10": (i1["d10"] + y1["d10"]) / 2})

        # V2A: True PIT Inst (role_m >= 0 & amt20>=1.2) + True PIT Youzi (role_m < 0 & 20cm first, fallback non-20cm youzi)
        ip2 = g[(g["role_m"] >= 0.0) & (g["amt20"] >= 1.2)]
        if len(ip2) < 2: ip2 = g.sort_values("role_m", ascending=False).head(max(2, len(g) // 2))
        yp2a = g[(g["role_m"] < 0.0) & (g["is_20cm"]) & (g["amt20"] >= 0.6)]
        if yp2a.empty: yp2a = g[(g["role_m"] < 0.0) & (g["amt20"] >= 0.6)]
        if yp2a.empty: yp2a = g
        i2 = ip2.assign(_s=ip2["rk_asym40"] + ip2["rk_vr5"]).sort_values("_s", ascending=False).iloc[0]
        yc2a = yp2a.assign(_s=(1 - yp2a["rk_r20"]) + (1 - yp2a["rk_act60"]) + yp2a["rk_vr5"]).sort_values("_s", ascending=False)
        y2a = yc2a[yc2a["code"] != i2["code"]].iloc[0] if (yc2a["code"] != i2["code"]).any() else yc2a.iloc[0]
        r_v2a.append({**meta, "d5": (i2["d5"] + y2a["d5"]) / 2, "d10": (i2["d10"] + y2a["d10"]) / 2})

        # V2B: True PIT Inst + True PIT Youzi (NO 20cm restriction — pure youzi role_m < 0)
        yp2b = g[(g["role_m"] < 0.0) & (g["amt20"] >= 0.6)]
        if yp2b.empty: yp2b = g
        yc2b = yp2b.assign(_s=(1 - yp2b["rk_r20"]) + (1 - yp2b["rk_act60"]) + yp2b["rk_vr5"]).sort_values("_s", ascending=False)
        y2b = yc2b[yc2b["code"] != i2["code"]].iloc[0] if (yc2b["code"] != i2["code"]).any() else yc2b.iloc[0]
        r_v2b.append({**meta, "d5": (i2["d5"] + y2b["d5"]) / 2, "d10": (i2["d10"] + y2b["d10"]) / 2})

        # V2C: True PIT Inst (i2) + V1 20cm (y1)
        y2c = yc1[yc1["code"] != i2["code"]].iloc[0] if (yc1["code"] != i2["code"]).any() else yc1.iloc[0]
        r_v2c.append({**meta, "d5": (i2["d5"] + y2c["d5"]) / 2, "d10": (i2["d10"] + y2c["d10"]) / 2})

    df1, df2a, df2b, df2c = map(pd.DataFrame, (r_v1, r_v2a, r_v2b, r_v2c))
    for lbl, fn in [("ALL #1 (443d)", lambda d: d), ("S+ (>=0.70, 46d)", lambda d: d[d.c5 >= 0.70]), ("S (>=0.65, 76d)", lambda d: d[d.c5 >= 0.65])]:
        print(f"\n=== {lbl} ===")
        print(fmt(fn(df1), "现网双轨V1 (fhold>=P50 + 20cm)"))
        print(fmt(fn(df2a), "双轨V2A (真PIT机构 + 真PIT游资20cm)"))
        print(fmt(fn(df2b), "双轨V2B (真PIT机构 + 真PIT游资不限20cm)"))
        print(fmt(fn(df2c), "双轨V2C (真PIT机构 + 20cm点火)"))


if __name__ == "__main__":
    main()

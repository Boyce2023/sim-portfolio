#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD092 P1: Track Factor Ablation, rank_core5 Pruning, and Sustained Mainline (大道至简) 2Y Strict-PIT Audit."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = ROOT / "sim-portfolio/data"
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
RD091 = ROOT / "sim-portfolio/backtests_astock2/rd091_granularity_backtest"
for _p in (OUT, RD086, RD088, RD091):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import COST_RT, SSOT_PQ, clustered_t, limit_up_thresh, load_csi300, load_daily_bars
from rd091_loader import load_all_granularities


def fmt(df: pd.DataFrame, lbl: str) -> str:
    if df.empty: return f"  {lbl:42s} | n=  0"
    d1, _ = clustered_t(df, "d1"); d5, t5 = clustered_t(df, "d5"); d10, t10 = clustered_t(df, "d10")
    y25 = df[df.yr == "2025"]["d5"].mean(); y26 = df[df.yr == "2026"]["d5"].mean()
    w5 = (df["d5"] > 0).mean() * 100
    qp = int((df.groupby("qtr")["d5"].mean() > 0).sum()); qt = int(df["qtr"].nunique())
    return (f"  {lbl:42s} | n={len(df):3d} | D1={d1:+5.2f}% | D5={d5:+5.2f}%(t={t5:+4.2f}) | "
            f"D10={d10:+5.2f}%(t={t10:+4.2f}) | w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/{qt}")


def build_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    g = load_all_granularities()
    pools = g["L3_217"]; lid2seg = g["lid_to_l3"]; seg2l1 = g["l3_to_l1"]
    ssot = pd.read_parquet(SSOT_PQ)
    ssot = ssot[ssot["has_zsxq"] == True].sort_values("trade_date")
    buy_map = {str(r.trade_date)[:10]: str(r.buy_date)[:10] for r in ssot.itertuples(index=False)}
    v3 = {}
    for ln in (RD088 / "rd088_v3_ai_cache.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("trade_date") in buy_map and r.get("parsed"):
                v3[r["trade_date"]] = [lid2seg.get(x, "") for x in r["parsed"]["bullish_tracks"]]
    dts = sorted(v3.keys())
    all_codes = sorted({c for cs in pools.values() for c in cs})

    sfc = (
        pl.scan_parquet(DATA / "feature_store/stock_flow_chip_pit.parquet")
        .select(["date", "code6", "mkt", "is_st", "listed_days", "ret", "amt_yi", "amt_20d_mean", "ret_5d", "ret_20d", "ret_60d", "is_zt", "fund_cnt_qoq"])
        .filter((pl.col("date") >= "2024-12-01") & (pl.col("code6").is_in(all_codes)))
        .collect(engine="streaming").to_pandas()
    )
    sfc = sfc[(~sfc["is_st"]) & (sfc["mkt"] != "30cm") & (sfc["listed_days"] > 20)].copy()
    mkt_amt = sfc.groupby("date")["amt_yi"].sum().to_dict()
    sfc_by_dt = {d: grp.set_index("code6") for d, grp in sfc[sfc["date"].isin(dts)].groupby("date", sort=False)}

    bars, all_dts = load_daily_bars(all_codes, date_min="2025-01-01")
    dt_i = {d: i for i, d in enumerate(all_dts)}; csi = load_csi300()
    by_c = {c: {r.dt: (float(r.aopen), float(r.aclose), float(r.volume)) for r in grp.itertuples(index=False)} for c, grp in bars.groupby("code", sort=False)}

    recs = []
    for dt in dts:
        bdt = buy_map[dt]; bi = dt_i.get(bdt)
        if bi is None or bi + 10 >= len(all_dts) or dt not in sfc_by_dt: continue
        dt5, dt10 = all_dts[bi + 4], all_dts[bi + 9]
        cb = csi.get(bdt, (0, 0))[0]
        c1 = (csi.get(bdt, (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        c5 = (csi.get(dt5, (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        c10 = (csi.get(dt10, (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        sd = sfc_by_dt[dt]; m_amt = max(mkt_amt.get(dt, 1.0), 1.0)
        dmap, g_all, gs = {}, {}, []
        for c, cm in by_c.items():
            pb, bb = cm.get(dt), cm.get(bdt)
            if not pb or not bb or not (np.isfinite(pb[1]) and np.isfinite(bb[0]) and pb[1] > 0 and bb[0] > 0 and bb[2] > 0): continue
            gp = (bb[0] / pb[1] - 1) * 100
            if not np.isfinite(gp): continue
            g_all[c] = gp; gs.append(gp)
            if gp >= limit_up_thresh(c): continue
            b5, b10 = cm.get(dt5), cm.get(dt10)
            if not b5 or not b10 or not (np.isfinite(b5[1]) and np.isfinite(b10[1]) and b5[1] > 0 and b10[1] > 0): continue
            dmap[c] = ((bb[1]/bb[0]-1)*100 - c1 - COST_RT, (b5[1]/bb[0]-1)*100 - c5 - COST_RT, (b10[1]/bb[0]-1)*100 - c10 - COST_RT)
        mg = float(np.mean(gs)) if gs else 0.0
        picks = v3[dt]
        for seg, cs in pools.items():
            ok = [c for c in cs if c in sd.index and c in g_all]
            buy = [c for c in cs if c in sd.index and c in dmap]
            if len(ok) < 4 or len(buy) < 2: continue
            sub = sd.loc[ok]; g_arr = np.sort([g_all[c] for c in ok])
            arr = np.array([dmap[c] for c in buy])
            recs.append({
                "tdt": dt, "buy_date": bdt, "yr": bdt[:4], "qtr": f"{bdt[:4]}Q{(int(bdt[5:7])-1)//3+1}",
                "seg": seg, "l1": seg2l1.get(seg, ""), "n_ok": len(ok),
                "v3_rk": (picks.index(seg) + 1) if seg in picks else 0,
                "top2": float(g_arr[-2:].mean()), "ex1": float(g_arr[:-1].mean()) - mg,
                "fq": float(sub["fund_cnt_qoq"].fillna(0).mean()),
                "r5": float(sub["ret_5d"].fillna(0).mean()) * 100.0,
                "r20": float(sub["ret_20d"].fillna(0).mean()) * 100.0,
                "r60": float(sub["ret_60d"].fillna(0).mean()) * 100.0,
                "vr": float(sub["amt_yi"].sum() / max(sub["amt_20d_mean"].sum(), 0.1)),
                "amt_sh": float(sub["amt_yi"].sum() / m_amt) * 100.0,
                "zt_cnt": int(sub["is_zt"].sum()),
                "d1": float(arr[:, 0].mean()), "d5": float(arr[:, 1].mean()), "d10": float(arr[:, 2].mean()),
            })
    return pd.DataFrame(recs), pd.DataFrame({"tdt": dts})


def main() -> None:
    df, _ = build_panel()
    # Daily cross-sectional percentile ranks across ALL 217 L3 tracks
    for col in ("top2", "ex1", "fq", "r5", "r20", "r60", "vr", "amt_sh"):
        df[f"rk_{col}"] = df.groupby("tdt")[col].rank(pct=True)
    df["rk_lvr"] = 1.0 - df["rk_vr"]
    df["c5"] = (df["rk_top2"] + df["rk_ex1"] + df["rk_fq"] + df["rk_r60"] + df["rk_lvr"]) / 5.0
    # Sustained Mainline definition (STRICTLY PIT <= tdt):
    # Purely objective 20d/60d trend + capital consensus across ALL 217 L3s (and L1-level rolling strength)
    df["ml_sc"] = (df["rk_r20"] + df["rk_r60"] + df["rk_amt_sh"]) / 3.0
    df["ml_rank"] = df.groupby("tdt")["ml_sc"].rank(ascending=False, method="first")
    l1_day = df.groupby(["tdt", "l1"], as_index=False).agg(l1_r20=("r20", "mean"), l1_r60=("r60", "mean"), l1_sh=("amt_sh", "sum"))
    l1_day["l1_sc"] = l1_day.groupby("tdt")["l1_r20"].rank(pct=True) + l1_day.groupby("tdt")["l1_r60"].rank(pct=True) + l1_day.groupby("tdt")["l1_sh"].rank(pct=True)
    l1_day["l1_rk"] = l1_day.groupby("tdt")["l1_sc"].rank(ascending=False, method="first")
    df = df.merge(l1_day[["tdt", "l1", "l1_rk"]], on=["tdt", "l1"], how="left")
    df.to_parquet(OUT / "_tmp_track_panel.parquet", index=False)

    v1 = df[df["v3_rk"] == 1].copy()
    print("=== 1. rank_core5 SINGLE-FACTOR ABLATION & PRUNING ON V3 #1 (444d) ===")
    print(fmt(v1, "ALL V3 #1 (基准全样本)"))
    subsets = [
        ("Full core5 (5因子现网 >=0.70)", ["rk_top2", "rk_ex1", "rk_fq", "rk_r60", "rk_lvr"], 0.70),
        ("Full core5 (5因子现网 >=0.65)", ["rk_top2", "rk_ex1", "rk_fq", "rk_r60", "rk_lvr"], 0.65),
        ("去公募fq: 4因子(top2+ex1+r60+lvr >=0.70)", ["rk_top2", "rk_ex1", "rk_r60", "rk_lvr"], 0.70),
        ("去公募fq: 4因子(top2+ex1+r60+lvr >=0.65)", ["rk_top2", "rk_ex1", "rk_r60", "rk_lvr"], 0.65),
        ("去低放量lvr: 4因子(top2+ex1+fq+r60 >=0.70)", ["rk_top2", "rk_ex1", "rk_fq", "rk_r60"], 0.70),
        ("去60日r60: 4因子(top2+ex1+fq+lvr >=0.70)", ["rk_top2", "rk_ex1", "rk_fq", "rk_lvr"], 0.70),
        ("去竞价ex1: 4因子(top2+fq+r60+lvr >=0.70)", ["rk_top2", "rk_fq", "rk_r60", "rk_lvr"], 0.70),
        ("去竞价top2: 4因子(ex1+fq+r60+lvr >=0.70)", ["rk_ex1", "rk_fq", "rk_r60", "rk_lvr"], 0.70),
        ("大道至简3因子(竞价ex1+r60+不爆量vr<2.2)", None, 0.0),
        ("大道至简3因子(top2+r60+lvr >=0.70)", ["rk_top2", "rk_r60", "rk_lvr"], 0.70),
        ("大道至简3因子(ex1+fq+lvr >=0.70)", ["rk_ex1", "rk_fq", "rk_lvr"], 0.70),
        ("大道至简2因子(纯盘面: ex1+lvr >=0.70)", ["rk_ex1", "rk_lvr"], 0.70),
        ("大道至简2因子(主线+竞价: r60+ex1 >=0.75)", ["rk_r60", "rk_ex1"], 0.75),
        ("换公募为容量: 4因子(top2+ex1+amt_sh+lvr>=.7)", ["rk_top2", "rk_ex1", "rk_amt_sh", "rk_lvr"], 0.70),
        ("换公募为20日主线: 4因子(top2+ex1+r20+lvr>=.7)", ["rk_top2", "rk_ex1", "rk_r20", "rk_lvr"], 0.70),
    ]
    for lbl, cols, thr in subsets:
        if cols is None:
            sub = v1[(v1["rk_ex1"] >= 0.60) & (v1["rk_r60"] >= 0.60) & (v1["vr"] < 2.2)]
        else:
            sc = v1[cols].mean(axis=1)
            sub = v1[sc >= thr]
        print(fmt(sub, lbl))

    print("\n=== 2. BUWEN 'SUSTAINED MAINLINE' HYPOTHESIS ON V3 #1 (OVERALL WIN RATE!) ===")
    for lbl, mask in [
        ("V3 #1 属于前5大持续主线L1 (l1_rk<=5)", v1["l1_rk"] <= 5),
        ("V3 #1 属于前8大持续主线L1 (l1_rk<=8)", v1["l1_rk"] <= 8),
        ("V3 #1 跳出前8大主线L1 (杂毛/偏门)", v1["l1_rk"] > 8),
        ("V3 #1 属于全市场前30强主线细池 (ml<=30)", v1["ml_rank"] <= 30),
        ("V3 #1 属于全市场前60强主线细池 (ml<=60)", v1["ml_rank"] <= 60),
        ("V3 #1 跳出前60强细池 (冷门/水产类)", v1["ml_rank"] > 60),
        ("V3 #1 属于前60主线且非爆量 (ml<=60 & vr<2.2)", (v1["ml_rank"] <= 60) & (v1["vr"] < 2.2)),
        ("V3 #1 属于前60主线且09:25竞价确认(ex1>0)", (v1["ml_rank"] <= 60) & (v1["ex1"] > 0)),
        ("V3 #1 容量过关(amt_sh>=0.5%) & r60前50%", (v1["amt_sh"] >= 0.5) & (v1["rk_r60"] >= 0.5)),
        ("V3 #1 微型冷门池(amt_sh<0.5% 如水产)", v1["amt_sh"] < 0.5),
    ]:
        print(fmt(v1[mask], lbl))

    # Promote V3 #2/#3 when #1 is out-of-mainline (e.g. 水产 on 11/26!)
    v123 = df[df["v3_rk"] > 0].copy()
    prom_rows = []
    for dt, gdt in v123.groupby("tdt"):
        gdt = gdt.sort_values("v3_rk")
        in_ml = gdt[gdt["ml_rank"] <= 60]
        prom_rows.append(in_ml.iloc[0] if not in_ml.empty else gdt.iloc[0])
    print(fmt(pd.DataFrame(prom_rows), "V3 Top3 纠偏: #1出前60主线改选#2/#3主线"))

    print("\n=== 3. PURE QUANT '大道至简' MAINLINE TRACK PICKERS (ZERO AI! ALL 444d) ===")
    for lbl, fn in [
        ("纯量化1: 20日+60日+容量主线第一(不看竞价)", lambda g: g.sort_values("ml_sc", ascending=False).iloc[0]),
        ("纯量化2: 前20主线内 昨日非爆量+今09:25竞价最强", lambda g: g[(g.ml_rank <= 20) & (g.vr < 2.2)].assign(s=lambda x: x.rk_top2 + x.rk_ex1).sort_values("s", ascending=False).iloc[0]),
        ("纯量化3: 前30主线内 rank_core5 最高", lambda g: g[g.ml_rank <= 30].sort_values("c5", ascending=False).iloc[0]),
        ("纯量化4: 全市场217池 rank_core5 最高(无AI)", lambda g: g.sort_values("c5", ascending=False).iloc[0]),
        ("纯量化5: 前5大L1内 昨未爆量(vr<2)今ex1最高", lambda g: g[(g.l1_rk <= 5) & (g.vr < 2.0)].sort_values("ex1", ascending=False).iloc[0]),
        ("纯量化6: 前30主线内 5日微调(低r5)+今竞价反包(高ex1)", lambda g: g[g.ml_rank <= 30].assign(s=lambda x: (1 - x.rk_r5) + x.rk_ex1).sort_values("s", ascending=False).iloc[0]),
        ("纯量化7: 前30主线内 昨日温和放量(1.1至2.2x)+高ex1", lambda g: g[(g.ml_rank <= 30) & (g.vr >= 1.1) & (g.vr <= 2.2)].sort_values("ex1", ascending=False).iloc[0]),
    ]:
        rows = []
        for dt, gdt in df.groupby("tdt"):
            try: rows.append(fn(gdt))
            except Exception: pass
        rdf = pd.DataFrame(rows)
        print(fmt(rdf, lbl))
        if "rank_core5" in lbl or "主线内" in lbl:
            print(fmt(rdf[rdf["c5"] >= 0.75], f"  └─ 同上仅取 S+(c5>=0.75)"))


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD091 Eval: Strict-PIT 2Y Backtest of V3 + rank_core5 + generic_v1 across 4 Granularities (217 L3 / 82 L2 / 32 L1 / 7 L0)."""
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
for _p in (OUT, RD086, RD088):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import COST_RT, SSOT_PQ, clustered_t, limit_up_thresh, load_csi300, load_daily_bars
from rd091_loader import load_all_granularities

TECH_L1_KW = ("算力", "半导体", "存储", "AI", "消费电子", "量子", "网安", "软件", "通信", "光模块", "机器人")


def fmt_row(df: pd.DataFrame, lbl: str) -> str:
    if df.empty: return f"  {lbl:34s} | n=  0"
    d1, _ = clustered_t(df, "d1"); d5, t5 = clustered_t(df, "d5"); d10, _ = clustered_t(df, "d10")
    y25 = df[df.yr == "2025"]["d5"].mean(); y26 = df[df.yr == "2026"]["d5"].mean()
    w5 = (df["d5"] > 0).mean() * 100
    qp = int((df.groupby("qtr")["d5"].mean() > 0).sum()); qt = int(df["qtr"].nunique())
    return (f"  {lbl:34s} | n={len(df):3d} | D1={d1:+5.2f}% | D5={d5:+5.2f}%(t={t5:+4.2f}) | D10={d10:+5.2f}% | "
            f"w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/{qt} | m15={df.m15.mean():+5.2f}% dd={df.dd15.mean():+5.2f}% | 池均={df.n_buy.mean():4.0f}只")


def main() -> None:
    g_data = load_all_granularities()
    ssot = pd.read_parquet(SSOT_PQ)
    ssot = ssot[ssot["has_zsxq"] == True].sort_values("trade_date")
    buy_map = {str(r.trade_date)[:10]: str(r.buy_date)[:10] for r in ssot.itertuples(index=False)}
    v3_picks = {}
    for ln in (RD088 / "rd088_v3_ai_cache.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("trade_date") in buy_map and r.get("parsed"):
                v3_picks[r["trade_date"]] = r["parsed"]["bullish_tracks"][0]
    dts = sorted(v3_picks.keys())

    # Load ALL codes needed across L0/L1/L2/L3 from stock_flow_chip_pit + a_daily
    all_codes = sorted({c for k in ("L3_217", "L2_82_all", "L1_32", "L0_7") for cs in g_data[k].values() for c in cs})
    print(f"Loaded granularities: L3={len(g_data['L3_217'])}, L2={len(g_data['L2_82_core'])}, L1={len(g_data['L1_32'])}, L0={len(g_data['L0_7'])}, uniq_codes={len(all_codes)}")

    sfc = (
        pl.scan_parquet(DATA / "feature_store/stock_flow_chip_pit.parquet")
        .select(["date", "code6", "mkt", "is_st", "listed_days", "ret", "amt_yi", "amt_20d_mean", "ret_60d", "is_zt", "fund_cnt_qoq", "fund_hold_pct_float"])
        .filter((pl.col("date") >= "2024-10-01") & (pl.col("code6").is_in(all_codes)))
        .collect(engine="streaming").to_pandas()
    )
    sfc = sfc.sort_values(["code6", "date"]).reset_index(drop=True)
    gg = sfc.groupby("code6", sort=False)
    sfc["act_60"] = gg["ret"].transform(lambda s: (s >= 0.05).astype(float).rolling(60, min_periods=15).sum())
    sfc["lu_20"] = gg["is_zt"].transform(lambda s: s.astype(float).rolling(20, min_periods=10).sum())
    sfc["vr_5"] = sfc["amt_yi"] / gg["amt_yi"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean()).clip(lower=0.05)
    sfc = sfc[(sfc["date"].isin(dts)) & (~sfc["is_st"]) & (sfc["mkt"] != "30cm") & (sfc["listed_days"] > 20)].copy()
    sfc_by_dt = {d: grp.set_index("code6") for d, grp in sfc.groupby("date", sort=False)}

    bars, all_dts = load_daily_bars(all_codes, date_min="2025-01-01")
    dt_i = {d: i for i, d in enumerate(all_dts)}
    csi = load_csi300()
    # Precompute daily per-stock forward outcomes (gap, d1, d5, d10, m15, dd15) on buy_dates ONLY!
    bdt_set = set(buy_map.values())
    by_c = {c: {r.dt: (float(r.aopen), float(r.aclose), float(r.volume)) for r in grp.itertuples(index=False)} for c, grp in bars.groupby("code", sort=False)}
    stk_day: dict[str, dict[str, tuple]] = {}
    mkt_gap_by_dt: dict[str, float] = {}
    for dt in dts:
        bdt = buy_map[dt]
        bi = dt_i.get(bdt)
        if bi is None or bi + 10 >= len(all_dts): continue
        dt5, dt10 = all_dts[bi + 4], all_dts[bi + 9]
        cb = csi.get(bdt, (0, 0))[0]
        c1 = (csi.get(bdt, (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        c5 = (csi.get(dt5, (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        c10 = (csi.get(dt10, (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        dmap, g_all, gs = {}, {}, []
        for c, cm in by_c.items():
            pb, bb = cm.get(dt), cm.get(bdt)
            if not pb or not bb: continue
            if not (np.isfinite(pb[1]) and np.isfinite(bb[0]) and pb[1] > 0 and bb[0] > 0 and bb[2] > 0): continue
            g = (bb[0] / pb[1] - 1) * 100
            if not np.isfinite(g): continue
            g_all[c] = g
            gs.append(g)
            if g >= limit_up_thresh(c): continue
            b5, b10 = cm.get(dt5), cm.get(dt10)
            if not b5 or not b10 or not (np.isfinite(b5[1]) and np.isfinite(b10[1]) and b5[1] > 0 and b10[1] > 0): continue
            ks = [(cm[all_dts[bi + k]][1] / bb[0] - 1) * 100 for k in range(min(15, len(all_dts) - bi)) if all_dts[bi + k] in cm and np.isfinite(cm[all_dts[bi + k]][1]) and cm[all_dts[bi + k]][1] > 0]
            if not ks: continue
            dmap[c] = (g, (bb[1] / bb[0] - 1) * 100 - c1 - COST_RT, (b5[1] / bb[0] - 1) * 100 - c5 - COST_RT, (b10[1] / bb[0] - 1) * 100 - c10 - COST_RT, max(ks), min(ks))
        stk_day[dt] = (dmap, g_all)
        mkt_gap_by_dt[dt] = float(np.mean(gs)) if gs else 0.0

    # Evaluate ALL 4 granularities (1) Equal-Weight Pool + Native rank_core5, (2) L3 S+/S signal applied to each granularity, (3) generic_v1 Top-3 inside each granularity!
    g_specs = [
        ("最细: 217 L3 (12/23重整)", "L3_217", lambda l3: l3),
        ("中细: 82 L2 核心池 (12/23)", "L2_82_core", lambda l3: g_data["l3_to_l2"].get(l3, "")),
        ("中细: 82 L2 全池 (12/23)", "L2_82_all", lambda l3: g_data["l3_to_l2"].get(l3, "")),
        ("中粗: 32 L1 主线 (12/23)", "L1_32", lambda l3: g_data["l3_to_l1"].get(l3, "")),
        ("粗:   7 大类阵营 (12/23)", "L0_7", lambda l3: g_data["l3_to_l0"].get(l3, "")),
    ]
    l3_core5_by_dt = {}
    results = {}
    for g_lbl, p_key, map_fn in g_specs:
        pools = g_data[p_key]
        eq_recs, top3_recs = [], []
        for dt in dts:
            if dt not in stk_day or dt not in sfc_by_dt: continue
            bdt = buy_map[dt]
            l3_nm = g_data["lid_to_l3"].get(v3_picks[dt], "")
            tgt = map_fn(l3_nm)
            if not tgt or tgt not in pools: continue
            sd = sfc_by_dt[dt]; dmap, g_all = stk_day[dt]; mg = mkt_gap_by_dt[dt]
            # Native rank_core5 across ALL buckets at THIS granularity (uses ALL open gaps incl yizi, exact parity with live!)
            r_rows = []
            for b_nm, b_cs in pools.items():
                cs_ok = [c for c in b_cs if c in sd.index and c in g_all]
                if len(cs_ok) < 4: continue
                gs = np.sort([g_all[c] for c in cs_ok])
                sub = sd.loc[cs_ok]
                vr = float(sub["amt_yi"].sum() / max(sub["amt_20d_mean"].sum(), 0.1))
                r_rows.append((b_nm, float(gs[-2:].mean()), float(gs[:-1].mean()) - mg, float(sub["fund_cnt_qoq"].fillna(0).mean()), float(sub["ret_60d"].fillna(0).mean()) * 100.0, vr))
            if not r_rows: continue
            dfd = pd.DataFrame(r_rows, columns=["nm", "top2", "ex1", "fq", "r60", "vr"])
            for col in ("top2", "ex1", "fq", "r60", "vr"): dfd[f"rk_{col}"] = dfd[col].rank(pct=True)
            dfd["c5"] = (dfd["rk_top2"] + dfd["rk_ex1"] + dfd["rk_fq"] + dfd["rk_r60"] + (1.0 - dfd["rk_vr"])) / 5.0
            r_tgt = dfd[dfd["nm"] == tgt]
            if r_tgt.empty: continue
            c5_nat = float(r_tgt["c5"].iloc[0])
            if p_key == "L3_217": l3_core5_by_dt[dt] = c5_nat

            cs_buy = [c for c in pools[tgt] if c in sd.index and c in dmap]
            arr = np.array([dmap[c] for c in cs_buy])  # gap, d1, d5, d10, m15, dd15
            eq_recs.append({
                "tdt": dt, "buy_date": bdt, "yr": bdt[:4], "qtr": f"{bdt[:4]}Q{(int(bdt[5:7])-1)//3+1}",
                "c5_nat": c5_nat, "n_buy": len(cs_buy),
                "d1": arr[:, 1].mean(), "d5": arr[:, 2].mean(), "d10": arr[:, 3].mean(), "m15": arr[:, 4].mean(), "dd15": arr[:, 5].mean(),
            })
            # generic_v1 Top-3 inside THIS granularity pool!
            sub_s = sd.loc[cs_buy].copy()
            is_tech = any(k in g_data["l3_to_l1"].get(l3_nm, "") for k in TECH_L1_KW)
            for col in ("act_60", "lu_20", "vr_5", "fund_hold_pct_float", "amt_20d_mean"):
                sub_s[f"rk_{col}"] = sub_s[col].fillna(sub_s[col].median() if sub_s[col].notna().any() else 0.0).rank(pct=True)
            if is_tech:
                sub_s["sc"] = ((1 - sub_s["rk_act_60"]) + (1 - sub_s["rk_lu_20"]) + sub_s["rk_vr_5"] + sub_s["rk_fund_hold_pct_float"]) / 4.0
            else:
                sub_s["sc"] = ((1 - sub_s["rk_act_60"]) + (1 - sub_s["rk_lu_20"]) + (1 - sub_s["rk_amt_20d_mean"]) + sub_s["rk_vr_5"] + sub_s["rk_fund_hold_pct_float"]) / 5.0
            t3_cs = sub_s.sort_values("sc", ascending=False).head(3).index.tolist()
            t3_arr = np.array([dmap[c] for c in t3_cs])
            top3_recs.append({
                "tdt": dt, "buy_date": bdt, "yr": bdt[:4], "qtr": f"{bdt[:4]}Q{(int(bdt[5:7])-1)//3+1}",
                "c5_nat": c5_nat, "n_buy": len(cs_buy),
                "d1": t3_arr[:, 1].mean(), "d5": t3_arr[:, 2].mean(), "d10": t3_arr[:, 3].mean(), "m15": t3_arr[:, 4].mean(), "dd15": t3_arr[:, 5].mean(),
            })
        results[g_lbl] = (pd.DataFrame(eq_recs), pd.DataFrame(top3_recs))

    print("\n=== 1. ALL #1 DAYS EQUAL-WEIGHT POOL BY GRANULARITY (LATEST 2026-12-23 REORG POOLS) ===")
    for g_lbl, (df_eq, _) in results.items():
        print(fmt_row(df_eq, f"{g_lbl} ALL"))

    print("\n=== 2. NATIVE rank_core5 S+ (>=0.70) & S (>=0.65) AT EACH GRANULARITY ===")
    for g_lbl, (df_eq, _) in results.items():
        print(fmt_row(df_eq[df_eq["c5_nat"] >= 0.70], f"{g_lbl} Nat S+"))
        print(fmt_row(df_eq[df_eq["c5_nat"] >= 0.65], f"{g_lbl} Nat S "))
        print(fmt_row(df_eq[df_eq["c5_nat"] < 0.55],  f"{g_lbl} Nat B "))

    print("\n=== 3. SAME L3 S+ (>=0.70) / S (>=0.65) TRIGGER DAYS: BUY L3 vs L2 vs L1 vs L0 POOL ===")
    for g_lbl, (df_eq, df_t3) in results.items():
        df_eq["c5_l3"] = df_eq["tdt"].map(l3_core5_by_dt)
        df_t3["c5_l3"] = df_t3["tdt"].map(l3_core5_by_dt)
        print(fmt_row(df_eq[df_eq["c5_l3"] >= 0.70], f"{g_lbl} [EqPool] L3 S+"))
        print(fmt_row(df_t3[df_t3["c5_l3"] >= 0.70], f"{g_lbl} [Top3  ] L3 S+"))

    print("\n=== 4. generic_v1 TOP-3 STOCKS ON ALL #1 DAYS & S DAYS BY GRANULARITY ===")
    for g_lbl, (_, df_t3) in results.items():
        print(fmt_row(df_t3, f"{g_lbl} Top3 ALL"))
        print(fmt_row(df_t3[df_t3["c5_l3"] >= 0.65], f"{g_lbl} Top3 L3-S"))


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD090 Part 1: 海外AI算力与光模块 (12 L3 segments) Subsector Hierarchy & US Overnight Lead-Lag (Strict PIT 2Y)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
OUT = Path(__file__).resolve().parent
for _p in (RD086, RD088):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import COST_RT, POOLS_LIVE, SSOT_PQ, clustered_t, limit_up_thresh, load_csi300, load_daily_bars
from rd086_p3_final_e2e_eval import load_id_map

L1_NAME = "海外AI算力与光模块"
US_TKS = ["NVDA", "AVGO", "COHR", "LITE", "ANET", "TSM", "VRT", "SMCI"]


def main() -> None:
    l3_map = load_id_map(POOLS_LIVE)
    oai = {k: v for k, v in l3_map.items() if v["l1"] == L1_NAME}
    oai_l3s = {v["l3"]: v["codes"] for v in oai.values()}
    all_codes = sorted({c for cs in oai_l3s.values() for c in cs})

    # Load V3 Top-3 dates & panel (444+ days)
    ssot = pd.read_parquet(SSOT_PQ)
    ssot = ssot[ssot["has_zsxq"] == True].sort_values("trade_date")
    buy_map = {str(r.trade_date)[:10]: str(r.buy_date)[:10] for r in ssot.itertuples(index=False)}
    v3_picks = {}
    for ln in (RD088 / "rd088_v3_ai_cache.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("trade_date") in buy_map and r.get("parsed"):
                v3_picks[r["trade_date"]] = r["parsed"]["bullish_tracks"][:3]

    bars, all_dts = load_daily_bars(all_codes, date_min="2024-12-01")
    dt_i = {d: i for i, d in enumerate(all_dts)}
    csi = load_csi300()
    by_c = {}
    for c, g in bars.groupby("code", sort=False):
        g = g.sort_values("dt")
        cl = g["aclose"].to_numpy(float)
        ma10 = pd.Series(cl).rolling(10, min_periods=10).mean().to_numpy()
        by_c[c] = (g["dt"].tolist(), g["aopen"].to_numpy(float), cl, g["volume"].to_numpy(float), ma10, {d: k for k, d in enumerate(g["dt"])})

    # Compute per-(tdt, l3) forward returns for ALL V3 dates where ANY of the 12 OAI L3s appeared in Top-3!
    oai_dts = sorted(d for d, tids in v3_picks.items() if any(t in oai for t in tids))
    recs = []
    for dt in oai_dts:
        bdt = buy_map[dt]
        bi = dt_i.get(bdt)
        if bi is None or bi + 14 >= len(all_dts): continue
        picked_l3s = {oai[t]["l3"] for t in v3_picks[dt] if t in oai}
        cb = csi.get(bdt, (0, 0))[0]
        c5 = (csi.get(all_dts[bi + 4], (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        c10 = (csi.get(all_dts[bi + 9], (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        c15 = (csi.get(all_dts[bi + 14], (0, 0))[1] / cb - 1) * 100 if cb > 0 else 0.0
        for l3, cs in oai_l3s.items():
            d1s, d5s, d10s, d15s, m15s, m10_2ds = [], [], [], [], [], []
            for c in cs:
                arr = by_c.get(c)
                if not arr: continue
                dts_c, op, cl, vol, ma10, pm = arr
                k0, kp = pm.get(bdt), pm.get(dt)
                if k0 is None or kp is None or op[k0] <= 0 or cl[kp] <= 0 or vol[k0] <= 0: continue
                gap = (op[k0] / cl[kp] - 1) * 100
                if gap >= limit_up_thresh(c): continue
                k5, k10, k15 = pm.get(all_dts[bi + 4]), pm.get(all_dts[bi + 9]), pm.get(all_dts[bi + 14])
                if k5 is None or k10 is None or k15 is None: continue
                d1s.append((cl[k0] / op[k0] - 1) * 100)
                d5s.append((cl[k5] / op[k0] - 1) * 100 - c5 - COST_RT)
                d10s.append((cl[k10] / op[k0] - 1) * 100 - c10 - COST_RT)
                d15s.append((cl[k15] / op[k0] - 1) * 100 - c15 - COST_RT)
                ks = [(cl[k] / op[k0] - 1) * 100 for k in range(k0, min(k0 + 15, len(cl)))]
                m15s.append(max(ks))
                st, ek = 0, min(k0 + 19, len(cl) - 1)
                for k in range(k0, min(k0 + 20, len(cl))):
                    if np.isfinite(ma10[k]) and cl[k] < ma10[k]:
                        st += 1
                        if st >= 2: ek = k; break
                    else: st = 0
                ce = csi.get(dts_c[ek], (0, 0))[1]
                cr = (ce / cb - 1) * 100 if cb > 0 and ce > 0 else 0.0
                m10_2ds.append((cl[ek] / op[k0] - 1) * 100 - cr - COST_RT)
            if len(d5s) < 3: continue
            recs.append({
                "tdt": dt, "buy_date": bdt, "yr": bdt[:4], "l3": l3, "is_picked": int(l3 in picked_l3s),
                "n_picked_day": len(picked_l3s), "d1": np.mean(d1s), "d5": np.mean(d5s), "d10": np.mean(d10s),
                "d15": np.mean(d15s), "m15": np.mean(m15s), "ma10_2d": np.mean(m10_2ds),
            })
    df = pd.DataFrame(recs)
    # Within-day rank among all 12 OAI segments on every OAI active day (strict resonance comparison!)
    df["rk_d10"] = df.groupby("tdt")["d10"].rank(ascending=False)
    df["rk_ma10"] = df.groupby("tdt")["ma10_2d"].rank(ascending=False)
    df.to_parquet(OUT / "rd090_subsector_panel.parquet", index=False)

    print(f"=== 1. 海外AI算力与光模块 12 L3 SUBSECTOR HIERARCHY (OAI Active Days={len(oai_dts)}) ===")
    s_rows = []
    for l3, g in df.groupby("l3"):
        gp = g[g["is_picked"] == 1]
        s_rows.append((
            l3, len(gp), g["d5"].mean(), g["d10"].mean(), g["ma10_2d"].mean(),
            g[g.yr == "2025"]["ma10_2d"].mean(), g[g.yr == "2026"]["ma10_2d"].mean(),
            (g["rk_ma10"] <= 3).mean() * 100, (g["rk_ma10"] >= 10).mean() * 100,
            gp["ma10_2d"].mean() if len(gp) else np.nan,
        ))
    stbl = pd.DataFrame(s_rows, columns=["L3", "V3_pick", "All_D5", "All_D10", "MA10_2d", "25_MA10", "26_MA10", "Top3%", "Bot3%", "Picked_MA10"]).sort_values("MA10_2d", ascending=False)
    print(stbl.to_string(index=False, float_format=lambda x: f"{x:+5.2f}"))

    # 2) US Overnight Lead-Lag strictly PIT (US close on trade_date == CST buy_date 05:00!)
    us = pl.scan_parquet(DATA / "us_price_db/all_daily.parquet").filter(
        (pl.col("ticker").is_in(US_TKS)) & (pl.col("date").cast(pl.String) >= "2024-12-01")
    ).select(["ticker", "date", "close"]).collect().to_pandas()
    us["dt"] = us["date"].astype(str).str[:10]
    u_piv = us.pivot(index="dt", columns="ticker", values="close").sort_index()
    u_r1 = u_piv.pct_change() * 100.0
    u_r5 = u_piv.pct_change(5) * 100.0
    u_opt = u_r1[["COHR", "LITE"]].mean(axis=1)
    u_ai = u_r1[["NVDA", "AVGO", "TSM"]].mean(axis=1)
    u_vrt = u_r1["VRT"]
    # Merge strictly by tdt (since US close on tdt finishes at buy_date 05:00 CST before 09:25!)
    us_f = pd.DataFrame({"tdt": u_r1.index, "us_ai_1d": u_ai.values, "us_opt_1d": u_opt.values, "us_vrt_1d": u_vrt.values, "us_ai_5d": u_r5[["NVDA", "AVGO", "COHR", "LITE"]].mean(axis=1).values})
    m = df[df["is_picked"] == 1].merge(us_f, on="tdt", how="left")
    print("\n=== 2. US OVERNIGHT LEAD-LAG ON PICKED OAI WAVES (STRICT PIT 05:00 CST) ===")
    for nm, cond in [
        ("US AI 1d >= +3% (Overnight Surge)", m["us_ai_1d"] >= 3.0),
        ("US AI 1d in [0%, +3%) (Healthy Up)", (m["us_ai_1d"] >= 0.0) & (m["us_ai_1d"] < 3.0)),
        ("US AI 1d < 0% (Overnight Pullback)", m["us_ai_1d"] < 0.0),
        ("US Optical (COHR/LITE) 1d >= +3%", m["us_opt_1d"] >= 3.0),
        ("US AI 5d >= +5% (Strong US Trend)", m["us_ai_5d"] >= 5.0),
        ("US AI 5d < 0% (Weak US Trend)", m["us_ai_5d"] < 0.0),
    ]:
        s = m[cond]
        if len(s) < 5: continue
        d5, t5 = clustered_t(s, "d5"); m10, tm = clustered_t(s, "ma10_2d")
        print(f"  {nm:38s} | n={len(s):3d} | D1={s.d1.mean():+5.2f}% | D5={d5:+5.2f}%(t={t5:+4.2f}) | MA10_2d={m10:+5.2f}%(t={tm:+4.2f}, 25:{s[s.yr=='2025'].ma10_2d.mean():+5.2f} 26:{s[s.yr=='2026'].ma10_2d.mean():+5.2f})")


if __name__ == "__main__":
    main()

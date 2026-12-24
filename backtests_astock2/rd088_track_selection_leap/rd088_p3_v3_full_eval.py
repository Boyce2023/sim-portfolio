#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD088 Part 3: Full 452-Day Head-to-Head Evaluation of Stage-1 (V1 vs V2 vs V3) + V4 S/A/B Strict OOS."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD087 = ROOT / "sim-portfolio/backtests_astock2/rd087_v2_native_s_tier"
RD088 = Path(__file__).resolve().parent
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"
for _p in (RD086, RD087, PROD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import COST_RT, POOLS_1215, POOLS_LIVE, SSOT_PQ, clustered_t, limit_up_thresh, load_csi300, load_daily_bars
from rd086_p3_final_e2e_eval import load_caches, load_id_map
import anti_corr_radar as acr


def load_v3_cache() -> dict[str, dict]:
    out = {}
    p = RD088 / "rd088_v3_ai_cache.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            try:
                r = json.loads(ln)
                if r.get("trade_date") and r.get("parsed"): out[r["trade_date"]] = r
            except Exception: pass
    return out


def fmt(sub: pd.DataFrame, lbl: str) -> str:
    if len(sub) == 0:
        return f"  {lbl:42s} | n=  0"
    d1, _ = clustered_t(sub, "d1")
    d5, t5 = clustered_t(sub, "d5")
    d10, _ = clustered_t(sub, "d10")
    eu, teu = clustered_t(sub, "ex_uni") if "ex_uni" in sub.columns else (np.nan, np.nan)
    y25 = sub[sub["yr"] == "2025"]["d5"].mean()
    y26 = sub[sub["yr"] == "2026"]["d5"].mean()
    qp = int((sub.groupby("qtr")["d5"].mean() > 0).sum())
    qt = int(sub["qtr"].nunique())
    w5 = (sub["d5"] > 0).mean() * 100
    m15, dd15 = sub["max15"].mean(), sub["dd15"].mean()
    lt5 = (sub["max15"] < 5).mean() * 100
    gt10 = (sub["max15"] >= 10).mean() * 100
    eu_s = f"超217={eu:+5.2f}%(t={teu:+4.2f})" if np.isfinite(eu) else ""
    return (
        f"  {lbl:42s} | n={len(sub):3d} | D1={d1:+5.2f}% | D5={d5:+5.2f}%(t={t5:+5.2f}) | D10={d10:+5.2f}% | "
        f"{eu_s} | w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/{qt} | m15={m15:+5.2f}%(<5:{lt5:4.1f}%,>10:{gt10:4.1f}%) dd={dd15:+5.2f}%"
    )


def score_v4(m: pd.DataFrame) -> pd.DataFrame:
    d = m.copy()
    p_vr = np.where(d["rel_vr"] < 1.8, 1, np.where(d["rel_vr"] >= 2.6, -2, 0))
    p_std = np.where(d["t0_std"] >= 4.0, 1, np.where(d["t0_std"] < 3.2, -1, 0))
    p_clx = np.where((d["lu_cnt"] >= 4) | (d["t0_mean"] >= 6.5), -1, np.where((d["t0_mean"] <= 4.0) & (d["lu_cnt"] <= 2), 1, 0))
    p_opp = np.where((d["w_sharp"] == 1) | (d["og_spark_z"] >= 1.5) | (d["bw_a_cnt"] >= 2), -1,
                     np.where((d["w_sharp"] == 0) & (d["og_spark_z"] < 1.0) & (d["bw_a_cnt"] == 0), 1, 0))
    p_crowd = np.where((d["amt_sh"].fillna(0) >= 2.5) | (d["lasa_pct"].fillna(0) >= 15.0), -1,
                       np.where((d["amt_sh"].fillna(0) < 2.0) & (d["lasa_pct"].fillna(0) == 0) & (d["rz_bps"].fillna(0) > 0), 1, 0))
    p_auc = np.where((d["ex_top1_ex"] >= 3.0) | (d["std_gap"] < 1.3), -1,
                     np.where((d["std_gap"] >= 1.5) & (d["mcap_minus_eq"] <= 0.10), 1, 0))
    d["m3_eod"] = p_vr + p_std + p_clx + p_opp
    d["v4_sc"] = d["m3_eod"] + p_crowd + p_auc
    return d


def build_v3_features(v3_c: dict, panel: pd.DataFrame) -> pd.DataFrame:
    l3_map = load_id_map(POOLS_LIVE)
    ssot = pd.read_parquet(SSOT_PQ)
    ssot = ssot[ssot["has_zsxq"] == True].sort_values("trade_date")
    buy_map = {str(r.trade_date)[:10]: str(r.buy_date)[:10] for r in ssot.itertuples(index=False)}
    mkt_map = {str(r.trade_date)[:10]: float(r.mkt_t1_gap) for r in ssot.itertuples(index=False)}
    dates = sorted(d for d in buy_map if d in v3_c)

    acr.L3_POOLS_JSON = POOLS_LIVE
    mats = acr.load_daily_matrices(start_date="2024-11-15")
    all_codes = sorted({c for v in l3_map.values() for c in v["codes"]})
    csi = load_csi300()
    bars_df, all_dts = load_daily_bars(all_codes)
    dt_idx = {d: i for i, d in enumerate(all_dts)}
    by_code = {
        c: {r.dt: (float(r.aopen), float(r.aclose), float(r.volume), float(r.mcap or 0)) for r in g.itertuples(index=False)}
        for c, g in bars_df.groupby("code")
    }
    uni_d5 = panel.groupby("bdt")["d5"].mean().to_dict()

    led, recs = [], []
    for dt in dates:
        bdt, mg = buy_map[dt], mkt_map[dt]
        bulls = v3_c[dt]["parsed"]["bullish_tracks"]
        nid = bulls[0]
        if nid not in l3_map: continue
        info = l3_map[nid]
        ti, bi = dt_idx.get(dt), dt_idx.get(bdt)
        if ti is None or bi is None: continue
        dt5, dt10 = all_dts[min(bi + 4, len(all_dts) - 1)], all_dts[min(bi + 9, len(all_dts) - 1)]
        cb, c5, c10 = csi.get(bdt, (0, 0)), csi.get(dt5, (0, 0)), csi.get(dt10, (0, 0))
        cd1 = (cb[1] / cb[0] - 1) * 100 if cb[0] > 0 else 0.0
        cd5 = (c5[1] / cb[0] - 1) * 100 if cb[0] > 0 and c5[1] > 0 else 0.0
        cd10 = (c10[1] / cb[0] - 1) * 100 if cb[0] > 0 and c10[1] > 0 else 0.0
        gs, mcs, t0rs, d1s, d5s, d10s, m15s, dd15s = [], [], [], [], [], [], [], []
        lu_cnt = 0
        for c in info["codes"]:
            cm = by_code.get(c, {})
            pb, bb = cm.get(dt), cm.get(bdt)
            if not pb or not bb or pb[1] <= 0 or bb[0] <= 0 or bb[2] <= 0: continue
            g = (bb[0] / pb[1] - 1) * 100; th = limit_up_thresh(c)
            gs.append(g); mcs.append(max(pb[3], 0.0))
            if ti > 0:
                ppb = cm.get(all_dts[ti - 1])
                if ppb and ppb[1] > 0:
                    r0 = (pb[1] / ppb[1] - 1) * 100; t0rs.append(r0)
                    if r0 >= th: lu_cnt += 1
            if g < th:
                d1s.append((bb[1] / bb[0] - 1) * 100)
                b5, b10 = cm.get(dt5), cm.get(dt10)
                if b5 and b5[1] > 0: d5s.append((b5[1] / bb[0] - 1) * 100)
                if b10 and b10[1] > 0: d10s.append((b10[1] / bb[0] - 1) * 100)
                ks = [(cm[all_dts[bi + k]][1] / bb[0] - 1) * 100 for k in range(min(15, len(all_dts) - bi)) if all_dts[bi + k] in cm and cm[all_dts[bi + k]][1] > 0]
                if ks: m15s.append(max(ks)); dd15s.append(min(ks))
        if len(gs) < 4 or not d5s:
            led.append({"trade_date": dt, "bullish": [{"l3": info["l3"], "l1": info["l1"]}]})
            continue
        ga, ma = np.array(gs), np.array(mcs)
        mu = float(ga.mean())
        mc_g = float(np.sum(ga * ma) / ma.sum()) if ma.sum() > 0 else mu
        rad = acr.compute_eod_radar(mats, dt, info["l3"], info["l1"], ledger_rows=led)
        d5_v = float(np.mean(d5s)) - cd5 - COST_RT
        recs.append({
            "trade_date": dt, "buy_date": bdt, "yr": bdt[:4], "qtr": f"{bdt[:4]}Q{(int(bdt[5:7])-1)//3+1}",
            "l3": info["l3"], "rel_vr": float(rad["rel_vr"]), "t0_std": float(np.std(t0rs, ddof=0)) if t0rs else 0.0,
            "t0_mean": float(np.mean(t0rs)) if t0rs else 0.0, "lu_cnt": lu_cnt,
            "w_sharp": int(rad["w_sharp"]), "og_spark_z": float(rad["og_spark_z"]), "bw_a_cnt": int(rad["bw_a_cnt"]),
            "t1_ex": mu - mg, "ex_top1_ex": float(np.sort(ga)[:-1].mean()) - mg,
            "std_gap": float(ga.std(ddof=0)), "mcap_minus_eq": mc_g - mu,
            "d1": float(np.mean(d1s)) - cd1 - COST_RT, "d5": d5_v, "d10": float(np.mean(d10s)) - cd10 - COST_RT,
            "ex_uni": d5_v - uni_d5.get(bdt, np.nan), "max15": float(np.mean(m15s)), "dd15": float(np.mean(dd15s)),
        })
        led.append({"trade_date": dt, "bullish": [{"l3": l3_map[x]["l3"], "l1": l3_map[x]["l1"]} for x in bulls[:2] if x in l3_map]})
    df3 = pd.DataFrame(recs).merge(panel[["tdt", "l3", "lasa_pct", "rz_bps", "amt_sh", "us_r5", "ir_10d"]], left_on=["trade_date", "l3"], right_on=["tdt", "l3"], how="left")
    df3 = score_v4(df3)
    df3.to_parquet(RD088 / "rd088_v3_452d_features.parquet", index=False)
    return df3


def main() -> None:
    panel = pd.read_parquet(RD088 / "rd088_217track_2y_panel.parquet")
    uni_d5 = panel.groupby("bdt")["d5"].mean().to_dict()
    v3_c = load_v3_cache()
    df3 = build_v3_features(v3_c, panel)
    df2 = pd.read_parquet(RD087 / "rd087_v2_452d_features.parquet").merge(
        panel[["tdt", "l3", "lasa_pct", "rz_bps", "amt_sh", "us_r5", "ir_10d"]], left_on=["trade_date", "l3"], right_on=["tdt", "l3"], how="left"
    )
    df2["ex_uni"] = df2["d5"] - df2["buy_date"].map(uni_d5)
    df2 = score_v4(df2)

    print(f"=== RD088 FINAL HEAD-TO-HEAD: STAGE-1 TRACK SELECTION (V2 vs V3, LIVE 217 POOLS) ===")
    print(fmt(df2, "V2 ALL #1 (Overnight V2)"))
    print(fmt(df3, "V3 ALL #1 (De-Climax+Lasa/RZ/US/IR)"))
    print(f"  Climax rate (rel_vr>=3.0): V2={(df2['rel_vr']>=3.0).mean()*100:.1f}% vs V3={(df3['rel_vr']>=3.0).mean()*100:.1f}%")
    print(f"  Crowded amt_sh>=3% rate  : V2={(df2['amt_sh']>=3.0).mean()*100:.1f}% vs V3={(df3['amt_sh']>=3.0).mean()*100:.1f}%")
    print(f"  High Lasa>=15% rate      : V2={(df2['lasa_pct']>=15.0).mean()*100:.1f}% vs V3={(df3['lasa_pct']>=15.0).mean()*100:.1f}%")
    m_pair = df2[["trade_date", "buy_date", "yr", "l3", "d5", "d10", "max15"]].merge(
        df3[["trade_date", "l3", "d5", "d10", "max15"]], on="trade_date", suffixes=("_2", "_3")
    )
    m_pair["diff5"] = m_pair["d5_3"] - m_pair["d5_2"]
    m_pair["diff10"] = m_pair["d10_3"] - m_pair["d10_2"]
    d5m, t5m = clustered_t(m_pair, "diff5")
    d10m, t10m = clustered_t(m_pair, "diff10")
    print(f"  PAIRED V3-V2 (n={len(m_pair)}, chg={(m_pair['l3_2']!=m_pair['l3_3']).mean()*100:.1f}%): D5={d5m:+.2f}%(t={t5m:+.2f}) D10={d10m:+.2f}%(t={t10m:+.2f}) | 25={m_pair[m_pair['yr']=='2025']['diff5'].mean():+.2f}% 26={m_pair[m_pair['yr']=='2026']['diff5'].mean():+.2f}%")

    print("\n=== END-TO-END: V2 + V4_S vs V3 + V4_S (SAME V4 SCORECARD) ===")
    for tag, d in (("V2", df2), ("V3", df3)):
        print(f"  -- {tag} --")
        print(fmt(d[d["v4_sc"] >= 3], f"{tag} -> V4 [S+ >= +3]"))
        print(fmt(d[d["v4_sc"] >= 2], f"{tag} -> V4 [S  >= +2]"))
        print(fmt(d[(d["v4_sc"] >= 1) & (d["v4_sc"] < 2)], f"{tag} -> V4 [A  == +1]"))
        print(fmt(d[d["v4_sc"] < 1], f"{tag} -> V4 [B  <  +1 Skip]"))


if __name__ == "__main__":
    main()

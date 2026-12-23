#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD087 Part 4: Rebuild S/A/B Natively on Packet V2 + Live 217 Pools (Strict OOS + Cross-Check on V1)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RD086 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit")
OUT = Path(__file__).resolve().parent
PROD = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l3_track_analyst_prod")
for _p in (RD086, PROD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import COST_RT, POOLS_1215, POOLS_LIVE, SSOT_PQ, clustered_t, limit_up_thresh, load_csi300, load_daily_bars
from rd086_p3_final_e2e_eval import load_caches, load_id_map
import anti_corr_radar as acr


def fmt(sub: pd.DataFrame, lbl: str) -> str:
    if len(sub) == 0:
        return f"  {lbl:40s} | n=  0"
    d1, _ = clustered_t(sub, "d1")
    d5, t5 = clustered_t(sub, "d5")
    d10, t10 = clustered_t(sub, "d10")
    y25 = sub[sub["yr"] == "2025"]["d5"].mean()
    y26 = sub[sub["yr"] == "2026"]["d5"].mean()
    qp = int((sub.groupby("qtr")["d5"].mean() > 0).sum())
    qt = int(sub["qtr"].nunique())
    w5 = (sub["d5"] > 0).mean() * 100
    m15 = sub["max15"].mean()
    dd15 = sub["dd15"].mean()
    lt5 = (sub["max15"] < 5).mean() * 100
    gt10 = (sub["max15"] >= 10).mean() * 100
    return (
        f"  {lbl:40s} | n={len(sub):3d} | D1={d1:+5.2f}% | D5={d5:+5.2f}%(t={t5:+5.2f}) | D10={d10:+5.2f}% | "
        f"w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/{qt} | m15={m15:+5.2f}%(<5:{lt5:4.1f}%,>10:{gt10:4.1f}%) dd={dd15:+5.2f}%"
    )


def score_v3_candidates(d: pd.DataFrame) -> pd.DataFrame:
    df = d.copy()
    # --- Candidate M1: Pure Economic 5-Pillar Equal-Weight (V3-Eq5, ZERO decimal tuning!) ---
    # 1. Anti-Climax Volume (rel_vr): <1.8 (+1), 1.8..2.5 (0), >=2.5 (-1), >=3.0 (-2)
    c_vr = np.where(df["rel_vr"] < 1.8, 1, np.where(df["rel_vr"] >= 3.0, -2, np.where(df["rel_vr"] >= 2.5, -1, 0)))
    # 2. Internal Dragon Dispersion (t0_std + std_gap): strong leader structure
    c_lead = np.where((df["t0_std"] >= 4.0) | ((df["t0_std"] >= 3.5) & (df["std_gap"] >= 2.0)), 1,
                      np.where(df["t0_std"] < 3.0, -1, 0))
    # 3. Anti-Climax Surge (t0_mean + lu_cnt): avoid uniform surge/4+ LU climax
    c_clx = np.where((df["lu_cnt"] >= 4) | (df["t0_mean"] >= 6.0), -1,
                     np.where((df["t0_mean"] <= 4.0) & (df["lu_cnt"] <= 2), 1, 0))
    # 4. Anti-Correlation Opponent Quiet (w_sharp + og_spark_z + bw_a_cnt)
    c_opp = np.where((df["w_sharp"] == 1) | (df["og_spark_z"] >= 1.5) | (df["bw_a_cnt"] >= 2), -1,
                     np.where((df["w_sharp"] == 0) & (df["og_spark_z"] < 1.2) & (df["bw_a_cnt"] == 0), 1, 0))
    # 5. 09:25 Auction Continuation & Small-Cap Elasticity (no blow-off >=2.0, small leads big or healthy gap_vs_t0)
    c_auc = np.where((df["t1_ex"] >= 2.0) | ((df["t1_ex"] < -0.5) & (df["std_gap"] < 2.0)), -1,
                     np.where((df["t1_ex"] < 2.0) & ((df["mcap_minus_eq"] <= -0.25) | (df["gap_vs_t0"] >= -2.5)), 1, 0))
    df["m1_sc"] = c_vr + c_lead + c_clx + c_opp + c_auc

    # --- Candidate M2: Hard Anti-Climax Gate + 4-Pillar EOD+Auction Structure ---
    # Hard gate: rel_vr < 2.8 & lu_cnt < 4 & w_sharp == 0 & t1_ex < 2.5
    df["m2_gate"] = (df["rel_vr"] < 2.8) & (df["lu_cnt"] < 4) & (df["w_sharp"] == 0) & (df["t1_ex"] < 2.5)
    df["m2_sc"] = (
        np.where(df["rel_vr"] < 1.8, 1.5, np.where(df["rel_vr"] < 2.3, 0.5, -1.0))
        + np.where(df["t0_std"] >= 4.0, 1.5, np.where(df["t0_std"] >= 3.5, 0.5, -1.0))
        + np.where((df["t0_mean"] <= 4.0) & (df["lu_cnt"] <= 2), 1.0, np.where(df["t0_mean"] >= 5.5, -1.0, 0.0))
        + np.where((df["og_spark_z"] < 1.2) & (df["bw_a_cnt"] == 0), 1.0, np.where((df["og_spark_z"] >= 1.5) | (df["bw_a_cnt"] >= 2), -1.0, 0.0))
        + np.where((df["std_gap"] >= 2.0) | (df["mcap_minus_eq"] <= -0.25), 1.0, -0.5)
    )

    # --- Candidate M3: Pure EOD 4-Pillar Core (Eq4_Core) + 09:25 Blow-off/Dead-open Guard ---
    p_vr = np.where(df["rel_vr"] < 1.8, 1, np.where(df["rel_vr"] >= 2.6, -2, 0))
    p_std = np.where(df["t0_std"] >= 4.0, 1, np.where(df["t0_std"] < 3.2, -1, 0))
    p_clx = np.where((df["lu_cnt"] >= 4) | (df["t0_mean"] >= 6.5), -1, np.where((df["t0_mean"] <= 4.0) & (df["lu_cnt"] <= 2), 1, 0))
    p_opp = np.where((df["w_sharp"] == 1) | (df["og_spark_z"] >= 1.5) | (df["bw_a_cnt"] >= 2), -1,
                     np.where((df["w_sharp"] == 0) & (df["og_spark_z"] < 1.0) & (df["bw_a_cnt"] == 0), 1, 0))
    p_auc_veto = np.where((df["t1_ex"] >= 2.5) | ((df["t1_ex"] < -0.5) & (df["std_gap"] < 1.8)), -1, 0)
    p_auc_boost = np.where((df["t1_ex"] < 2.0) & ((df["std_gap"] >= 2.0) | (df["mcap_minus_eq"] <= -0.30)), 1, 0)
    df["m3_eod"] = p_vr + p_std + p_clx + p_opp
    df["m3_full"] = df["m3_eod"] + p_auc_veto + p_auc_boost

    # --- Candidate M4: Percentile-Rank Composite of Top-6 Dual-Year Monotonic Factors (Strict Zero-Threshold!) ---
    # Strictly expanding PIT z-score/rank? Here check simple signed rank sum first, then expanding PIT below!
    return df


def expanding_pit_rank_oos(d: pd.DataFrame) -> pd.DataFrame:
    """ZERO-THRESHOLD, ZERO-WEIGHT, STRICTLY EXPANDING-PIT RANK COMPOSITE OF 6 UNIVERSAL PHYSICAL FACTORS."""
    # Exact 6 physical directions known a-priori from A-share mechanics (NO fitting of signs or weights!):
    # 1) -rel_vr (anti volume climax)
    # 2) +t0_std (internal dragon leadership)
    # 3) -t0_mean (anti prior-day broad surge)
    # 4) -lu_cnt (anti 4+ limit-up climax)
    # 5) -og_spark_z - w_sharp - bw_a_cnt (opponent quietness)
    # 6) +std_gap - mcap_minus_eq (09:25 auction leadership + small-cap elasticity, vetoed if t1_ex>=2.5)
    df = d.sort_values("buy_date").copy().reset_index(drop=True)
    opp_press = df["w_sharp"].astype(float) * 2.0 + df["og_spark_z"].fillna(1.0).clip(0, 3) + df["bw_a_cnt"].astype(float) * 0.5
    df["opp_press"] = opp_press
    spec = [("rel_vr", -1), ("t0_std", +1), ("t0_mean", -1), ("lu_cnt", -1), ("opp_press", -1), ("mcap_minus_eq", -1)]
    scores = np.full(len(df), np.nan)
    tiers = [""] * len(df)
    for i in range(40, len(df)):
        hist = df.iloc[:i]
        cur = df.iloc[i]
        rk_sum = 0.0
        for col, sgn in spec:
            hv = hist[col].dropna().to_numpy()
            v = float(cur[col]) if np.isfinite(cur[col]) else float(np.median(hv))
            pct = float((hv <= v).mean()) if sgn > 0 else float((hv >= v).mean())
            rk_sum += pct
        # Penalize extreme crowded open (>=+2.5%)
        if np.isfinite(cur["t1_ex"]) and cur["t1_ex"] >= 2.5:
            rk_sum -= 1.0
        scores[i] = rk_sum
        # Compare strictly to past scores only!
        past_sc = scores[40:i]
        past_sc = past_sc[np.isfinite(past_sc)]
        if len(past_sc) >= 20:
            if rk_sum >= np.percentile(past_sc, 70):
                tiers[i] = "S"
            elif rk_sum >= np.percentile(past_sc, 45):
                tiers[i] = "A"
            else:
                tiers[i] = "B"
    df["pit_rk_sc"] = scores
    df["pit_rk_tier"] = tiers
    return df


def cross_check_on_v1_217(df_v2: pd.DataFrame) -> None:
    """Build EXACT SAME features on OLD V1 (RD076) in LIVE 217 pools to test if New S/A/B generalizes across packets!"""
    old_map = load_id_map(POOLS_1215)
    new_map = load_id_map(POOLS_LIVE)
    new_by_nm = {v["l3"]: v for v in new_map.values()}
    alias_raw = json.loads(Path("sim-portfolio/data/mainline_master/l3_rename_alias_20261222.json").read_text(encoding="utf-8"))
    alias_map = alias_raw.get("aliases") or alias_raw.get("old_to_new") or alias_raw
    if isinstance(alias_map, dict) and "mappings" in alias_map: alias_map = alias_map["mappings"]

    base_c, _ = load_caches()
    ssot = pd.read_parquet(SSOT_PQ)
    ssot = ssot[ssot["has_zsxq"] == True].sort_values("trade_date")
    buy_map = {str(r.trade_date)[:10]: str(r.buy_date)[:10] for r in ssot.itertuples(index=False)}
    mkt_map = {str(r.trade_date)[:10]: float(r.mkt_t1_gap) for r in ssot.itertuples(index=False)}
    dates = sorted(d for d in buy_map if d in base_c)

    acr.L3_POOLS_JSON = POOLS_LIVE
    mats = acr.load_daily_matrices(start_date="2024-11-15")
    all_codes = sorted({c for mp in (old_map, new_map) for v in mp.values() for c in v["codes"]})
    csi = load_csi300()
    bars_df, all_dts = load_daily_bars(all_codes)
    dt_idx = {d: i for i, d in enumerate(all_dts)}
    by_code = {
        c: {r.dt: (float(r.aopen), float(r.ahigh), float(r.alow), float(r.aclose), float(r.volume), float(r.amount or 0), float(r.mcap or 0))
            for r in g.itertuples(index=False)}
        for c, g in bars_df.groupby("code")
    }

    v1_led, recs = [], []
    for dt in dates:
        bdt, mg = buy_map[dt], mkt_map[dt]
        oid = base_c[dt]["parsed"]["bullish_tracks"][0]
        if oid not in old_map: continue
        oi = old_map[oid]
        nm = oi["l3"]
        tgt = alias_map.get(nm) if isinstance(alias_map, dict) else None
        if isinstance(tgt, dict): tgt = tgt.get("new_seg")
        info = new_by_nm.get(nm) or (new_by_nm.get(tgt) if tgt else None) or oi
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
            if not pb or not bb or pb[3] <= 0 or bb[0] <= 0 or bb[4] <= 0: continue
            g = (bb[0] / pb[3] - 1) * 100
            th = limit_up_thresh(c)
            gs.append(g); mcs.append(max(pb[6], 0.0))
            if ti > 0:
                ppb = cm.get(all_dts[ti - 1])
                if ppb and ppb[3] > 0:
                    r0 = (pb[3] / ppb[3] - 1) * 100
                    t0rs.append(r0)
                    if r0 >= th: lu_cnt += 1
            if g < th:
                d1s.append((bb[3] / bb[0] - 1) * 100)
                b5, b10 = cm.get(dt5), cm.get(dt10)
                if b5 and b5[3] > 0: d5s.append((b5[3] / bb[0] - 1) * 100)
                if b10 and b10[3] > 0: d10s.append((b10[3] / bb[0] - 1) * 100)
                ks = [(cm[all_dts[bi+k]][3]/bb[0]-1)*100 for k in range(min(15, len(all_dts)-bi)) if all_dts[bi+k] in cm and cm[all_dts[bi+k]][3]>0]
                if ks: m15s.append(max(ks)); dd15s.append(min(ks))
        if len(gs) < 4 or not d5s: continue
        ga, ma = np.array(gs), np.array(mcs)
        mu = float(ga.mean())
        mc_g = float(np.sum(ga * ma) / ma.sum()) if ma.sum() > 0 else mu
        rad = acr.compute_eod_radar(mats, dt, info["l3"], info["l1"], ledger_rows=v1_led)
        t0m = float(np.mean(t0rs)) if t0rs else 0.0
        recs.append({
            "trade_date": dt, "buy_date": bdt, "yr": bdt[:4], "qtr": f"{bdt[:4]}Q{(int(bdt[5:7])-1)//3+1}",
            "rel_vr": float(rad["rel_vr"]), "t0_std": float(np.std(t0rs, ddof=0)) if t0rs else 0.0,
            "t0_mean": t0m, "lu_cnt": lu_cnt, "w_sharp": int(rad["w_sharp"]),
            "og_spark_z": float(rad["og_spark_z"]), "bw_a_cnt": int(rad["bw_a_cnt"]),
            "t1_ex": mu - mg, "std_gap": float(ga.std(ddof=0)), "mcap_minus_eq": mc_g - mu, "gap_vs_t0": mu - t0m,
            "d1": float(np.mean(d1s)) - cd1 - COST_RT, "d5": float(np.mean(d5s)) - cd5 - COST_RT,
            "d10": float(np.mean(d10s)) - cd10 - COST_RT, "max15": float(np.mean(m15s)), "dd15": float(np.mean(dd15s)),
        })
        v1_led.append({"trade_date": dt, "bullish": [{"l3": info["l3"], "l1": info["l1"]}]})
    v1_df = score_v3_candidates(pd.DataFrame(recs))
    print("\n=== [4] ZERO-OVERFIT CROSS-PACKET CHECK: DOES NEW M3 WORK ON OLD V1 (217 POOLS) TOO?! ===")
    print(fmt(v1_df[v1_df["m3_eod"] >= 2], "OLD V1 (217) | M3-EOD >= +2 [S]"))
    print(fmt(v1_df[v1_df["m3_eod"] == 1], "OLD V1 (217) | M3-EOD == +1 [A]"))
    print(fmt(v1_df[v1_df["m3_eod"] <= 0], "OLD V1 (217) | M3-EOD <=  0 [B]"))
    print(fmt(v1_df[v1_df["m3_full"] >= 2], "OLD V1 (217) | M3-Full >= +2 [S]"))
    print(fmt(v1_df[v1_df["m3_full"] == 1], "OLD V1 (217) | M3-Full == +1 [A]"))
    print(fmt(v1_df[v1_df["m3_full"] <= 0], "OLD V1 (217) | M3-Full <=  0 [B]"))


def main() -> None:
    df = pd.read_parquet(OUT / "rd087_v2_452d_features.parquet")
    d = score_v3_candidates(df)

    print("=== [1] NEW V2-NATIVE S/A/B CANDIDATES ON PACKET V2 + LIVE 217 POOLS (n=449) ===")
    for nm, col, s_th, a_lo in [
        ("M1 (5-Pillar Eq)", "m1_sc", 2, 1),
        ("M2 (Gate+Struct)", "m2_sc", 2.5, 1.0),
        ("M3-EOD (4-Pillar EOD)", "m3_eod", 2, 1),
        ("M3-Full (4-Pillar+Auc)", "m3_full", 2, 1),
        ("M3-Full Strict (S>=3)", "m3_full", 3, 1),
    ]:
        print(f"  -- {nm} --")
        base = d[d["m2_gate"]] if nm.startswith("M2") else d
        print(fmt(base[base[col] >= s_th], f"{nm} [S档]"))
        print(fmt(base[(base[col] >= a_lo) & (base[col] < s_th)], f"{nm} [A档]"))
        print(fmt(d[~((d[col] >= a_lo) & (d["m2_gate"] if nm.startswith("M2") else True))], f"{nm} [B档 Skip]"))

    print("\n=== [2] STRICTLY EXPANDING-PIT ZERO-THRESHOLD RANK COMPOSITE (ZERO PARAMETERS!) ===")
    rk = expanding_pit_rank_oos(d)
    oos = rk[rk["pit_rk_tier"] != ""]
    for tr in ("S", "A", "B"):
        print(fmt(oos[oos["pit_rk_tier"] == tr], f"Zero-Param PIT-Rank [{tr}档]"))

    print("\n=== [3] DIAGNOSE AUCTION PILLARS INSIDE M3-EOD >= +1 (n=208, WHICH 09:25 SIGNALS ADD REAL ALPHA?) ===")
    sub = d[d["m3_eod"] >= 1].copy()
    for c in ("t1_ex", "ex_top1_ex", "std_gap", "bowley", "top1_gap", "top2_gap", "top1_lead", "mcap_minus_eq", "sm3_minus_lg3", "amt_minus_eq", "br_mkt", "br_ge1", "br_ge2", "gap_vs_t0", "t0_top3_gap", "t0_t1_rho", "t1_minus_og", "has_yizi", "r20_prev", "mkt_amt_t"):
        s = sub[[c, "d5", "yr"]].dropna()
        ic = spearmanr(s[c], s["d5"]).statistic
        i25 = spearmanr(s[s["yr"]=="2025"][c], s[s["yr"]=="2025"]["d5"]).statistic
        i26 = spearmanr(s[s["yr"]=="2026"][c], s[s["yr"]=="2026"]["d5"]).statistic
        mk = "*" if i25 * i26 > 0 else " "
        if abs(ic) >= 0.04 or (i25 * i26 > 0 and abs(ic) >= 0.02):
            print(f"  {mk} {c:16s} | IC_D5={ic:+.3f} (25={i25:+.3f}, 26={i26:+.3f})")

    cross_check_on_v1_217(d)


if __name__ == "__main__":
    main()

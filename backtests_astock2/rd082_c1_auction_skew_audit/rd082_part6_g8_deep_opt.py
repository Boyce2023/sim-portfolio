#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD082 Part 6: Deep 45-feature PIT optimization of G8 keeping high sample count (n>=125) with strict 2025->2026 OOS."""
from __future__ import annotations
import json, sys
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import DAILY_PQ, SSOT_PQ, POOLS_JSON, load_csi300, load_pools, _limit_up_thresh

OUT_DIR = Path(__file__).resolve().parent


def load_l3_to_l1() -> dict[str, str]:
    raw = json.loads(POOLS_JSON.read_text(encoding="utf-8"))
    out = {}
    for l1, segs in raw.get("l1_segments", {}).items():
        for s in segs:
            nm = s.get("seg") or s.get("name")
            if nm:
                out[nm] = l1
    return out


def build_45feat_dataset() -> pd.DataFrame:
    base_m = pd.read_parquet(OUT_DIR / "rd082_microstructure_2y.parquet")
    ssot = pd.read_parquet(SSOT_PQ).sort_values("trade_date").reset_index(drop=True)
    pools = load_pools()
    l3_to_l1 = load_l3_to_l1()
    csi = load_csi300()

    # 1. Market-wide daily stats (breadth, CSI300 MA20, 5d return) from a_daily + csi300
    con = duckdb.connect(":memory:")
    mkt_df = con.execute(f"""
        WITH s AS (
            SELECT strftime(date,'%Y-%m-%d') AS dt, substr(ticker,1,6) AS c,
                   close/NULLIF(qfq_factor,0) AS ac
            FROM read_parquet('{DAILY_PQ}') WHERE date >= '2024-11-15' AND volume > 0
        ), r AS (
            SELECT dt, c, (ac / LAG(ac) OVER (PARTITION BY c ORDER BY dt) - 1.0)*100.0 AS ret
            FROM s
        )
        SELECT dt, AVG(CASE WHEN ret > 0 THEN 1.0 ELSE 0.0 END) AS mkt_up_ratio,
               SUM(CASE WHEN ret >= 9.5 THEN 1 ELSE 0 END) AS mkt_lu_cnt,
               AVG(ret) AS mkt_t0_ret
        FROM r WHERE ret IS NOT NULL GROUP BY dt ORDER BY dt
    """).df()
    mkt_map = mkt_df.set_index("dt").to_dict(orient="index")

    csi_dts = sorted(csi.keys())
    csi_cl = np.array([csi[d][1] for d in csi_dts], dtype=float)
    csi_feat = {}
    for i, d in enumerate(csi_dts):
        ma20 = csi_cl[max(0, i - 19): i + 1].mean()
        r5 = (csi_cl[i] / csi_cl[i - 5] - 1) * 100 if i >= 5 else 0.0
        r20 = (csi_cl[i] / csi_cl[i - 20] - 1) * 100 if i >= 20 else 0.0
        csi_feat[d] = {"csi_vs_ma20": (csi_cl[i] / ma20 - 1) * 100 if ma20 > 0 else 0.0, "csi_r5": r5, "csi_r20": r20}

    # 2. Load pool stock bars (OHLC + mcap) from 2024-09-20 for 60d track trajectory & T0 candle anatomy
    needed = sorted({c for nm in ssot["l3_name_1"].unique() for c in pools.get(nm, [])})
    c_in = ",".join(f"'{c}'" for c in needed)
    stk = con.execute(f"""
        SELECT strftime(date,'%Y-%m-%d') AS dt, substr(ticker,1,6) AS code,
               open/NULLIF(qfq_factor,0) AS ao, high/NULLIF(qfq_factor,0) AS ah,
               low/NULLIF(qfq_factor,0) AS al, close/NULLIF(qfq_factor,0) AS ac,
               volume, amount, close * oshare AS mcap
        FROM read_parquet('{DAILY_PQ}')
        WHERE date >= '2024-09-20' AND substr(ticker,1,6) IN ({c_in})
        ORDER BY code, dt
    """).df()
    return _assemble_rich(base_m, ssot, pools, l3_to_l1, mkt_map, csi_feat, stk)


def _assemble_rich(base_m, ssot, pools, l3_to_l1, mkt_map, csi_feat, stk) -> pd.DataFrame:
    all_dts = sorted(stk["dt"].unique())
    dt_idx = {d: i for i, d in enumerate(all_dts)}
    # Fast numpy dict per code: dt -> (ao, ah, al, ac, vol, amt, mcap)
    by_code = {
        c: {r.dt: (r.ao, r.ah, r.al, r.ac, r.volume, r.amount or 0.0, r.mcap or 0.0) for r in g.itertuples(index=False)}
        for c, g in stk.groupby("code")
    }
    # Precompute ssot streaks / top3 L1 resonance
    ssot = ssot.sort_values("trade_date").reset_index(drop=True)
    hist_l1, hist_l3 = [], []
    p1 = p3 = None
    k1 = k3 = 0
    s_extra = {}
    for r in ssot.itertuples(index=False):
        k1 = k1 + 1 if r.l1_name_1 == p1 else 1
        k3 = k3 + 1 if r.l3_name_1 == p3 else 1
        p1, p3 = r.l1_name_1, r.l3_name_1
        hist_l1.append(r.l1_name_1); hist_l3.append(r.l3_name_1)
        l1_2 = l3_to_l1.get(str(r.l3_name_2), "")
        l1_3 = l3_to_l1.get(str(r.l3_name_3), "")
        same_l1 = int(r.l1_name_1 == l1_2) + int(r.l1_name_1 == l1_3)
        s_extra[str(r.trade_date)[:10]] = {
            "l1_name": r.l1_name_1, "l1_streak": k1, "l3_streak": k3,
            "l1_cnt5": sum(x == r.l1_name_1 for x in hist_l1[-5:]),
            "l1_cnt10": sum(x == r.l1_name_1 for x in hist_l1[-10:]),
            "l3_cnt10": sum(x == r.l3_name_1 for x in hist_l3[-10:]),
            "same_l1_top3": same_l1, "t0_vr": float(r.t0_vr), "mk_vr": float(r.mk_vr),
            "og_ex": float(r.og_t1_gap - r.mkt_t1_gap),
            "t1_minus_og": float(r.t1_ex - (r.og_t1_gap - r.mkt_t1_gap)),
            "mkt_t1_gap": float(r.mkt_t1_gap),
        }

    extra_rows = []
    for r in base_m.itertuples(index=False):
        tdt, bdt = str(r.trade_date)[:10], str(r.buy_date)[:10]
        ti, bi = dt_idx.get(tdt), dt_idx.get(bdt)
        codes = pools.get(r.l3_name, [])
        if ti is None or bi is None or not codes:
            continue
        # Pool multi-day returns & 60d position up to tdt (100% PIT!)
        r5s, r10s, r20s, pos60s, ushd, cpos = [], [], [], [], [], []
        gap_mc = []
        d5 = all_dts[max(0, ti - 5)]
        d10 = all_dts[max(0, ti - 10)]
        d20 = all_dts[max(0, ti - 20)]
        w60 = all_dts[max(0, ti - 59): ti + 1]
        for c in codes:
            cm = by_code.get(c, {})
            pb, bb = cm.get(tdt), cm.get(bdt)
            if not pb or not bb or pb[3] <= 0 or bb[0] <= 0 or bb[4] <= 0:
                continue
            g = (bb[0] / pb[3] - 1.0) * 100.0
            gap_mc.append((g, pb[6]))
            if pb[1] > pb[2] and pb[3] > 0:
                ushd.append((pb[1] - max(pb[0], pb[3])) / pb[3] * 100.0)
                cpos.append((pb[3] - pb[2]) / (pb[1] - pb[2]))
            if d5 in cm and cm[d5][3] > 0: r5s.append((pb[3] / cm[d5][3] - 1.0) * 100.0)
            if d10 in cm and cm[d10][3] > 0: r10s.append((pb[3] / cm[d10][3] - 1.0) * 100.0)
            if d20 in cm and cm[d20][3] > 0: r20s.append((pb[3] / cm[d20][3] - 1.0) * 100.0)
            cls60 = [cm[d][3] for d in w60 if d in cm and cm[d][3] > 0]
            if len(cls60) >= 20 and max(cls60) > min(cls60):
                pos60s.append((pb[3] - min(cls60)) / (max(cls60) - min(cls60)))
        if len(gap_mc) < 4:
            continue
        gap_mc.sort(key=lambda x: x[0], reverse=True)
        arr = np.array([x[0] for x in gap_mc], dtype=float)
        mcs = np.array([x[1] for x in gap_mc], dtype=float)
        q90, q75, q50, q10 = np.percentile(arr, [90, 75, 50, 10])
        trim_std = float(arr[1:].std(ddof=0))
        ul_asym = float((q90 - q50) - (q50 - q10))
        max_vs_q75 = float(arr[0] - q75)
        g1_mcap_pct = float((mcs <= mcs[0]).mean()) if mcs.sum() > 0 else 0.5
        mm = mkt_map.get(tdt, {})
        cf = csi_feat.get(tdt, {})
        se = s_extra.get(tdt, {})
        extra_rows.append({
            "trade_date": tdt, **se,
            "track_r5_prev": float(np.mean(r5s)) if r5s else np.nan,
            "track_r10_prev": float(np.mean(r10s)) if r10s else np.nan,
            "track_r20_prev": float(np.mean(r20s)) if r20s else np.nan,
            "track_pos60": float(np.mean(pos60s)) if pos60s else np.nan,
            "t0_upper_shadow": float(np.mean(ushd)) if ushd else np.nan,
            "t0_close_pos": float(np.mean(cpos)) if cpos else np.nan,
            "trim_std": trim_std, "ul_asym": ul_asym, "max_vs_q75": max_vs_q75,
            "g1_mcap_pct": g1_mcap_pct,
            "mkt_up_ratio": float(mm.get("mkt_up_ratio", np.nan)),
            "mkt_lu_cnt": float(mm.get("mkt_lu_cnt", np.nan)),
            "mkt_t0_ret": float(mm.get("mkt_t0_ret", np.nan)),
            "csi_vs_ma20": float(cf.get("csi_vs_ma20", np.nan)),
            "csi_r5": float(cf.get("csi_r5", np.nan)),
            "csi_r20": float(cf.get("csi_r20", np.nan)),
        })
    edf = pd.DataFrame(extra_rows)
    out = base_m.merge(edf, on="trade_date", how="inner")
    out.to_parquet(OUT_DIR / "rd082_rich_45feat_2y.parquet", index=False)
    return out


def scan_oos_factors(df: pd.DataFrame, title: str, cols: list[str]) -> None:
    print(f"\n==================== {title} (n={len(df)}) ====================")
    print(f"{'因子':<18} {'IC_D5':>6} {'25IC':>6} {'26IC':>6} {'双年同向':>6} | {'Q1_D5':>6} {'Q2_D5':>6} {'Q3_D5':>6} {'Q3-Q1':>6} | {'Q1_DD':>6} {'Q3_DD':>6} | {'月胜':>5}")
    rows = []
    for c in cols:
        if c not in df.columns:
            continue
        s = df[[c, "d5", "dd15", "yr", "ym"]].dropna()
        if len(s) < 35 or s[c].nunique() < 3:
            continue
        ic = spearmanr(s[c], s["d5"]).statistic
        s25, s26 = s[s["yr"] == "2025"], s[s["yr"] == "2026"]
        ic25 = spearmanr(s25[c], s25["d5"]).statistic if len(s25) >= 15 and s25[c].nunique() >= 3 else np.nan
        ic26 = spearmanr(s26[c], s26["d5"]).statistic if len(s26) >= 15 and s26[c].nunique() >= 3 else np.nan
        same = (np.isfinite(ic25) and np.isfinite(ic26) and (ic25 * ic26 > 0) and abs(ic25) >= 0.04 and abs(ic26) >= 0.04)
        q = pd.qcut(s[c].rank(method="first"), 3, labels=["Q1", "Q2", "Q3"])
        g = s.groupby(q, observed=False)
        q1, q2, q3 = g["d5"].mean().loc["Q1"], g["d5"].mean().loc["Q2"], g["d5"].mean().loc["Q3"]
        dd1, dd3 = g["dd15"].mean().loc["Q1"], g["dd15"].mean().loc["Q3"]
        m_ok = m_tot = 0
        for _, mg in s.groupby("ym"):
            if len(mg) >= 4 and mg[c].nunique() >= 3:
                mic = spearmanr(mg[c], mg["d5"]).statistic
                if np.isfinite(mic):
                    m_tot += 1
                    if (mic > 0) == (ic > 0):
                        m_ok += 1
        rows.append((abs(ic), same, c, ic, ic25, ic26, q1, q2, q3, dd1, dd3, m_ok, m_tot))
    rows.sort(key=lambda x: (not x[1], -x[0]))
    for _, same, c, ic, ic25, ic26, q1, q2, q3, dd1, dd3, mok, mtot in rows:
        tag = "  YES" if same else "   no"
        print(f"{c:<18} {ic:+6.3f} {ic25:+6.3f} {ic26:+6.3f} {tag:>6} | {q1:+6.2f} {q2:+6.2f} {q3:+6.2f} {q3-q1:+6.2f} | {dd1:+6.2f} {dd3:+6.2f} | {mok:2d}/{mtot:<2d}")


def main() -> None:
    df = build_45feat_dataset()
    print(f"Built rd082_rich_45feat_2y.parquet: shape={df.shape}")
    cols = [
        "bowley", "t0_std", "mcap_minus_eq", "std_gap", "top1_pos_share", "hhi_pos", "lu_cnt", "lu_med_gap",
        "trim_std", "ul_asym", "max_vs_q75", "g1_mcap_pct", "top1_lead", "top1_z", "top23_ex", "tail_min",
        "track_r5_prev", "track_r10_prev", "track_r20_prev", "track_pos60", "t0_upper_shadow", "t0_close_pos",
        "t0_mean", "t0_vr", "mk_vr", "rel_vr", "mkt_t1_gap", "og_ex", "t1_minus_og",
        "mkt_up_ratio", "mkt_lu_cnt", "mkt_t0_ret", "csi_vs_ma20", "csi_r5", "csi_r20",
        "l1_streak", "l3_streak", "l1_cnt5", "l1_cnt10", "l3_cnt10", "same_l1_top3",
    ]
    c1 = df[df["c1_buy"]]
    g8 = c1[((c1["std_gap"] >= 2.0) | (c1["top1_pos_share"] >= 0.45)) & (c1["lu_cnt"] < 4)]
    scan_oos_factors(c1, "ALL 263 C1_BUY — 41-FACTOR 2025 vs 2026 OOS SCAN", cols)
    scan_oos_factors(g8, "INSIDE G8 (n=127) — 41-FACTOR 2025 vs 2026 OOS SCAN", cols)


if __name__ == "__main__":
    main()

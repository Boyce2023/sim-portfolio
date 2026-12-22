#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD082 Part 4: Bowley skew buckets, sensitivity robustness, 5m VWAP execution check, and 2026-12-22 live exact score."""
from __future__ import annotations
import sys, urllib.request
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/tools"))
from rd082_c1_mean_vs_median_2y import load_pools, _limit_up_thresh
from rd082_part3_confounders_and_upgrades_2y import eval_strategy

OUT_DIR = Path(__file__).resolve().parent


def check_5m_vwap_slippage(df: pd.DataFrame) -> None:
    """Measure real 09:30-09:35 5m VWAP minus open slippage on A7 vs A8 using local 5m parquet."""
    p5m = ROOT / "sim-portfolio/data/all_strategies_5m_complete_pit.parquet"
    p5m_w2 = ROOT / "sim-portfolio/data/wave2_astock2_5m_pit.parquet"
    src = p5m if p5m.exists() else p5m_w2
    if not src.exists():
        print("5m parquet not found, skip VWAP check")
        return
    con = duckdb.connect(":memory:")
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{src}')").fetchall()]
    print("5m source:", src.name, "cols:", cols[:10])
    # Quick open vs 09:35 bar close/vwap slippage on c1_buy days
    pools = load_pools()
    c1 = df[df["c1_buy"]].copy()
    c1["is_a7"] = (c1["std_gap"] >= 2.0) | (c1["top1_pos_share"] >= 0.45)
    # Match (date, code) for first 5m bar (09:35)
    tcol = next((c for c in cols if "time" in c.lower() or "dt" in c.lower()), None)
    ccol = next((c for c in cols if "code" in c.lower() or "ticker" in c.lower()), None)
    dcol = next((c for c in cols if c.lower() in ("date", "trade_date")), None)
    if not (tcol and ccol):
        print("Cannot map 5m cols:", cols)
        return
    sample_bar = con.execute(f"SELECT * FROM read_parquet('{src}') LIMIT 2").df()
    print("5m sample:", sample_bar.to_dict(orient="records")[:1])
    # Extract 09:35 bar open & vwap/close for buy_dates
    dts = sorted(c1["buy_date"].unique())
    dt_in = ",".join(f"'{d}'" for d in dts)
    if dcol:
        q = f"""
            SELECT CAST({dcol} AS VARCHAR)[:10] AS dt, substr(CAST({ccol} AS VARCHAR), 1, 6) AS code,
                   open, close, amount, volume
            FROM read_parquet('{src}')
            WHERE CAST({dcol} AS VARCHAR)[:10] IN ({dt_in})
              AND (CAST({tcol} AS VARCHAR) LIKE '%09:35%' OR CAST({tcol} AS VARCHAR) LIKE '%0935%')
        """
    else:
        q = f"""
            SELECT substr(CAST({tcol} AS VARCHAR), 1, 10) AS dt, substr(CAST({ccol} AS VARCHAR), 1, 6) AS code,
                   open, close, amount, volume
            FROM read_parquet('{src}')
            WHERE substr(CAST({tcol} AS VARCHAR), 1, 10) IN ({dt_in})
              AND (CAST({tcol} AS VARCHAR) LIKE '%09:35%' OR CAST({tcol} AS VARCHAR) LIKE '%0935%')
        """
    b5 = con.execute(q).df()
    if b5.empty:
        print("5m matched 0 rows")
        return
    # Compute open->5m_vwap (or 0.5*(open+close)) slippage per day
    b5["vwap"] = np.where((b5["volume"] > 0) & (b5["amount"] > 0), b5["amount"] / b5["volume"], (b5["open"] + b5["close"]) / 2.0)
    # Fix 100x lot vs share if vwap off by >20% from open
    bad = (b5["vwap"] / b5["open"] - 1.0).abs() > 0.15
    b5.loc[bad, "vwap"] = (b5.loc[bad, "open"] + b5.loc[bad, "close"]) / 2.0
    b5["slip"] = (b5["vwap"] / b5["open"] - 1.0) * 100.0
    lk = b5.set_index(["dt", "code"])["slip"].to_dict()
    slips_a7, slips_a8 = [], []
    for r in c1.itertuples(index=False):
        cs = pools.get(r.l3_name, [])
        vals = [lk[(r.buy_date, c)] for c in cs if (r.buy_date, c) in lk]
        if vals:
            (slips_a7 if r.is_a7 else slips_a8).append(float(np.mean(vals)))
    print(f"5m VWAP open->09:35 slippage | A7强结构(n={len(slips_a7)}): {np.mean(slips_a7):+.3f}% | A8弱结构(n={len(slips_a8)}): {np.mean(slips_a8):+.3f}% | diff={np.mean(slips_a7)-np.mean(slips_a8):+.3f}%")


def score_today_20261222() -> None:
    """Compute exact higher-order metrics for today 2026-12-22 生命科学上游 (14 stocks)."""
    codes = ["301047","688137","301080","688131","688690","688073","688758","688046","688026","688293","688796","688105","301093","688356"]
    qsyms = [("sh" if c.startswith("6") else "sz") + c for c in codes]
    raw = urllib.request.urlopen(urllib.request.Request("http://qt.gtimg.cn/q=" + ",".join(qsyms), headers={"User-Agent": "Mozilla/5.0"}), timeout=8).read().decode("gbk", errors="ignore")
    gaps, mcaps, nows, lu_gaps = [], [], [], []
    lu_set = {"301047", "688137", "301080", "688131"}
    for line in raw.strip().splitlines():
        p = line.split('="')[1].rstrip('";').split("~")
        c = p[2]
        prev, opn, now, mc = float(p[4]), float(p[5]), float(p[3]), float(p[44])
        g = (opn / prev - 1) * 100
        nw = (now / prev - 1) * 100
        gaps.append(g); mcaps.append(mc); nows.append((p[1], g, nw))
        if c in lu_set: lu_gaps.append(g)
    arr = np.array(sorted(gaps, reverse=True))
    mu, sd = float(arr.mean()), float(arr.std(ddof=0))
    q75, q50, q25 = np.percentile(arr, [75, 50, 25])
    iqr = q75 - q25
    bowley = (q75 + q25 - 2 * q50) / iqr if iqr > 1e-6 else 0.0
    skew3 = float(np.mean(((arr - mu) / sd) ** 3))
    kurt4 = float(np.mean(((arr - mu) / sd) ** 4) - 3.0)
    pos = np.maximum(arr, 0.0)
    top1_sh = float(pos[0] / pos.sum())
    mc_arr = np.array(mcaps)
    mcap_gap = float(np.sum(np.array(gaps) * mc_arr) / mc_arr.sum())
    print("\n=== TODAY 2026-12-22 生命科学上游 EXACT HIGHER-ORDER PROFILE ===")
    print(f"mean={mu:+.2f}% med={q50:+.2f}% std={sd:.2f}% iqr={iqr:.2f}% bowley={bowley:+.3f} skew3={skew3:+.2f} kurt4={kurt4:+.2f}")
    print(f"top1_lead={arr[0]-arr[1]:+.2f}% top1_pos_share={top1_sh*100:.1f}% mcap_minus_eq={mcap_gap-mu:+.2f}% lu_cnt=4 lu_med_gap={np.median(lu_gaps):+.2f}%")
    print(f"LIVE NOW (pool mean={np.mean([x[2] for x in nows]):+.2f}%, med={np.median([x[2] for x in nows]):+.2f}%): top3={[(x[0], round(x[2],2)) for x in sorted(nows, key=lambda z:z[2], reverse=True)[:4]]}")


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "rd082_microstructure_2y.parquet")
    base = df["c1_buy"]
    c1 = df[base]

    print("=== 1. BOWLEY QUANTILE SKEWNESS BUCKETS INSIDE C1_BUY (n=263) ===")
    for nm, m in [
        ("Bowley <= -0.20 (下尾崩塌)", c1["bowley"] <= -0.20),
        ("Bowley -0.20 至 +0.10 (平庸)", (c1["bowley"] > -0.20) & (c1["bowley"] <= 0.10)),
        ("Bowley +0.10 至 +0.35 (上沿发力)", (c1["bowley"] > 0.10) & (c1["bowley"] <= 0.35)),
        ("Bowley > +0.35 (强上偏梯队)", c1["bowley"] > 0.35),
    ]:
        g = c1[m]
        y25, y26 = g[g["yr"]=="2025"], g[g["yr"]=="2026"]
        print(f"  {nm:<28} n={len(g):3d} | D1={g['d1'].mean():+5.2f}% | D5={g['d5'].mean():+5.2f}%(超300 {g['d5_ex300'].mean():+5.2f}%,胜{(g['d5']>0).mean()*100:4.1f}%) | D10={g['d10'].mean():+5.2f}% | DD={g['dd15'].mean():+5.2f}% | 25/26={y25['d5'].mean():+5.2f}/{y26['d5'].mean():+5.2f}")

    print("\n=== 2. ROBUSTNESS GRID & BOWLEY/STRUCTURE COMBINATIONS (24 MONTHS) ===")
    cands = [
        ("0. Baseline C1", base),
        ("G1. std>=1.8 | sh>=40%", base & ((df["std_gap"] >= 1.8) | (df["top1_pos_share"] >= 0.40))),
        ("G2. std>=2.0 | sh>=45% (A7)", base & ((df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45))),
        ("G3. std>=2.2 | sh>=50%", base & ((df["std_gap"] >= 2.2) | (df["top1_pos_share"] >= 0.50))),
        ("G4. C1 + bowley > -0.10", base & (df["bowley"] > -0.10)),
        ("G5. C1 + bowley > 0.00", base & (df["bowley"] > 0.00)),
        ("G6. C1 剔(std<2 & sh<45% & bowley<=.1)", base & ~((df["std_gap"] < 2.0) & (df["top1_pos_share"] < 0.45) & (df["bowley"] <= 0.10))),
        ("G7. A7 + bowley > -0.15", base & ((df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45)) & (df["bowley"] > -0.15)),
        ("G8. A7 + lu_cnt < 4", base & ((df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45)) & (df["lu_cnt"] < 4)),
        ("G9. 24m 仅ZSXQ: Baseline", base & df["has_zsxq"]),
        ("G10. 24m 仅ZSXQ: A7(std>=2|sh>=45%)", base & df["has_zsxq"] & ((df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45))),
        ("G11. 24m 仅ZSXQ: G7(A7+bowley>-.15)", base & df["has_zsxq"] & ((df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45)) & (df["bowley"] > -0.15)),
    ]
    for nm, m in cands:
        bm = base & df["has_zsxq"] if "仅ZSXQ" in nm else base
        print(eval_strategy(df, m, bm, nm))

    print("\n=== 3. A7 STRONG vs A8 WEAK INSIDE EACH YEAR & QUARTER ===")
    c1_cp = c1.copy()
    c1_cp["qtr"] = pd.to_datetime(c1_cp["buy_date"]).dt.to_period("Q").astype(str)
    c1_cp["is_a7"] = (c1_cp["std_gap"] >= 2.0) | (c1_cp["top1_pos_share"] >= 0.45)
    for q, g in c1_cp.groupby("qtr"):
        a7, a8 = g[g["is_a7"]], g[~g["is_a7"]]
        print(f"  {q} | A7强(n={len(a7):2d}) D5={a7['d5'].mean() if len(a7) else np.nan:+5.2f}% D10={a7['d10'].mean() if len(a7) else np.nan:+5.2f}% | A8弱(n={len(a8):2d}) D5={a8['d5'].mean() if len(a8) else np.nan:+5.2f}% D10={a8['d10'].mean() if len(a8) else np.nan:+5.2f}%")

    print("\n=== 4. 5m VWAP SLIPPAGE CHECK ===")
    check_5m_vwap_slippage(df)
    score_today_20261222()


if __name__ == "__main__":
    main()

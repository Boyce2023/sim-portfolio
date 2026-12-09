#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit whether stocks silent in ZSXQ for >90d underperform in L4.7 (2025-05-15 to 2026-12-01, strict PIT)."""
import bisect
import os
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/zsxq_silence_l47_20261209"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_PQ = ROOT / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet"
CAND_PQ = ROOT / "sim-portfolio/backtests_astock2/fund_all_signals_l47_20261209/cand_pool_f5a.parquet"
BASE_TRADES = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209/block1_f5a_base_trades.csv"

def build_mention_index():
    cols = ["eod_trade_date", "pit_listed_tickers", "n_pit_tickers", "is_empty_or_ad", "is_recap", "is_cluster_head"]
    df = pd.read_parquet(CLEAN_PQ, columns=cols)
    df = df[(~df["is_empty_or_ad"].fillna(False)) & df["eod_trade_date"].notna() & (df["n_pit_tickers"] >= 1)].copy()
    any_map, foc_map = defaultdict(list), defaultdict(list)
    for dt_s, tks_s, ntk, is_rc, is_ch in zip(
        df["eod_trade_date"].astype(str), df["pit_listed_tickers"].astype(str),
        df["n_pit_tickers"].to_numpy(), df["is_recap"].fillna(False).to_numpy(), df["is_cluster_head"].fillna(False).to_numpy()
    ):
        d_ord = pd.Timestamp(dt_s[:10]).toordinal()
        tks = [x.strip().zfill(6) for x in tks_s.split(",") if x.strip()]
        is_foc = (not is_rc) and bool(is_ch) and (1 <= ntk <= 6)
        for c in tks:
            any_map[c].append(d_ord)
            if is_foc:
                foc_map[c].append(d_ord)
    for mp in (any_map, foc_map):
        for c in mp:
            mp[c].sort()
    return any_map, foc_map

def query_recency(arr, d_ord):
    if not arr:
        return 9999, 0, 0
    idx = bisect.bisect_right(arr, d_ord)
    if idx == 0:
        return 9999, 0, 0
    last_gap = d_ord - arr[idx - 1]
    cnt30 = idx - bisect.bisect_left(arr, d_ord - 30, 0, idx)
    cnt90 = idx - bisect.bisect_left(arr, d_ord - 90, 0, idx)
    return last_gap, cnt30, cnt90

def bucket_gap(g):
    if g <= 7: return "1_0-7d(极热)"
    if g <= 30: return "2_8-30d(近1月)"
    if g <= 60: return "3_31-60d(1-2月)"
    if g <= 90: return "4_61-90d(2-3月)"
    return "5_>90d/从未(冷宫)"

def main():
    any_map, foc_map = build_mention_index()
    d_1208 = pd.Timestamp("2026-12-08").toordinal()
    print("=== CHECK 688257 & 688795 AS OF 2026-12-08 ===")
    for c, nm in [("688257", "新锐股份"), ("688795", "摩尔线程")]:
        ga, a30, a90 = query_recency(any_map.get(c, []), d_1208)
        gf, f30, f90 = query_recency(foc_map.get(c, []), d_1208)
        print(f"  {c} {nm}: ANY(gap={ga}d, 30d={a30}, 90d={a90}) | FOCUS<=6(gap={gf}d, 30d={f30}, 90d={f90})")

    cand = pd.read_parquet(CAND_PQ)
    print("CAND COLS:", list(cand.columns))
    sub = cand[cand["date"] >= "2025-05-15"].copy()
    gaps_a, c30_a, c90_a, gaps_f, c30_f, c90_f = [], [], [], [], [], []
    for dt_s, c6 in zip(sub["date"].astype(str), sub["code6"].astype(str).str.zfill(6)):
        d_ord = pd.Timestamp(dt_s[:10]).toordinal()
        ga, a30, a90 = query_recency(any_map.get(c6, []), d_ord)
        gf, f30, f90 = query_recency(foc_map.get(c6, []), d_ord)
        gaps_a.append(ga); c30_a.append(a30); c90_a.append(a90)
        gaps_f.append(gf); c30_f.append(f30); c90_f.append(f90)
    sub["gap_any"] = gaps_a; sub["cnt30_any"] = c30_a; sub["cnt90_any"] = c90_a
    sub["gap_foc"] = gaps_f; sub["cnt30_foc"] = c30_f; sub["cnt90_foc"] = c90_f
    sub["bkt_any"] = [bucket_gap(g) for g in gaps_a]
    sub["bkt_foc"] = [bucket_gap(g) for g in gaps_f]
    sub.to_parquet(OUT_DIR / "cand_with_zsxq_silence.parquet", index=False)

    ret_col = "ret_l47" if "ret_l47" in sub.columns else ("l47_ret" if "l47_ret" in sub.columns else "ret_t15")
    ex_col = "ex300_t15" if "ex300_t15" in sub.columns else ("ret_t15_ex300" if "ret_t15_ex300" in sub.columns else None)
    for label, mask in [
        ("PASS95_ALL (2025-05..2026-12)", sub["pass95"] == True),
        ("PASS95_2026_OOS", (sub["pass95"] == True) & (sub["date"] >= "2026-01-01")),
        ("PASS95_POL (2025-05..2026-12)", (sub["pass95"] == True) & (sub["branch"] == "POL")),
        ("ALL_ELIG (2025-05..2026-12)", pd.Series(True, index=sub.index)),
    ]:
        df_m = sub[mask]
        print(f"\n=== {label} (N={len(df_m)}) [FOCUS <=6口经] ===")
        rows = []
        for bkt, g in df_m.groupby("bkt_foc"):
            r10 = g["ret_t10"].mean() * 100
            r15 = g["ret_t15"].mean() * 100 if "ret_t15" in g.columns else float("nan")
            rl = g[ret_col].mean() * 100
            wr = (g[ret_col] > 0).mean() * 100
            ex = g[ex_col].mean() * 100 if ex_col else float("nan")
            rows.append((bkt, len(g), r10, r15, rl, wr, ex))
        for r in rows:
            print(f"  {r[0]:<16} N={r[1]:5d} | T10={r[2]:+6.2f}% | T15={r[3]:+6.2f}% | L47={r[4]:+6.2f}% | WR={r[5]:5.1f}% | ex300={r[6]:+6.2f}%")
        print(f"--- SAME POOL [ANY 全量提及口径] ---")
        for bkt, g in df_m.groupby("bkt_any"):
            r10 = g["ret_t10"].mean() * 100
            r15 = g["ret_t15"].mean() * 100 if "ret_t15" in g.columns else float("nan")
            rl = g[ret_col].mean() * 100
            wr = (g[ret_col] > 0).mean() * 100
            print(f"  {r[0] if False else bkt:<16} N={len(g):5d} | T10={r10:+6.2f}% | T15={r15:+6.2f}% | L47={rl:+6.2f}% | WR={wr:5.1f}%")

    # Also audit actual L4.7 executed trades since 2025-05-15!
    tr = pd.read_csv(BASE_TRADES)
    tr = tr[tr["signal_date"] >= "2025-05-15"].copy()
    print(f"\n=== ACTUAL L4.7 EXECUTED TRADES SINCE 2025-05-15 (N={len(tr)}) ===")
    for r in tr.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        d_ord = pd.Timestamp(str(r.signal_date)[:10]).toordinal()
        ga, a30, a90 = query_recency(any_map.get(c6, []), d_ord)
        gf, f30, f90 = query_recency(foc_map.get(c6, []), d_ord)
        print(f"  {r.signal_date} {r.strat:<3} {c6} {r.name:<5} ret={r.ret_pct:+6.2f}% | ANY_gap={ga:4d}d(30d={a30:2d}) | FOC_gap={gf:4d}d(30d={f30:2d})")

if __name__ == "__main__":
    main()

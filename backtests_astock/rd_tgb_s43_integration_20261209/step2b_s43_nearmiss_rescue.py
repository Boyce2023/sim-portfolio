#!/opt/homebrew/bin/python3.13
"""step2b_s43_nearmiss_rescue.py — Test TGB off-table bonus rescuing near-miss candidates below cutoff in S4.3."""
import os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = Path(__file__).resolve().parent
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (SIM / "scripts", C_DIR, YF_DIR, ATT_DIR, OUT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl, step2b_9strat_swap_sim as s2b
import step4_layer3_merged_s42_and_stress as s4, step5_forward_mirror_daybyday_c2 as s5
from step2a_s43_ranking_bonus import load_tgb_maps

def collect_nearmiss(maps):
    pb = pickle.load(open(SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl", "rb"))["pools"]
    c7 = pickle.load(open(SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207/_cache/step7c_pit_cache.pkl", "rb"))
    rows = []
    # 1. 2to3, 3to4, 4to5 near-misses (base_mask=True, score < thr_eff)
    for k, sid, bh_def in [("2to3", "s_2to3", 925), ("3to4", "s_3to4", 925), ("4to5", "s_4to5", 925)]:
        df = pb[k]["df_all"]
        sub = df[(df["dt"].astype(str) >= "2025-01-01") & df["base_mask"].fillna(0).astype(bool) & (df["score"] < df["thr_eff"])].copy()
        for r in sub.itertuples(index=False):
            dt, c6 = str(r.dt)[:10], str(r.c6).zfill(6)
            rows.append({
                "sid": sid, "buy_date": dt, "exit_date": str(r.exit_dt)[:10], "buy_hhmm": int(r.buy_hhmm) if pd.notna(r.buy_hhmm) else bh_def,
                "exit_hhmm": int(r.exit_hhmm) if pd.notna(r.exit_hhmm) else 1500, "code6": c6, "name": str(r.name),
                "score": float(r.score), "thr": float(r.thr_eff), "gap_to_thr": float(r.thr_eff - r.score),
                "ret_30": float(r.net_ret_030), "ret_80": float(r.net_ret_080),
                "mtm_pairs_json": r.mtm_pairs_030 if hasattr(r, "mtm_pairs_030") else "[]",
            })
    # 2. 1to2 near-misses (can_buy_hygiene & sim_ok & not pass & score < thr_vec)
    d12 = pb["1to2"]["df_5y"]
    sub12 = d12[(d12["dt"].astype(str) >= "2025-01-01") & (~d12["is_pass_official"].fillna(0).astype(bool)) & d12["can_buy_hygiene"].fillna(0).astype(bool) & d12["sim_ok"].fillna(0).astype(bool)].copy()
    for r in sub12.itertuples(index=False):
        sc, thr = float(r.v20_score), float(r.thr_vec)
        if sc < thr:
            rows.append({
                "sid": "s_1to2", "buy_date": str(r.dt)[:10], "exit_date": str(r.exit_date)[:10], "buy_hhmm": int(r.buy_hhmm) if pd.notna(r.buy_hhmm) else 925,
                "exit_hhmm": int(r.exit_hhmm) if pd.notna(r.exit_hhmm) else 1500, "code6": str(r.c6).zfill(6), "name": str(r.name),
                "score": sc, "thr": thr, "gap_to_thr": thr - sc,
                "ret_30": float(r.net_ret_030), "ret_80": float(r.net_ret_080), "mtm_pairs_json": "[]",
            })
    # 3. 20cm L1, L2, L4 near-misses (score in 50..70)
    for k, sid, scol, r30c, r80c, exc in [
        ("l1", "s_20cm_l1_lowopen", "new_score_uni", "simp_ret_030", None, "simp_exit_date"),
        ("l2", "s_20cm_l2_inst", "new_score_uni_full", "d3_ret_030", "d3_ret_080", "d3_exit_date"),
        ("l4", "s_20cm_l4_v11", "new_score_uni", "v11_4b_ret_030", None, "v11_4b_exit_date"),
    ]:
        df = c7[k]
        sub = df[(df["dt"].astype(str) >= "2025-01-01") & (df[scol] >= 50.0) & (df[scol] < 70.0)].copy()
        for r in sub.itertuples(index=False):
            r30 = float(getattr(r, r30c))
            if not np.isfinite(r30): continue
            r80 = float(getattr(r, r80c)) if r80c and hasattr(r, r80c) and np.isfinite(getattr(r, r80c)) else (r30 - 0.005)
            exd = str(getattr(r, exc))[:10] if hasattr(r, exc) and pd.notna(getattr(r, exc)) else ""
            nm = str(getattr(r, "name", "")) if hasattr(r, "name") else ""
            rows.append({
                "sid": sid, "buy_date": str(r.dt)[:10], "exit_date": exd, "buy_hhmm": 925, "exit_hhmm": 1500,
                "code6": str(r.c6).zfill(6), "name": nm, "score": float(getattr(r, scol)), "thr": 70.0,
                "gap_to_thr": 70.0 - float(getattr(r, scol)), "ret_30": r30, "ret_80": r80, "mtm_pairs_json": "[]",
            })
    nm = pd.DataFrame(rows)
    for mkey in ("ex5", "c4", "aud4"):
        nm[f"n_{mkey}"] = [maps[mkey].get((d, c), 0) for d, c in zip(nm["buy_date"], nm["code6"])]
    return nm

def main():
    maps = load_tgb_maps()
    nm = collect_nearmiss(maps)
    nm.to_csv(OUT / "s43_nearmiss_tgb_audit.csv", index=False)
    print(f"Total 2025-2026 near-miss candidates across 7 strats: {len(nm)}")
    print("\n=== EFFECT B1: 临界线边缘票 (未过分数线) 被淘股吧点名 vs 未点名质量对比 (80bps) ===")
    for mkey in ("ex5", "c4", "aud4"):
        for max_gap in (5.0, 10.0, 15.0, 20.0, 99.0):
            # For 1to2, scale gap by ~3x (cutoff ~305 vs 70/90)
            ok_g = np.where(nm["sid"] == "s_1to2", nm["gap_to_thr"] <= max_gap * 3.0, nm["gap_to_thr"] <= max_gap)
            sub = nm[ok_g]
            h1 = sub[sub[f"n_{mkey}"] >= 1]
            h2 = sub[sub[f"n_{mkey}"] >= 2]
            no = sub[sub[f"n_{mkey}"] == 0]
            if len(h1) == 0: continue
            print(f"  [{mkey:4s}] gap<={max_gap:4.0f} | HIT>=1 n={len(h1):2d} avg={h1.ret_80.mean()*100:+6.2f}% WR={(h1.ret_80>0).mean()*100:4.1f}% bigL={(h1.ret_80<-0.07).mean()*100:4.1f}% | HIT>=2 n={len(h2):2d} avg={h2.ret_80.mean()*100 if len(h2) else 0:+6.2f}% | NO_HIT n={len(no):4d} avg={no.ret_80.mean()*100:+6.2f}%")

    print("\n--- EX5 命中临界线 (gap<=15 / 1to2<=45) 全部个股明细 ---")
    ok15 = np.where(nm["sid"] == "s_1to2", nm["gap_to_thr"] <= 45.0, nm["gap_to_thr"] <= 15.0)
    hits = nm[ok15 & (nm["n_ex5"] >= 1)].sort_values("buy_date")
    for r in hits.itertuples(index=False):
        print(f"  {r.buy_date} {r.sid:17s} {r.code6} {r.name:6s} | sc={r.score:5.1f}/{r.thr:5.1f} (差{r.gap_to_thr:4.1f}) | ex5={r.n_ex5} c4={r.n_c4} aud4={r.n_aud4} | ret80={r.ret_80*100:+6.2f}%")

if __name__ == "__main__":
    main()

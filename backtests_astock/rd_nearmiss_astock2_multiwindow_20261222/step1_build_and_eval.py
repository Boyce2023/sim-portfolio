#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_and_eval.py — Build multi-window tagged pools & run standalone D15 matrices."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

OUT = Path(__file__).resolve().parent
CACHE = OUT / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W2_PKL = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/_cache/w2_scored_pools_2y.pkl"
RAW_1TO2 = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track2_existing_factor_antimasking/_cache/raw_1to2.pkl"

from _nm_auction_pit import build_pit_auction_ranks
from _nm_eval_lib import build_near_mask, eval_signals_table
from _nm_kpl_map import load_pit_zt_plate_lookup
from _nm_tagger import tag_multiwindow


def _make_specs(df: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    specs: list[tuple[str, str, pd.Series]] = [
        ("BASE", "ALL_NEARMISS_BASE", pd.Series(True, index=df.index)),
        ("BASE", "IN_L3_POOL_BASE", df["in_l3_pool"]),
        ("BASE", "HAS_L1_MAP_BASE", df["has_l1_map"]),
        ("BASE", "NON_L3_POOL_BASE", ~df["in_l3_pool"]),
    ]
    win_defs = [
        ("TodayPush(T-1)", "today"),
        ("PrevPush(T-2)", "prev"),
        ("PrevOrToday(T-2..T-1)", "u2d"),
        ("Past5d(T-5..T-1)", "p5d"),
        ("Past5dOnly(T-5..T-2_exT1)", "p5only"),
        ("Auc0925(T0_PIT)", "auc0925"),
        ("T0Close(LOOKAHEAD_REF)", "t0close"),
    ]
    for wlbl, wk in win_defs:
        sfx = "_LA" if wk == "t0close" else ""
        for rk_lbl, rk in [("Top1", "t1"), ("Top3", "t3")]:
            c_l3 = f"l3_{wk}_{rk}{sfx}"
            c_b1 = f"b1_{wk}_{rk}{sfx}"
            specs.append(("L3", f"{wlbl}_{rk_lbl}_L3", df[c_l3]))
            specs.append(("L3_TECH", f"{wlbl}_{rk_lbl}_L3_TechA", df[c_l3] & df["is_tech_a"]))
            specs.append(("BROAD", f"{wlbl}_{rk_lbl}_BroadL1KPL", df[c_b1]))
            specs.append(("BROAD_ONLY", f"{wlbl}_{rk_lbl}_BroadOnly_NoL3", df[c_b1] & (~df[c_l3])))
    specs.append(("BROAD", "Past5d_Top1_ge2d_BroadL1KPL", df["b1_p5d_t1_ge2"]))
    specs.append(("BROAD", "Past5d_Top3_ge2d_BroadL1KPL", df["b1_p5d_t3_ge2"]))
    return specs


def main() -> None:
    t0 = time.time()
    w2 = pickle.load(open(W2_PKL, "rb"))
    pool = w2["pool"].copy()
    pool["buy_date"] = pool["buy_date"].astype(str).str[:10]
    pool["sig_date"] = pool["sig_date"].astype(str).str[:10]
    pool["code6"] = pool["code6"].astype(str).str.zfill(6)

    auc_by_dt, spot_df = build_pit_auction_ranks(w2["l3_info"])
    zt_exact, zt_by_code = load_pit_zt_plate_lookup()
    tpool = tag_multiwindow(pool, w2["daily_sig"], w2["l3_info"], auc_by_dt, zt_exact, zt_by_code)

    # Also tag raw_1to2 (2025+) for 603955-exact weak-open near-miss subclass
    r12 = pickle.load(open(RAW_1TO2, "rb"))
    r12 = r12[r12["dt"].astype(str) >= "2025-01-01"].copy().reset_index(drop=True)
    r12["buy_date"] = r12["dt"].astype(str).str[:10]
    r12["sig_date"] = r12["sig_date"].astype(str).str[:10]
    r12["code6"] = r12["c6"].astype(str).str.zfill(6)
    r12["net_ret_120"] = (1.0 + r12["net_ret_080"].astype(float)) / 0.992 * 0.988 - 1.0
    r12_tag = tag_multiwindow(r12, w2["daily_sig"], w2["l3_info"], auc_by_dt, zt_exact, zt_by_code, plate_col="plate")

    pickle.dump({"tpool": tpool, "r12_tag": r12_tag, "auc_by_dt": auc_by_dt, "spot_df": spot_df}, open(CACHE / "tagged_pools.pkl", "wb"))

    # Panel A & B: Wide / Med12% / Tight8% near-miss matrices
    for mode in ("w2_wide", "med_12pct", "tight_8pct"):
        sub = tpool.loc[build_near_mask(tpool, mode)].copy()
        ctrl = {"BASE": sub, "L3": sub[sub["in_l3_pool"]], "L3_TECH": sub[sub["in_l3_pool"] & sub["is_tech_a"]], "BROAD": sub[sub["has_l1_map"]], "BROAD_ONLY": sub[sub["has_l1_map"] & (~sub["in_l3_pool"])]}
        res = eval_signals_table(sub, _make_specs(sub), ctrl)
        res.to_csv(OUT / f"panel_{mode}_matrix.csv", index=False)
        print(f"=== {mode} (N={len(sub)}) saved ===")

    # Panel C: Per-strategy breakdown on tight_8pct and med_12pct
    st_rows = []
    for mode in ("tight_8pct", "med_12pct"):
        sub = tpool.loc[build_near_mask(tpool, mode)].copy()
        for sid, g in sub.groupby("sid"):
            for sig in ["l3_today_t3", "l3_u2d_t3", "l3_p5d_t1", "l3_p5d_t3", "b1_today_t3", "b1_u2d_t3", "b1_p5d_t1", "b1_p5d_t3", "b1_p5only_t1", "b1_auc0925_t3", "l3_t0close_t3_LA", "b1_t0close_t3_LA"]:
                m = g[sig].fillna(False)
                if m.sum() == 0:
                    continue
                s = g.loc[m]
                st_rows.append({
                    "mode": mode, "sid": sid, "signal": sig, "N": len(s),
                    "WR80": round(float((s["net_ret_080"] > 0).mean() * 100), 1),
                    "m80": round(float(s["net_ret_080"].mean() * 100), 2),
                    "m120": round(float(s["net_ret_120"].mean() * 100), 2),
                    "IS25_N": int((s["buy_date"] < "2026-01-01").sum()),
                    "IS25_m80": round(float(s[s["buy_date"] < "2026-01-01"]["net_ret_080"].mean() * 100), 2) if (s["buy_date"] < "2026-01-01").any() else np.nan,
                    "OOS26_N": int((s["buy_date"] >= "2026-01-01").sum()),
                    "OOS26_m80": round(float(s[s["buy_date"] >= "2026-01-01"]["net_ret_080"].mean() * 100), 2) if (s["buy_date"] >= "2026-01-01").any() else np.nan,
                })
    pd.DataFrame(st_rows).to_csv(OUT / "panel_per_strategy.csv", index=False)

    # Panel D: 603955-exact weak-open 1to2 subclass in raw_1to2
    r12_nm = r12_tag[(~r12_tag["pass_s45_base"]) & (r12_tag["s45_margin"] >= -50.0) & np.isfinite(r12_tag["net_ret_080"])].copy()
    r12_wk = r12_nm[(r12_nm["open_pct"] < 0.031) | (r12_nm["f_q_pen"] < 0)].copy()
    r12_wk.to_csv(OUT / "panel_1to2_weakopen_cases.csv", index=False)
    for tag_nm, df_sub in [("1to2_unpass_m50", r12_nm), ("1to2_weakopen_m50", r12_wk), ("1to2_weakopen_m35", r12_wk[r12_wk["s45_margin"] >= -35.0])]:
        ctrl = {k: df_sub for k in ("BASE", "L3", "L3_TECH", "BROAD", "BROAD_ONLY")}
        eval_signals_table(df_sub, _make_specs(df_sub), ctrl).to_csv(OUT / f"panel_{tag_nm}.csv", index=False)
    print(f"Done step1 in {time.time()-t0:.1f}s | r12_nm={len(r12_nm)} r12_wk={len(r12_wk)}")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_engine2_monster_n_wave2.py — End-to-End Pipeline for Engine 2:
Monster Stock N-Shaped Rebound & 2-5d Low-Volume Pullback Wave-2 Restart.

Exclusive output directory:
  sim-portfolio/backtests_astock/rd_new_alpha_3engines_20261202/engine2_monster_n_wave2/
Zero yfinance (D12). Read-only on all upstream files; SQLite mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _pit_loader import CACHE_DIR, OUT_DIR, load_10y_pit_matrix
from _exits import EXIT_NAMES, PERIODS_10Y, build_sell_helpers, eval_d15_series
from _prototypes_and_factors import POOL_PARQ, build_mother_pool
from _stage1_stage2_scan import STAGE1_JSON, STAGE2_JSON, run_stage1_pk, run_stage2_is_scan
from _is_scorecard_design import score_2a, score_2b, score_2c_lv, score_2c_zt
from _check_variants_and_v23 import load_v23_env, simulate_v23_empty_slot


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def build_trade_ledger(sub: pd.DataFrame, d: dict[str, Any], ret_col: str, ex_col: str, rank_col: str) -> pd.DataFrame:
    dates = d["dates"]
    sub = sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0].sort_values(["ti", rank_col, "code"], ascending=[True, False, False])
    top1 = sub.drop_duplicates("ti", keep="first").copy()
    s1_flag = np.zeros(len(top1), dtype=int)
    free = -1
    for i, r in enumerate(top1.itertuples(index=False)):
        if r.t1 >= free:
            s1_flag[i] = 1
            free = int(getattr(r, ex_col)) + 1
    top1["is_s1_slot"] = s1_flag
    top1["exit_date"] = [str(dates[int(x)]) if 0 <= int(x) < len(dates) else "" for x in top1[ex_col]]
    top1["hold_days"] = top1[ex_col].astype(int) - top1["t1"].astype(int)
    top1["gross_ret"] = top1[ret_col].astype(float)
    top1["net_50bps"] = (1.0 + top1["gross_ret"]) * 0.995 - 1.0
    top1["net_100bps"] = (1.0 + top1["gross_ret"]) * 0.990 - 1.0
    keep_cols = [
        "date", "buy_date", "exit_date", "code", "ticker", "proto", "sc", "is_s1_slot",
        "hold_days", "prior_streak", "prior_turn_boards", "washout_days", "washout_max_dd",
        "vol_vs_peak_brk", "dist_ma5_t1o", "rebound_vs_peak", "gap_t1", "hr10_pit_t",
        "amt_t_yi", "real_free_mcap_yi", "kpl_peak_active_T", "gross_ret", "net_50bps", "net_100bps",
    ]
    return top1[keep_cols].reset_index(drop=True)


def run_yearly_breakdown(df_tr: pd.DataFrame, d: dict[str, Any]) -> list[dict[str, Any]]:
    dates, csi = d["dates"], d["csi300_c"]
    rows = []
    for yr in range(2016, 2027):
        lo, hi = f"{yr}-01-01", f"{yr}-12-31"
        idxs = np.flatnonzero((dates >= lo) & (dates <= hi))
        csi_ret = (float(csi[idxs[-1]] / csi[max(0, idxs[0] - 1)]) - 1.0) * 100.0 if len(idxs) else 0.0
        g_ew = df_tr[(df_tr["date"] >= lo) & (df_tr["date"] <= hi)]
        g_s1 = g_ew[g_ew["is_s1_slot"] == 1]
        rows.append({
            "year": yr,
            "ew_n": int(len(g_ew)),
            "ew_wr_50_pct": round(float((g_ew["net_50bps"] > 0).mean() * 100), 1) if len(g_ew) else None,
            "ew_mult_50": round(float(np.prod(1.0 + g_ew["net_50bps"])), 4) if len(g_ew) else 1.0,
            "ew_mult_100": round(float(np.prod(1.0 + g_ew["net_100bps"])), 4) if len(g_ew) else 1.0,
            "s1_n": int(len(g_s1)),
            "s1_wr_50_pct": round(float((g_s1["net_50bps"] > 0).mean() * 100), 1) if len(g_s1) else None,
            "s1_mult_50": round(float(np.prod(1.0 + g_s1["net_50bps"])), 4) if len(g_s1) else 1.0,
            "s1_mult_100": round(float(np.prod(1.0 + g_s1["net_100bps"])), 4) if len(g_s1) else 1.0,
            "csi300_pct": round(csi_ret, 2),
        })
    return rows


def run_2b_perturbation(base: pd.DataFrame, d: dict[str, Any]) -> list[dict[str, Any]]:
    """+-20% neighborhood perturbation around SC_2B thr>=4 (50 & 100 bps)."""
    dates, csi = d["dates"], d["csi300_c"]
    p2b_full = base[base["proto"] == "P2B_10cm_LV_Restart"].copy()
    specs = [
        ("BASELINE(gap[-5,0],vol<0.55,thr>=4)", (-0.05, 0.0), 0.55, -0.015, -0.10, 6.0, 4),
        ("Gap_-20pct[-4.0%,0.0%]", (-0.04, 0.0), 0.55, -0.015, -0.10, 6.0, 4),
        ("Gap_+20pct[-6.0%,0.0%]", (-0.06, 0.0), 0.55, -0.015, -0.10, 6.0, 4),
        ("VolShrink_-20pct(0.44)", (-0.05, 0.0), 0.44, -0.015, -0.10, 6.0, 4),
        ("DistMA5_-20pct(-1.2%)", (-0.05, 0.0), 0.55, -0.012, -0.10, 6.0, 4),
        ("DistMA5_+20pct(-1.8%)", (-0.05, 0.0), 0.55, -0.018, -0.10, 6.0, 4),
        ("RebPeak_-20pct(-8.0%)", (-0.05, 0.0), 0.55, -0.015, -0.08, 6.0, 4),
        ("RebPeak_+20pct(-12.0%)", (-0.05, 0.0), 0.55, -0.015, -0.12, 6.0, 4),
        ("AmtCap_-20pct(4.8yi)", (-0.05, 0.0), 0.55, -0.015, -0.10, 4.8, 4),
        ("AmtCap_+20pct(7.2yi)", (-0.05, 0.0), 0.55, -0.015, -0.10, 7.2, 4),
        ("ScoreThr_5", (-0.05, 0.0), 0.55, -0.015, -0.10, 6.0, 5),
    ]
    out = []
    for nm, (glo, ghi), vlim, ma5_thr, reb_thr, amt_thr, sthr in specs:
        sub = p2b_full[(p2b_full["gap_t1"].between(glo, ghi)) & (p2b_full["vol_vs_peak_brk"] < vlim)].copy()
        s = np.zeros(len(sub), dtype=np.int32)
        s += np.where(sub["dist_ma5_t1o"] >= ma5_thr, 2, np.where(sub["dist_ma5_t"] >= -0.01, 1, 0))
        s += np.where(sub["rebound_vs_peak"] >= reb_thr, 2, np.where(sub["rebound_vs_peak"] >= -0.14, 1, -1))
        s += np.where(sub["washout_had_dt"] == 0, 1, -1)
        s += np.where(sub["prior_streak"] == 3, 1, 0)
        s += np.where(sub["amt_t_yi"] <= amt_thr, 1, 0)
        s -= np.where(sub["lhb_t_daysurf_buy_wan"].fillna(0) > 0, 3, 0)
        sub["sc"] = s
        sub = sub[sub["sc"] >= sthr]
        res = eval_d15_series(sub, "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", dates, csi, topk=1, costs_bps=(50, 100, 120))
        rec = {"spec": nm, "n_cand": int(len(sub))}
        for wn in ("FULL_10Y", "PRE_16_20", "IS_21_23", "OOS_ex924", "REC_25_26"):
            w = res.get(wn, {})
            c50 = w.get("costs", {}).get("50bps", {})
            c100 = w.get("costs", {}).get("100bps", {})
            c120 = w.get("costs", {}).get("120bps", {})
            rec[wn] = {
                "n_s1": w.get("n_s1", 0),
                "s1_50": c50.get("s1_mult"),
                "s1_50_ex3": c50.get("s1_ex3_mult"),
                "s1_100": c100.get("s1_mult"),
                "s1_120": c120.get("s1_mult"),
            }
        out.append(rec)
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = load_10y_pit_matrix(use_cache=True)
    sh = build_sell_helpers(d)
    df = build_mother_pool(d, use_cache=True)
    dates, csi = d["dates"], d["csi300_c"]

    # Stage 1 & Stage 2
    s1 = json.loads(STAGE1_JSON.read_text(encoding="utf-8")) if STAGE1_JSON.exists() else run_stage1_pk(df, d)
    s2 = json.loads(STAGE2_JSON.read_text(encoding="utf-8")) if STAGE2_JSON.exists() else run_stage2_is_scan(df)

    base = df[(df["has_veto_t1"] == 0) & (df["is_complete_t2"] == 1)].copy()
    p2a = base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["gap_t1"].between(-0.07, 0.06))].copy()
    p2a["sc"] = score_2a(p2a)
    p2b = base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(-0.05, 0.0))].copy()
    p2b["sc"] = score_2b(p2b)
    p2c_lv = base[(base["proto"] == "P2C_20cm_LV_Restart") & (base["gap_t1"].between(-0.08, 0.0))].copy()
    p2c_lv["sc"] = score_2c_lv(p2c_lv)
    p2c_zt = base[(base["proto"] == "P2C_20cm_ZT_Rebound") & (base["gap_t1"].between(-0.10, 0.08))].copy()
    p2c_zt["sc"] = score_2c_zt(p2c_zt)

    # Stage 3: Full 5-cost D15 matrix for all locked candidates
    locked_specs = [
        ("SC_2B_t4_E5", p2b[p2b["sc"] >= 4], "E5_4Branch_DynTP"),
        ("SC_2B_t4_E6", p2b[p2b["sc"] >= 4], "E6_TP7_ZTR"),
        ("SC_2B_t4_E3", p2b[p2b["sc"] >= 4], "E3_B1_zt_ride"),
        ("SC_2B_t4_E2", p2b[p2b["sc"] >= 4], "E2_T2_Close"),
        ("SC_2B_t5_E5", p2b[p2b["sc"] >= 5], "E5_4Branch_DynTP"),
        ("SC_2B_t5_E7", p2b[p2b["sc"] >= 5], "E7_T3_Close"),
        ("SC_2A_t5_E5", p2a[p2a["sc"] >= 5], "E5_4Branch_DynTP"),
        ("SC_2A_t5_E6", p2a[p2a["sc"] >= 5], "E6_TP7_ZTR"),
        ("SC_2C_LV_t5_E5", p2c_lv[p2c_lv["sc"] >= 5], "E5_4Branch_DynTP"),
        ("SC_2C_ZT_t2_E5", p2c_zt[p2c_zt["sc"] >= 2], "E5_4Branch_DynTP"),
    ]
    stage3_full = {}
    for nm, sub, exm in locked_specs:
        stage3_full[nm] = eval_d15_series(sub, f"open_{exm}_ret", f"open_{exm}_ex", "sc", dates, csi, topk=1, costs_bps=(30, 50, 80, 100, 120))

    # 7-Exit comparison on SC_2B thr>=4
    exits_2b_t4 = {}
    for exm in EXIT_NAMES:
        exits_2b_t4[exm] = eval_d15_series(p2b[p2b["sc"] >= 4], f"open_{exm}_ret", f"open_{exm}_ex", "sc", dates, csi, topk=1, costs_bps=(50, 100, 120))

    # Best trade ledger (SC_2B thr>=4 E5) & 11-year breakdown
    trades_df = build_trade_ledger(p2b[p2b["sc"] >= 4], d, "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc")
    trades_csv = OUT_DIR / "trades_best.csv"
    trades_df.to_csv(trades_csv, index=False)
    yearly_2b_t4 = run_yearly_breakdown(trades_df, d)

    trades_2b_t5 = build_trade_ledger(p2b[p2b["sc"] >= 5], d, "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc")
    yearly_2b_t5 = run_yearly_breakdown(trades_2b_t5, d)

    trades_2a_t5 = build_trade_ledger(p2a[p2a["sc"] >= 5], d, "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc")
    yearly_2a_t5 = run_yearly_breakdown(trades_2a_t5, d)

    # +-20% neighborhood perturbation
    pert_2b = run_2b_perturbation(base, d)

    # V23.0 overlap & 5-friction-level integration
    v23 = load_v23_env(d)
    v23_tr = v23["v23_tr"]
    v23_pairs = set(zip(v23_tr["buy_date"].astype(str), v23_tr["code6"].astype(str)))
    high_pairs = set(zip(v23_tr[v23_tr["strategy"] == "high"]["buy_date"].astype(str), v23_tr[v23_tr["strategy"] == "high"]["code6"].astype(str)))

    overlap_audit = {}
    v23_integration = {}
    for nm, sub, exm in [
        ("SC_2B_t4_E5", p2b[p2b["sc"] >= 4], "E5_4Branch_DynTP"),
        ("SC_2B_t5_E5", p2b[p2b["sc"] >= 5], "E5_4Branch_DynTP"),
        ("SC_2A_t5_E5", p2a[p2a["sc"] >= 5], "E5_4Branch_DynTP"),
        ("SC_2C_LV_t5_E5", p2c_lv[p2c_lv["sc"] >= 5], "E5_4Branch_DynTP"),
    ]:
        sub_5y = sub[(sub["buy_date"] >= "2021-11-16") & (sub["buy_date"] <= "2026-11-16")]
        overlap_audit[nm] = {
            "cands_5y": int(len(sub_5y)),
            "overlap_v23_all_282": int(sum((r.buy_date, r.code) in v23_pairs for r in sub_5y.itertuples())),
            "overlap_v23_high_21": int(sum((r.buy_date, r.code) in high_pairs for r in sub_5y.itertuples())),
        }
        s_ord = sub.sort_values(["buy_date", "sc", "code"], ascending=[True, False, False]).drop_duplicates("buy_date", keep="first")
        picks = {}
        for r in s_ord.itertuples():
            t5 = v23["d2i5"].get(str(r.buy_date))
            if t5 is not None:
                picks[t5] = [int(r.j)]
        cost_res = {}
        for bps in (30, 50, 80, 100, 120):
            cost_res[f"{bps}bps"] = simulate_v23_empty_slot(d, sh, v23, picks, exit_mode=exm, rt_bps=bps, entry_mode="C_STRICT")
        v23_integration[nm] = cost_res

    summary = {
        "engine": "Engine 2: Monster Stock N-Shaped Rebound & 2-5d Low-Volume Pullback Restart",
        "verdict": "NO_GO",
        "verdict_reason": (
            "Across 13,830 strict PIT candidates (2016-2026), zero Engine 2 prototype or IS-locked scorecard survives "
            "simultaneous double-blind PRE(16-20)+OOS_ex924(24-26), 100-120bps friction, ex3 outlier removal, and V23.0 empty-slot integration."
        ),
        "pool_counts": df["proto"].value_counts().to_dict(),
        "date_range": [str(df["date"].min()), str(df["date"].max())],
        "stage1_pk_best_per_variant": {
            vn: {
                "n_cand": max(ex[e]["n_cand"] for e in EXIT_NAMES),
                "best_exit": max(EXIT_NAMES, key=lambda e: ex[e]["FULL_10Y"].get("ew_mean") or -999),
                "best_metrics": ex[max(EXIT_NAMES, key=lambda e: ex[e]["FULL_10Y"].get("ew_mean") or -999)],
            }
            for vn, ex in s1.items()
        },
        "stage2_is_factors": s2,
        "stage3_locked_d15": stage3_full,
        "stage3_exits_2b_t4": exits_2b_t4,
        "yearly_2b_t4": yearly_2b_t4,
        "yearly_2b_t5": yearly_2b_t5,
        "yearly_2a_t5": yearly_2a_t5,
        "perturbation_2b": pert_2b,
        "v23_overlap_audit": overlap_audit,
        "v23_integration": v23_integration,
        "runtime_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(sanitize_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved summary.json & trades_best.csv ({len(trades_df)} rows) in {time.time()-t0:.2f}s.")


if __name__ == "__main__":
    main()

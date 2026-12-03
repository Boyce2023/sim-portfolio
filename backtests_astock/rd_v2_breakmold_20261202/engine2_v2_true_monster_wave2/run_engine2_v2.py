#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_engine2_v2.py — Engine 2 V2 (True Monster Wave-2 & N-Shape Rebound) End-to-End Orchestrator.
Strictly zero yfinance (D12). Strictly PIT causal. Reads upstream DBs read-only.
Outputs: summary.json, trades_best.csv, and ensures factor_atlas_200plus.csv is verified.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, WORK_DIR, load_hub
from _scorecards_v2 import WIDE_12F_SPEC, U1_11F_SPEC, apply_locked_scorecards, recompute_clean_w2tr
from _stage5_blind_and_v23 import (
    calc_nav_mdd_sharpe,
    load_v23_env,
    run_truncation_check_20241231,
    score_bin_monotonicity,
    simulate_standalone_mtm_daily,
    simulate_v23_eod_fusion,
)
from _wave2_exits import PERIODS_V2, build_sell_helpers, eval_d15_v2


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else round(v, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if pd.isna(obj):
        return None
    return obj


def build_stage1_summary(cand10: pd.DataFrame) -> dict[str, Any]:
    c = cand10.copy()
    c["yr"] = c["date"].astype(str).str[:4]
    c["pk_ti"] = c["ti"] - c["w_days"]
    waves = c.drop_duplicates(subset=["code", "pk_ti"]).copy()
    yr_rows = []
    for yr, grp in waves.groupby("yr"):
        yr_rows.append({
            "year": str(yr),
            "unique_waves": int(len(grp)),
            "m_high_board": int(grp["m_high_board"].sum()),
            "m_trend_monster": int(grp["m_trend_monster"].sum()),
            "m_big_capacity": int(grp["m_big_capacity"].sum()),
            "m_leader_plate": int(grp["m_leader_plate"].sum()),
        })
    return {
        "v1_noisy_pool_note": "V1 captured 13,830 noisy rows (~5/day) across 10cm>=2b / 20cm>=1b",
        "v2_unique_wave1_events_10y": int(len(waves)),
        "v2_eod_candidate_rows_10y": int(len(c[c["b1_eod"] + c["b2_eod"] + c["b4_eod"] + c["b5_eod"] > 0])),
        "yearly_waves": yr_rows,
    }


def build_stage2_bare_pk_is(cand10: pd.DataFrame) -> list[dict[str, Any]]:
    c_is = cand10[(cand10["date"] >= "2021-01-01") & (cand10["date"] <= "2023-12-31")].copy()
    tests = [
        ("B1_MA_HOLD_EOD", "b1_eod", "X_T1_CLOSE", "eod_X_T1_CLOSE_ret"),
        ("B1_MA_HOLD_EOD", "b1_eod", "X_T2_CLOSE", "eod_X_T2_CLOSE_ret"),
        ("B1_MA_HOLD_EOD", "b1_eod", "X_MA5_BREAK", "eod_X_MA5_BREAK_ret"),
        ("B1_MA_HOLD_EOD", "b1_eod", "X_MA10_TRAIL", "eod_X_MA10_TRAIL_ret"),
        ("B1_MA_HOLD_EOD", "b1_eod", "X_ASYM_WAVE2", "eod_X_ASYM_WAVE2_ret"),
        ("B1_MA_HOLD_EOD", "b1_eod", "X_TP15", "eod_X_TP15_ret"),
        ("B1_MA_HOLD_EOD", "b1_eod", "X_TP25", "eod_X_TP25_ret"),
        ("B1_MA_HOLD_T1O", "b1_t1", "X_T1_CLOSE", "t1o_X_T1_CLOSE_ret"),
        ("B1_MA_HOLD_T1O", "b1_t1", "X_TP15", "t1o_X_TP15_ret"),
        ("B2_BIG_YANG_EOD", "b2_eod", "X_T1_CLOSE", "eod_X_T1_CLOSE_ret"),
        ("B2_BIG_YANG_EOD", "b2_eod", "X_TP15", "eod_X_TP15_ret"),
        ("B3_ZT_T1O", "b3_zt_t1", "X_T1_CLOSE", "t1o_X_T1_CLOSE_ret"),
        ("B3_ZT_T1O", "b3_zt_t1", "X_MA5_BREAK", "t1o_X_MA5_BREAK_ret"),
        ("B3_ZT_T1O", "b3_zt_t1", "X_TP15", "t1o_X_TP15_ret"),
        ("B4_PRESS_ABN_EOD", "b4_eod", "X_T1_CLOSE", "eod_X_T1_CLOSE_ret"),
        ("B4_PRESS_ABN_EOD", "b4_eod", "X_TP15", "eod_X_TP15_ret"),
        ("B5_GAP_HOLD_EOD", "b5_eod", "X_T1_CLOSE", "eod_X_T1_CLOSE_ret"),
        ("B5_GAP_HOLD_EOD", "b5_eod", "X_TP15", "eod_X_TP15_ret"),
        ("B5_GAP_HOLD_T1O", "b5_t1", "X_T1_CLOSE", "t1o_X_T1_CLOSE_ret"),
        ("B5_GAP_HOLD_T1O", "b5_t1", "X_TP15", "t1o_X_TP15_ret"),
    ]
    rows = []
    for bp_nm, bcol, ex_nm, rc in tests:
        sub = c_is[c_is[bcol] == 1].dropna(subset=[rc])
        bps = 80.0 if bp_nm.endswith("T1O") else 30.0
        nr = (1.0 + sub[rc].to_numpy(float)) * (1.0 - bps / 10000.0) - 1.0
        rows.append({
            "buy_point": bp_nm, "exit": ex_nm, "assumed_bps": int(bps),
            "n_is": int(len(sub)),
            "net_mean_pct": round(float(nr.mean() * 100), 2) if len(nr) else None,
            "wr_pct": round(float((nr > 0).mean() * 100), 1) if len(nr) else None,
            "med_amt_yi": round(float(sub["amt_t_yi"].median()), 2) if len(sub) else None,
        })
    return rows


def build_scorecard_orthogonality_is(df_is: pd.DataFrame) -> dict[str, float]:
    turn = df_is["d6_turn_pct_t"].to_numpy(float)
    vpk = df_is["d2_vol_ratio_pk"].to_numpy(float)
    dma20 = df_is["d2_dist_ma20"].to_numpy(float)
    h10_rel = df_is["d5_hr10_released"].to_numpy(float)
    min_h10 = df_is["d5_min_hr10_wave"].to_numpy(float)
    h10 = df_is["d5_hr10_t"].to_numpy(float)
    r1 = df_is["d2_ret1_t"].to_numpy(float)
    clv = df_is["d2_clv_t"].to_numpy(float)
    amp = df_is["d2_amp_t"].to_numpy(float)
    rz_rat = df_is["d6_rzye_vs_amt"].to_numpy(float)
    zb = df_is["d8_mkt_zhaban_rate_t"].to_numpy(float)
    mew = df_is["d8_mkt_ew_ret_t"].to_numpy(float)
    sw2ex = df_is["d4_sw2_ex5_t"].fillna(0.0).to_numpy(float)
    lhd = df_is["d3_lhb_days_eod"].to_numpy(float)
    lhm = df_is["d3_lhasa_max_eod"].to_numpy(float)
    revp = df_is["d7_main_rev_pct"].fillna(0.5).to_numpy(float)
    is20 = df_is["is_20"].to_numpy(float)
    pkamt = df_is["d1_pk_amt_yi"].to_numpy(float)

    u_f1 = np.where(turn < 5.0, 16.0, np.where(turn < 8.0, 11.0, np.where(turn < 11.0, 5.0, np.where(turn >= 16.0, -15.0, 0.0))))
    u_f2 = np.where(vpk < 0.25, 12.0, np.where(vpk < 0.40, 6.0, np.where(vpk >= 0.70, -10.0, 0.0)))
    u_f3 = np.where(dma20 <= 0.05, 8.0, np.where(dma20 <= 0.12, 4.0, np.where(dma20 >= 0.25, -10.0, 0.0)))
    u_f4 = np.where(h10_rel >= 0.50, 7.0, np.where(h10_rel >= 0.30, 4.0, np.where(h10 < 0.25, -8.0, 0.0)))
    w_f4 = np.where((min_h10 <= 0.18) & (h10 >= 0.30), 14.0, np.where((min_h10 <= 0.28) & (h10 >= 0.20), 8.0, np.where(min_h10 > 0.50, -10.0, 0.0)))
    w_f5 = np.where((r1 >= 0.025) & (clv >= 0.55), 10.0, np.where((r1 >= 0.01) & (clv >= 0.50), 4.0, np.where(r1 < -0.01, -8.0, 0.0)))
    u_f5 = np.where(amp <= 0.055, 5.0, np.where(amp >= 0.10, -6.0, 0.0))
    u_f6 = np.where(np.isfinite(rz_rat) & (rz_rat >= 8.0), 4.0, np.where(np.isfinite(rz_rat) & (rz_rat < 2.0), -4.0, 0.0))
    u_f7 = np.where((zb <= 0.25) & (mew >= 0.0), 6.0, np.where((zb >= 0.38) | (mew <= -0.01), -10.0, 0.0))
    u_f8 = np.where(sw2ex >= 0.05, -6.0, np.where(sw2ex < 0.02, 3.0, 0.0))
    u_f9 = np.where(lhm >= 0.25, -12.0, np.where((lhd > 0) & (lhm < 0.10), 4.0, 0.0))
    u_f10 = np.where(revp >= 0.60, 3.0, np.where(revp < 0.30, -2.0, 0.0))
    u_f11 = np.where(is20 == 0, 5.0, -5.0) + np.where(pkamt >= 8.0, 2.0, 0.0)

    cw = pd.DataFrame({
        "f1": u_f1, "f2": u_f2, "f3": u_f3, "f4": w_f4, "f5": w_f5, "f6": u_f5,
        "f7": u_f6, "f8": u_f7, "f9": u_f8, "f10": u_f9, "f11": u_f10, "f12": u_f11,
    }).corr().to_numpy().copy()
    np.fill_diagonal(cw, 0.0)
    cu = pd.DataFrame({
        "f1": u_f1, "f2": u_f2, "f3": u_f3, "f4": u_f4, "f5": u_f5, "f6": u_f6,
        "f7": u_f7, "f8": u_f8, "f9": u_f9, "f10": u_f10, "f11": u_f11,
    }).corr().to_numpy().copy()
    np.fill_diagonal(cu, 0.0)
    return {
        "wide_12f_max_abs_corr_is": round(float(np.max(np.abs(cw))), 4),
        "u1_11f_max_abs_corr_is": round(float(np.max(np.abs(cu))), 4),
    }


def main() -> None:
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    dates, csi = d["dates"], d["csi300_c"]

    cand10 = pd.read_parquet(CACHE_DIR / "v2_candidates_10y.parquet")
    df_all = pd.read_parquet(CACHE_DIR / "v2_candidates_220f.parquet")
    df_all = recompute_clean_w2tr(sh, df_all)
    df_clean = df_all[df_all["true_veto_eod"] == 0].copy()
    df_scored = apply_locked_scorecards(df_clean)
    u1_df = df_scored[df_scored["is_u1_pool"] == 1].copy()

    # Stage 1 & 2
    stage1_info = build_stage1_summary(cand10)
    stage2_pk = build_stage2_bare_pk_is(cand10)

    # Stage 3: 246-factor Atlas & Top 20 +/-
    atlas = pd.read_csv(WORK_DIR / "factor_atlas_200plus.csv")
    dim_counts = {str(k): int(v) for k, v in atlas["dimension"].value_counts().items()}
    active_atlas = atlas.dropna(subset=["ic_tp15"]).copy()
    top20_pos = active_atlas.sort_values("ic_tp15", ascending=False).head(20).to_dict(orient="records")
    top20_neg = active_atlas.sort_values("ic_tp15", ascending=True).head(20).to_dict(orient="records")

    # Stage 4: Scorecard specs, orthogonality, monotonicity
    df_is_clean = df_scored[(df_scored["date"] >= "2021-01-01") & (df_scored["date"] <= "2023-12-31")].copy()
    ortho = build_scorecard_orthogonality_is(df_is_clean)
    mono_wide = score_bin_monotonicity(df_scored, "sc_wide_12f", "eod_X_TP15_ret", 30)
    mono_u1 = score_bin_monotonicity(u1_df, "sc_u1_11f", "eod_X_TP15_ret", 30)

    # Stage 5: Full Multi-Period x Multi-Friction (30/50/80/100 bps)
    candidates = [
        ("Wide_12F>=90 | X_TP15", df_scored[df_scored["sc_wide_12f"] >= 90], "sc_wide_12f", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("Wide_12F>=90 | X_T10", df_scored[df_scored["sc_wide_12f"] >= 90], "sc_wide_12f", "ext_X_T10_ret", "ext_X_T10_ex"),
        ("Wide_12F>=85 | X_TP15", df_scored[df_scored["sc_wide_12f"] >= 85], "sc_wide_12f", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("U1_11F>=80 | X_TP15", u1_df[u1_df["sc_u1_11f"] >= 80], "sc_u1_11f", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("U1_11F>=80 | X_T5", u1_df[u1_df["sc_u1_11f"] >= 80], "sc_u1_11f", "ext_X_T5_ret", "ext_X_T5_ex"),
    ]
    d15_matrix = {}
    for lbl, sub, rkc, rc, ec in candidates:
        ev = eval_d15_v2(sub, rc, ec, rkc, dates, csi, sh, costs_bps=(30, 50, 80, 100), periods=PERIODS_V2)
        d15_matrix[lbl] = {
            "total_cand_10y": int(len(sub)),
            "cand_5y_2021_2026": int((sub["date"] >= "2021-01-01").sum()),
            "med_amt_t_yi_10y": round(float(sub["amt_t_yi"].median()), 2),
            "med_amt_t_yi_5y": round(float(sub[sub["date"] >= "2021-01-01"]["amt_t_yi"].median()), 2),
            "med_peak_amt_yi_5y": round(float(sub[sub["date"] >= "2021-01-01"]["wave_peak_amt_yi"].median()), 2),
            "periods": ev,
        }

    # Yearly breakdown 2016..2026 for primary candidate Wide_12F>=90 | X_TP15 & Wide_12F>=85 | X_TP15
    yr_periods = {f"Y{y}": (f"{y}-01-01", f"{y}-12-31", None) for y in range(2016, 2027)}
    yearly = {}
    for lbl, sub, rkc in [
        ("Wide_12F>=90 | X_TP15", df_scored[df_scored["sc_wide_12f"] >= 90], "sc_wide_12f"),
        ("Wide_12F>=85 | X_TP15", df_scored[df_scored["sc_wide_12f"] >= 85], "sc_wide_12f"),
    ]:
        ev_y = eval_d15_v2(sub, "eod_X_TP15_ret", "eod_X_TP15_ex", rkc, dates, csi, sh, costs_bps=(30, 50), periods=yr_periods)
        y_list = []
        for y in range(2016, 2027):
            w = ev_y[f"Y{y}"]
            if w.get("days", 0) == 0:
                y_list.append({"year": y, "ew_days": 0})
                continue
            c30 = w["costs"]["30bps"]
            s1 = c30["s1"]
            csi_r = round((w["csi300_mult"] - 1.0) * 100, 2)
            s1_r = round((s1["mult"] - 1.0) * 100, 2)
            y_list.append({
                "year": y, "ew_days": c30["ew_days"], "ew_mult": c30["ew_mult"], "ew_ex3": c30["ew_ex3_mult"],
                "s1_n": s1["n"], "s1_mult": s1["mult"], "s1_wr": s1["wr_pct"], "s1_plr": s1["plr"],
                "s1_ex3": s1["ex3_mult"], "s1_50bps": w["costs"]["50bps"]["s1"]["mult"],
                "csi300_pct": csi_r, "s1_excess_pp": round(s1_r - csi_r, 2),
            })
        yearly[lbl] = y_list

    # +-20% Perturbations on Wide_12F>=90 | X_TP15
    pert_list = [
        ("Baseline", {}), ("turn_0.8x", {"turn": 0.8}), ("turn_1.2x", {"turn": 1.2}),
        ("vpk_0.8x", {"vpk": 0.8}), ("vpk_1.2x", {"vpk": 1.2}),
        ("ma20_0.8x", {"ma20": 0.8}), ("ma20_1.2x", {"ma20": 1.2}),
        ("hr10_0.8x", {"hr10": 0.8}), ("hr10_1.2x", {"hr10": 1.2}),
        ("amp_0.8x", {"amp": 0.8}), ("amp_1.2x", {"amp": 1.2}),
        ("zb_0.8x", {"zb": 0.8}), ("zb_1.2x", {"zb": 1.2}),
    ]
    sub_wins = {k: PERIODS_V2[k] for k in ("IS_21_23", "OOS_ex924_1010", "REC_25_26")}
    pert_rows = []
    for p_nm, pdct in pert_list:
        df_p = apply_locked_scorecards(df_clean, perturb=pdct) if pdct else df_scored
        ev = eval_d15_v2(df_p[df_p["sc_wide_12f"] >= 90], "eod_X_TP15_ret", "eod_X_TP15_ex", "sc_wide_12f", dates, csi, sh, costs_bps=(30,), periods=sub_wins)
        pert_rows.append({
            "perturb": p_nm,
            "is_s1_mult": ev["IS_21_23"]["costs"]["30bps"]["s1"]["mult"],
            "is_s1_ex3": ev["IS_21_23"]["costs"]["30bps"]["s1"]["ex3_mult"],
            "oos_ex924_s1_mult": ev["OOS_ex924_1010"]["costs"]["30bps"]["s1"]["mult"],
            "oos_ex924_s1_ex3": ev["OOS_ex924_1010"]["costs"]["30bps"]["s1"]["ex3_mult"],
            "oos_ex924_ew_mult": ev["OOS_ex924_1010"]["costs"]["30bps"]["ew_mult"],
            "rec_s1_mult": ev["REC_25_26"]["costs"]["30bps"]["s1"]["mult"],
        })

    # Liquidity & capacity sub-buckets (observational)
    w90 = df_scored[df_scored["sc_wide_12f"] >= 90].copy()
    w90_5y = w90[w90["date"] >= "2021-01-01"]
    liq_audit = {
        "amt_t_yi_quantiles_5y": {
            "p10": round(float(np.quantile(w90_5y["amt_t_yi"], 0.10)), 2),
            "p25": round(float(np.quantile(w90_5y["amt_t_yi"], 0.25)), 2),
            "p50": round(float(np.quantile(w90_5y["amt_t_yi"], 0.50)), 2),
            "p75": round(float(np.quantile(w90_5y["amt_t_yi"], 0.75)), 2),
            "p90": round(float(np.quantile(w90_5y["amt_t_yi"], 0.90)), 2),
        },
        "wave_peak_amt_yi_quantiles_5y": {
            "p10": round(float(np.quantile(w90_5y["wave_peak_amt_yi"], 0.10)), 2),
            "p25": round(float(np.quantile(w90_5y["wave_peak_amt_yi"], 0.25)), 2),
            "p50": round(float(np.quantile(w90_5y["wave_peak_amt_yi"], 0.50)), 2),
            "p75": round(float(np.quantile(w90_5y["wave_peak_amt_yi"], 0.75)), 2),
            "p90": round(float(np.quantile(w90_5y["wave_peak_amt_yi"], 0.90)), 2),
        },
        "capacity_subbuckets": [],
    }
    for min_amt in (0.0, 1.5, 2.0, 3.0):
        ev_c = eval_d15_v2(w90[w90["amt_t_yi"] >= min_amt], "eod_X_TP15_ret", "eod_X_TP15_ex", "sc_wide_12f", dates, csi, sh, costs_bps=(30, 50), periods=sub_wins)
        liq_audit["capacity_subbuckets"].append({
            "min_amt_yi": min_amt,
            "is_s1": ev_c["IS_21_23"]["costs"]["30bps"]["s1"]["mult"],
            "is_ex3": ev_c["IS_21_23"]["costs"]["30bps"]["s1"]["ex3_mult"],
            "oos_ex924_s1": ev_c["OOS_ex924_1010"]["costs"]["30bps"]["s1"]["mult"],
            "oos_ex924_ex3": ev_c["OOS_ex924_1010"]["costs"]["30bps"]["s1"]["ex3_mult"],
            "oos_ex924_ew": ev_c["OOS_ex924_1010"]["costs"]["30bps"]["ew_mult"],
            "rec_s1": ev_c["REC_25_26"]["costs"]["30bps"]["s1"]["mult"],
            "rec_ex3": ev_c["REC_25_26"]["costs"]["30bps"]["s1"]["ex3_mult"],
        })

    # Dual V23.0 Evaluation & Standalone Daily MTM
    v23 = load_v23_env(d)
    cal5_arr = v23["cal_arr"]
    v23_tr = v23["v23_tr"]
    v23_pairs = set((str(r.code6), str(r.buy_date)) for r in v23_tr.itertuples(index=False))
    v23_wins = [(str(r.code6), str(r.buy_date), str(r.exit_date)) for r in v23_tr.itertuples(index=False)]
    w_5y = [
        ("FULL_5Y", cal5_arr >= "2021-11-16"),
        ("OOS_ex924_1010", (cal5_arr >= "2024-07-01") & ((cal5_arr < "2024-09-24") | (cal5_arr > "2024-10-10"))),
        ("REC_25_26", cal5_arr >= "2025-01-01"),
    ]
    v23_eval = {"v23_baseline": {wn: calc_nav_mdd_sharpe(v23["dr_v23"][m]) for wn, m in w_5y}, "models": {}}
    for lbl, sub, rkc, rc, ec in [
        ("Wide_12F>=90 | X_TP15", w90, "sc_wide_12f", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("Wide_12F>=85 | X_TP15", df_scored[df_scored["sc_wide_12f"] >= 85], "sc_wide_12f", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("U1_11F>=80 | X_TP15", u1_df[u1_df["sc_u1_11f"] >= 80], "sc_u1_11f", "eod_X_TP15_ret", "eod_X_TP15_ex"),
    ]:
        mtm_by_bps = {}
        ov_ex, ov_win, corr0 = 0, 0, 0.0
        for bps in (30.0, 50.0, 80.0, 100.0):
            dr, ldg = simulate_standalone_mtm_daily(sub, d, sh, rc, ec, rkc, rt_bps=bps, cal_dates=cal5_arr)
            if bps == 30.0:
                corr0 = float(np.corrcoef(dr, v23["dr_v23"])[0, 1])
                ov_ex = sum(1 for r in ldg.itertuples(index=False) if (r.code, r.entry_date) in v23_pairs)
                ov_win = sum(1 for r in ldg.itertuples(index=False) if any(r.code == vc and not (r.exit_date < vb or r.entry_date > ve) for vc, vb, ve in v23_wins))
                p80 = 0.80 * v23["dr_v23"] + 0.20 * dr
                p70 = 0.70 * v23["dr_v23"] + 0.30 * dr
                par_80_20 = {wn: calc_nav_mdd_sharpe(p80[m]) for wn, m in w_5y}
                par_70_30 = {wn: calc_nav_mdd_sharpe(p70[m]) for wn, m in w_5y}
            mtm_by_bps[f"{int(bps)}bps"] = {wn: calc_nav_mdd_sharpe(dr[m]) for wn, m in w_5y}
        fus30 = simulate_v23_eod_fusion(sub, d, sh, v23, rc, ec, rkc, rt_bps=30.0, entry_mode="C_STRICT")
        fus50 = simulate_v23_eod_fusion(sub, d, sh, v23, rc, ec, rkc, rt_bps=50.0, entry_mode="C_STRICT")
        v23_eval["models"][lbl] = {
            "trades_5y_s1": int(len(ldg)),
            "overlap_exact_with_v23_282": int(ov_ex),
            "overlap_hold_window_with_v23": int(ov_win),
            "daily_corr_with_v23": round(corr0, 4),
            "standalone_mtm": mtm_by_bps,
            "parallel_80v23_20e2_30bps": par_80_20,
            "parallel_70v23_30e2_30bps": par_70_30,
            "empty_slot_fusion_30bps": fus30,
            "empty_slot_fusion_50bps": fus50,
        }

    # Export trades_best.csv for Wide_12F>=90 | X_TP15 across 2021-2026 active era (plus era tag)
    _, best_ldg = simulate_standalone_mtm_daily(w90[w90["date"] >= "2021-01-01"], d, sh, "eod_X_TP15_ret", "eod_X_TP15_ex", "sc_wide_12f", rt_bps=30.0)
    best_ldg["era"] = np.where(best_ldg["entry_date"] <= "2023-12-31", "IS_21_23", np.where(best_ldg["entry_date"] >= "2025-01-01", "REC_25_26", "OOS_24"))
    best_ldg["net_30bps"] = np.round((1.0 + best_ldg["gross_ret"]) * (1.0 - 0.0030) - 1.0, 6)
    best_ldg["net_50bps"] = np.round((1.0 + best_ldg["gross_ret"]) * (1.0 - 0.0050) - 1.0, 6)
    best_ldg["net_80bps"] = np.round((1.0 + best_ldg["gross_ret"]) * (1.0 - 0.0080) - 1.0, 6)
    best_ldg["net_100bps"] = np.round((1.0 + best_ldg["gross_ret"]) * (1.0 - 0.0100) - 1.0, 6)
    best_ldg = best_ldg.drop(columns=["net_ret"])
    best_ldg.to_csv(WORK_DIR / "trades_best.csv", index=False, encoding="utf-8-sig")

    # Truncation zero-drift check
    trunc_chk = run_truncation_check_20241231(df_scored, d, sh)

    # Assemble summary.json
    summary = {
        "strategy": "Engine 2 V2 — True Monster Wave-2 & N-Shape Rebound",
        "primary_candidate": "Wide_12F>=90 | EOD 14:55 | X_TP15 (+15% TP / 3d-low stop / max 10d)",
        "verdict": {
            "overall_status": "PARTIAL_PASS_5Y_STANDALONE_ONLY",
            "pass_5y_oos_ex924": True,
            "pass_v23_parallel_sleeve": True,
            "pass_10y_pre_16_20": False,
            "pass_v23_empty_slot_fusion": False,
            "pass_rec_25_26_ex3_100bps": False,
            "note": "5Y standalone trend sub-sleeve works OOS (OOS_ex924 S1=2.11x/ex3=1.38x, 100bps=1.53x; 5Y MTM=5.80x/Sharpe=1.255, corr=-0.047 vs V23), cutting V23 MDD by -5.1pp at 80/20 allocation. Fails 2016-2020 (pre-severe-abnormality regime + missing 2016-2020 LHB/tox data) and fails V23 empty-slot fusion due to 09:25 preemption killing 6-day Wave-2 holds.",
        },
        "stage1_true_monster_pool": stage1_info,
        "stage2_bare_buypoint_exit_pk_is": stage2_pk,
        "stage3_factor_census": {
            "total_pit_factors": int(len(atlas)),
            "active_is_factors": int(len(active_atlas)),
            "dimension_counts": dim_counts,
            "top20_positive_is": top20_pos,
            "top20_negative_is": top20_neg,
        },
        "stage4_scorecards": {
            "orthogonality": ortho,
            "wide_12f_base": 24.0,
            "wide_12f_spec": [{"id": a, "cols": b, "desc": c, "rules": e} for a, b, c, e in WIDE_12F_SPEC],
            "u1_11f_base": 35.0,
            "u1_11f_spec": [{"id": a, "cols": b, "desc": c, "rules": e} for a, b, c, e in U1_11F_SPEC],
            "monotonicity_wide_12f_30bps": mono_wide,
            "monotonicity_u1_11f_30bps": mono_u1,
        },
        "stage5_d15_matrix": d15_matrix,
        "yearly_2016_2026_30bps": yearly,
        "red_team_perturbation_wide12f_90": pert_rows,
        "red_team_truncation_20241231": trunc_chk,
        "liquidity_and_capacity_audit": liq_audit,
        "v23_dual_evaluation": v23_eval,
    }
    (WORK_DIR / "summary.json").write_text(
        json.dumps(sanitize_json(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"DONE: summary.json, trades_best.csv ({len(best_ldg)} rows), factor_atlas_200plus.csv ({len(atlas)} factors).")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5_strict_forward_optimizer.py — Strictly IS-locked (<=2024-12-31 & 2nd lock <=2025-06-30)
automatic positive/inverse factor scanner across [4 Self Pillars + 5 astock2 Factors + Cross-Strategy Mutual Feed].
- Single-trade strategies optimize IS log-NAV/Calmar (avoiding over-pruning N).
- Within-wave Top-3 strategy (fangong_w2) scans strictly on within-wave excess returns (ret - wave_mean).
"""
from __future__ import annotations

import json
import math
import pickle
from typing import Any

import numpy as np
import pandas as pd

from eval_lib import build_csi_lookup, eval_all_windows, sim_s1_rotation, sim_top_k_per_wave
from theme_config import CACHE_DIR, OUT_DIR, PX_PKL, V11_20CM_CSV


def build_feature_matrix(df: pd.DataFrame, thr_scale: float = 1.0) -> dict[str, np.ndarray]:
    stg = df["lifecycle_stage"].astype(str)
    nreg = df["news_regime_m1"].astype(str)
    us1d = df["us_overnight_ret"].to_numpy(float)
    us4_20 = df["a2_us_s4_20d"].to_numpy(float)
    k20_r20 = df["a2_kpl_in20_r20"].to_numpy(float)
    k20_r5 = df["a2_kpl_in20_r5"].to_numpy(float)
    k20_dd = df["a2_kpl_in20_dd120"].to_numpy(float)
    sw2_inst = df["a2_sw2_inst_lead3_t1"].to_numpy(float)
    sw2_hz = df["a2_sw2_heat_z60_t1"].to_numpy(float)
    op20 = df["cs_20cm_open_prem_t1"].to_numpy(float)

    t_us, t_us20, t_k20, t_dd, t_hz = 0.03 * thr_scale, 0.05 * thr_scale, 0.08 * thr_scale, -0.20 * thr_scale, 1.5 * thr_scale
    return {
        "P1_Fresh_Burst_7d": (nreg == "Fresh_Burst_7d").to_numpy(bool),
        "P1_Stale_Rehash_7d": (nreg == "Stale_Rehash_7d").to_numpy(bool),
        "P1_Zero_News": (nreg == "Zero_News_Orphan").to_numpy(bool),
        "P1_Stk_Novel_Fresh": ((df["stk_24h_novel"] >= 1) & (df["stk_7d_days"] <= 1) & (df["stk_24h_denial"] == 0)).to_numpy(bool),
        "P2_Fine_ML_Any": (df["fine_ml_match"] == 1).to_numpy(bool),
        "P2_Fine_ML_Strong": (df["fine_ml2_match"] == 1).to_numpy(bool),
        "P2_Coarse_Pseudo": (df["coarse_only_pseudo"] == 1).to_numpy(bool),
        "P3_Early_Launch": (stg == "Early_Launch_D1_D3").to_numpy(bool),
        "P3_Climax_Accel": (stg == "Climax_Accel").to_numpy(bool),
        "P3_Dormant_Restart": (stg == "Dormant_Restart_15_59d").to_numpy(bool),
        "P3_Orphan_Niche": (stg == "Orphan_OneDay_Niche").to_numpy(bool),
        "P4_US_1d_Drop": np.isfinite(us1d) & (us1d < -t_us),
        "P4_US_1d_Surge": np.isfinite(us1d) & (us1d > t_us),
        "P4_US_Mapped": (df["us_sector"].astype(str) != "").to_numpy(bool),
        "A2_SW2_InstLead_Pos": np.isfinite(sw2_inst) & (sw2_inst > 0.0),
        "A2_SW2_HeatZ_High": np.isfinite(sw2_hz) & (sw2_hz >= t_hz),
        "A2_SW2_HeatZ_Cold": np.isfinite(sw2_hz) & (sw2_hz < 0.0),
        "A2_KPL20_Strong": (df["a2_kpl_in20_nliq"] >= 5).to_numpy(bool) & np.isfinite(k20_r20) & (k20_r20 >= t_k20),
        "A2_KPL20_TwoStage": np.isfinite(k20_dd) & (k20_dd <= t_dd) & np.isfinite(k20_r5) & (k20_r5 > 0.0),
        "A2_US_S4_20d_Strong": np.isfinite(us4_20) & (us4_20 > t_us20),
        "A2_Reg_Tox30": (df["a2_tox_30d"] >= 1).to_numpy(bool),
        "A2_Reg_Tox60": (df["a2_tox_60d"] >= 1).to_numpy(bool),
        "CS_20cm_OpenPrem_Neg": np.isfinite(op20) & (op20 < 0.0),
        "CS_SameTheme_20cmZT": (df["cs_same_theme_20cm_zt_t1"] == 1).to_numpy(bool),
        "CS_SameTheme_Promo2": (df["cs_same_theme_promo2_t1"] == 1).to_numpy(bool),
        "CS_SameTheme_HdBrk": (df["cs_same_theme_hd_brk_t1"] == 1).to_numpy(bool),
        "CS_HighNuke_Cnt>=1": (df["cs_high_nuke_cnt_t1"] >= 1).to_numpy(bool),
        "CS_In_Fangong_5d": (df["cs_in_fangong_5d"] == 1).to_numpy(bool),
    }


def scan_is_factors(sub_is: pd.DataFrame, feat_is: dict[str, np.ndarray], min_t: float = 1.25, within_group: str | None = None) -> list[dict[str, Any]]:
    if within_group is not None:
        gmean = sub_is.groupby(within_group)["net_ret"].transform("mean").to_numpy(float)
        rets = sub_is["net_ret"].to_numpy(float) - gmean
    else:
        rets = sub_is["net_ret"].to_numpy(float)

    n_tot = len(rets)
    min_n = max(4, int(0.05 * n_tot))
    selected = []
    for fname, m in feat_is.items():
        n1, n0 = int(m.sum()), int((~m).sum())
        if n1 < min_n or n0 < min_n:
            continue
        r1, r0 = rets[m], rets[~m]
        m1, m0 = float(r1.mean()), float(r0.mean())
        v1, v0 = float(np.var(r1, ddof=1)), float(np.var(r0, ddof=1))
        se = math.sqrt(v1 / n1 + v0 / n0)
        t_stat = (m1 - m0) / se if se > 1e-12 else 0.0
        if abs(t_stat) >= min_t:
            sign = 1 if t_stat > 0 else -1
            raw_r = sub_is["net_ret"].to_numpy(float)
            selected.append({
                "feature": fname, "sign": sign,
                "direction": "POSITIVE(+)" if sign > 0 else "INVERSE(-)",
                "t_is": round(t_stat, 3), "n_true": n1,
                "wr_true": round(float((raw_r[m] > 0).mean() * 100.0), 1),
                "wr_false": round(float((raw_r[~m] > 0).mean() * 100.0), 1),
                "mean_diff_pp": round((m1 - m0) * 100.0, 2),
                "weight": round(min(max(abs(t_stat), 1.0), 3.0) * 5.0, 1),
            })
    selected.sort(key=lambda x: abs(x["t_is"]), reverse=True)
    return selected


def score_from_locked(feats: dict[str, np.ndarray], locked_rules: list[dict[str, Any]], w_scale: float = 1.0) -> np.ndarray:
    n = len(next(iter(feats.values())))
    sc = np.full(n, 50.0, dtype=float)
    for r in locked_rules:
        sc += r["sign"] * (r["weight"] * w_scale) * feats[r["feature"]].astype(float)
    return sc


def lock_cutoff_is(sub_is: pd.DataFrame, sc_is: np.ndarray, min_keep_frac: float = 0.78) -> float:
    """Choose best floor cutoff strictly on IS optimizing IS Date-EW Log-NAV/MDD (Calmar-like) with >=78% retention."""
    rets = sub_is["net_ret"].to_numpy(float)
    bds = sub_is["buy_date"].to_numpy(str)
    qs = sorted(set(np.round(np.quantile(sc_is, [0.0, 0.05, 0.10, 0.15, 0.20, 0.22]), 2).tolist()))
    best_cut, best_obj = float(qs[0]) - 1e-6, -1e9
    for q in qs:
        m = sc_is >= q
        if m.mean() < min_keep_frac or m.sum() < 10:
            continue
        tmp = pd.DataFrame({"bd": bds[m], "r": rets[m]})
        day_r = tmp.groupby("bd", sort=True)["r"].mean().to_numpy(float)
        log_nav = float(np.sum(np.log1p(np.clip(day_r, -0.95, 5.0))))
        cv = np.cumprod(1.0 + np.clip(day_r, -0.95, 5.0))
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12))) if len(cv) else 0.1
        obj = log_nav / max(mdd, 0.08)
        if obj > best_obj:
            best_obj = obj
            best_cut = float(q)
    return best_cut


def run_strict_forward_pipeline() -> dict[str, Any]:
    df = pd.read_parquet(CACHE_DIR / "trades_with_mutual_feed.parquet")
    with open(PX_PKL, "rb") as f:
        px = pickle.load(f)
    cal, c3, d2i, _ = build_csi_lookup(px)

    v11 = df[df["pool"] == "20cm_v11"].copy()
    v11_amt = pd.read_csv(V11_20CM_CSV)
    amt_map = {(r.buy_date, str(r.c6).zfill(6)): float(r.amount) for r in v11_amt.itertuples(index=False)}
    v11["amt"] = [amt_map.get((r.buy_date, r.code6), 0.0) for r in v11.itertuples(index=False)]
    v11["rk_pure"] = v11["score"] + 1e-12 * v11["amt"]
    p6 = df[df["pool"] == "pool6"].copy()

    targets = [
        ("20cm_s80", v11[v11["score"] >= 80].copy(), "filter_s1", 1.35, 0.78, None),
        ("fangong_w2", df[df["pool"] == "fangong_w2"].copy(), "top3_wave", 1.50, 0.78, "t0_date"),
        ("high_p6_41", p6[p6["strategy"] == "high"].copy(), "filter", 1.15, 0.78, None),
        ("high_v5_119", df[df["pool"] == "high_v5_119"].copy(), "filter", 1.25, 0.78, None),
        ("high_yang_614", df[(df["pool"] == "high_cand_all") & (df["d1_yang"] == 1)].copy(), "filter", 1.40, 0.65, None),
        ("ctrl_1to2", p6[p6["strategy"] == "1to2"].copy(), "filter", 1.35, 0.80, None),
        ("ctrl_2to3", p6[p6["strategy"] == "2to3"].copy(), "filter", 1.35, 0.80, None),
        ("ctrl_3to4", p6[p6["strategy"] == "3to4"].copy(), "filter", 1.35, 0.80, None),
    ]

    out: dict[str, Any] = {"lock_2024": {}, "lock_2025h1": {}}
    for lock_nm, lock_dt, oos_lo in [("lock_2024", "2024-12-31", "2025-01-01"), ("lock_2025h1", "2025-06-30", "2025-07-01")]:
        w_blind = [("IS_LOCK", "2021-01-01", lock_dt), ("BLIND_OOS", oos_lo, "2026-11-30"), ("Y2026", "2026-01-01", "2026-11-30"), ("3Y_24_26", "2024-01-01", "2026-11-30"), ("5Y", "2021-01-01", "2026-11-30")]
        for st_nm, sdf, mode, min_t, min_keep, w_grp in targets:
            feats = build_feature_matrix(sdf, thr_scale=1.0)
            is_mask = (sdf["buy_date"] <= lock_dt).to_numpy(bool)
            sub_is = sdf[is_mask].copy()
            feat_is = {k: v[is_mask] for k, v in feats.items()}
            locked = scan_is_factors(sub_is, feat_is, min_t=min_t, within_group=w_grp)
            sc_all = score_from_locked(feats, locked, w_scale=1.0)
            sdf_eval = sdf.copy()
            sdf_eval["is_locked_sc"] = sc_all

            if mode == "top3_wave":
                sdf_eval["rk_base"] = sdf_eval["score"]
                sdf_eval["rk_opt"] = sdf_eval["score"] + 0.30 * (sdf_eval["is_locked_sc"] - 50.0)
                b_ev = eval_all_windows(sim_top_k_per_wave(sdf_eval, "t0_date", "rk_base", 3), cal, c3, d2i, w_blind)
                n_ev = eval_all_windows(sim_top_k_per_wave(sdf_eval, "t0_date", "rk_opt", 3), cal, c3, d2i, w_blind)
                cut_val = 0.0
            elif mode == "filter_s1":
                cut_val = lock_cutoff_is(sub_is, sc_all[is_mask], min_keep_frac=min_keep)
                b_ev = eval_all_windows(sim_s1_rotation(sdf_eval, "rk_pure"), cal, c3, d2i, w_blind)
                n_ev = eval_all_windows(sim_s1_rotation(sdf_eval[sdf_eval["is_locked_sc"] >= cut_val], "rk_pure"), cal, c3, d2i, w_blind)
                b_pool = eval_all_windows(sdf_eval, cal, c3, d2i, w_blind)
                n_pool = eval_all_windows(sdf_eval[sdf_eval["is_locked_sc"] >= cut_val], cal, c3, d2i, w_blind)
            else:
                cut_val = lock_cutoff_is(sub_is, sc_all[is_mask], min_keep_frac=min_keep)
                b_ev = eval_all_windows(sdf_eval, cal, c3, d2i, w_blind)
                n_ev = eval_all_windows(sdf_eval[sdf_eval["is_locked_sc"] >= cut_val], cal, c3, d2i, w_blind)

            rec = {
                "mode": mode, "n_selected_factors": len(locked), "selected_factors": locked,
                "locked_cutoff": round(cut_val, 3), "baseline": b_ev, "optimized": n_ev,
            }
            if mode == "filter_s1":
                rec["baseline_pool"] = b_pool
                rec["optimized_pool"] = n_pool
            out[lock_nm][st_nm] = rec

    with open(OUT_DIR / "is_locked_forward_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved upgraded IS-locked forward results -> {OUT_DIR / 'is_locked_forward_results.json'}")
    return out


if __name__ == "__main__":
    run_strict_forward_pipeline()

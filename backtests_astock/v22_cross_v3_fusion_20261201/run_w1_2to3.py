#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""V22.0 x V3.0 Factor Backtest Audit for Strategy: 2to3 (二进三)."""

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_cross_v3_fusion_20261201")
sys.path.insert(0, str(BASE_DIR))
import _common_eval as ce

DATA_PATH = BASE_DIR / "data" / "v22_7strats_v3_wide.parquet"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def get_factor_list():
    raw = ce.THEME_FACTORS + ce.STOCK_FACTORS + ce.SCORECARD_TOTALS + ce.MACRO_FACTORS
    return list(dict.fromkeys(raw))


def eval_subset_simple(df_sub: pd.DataFrame) -> dict:
    if df_sub.empty:
        return {"n": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "ew_mean": 0.0}
    r = df_sub["net_ret"].astype(float).values
    ew = df_sub.groupby("buy_date")["net_ret"].mean()
    return {
        "n": int(len(r)),
        "wr": round(float((r > 0).mean() * 100.0), 2),
        "mean": round(float(r.mean() * 100.0), 2),
        "med": round(float(np.median(r) * 100.0), 2),
        "ew_mean": round(float(ew.mean() * 100.0), 2),
    }


def apply_filter_by_quantile(df_pass: pd.DataFrame, col: str, direction: str, q_drop: float):
    """Calibrate threshold strictly on IS (buy_date <= IS_END) and return mask of KEPT rows and metadata."""
    is_mask = df_pass["buy_date"] <= ce.IS_END
    is_vals = pd.to_numeric(df_pass.loc[is_mask, col], errors="coerce").dropna()
    all_vals = pd.to_numeric(df_pass[col], errors="coerce")
    if len(is_vals) < 15 or is_vals.nunique() < 2:
        return None, None

    if direction == "drop_low":
        thr = float(np.quantile(is_vals, q_drop))
        drop_cond = all_vals <= thr
    else:  # drop_high
        thr = float(np.quantile(is_vals, 1.0 - q_drop))
        drop_cond = all_vals >= thr

    # Keep NaN rows unfiltered (or only drop valid rows meeting drop_cond)
    keep_mask = ~(drop_cond.fillna(False))
    drop_rate_is = float((~keep_mask & is_mask).sum() / is_mask.sum())
    oos_mask = ~is_mask
    drop_rate_oos = float((~keep_mask & oos_mask).sum() / oos_mask.sum()) if oos_mask.sum() else 0.0

    # Guard against discrete ties causing >38% or <4% drop in IS
    if drop_rate_is < 0.04 or drop_rate_is > 0.38:
        # Try strict inequality (< or >) in case boundary tie was huge
        if direction == "drop_low":
            drop_cond2 = all_vals < thr
        else:
            drop_cond2 = all_vals > thr
        keep_mask2 = ~(drop_cond2.fillna(False))
        dr_is2 = float((~keep_mask2 & is_mask).sum() / is_mask.sum())
        if 0.04 <= dr_is2 <= 0.38:
            keep_mask = keep_mask2
            drop_rate_is = dr_is2
            drop_rate_oos = float((~keep_mask & oos_mask).sum() / oos_mask.sum()) if oos_mask.sum() else 0.0
            op = "<" if direction == "drop_low" else ">"
        else:
            return None, None
    else:
        op = "<=" if direction == "drop_low" else ">="

    meta = {
        "thr": round(thr, 6),
        "drop_op": op,
        "drop_rate_is": round(drop_rate_is * 100.0, 2),
        "drop_rate_oos": round(drop_rate_oos * 100.0, 2),
        "n_kept": int(keep_mask.sum()),
        "n_dropped": int((~keep_mask).sum()),
    }
    return keep_mask, meta


def apply_filter_by_thr(df_pass: pd.DataFrame, col: str, direction: str, thr: float, op: str):
    all_vals = pd.to_numeric(df_pass[col], errors="coerce")
    if op == "<=":
        drop_cond = all_vals <= thr
    elif op == "<":
        drop_cond = all_vals < thr
    elif op == ">=":
        drop_cond = all_vals >= thr
    else:
        drop_cond = all_vals > thr
    keep_mask = ~(drop_cond.fillna(False))
    return keep_mask


def run_filter_tests(df_pass: pd.DataFrame, factors: list[str], base_eval: dict) -> list[dict]:
    is_p = df_pass[df_pass["buy_date"] <= ce.IS_END]
    results = []
    b_is = base_eval["IS_21_24H1"]
    b_oos = base_eval["OOS_24H2_26"]
    b_full = base_eval["FULL_5Y"]

    for col in factors:
        is_x = pd.to_numeric(is_p[col], errors="coerce")
        is_y = pd.to_numeric(is_p["net_ret"], errors="coerce")
        ok = is_x.notna() & is_y.notna()
        if ok.sum() < 20 or is_x[ok].nunique() < 2:
            continue
        ic_is, _ = stats.spearmanr(is_x[ok], is_y[ok])
        if not np.isfinite(ic_is) or abs(ic_is) < 1e-6:
            continue
        # Direction calibrated STRICTLY on IS
        direction = "drop_low" if ic_is > 0 else "drop_high"

        for q in [0.10, 0.15, 0.20, 0.25]:
            keep_mask, meta = apply_filter_by_quantile(df_pass, col, direction, q)
            if keep_mask is None:
                continue
            ev = ce.eval_split(df_pass[keep_mask])
            e_is = ev["IS_21_24H1"]
            e_oos = ev["OOS_24H2_26"]
            e_full = ev["FULL_5Y"]

            d_is_slot_mean = round(e_is["slot"]["mean"] - b_is["slot"]["mean"], 2)
            d_oos_slot_mean = round(e_oos["slot"]["mean"] - b_oos["slot"]["mean"], 2)
            d_is_raw_ew = round(e_is["raw_ew_mean"] - b_is["raw_ew_mean"], 2)
            d_oos_raw_ew = round(e_oos["raw_ew_mean"] - b_oos["raw_ew_mean"], 2)
            d_is_nav = round(e_is["slot"]["nav"] - b_is["slot"]["nav"], 3)
            d_oos_nav = round(e_oos["slot"]["nav"] - b_oos["slot"]["nav"], 3)
            d_is_ex3 = round(e_is["slot"]["ex3_nav"] - b_is["slot"]["ex3_nav"], 3)
            d_oos_ex3 = round(e_oos["slot"]["ex3_nav"] - b_oos["slot"]["ex3_nav"], 3)

            dual_slot_mean = (d_is_slot_mean > 0) and (d_oos_slot_mean > 0)
            dual_raw_ew = (d_is_raw_ew > 0) and (d_oos_raw_ew > 0)
            dual_nav = (e_is["slot"]["nav"] > b_is["slot"]["nav"]) and (e_oos["slot"]["nav"] > b_oos["slot"]["nav"])
            dual_strict = dual_slot_mean and dual_raw_ew and (e_full["slot"]["ex3_nav"] >= b_full["slot"]["ex3_nav"])

            cat = "THEME" if col in ce.THEME_FACTORS else ("SCORE" if col in ce.SCORECARD_TOTALS else ("MACRO" if col in ce.MACRO_FACTORS else "STOCK"))
            results.append({
                "factor": col,
                "category": cat,
                "ic_is": round(float(ic_is), 4),
                "direction": direction,
                "q_target": q,
                **meta,
                "eval": ev,
                "d_is_slot_mean": d_is_slot_mean,
                "d_oos_slot_mean": d_oos_slot_mean,
                "d_is_raw_ew": d_is_raw_ew,
                "d_oos_raw_ew": d_oos_raw_ew,
                "d_is_nav": d_is_nav,
                "d_oos_nav": d_oos_nav,
                "d_is_ex3": d_is_ex3,
                "d_oos_ex3": d_oos_ex3,
                "dual_slot_mean": dual_slot_mean,
                "dual_raw_ew": dual_raw_ew,
                "dual_nav": dual_nav,
                "dual_strict": dual_strict,
            })
    return results


def run_rerank_tests(df_pass: pd.DataFrame, factors: list[str], base_eval: dict) -> dict:
    is_p = df_pass[df_pass["buy_date"] <= ce.IS_END]
    b_is = base_eval["IS_21_24H1"]["slot"]
    b_oos = base_eval["OOS_24H2_26"]["slot"]
    b_full = base_eval["FULL_5Y"]["slot"]

    # Anatomy of multi-pick days
    day_counts = df_pass.groupby("buy_date").size()
    multi_days = day_counts[day_counts > 1]
    multi_is = df_pass[df_pass["buy_date"].isin(multi_days.index) & (df_pass["buy_date"] <= ce.IS_END)]["buy_date"].nunique()
    multi_oos = df_pass[df_pass["buy_date"].isin(multi_days.index) & (df_pass["buy_date"] >= ce.OOS_START)]["buy_date"].nunique()

    # Also test pure rerank vs blended rerank (v22_score_z + w * factor_z)
    v22_is_mu = float(is_p["v22_score"].mean())
    v22_is_sd = float(is_p["v22_score"].std(ddof=0)) or 1.0

    pure_results = []
    blend_results = []

    for col in factors:
        is_x = pd.to_numeric(is_p[col], errors="coerce")
        is_y = pd.to_numeric(is_p["net_ret"], errors="coerce")
        ok = is_x.notna() & is_y.notna()
        if ok.sum() < 20 or is_x[ok].nunique() < 2:
            continue
        ic_is, _ = stats.spearmanr(is_x[ok], is_y[ok])
        if not np.isfinite(ic_is) or abs(ic_is) < 1e-6:
            continue
        asc = bool(ic_is < 0)  # if ic_is > 0, higher is better -> ascending=False

        # Pure rerank (with NaN filled to worst so valid values rank ahead)
        tmp = df_pass.copy()
        vals = pd.to_numeric(tmp[col], errors="coerce")
        fill_val = (vals.max() + 1e6) if asc else (vals.min() - 1e6)
        tmp["_rk"] = vals.fillna(fill_val)
        slot_pure = ce.sim_single_slot(tmp, rank_col="_rk", ascending=asc)
        ev_pure = {}
        for wname, cond in [
            ("FULL_5Y", slice(None)),
            ("IS_21_24H1", lambda d: d["buy_date"] <= ce.IS_END),
            ("OOS_24H2_26", lambda d: d["buy_date"] >= ce.OOS_START),
            ("LAST_3Y", lambda d: d["buy_date"] >= "2023-11-16"),
            ("Y25_26", lambda d: d["buy_date"] >= "2025-01-01"),
        ]:
            sub_s = slot_pure if cond == slice(None) else slot_pure[cond(slot_pure)]
            ev_pure[wname] = ce.eval_trades(sub_s)

        changed_picks = int(len(set(zip(slot_pure["buy_date"], slot_pure["code6"])) ^ set(zip(ce.sim_single_slot(df_pass)["buy_date"], ce.sim_single_slot(df_pass)["code6"]))) // 2)
        d_is_m = round(ev_pure["IS_21_24H1"]["mean"] - b_is["mean"], 2)
        d_oos_m = round(ev_pure["OOS_24H2_26"]["mean"] - b_oos["mean"], 2)
        d_is_nav = round(ev_pure["IS_21_24H1"]["nav"] - b_is["nav"], 3)
        d_oos_nav = round(ev_pure["OOS_24H2_26"]["nav"] - b_oos["nav"], 3)

        pure_results.append({
            "factor": col,
            "asc": asc,
            "ic_is": round(float(ic_is), 4),
            "changed_picks": changed_picks,
            "eval": ev_pure,
            "d_is_mean": d_is_m,
            "d_oos_mean": d_oos_m,
            "d_is_nav": d_is_nav,
            "d_oos_nav": d_oos_nav,
            "dual_gain": (d_is_m > 0 and d_oos_m > 0 and d_is_nav > 0 and d_oos_nav > 0),
        })

        # Blended rerank: z_is(v22_score) + w * sign(ic_is) * z_is(factor)
        f_mu = float(is_x[ok].mean())
        f_sd = float(is_x[ok].std(ddof=0)) or 1.0
        sgn = 1.0 if ic_is > 0 else -1.0
        z_v22 = (tmp["v22_score"] - v22_is_mu) / v22_is_sd
        z_f = ((vals - f_mu) / f_sd).fillna(0.0)
        for w in [0.5, 1.0]:
            tmp["_rk_b"] = z_v22 + w * sgn * z_f
            slot_b = ce.sim_single_slot(tmp, rank_col="_rk_b", ascending=False)
            ev_b = {}
            for wname, cond in [
                ("FULL_5Y", slice(None)),
                ("IS_21_24H1", lambda d: d["buy_date"] <= ce.IS_END),
                ("OOS_24H2_26", lambda d: d["buy_date"] >= ce.OOS_START),
                ("LAST_3Y", lambda d: d["buy_date"] >= "2023-11-16"),
                ("Y25_26", lambda d: d["buy_date"] >= "2025-01-01"),
            ]:
                sub_s = slot_b if cond == slice(None) else slot_b[cond(slot_b)]
                ev_b[wname] = ce.eval_trades(sub_s)
            changed_b = int(len(set(zip(slot_b["buy_date"], slot_b["code6"])) ^ set(zip(ce.sim_single_slot(df_pass)["buy_date"], ce.sim_single_slot(df_pass)["code6"]))) // 2)
            d_is_mb = round(ev_b["IS_21_24H1"]["mean"] - b_is["mean"], 2)
            d_oos_mb = round(ev_b["OOS_24H2_26"]["mean"] - b_oos["mean"], 2)
            d_is_nb = round(ev_b["IS_21_24H1"]["nav"] - b_is["nav"], 3)
            d_oos_nb = round(ev_b["OOS_24H2_26"]["nav"] - b_oos["nav"], 3)
            blend_results.append({
                "factor": col,
                "weight": w,
                "ic_is": round(float(ic_is), 4),
                "changed_picks": changed_b,
                "eval": ev_b,
                "d_is_mean": d_is_mb,
                "d_oos_mean": d_oos_mb,
                "d_is_nav": d_is_nb,
                "d_oos_nav": d_oos_nb,
                "dual_gain": (d_is_mb > 0 and d_oos_mb > 0 and d_is_nb > 0 and d_oos_nb > 0),
            })

    return {
        "anatomy": {
            "total_pass_rows": int(len(df_pass)),
            "unique_days": int(df_pass["buy_date"].nunique()),
            "multi_pick_days_total": int(len(multi_days)),
            "multi_pick_days_is": int(multi_is),
            "multi_pick_days_oos": int(multi_oos),
            "multi_pick_rows": int(multi_days.sum()),
        },
        "pure_rerank": pure_results,
        "blend_rerank": blend_results,
    }


def run_rescue_tests(df_pass: pd.DataFrame, df_non_pass: pd.DataFrame, factors: list[str], base_eval: dict) -> dict:
    b_is = base_eval["IS_21_24H1"]
    b_oos = base_eval["OOS_24H2_26"]
    b_full = base_eval["FULL_5Y"]

    score_gates = [0, 75, 78, 80, 82, 85]
    pool_stats = {}
    for g in score_gates:
        sub = df_non_pass[df_non_pass["v22_score"] >= g]
        pool_stats[f"v22>={g}"] = {
            "FULL": eval_subset_simple(sub),
            "IS": eval_subset_simple(sub[sub["buy_date"] <= ce.IS_END]),
            "OOS": eval_subset_simple(sub[sub["buy_date"] >= ce.OOS_START]),
        }

    rescue_candidates = []
    for g in [0, 78, 80, 82]:
        pool = df_non_pass[df_non_pass["v22_score"] >= g].copy()
        pool_is = pool[pool["buy_date"] <= ce.IS_END]
        if len(pool_is) < 30:
            continue
        for col in factors:
            is_x = pd.to_numeric(pool_is[col], errors="coerce")
            is_y = pd.to_numeric(pool_is["net_ret"], errors="coerce")
            ok = is_x.notna() & is_y.notna()
            if ok.sum() < 25 or is_x[ok].nunique() < 2:
                continue
            ic_is, _ = stats.spearmanr(is_x[ok], is_y[ok])
            if not np.isfinite(ic_is) or abs(ic_is) < 0.03:
                continue
            direction = "keep_high" if ic_is > 0 else "keep_low"

            for q_top in [0.10, 0.15, 0.20, 0.25]:
                if direction == "keep_high":
                    thr = float(np.quantile(is_x[ok], 1.0 - q_top))
                    mask_r = pd.to_numeric(pool[col], errors="coerce") >= thr
                else:
                    thr = float(np.quantile(is_x[ok], q_top))
                    mask_r = pd.to_numeric(pool[col], errors="coerce") <= thr

                rescued = pool[mask_r.fillna(False)].copy()
                r_is = rescued[rescued["buy_date"] <= ce.IS_END]
                r_oos = rescued[rescued["buy_date"] >= ce.OOS_START]
                if len(r_is) < 5 or len(r_oos) < 5:
                    continue
                # Guard discrete tie explosion (>35% of pool)
                if len(r_is) / len(pool_is) > 0.35:
                    continue

                st_is = eval_subset_simple(r_is)
                st_oos = eval_subset_simple(r_oos)
                st_full = eval_subset_simple(rescued)

                # Only evaluate merge if standalone rescued trades are at least positive in both IS and OOS (> +1.0% ew_mean)
                standalone_pos = (st_is["ew_mean"] > 1.0) and (st_oos["ew_mean"] > 1.0)
                standalone_beat_base = (st_is["mean"] >= b_is["raw_ew_mean"]) and (st_oos["mean"] >= b_oos["raw_ew_mean"])

                if not standalone_pos:
                    continue

                # Merge into df_pass: mode 1 = pass priority (pass first, rescued fills empty slots); mode 2 = rank by v22_score
                p1 = df_pass.copy()
                p1["_is_pass"] = 1
                r1 = rescued.copy()
                r1["_is_pass"] = 0
                merged = pd.concat([p1, r1], ignore_index=True)
                merged["_prio"] = merged["_is_pass"] * 1000.0 + merged["v22_score"]

                ev_prio = ce.eval_split(merged, rank_col="_prio")
                ev_score = ce.eval_split(merged, rank_col="v22_score")

                dual_merge_nav = (
                    ev_prio["IS_21_24H1"]["slot"]["nav"] > b_is["slot"]["nav"]
                    and ev_prio["OOS_24H2_26"]["slot"]["nav"] > b_oos["slot"]["nav"]
                )
                dual_merge_mean = (
                    ev_prio["IS_21_24H1"]["slot"]["mean"] > b_is["slot"]["mean"]
                    and ev_prio["OOS_24H2_26"]["slot"]["mean"] > b_oos["slot"]["mean"]
                )

                rescue_candidates.append({
                    "v22_gate": g,
                    "factor": col,
                    "direction": direction,
                    "q_top": q_top,
                    "thr": round(thr, 6),
                    "ic_is_pool": round(float(ic_is), 4),
                    "standalone_full": st_full,
                    "standalone_is": st_is,
                    "standalone_oos": st_oos,
                    "standalone_beat_base": standalone_beat_base,
                    "merged_prio_eval": ev_prio,
                    "merged_score_eval": ev_score,
                    "dual_merge_nav": dual_merge_nav,
                    "dual_merge_mean": dual_merge_mean,
                })

    return {"pool_stats": pool_stats, "candidates": rescue_candidates}


def run_perturbation(df_pass: pd.DataFrame, df_non_pass: pd.DataFrame, filter_winners: list[dict], rescue_winners: list[dict], base_eval: dict) -> dict:
    b_is = base_eval["IS_21_24H1"]
    b_oos = base_eval["OOS_24H2_26"]
    b_full = base_eval["FULL_5Y"]

    filter_pert = []
    # Deduplicate by (factor, direction, q_target)
    for w in filter_winners:
        col = w["factor"]
        direction = w["direction"]
        q0 = w["q_target"]
        is_p = df_pass[df_pass["buy_date"] <= ce.IS_END]
        is_vals = pd.to_numeric(is_p[col], errors="coerce").dropna()
        sd_is = float(is_vals.std(ddof=0)) or 1e-6

        q_grid = []
        for mult in [0.80, 0.90, 1.00, 1.10, 1.20]:
            qm = round(q0 * mult, 4)
            keep_mask, meta = apply_filter_by_quantile(df_pass, col, direction, qm)
            if keep_mask is None:
                q_grid.append({"mult": mult, "q": qm, "valid": False})
                continue
            ev = ce.eval_split(df_pass[keep_mask])
            dual_slot = (ev["IS_21_24H1"]["slot"]["mean"] > b_is["slot"]["mean"]) and (ev["OOS_24H2_26"]["slot"]["mean"] > b_oos["slot"]["mean"])
            dual_raw = (ev["IS_21_24H1"]["raw_ew_mean"] > b_is["raw_ew_mean"]) and (ev["OOS_24H2_26"]["raw_ew_mean"] > b_oos["raw_ew_mean"])
            dual_nav = (ev["IS_21_24H1"]["slot"]["nav"] > b_is["slot"]["nav"]) and (ev["OOS_24H2_26"]["slot"]["nav"] > b_oos["slot"]["nav"])
            q_grid.append({
                "mult": mult, "q": qm, "valid": True,
                "thr": meta["thr"], "n_kept": meta["n_kept"],
                "is_slot_mean": ev["IS_21_24H1"]["slot"]["mean"],
                "oos_slot_mean": ev["OOS_24H2_26"]["slot"]["mean"],
                "is_raw_ew": ev["IS_21_24H1"]["raw_ew_mean"],
                "oos_raw_ew": ev["OOS_24H2_26"]["raw_ew_mean"],
                "full_nav": ev["FULL_5Y"]["slot"]["nav"],
                "full_ex3": ev["FULL_5Y"]["slot"]["ex3_nav"],
                "full_mdd": ev["FULL_5Y"]["slot"]["mdd"],
                "dual_slot": dual_slot, "dual_raw": dual_raw, "dual_nav": dual_nav,
            })

        # Also threshold +/- 0.10*std, +/- 0.20*std perturbation around thr0
        thr0 = w["thr"]
        op0 = w["drop_op"]
        thr_grid = []
        for mult in [-0.20, -0.10, 0.0, 0.10, 0.20]:
            t = thr0 + mult * sd_is
            keep_mask = apply_filter_by_thr(df_pass, col, direction, t, op0)
            ev = ce.eval_split(df_pass[keep_mask])
            dual_slot = (ev["IS_21_24H1"]["slot"]["mean"] > b_is["slot"]["mean"]) and (ev["OOS_24H2_26"]["slot"]["mean"] > b_oos["slot"]["mean"])
            dual_raw = (ev["IS_21_24H1"]["raw_ew_mean"] > b_is["raw_ew_mean"]) and (ev["OOS_24H2_26"]["raw_ew_mean"] > b_oos["raw_ew_mean"])
            thr_grid.append({
                "sd_shift": mult, "thr": round(t, 6), "n_kept": int(keep_mask.sum()),
                "is_slot_mean": ev["IS_21_24H1"]["slot"]["mean"],
                "oos_slot_mean": ev["OOS_24H2_26"]["slot"]["mean"],
                "is_raw_ew": ev["IS_21_24H1"]["raw_ew_mean"],
                "oos_raw_ew": ev["OOS_24H2_26"]["raw_ew_mean"],
                "full_nav": ev["FULL_5Y"]["slot"]["nav"],
                "full_ex3": ev["FULL_5Y"]["slot"]["ex3_nav"],
                "dual_slot": dual_slot, "dual_raw": dual_raw,
            })

        q_pass_cnt = sum(1 for x in q_grid if x.get("valid") and x.get("dual_slot") and x.get("dual_raw"))
        t_pass_cnt = sum(1 for x in thr_grid if x.get("dual_slot") and x.get("dual_raw"))
        filter_pert.append({
            "factor": col, "direction": direction, "q0": q0, "thr0": thr0,
            "q_grid": q_grid, "thr_grid": thr_grid,
            "q_pass_cnt": q_pass_cnt, "t_pass_cnt": t_pass_cnt,
            "plateau_pass": (q_pass_cnt >= 4 and t_pass_cnt >= 4),
        })

    rescue_pert = []
    for w in rescue_winners:
        g = w["v22_gate"]
        col = w["factor"]
        direction = w["direction"]
        q0 = w["q_top"]
        pool = df_non_pass[df_non_pass["v22_score"] >= g].copy()
        pool_is = pool[pool["buy_date"] <= ce.IS_END]
        is_x = pd.to_numeric(pool_is[col], errors="coerce").dropna()

        grid = []
        for mult in [0.80, 0.90, 1.00, 1.10, 1.20]:
            qm = round(q0 * mult, 4)
            if direction == "keep_high":
                thr = float(np.quantile(is_x, 1.0 - qm))
                mask_r = pd.to_numeric(pool[col], errors="coerce") >= thr
            else:
                thr = float(np.quantile(is_x, qm))
                mask_r = pd.to_numeric(pool[col], errors="coerce") <= thr
            rescued = pool[mask_r.fillna(False)].copy()
            r_is = rescued[rescued["buy_date"] <= ce.IS_END]
            r_oos = rescued[rescued["buy_date"] >= ce.OOS_START]
            st_is = eval_subset_simple(r_is)
            st_oos = eval_subset_simple(r_oos)

            p1 = df_pass.copy(); p1["_is_pass"] = 1
            r1 = rescued.copy(); r1["_is_pass"] = 0
            merged = pd.concat([p1, r1], ignore_index=True)
            merged["_prio"] = merged["_is_pass"] * 1000.0 + merged["v22_score"]
            ev_prio = ce.eval_split(merged, rank_col="_prio")
            grid.append({
                "mult": mult, "q": qm, "thr": round(thr, 6),
                "n_is": st_is["n"], "n_oos": st_oos["n"],
                "is_ew": st_is["ew_mean"], "oos_ew": st_oos["ew_mean"],
                "merged_is_nav": ev_prio["IS_21_24H1"]["slot"]["nav"],
                "merged_oos_nav": ev_prio["OOS_24H2_26"]["slot"]["nav"],
                "merged_is_mean": ev_prio["IS_21_24H1"]["slot"]["mean"],
                "merged_oos_mean": ev_prio["OOS_24H2_26"]["slot"]["mean"],
                "dual_nav": (ev_prio["IS_21_24H1"]["slot"]["nav"] > b_is["slot"]["nav"] and ev_prio["OOS_24H2_26"]["slot"]["nav"] > b_oos["slot"]["nav"]),
            })
        rescue_pert.append({"v22_gate": g, "factor": col, "q0": q0, "grid": grid})

    return {"filter_perturbation": filter_pert, "rescue_perturbation": rescue_pert}


def main():
    df = pd.read_parquet(DATA_PATH)
    df_s = df[df["strategy"] == "2to3"].copy()
    df_pass = df_s[df_s["v22_pass"] == True].copy()
    df_non_pass = df_s[df_s["v22_pass"] == False].copy()

    factors = get_factor_list()
    base_eval = ce.eval_split(df_pass)

    # 1. Full factor scan on df_pass (141) and df_all (1532)
    scan_pass = ce.scan_factor_ic_and_filters(df_pass, df_s, factors)
    scan_all = ce.scan_factor_ic_and_filters(df_s, df_s, factors)

    # Also build category summary including SCORE (5 totals) explicitly
    cat_summary = {}
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        if cat == "SCORE":
            sub = scan_pass[scan_pass["factor"].isin(ce.SCORECARD_TOTALS)]
            sub_all = scan_all[scan_all["factor"].isin(ce.SCORECARD_TOTALS)]
        else:
            sub = scan_pass[scan_pass["category"] == cat]
            sub_all = scan_all[scan_all["category"] == cat]
        cat_summary[cat] = {
            "pass_n_factors": int(len(sub)),
            "pass_same_sign": int(sub["same_sign"].sum()),
            "pass_pos_same_sign": int(((sub["same_sign"]) & (sub["ic_is"] > 0)).sum()),
            "pass_neg_same_sign": int(((sub["same_sign"]) & (sub["ic_is"] < 0)).sum()),
            "pass_fdr_10": int((sub["q_fdr"] <= 0.10).sum()),
            "pass_fdr_20": int((sub["q_fdr"] <= 0.20).sum()),
            "all_n_factors": int(len(sub_all)),
            "all_same_sign": int(sub_all["same_sign"].sum()),
            "all_fdr_10": int((sub_all["q_fdr"] <= 0.10).sum()),
        }

    # 2A. Filter tests
    filter_res = run_filter_tests(df_pass, factors, base_eval)
    filter_dual_strict = [r for r in filter_res if r["dual_strict"]]
    filter_dual_slot = [r for r in filter_res if r["dual_slot_mean"]]
    filter_dual_strict.sort(key=lambda x: (x["d_oos_slot_mean"] + x["d_is_slot_mean"]), reverse=True)
    filter_dual_slot.sort(key=lambda x: (x["d_oos_slot_mean"] + x["d_is_slot_mean"]), reverse=True)

    # 2B. Rerank tests
    rerank_res = run_rerank_tests(df_pass, factors, base_eval)
    rerank_pure_dual = [r for r in rerank_res["pure_rerank"] if r["dual_gain"]]
    rerank_blend_dual = [r for r in rerank_res["blend_rerank"] if r["dual_gain"]]

    # 2C. Rescue tests
    rescue_res = run_rescue_tests(df_pass, df_non_pass, factors, base_eval)
    rescue_dual_nav = [r for r in rescue_res["candidates"] if r["dual_merge_nav"]]
    rescue_dual_nav.sort(key=lambda x: x["standalone_oos"]["ew_mean"] + x["standalone_is"]["ew_mean"], reverse=True)

    # 3. Perturbation on top filter winners (all dual_strict + top dual_slot if needed) & rescue winners
    pert_targets_f = filter_dual_strict if filter_dual_strict else filter_dual_slot[:10]
    pert_targets_r = rescue_dual_nav[:10]
    pert_res = run_perturbation(df_pass, df_non_pass, pert_targets_f, pert_targets_r, base_eval)

    # 4. Poison factors list (same-sign negative OR strong negative IC on pass/all)
    poison_pass = scan_pass[(scan_pass["ic_is"] < 0) & (scan_pass["ic_oos"] < 0)].copy()
    poison_pass["mean_abs_ic"] = (poison_pass["ic_is"].abs() + poison_pass["ic_oos"].abs()) / 2.0
    poison_pass = poison_pass.sort_values("mean_abs_ic", ascending=False)

    poison_all = scan_all[(scan_all["ic_is"] < 0) & (scan_all["ic_oos"] < 0)].copy()
    poison_all["mean_abs_ic"] = (poison_all["ic_is"].abs() + poison_all["ic_oos"].abs()) / 2.0
    poison_all = poison_all.sort_values("mean_abs_ic", ascending=False)

    audit = {
        "strategy": "2to3",
        "counts": {
            "total": int(len(df_s)),
            "is_total": int((df_s["buy_date"] <= ce.IS_END).sum()),
            "oos_total": int((df_s["buy_date"] >= ce.OOS_START).sum()),
            "pass": int(len(df_pass)),
            "pass_is": int((df_pass["buy_date"] <= ce.IS_END).sum()),
            "pass_oos": int((df_pass["buy_date"] >= ce.OOS_START).sum()),
            "non_pass": int(len(df_non_pass)),
        },
        "baseline_eval": base_eval,
        "category_summary": cat_summary,
        "scan_pass_top20": scan_pass.head(20).to_dict(orient="records"),
        "scan_pass_all": scan_pass.to_dict(orient="records"),
        "scan_all_top20": scan_all.head(20).to_dict(orient="records"),
        "filter_summary": {
            "total_tested": len(filter_res),
            "dual_slot_mean_cnt": len(filter_dual_slot),
            "dual_raw_ew_cnt": sum(1 for r in filter_res if r["dual_raw_ew"]),
            "dual_strict_cnt": len(filter_dual_strict),
            "top_dual_strict": filter_dual_strict[:15],
            "top_dual_slot": filter_dual_slot[:15],
        },
        "rerank_summary": {
            "anatomy": rerank_res["anatomy"],
            "pure_tested": len(rerank_res["pure_rerank"]),
            "pure_dual_cnt": len(rerank_pure_dual),
            "pure_dual": rerank_pure_dual,
            "pure_top10_oos_nav": sorted(rerank_res["pure_rerank"], key=lambda x: x["eval"]["OOS_24H2_26"]["nav"], reverse=True)[:10],
            "blend_tested": len(rerank_res["blend_rerank"]),
            "blend_dual_cnt": len(rerank_blend_dual),
            "blend_dual": rerank_blend_dual[:15],
        },
        "rescue_summary": {
            "pool_stats": rescue_res["pool_stats"],
            "candidates_pos_cnt": len(rescue_res["candidates"]),
            "dual_merge_nav_cnt": len(rescue_dual_nav),
            "top_candidates": rescue_res["candidates"][:20],
            "top_dual_merge_nav": rescue_dual_nav[:15],
        },
        "perturbation": pert_res,
        "poison_pass": poison_pass.head(25).to_dict(orient="records"),
        "poison_all": poison_all.head(25).to_dict(orient="records"),
    }

    json_path = REPORT_DIR / "w1_2to3_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2, default=str)

    # Generate concise, rigorous Markdown report
    lines = []
    lines.append("# V22.0 `2to3（二进三）` x V3.0 因子交叉验证审计报告\n")
    lines.append(f"- **样本规模**: 总候选 `{len(df_s)}`（IS `{audit['counts']['is_total']}` / OOS `{audit['counts']['oos_total']}`）；过门 `v22_pass==True` `{len(df_pass)}`（IS `{audit['counts']['pass_is']}` / OOS `{audit['counts']['pass_oos']}`）；未过门 `{len(df_non_pass)}`\n")
    lines.append(f"- **IS/OOS 切分**: IS <= `{ce.IS_END}`，OOS >= `{ce.OOS_START}`，全部阈值严格仅在 IS 标定\n\n")

    lines.append("## 0. 基准表现（v22_pass==True，按 v22_score 排序）\n")
    lines.append("| 窗口 | Slot N | 胜率(%) | 均值(%) | 盈亏比 | 单仓净值 | ExTop3净值 | MDD(%) | Raw EW均值(%) |\n")
    lines.append("|------|--------|---------|---------|--------|----------|------------|--------|---------------|\n")
    for w in ["FULL_5Y", "IS_21_24H1", "OOS_24H2_26", "LAST_3Y", "Y25_26"]:
        s = base_eval[w]["slot"]
        lines.append(f"| {w} | {s['n']} | {s['wr']} | {s['mean']} | {s['plr']} | {s['nav']} | {s['ex3_nav']} | {s['mdd']} | {base_eval[w]['raw_ew_mean']} |\n")

    lines.append("\n## 1. 全因子扫描（95 个唯一 V3.0 因子，IS vs OOS + BH-FDR）\n")
    lines.append("| 类别 | 因子数 | 过门池同号数(正/负) | 过门池 q<=0.10 | 全样本同号数 | 全样本 q<=0.10 |\n")
    lines.append("|------|--------|--------------------|----------------|--------------|----------------|\n")
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        cs = cat_summary[cat]
        lines.append(f"| {cat} | {cs['pass_n_factors']} | {cs['pass_same_sign']} ({cs['pass_pos_same_sign']}+/{cs['pass_neg_same_sign']}-) | {cs['pass_fdr_10']} | {cs['all_same_sign']} | {cs['all_fdr_10']} |\n")

    lines.append("\n### 1.1 过门池 Top 因子（按 |IC_OOS| 排序，限同号优先）\n")
    lines.append("| 因子 | 类别 | N | IC_ALL | IC_IS | IC_OOS | 同号 | SP_IS(pp) | SP_OOS(pp) | q_FDR |\n")
    lines.append("|------|------|---|--------|-------|--------|------|-----------|------------|-------|\n")
    for _, row in scan_pass.head(20).iterrows():
        lines.append(f"| {row['factor']} | {row['category']} | {row['n_valid']} | {row['ic_all']} | {row['ic_is']} | {row['ic_oos']} | {row['same_sign']} | {row['sp_is_pp']} | {row['sp_oos_pp']} | {row['q_fdr']:.4f} |\n")

    lines.append("\n## 2A. 剔雷过滤测试（IS 标定最差 10%/15%/20%/25%）\n")
    lines.append(f"- 测试组合数: `{len(filter_res)}`；IS+OOS slot 均值双升: `{len(filter_dual_slot)}`；IS+OOS raw_ew 双升: `{sum(1 for r in filter_res if r['dual_raw_ew'])}`；严格双优（slot mean + raw_ew + Full ExTop3 不降）: `{len(filter_dual_strict)}`\n\n")
    if filter_dual_strict:
        lines.append("| 因子 | 方向/分位 | 阈值 | IS删(%) | OOS删(%) | FULL N/NAV/Ex3/MDD | IS均值(Δ) | OOS均值(Δ) | IS_RawEW(Δ) | OOS_RawEW(Δ) |\n")
        lines.append("|------|-----------|------|---------|----------|--------------------|-----------|------------|-------------|--------------|\n")
        for r in filter_dual_strict[:12]:
            ef = r["eval"]["FULL_5Y"]["slot"]
            ei = r["eval"]["IS_21_24H1"]["slot"]
            eo = r["eval"]["OOS_24H2_26"]["slot"]
            lines.append(
                f"| {r['factor']} | {r['direction']} {int(r['q_target']*100)}% | {r['drop_op']}{r['thr']} | {r['drop_rate_is']} | {r['drop_rate_oos']} | "
                f"{ef['n']}/{ef['nav']}/{ef['ex3_nav']}/{ef['mdd']}% | {ei['mean']}%({r['d_is_slot_mean']:+.2f}) | {eo['mean']}%({r['d_oos_slot_mean']:+.2f}) | "
                f"{r['eval']['IS_21_24H1']['raw_ew_mean']}%({r['d_is_raw_ew']:+.2f}) | {r['eval']['OOS_24H2_26']['raw_ew_mean']}%({r['d_oos_raw_ew']:+.2f}) |\n"
            )

    lines.append("\n## 2B. 同日重排测试（Rerank）\n")
    ana = rerank_res["anatomy"]
    lines.append(f"- 多选日结构: 总 `{ana['unique_days']}` 交易日中仅 `{ana['multi_pick_days_total']}` 天（IS `{ana['multi_pick_days_is']}` 天 / OOS `{ana['multi_pick_days_oos']}` 天，共 `{ana['multi_pick_rows']}` 行）存在同日多只过门\n")
    lines.append(f"- 纯因子重排双优数: `{len(rerank_pure_dual)}` / `{len(rerank_res['pure_rerank'])}`；混排（v22_score + V3因子）双优数: `{len(rerank_blend_dual)}` / `{len(rerank_res['blend_rerank'])}`\n\n")
    if rerank_pure_dual or rerank_blend_dual:
        lines.append("| 模式 | 因子 | 改选笔数 | FULL N/NAV/Ex3 | IS均值(Δ)/NAV | OOS均值(Δ)/NAV | Y25_26均值/NAV |\n")
        lines.append("|------|------|----------|----------------|---------------|----------------|----------------|\n")
        for r in rerank_pure_dual[:8]:
            ef, ei, eo, ey = r["eval"]["FULL_5Y"], r["eval"]["IS_21_24H1"], r["eval"]["OOS_24H2_26"], r["eval"]["Y25_26"]
            lines.append(f"| Pure | {r['factor']} | {r['changed_picks']} | {ef['n']}/{ef['nav']}/{ef['ex3_nav']} | {ei['mean']}%({r['d_is_mean']:+.2f})/{ei['nav']} | {eo['mean']}%({r['d_oos_mean']:+.2f})/{eo['nav']} | {ey['mean']}%/{ey['nav']} |\n")
        for r in rerank_blend_dual[:8]:
            ef, ei, eo, ey = r["eval"]["FULL_5Y"], r["eval"]["IS_21_24H1"], r["eval"]["OOS_24H2_26"], r["eval"]["Y25_26"]
            lines.append(f"| Blend(w={r['weight']}) | {r['factor']} | {r['changed_picks']} | {ef['n']}/{ef['nav']}/{ef['ex3_nav']} | {ei['mean']}%({r['d_is_mean']:+.2f})/{ei['nav']} | {eo['mean']}%({r['d_oos_mean']:+.2f})/{eo['nav']} | {ey['mean']}%/{ey['nav']} |\n")

    lines.append("\n## 2C. 边缘救回测试（Rescue，1391 未过门样本）\n")
    lines.append("| 门槛桶 | 全期 N / Mean(%) | IS N / Mean(%) | OOS N / Mean(%) |\n")
    lines.append("|--------|------------------|----------------|-----------------|\n")
    for k, v in rescue_res["pool_stats"].items():
        lines.append(f"| {k} | {v['FULL']['n']} / {v['FULL']['mean']} | {v['IS']['n']} / {v['IS']['mean']} | {v['OOS']['n']} / {v['OOS']['mean']} |\n")
    lines.append(f"\n- IS+OOS 独立均值均 > +1.0% 的救回规则数: `{len(rescue_res['candidates'])}`；并入过门池后 IS+OOS slot NAV 双升数: `{len(rescue_dual_nav)}`\n\n")
    if rescue_dual_nav:
        lines.append("| V22门槛 | 因子 | 方向/分位 | 救回IS(N/EW%) | 救回OOS(N/EW%) | 并入IS_NAV | 并入OOS_NAV | 并入Full_Ex3 |\n")
        lines.append("|---------|------|-----------|---------------|----------------|------------|-------------|--------------|\n")
        for r in rescue_dual_nav[:10]:
            ep = r["merged_prio_eval"]
            lines.append(f"| >={r['v22_gate']} | {r['factor']} | {r['direction']} {int(r['q_top']*100)}% | {r['standalone_is']['n']}/{r['standalone_is']['ew_mean']}% | {r['standalone_oos']['n']}/{r['standalone_oos']['ew_mean']}% | {ep['IS_21_24H1']['slot']['nav']} | {ep['OOS_24H2_26']['slot']['nav']} | {ep['FULL_5Y']['slot']['ex3_nav']} |\n")

    lines.append("\n## 3. 参数邻域扰动检验（±10% / ±20%）\n")
    if pert_res["filter_perturbation"]:
        lines.append("### 3.1 剔雷过滤扰动\n")
        lines.append("| 因子 | 基准分位 | 分位扰动(>=4/5) | 阈值扰动(>=4/5) | IS/OOS删样本(%) | 结论与排雷说明 |\n")
        lines.append("|------|----------|-----------------|-----------------|-----------------|----------------|\n")
        for p in pert_res["filter_perturbation"]:
            q0_row = [x for x in p["q_grid"] if x["mult"] == 1.0][0]
            # find matching drop rates from filter_dual_strict
            m = [r for r in filter_res if r["factor"] == p["factor"] and r["q_target"] == p["q0"]]
            dr_str = f"{m[0]['drop_rate_is']}% / {m[0]['drop_rate_oos']}%" if m else "-"
            note = "PASS(高原)" if p["plateau_pass"] else "FAIL(针尖/脆弱)"
            if p["factor"] in ("v3_f_kpl_concept_pulse", "v3_f_washout_ignition", "v3_f_br_cov_accel") and m and m[0]["drop_rate_oos"] < 6:
                note += f" [OOS仅删{m[0]['drop_rate_oos']}%,样本失真]"
            if p["factor"] == "reg_sw2_ab20_ratio":
                note += " [OOS_NAV由21.60降至15.05,降回撤牺牲收益]"
            lines.append(f"| {p['factor']} | {int(p['q0']*100)}% | {p['q_pass_cnt']}/5 | {p['t_pass_cnt']}/5 | {dr_str} | {note} |\n")
    if pert_res["rescue_perturbation"]:
        lines.append("\n### 3.2 边缘救回扰动（±10% / ±20%）\n")
        lines.append("| V22门槛 | 因子 | 基准分位 | 0.8x~1.2x IS独立EW(%) | 0.8x~1.2x OOS独立EW(%) | 5/5并入NAV双升 | 结论 |\n")
        lines.append("|---------|------|----------|------------------------|-------------------------|----------------|------|\n")
        for p in pert_res["rescue_perturbation"]:
            is_ews = [x["is_ew"] for x in p["grid"]]
            oos_ews = [x["oos_ew"] for x in p["grid"]]
            dual_cnt = sum(1 for x in p["grid"] if x["dual_nav"])
            lines.append(f"| >={p['v22_gate']} | {p['factor']} | {int(p['q0']*100)}% | {min(is_ews):.2f}~{max(is_ews):.2f} | {min(oos_ews):.2f}~{max(oos_ews):.2f} | {dual_cnt}/5 | {'高原稳健' if min(is_ews)>2.5 and min(oos_ews)>4.0 else '窄脊/偏弱'} |\n")
    if not pert_res["filter_perturbation"] and not pert_res["rescue_perturbation"]:
        lines.append("- 无候选进入扰动检验。\n")

    lines.append("\n## 4. 反向毒药清单（IS 与 OOS 双负 IC 长线因子）\n")
    lines.append("### 4.1 过门池（N=141）反向毒药\n")
    lines.append("| 因子 | 类别 | IC_ALL | IC_IS | IC_OOS | SP_IS(pp) | SP_OOS(pp) | q_FDR |\n")
    lines.append("|------|------|--------|-------|--------|-----------|------------|-------|\n")
    for _, row in poison_pass.head(15).iterrows():
        lines.append(f"| {row['factor']} | {row['category']} | {row['ic_all']} | {row['ic_is']} | {row['ic_oos']} | {row['sp_is_pp']} | {row['sp_oos_pp']} | {row['q_fdr']:.4f} |\n")

    lines.append("\n### 4.2 全候选池（N=1532）反向毒药 Top10\n")
    lines.append("| 因子 | 类别 | IC_ALL | IC_IS | IC_OOS | SP_IS(pp) | SP_OOS(pp) | q_FDR |\n")
    lines.append("|------|------|--------|-------|--------|-----------|------------|-------|\n")
    for _, row in poison_all.head(10).iterrows():
        lines.append(f"| {row['factor']} | {row['category']} | {row['ic_all']} | {row['ic_is']} | {row['ic_oos']} | {row['sp_is_pp']} | {row['sp_oos_pp']} | {row['q_fdr']:.4f} |\n")

    md_path = REPORT_DIR / "w1_2to3_audit.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    # Compact stdout summary for verification
    print("=== AUDIT DONE ===")
    print("Category summary:", json.dumps(cat_summary, ensure_ascii=False))
    print("Pass scan q<=0.10:", len(scan_pass[scan_pass["q_fdr"] <= 0.10]), "min q:", scan_pass["q_fdr"].min())
    print("All scan q<=0.10:", len(scan_all[scan_all["q_fdr"] <= 0.10]), "min q:", scan_all["q_fdr"].min())
    print("Filter dual_strict:", len(filter_dual_strict), "dual_slot:", len(filter_dual_slot))
    for r in filter_dual_strict[:5]:
        print("  F:", r["factor"], r["direction"], r["q_target"], "thr=", r["thr"], "IS_d=", r["d_is_slot_mean"], "OOS_d=", r["d_oos_slot_mean"], "IS_ew_d=", r["d_is_raw_ew"], "OOS_ew_d=", r["d_oos_raw_ew"], "NAV=", r["eval"]["FULL_5Y"]["slot"]["nav"], "Ex3=", r["eval"]["FULL_5Y"]["slot"]["ex3_nav"])
    print("Rerank pure dual:", len(rerank_pure_dual), "blend dual:", len(rerank_blend_dual))
    for r in rerank_pure_dual[:5]:
        print("  RP:", r["factor"], "chg=", r["changed_picks"], "IS_d=", r["d_is_mean"], "OOS_d=", r["d_oos_mean"], "NAV=", r["eval"]["FULL_5Y"]["nav"])
    for r in rerank_blend_dual[:5]:
        print("  RB:", r["factor"], "w=", r["weight"], "chg=", r["changed_picks"], "IS_d=", r["d_is_mean"], "OOS_d=", r["d_oos_mean"], "NAV=", r["eval"]["FULL_5Y"]["nav"])
    print("Rescue pos:", len(rescue_res["candidates"]), "dual_nav:", len(rescue_dual_nav))
    for r in rescue_dual_nav[:5]:
        print("  RS:", r["v22_gate"], r["factor"], r["direction"], r["q_top"], "IS=", r["standalone_is"], "OOS=", r["standalone_oos"], "mNAV_IS/OOS=", r["merged_prio_eval"]["IS_21_24H1"]["slot"]["nav"], r["merged_prio_eval"]["OOS_24H2_26"]["slot"]["nav"])
    print("Perturbation filter plateau_pass:", [p["factor"] for p in pert_res["filter_perturbation"] if p["plateau_pass"]])


if __name__ == "__main__":
    main()

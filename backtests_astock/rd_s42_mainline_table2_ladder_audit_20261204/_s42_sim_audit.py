#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s42_sim_audit.py — Variant execution, empty-day refill audit & 50x paired perturbation."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _s42_variants import compute_delta_mask  # noqa: E402
import _v22_engine as v22  # noqa: E402
import step2_run_ladder_legs_audit as s2_lad  # noqa: E402


def apply_variant_pool(
    bundle: dict[str, Any],
    strat: str,
    var_name: str,
    pert: np.ndarray | None = None,
) -> tuple[pd.DataFrame, int]:
    """Return passing standalone pool (with `_sc_use`) and raw trigger count."""
    dev_thr = bundle["dev_thresholds"]

    if strat == "1to2":
        p5y = bundle["pools"]["1to2"]["df_5y"]
        ptf = bundle["pools"]["1to2"]["df_tf"]
        cal_v22 = bundle["pools"]["1to2"]["cal_5y_v22"]

        d5, m5, t5 = compute_delta_mask(p5y, "1to2", var_name, dev_thr, pert)
        sc5 = p5y["orig_score"].to_numpy(float) + d5
        pdf5, _ = v22.eng.cm.sim_strategy("1to2", p5y, sc5, mask=m5, wf_only=False)
        rows = []
        if not pdf5.empty:
            pdf5["sc_adj_clean"] = pdf5["_sc_adj"]
            pdf5["sv_clean"] = pdf5["_sv"]
            for r in pdf5.itertuples(index=False):
                segs = getattr(r, "mtm_5y_030", [])
                pairs30 = [[cal_v22[int(ti)], float(m)] for ti, m in segs if 0 <= int(ti) < len(cal_v22)]
                rows.append({
                    "dt": r.dt, "exit_dt": str(r.exit_date)[:10], "buy_hhmm": int(r.buy_hhmm),
                    "exit_hhmm": int(getattr(r, "exit_hhmm", 1500)), "c6": r.c6,
                    "name": str(getattr(r, "name", r.c6)), "score": float(r.sc_adj_clean),
                    "_sc_use": float(r.sc_adj_clean), "thr_eff": float(r.thr_vec),
                    "net_ret_030": float(r.net_ret_030), "net_ret_080": float(r.net_ret_080),
                    "mtm_pairs_030": pairs30, "sort_key_extra": (float(r.sv_clean - r.sc_adj_clean), 0.0),
                    "open_pct": float(getattr(r, "open_pct", 0.0) or 0.0),
                    "exit_at_open": bool(getattr(r, "exit_at_open", False)), "b_open_h": False,
                    "is_cb_loss": False, "is_untrig": False,
                    "sw2": str(r.sw2), "t4_pct": float(r.t4_pct), "mkt_big_core_net": float(r.mkt_big_core_net),
                })

        dtf, mtf, ttf = compute_delta_mask(ptf, "1to2", var_name, dev_thr, pert)
        sctf = ptf["score"].to_numpy(float) + dtf
        keep_tf = mtf & (sctf >= ptf["thr_eff"].to_numpy(float)) & (~ptf["is_untrig"].to_numpy(bool))
        sub_tf = ptf[keep_tf].copy()
        sub_tf["_sc_use"] = sctf[keep_tf]
        sub_tf["score"] = sctf[keep_tf]
        out = pd.concat([pd.DataFrame(rows), sub_tf], ignore_index=True) if rows or not sub_tf.empty else pd.DataFrame()
        if not out.empty:
            out = out.sort_values(["dt", "_sc_use", "c6"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
        return out, int(t5 + ttf)

    df = bundle["pools"][strat]["df_all"]
    d_sc, m_sc, trig = compute_delta_mask(df, strat, var_name, dev_thr, pert)
    sc_new = df["score"].to_numpy(float) + d_sc
    keep = df["base_mask"].fillna(True).to_numpy(bool) & m_sc & (sc_new >= df["thr_eff"].to_numpy(float)) & (~df["is_untrig"].to_numpy(bool))
    sub = df[keep].copy()
    sub["_sc_use"] = sc_new[keep]
    sub["score"] = sc_new[keep]
    return sub.sort_values(["dt", "_sc_use", "c6"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True), int(trig)


def _vec_stats(arr: np.ndarray) -> dict[str, Any]:
    if len(arr) == 0:
        return {"n": 0, "wr_pct": 0.0, "mean_30bps_pct": 0.0, "ex3_pct": 0.0}
    sr = np.sort(arr)
    ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else float(np.mean(sr) * 100.0)
    return {
        "n": int(len(arr)),
        "wr_pct": round(float(np.mean(arr > 0) * 100.0), 2),
        "mean_30bps_pct": round(float(np.mean(arr) * 100.0), 3),
        "ex3_pct": round(ex3, 3),
    }


def audit_empty_day_and_swap_diffs(
    base_pk: pd.DataFrame,
    var_pk: pd.DataFrame,
    strat: str,
    var_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit newly filled empty days, same-day swaps, and dropped days vs BASE."""
    b_by_dt = {str(r["dt"]): r for r in base_pk.to_dict("records")} if not base_pk.empty else {}
    v_by_dt = {str(r["dt"]): r for r in var_pk.to_dict("records")} if not var_pk.empty else {}
    all_dts = sorted(set(b_by_dt) | set(v_by_dt))

    detail_rows: list[dict[str, Any]] = []
    new_empty_rows: list[dict[str, Any]] = []
    drop_rows: list[dict[str, Any]] = []
    swap_in_rows: list[dict[str, Any]] = []
    swap_out_rows: list[dict[str, Any]] = []

    for dt in all_dts:
        rb = b_by_dt.get(dt)
        rv = v_by_dt.get(dt)
        ep = "hist_2124" if dt <= "2024-12-31" else ("dev_2025" if dt <= "2025-12-31" else "oos_2026")
        if rb is None and rv is not None:
            rec = {
                "strat": strat, "variant": var_name, "epoch": ep, "diff_type": "NEW_EMPTY_DAY_ADD",
                "dt": dt, "c6": rv["c6"], "name": rv["name"], "sw2": rv.get("sw2", ""),
                "t4_pct": round(float(rv.get("t4_pct", 0.5)), 4),
                "score": round(float(rv["_sc_use"]), 2),
                "ret_30bps_pct": round(float(rv["net_ret_030"]) * 100.0, 2),
                "ret_80bps_pct": round(float(rv["net_ret_080"]) * 100.0, 2),
                "base_c6": "", "base_ret_30bps_pct": 0.0,
            }
            detail_rows.append(rec)
            new_empty_rows.append(rv)
        elif rb is not None and rv is None:
            rec = {
                "strat": strat, "variant": var_name, "epoch": ep, "diff_type": "DROPPED_TO_EMPTY",
                "dt": dt, "c6": rb["c6"], "name": rb["name"], "sw2": rb.get("sw2", ""),
                "t4_pct": round(float(rb.get("t4_pct", 0.5)), 4),
                "score": round(float(rb["_sc_use"]), 2),
                "ret_30bps_pct": round(float(rb["net_ret_030"]) * 100.0, 2),
                "ret_80bps_pct": round(float(rb["net_ret_080"]) * 100.0, 2),
                "base_c6": rb["c6"], "base_ret_30bps_pct": round(float(rb["net_ret_030"]) * 100.0, 2),
            }
            detail_rows.append(rec)
            drop_rows.append(rb)
        elif rb is not None and rv is not None and rb["c6"] != rv["c6"]:
            rec = {
                "strat": strat, "variant": var_name, "epoch": ep, "diff_type": "SAME_DAY_SWAP",
                "dt": dt, "c6": rv["c6"], "name": rv["name"], "sw2": rv.get("sw2", ""),
                "t4_pct": round(float(rv.get("t4_pct", 0.5)), 4),
                "score": round(float(rv["_sc_use"]), 2),
                "ret_30bps_pct": round(float(rv["net_ret_030"]) * 100.0, 2),
                "ret_80bps_pct": round(float(rv["net_ret_080"]) * 100.0, 2),
                "base_c6": f"{rb['c6']}({rb['name']})",
                "base_ret_30bps_pct": round(float(rb["net_ret_030"]) * 100.0, 2),
            }
            detail_rows.append(rec)
            swap_in_rows.append(rv)
            swap_out_rows.append(rb)

    def _epoch_pack(rows_l: list[dict[str, Any]]) -> dict[str, Any]:
        out_ep = {}
        for ep, lo, hi in [("hist_2124", "2021-11-16", "2024-12-31"), ("dev_2025", "2025-01-01", "2025-12-31"), ("oos_2026", "2026-01-01", "2026-12-03"), ("full_5y", "2021-11-16", "2026-12-03")]:
            sub = [r for r in rows_l if lo <= str(r["dt"]) <= hi]
            arr30 = np.array([float(r["net_ret_030"]) for r in sub], dtype=float)
            arr80 = np.array([float(r["net_ret_080"]) for r in sub], dtype=float)
            st30 = _vec_stats(arr30)
            st30["mean_80bps_pct"] = round(float(np.mean(arr80) * 100.0), 3) if len(arr80) else 0.0
            out_ep[ep] = st30
        return out_ep

    summary = {
        "new_empty_day_adds": _epoch_pack(new_empty_rows),
        "dropped_to_empty": _epoch_pack(drop_rows),
        "same_day_swap_in": _epoch_pack(swap_in_rows),
        "same_day_swap_out": _epoch_pack(swap_out_rows),
    }
    return detail_rows, summary


def run_50x_perturbation(
    bundle: dict[str, Any],
    strat: str,
    var_name: str,
    base_ev: dict[str, Any],
    n_iter: int = 50,
) -> dict[str, Any]:
    """50 paired parameter perturbations on 21-24, 2025 DEV, and 2026 OOS (30bps & 80bps)."""
    rng = np.random.default_rng(20261204)
    cal, c300, c1k = bundle["cal"], bundle["c300"], bundle["c1k"]
    b_h = base_ev["hist_2124"]["nav"]
    b_d = base_ev["dev_2025"]["nav"]
    b_o30 = base_ev["oos_2026"]["nav"]
    b_o80 = base_ev["oos_2026"]["nav_80bps"]

    beat_h = beat_d = beat_o30 = beat_o80 = beat_both_30 = 0
    o30_navs, o80_navs = [], []
    for _ in range(n_iter):
        pert = np.array([
            rng.uniform(-0.05, 0.05),
            rng.uniform(-0.05, 0.05),
            rng.uniform(0.90, 1.10),
            rng.uniform(0.80, 1.20),
            rng.uniform(0.80, 1.20),
        ], dtype=np.float64)
        sub, _ = apply_variant_pool(bundle, strat, var_name, pert=pert)
        ev = s2_lad._simulate_ladder_single_slot(sub, strat, cal, c300, c1k)
        nh, nd = ev["hist_2124"]["nav"], ev["dev_2025"]["nav"]
        no30, no80 = ev["oos_2026"]["nav"], ev["oos_2026"]["nav_80bps"]
        o30_navs.append(no30)
        o80_navs.append(no80)
        if nh >= b_h:
            beat_h += 1
        if nd >= b_d:
            beat_d += 1
        if no30 >= b_o30:
            beat_o30 += 1
        if no80 >= b_o80:
            beat_o80 += 1
        if (nd >= b_d) and (no30 >= b_o30):
            beat_both_30 += 1

    return {
        "n_iter": n_iter,
        "beat_base_2124_pct": round(beat_h / n_iter * 100.0, 1),
        "beat_base_dev25_pct": round(beat_d / n_iter * 100.0, 1),
        "beat_base_oos26_30bps_pct": round(beat_o30 / n_iter * 100.0, 1),
        "beat_base_oos26_80bps_pct": round(beat_o80 / n_iter * 100.0, 1),
        "beat_both_dev_oos_pct": round(beat_both_30 / n_iter * 100.0, 1),
        "oos_30bps_nav_med": round(float(np.median(o30_navs)), 4),
        "oos_80bps_nav_med": round(float(np.median(o80_navs)), 4),
        "oos_80bps_nav_p10": round(float(np.percentile(o80_navs, 10)), 4),
    }

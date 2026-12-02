#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_step_b_scorecards.py
Locked IS-calibrated Short-Slot Adapter Scorecards (100% zero financials, zero low-vol, zero .BJ).
Shared by Step B8 validation and the production prototype v32_seamless_short_adapter.py.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from pathlib import Path
import numpy as np
import pandas as pd

import _adapter_sim_core as core  # noqa: E402


def compute_short_slot_scores_row(
    pm_hold: np.ndarray,
    fh_cnt: np.ndarray,
    tmv: np.ndarray,
    f_sw2_dd60: np.ndarray,
    f_sw1_zt5: np.ndarray,
    r5: np.ndarray,
    r20: np.ndarray,
    f_clean: np.ndarray,
    op_ret: np.ndarray,
    variant: str = "LEAN",
) -> np.ndarray:
    """
    Compute discrete integer short-slot contrarian-institutional score for a cross-section (1D arrays).
    100% zero financials, zero valuation, zero low-vol.
    """
    c_pm = (
        np.where(pm_hold >= 10.0, 14, np.where(pm_hold >= 5.0, 8, np.where(pm_hold >= 2.0, 3, 0)))
        if variant == "LEAN"
        else np.where(pm_hold >= 8.0, 10, np.where(pm_hold >= 4.0, 6, np.where(pm_hold >= 1.5, 2, 0)))
    )
    c_fh = np.where(fh_cnt >= 150.0, 8, np.where(fh_cnt >= 60.0, 4, 0))
    c_mv = np.where(tmv >= 500.0, 10, np.where(tmv >= 200.0, 5, 0))
    c_dd = np.where(f_sw2_dd60 <= -0.15, 10, np.where(f_sw2_dd60 <= -0.08, 5, 0))
    c_zt = np.where(f_sw1_zt5 <= 0.008, 6, 0)
    c_r5 = np.where(r5 <= -0.03, 5, np.where(r5 > 0.05, -6, 0))
    c_lk = np.where(f_clean >= 0.7, 6, 0)
    c_gp = np.where(op_ret <= 0.0, 4, 0)
    sc = 50 + c_pm + c_fh + c_mv + c_dd + c_zt + c_r5 + c_lk + c_gp
    if variant == "BAL":
        sc = sc + np.where((r20 >= -0.15) & (r20 <= 0.05), 4, np.where(r20 > 0.15, -6, 0))
    return sc.astype(np.int32)


def build_locked_picks(
    env: dict,
    s3_d0_picks: dict[int, list[dict]],
    variant: str = "LEAN",
    thr: int = 94,
    streak_min: int = 2,
    gap_lo: float = -0.03,
    gap_hi: float = 0.015,
    use_s3_d0: bool = True,
    weight_vec: np.ndarray | None = None,
    eligible_days_mask: np.ndarray | None = None,
) -> tuple[dict[int, list[dict]], dict]:
    """Build deterministic causal daily picks over `env` calendar using NF_FULL or NF_TRUNC."""
    nf_dir = env["nf_dir"]
    cal = env["cal"]
    T = env["T"]
    d_mask = eligible_days_mask if eligible_days_mask is not None else env["c_strict_mask"]
    target_days = [t for t in range(1, T - 1) if d_mask[t]]
    if not target_days:
        return {}, {"target_days": 0}

    t_arr = np.array(target_days, dtype=np.int32)
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_ts = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)

    # Strict T-1 empty streak (consecutive non-busy short-term days ending at t-1)
    streak_prev = np.zeros(T, dtype=np.int32)
    cur = 0
    for t in range(T):
        streak_prev[t] = cur
        cur = 0 if env["st_busy"][t] else (cur + 1)
    sp_arr = streak_prev[t_arr]

    _ts = lambda nm, dt=np.float32: np.asarray(np.load(nf_dir / f"{nm}.npy", mmap_mode="r")[nf_ts], dtype=dt)
    ht_ts = _ts("has_trade", bool)
    trad_ts = _ts("tradable_T", bool)
    isst_ts = _ts("is_st", bool)
    gov_ts = _ts("gov_block", bool)
    dl_ts = _ts("days_listed")
    cr_ts = _ts("close_raw")
    a20_ts = _ts("amt20_yi")
    op_t = env["op_ret"][t_arr]
    r5 = _ts("r5")
    r20 = _ts("r20")
    tmv = _ts("total_mv_yi")
    pm_hold = _ts("pm_hold")
    fh_cnt = _ts("fh_cnt")
    f_clean = _ts("f_clean_lockup")
    f_sw2_dd60 = _ts("f_sw2_dd60")
    f_sw1_zt5 = _ts("f_sw1_zt_pct_5d")
    xq5 = _ts("xq_surge_5v60")

    gate = (
        env["non_bj"][None, :] & ht_ts & trad_ts & (~isst_ts) & (~gov_ts)
        & (dl_ts >= 60) & (cr_ts >= 1.2) & (a20_ts >= 3.0)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0)
        & np.isfinite(op_t) & (op_t >= gap_lo) & (op_t <= gap_hi)
        & (r20 <= 0.25) & (xq5 < 2.5)
    )

    picks: dict[int, list[dict]] = {}
    strat_tag = f"{variant}_S{streak_min}_T{thr}{'_S3D0' if use_s3_d0 else ''}"
    for k, t in enumerate(target_days):
        if use_s3_d0 and t in s3_d0_picks:
            picks[t] = list(s3_d0_picks[t])
            continue
        if sp_arr[k] < streak_min:
            continue
        if weight_vec is None:
            sc_row = compute_short_slot_scores_row(
                pm_hold[k], fh_cnt[k], tmv[k], f_sw2_dd60[k], f_sw1_zt5[k],
                r5[k], r20[k], f_clean[k], op_t[k], variant=variant,
            )
        else:
            c_pm = np.where(pm_hold[k] >= 10.0, 14, np.where(pm_hold[k] >= 5.0, 8, np.where(pm_hold[k] >= 2.0, 3, 0))) if variant == "LEAN" else np.where(pm_hold[k] >= 8.0, 10, np.where(pm_hold[k] >= 4.0, 6, np.where(pm_hold[k] >= 1.5, 2, 0)))
            c_fh = np.where(fh_cnt[k] >= 150.0, 8, np.where(fh_cnt[k] >= 60.0, 4, 0))
            c_mv = np.where(tmv[k] >= 500.0, 10, np.where(tmv[k] >= 200.0, 5, 0))
            c_dd = np.where(f_sw2_dd60[k] <= -0.15, 10, np.where(f_sw2_dd60[k] <= -0.08, 5, 0))
            c_zt = np.where(f_sw1_zt5[k] <= 0.008, 6, 0)
            c_r5 = np.where(r5[k] <= -0.03, 5, np.where(r5[k] > 0.05, -6, 0))
            c_lk = np.where(f_clean[k] >= 0.7, 6, 0)
            c_gp = np.where(op_t[k] <= 0.0, 4, 0)
            feats_k = [c_pm, c_fh, c_mv, c_dd, c_zt, c_r5, c_lk, c_gp]
            if variant == "BAL":
                feats_k.append(np.where((r20[k] >= -0.15) & (r20[k] <= 0.05), 4, np.where(r20[k] > 0.15, -6, 0)))
            sc_row = (50 + np.round(np.sum([w * f for w, f in zip(weight_vec, feats_k)], axis=0))).astype(np.int32)

        mk = gate[k] & (sc_row >= thr)
        if not mk.any():
            continue
        js = np.flatnonzero(mk)
        ord_i = np.lexsort((-a20_ts[k, js], f_sw2_dd60[k, js], -sc_row[js]))[:3]
        picks[t] = [{
            "j": int(js[i]), "code": str(env["codes"][js[i]]), "name": str(env["codes"][js[i]]),
            "strat": strat_tag, "slice_tag": strat_tag, "score": float(sc_row[js[i]]),
        } for i in ord_i]

    return picks, {"target_days": len(target_days), "n_pick_days": len(picks), "gate": gate, "t_arr": t_arr, "sp_arr": sp_arr}


def load_s3_d0_picks(env: dict, nf_dir: Path, bundle_dir: Path, cutoff_str: str | None = None) -> dict[int, list[dict]]:
    """Extract V3.2 S3 fresh D0 picks cleanly from _v32_sim_engine."""
    import sys
    sys.path.insert(0, str(core.SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))
    sys.path.insert(0, str(core.SIM / "backtests_astock2/v32_midday_extension_audit_20261202"))
    import _v32_sim_engine as vs
    ctx = vs.load_v32_context(nf_dir, bundle_dir, cutoff_str=cutoff_str)
    s3_res, _ = vs.sim_v32(ctx, strat_spec={"S3": vs.V32_SPEC["S3"]}, mode="PURE_TIME_NO_SL",
                           arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    out: dict[int, list[dict]] = {}
    for tr in s3_res["trades"].itertuples(index=False):
        t_ad = env["d2i"].get(str(tr.entry_date), -1)
        j_ad = env["c2j"].get(str(tr.code).zfill(6), -1)
        if t_ad >= 0 and j_ad >= 0 and env["ht"][t_ad, j_ad] and env["buy_d"][t_ad, j_ad]:
            op_g = float(env["op_ret"][t_ad, j_ad]) if np.isfinite(env["op_ret"][t_ad, j_ad]) else 0.0
            if -0.04 <= op_g <= 0.04:
                out.setdefault(t_ad, []).append({
                    "j": j_ad, "code": str(tr.code).zfill(6), "name": str(tr.name),
                    "strat": "S3_D0", "slice_tag": "S3_D0", "score": float(tr.score),
                })
    return out

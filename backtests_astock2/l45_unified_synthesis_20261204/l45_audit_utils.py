#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l45_audit_utils.py — Truncation parity, dual-baseline VAULT trade diffs & MC50 perturber for L4.5."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from l45_common import (
    B1_SPEC, IS_LO, VLT_LO, build_l45_bundle,
)
from l45_schemes import apply_l45_scheme
from l45_queue_ops import build_l45_queue, build_row_maps
from l43_sim_engine import run_l43_sim


def verify_l45_trunc_parity(
    specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Verify <= 2024-12-31 physical truncation parity across ALL L4.5 schemes."""
    b_tr = build_l45_bundle("2024-12-31", "trunc")
    rmaps_tr = build_row_maps(b_tr, b_tr["sc0"] >= 90.0)
    out: dict[str, Any] = {}
    for eid, sp in specs.items():
        sc, tier, tk = apply_l45_scheme(b_tr, sp)
        qd = build_l45_queue(b_tr, sc, tier, tk, sp, rmaps_tr, "2024-12-31")
        rt = run_l43_sim(
            b_tr["px"], qd, b_tr["ma5"], b_tr["ctx43"], b_tr["max_sc"],
            IS_LO, "2024-12-31", 30.0, B1_SPEC["thr"], sp["exit"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"],
        )
        tr_t = rt["trades"]
        tr_t = tr_t[tr_t["exit_reason"] != "HOLDING_OPEN_EOD"] if not tr_t.empty else tr_t
        tr_f = full_trades[eid]
        tr_f = tr_f[(tr_f["exit_date"].astype(str) <= "2024-12-31") & (tr_f["exit_reason"] != "HOLDING_OPEN_EOD")] if not tr_f.empty else tr_f

        same_n = len(tr_t) == len(tr_f)
        max_d, same_tk, same_dt = 0.0, False, False
        if same_n and len(tr_t) > 0:
            same_tk = bool((tr_t["code"].to_numpy() == tr_f["code"].to_numpy()).all())
            same_dt = bool((tr_t["entry_date"].to_numpy() == tr_f["entry_date"].to_numpy()).all())
            max_d = float(np.max(np.abs(tr_t["ret"].to_numpy(float) - tr_f["ret"].to_numpy(float))))
        out[eid] = {
            "n_trunc": int(len(tr_t)), "n_full": int(len(tr_f)),
            "exact_match": bool(same_n and same_tk and same_dt and max_d < 1e-6),
            "max_ret_diff": round(max_d, 8),
        }
    return out


def build_vault_trades_diff_l45(
    specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Record every VAULT trade (>= 2025-07-01) differing from BOTH E0 and C2."""
    rows: list[dict[str, Any]] = []
    for ref_eid in ("E0", "C2"):
        tr_ref = full_trades[ref_eid]
        v_ref = tr_ref[tr_ref["entry_date"].astype(str) >= VLT_LO].copy().reset_index(drop=True)
        ref_by_date = {str(r.entry_date): r for r in v_ref.itertuples(index=False)}
        for eid in specs:
            if eid == ref_eid:
                continue
            tr_x = full_trades[eid]
            vx = tr_x[tr_x["entry_date"].astype(str) >= VLT_LO].copy().reset_index(drop=True)
            x_by_date = {str(r.entry_date): r for r in vx.itertuples(index=False)}
            for ed in sorted(set(ref_by_date) | set(x_by_date)):
                r0, rx = ref_by_date.get(ed), x_by_date.get(ed)
                if r0 is not None and rx is not None:
                    c0, cx = str(r0.code).zfill(6), str(rx.code).zfill(6)
                    if c0 == cx:
                        same_ex = (
                            str(r0.exit_date) == str(rx.exit_date)
                            and int(r0.hold_days) == int(rx.hold_days)
                            and abs(float(r0.ret_pct) - float(rx.ret_pct)) < 1e-6
                            and str(r0.exit_reason) == str(rx.exit_reason)
                        )
                        if same_ex:
                            continue
                        diff_type = "SAME_ENTRY_DIFF_EXIT"
                    else:
                        diff_type = "SAME_DAY_SWAP"
                    rows.append({
                        "ref_eid": ref_eid, "eid": eid, "diff_type": diff_type, "entry_date": ed,
                        "ref_code": c0, "ref_name": str(r0.name), "ref_strat": str(r0.strat), "ref_sw2": str(r0.sw2),
                        "ref_score": round(float(r0.score), 2), "ref_hold": int(r0.hold_days),
                        "ref_ret_pct": float(r0.ret_pct), "ref_reason": str(r0.exit_reason),
                        "new_code": cx, "new_name": str(rx.name), "new_strat": str(rx.strat), "new_sw2": str(rx.sw2),
                        "new_score": round(float(rx.score), 2), "new_hold": int(rx.hold_days),
                        "new_ret_pct": float(rx.ret_pct), "new_reason": str(rx.exit_reason),
                        "ret_diff_pp": round(float(rx.ret_pct) - float(r0.ret_pct), 2),
                    })
                elif r0 is not None:
                    rows.append({
                        "ref_eid": ref_eid, "eid": eid, "diff_type": "REF_ONLY_SKIPPED", "entry_date": ed,
                        "ref_code": str(r0.code).zfill(6), "ref_name": str(r0.name), "ref_strat": str(r0.strat), "ref_sw2": str(r0.sw2),
                        "ref_score": round(float(r0.score), 2), "ref_hold": int(r0.hold_days),
                        "ref_ret_pct": float(r0.ret_pct), "ref_reason": str(r0.exit_reason),
                        "new_code": "", "new_name": "", "new_strat": "", "new_sw2": "",
                        "new_score": np.nan, "new_hold": np.nan, "new_ret_pct": np.nan, "new_reason": "NOT_ENTERED",
                        "ret_diff_pp": round(-float(r0.ret_pct), 2),
                    })
                else:
                    rows.append({
                        "ref_eid": ref_eid, "eid": eid, "diff_type": "NEW_SLOT_DOMINO", "entry_date": ed,
                        "ref_code": "", "ref_name": "", "ref_strat": "", "ref_sw2": "",
                        "ref_score": np.nan, "ref_hold": np.nan, "ref_ret_pct": np.nan, "ref_reason": "NOT_IN_REF",
                        "new_code": str(rx.code).zfill(6), "new_name": str(rx.name), "new_strat": str(rx.strat), "new_sw2": str(rx.sw2),
                        "new_score": round(float(rx.score), 2), "new_hold": int(rx.hold_days),
                        "new_ret_pct": float(rx.ret_pct), "new_reason": str(rx.exit_reason),
                        "ret_diff_pp": round(float(rx.ret_pct), 2),
                    })
    return pd.DataFrame(rows)


def perturb_l45_spec(sp: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply neutral +-10% joint parameter perturbation across L4.5 entry & exit thresholds."""
    cfg = dict(sp["cfg"])
    ex = dict(sp["exit"])
    ex["harv_pk"] = float(ex.get("harv_pk", 0.20)) * float(rng.uniform(0.9, 1.1))
    ex["harv_dd"] = float(ex.get("harv_dd", 0.09)) * float(rng.uniform(0.9, 1.1))
    for k, dv in (
        ("m1_t4", 35.0), ("m1_sw", 0.50), ("m1_mk_t4", 60.0), ("m1_mk_t2", 55.0),
        ("a1_top_rk", 0.80), ("w_op", 0.40), ("w_zt", 0.30), ("w_t4", 0.30),
        ("rot_amp_min", 0.030), ("rot_beta_min", 0.70), ("soft_beta_min", 0.80),
        ("pol_vega_min", 1.05), ("ct_gap", 3.0), ("ct_d1", 35.0), ("ct_d2", 48.0),
    ):
        if k in cfg:
            cfg[k] = float(cfg.get(k, dv)) * float(rng.uniform(0.9, 1.1))
    return {"label": sp["label"], "cfg": cfg, "exit": ex}, ex

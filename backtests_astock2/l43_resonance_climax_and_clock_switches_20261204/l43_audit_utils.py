#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l43_audit_utils.py — Truncation parity, VAULT trade diff, and neutral MC perturbation helpers for L4.3."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L43_DIR = Path(__file__).resolve().parent
if str(L43_DIR) not in sys.path:
    sys.path.insert(0, str(L43_DIR))

from l43_common import (  # noqa: E402
    B1_SPEC, IS_LO, VLT_LO, adjust_entry_scores, build_l43_ctx,
    compute_daily_max_nonclx_sc, compute_row_sw2_flags, load_l41_pool,
    load_px_hub, prepare_l41_extras, prepare_w10_features, score_l41_scheme,
)
from l43_sim_engine import (  # noqa: E402
    build_l41_queue, eval_single_signal_l43, prepare_ma5, run_l43_sim,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def verify_l43_trunc_parity(
    specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Verify <= 2024-12-31 physical truncation parity across ALL L4.3 schemes."""
    px_tr = load_px_hub("2024-12-31")
    df_tr = load_l41_pool("trunc")
    feat_tr = prepare_w10_features(df_tr, px_tr)
    ext_tr = prepare_l41_extras(df_tr)
    sc_base, hd_base, br_base, rc_base, tr_base = score_l41_scheme(feat_tr, ext_tr, B1_SPEC)
    ma5_tr = prepare_ma5(px_tr)
    ctx_tr = build_l43_ctx(px_tr, "2024-12-31")
    flags_tr = compute_row_sw2_flags(df_tr, ctx_tr)
    max_sc_base = compute_daily_max_nonclx_sc(df_tr, sc_base, flags_tr["is_climax"], ctx_tr["T"], B1_SPEC["thr"])

    out: dict[str, Any] = {}
    for eid, sp in specs.items():
        sc_cur = adjust_entry_scores(sc_base, flags_tr, sp["entry"])
        max_sc_cur = max_sc_base if sp["entry"]["entry_mode"] == "none" else compute_daily_max_nonclx_sc(df_tr, sc_cur, flags_tr["is_climax"], ctx_tr["T"], B1_SPEC["thr"])
        qd_t = build_l41_queue(df_tr, px_tr, sc_cur, B1_SPEC["thr"], hd_base, br_base, feat_tr["tie_ortho"], rc_base, tier_arr=tr_base, end_cutoff="2024-12-31")
        rt = run_l43_sim(px_tr, qd_t, ma5_tr, ctx_tr, max_sc_cur, IS_LO, "2024-12-31", 30.0, B1_SPEC["thr"], sp["exit"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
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
        out[eid] = {"n_trunc": int(len(tr_t)), "n_full": int(len(tr_f)), "exact_match": bool(same_n and same_tk and same_dt and max_d < 1e-6), "max_ret_diff": round(max_d, 8)}
    return out


def build_vault_trades_diff(
    px: dict[str, Any], ma5_arr: np.ndarray, ctx: dict[str, Any],
    max_sc_map: dict[str, np.ndarray], specs: dict[str, dict[str, Any]],
    full_trades: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Record every VAULT trade (>= 2025-07-01) that differs from E0 across all L4.3 schemes."""
    tr_e0 = full_trades["E0"]
    v0 = tr_e0[tr_e0["entry_date"].astype(str) >= VLT_LO].copy().reset_index(drop=True)
    e0_map = {(str(r.entry_date), str(r.code).zfill(6)): r for r in v0.itertuples(index=False)}

    # Pre-evaluate E0 VAULT entries under each scheme's exit rule (paired exit mirror)
    ent_v = v0["ent_t"].to_numpy(np.int32)
    jj_v = np.array([px["c2m"][str(c).zfill(6)] for c in v0["code"]], dtype=np.int32)
    h_v = np.array([{"POL": 15, "US": 20, "SG": 10, "PB": 10, "ROT": 8}[s] for s in v0["strat"]], dtype=np.int16)
    e0_idx_map = {(str(r.entry_date), str(r.code).zfill(6)): i for i, r in v0.iterrows()}

    rows: list[dict[str, Any]] = []
    for eid, sp in specs.items():
        if eid == "E0":
            continue
        p_rets, p_holds, p_rsns = eval_single_signal_l43(px, ma5_arr, ctx, max_sc_map[eid], ent_v, jj_v, h_v, sp["exit"])
        tr_x = full_trades[eid]
        vx = tr_x[tr_x["entry_date"].astype(str) >= VLT_LO].copy().reset_index(drop=True)
        x_map = {(str(r.entry_date), str(r.code).zfill(6)): r for r in vx.itertuples(index=False)}

        all_keys = sorted(set(e0_map.keys()) | set(x_map.keys()))
        for k in all_keys:
            r0 = e0_map.get(k)
            rx = x_map.get(k)
            if r0 is not None and rx is not None:
                same_exit = (
                    str(r0.exit_date) == str(rx.exit_date)
                    and int(r0.hold_days) == int(rx.hold_days)
                    and abs(float(r0.ret_pct) - float(rx.ret_pct)) < 1e-6
                    and str(r0.exit_reason) == str(rx.exit_reason)
                )
                if same_exit:
                    continue
                idx0 = e0_idx_map[k]
                rows.append({
                    "eid": eid, "diff_type": "SAME_ENTRY_DIFF_EXIT",
                    "entry_date": k[0], "code": k[1], "name": str(r0.name), "strat": str(r0.strat),
                    "sw2": str(r0.sw2), "score_e0": round(float(r0.score), 2), "score_new": round(float(rx.score), 2),
                    "e0_exit_date": str(r0.exit_date), "e0_hold_days": int(r0.hold_days),
                    "e0_ret_pct": float(r0.ret_pct), "e0_reason": str(r0.exit_reason),
                    "new_exit_date": str(rx.exit_date), "new_hold_days": int(rx.hold_days),
                    "new_ret_pct": float(rx.ret_pct), "new_reason": str(rx.exit_reason),
                    "ret_diff_pp": round(float(rx.ret_pct) - float(r0.ret_pct), 2),
                    "paired_exit_hold": int(p_holds[idx0]),
                    "paired_exit_ret_pct": round(float(p_rets[idx0]) * 100.0, 2),
                    "paired_exit_reason": str(p_rsns[idx0]),
                })
            elif r0 is not None and rx is None:
                idx0 = e0_idx_map[k]
                rows.append({
                    "eid": eid, "diff_type": "E0_ONLY_SKIPPED",
                    "entry_date": k[0], "code": k[1], "name": str(r0.name), "strat": str(r0.strat),
                    "sw2": str(r0.sw2), "score_e0": round(float(r0.score), 2), "score_new": np.nan,
                    "e0_exit_date": str(r0.exit_date), "e0_hold_days": int(r0.hold_days),
                    "e0_ret_pct": float(r0.ret_pct), "e0_reason": str(r0.exit_reason),
                    "new_exit_date": "", "new_hold_days": np.nan, "new_ret_pct": np.nan, "new_reason": "NOT_ENTERED",
                    "ret_diff_pp": round(-float(r0.ret_pct), 2),
                    "paired_exit_hold": int(p_holds[idx0]),
                    "paired_exit_ret_pct": round(float(p_rets[idx0]) * 100.0, 2),
                    "paired_exit_reason": str(p_rsns[idx0]),
                })
            elif rx is not None and r0 is None:
                rows.append({
                    "eid": eid, "diff_type": "NEW_SLOT_DOMINO",
                    "entry_date": k[0], "code": k[1], "name": str(rx.name), "strat": str(rx.strat),
                    "sw2": str(rx.sw2), "score_e0": np.nan, "score_new": round(float(rx.score), 2),
                    "e0_exit_date": "", "e0_hold_days": np.nan, "e0_ret_pct": np.nan, "e0_reason": "NOT_IN_E0",
                    "new_exit_date": str(rx.exit_date), "new_hold_days": int(rx.hold_days),
                    "new_ret_pct": float(rx.ret_pct), "new_reason": str(rx.exit_reason),
                    "ret_diff_pp": round(float(rx.ret_pct), 2),
                    "paired_exit_hold": np.nan, "paired_exit_ret_pct": np.nan, "paired_exit_reason": "",
                })
    return pd.DataFrame(rows)


def perturb_l43_spec(sp: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply neutral +-10% joint parameter perturbation to L4.3 entry and exit specs."""
    ent = dict(sp["entry"])
    ex = dict(sp["exit"])
    ex["harv_pk"] = float(ex.get("harv_pk", 0.20)) * float(rng.uniform(0.9, 1.1))
    ex["harv_dd"] = float(ex.get("harv_dd", 0.09)) * float(rng.uniform(0.9, 1.1))

    if ent.get("entry_mode") in ("a1_veto", "a2_soft"):
        for k, dv in (("clx_ex10_hi", 0.10), ("clx_amt_hi", 2.2), ("clx_ex10_lo", 0.05), ("clx_amt_lo", 2.5),
                      ("pen_clx", 6.0), ("pen_iw", 4.0), ("pen_brk", 3.0), ("pen_cap", 8.0), ("info_thr", 55.0)):
            ent[k] = float(ent.get(k, dv)) * float(rng.uniform(0.9, 1.1))

    em = str(ex.get("exit_mode", "e0"))
    if em in ("b1_harvest", "b3_combo") or ex.get("use_b1", False):
        for k, dv in (("b1_min_ret", 0.08), ("b1_ex10", 0.10), ("b1_amts", 2.2), ("b1_t1i", 55.0)):
            ex[k] = float(ex.get(k, dv)) * float(rng.uniform(0.9, 1.1))
    if em in ("b2_extend", "b3_combo") or ex.get("use_b2", False):
        for k, dv in (("b2_min_ret", 0.05), ("b2_t4", 65.0), ("b2_t2", 60.0), ("b2_max_amts", 2.0), ("b2_stop_amts", 2.2)):
            ex[k] = float(ex.get(k, dv)) * float(rng.uniform(0.9, 1.1))
    if em == "c_switch" or float(ex.get("switch_sc", 0.0)) > 0.0:
        sw0 = float(ex.get("switch_sc", 105.0))
        ex["switch_sc"] = 95.0 + (sw0 - 95.0) * float(rng.uniform(0.9, 1.1))
        mr0 = float(ex.get("stag_max_ret", 0.02))
        ex["stag_max_ret"] = mr0 * float(rng.uniform(0.9, 1.1)) if abs(mr0) > 1e-6 else float(rng.uniform(-0.005, 0.005))
    return ent, ex

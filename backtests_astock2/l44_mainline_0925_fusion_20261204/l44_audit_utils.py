#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44_audit_utils.py — 2024/12/31 truncation parity and VAULT trade-diff auditor for L4.4."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L44_DIR = Path(__file__).resolve().parent
if str(L44_DIR) not in sys.path:
    sys.path.insert(0, str(L44_DIR))

from l44_common import (  # noqa: E402
    B1_SPEC, IS_LO, VLT_LO, build_l43_ctx, build_l44_ctx, compute_best_comp_rk,
    compute_daily_max_nonclx_sc, compute_row_sw2_flags, extract_row_0925_feats,
    load_l41_pool, load_px_hub, prepare_l41_extras, prepare_w10_features,
    score_l41_scheme,
)
from l44_schemes import apply_l44_scheme  # noqa: E402
from l43_sim_engine import build_l41_queue, prepare_ma5, run_l43_sim  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def verify_l44_trunc_parity(
    specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Verify <= 2024-12-31 physical truncation parity across ALL L4.4 schemes."""
    px_tr = load_px_hub("2024-12-31")
    df_tr = load_l41_pool("trunc")
    feat_tr = prepare_w10_features(df_tr, px_tr)
    ext_tr = prepare_l41_extras(df_tr)
    sc_base, hd_base, br_base, rc_base, tr_base = score_l41_scheme(feat_tr, ext_tr, B1_SPEC)
    ma5_tr = prepare_ma5(px_tr)
    ctx43_tr = build_l43_ctx(px_tr, "2024-12-31")
    flags_tr = compute_row_sw2_flags(df_tr, ctx43_tr)
    max_sc = compute_daily_max_nonclx_sc(df_tr, sc_base, flags_tr["is_climax"], ctx43_tr["T"], B1_SPEC["thr"])
    ctx44_tr = build_l44_ctx(px_tr, ctx43_tr, "2024-12-31")
    rf_tr = extract_row_0925_feats(df_tr, ctx44_tr)
    def_rk_tr = compute_best_comp_rk(ctx44_tr, rf_tr)

    out: dict[str, Any] = {}
    for eid, sp in specs.items():
        sc_cur, tier_cur, top_k = apply_l44_scheme(feat_tr, rf_tr, ctx43_tr, ctx44_tr, sc_base, br_base, rc_base, tr_base, sp, def_rk_tr)
        qd_t = build_l41_queue(df_tr, px_tr, sc_cur, B1_SPEC["thr"], hd_base, br_base, feat_tr["tie_ortho"], rc_base, tier_arr=tier_cur, end_cutoff="2024-12-31", top_k=top_k)
        rt = run_l43_sim(px_tr, qd_t, ma5_tr, ctx43_tr, max_sc, IS_LO, "2024-12-31", 30.0, B1_SPEC["thr"], sp["exit"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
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


def build_vault_trades_diff(specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Record every VAULT trade (>= 2025-07-01) differing from E0, distinguishing SAME_DAY_SWAP vs DOMINO."""
    tr_e0 = full_trades["E0"]
    v0 = tr_e0[tr_e0["entry_date"].astype(str) >= VLT_LO].copy().reset_index(drop=True)
    e0_by_date = {str(r.entry_date): r for r in v0.itertuples(index=False)}

    rows: list[dict[str, Any]] = []
    for eid in specs:
        if eid == "E0":
            continue
        tr_x = full_trades[eid]
        vx = tr_x[tr_x["entry_date"].astype(str) >= VLT_LO].copy().reset_index(drop=True)
        x_by_date = {str(r.entry_date): r for r in vx.itertuples(index=False)}

        for ed in sorted(set(e0_by_date) | set(x_by_date)):
            r0 = e0_by_date.get(ed)
            rx = x_by_date.get(ed)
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
                    "eid": eid, "diff_type": diff_type, "entry_date": ed,
                    "e0_code": c0, "e0_name": str(r0.name), "e0_strat": str(r0.strat), "e0_sw2": str(r0.sw2),
                    "e0_score": round(float(r0.score), 2), "e0_hold_days": int(r0.hold_days),
                    "e0_ret_pct": float(r0.ret_pct), "e0_reason": str(r0.exit_reason),
                    "new_code": cx, "new_name": str(rx.name), "new_strat": str(rx.strat), "new_sw2": str(rx.sw2),
                    "new_score": round(float(rx.score), 2), "new_hold_days": int(rx.hold_days),
                    "new_ret_pct": float(rx.ret_pct), "new_reason": str(rx.exit_reason),
                    "ret_diff_pp": round(float(rx.ret_pct) - float(r0.ret_pct), 2),
                })
            elif r0 is not None:
                rows.append({
                    "eid": eid, "diff_type": "E0_ONLY_SKIPPED", "entry_date": ed,
                    "e0_code": str(r0.code).zfill(6), "e0_name": str(r0.name), "e0_strat": str(r0.strat), "e0_sw2": str(r0.sw2),
                    "e0_score": round(float(r0.score), 2), "e0_hold_days": int(r0.hold_days),
                    "e0_ret_pct": float(r0.ret_pct), "e0_reason": str(r0.exit_reason),
                    "new_code": "", "new_name": "", "new_strat": "", "new_sw2": "",
                    "new_score": np.nan, "new_hold_days": np.nan,
                    "new_ret_pct": np.nan, "new_reason": "NOT_ENTERED",
                    "ret_diff_pp": round(-float(r0.ret_pct), 2),
                })
            else:
                rows.append({
                    "eid": eid, "diff_type": "NEW_SLOT_DOMINO", "entry_date": ed,
                    "e0_code": "", "e0_name": "", "e0_strat": "", "e0_sw2": "",
                    "e0_score": np.nan, "e0_hold_days": np.nan,
                    "e0_ret_pct": np.nan, "e0_reason": "NOT_IN_E0",
                    "new_code": str(rx.code).zfill(6), "new_name": str(rx.name), "new_strat": str(rx.strat), "new_sw2": str(rx.sw2),
                    "new_score": round(float(rx.score), 2), "new_hold_days": int(rx.hold_days),
                    "new_ret_pct": float(rx.ret_pct), "new_reason": str(rx.exit_reason),
                    "ret_diff_pp": round(float(rx.ret_pct), 2),
                })
    return pd.DataFrame(rows)

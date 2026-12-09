"""Layer 2 evaluation & trunc zero-drift helper library matching F5A (828.79x / OOS 6.81x) parity."""
from __future__ import annotations

from typing import Any, Callable
import numpy as np
import pandas as pd

import block1_eval_lib as b1e
import l47_common as c2
import pol_t2_common as p2c
import rolling_pit_bt_lib as rpit
import step2_s2_zsxq as s2


def eval_variant_full(
    ctx: dict[str, Any], pctx: dict[str, Any], sw1_map: dict[str, str],
    full_cut: str, sc: np.ndarray, tr: np.ndarray, br: np.ndarray, hd: np.ndarray,
    tie_arr: np.ndarray | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, dict[str, Any]]]:
    """Run Single-Slot (30/120bps) + Daily-EW Top1 across DEV5Y, OOS26, VLT, FULL."""
    b = ctx["b"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    orig_tie = b["feat"]["tie_ortho"]
    if tie_arr is not None:
        b["feat"]["tie_ortho"] = tie_arr
    try:
        qd = p2c.build_l45_queue(
            b, sc, tr, int(sp["cfg"].get("top_k", 999)), sp, ctx["rmaps"], full_cut,
            hd_arr=hd, br_arr=br,
        )
    finally:
        b["feat"]["tie_ortho"] = orig_tie

    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    r30 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf, None)
    r120 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, full_cut, 120.0, 95.0, vf, None)
    r26 = rpit.run_l47_sim_h4(ctx, qd, "2026-01-01", full_cut, 30.0, 95.0, vf, None)
    rew30 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf)
    rew120 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, full_cut, 120.0, 95.0, vf)
    m26s = p2c.slice_d15_metrics(r26, "2026-01-01", full_cut, True)
    row = {
        **b1e.extract_period_row(r30, r120, c2.IS_LO, "2025-12-31", "DEV5Y"),
        **b1e.extract_period_row(r30, r120, "2026-01-01", full_cut, "OOS26"),
        "OOS26_solo_30x": round(m26s["mult"], 2), "OOS26_solo_n": int(m26s["n"]),
        **b1e.extract_period_row(r30, r120, c2.VLT_LO, full_cut, "VLT"),
        **b1e.extract_period_row(r30, r120, c2.IS_LO, full_cut, "FULL"),
        **b1e.extract_period_row(rew30, rew120, c2.IS_LO, "2025-12-31", "EW_DEV5Y"),
        **b1e.extract_period_row(rew30, rew120, "2026-01-01", full_cut, "EW_OOS26"),
        **b1e.extract_period_row(rew30, rew120, c2.VLT_LO, full_cut, "EW_VLT"),
        **b1e.extract_period_row(rew30, rew120, c2.IS_LO, full_cut, "EW_FULL"),
    }
    return row, r30["trades"], rew30["top1_map"]


def eval_trunc_zero_drift(
    tr_df_full: pd.DataFrame, tr_ctx: dict[str, Any], sw1_map: dict[str, str],
    trunc_cut: str, sc_t: np.ndarray, tr_t: np.ndarray, br_t: np.ndarray, hd_t: np.ndarray,
    tie_t: np.ndarray | None = None,
) -> bool:
    """Verify 100% zero drift on trades entered <= trunc_cut."""
    b = tr_ctx["b"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    orig_tie = b["feat"]["tie_ortho"]
    if tie_t is not None:
        b["feat"]["tie_ortho"] = tie_t
    try:
        qd_t = p2c.build_l45_queue(
            b, sc_t, tr_t, int(sp["cfg"].get("top_k", 999)), sp, tr_ctx["rmaps"], trunc_cut,
            hd_arr=hd_t, br_arr=br_t,
        )
    finally:
        b["feat"]["tie_ortho"] = orig_tie
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    rt = rpit.run_l47_sim_h4(tr_ctx, qd_t, c2.IS_LO, trunc_cut, 30.0, 95.0, vf, None)["trades"].reset_index(drop=True)
    tf24 = tr_df_full[tr_df_full["entry_date"] <= trunc_cut].reset_index(drop=True)
    return (len(tf24) == len(rt)) and all(
        a.code == b.code and a.entry_date == b.entry_date and (
            (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
            or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
        )
        for a, b in zip(tf24.itertuples(index=False), rt.itertuples(index=False))
    )

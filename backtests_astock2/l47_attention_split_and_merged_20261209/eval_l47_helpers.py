"""Evaluation helpers for Stage 1 (per-branch) & Stage 2 (full L4.7) + 2026-12-08 audit."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
if str(SEESAW_DIR) not in sys.path:
    sys.path.insert(0, str(SEESAW_DIR))

import block1_lib  # noqa: F401,E402
import block1_eval_lib as b1e  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402

Z25_LO = "2025-05-15"


def _d15_compact(res: dict[str, Any], lo: str, hi: str, prefix: str) -> dict[str, Any]:
    m = p2c.slice_d15_metrics(res, lo, hi, True)
    return {
        f"{prefix}_30x": round(m["mult"], 2),
        f"{prefix}_ex3x": round(m["ex3_mult"], 2),
        f"{prefix}_mdd": round(m["mdd_pct"], 2),
        f"{prefix}_cal": round(m["calmar"], 2),
        f"{prefix}_n": int(m["n"]),
        f"{prefix}_wr": round(m["wr_pct"], 1),
        f"{prefix}_pnlr": round(m["pnl_ratio"], 2),
        f"{prefix}_ex300": round(m["csi300_excess_pct"], 1),
    }


def eval_single_branch(
    ctx: dict[str, Any], qs: dict[str, Any], sw1_map: dict[str, str], full_cut: str,
    branch: str, sc_mod: np.ndarray, tr_mod: np.ndarray, br0: np.ndarray, hd0: np.ndarray,
    rc0: np.ndarray, top_k: int = 999, base_tr: pd.DataFrame | None = None,
    base_t1: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, dict[str, Any]]]:
    """Evaluate one isolated sub-strategy (no cross-branch slot competition)."""
    sc_b = np.where(br0 == branch, sc_mod, -1e9)
    qd = c2.build_queue_fast(qs, sc_b, tr_mod, br0, hd0, rc0, 95.0, top_k=top_k)
    vf = (lambda top: sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1) if branch == "ROT" else None

    r30 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf, None)
    rzs = rpit.run_l47_sim_h4(ctx, qd, Z25_LO, full_cut, 30.0, 95.0, vf, None)
    r26s = rpit.run_l47_sim_h4(ctx, qd, "2026-01-01", full_cut, 30.0, 95.0, vf, None)
    rew30 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf)

    row: dict[str, Any] = {
        **_d15_compact(r30, c2.IS_LO, "2025-12-31", "DEV"),
        **_d15_compact(r30, Z25_LO, full_cut, "Z25"),
        "Z25_solo_30x": round(p2c.slice_d15_metrics(rzs, Z25_LO, full_cut, True)["mult"], 2),
        **_d15_compact(r30, "2026-01-01", full_cut, "O26"),
        "O26_solo_30x": round(p2c.slice_d15_metrics(r26s, "2026-01-01", full_cut, True)["mult"], 2),
        **_d15_compact(rew30, c2.IS_LO, "2025-12-31", "EW_DEV"),
        **_d15_compact(rew30, Z25_LO, full_cut, "EW_Z25"),
        **_d15_compact(rew30, "2026-01-01", full_cut, "EW_O26"),
    }
    tr_df = r30["trades"]
    t1_map = rew30["top1_map"]
    if base_tr is not None and base_t1 is not None:
        diffs = rpit.diff_trades_full("tmp", base_tr, tr_df)
        p_dev = b1e.paired_top1_summary(base_t1, t1_map, c2.IS_LO, "2025-12-31")
        p_z25 = b1e.paired_top1_summary(base_t1, t1_map, Z25_LO, full_cut)
        p_26 = b1e.paired_top1_summary(base_t1, t1_map, "2026-01-01", full_cut)
        row.update({
            "n_diff_all": len(diffs),
            "n_diff_z25": sum(1 for d in diffs if d["entry_date"] >= Z25_LO),
            "p_dev_chg": p_dev["n_chg"], "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
            "p_z25_chg": p_z25["n_chg"], "p_z25_bw": f"{p_z25['better']}/{p_z25['worse']}", "p_z25_pp": p_z25["d_mean_pp"],
            "p_26_chg": p_26["n_chg"], "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"],
        })
    return row, tr_df, t1_map


def eval_full_l47(
    ctx: dict[str, Any], qs: dict[str, Any], sw1_map: dict[str, str], full_cut: str,
    sc_mod: np.ndarray, tr_mod: np.ndarray, br0: np.ndarray, hd0: np.ndarray, rc0: np.ndarray,
    top_k: int = 999,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, dict[str, Any]]]:
    """Evaluate full merged L4.7 system across DEV5Y, Z25_26, VLT, OOS26, FULL."""
    qd = c2.build_queue_fast(qs, sc_mod, tr_mod, br0, hd0, rc0, 95.0, top_k=top_k)
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    r30 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf, None)
    r120 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, full_cut, 120.0, 95.0, vf, None)
    rzs = rpit.run_l47_sim_h4(ctx, qd, Z25_LO, full_cut, 30.0, 95.0, vf, None)
    r26s = rpit.run_l47_sim_h4(ctx, qd, "2026-01-01", full_cut, 30.0, 95.0, vf, None)
    rew30 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf)
    rew120 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, full_cut, 120.0, 95.0, vf)

    row = {
        **b1e.extract_period_row(r30, r120, c2.IS_LO, "2025-12-31", "DEV5Y"),
        **b1e.extract_period_row(r30, r120, Z25_LO, full_cut, "Z25"),
        "Z25_solo_30x": round(p2c.slice_d15_metrics(rzs, Z25_LO, full_cut, True)["mult"], 2),
        "Z25_solo_n": int(p2c.slice_d15_metrics(rzs, Z25_LO, full_cut, True)["n"]),
        **b1e.extract_period_row(r30, r120, "2026-01-01", full_cut, "OOS26"),
        "OOS26_solo_30x": round(p2c.slice_d15_metrics(r26s, "2026-01-01", full_cut, True)["mult"], 2),
        **b1e.extract_period_row(r30, r120, c2.VLT_LO, full_cut, "VLT"),
        **b1e.extract_period_row(r30, r120, c2.IS_LO, full_cut, "FULL"),
        **b1e.extract_period_row(rew30, rew120, c2.IS_LO, "2025-12-31", "EW_DEV5Y"),
        **b1e.extract_period_row(rew30, rew120, Z25_LO, full_cut, "EW_Z25"),
        **b1e.extract_period_row(rew30, rew120, "2026-01-01", full_cut, "EW_OOS26"),
        **b1e.extract_period_row(rew30, rew120, c2.VLT_LO, full_cut, "EW_VLT"),
        **b1e.extract_period_row(rew30, rew120, c2.IS_LO, full_cut, "EW_FULL"),
    }
    return row, r30["trades"], rew30["top1_map"]

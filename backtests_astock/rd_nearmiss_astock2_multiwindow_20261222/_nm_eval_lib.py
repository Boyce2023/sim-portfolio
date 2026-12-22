#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_nm_eval_lib.py — D15 metrics, BH-FDR, and multi-window evaluation helpers."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W2_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system"
if str(W2_DIR) not in sys.path:
    sys.path.insert(0, str(W2_DIR))
from _w2_common import STRAT_SCALE, bh_fdr, calc_metrics_with_ctrl  # noqa: E402


def eval_signals_table(
    base_df: pd.DataFrame,
    specs: list[tuple[str, str, pd.Series]],
    ctrl_map: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Evaluate a list of (group_tag, label, bool_mask) across ALL_2Y, IS_2025, OOS_2026, OOS_2026H2."""
    rows: list[dict[str, Any]] = []
    for grp, lbl, mask in specs:
        m = mask.fillna(False).to_numpy(bool)
        sub_all = base_df.loc[m]
        ctrl = ctrl_map.get(grp, base_df)
        rec: dict[str, Any] = {"group": grp, "signal": lbl}
        for wname, lo, hi in [
            ("ALL", "2025-01-01", "2026-12-14"),
            ("IS25", "2025-01-01", "2025-12-31"),
            ("OOS26", "2026-01-01", "2026-12-14"),
            ("H2_26", "2026-07-01", "2026-12-14"),
        ]:
            sw = sub_all[(sub_all["buy_date"] >= lo) & (sub_all["buy_date"] <= hi)]
            cw = ctrl[(ctrl["buy_date"] >= lo) & (ctrl["buy_date"] <= hi)] if ctrl is not None else None
            met = calc_metrics_with_ctrl(sw, cw if wname == "ALL" else None)
            rec[f"{wname}_N"] = met["N"]
            rec[f"{wname}_WR80"] = met["WR_80"]
            rec[f"{wname}_m80"] = met["mean_80"]
            rec[f"{wname}_m120"] = met["mean_120"]
            if wname == "ALL":
                rec["ALL_dew80"] = met["dew_80"]
                rec["ALL_ex300"] = met["ex300_pp"]
                rec["ALL_L8"] = met["L8_pct"]
                rec["ALL_trim2"] = met["trim2_mean_80"]
                rec["p_val"] = met["p_vs_ctrl"]
            elif wname in ("IS25", "OOS26"):
                rec[f"{wname}_trim2"] = met["trim2_mean_80"]
        rows.append(rec)
    out = pd.DataFrame(rows)
    if not out.empty and "p_val" in out.columns:
        out["q_bh"] = bh_fdr(out["p_val"].tolist())
    return out


def build_near_mask(df: pd.DataFrame, mode: str = "w2_wide") -> pd.Series:
    """Return near-miss mask using S6.2 score_fjoint vs thr, excluding untriggered trades."""
    untrig = df["is_untrig"].fillna(False).to_numpy(bool) if "is_untrig" in df.columns else np.zeros(len(df), dtype=bool)
    sc = df["score_fjoint"].to_numpy(float) if "score_fjoint" in df.columns else df["score"].to_numpy(float)
    thr = df["thr"].to_numpy(float)
    mg = sc - thr
    scales = df["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float)
    if mode == "tight_8pct":
        ok = (mg < 0.0) & (mg >= -0.08 * scales)
    elif mode == "med_12pct":
        ok = (mg < 0.0) & (mg >= -0.12 * scales)
    elif mode == "w2_wide":
        lim = np.where(df["sid"].to_numpy() == "s_1to2", -35.0, -25.0)
        ok = (mg < 0.0) & (mg >= lim)
    else:
        raise ValueError(mode)
    return pd.Series(ok & (~untrig) & np.isfinite(df["net_ret_080"].to_numpy(float)), index=df.index)

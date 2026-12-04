#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""v40_eval_r10.py — Full R10 Blind VAULT Evaluation Helpers (30/50/120 bps, 12 Anchors, Grid15, CSCV PBO, Cliff)."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

from v40_common import (
    ANCHORS_12, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    compute_cscv_pbo, slice_d15_metrics,
)
from v40_eval_iv import compute_matched_sel_alpha_pp
from v40_sim_engine import build_core_queue, run_v40_sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_queues_for_arch(
    arch: dict[str, Any],
    px: dict[str, Any],
    meta_df: pd.DataFrame,
    scores_map: dict[str, np.ndarray],
    pools_map: dict[str, np.ndarray],
    core_specs: dict[str, dict[str, Any]],
    sig9_meta: pd.DataFrame,
    sc9: np.ndarray,
    tie9: np.ndarray,
    p_idx9: np.ndarray,
    end_cutoff: str,
    s2_9a_allow_drop: bool = False,
) -> dict[tuple[str, float], dict[int, list[dict[str, Any]]]]:
    """Build deterministic causal queues for offsets (-2, -1, 0, +1, +2) up to `end_cutoff`."""
    out: dict[tuple[str, float], dict[int, list[dict[str, Any]]]] = {}
    for c in arch["cores"]:
        hd = int(arch["holds"][c])
        thr0 = float(arch["thrs"][c])
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            if c == "S2_9A":
                t_eff = max(4.0, thr0 - 1.0) if (s2_9a_allow_drop and off < 0) else thr0
                m_eff = (sc9 >= t_eff) & p_idx9 if s2_9a_allow_drop else p_idx9
                out[(c, off)] = build_core_queue(
                    sig9_meta, px, sc9, tie9, hd, "S2_9A", t_eff,
                    mask=m_eff, sig_offset=0, end_cutoff=end_cutoff,
                )
            else:
                sp = core_specs[c]
                out[(c, off)] = build_core_queue(
                    meta_df, px, scores_map[c], scores_map[c], hd, c, thr0 + off,
                    mask=pools_map[sp["pool"]], sig_offset=int(sp["sig_offset"]),
                    end_cutoff=end_cutoff, min_gap_pct=sp["min_gap"], max_gap_pct=sp["max_gap"],
                )
    return out


def run_r10_sim(
    px: dict[str, Any],
    qoff: dict[tuple[str, float], dict[int, list[dict[str, Any]]]],
    arch: dict[str, Any],
    start_d: str,
    end_d: str,
    rt_bps: float = 30.0,
    off: float = 0.0,
    hm: float = 1.0,
    exclude_924: bool = False,
) -> dict[str, Any]:
    cores = tuple(arch["cores"])
    qs = {c: qoff[(c, off)] for c in cores}
    tmap = {c: (float(arch["thrs"][c]) if c == "S2_9A" else float(arch["thrs"][c]) + off) for c in cores}
    core_ec = {c: ({"zt_ext_max": 0} if c == "S2_9A" else {"zt_ext_max": 3}) for c in cores}
    return run_v40_sim(
        px, qs, cores, start_d, end_d,
        rt_bps=rt_bps, thrs=tmap, prio_order=tuple(arch["prio"]),
        idle_only_cores=tuple(arch.get("idle_only", ())),
        min_flat_days=int(arch.get("min_flat", 0)),
        core_exit_cfgs=core_ec, exclude_924=exclude_924,
        hold_override=arch["holds"], hold_mult=hm,
    )


def eval_full_arch(
    arch: dict[str, Any],
    px: dict[str, Any],
    meta_df: pd.DataFrame,
    scores_map: dict[str, np.ndarray],
    pools_map: dict[str, np.ndarray],
    core_specs: dict[str, dict[str, Any]],
    sig9_meta: pd.DataFrame,
    sc9: np.ndarray,
    tie9: np.ndarray,
    p_idx9_strict: np.ndarray,
    ds_all: np.ndarray,
    y_ref: np.ndarray,
    c3_vlt: float,
    raw_ew9_df: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run complete R10 blind VAULT evaluation + 30/50/120 bps + 12 anchors + 15-cell V2.0 gates."""
    qoff = build_queues_for_arch(
        arch, px, meta_df, scores_map, pools_map, core_specs,
        sig9_meta, sc9, tie9, p_idx9_strict, VLT_HI, s2_9a_allow_drop=False,
    )
    r30 = run_r10_sim(px, qoff, arch, IS_LO, VLT_HI, 30.0, 0.0, 1.0, False)
    r50 = run_r10_sim(px, qoff, arch, IS_LO, VLT_HI, 50.0, 0.0, 1.0, False)
    r120 = run_r10_sim(px, qoff, arch, IS_LO, VLT_HI, 120.0, 0.0, 1.0, False)

    m_full = slice_d15_metrics(r30, IS_LO, VLT_HI, False)
    m_50 = slice_d15_metrics(r50, IS_LO, VLT_HI, False)
    m_120 = slice_d15_metrics(r120, IS_LO, VLT_HI, False)
    m_is = slice_d15_metrics(r30, IS_LO, IS_HI, False)
    m_val = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
    m_oos = slice_d15_metrics(r30, VAL_LO, VLT_HI, True)
    m_vlt = slice_d15_metrics(r30, VLT_LO, VLT_HI, False)
    m_vlt50 = slice_d15_metrics(r50, VLT_LO, VLT_HI, False)
    m_vlt120 = slice_d15_metrics(r120, VLT_LO, VLT_HI, False)
    yearly = {str(y): slice_d15_metrics(r30, f"{y}-01-01", VLT_HI if y == 2026 else f"{y}-12-31")["mult"] for y in range(2021, 2027)}

    a12: dict[str, Any] = {}
    for dt in ANCHORS_12:
        ma = slice_d15_metrics(run_r10_sim(px, qoff, arch, dt, VLT_HI, 30.0, 0.0, 1.0, False), dt, VLT_HI, False)
        a12[dt] = {"mult": ma["mult"], "ex3": ma["ex3_mult"], "mdd": ma["mdd_pct"], "n": ma["n"]}
    a12_m = [v["mult"] for v in a12.values()]
    a12_mdd = [v["mdd"] for v in a12.values()]

    # Matched selection alpha (handling S2_9A + Wave 9B pools seamlessly!)
    tr30 = r30["trades"]
    union_pm = np.zeros(len(meta_df), dtype=bool)
    for c in arch["cores"]:
        if c != "S2_9A":
            union_pm |= pools_map[core_specs[c]["pool"]]

    def _sel_alpha(lo: str, hi: str, ex924: bool) -> float:
        if arch["cores"] == ["S2_9A"]:
            m_t = (tr30["entry_date"] >= lo) & (tr30["entry_date"] <= hi)
            if ex924:
                m_t &= ~((tr30["entry_date"] >= "2024-09-24") & (tr30["entry_date"] <= "2024-10-10"))
            sub = tr30.loc[m_t]
            if len(sub) == 0:
                return 0.0
            merged = sub.merge(raw_ew9_df, left_on="signal_date", right_on="date", how="left")
            return round(float((merged["ret"].mean() - (merged["raw_ew_ret_10d"].fillna(0.0).mean() - 0.003)) * 100.0), 2)
        if not union_pm.any():
            return 0.0
        # For mixed S2_9A + Wave 9B, compute exact weighted same-day pool alpha per trade's strat!
        m_t = (tr30["entry_date"] >= lo) & (tr30["entry_date"] <= hi)
        if ex924:
            m_t &= ~((tr30["entry_date"] >= "2024-09-24") & (tr30["entry_date"] <= "2024-10-10"))
        sub = tr30.loc[m_t]
        if len(sub) == 0:
            return 0.0
        if "S2_9A" not in arch["cores"]:
            return compute_matched_sel_alpha_pp(tr30, ds_all, union_pm, y_ref, lo, hi, ex924)
        ok = union_pm & np.isfinite(y_ref)
        w9b_day = pd.DataFrame({"d": ds_all[ok], "r": y_ref[ok]}).groupby("d")["r"].mean()
        s2_day = raw_ew9_df.set_index("date")["raw_ew_ret_10d"]
        diffs = []
        for _, row in sub.iterrows():
            sd = str(row["signal_date"])
            base_r = float(s2_day.get(sd, 0.0)) if row["strat"] == "S2_9A" else float(w9b_day.get(sd, 0.0))
            diffs.append((float(row["ret"]) - (base_r - 0.003)) * 100.0)
        return round(float(np.mean(diffs)), 2)

    sel_is = _sel_alpha(IS_LO, IS_HI, False)
    sel_val = _sel_alpha(VAL_LO, VAL_HI, True)
    sel_oos = _sel_alpha(VAL_LO, VLT_HI, True)
    sel_vlt = _sel_alpha(VLT_LO, VLT_HI, False)

    # Full 15-cell perturbation + CSCV PBO + max(full_cliff, vault_cliff)
    offs = (-2.0, -1.0, 0.0, 1.0, 2.0)
    hms = (0.8, 1.0, 1.2)
    dr_cols, cells = [], []
    mean_full_off: dict[float, float] = {}
    mean_vlt_off: dict[float, float] = {}
    for hm in hms:
        for off in offs:
            rg = run_r10_sim(px, qoff, arch, IS_LO, VLT_HI, 30.0, off, hm, False)
            dr_cols.append(rg["daily_ret"].astype(np.float64))
            mf_g = slice_d15_metrics(rg, IS_LO, VLT_HI, False)
            mv_g = slice_d15_metrics(rg, VAL_LO, VAL_HI, True)
            mvlt_g = slice_d15_metrics(rg, VLT_LO, VLT_HI, False)
            cells.append((mf_g["mult"], mv_g["mult"], mvlt_g["mult"], mf_g["mdd_pct"]))
            if hm == 1.0:
                mean_full_off[off] = float(mf_g["mean_pct"])
                mean_vlt_off[off] = float(mvlt_g["mean_pct"])

    n_pass_strict = sum(1 for mf, mv, mvlt, _ in cells if mv > 1.0 and mvlt > max(1.0, c3_vlt) and mf >= max(1.5, 0.50 * m_full["mult"]))
    n_pass_gt1 = sum(1 for mf, mv, mvlt, _ in cells if mv > 1.0 and mvlt > max(1.0, c3_vlt) and mf >= max(1.5, m_full["csi300_mult"]))
    cliff_full = max(abs(mean_full_off[offs[i + 1]] - mean_full_off[offs[i]]) for i in range(4))
    cliff_vlt = max(abs(mean_vlt_off[offs[i + 1]] - mean_vlt_off[offs[i]]) for i in range(4))
    max_cliff = round(float(max(cliff_full, cliff_vlt)), 2)
    pbo = float(compute_cscv_pbo(np.column_stack(dr_cols), S=8)["pbo"])
    full_m_list = [x[0] for x in cells]

    dof = int(arch["true_dof"])
    comp = {str(k): int(v) for k, v in tr30["strat"].value_counts().items()} if len(tr30) else {}
    rec = {
        "name": arch["name"], "cores": arch["cores"], "prio": arch["prio"],
        "thrs": arch["thrs"], "holds": arch["holds"], "idle_only": arch.get("idle_only", []), "min_flat": arch.get("min_flat", 0),
        "true_dof": dof, "n_over_dof": round(m_full["n"] / max(dof, 1), 3),
        "full_30": m_full, "full_50": m_50, "full_120": m_120,
        "is_30": m_is, "val_ex924_30": m_val, "oos_ex924_30": m_oos,
        "vault_30": m_vlt, "vault_50": m_vlt50, "vault_120": m_vlt120,
        "yearly_30": yearly, "anchors_12": a12,
        "anchors_12_summary": {
            "min": round(min(a12_m), 4), "med": round(float(np.median(a12_m)), 4),
            "max": round(max(a12_m), 4), "worst_mdd": round(min(a12_mdd), 2),
            "n_gt1": int(sum(1 for x in a12_m if x > 1.0)),
        },
        "sel_alpha_pp": {"IS": sel_is, "VAL_EX924": sel_val, "OOS_EX924": sel_oos, "VAULT": sel_vlt},
        "grid15_full": {
            "med15": round(float(np.median(full_m_list)), 4),
            "min15": round(float(np.min(full_m_list)), 4),
            "max15": round(float(np.max(full_m_list)), 4),
            "wmdd15": round(float(np.min([x[3] for x in cells])), 2),
            "pert_strict_50b": round(n_pass_strict / 15.0, 4),
            "pert_gt_csi": round(n_pass_gt1 / 15.0, 4),
            "cliff_full_pp": round(float(cliff_full), 2),
            "cliff_vault_pp": round(float(cliff_vlt), 2),
            "max_threshold_cliff_pp": max_cliff,
            "pbo": pbo,
        },
        "strat_counts_full": comp,
    }
    return rec, tr30

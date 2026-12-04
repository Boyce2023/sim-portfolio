#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_rerun.py — Shared D15, CSI300, truncation drift, and 50x joint ±10% MC helpers."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
D20_DIR = SIM / "backtests_astock/rd_20cm_divergence_2to3_rebuild_20261204"
RED_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
OUT_DIR = SIM / "backtests_astock/rd_20cm_unshackled_rerun_20261204"

if str(D20_DIR) not in sys.path:
    sys.path.insert(0, str(D20_DIR))

import _lib_20cm_metrics as met  # noqa: E402
import _lib_20cm_audit as aud  # noqa: E402


def eval_mask_full(
    name: str,
    clean: pd.DataFrame,
    mask: np.ndarray,
    prio_vec: np.ndarray,
    raw_base: pd.DataFrame,
    cal: list[str],
    c300: np.ndarray,
    clean_tr: pd.DataFrame | None = None,
    mask_tr: np.ndarray | None = None,
    prio_tr: np.ndarray | None = None,
    cal_tr: list[str] | None = None,
    c300_tr: np.ndarray | None = None,
    raw_tr: pd.DataFrame | None = None,
    dof: int = 10,
) -> dict[str, Any]:
    res_f = aud.eval_frozen_model(name, clean, mask, prio_vec, raw_base, cal, c300, dof, exit_prefix="simp")
    drift = 0.0
    if clean_tr is not None and mask_tr is not None and prio_tr is not None:
        res_t = aud.eval_frozen_model(name, clean_tr, mask_tr, prio_tr, raw_tr, cal_tr, c300_tr, dof, exit_prefix="simp")
        drift = aud.check_truncation_drift(res_f["sl_df"], res_t["sl_df"], exit_col="simp_exit_date", ret_col="simp_ret_030")
    return {
        "name": name,
        "dof": dof,
        "n_pool": res_f["n_pool"],
        "n_slot": res_f["n_slot"],
        "n_over_dof": round(res_f["n_slot"] / max(dof, 1), 2),
        "truncation_drift": drift,
        "r30": res_f["r30"],
        "r80": res_f["r80"],
        "sl_df": res_f["sl_df"],
        "pool_df": res_f["pool_df"],
    }


def run_mc50_joint(
    clean: pd.DataFrame,
    raw_base: pd.DataFrame,
    cal: list[str],
    c300: np.ndarray,
    nominal_params: dict[str, float],
    builder_fn: Callable[[pd.DataFrame, dict[str, float]], tuple[np.ndarray, np.ndarray]],
    n_trials: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """50x joint neutral ±10% uniform perturbation Monte Carlo."""
    rng = np.random.default_rng(seed)
    m0, p0 = builder_fn(clean, nominal_params)
    base_res = aud.eval_frozen_model("nom", clean, m0, p0, raw_base, cal, c300, 1, exit_prefix="simp")
    nom_vault_nav = base_res["r30"]["slot"]["VAULT_25_26"]["nav"]
    nom_full_nav = base_res["r30"]["slot"]["FULL"]["nav"]
    nom_vault_mean = base_res["r30"]["slot"]["VAULT_25_26"]["mean_pct"] or 0.0

    trials = []
    for _ in range(n_trials):
        pp = {k: float(v * (1.0 + rng.uniform(-0.10, 0.10))) for k, v in nominal_params.items()}
        m_i, p_i = builder_fn(clean, pp)
        if int(m_i.sum()) < 10:
            trials.append({"n_slot": 0, "vault_mean": -99.0, "vault_80b": -99.0, "vault_nav": 0.0, "csi_nav": 1.0, "vault_sel": -99.0, "full_ex3": -99.0, "full_nav": 0.0, "pass": False})
            continue
        r_i = aud.eval_frozen_model("mc", clean, m_i, p_i, raw_base, cal, c300, 1, exit_prefix="simp")
        va = r_i["r30"]["slot"]["VAULT_25_26"]
        va80 = r_i["r80"]["slot"]["VAULT_25_26"]
        fu = r_i["r30"]["slot"]["FULL"]
        ok = (
            (va["mean_pct"] or -99) > 1.0
            and (va["sel_alpha_simp_pp"] or -99) > 0.0
            and (va80["mean_pct"] or -99) > 0.5
            and (fu["ex3_mean_pct"] or -99) > 1.0
            and va["nav"] > va["csi_nav"]
        )
        trials.append({
            "n_slot": r_i["n_slot"],
            "vault_mean": va["mean_pct"],
            "vault_80b": va80["mean_pct"],
            "vault_nav": va["nav"],
            "csi_nav": va["csi_nav"],
            "vault_sel": va["sel_alpha_simp_pp"],
            "full_ex3": fu["ex3_mean_pct"],
            "full_nav": fu["nav"],
            "pass": bool(ok),
        })

    df_t = pd.DataFrame(trials)
    return {
        "n_trials": n_trials,
        "nom_vault_nav": nom_vault_nav,
        "nom_full_nav": nom_full_nav,
        "nom_vault_mean_pct": nom_vault_mean,
        "pass_rate": round(float(df_t["pass"].mean()), 4),
        "vault_mean_median_pct": round(float(df_t["vault_mean"].median()), 2),
        "vault_mean_p10_p90": [round(float(df_t["vault_mean"].quantile(0.10)), 2), round(float(df_t["vault_mean"].quantile(0.90)), 2)],
        "vault_80b_median_pct": round(float(df_t["vault_80b"].median()), 2),
        "vault_nav_median": round(float(df_t["vault_nav"].median()), 4),
        "vault_retention_ratio": round(float(df_t["vault_nav"].median() / max(nom_vault_nav, 1e-6)), 4),
        "full_nav_median": round(float(df_t["full_nav"].median()), 4),
        "full_retention_ratio": round(float(df_t["full_nav"].median() / max(nom_full_nav, 1e-6)), 4),
        "pct_beat_csi300_vault": round(float((df_t["vault_nav"] > df_t["csi_nav"]).mean()), 4),
        "pct_beat_base_vault": round(float((df_t["vault_sel"] > 0).mean()), 4),
    }


def compact_ep(ep_dict: dict[str, Any]) -> dict[str, Any]:
    keys = ["n", "wr_pct", "mean_pct", "med_pct", "ex3_mean_pct", "nav", "csi_nav", "excess_pp", "mdd_pct", "sharpe", "calmar", "sel_alpha_simp_pp", "sel_alpha_ew_pp"]
    return {k: ep_dict[k] for k in keys if k in ep_dict}

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44b_audit.py — Truncation parity, VAULT trade diff, MC50, +-25% perturbation & ablation."""
from __future__ import annotations

import gc
from typing import Any
import numpy as np
import pandas as pd

from l44b_common import (
    EX_C6, IS_LO, VLT_HI, VLT_LO, build_l41_queue, build_t2_theme_mats,
    load_l41_pool, load_px_hub, prepare_w10_features, run_l41_sim, slice_d15_metrics,
)
from l44b_project import build_d5_open0925, project_t2_atoms_to_df
from l44b_scorers import score_l44b_scheme


def verify_l44b_trunc_parity(
    models: list[str], full_trades: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Verify <= 2024-12-31 physical truncation parity across ALL 7 models."""
    px_tr = load_px_hub("2024-12-31")
    df_tr = load_l41_pool("trunc")
    feat_tr = prepare_w10_features(df_tr, px_tr)
    tctx_tr = build_t2_theme_mats(px_tr, "2024-12-31")
    proj_tr = project_t2_atoms_to_df(df_tr, tctx_tr)
    d5_tr = build_d5_open0925(px_tr, tctx_tr, df_tr, proj_tr)

    out: dict[str, Any] = {}
    for mid in models:
        sc, hd, br, rc, tr = score_l44b_scheme(feat_tr, proj_tr, d5_tr, mid)
        qd_t = build_l41_queue(df_tr, px_tr, sc, 95.0, hd, br, feat_tr["tie_ortho"], rc, tier_arr=tr, end_cutoff="2024-12-31")
        rt = run_l41_sim(px_tr, qd_t, IS_LO, "2024-12-31", 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5)
        tr_t = rt["trades"]
        tr_t = tr_t[tr_t["exit_reason"] != "HOLDING_OPEN_EOD"] if not tr_t.empty else tr_t
        tr_f = full_trades[mid]
        tr_f = tr_f[(tr_f["exit_date"].astype(str) <= "2024-12-31") & (tr_f["exit_reason"] != "HOLDING_OPEN_EOD")] if not tr_f.empty else tr_f
        same_n = len(tr_t) == len(tr_f)
        max_d, same_tk, same_dt = 0.0, False, False
        if same_n and len(tr_t) > 0:
            same_tk = bool((tr_t["code"].to_numpy() == tr_f["code"].to_numpy()).all())
            same_dt = bool((tr_t["entry_date"].to_numpy() == tr_f["entry_date"].to_numpy()).all())
            max_d = float(np.max(np.abs(tr_t["ret"].to_numpy(float) - tr_f["ret"].to_numpy(float))))
        out[mid] = {
            "n_trunc": int(len(tr_t)), "n_full": int(len(tr_f)),
            "exact_match": bool(same_n and same_tk and same_dt and max_d < 1e-6),
            "max_ret_diff": round(max_d, 8),
        }
    return out


def build_vault_trades_diff(models: list[str], full_trades: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """List every VAULT trade (>=2025-07-01) that differs from E0 across all challengers."""
    tr_e0 = full_trades["E0"]
    v0 = tr_e0[tr_e0["entry_date"].astype(str) >= VLT_LO].copy().reset_index(drop=True)
    e0_map = {(str(r.entry_date), str(r.code).zfill(6)): r for r in v0.itertuples(index=False)}
    rows: list[dict[str, Any]] = []
    for mid in models:
        if mid == "E0":
            continue
        vx = full_trades[mid]
        vx = vx[vx["entry_date"].astype(str) >= VLT_LO].copy().reset_index(drop=True)
        x_map = {(str(r.entry_date), str(r.code).zfill(6)): r for r in vx.itertuples(index=False)}
        for k in sorted(set(e0_map.keys()) | set(x_map.keys())):
            r0, rx = e0_map.get(k), x_map.get(k)
            if r0 is not None and rx is not None:
                continue
            if r0 is not None:
                rows.append({
                    "model_id": mid, "diff_type": "E0_DROPPED_OR_REPLACED",
                    "entry_date": k[0], "code": k[1], "name": str(r0.name), "strat": str(r0.strat), "sw2": str(r0.sw2),
                    "e0_score": round(float(r0.score), 2), "new_score": np.nan,
                    "e0_ret_pct": float(r0.ret_pct), "new_ret_pct": np.nan, "ret_diff_pp": round(-float(r0.ret_pct), 2),
                })
            else:
                rows.append({
                    "model_id": mid, "diff_type": "NEW_ADDED_TRADE",
                    "entry_date": k[0], "code": k[1], "name": str(rx.name), "strat": str(rx.strat), "sw2": str(rx.sw2),
                    "e0_score": np.nan, "new_score": round(float(rx.score), 2),
                    "e0_ret_pct": np.nan, "new_ret_pct": float(rx.ret_pct), "ret_diff_pp": round(float(rx.ret_pct), 2),
                })
    return pd.DataFrame(rows)


def _slice_elig_inputs(
    df: pd.DataFrame, feat: dict[str, Any], proj: dict[str, Any], d5: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, np.ndarray], np.ndarray]:
    """Slice to pre-qualified rows (max branch >= 72) for ultra-fast exact MC & ablation."""
    c8, iw = feat["comp8"], feat["in_w8"]
    m_el = (
        (iw & ((c8["sc_pol"] - 22.0 >= 68.0) | (c8["sc_us"] - 10.0 >= 68.0) | (c8["sc_sg"] >= 58.0) | (c8["sc_pb"] - 12.0 >= 58.0)))
        | (feat["sc_rot_v10"] - 3.0 >= 68.0)
    )
    df_s = df.loc[m_el, ["date", "code6", "sig_ti", "j", "name", "sw2"]].reset_index(drop=True)
    feat_s: dict[str, Any] = {"n": int(m_el.sum()), "comp8": {k: v[m_el] for k, v in c8.items()}}
    for k, v in feat.items():
        if k not in ("n", "comp8") and isinstance(v, np.ndarray):
            feat_s[k] = v[m_el]
    proj_s = {k: v[m_el] for k, v in proj.items() if isinstance(v, np.ndarray)}
    d5_s = {k: v[m_el] for k, v in d5.items()}
    return df_s, feat_s, proj_s, d5_s, m_el


def run_mc50_and_25pct(
    models: list[str], df: pd.DataFrame, px: dict[str, Any], feat: dict[str, Any],
    proj: dict[str, Any], d5: dict[str, np.ndarray], nominal_results: dict[str, Any],
    c3_vlt_mult: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run 50x random day-drop + +-10% joint MC, and 30x +-25% reflexivity parameter perturbation."""
    df_s, feat_s, proj_s, d5_s, _ = _slice_elig_inputs(df, feat, proj, d5)
    rng = np.random.default_rng(20261204)
    mc_store: dict[str, dict[str, list[float]]] = {m: {"full": [], "vlt": [], "mdd": []} for m in models}
    all_ent = np.arange(1, int(px["T"]) - 1)
    for it in range(50):
        mc = {k: float(rng.uniform(0.9, 1.1)) for k in ("f_pol", "f_us", "f_pb", "f_rot", "f_res", "f_d1", "f_d2", "f_d3", "f_d4", "f_d5", "f_q2", "f_q3", "f_rot_v")}
        dt = float(rng.uniform(-2.0, 2.0))
        g_sc = float(rng.uniform(0.9, 1.1))
        pk_sc, dd_sc = float(rng.uniform(0.9, 1.1)), float(rng.uniform(0.9, 1.1))
        drop_days = set(rng.choice(all_ent, size=max(1, int(len(all_ent) * 0.10)), replace=False).tolist())
        thm = 95.0 + dt
        exm = {**EX_C6, "harv_pk": EX_C6["harv_pk"] * pk_sc, "harv_dd": EX_C6["harv_dd"] * dd_sc}
        for mid in models:
            scm, hdm, brm, rcm, trm = score_l44b_scheme(feat_s, proj_s, d5_s, mid, mc)
            qm = build_l41_queue(df_s, px, scm, thm, hdm, brm, feat_s["tie_ortho"], rcm, tier_arr=trm, end_cutoff=VLT_HI)
            qm_d = {k: v for k, v in qm.items() if k not in drop_days}
            rm = run_l41_sim(px, qm_d, IS_LO, VLT_HI, 30.0, thm, exm, {}, True, -2.0, 4.5 * g_sc)
            mc_store[mid]["full"].append(slice_d15_metrics(rm, IS_LO, VLT_HI, True)["mult"])
            mc_store[mid]["vlt"].append(slice_d15_metrics(rm, VLT_LO, VLT_HI, True)["mult"])
            mc_store[mid]["mdd"].append(slice_d15_metrics(rm, IS_LO, VLT_HI, True)["mdd_pct"])
        if (it + 1) % 10 == 0:
            print(f"  [MC50 progress {it+1}/50]", flush=True)

    mc_summary: dict[str, Any] = {}
    for mid in models:
        nom_f = nominal_results[mid]["slot_30_full"]["mult"]
        af, av, am = np.array(mc_store[mid]["full"]), np.array(mc_store[mid]["vlt"]), np.array(mc_store[mid]["mdd"])
        mc_summary[mid] = {
            "nom_full": nom_f, "full_med": round(float(np.median(af)), 2),
            "retention_pct": round(float(np.median(af)) / max(nom_f, 1e-6) * 100.0, 1),
            "full_p25": round(float(np.quantile(af, 0.25)), 2),
            "vlt_med": round(float(np.median(av)), 2),
            "vlt_gt1_pct": round(float((av > 1.0).mean() * 100.0), 1),
            "vlt_beat_c300_pct": round(float((av > c3_vlt_mult).mean() * 100.0), 1),
            "worst_mdd_pct": round(float(np.min(am)), 2),
        }

    p25_store: dict[str, dict[str, list[float]]] = {m: {"full": [], "vlt": []} for m in models if m != "E0"}
    for _ in range(30):
        mc25 = {k: float(rng.uniform(0.75, 1.25)) for k in ("f_d1", "f_d2", "f_d3", "f_d4", "f_d5", "f_q2", "f_q3", "f_rot_v")}
        for mid in p25_store:
            scm, hdm, brm, rcm, trm = score_l44b_scheme(feat_s, proj_s, d5_s, mid, mc25)
            qm = build_l41_queue(df_s, px, scm, 95.0, hdm, brm, feat_s["tie_ortho"], rcm, tier_arr=trm, end_cutoff=VLT_HI)
            rm = run_l41_sim(px, qm, IS_LO, VLT_HI, 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5)
            p25_store[mid]["full"].append(slice_d15_metrics(rm, IS_LO, VLT_HI, True)["mult"])
            p25_store[mid]["vlt"].append(slice_d15_metrics(rm, VLT_LO, VLT_HI, True)["mult"])

    p25_summary = {
        mid: {
            "full_med": round(float(np.median(v["full"])), 2), "full_p25": round(float(np.quantile(v["full"], 0.25)), 2),
            "vlt_med": round(float(np.median(v["vlt"])), 2), "vlt_p25": round(float(np.quantile(v["vlt"], 0.25)), 2),
        }
        for mid, v in p25_store.items()
    }
    gc.collect()
    return mc_summary, p25_summary


def run_loo_ablation(
    df: pd.DataFrame, px: dict[str, Any], feat: dict[str, Any],
    proj: dict[str, Any], d5: dict[str, np.ndarray],
    gap: np.ndarray, compute_pd_fn: Any,
) -> list[dict[str, Any]]:
    """Leave-one-out ablation on D_OPEN and D_SPARSE2_OPEN across IS+VAL & VAULT."""
    df_s, feat_s, proj_s, d5_s, m_el = _slice_elig_inputs(df, feat, proj, d5)
    gap_s = gap[m_el]
    sc_e0_s, hd_e0_s, br_e0_s, _, _ = score_l44b_scheme(feat_s, proj_s, d5_s, "E0")

    rows: list[dict[str, Any]] = []
    tests = [
        ("D_OPEN", "Full", {}),
        ("D_OPEN", "Drop_D2_breadth", {"f_d2": 0.0}),
        ("D_OPEN", "Drop_D3_waves", {"f_d3": 0.0}),
        ("D_OPEN", "Drop_Q2_stealth", {"f_q2": 0.0}),
        ("D_OPEN", "Drop_Q3_noise", {"f_q3": 0.0}),
        ("D_OPEN", "Drop_D4_brk_ovh", {"f_d4": 0.0}),
        ("D_OPEN", "Drop_PB_rot_vel", {"f_rot_v": 0.0}),
        ("D_OPEN", "Drop_D5_0925", {"f_d5": 0.0}),
        ("D_SPARSE2_OPEN", "Full", {}),
        ("D_SPARSE2_OPEN", "Drop_D2_breadth", {"f_d2": 0.0}),
        ("D_SPARSE2_OPEN", "Drop_Q3_noise", {"f_q3": 0.0}),
        ("D_SPARSE2_OPEN", "Drop_D4_brk_ovh", {"f_d4": 0.0}),
        ("D_SPARSE2_OPEN", "Drop_D5_0925", {"f_d5": 0.0}),
    ]
    for mid, ab_nm, mc_ab in tests:
        sc, hd, br, rc, tr = score_l44b_scheme(feat_s, proj_s, d5_s, mid, mc_ab)
        qd = build_l41_queue(df_s, px, sc, 95.0, hd, br, feat_s["tie_ortho"], rc, tier_arr=tr, end_cutoff=VLT_HI)
        rm = run_l41_sim(px, qd, IS_LO, VLT_HI, 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5)
        mf = slice_d15_metrics(rm, IS_LO, VLT_HI, True)
        mv = slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
        pd_s, _ = compute_pd_fn(px, df_s, feat_s["ds"], feat_s["tie_ortho"], gap_s, sc_e0_s, hd_e0_s, br_e0_s, sc, hd, br, include_vault=True)
        rows.append({
            "base_model": mid, "ablation": ab_nm,
            "full_mult": mf["mult"], "mdd_pct": mf["mdd_pct"], "vlt_mult": mv["mult"],
            "pd_iv_chg": pd_s["iv"]["n_chg"], "pd_iv_d_pct": pd_s["iv"]["d_chg_pct"],
            "pd_vlt_chg": pd_s["vault"]["n_chg"], "pd_vlt_d_pct": pd_s["vault"]["d_chg_pct"],
        })
    return rows

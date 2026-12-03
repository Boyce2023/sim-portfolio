#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3h_redteam.py — Red-Team Verification Suite for E3 Human Consensus Optimization:
  - Physical 2024-12-31 end-to-end truncation parity (for both SC_H_ELITE & SC_H_MAIN)
  - +-20% parameter/exit/threshold/liquidity perturbation stress
  - Leave-one-out pillar + human-adjustment ablation
  - Expanding-window Walk-Forward (2020-23->2024, 2020-24->2025, 2020-25->2026)
  - Top-5 best + Top-5 worst raw K-line qfq & intraday [low, high] verification (Q8)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import e3v3_loader
from e3v3_eval import SPLIT_FULL, SPLIT_IS, SPLIT_VAL, SPLIT_VAULT, eval_split_d15, select_s1_trades
from e3v3_factors_500 import build_500vec_context, enrich_500plus
from e3v3_factors_base import build_base_factor_context, enrich_base_286
from e3v3_pool import compute_v2_sc_b, extract_wide_20cm_pool
from e3h_exits import simulate_exit_vec
from e3h_name_consensus import build_name_consensus_ctx
from e3h_scorecards import attach_e3h_all
from e3v3_scorecards import attach_eco_flags


def verify_raw_kline_top5(df_trades: pd.DataFrame, d: dict[str, Any], ret_col: str, ex_col: str) -> dict[str, Any]:
    if df_trades.empty:
        return {"checked": 0, "max_entry_qfq_err_pct": 0.0, "all_exit_in_range": True, "samples": []}
    w = df_trades[np.isfinite(df_trades[ret_col])].sort_values(ret_col, ascending=False)
    sample = pd.concat([w.head(5), w.tail(5)]).drop_duplicates(["buy_ti", "j"])
    ao, ac, ah, al, qfq = d["adj_open"], d["adj_close"], d["adj_high"], d["adj_low"], d["qfq"]
    oraw, craw = d["open_raw"], d["close_raw"]
    checked, max_err = [], 0.0
    for r in sample.itertuples(index=False):
        bti, eti, jj = int(r.buy_ti), int(getattr(r, ex_col)), int(r.j)
        bm = str(getattr(r, "buy_mode", "EOD"))
        p_in = float(ac[bti, jj] if bm == "EOD" else ao[bti, jj])
        p_raw = float((craw[bti, jj] if bm == "EOD" else oraw[bti, jj]) / qfq[bti, jj])
        err = abs(p_in - p_raw) / max(p_in, 1e-6) * 100.0
        max_err = max(max_err, err)
        g_rep = float(getattr(r, ret_col))
        in_rng = bool(al[eti, jj] * 0.999 <= p_in * (1.0 + g_rep) <= ah[eti, jj] * 1.001)
        checked.append({
            "buy_date": str(r.buy_date), "exit_date": str(d["dates"][eti]),
            "code": str(r.code), "name": str(getattr(r, "name", "")),
            "gross_ret_pct": round(g_rep * 100.0, 2),
            "rsn": str(getattr(r, "rsn_best", "")),
            "entry_qfq_err_pct": round(err, 6), "exit_within_day_range": in_rng,
        })
    return {
        "checked": len(checked), "max_entry_qfq_err_pct": round(max_err, 6),
        "all_exit_in_range": all(x["exit_within_day_range"] for x in checked), "samples": checked,
    }


def _match_trunc(full_df: pd.DataFrame, tr_df: pd.DataFrame, safe_hi: str, rk_col: str, ret_col: str) -> dict[str, Any]:
    fp = full_df[full_df["buy_date"] <= safe_hi].copy()
    tp = tr_df[tr_df["buy_date"] <= safe_hi].copy()
    m = fp.merge(tp, on=["buy_date", "code"], how="outer", suffixes=("_full", "_trunc"))
    both = m[m[f"{ret_col}_full"].notna() & m[f"{ret_col}_trunc"].notna()]
    max_rd = round(float(np.max(np.abs(both[f"{ret_col}_full"] - both[f"{ret_col}_trunc"]))), 8) if len(both) else 0.0
    max_sd = round(float(np.max(np.abs(both[f"{rk_col}_full"] - both[f"{rk_col}_trunc"]))), 6) if len(both) else 0.0
    return {
        "cutoff": "2024-12-31", "safe_buy_date_hi": safe_hi,
        "n_full_closed": int(len(fp)), "n_trunc_closed": int(len(tp)), "n_matched": int(len(both)),
        "max_abs_ret_diff": max_rd, "max_abs_score_diff": max_sd,
        "pass": bool(len(fp) == len(tp) == len(both) and max_rd < 1e-6 and max_sd < 1e-4),
    }


def verify_truncation_e3h(tr_he_full: pd.DataFrame, tr_hm_full: pd.DataFrame, base_mask_fn: Any) -> dict[str, Any]:
    d_tr = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2024-12-31", use_cache=True)
    bctx_tr = build_base_factor_context(d_tr, end_cutoff="2024-12-31")
    ctx500_tr = build_500vec_context(d_tr, bctx_tr, end_cutoff="2024-12-31")
    nc_tr = build_name_consensus_ctx(d_tr, end_cutoff="2024-12-31")
    raw_tr = extract_wide_20cm_pool(d_tr, lo_date="2020-08-24", hi_date="2024-12-31", min_ret=0.015, min_vol=1.05)
    enr_b, dims_b = enrich_base_286(raw_tr, d_tr, bctx_tr)
    enr_b = compute_v2_sc_b(enr_b)
    enr_tr, _ = enrich_500plus(enr_b, dims_b, d_tr, bctx_tr, ctx500_tr)
    enr_tr = attach_eco_flags(enr_tr, d_tr)
    trad_tr = attach_e3h_all(enr_tr[base_mask_fn(enr_tr, 3000.0)].copy(), d_tr, nc_tr)

    cand_he = trad_tr[(trad_tr["he_int"] >= 82) & (trad_tr["d12_zb20_rate"] > 0.001) & trad_tr["eco_r10_pass"]].copy()
    cand_he["g_best"], cand_he["ex_best"], _ = simulate_exit_vec(cand_he, d_tr, "X16_TP30_T16_60", "EOD")
    tr_he_tr = select_s1_trades(cand_he, "g_best", "ex_best", rk_col="he_score", bps=50, lo="2020-08-24", hi="2024-12-31")

    cand_hm = trad_tr[(trad_tr["hm_int"] >= 78) & trad_tr["eco_v3_pass"] & trad_tr["clean_main"]].copy()
    cand_hm["g_best"], cand_hm["ex_best"], _ = simulate_exit_vec(cand_hm, d_tr, "X3_TP30_EXT8_NBL", "EOD")
    tr_hm_tr = select_s1_trades(cand_hm, "g_best", "ex_best", rk_col="hm_score", bps=50, lo="2020-08-24", hi="2024-12-31")

    safe_hi = str(d_tr["dates"][-15])
    return {
        "SC_H_ELITE": _match_trunc(tr_he_full, tr_he_tr, safe_hi, "he_score", "g_best"),
        "SC_H_MAIN": _match_trunc(tr_hm_full, tr_hm_tr, safe_hi, "hm_score", "g_best"),
    }


def run_expanding_walk_forward(cand_he: pd.DataFrame, cand_hm: pd.DataFrame, d: dict[str, Any]) -> list[dict[str, Any]]:
    wf_specs = [
        ("2020-08-24..2023-12-31", "2024_ex924", "2024-01-01", "2024-12-31", True),
        ("2020-08-24..2023-12-31", "2024_raw", "2024-01-01", "2024-12-31", False),
        ("2020-08-24..2024-12-31", "2025_full", "2025-01-01", "2025-12-31", False),
        ("2020-08-24..2025-12-31", "2026_ytd", "2026-01-01", "2026-12-01", False),
    ]
    out = []
    for tr_w, lbl, lo, hi, ex924 in wf_specs:
        r_he = eval_split_d15(cand_he, d, "g_X16_TP30_T16_60", "ex_X16_TP30_T16_60", rk_col="he_score", bps_list=(50,), periods=[(lbl, lo, hi, ex924)])["50bps"][lbl]
        r_hm = eval_split_d15(cand_hm, d, "g_X3_TP30_EXT8_NBL", "ex_X3_TP30_EXT8_NBL", rk_col="hm_score", bps_list=(50,), periods=[(lbl, lo, hi, ex924)])["50bps"][lbl]
        out.append({"train_window": tr_w, "test_label": lbl, "sc_h_elite": r_he, "sc_h_main": r_hm})
    return out


def run_stress_and_loo(trad: pd.DataFrame, d: dict[str, Any]) -> dict[str, Any]:
    pds = [SPLIT_IS, SPLIT_VAL, SPLIT_VAULT, SPLIT_FULL]
    he_pool = trad[(trad["d12_zb20_rate"] > 0.001) & trad["eco_r10_pass"]].copy()
    hm_pool = trad[trad["eco_v3_pass"]].copy()

    # 1. Threshold & liquidity stress (+/-20% neighborhood)
    thr_he = {f"thr_{t}": eval_split_d15(he_pool[he_pool["he_int"] >= t], d, "g_X16_TP30_T16_60", "ex_X16_TP30_T16_60", rk_col="he_score", bps_list=(50,), periods=pds)["50bps"] for t in (80, 81, 82, 83, 84)}
    thr_hm = {f"thr_{t}": eval_split_d15(hm_pool[(hm_pool["hm_int"] >= t) & hm_pool["clean_main"]], d, "g_X3_TP30_EXT8_NBL", "ex_X3_TP30_EXT8_NBL", rk_col="hm_score", bps_list=(50,), periods=pds)["50bps"] for t in (76, 77, 78, 79)}
    liq_he = {f"amt_{a}w": eval_split_d15(he_pool[(he_pool["he_int"] >= 82) & (he_pool["cand_amt_wan"] >= a)], d, "g_X16_TP30_T16_60", "ex_X16_TP30_T16_60", rk_col="he_score", bps_list=(50,), periods=pds)["50bps"] for a in (3000, 4000, 5000, 6000)}

    # 2. Exit +-20% neighborhood on SC_H_ELITE>=82 (X16 vs X17/X18/X19/X4/X3)
    exit_stress = {}
    for rl in ("X16_TP30_T16_60", "X17_TP28_T15_65", "X18_TP25_T15_60", "X19_TP35_T18_60", "X4_TP30_T12_65", "X3_TP30_EXT8_NBL", "E11_TP15_EXT8_NBL", "E14_TP15_H5"):
        exit_stress[rl] = eval_split_d15(he_pool[he_pool["he_int"] >= 82], d, f"g_{rl}", f"ex_{rl}", rk_col="he_score", bps_list=(50,), periods=pds)["50bps"]

    # 3. Real-turn veto cutoff +-20% (20% / 25% / 30% / none)
    rt_stress = {}
    for rcut in (20.0, 25.0, 30.0, 999.0):
        vp = np.where(he_pool["d10_real_turn_pct"] >= rcut, -8, 0) + np.where(he_pool["n4_lhb_oneday_surf_trap"] > 0.5, -6, 0) + np.where(he_pool["n4_reg_notice_30d_cnt"] >= 1.0, -5, 0)
        s_tmp = np.clip(he_pool["elite_sc_int"] + vp, 0, 100)
        rt_stress[f"rturn_{int(rcut)}"] = eval_split_d15(he_pool[s_tmp >= 82], d, "g_X16_TP30_T16_60", "ex_X16_TP30_T16_60", rk_col="he_score", bps_list=(50,), periods=pds)["50bps"]

    # 4. LOO Pillar Ablation on SC_H_MAIN (since p1..p6 explicit in compute_sc_v3_deinf600) + human vetoes
    pcols = ["p1_theme_thrust", "p2_dragon_switch", "p3_stag_gene", "p4_eff_anticrowd", "p5_cap_val_inst", "p6_mkt_eco"]
    loo_hm = {}
    cand_ref = hm_pool[(hm_pool["hm_int"] >= 78) & hm_pool["clean_main"]]
    for dc in [None, "human_veto", "tie_h1"] + pcols:
        w = hm_pool[hm_pool["clean_main"]].copy() if dc != "human_veto" else hm_pool.copy()
        if dc is None:
            sc = w["hm_int"].to_numpy(int); thr = 78; rkc = "hm_score"; lbl = "FULL_SC_H_MAIN"
        elif dc == "human_veto":
            sc = w["sc_int"].to_numpy(int); thr = 78; rkc = "score"; lbl = "DROP_human_veto_and_board"
        elif dc == "tie_h1":
            sc = w["hm_int"].to_numpy(int); thr = 78; w["rk_tmp"] = sc.astype(float) + w["tie_fmv_orth"]; rkc = "rk_tmp"; lbl = "DROP_tie_h1_use_v3tie"
        else:
            avg_p = int(round(cand_ref[dc].mean()))
            sc = (w["hm_int"] - w[dc]).to_numpy(int); thr = 78 - avg_p; w["rk_tmp"] = sc.astype(float) + w["tie_h1"]; rkc = "rk_tmp"; lbl = f"DROP_{dc}"
        loo_hm[lbl] = eval_split_d15(w[sc >= thr], d, "g_X3_TP30_EXT8_NBL", "ex_X3_TP30_EXT8_NBL", rk_col=rkc, bps_list=(50,), periods=pds)["50bps"]

    return {"thr_he": thr_he, "thr_hm": thr_hm, "liq_he": liq_he, "exit_stress_he": exit_stress, "rturn_stress_he": rt_stress, "loo_hm": loo_hm}

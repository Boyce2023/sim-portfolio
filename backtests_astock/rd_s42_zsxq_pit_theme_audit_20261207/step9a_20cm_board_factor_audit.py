#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step9a_20cm_board_factor_audit.py — 5Y/2Y 20cm Board-Factor (688 STAR vs 300 ChiNext) Audit."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

AUDIT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
S41_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for _p in (AUDIT_DIR, S41_DIR, YF_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _yf_data_lib as ydl  # noqa: E402
import _step9a_audit_lib as s9  # noqa: E402

OUT_JSON = AUDIT_DIR / "step9a_20cm_board_factor_audit.json"
OUT_CSV = AUDIT_DIR / "step9a_20cm_board_factor_audit.csv"


def _leg_base(p7c: dict[str, Any], key: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    df = p7c[key].copy().reset_index(drop=True)
    sc0 = df["old_score_uni"].to_numpy(float)
    is_688 = df["c6"].astype(str).str.startswith(("688", "689")).to_numpy(bool)
    if key == "l4":
        km0 = (~(df["c1k_below"] & df["old_ov"])).to_numpy(bool)
    elif key == "l2":
        km0 = np.ones(len(df), dtype=bool)
    else:
        km0 = (df["old_elig_a"] | df["old_elig_b"]).to_numpy(bool) & (~(df["c1k_below"] & df["old_ov"])).to_numpy(bool)
    return df, sc0, km0, is_688


def _get_specs(leg_name: str, sc0: np.ndarray, km0: np.ndarray, is_688: np.ndarray, thr: float, delta: float) -> list[tuple[str, np.ndarray, np.ndarray]]:
    if leg_name == "L2_Inst":
        return [
            ("M0_Base", sc0, km0),
            ("B1_688_Tiebreak_+4", sc0 + np.where((sc0 >= thr) & is_688, delta, 0.0), km0),
            ("B2_688_Bonus_+4", sc0 + np.where(is_688, delta, 0.0), km0),
            ("B3_300_Pen_-4", sc0 - np.where(~is_688, delta, 0.0), km0),
            ("B4_688_Only", sc0, km0 & is_688),
        ]
    if leg_name == "L1_LowOpen":
        return [
            ("M0_Base", sc0, km0),
            ("B1_300_Tiebreak_+4", sc0 + np.where((sc0 >= thr) & (~is_688), delta, 0.0), km0),
            ("B2_688_Pen_-4", sc0 - np.where(is_688, delta, 0.0), km0),
            ("B3_300_Only", sc0, km0 & (~is_688)),
        ]
    return [
        ("M0_Base", sc0, km0),
        ("B1_688_Tiebreak_+4", sc0 + np.where((sc0 >= thr) & is_688, delta, 0.0), km0),
        ("B2_688_Pen_-4", sc0 - np.where(is_688, delta, 0.0), km0),
    ]


def _run_pert_and_cliff(
    leg_name: str, df: pd.DataFrame, sc0: np.ndarray, km0: np.ndarray, is_688: np.ndarray, p7c: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pert_ep = [("FULL_5Y", "2021-01-04", "2026-12-03"), ("Y21_24", "2021-01-04", "2024-12-31"),
               ("Y2025", "2025-01-01", "2025-12-31"), ("Y2026", "2026-01-01", "2026-12-03"),
               ("LAST_2Y", "2025-02-14", "2026-12-03")]
    vnames = [nm for nm, _, _ in _get_specs(leg_name, sc0, km0, is_688, 70.0, 4.0) if nm != "M0_Base"]
    rng = np.random.default_rng(42)
    counts = {vn: {k: 0 for k in ("beat_5y", "beat_21_24", "beat_25", "beat_26", "beat_2y", "beat_both_25_26", "beat_all3_ep", "beat_ex2_5y", "beat_ex2_2y")} for vn in vnames}
    navs_5y = {vn: [] for vn in vnames}
    navs_2y = {vn: [] for vn in vnames}

    for _ in range(50):
        thr_p = float(rng.uniform(68.0, 72.0))
        del_p = float(rng.uniform(2.0, 6.0))
        sp = dict((vn, (sc, km)) for vn, sc, km in _get_specs(leg_name, sc0, km0, is_688, thr_p, del_p))
        ev0 = s9.eval_cands_epochs(s9.build_1leg_cands(df, *sp["M0_Base"], leg_name, thr=thr_p), p7c, pert_ep)
        for vn in vnames:
            evv = s9.eval_cands_epochs(s9.build_1leg_cands(df, *sp[vn], leg_name, thr=thr_p), p7c, pert_ep)
            b5 = evv["FULL_5Y"]["nav80"] > ev0["FULL_5Y"]["nav80"]
            b21 = evv["Y21_24"]["nav80"] > ev0["Y21_24"]["nav80"]
            b25 = evv["Y2025"]["nav80"] > ev0["Y2025"]["nav80"]
            b26 = evv["Y2026"]["nav80"] > ev0["Y2026"]["nav80"]
            b2y = evv["LAST_2Y"]["nav80"] > ev0["LAST_2Y"]["nav80"]
            counts[vn]["beat_5y"] += int(b5)
            counts[vn]["beat_21_24"] += int(b21)
            counts[vn]["beat_25"] += int(b25)
            counts[vn]["beat_26"] += int(b26)
            counts[vn]["beat_2y"] += int(b2y)
            counts[vn]["beat_both_25_26"] += int(b25 and b26)
            counts[vn]["beat_all3_ep"] += int(b21 and b25 and b26)
            counts[vn]["beat_ex2_5y"] += int(evv["FULL_5Y"]["ex2_nav80"] > ev0["FULL_5Y"]["ex2_nav80"])
            counts[vn]["beat_ex2_2y"] += int(evv["LAST_2Y"]["ex2_nav80"] > ev0["LAST_2Y"]["ex2_nav80"])
            navs_5y[vn].append(evv["FULL_5Y"]["nav80"])
            navs_2y[vn].append(evv["LAST_2Y"]["nav80"])

    pert_res = {
        vn: {**counts[vn],
             "nav80_5y_med": round(float(np.median(navs_5y[vn])), 4),
             "nav80_5y_min": round(float(np.min(navs_5y[vn])), 4),
             "nav80_2y_med": round(float(np.median(navs_2y[vn])), 4),
             "nav80_2y_min": round(float(np.min(navs_2y[vn])), 4)}
        for vn in vnames
    }
    cliff_rows = []
    for thr_c in [66.0, 68.0, 70.0, 72.0, 74.0]:
        for vn, sc_c, km_c in _get_specs(leg_name, sc0, km0, is_688, thr_c, 4.0):
            evc = s9.eval_cands_epochs(s9.build_1leg_cands(df, sc_c, km_c, leg_name, thr=thr_c), p7c, pert_ep)
            cliff_rows.append({
                "thr": thr_c, "variant": vn,
                "n_5y": evc["FULL_5Y"]["n"], "nav80_5y": evc["FULL_5Y"]["nav80"], "ex2_5y": evc["FULL_5Y"]["ex2_nav80"],
                "nav80_21_24": evc["Y21_24"]["nav80"], "nav80_25": evc["Y2025"]["nav80"], "nav80_26": evc["Y2026"]["nav80"],
                "n_2y": evc["LAST_2Y"]["n"], "nav80_2y": evc["LAST_2Y"]["nav80"], "ex2_2y": evc["LAST_2Y"]["ex2_nav80"],
            })
    return pert_res, cliff_rows


def audit_single_leg(
    leg_name: str, leg_key: str, p7c: dict[str, Any], s42_ctx: dict[str, Any],
    base_parts: dict[str, tuple[str, str, str, str, pd.DataFrame, np.ndarray, np.ndarray]],
    run_pert: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    df, sc0, km0, is_688 = _leg_base(p7c, leg_key)
    diag = s9.board_split_diag(df, sc0, km0, p7c, leg_name, thr=70.0)
    specs = _get_specs(leg_name, sc0, km0, is_688, 70.0, 4.0)

    res_vars: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    base_pk_5y = base_pk_2y = None
    for vn, sc_arr, km_arr in specs:
        cands = s9.build_1leg_cands(df, sc_arr, km_arr, leg_name, thr=70.0)
        ev = s9.eval_cands_epochs(cands, p7c, s9.EPOCHS_5Y, keep_picked=True)
        pk5 = ev["FULL_5Y"]["_picked80"]
        pk2 = ev["LAST_2Y"]["_picked80"]
        if vn == "M0_Base":
            base_pk_5y, base_pk_2y = pk5, pk2
        diff5 = s9.trade_diff_and_s42_occ(base_pk_5y, pk5, s42_ctx["hi_occ_days"])
        diff2 = s9.trade_diff_and_s42_occ(base_pk_2y, pk2, s42_ctx["hi_occ_days"])

        cur_parts = {**base_parts}
        _, sid, strat, tier, _, _, _ = base_parts[leg_key]
        cur_parts[leg_key] = (leg_key, sid, strat, tier, df, sc_arr, km_arr)
        s42_res = s9.run_s42_variant(s42_ctx, list(cur_parts.values()), thr=70.0)
        clean_ep = {ep: {k: v for k, v in d.items() if not k.startswith("_")} for ep, d in ev.items()}
        res_vars[vn] = {
            "epochs": clean_ep, "diff_5y": diff5, "diff_2y": diff2,
            "s42_5y": s42_res["s42_5y"], "s42_2y": s42_res["s42_2y"],
        }
        e5, e21, e25, ed25, e26, e2y = (clean_ep[k] for k in ("FULL_5Y", "Y21_24", "Y2025", "DEV_2025", "Y2026", "LAST_2Y"))
        s5, s2 = s42_res["s42_5y"], s42_res["s42_2y"]
        csv_rows.append({
            "scope": leg_name, "variant": vn,
            "n_5y": e5["n"], "wr80_5y": e5["wr80_pct"], "avg80_5y": e5["avg80_pct"], "nav30_5y": e5["nav30"], "nav80_5y": e5["nav80"], "mdd80_5y": e5["mdd80_pct"], "ex2_nav80_5y": e5["ex2_nav80"],
            "n_21_24": e21["n"], "avg80_21_24": e21["avg80_pct"], "nav80_21_24": e21["nav80"],
            "n_25": e25["n"], "avg80_25": e25["avg80_pct"], "nav80_25": e25["nav80"], "nav80_dev25": ed25["nav80"],
            "n_26": e26["n"], "avg80_26": e26["avg80_pct"], "nav80_26": e26["nav80"],
            "n_2y": e2y["n"], "wr80_2y": e2y["wr80_pct"], "avg80_2y": e2y["avg80_pct"], "nav80_2y": e2y["nav80"], "ex2_nav80_2y": e2y["ex2_nav80"],
            "swp_5y": diff5["n_swapped"], "drp_5y": diff5["n_dropped"], "add_5y": diff5["n_added"],
            "free_swp_5y": diff5["n_swapped_free_s42"], "free_drp_5y": diff5["n_dropped_free_s42"], "free_add_5y": diff5["n_added_free_s42"],
            "s42_5y_nav80": s5["FULL_5Y"]["nav80"], "s42_21_24_nav80": s5["Y21_24"]["nav80"], "s42_25_nav80": s5["Y2025"]["nav80"], "s42_26_nav80": s5["Y2026"]["nav80"],
            "s42_2y_nav80": s2["LAST_2Y"]["nav80"], "s42_2y_dev25_nav80": s2["DEV_2025"]["nav80"], "s42_2y_26_nav80": s2["Y2026"]["nav80"],
        })

    pert_res, cliff_rows = _run_pert_and_cliff(leg_name, df, sc0, km0, is_688, p7c) if run_pert else ({}, [])
    return {"board_split_m0": diag, "variants": res_vars, "perturbation_50": pert_res, "threshold_cliff": cliff_rows}, csv_rows


def audit_combined_board(
    p7c: dict[str, Any], s42_ctx: dict[str, Any],
    base_parts: dict[str, tuple[str, str, str, str, pd.DataFrame, np.ndarray, np.ndarray]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    df4, sc4, km4, b4 = _leg_base(p7c, "l4")
    df2, sc2, km2, b2 = _leg_base(p7c, "l2")
    df1, sc1, km1, b1 = _leg_base(p7c, "l1")

    def _l2_sp(thr: float, dl: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return dict((vn, (sc, km)) for vn, sc, km in _get_specs("L2_Inst", sc2, km2, b2, thr, dl))

    def _l1_sp(thr: float, dl: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return dict((vn, (sc, km)) for vn, sc, km in _get_specs("L1_LowOpen", sc1, km1, b1, thr, dl))

    combos = [
        ("C00_All_M0", "M0_Base", "M0_Base"),
        ("C01_L2Tie4_L1M0", "B1_688_Tiebreak_+4", "M0_Base"),
        ("C02_L2Bon4_L1M0", "B2_688_Bonus_+4", "M0_Base"),
        ("C03_L2Pen300_L1M0", "B3_300_Pen_-4", "M0_Base"),
        ("C04_L2Only688_L1M0", "B4_688_Only", "M0_Base"),
        ("C05_L2M0_L1Tie300", "M0_Base", "B1_300_Tiebreak_+4"),
        ("C06_L2M0_L1Pen688", "M0_Base", "B2_688_Pen_-4"),
        ("C07_L2M0_L1Only300", "M0_Base", "B3_300_Only"),
        ("C08_L2Tie4_L1Only300", "B1_688_Tiebreak_+4", "B3_300_Only"),
        ("C09_L2Bon4_L1Only300", "B2_688_Bonus_+4", "B3_300_Only"),
        ("C10_L2Pen300_L1Only300", "B3_300_Pen_-4", "B3_300_Only"),
        ("C11_L2Only688_L1Only300", "B4_688_Only", "B3_300_Only"),
        ("C12_L2Pen300_L1Pen688", "B3_300_Pen_-4", "B2_688_Pen_-4"),
        ("C13_L2Tie4_L1Pen688", "B1_688_Tiebreak_+4", "B2_688_Pen_-4"),
    ]
    l2_m, l1_m = _l2_sp(70.0, 4.0), _l1_sp(70.0, 4.0)
    res_combos: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    base_m5 = base_s42_t5 = None

    for cname, l2v, l1v in combos:
        s2_a, k2_a = l2_m[l2v]
        s1_a, k1_a = l1_m[l1v]
        uc = s9.build_merged_cands([(df4, sc4, km4, "L4"), (df2, s2_a, k2_a, "L2"), (df1, s1_a, k1_a, "L1")], thr=70.0)
        ev = s9.eval_cands_epochs(uc, p7c, s9.EPOCHS_5Y, keep_picked=True)
        pk5 = ev["FULL_5Y"]["_picked80"]
        if cname == "C00_All_M0":
            base_m5 = pk5
        mdiff = s9.trade_diff_and_s42_occ(base_m5, pk5, s42_ctx["hi_occ_days"])

        cur_parts = [
            base_parts["l4"],
            ("l2", "s_20cm_l2_inst", "20cm_l2_inst", "L2_Inst", df2, s2_a, k2_a),
            ("l1", "s_20cm_l1_lowopen", "20cm_l1_lowopen", "L1_LowOpen", df1, s1_a, k1_a),
        ]
        s42_res = s9.run_s42_variant(s42_ctx, cur_parts, thr=70.0)
        t5 = s42_res["_tdf80_5y"]
        if cname == "C00_All_M0":
            base_s42_t5 = t5
        k0 = {(str(r.buy_date), str(r.code6), str(r.sid)): float(r.net_ret) for r in base_s42_t5.itertuples(index=False)}
        k1 = {(str(r.buy_date), str(r.code6), str(r.sid)): float(r.net_ret) for r in t5.itertuples(index=False)}
        s42_diff = {
            "n_dropped": len(set(k0) - set(k1)),
            "n_added": len(set(k1) - set(k0)),
            "dropped": [{"dt": k[0], "c6": k[1], "sid": k[2], "r80": round(k0[k] * 100, 2)} for k in sorted(set(k0) - set(k1))][:12],
            "added": [{"dt": k[0], "c6": k[1], "sid": k[2], "r80": round(k1[k] * 100, 2)} for k in sorted(set(k1) - set(k0))][:12],
        }
        clean_ep = {ep: {k: v for k, v in d.items() if not k.startswith("_")} for ep, d in ev.items()}
        res_combos[cname] = {"l2_rule": l2v, "l1_rule": l1v, "merged_epochs": clean_ep, "merged_diff_5y": mdiff, "s42_5y": s42_res["s42_5y"], "s42_2y": s42_res["s42_2y"], "s42_trade_diff_5y": s42_diff}
        e5, e21, e25, ed25, e26, e2y = (clean_ep[k] for k in ("FULL_5Y", "Y21_24", "Y2025", "DEV_2025", "Y2026", "LAST_2Y"))
        s5, s2 = s42_res["s42_5y"], s42_res["s42_2y"]
        csv_rows.append({
            "scope": "COMBINED_MERGED_AND_S42", "variant": cname,
            "n_5y": e5["n"], "wr80_5y": e5["wr80_pct"], "avg80_5y": e5["avg80_pct"], "nav30_5y": e5["nav30"], "nav80_5y": e5["nav80"], "mdd80_5y": e5["mdd80_pct"], "ex2_nav80_5y": e5["ex2_nav80"],
            "n_21_24": e21["n"], "avg80_21_24": e21["avg80_pct"], "nav80_21_24": e21["nav80"],
            "n_25": e25["n"], "avg80_25": e25["avg80_pct"], "nav80_25": e25["nav80"], "nav80_dev25": ed25["nav80"],
            "n_26": e26["n"], "avg80_26": e26["avg80_pct"], "nav80_26": e26["nav80"],
            "n_2y": e2y["n"], "wr80_2y": e2y["wr80_pct"], "avg80_2y": e2y["avg80_pct"], "nav80_2y": e2y["nav80"], "ex2_nav80_2y": e2y["ex2_nav80"],
            "swp_5y": mdiff["n_swapped"], "drp_5y": mdiff["n_dropped"], "add_5y": mdiff["n_added"],
            "free_swp_5y": mdiff["n_swapped_free_s42"], "free_drp_5y": mdiff["n_dropped_free_s42"], "free_add_5y": mdiff["n_added_free_s42"],
            "s42_5y_nav80": s5["FULL_5Y"]["nav80"], "s42_21_24_nav80": s5["Y21_24"]["nav80"], "s42_25_nav80": s5["Y2025"]["nav80"], "s42_26_nav80": s5["Y2026"]["nav80"],
            "s42_2y_nav80": s2["LAST_2Y"]["nav80"], "s42_2y_dev25_nav80": s2["DEV_2025"]["nav80"], "s42_2y_26_nav80": s2["Y2026"]["nav80"],
        })

    # 50-run perturbation on MERGED_3LEG_20CM for all non-M0 combos
    rng = np.random.default_rng(42)
    pert_ep = [("FULL_5Y", "2021-01-04", "2026-12-03"), ("Y21_24", "2021-01-04", "2024-12-31"),
               ("Y2025", "2025-01-01", "2025-12-31"), ("Y2026", "2026-01-01", "2026-12-03"), ("LAST_2Y", "2025-02-14", "2026-12-03")]
    pert_m = {cn: {k: 0 for k in ("beat_5y", "beat_21_24", "beat_25", "beat_26", "beat_2y", "beat_both_25_26", "beat_all3_ep", "beat_ex2_5y", "beat_ex2_2y")} for cn, _, _ in combos if cn != "C00_All_M0"}
    for _ in range(50):
        thr_p = float(rng.uniform(68.0, 72.0))
        del_p = float(rng.uniform(2.0, 6.0))
        l2_p, l1_p = _l2_sp(thr_p, del_p), _l1_sp(thr_p, del_p)
        ev0 = s9.eval_cands_epochs(s9.build_merged_cands([(df4, sc4, km4, "L4"), (df2, *l2_p["M0_Base"], "L2"), (df1, *l1_p["M0_Base"], "L1")], thr=thr_p), p7c, pert_ep)
        for cn, l2v, l1v in combos[1:]:
            evv = s9.eval_cands_epochs(s9.build_merged_cands([(df4, sc4, km4, "L4"), (df2, *l2_p[l2v], "L2"), (df1, *l1_p[l1v], "L1")], thr=thr_p), p7c, pert_ep)
            b5, b21, b25, b26, b2y = evv["FULL_5Y"]["nav80"] > ev0["FULL_5Y"]["nav80"], evv["Y21_24"]["nav80"] > ev0["Y21_24"]["nav80"], evv["Y2025"]["nav80"] > ev0["Y2025"]["nav80"], evv["Y2026"]["nav80"] > ev0["Y2026"]["nav80"], evv["LAST_2Y"]["nav80"] > ev0["LAST_2Y"]["nav80"]
            pert_m[cn]["beat_5y"] += int(b5); pert_m[cn]["beat_21_24"] += int(b21); pert_m[cn]["beat_25"] += int(b25); pert_m[cn]["beat_26"] += int(b26)
            pert_m[cn]["beat_2y"] += int(b2y); pert_m[cn]["beat_both_25_26"] += int(b25 and b26); pert_m[cn]["beat_all3_ep"] += int(b21 and b25 and b26)
            pert_m[cn]["beat_ex2_5y"] += int(evv["FULL_5Y"]["ex2_nav80"] > ev0["FULL_5Y"]["ex2_nav80"]); pert_m[cn]["beat_ex2_2y"] += int(evv["LAST_2Y"]["ex2_nav80"] > ev0["LAST_2Y"]["ex2_nav80"])

    return {"combos": res_combos, "merged_perturbation_50": pert_m}, csv_rows


def _b41_2y_crosscheck(p7c: dict[str, Any], s42_ctx: dict[str, Any]) -> dict[str, Any]:
    """Exact step8b-style b41 2Y S4.2 check (keep b41 L4, swap L2/L1 from p7c)."""
    b41 = s42_ctx["b41"]
    d30_b, d80_b = b41["df30_9"], b41["df80_9"]
    keep30 = d30_b[~d30_b["sid"].isin({"s_20cm_l2_inst", "s_20cm_l1_lowopen"})].copy()
    keep80 = d80_b[~d80_b["sid"].isin({"s_20cm_l2_inst", "s_20cm_l1_lowopen"})].copy()
    df2, sc2, km2, b2 = _leg_base(p7c, "l2")
    df1, sc1, km1, b1 = _leg_base(p7c, "l1")
    l2_sp = dict((vn, (sc, km)) for vn, sc, km in _get_specs("L2_Inst", sc2, km2, b2, 70.0, 4.0))
    l1_sp = dict((vn, (sc, km)) for vn, sc, km in _get_specs("L1_LowOpen", sc1, km1, b1, 70.0, 4.0))
    checks = [
        ("C00_All_M0", "M0_Base", "M0_Base"),
        ("C01_L2Tie4_L1M0", "B1_688_Tiebreak_+4", "M0_Base"),
        ("C03_L2Pen300_L1M0", "B3_300_Pen_-4", "M0_Base"),
        ("C04_L2Only688_L1M0", "B4_688_Only", "M0_Base"),
        ("C07_L2M0_L1Only300", "M0_Base", "B3_300_Only"),
        ("C08_L2Tie4_L1Only300", "B1_688_Tiebreak_+4", "B3_300_Only"),
        ("C10_L2Pen300_L1Only300", "B3_300_Pen_-4", "B3_300_Only"),
        ("C11_L2Only688_L1Only300", "B4_688_Only", "B3_300_Only"),
    ]
    out = {}
    for nm, l2v, l1v in checks:
        r30, r80 = s9.build_s42_20cm_records([
            ("l2", "s_20cm_l2_inst", "20cm_l2_inst", "L2_Inst", df2, *l2_sp[l2v]),
            ("l1", "s_20cm_l1_lowopen", "20cm_l1_lowopen", "L1_LowOpen", df1, *l1_sp[l1v]),
        ], s42_ctx["exits_cache"], thr=70.0)
        d30 = pd.concat([keep30, r30[r30["buy_date"] >= "2025-02-14"]], ignore_index=True)
        d80 = pd.concat([keep80, r80[r80["buy_date"] >= "2025-02-14"]], ignore_index=True)
        s30, s80 = s9.s3b.run_s41_with_tier0(s42_ctx["assets"], d30, d80, s42_ctx["t0_5y_30"], s42_ctx["t0_5y_80"], s42_ctx["base_p"], "2025-02-14", "2026-12-03")
        sl30 = s9.slice_s42_sim(s30, [("LAST_2Y", "2025-02-14", "2026-12-03"), ("DEV_2025", "2025-02-14", "2025-12-31"), ("Y2026", "2026-01-01", "2026-12-03")])
        sl80 = s9.slice_s42_sim(s80, [("LAST_2Y", "2025-02-14", "2026-12-03"), ("DEV_2025", "2025-02-14", "2025-12-31"), ("Y2026", "2026-01-01", "2026-12-03")])
        out[nm] = {ep: {**sl80[ep], "nav30": sl30[ep]["nav"], "nav80": sl80[ep]["nav"]} for ep in sl80}
    return out


def main() -> None:
    t0 = time.time()
    p7c = pickle.load(open(AUDIT_DIR / "_cache/step7c_pit_cache.pkl", "rb"))
    b41 = pickle.load(open(S41_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    exits_cache = pickle.load(open(AUDIT_DIR / "_cache/step9a_5y_exits_cache.pkl", "rb"))
    assets = ydl.load_all_assets()
    s42_ctx = s9.prepare_s42_ctx(assets, b41, p7c, exits_cache)

    df4, sc4, km4, _ = _leg_base(p7c, "l4")
    df2, sc2, km2, _ = _leg_base(p7c, "l2")
    df1, sc1, km1, _ = _leg_base(p7c, "l1")
    base_parts = {
        "l4": ("l4", "s_20cm_l4_v11", "20cm_l4_v11", "L4_V11_DeepOpen", df4, sc4, km4),
        "l2": ("l2", "s_20cm_l2_inst", "20cm_l2_inst", "L2_Inst", df2, sc2, km2),
        "l1": ("l1", "s_20cm_l1_lowopen", "20cm_l1_lowopen", "L1_LowOpen", df1, sc1, km1),
    }

    print("[Step9a] Auditing L2_Inst, L1_LowOpen, L4_DeepOpen...", flush=True)
    res_l2, csv_l2 = audit_single_leg("L2_Inst", "l2", p7c, s42_ctx, base_parts, run_pert=True)
    res_l1, csv_l1 = audit_single_leg("L1_LowOpen", "l1", p7c, s42_ctx, base_parts, run_pert=True)
    res_l4, csv_l4 = audit_single_leg("L4_DeepOpen", "l4", p7c, s42_ctx, base_parts, run_pert=True)

    print("[Step9a] Auditing Combined MERGED_20CM + S4.2 (5Y & 2Y)...", flush=True)
    res_comb, csv_comb = audit_combined_board(p7c, s42_ctx, base_parts)
    b41_2y = _b41_2y_crosscheck(p7c, s42_ctx)

    pd.DataFrame(csv_l2 + csv_l1 + csv_l4 + csv_comb).to_csv(OUT_CSV, index=False)
    payload = {
        "audit_id": "step9a_20cm_board_factor_audit",
        "elapsed_sec": round(time.time() - t0, 2),
        "L2_Inst": res_l2, "L1_LowOpen": res_l1, "L4_DeepOpen": res_l4,
        "Combined": res_comb, "b41_2y_crosscheck": b41_2y,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step9a DONE in {time.time()-t0:.1f}s] Saved {OUT_JSON.name} & {OUT_CSV.name}")


if __name__ == "__main__":
    main()

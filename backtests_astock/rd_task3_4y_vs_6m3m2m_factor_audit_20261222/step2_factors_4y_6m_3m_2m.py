#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_factors_4y_6m_3m_2m.py — Layer 2: Sign-verified 8-strategy factor & score health audit."""
from __future__ import annotations

import os
import pickle
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

from _audit_utils import (
    CN_LABELS, OUT, RAW, S62, SD_L1, SD_L2, SD_L4,
    bh_fdr, eval_oriented_window,
)

DROPPED_3TO4 = {"f_T09_seal_early", "f_T15_peers_nuke", "f_T18_csi_drop", "f_T21_lh3"}


def _bool_col(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].infer_objects(copy=False).fillna(False).to_numpy(bool) if col in df.columns else np.zeros(len(df), bool)


def load_all_strategies() -> list[dict[str, Any]]:
    """Load all 8 active S6.2 strategies with verified score formulas & exact factor weights."""
    strats: list[dict[str, Any]] = []

    # 1. s_1to2 (34 active; f_sp_nbad=0 and f_bon_tp_ir removed in S4.4 live fast_1to2_today.py)
    d12 = pickle.load(open(RAW / "raw_1to2.pkl", "rb")).copy()
    fc12_all = [c for c in d12.columns if c.startswith("f_")]
    err12 = float(np.max(np.abs(d12["s45_score"].to_numpy(float) - d12[fc12_all].sum(axis=1).to_numpy(float))))
    assert err12 < 1e-6, f"s_1to2 formula mismatch: {err12}"
    fc12 = [c for c in fc12_all if c not in ("f_sp_nbad", "f_bon_tp_ir")]
    d12["_sc_health"] = d12["s45_score"].to_numpy(float)
    d12["_thr_health"] = d12["thr_vec"].to_numpy(float)
    d12["_health_mask"] = (d12["sp_score"].to_numpy(float) >= 45.0)
    strats.append({
        "sid": "s_1to2", "df": d12, "dt_col": "dt", "ret_col": "net_ret_080",
        "score_col": "_sc_health", "thr_col": "_thr_health", "health_mask_col": "_health_mask",
        "formula_note": f"s45_score=sum(36 f_), err={err12:.1e}; excl S4.4 dead f_sp_nbad/f_bon_tp_ir",
        "factors": [(c, 1.0, True, "sum") for c in fc12],
    })

    # 2. s_2to3 (19 active; open_pct in [-6.5%, +2.5%])
    d23 = pickle.load(open(RAW / "raw_2to3.pkl", "rb")).copy()
    d23 = d23[d23["open_pct"].between(-0.065, 0.025)].copy()
    fc23 = [c for c in d23.columns if c.startswith("f_")]
    err23 = float(np.max(np.abs(d23["s45_score"].to_numpy(float) - (60.0 + d23[fc23].sum(axis=1).to_numpy(float)))))
    assert err23 < 1e-6, f"s_2to3 formula mismatch: {err23}"
    d23["_sc_health"] = d23["s45_score"].to_numpy(float)
    d23["_thr_health"] = 90.0
    d23["_health_mask"] = _bool_col(d23, "bmask") & (d23["plate_sz"].to_numpy(int) < 15)
    strats.append({
        "sid": "s_2to3", "df": d23, "dt_col": "dt", "ret_col": "net_ret_080",
        "score_col": "_sc_health", "thr_col": "_thr_health", "health_mask_col": "_health_mask",
        "formula_note": f"s45_score=60+sum(19 f_), err={err23:.1e}; gate open[-6.5,+2.5]% (health +bmask&plate<15)",
        "factors": [(c, 1.0, True, "sum") for c in fc23],
    })

    # 3. s_3to4 (17 active; buyable; subtract 4 S6.2-dropped dead zombies)
    d34 = pickle.load(open(S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_3to4_full_pool.pkl", "rb")).copy()
    d34 = d34[_bool_col(d34, "can_buy")].copy()
    fc34 = [c for c in d34.columns if c.startswith("f_") and c not in DROPPED_3TO4 and c not in ("f_U01_pos20", "f_T17_to_out")]
    z_sum = d34[list(DROPPED_3TO4)].sum(axis=1).to_numpy(float)
    d34["_sc_health"] = d34["sc_s45"].to_numpy(float) - z_sum
    err34 = float(np.max(np.abs(d34["_sc_health"].to_numpy(float) - (78.0 + d34[fc34].sum(axis=1).to_numpy(float)))))
    assert err34 < 1e-6, f"s_3to4 formula mismatch: {err34}"
    d34["_thr_health"] = 90.0
    d34["_health_mask"] = _bool_col(d34, "bmask")
    strats.append({
        "sid": "s_3to4", "df": d34, "dt_col": "dt", "ret_col": "net_ret_080",
        "score_col": "_sc_health", "thr_col": "_thr_health", "health_mask_col": "_health_mask",
        "formula_note": f"sc_s62=78+sum(17 active), err={err34:.1e}; excl T09/T15/T18/T21/T17/U01_pos20",
        "factors": [(c, 1.0, True, "sum") for c in fc34],
    })

    # 4. s_4to5 (17 active; buyable; excl legacy qsell & dropped obc_turn/lh3)
    d45 = pickle.load(open(S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_4to5_full_pool.pkl", "rb")).copy()
    d45 = d45[_bool_col(d45, "can_buy")].copy()
    fc45 = [c for c in d45.columns if c.startswith("f45_") and c not in ("f45_lhb_quant_sell", "f45_left_obc_turn", "f45_lhb_lh3")]
    res45 = d45["sc_s45"].to_numpy(float) - (100.0 + d45[fc45].sum(axis=1).to_numpy(float))
    n_bad45 = int((np.abs(res45) > 1e-6).sum())
    d45["_sc_health"] = d45["sc_s45"].to_numpy(float)
    d45["_thr_health"] = 114.0
    d45["_health_mask"] = _bool_col(d45, "in_base_pool")
    strats.append({
        "sid": "s_4to5", "df": d45, "dt_col": "dt", "ret_col": "net_ret_080",
        "score_col": "_sc_health", "thr_col": "_thr_health", "health_mask_col": "_health_mask",
        "formula_note": f"sc_s45=100+sum(17 active); {n_bad45} Nov/Dec26 rows w/ ext resid max={np.max(np.abs(res45)):.1f}",
        "factors": [(c, 1.0, True, "sum") for c in fc45],
    })

    # 5. s_high (19 active + sweet_bonus; exact S6.0 score, NO -999 sentinel!)
    dhi = pickle.load(open(S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_shigh_full_pool.pkl", "rb")).copy()
    dhi = dhi[_bool_col(dhi, "sim_ok")].copy()
    dropped_hi = {"f_qu1", "f_kpl_theme", "f_top_locked"}
    fchi = [c for c in dhi.columns if c.startswith("f_") and c not in dropped_hi]
    sc_hi_pre = dhi["base_v51"].to_numpy(float) - dhi[list(dropped_hi)].sum(axis=1).to_numpy(float)
    err_hi = float(np.max(np.abs(sc_hi_pre - (60.0 + dhi[fchi].sum(axis=1).to_numpy(float)))))
    assert err_hi < 1e-6, f"s_high formula mismatch: {err_hi}"
    sw_ok = _bool_col(dhi, "in_pion_sweet")
    dhi["sweet_bonus_s60"] = np.where((sc_hi_pre >= 88.0) & sw_ok, 6.0, 0.0)
    dhi["_sc_health"] = sc_hi_pre + dhi["sweet_bonus_s60"].to_numpy(float)
    dhi["_thr_health"] = 88.0
    veto_hi = _bool_col(dhi, "a1_a4_veto") | _bool_col(dhi, "us_drop_veto") | _bool_col(dhi, "early_launch_veto")
    dhi["_health_mask"] = ~veto_hi
    strats.append({
        "sid": "s_high", "df": dhi, "dt_col": "buy_date", "ret_col": "net_ret_080",
        "score_col": "_sc_health", "thr_col": "_thr_health", "health_mask_col": "_health_mask",
        "formula_note": f"sc_s60=60+sum(19 active)+sweet_bonus, err={err_hi:.1e}; fixed -999 sentinel bug",
        "factors": [(c, 1.0, True, "sum") for c in fchi] + [("sweet_bonus_s60", 1.0, True, "post_thr")],
    })

    # 6. s_20cm_l1_lowopen (7 active A/K/d_p + 7 dead B-branch cols with 0 score weight!)
    l1 = pd.read_parquet(S62 / "w8_factor_prune_20cm/_cache/l1_5y_pool.parquet").copy()
    l1 = l1[_bool_col(l1, "gates_active")].copy()
    assert int(_bool_col(l1, "elig_b").sum()) == 0, "Unexpected elig_b active row!"
    c_l1 = 10.0 / SD_L1
    l1_chk = 70.0 + (l1[["a_op", "a_sr", "a_zt60", "a_yz20", "k_mon_pts"]].sum(axis=1).to_numpy(float) - 20.21573693817147) * c_l1 + l1["d_p1"].to_numpy(float) + l1["d_p2_siph"].to_numpy(float)
    err_l1 = float(np.nanmax(np.abs(l1["score"].to_numpy(float) - l1_chk)))
    assert err_l1 < 1e-3, f"l1 formula mismatch: {err_l1}"
    l1["_sc_health"] = l1["score"].to_numpy(float)
    l1["_thr_health"] = 70.0
    l1["_health_mask"] = True
    l1_facs = [
        ("a_op", c_l1, True, "scaled_A"), ("a_sr", c_l1, True, "scaled_A"),
        ("a_zt60", c_l1, True, "scaled_A"), ("a_yz20", c_l1, True, "scaled_A"),
        ("k_mon_pts", c_l1, True, "scaled_K"), ("d_p1", 1.0, True, "delta"),
        ("d_p2_siph", 1.0, True, "delta"),
        # Dead B branch (0 weight in score; orient +1.0 for diagnostic spread only!)
        ("b_demine", 1.0, False, "DEAD_B_0wt"), ("b_d10st", 1.0, False, "DEAD_B_0wt"),
        ("b_d10op", 1.0, False, "DEAD_B_0wt"), ("b_pcnt", 1.0, False, "DEAD_B_0wt"),
        ("b_pr1", 1.0, False, "DEAD_B_0wt"), ("b_op", 1.0, False, "DEAD_B_0wt"),
        ("b_amt", 1.0, False, "DEAD_B_0wt"),
    ]
    strats.append({
        "sid": "s_20cm_l1_lowopen", "df": l1, "dt_col": "buy_date", "ret_col": "net_ret",
        "score_col": "_sc_health", "thr_col": "_thr_health", "health_mask_col": "_health_mask",
        "formula_note": f"score=70+(A+K-20.22)*{c_l1:.3f}+d_p1+d_p2_siph, err={err_l1:.1e}; elig_b=0 (B* 0 weight)",
        "factors": l1_facs,
    })

    # 7. s_20cm_l2_inst (14 cols; scaled sc_* + delta d_*)
    l2 = pd.read_parquet(S62 / "w8_factor_prune_20cm/_cache/l2_5y_pool.parquet").copy()
    l2 = l2[_bool_col(l2, "gates_active")].copy()
    c_l2 = 10.0 / SD_L2
    l2_sc = ["sc_b_kpl_mon", "sc_b_kpl_spb", "sc_b_air", "sc_c_micro", "sc_c_op", "sc_d_old", "sc_d_core", "sc_d_inst", "sc_d_zsxq"]
    l2_d = ["d_p1", "d_p2", "d_p3a", "d_quad1", "d_nolead"]
    l2_chk = 70.0 + (l2[l2_sc].sum(axis=1).to_numpy(float) - 4.5) * c_l2 + 0.5 + l2[l2_d].sum(axis=1).to_numpy(float)
    err_l2 = float(np.nanmax(np.abs(l2["score_pre_c2"].to_numpy(float) - l2_chk)))
    assert err_l2 < 1e-3, f"l2 formula mismatch: {err_l2}"
    l2["_sc_health"] = l2["score"].to_numpy(float)
    l2["_thr_health"] = 70.0
    l2["_health_mask"] = True
    strats.append({
        "sid": "s_20cm_l2_inst", "df": l2, "dt_col": "buy_date", "ret_col": "net_ret",
        "score_col": "_sc_health", "thr_col": "_thr_health", "health_mask_col": "_health_mask",
        "formula_note": f"score_pre_c2=70.5+(sum(sc)-4.5)*{c_l2:.3f}+sum(d), err={err_l2:.1e}; c2_pen post-thr",
        "factors": [(c, c_l2, True, "scaled_sc") for c in l2_sc] + [(c, 1.0, True, "delta") for c in l2_d],
    })

    # 8. s_20cm_l4_v11 (CRITICAL SIGN FIX: b1_pen is -1.0, b1_250 is -4.0!)
    l4 = pd.read_parquet(S62 / "w8_factor_prune_20cm/_cache/l4_5y_pool.parquet").copy()
    l4 = l4[_bool_col(l4, "gates_active")].copy()
    c_l4 = 10.0 / SD_L4
    l4_f = ["f_op", "f_rfm", "f_dist3", "f_zt60", "f_sr_s45", "f_inst", "f_m10", "f_yz20_s45", "f_mon"]
    l4_chk = 70.0 + (70.0 + l4[l4_f].sum(axis=1).to_numpy(float) - 76.0) * c_l4 + l4["p1_d"].to_numpy(float) - l4["b1_pen"].to_numpy(float)
    err_l4 = float(np.nanmax(np.abs(l4["score"].to_numpy(float) - l4_chk)))
    assert err_l4 < 1e-3, f"l4 formula mismatch: {err_l4}"
    l4["_sc_health"] = l4["score"].to_numpy(float)
    l4["_thr_health"] = 70.0
    l4["_health_mask"] = True
    l4_facs = (
        [(c, c_l4, True, "scaled_f") for c in l4_f]
        + [("p1_d", 1.0, True, "delta")]
        + [("b1_250", -4.0, True, "NEG_PENALTY_PROXY"), ("b1_pen", -1.0, True, "NEG_PENALTY")]
        + [("b2_trad", 1.0, False, "HARD_VETO_0VAR"), ("delta_e02_s5", 1.0, True, "POST_RANK1_PEN")]
    )
    strats.append({
        "sid": "s_20cm_l4_v11", "df": l4, "dt_col": "buy_date", "ret_col": "net_ret",
        "score_col": "_sc_health", "thr_col": "_thr_health", "health_mask_col": "_health_mask",
        "formula_note": f"score=70+(sum(f)-6)*{c_l4:.3f}+p1_d-b1_pen, err={err_l4:.1e}; b1_pen sign=-1.0!",
        "factors": l4_facs,
    })
    return strats


def _score_health(df: pd.DataFrame, lo: str, hi: str) -> dict[str, Any]:
    sub = df[(df["_dt"] >= lo) & (df["_dt"] <= hi) & df["_hm"]]
    if sub.empty:
        return {"N": 0, "pN": 0, "p%": np.nan, "f%": np.nan, "wr%": np.nan, "IC": np.nan}
    sc = sub["_sc"].to_numpy(float)
    th = sub["_th"].to_numpy(float)
    r = sub["_r"].to_numpy(float)
    ok = np.isfinite(sc) & np.isfinite(r)
    sc, th, r = sc[ok], th[ok], r[ok]
    if len(sc) == 0:
        return {"N": 0, "pN": 0, "p%": np.nan, "f%": np.nan, "wr%": np.nan, "IC": np.nan}
    pm = sc >= th
    ic = float(stats.spearmanr(sc, r).statistic) if (len(sc) >= 3 and len(np.unique(sc)) > 1) else np.nan
    return {
        "N": int(len(sc)), "pN": int(pm.sum()),
        "p%": round(float(r[pm].mean() * 100.0), 2) if pm.any() else np.nan,
        "f%": round(float(r[~pm].mean() * 100.0), 2) if (~pm).any() else np.nan,
        "wr%": round(float((r[pm] > 0).mean() * 100.0), 1) if pm.any() else np.nan,
        "IC": round(ic, 3) if np.isfinite(ic) else np.nan,
    }


def classify_bucket(in_act: bool, h: dict, m6: dict, m3: dict, m2: dict) -> tuple[str, str]:
    if not in_act:
        return "LOW_N_OR_GUARD", "DEAD_OR_VETO_ZERO_WT"
    if pd.isna(m6["spread"]) or pd.isna(m3["spread"]):
        return "LOW_N_OR_GUARD", "ZERO_VAR_6M_OR_3M"
    hs, s6, s3, s2 = h["spread"], m6["spread"], m3["spread"], m2["spread"]
    # 1. TRUE_STRUCTURAL_REVERSAL
    if pd.notna(hs) and hs >= 0.8 and s6 <= -1.0 and s3 <= -1.0 and m6["act_N"] >= 10 and m6["min_side_N"] >= 5 and m3["min_side_N"] >= 3:
        return "TRUE_STRUCTURAL_REVERSAL", "STRUCT_REV"
    # 2. RECENT_3M_REVERSAL (3M & 2M <= -1.5%, act_N >= 6)
    if pd.notna(s2) and s3 <= -1.5 and s2 <= -1.5 and m3["act_N"] >= 6 and m3["min_side_N"] >= 3:
        return "RECENT_3M_REVERSAL", "RECENT_3M_NEG"
    # 3. DECAYED_REDUNDANT (|6M| <= 0.8 & |3M| <= 0.8, 6M act_N >= 15)
    if abs(s6) <= 0.8 and abs(s3) <= 0.8 and m6["act_N"] >= 15 and m6["min_side_N"] >= 5:
        tag = "DECAY_FROM_POS" if (pd.notna(hs) and hs >= 0.5) else "ALWAYS_FLAT_OR_NEG"
        return "DECAYED_REDUNDANT", tag
    # 4. SOLID_MOAT (positive across HIST_4Y, 6M, and 3M)
    if pd.notna(hs) and hs > 0.0 and s6 > 0.0 and s3 > 0.0 and m6["min_side_N"] >= 5 and m3["min_side_N"] >= 3:
        return "SOLID_MOAT", "ALL3_POS"
    # 5. LOW_N_OR_GUARD / borderline mixed sub-tags
    if m6["act_N"] < 10 or m6["min_side_N"] < 5 or m3["min_side_N"] < 3:
        return "LOW_N_OR_GUARD", "LOW_N_SMALL_SIDE"
    if pd.notna(hs) and hs < 0 and s6 <= -1.0 and s3 <= -1.0:
        return "LOW_N_OR_GUARD", "ALWAYS_NEG_HIST_TO_3M"
    if s6 < 0 and s3 < 0:
        return "LOW_N_OR_GUARD", "SOFT_NEG_6M_3M"
    if s6 < 0 and s3 >= 0:
        return "LOW_N_OR_GUARD", "MIXED_NEG6M_POS3M"
    if s6 >= 0 and s3 < 0:
        return "LOW_N_OR_GUARD", "MIXED_POS6M_NEG3M"
    return "LOW_N_OR_GUARD", "BORDERLINE_OR_HIST_NEG"


def main() -> None:
    t0 = time.time()
    strats = load_all_strategies()
    health_rows, fac_rows, sign_rows = [], [], []

    for st in strats:
        sid = st["sid"]
        d = st["df"].copy()
        d["_dt"] = d[st["dt_col"]].astype(str).str[:10]
        d["_r"] = pd.to_numeric(d[st["ret_col"]], errors="coerce")
        d["_sc"] = pd.to_numeric(d[st["score_col"]], errors="coerce")
        d["_th"] = pd.to_numeric(d[st["thr_col"]], errors="coerce") if isinstance(st["thr_col"], str) else float(st["thr_col"])
        d["_hm"] = d[st["health_mask_col"]].to_numpy(bool)
        d = d[np.isfinite(d["_r"])].copy()
        max_dt = str(d["_dt"].max())
        min_dt = str(d["_dt"].min())

        sign_rows.append({"sid": sid, "min_dt": min_dt, "max_dt": max_dt, "rows": len(d), "n_factors": len(st["factors"]), "formula_check": st["formula_note"]})

        # Strategy score health across all windows
        sh_row: dict[str, Any] = {"sid": sid, "min_dt": min_dt, "max_dt": max_dt}
        for wn, lo, hi in [
            ("Y22_25", "2021-01-01", "2025-12-31"),
            ("26H1", "2026-01-01", "2026-06-14"),
            ("H4Y", "2021-01-01", "2026-06-14"),
            ("M6", "2026-06-15", max_dt),
            ("M3", "2026-09-15", max_dt),
            ("M2", "2026-10-15", max_dt),
        ]:
            h = _score_health(d, lo, hi)
            sh_row[f"{wn}_N"] = h["N"]
            sh_row[f"{wn}_pN"] = h["pN"]
            sh_row[f"{wn}_p%"] = h["p%"]
            sh_row[f"{wn}_f%"] = h["f%"]
            sh_row[f"{wn}_wr%"] = h["wr%"]
            sh_row[f"{wn}_IC"] = h["IC"]
        health_rows.append(sh_row)

        # Factor slices
        r_all = d["_r"].to_numpy(float)
        dt_all = d["_dt"].to_numpy()
        m_y2225 = dt_all <= "2025-12-31"
        m_26h1 = (dt_all >= "2026-01-01") & (dt_all <= "2026-06-14")
        m_h4y = dt_all <= "2026-06-14"
        m_6m = dt_all >= "2026-06-15"
        m_3m = dt_all >= "2026-09-15"
        m_2m = dt_all >= "2026-10-15"

        for fc, coef, in_act, role in st["factors"]:
            raw_v = pd.to_numeric(d[fc], errors="coerce").to_numpy(float)
            contrib = raw_v * float(coef)
            e_y = eval_oriented_window(contrib[m_y2225], r_all[m_y2225])
            e_h1 = eval_oriented_window(contrib[m_26h1], r_all[m_26h1])
            e_h = eval_oriented_window(contrib[m_h4y], r_all[m_h4y])
            e_6 = eval_oriented_window(contrib[m_6m], r_all[m_6m])
            e_3 = eval_oriented_window(contrib[m_3m], r_all[m_3m])
            e_2 = eval_oriented_window(contrib[m_2m], r_all[m_2m])
            bucket, sub_tag = classify_bucket(in_act, e_h, e_6, e_3, e_2)
            # Duplicate proxy b1_250 notes same physics as b1_pen
            fac_rows.append({
                "sid": sid, "factor": fc, "cn_label": CN_LABELS.get((sid, fc), fc),
                "score_coef": round(float(coef), 4), "in_active_score": in_act, "role": role,
                "max_dt": max_dt, "bucket": bucket, "sub_tag": sub_tag,
                "y2225_sp%": e_y["spread"], "y2225_ic": e_y["ic"],
                "h1_26_sp%": e_h1["spread"], "h1_26_actN": e_h1["act_N"],
                "h4y_N": e_h["N"], "h4y_actN": e_h["act_N"], "h4y_minN": e_h["min_side_N"],
                "h4y_sp%": e_h["spread"], "h4y_ic": e_h["ic"], "h4y_p": e_h["p"],
                "m6_N": e_6["N"], "m6_actN": e_6["act_N"], "m6_minN": e_6["min_side_N"],
                "m6_sp%": e_6["spread"], "m6_ic": e_6["ic"], "m6_p": e_6["p"],
                "m3_N": e_3["N"], "m3_actN": e_3["act_N"], "m3_minN": e_3["min_side_N"],
                "m3_sp%": e_3["spread"], "m3_ic": e_3["ic"], "m3_p": e_3["p"],
                "m2_N": e_2["N"], "m2_actN": e_2["act_N"], "m2_minN": e_2["min_side_N"],
                "m2_sp%": e_2["spread"], "m2_ic": e_2["ic"], "m2_p": e_2["p"],
            })

    hdf = pd.DataFrame(health_rows)
    fdf = pd.DataFrame(fac_rows)
    sdf = pd.DataFrame(sign_rows)

    # BH-FDR across active factors with finite p-values
    for px in ("h4y", "m6", "m3"):
        p_col = f"{px}_p"
        q_col = f"{px}_q"
        fdf[q_col] = np.nan
        ok = fdf["in_active_score"] & fdf[p_col].notna()
        if ok.any():
            fdf.loc[ok, q_col] = np.round(bh_fdr(fdf.loc[ok, p_col].to_numpy(float)), 4)

    hdf.to_csv(OUT / "strategy_health_4y_6m_3m_2m.csv", index=False)
    fdf.to_csv(OUT / "all_factors_4y_6m_3m_2m.csv", index=False)
    sdf.to_csv(OUT / "s62_factor_sign_verification.csv", index=False)

    print(f"[step2 DONE in {time.time()-t0:.1f}s] strats={len(hdf)}, factors={len(fdf)} (active={int(fdf['in_active_score'].sum())})")
    print("Bucket counts (ALL):", fdf["bucket"].value_counts().to_dict())
    print("Bucket counts (ACTIVE):", fdf[fdf["in_active_score"]]["bucket"].value_counts().to_dict())
    print("\n--- STRATEGY SCORE HEALTH ---")
    print(hdf[["sid", "max_dt", "H4Y_pN", "H4Y_p%", "H4Y_f%", "H4Y_IC", "M6_pN", "M6_p%", "M6_f%", "M6_IC", "M3_pN", "M3_p%", "M3_f%", "M3_IC", "M2_pN", "M2_p%", "M2_IC"]].to_string(index=False))
    print("\n--- TRUE_STRUCTURAL_REVERSAL / RECENT_3M_REVERSAL / DECAYED_REDUNDANT ---")
    flg = fdf[fdf["bucket"].isin(["TRUE_STRUCTURAL_REVERSAL", "RECENT_3M_REVERSAL", "DECAYED_REDUNDANT"])]
    print(flg[["sid", "factor", "bucket", "sub_tag", "h4y_sp%", "m6_actN", "m6_sp%", "m3_actN", "m3_sp%", "m2_sp%", "h4y_q", "m6_q", "m3_q"]].to_string(index=False))
    print("\n--- CHECK b1_250 / b1_pen / b_pcnt ---")
    print(fdf[fdf["factor"].isin(["b1_250", "b1_pen", "b_pcnt", "a_op", "a_sr", "a_zt60", "a_yz20", "k_mon_pts", "d_p1", "d_p2_siph"])][["sid", "factor", "score_coef", "in_active_score", "bucket", "sub_tag", "h4y_sp%", "m6_sp%", "m3_sp%", "m2_sp%"]].to_string(index=False))


if __name__ == "__main__":
    main()

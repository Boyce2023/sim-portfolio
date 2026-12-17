#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_single_leg_loo_ablation.py — Strict 5Y LOO ablation for every L4/L2/L1 factor."""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from _w8_common import CACHE_DIR, OUT_DIR, SD_L1, SD_L2, SD_L4, THR_L1, WINDOWS_4, apply_l4_s5_e02, bh_fdr, pwl
import _w8_metrics as wm  # noqa: E402
import _w8_pit_stores as ps  # noqa: E402


def _polarity_masks(contrib: np.ndarray, elig: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    el = np.ones(len(contrib), dtype=bool) if elig is None else elig.astype(bool)
    v = np.where(np.isfinite(contrib), contrib, 0.0)
    if not el.any():
        return np.zeros(len(contrib), dtype=bool), np.zeros(len(contrib), dtype=bool)
    ve = v[el]
    mn, mx = float(np.min(ve)), float(np.max(ve))
    if mn >= -1e-9 and mx > 1e-9:
        good, bad = el & (v > 1e-9), el & (v <= 1e-9)
    elif mx <= 1e-9 and mn < -1e-9:
        good, bad = el & (v >= -1e-9), el & (v < -1e-9)
    else:
        good, bad = el & (v > 0.0), el & (v <= 0.0)
    if (int(good.sum()) < 5 or int(bad.sum()) < 5) and (mx - mn > 1e-9):
        med = float(np.median(ve))
        good, bad = el & (v > med), el & (v <= med)
        if int(good.sum()) < 5:
            good, bad = el & (v >= med), el & (v < med)
    return good, bad


def _leg_base(df: pd.DataFrame, cal: list[str], c3: dict[str, float], is_l2: bool = False, is_l4_e02: bool = False) -> tuple[dict, dict]:
    sub_raw = df.loc[df["gates_active"] & (df["score"] >= 70.0)].copy()
    sub = apply_l4_s5_e02(sub_raw, apply_e02=True) if is_l4_e02 else sub_raw
    bm, bcnt = {}, {}
    bd = sub_raw["buy_date"].astype(str).to_numpy()
    for wn, lo, hi in WINDOWS_4:
        bm[wn] = wm.eval_single_slot_window(sub, cal, c3, lo, hi, is_l2=is_l2)
        bcnt[wn] = int(((bd >= lo) & (bd <= hi)).sum())
    return bm, bcnt


def _l4_audit(df: pd.DataFrame, cal: list[str], c3: dict[str, float]) -> list[dict[str, Any]]:
    bm, bcnt = _leg_base(df, cal, c3, is_l4_e02=True)
    sc0 = df["score"].to_numpy(float)
    km_ns = df["gates_active"].to_numpy(bool)
    items = [
        ("L4_F01_open_gap", df["f_op"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F02_rfm_le20", df["f_rfm"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F03_dist3d30_ge10", df["f_dist3"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F04_zt60d_ge2", df["f_zt60"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F05_seal_pen_S45", df["f_sr_s45"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F06_inst_pos", df["f_inst"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F07_mkt10_zt", df["f_m10"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F08_yizi20_pen_S45", df["f_yz20_s45"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F09_monday_pen", df["f_mon"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_P1_short", df["p1_d"].to_numpy(float)),
        ("L4_B1_250pen", -df["b1_pen"].to_numpy(float)),
    ]
    out = []
    for fnm, cv in items:
        gm, badm = _polarity_masks(cv, km_ns)
        da = wm.eval_dim_a(df, gm, badm)
        if fnm == "L4_F05_seal_pen_S45":
            v_no = 70.0 + df["f_op"].to_numpy(float) + df["f_rfm"].to_numpy(float) + df["f_dist3"].to_numpy(float) + df["f_zt60"].to_numpy(float) + df["f_inst"].to_numpy(float) + df["f_m10"].to_numpy(float) + df["f_yz20_s45"].to_numpy(float) + df["f_mon"].to_numpy(float)
            sc_l = 70.0 + (v_no - 76.0) / SD_L4 * 10.0 + df["p1_d"].to_numpy(float) - df["b1_pen"].to_numpy(float)
        else:
            sc_l = sc0 - cv
        db = wm.eval_dim_b_loo(df, bm, bcnt, km_ns & (sc_l >= 70.0), sc_l, km_ns, cal, c3, False, is_l4_e02=True, apply_e02=True)
        out.append({"leg": "s_20cm_l4_v11", "factor": fnm, "kind": "score", "dim_a": da, "dim_b": db})
    # S5 E02 Rank-1 mainop penalty
    e02_cv = df["delta_e02_s5"].fillna(0.0).to_numpy(float) if "delta_e02_s5" in df.columns else np.zeros(len(df))
    gm_e, badm_e = _polarity_masks(e02_cv, km_ns)
    out.append({"leg": "s_20cm_l4_v11", "factor": "L4_S5_E02_mainop", "kind": "score",
                "dim_a": wm.eval_dim_a(df, gm_e, badm_e),
                "dim_b": wm.eval_dim_b_loo(df, bm, bcnt, km_ns & (sc0 >= 70.0), sc0, None, cal, c3, True, is_l4_e02=True, apply_e02=False)})
    # B2 & reference gates
    base_no_b2 = df["gate_a1_a4"].to_numpy(bool) & df["margin_elig"].to_numpy(bool) & (df["sw2_max_stk"] < 4) & (df["mkt_ice_3d_max"] < 3) & (~df["is_ov_veto"])
    b2_ok = ~df["b2_veto"].to_numpy(bool)
    out.append({"leg": "s_20cm_l4_v11", "factor": "L4_GATE_B2_trad_bio", "kind": "gate",
                "dim_a": wm.eval_dim_a(df, b2_ok, ~b2_ok),
                "dim_b": wm.eval_dim_b_loo(df, bm, bcnt, base_no_b2 & (sc0 >= 70.0), sc0, None, cal, c3, True, is_l4_e02=True, apply_e02=True)})
    return out


def _l2_audit(df: pd.DataFrame, cal: list[str], c3: dict[str, float]) -> list[dict[str, Any]]:
    bm, bcnt = _leg_base(df, cal, c3, is_l2=True)
    sc_pre = df["score_pre_c2"].to_numpy(float)
    km_ns = df["gates_active"].to_numpy(bool)
    c2_el = df["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
    items = [
        ("L2_B_kpl_mon", df["sc_b_kpl_mon"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_B_kpl_spb", df["sc_b_kpl_spb"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_B_air", df["sc_b_air"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_C_micro", df["sc_c_micro"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_C_open", df["sc_c_op"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_D_old", df["sc_d_old"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_D_core_S45", df["sc_d_core"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_D_inst", df["sc_d_inst"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_D_zsxq", df["sc_d_zsxq"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_dP1_short", df["d_p1"].to_numpy(float)),
        ("L2_dP2_10to20", df["d_p2"].to_numpy(float)),
        ("L2_dP3a_fund4y", df["d_p3a"].to_numpy(float)),
        ("L2_dQuad1", df["d_quad1"].to_numpy(float)),
        ("L2_dNolead", df["d_nolead"].to_numpy(float)),
    ]
    out = []
    for fnm, cv in items:
        gm, badm = _polarity_masks(cv, km_ns)
        da = wm.eval_dim_a(df, gm, badm)
        sp_l = sc_pre - cv
        sc_l = np.where((sp_l >= 70.0) & c2_el, np.maximum(70.01, sp_l - 5.0), sp_l)
        db = wm.eval_dim_b_loo(df, bm, bcnt, km_ns & (sp_l >= 70.0), sc_l, km_ns, cal, c3, False, is_l2=True)
        out.append({"leg": "s_20cm_l2_inst", "factor": fnm, "kind": "score", "dim_a": da, "dim_b": db})
    # C2 rank yield & ZSXQ tiebreak & C2 fund8 gate
    out.append({"leg": "s_20cm_l2_inst", "factor": "L2_C2_rank_yield", "kind": "score",
                "dim_a": wm.eval_dim_a(df, ~c2_el, c2_el),
                "dim_b": wm.eval_dim_b_loo(df, bm, bcnt, km_ns & (sc_pre >= 70.0), sc_pre, None, cal, c3, True, is_l2=True)})
    df_no_tb = df.copy(); df_no_tb["l2_tiebreak_bonus"] = 0.0
    tb_hit = df["l2_tiebreak_bonus"].to_numpy(float) > 0
    out.append({"leg": "s_20cm_l2_inst", "factor": "L2_ZSXQ_tiebreak", "kind": "score",
                "dim_a": wm.eval_dim_a(df, tb_hit, ~tb_hit),
                "dim_b": wm.eval_dim_b_loo(df_no_tb, bm, bcnt, km_ns & (sc_pre >= 70.0), df["score"].to_numpy(float), None, cal, c3, True, is_l2=True)})
    g_c2 = df["fund_same_chg"].to_numpy(float) < 8.0
    out.append({"leg": "s_20cm_l2_inst", "factor": "L2_GATE_C2_fund8", "kind": "gate",
                "dim_a": wm.eval_dim_a(df, g_c2, ~g_c2),
                "dim_b": wm.eval_dim_b_loo(df, bm, bcnt, df["gate_a1_a4"].to_numpy(bool) & (sc_pre >= 70.0), df["score"].to_numpy(float), None, cal, c3, True, is_l2=True)})
    return out


def _l1_score_drop(df: pd.DataFrame, drop: str) -> np.ndarray:
    el_a, el_b = df["elig_a"].to_numpy(bool), df["elig_b"].to_numpy(bool)
    a_op = np.zeros(len(df)) if drop == "a_op" else df["a_op"].to_numpy(float)
    a_sr = np.zeros(len(df)) if drop == "a_sr" else df["a_sr"].to_numpy(float)
    a_zt = np.zeros(len(df)) if drop == "a_zt60" else df["a_zt60"].to_numpy(float)
    a_yz = np.zeros(len(df)) if drop in ("a_yz20", "yz20_both") else df["a_yz20"].to_numpy(float)
    sc_a = np.where(el_a, a_op + a_sr + a_zt + a_yz, -12.0)
    raw_b = df["raw_b"].to_numpy(float).copy()
    if drop in ("b_d10st", "b_d10op", "b_pcnt", "b_pr1", "b_op", "b_amt", "b_demine"):
        raw_b = raw_b - df[drop].to_numpy(float)
    elif drop == "yz20_both":
        raw_b = raw_b - df["b_demine"].to_numpy(float)
    bc = pwl(raw_b, [8.0, 12.0, 16.0, 22.0], [-4.0, 3.0, 11.0, 16.0])
    sc1 = np.where(el_a & el_b, np.maximum(sc_a, sc_a + 0.35 * np.maximum(0.0, bc)), np.where(el_b & (~el_a), bc, sc_a))
    km_p = np.zeros(len(df)) if drop == "k_mon_pts" else df["k_mon_pts"].to_numpy(float)
    dp1 = np.zeros(len(df)) if drop == "d_p1" else df["d_p1"].to_numpy(float)
    dp2 = np.zeros(len(df)) if drop == "d_p2_siph" else df["d_p2_siph"].to_numpy(float)
    return np.round(70.0 + (sc1 + km_p - THR_L1) / SD_L1 * 10.0 + dp1 + dp2, 4)


def _l1_audit(df: pd.DataFrame, cal: list[str], c3: dict[str, float]) -> list[dict[str, Any]]:
    bm, bcnt = _leg_base(df, cal, c3)
    km_ns = df["gates_active"].to_numpy(bool)
    el_a, el_b = df["elig_a"].to_numpy(bool), df["elig_b"].to_numpy(bool)
    assert float(np.nanmax(np.abs(_l1_score_drop(df, "") - df["score"].to_numpy(float)))) < 1e-3
    specs = [
        ("L1_A_op", "a_op", el_a), ("L1_A_sr", "a_sr", el_a), ("L1_A_zt60", "a_zt60", el_a), ("L1_A_yz20", "a_yz20", el_a),
        ("L1_B_d10st", "b_d10st", el_b), ("L1_B_d10op", "b_d10op", el_b), ("L1_B_pcnt", "b_pcnt", el_b),
        ("L1_B_pr1", "b_pr1", el_b), ("L1_B_op", "b_op", el_b), ("L1_B_amt", "b_amt", el_b), ("L1_B_demine", "b_demine", el_b),
        ("L1_yz20_both", "yz20_both", None), ("L1_KPL_mon", "k_mon_pts", None), ("L1_dP1_short", "d_p1", None), ("L1_dP2_siph", "d_p2_siph", None),
    ]
    out = []
    for fnm, dkey, elig in specs:
        cv = df["a_yz20"].to_numpy(float) if dkey == "yz20_both" else df[dkey].to_numpy(float)
        gm, badm = _polarity_masks(cv, km_ns if elig is None else (km_ns & elig))
        da = wm.eval_dim_a(df, gm, badm)
        sc_l = _l1_score_drop(df, dkey)
        db = wm.eval_dim_b_loo(df, bm, bcnt, km_ns & (sc_l >= 70.0), sc_l, km_ns, cal, c3, False)
        out.append({"leg": "s_20cm_l1_lowopen", "factor": fnm, "kind": "score", "dim_a": da, "dim_b": db})
    return out


def main() -> None:
    t0 = time.time()
    import json
    from _w8_common import SIM
    import fast_20cm_ranglu_today as f20
    idx_obj = json.loads(f20.IDX_CACHE.read_text())
    c3_s = pd.Series({str(k)[:10]: float(v) for k, v in (idx_obj.get("sh000300") or {}).items() if str(k)[:10] <= "2026-12-14"}).sort_index()
    c3_ret = c3_s.pct_change().fillna(0.0).to_dict()
    cal = [d for d in sorted(c3_s.index.tolist()) if "2021-01-04" <= d <= "2026-12-14"]

    df4 = pd.read_parquet(CACHE_DIR / "l4_5y_pool.parquet")
    df2 = pd.read_parquet(CACHE_DIR / "l2_5y_pool.parquet")
    df1 = pd.read_parquet(CACHE_DIR / "l1_5y_pool.parquet")
    all_res = _l4_audit(df4, cal, c3_ret) + _l2_audit(df2, cal, c3_ret) + _l1_audit(df1, cal, c3_ret)

    rows = []
    for f in all_res:
        r = {"leg": f["leg"], "factor": f["factor"], "kind": f["kind"]}
        for wn, _, _ in WINDOWS_4:
            da, db = f["dim_a"][wn], f["dim_b"][wn]
            r[f"{wn}_A_sp"] = da["sp_pp"]; r[f"{wn}_A_spT2"] = da["sp_exTop2_pp"]; r[f"{wn}_A_p"] = da["pval"]
            r[f"{wn}_d80%"] = db["d_nav80_pct"]; r[f"{wn}_d120%"] = db["d_nav120_pct"]
            r[f"{wn}_dExT2_120%"] = db["d_exTop2_120_pct"]; r[f"{wn}_dMDD120"] = db["d_mdd120_pp"]
            r[f"{wn}_dEx300"] = db["d_ex300_120pp"]; r[f"{wn}_dDEW"] = db["d_dew120_pp"]
            r[f"{wn}_eqN_d120%"] = db.get("eqN_d_nav120_pct"); r[f"{wn}_dn"] = db["diff_n"]
            r[f"{wn}_drop"] = db["drop_n"]; r[f"{wn}_add"] = db["add_n"]
        rows.append(r)
    out_df = pd.DataFrame(rows)
    out_df["5Y_A_fdr"] = np.round(bh_fdr(out_df["5Y_A_p"].fillna(1.0).to_numpy()), 4)
    out_df.to_csv(OUT_DIR / "w8_single_leg_loo_factors.csv", index=False)
    print(f"[Step2 DONE in {time.time()-t0:.1f}s] factors={len(out_df)}")
    print(out_df[["leg", "factor", "IS_21_24_d120%", "OOS_25_26_d120%", "2026_d120%", "2026H2_d120%", "5Y_d120%", "5Y_dExT2_120%", "5Y_dMDD120", "5Y_dn"]].to_string())


if __name__ == "__main__":
    main()

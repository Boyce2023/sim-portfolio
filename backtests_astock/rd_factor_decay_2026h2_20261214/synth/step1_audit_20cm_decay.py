#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_audit_20cm_decay.py — Full 4-window dual-dimension decay audit for L4(F061), L2(C2), L1."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
for _p in (
    HERE,
    SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace",
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit",
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track3_20cm_3legs",
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track1_10cm_ladder",
    SIM / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _atomic_joint_engine as aje  # noqa: E402
import _t3_bucket_lib as tbl  # noqa: E402
import _decay_metrics_lib as dml  # noqa: E402
import step1_20cm_prep as prep  # noqa: E402


def _eval_leg_baseline(df: pd.DataFrame, cal: list[str], hs300: dict[str, float]) -> tuple[dict[str, Any], dict[str, int]]:
    sub = df.loc[df["km_base"]].copy()
    bm, bcnt = {}, {}
    bd = sub["buy_date"].astype(str).to_numpy()
    for wn, lo, hi in dml.WINDOWS:
        bm[wn] = dml.eval_single_slot_window(sub, cal, hs300, lo, hi)
        bcnt[wn] = int(((bd >= lo) & (bd <= hi)).sum())
    return bm, bcnt


def _polarity_masks(contrib: np.ndarray, elig: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Orient good_mask vs bad_mask so positive spread ALWAYS means factor works."""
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
    # If always-positive / always-negative continuous factor (e.g. L2_D_inst, L2_D_old), split at median
    if (int(good.sum()) < 5 or int(bad.sum()) < 5) and (mx - mn > 1e-9):
        med = float(np.median(ve))
        good, bad = el & (v > med), el & (v <= med)
        if int(good.sum()) < 5:
            good, bad = el & (v >= med), el & (v < med)
    return good, bad


def audit_l4(df: pd.DataFrame, cal: list[str], hs300: dict[str, float]) -> dict[str, Any]:
    bm, bcnt = _eval_leg_baseline(df, cal, hs300)
    sc0 = df["score_s45"].to_numpy(float)
    km_ns = df["km_non_sc"].to_numpy(bool)
    factors = []
    # 9 V1.1 factors (in unified score units) + P1 + B1
    sc_items = [
        ("L4_F01_open_gap", df["f_op"].to_numpy(float) / prep.SD_L4 * 10.0),
        ("L4_F02_rfm_le20", df["f_rfm"].to_numpy(float) / prep.SD_L4 * 10.0),
        ("L4_F03_dist3d30_ge10", df["f_dist3"].to_numpy(float) / prep.SD_L4 * 10.0),
        ("L4_F04_zt60d_ge2", df["f_zt60"].to_numpy(float) / prep.SD_L4 * 10.0),
        ("L4_F05_seal_pen_S45", df["f_sr_s45"].to_numpy(float) / prep.SD_L4 * 10.0),
        ("L4_F06_inst_pos", df["f_inst"].to_numpy(float) / prep.SD_L4 * 10.0),
        ("L4_F07_mkt10_zt", df["f_m10"].to_numpy(float) / prep.SD_L4 * 10.0),
        ("L4_F08_yizi20_pen_S45", df["f_yz20_s45"].to_numpy(float) / prep.SD_L4 * 10.0),
        ("L4_F09_monday_pen", df["f_mon"].to_numpy(float) / prep.SD_L4 * 10.0),
        ("L4_P1_short", df["p1_d"].fillna(0.0).to_numpy(float)),
        ("L4_B1_250pen", -df["b1_pen"].fillna(0.0).to_numpy(float)),
    ]
    for fnm, cvec in sc_items:
        gm, badm = _polarity_masks(cvec)
        da = dml.eval_dim_a_factor(df, gm, badm, cvec)
        sc_loo = sc0 - cvec
        db = dml.eval_dim_b_loo(df, bm, bcnt, km_ns & (sc_loo >= 70.0), sc_loo, km_ns, cal, hs300, False)
        factors.append({"leg": "s_20cm_l4_v11", "factor": fnm, "kind": "score", "verdict": dml.classify_factor_verdict(da, db, False), "dim_a": da, "dim_b": db})
    # 4 Hard gates
    gate_items = [
        ("L4_GATE_F061_margin", "gate_f061"),
        ("L4_GATE_sw2_lt4", "gate_sw2"),
        ("L4_GATE_ice3d_lt3", "gate_ice"),
        ("L4_GATE_c1k_ov", "gate_ov"),
    ]
    for gnm, gcol in gate_items:
        gvec = df[gcol].to_numpy(bool)
        da = dml.eval_dim_a_factor(df, gvec, ~gvec, gvec.astype(float))
        other_g = np.ones(len(df), dtype=bool)
        for _, ogc in gate_items:
            if ogc != gcol:
                other_g &= df[ogc].to_numpy(bool)
        db = dml.eval_dim_b_loo(df, bm, bcnt, other_g & (sc0 >= 70.0), sc0, None, cal, hs300, True)
        factors.append({"leg": "s_20cm_l4_v11", "factor": gnm, "kind": "gate", "verdict": dml.classify_factor_verdict(da, db, True), "dim_a": da, "dim_b": db})
    return {"leg": "s_20cm_l4_v11", "pool_n": len(df), "baseline": bm, "factors": factors}


def audit_l2(df: pd.DataFrame, cal: list[str], hs300: dict[str, float]) -> dict[str, Any]:
    bm, bcnt = _eval_leg_baseline(df, cal, hs300)
    sc_pre = df["score_pre_s45"].to_numpy(float)
    km_ns = df["km_non_sc"].to_numpy(bool)
    c2_el = df["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
    factors = []
    sc_items = [
        ("L2_B_kpl", df["sc_b"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0),
        ("L2_C_micro", df["sc_c_micro"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0),
        ("L2_C_open", df["sc_c_op"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0),
        ("L2_D_old", df["sc_d_old"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0),
        ("L2_D_core_S45", df["sc_d_core_s45"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0),
        ("L2_D_inst", df["sc_d_inst"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0),
        ("L2_D_zsxq", df["sc_d_zsxq"].fillna(0.0).to_numpy(float) / prep.SD_L2 * 10.0),
        ("L2_dP1_short", df["d_p1"].fillna(0.0).to_numpy(float)),
        ("L2_dP2_10to20", df["d_p2"].fillna(0.0).to_numpy(float)),
        ("L2_dP3a_fund4y", df["d_p3a"].fillna(0.0).to_numpy(float)),
        ("L2_dQuad1", df["d_quad1"].fillna(0.0).to_numpy(float)),
        ("L2_dNolead", df["d_nolead"].fillna(0.0).to_numpy(float)),
    ]
    for fnm, cvec in sc_items:
        gm, badm = _polarity_masks(cvec)
        da = dml.eval_dim_a_factor(df, gm, badm, cvec)
        sp_loo = sc_pre - cvec
        sc_loo = np.where((sp_loo >= 70.0) & c2_el, np.maximum(70.01, sp_loo - 5.0), sp_loo)
        db = dml.eval_dim_b_loo(df, bm, bcnt, km_ns & (sp_loo >= 70.0), sc_loo, km_ns, cal, hs300, False)
        factors.append({"leg": "s_20cm_l2_inst", "factor": fnm, "kind": "score", "verdict": dml.classify_factor_verdict(da, db, False), "dim_a": da, "dim_b": db})
    # C2 Gate: fund_same_chg < 8
    g_c2 = df["gate_c2_fund8"].to_numpy(bool)
    da_g = dml.eval_dim_a_factor(df, g_c2, ~g_c2, g_c2.astype(float))
    db_g = dml.eval_dim_b_loo(df, bm, bcnt, sc_pre >= 70.0, df["score_s45"].to_numpy(float), None, cal, hs300, True)
    factors.append({"leg": "s_20cm_l2_inst", "factor": "L2_GATE_C2_fund8", "kind": "gate", "verdict": dml.classify_factor_verdict(da_g, db_g, True), "dim_a": da_g, "dim_b": db_g})
    # C2 Rank yield (hn>=10 or brok>=2 -> -5 cap 70.01)
    da_y = dml.eval_dim_a_factor(df, ~c2_el, c2_el, (~c2_el).astype(float))
    db_y = dml.eval_dim_b_loo(df, bm, bcnt, km_ns & (sc_pre >= 70.0), sc_pre, None, cal, hs300, True)
    factors.append({"leg": "s_20cm_l2_inst", "factor": "L2_C2_rank_yield", "kind": "gate", "verdict": dml.classify_factor_verdict(da_y, db_y, True), "dim_a": da_y, "dim_b": db_y})
    return {"leg": "s_20cm_l2_inst", "pool_n": len(df), "baseline": bm, "factors": factors}


def _l1_score_drop(df: pd.DataFrame, drop: str) -> np.ndarray:
    el_a = df["elig_a"].fillna(False).to_numpy(bool)
    el_b = df["elig_b"].fillna(False).to_numpy(bool)
    a_op = np.zeros(len(df)) if drop == "a_op" else df["a_op"].fillna(0.0).to_numpy(float)
    a_sr = np.zeros(len(df)) if drop == "a_sr" else df["a_sr"].fillna(0.0).to_numpy(float)
    a_zt = np.zeros(len(df)) if drop == "a_zt60" else df["a_zt60"].fillna(0.0).to_numpy(float)
    a_yz = np.zeros(len(df)) if drop == "yz20" else df["a_yz20"].fillna(0.0).to_numpy(float)
    sc_a = np.where(el_a, a_op + a_sr + a_zt + a_yz, -12.0)
    raw_b = df["raw_b"].fillna(-10.0).to_numpy(float).copy()
    if drop in ("b_d10st", "b_d10op", "b_pcnt", "b_pr1", "b_op", "b_amt"):
        raw_b = raw_b - df[drop].fillna(0.0).to_numpy(float)
    elif drop == "yz20":
        dem = prep.pwl(df["yz20"].fillna(0.0).to_numpy(float), [0.0, 0.5, 1.5], [0.0, -2.0, -16.0])
        raw_b = raw_b - 0.5 * dem
    bc = prep.pwl(raw_b, [8.0, 12.0, 16.0, 22.0], [-4.0, 3.0, 11.0, 16.0])
    sc1 = np.where(el_a & el_b, np.maximum(sc_a, sc_a + 0.35 * np.maximum(0.0, bc)), np.where(el_b & (~el_a), bc, sc_a))
    km_p = np.zeros(len(df)) if drop == "k_mon_pts" else df["k_mon_pts"].fillna(0.0).to_numpy(float)
    ks_p = np.zeros(len(df)) if drop == "k_spb_pts" else df["k_spb_pts"].fillna(0.0).to_numpy(float)
    dp1 = np.zeros(len(df)) if drop == "d_p1" else df["d_p1"].fillna(0.0).to_numpy(float)
    dp2 = np.zeros(len(df)) if drop == "d_p2_siph" else df["d_p2_siph"].fillna(0.0).to_numpy(float)
    return 70.0 + (sc1 + km_p + ks_p - prep.THR_L1) / prep.SD_L1 * 10.0 + dp1 + dp2


def audit_l1(df: pd.DataFrame, cal: list[str], hs300: dict[str, float]) -> dict[str, Any]:
    bm, bcnt = _eval_leg_baseline(df, cal, hs300)
    sc0 = df["score"].to_numpy(float)
    km_ns = df["km_non_sc"].to_numpy(bool)
    el_a = df["elig_a"].fillna(False).to_numpy(bool)
    el_b = df["elig_b"].fillna(False).to_numpy(bool)
    # Parity check on _l1_score_drop("")
    sc_chk = _l1_score_drop(df, "")
    max_d = float(np.nanmax(np.abs(sc_chk - sc0)))
    assert max_d < 1e-2, f"L1 parity drift: {max_d}"
    factors = []
    specs = [
        ("L1_A_op", "a_op", el_a), ("L1_A_sr", "a_sr", el_a), ("L1_A_zt60", "a_zt60", el_a),
        ("L1_B_d10st", "b_d10st", el_b), ("L1_B_d10op", "b_d10op", el_b),
        ("L1_B_pcnt", "b_pcnt", el_b), ("L1_B_pr1", "b_pr1", el_b),
        ("L1_B_op", "b_op", el_b), ("L1_B_amt", "b_amt", el_b),
        ("L1_yz20", "yz20", None), ("L1_KPL_mon", "k_mon_pts", None),
        ("L1_KPL_spb", "k_spb_pts", None), ("L1_dP1_short", "d_p1", None), ("L1_dP2_siph", "d_p2_siph", None),
    ]
    for fnm, dkey, elig in specs:
        cvec = df["a_yz20"].fillna(0.0).to_numpy(float) if dkey == "yz20" else df[dkey].fillna(0.0).to_numpy(float)
        gm, badm = _polarity_masks(cvec, elig)
        da = dml.eval_dim_a_factor(df, gm, badm, cvec)
        sc_loo = _l1_score_drop(df, dkey)
        db = dml.eval_dim_b_loo(df, bm, bcnt, km_ns & (sc_loo >= 70.0), sc_loo, km_ns, cal, hs300, False)
        factors.append({"leg": "s_20cm_l1_lowopen", "factor": fnm, "kind": "score", "verdict": dml.classify_factor_verdict(da, db, False), "dim_a": da, "dim_b": db})
    for gnm, gcol, ocol in [("L1_GATE_sw2_lt4", "gate_sw2", "gate_ov"), ("L1_GATE_c1k_ov", "gate_ov", "gate_sw2")]:
        gvec = df[gcol].to_numpy(bool)
        da = dml.eval_dim_a_factor(df, gvec, ~gvec, gvec.astype(float))
        db = dml.eval_dim_b_loo(df, bm, bcnt, df[ocol].to_numpy(bool) & (sc0 >= 70.0), sc0, None, cal, hs300, True)
        factors.append({"leg": "s_20cm_l1_lowopen", "factor": gnm, "kind": "gate", "verdict": dml.classify_factor_verdict(da, db, True), "dim_a": da, "dim_b": db})
    return {"leg": "s_20cm_l1_lowopen", "pool_n": len(df), "baseline": bm, "factors": factors}


def _strip_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_keys(v) for k, v in obj.items() if k != "picked_keys"}
    if isinstance(obj, list):
        return [_strip_keys(x) for x in obj]
    return obj


def main() -> None:
    t0 = time.time()
    ctx = aje.init_s45_context()
    base, pit = ctx["base"], ctx["pit"]
    cal = sorted(set(str(d)[:10] for d in list(base["cal_h"]) + list(base["cal_l"])))
    hs300 = base["raw_pit"]["hs300_map"]
    df4 = prep.prepare_l4(base, pit, tbl)
    df2 = prep.prepare_l2(base, tbl)
    df1 = prep.prepare_l1(base, tbl)
    res = {"data_cutoff": str(base["cal_l"][-1]), "legs": {
        "s_20cm_l4_v11": audit_l4(df4, cal, hs300),
        "s_20cm_l2_inst": audit_l2(df2, cal, hs300),
        "s_20cm_l1_lowopen": audit_l1(df1, cal, hs300),
    }}
    (HERE / "decay_20cm_results.json").write_text(json.dumps(_strip_keys(res), ensure_ascii=False, indent=2), encoding="utf-8")
    flat = []
    for lg, lgd in res["legs"].items():
        for f in lgd["factors"]:
            row = {"leg": lg, "factor": f["factor"], "kind": f["kind"], "verdict": f["verdict"]}
            for wn in ("P1_Old", "P2_2025", "P3_1Y", "Y2026_OOS", "P4_Recent", "P4_AugSens"):
                da, db = f["dim_a"][wn], f["dim_b"][wn]
                row[f"{wn}_A_sp"] = da["dew_spread_pp"]; row[f"{wn}_A_st1"] = da["stripTop1_spread_pp"]
                row[f"{wn}_A_ng"] = da["n_good"]; row[f"{wn}_A_nb"] = da["n_bad"]; row[f"{wn}_A_t"] = da["t_stat"]
                row[f"{wn}_B_navC"] = db["contrib_nav_pct"]; row[f"{wn}_B_st1C"] = db["contrib_st1_nav_pct"]
                row[f"{wn}_B_dewC"] = db["contrib_dew_pp"]; row[f"{wn}_B_dn"] = db["diff_total_n"]
                row[f"{wn}_EqN_navC"] = db.get("eqN_contrib_nav_pct")
            flat.append(row)
    pd.DataFrame(flat).to_csv(HERE / "decay_20cm_factors.csv", index=False)
    print(f"[DONE in {time.time()-t0:.1f}s] cutoff={res['data_cutoff']}")
    for lg, lgd in res["legs"].items():
        print(f"=== {lg} (pool={lgd['pool_n']}) ===")
        for wn in ("P1_Old", "P2_2025", "P3_1Y", "Y2026_OOS", "P4_Recent", "P4_AugSens"):
            b = lgd["baseline"][wn]
            print(f"  {wn:10s}: n={b['n']:3d} nav={b['nav80x']:7.2f}x c300={b['c300_x']:.3f}x geoEx={b['geo_ex300_x']:7.2f}x wr={b['wr%']:4.1f}% avg={b['avg%']:+.2f}% mdd={b['mdd%']:6.2f}% dew={b['dew_avg%']:+.2f}% st1={b['stripTop1_x']:.2f}x")
        vc = pd.Series([f["verdict"] for f in lgd["factors"]]).value_counts().to_dict()
        print("  verdicts:", vc)


if __name__ == "__main__":
    main()

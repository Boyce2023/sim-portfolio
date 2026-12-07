#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step8b_20cm_ace_final_audit.py — Final stress-test audit for 独立20cm & 20cm真公募(L2) ZSXQ A/C/E overlay + SKIP_STAR_688."""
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
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
for _p in (AUDIT_DIR, S41_DIR, YF_DIR, U31_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _three_way_theme_lib import ThreeWayThemeEngine  # noqa: E402
from _step8b_audit_lib import (  # noqa: E402
    ParamThreeWayEngine, calc_cohort_metrics, eval_leg_slot_epochs, run_physical_truncation_test, summarize_s42_sim,
)
import _u31_sim_lib as sl_u  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step3b_part2_sim as s3b  # noqa: E402

OUT_JSON = AUDIT_DIR / "step8b_20cm_ace_final_audit.json"
OUT_CSV = AUDIT_DIR / "step8b_20cm_ace_final_audit.csv"


def _d20_1slot_standalone(df: pd.DataFrame, mask: np.ndarray, use_l6b: bool = False) -> dict[str, Any]:
    sub = df.loc[mask].copy()
    if use_l6b:
        sub = sub[sub["l6b_switch_on"].eq(True)].copy()
    if sub.empty:
        return calc_cohort_metrics(np.array([], float))
    top1 = sub.sort_values(["buy_date", "rank_score", "amt_yi", "code6"], ascending=[True, False, False, True], kind="mergesort").drop_duplicates("buy_date", keep="first")
    picked = []
    held_ed = ""
    for r in top1.itertuples(index=False):
        if (not held_ed) or str(r.buy_date) > held_ed:
            picked.append(r)
            held_ed = str(r.exit_date)
    if not picked:
        return calc_cohort_metrics(np.array([], float))
    pdf = pd.DataFrame(picked)
    return calc_cohort_metrics(pdf["net_ret"].to_numpy(float), pdf["net_ret_080"].to_numpy(float))


def _d20_variant_masks(df_att: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "M0_Base": np.ones(len(df_att), dtype=bool),
        "V1_Drop_E": (df_att["z_tot_cnt"] > 0).to_numpy(bool),
        "V2_Only_A": (df_att["z_role"] == "A_MainResonance").to_numpy(bool),
        "V3_A_or_HighWgtHot": ((df_att["z_role"] == "A_MainResonance") | (df_att["z_w_hot"] >= 2.0)).to_numpy(bool),
        "V4_Drop_E_and_LowWgtHot": ((df_att["z_tot_cnt"] > 0) & (df_att["z_w_hot"] >= 1.0)).to_numpy(bool),
    }

def _run_s42_with_d20_mask(
    assets: dict[str, Any], b41: dict[str, Any], d20_df: pd.DataFrame, mask: np.ndarray,
    use_l6b: bool, lo_dt: str, hi_dt: str,
) -> dict[str, Any]:
    base_p = {
        "s_5ban": 0.1, "s_duli_20cm": 0.2,
        "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_1to2": 5.0,
        "s_4to5": 11.0, "s_fangong": 12.0,
        "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
    }
    d5_sz = b41["df_5b"][b41["df_5b"]["actionable_sz_avoid_sw"]]
    d20_sub = d20_df.loc[mask].copy()
    if use_l6b:
        d20_sub = d20_sub[d20_sub["l6b_switch_on"].eq(True)].copy()
    r5_30 = s3b._prep_t0_records(d5_sz, "s_5ban", "sig_streak", lo_dt, hi_dt)
    r5_80 = s3b._prep_t0_records(d5_sz.assign(net_ret=d5_sz["net_ret_080"], mtm_pairs_json=d5_sz["mtm_pairs_080_json"]), "s_5ban", "sig_streak", lo_dt, hi_dt)
    rd_30 = s3b._prep_t0_records(d20_sub, "s_duli_20cm", "rank_score", lo_dt, hi_dt)
    rd_80 = s3b._prep_t0_records(d20_sub.assign(net_ret=d20_sub["net_ret_080"], mtm_pairs_json=d20_sub["mtm_pairs_080_json"]), "s_duli_20cm", "rank_score", lo_dt, hi_dt)
    s30, s80 = s3b.run_s41_with_tier0(assets, b41["df30_9"], b41["df80_9"], r5_30 + rd_30, r5_80 + rd_80, base_p, lo_dt=lo_dt, hi_dt=hi_dt)
    t30, t80 = s30["tdf"], s80["tdf"]
    m30 = summarize_s42_sim(s30)
    m80 = summarize_s42_sim(s80)
    d20_t = t80[t80["sid"] == "s_duli_20cm"] if not t80.empty else pd.DataFrame()
    return {
        "n": int(m30["n"]), "d20_n": int(len(d20_t)),
        "d20_wr80_pct": round(float((d20_t["net_ret"] > 0).mean() * 100.0), 1) if len(d20_t) else 0.0,
        "wr30_pct": float(m30["wr_pct"]), "mean30_pct": float(m30["mean_pct"]),
        "nav30": float(m30["nav"]), "nav80": float(m80["nav"]), "mdd80_pct": float(m80["mdd_pct"]),
        "_tdf80": t80,
    }


def audit_duli20cm(peng: ParamThreeWayEngine, assets: dict[str, Any], b41: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    d20 = b41["df_d20"].copy().reset_index(drop=True)
    cached = peng.precompute_rows(d20, "buy_date", "code6")
    d20_att = peng.attach_from_cache(d20, cached, top_k=3, min_zt_heat=1.0, w1_thr=0.55)
    # Cross-check exact equality vs original ThreeWayThemeEngine
    ref_att = ThreeWayThemeEngine().attach(d20, "buy_date", "code6")
    assert (d20_att["z_role"] == ref_att["z_role"]).all() and np.allclose(d20_att["z_w_hot"], ref_att["z_w_hot"])

    h1_m = (d20_att["buy_date"] <= "2026-06-30").to_numpy(bool)
    h2_m = (d20_att["buy_date"] >= "2026-07-01").to_numpy(bool)
    masks = _d20_variant_masks(d20_att)
    res_variants: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for vname, km in masks.items():
        full = calc_cohort_metrics(d20_att.loc[km, "net_ret"], d20_att.loc[km, "net_ret_080"])
        h1 = calc_cohort_metrics(d20_att.loc[km & h1_m, "net_ret"], d20_att.loc[km & h1_m, "net_ret_080"])
        h2 = calc_cohort_metrics(d20_att.loc[km & h2_m, "net_ret"], d20_att.loc[km & h2_m, "net_ret_080"])
        st1_raw = _d20_1slot_standalone(d20_att, km, use_l6b=False)
        st1_l6b = _d20_1slot_standalone(d20_att, km, use_l6b=True)
        s42_26_raw = _run_s42_with_d20_mask(assets, b41, d20_att, km, False, "2026-01-05", "2026-12-03")
        s42_h2_l6b = _run_s42_with_d20_mask(assets, b41, d20_att, km, True, "2026-07-01", "2026-12-03")
        s42_26_l6b = _run_s42_with_d20_mask(assets, b41, d20_att, km, True, "2026-01-05", "2026-12-03")
        res_variants[vname] = {
            "cohort_full": full, "cohort_h1": h1, "cohort_h2": h2,
            "standalone_1slot_raw": st1_raw, "standalone_1slot_l6b": st1_l6b,
            "s42_2026_raw": {k: v for k, v in s42_26_raw.items() if k != "_tdf80"},
            "s42_2026_l6b": {k: v for k, v in s42_26_l6b.items() if k != "_tdf80"},
            "s42_h2_l6b": {k: v for k, v in s42_h2_l6b.items() if k != "_tdf80"},
        }
        csv_rows.append({
            "leg": "duli_20cm", "variant": vname,
            "n_2026": full["n"], "wr_2026": full["wr_pct"], "avg30_2026": full["avg30_pct"], "avg80_2026": full["avg80_pct"],
            "nav30_2026": full["nav30"], "nav80_2026": full["nav80"], "nav80_sub50": full["nav80_sub50"],
            "ex2_n": full["ex2_n"], "ex2_avg80": full["ex2_avg80_pct"], "ex2_nav80": full["ex2_nav80"],
            "h1_n": h1["n"], "h1_wr": h1["wr_pct"], "h1_avg80": h1["avg80_pct"], "h1_nav80": h1["nav80"], "h1_ex2_nav80": h1["ex2_nav80"],
            "h2_n": h2["n"], "h2_wr": h2["wr_pct"], "h2_avg80": h2["avg80_pct"], "h2_nav80": h2["nav80"], "h2_ex2_nav80": h2["ex2_nav80"],
            "st1_raw_n": st1_raw["n"], "st1_raw_nav80": st1_raw["nav80"],
            "s42_26raw_nav80": s42_26_raw["nav80"], "s42_26l6b_nav80": s42_26_l6b["nav80"], "s42_h2l6b_nav80": s42_h2_l6b["nav80"],
        })

    # 50-run perturbation for d20: top_K in {2,3,4,5}, min_zt_heat in [0.8, 2.0], w1_thr in [0.35, 0.55]
    rng = np.random.default_rng(42)
    m0_f = res_variants["M0_Base"]["cohort_full"]["nav80"]
    m0_h1 = res_variants["M0_Base"]["cohort_h1"]["nav80"]
    m0_h2 = res_variants["M0_Base"]["cohort_h2"]["nav80"]
    m0_ex2 = res_variants["M0_Base"]["cohort_full"]["ex2_nav80"]
    pert_d20 = {k: {"beat_full": 0, "beat_h1": 0, "beat_h2": 0, "beat_both_h1h2": 0, "beat_ex2": 0, "navs": [], "a_w1_beat_full": 0}
                for k in ("V1_Drop_E", "V2_Only_A", "V3_A_or_HighWgtHot", "V4_Drop_E_and_LowWgtHot")}
    for _ in range(50):
        tk = int(rng.choice([2, 3, 4, 5]))
        mh = float(rng.uniform(0.8, 2.0))
        wt = float(rng.uniform(0.35, 0.55))
        att_p = peng.attach_from_cache(d20, cached, top_k=tk, min_zt_heat=mh, w1_thr=wt)
        ms = _d20_variant_masks(att_p)
        for vn in pert_d20:
            km = ms[vn]
            f_m = calc_cohort_metrics(att_p.loc[km, "net_ret"], att_p.loc[km, "net_ret_080"])
            h1_m2 = calc_cohort_metrics(att_p.loc[km & h1_m, "net_ret"], att_p.loc[km & h1_m, "net_ret_080"])
            h2_m2 = calc_cohort_metrics(att_p.loc[km & h2_m, "net_ret"], att_p.loc[km & h2_m, "net_ret_080"])
            bf = f_m["nav80"] > m0_f
            b1 = h1_m2["nav80"] > m0_h1
            b2 = h2_m2["nav80"] > m0_h2
            pert_d20[vn]["beat_full"] += int(bf)
            pert_d20[vn]["beat_h1"] += int(b1)
            pert_d20[vn]["beat_h2"] += int(b2)
            pert_d20[vn]["beat_both_h1h2"] += int(b1 and b2)
            pert_d20[vn]["beat_ex2"] += int(f_m["ex2_nav80"] > m0_ex2)
            pert_d20[vn]["navs"].append(f_m["nav80"])
            if vn == "V2_Only_A":
                km_aw1 = km & (att_p["z_w1"] >= wt).to_numpy(bool)
                f_aw1 = calc_cohort_metrics(att_p.loc[km_aw1, "net_ret"], att_p.loc[km_aw1, "net_ret_080"])
                pert_d20[vn]["a_w1_beat_full"] += int(f_aw1["nav80"] > m0_f)

    pert_summary = {}
    for vn, d in pert_d20.items():
        arr = np.asarray(d["navs"], dtype=float)
        pert_summary[vn] = {
            "beat_full_50": d["beat_full"], "beat_h1_50": d["beat_h1"], "beat_h2_50": d["beat_h2"],
            "beat_both_h1h2_50": d["beat_both_h1h2"], "beat_ex2_50": d["beat_ex2"],
            "nav80_min": round(float(np.min(arr)), 4), "nav80_med": round(float(np.median(arr)), 4), "nav80_max": round(float(np.max(arr)), 4),
        }
        if vn == "V2_Only_A":
            pert_summary[vn]["a_and_w1_thr_beat_full_50"] = d["a_w1_beat_full"]
    return {"variants": res_variants, "perturbation_50": pert_summary}, csv_rows

def _l2_build_mtm_records(
    l2_att: pd.DataFrame, sc_arr: np.ndarray, km_arr: np.ndarray,
    p7c: dict[str, Any], fee_bps: float,
) -> list[dict[str, Any]]:
    sub = l2_att.loc[km_arr & (sc_arr >= 70.0) & l2_att["ret_use"].notna()].copy()
    sub["sc_use"] = sc_arr[sub.index]
    cal = p7c["all_dts"]
    d2i = {d: i for i, d in enumerate(cal)}
    adjc = p7c["adjc"]
    fee_adj = 1.0 - fee_bps / 10000.0
    recs = []
    for r in sub.itertuples(index=False):
        dt_s, ed_s, c6 = str(r.dt)[:10], str(r.ed_use)[:10], str(r.c6).zfill(6)
        if dt_s not in d2i or ed_s not in d2i:
            continue
        ret_gross = (1.0 + float(r.ret_use)) / 0.997 - 1.0
        net_r = (1.0 + ret_gross) * fee_adj - 1.0
        i0, i1 = d2i[dt_s], d2i[ed_s]
        pairs = []
        if i0 == i1:
            pairs.append([dt_s, float(1.0 + net_r)])
        else:
            prev_px = float(r.adj_open) if (np.isfinite(r.adj_open) and r.adj_open > 0) else adjc.get((c6, dt_s), 1.0)
            cum = 1.0
            for idx in range(i0, i1):
                cur_px = adjc.get((c6, cal[idx]), prev_px)
                dr = (cur_px / prev_px - 1.0) if prev_px > 0 else 0.0
                pairs.append([cal[idx], float(1.0 + dr)])
                cum *= (1.0 + dr)
                prev_px = cur_px
            pairs.append([ed_s, float((1.0 + net_r) / max(cum, 1e-8))])
        recs.append({
            "buy_date": dt_s, "buy_hhmm": 925, "exit_date": ed_s, "exit_hhmm": 1500,
            "code6": c6, "name": str(r.name), "strategy": "20cm_l2_inst", "sid": "s_20cm_l2_inst",
            "tier": "s_20cm_l2_inst", "score": float(r.sc_use), "net_ret": float(net_r),
            "is_untrig": False, "mtm_pairs_json": json.dumps(pairs),
            "tie_amt_bps": float(r.tie_amt_bps) if hasattr(r, "tie_amt_bps") else float(r.tie_bps),
        })
    return recs

def _l2_variant_specs(df_att: pd.DataFrame, thr: float = 70.0, w1_thr: float = 0.55) -> list[tuple[str, np.ndarray, np.ndarray]]:
    sc0 = df_att["old_score_uni"].to_numpy(float)
    km0 = np.ones(len(df_att), dtype=bool)
    sig_w1 = (df_att["z_w1"] >= w1_thr).to_numpy(bool)
    sig_noE = (df_att["z_role"] != "E_ZeroZSXQ").to_numpy(bool)
    sig_A = (df_att["z_role"] == "A_MainResonance").to_numpy(bool)
    return [
        ("L2_M0", sc0, km0),
        ("L2_V1a_Tiebreak_w1_55_step7c4", sc0 + np.where((sc0 >= thr) & sig_w1, 4.0, 0.0), km0),
        ("L2_V1b_StrictTiebreak_w1_55", sc0 + np.where((sc0 >= thr) & sig_w1, 100.0, 0.0), km0),
        ("L2_V2_Drop_E", sc0, sig_noE),
        ("L2_V3_Only_A", sc0, sig_A),
        ("L2_V4a_Drop_E_Plus_Tiebreak4", sc0 + np.where((sc0 >= thr) & sig_w1, 4.0, 0.0), sig_noE),
        ("L2_V4b_Drop_E_Plus_Strict", sc0 + np.where((sc0 >= thr) & sig_w1, 100.0, 0.0), sig_noE),
    ]


def audit_l2_inst(
    peng: ParamThreeWayEngine, p7c: dict[str, Any], assets: dict[str, Any], b41: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    l2 = p7c["l2"]
    l2_2y = l2[(l2["dt"] >= "2025-02-14") & (l2["dt"] <= "2026-12-03")].copy().reset_index(drop=True)
    drop_z = [c for c in ["z_role", "z_w1", "z_w_ov"] if c in l2_2y.columns]
    l2_base = l2_2y.drop(columns=drop_z)
    cached = peng.precompute_rows(l2_base, "dt", "c6")
    l2_att = peng.attach_from_cache(l2_base, cached, top_k=3, min_zt_heat=1.0, w1_thr=0.55)
    assert (l2_att["z_role"].to_numpy() == l2_2y["z_role"].to_numpy()).all()

    epochs = [("LAST_2Y", "2025-02-14", "2026-12-03"), ("DEV_2025", "2025-02-14", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03")]
    specs = _l2_variant_specs(l2_att, thr=70.0, w1_thr=0.55)

    # Higher-priority occupancy sets (same-day buy_date & true S4.2 single-slot open days)
    df30_9, df80_9 = b41["df30_9"].copy(), b41["df80_9"].copy()
    d5_sz = b41["df_5b"][b41["df_5b"]["actionable_sz_avoid_sw"]]
    d20_l6b = b41["df_d20"][b41["df_d20"]["l6b_switch_on"]]
    higher_sids = {"s_jiushi", "s_high", "s_4to5", "s_3to4", "s_2to3", "s_1to2", "s_20cm_l4_v11"}
    occ_sameday = set(d5_sz["buy_date"].astype(str).str[:10]) | set(d20_l6b["buy_date"].astype(str).str[:10]) | set(df30_9[df30_9["sid"].isin(higher_sids)]["buy_date"].astype(str).str[:10])

    # Run S4.2 simulator WITHOUT L2/L1 to detect true S4.2 slot-free days for L2!
    base_p = {"s_5ban": 0.1, "s_duli_20cm": 0.2, "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_1to2": 5.0, "s_4to5": 11.0, "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0}
    r5_30 = s3b._prep_t0_records(d5_sz, "s_5ban", "sig_streak", "2025-02-14", "2026-12-03")
    r5_80 = s3b._prep_t0_records(d5_sz.assign(net_ret=d5_sz["net_ret_080"], mtm_pairs_json=d5_sz["mtm_pairs_080_json"]), "s_5ban", "sig_streak", "2025-02-14", "2026-12-03")
    rd_30 = s3b._prep_t0_records(d20_l6b, "s_duli_20cm", "rank_score", "2025-02-14", "2026-12-03")
    rd_80 = s3b._prep_t0_records(d20_l6b.assign(net_ret=d20_l6b["net_ret_080"], mtm_pairs_json=d20_l6b["mtm_pairs_080_json"]), "s_duli_20cm", "rank_score", "2025-02-14", "2026-12-03")
    no_l2_30 = df30_9[~df30_9["sid"].isin({"s_20cm_l2_inst", "s_20cm_l1_lowopen"})]
    no_l2_80 = df80_9[~df80_9["sid"].isin({"s_20cm_l2_inst", "s_20cm_l1_lowopen"})]
    s30_nl2, _ = s3b.run_s41_with_tier0(assets, no_l2_30, no_l2_80, r5_30 + rd_30, r5_80 + rd_80, base_p, "2025-02-14", "2026-12-03")
    cal_2y = [d for d in p7c["all_dts"] if "2025-02-14" <= d <= "2026-12-03"]
    d2i_2y = {d: i for i, d in enumerate(cal_2y)}
    occ_path: set[str] = set()
    for r in s30_nl2["tdf"].itertuples(index=False):
        i0, i1 = d2i_2y.get(str(r.buy_date)[:10]), d2i_2y.get(str(r.exit_date)[:10])
        if i0 is None or i1 is None:
            continue
        occ_path.add(cal_2y[i0])
        for idx in range(i0 + 1, i1):
            occ_path.add(cal_2y[idx])
        if int(r.exit_hhmm) > 925:
            occ_path.add(cal_2y[i1])

    res_variants: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    role_breakdown_m0: dict[str, Any] = {}
    df30_nol2_raw = df30_9[df30_9["sid"] != "s_20cm_l2_inst"].copy()
    df80_nol2_raw = df80_9[df80_9["sid"] != "s_20cm_l2_inst"].copy()

    for vname, sc_arr, km_arr in specs:
        l2_att["__sc"] = sc_arr
        ev = eval_leg_slot_epochs(l2_att, "__sc", km_arr, "L2_Inst", p7c, epochs, sl_u)
        pk80 = ev["LAST_2Y"]["_picked80"].merge(l2_att[["dt", "c6", "z_role", "z_w1", "z_tot_cnt"]], on=["dt", "c6"], how="left")
        if vname == "L2_M0":
            pk80["yr"] = pk80["dt"].str[:4]
            for yr in ("ALL", "2025", "2026"):
                subp = pk80 if yr == "ALL" else pk80[pk80["yr"] == yr]
                role_breakdown_m0[yr] = {
                    rl: calc_cohort_metrics(
                        ev["LAST_2Y"]["_picked30"].merge(l2_att[["dt", "c6", "z_role"]], on=["dt", "c6"], how="left").loc[
                            lambda d: (d["z_role"] == rl) & (True if yr == "ALL" else d["dt"].str[:4] == yr), "net_ret"
                        ].to_numpy(float),
                        subp.loc[subp["z_role"] == rl, "net_ret"].to_numpy(float),
                    )
                    for rl in ("A_MainResonance", "B_PureCoreNonHot", "C_SideConceptHype", "D_Scattered", "E_ZeroZSXQ")
                }

        # Free-day checks (same-day higher-priority exclusion & true S4.2 slot-path free days)
        free_sd = pk80[~pk80["dt"].isin(occ_sameday)]
        free_pa = pk80[~pk80["dt"].isin(occ_path)]
        l2_r30 = _l2_build_mtm_records(l2_att, sc_arr, km_arr, p7c, 30.0)
        l2_r80 = _l2_build_mtm_records(l2_att, sc_arr, km_arr, p7c, 80.0)
        d30_s42 = pd.concat([df30_nol2_raw, pd.DataFrame(l2_r30)], ignore_index=True) if l2_r30 else df30_nol2_raw
        d80_s42 = pd.concat([df80_nol2_raw, pd.DataFrame(l2_r80)], ignore_index=True) if l2_r80 else df80_nol2_raw
        s30_p, s80_p = s3b.run_s41_with_tier0(assets, d30_s42, d80_s42, r5_30 + rd_30, r5_80 + rd_80, base_p, "2025-02-14", "2026-12-03")
        m30_p = summarize_s42_sim(s30_p)
        m80_p = summarize_s42_sim(s80_p)
        l2_in_s42 = s80_p["tdf"][s80_p["tdf"]["sid"] == "s_20cm_l2_inst"]

        clean_ep = {ep: {k: v for k, v in d.items() if not k.startswith("_")} for ep, d in ev.items()}
        res_variants[vname] = {
            "epochs": clean_ep,
            "free_sameday_80": calc_cohort_metrics(free_sd["net_ret"].to_numpy(float), free_sd["net_ret"].to_numpy(float)),
            "free_s42_path_80": calc_cohort_metrics(free_pa["net_ret"].to_numpy(float), free_pa["net_ret"].to_numpy(float)),
            "s42_e2e_2y": {
                "n": int(m30_p["n"]), "l2_n": int(len(l2_in_s42)), "nav30": float(m30_p["nav"]),
                "nav80": float(m80_p["nav"]), "mdd80_pct": float(m80_p["mdd_pct"]),
            },
        }
        e2, e25, e26 = clean_ep["LAST_2Y"], clean_ep["DEV_2025"], clean_ep["OOS_2026"]
        csv_rows.append({
            "leg": "L2_Inst", "variant": vname,
            "n_2y": e2["n"], "wr_2y": e2["wr80_pct"], "avg30_2y": e2["avg30_pct"], "avg80_2y": e2["avg80_pct"],
            "nav30_2y": e2["nav30"], "nav80_2y": e2["nav80"], "mdd80_2y": e2["mdd80_pct"],
            "ex2_nav80_2y": e2["ex2_nav80"], "ex2_avg80_2y": e2["ex2_avg80_pct"],
            "n_25": e25["n"], "wr_25": e25["wr80_pct"], "avg80_25": e25["avg80_pct"], "nav80_25": e25["nav80"], "ex2_nav80_25": e25["ex2_nav80"],
            "n_26": e26["n"], "wr_26": e26["wr80_pct"], "avg80_26": e26["avg80_pct"], "nav80_26": e26["nav80"], "ex2_nav80_26": e26["ex2_nav80"],
            "free_sd_n": res_variants[vname]["free_sameday_80"]["n"], "free_sd_nav80": res_variants[vname]["free_sameday_80"]["nav80"],
            "free_pa_n": res_variants[vname]["free_s42_path_80"]["n"], "free_pa_nav80": res_variants[vname]["free_s42_path_80"]["nav80"],
            "s42_e2e_l2n": int(len(l2_in_s42)), "s42_e2e_nav80": float(m80_p["nav"]),
        })

    # 50-run perturbation for L2_Inst: thr in [68, 72], w1_thr in [0.45, 0.65], top_K in {2,3,4}
    rng = np.random.default_rng(42)
    vnames_pert = [s[0] for s in specs if s[0] != "L2_M0"]
    pert_l2 = {vn: {"beat_2y": 0, "beat_25": 0, "beat_26": 0, "beat_all3": 0, "beat_ex2": 0, "navs_2y": []} for vn in vnames_pert}
    cal25 = [d for d in cal_2y if d <= "2025-12-31"]
    cal26 = [d for d in cal_2y if d >= "2026-01-01"]

    def _fast_l2_80(df_x: pd.DataFrame, sc_x: np.ndarray, km_x: np.ndarray, thr_x: float) -> tuple[float, float, float, float]:
        sub = df_x.loc[km_x & (sc_x >= thr_x) & df_x["ret_use"].notna()].copy()
        if sub.empty:
            return 1.0, 1.0, 1.0, 1.0
        sub["__sc"] = sc_x[sub.index]
        cands = pd.DataFrame({
            "dt": sub["dt"], "exit_dt": sub["ed_use"], "hhmm": 925, "c6": sub["c6"],
            "name": sub["name"], "ret_gross": (1.0 + sub["ret_use"].astype(float)) / 0.997 - 1.0,
            "score": sub["__sc"].astype(float), "tie_bps": sub["tie_bps"].astype(float),
            "buy_ao": sub["adj_open"].astype(float), "leg": "L2",
        }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort").drop_duplicates(["dt", "c6"])
        r2y = sl_u.simulate_unified_slots(cands, cal_2y, p7c["adjc"], p7c["csi300"], p7c["csi1000"], n_slots=1, fee_bps=80.0, mode="fifo")
        r25 = sl_u.simulate_unified_slots(cands[cands["dt"] <= "2025-12-31"], cal25, p7c["adjc"], p7c["csi300"], p7c["csi1000"], n_slots=1, fee_bps=80.0, mode="fifo")
        r26 = sl_u.simulate_unified_slots(cands[cands["dt"] >= "2026-01-01"], cal26, p7c["adjc"], p7c["csi300"], p7c["csi1000"], n_slots=1, fee_bps=80.0, mode="fifo")
        arr = r2y["picked_df"]["net_ret"].to_numpy(float) if not r2y["picked_df"].empty else np.array([], float)
        ex2_nav = float(np.prod(1.0 + np.sort(arr)[:-2])) if len(arr) > 2 else 1.0
        return float(r2y["nav"]), float(r25["nav"]), float(r26["nav"]), ex2_nav

    for _ in range(50):
        thr_p = float(rng.uniform(68.0, 72.0))
        w1_p = float(rng.uniform(0.45, 0.65))
        tk_p = int(rng.choice([2, 3, 4]))
        att_p = peng.attach_from_cache(l2_base, cached, top_k=tk_p, min_zt_heat=1.0, w1_thr=w1_p)
        sp_p = dict((vn, (sc, km)) for vn, sc, km in _l2_variant_specs(att_p, thr=thr_p, w1_thr=w1_p))
        n0_2y, n0_25, n0_26, n0_ex2 = _fast_l2_80(att_p, *sp_p["L2_M0"], thr_p)
        for vn in vnames_pert:
            n_2y, n_25, n_26, n_ex2 = _fast_l2_80(att_p, *sp_p[vn], thr_p)
            b2y, b25, b26 = (n_2y > n0_2y), (n_25 > n0_25), (n_26 > n0_26)
            pert_l2[vn]["beat_2y"] += int(b2y)
            pert_l2[vn]["beat_25"] += int(b25)
            pert_l2[vn]["beat_26"] += int(b26)
            pert_l2[vn]["beat_all3"] += int(b2y and b25 and b26)
            pert_l2[vn]["beat_ex2"] += int(n_ex2 > n0_ex2)
            pert_l2[vn]["navs_2y"].append(n_2y)

    pert_summary = {}
    for vn, d in pert_l2.items():
        arr = np.asarray(d["navs_2y"], dtype=float)
        pert_summary[vn] = {
            "beat_2y_50": d["beat_2y"], "beat_25_50": d["beat_25"], "beat_26_50": d["beat_26"],
            "beat_all3_50": d["beat_all3"], "beat_ex2_50": d["beat_ex2"],
            "nav80_min": round(float(np.min(arr)), 4), "nav80_med": round(float(np.median(arr)), 4), "nav80_max": round(float(np.max(arr)), 4),
        }
    return {"role_breakdown_m0": role_breakdown_m0, "variants": res_variants, "perturbation_50": pert_summary}, csv_rows

def _688_day_forensics(df: pd.DataFrame, dt_col: str, c6_col: str, sc_col: str, km: np.ndarray, ret80_col: str, tie_col: str) -> dict[str, Any]:
    sub = df.loc[km & (df[sc_col] >= 70.0) & df[ret80_col].notna()].copy()
    sub["_dt"] = sub[dt_col].astype(str).str[:10]
    sub["_c6"] = sub[c6_col].astype(str).str.zfill(6)
    sub = sub.sort_values(["_dt", sc_col, tie_col], ascending=[True, False, False], kind="mergesort")
    top_all = sub.drop_duplicates("_dt", keep="first").set_index("_dt")
    top_no688 = sub[~sub["_c6"].str.startswith(("688", "689"))].drop_duplicates("_dt", keep="first").set_index("_dt")
    days_688 = [d for d, r in top_all.iterrows() if str(r["_c6"]).startswith(("688", "689"))]
    filled = [d for d in days_688 if d in top_no688.index]
    dropped = [d for d in days_688 if d not in top_no688.index]
    r_orig = [float(top_all.loc[d, ret80_col]) for d in filled]
    r_fill = [float(top_no688.loc[d, ret80_col]) for d in filled]
    r_drop = [float(top_all.loc[d, ret80_col]) for d in dropped]
    return {
        "n_unique_days_before": int(len(top_all)),
        "n_unique_days_after": int(len(top_no688)),
        "n_top1_was_688": int(len(days_688)),
        "n_filled_by_300": int(len(filled)),
        "n_unfilled_dropped": int(len(dropped)),
        "fill_rate_pct": round(float(len(filled) / max(len(days_688), 1) * 100.0), 1),
        "filled_orig_688_avg80_pct": round(float(np.mean(r_orig) * 100.0), 2) if r_orig else 0.0,
        "filled_300_backup_avg80_pct": round(float(np.mean(r_fill) * 100.0), 2) if r_fill else 0.0,
        "dropped_688_avg80_pct": round(float(np.mean(r_drop) * 100.0), 2) if r_drop else 0.0,
        "filled_examples": [
            f"{d}:{top_all.loc[d,'_c6']}({top_all.loc[d,ret80_col]*100:+.1f}%)->{top_no688.loc[d,'_c6']}({top_no688.loc[d,ret80_col]*100:+.1f}%)"
            for d in filled[:8]
        ],
    }


def audit_skip_star_688(
    peng: ParamThreeWayEngine, p7c: dict[str, Any], assets: dict[str, Any], b41: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    out: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    # 1) duli_20cm (2026)
    d20 = peng.attach(b41["df_d20"].copy().reset_index(drop=True), "buy_date", "code6")
    n689_d20 = int(d20["code6"].astype(str).str.startswith("689").sum())
    no688_d20 = (~d20["code6"].astype(str).str.startswith(("688", "689"))).to_numpy(bool)
    d20["__sc_ok"] = d20["rank_score"].astype(float) + 100.0  # all >= 70 for forensics helper
    d20["__r80"] = d20["net_ret_080"].astype(float)
    d20_foren = _688_day_forensics(d20, "buy_date", "code6", "__sc_ok", np.ones(len(d20), bool), "__r80", "amt_yi")
    d20_coh_b = calc_cohort_metrics(d20["net_ret"], d20["net_ret_080"])
    d20_coh_a = calc_cohort_metrics(d20.loc[no688_d20, "net_ret"], d20.loc[no688_d20, "net_ret_080"])
    d20_st1_b = _d20_1slot_standalone(d20, np.ones(len(d20), bool), False)
    d20_st1_a = _d20_1slot_standalone(d20, no688_d20, False)
    d20_v1_a = calc_cohort_metrics(d20.loc[no688_d20 & (d20["z_tot_cnt"] > 0).to_numpy(bool), "net_ret"], d20.loc[no688_d20 & (d20["z_tot_cnt"] > 0).to_numpy(bool), "net_ret_080"])
    d20_v2_a = calc_cohort_metrics(d20.loc[no688_d20 & (d20["z_role"] == "A_MainResonance").to_numpy(bool), "net_ret"], d20.loc[no688_d20 & (d20["z_role"] == "A_MainResonance").to_numpy(bool), "net_ret_080"])
    s42_d20_b = _run_s42_with_d20_mask(assets, b41, d20, np.ones(len(d20), bool), True, "2026-01-05", "2026-12-03")
    s42_d20_a = _run_s42_with_d20_mask(assets, b41, d20, no688_d20, True, "2026-01-05", "2026-12-03")
    out["duli_20cm"] = {
        "n_689": n689_d20, "day_forensics": d20_foren,
        "cohort_before": d20_coh_b, "cohort_after": d20_coh_a,
        "st1_raw_before": d20_st1_b, "st1_raw_after": d20_st1_a,
        "cohort_after_plus_DropE": d20_v1_a, "cohort_after_plus_OnlyA": d20_v2_a,
        "s42_2026_l6b_before": {k: v for k, v in s42_d20_b.items() if k != "_tdf80"},
        "s42_2026_l6b_after": {k: v for k, v in s42_d20_a.items() if k != "_tdf80"},
    }
    csv_rows.append({"leg": "SKIP688_duli_20cm_cohort", "variant": "Before", "n_2y": d20_coh_b["n"], "wr_2y": d20_coh_b["wr_pct"], "avg80_2y": d20_coh_b["avg80_pct"], "nav80_2y": d20_coh_b["nav80"]})
    csv_rows.append({"leg": "SKIP688_duli_20cm_cohort", "variant": "After_No688", "n_2y": d20_coh_a["n"], "wr_2y": d20_coh_a["wr_pct"], "avg80_2y": d20_coh_a["avg80_pct"], "nav80_2y": d20_coh_a["nav80"]})
    csv_rows.append({"leg": "SKIP688_duli_20cm_1slot", "variant": "Before", "n_2y": d20_st1_b["n"], "wr_2y": d20_st1_b["wr_pct"], "avg80_2y": d20_st1_b["avg80_pct"], "nav80_2y": d20_st1_b["nav80"]})
    csv_rows.append({"leg": "SKIP688_duli_20cm_1slot", "variant": "After_No688", "n_2y": d20_st1_a["n"], "wr_2y": d20_st1_a["wr_pct"], "avg80_2y": d20_st1_a["avg80_pct"], "nav80_2y": d20_st1_a["nav80"]})

    # 2) L4, L2, L1 (2Y: 2025-02-14..2026-12-03, step7c exact M0_Old_Taxonomy)
    epochs = [("LAST_2Y", "2025-02-14", "2026-12-03"), ("DEV_2025", "2025-02-14", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03")]
    for leg_nm, key in [("L4_V11_DeepOpen", "l4"), ("L2_Inst", "l2"), ("L1_LowOpen", "l1")]:
        df = p7c[key]
        df2y = df[(df["dt"] >= "2025-02-14") & (df["dt"] <= "2026-12-03")].copy().reset_index(drop=True)
        n689 = int(df2y["c6"].astype(str).str.startswith("689").sum())
        if key == "l4":
            km = (~(df2y["c1k_below"] & df2y["old_ov"])).to_numpy(bool)
        elif key == "l2":
            km = np.ones(len(df2y), dtype=bool)
        else:
            km = (df2y["old_elig_a"] | df2y["old_elig_b"]).to_numpy(bool) & (~(df2y["c1k_below"] & df2y["old_ov"])).to_numpy(bool)
        no688 = (~df2y["c6"].astype(str).str.startswith(("688", "689"))).to_numpy(bool)
        df2y["__r80_approx"] = (1.0 + df2y["ret_use"].astype(float)) / 0.997 * 0.992 - 1.0
        foren = _688_day_forensics(df2y, "dt", "c6", "old_score_uni", km, "__r80_approx", "tie_bps")
        ev_b = eval_leg_slot_epochs(df2y, "old_score_uni", km, leg_nm, p7c, epochs, sl_u)
        ev_a = eval_leg_slot_epochs(df2y, "old_score_uni", km & no688, leg_nm, p7c, epochs, sl_u)
        clean_b = {ep: {k: v for k, v in d.items() if not k.startswith("_")} for ep, d in ev_b.items()}
        clean_a = {ep: {k: v for k, v in d.items() if not k.startswith("_")} for ep, d in ev_a.items()}
        leg_pack = {"n_689": n689, "day_forensics": foren, "before": clean_b, "after_no688": clean_a}

        if key == "l2":
            # Also check L2_V1a_Tiebreak4 + SKIP_688 and L2_V2_Drop_E + SKIP_688
            sig_w1 = (df2y["z_w1"] >= 0.55).to_numpy(bool)
            sig_noE = (df2y["z_role"] != "E_ZeroZSXQ").to_numpy(bool)
            sc_v1a = df2y["old_score_uni"].to_numpy(float) + np.where((df2y["old_score_uni"] >= 70.0) & sig_w1, 4.0, 0.0)
            df2y["__sc_v1a"] = sc_v1a
            ev_v1a = eval_leg_slot_epochs(df2y, "__sc_v1a", km & no688, leg_nm, p7c, epochs, sl_u)
            ev_v2 = eval_leg_slot_epochs(df2y, "old_score_uni", km & no688 & sig_noE, leg_nm, p7c, epochs, sl_u)
            leg_pack["no688_plus_V1a_Tiebreak4"] = {ep: {k: v for k, v in d.items() if not k.startswith("_")} for ep, d in ev_v1a.items()}
            leg_pack["no688_plus_V2_DropE"] = {ep: {k: v for k, v in d.items() if not k.startswith("_")} for ep, d in ev_v2.items()}
        out[leg_nm] = leg_pack

        for tag, cl in [("Before", clean_b), ("After_No688", clean_a)]:
            e2, e25, e26 = cl["LAST_2Y"], cl["DEV_2025"], cl["OOS_2026"]
            csv_rows.append({
                "leg": f"SKIP688_{leg_nm}", "variant": tag,
                "n_2y": e2["n"], "wr_2y": e2["wr80_pct"], "avg30_2y": e2["avg30_pct"], "avg80_2y": e2["avg80_pct"],
                "nav30_2y": e2["nav30"], "nav80_2y": e2["nav80"], "mdd80_2y": e2["mdd80_pct"],
                "n_25": e25["n"], "nav80_25": e25["nav80"], "n_26": e26["n"], "nav80_26": e26["nav80"],
            })

    # 3) Full S4.2 portfolio 2Y with SKIP_688 across ALL 4 20cm legs
    base_p = {"s_5ban": 0.1, "s_duli_20cm": 0.2, "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_1to2": 5.0, "s_4to5": 11.0, "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0}
    d5_sz = b41["df_5b"][b41["df_5b"]["actionable_sz_avoid_sw"]]
    d20_l6b = b41["df_d20"][b41["df_d20"]["l6b_switch_on"]]
    d20_l6b_n688 = d20_l6b[~d20_l6b["code6"].astype(str).str.startswith(("688", "689"))]
    r5_30 = s3b._prep_t0_records(d5_sz, "s_5ban", "sig_streak", "2025-02-14", "2026-12-03")
    r5_80 = s3b._prep_t0_records(d5_sz.assign(net_ret=d5_sz["net_ret_080"], mtm_pairs_json=d5_sz["mtm_pairs_080_json"]), "s_5ban", "sig_streak", "2025-02-14", "2026-12-03")
    for tag, df30_u, df80_u, d20_u in [
        ("S42_2Y_All20cm", b41["df30_9"], b41["df80_9"], d20_l6b),
        ("S42_2Y_Skip688_All20cm", b41["df30_9"][~(b41["df30_9"]["sid"].str.startswith("s_20cm_") & b41["df30_9"]["code6"].astype(str).str.startswith(("688", "689")))], b41["df80_9"][~(b41["df80_9"]["sid"].str.startswith("s_20cm_") & b41["df80_9"]["code6"].astype(str).str.startswith(("688", "689")))], d20_l6b_n688),
    ]:
        rd_30 = s3b._prep_t0_records(d20_u, "s_duli_20cm", "rank_score", "2025-02-14", "2026-12-03")
        rd_80 = s3b._prep_t0_records(d20_u.assign(net_ret=d20_u["net_ret_080"], mtm_pairs_json=d20_u["mtm_pairs_080_json"]), "s_duli_20cm", "rank_score", "2025-02-14", "2026-12-03")
        s30_p, s80_p = s3b.run_s41_with_tier0(assets, df30_u, df80_u, r5_30 + rd_30, r5_80 + rd_80, base_p, "2025-02-14", "2026-12-03")
        m30_p = summarize_s42_sim(s30_p)
        m80_p = summarize_s42_sim(s80_p)
        out[tag] = {"n": int(m30_p["n"]), "nav30": float(m30_p["nav"]), "nav80": float(m80_p["nav"]), "mdd80_pct": float(m80_p["mdd_pct"]), "strats": m80_p["strats"]}
    return out, csv_rows

def main() -> None:
    t0 = time.time()
    peng = ParamThreeWayEngine()
    p7c = pickle.load(open(AUDIT_DIR / "_cache/step7c_pit_cache.pkl", "rb"))
    b41 = pickle.load(open(S41_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    assets = ydl.load_all_assets()

    res_d20, csv_d20 = audit_duli20cm(peng, assets, b41)
    res_l2, csv_l2 = audit_l2_inst(peng, p7c, assets, b41)

    trunc_dates = ["2025-04-14", "2025-08-19", "2025-12-15", "2026-04-09", "2026-09-22"]
    l1_df = p7c["l1"]
    trunc_cases = []
    for dt in trunc_dates:
        sub = l1_df[l1_df["dt"] == dt][["dt", "c6"]].drop_duplicates().head(120)
        if len(sub) < 10:
            sub = p7c["l4"][p7c["l4"]["dt"] <= dt].tail(50)[["dt", "c6"]].assign(dt=dt).drop_duplicates()
        trunc_cases.append((dt, sub))
    res_trunc = run_physical_truncation_test(trunc_cases)
    res_688, csv_688 = audit_skip_star_688(peng, p7c, assets, b41)

    all_csv = pd.DataFrame(csv_d20 + csv_l2 + csv_688)
    all_csv.to_csv(OUT_CSV, index=False)
    payload = {
        "audit_id": "step8b_20cm_ace_final_audit",
        "elapsed_sec": round(time.time() - t0, 2),
        "duli_20cm": res_d20,
        "l2_inst": res_l2,
        "physical_truncation": res_trunc,
        "skip_star_688": res_688,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step8b DONE in {time.time()-t0:.1f}s] Truncation pass={all(x['pass'] for x in res_trunc)} ({len(res_trunc)}/5)")
    print("Saved:", OUT_JSON.name, OUT_CSV.name)


if __name__ == "__main__":
    main()

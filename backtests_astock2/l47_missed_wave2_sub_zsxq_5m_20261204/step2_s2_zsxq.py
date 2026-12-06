#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_s2_zsxq.py — S2: Strictly PIT ZSXQ Features on L4.6.1 (Coverage Window + 5Y + MC50)."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from l47_common import (
    B1_SPEC, FROZEN_FINAL_SPECS, IS_LO, VLT_HI, VLT_LO,
    apply_l47_scheme, build_pf_specs, build_queue_fast, eval_variant_metrics,
    perturb_final_spec, run_l47_sim, slice_d15_metrics,
)

FUSION_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/zsxq_v2_strategy_fusion_20261204")
DATA_FS = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store")
ZSXQ_LO = "2025-02-13"


def audit_zsxq_q8_coverage(ctx: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Q8 completeness check on ZSXQ PIT stores and overlap with L4.6.1 candidates."""
    info: dict[str, Any] = {"zsxq_window_start": ZSXQ_LO}
    for fn, dcol in [
        ("zsxq_stock_pit_features.parquet", "trade_date"),
        ("zsxq_theme_pit_features.parquet", "trade_date"),
        ("zsxq_v2_event_state_pit.parquet", "trade_date"),
    ]:
        df_d = pd.read_parquet(DATA_FS / fn, columns=[dcol])
        s = df_d[dcol].astype(str)
        info[fn] = {"rows": int(len(df_d)), "min_date": str(s.min()), "max_date": str(s.max()), "n_dates": int(s.nunique())}
    return info


def attach_zsxq_to_l461(ctx: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Attach strictly causal (<= cutoff) ZSXQ stock, Solid_SM theme, V2 state & zsxq_90 arrays."""
    b = ctx["b"]
    df = b["df"]
    M = len(df)
    neutral = {
        "z_in_win": np.zeros(M, dtype=bool),
        "z_risk5": np.zeros(M, dtype=np.int32),
        "z_all_z60": np.zeros(M, dtype=np.float32),
        "z_th_solid": np.zeros(M, dtype=bool),
        "z_th_q3": np.zeros(M, dtype=bool),
        "z_th_sm": np.full(M, 0.5, dtype=np.float32),
        "z_th_top8": np.zeros(M, dtype=bool),
        "z_v2_st23": np.zeros(M, dtype=bool),
        "z_v2_st5": np.zeros(M, dtype=bool),
        "z_v2_fatigue": np.zeros(M, dtype=bool),
        "zsxq_90": ctx["w4a"]["zsxq_90"].astype(np.int32),
    }
    if cutoff < ZSXQ_LO:
        return neutral

    if str(FUSION_DIR) not in sys.path:
        sys.path.insert(0, str(FUSION_DIR))
    import fusion_common as fc  # noqa: E402
    import step1_bull_sector_early_catch as s1  # noqa: E402
    import step4a_l45_zsxq_fusion as s4a  # noqa: E402

    base_zf = s4a.attach_zsxq_to_l45_bundle(b, cutoff)
    dates_df = df["date"].astype(str).to_numpy()
    codes_df = df["code6"].astype(str).str.zfill(6).to_numpy()
    z_in_win = (dates_df >= ZSXQ_LO) & (dates_df <= cutoff)

    # Stock 60d relative z-score from strictly PIT stock table
    st_z = pd.read_parquet(
        DATA_FS / "zsxq_stock_pit_features.parquet",
        columns=["trade_date", "code6", "eod_avail_flag", "eod_all_z60"],
        filters=[("trade_date", ">=", ZSXQ_LO), ("trade_date", "<=", cutoff)],
    )
    st_z = st_z[st_z["eod_avail_flag"] == 1]
    z60_lut = {(str(r.trade_date), str(r.code6).zfill(6)): float(r.eod_all_z60) for r in st_z.itertuples(index=False)}
    z_all_z60 = np.array([z60_lut.get((d, c), 0.0) if w else 0.0 for d, c, w in zip(dates_df, codes_df, z_in_win)], dtype=np.float32)

    # Solid_SM_Top8 daily rank flag
    th_sm = s1.compute_sector_state_machine(fc.load_theme_panel(cutoff))
    th_el = th_sm[th_sm["n_const"] >= 5].copy()
    th_el["rk_sm"] = th_el.groupby(["trade_date", "theme_layer"])["sm_early_score"].rank(ascending=False, method="first")
    top8_sw = {(str(r.trade_date), str(r.theme_id)) for r in th_el[(th_el["theme_layer"] == "SW2") & (th_el["rk_sm"] <= 8)].itertuples(index=False)}
    top8_sb = {(str(r.trade_date), str(r.theme_name)) for r in th_el[(th_el["theme_layer"] == "SUB_THEME") & (th_el["rk_sm"] <= 8)].itertuples(index=False)}

    npz = np.load(fc.SIM / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache/stock_theme_pit_20261202.npz", allow_pickle=True)
    sub_names_44 = [str(x) for x in npz["sub_names"]]
    npz.close()
    sw2_names = b["ctx43"]["sw2_list"]
    has_sub, b_idx, sw_k, has_sw2 = b["proj"]["has_sub"], b["proj"]["b_idx"], b["proj"]["sw_k"], b["proj"]["has_sw2"]

    z_th_top8 = np.zeros(M, dtype=bool)
    for i in np.flatnonzero(z_in_win):
        d_s = dates_df[i]
        sw_nm = str(sw2_names[sw_k[i]]) if has_sw2[i] else ""
        sb_nm = sub_names_44[b_idx[i]] if has_sub[i] else ""
        z_th_top8[i] = ((d_s, sw_nm) in top8_sw) or ((d_s, sb_nm) in top8_sb)

    return {
        "z_in_win": z_in_win,
        "z_risk5": base_zf["z_risk5"],
        "z_all_z60": z_all_z60,
        "z_th_solid": base_zf["z_th_solid"],
        "z_th_q3": base_zf["z_th_q3"],
        "z_th_sm": base_zf["z_th_sm"],
        "z_th_top8": z_th_top8,
        "z_v2_st23": base_zf["z_v2_st23"],
        "z_v2_st5": base_zf["z_v2_st5"],
        "z_v2_fatigue": base_zf["z_v2_fatigue"],
        "zsxq_90": ctx["w4a"]["zsxq_90"].astype(np.int32),
    }


def build_s2_zsxq_specs() -> dict[str, dict[str, Any]]:
    """Define strictly PIT ZSXQ overlays on top of L4.6.1 (neutral outside 2025-02-13+)."""
    return {
        "Z0_BASE_L461": {"label": "L4.6.1 Baseline (No ZSXQ)", "mode": "none"},
        # 1. risk_alert_5d
        "Z1a_Risk5d_VetoAll": {"label": "risk_alert_5d >= 1 Hard Veto (All branches)", "mode": "risk_veto_all"},
        "Z1b_Risk5d_VetoNonPOL": {"label": "risk_alert_5d >= 1 Hard Veto (Non-POL only)", "mode": "risk_veto_np"},
        "Z1c_Risk5d_Pen10_Unclamp": {"label": "risk_alert_5d >= 1 -10pt Penalty (unclamped)", "mode": "risk_pen_unclamp", "pen": 10.0},
        "Z1d_Risk5d_Pen6_Clamp": {"label": "risk_alert_5d >= 1 -6pt Soft Penalty (clamped>=95.01)", "mode": "risk_pen_clamp", "pen": 6.0},
        # 2. Solid_SM
        "Z2a_SolidSM_ContNP_6": {"label": "Solid_SM Continuous 6*(sm-0.5) on Non-POL (clamped)", "mode": "sm_cont_np", "w_sm": 6.0},
        "Z2b_SolidSM_ContAll_6": {"label": "Solid_SM Continuous 6*(sm-0.5) on All (clamped)", "mode": "sm_cont_all", "w_sm": 6.0},
        "Z2c_SolidSM_Top8_Bon4": {"label": "Solid_SM_Top8 +4pt Bonus on Non-POL (clamped)", "mode": "sm_top8", "bon": 4.0},
        "Z2d_SolidSM_IsSolid_Bon4": {"label": "is_solid (Z_Q1/Solid) +4pt Bonus on Non-POL (clamped)", "mode": "sm_issolid", "bon": 4.0},
        "Z2e_SolidSM_Q3_V2State": {"label": "Solid_SM + Anti_Q3(-2.5) + V2_State23(+2/-3/-1.5) NP", "mode": "sm_v2_full", "w_sm": 6.0},
        # 3. zsxq_90 & stock_z60
        "Z3a_ZSXQ90_CrowdPen5_100": {"label": "zsxq_90 >= 100 Overheat -5pt Pen (Non-POL, clamped)", "mode": "z90_pen", "th": 100.0, "pen": 5.0},
        "Z3b_ZSXQ90_CrowdVeto_80": {"label": "zsxq_90 >= 80 Crowd Veto (Non-POL smoothness)", "mode": "z90_veto", "th": 80.0},
        "Z3b_ZSXQ90_CrowdVeto_100": {"label": "zsxq_90 >= 100 Crowd Veto (Non-POL smoothness)", "mode": "z90_veto", "th": 100.0},
        "Z3b_ZSXQ90_CrowdVeto_120": {"label": "zsxq_90 >= 120 Extreme Crowd Veto (Non-POL)", "mode": "z90_veto", "th": 120.0},
        "Z3b_ZSXQ90_CrowdVeto_140": {"label": "zsxq_90 >= 140 Crowd Veto (Non-POL smoothness)", "mode": "z90_veto", "th": 140.0},
        "Z3b_ZSXQ90_CrowdVeto_160": {"label": "zsxq_90 >= 160 Crowd Veto (Non-POL smoothness)", "mode": "z90_veto", "th": 160.0},
        "Z3c_ZSXQ90_HighBon4_60": {"label": "zsxq_90 >= 60 Consensus +4pt Bonus (Non-POL, clamped)", "mode": "z90_bon", "th": 60.0, "bon": 4.0},
        "Z3d_ZSXQ90_ZeroPen5": {"label": "zsxq_90 == 0 Unseen -5pt Pen in window (Non-POL, clamped)", "mode": "z90_zero_pen", "pen": 5.0},
        "Z3e_StockZ60_SurgeBon4": {"label": "Stock eod_all_z60 surge +4pt (Non-POL, clamped)", "mode": "stk_z60", "bon": 4.0},
        # 4. Combined PIT ZSXQ fusion
        "Z4a_RiskVetoNP_SolidSM": {"label": "Z1b RiskVeto_NP + Z2a Solid_SM(6)", "mode": "combo_rk_np_sm", "w_sm": 6.0},
        "Z4b_RiskVetoAll_SolidSM": {"label": "Z1a RiskVeto_All + Z2a Solid_SM(6)", "mode": "combo_rk_all_sm", "w_sm": 6.0},
        "Z4c_RiskVetoNP_SolidSM_Z90Pen": {"label": "Z1b RiskVeto_NP + Z2a Solid_SM(6) + Z3a zsxq90>=100(-5)", "mode": "combo_all3", "w_sm": 6.0, "th": 100.0, "pen": 5.0},
        "Z4d_RiskVetoNP_Plus_Z90Veto120": {"label": "Z1b RiskVeto_NP + Z3b zsxq90>=120 Veto", "mode": "combo_rk_np_z90v", "th": 120.0},
    }


def apply_zsxq_overlay(
    sc_in: np.ndarray, br_in: np.ndarray, zf: dict[str, Any], zcfg: dict[str, Any],
) -> np.ndarray:
    """Apply strictly PIT ZSXQ overlay inside z_in_win (2025-02-13+), leaving prior dates untouched."""
    mode = str(zcfg.get("mode", "none"))
    if mode == "none":
        return sc_in
    sc = sc_in.astype(np.float64, copy=True)
    win = zf["z_in_win"]
    if not win.any():
        return sc

    elig = (sc >= 95.0) & win
    is_np = br_in != "POL"
    rk5 = zf["z_risk5"] >= 1
    sm = zf["z_th_sm"]
    z90 = zf["zsxq_90"]

    def _clamp_delta(delta: np.ndarray) -> np.ndarray:
        return np.where(elig, np.maximum(sc + delta, 95.01), sc)

    if mode == "risk_veto_all":
        return np.where(win & rk5, -1e9, sc)
    if mode == "risk_veto_np":
        return np.where(win & rk5 & is_np, -1e9, sc)
    if mode == "risk_pen_unclamp":
        return np.where(elig & rk5, sc - float(zcfg["pen"]), sc)
    if mode == "risk_pen_clamp":
        return _clamp_delta(np.where(rk5, -float(zcfg["pen"]), 0.0))
    if mode == "sm_cont_np":
        return _clamp_delta(np.where(is_np, float(zcfg["w_sm"]) * (sm - 0.5), 0.0))
    if mode == "sm_cont_all":
        return _clamp_delta(float(zcfg["w_sm"]) * (sm - 0.5))
    if mode == "sm_top8":
        return _clamp_delta(np.where(is_np & zf["z_th_top8"], float(zcfg["bon"]), 0.0))
    if mode == "sm_issolid":
        return _clamp_delta(np.where(is_np & zf["z_th_solid"], float(zcfg["bon"]), 0.0))
    if mode == "sm_v2_full":
        d = np.where(
            is_np,
            float(zcfg["w_sm"]) * (sm - 0.5) - 2.5 * zf["z_th_q3"] + 2.0 * zf["z_v2_st23"] - 3.0 * zf["z_v2_st5"] - 1.5 * zf["z_v2_fatigue"],
            0.0,
        )
        return _clamp_delta(d)
    if mode == "z90_pen":
        return _clamp_delta(np.where(is_np & (z90 >= float(zcfg["th"])), -float(zcfg["pen"]), 0.0))
    if mode == "z90_veto":
        return np.where(win & is_np & (z90 >= float(zcfg["th"])), -1e9, sc)
    if mode == "z90_bon":
        return _clamp_delta(np.where(is_np & (z90 >= float(zcfg["th"])), float(zcfg["bon"]), 0.0))
    if mode == "z90_zero_pen":
        return _clamp_delta(np.where(is_np & (z90 == 0), -float(zcfg["pen"]), 0.0))
    if mode == "stk_z60":
        return _clamp_delta(np.where(is_np, float(zcfg["bon"]) * np.clip(zf["z_all_z60"] / 3.0, 0.0, 1.0), 0.0))
    if mode == "combo_rk_np_sm":
        sc2 = np.where(win & rk5 & is_np, -1e9, sc)
        return np.where((sc2 >= 95.0) & win, np.maximum(sc2 + np.where(is_np, float(zcfg["w_sm"]) * (sm - 0.5), 0.0), 95.01), sc2)
    if mode == "combo_rk_all_sm":
        sc2 = np.where(win & rk5, -1e9, sc)
        return np.where((sc2 >= 95.0) & win, np.maximum(sc2 + np.where(is_np, float(zcfg["w_sm"]) * (sm - 0.5), 0.0), 95.01), sc2)
    if mode == "combo_all3":
        sc2 = np.where(win & rk5 & is_np, -1e9, sc)
        d = np.where(is_np, float(zcfg["w_sm"]) * (sm - 0.5) - np.where(z90 >= float(zcfg["th"]), float(zcfg["pen"]), 0.0), 0.0)
        return np.where((sc2 >= 95.0) & win, np.maximum(sc2 + d, 95.01), sc2)
    if mode == "combo_rk_np_z90v":
        return np.where(win & is_np & (rk5 | (z90 >= float(zcfg["th"]))), -1e9, sc)
    raise ValueError(f"Unknown ZSXQ mode={mode}")


def run_s2_suite(
    ctx: dict[str, Any], pctx: dict[str, Any], qs: dict[str, Any],
    worlds: list[dict[str, Any]],
) -> dict[str, Any]:
    t0 = time.time()
    q8_info = audit_zsxq_q8_coverage(ctx, VLT_HI)
    zf = attach_zsxq_to_l461(ctx, VLT_HI)
    specs = build_s2_zsxq_specs()
    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_base = build_pf_specs()["PF7b_PM0_CounterGate"]
    b = ctx["b"]

    sc_base, tier_base, tk_base, br_base, hd_base = apply_l47_scheme(ctx, pctx, sp_champ, pf_base)
    rows: list[dict[str, Any]] = []
    diffs_all: dict[str, list[dict[str, Any]]] = {}
    base_tr_win: pd.DataFrame | None = None

    print(f"\n=== [S2: {len(specs)} ZSXQ PIT Variants on L4.6.1 (Window 2025-02-13+ & Full 5Y + MC{len(worlds)})] ===")
    for zid, zcfg in specs.items():
        sc = apply_zsxq_overlay(sc_base, br_base, zf, zcfg)
        qd = build_queue_fast(qs, sc, tier_base, br_base, hd_base, b["rc0"], 95.0, top_k=tk_base)
        m = eval_variant_metrics(ctx, qd, None, None, -2.0, 4.5, 1, 95.0)
        rw30 = run_l47_sim(ctx, qd, ZSXQ_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5, None, None, 1, True)
        rw120 = run_l47_sim(ctx, qd, ZSXQ_LO, VLT_HI, 120.0, 95.0, True, -2.0, 4.5, None, None, 1, False)
        mw = slice_d15_metrics(rw30, ZSXQ_LO, VLT_HI, True)
        mw120 = slice_d15_metrics(rw120, ZSXQ_LO, VLT_HI, True)

        tr_w = rw30["trades"]
        if zid == "Z0_BASE_L461":
            base_tr_win = tr_w
        elif base_tr_win is not None:
            m0 = {str(r.entry_date): r for r in base_tr_win.itertuples(index=False)}
            mx = {str(r.entry_date): r for r in tr_w.itertuples(index=False)}
            d_list = []
            for ed in sorted(set(m0) | set(mx)):
                r0, rx = m0.get(ed), mx.get(ed)
                if r0 and rx and str(r0.code).zfill(6) == str(rx.code).zfill(6) and abs(float(r0.ret_pct) - float(rx.ret_pct)) < 1e-6:
                    continue
                d_list.append({
                    "entry_date": ed,
                    "base": f"{str(r0.code).zfill(6)} {r0.name}({r0.strat}) {float(r0.ret_pct):+.2f}%" if r0 else "CASH",
                    "new": f"{str(rx.code).zfill(6)} {rx.name}({rx.strat}) {float(rx.ret_pct):+.2f}%" if rx else "CASH",
                })
            diffs_all[zid] = d_list

        rows.append({
            "section": "S2_ZSXQ", "variant_id": zid, "group": "ZSXQ_PIT", "label": zcfg["label"],
            **{k: v for k, v in m.items() if k not in ("trades", "r30")},
            "win_30_mult": mw["mult"], "win_120_mult": mw120["mult"], "win_ex3": mw["ex3_mult"],
            "win_mdd_pct": mw["mdd_pct"], "win_calmar": mw["calmar"], "win_n": mw["n"],
            "win_wr_pct": mw["wr_pct"], "win_c300_excess_pct": mw["csi300_excess_pct"],
            "n_win_exec_diffs": len(diffs_all.get(zid, [])),
            "mc50_full_med": np.nan, "mc50_vlt_med": np.nan, "mc50_win_med": np.nan,
            "mc50_worst_mdd": np.nan, "mc50_beat_l461_pct": np.nan, "mc50_vlt_beat_l461_pct": np.nan,
            "mc50_win_beat_l461_pct": np.nan,
        })

    # CRN MC50 with deterministic +-10% ZSXQ parameter jitter
    rng_z = np.random.default_rng(202612047)
    z_keys = ("pen", "w_sm", "bon", "th")
    mc_store: dict[str, dict[str, list[float]]] = {z: {"full": [], "vlt": [], "win": [], "mdd": []} for z in specs}
    t_mc = time.time()
    for it, w_item in enumerate(worlds):
        world = w_item["world"]
        sp_m, ex_m = perturb_final_spec(sp_champ, world)
        pf_m = dict(pf_base)
        for k, mlt in w_item["pf_mults"].items():
            if k in pf_m:
                pf_m[k] = float(pf_m[k]) * mlt
        z_jit = {k: float(rng_z.uniform(0.9, 1.1)) for k in z_keys}
        sc_w0, tier_w0, tk_w0, br_w0, hd_w0 = apply_l47_scheme(
            ctx, pctx, sp_m, pf_m, w_item["scm_bd"], w_item["brm_b"], w_item["rcm_b"], w_item["trm_b"], w_item["hdm_b"], None, b_rk_pre=w_item["b_rk"],
        )
        thm = w_item["thm"]
        g_hi = 4.5 * world["g_sc"]
        for zid, zcfg in specs.items():
            zm = dict(zcfg)
            for k in z_keys:
                if k in zm:
                    zm[k] = float(zm[k]) * z_jit[k]
            sc_z = apply_zsxq_overlay(sc_w0, br_w0, zf, zm)
            qm = build_queue_fast(qs, sc_z, tier_w0, br_w0, hd_w0, w_item["rcm_b"], thm, top_k=tk_w0)
            rm = run_l47_sim(ctx, qm, IS_LO, VLT_HI, 30.0, thm, True, -2.0, g_hi, None, ex_m, 1, False)
            rw = run_l47_sim(ctx, qm, ZSXQ_LO, VLT_HI, 30.0, thm, True, -2.0, g_hi, None, ex_m, 1, False)
            mf_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True)
            mv_m = slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mw_m = slice_d15_metrics(rw, ZSXQ_LO, VLT_HI, True)
            mc_store[zid]["full"].append(mf_m["mult"])
            mc_store[zid]["vlt"].append(mv_m["mult"])
            mc_store[zid]["win"].append(mw_m["mult"])
            mc_store[zid]["mdd"].append(mf_m["mdd_pct"])
        if (it + 1) % 10 == 0:
            print(f"  S2 MC{len(worlds)} progress: {it+1}/{len(worlds)} ({time.time()-t_mc:.1f}s)")

    b_af = np.array(mc_store["Z0_BASE_L461"]["full"])
    b_av = np.array(mc_store["Z0_BASE_L461"]["vlt"])
    b_aw = np.array(mc_store["Z0_BASE_L461"]["win"])
    for r in rows:
        zid = r["variant_id"]
        af, av, aw, am = np.array(mc_store[zid]["full"]), np.array(mc_store[zid]["vlt"]), np.array(mc_store[zid]["win"]), np.array(mc_store[zid]["mdd"])
        r["mc50_full_med"] = round(float(np.median(af)), 2)
        r["mc50_vlt_med"] = round(float(np.median(av)), 2)
        r["mc50_win_med"] = round(float(np.median(aw)), 2)
        r["mc50_worst_mdd"] = round(float(np.min(am)), 2)
        r["mc50_beat_l461_pct"] = round(float((af > b_af).mean() * 100.0), 1)
        r["mc50_vlt_beat_l461_pct"] = round(float((av > b_av).mean() * 100.0), 1)
        r["mc50_win_beat_l461_pct"] = round(float((aw > b_aw).mean() * 100.0), 1)
        print(
            f"  {zid:28s} | 5Y={r['full_30_mult']:6.2f}x WIN={r['win_30_mult']:5.2f}x(120b={r['win_120_mult']:5.2f}x mdd={r['win_mdd_pct']:5.1f}%) VLT={r['vlt_30_mult']:5.2f}x"
            f" | MC50={r['mc50_full_med']:6.2f}x({r['mc50_beat_l461_pct']:4.1f}%) WIN_MC={r['mc50_win_med']:4.2f}x({r['mc50_win_beat_l461_pct']:4.1f}%) diffs={r['n_win_exec_diffs']}"
        )

    return {"q8_info": q8_info, "rows": rows, "exec_diffs": diffs_all, "zf": zf, "specs": specs, "elapsed_sec": round(time.time() - t0, 1)}

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_part2_rolling_pit_l47.py — Strict Rolling-PIT H1..H4 Strategy Impact Tests on F5A_B6_PURITY60 & BASE_L47_10US."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
UPG_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207")
US_SPLIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_us_chain_split_20261207")
for _p in (str(THIS_DIR), str(UPG_DIR), str(US_SPLIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import us_chain_split_lib as ulib  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import zsxq_theme_lib as ztl  # noqa: E402
import run_zsxq_theme_backtest as rzt  # noqa: E402
import dominant_concept_bt_lib as dlib  # noqa: E402
import dual_fusion_bt_lib as flib  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
import h3_family_builder as h3b  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def _apply_h_score_mod(
    base_tag: str, vid: str, ctx: dict[str, Any], pctx: dict[str, Any], zf: dict[str, Any],
    row_sub: np.ndarray, sigs: dict[str, dict[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc, tier, _, br, hd = c2.apply_l47_scheme(ctx, pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc = s2.apply_zsxq_overlay(sc, br, zf, rpit.ZCFG)
    if vid == "BASELINE":
        return sc, tier, br, hd

    b = ctx["b"]
    ti_all = np.clip(b["df"]["sig_ti"].to_numpy(np.int32), 0, int(b["px"]["T"]) - 1)
    has_s = row_sub >= 0
    s_safe = np.maximum(row_sub, 0)
    is_np = br != "POL"
    elig = sc >= 95.0

    def _get(sig_k: str, key: str) -> np.ndarray:
        arr = sigs[sig_k][key]
        return np.where(has_s, arr[ti_all, s_safe], np.nan if arr.dtype.kind == "f" else False)

    if vid == "H1a_250D_BON3_NP":
        sr5, sr20 = _get("250d", "sis_r5"), _get("250d", "sis_r20")
        ok = elig & is_np & np.isfinite(sr5) & np.isfinite(sr20) & (sr5 > 0.0) & (sr20 > 0.0)
        sc = np.where(ok, np.maximum(sc + 3.0, 95.01), sc)
    elif vid == "H1b_250D_BON5_ALL":
        sr5, sr20 = _get("250d", "sis_r5"), _get("250d", "sis_r20")
        ok = elig & np.isfinite(sr5) & np.isfinite(sr20) & (sr5 > 0.0) & (sr20 >= 0.02)
        sc = np.where(ok, np.maximum(sc + 5.0, 95.01), sc)
    elif vid in ("H1c_250D_ISO_PEN5_NP", "H1d_250D_ISO_PEN10_NP", "H1e_250D_ISO_VETO_NP"):
        aneg = _get("250d", "sis_all_neg")
        m_hit = elig & is_np & aneg
        if vid == "H1c_250D_ISO_PEN5_NP":
            sc = np.where(m_hit, sc - 5.0, sc)
        elif vid == "H1d_250D_ISO_PEN10_NP":
            sc = np.where(m_hit, sc - 10.0, sc)
        else:
            sc = np.where(m_hit, -1e9, sc)
    elif vid in ("H1f_250D_COMBO_NP", "H1h_120D_COMBO_NP", "H1i_250D_DISJ_COMBO_NP"):
        sk = "250d" if vid == "H1f_250D_COMBO_NP" else ("120d" if vid == "H1h_120D_COMBO_NP" else "250d_disj")
        sr5, sr20, aneg = _get(sk, "sis_r5"), _get(sk, "sis_r20"), _get(sk, "sis_all_neg")
        bon = elig & is_np & np.isfinite(sr5) & np.isfinite(sr20) & (sr5 > 0.0) & (sr20 > 0.0)
        pen = elig & is_np & aneg
        sc = np.where(bon, np.maximum(sc + 3.0, 95.01), sc)
        sc = np.where(pen, sc - 5.0, sc)
    elif vid == "H1g_120D_ISO_PEN10_NP":
        aneg = _get("120d", "sis_all_neg")
        sc = np.where(elig & is_np & aneg, sc - 10.0, sc)
    elif vid == "H2a_250D_VETO_3PCT":
        sr5 = _get("250d", "see_r5")
        sc = np.where(elig & is_np & np.isfinite(sr5) & (sr5 >= 0.03), -1e9, sc)
    elif vid == "H2b_250D_VETO_5PCT":
        sr5 = _get("250d", "see_r5")
        sc = np.where(elig & is_np & np.isfinite(sr5) & (sr5 >= 0.05), -1e9, sc)
    elif vid == "H2c_250D_PEN8_3PCT":
        sr5 = _get("250d", "see_r5")
        sc = np.where(elig & is_np & np.isfinite(sr5) & (sr5 >= 0.03), sc - 8.0, sc)
    elif vid == "H2d_250D_VETO_MAX5PCT":
        smr5 = _get("250d", "see_max_r5")
        sc = np.where(elig & is_np & np.isfinite(smr5) & (smr5 >= 0.05), -1e9, sc)
    elif vid == "H2e_120D_VETO_3PCT":
        sr5 = _get("120d", "see_r5")
        sc = np.where(elig & is_np & np.isfinite(sr5) & (sr5 >= 0.03), -1e9, sc)
    return sc, tier, br, hd


def _run_suite_on_base(
    base_tag: str, ctx_f: dict[str, Any], pctx_f: dict[str, Any], zf_f: dict[str, Any],
    ctx_t: dict[str, Any], pctx_t: dict[str, Any], zf_t: dict[str, Any],
    row_sub_f: np.ndarray, row_sub_t: np.ndarray,
    sigs_f: dict[str, dict[str, np.ndarray]], sigs_t: dict[str, dict[str, np.ndarray]],
    sw1_map: dict[str, str], full_cut: str, trunc_cut: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    df_f = ctx_f["b"]["df"]
    sub_lut_f = {(int(ti), str(c6).zfill(6)): int(si) for ti, c6, si in zip(df_f["sig_ti"], df_f["code6"], row_sub_f)}
    df_t = ctx_t["b"]["df"]
    sub_lut_t = {(int(ti), str(c6).zfill(6)): int(si) for ti, c6, si in zip(df_t["sig_ti"], df_t["code6"], row_sub_t)}

    h4_specs = {
        "H4a_250D_R3_NEG4": ("250d", -0.04, 99.0),
        "H4b_250D_R3_NEG6": ("250d", -0.06, 99.0),
        "H4c_250D_R3_NEG4_LOWP": ("250d", -0.04, 0.05),
        "H4d_120D_R3_NEG4": ("120d", -0.04, 99.0),
        "H4e_250D_DISJ_R3_NEG4": ("250d_disj", -0.04, 99.0),
    }
    vids = [
        "BASELINE",
        "H1a_250D_BON3_NP", "H1b_250D_BON5_ALL",
        "H1c_250D_ISO_PEN5_NP", "H1d_250D_ISO_PEN10_NP", "H1e_250D_ISO_VETO_NP",
        "H1f_250D_COMBO_NP", "H1g_120D_ISO_PEN10_NP", "H1h_120D_COMBO_NP", "H1i_250D_DISJ_COMBO_NP",
        "H2a_250D_VETO_3PCT", "H2b_250D_VETO_5PCT", "H2c_250D_PEN8_3PCT",
        "H2d_250D_VETO_MAX5PCT", "H2e_120D_VETO_3PCT",
        "H4a_250D_R3_NEG4", "H4b_250D_R3_NEG6", "H4c_250D_R3_NEG4_LOWP",
        "H4d_120D_R3_NEG4", "H4e_250D_DISJ_R3_NEG4",
    ]

    rows: list[dict[str, Any]] = []
    diffs_all: list[dict[str, Any]] = []
    base_tr = None

    for vid in vids:
        if vid in h4_specs:
            sk, thr_r3, mx_cr = h4_specs[vid]
            sc_f, tr_f, br_f, hd_f = _apply_h_score_mod(base_tag, "BASELINE", ctx_f, pctx_f, zf_f, row_sub_f, sigs_f)
            sc_t, tr_t, br_t, hd_t = _apply_h_score_mod(base_tag, "BASELINE", ctx_t, pctx_t, zf_t, row_sub_t, sigs_t)
            h4_f = {"sis_r3": sigs_f[sk]["sis_r3"], "sub_lut": sub_lut_f, "min_age": 3, "r3_thr": thr_r3, "max_cr": mx_cr}
            h4_t = {"sis_r3": sigs_t[sk]["sis_r3"], "sub_lut": sub_lut_t, "min_age": 3, "r3_thr": thr_r3, "max_cr": mx_cr}
        else:
            sc_f, tr_f, br_f, hd_f = _apply_h_score_mod(base_tag, vid, ctx_f, pctx_f, zf_f, row_sub_f, sigs_f)
            sc_t, tr_t, br_t, hd_t = _apply_h_score_mod(base_tag, vid, ctx_t, pctx_t, zf_t, row_sub_t, sigs_t)
            h4_f = h4_t = None

        rf = rpit.eval_variant_d15(ctx_f, pctx_f, zf_f, sw1_map, full_cut, sc_f, br_f, hd_f, tr_f, h4_f, False)
        rt = rpit.eval_variant_d15(ctx_t, pctx_t, zf_t, sw1_map, trunc_cut, sc_t, br_t, hd_t, tr_t, h4_t, True)
        tr_f24 = rf["trades"][rf["trades"]["entry_date"] <= trunc_cut].reset_index(drop=True)
        t_t24 = rt["trades"].reset_index(drop=True)
        trunc_ok = (len(tr_f24) == len(t_t24)) and all(
            (a.code == b.code and a.entry_date == b.entry_date and (
                (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
                or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
            ))
            for a, b in zip(tr_f24.itertuples(index=False), t_t24.itertuples(index=False))
        )
        assert trunc_ok, f"TRUNCATION DRIFT on {base_tag}/{vid}!"

        if vid == "BASELINE":
            base_tr = rf["trades"]
            # Dummy H4 parity check
            dummy_h4 = {"sis_r3": sigs_f["250d"]["sis_r3"], "sub_lut": sub_lut_f, "min_age": 3, "r3_thr": -999.0, "max_cr": 99.0}
            r_dum = rpit.eval_variant_d15(ctx_f, pctx_f, zf_f, sw1_map, full_cut, sc_f, br_f, hd_f, tr_f, dummy_h4, False)
            assert len(rpit.diff_trades_full("DUM", base_tr, r_dum["trades"])) == 0, "H4 simulator parity mismatch!"

        d_list = rpit.diff_trades_full(f"{base_tag}__{vid}", base_tr, rf["trades"]) if vid != "BASELINE" else []
        diffs_all.extend(d_list)
        m = rf["metrics"]
        m_row = {"baseline": base_tag, "id": vid, **m, "n_diff": len(d_list), "trunc_ok": bool(trunc_ok)}
        rows.append(m_row)
        print(
            f"  [{base_tag:4s}] {vid:24s} | 5Y={m['5Y_30bps']}x (0={m['5Y_0bps']}x 120={m['5Y_120bps']}x)"
            f" 4Y={m['4Y_30bps']}x 3Y={m['3Y_30bps']}x OOS={m['OOS_30bps']}x WIN={m['WIN_30bps']}x"
            f" | MDD={m['MDD_pct']}% Cal={m['Calmar']} WR={m['WR_pct']}% n={m['n_trades']} | diff={len(d_list)}"
        )
    return rows, diffs_all, base_tr


def _run_h3_variants(
    base_v1_ctx: dict[str, Any], base_v1_pctx: dict[str, Any], base_v1_zf: dict[str, Any],
    w8_full_aux: dict[str, Any], caches: dict[str, Any],
    f5a_base_tr: pd.DataFrame, sw1_map: dict[str, str], full_cut: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    posts, stock_dts = h3b.load_zsxq_matched_posts(full_cut)
    cal = base_v1_ctx["b"]["px"]["dates"]
    codes = base_v1_ctx["b"]["px"]["codes"]

    # Pre-2025 discovered clusters (strictly <= 2024-12-31)
    h3_groups = {
        "H3a_STRUCT_3CLUSTERS": {
            "FAM_OPTICAL_PCB_LIQ": ("SUB_OPTICAL_CPO", ("SUB_OPTICAL_CPO", "SUB_FIBER_LASER_COMM", "SUB_HIGHSPEED_CONNECT_COPPER", "SUB_PCB_CCL", "SUB_LIQUID_COOLING_DC_POWER")),
            "FAM_SEMI_COMPUTE": ("SUB_AI_CHIP_COMPUTE", ("SUB_AI_CHIP_COMPUTE", "SUB_SEMI_EQUIP_MAT", "SUB_MEMORY_CHIP", "SUB_IC_DESIGN_SIC")),
            "FAM_ROBOT_AUTO": ("SUB_HUMANOID_ROBOT", ("SUB_HUMANOID_ROBOT", "SUB_CNC_AUTOMATION")),
            "FAM_BATTERY_SOLID": ("SUB_LITHIUM_BATTERY", ("SUB_LITHIUM_BATTERY", "SUB_SOLID_STATE_BATTERY")),
            "FAM_PHARMA_CXO": ("SUB_INNOVATIVE_PHARMA", ("SUB_INNOVATIVE_PHARMA", "SUB_CXO_LIFE_SCI")),
        },
        "H3b_PRE2025_WARD_BROAD": {
            "FAM_OPTICAL_PCB_LIQ": ("SUB_OPTICAL_CPO", ("SUB_OPTICAL_CPO", "SUB_FIBER_LASER_COMM", "SUB_HIGHSPEED_CONNECT_COPPER", "SUB_PCB_CCL", "SUB_LIQUID_COOLING_DC_POWER")),
            "FAM_SEMI_COMPUTE": ("SUB_AI_CHIP_COMPUTE", ("SUB_AI_CHIP_COMPUTE", "SUB_SEMI_EQUIP_MAT", "SUB_MEMORY_CHIP", "SUB_IC_DESIGN_SIC")),
            "FAM_ROBOT_AUTO": ("SUB_HUMANOID_ROBOT", ("SUB_HUMANOID_ROBOT", "SUB_CNC_AUTOMATION")),
            "FAM_AERO_SPACE": ("SUB_COMMERCIAL_SPACE", ("SUB_COMMERCIAL_SPACE", "SUB_LOW_ALTITUDE_EVTOL", "SUB_DEFENSE_AERO")),
            "FAM_METALS": ("SUB_COPPER_ALUMINUM", ("SUB_COPPER_ALUMINUM", "SUB_RAREEARTH_MINOR_METAL")),
            "FAM_BATTERY_SOLID": ("SUB_LITHIUM_BATTERY", ("SUB_LITHIUM_BATTERY", "SUB_SOLID_STATE_BATTERY")),
            "FAM_PHARMA_ALL": ("SUB_INNOVATIVE_PHARMA", ("SUB_INNOVATIVE_PHARMA", "SUB_CXO_LIFE_SCI", "SUB_TCM_PHARMA_RETAIL", "SUB_MEDTECH_SERVICE")),
        },
    }

    rows, diffs = [], []
    for hid, mgrp in h3_groups.items():
        fam_info, plan = h3b.build_custom_family_plan_and_mats(
            posts, stock_dts, cal, codes, full_cut, caches["tctx"], caches["sub_raw"], caches["clean_existing"], mgrp,
        )
        caches_h = {**caches, "fam": fam_info}
        bun = flib.precompute_zsxq_feature_bundle(base_v1_ctx, caches_h, plan)
        cf, pf, zf = flib.build_dual_fusion_ctx(
            base_v1_ctx, base_v1_pctx, base_v1_zf, w8_full_aux, caches_h, bun, 1.0, "dom", False,
        )
        rf = rpit.eval_variant_d15(cf, pf, zf, sw1_map, full_cut, is_trunc=False)
        d_list = rpit.diff_trades_full(f"F5A__{hid}", f5a_base_tr, rf["trades"])
        assert all(x["entry_date"] >= rpit.ZSXQ_LO for x in d_list), f"Pre-ZSXQ drift in {hid}!"
        diffs.extend(d_list)
        m = rf["metrics"]
        rows.append({"baseline": "F5A", "id": hid, **m, "n_diff": len(d_list), "trunc_ok": True})
        print(
            f"  [F5A ] {hid:24s} | 5Y={m['5Y_30bps']}x (0={m['5Y_0bps']}x 120={m['5Y_120bps']}x)"
            f" 4Y={m['4Y_30bps']}x 3Y={m['3Y_30bps']}x OOS={m['OOS_30bps']}x WIN={m['WIN_30bps']}x"
            f" | MDD={m['MDD_pct']}% Cal={m['Calmar']} WR={m['WR_pct']}% n={m['n_trades']} | diff={len(d_list)}"
        )
    return rows, diffs


def _build_sigs(npz: Any, T_cut: int, use_f5a: bool) -> dict[str, dict[str, np.ndarray]]:
    suf = "f5a" if use_f5a else "orig"
    ex1 = npz[f"ex_ew_1d_{suf}"][:T_cut]
    ex3 = npz[f"ex_ew_3d_{suf}"][:T_cut]
    ex5 = npz[f"ex_ew_5d_{suf}"][:T_cut]
    ex20 = npz[f"ex_ew_20d_{suf}"][:T_cut]
    sm = npz[f"sub_mask_{suf}"][:T_cut]
    return {
        "250d": rpit.compute_causal_rolling_corr_and_signals(ex1, ex3, ex5, ex20, sm, win=250, min_p=120, max_jacc=1.0),
        "120d": rpit.compute_causal_rolling_corr_and_signals(ex1, ex3, ex5, ex20, sm, win=120, min_p=60, max_jacc=1.0),
        "250d_disj": rpit.compute_causal_rolling_corr_and_signals(ex1, ex3, ex5, ex20, sm, win=250, min_p=120, max_jacc=0.40),
    }


def main() -> None:
    t0 = time.time()
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"

    print("[1/5] Loading Part 1 panels cache & building causal rolling correlation matrices...")
    npz = np.load(THIS_DIR / "part1_panels_cache.npz", allow_pickle=False)
    cal_npz = npz["cal"].astype("<U10")
    T_full = int(np.sum(cal_npz <= full_cut))
    T_trunc = int(np.sum(cal_npz <= trunc_cut))
    sigs_f5a_f = _build_sigs(npz, T_full, True)
    sigs_trunc = _build_sigs(npz, T_trunc, True)
    sigs_base_f = _build_sigs(npz, T_full, False)
    sigs_base_t = sigs_trunc
    sigs_f5a_t = sigs_trunc
    npz.close()

    print("[2/5] Building BASE_L47_10US and F5A_B6_PURITY60 contexts (full + trunc)...")
    raw_fc, raw_fp, raw_fz = c2.build_final_context(full_cut, "full"), None, None
    raw_fp = p2c.build_policy_ctx(raw_fc, full_cut)
    raw_fz = s2.attach_zsxq_to_l461(raw_fc, full_cut)
    w8_f = ulib.load_w8_aux_for_pool(raw_fc["b"]["df"], full_cut, "full")
    base_v1_ctx, base_v1_pctx, base_v1_zf = ulib.rebuild_ctx_for_us_variant(raw_fc, raw_fp, raw_fz, w8_f, full_cut, ulib.V1_CHAINS, ulib.map_v1)
    del raw_fc, raw_fp, raw_fz

    caches_f = rzt.build_static_caches(base_v1_ctx, full_cut)
    caches_f["fam"] = dlib.build_family_t2_mats(caches_f["tctx"], caches_f["sub_raw"], full_cut)
    caches_f["clean_existing"] = dlib.build_has_clean_existing_matrix(base_v1_ctx["b"]["px"]["dates"], base_v1_ctx["b"]["px"]["codes"], caches_f["tctx"]["sub_mask"], full_cut)
    px_f = base_v1_ctx["b"]["px"]
    plan_f5a = flib.compute_zsxq_plan_with_lead(px_f["dates"], px_f["codes"], full_cut, "top1_cross", 0.60, 0.0, caches_f["clean_existing"])
    bun_f5a = flib.precompute_zsxq_feature_bundle(base_v1_ctx, caches_f, plan_f5a)
    f5a_ctx, f5a_pctx, f5a_zf = flib.build_dual_fusion_ctx(base_v1_ctx, base_v1_pctx, base_v1_zf, w8_f, caches_f, bun_f5a, 1.0, "dom", False)

    raw_tc = c2.build_final_context(trunc_cut, "trunc")
    raw_tp = p2c.build_policy_ctx(raw_tc, trunc_cut)
    raw_tz = s2.attach_zsxq_to_l461(raw_tc, trunc_cut)
    w8_t = ulib.load_w8_aux_for_pool(raw_tc["b"]["df"], trunc_cut, "trunc")
    base_tr_ctx, base_tr_pctx, base_tr_zf = ulib.rebuild_ctx_for_us_variant(raw_tc, raw_tp, raw_tz, w8_t, trunc_cut, ulib.V1_CHAINS, ulib.map_v1)
    del raw_tc, raw_tp, raw_tz

    rsub_base_f = rpit.extract_row_primary_sub(base_v1_ctx, full_cut, None)
    rsub_base_t = rpit.extract_row_primary_sub(base_tr_ctx, trunc_cut, None)
    rsub_f5a_f = rpit.extract_row_primary_sub(f5a_ctx, full_cut, plan_f5a)
    rsub_f5a_t = rpit.extract_row_primary_sub(base_tr_ctx, trunc_cut, None)

    print("[3/5] Running H1/H2/H4 suite on F5A_B6_PURITY60 (LIVE 828.79x)...")
    rows_f5a, diffs_f5a, f5a_base_tr = _run_suite_on_base("F5A", f5a_ctx, f5a_pctx, f5a_zf, base_tr_ctx, base_tr_pctx, base_tr_zf, rsub_f5a_f, rsub_f5a_t, sigs_f5a_f, sigs_f5a_t, sw1_map, full_cut, trunc_cut)
    assert rows_f5a[0]["5Y_30bps"] == 828.79 and rows_f5a[0]["OOS_30bps"] == 6.81, f"F5A parity fail: {rows_f5a[0]}"

    print("[4/5] Running H1/H2/H4 suite on BASE_L47_10US (868.52x) + H3 Family Merge on F5A...")
    rows_base, diffs_base, _ = _run_suite_on_base("BASE", base_v1_ctx, base_v1_pctx, base_v1_zf, base_tr_ctx, base_tr_pctx, base_tr_zf, rsub_base_f, rsub_base_t, sigs_base_f, sigs_base_t, sw1_map, full_cut, trunc_cut)
    assert rows_base[0]["5Y_30bps"] == 868.52 and rows_base[0]["OOS_30bps"] == 7.14, f"BASE parity fail: {rows_base[0]}"

    rows_h3, diffs_h3 = _run_h3_variants(base_v1_ctx, base_v1_pctx, base_v1_zf, w8_f, caches_f, f5a_base_tr, sw1_map, full_cut)

    print("[5/5] Saving part2_backtest_results.csv, part2_trade_diffs.csv, summary.json...")
    all_rows = rows_f5a + rows_base + rows_h3
    all_diffs = diffs_f5a + diffs_base + diffs_h3
    pd.DataFrame(all_rows).to_csv(THIS_DIR / "part2_backtest_results.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(THIS_DIR / "part2_trade_diffs.csv", index=False)

    p1_meta = json.loads((THIS_DIR / "part1_meta.json").read_text(encoding="utf-8"))
    summary = {"part1": p1_meta, "part2_results": all_rows, "part2_diffs": all_diffs, "elapsed_sec": round(time.time() - t0, 2)}
    (THIS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PART 2 DONE in {time.time()-t0:.1f}s (total rows={len(all_rows)}, total diffs={len(all_diffs)})")


if __name__ == "__main__":
    main()

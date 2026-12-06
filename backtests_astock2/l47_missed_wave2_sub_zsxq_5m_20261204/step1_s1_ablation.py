#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_s1_ablation.py — S1: Deep Leave-One-Out Ablation of L4.6.1 + L4.5 + L4.1 + Slim Combos."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from l47_common import (
    B1_SPEC, E0_EXIT, FROZEN_FINAL_SPECS, IS_LO, VLT_HI, VLT_LO,
    apply_l47_scheme, build_pf_specs, build_queue_fast, eval_variant_metrics,
    perturb_final_spec, run_l47_sim, score_l41_ablate, slice_d15_metrics,
)


def build_s1_loo_specs() -> dict[str, dict[str, Any]]:
    """Define ~49 single-factor Leave-One-Out ablations across L4.6.1, L4.5, L4.1 & Execution."""
    specs: dict[str, dict[str, Any]] = {}

    def _add(vid: str, grp: str, label: str, abl: dict[str, Any] | None = None, **kw: Any) -> None:
        specs[vid] = {
            "group": grp, "label": label, "abl": abl or {},
            "min_gap": kw.get("min_gap", -2.0), "max_gap": kw.get("max_gap", 4.5),
            "cooldown": kw.get("cooldown", 1), "exit_cfg": kw.get("exit_cfg", None),
            "tie_mode": kw.get("tie_mode", "default"),
        }

    _add("L461_BASE", "BASE", "L4.6.1 (T10_Lean4_Spread + PF7b)")
    # 5 New L4.6.1 modules
    _add("S1_M_drop_W2C", "L461_MOD", "Drop W2C 60d Wave-2 laggard pen", {"drop_w2c": True})
    _add("S1_M_drop_W4A_Spread", "L461_MOD", "Drop W4A fine theme spread", {"drop_w4a": True})
    _add("S1_M_drop_W5B", "L461_MOD", "Drop W5B US rebound overseas chain", {"drop_w5b": True})
    _add("S1_M_drop_W5C", "L461_MOD", "Drop W5C SG t4 blink floor", {"drop_w5c": True})
    _add("S1_M_drop_PF7b", "L461_MOD", "Drop PF7b PM0 counterattack gate (L4.6)", {"drop_pf7b": True})
    # L4.5 core rules
    _add("S1_L45_drop_M1", "L45", "Drop L4.5 M1 POL mainline gate", {"drop_l45_m1": True})
    _add("S1_L45_drop_A1c_All", "L45", "Drop L4.5 A1c 09:25 top20% (a1c=0)", {"drop_l45_a1c_all": True})
    _add("S1_L45_drop_A1c_Equal", "L45", "Drop L4.5 A1c split (a1c=1 all)", {"drop_l45_a1c_equal": True})
    _add("S1_L45_drop_A1c_wop", "L45", "Drop A1c open_ret weight (w_op=0)", {"drop_a1c_wop": True})
    _add("S1_L45_drop_A1c_wzt", "L45", "Drop A1c open_zt weight (w_zt=0)", {"drop_a1c_wzt": True})
    _add("S1_L45_drop_A1c_wt4", "L45", "Drop A1c prev_t4 weight (w_t4=0)", {"drop_a1c_wt4": True})
    _add("S1_L45_drop_ROT_Dead", "L45", "Drop L4.5 ROT_AvoidDead amp/beta filter", {"drop_l45_rot_dead": True})
    _add("S1_L45_drop_AllTiers", "L45", "Drop all L4.5 tiers (tier=0)", {"drop_l45_all_tiers": True})
    # L4.1 branches & offsets
    _add("S1_BR_drop_POL", "L41_BR", "Drop POL branch", {"drop_pol": True})
    _add("S1_BR_drop_US", "L41_BR", "Drop US branch (excl W5B)", {"drop_us": True})
    _add("S1_BR_drop_SG", "L41_BR", "Drop SG branch", {"drop_sg": True})
    _add("S1_BR_drop_PB", "L41_BR", "Drop PB branch", {"drop_pb": True})
    _add("S1_BR_drop_ROT", "L41_BR", "Drop ROT branch", {"drop_rot": True})
    _add("S1_OFF_zero_POL", "L41_OFF", "Zero POL offset (-22 -> 0)", {"zero_pol_off": True})
    _add("S1_OFF_zero_US", "L41_OFF", "Zero US offset (-10 -> 0)", {"zero_us_off": True})
    _add("S1_OFF_zero_PB", "L41_OFF", "Zero PB offset (-12 -> 0)", {"zero_pb_off": True})
    _add("S1_OFF_zero_ROT", "L41_OFF", "Zero ROT offset (-3 -> 0)", {"zero_rot_off": True})
    # L4.1 resonance & tie-breaker
    _add("S1_RES_drop_All", "L41_RES", "Drop all 4D resonance bonus", {"drop_res_all": True})
    _add("S1_RES_drop_dim1", "L41_RES", "Drop dim1 (multi-branch >=86)", {"drop_dim1": True})
    _add("S1_RES_drop_dim2", "L41_RES", "Drop dim2 (t4>=58 | sw_r20>=0.8)", {"drop_dim2": True})
    _add("S1_RES_drop_dim3", "L41_RES", "Drop dim3 (b180>=0.92 | SG | PB)", {"drop_dim3": True})
    _add("S1_RES_drop_dim4", "L41_RES", "Drop dim4 (low lasa + inst/fyl)", {"drop_dim4": True})
    _add("S1_TIE_drop_rt20", "L41_TIE", "Drop -0.05*rt20 from tie-breaker (b180 only)", tie_mode="b180_only")
    _add("S1_TIE_drop_All", "L41_TIE", "Drop tie-breaker completely (0)", tie_mode="zero")
    # L4.1 atomic subfactors
    _add("S1_SUB_drop_Demine_All", "L41_SUB", "Drop all demine penalties", {"drop_demine_all": True})
    _add("S1_SUB_drop_Demine_Lasa", "L41_SUB", "Drop lasa/lasa5 penalties in demine", {"drop_demine_lasa": True})
    _add("S1_SUB_drop_Demine_ClxBrk", "L41_SUB", "Drop climax/brk/pol_crack in demine", {"drop_demine_clx": True})
    _add("S1_SUB_drop_InstBonus", "L41_SUB", "Drop LHB inst_bonus across all branches", {"drop_inst_bonus": True})
    _add("S1_SUB_drop_is20", "L41_SUB", "Drop +10/+15/+16 20cm bonus", {"drop_is20": True})
    _add("S1_SUB_drop_ROT_FundYoY", "L41_SUB", "Drop fund_yoy_log in ROT & dim4", {"drop_rot_fyl": True})
    _add("S1_SUB_drop_ROT_EwDD20", "L41_SUB", "Drop ew_dd20 in ROT", {"drop_rot_ewdd": True})
    _add("S1_SUB_drop_ROT_RegDual", "L41_SUB", "Drop reg_dual gate on ROT", {"drop_rot_reg": True})
    _add("S1_SUB_drop_ROT_SW2", "L41_SUB", "Drop sw_r20 & sw2_dd120 in ROT", {"drop_rot_sw2": True})
    _add("S1_SUB_drop_ROT_Overheat", "L41_SUB", "Drop ROT r60/rt20 negative tail", {"drop_rot_overheat": True})
    _add("S1_SUB_drop_Wave_T4", "L41_SUB", "Drop T4 term in SG & PB", {"drop_wave_t4": True})
    _add("S1_SUB_drop_Wave_ExtZT", "L41_SUB", "Drop ext_zt term in SG & PB", {"drop_wave_extzt": True})
    _add("S1_SUB_drop_SG_MktZT20", "L41_SUB", "Drop mkt_zt20 term in SG", {"drop_sg_mktzt20": True})
    _add("S1_SUB_drop_SG_Overheat", "L41_SUB", "Drop SG dma60/rturn negative tail", {"drop_sg_overheat": True})
    _add("S1_SUB_drop_POL_FcTerm", "L41_SUB", "Drop fund_cnt pwl in POL", {"drop_pol_fc": True})
    # Execution & exit bounds
    _add("S1_EX_drop_GapLower", "EXEC", "Drop -2.0% open gap lower bound", min_gap=-99.0, max_gap=4.5)
    _add("S1_EX_drop_GapUpper", "EXEC", "Drop +4.5% open gap upper bound", min_gap=-2.0, max_gap=99.0)
    _add("S1_EX_widen_Gap_3_6", "EXEC", "Widen open gap sweet spot [-3%, +6%]", min_gap=-3.0, max_gap=6.0)
    _add("S1_EX_cooldown_0d", "EXEC", "Cooldown 0d (allow same-day 09:25 swap)", cooldown=0)
    _add("S1_EX_cooldown_2d", "EXEC", "Cooldown 2d (wait 1 idle day after exit)", cooldown=2)
    _add("S1_EX_drop_MA5Harvest", "EXEC", "Drop MA5_HARVEST 20%/9% trail", exit_cfg={**E0_EXIT, "ma5_harv": False})
    _add("S1_EX_drop_ZTRide", "EXEC", "Drop ZT-Ride 3d extension", exit_cfg={**E0_EXIT, "zt_ext_max": 0})
    return specs


L41_ABL_KEYS = frozenset({
    "drop_pol", "drop_us", "drop_sg", "drop_pb", "drop_rot",
    "zero_pol_off", "zero_us_off", "zero_pb_off", "zero_rot_off",
    "drop_res_all", "drop_dim1", "drop_dim2", "drop_dim3", "drop_dim4",
    "drop_demine_all", "drop_demine_lasa", "drop_demine_clx",
    "drop_inst_bonus", "drop_is20", "drop_rot_fyl", "drop_rot_ewdd",
    "drop_rot_reg", "drop_rot_sw2", "drop_rot_overheat",
    "drop_wave_t4", "drop_wave_extzt", "drop_sg_mktzt20", "drop_sg_overheat", "drop_pol_fc",
})


def _tie_arr(sub: dict[str, Any], tie_mode: str) -> np.ndarray | None:
    if tie_mode == "b180_only":
        return sub["b180"]
    if tie_mode == "zero":
        return np.zeros(sub["n"], dtype=np.float64)
    return None


def eval_specs_with_mc50(
    ctx: dict[str, Any], pctx: dict[str, Any], sub: dict[str, Any],
    qs: dict[str, Any], worlds: list[dict[str, Any]],
    specs: dict[str, dict[str, Any]], base_id: str = "L461_BASE",
) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[float]]]]:
    """Evaluate nominal full-5Y metrics + paired CRN MC50 for a dict of S1 specs."""
    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_base = build_pf_specs()["PF7b_PM0_CounterGate"]
    b = ctx["b"]

    rows: list[dict[str, Any]] = []
    for vid, vsp in specs.items():
        abl = vsp["abl"]
        if any(k in abl for k in L41_ABL_KEYS):
            sc0, hd0, br0, rc0, tr0 = score_l41_ablate(sub, B1_SPEC, None, abl)
        else:
            sc0, hd0, br0, rc0, tr0 = b["sc0"], b["hd0"], b["br0"], b["rc0"], b["tr0"]
        sc, tier, tk, br, hd = apply_l47_scheme(ctx, pctx, sp_champ, pf_base, sc0, br0, rc0, tr0, hd0, abl)
        qd = build_queue_fast(qs, sc, tier, br, hd, rc0, 95.0, _tie_arr(sub, vsp["tie_mode"]), top_k=tk)
        m = eval_variant_metrics(ctx, qd, None, vsp["exit_cfg"], vsp["min_gap"], vsp["max_gap"], vsp["cooldown"], 95.0)
        rows.append({
            "section": "S1_ABLATION", "variant_id": vid, "group": vsp["group"], "label": vsp["label"],
            **{k: v for k, v in m.items() if k not in ("trades", "r30")},
            "mc50_full_med": np.nan, "mc50_vlt_med": np.nan, "mc50_worst_mdd": np.nan,
            "mc50_beat_l461_pct": np.nan, "mc50_vlt_beat_l461_pct": np.nan,
        })

    # Precompute custom A1c b_rk only if requested in specs
    need_a1c_var = any(
        any(v["abl"].get(k) for k in ("drop_a1c_wop", "drop_a1c_wzt", "drop_a1c_wt4"))
        for v in specs.values()
    )
    a1c_cache: list[dict[str, np.ndarray]] = []
    if need_a1c_var:
        from l44_common import compute_best_comp_rk
        for w_item in worlds:
            pm = w_item["world"]["param_mults"]
            a1c_cache.append({
                "drop_a1c_wop": compute_best_comp_rk(b["ctx44"], b["rf"], 0.0, 0.30 * pm["w_zt"], 0.30 * pm["w_t4"]),
                "drop_a1c_wzt": compute_best_comp_rk(b["ctx44"], b["rf"], 0.40 * pm["w_op"], 0.0, 0.30 * pm["w_t4"]),
                "drop_a1c_wt4": compute_best_comp_rk(b["ctx44"], b["rf"], 0.40 * pm["w_op"], 0.30 * pm["w_zt"], 0.0),
            })

    mc_store: dict[str, dict[str, list[float]]] = {vid: {"full": [], "vlt": [], "mdd": []} for vid in specs}
    t_mc = time.time()
    for it, w_item in enumerate(worlds):
        world = w_item["world"]
        sp_m, ex_m = perturb_final_spec(sp_champ, world)
        pf_m = dict(pf_base)
        for k, mlt in w_item["pf_mults"].items():
            if k in pf_m:
                pf_m[k] = float(pf_m[k]) * mlt
        kd_mask = w_item["kd_mask"]
        thm = w_item["thm"]
        l41_cache: dict[tuple[tuple[str, Any], ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        for vid, vsp in specs.items():
            abl = vsp["abl"]
            l41_items = tuple(sorted((k, v) for k, v in abl.items() if k in L41_ABL_KEYS and v))
            if not l41_items:
                scm_bd, hdm_b, brm_b, rcm_b, trm_b = w_item["scm_bd"], w_item["hdm_b"], w_item["brm_b"], w_item["rcm_b"], w_item["trm_b"]
            else:
                if l41_items not in l41_cache:
                    sc_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_ablate(sub, B1_SPEC, world["mc_w"], abl)
                    l41_cache[l41_items] = (np.where(kd_mask, sc_b, -1e9), hdm_b, brm_b, rcm_b, trm_b)
                scm_bd, hdm_b, brm_b, rcm_b, trm_b = l41_cache[l41_items]

            brk_p = w_item["b_rk"]
            if need_a1c_var:
                for ak in ("drop_a1c_wop", "drop_a1c_wzt", "drop_a1c_wt4"):
                    if abl.get(ak):
                        brk_p = a1c_cache[it][ak]
                        break

            sc, tier, tk, br, hd = apply_l47_scheme(ctx, pctx, sp_m, pf_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b, abl, b_rk_pre=brk_p)
            qm = build_queue_fast(qs, sc, tier, br, hd, rcm_b, thm, _tie_arr(sub, vsp["tie_mode"]), top_k=tk)

            ec_m = ex_m
            if vsp["exit_cfg"] is not None:
                ec_m = {**ex_m, **{k: v for k, v in vsp["exit_cfg"].items() if k not in ("harv_pk", "harv_dd")}}
            mg_lo = vsp["min_gap"]
            mg_hi = vsp["max_gap"] if vsp["max_gap"] > 50.0 else vsp["max_gap"] * world["g_sc"]
            rm = run_l47_sim(ctx, qm, IS_LO, VLT_HI, 30.0, thm, True, mg_lo, mg_hi, None, ec_m, vsp["cooldown"], False)
            mf_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True)
            mv_m = slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[vid]["full"].append(mf_m["mult"])
            mc_store[vid]["vlt"].append(mv_m["mult"])
            mc_store[vid]["mdd"].append(mf_m["mdd_pct"])
        if (it + 1) % 10 == 0:
            print(f"  S1 MC{len(worlds)} progress: {it+1}/{len(worlds)} ({time.time()-t_mc:.1f}s)")

    b_af = np.array(mc_store[base_id]["full"])
    b_av = np.array(mc_store[base_id]["vlt"])
    for row in rows:
        vid = row["variant_id"]
        af, av, am = np.array(mc_store[vid]["full"]), np.array(mc_store[vid]["vlt"]), np.array(mc_store[vid]["mdd"])
        row["mc50_full_med"] = round(float(np.median(af)), 2)
        row["mc50_vlt_med"] = round(float(np.median(av)), 2)
        row["mc50_worst_mdd"] = round(float(np.min(am)), 2)
        row["mc50_beat_l461_pct"] = round(float((af > b_af).mean() * 100.0), 1)
        row["mc50_vlt_beat_l461_pct"] = round(float((av > b_av).mean() * 100.0), 1)
    return rows, mc_store


def build_slim_combos(loo_rows: list[dict[str, Any]], loo_specs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Identify deletions that simultaneously beat L4.6.1 on 5Y, VAULT, and MC50, and form multi-drop combos."""
    base = next(r for r in loo_rows if r["variant_id"] == "L461_BASE")
    winners = []
    near_parity = []
    for r in loo_rows:
        vid = r["variant_id"]
        if vid == "L461_BASE" or v_invalid(vid):
            continue
        if (
            r["full_30_mult"] > base["full_30_mult"]
            and r["vlt_30_mult"] >= base["vlt_30_mult"]
            and r["mc50_full_med"] > base["mc50_full_med"]
            and r["mc50_beat_l461_pct"] >= 50.0
        ):
            winners.append(r)
        elif (
            r["full_30_mult"] >= base["full_30_mult"] * 0.99
            and r["vlt_30_mult"] >= base["vlt_30_mult"] * 0.99
            and r["mc50_full_med"] >= base["mc50_full_med"]
            and r["mc50_beat_l461_pct"] >= 50.0
        ):
            near_parity.append(r)

    winners.sort(key=lambda x: (x["mc50_beat_l461_pct"], x["full_30_mult"]), reverse=True)
    near_parity.sort(key=lambda x: (x["mc50_beat_l461_pct"], x["full_30_mult"]), reverse=True)
    combos: dict[str, dict[str, Any]] = {"L461_BASE": loo_specs["L461_BASE"]}

    def _merge_specs(cid: str, label: str, items: list[dict[str, Any]]) -> None:
        abl: dict[str, Any] = {}
        min_gap, max_gap, cooldown, tie_mode = -2.0, 4.5, 1, "default"
        exit_cfg = None
        for r in items:
            sp = loo_specs[r["variant_id"]]
            abl.update(sp["abl"])
            if sp["min_gap"] != -2.0:
                min_gap = sp["min_gap"]
            if sp["max_gap"] != 4.5:
                max_gap = sp["max_gap"]
            if sp["cooldown"] != 1:
                cooldown = sp["cooldown"]
            if sp["tie_mode"] != "default":
                tie_mode = sp["tie_mode"]
            if sp["exit_cfg"] is not None:
                exit_cfg = sp["exit_cfg"]
        combos[cid] = {
            "group": "S1_SLIM_COMBO", "label": label, "abl": abl,
            "min_gap": min_gap, "max_gap": max_gap, "cooldown": cooldown,
            "exit_cfg": exit_cfg, "tie_mode": tie_mode,
        }

    # Factor-only winners (excluding execution bounds)
    fac_win = [r for r in winners if r["group"] != "EXEC"]
    if len(fac_win) >= 2:
        _merge_specs("Slim_Factor_Top2", f"Drop top2 beneficial factors ({fac_win[0]['variant_id']}+{fac_win[1]['variant_id']})", fac_win[:2])
        _merge_specs("Slim_Factor_AllWin", f"Drop all {len(fac_win)} beneficial factors", fac_win)
    if len(fac_win) >= 3:
        _merge_specs("Slim_Factor_Top3", f"Drop top3 beneficial factors", fac_win[:3])
    all_win_plus_near = fac_win + [r for r in near_parity if r["group"] != "EXEC"]
    if len(all_win_plus_near) >= 2 and len(all_win_plus_near) != len(fac_win):
        _merge_specs("Slim_Factor_WinPlusParity", f"Drop {len(all_win_plus_near)} win+parity factors", all_win_plus_near)
    if len(winners) >= 2 and len(winners) != len(fac_win):
        _merge_specs("Slim_AllWin_IncExec", f"Drop all {len(winners)} winners incl exec", winners)

    # Explicitly test dead-zero redundancy drops and A1c_wt4 simplification discovered in Phase 1
    combos["Slim_DeadZero_4"] = {
        "group": "S1_SLIM_COMBO", "label": "Drop 4 zero-impact terms (dim1+tie_ortho+demine_lasa+rot_overheat)",
        "abl": {"drop_dim1": True, "drop_demine_lasa": True, "drop_rot_overheat": True},
        "min_gap": -2.0, "max_gap": 4.5, "cooldown": 1, "exit_cfg": None, "tie_mode": "zero",
    }
    combos["Slim_NoA1cT4"] = {
        "group": "S1_SLIM_COMBO", "label": "Drop prev_t4 inside A1c (09:25 op+zt only)",
        "abl": {"drop_a1c_wt4": True},
        "min_gap": -2.0, "max_gap": 4.5, "cooldown": 1, "exit_cfg": None, "tie_mode": "default",
    }
    combos["Slim_NoA1cT4_DeadZero4"] = {
        "group": "S1_SLIM_COMBO", "label": "Drop A1c_wt4 + 4 zero-impact terms (5-term slim)",
        "abl": {"drop_a1c_wt4": True, "drop_dim1": True, "drop_demine_lasa": True, "drop_rot_overheat": True},
        "min_gap": -2.0, "max_gap": 4.5, "cooldown": 1, "exit_cfg": None, "tie_mode": "zero",
    }
    combos["Slim_NoA1cT4_NoGapUpper"] = {
        "group": "S1_SLIM_COMBO", "label": "Drop A1c_wt4 + drop +4.5% open gap upper cap",
        "abl": {"drop_a1c_wt4": True},
        "min_gap": -2.0, "max_gap": 99.0, "cooldown": 1, "exit_cfg": None, "tie_mode": "default",
    }
    combos["Slim_NoA1cT4_NoW2C"] = {
        "group": "S1_SLIM_COMBO", "label": "Drop A1c_wt4 + drop W2C",
        "abl": {"drop_a1c_wt4": True, "drop_w2c": True},
        "min_gap": -2.0, "max_gap": 4.5, "cooldown": 1, "exit_cfg": None, "tie_mode": "default",
    }
    return combos


def v_invalid(vid: str) -> bool:
    # Cooldown 0d violates T0 zero same-day 09:25 swap rule; dropping entire branch is diagnostic only
    return vid in ("S1_EX_cooldown_0d", "S1_BR_drop_POL", "S1_BR_drop_SG", "S1_BR_drop_PB", "S1_BR_drop_ROT", "S1_BR_drop_US")


def run_s1_suite(
    ctx: dict[str, Any], pctx: dict[str, Any], sub: dict[str, Any],
    qs: dict[str, Any], worlds: list[dict[str, Any]],
) -> dict[str, Any]:
    t0 = time.time()
    loo_specs = build_s1_loo_specs()
    print(f"\n=== [S1: {len(loo_specs)} Single-Factor LOO Ablations on L4.6.1 + MC{len(worlds)}] ===")
    loo_rows, loo_mc = eval_specs_with_mc50(ctx, pctx, sub, qs, worlds, loo_specs, "L461_BASE")
    base = next(r for r in loo_rows if r["variant_id"] == "L461_BASE")
    for r in loo_rows:
        mark = "*" if (r["full_30_mult"] > base["full_30_mult"] and r["vlt_30_mult"] >= base["vlt_30_mult"] and r["mc50_beat_l461_pct"] >= 50.0) else " "
        print(
            f" {mark} {r['variant_id']:26s} | 5Y={r['full_30_mult']:6.2f}x (120b={r['full_120_mult']:6.2f}x Ex3={r['full_ex3']:6.2f}x MDD={r['full_mdd_pct']:5.1f}% Cal={r['full_calmar']:4.2f})"
            f" | IS={r['is_30_mult']:5.2f}x VAL={r['val_30_mult']:4.2f}x VLT={r['vlt_30_mult']:4.2f}x"
            f" | MC50={r['mc50_full_med']:6.2f}x Beat={r['mc50_beat_l461_pct']:5.1f}% VLT_MC={r['mc50_vlt_med']:4.2f}x({r['mc50_vlt_beat_l461_pct']:4.1f}%)"
        )

    slim_specs = build_slim_combos(loo_rows, loo_specs)
    slim_rows: list[dict[str, Any]] = []
    if len(slim_specs) > 1:
        print(f"\n=== [S1 Phase 2: {len(slim_specs)-1} Multi-Factor Slim Combinations + MC{len(worlds)}] ===")
        sr, _ = eval_specs_with_mc50(ctx, pctx, sub, qs, worlds, slim_specs, "L461_BASE")
        slim_rows = [r for r in sr if r["variant_id"] != "L461_BASE"]
        for r in slim_rows:
            print(
                f"  {r['variant_id']:26s} | 5Y={r['full_30_mult']:6.2f}x (120b={r['full_120_mult']:6.2f}x Ex3={r['full_ex3']:6.2f}x MDD={r['full_mdd_pct']:5.1f}% Cal={r['full_calmar']:4.2f})"
                f" | IS={r['is_30_mult']:5.2f}x VAL={r['val_30_mult']:4.2f}x VLT={r['vlt_30_mult']:4.2f}x"
                f" | MC50={r['mc50_full_med']:6.2f}x Beat={r['mc50_beat_l461_pct']:5.1f}% VLT_MC={r['mc50_vlt_med']:4.2f}x({r['mc50_vlt_beat_l461_pct']:4.1f}%)"
            )
    else:
        print("\n=== [S1 Phase 2: No LOO deletions strictly beat L4.6.1 across 5Y+VAULT+MC50; checking top parity simplifications] ===")

    return {
        "rows": loo_rows + slim_rows,
        "slim_specs": {k: v for k, v in slim_specs.items() if k != "L461_BASE"},
        "base_mc": loo_mc["L461_BASE"],
        "elapsed_sec": round(time.time() - t0, 1),
    }

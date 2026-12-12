#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_partA_gate5.py — Track 3 Part A: Gate 5 Full-Portfolio S4.5 (+F061) Forward-Mirror Audit."""
from __future__ import annotations

import json
import os
import sys
import time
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
LINE23_DIR = ROOT / "sim-portfolio/backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
for _p in (HERE, LINE23_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _pit_tags import build_sfc_pit_master, query_pit_tags_for_pairs  # noqa: E402
from _atomic_common import RULES_JSON, calc_120bps_daily_nav  # noqa: E402
from _atomic_joint_engine import assemble_with_hooks, init_s45_context  # noqa: E402
from step2_line2_injection import _l1_mod, _l2_mod, _l4_mod, _merge_hooks, _s12_mod, _s23_mod, _s34_mod, _s45_mod, _sh_mod  # noqa: E402
from step4_anti_overfit_audit import _l4_k1_hook, _strict_code_luck  # noqa: E402

import _fm_daybyday_engine as fe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402

SD_L4 = 6.324420882616706
SD_L2 = 5.979453827899261
SD_L1 = 6.102494720850167


def attach_tags_to_ctx_pit(ctx: dict[str, Any], sfc_df: pd.DataFrame, maps: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Attach strictly PIT (sig_date < buy_date) tags onto all 9 aligned ctx['pit'] tables."""
    ptags: dict[str, pd.DataFrame] = {}
    for k, pdf in ctx["pit"].items():
        tg = query_pit_tags_for_pairs(pdf, sfc_df, maps, sig_col="sig_date", code_col="code6")
        ptags[k] = pd.concat([pdf.reset_index(drop=True), tg.reset_index(drop=True)], axis=1)
    return ptags


def _ten_cm_hooks(delta_fn: Any = None, mask_fn: Any = None, legs: tuple[str, ...] = ("12", "23", "34", "45")) -> dict[str, Any]:
    """Build combined hooks across selected 10cm legs (with F061 always enforced on L4)."""
    hd: dict[str, Any] = {}
    if "12" in legs:
        hd.update(_s12_mod(delta_fn, mask_fn))
    if "23" in legs:
        hd.update(_s23_mod(delta_fn, mask_fn))
    if "34" in legs:
        hd.update(_s34_mod(delta_fn, mask_fn))
    if "45" in legs:
        hd.update(_s45_mod(delta_fn, mask_fn))
    return hd


def _l4_f061_hook(delta_fn: Any = None, mask_fn: Any = None, zt60_drop_cond: Any = None) -> dict[str, Any]:
    """L4 hook preserving F061 (t1_margin_elig == 1) plus optional score delta, mask, or zt60 drop."""
    def _hook(df: pd.DataFrame, psub: pd.DataFrame, is_live: bool, km: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sc2 = sc.copy()
        if zt60_drop_cond is not None:
            drop_m = zt60_drop_cond(psub)
            sc2 = sc2 - np.where(drop_m, df["f_zt60"].to_numpy(float) / SD_L4 * 10.0, 0.0)
        if delta_fn is not None:
            sc2 = sc2 + delta_fn(psub)
        km2 = (
            (sc2 >= 70.0)
            & (df["open_ret"].to_numpy(float) >= -0.10 - 1e-9)
            & (df["open_ret"].to_numpy(float) <= -0.03 + 1e-9)
            & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
            & (df["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3)
            & (~df["is_ov_veto"].fillna(False).to_numpy(bool))
            & (psub["t1_margin_elig"].to_numpy(float) > 0.5)
        )
        if mask_fn is not None:
            km2 &= mask_fn(psub)
        return km2, sc2
    return {"l4": _hook}


def _l2_zt60_hook(delta_fn: Any = None, mask_fn: Any = None, zt60_drop_cond: Any = None) -> dict[str, Any]:
    def _hook(df: pd.DataFrame, psub: pd.DataFrame, is_live: bool, km: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sc_pre = df["score_pre_c2"].to_numpy(float).copy()
        rk_new = np.where(df["amt_rk"] == 1, 1.0, np.where(df["amt_rk"] == 2, 0.6, 0.3))
        old_rk = df["rk_wt"].to_numpy(float)
        pz = df["p_zt_cnt"].to_numpy(float)
        d_core = 3.0 * np.interp(pz, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new - old_rk)
        sc_pre += d_core / SD_L2 * 10.0
        if zt60_drop_cond is not None:
            drop_m = zt60_drop_cond(psub)
            zt_v = 2.5 * 0.6 * np.interp(df["zt60"].to_numpy(float), [0.0, 1.0, 3.0], [0.0, 0.4, 1.0])
            sc_pre -= np.where(drop_m, zt_v / SD_L2 * 10.0, 0.0)
        if delta_fn is not None:
            sc_pre += delta_fn(psub)
        fs = df["fund_same_chg"].fillna(0.0).to_numpy(float)
        c2_ok = (df["l2_c2_ok"].to_numpy(bool) if (not is_live) else (fs < 8.0))
        km2 = (sc_pre >= 70.0) & c2_ok
        if mask_fn is not None:
            km2 &= mask_fn(psub)
        c2_el = df["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
        sc_out = np.where((sc_pre >= 70.0) & c2_el, np.maximum(70.01, sc_pre - 5.0), sc_pre)
        return km2, sc_out
    return {"l2": _hook}


def _l1_zt60_hook(delta_fn: Any = None, mask_fn: Any = None, zt60_drop_cond: Any = None, zt60_neutral: bool = False) -> dict[str, Any]:
    def _hook(df: pd.DataFrame, psub: pd.DataFrame, is_live: bool, km: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sc2 = sc.copy()
        if zt60_drop_cond is not None:
            drop_m = zt60_drop_cond(psub)
            ea = df["elig_a"].fillna(False).to_numpy(bool)
            eb = df["elig_b"].fillna(False).to_numpy(bool)
            sc_a0 = df["sc_a"].to_numpy(float)
            a_zt0 = df["a_zt60"].to_numpy(float)
            new_azt = np.where(drop_m, 0.0 if not zt60_neutral else np.minimum(0.0, a_zt0), a_zt0)
            sc_a1 = np.where(ea, sc_a0 + (new_azt - a_zt0), -12.0)
            bc = df["b_contrib"].to_numpy(float)
            l1_0 = np.where(ea & eb, sc_a0 + 0.35 * np.maximum(0.0, bc), np.where(eb & (~ea), bc, sc_a0))
            l1_1 = np.where(ea & eb, sc_a1 + 0.35 * np.maximum(0.0, bc), np.where(eb & (~ea), bc, sc_a1))
            d_uni = np.where(np.isfinite(l1_1 - l1_0), (l1_1 - l1_0) / SD_L1 * 10.0, 0.0)
            sc2 = sc2 + d_uni
        if delta_fn is not None:
            sc2 = sc2 + delta_fn(psub)
        km2 = np.isfinite(sc2) & (sc2 >= 70.0) & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
        if is_live:
            km2 &= ~df["is_ov_veto"].fillna(False).to_numpy(bool)
        if mask_fn is not None:
            km2 &= mask_fn(psub)
        return km2, sc2
    return {"l1": _hook}


def _eval_against_f061(
    ctx: dict[str, Any], b2_f061: pd.DataFrame, rb2_f061: dict, b3_f061: pd.DataFrame, rb3_f061: dict,
    tag: str, grp: str, hooks: dict[str, Any], collect_diffs: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate variant with F061 always enforced on L4 (unless custom L4 hook overrides)."""
    use_hooks = dict(hooks)
    if "l4" not in use_hooks:
        use_hooks.update(_l4_f061_hook())
    base = ctx["base"]
    rp = base["raw_pit"]
    v2, v3 = assemble_with_hooks(ctx, use_hooks)
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    mis = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2023-12-31")
    m24 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2024-01-01", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m25 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2025-12-31")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")

    m2_120, _ = calc_120bps_daily_nav(r2, "2021-11-16", "2024-12-31")
    m3_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", "2026-12-03")
    y25_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", "2025-12-31")
    oos26_120, _ = calc_120bps_daily_nav(r3, "2026-01-01", "2026-12-03")

    lk2 = jwe._strip_luck_joint(base["assets"], b2_f061, rb2_f061["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], b3_f061, rb3_f061["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
    sc = _strict_code_luck(ctx, v2, v3, {"lk2": lk2, "lk3": lk3, "r2_80x": m2["nav_80x"], "r3_80x": m3["nav_80x"], "oos26_80x": m26["nav_80x"]})

    row = {
        "group": grp, "tag": tag,
        "m2_n": m2["n"], "m2_wr%": m2["wr%"], "m2_plr": m2["plr"], "m2_80x": m2["nav_80x"], "m2_120x": m2_120,
        "m2_ex300x": m2["geo_ex300_x"], "m2_mdd%": m2["mdd%"], "m2_cal": m2["calmar"],
        "m2_stCasc_code": sc["m2_stCasc_code"], "m2_stTop1_code": sc["m2_stTop1_code"],
        "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"], "m2_swap": lk2["swap_n"], "m2_casc": lk2["casc_n"],
        "is21_23_80x": mis["nav_80x"], "y24_80x": m24["nav_80x"], "y25_80x": m25["nav_80x"], "y25_120x": y25_120,
        "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_plr": m3["plr"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120,
        "m3_ex300x": m3["geo_ex300_x"], "m3_mdd%": m3["mdd%"], "m3_cal": m3["calmar"],
        "m3_stCasc_code": sc["m3_stCasc_code"], "m3_stTop1_code": sc["m3_stTop1_code"],
        "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_swap": lk3["swap_n"], "m3_casc": lk3["casc_n"],
        "oos26_n": m26["n"], "oos26_wr%": m26["wr%"], "oos26_plr": m26["plr"],
        "oos26_80x": m26["nav_80x"], "oos26_120x": oos26_120, "oos26_ex300x": m26["geo_ex300_x"],
        "oos26_mdd%": m26["mdd%"], "oos26_stCasc_code": sc["oos26_stCasc_code"], "oos26_stTop1_code": sc["oos26_stTop1_code"],
    }
    diffs: list[dict[str, Any]] = []
    if collect_diffs:
        for ep, lk in [("M2", lk2), ("M3", lk3)]:
            for k in lk["dr_list"]:
                diffs.append({"tag": tag, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["b_keys"][k][0], "ret80%": round(lk["b_keys"][k][1] * 100, 2)})
            for kd, lst in [("SWAP", lk["swaps"]), ("UNLOCK", lk["unlocks"]), ("CASCADE", lk["cascs"])]:
                for k in lst:
                    diffs.append({"tag": tag, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["v_keys"][k][0], "ret80%": round(lk["v_keys"][k][1] * 100, 2)})
    return row, diffs, {"v2": v2, "v3": v3, "r2": r2, "r3": r3, "lk2": lk2, "lk3": lk3}


def _build_parta_cases() -> list[tuple[str, str, dict[str, Any]]]:
    cases: list[tuple[str, str, dict[str, Any]]] = [("00_BASE_S45_F061", "BASE", {})]

    # 1. Penalty / Veto across 10cm (1to2/2to3/3to4/4to5)
    for col, nm in [
        ("pure_consume_old_15_180", "pure_consume_old"),
        ("cmc_old_15_180", "cmc_old"),
        ("all_sw2_old_15_180", "all_sw2_old"),
        ("old_sw2_top_15_60", "old_15_60"),
        ("overhead_trapped_old", "trapped_old"),
    ]:
        for pen in (10.0, 20.0):
            cases.append((
                f"P1_10CM_{nm}_pen{int(pen)}", "10cm_PenVeto",
                _ten_cm_hooks(delta_fn=lambda p, _c=col, _v=pen: np.where(p[_c].to_numpy(bool), -_v, 0.0)),
            ))
        cases.append((
            f"P1_10CM_{nm}_VETO", "10cm_PenVeto",
            _ten_cm_hooks(mask_fn=lambda p, _c=col: (~p[_c].to_numpy(bool))),
        ))

    # Also test s_high + 10cm combined for cmc_old & trapped_old
    for col, nm in [("cmc_old_15_180", "cmc_old"), ("overhead_trapped_old", "trapped_old")]:
        cases.append((
            f"P1_10CM_SH_{nm}_VETO", "10cm_SH_Veto",
            _merge_hooks(
                _ten_cm_hooks(mask_fn=lambda p, _c=col: (~p[_c].to_numpy(bool))),
                _sh_mod(None, lambda p, _c=col: (~p[_c].to_numpy(bool))),
            ),
        ))
        cases.append((
            f"P1_10CM_SH_{nm}_pen10", "10cm_SH_Pen",
            _merge_hooks(
                _ten_cm_hooks(delta_fn=lambda p, _c=col: np.where(p[_c].to_numpy(bool), -10.0, 0.0)),
                _sh_mod(delta_fn=lambda p, _c=col: np.where(p[_c].to_numpy(bool), -10.0, 0.0)),
            ),
        ))

    # 2. Bonus variants
    for b in (5.0, 10.0, 15.0):
        cases.append((
            f"P2_12_34_fresh_active_add{int(b)}", "Bonus_Fresh",
            _ten_cm_hooks(delta_fn=lambda p, _b=b: np.where(p["fresh_in_active_sw2"].to_numpy(bool), _b, 0.0), legs=("12", "23", "34")),
        ))
        cases.append((
            f"P2_12_34_fresh_live_add{int(b)}", "Bonus_Fresh",
            _ten_cm_hooks(delta_fn=lambda p, _b=b: np.where(p["fresh_in_live_sw2"].to_numpy(bool), _b, 0.0), legs=("12", "23", "34")),
        ))
        cases.append((
            f"P2_12_34_fresh_nh60_add{int(b)}", "Bonus_Fresh",
            _ten_cm_hooks(delta_fn=lambda p, _b=b: np.where(p["fresh_in_active_sw2"].to_numpy(bool) & (p["close_to_h60"].fillna(0.0).to_numpy(float) >= 0.995), _b, 0.0), legs=("12", "23", "34")),
        ))
    for b in (5.0, 8.0):
        cases.append((
            f"P2_34_45_techmfg_old_add{int(b)}", "Bonus_TechOld",
            _ten_cm_hooks(delta_fn=lambda p, _b=b: np.where(p["tech_mfg_old_15_180"].to_numpy(bool), _b, 0.0), legs=("34", "45")),
        ))
        cases.append((
            f"P2_ALL10_techmfg_old_add{int(b)}", "Bonus_TechOld",
            _ten_cm_hooks(delta_fn=lambda p, _b=b: np.where(p["tech_mfg_old_15_180"].to_numpy(bool), _b, 0.0), legs=("12", "23", "34", "45")),
        ))

    # 3a. 20cm L4/L2/L1 & s_high penalties / vetoes on cmc_old & overhead_trapped_old
    for col, nm in [
        ("cmc_old_15_180", "cmc_old"),
        ("overhead_trapped_old", "trapped_old"),
        ("overhead_trapped_old_inc20", "trapped_inc20"),
    ]:
        for pen in (5.0, 10.0):
            cases.append((
                f"P3_20CM_{nm}_pen{int(pen)}", "20cm_PenVeto",
                _merge_hooks(
                    _l4_f061_hook(delta_fn=lambda p, _c=col, _v=pen: np.where(p[_c].to_numpy(bool), -_v, 0.0)),
                    _l2_zt60_hook(delta_fn=lambda p, _c=col, _v=pen: np.where(p[_c].to_numpy(bool), -_v, 0.0)),
                    _l1_zt60_hook(delta_fn=lambda p, _c=col, _v=pen: np.where(p[_c].to_numpy(bool), -_v, 0.0)),
                ),
            ))
        cases.append((
            f"P3_20CM_{nm}_VETO", "20cm_PenVeto",
            _merge_hooks(
                _l4_f061_hook(mask_fn=lambda p, _c=col: (~p[_c].to_numpy(bool))),
                _l2_zt60_hook(mask_fn=lambda p, _c=col: (~p[_c].to_numpy(bool))),
                _l1_zt60_hook(mask_fn=lambda p, _c=col: (~p[_c].to_numpy(bool))),
            ),
        ))
    cases.append(("P3_SH_cmc_old_VETO", "SH_Veto", _sh_mod(None, lambda p: (~p["cmc_old_15_180"].to_numpy(bool)))))
    cases.append(("P3_SH_trapped_VETO", "SH_Veto", _sh_mod(None, lambda p: (~p["overhead_trapped_old"].to_numpy(bool)))))

    # 3b. Drop or sector-condition zt60 in 20cm L4 / L2 / L1
    conds = [
        ("DropAll", lambda p: np.ones(len(p), dtype=bool)),
        ("DropInCMC", lambda p: p["is_cmc"].to_numpy(bool)),
        ("DropNonTechMfg", lambda p: (~p["is_tech_mfg"].to_numpy(bool))),
        ("DropTrapped20", lambda p: p["overhead_trapped_old_inc20"].to_numpy(bool)),
    ]
    for c_nm, c_fn in conds:
        cases.append((f"P3_ZT60_L4_{c_nm}", "20cm_ZT60", _l4_f061_hook(zt60_drop_cond=c_fn)))
        cases.append((f"P3_ZT60_L2_{c_nm}", "20cm_ZT60", _l2_zt60_hook(zt60_drop_cond=c_fn)))
        cases.append((f"P3_ZT60_L1_{c_nm}", "20cm_ZT60", _l1_zt60_hook(zt60_drop_cond=c_fn)))
        cases.append((
            f"P3_ZT60_ALL20_{c_nm}", "20cm_ZT60",
            _merge_hooks(
                _l4_f061_hook(zt60_drop_cond=c_fn),
                _l2_zt60_hook(zt60_drop_cond=c_fn),
                _l1_zt60_hook(zt60_drop_cond=c_fn),
            ),
        ))
    return cases


def _eval_archc_f061(
    ctx: dict[str, Any], tag: str, hooks: dict[str, Any],
    b2_k1: pd.DataFrame | None = None, rb2_k1: dict | None = None,
    b3_k1: pd.DataFrame | None = None, rb3_k1: dict | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, dict, pd.DataFrame, dict]:
    """Cross-check a Part A variant on ArchC_Full_k1 + F061."""
    base, pit = ctx["base"], ctx["pit"]
    rules = json.loads(RULES_JSON.read_text(encoding="utf-8"))
    l1 = {x["id"] for x in rules["list1_direct_main_upgrades"]}
    l2 = {x["id"] for x in rules["list2_wide_fallback_pool_k1"]}
    orig_20 = jb3._eval_leg
    use_hooks = dict(hooks)
    if "l4" not in use_hooks:
        use_hooks.update(_l4_f061_hook())

    def _20_wrap(df, sid, is_live, fl):
        km, sc = orig_20(df, sid, is_live, fl)
        da = base["d25_80"] if is_live else base["d21_80"]
        pa = pit["25"] if is_live else pit["21"]
        psub = pa.loc[da["sid"] == sid].reset_index(drop=True)
        k_map = {"s_20cm_l4_v11": "l4", "s_20cm_l2_inst": "l2", "s_20cm_l1_lowopen": "l1"}[sid]
        if k_map in use_hooks:
            return use_hooks[k_map](df, psub, is_live, km, sc)
        return km, sc

    # Support 10cm/shigh hooks preserving wide_flags on ArchC_Full_k1
    import _jw_builders_t1 as jb1  # noqa: E402
    import _jw_builders_t2 as jb2  # noqa: E402
    import _t1_patcher_1to2 as pat12  # noqa: E402
    import _t1_patchers as pat  # noqa: E402
    orig_s12_raw, orig_s23_pk, orig_s34_sc, orig_b45, orig_sh = pat12._eval_1to2_raw, pat._pick_2to3_table, jb1._s34_scores, jb1.build_4to5_joint, jb2.eval_shigh_mask_and_score
    orig_s12_cache = base.pop("_s12_eval_cache", None)
    jb3._eval_leg = _20_wrap
    if "s12" in use_hooks:
        h12 = use_hooks["s12"](base["d12"]["df_h"], pit["12h"], base["d12"]["df_tf"], pit["12t"])
        def _p12(d12, **kw):
            kw2 = dict(kw)
            for dk in ("sc_h_delta", "sc_t_delta"):
                if dk in h12:
                    kw2[dk] = h12[dk] if dk not in kw2 else (kw2[dk] + h12[dk])
            for mk in ("extra_h", "extra_t"):
                if mk in h12:
                    kw2[mk] = h12[mk] if mk not in kw2 else (kw2[mk] & h12[mk])
            return orig_s12_raw(d12, **kw2)
        pat12._eval_1to2_raw = _p12
    if "s23" in use_hooks:
        sh23, st23, eh23, et23 = use_hooks["s23"](base["p23"]["df_h"], pit["23h"], base["p23"]["df_tf"], pit["23t"])
        dh23 = sh23 - base["p23"]["df_h"]["base_sc"].to_numpy(float)
        dt23 = st23 - base["p23"]["df_tf"]["base_sc"].to_numpy(float)
        def _p23(p23, s_h, s_t, op_lo, op_hi, psz, sv, thr, sv_all, ex_h, ex_t):
            nh = s_h + dh23
            nt = s_t + dt23
            eh = eh23 if ex_h is None else (ex_h & eh23 if eh23 is not None else ex_h)
            et = et23 if ex_t is None else (ex_t & et23 if et23 is not None else ex_t)
            return orig_s23_pk(p23, nh, nt, op_lo, op_hi, psz, sv, thr, sv_all, eh, et)
        pat._pick_2to3_table = _p23
    if "s34" in use_hooks:
        sc34_hook, em34_hook = use_hooks["s34"](base["p34"]["trig_cache"][0.065], pit["34"])
        d34_delta = sc34_hook - (base["p34"]["trig_cache"][0.065]["base_sc"] - base["p34"]["trig_cache"][0.065]["f_T17_to_out"] - base["p34"]["trig_cache"][0.065]["f_U01_pos20"] + np.where(base["p34"]["trig_cache"][0.065]["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
        jb1._s34_scores = lambda df34, fl: orig_s34_sc(df34, fl) + d34_delta + (0.0 if em34_hook is None else np.where(em34_hook, 0.0, -9999.0))
    if "s45" in use_hooks:
        sc45_h, em45_h = use_hooks["s45"](base["p45"], pit["45"])
        d45_delta = sc45_h - (base["p45"]["base_sc"] - (base["p45"]["f45_lhb_lh3"] + base["p45"]["f45_left_obc_turn"] + 0.5 * base["p45"]["f45_lhb_quant_sell"])).to_numpy(float)
        def _b45(b, mf=None, wf=None, a3=0.0, a4=15.0):
            orig_sc0 = b["p45"]["base_sc"].copy()
            b["p45"]["base_sc"] = orig_sc0 + d45_delta + (0.0 if em45_h is None else np.where(em45_h, 0.0, -9999.0))
            try:
                return orig_b45(b, mf, wf, a3, a4)
            finally:
                b["p45"]["base_sc"] = orig_sc0
        jb1.build_4to5_joint = _b45
    if "shigh" in use_hooks:
        def _sh_w(hv, fl):
            km, sc = orig_sh(hv, fl)
            sd, em = use_hooks["shigh"](hv, pit["sh"])
            sc2 = sc + (0.0 if sd is None else sd)
            thr = 86.0 if "SH_thr86" in fl else 88.0
            non_sc = hv["sim_ok"].fillna(False).to_numpy(bool)
            if em is not None:
                non_sc &= em
            km2 = (km | (sd is not None)) & non_sc & (sc2 >= thr) if sd is not None else (km & non_sc)
            return km2, sc2
        jb2.eval_shigh_mask_and_score = _sh_w
    try:
        v2, v3 = jwa.assemble_joint_dfs(base, l1, l2, sh_cb_mode="CB_thresh5_preW1", k_cap=1)
    finally:
        jb3._eval_leg = orig_20
        pat12._eval_1to2_raw, pat._pick_2to3_table, jb1._s34_scores, jb1.build_4to5_joint, jb2.eval_shigh_mask_and_score = orig_s12_raw, orig_s23_pk, orig_s34_sc, orig_b45, orig_sh
        base.pop("_s12_eval_cache", None)
        if orig_s12_cache is not None:
            base["_s12_eval_cache"] = orig_s12_cache

    rp = base["raw_pit"]
    rk2, rk3 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a"), jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
    row = {"arch": "ArchC_k1_F061", "tag": tag, "m2_80x": m2["nav_80x"], "m2_mdd%": m2["mdd%"], "m3_80x": m3["nav_80x"], "m3_mdd%": m3["mdd%"], "oos26_80x": m26["nav_80x"]}
    if b2_k1 is not None and rb2_k1 is not None:
        lk2 = jwe._strip_luck_joint(base["assets"], b2_k1, rb2_k1["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
        lk3 = jwe._strip_luck_joint(base["assets"], b3_k1, rb3_k1["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
        sc = _strict_code_luck(ctx, v2, v3, {"lk2": lk2, "lk3": lk3, "r2_80x": m2["nav_80x"], "r3_80x": m3["nav_80x"], "oos26_80x": m26["nav_80x"]})
        row.update({"m2_stCasc_code": sc["m2_stCasc_code"], "m3_stCasc_code": sc["m3_stCasc_code"], "oos26_stCasc_code": sc["oos26_stCasc_code"], "m2_stTop1_code": sc["m2_stTop1_code"], "m3_stTop1_code": sc["m3_stTop1_code"]})
    return row, v2, r2, v3, r3


def main() -> None:
    t0 = time.time()
    sfc_df, _, maps = build_sfc_pit_master()
    ctx = init_s45_context()
    ctx["pit"] = attach_tags_to_ctx_pit(ctx, sfc_df, maps)
    print(f"[Init] PIT tags attached in {time.time()-t0:.1f}s", flush=True)

    # Exact S4.5 + F061 baseline
    base_h = _l4_f061_hook()
    b2_f061, b3_f061 = assemble_with_hooks(ctx, base_h)
    base = ctx["base"]
    rp = base["raw_pit"]
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    rb2_f061 = fe.run_daybyday_forward_mirror(base["assets"], b2_f061, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    rb3_f061 = fe.run_daybyday_forward_mirror(base["assets"], b3_f061, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    cases = _build_parta_cases()
    rows, diffs, case_map = [], [], {}
    for tag, grp, hooks in cases:
        case_map[tag] = hooks
        row, df_d, _ = _eval_against_f061(ctx, b2_f061, rb2_f061, b3_f061, rb3_f061, tag, grp, hooks, collect_diffs=True)
        rows.append(row)
        diffs.extend(df_d)
        print(
            f"[{tag:30s}] M2={row['m2_80x']:8.2f}(mdd {row['m2_mdd%']:6.2f}|stC {row['m2_stCasc_code']:8.2f}|stT1 {row['m2_stTop1_code']:8.2f}|-{row['m2_drop']}/+{row['m2_add']}) "
            f"M3={row['m3_80x']:9.2f}(mdd {row['m3_mdd%']:6.2f}|stC {row['m3_stCasc_code']:9.2f}|stT1 {row['m3_stTop1_code']:9.2f}|-{row['m3_drop']}/+{row['m3_add']}) "
            f"26={row['oos26_80x']:6.2f}(120 {row['oos26_120x']:6.2f}|stC {row['oos26_stCasc_code']:6.2f})",
            flush=True,
        )

    res_df = pd.DataFrame(rows)
    diff_df = pd.DataFrame(diffs)
    res_df.to_csv(HERE / "partA_gate5_s45_fullportfolio.csv", index=False)
    diff_df.to_csv(HERE / "partA_trade_diffs.csv", index=False)

    # Identify promising variants & print exact dropped/added trade lists + ArchC_k1 parity
    b_row = res_df[res_df["tag"] == "00_BASE_S45_F061"].iloc[0]
    res_df["_geo_imp"] = (res_df["m2_stCasc_code"] / max(b_row["m2_80x"], 1.0)) * (res_df["m3_stCasc_code"] / max(b_row["m3_80x"], 1.0))
    prom = res_df[
        (res_df["tag"] != "00_BASE_S45_F061")
        & (
            ((res_df["m2_stCasc_code"] > b_row["m2_80x"]) & (res_df["m3_stCasc_code"] >= b_row["m3_80x"]) & (res_df["oos26_stCasc_code"] >= b_row["oos26_80x"]))
            | ((res_df["m2_stCasc_code"] > b_row["m2_80x"] * 1.03) & (res_df["m3_stCasc_code"] > b_row["m3_80x"] * 0.97))
            | ((res_df["m3_stCasc_code"] > b_row["m3_80x"] * 1.03) & (res_df["m2_stCasc_code"] > b_row["m2_80x"] * 0.97))
        )
    ].sort_values("_geo_imp", ascending=False).copy()
    if len(prom) < 6:
        top6 = res_df[(res_df["tag"] != "00_BASE_S45_F061") & ((res_df["m2_drop"] + res_df["m2_add"] + res_df["m3_drop"] + res_df["m3_add"]) > 0)].sort_values("_geo_imp", ascending=False).head(6)
        prom = pd.concat([prom, top6]).drop_duplicates("tag")
    res_df.drop(columns=["_geo_imp"]).to_csv(HERE / "partA_gate5_s45_fullportfolio.csv", index=False)
    print(f"\n=== PROMISING / TOP VARIANTS (n={len(prom)}) & EXACT TRADE DIFFS ===", flush=True)
    if not prom.empty:
        rb_k1, b2k, rb2k, b3k, rb3k = _eval_archc_f061(ctx, "ArchC_k1_F061_BASE", {})
        k1_rows = [rb_k1]
        for tg in prom["tag"].tolist()[:10]:
            sub_d = diff_df[diff_df["tag"] == tg]
            print(f"\n-- Trade diffs for {tg} (n={len(sub_d)}) --", flush=True)
            if not sub_d.empty:
                print(sub_d.to_string(index=False), flush=True)
            rk1, *_ = _eval_archc_f061(ctx, tg, case_map[tg], b2k, rb2k, b3k, rb3k)
            k1_rows.append(rk1)
        k1_df = pd.DataFrame(k1_rows)
        k1_df.to_csv(HERE / "partA_archc_k1_parity.csv", index=False)
        print("\n=== ArchC_Full_k1 + F061 PARITY ===", flush=True)
        print(k1_df.to_string(index=False), flush=True)
    print(f"\n[Part A DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_atomic_joint_engine.py — Fast exact S4.5 Wave 5B joint evaluator with per-leg injection/replacement hooks."""
from __future__ import annotations

import json
import pickle
import sys
from typing import Any, Callable

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _atomic_common import CACHE_DIR, JW_DIR, RULES_JSON, SIM, T1_DIR, T3_DIR, calc_120bps_daily_nav
from _atomic_pit_loader import attach_pit_features

for _p in (JW_DIR, T1_DIR, T3_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _jw_builders_t1 as jb1  # noqa: E402
import _jw_builders_t2 as jb2  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_patchers as pat  # noqa: E402
import _t3_bucket_lib as tbl  # noqa: E402


def _align_leg_pit(df: pd.DataFrame, dt_col: str, c6_col: str, sd_col: str | None,
                   prev_all: dict[str, str], t1_sub: pd.DataFrame, mb_lu: pd.DataFrame, t2_ctx: dict) -> pd.DataFrame:
    tmp = pd.DataFrame({
        "buy_date": df[dt_col].astype(str).str[:10].to_numpy(),
        "code6": df[c6_col].astype(str).str.zfill(6).to_numpy(),
    })
    if sd_col and sd_col in df.columns:
        tmp["sig_date"] = df[sd_col].astype(str).str[:10].to_numpy()
    return attach_pit_features(tmp, prev_all, t1_sub, mb_lu, t2_ctx)


def init_s45_context() -> dict[str, Any]:
    """Load joint base, verify exact S45_List1_Narrow baseline, and align T-1 PIT tables per leg."""
    base = jwa.load_joint_base()
    pkg = pickle.load(open(CACHE_DIR / "_atomic_pools_cache.pkl", "rb"))
    rules = json.loads(RULES_JSON.read_text(encoding="utf-8"))
    l1 = {x["id"] for x in rules["list1_direct_main_upgrades"]}
    v2_b, v3_b = jwa.assemble_joint_dfs(base, l1, set(), sh_cb_mode="CB_thresh5_preW1")
    base["b_h80"], base["b_l80"] = v2_b, v3_b
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    rp = base["raw_pit"]
    rb2 = fe.run_daybyday_forward_mirror(base["assets"], v2_b, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    rb3 = fe.run_daybyday_forward_mirror(base["assets"], v3_b, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    base["rb_h80"], base["rb_l80"] = rb2, rb3

    t1s, mb, t2c, pa = pkg["t1_sub"], pkg["mb_lu"], pkg["t2_ctx"], base["prev_all"]
    pit = {
        "12h": _align_leg_pit(base["d12"]["df_h"], "d2_dt", "c6", "dt_str", pa, t1s, mb, t2c),
        "12t": _align_leg_pit(base["d12"]["df_tf"], "dt", "c6", "sig_date", pa, t1s, mb, t2c),
        "23h": _align_leg_pit(base["p23"]["df_h"], "dt", "c6", "sig_date", pa, t1s, mb, t2c),
        "23t": _align_leg_pit(base["p23"]["df_tf"], "dt", "c6", "sig_date", pa, t1s, mb, t2c),
        "34": _align_leg_pit(base["p34"]["trig_cache"][0.065], "dt", "c6", "sig_date", pa, t1s, mb, t2c),
        "45": _align_leg_pit(base["p45"], "dt", "c6", None, pa, t1s, mb, t2c),
        "sh": _align_leg_pit(base["sh_hv"], "buy_date", "code6", "d1", pa, t1s, mb, t2c),
        "21": _align_leg_pit(base["d21_80"], "buy_date", "code6", "sig_date", pa, t1s, mb, t2c),
        "25": _align_leg_pit(base["d25_80"], "buy_date", "code6", "sig_date", pa, t1s, mb, t2c),
    }
    return {"base": base, "l1": l1, "pit": pit, "v2_base": v2_b, "v3_base": v3_b, "rb2": rb2, "rb3": rb3}


def assemble_with_hooks(ctx: dict[str, Any], hooks: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble S4.5 M2/M3 pools with optional per-leg causal score/mask/rerank hooks."""
    hooks = hooks or {}
    base, pit = ctx["base"], ctx["pit"]
    a4_thr = 18.0
    ctx_lite = type("CtxLite", (), {
        "ref30": base["ref30"], "ref80": base["ref80"], "assets": base["assets"],
        "prev_all": base["prev_all"], "comp": {"dm": base["dm"]}, "abn_cache": base["abn_cache"],
    })()

    # 1. s_1to2
    if "s12" in hooks:
        h12 = hooks["s12"](base["d12"]["df_h"], pit["12h"], base["d12"]["df_tf"], pit["12t"])
        b_pk, b_ut = jb1._eval_s12_cached(base, set())
        m_pk, m_ut = pat12._eval_1to2_raw(base["d12"], **h12)
        d12 = jb2.apply_custom_a34(jb1._s12_diff_patch(base, b_pk, b_ut, m_pk, m_ut), 0.0, a4_thr)
        d12["is_wide"], d12["k_wide"], d12["k_nec"], d12["wide_tags"] = False, 0, 0, ""
    else:
        d12 = jb1.build_1to2_joint(base, set(), set(), 0.0, a4_thr)

    # 2. s_2to3
    if "s23" in hooks:
        p23 = base["p23"]
        sh23, st23, eh23, et23 = hooks["s23"](p23["df_h"], pit["23h"], p23["df_tf"], pit["23t"])
        b23_pk = jb1._s23_eval(base, set())
        m23_pk = pat._pick_2to3_table(p23, sh23, st23, -0.065, 0.025, 15, 20, 90.0, False, eh23, et23)
        d23 = jb2.apply_custom_a34(jb1._s23_diff_patch(base, b23_pk, m23_pk), 0.0, a4_thr)
        d23["is_wide"], d23["k_wide"], d23["k_nec"], d23["wide_tags"] = False, 0, 0, ""
    else:
        d23 = jb1.build_2to3_joint(base, set(), set(), 0.0, a4_thr)

    # 3. s_3to4
    if "s34" in hooks:
        df34 = base["p34"]["trig_cache"][0.065]
        sc34, em34 = hooks["s34"](df34, pit["34"])
        _, o80_34 = pat.build_3to4_override(ctx_lite, df34, base["p34"]["pe34_fake_ut"], sc_vec=sc34, thr=90.0, extra_mask=em34)
        d34 = jb2.apply_custom_a34(o80_34, 0.0, a4_thr)
        d34["is_wide"], d34["k_wide"], d34["k_nec"], d34["wide_tags"] = False, 0, 0, ""
    else:
        d34 = jb1.build_3to4_joint(base, {"S34_pos20_50"}, set(), 0.0, a4_thr)

    # 4. s_4to5
    if "s45" in hooks:
        df45 = base["p45"]
        sc45, em45 = hooks["s45"](df45, pit["45"])
        em45_use = df45["in_base_pool"].to_numpy(bool) if em45 is None else (df45["in_base_pool"].to_numpy(bool) & em45)
        _, o80_45 = pat.build_4to5_override(ctx_lite, df45, sc_vec=sc45, thr=114.0, extra_mask=em45_use)
        d45 = jb2.apply_custom_a34(o80_45, 0.0, a4_thr)
        d45["is_wide"], d45["k_wide"], d45["k_nec"], d45["wide_tags"] = False, 0, 0, ""
    else:
        d45 = jb1.build_4to5_joint(base, set(), set(), 0.0, a4_thr)

    # 5. s_high
    if "shigh" in hooks:
        orig_sh = jb2.eval_shigh_mask_and_score
        def _sh_hook(hv: pd.DataFrame, fl: set[str]) -> tuple[np.ndarray, np.ndarray]:
            km, sc = orig_sh(hv, fl)
            sc_d, em = hooks["shigh"](hv, pit["sh"])
            sc2 = sc + (0.0 if sc_d is None else sc_d)
            km2 = (sc2 >= 88.0) & (~(sc < 88.0) | (sc2 >= 88.0))
            # Re-verify non-score vetoes exactly by checking original non-score mask
            op2 = hv["op2"].to_numpy(float)
            non_sc_ok = (
                hv["sim_ok"].fillna(False).to_numpy(bool)
                & (~((op2 > 0.045) | (op2 < -0.065) | hv["s_reg"].fillna(False).to_numpy(bool) | hv["tox"].fillna(False).to_numpy(bool)
                     | (hv["ex_reg5"].fillna(0).to_numpy(float) >= 2) | (hv["lh1"].fillna(0).to_numpy(float) >= 3)
                     | hv["us_drop_veto"].fillna(False).to_numpy(bool) | hv["early_launch_veto"].fillna(False).to_numpy(bool)
                     | (hv["d1_to"].to_numpy(float) > 35.0) | hv["zdjk_active"].fillna(False).to_numpy(bool)
                     | (hv["reg_letter_10d"].fillna(0).to_numpy(float) > 0)))
            )
            km_out = non_sc_ok & (sc2 >= 88.0)
            if em is not None:
                km_out &= em
            return km_out, sc2
        jb2.eval_shigh_mask_and_score = _sh_hook
        try:
            dsh = jb2.build_shigh_joint(base, set(), set(), "CB_thresh5_preW1", 0.0, a4_thr)
        finally:
            jb2.eval_shigh_mask_and_score = orig_sh
    else:
        dsh = jb2.build_shigh_joint(base, set(), set(), "CB_thresh5_preW1", 0.0, a4_thr)

    dfg = jb2.build_fangong_joint(base, set(), set(), use_pack_narrow=True)
    ot2 = jb2.apply_custom_a34(base["pack_other_m2"], 0.0, a4_thr)
    ot3 = jb2.apply_custom_a34(base["pack_other_m3"], 0.0, a4_thr)
    for ot in (ot2, ot3):
        if not ot.empty:
            ot["is_wide"], ot["k_wide"], ot["k_nec"], ot["wide_tags"] = False, 0, 0, ""

    # 6. 20cm L4 / L2 / L1
    m20 = {"L4_F05_sr", "L4_F08_yz20", "L2_rk_slope"}
    if any(k in hooks for k in ("l4", "l2", "l1")):
        orig_20 = jb3._eval_leg
        def _20_hook(df: pd.DataFrame, sid: str, is_live: bool, fl: set[str]) -> tuple[np.ndarray, np.ndarray]:
            km, sc = orig_20(df, sid, is_live, fl)
            df_all = base["d25_80"] if is_live else base["d21_80"]
            pit_all = pit["25"] if is_live else pit["21"]
            pit_sub = pit_all.loc[df_all["sid"] == sid].reset_index(drop=True)
            key = {"s_20cm_l4_v11": "l4", "s_20cm_l2_inst": "l2", "s_20cm_l1_lowopen": "l1"}[sid]
            if key in hooks:
                return hooks[key](df, pit_sub, is_live, km, sc)
            return km, sc
        jb3._eval_leg = _20_hook
        try:
            c21 = jb3.build_20cm_joint(base, False, m20, set(), 0.0, a4_thr)
            c25 = jb3.build_20cm_joint(base, True, m20, set(), 0.0, a4_thr)
        finally:
            jb3._eval_leg = orig_20
    else:
        c21 = jb3.build_20cm_joint(base, False, m20, set(), 0.0, a4_thr)
        c25 = jb3.build_20cm_joint(base, True, m20, set(), 0.0, a4_thr)

    parts = [d12, d23, d34, d45, dsh, dfg]
    v2 = pd.concat([df[df["buy_date"] < "2025-01-01"] for df in parts if not df.empty] + [ot2, c21], ignore_index=True)
    v3 = pd.concat([df[df["buy_date"] >= "2025-01-01"] for df in parts if not df.empty] + [ot3, c25], ignore_index=True)
    if "post_pool" in hooks:
        v2, v3 = hooks["post_pool"](v2, v3)
    return v2.reset_index(drop=True), v3.reset_index(drop=True)


def eval_s45_variant(
    ctx: dict[str, Any],
    tag: str,
    hooks: dict[str, Any] | None = None,
    collect_diffs: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run full S4.5 M2/M3/26OOS + 120bps + IS/VAL/OOS + stripCasc/stripTop1 evaluation."""
    base = ctx["base"]
    rp = base["raw_pit"]
    v2, v3 = assemble_with_hooks(ctx, hooks)
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m_is = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2023-12-31")
    m_24 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2024-01-01", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m_25 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2025-12-31")
    m_26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")

    m2_120, _ = calc_120bps_daily_nav(r2, "2021-11-16", "2024-12-31")
    m3_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", "2026-12-03")
    y25_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", "2025-12-31")
    oos26_120, _ = calc_120bps_daily_nav(r3, "2026-01-01", "2026-12-03")

    lk2 = jwe._strip_luck_joint(base["assets"], ctx["v2_base"], ctx["rb2"]["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], ctx["v3_base"], ctx["rb3"]["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)

    row = {
        "tag": tag,
        "m2_n": m2["n"], "m2_wr%": m2["wr%"], "m2_plr": m2["plr"], "m2_80x": m2["nav_80x"], "m2_120x": m2_120,
        "m2_ex300x": m2["geo_ex300_x"], "m2_mdd%": m2["mdd%"], "m2_cal": m2["calmar"],
        "m2_stCasc_80x": lk2["stripCasc_80x"], "m2_stTop1_80x": lk2["stripTop1_80x"],
        "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"], "m2_swap": lk2["swap_n"], "m2_casc": lk2["casc_n"],
        "is21_23_80x": m_is["nav_80x"], "y24_80x": m_24["nav_80x"], "y25_80x": m_25["nav_80x"], "y25_120x": y25_120,
        "val24_25_80x": round(m_24["nav_80x"] * m_25["nav_80x"], 2),
        "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_plr": m3["plr"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120,
        "m3_ex300x": m3["geo_ex300_x"], "m3_mdd%": m3["mdd%"], "m3_cal": m3["calmar"],
        "m3_stCasc_80x": lk3["stripCasc_80x"], "m3_stTop1_80x": lk3["stripTop1_80x"],
        "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_swap": lk3["swap_n"], "m3_casc": lk3["casc_n"],
        "oos26_n": m_26["n"], "oos26_wr%": m_26["wr%"], "oos26_plr": m_26["plr"],
        "oos26_80x": m_26["nav_80x"], "oos26_120x": oos26_120, "oos26_ex300x": m_26["geo_ex300_x"],
        "oos26_mdd%": m_26["mdd%"],
        "oos26_stCasc_80x": lk3["stripCasc_26x"] if np.isfinite(lk3["stripCasc_26x"]) else m_26["nav_80x"],
    }
    diffs: list[dict[str, Any]] = []
    if collect_diffs:
        for ep, lk in [("M2", lk2), ("M3", lk3)]:
            for k in lk["dr_list"]:
                diffs.append({"tag": tag, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["b_keys"][k][0], "ret80%": round(lk["b_keys"][k][1] * 100, 2)})
            for kd, lst in [("SWAP", lk["swaps"]), ("UNLOCK", lk["unlocks"]), ("CASCADE", lk["cascs"])]:
                for k in lst:
                    diffs.append({"tag": tag, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["v_keys"][k][0], "ret80%": round(lk["v_keys"][k][1] * 100, 2)})
    return row, diffs, {"r2": r2, "r3": r3, "lk2": lk2, "lk3": lk3, "v2": v2, "v3": v3}

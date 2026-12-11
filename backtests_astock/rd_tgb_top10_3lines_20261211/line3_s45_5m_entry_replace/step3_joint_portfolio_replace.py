#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_joint_portfolio_replace.py — Full S4.5 joint portfolio 5m entry replacement audit."""
from __future__ import annotations

import pickle
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _l3_common import CACHE_DIR, JW_DIR, LIST1_FLAGS, OUT_DIR  # noqa: E402
from _l3_joint_helpers import (  # noqa: E402
    build_variant_dfs, calc_120_d15, install_line3_hooks, make_line3_rank_key,
)

if str(JW_DIR) not in sys.path:
    sys.path.insert(0, str(JW_DIR))
import _jw_common as jwc  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402

ALL_11 = [
    "s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban",
    "s_duli_20cm", "s_fangong", "s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11",
]
BRK_LEGS = ["s_1to2", "s_3to4", "s_high"]
OPEN925_LEGS = [s for s in ALL_11 if s not in BRK_LEGS]


def _run_scenario(
    tag: str,
    rules_by_sid: dict[str, str],
    miss_mode: str,
    allow_untrig: bool,
    keep_orig_phase: bool,
    base: dict[str, Any],
    b2: pd.DataFrame,
    b3: pd.DataFrame,
    base_r2: dict[str, Any],
    base_r3: dict[str, Any],
    rule_cache: dict,
    bars: dict,
    dmap: dict,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    v2 = build_variant_dfs(b2, rules_by_sid, rule_cache, bars, dmap, miss_mode, allow_untrig)
    v3 = build_variant_dfs(b3, rules_by_sid, rule_cache, bars, dmap, miss_mode, allow_untrig)
    rp = base["raw_pit"]
    rk2 = make_line3_rank_key(jwc, base["pm_h"], base["sp_h"], keep_orig_phase=keep_orig_phase)
    rk3 = make_line3_rank_key(jwc, base["pm_l"], base["sp_l"], keep_orig_phase=keep_orig_phase)

    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m25 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2025-12-31")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
    c2_120 = calc_120_d15(r2, "2021-11-16", "2024-12-31")
    c3_120 = calc_120_d15(r3, "2025-02-13", "2026-12-03")
    c25_120 = calc_120_d15(r3, "2025-02-13", "2025-12-31")
    c26_120 = calc_120_d15(r3, "2026-01-01", "2026-12-03")

    lk2 = jwe._strip_luck_joint(base["assets"], b2, base_r2["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], b3, base_r3["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)

    diffs: list[dict[str, Any]] = []
    mod_n = 0
    for ep, lk, tdf_ep in [("M2", lk2, r2["tdf"]), ("M3", lk3, r3["tdf"])]:
        bk, vk = lk["b_keys"], lk["v_keys"]
        for k in sorted(set(bk) & set(vk)):
            if abs(bk[k][1] - vk[k][1]) > 1e-6:
                mod_n += 1
                diffs.append({"tag": tag, "epoch": ep, "kind": "MOD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": vk[k][0], "base_ret80%": round(bk[k][1] * 100, 2), "var_ret80%": round(vk[k][1] * 100, 2), "delta80%": round((vk[k][1] - bk[k][1]) * 100, 2)})
        for k in lk["dr_list"]:
            diffs.append({"tag": tag, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": bk[k][0], "base_ret80%": round(bk[k][1] * 100, 2), "var_ret80%": np.nan, "delta80%": round(-bk[k][1] * 100, 2)})
        for kd, lst in [("SWAP", lk["swaps"]), ("UNLOCK", lk["unlocks"]), ("CASCADE", lk["cascs"])]:
            for k in lst:
                diffs.append({"tag": tag, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": vk[k][0], "base_ret80%": np.nan, "var_ret80%": round(vk[k][1] * 100, 2), "delta80%": round(vk[k][1] * 100, 2)})

    row = {
        "tag": tag, "miss_mode": miss_mode, "allow_untrig": allow_untrig, "keep_orig_phase": keep_orig_phase,
        "mod_same_n": mod_n,
        "m2_n": m2["n"], "m2_wr%": m2["wr%"], "m2_80x": m2["nav_80x"], "m2_120x": c2_120["nav_120x"],
        "m2_ex300x": m2["geo_ex300_x"], "m2_mdd%": m2["mdd%"], "m2_cal": m2["calmar"],
        "m2_stCasc_80x": lk2["stripCasc_80x"], "m2_stTop1_80x": lk2["stripTop1_80x"],
        "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"], "m2_swap": lk2["swap_n"], "m2_casc": lk2["casc_n"],
        "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_80x": m3["nav_80x"], "m3_120x": c3_120["nav_120x"],
        "m3_ex300x": m3["geo_ex300_x"], "m3_mdd%": m3["mdd%"], "m3_cal": m3["calmar"],
        "y25_80x": m25["nav_80x"], "y25_120x": c25_120["nav_120x"], "y25_mdd%": m25["mdd%"],
        "oos26_n": m26["n"], "oos26_wr%": m26["wr%"], "oos26_80x": m26["nav_80x"], "oos26_120x": c26_120["nav_120x"],
        "oos26_ex300x": m26["geo_ex300_x"], "oos26_mdd%": m26["mdd%"],
        "m3_stCasc_80x": lk3["stripCasc_80x"], "m3_stCasc_26x": lk3["stripCasc_26x"] if pd.notna(lk3["stripCasc_26x"]) else m26["nav_80x"],
        "m3_stTop1_80x": lk3["stripTop1_80x"],
        "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_swap": lk3["swap_n"], "m3_casc": lk3["casc_n"],
    }
    return row, diffs


def _build_specs() -> list[tuple[str, dict[str, str], str, bool, bool]]:
    specs: list[tuple[str, dict[str, str], str, bool, bool]] = [("00_S45_BASE", {}, "BlockDay", False, False)]
    all_rules = [
        ("R1a_Delay_0935", "BlockDay", True, True), ("R1a_Delay_0935", "DropMissed", True, True),
        ("R1a_Delay_0935", "DropMissed", False, True),
        ("R1b_Delay_0945", "BlockDay", True, True), ("R1b_Delay_0945", "DropMissed", True, True),
        ("R1c_Delay_1030", "BlockDay", True, True), ("R1c_Delay_1030", "DropMissed", True, True),
        ("R2a_DipLimit_1pct", "BlockDay", True, True), ("R2a_DipLimit_1pct", "DropMissed", True, True),
        ("R2a_DipLimit_1pct", "BlockDay", False, True),
        ("R2b_DipLimit_2pct", "BlockDay", True, True), ("R2b_DipLimit_2pct", "DropMissed", True, True),
        ("R2c_DipLimit_3pct", "BlockDay", True, True), ("R2c_DipLimit_3pct", "DropMissed", True, True),
        ("R2d_Dip2_Fallback1030", "BlockDay", True, True), ("R2d_Dip2_Fallback1030", "DropMissed", True, True),
        ("R3a_Confirm_RedVWAP", "BlockDay", True, True), ("R3a_Confirm_RedVWAP", "DropMissed", True, True),
        ("R3b_Confirm_1040", "BlockDay", True, True), ("R3b_Confirm_1040", "DropMissed", True, True),
        ("R3c_Confirm_1345", "BlockDay", True, True), ("R3c_Confirm_1345", "DropMissed", True, True),
        ("R4_ToOpen925", "BlockDay", True, True),
        ("R4a_Brk_Op15_Lim", "BlockDay", True, True), ("R4a_Brk_Op15_Lim", "DropMissed", True, True),
        ("R4a_Brk_Op15_Conf", "BlockDay", True, True),
    ]
    for rl, mm, aut, kop in all_rules:
        pfx = "TRIG" if not aut else "REAL"
        specs.append((f"ALL_{rl}__{pfx}_{mm}", {s: rl for s in ALL_11}, mm, aut, kop))

    specs.extend([
        ("Cross_BrkLegs_ToOpen925_Real", {s: "R4_ToOpen925" for s in BRK_LEGS}, "BlockDay", True, True),
        ("Cross_BrkLegs_ToOpen925_NoUntrigCF", {s: "R4_ToOpen925" for s in BRK_LEGS}, "BlockDay", False, True),
        ("Cross_0925Legs_ToBrkOp15_Lim", {s: "R4a_Brk_Op15_Lim" for s in OPEN925_LEGS}, "BlockDay", True, True),
        ("Cross_0925Legs_ToBrkOp15_Conf", {s: "R4a_Brk_Op15_Conf" for s in OPEN925_LEGS}, "BlockDay", True, True),
        ("Leg_L4V11_BrkOp15_Lim_Block", {"s_20cm_l4_v11": "R4a_Brk_Op15_Lim"}, "BlockDay", True, False),
        ("Leg_L4V11_BrkOp15_Lim_Drop", {"s_20cm_l4_v11": "R4a_Brk_Op15_Lim"}, "DropMissed", True, False),
        ("Leg_L4V11_BrkOp15_Conf_Block", {"s_20cm_l4_v11": "R4a_Brk_Op15_Conf"}, "BlockDay", True, False),
        ("Leg_Duli20cm_Dip2Lim_Block", {"s_duli_20cm": "R2b_DipLimit_2pct"}, "BlockDay", True, False),
        ("Leg_Duli20cm_Dip2Lim_Block_Prio", {"s_duli_20cm": "R2b_DipLimit_2pct"}, "BlockDay", True, True),
        ("Leg_Duli20cm_Dip2Lim_Drop", {"s_duli_20cm": "R2b_DipLimit_2pct"}, "DropMissed", True, False),
        ("Leg_Duli20cm_Dip2Conf_Block", {"s_duli_20cm": "R2b_DipConf_2pct"}, "BlockDay", True, False),
        ("Leg_Duli20cm_Dip1Lim_Block", {"s_duli_20cm": "R2a_DipLimit_1pct"}, "BlockDay", True, False),
        ("Leg_Duli20cm_Dip1Lim_Drop", {"s_duli_20cm": "R2a_DipLimit_1pct"}, "DropMissed", True, False),
        ("Combo_DuliDip2_L4BrkOp15_Block", {"s_duli_20cm": "R2b_DipLimit_2pct", "s_20cm_l4_v11": "R4a_Brk_Op15_Lim"}, "BlockDay", True, True),
        ("Combo_DuliDip2_L4BrkOp15_Drop", {"s_duli_20cm": "R2b_DipLimit_2pct", "s_20cm_l4_v11": "R4a_Brk_Op15_Lim"}, "DropMissed", True, True),
    ])
    return specs


def main() -> None:
    t0 = time.time()
    print("[Step 3] Loading joint base, cache & step2 replaced trades...", flush=True)
    base = jwa.load_joint_base()
    pkg = pickle.load(open(CACHE_DIR / "s45_line3_cache.pkl", "rb"))
    st2 = pickle.load(open(CACHE_DIR / "step2_replaced_trades.pkl", "rb"))
    b2, b3, bars, dmap = pkg["b2"], pkg["b3"], pkg["bars"], pkg["sfc"]["daily_map"]
    rule_cache = st2["rule_cache"]

    restore_hooks = install_line3_hooks(fe, base["px20"])
    try:
        rk2 = make_line3_rank_key(jwc, base["pm_h"], base["sp_h"], False)
        rk3 = make_line3_rank_key(jwc, base["pm_l"], base["sp_l"], False)
        rp = base["raw_pit"]
        base_r2 = fe.run_daybyday_forward_mirror(base["assets"], b2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
        base_r3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

        rows, all_diffs = [], []
        for tag, rmap, mm, aut, kop in _build_specs():
            row, diffs = _run_scenario(tag, rmap, mm, aut, kop, base, b2, b3, base_r2, base_r3, rule_cache, bars, dmap)
            rows.append(row)
            all_diffs.extend(diffs)
            print(f"  [{tag:36s}] M2={row['m2_80x']:9.2f}x (120={row['m2_120x']:8.2f}x,stC={row['m2_stCasc_80x']:9.2f}x) | M3={row['m3_80x']:9.2f}x (120={row['m3_120x']:8.2f}x,stC={row['m3_stCasc_80x']:9.2f}x) | 26={row['oos26_80x']:6.2f}x (120={row['oos26_120x']:6.2f}x)", flush=True)
    finally:
        restore_hooks()

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "step3_joint_portfolio_results.csv", index=False)
    diff_df = pd.DataFrame(all_diffs)
    diff_df.to_csv(OUT_DIR / "step3_joint_trade_diffs.csv", index=False)
    assert abs(rows[0]["m2_80x"] - 25294.93) < 0.02 and abs(rows[0]["m3_80x"] - 121352.46) < 0.02 and abs(rows[0]["oos26_80x"] - 474.67) < 0.02
    print(f"[Step 3 DONE in {time.time()-t0:.1f}s] Saved {len(res_df)} scenarios & {len(diff_df)} trade diffs.", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_track4_gate5.py — Track 4 Full-Portfolio S4.5+F061 & ArchC_k1 Gate 5 Audit (Directions A, B, C, D)."""
from __future__ import annotations

import os
import pickle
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
T3_DIR = ROOT / "sim-portfolio/backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
W2A_DIR = ROOT / "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
for _p in (HERE, LINE23_DIR, T3_DIR, W2A_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _t4_features import _check_kpl_same_wave, attach_track4_pit_features  # noqa: E402
from _t4_eval import eval_1to2_standalone_t4, eval_archc_f061_t4, eval_s45_f061_t4  # noqa: E402
from _atomic_joint_engine import init_s45_context  # noqa: E402
from run_partA_gate5 import _l4_f061_hook, _ten_cm_hooks  # noqa: E402
from step2_line2_injection import _merge_hooks, _s12_mod, _s23_mod, _s45_mod  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL  # noqa: E402


def _verify_dir_b_tags(ctx: dict[str, Any], dates: list[str], meta: dict[str, Any]) -> None:
    """Explicitly verify 2025-12-19 002361 神剑股份 & key trades are protected under dynamic same-theme tags."""
    maps, kpl_idx = meta["maps"], meta["kpl_idx"]
    d2i, c_3b = maps["d2i"], maps["code_3b_di"]
    probes = [
        ("12h", "2025-12-19", "002361", "神剑股份"),
        ("23h", "2025-12-18", "603123", "翠微股份"),
        ("34", "2025-02-13", "000785", "居然智家"),
        ("sh", "2025-12-15", "600693", "东百集团"),
        ("sh", "2025-12-17", "603601", "再升科技"),
        ("34", "2022-12-12", "000756", "新华制药"),
        ("34", "2025-10-17", "000626", "远大控股"),
        ("45", "2022-11-04", "603029", "天鹅股份"),
        ("45", "2026-04-01", "002361", "神剑股份"),
    ]
    print("\n=== DIRECTION B PIT TAG VERIFICATION (KEY TRADES) ===", flush=True)
    for leg, bd, c6, nm in probes:
        dfp = ctx["pit"][leg]
        sub = dfp[(dfp["buy_date"] == bd) & (dfp["code6"] == c6)]
        if sub.empty:
            print(f"  {leg:3s} {bd} {c6} {nm}: NOT IN POOL")
            continue
        r = sub.iloc[0]
        sd = str(r["sig_date"])
        _, _, cur_k, pri_k = _check_kpl_same_wave(c6, int(d2i[sd]), kpl_idx, c_3b.get(c6)) if sd in d2i else (False, False, [], [])
        print(
            f"  {leg:3s} {bd} {c6} {nm:5s} | sw1={r['sw1']} pc={bool(r['is_pure_consume'])} cmc={bool(r['is_cmc'])} "
            f"| old_sw2={bool(r['old_sw2_top_15_180'])} old_3b={bool(r['old_3b_15_180'])} "
            f"| same_kpl={bool(r['same_kpl_wave'])} r10a={bool(r['R10a_sub_old'])} r10b={bool(r['R10b_kpl_old'])} "
            f"| pc_sw2_kpl={bool(r['same_thm_pc_sw2_kpl'])} cmc_sw2_kpl={bool(r['same_thm_cmc_sw2_kpl'])} cmc_3b_kpl={bool(r['same_thm_cmc_3b_kpl'])} "
            f"| cur={cur_k} pri={pri_k}",
            flush=True,
        )
        if leg == "12h" and bd == "2025-12-19" and c6 == "002361":
            for col in ("same_thm_pc_sw2_kpl", "same_thm_cmc_sw2_kpl", "same_thm_pc_3b_kpl", "same_thm_cmc_3b_kpl", "same_thm_pc_r10b", "same_thm_cmc_r10b"):
                assert not bool(r[col]), f"FALSE KILL on 2025-12-19 002361 in {col}!"


def _build_cases() -> list[tuple[str, str, dict[str, Any]]]:
    cases: list[tuple[str, str, dict[str, Any]]] = [("00_BASE_S45_F061", "BASE", {})]

    # --- Direction A: 1to2 Fresh-First Tiebreak & Splitting pos_blk (+22) ---
    cases += [
        ("A1a_1to2_FF_SW2", "DirA_FF", {"s12_ff_old_col": "old_sw2_top_15_180"}),
        ("A1b_1to2_FF_R10b_KPL", "DirA_FF", {"s12_ff_old_col": "R10b_kpl_old"}),
        ("A1c_1to2_FF_DynUnion", "DirA_FF", {"s12_ff_old_col": "dyn_old_kpl_or_sub"}),
    ]
    for cut in (10.0, 15.0, 22.0):
        cases.append((
            f"A2a_1to2_SplitPos_SW2_cut{int(cut)}", "DirA_SplitPos",
            _s12_mod(lambda p, _c=cut: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -_c, 0.0)),
        ))
        cases.append((
            f"A2b_1to2_SplitPos_SameThmSW2_cut{int(cut)}", "DirA_SplitPos",
            _s12_mod(lambda p, _c=cut: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_same_kpl"].to_numpy(bool), -_c, 0.0)),
        ))
    cases.append((
        "A2c_1to2_SplitPos_SameThm3B_cut15", "DirA_SplitPos",
        _s12_mod(lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_3b_same_kpl"].to_numpy(bool), -15.0, 0.0)),
    ))
    for cut in (10.0, 15.0, 22.0):
        cases.append((
            f"A3a_1to2_FF_SW2_SplitSW2_cut{int(cut)}", "DirA_Combo",
            {"s12_ff_old_col": "old_sw2_top_15_180", **_s12_mod(lambda p, _c=cut: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -_c, 0.0))},
        ))
        cases.append((
            f"A3b_1to2_FF_SW2_SplitSameThm_cut{int(cut)}", "DirA_Combo",
            {"s12_ff_old_col": "old_sw2_top_15_180", **_s12_mod(lambda p, _c=cut: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_same_kpl"].to_numpy(bool), -_c, 0.0))},
        ))

    # --- Direction B: Dynamic Same-Theme Consumption / CMC Old Leader ---
    b_cols = [
        ("same_thm_pc_sw2_kpl", "PC_sw2_kpl"),
        ("same_thm_cmc_sw2_kpl", "CMC_sw2_kpl"),
        ("same_thm_pc_3b_kpl", "PC_3b_kpl"),
        ("same_thm_cmc_3b_kpl", "CMC_3b_kpl"),
        ("same_thm_cmc_r10b", "CMC_r10b"),
        ("same_thm_cmc_kpl_or_sub", "CMC_kplSub"),
    ]
    for col, nm in b_cols:
        for pen in (10.0, 15.0, 25.0):
            cases.append((
                f"B_10CM_{nm}_pen{int(pen)}", "DirB_10cm",
                _ten_cm_hooks(delta_fn=lambda p, _c=col, _v=pen: np.where(p[_c].to_numpy(bool), -_v, 0.0)),
            ))
        cases.append((
            f"B_10CM_{nm}_VETO", "DirB_10cm",
            _ten_cm_hooks(mask_fn=lambda p, _c=col: (~p[_c].to_numpy(bool))),
        ))
    for col, nm in [("same_thm_pc_sw2_kpl", "PC_sw2_kpl"), ("same_thm_cmc_sw2_kpl", "CMC_sw2_kpl"), ("same_thm_cmc_3b_kpl", "CMC_3b_kpl")]:
        for pen in (10.0, 15.0):
            cases.append((
                f"B_10CM_SH_{nm}_pen{int(pen)}", "DirB_10cm_SH",
                {
                    **_ten_cm_hooks(delta_fn=lambda p, _c=col, _v=pen: np.where(p[_c].to_numpy(bool), -_v, 0.0)),
                    "shigh_pre": (lambda hv, psh, _c=col, _v=pen: np.where(psh[_c].to_numpy(bool), -_v, 0.0), None),
                },
            ))
        cases.append((
            f"B_10CM_SH_{nm}_VETO", "DirB_10cm_SH",
            {
                **_ten_cm_hooks(mask_fn=lambda p, _c=col: (~p[_c].to_numpy(bool))),
                "shigh_pre": (None, lambda hv, psh, _c=col: (~psh[_c].to_numpy(bool))),
            },
        ))

    # --- Direction C: 3 Single-Strategy Cleanups ---
    h_c1 = _s23_mod(lambda p: -p["f_P4_3"].to_numpy(float))
    h_c2a = {"shigh_pre": (lambda hv, psh: -np.where(hv["f_kpl_theme"].to_numpy(float) > 0, hv["f_kpl_theme"].to_numpy(float), 0.0), None)}
    h_c2b = {"shigh_pre": (lambda hv, psh: -hv["f_kpl_theme"].to_numpy(float), None)}
    h_c2c = {"shigh_pre": (lambda hv, psh: -np.where(psh["is_cmc"].to_numpy(bool) & (hv["f_kpl_theme"].to_numpy(float) > 0), hv["f_kpl_theme"].to_numpy(float), 0.0), None)}
    h_c2d = {"shigh_pre": (lambda hv, psh: -np.where(psh["is_cmc"].to_numpy(bool), hv["f_kpl_theme"].to_numpy(float), 0.0), None)}
    h_c3a = _s45_mod(lambda p: np.where(p["is_cmc"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -10.0, 0.0))
    h_c3b = _s45_mod(lambda p: np.where(p["is_tech_mfg"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), 6.0, 0.0))
    h_c3c = _s45_mod(lambda p: np.where(p["is_cmc"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -10.0, np.where(p["is_tech_mfg"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), 6.0, 0.0)))

    cases += [
        ("C1_2to3_DropP43", "DirC", h_c1),
        ("C2a_shigh_DropKplTheme_Plus3Only", "DirC", h_c2a),
        ("C2b_shigh_DropKplTheme_Full", "DirC", h_c2b),
        ("C2c_shigh_DropKplTheme_NT_Plus3", "DirC", h_c2c),
        ("C2d_shigh_DropKplTheme_NT_Full", "DirC", h_c2d),
        ("C3a_4to5_NT_m10_only", "DirC", h_c3a),
        ("C3b_4to5_TM_p6_only", "DirC", h_c3b),
        ("C3c_4to5_SectorRot_NTm10_TMp6", "DirC", h_c3c),
    ]

    # --- Direction D: Bundled Combinations ---
    h_a1a = {"s12_ff_old_col": "old_sw2_top_15_180"}
    h_b_pc10 = _ten_cm_hooks(delta_fn=lambda p: np.where(p["same_thm_pc_sw2_kpl"].to_numpy(bool), -10.0, 0.0))
    h_b_cmc10 = _ten_cm_hooks(delta_fn=lambda p: np.where(p["same_thm_cmc_sw2_kpl"].to_numpy(bool), -10.0, 0.0))

    cases += [
        ("D1a_C1_plus_C2a", "DirD", _merge_hooks(h_c1, h_c2a)),
        ("D1b_C1_plus_C2b", "DirD", _merge_hooks(h_c1, h_c2b)),
        ("D1c_C1_plus_C2c", "DirD", _merge_hooks(h_c1, h_c2c)),
        ("D2a_C1_C2b_C3a", "DirD", _merge_hooks(h_c1, h_c2b, h_c3a)),
        ("D2b_C1_C2b_C3c", "DirD", _merge_hooks(h_c1, h_c2b, h_c3c)),
        ("D2c_C1_C2a_C3c", "DirD", _merge_hooks(h_c1, h_c2a, h_c3c)),
        ("D3a_A1_C1_C2a", "DirD", _merge_hooks(h_a1a, h_c1, h_c2a)),
        ("D3b_A1_C1_C2b", "DirD", _merge_hooks(h_a1a, h_c1, h_c2b)),
        ("D4a_A1_Bpc10_C1_C2b", "DirD", _merge_hooks(h_a1a, h_b_pc10, h_c1, h_c2b)),
        ("D4b_A1_Bcmc10_C1_C2b", "DirD", _merge_hooks(h_a1a, h_b_cmc10, h_c1, h_c2b)),
        ("D5a_A1_Bpc10_C1_C2b_C3c", "DirD", _merge_hooks(h_a1a, h_b_pc10, h_c1, h_c2b, h_c3c)),
        ("D5b_A1_Bcmc10_C1_C2b_C3c", "DirD", _merge_hooks(h_a1a, h_b_cmc10, h_c1, h_c2b, h_c3c)),
        ("D5c_A1_Bpc10_C1_C2b_C3a", "DirD", _merge_hooks(h_a1a, h_b_pc10, h_c1, h_c2b, h_c3a)),
    ]
    return cases


def main() -> None:
    t0 = time.time()
    ctx = init_s45_context()
    sfc_df, dates, meta = attach_track4_pit_features(ctx)
    _verify_dir_b_tags(ctx, dates, meta)

    # Exact S4.5+F061 baseline
    base = ctx["base"]
    rp = base["raw_pit"]
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    from _t4_eval import _assemble_s45_f061_t4
    b2_f061, b3_f061 = _assemble_s45_f061_t4(ctx, {})
    rb2_f061 = fe.run_daybyday_forward_mirror(base["assets"], b2_f061, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    rb3_f061 = fe.run_daybyday_forward_mirror(base["assets"], b3_f061, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    # Standalone 1to2 checks for Direction A
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    st12_specs = [
        ("00_1to2_BASE_S45", None, None, None),
        ("A1a_1to2_FF_SW2", None, None, "old_sw2_top_15_180"),
        ("A1b_1to2_FF_R10b_KPL", None, None, "R10b_kpl_old"),
        ("A1c_1to2_FF_DynUnion", None, None, "dyn_old_kpl_or_sub"),
        ("A2a_SplitPos_SW2_cut10", lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -10.0, 0.0), None, None),
        ("A2a_SplitPos_SW2_cut15", lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -15.0, 0.0), None, None),
        ("A2a_SplitPos_SW2_cut22", lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -22.0, 0.0), None, None),
        ("A2b_SplitPos_SameThmSW2_cut10", lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_same_kpl"].to_numpy(bool), -10.0, 0.0), None, None),
        ("A2b_SplitPos_SameThmSW2_cut15", lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_same_kpl"].to_numpy(bool), -15.0, 0.0), None, None),
        ("A2b_SplitPos_SameThmSW2_cut22", lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_same_kpl"].to_numpy(bool), -22.0, 0.0), None, None),
        ("A3a_FF_SW2_SplitSW2_cut15", lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -15.0, 0.0), None, "old_sw2_top_15_180"),
        ("A3a_FF_SW2_SplitSW2_cut22", lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -22.0, 0.0), None, "old_sw2_top_15_180"),
        ("A3b_FF_SW2_SplitSameThm_cut15", lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_same_kpl"].to_numpy(bool), -15.0, 0.0), None, "old_sw2_top_15_180"),
    ]
    st_rows = [eval_1to2_standalone_t4(ctx, s42, nm, dfn, mfn, ff) for nm, dfn, mfn, ff in st12_specs]
    st_df = pd.DataFrame(st_rows)
    st_df.to_csv(HERE / "track4_standalone_1to2.csv", index=False)
    print("\n=== STANDALONE 1TO2 (DIR A) ===", flush=True)
    print(st_df[["tag", "21_24_n", "21_24_nav80", "25_n", "25_nav80", "26_n", "26_nav80", "5Y_n", "5Y_wr80", "5Y_avg80", "5Y_nav80", "5Y_nav120", "5Y_mdd80", "5Y_stTop1"]].to_string(index=False), flush=True)

    # Full-portfolio Gate 5 sweep
    cases = _build_cases()
    rows, diffs, case_map = [], [], {}
    for tag, grp, hooks in cases:
        case_map[tag] = hooks
        row, df_d, _ = eval_s45_f061_t4(ctx, b2_f061, rb2_f061, b3_f061, rb3_f061, tag, grp, hooks, collect_diffs=True)
        rows.append(row)
        diffs.extend(df_d)
        print(
            f"[{tag:34s}] M2={row['m2_80x']:8.2f}(120 {row['m2_120x']:8.2f}|mdd {row['m2_mdd%']:6.2f}|stC {row['m2_stCasc_code']:8.2f}|stT1 {row['m2_stTop1_code']:8.2f}|-{row['m2_drop']}/+{row['m2_add']}) "
            f"M3={row['m3_80x']:9.2f}(120 {row['m3_120x']:8.2f}|stC {row['m3_stCasc_code']:9.2f}|stT1 {row['m3_stTop1_code']:9.2f}|-{row['m3_drop']}/+{row['m3_add']}) "
            f"26={row['oos26_80x']:6.2f}(120 {row['oos26_120x']:6.2f}|stC {row['oos26_stCasc_code']:6.2f})",
            flush=True,
        )

    res_df = pd.DataFrame(rows)
    diff_df = pd.DataFrame(diffs)
    res_df.to_csv(HERE / "track4_gate5_results.csv", index=False)
    diff_df.to_csv(HERE / "track4_trade_diffs.csv", index=False)

    b_row = res_df[res_df["tag"] == "00_BASE_S45_F061"].iloc[0]
    assert abs(b_row["m2_80x"] - 39447.71) < 0.05 and abs(b_row["m3_80x"] - 142154.45) < 0.05 and abs(b_row["oos26_80x"] - 501.05) < 0.05, "BASELINE PARITY FAIL!"

    # Select ALL variants beating baseline on BOTH M2 & M3 (or stCasc), PLUS key Dir A/B/C/D reps for ArchC_k1 & trade diff audit
    beat_both = res_df[
        (res_df["tag"] != "00_BASE_S45_F061")
        & (res_df["m2_80x"] >= b_row["m2_80x"]) & (res_df["m3_80x"] >= b_row["m3_80x"])
        & ((res_df["m2_drop"] + res_df["m2_add"] + res_df["m3_drop"] + res_df["m3_add"]) > 0)
    ]["tag"].tolist()
    key_audit = list(dict.fromkeys(beat_both + [
        "A1a_1to2_FF_SW2", "A2a_1to2_SplitPos_SW2_cut15", "A2b_1to2_SplitPos_SameThmSW2_cut15",
        "B_10CM_PC_sw2_kpl_pen10", "B_10CM_CMC_sw2_kpl_pen10",
        "C1_2to3_DropP43", "C2a_shigh_DropKplTheme_Plus3Only", "C2b_shigh_DropKplTheme_Full", "C2c_shigh_DropKplTheme_NT_Plus3",
        "C3a_4to5_NT_m10_only", "C3b_4to5_TM_p6_only", "C3c_4to5_SectorRot_NTm10_TMp6",
        "D1a_C1_plus_C2a", "D1b_C1_plus_C2b", "D2a_C1_C2b_C3a", "D2b_C1_C2b_C3c",
        "D3b_A1_C1_C2b", "D4a_A1_Bpc10_C1_C2b", "D5a_A1_Bpc10_C1_C2b_C3c",
    ]))

    print(f"\n=== VARIANTS BEATING BASE ON BOTH M2 & M3 (n={len(beat_both)}): {beat_both} ===", flush=True)
    rb_k1, b2k, rb2k, b3k, rb3k = eval_archc_f061_t4(ctx, "ArchC_k1_F061_BASE", {})
    assert abs(rb_k1["m2_80x"] - 54916.29) < 0.05 and abs(rb_k1["m3_80x"] - 142800.93) < 0.05, f"ArchC BASE FAIL: {rb_k1}"
    k1_rows = [rb_k1]
    for tg in key_audit:
        if tg not in case_map:
            continue
        sub_d = diff_df[diff_df["tag"] == tg]
        print(f"\n-- Trade diffs for {tg} (n={len(sub_d)}) --", flush=True)
        if not sub_d.empty:
            print(sub_d.to_string(index=False), flush=True)
        rk1, *_ = eval_archc_f061_t4(ctx, tg, case_map[tg], b2k, rb2k, b3k, rb3k)
        k1_rows.append(rk1)

    k1_df = pd.DataFrame(k1_rows)
    k1_df.to_csv(HERE / "track4_archc_k1_parity.csv", index=False)
    print("\n=== ArchC_Full_k1 + F061 PARITY ===", flush=True)
    print(k1_df.to_string(index=False), flush=True)
    print(f"\n[Track 4 Gate 5 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_track4_supp.py — Supplementary Gate 5 checks for strict-KPL / PC_r10b & updated Dir D combos."""
from __future__ import annotations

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
T3_DIR = ROOT / "sim-portfolio/backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
W2A_DIR = ROOT / "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
for _p in (HERE, LINE23_DIR, T3_DIR, W2A_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _t4_features import attach_track4_pit_features  # noqa: E402
from _t4_eval import _assemble_s45_f061_t4, eval_archc_f061_t4, eval_s45_f061_t4  # noqa: E402
from _atomic_joint_engine import init_s45_context  # noqa: E402
from run_partA_gate5 import _ten_cm_hooks  # noqa: E402
from step2_line2_injection import _merge_hooks, _s12_mod, _s23_mod, _s45_mod  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402


def main() -> None:
    t0 = time.time()
    ctx = init_s45_context()
    attach_track4_pit_features(ctx)
    for k, pdf in ctx["pit"].items():
        pdf["same_thm_pc_sw2_kplStrict"] = pdf["is_pure_consume"].to_numpy(bool) & pdf["old_sw2_top_15_180"].to_numpy(bool) & pdf["same_kpl_wave_strict"].to_numpy(bool)
        pdf["same_thm_cmc_sw2_kplStrict"] = pdf["is_cmc"].to_numpy(bool) & pdf["old_sw2_top_15_180"].to_numpy(bool) & pdf["same_kpl_wave_strict"].to_numpy(bool)

    base = ctx["base"]; rp = base["raw_pit"]
    rk2, rk3 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a"), jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    b2, b3 = _assemble_s45_f061_t4(ctx, {})
    rb2 = fe.run_daybyday_forward_mirror(base["assets"], b2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    rb3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    h_a1a = {"s12_ff_old_col": "old_sw2_top_15_180"}
    h_a2a10 = _s12_mod(lambda p: np.where(p["zt20_dd20_bon22"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -10.0, 0.0))
    h_b_pcr10 = _ten_cm_hooks(delta_fn=lambda p: np.where(p["same_thm_pc_r10b"].to_numpy(bool), -10.0, 0.0))
    h_b_cmcr10 = _ten_cm_hooks(delta_fn=lambda p: np.where(p["same_thm_cmc_r10b"].to_numpy(bool), -10.0, 0.0))
    h_c1 = _s23_mod(lambda p: -p["f_P4_3"].to_numpy(float))
    h_c2b = {"shigh_pre": (lambda hv, psh: -hv["f_kpl_theme"].to_numpy(float), None)}
    h_c3c = _s45_mod(lambda p: np.where(p["is_cmc"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), -10.0, np.where(p["is_tech_mfg"].to_numpy(bool) & p["old_sw2_top_15_180"].to_numpy(bool), 6.0, 0.0)))

    cases: list[tuple[str, str, dict[str, Any]]] = []
    for col, nm in [("same_thm_pc_r10b", "PC_r10b"), ("same_thm_pc_sw2_kplStrict", "PC_sw2_kplStrict"), ("same_thm_cmc_sw2_kplStrict", "CMC_sw2_kplStrict")]:
        for pen in (10.0, 15.0, 25.0):
            cases.append((f"B_10CM_{nm}_pen{int(pen)}", "DirB_supp", _ten_cm_hooks(delta_fn=lambda p, _c=col, _v=pen: np.where(p[_c].to_numpy(bool), -_v, 0.0))))
        cases.append((f"B_10CM_{nm}_VETO", "DirB_supp", _ten_cm_hooks(mask_fn=lambda p, _c=col: (~p[_c].to_numpy(bool)))))
    for col, nm in [("same_thm_pc_r10b", "PC_r10b"), ("same_thm_cmc_r10b", "CMC_r10b")]:
        for pen in (10.0, 15.0):
            cases.append((f"B_10CM_SH_{nm}_pen{int(pen)}", "DirB_supp_SH", {**_ten_cm_hooks(delta_fn=lambda p, _c=col, _v=pen: np.where(p[_c].to_numpy(bool), -_v, 0.0)), "shigh_pre": (lambda hv, psh, _c=col, _v=pen: np.where(psh[_c].to_numpy(bool), -_v, 0.0), None)}))
        cases.append((f"B_10CM_SH_{nm}_VETO", "DirB_supp_SH", {**_ten_cm_hooks(mask_fn=lambda p, _c=col: (~p[_c].to_numpy(bool))), "shigh_pre": (None, lambda hv, psh, _c=col: (~psh[_c].to_numpy(bool)))}))

    cases += [
        ("D6a_A2a10_C1_C2b", "DirD_supp", _merge_hooks(h_a2a10, h_c1, h_c2b)),
        ("D6b_A2a10_C1_C2b_C3c", "DirD_supp", _merge_hooks(h_a2a10, h_c1, h_c2b, h_c3c)),
        ("D7a_A2a10_Bcmcr10b10", "DirD_supp", _merge_hooks(h_a2a10, h_b_cmcr10)),
        ("D7b_A2a10_Bpcr10b10", "DirD_supp", _merge_hooks(h_a2a10, h_b_pcr10)),
        ("D8a_Bcmcr10b10_C1_C2b_C3c", "DirD_supp", _merge_hooks(h_b_cmcr10, h_c1, h_c2b, h_c3c)),
        ("D8b_A2a10_Bcmcr10b10_C1_C2b_C3c", "DirD_supp", _merge_hooks(h_a2a10, h_b_cmcr10, h_c1, h_c2b, h_c3c)),
        ("D8c_A1a_Bcmcr10b10_C1_C2b_C3c", "DirD_supp", _merge_hooks(h_a1a, h_b_cmcr10, h_c1, h_c2b, h_c3c)),
        ("D8d_A2a10_Bpcr10b10_C1_C2b_C3c", "DirD_supp", _merge_hooks(h_a2a10, h_b_pcr10, h_c1, h_c2b, h_c3c)),
    ]

    rows, diffs, cmap = [], [], {}
    for tg, grp, hk in cases:
        cmap[tg] = hk
        row, dd, _ = eval_s45_f061_t4(ctx, b2, rb2, b3, rb3, tg, grp, hk, collect_diffs=True)
        rows.append(row); diffs.extend(dd)
        print(
            f"[{tg:34s}] M2={row['m2_80x']:8.2f}(120 {row['m2_120x']:8.2f}|stC {row['m2_stCasc_code']:8.2f}|stT1 {row['m2_stTop1_code']:8.2f}|-{row['m2_drop']}/+{row['m2_add']}) "
            f"M3={row['m3_80x']:9.2f}(120 {row['m3_120x']:8.2f}|stC {row['m3_stCasc_code']:9.2f}|stT1 {row['m3_stTop1_code']:9.2f}|-{row['m3_drop']}/+{row['m3_add']}) "
            f"26={row['oos26_80x']:6.2f}(stC {row['oos26_stCasc_code']:6.2f})",
            flush=True,
        )

    res_s = pd.DataFrame(rows)
    diff_s = pd.DataFrame(diffs)
    res_s.to_csv(HERE / "track4_supp_results.csv", index=False)
    diff_s.to_csv(HERE / "track4_supp_diffs.csv", index=False)

    rb_k1, b2k, rb2k, b3k, rb3k = eval_archc_f061_t4(ctx, "ArchC_k1_F061_BASE", {})
    beat_or_key = list(dict.fromkeys(
        res_s[(res_s["m2_80x"] >= 39447.71) & (res_s["m3_80x"] >= 142154.45)]["tag"].tolist()
        + ["B_10CM_PC_r10b_pen10", "B_10CM_PC_sw2_kplStrict_pen10", "D7a_A2a10_Bcmcr10b10", "D7b_A2a10_Bpcr10b10", "D8a_Bcmcr10b10_C1_C2b_C3c", "D8b_A2a10_Bcmcr10b10_C1_C2b_C3c"]
    ))
    k1_rows = []
    for tg in beat_or_key:
        sub_d = diff_s[diff_s["tag"] == tg]
        print(f"\n-- Supp diffs for {tg} (n={len(sub_d)}) --", flush=True)
        if not sub_d.empty:
            print(sub_d.to_string(index=False), flush=True)
        rk1, *_ = eval_archc_f061_t4(ctx, tg, cmap[tg], b2k, rb2k, b3k, rb3k)
        k1_rows.append(rk1)
    k1_s = pd.DataFrame(k1_rows)
    k1_s.to_csv(HERE / "track4_supp_archc_k1.csv", index=False)
    print("\n=== SUPP ArchC_k1 PARITY ===", flush=True)
    print(k1_s.to_string(index=False), flush=True)
    print(f"[Track 4 SUPP DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()

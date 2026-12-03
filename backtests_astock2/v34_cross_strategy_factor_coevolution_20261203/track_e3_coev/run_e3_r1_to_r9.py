#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_e3_r1_to_r9.py — Execute Rounds 1 to 9 (IS Development + VAL Checkpoints at R3/R6/R9 ONLY)
and Freeze Parameters for 「20cm 补涨」 (E3_CoEv).
Physically locked out of VAULT (>= 2025-07-01). Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

TRACK_DIR = Path(__file__).resolve().parent
LIB_DIR = TRACK_DIR.parent
sys.path.insert(0, str(LIB_DIR))
sys.path.insert(0, str(TRACK_DIR))

from _coev_engine import compute_metrics, compute_monotonicity, precompute_exit_outcomes  # noqa: E402
from scorecards_e3 import compute_e3_scorecards  # noqa: E402
from _e3_r1_to_r5 import IS_HI, IS_LO, VAL_HI, VAL_LO, exec_r1_to_r5, run_eval  # noqa: E402

E3_EXITS: dict[str, dict[str, Any]] = {
    "X16_BASE": dict(tp_intra=0.30, sl_close=-0.08, trail_arm=0.16, trail_keep=0.60, base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
    "TP25_T15_60": dict(tp_intra=0.25, sl_close=-0.08, trail_arm=0.15, trail_keep=0.60, base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
    "TP30_STALL3": dict(tp_intra=0.30, sl_close=-0.08, trail_arm=0.16, trail_keep=0.60, base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True, stall_day=3, stall_min_cum=-0.025),
    "TP32_T18_65": dict(tp_intra=0.32, sl_close=-0.08, trail_arm=0.18, trail_keep=0.65, base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
    "TP28_T14_H6": dict(tp_intra=0.28, sl_close=-0.08, trail_arm=0.14, trail_keep=0.60, base_h=6, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
    "TP35_T20_ZT13": dict(tp_intra=0.35, sl_close=-0.08, trail_arm=0.20, trail_keep=0.65, base_h=5, ext_h=9, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True),
}


def main() -> None:
    df_raw = pd.read_parquet(TRACK_DIR / "_cache/e3_is_val.parquet")
    assert str(df_raw["sig_date"].max()) <= VAL_HI, "LOCKBOX VIOLATION: VAULT data leaked into R1-R9!"
    cal_df = pd.read_parquet(TRACK_DIR / "_cache/market_cal.parquet")
    cal_iv = cal_df[cal_df["date"] <= VAL_HI].copy()
    atlas = pd.read_csv(TRACK_DIR / "factor_atlas_200plus.csv")
    ref_iv = json.loads((LIB_DIR / "_cache/ref_baselines_is_val.json").read_text(encoding="utf-8"))

    df = compute_e3_scorecards(df_raw)
    state, out_map, ledger = exec_r1_to_r5(df, cal_iv, atlas, ref_iv, TRACK_DIR)

    # --- ROUND 6: Exit Tree Surgery + VAL Checkpoint 2 ---
    out_map["EOD_X16_BASE"] = out_map["EOD_X16"]
    out_map["OPEN_X16_BASE"] = out_map["OPEN_X16"]
    for ek, cfg in E3_EXITS.items():
        if ek != "X16_BASE":
            out_map[f"EOD_{ek}"] = precompute_exit_outcomes(df, "EOD", cfg)
            out_map[f"OPEN_{ek}"] = precompute_exit_outcomes(df, "OPEN", cfg)

    thr_eod = state["best_r5_eod"]["thr"]
    thr_t1o = state["best_r5_t1o"]["thr"]
    gate_base = state["base_gate"]  # Pure tradability floor (amt>=0.35, fmv<=150), ZERO hard cuts!

    ex_diag_eod = {ek: run_eval(df, out_map, cal_iv, "EOD", ek, "sc_e3_v3_r5", thr_eod, "tie_coev", gate_base, IS_LO, IS_HI)["m"] for ek in E3_EXITS}
    ex_diag_t1o = {ek: run_eval(df, out_map, cal_iv, "OPEN", ek, "sc_e3_t1o_final", thr_t1o, "tie_coev", gate_base, IS_LO, IS_HI)["m"] for ek in E3_EXITS}
    best_ek_eod = max(E3_EXITS.keys(), key=lambda k: ex_diag_eod[k]["mult"] - abs(ex_diag_eod[k]["mdd_pct"]) * 0.02)
    best_ek_t1o = max(E3_EXITS.keys(), key=lambda k: ex_diag_t1o[k]["mult"] - abs(ex_diag_t1o[k]["mdd_pct"]) * 0.02)

    val2_eod = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e3_v3_r5", thr_eod, "tie_coev", gate_base, VAL_LO, VAL_HI, ex924=True)["m"]
    val2_t1o = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e3_t1o_final", thr_t1o, "tie_coev", gate_base, VAL_LO, VAL_HI, ex924=True)["m"]
    (TRACK_DIR / "round_6_diagnosis.md").write_text(
        f"# Round 6 诊断（卖点树手术 + VAL Checkpoint 2 · 纯打分制）\n\n"
        f"- 测试 6 组卖点树(`X16_BASE` vs `TP25` vs `STALL3` vs `TP32` vs `H6` vs `TP35`)。\n"
        f"- EOD 最优卖点树={best_ek_eod}: IS={ex_diag_eod[best_ek_eod]['mult']}x (MDD={ex_diag_eod[best_ek_eod]['mdd_pct']}%), VAL ex924={val2_eod['mult']}x。\n"
        f"- T+1 09:25 最优卖点树={best_ek_t1o}: IS={ex_diag_t1o[best_ek_t1o]['mult']}x (MDD={ex_diag_t1o[best_ek_t1o]['mdd_pct']}%), **VAL ex924={val2_t1o['mult']}x**。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 6, "name": "Exit_Tree_VAL2", "best_ek_eod": best_ek_eod, "best_ek_t1o": best_ek_t1o, "is_eod": ex_diag_eod[best_ek_eod], "val2_eod": val2_eod, "is_t1o": ex_diag_t1o[best_ek_t1o], "val2_t1o": val2_t1o})

    # --- ROUND 7: Score-Only Cap/Liq Integration & Threshold Calibration (NO hard cuts!) ---
    r7_e_cands = []
    r7_o_cands = []
    for th in (76.0, 78.0, 80.0, 82.0, 84.0):
        me = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e3_v4_r7", th, "tie_coev", gate_base, IS_LO, IS_HI)["m"]
        mo = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e3_t1o_final", th, "tie_coev", gate_base, IS_LO, IS_HI)["m"]
        if me["n"] >= 35:
            r7_e_cands.append((th, me, me["mult"] + 0.7 * me["ex3_mult"]))
        if mo["n"] >= 35:
            r7_o_cands.append((th, mo, mo["mult"] + 0.7 * mo["ex3_mult"]))
    thr_eod, r7_eod, _ = max(r7_e_cands, key=lambda x: x[2])
    thr_t1o, r7_t1o, _ = max(r7_o_cands, key=lambda x: x[2])
    (TRACK_DIR / "round_7_diagnosis.md").write_text(
        f"# Round 7 诊断（纯打分制流通市值/流动性连续加减分与阈值校准 · IS）\n\n"
        f"- 严守「全做打分制、禁硬切」：将市值(`<=65亿 +2.5 / >=100亿 -14`)、起爆涨幅(`<5% -3 / >=5% +1`)、流动性(`<0.5亿 -2.5`)全部写入 `sc_e3_v4_r7` 连续加减分。\n"
        f"- EOD IS(thr={thr_eod})={r7_eod['mult']}x (n={r7_eod['n']}, WR={r7_eod['wr_pct']}%, ex3={r7_eod['ex3_mult']}x) | T+1 09:25 IS(thr={thr_t1o})={r7_t1o['mult']}x (n={r7_t1o['n']}, WR={r7_t1o['wr_pct']}%, ex3={r7_t1o['ex3_mult']}x)。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 7, "name": "ScoreOnly_CapLiq_Thr", "thr_eod": thr_eod, "thr_t1o": thr_t1o, "is_eod": r7_eod, "is_t1o": r7_t1o})

    # --- ROUND 8: Score-Only Ecology Integration + Cooldown & +InstHold CoEv Comparison in IS ---
    eco_tests = []
    for th_e in (78.0, 80.0, 82.0, 84.0):
        for cd_s in (0, 3):
            me = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e3_final", th_e, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_s)["m"]
            mo = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e3_t1o_final", th_e, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_s)["m"]
            if me["n"] >= 35 and mo["n"] >= 35:
                # Plateau-aware score: value neighborhood stability as well
                me_m2 = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e3_final", th_e - 2.0, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_s)["m"]["mult"]
                me_p2 = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e3_final", th_e + 2.0, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_s)["m"]["mult"]
                mo_m2 = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e3_t1o_final", th_e - 2.0, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_s)["m"]["mult"]
                mo_p2 = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e3_t1o_final", th_e + 2.0, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_s)["m"]["mult"]
                obj = (me["mult"] + 0.4 * (me_m2 + me_p2) + 0.6 * me["ex3_mult"]) + 0.8 * (mo["mult"] + 0.4 * (mo_m2 + mo_p2) + 0.6 * mo["ex3_mult"])
                eco_tests.append((th_e, cd_s, me, mo, obj))
    thr_eod, cd_opt, r8_eod, r8_t1o, _ = max(eco_tests, key=lambda x: x[4])
    thr_t1o = thr_eod

    # Calibrate +InstHold variant cleanly inside IS ONLY
    inst_cands = []
    for th_i in (78.0, 80.0, 82.0, 84.0):
        mie = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e3_inst_final", th_i, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_opt)["m"]
        mio = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e3_inst_t1o_final", th_i, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_opt)["m"]
        if mie["n"] >= 35 and mio["n"] >= 35:
            inst_cands.append((th_i, mie, mio, mie["mult"] + mio["mult"] + 0.5 * (mie["ex3_mult"] + mio["ex3_mult"])))
    thr_inst, r8_inst_eod, r8_inst_t1o, _ = max(inst_cands, key=lambda x: x[3])
    (TRACK_DIR / "round_8_diagnosis.md").write_text(
        f"# Round 8 诊断（纯打分制市场生态护栏 + 合法持仓人数互哺版校准 · IS）\n\n"
        f"- 生态护栏(`eco_r10`破位/炸板/冰点)不设硬切，全部化为打分卡 `-20/-8` 扣分；止损冷却 `cd_stop={cd_opt}`。\n"
        f"- **纯无持仓版 (Pure_ScoreOnly, thr={thr_eod})**：EOD IS={r8_eod['mult']}x (n={r8_eod['n']}, WR={r8_eod['wr_pct']}%, MDD={r8_eod['mdd_pct']}%, ex3={r8_eod['ex3_mult']}x) | **T+1 09:25 IS={r8_t1o['mult']}x** (n={r8_t1o['n']}, WR={r8_t1o['wr_pct']}%, ex3={r8_t1o['ex3_mult']}x)。\n"
        f"- **含合法持仓人数互哺版 (+V3.3 fund_cnt/top50_pm, thr={thr_inst})**：EOD IS={r8_inst_eod['mult']}x (WR={r8_inst_eod['wr_pct']}%) | T+1 09:25 IS={r8_inst_t1o['mult']}x (WR={r8_inst_t1o['wr_pct']}%)。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 8, "name": "ScoreOnly_Eco_InstHold", "thr_eod": thr_eod, "thr_t1o": thr_t1o, "cd_stop": cd_opt, "is_eod": r8_eod, "is_t1o": r8_t1o, "thr_inst": thr_inst, "is_inst_eod": r8_inst_eod, "is_inst_t1o": r8_inst_t1o})

    # --- ROUND 9: ±20% Perturbation Plateau + IS Monotonicity + VAL Checkpoint 3 + FREEZE ---
    perturbs = []
    for lbl, a_m, f_m, t_off in [
        ("BASE", 0.35, 150.0, 0.0),
        ("AMT_-20%", 0.28, 150.0, 0.0),
        ("AMT_+20%", 0.42, 150.0, 0.0),
        ("FMV_-20%", 0.35, 120.0, 0.0),
        ("FMV_+20%", 0.35, 180.0, 0.0),
        ("THR_-2", 0.35, 150.0, -2.0),
        ("THR_+2", 0.35, 150.0, 2.0),
    ]:
        gp = (df["d1_amt_yi"] >= a_m).to_numpy(bool) & (df["d1_fmv_yi"] <= f_m).to_numpy(bool)
        pe = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e3_final", thr_eod + t_off, "tie_coev", gp, IS_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
        po = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e3_t1o_final", thr_t1o + t_off, "tie_coev", gp, IS_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
        perturbs.append({"label": lbl, "is_val_ex924_eod": pe, "is_val_ex924_t1o": po})

    val3_eod = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e3_final", thr_eod, "tie_coev", gate_base, VAL_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
    val3_t1o = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e3_t1o_final", thr_t1o, "tie_coev", gate_base, VAL_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
    val3_inst_eod = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e3_inst_final", thr_inst, "tie_coev", gate_base, VAL_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
    val3_inst_t1o = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e3_inst_t1o_final", thr_inst, "tie_coev", gate_base, VAL_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
    is_mono = compute_monotonicity(df[df["sig_date"] <= IS_HI], "sc_e3_final", "is_5d_eod_ret")
    is_mono_inst = compute_monotonicity(df[df["sig_date"] <= IS_HI], "sc_e3_inst_final", "is_5d_eod_ret")

    frozen = {
        "score_only_no_hard_cut": True,
        "primary_mode": "OPEN" if (r8_t1o["mult"] * val3_t1o["mult"] >= r8_eod["mult"] * val3_eod["mult"]) else "EOD",
        "eod": {"score_col": "sc_e3_final", "min_score": float(thr_eod), "tie_col": "tie_coev", "exit_key": best_ek_eod, "exit_cfg": E3_EXITS[best_ek_eod], "amt_min": 0.35, "fmv_max": 150.0, "cd_stop": int(cd_opt)},
        "t1o": {"score_col": "sc_e3_t1o_final", "min_score": float(thr_t1o), "tie_col": "tie_coev", "exit_key": best_ek_t1o, "exit_cfg": E3_EXITS[best_ek_t1o], "amt_min": 0.35, "fmv_max": 150.0, "cd_stop": int(cd_opt)},
        "inst_eod": {"score_col": "sc_e3_inst_final", "min_score": float(thr_inst), "tie_col": "tie_coev", "exit_key": best_ek_eod, "exit_cfg": E3_EXITS[best_ek_eod], "amt_min": 0.35, "fmv_max": 150.0, "cd_stop": int(cd_opt)},
        "inst_t1o": {"score_col": "sc_e3_inst_t1o_final", "min_score": float(thr_inst), "tie_col": "tie_coev", "exit_key": best_ek_t1o, "exit_cfg": E3_EXITS[best_ek_t1o], "amt_min": 0.35, "fmv_max": 150.0, "cd_stop": int(cd_opt)},
        "is_monotonicity": is_mono,
        "is_monotonicity_inst": is_mono_inst,
        "val3_eod_ex924": val3_eod, "val3_t1o_ex924": val3_t1o,
        "val3_inst_eod_ex924": val3_inst_eod, "val3_inst_t1o_ex924": val3_inst_t1o,
        "perturbs_is_val_ex924": perturbs,
    }
    (TRACK_DIR / "round_9_frozen_params.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    ledger.append({"round": 9, "name": "Plateau_Monotonicity_Freeze", "primary": frozen["primary_mode"], "val3_eod": val3_eod, "val3_t1o": val3_t1o, "is_mono_spearman": is_mono["spearman"]})
    (TRACK_DIR / "rounds_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    (TRACK_DIR / "round_9_diagnosis.md").write_text(
        f"# Round 9 诊断（±20%邻域高原 + IS分档单调性 + VAL Checkpoint 3 + 终极封板参数）\n\n"
        f"- IS 6档单调性 Spearman = **{is_mono['spearman']}** (<50={is_mono['bins']['<50']['mean_ret_pct']}% vs >=90={is_mono['bins']['>=90']['mean_ret_pct']}%)。\n"
        f"- **VAL Checkpoint 3 (ex924)**: EOD={val3_eod['mult']}x (n={val3_eod['n']}, WR={val3_eod['wr_pct']}%) | T+1 09:25={val3_t1o['mult']}x (n={val3_t1o['n']}, WR={val3_t1o['wr_pct']}%)。\n"
        f"- 参数已全锁盘至 `round_9_frozen_params.json`，主执行模式=`{frozen['primary_mode']}`，准备 Round 10 VAULT 一次性开箱验真。\n",
        encoding="utf-8",
    )
    print(f"[E3 R1-R9 Complete] Primary={frozen['primary_mode']} | IS_mono={is_mono['spearman']} | VAL3 EOD={val3_eod['mult']}x T1O={val3_t1o['mult']}x")


if __name__ == "__main__":
    main()

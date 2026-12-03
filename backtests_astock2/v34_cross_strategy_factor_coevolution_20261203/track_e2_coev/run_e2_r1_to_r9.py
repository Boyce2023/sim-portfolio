#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_e2_r1_to_r9.py — Execute Rounds 1 to 9 (100% Score-Only, ZERO extra hard cuts) for 「缩量二波」 (E2_CoEv).
Covers both Pure Zero-Holdings & Whitelisted V3.3 Inst-Chip (fund_cnt + top50_pm). Physically locked out of VAULT.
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

from _coev_engine import compute_monotonicity, precompute_exit_outcomes  # noqa: E402
from scorecards_e2 import compute_e2_scorecards  # noqa: E402
from _e2_r1_to_r5 import E2_BASE_EXIT, IS_HI, IS_LO, VAL_HI, VAL_LO, exec_r1_to_r5, run_eval  # noqa: E402

E2_EXITS: dict[str, dict[str, Any]] = {
    "BASE": E2_BASE_EXIT,
    "TP16_F8_D7": dict(tp_intra=0.16, sl_close=-0.08, trail_arm=None, trail_keep=0.60, base_h=7, ext_h=10, ext_min_cum=0.02, zt_cap_h=12, brk_low=False, extend_zt=True, stall_day=7, stall_min_cum=0.01),
    "TP20_F8_D7": dict(tp_intra=0.20, sl_close=-0.08, trail_arm=None, trail_keep=0.60, base_h=7, ext_h=10, ext_min_cum=0.02, zt_cap_h=12, brk_low=False, extend_zt=True, stall_day=7, stall_min_cum=0.01),
    "P12_TRAIL_F8": dict(tp_intra=0.35, sl_close=-0.08, trail_arm=0.12, trail_keep=0.60, base_h=8, ext_h=11, ext_min_cum=0.02, zt_cap_h=14, brk_low=False, extend_zt=True, stall_day=7, stall_min_cum=0.01),
    "TP18_F8_D8": dict(tp_intra=0.18, sl_close=-0.08, trail_arm=0.12, trail_keep=0.60, base_h=8, ext_h=11, ext_min_cum=0.02, zt_cap_h=12, brk_low=False, extend_zt=True, stall_day=7, stall_min_cum=0.01),
    "ZTU20_T14": dict(tp_intra=0.28, sl_close=-0.08, trail_arm=0.14, trail_keep=0.65, base_h=7, ext_h=10, ext_min_cum=0.02, zt_cap_h=14, brk_low=False, extend_zt=True, stall_day=7, stall_min_cum=0.01),
}


def main() -> None:
    df_raw = pd.read_parquet(TRACK_DIR / "_cache/e2_is_val.parquet")
    assert str(df_raw["sig_date"].max()) <= VAL_HI, "LOCKBOX VIOLATION"
    cal_df = pd.read_parquet(TRACK_DIR / "_cache/market_cal.parquet")
    cal_iv = cal_df[cal_df["date"] <= VAL_HI].copy()
    atlas = pd.read_csv(TRACK_DIR / "factor_atlas_200plus.csv")
    ref_iv = json.loads((LIB_DIR / "_cache/ref_baselines_is_val.json").read_text(encoding="utf-8"))

    df = compute_e2_scorecards(df_raw)
    state, out_map, ledger = exec_r1_to_r5(df, cal_iv, atlas, ref_iv, TRACK_DIR)

    # --- ROUND 6: Exit Tree Surgery + VAL Checkpoint 2 ---
    for ek, cfg in E2_EXITS.items():
        if ek != "BASE":
            out_map[f"EOD_{ek}"] = precompute_exit_outcomes(df, "EOD", cfg)
            out_map[f"OPEN_{ek}"] = precompute_exit_outcomes(df, "OPEN", cfg)

    thr_eod = state["best_r5_eod"]["thr"]
    thr_t1o = state["best_r5_t1o"]["thr"]
    gate_base = state["base_gate"]  # 100% score-only, zero extra hard cuts

    ex_diag_eod = {ek: run_eval(df, out_map, cal_iv, "EOD", ek, "sc_e2_v3_r5", thr_eod, "tie_coev", gate_base, IS_LO, IS_HI)["m"] for ek in E2_EXITS}
    ex_diag_t1o = {ek: run_eval(df, out_map, cal_iv, "OPEN", ek, "sc_e2_t1o_final", thr_t1o, "tie_coev", gate_base, IS_LO, IS_HI)["m"] for ek in E2_EXITS}
    best_ek_eod = max(E2_EXITS.keys(), key=lambda k: ex_diag_eod[k]["mult"] + 0.5 * ex_diag_eod[k]["ex3_mult"] - abs(ex_diag_eod[k]["mdd_pct"]) * 0.015)
    best_ek_t1o = max(E2_EXITS.keys(), key=lambda k: ex_diag_t1o[k]["mult"] + 0.5 * ex_diag_t1o[k]["ex3_mult"] - abs(ex_diag_t1o[k]["mdd_pct"]) * 0.015)

    val2_eod = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e2_v3_r5", thr_eod, "tie_coev", gate_base, VAL_LO, VAL_HI, ex924=True)["m"]
    val2_t1o = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e2_t1o_final", thr_t1o, "tie_coev", gate_base, VAL_LO, VAL_HI, ex924=True)["m"]
    (TRACK_DIR / "round_6_diagnosis.md").write_text(
        f"# Round 6 诊断（卖点树手术 + VAL Checkpoint 2 · 全打分制）\n\n"
        f"- 测试 6 组卖点树(`BASE` vs `TP16_F8_D7` vs `TP20_F8_D7` vs `P12_TRAIL_F8` vs `TP18_F8_D8` vs `ZTU20_T14`)。\n"
        f"- EOD 最优卖点树={best_ek_eod}: IS={ex_diag_eod[best_ek_eod]['mult']}x (MDD={ex_diag_eod[best_ek_eod]['mdd_pct']}%), VAL ex924={val2_eod['mult']}x。\n"
        f"- T+1 09:25 最优卖点树={best_ek_t1o}: IS={ex_diag_t1o[best_ek_t1o]['mult']}x (MDD={ex_diag_t1o[best_ek_t1o]['mdd_pct']}%), **VAL ex924={val2_t1o['mult']}x**。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 6, "name": "Exit_Tree_VAL2", "best_ek_eod": best_ek_eod, "best_ek_t1o": best_ek_t1o, "is_eod": ex_diag_eod[best_ek_eod], "val2_eod": val2_eod, "is_t1o": ex_diag_t1o[best_ek_t1o], "val2_t1o": val2_t1o})

    # --- ROUND 7: Score-Only Pullback / Board / Liquidity Calibration in IS ---
    r7_e = [(th, run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e2_v4_r7", th, "tie_coev", gate_base, IS_LO, IS_HI)["m"]) for th in (82.0, 84.0, 86.0, 88.0)]
    r7_o = [(th, run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e2_t1o_final", th, "tie_coev", gate_base, IS_LO, IS_HI)["m"]) for th in (82.0, 84.0, 86.0, 88.0)]
    thr_eod, r7_eod = max([x for x in r7_e if x[1]["n"] >= 30], key=lambda x: x[1]["mult"] + 0.6 * x[1]["ex3_mult"])
    thr_t1o, r7_t1o = max([x for x in r7_o if x[1]["n"] >= 30], key=lambda x: x[1]["mult"] + 0.6 * x[1]["ex3_mult"])
    (TRACK_DIR / "round_7_diagnosis.md").write_text(
        f"# Round 7 诊断（纯打分制板型/流动性/回踩甜点校准 · IS）\n\n"
        f"- 零硬切：20cm(-20分)/次新<180d(-10分)/流动性<0.8亿(-6分) 与回踩深度(-16%甜点)全并入打分卡。\n"
        f"- EOD IS(thr={thr_eod})={r7_eod['mult']}x (n={r7_eod['n']}, WR={r7_eod['wr_pct']}%) | T+1 09:25 IS(thr={thr_t1o})={r7_t1o['mult']}x (n={r7_t1o['n']}, WR={r7_t1o['wr_pct']}%)。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 7, "name": "ScoreOnly_BoardLiq_Thr", "thr_eod": thr_eod, "thr_t1o": thr_t1o, "is_eod": r7_eod, "is_t1o": r7_t1o})

    # --- ROUND 8: Score-Only Ecology Integration + Cooldown & +InstHold CoEv Calibration in IS ---
    eco_tests = []
    for th_e in (84.0, 86.0, 88.0):
        for cd_s in (0, 3):
            me = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e2_final", th_e, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_s)["m"]
            mo = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e2_t1o_final", th_e, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_s)["m"]
            if me["n"] >= 30 and mo["n"] >= 30:
                me_m2 = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e2_final", th_e - 2.0, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_s)["m"]["mult"]
                mo_m2 = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e2_t1o_final", th_e - 2.0, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_s)["m"]["mult"]
                obj = (me["mult"] + 0.4 * me_m2 + 0.5 * me["ex3_mult"]) + (mo["mult"] + 0.4 * mo_m2 + 0.5 * mo["ex3_mult"])
                eco_tests.append((th_e, cd_s, me, mo, obj))
    thr_fin, cd_opt, r8_eod, r8_t1o, _ = max(eco_tests, key=lambda x: x[4])
    thr_eod = thr_t1o = thr_fin

    inst_cands = []
    for th_i in (84.0, 86.0, 88.0):
        mie = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e2_inst_final", th_i, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_opt)["m"]
        mio = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e2_inst_t1o_final", th_i, "tie_coev", gate_base, IS_LO, IS_HI, cd_stop=cd_opt)["m"]
        if mie["n"] >= 30 and mio["n"] >= 30:
            inst_cands.append((th_i, mie, mio, mie["mult"] + mio["mult"] + 0.5 * (mie["ex3_mult"] + mio["ex3_mult"])))
    thr_inst, r8_inst_eod, r8_inst_t1o, _ = max(inst_cands, key=lambda x: x[3])
    (TRACK_DIR / "round_8_diagnosis.md").write_text(
        f"# Round 8 诊断（全打分制市场生态护栏 + 合法持仓人数互哺版校准 · IS）\n\n"
        f"- 生态护栏(`d9_mkt_zb_rate`/`d9_chinext_vs_ma20`)全写成打分加减项；止损冷却 `cd_stop={cd_opt}`。\n"
        f"- **纯无持仓版 (Pure_ScoreOnly, thr={thr_fin})**：EOD IS={r8_eod['mult']}x (n={r8_eod['n']}, WR={r8_eod['wr_pct']}%) | **T+1 09:25 IS={r8_t1o['mult']}x** (n={r8_t1o['n']}, WR={r8_t1o['wr_pct']}%, MDD={r8_t1o['mdd_pct']}%)。\n"
        f"- **含合法持仓人数互哺版 (+V3.3 fund_cnt/top50_pm, thr={thr_inst})**：EOD IS={r8_inst_eod['mult']}x (WR={r8_inst_eod['wr_pct']}%) | T+1 09:25 IS={r8_inst_t1o['mult']}x (WR={r8_inst_t1o['wr_pct']}%)。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 8, "name": "ScoreOnly_Eco_InstHold", "thr": thr_fin, "cd_stop": cd_opt, "is_eod": r8_eod, "is_t1o": r8_t1o, "thr_inst": thr_inst, "is_inst_eod": r8_inst_eod, "is_inst_t1o": r8_inst_t1o})

    # --- ROUND 9: ±20% Perturbation Plateau + IS Monotonicity + VAL Checkpoint 3 + FREEZE ---
    perturbs = []
    for lbl, a_m, t_off in [
        ("BASE", 0.50, 0.0), ("AMT_-20%", 0.40, 0.0), ("AMT_+20%", 0.60, 0.0),
        ("THR_-2", 0.50, -2.0), ("THR_+2", 0.50, 2.0),
        ("SHRINK_STRICT", 0.50, 0.0), ("FMV_LE120", 0.50, 0.0),
    ]:
        gp = (df["d1_amt_yi"] >= a_m).to_numpy(bool)
        if lbl == "SHRINK_STRICT":
            gp = gp & (df["e2_shrink_vs_pk"] <= 0.45).to_numpy(bool)
        elif lbl == "FMV_LE120":
            gp = gp & (df["d1_fmv_yi"] <= 120.0).to_numpy(bool)
        pe = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e2_final", thr_eod + t_off, "tie_coev", gp, IS_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
        po = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e2_t1o_final", thr_t1o + t_off, "tie_coev", gp, IS_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
        perturbs.append({"label": lbl, "is_val_ex924_eod": pe, "is_val_ex924_t1o": po})

    val3_eod = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e2_final", thr_eod, "tie_coev", gate_base, VAL_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
    val3_t1o = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e2_t1o_final", thr_t1o, "tie_coev", gate_base, VAL_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
    val3_inst_eod = run_eval(df, out_map, cal_iv, "EOD", best_ek_eod, "sc_e2_inst_final", thr_inst, "tie_coev", gate_base, VAL_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
    val3_inst_t1o = run_eval(df, out_map, cal_iv, "OPEN", best_ek_t1o, "sc_e2_inst_t1o_final", thr_inst, "tie_coev", gate_base, VAL_LO, VAL_HI, cd_stop=cd_opt, ex924=True)["m"]
    is_mono = compute_monotonicity(df[df["sig_date"] <= IS_HI], "sc_e2_final", "is_5d_eod_ret")
    is_mono_inst = compute_monotonicity(df[df["sig_date"] <= IS_HI], "sc_e2_inst_final", "is_5d_eod_ret")

    frozen = {
        "score_only_no_hard_cut": True,
        "primary_mode": "OPEN" if (r8_t1o["mult"] * val3_t1o["mult"] >= r8_eod["mult"] * val3_eod["mult"]) else "EOD",
        "eod": {"score_col": "sc_e2_final", "min_score": float(thr_eod), "tie_col": "tie_coev", "exit_key": best_ek_eod, "exit_cfg": E2_EXITS[best_ek_eod], "amt_min": 0.50, "cd_stop": int(cd_opt)},
        "t1o": {"score_col": "sc_e2_t1o_final", "min_score": float(thr_t1o), "tie_col": "tie_coev", "exit_key": best_ek_t1o, "exit_cfg": E2_EXITS[best_ek_t1o], "amt_min": 0.50, "cd_stop": int(cd_opt)},
        "inst_eod": {"score_col": "sc_e2_inst_final", "min_score": float(thr_inst), "tie_col": "tie_coev", "exit_key": best_ek_eod, "exit_cfg": E2_EXITS[best_ek_eod], "amt_min": 0.50, "cd_stop": int(cd_opt)},
        "inst_t1o": {"score_col": "sc_e2_inst_t1o_final", "min_score": float(thr_inst), "tie_col": "tie_coev", "exit_key": best_ek_t1o, "exit_cfg": E2_EXITS[best_ek_t1o], "amt_min": 0.50, "cd_stop": int(cd_opt)},
        "is_monotonicity": is_mono,
        "is_monotonicity_inst": is_mono_inst,
        "val3_eod_ex924": val3_eod, "val3_t1o_ex924": val3_t1o,
        "val3_inst_eod_ex924": val3_inst_eod, "val3_inst_t1o_ex924": val3_inst_t1o,
        "perturbs_is_val_ex924": perturbs,
    }
    (TRACK_DIR / "round_9_frozen_params.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    ledger.append({"round": 9, "name": "Plateau_Monotonicity_Freeze", "primary": frozen["primary_mode"], "val3_eod": val3_eod, "val3_t1o": val3_t1o, "val3_inst_eod": val3_inst_eod, "val3_inst_t1o": val3_inst_t1o, "is_mono_spearman": is_mono["spearman"]})
    (TRACK_DIR / "rounds_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    (TRACK_DIR / "round_9_diagnosis.md").write_text(
        f"# Round 9 诊断（±20%邻域高原 + IS分档单调性 + VAL Checkpoint 3 + 终极封板参数）\n\n"
        f"- IS 6档单调性 Spearman = **{is_mono['spearman']}** (<50={is_mono['bins']['<50']['mean_ret_pct']}% vs >=90={is_mono['bins']['>=90']['mean_ret_pct']}%) | 含持仓版 Spearman = **{is_mono_inst['spearman']}** (>=90={is_mono_inst['bins']['>=90']['mean_ret_pct']}%)。\n"
        f"- **VAL Checkpoint 3 (ex924)**: Pure EOD={val3_eod['mult']}x / **T+1 09:25={val3_t1o['mult']}x** | +Inst EOD={val3_inst_eod['mult']}x / T+1={val3_inst_t1o['mult']}x。\n"
        f"- 参数已全锁盘至 `round_9_frozen_params.json`，主执行模式=`{frozen['primary_mode']}`，准备 Round 10 VAULT 一次性开箱验真。\n",
        encoding="utf-8",
    )
    print(f"[E2 R1-R9 Complete] Primary={frozen['primary_mode']} | IS_mono={is_mono['spearman']}/{is_mono_inst['spearman']} | VAL3 EOD={val3_eod['mult']}x T1O={val3_t1o['mult']}x | Inst T1O={val3_inst_t1o['mult']}x")


if __name__ == "__main__":
    main()

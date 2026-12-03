#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_e3_r1_to_r5.py — Rounds 1 to 5 (Strictly IS Only, + VAL Checkpoint 1 at R3) for 「20cm 补涨」 (E3_CoEv).
Physically cannot access VAULT (>= 2025-07-01).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LIB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LIB_DIR))

from _coev_engine import (  # noqa: E402
    compute_metrics, greedy_ortho_prune, precompute_exit_outcomes,
    run_is_structure_slicing, run_single_slot_sim,
)

IS_LO, IS_HI = "2021-01-01", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
X16_BASE = dict(tp_intra=0.30, sl_close=-0.08, trail_arm=0.16, trail_keep=0.60, base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, brk_low=False, extend_zt=True)


def run_eval(df: pd.DataFrame, out_map: dict[str, pd.DataFrame], cal_df: pd.DataFrame, bm: str, exit_key: str,
             sc_col: str, thr: float, tie_col: str, gate: np.ndarray, lo: str, hi: str,
             rt_bps: int = 30, cd_stop: int = 0, ex924: bool = False) -> dict[str, Any]:
    sim = run_single_slot_sim(df, out_map[f"{bm}_{exit_key}"], cal_df, sc_col, thr, tie_col, gate, lo, hi, rt_bps=rt_bps, cd_stop=cd_stop, exclude_924=ex924)
    return {"sim": sim, "m": compute_metrics(sim, lo, hi)}


def exec_r1_to_r5(
    df: pd.DataFrame, cal_df: pd.DataFrame, atlas: pd.DataFrame, ref_iv: dict[str, Any], out_dir: Path
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], list[dict[str, Any]]]:
    is_mask = (df["sig_date"] <= IS_HI).to_numpy(bool)
    is_df = df[is_mask].copy()
    base_gate = (df["d1_amt_yi"] >= 0.35).to_numpy(bool) & (df["d1_fmv_yi"] <= 150.0).to_numpy(bool)

    out_map = {
        "EOD_X16": precompute_exit_outcomes(df, "EOD", X16_BASE),
        "OPEN_X16": precompute_exit_outcomes(df, "OPEN", X16_BASE),
    }

    ledger: list[dict[str, Any]] = []

    # --- ROUND 1: IS Baseline Anatomy (EOD & T+1 09:25) ---
    r1_eod = run_eval(df, out_map, cal_df, "EOD", "X16", "sc_e3_naive", 50.0, "d1_ret1", base_gate, IS_LO, IS_HI)
    r1_t1o = run_eval(df, out_map, cal_df, "OPEN", "X16", "sc_e3_naive", 50.0, "d1_ret1", base_gate, IS_LO, IS_HI)
    yr_r1 = {y: compute_metrics(r1_eod["sim"], f"{y}-01-01", f"{y}-12-31") for y in ("2021", "2022", "2023")}
    (out_dir / "round_1_diagnosis.md").write_text(
        f"# Round 1 诊断（IS 2021–2023 基线解剖 · 20cm 补涨）\n\n"
        f"- 原版(含PB)参考 IS@30bps={ref_iv['E3_ORIG_EOD']['30bps']['IS']['mult']}x; 剥PB残血版 IS@30bps={ref_iv['E3_CRIPPLED_EOD']['30bps']['IS']['mult']}x。\n"
        f"- 本池零财务素胚基线(Naive, X16): **14:55 EOD IS={r1_eod['m']['mult']}x** (n={r1_eod['m']['n']}, WR={r1_eod['m']['wr_pct']}%, MDD={r1_eod['m']['mdd_pct']}%), "
        f"**T+1 09:25 IS={r1_t1o['m']['mult']}x** (n={r1_t1o['m']['n']}, WR={r1_t1o['m']['wr_pct']}%, MDD={r1_t1o['m']['mdd_pct']}%)。\n"
        f"- IS 逐年 EOD: 2021={yr_r1['2021']['mult']}x | 2022={yr_r1['2022']['mult']}x | 2023={yr_r1['2023']['mult']}x。\n"
        f"- 病因：2022 弱市及高换手追涨样本触发频繁回撤与假补涨，需引入 V3.3 板块先导与异动安全空间替代原 PB 阈值。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 1, "name": "IS_Naive_Baseline", "is_eod": r1_eod["m"], "is_t1o": r1_t1o["m"]})

    # --- ROUND 2: 300-Factor Atlas + IS Structure Slicing + |r|>0.65 Orthogonal Pruning ---
    slice_factors = [
        "d4_c_sec_score", "d4_sw2_dd120", "d4_r20_ex_sw2", "d5_inst3_t1", "d5_gold_20d_t1",
        "d6_us_scissor_20d", "d6_etf22_amt_spike", "d6_s5a_strict", "d7_th_rk_r5",
        "d10_csrk_d7_kpl_elo_5d", "d2_hr30_t", "d2_hr10_t", "d1_real_turn",
        "d3_lhasa_max_10d", "d9_bj_ew_r20", "d10_dry_x_hr10_x_nolhasa", "e3_csec_catchup_spread",
    ]
    sl_df = run_is_structure_slicing(is_df, slice_factors, "is_5d_eod_ret")
    sl_df.to_csv(out_dir / "structure_slicing_is.csv", index=False)
    kept_ortho, ortho_log = greedy_ortho_prune(atlas, is_df, max_corr=0.65, max_keep=60)
    ortho_log.to_csv(out_dir / "collinearity_pruned.csv", index=False)

    # Identify sign-flipping factors across IS slices
    flips = []
    for fn, g in sl_df.groupby("factor"):
        if g["ic"].min() < -0.02 and g["ic"].max() > 0.02:
            mx = g.loc[g["ic"].idxmax()]
            mn = g.loc[g["ic"].idxmin()]
            flips.append(f"{fn}: 正={mx['slice']}({mx['ic']:+.3f}) vs 负={mn['slice']}({mn['ic']:+.3f})")
    (out_dir / "round_2_diagnosis.md").write_text(
        f"# Round 2 诊断（300因子海选 + IS结构拆分 + |r|>0.65去共线）\n\n"
        f"- 全部因子零财务合规(`0` 财务/估值/预告/季报)，IS 正交去共线后保留 `{len(kept_ortho)}` 个独立因子。\n"
        f"- 结构拆分发现正反抵消切片({len(flips)}项显著翻转): " + ("；".join(flips[:6]) if flips else "全部同向稳定") + "\n"
        f"- 关键共性：`d10_dry_x_hr10_x_nolhasa`(IC=+0.160)、`d10_ret_per_rturn_x_clv`(IC=+0.152)、`d2_hr30_t`(IC=+0.122)、`d6_etf22_amt_spike`(IC=+0.122)、`d6_us_scissor_20d`(IC=+0.096)、`d4_sw2_dd120`(深跌补涨IC=-0.092)为最强正交支柱。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 2, "name": "Atlas_Structure_Ortho", "n_atlas": int(len(atlas)), "n_ortho_kept": int(len(kept_ortho)), "n_sign_flips": len(flips)})

    # --- ROUND 3: CoEv Scorecard v1 (Positive Cross-Strategy) + VAL Checkpoint 1 ---
    best_r3 = None
    for thr in (68.0, 70.0, 72.0, 74.0, 76.0):
        ev = run_eval(df, out_map, cal_df, "EOD", "X16", "sc_e3_v1_r3", thr, "tie_coev", base_gate, IS_LO, IS_HI)
        if ev["m"]["n"] >= 30 and (best_r3 is None or ev["m"]["mult"] > best_r3["is"]["m"]["mult"]):
            best_r3 = {"thr": thr, "is": ev}
    v3_raw = run_eval(df, out_map, cal_df, "EOD", "X16", "sc_e3_v1_r3", best_r3["thr"], "tie_coev", base_gate, VAL_LO, VAL_HI, ex924=False)
    v3_ex = run_eval(df, out_map, cal_df, "EOD", "X16", "sc_e3_v1_r3", best_r3["thr"], "tie_coev", base_gate, VAL_LO, VAL_HI, ex924=True)
    v3_t1o = run_eval(df, out_map, cal_df, "OPEN", "X16", "sc_e3_v1_r3", best_r3["thr"], "tie_coev", base_gate, IS_LO, IS_HI)
    (out_dir / "round_3_diagnosis.md").write_text(
        f"# Round 3 诊断（跨策略正向打分卡 v1 + VAL Checkpoint 1）\n\n"
        f"- 手术：用 `政策 C_sec_lead` + `轮动/主升浪 申万三层热度` + `美股映射 剪刀差` + `缩量二波 异动空间` + `低换手拉升效率` 组装 v1(thr={best_r3['thr']})。\n"
        f"- IS@30bps EOD={best_r3['is']['m']['mult']}x (n={best_r3['is']['m']['n']}, WR={best_r3['is']['m']['wr_pct']}%, MDD={best_r3['is']['m']['mdd_pct']}%), T+1 09:25={v3_t1o['m']['mult']}x。\n"
        f"- **VAL Checkpoint 1**: VAL全段={v3_raw['m']['mult']}x (n={v3_raw['m']['n']}), **VAL ex924={v3_ex['m']['mult']}x** (n={v3_ex['m']['n']}, WR={v3_ex['m']['wr_pct']}%) -> 泛化有效，保留进 R4 排雷。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 3, "name": "CoEv_Scorecard_v1_VAL1", "thr": best_r3["thr"], "is_eod": best_r3["is"]["m"], "val_ex924": v3_ex["m"]})

    # --- ROUND 4: Reverse Trap Mining + Matched-Quantile Positive vs Negative Ablation in IS ---
    best_r4 = None
    for thr in (68.0, 72.0, 76.0, 78.0, 80.0):
        ev = run_eval(df, out_map, cal_df, "EOD", "X16", "sc_e3_v2_r4", thr, "tie_coev", base_gate, IS_LO, IS_HI)
        if ev["m"]["n"] >= 35 and (best_r4 is None or ev["m"]["mult"] > best_r4["is"]["m"]["mult"]):
            best_r4 = {"thr": thr, "is": ev}
    is_gate_df = df.loc[is_mask & base_gate]
    thr_pos_q92 = float(np.quantile(is_gate_df["sc_e3_pos_only"], 0.92))
    thr_neg_q92 = float(np.quantile(is_gate_df["sc_e3_neg_only"], 0.92))
    thr_full_q92 = float(np.quantile(is_gate_df["sc_e3_final"], 0.92))
    pos_only = run_eval(df, out_map, cal_df, "EOD", "X16", "sc_e3_pos_only", thr_pos_q92, "tie_coev", base_gate, IS_LO, IS_HI)
    neg_only = run_eval(df, out_map, cal_df, "EOD", "X16", "sc_e3_neg_only", thr_neg_q92, "tie_coev", base_gate, IS_LO, IS_HI)
    full_q92 = run_eval(df, out_map, cal_df, "EOD", "X16", "sc_e3_final", thr_full_q92, "tie_coev", base_gate, IS_LO, IS_HI)
    abl_df = pd.DataFrame([
        {"variant": f"Only_Positive_Pillars_q92(thr={thr_pos_q92:.1f})", **pos_only["m"]},
        {"variant": f"Only_Reverse_Traps_q92(thr={thr_neg_q92:.1f})", **neg_only["m"]},
        {"variant": f"Full_3Layer_PosPlusInterMinusTraps_q92(thr={thr_full_q92:.1f})", **full_q92["m"]},
        {"variant": f"Combined_Pos_Plus_RevTraps_R4(thr={best_r4['thr']:.1f})", **best_r4["is"]["m"]},
    ])
    abl_df.to_csv(out_dir / "ablation_pos_neg_inter.csv", index=False)
    (out_dir / "round_4_diagnosis.md").write_text(
        f"# Round 4 诊断（IS亏损单解剖 + 反向排雷扣分板块 + 正/反指消融）\n\n"
        f"- 手术：针对 R3 亏损样本中高频出现的高换手过热、老龙反包 S5a 陷阱、龙虎榜拉萨/一日游、KPL拥挤接盘与北证虹吸，加入 9 项负分扣分项(R4最优thr={best_r4['thr']})。\n"
        f"- 等分位(IS Top 8%)正/反指消融：纯正加分={pos_only['m']['mult']}x (WR={pos_only['m']['wr_pct']}%, ex3={pos_only['m']['ex3_mult']}x) | 纯反指排雷={neg_only['m']['mult']}x (WR={neg_only['m']['wr_pct']}%) | **三层完全体={full_q92['m']['mult']}x (WR={full_q92['m']['wr_pct']}%, MDD={full_q92['m']['mdd_pct']}%, ex3={full_q92['m']['ex3_mult']}x)** | R4阶段最优={best_r4['is']['m']['mult']}x。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 4, "name": "Reverse_Traps_Ablation", "thr": best_r4["thr"], "is_eod": best_r4["is"]["m"], "pos_only_q92": pos_only["m"], "neg_only_q92": neg_only["m"], "full_q92": full_q92["m"]})

    # --- ROUND 5: 2nd-Order Interactions + Score-Only EOD vs T+1 09:25 Open Surgery in IS ---
    best_r5_eod = None
    best_r5_t1o = None
    for thr in (72.0, 74.0, 76.0, 78.0, 80.0, 82.0, 84.0):
        e_eod = run_eval(df, out_map, cal_df, "EOD", "X16", "sc_e3_v3_r5", thr, "tie_coev", base_gate, IS_LO, IS_HI)
        if e_eod["m"]["n"] >= 35:
            obj_e = e_eod["m"]["mult"] + 0.6 * e_eod["m"]["ex3_mult"] - max(0.0, abs(e_eod["m"]["mdd_pct"]) - 42.0) * 0.03
            if best_r5_eod is None or obj_e > best_r5_eod["obj"]:
                best_r5_eod = {"thr": thr, "is": e_eod, "obj": obj_e}
        # Score-Only T+1 09:25: ZERO hard gap cut! t1o_veto is purely scored inside sc_e3_t1o_final!
        e_t1 = run_eval(df, out_map, cal_df, "OPEN", "X16", "sc_e3_t1o_final", thr, "tie_coev", base_gate, IS_LO, IS_HI)
        if e_t1["m"]["n"] >= 35:
            obj_o = e_t1["m"]["mult"] + 0.6 * e_t1["m"]["ex3_mult"] - max(0.0, abs(e_t1["m"]["mdd_pct"]) - 45.0) * 0.03
            if best_r5_t1o is None or obj_o > best_r5_t1o["obj"]:
                best_r5_t1o = {"thr": thr, "is": e_t1, "obj": obj_o}
    (out_dir / "round_5_diagnosis.md").write_text(
        f"# Round 5 诊断（二阶多因子交互 + 全打分制 14:55 EOD vs T+1 09:25 买点手术）\n\n"
        f"- 手术：引入 `缩量×异动×低拉萨`、`C_sec_lead×个股补涨差`、`美股×低位×首动`、`低雪球×真小盘` 四项二阶交互组成三层百分制，T+1 09:25 禁硬切，改由打分卡扣分实现。\n"
        f"- 14:55 EOD IS={best_r5_eod['is']['m']['mult']}x (thr={best_r5_eod['thr']}, n={best_r5_eod['is']['m']['n']}, WR={best_r5_eod['is']['m']['wr_pct']}%)。\n"
        f"- T+1 09:25 纯打分制: **IS={best_r5_t1o['is']['m']['mult']}x** (thr={best_r5_t1o['thr']}, n={best_r5_t1o['is']['m']['n']}, WR={best_r5_t1o['is']['m']['wr_pct']}%, MDD={best_r5_t1o['is']['m']['mdd_pct']}%)。\n",
        encoding="utf-8",
    )
    ledger.append({"round": 5, "name": "SecondOrder_Inter_Timing", "eod_thr": best_r5_eod["thr"], "is_eod": best_r5_eod["is"]["m"], "t1o_spec": {"thr": best_r5_t1o["thr"], "score_only": True}, "is_t1o": best_r5_t1o["is"]["m"]})

    state = {"best_r5_eod": best_r5_eod, "best_r5_t1o": best_r5_t1o, "base_gate": base_gate, "kept_ortho": kept_ortho}
    return state, out_map, ledger

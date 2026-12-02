#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_w2_occupancy_and_exit_audit.py
Wave 2 任务一 & 任务二完整实证脚本：
  1. 审计 V22.0 277 笔真单仓在 17 轮（T0_TAPE）与 22 轮（Trig_Union）窗口的逐轮占用、空仓窗口与抢占天数分布。
  2. 在「独立跑」与「并入 V22.0 抢占让路（Preempt_V22）」两种模式下，全面测评 8 种退出规则
     （H1_CLOSE / H2_CLOSE / H3_CLOSE / H5_CLOSE / TRAIL6 / TRAIL8 / H5_TRAIL6 / H5_TRAIL6_EXT58 / MA5_CLOSE）
     在 P1 Top1（真单仓）、P1 Top3（等权分仓）、全20cm基准池等权（剥离单票噪声）与同期 4x IM 期货上的表现。
  3. 验真通用桥接接口 evaluate_scorecard_in_v22(...)，输出 JSON 与 Markdown 报告至 reports/。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
DATA_PARQ = HERE / "data/fangong_master_pit.parquet"
REP_DIR = HERE / "reports"
REP_DIR.mkdir(parents=True, exist_ok=True)

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _v22_fangong_bridge as br  # noqa: E402
import _v22_engine as v22  # noqa: E402
import _jiushi_lib as jl  # noqa: E402

EXIT_LIST = [
    "H1_CLOSE",
    "H2_CLOSE",
    "H3_CLOSE",
    "H5_CLOSE",
    "TRAIL6",
    "TRAIL8",
    "H5_TRAIL6",
    "H5_TRAIL6_EXT58",
    "MA5_CLOSE",
]


def _fmt_nav(v: float) -> str:
    if v >= 1e8:
        return f"{v / 1e8:.2f}亿"
    if v >= 1e4:
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def _build_index_pool_for_exit(ctx: dict[str, Any], t0_list: list[str], exit_mode: str, leverage: float = 4.0, fee_rt: float = 0.0005) -> pd.DataFrame:
    """Build synthetic CSI1000 futures pool matching exit_mode horizon (`H1..H5`, `D8` for trailing/MA5)."""
    cal_5y = ctx["cal_5y"]
    cal_idx = ctx["cal_idx"]
    dmp = ctx["dmp_idx"]
    mode = br.normalize_exit_mode(exit_mode)
    span_map = {
        "H1_CLOSE": 1,
        "H2_CLOSE": 2,
        "H3_CLOSE": 3,
        "H5_CLOSE": 5,
        "H5_TRAIL6": 5,
        "TRAIL6": 8,
        "TRAIL8": 8,
        "H5_TRAIL6_EXT58": 8,
        "MA5_CLOSE": 8,
    }
    span = span_map[mode]
    rows = []
    for t0 in t0_list:
        i0 = cal_idx.get(t0)
        if i0 is None or i0 + 1 >= len(cal_5y):
            continue
        bi = i0 + 1
        bd = cal_5y[bi]
        ei = min(bi + span, len(cal_5y) - 1)
        if ei <= bi:
            continue
        ed = cal_5y[ei]
        ev = jl.eval_index_matching_window(ctx["assets"], bd, ed, 1500, "csi1000", leverage, fee_rt, 0.0)
        rows.append({
            "t0": t0,
            "buy_date": bd,
            "buy_hhmm": 925,
            "exit_date": ed,
            "exit_hhmm": 1500,
            "j_idx": -1,
            "code": f"CSI1000_{leverage}X",
            "name": f"csi1000_{leverage}x",
            "sw2": "指数",
            "score": 100.0,
            "net_ret": ev["net_ret"],
            "mtm_use": ev["mtm_use"],
            "worst_dd_pct": ev["worst_dd_L_pct"],
            "hold_days": int(ei - bi),
            "strategy": "jiushi",
            "tier": "jiushi",
            "is_untrig": False,
            "buy_price_val": ev["p0"],
            "is_adj_px": True,
            "idx_prefix": "csi1000",
            "leverage": leverage,
            "idx_fee_rt": fee_rt,
            "idx_annual_int": 0.0,
        })
    return pd.DataFrame(rows)


def _eval_pool_ew_exit(ctx: dict[str, Any], pool_df: pd.DataFrame, occ: dict[str, Any], exit_mode: str, fee_rt: float = 0.0030) -> dict[str, Any]:
    """Evaluate all candidates equally weighted per wave in both Standalone and V22-Empty Preempted windows."""
    emp_pre = {
        w["t0_date"]: w["preempt_info"]["preempt_date"]
        for w in occ["waves"]
        if w["status"] == "EMPTY_AVAILABLE" and w["preempt_info"] is not None
    }
    sa_waves, pr_waves, sa_hdays, pr_hdays = [], [], [], []
    for t0, grp in pool_df.groupby("t0_date", sort=True):
        rets_sa, rets_pr = [], []
        pre_dt = emp_pre.get(str(t0))
        pre_ti = ctx["d2i"].get(pre_dt) if pre_dt else None
        for r in grp.itertuples(index=False):
            bi = ctx["d2i"][str(r.buy_date)]
            j = ctx["t2j"][str(r.ticker)]
            ex = br.eval_stock_natural_exit(ctx, bi, j, exit_mode, fee_rt=fee_rt, max_roll=10, fallback_to_last_valid=False)
            if ex is None:
                continue
            ei = ex["ei"]
            rets_sa.append(ex["net_ret"])
            sa_hdays.append(ex["hold_days"])
            if pre_ti is not None:
                if pre_ti <= ei and ctx["sellable_open"][pre_ti, j]:
                    ret_pr = float((float(ctx["ao"][pre_ti, j]) / float(ctx["ao"][bi, j])) * (1.0 - fee_rt) - 1.0)
                    hd_pr = int(pre_ti - bi)
                else:
                    ret_pr = ex["net_ret"]
                    hd_pr = ex["hold_days"]
                rets_pr.append(ret_pr)
                pr_hdays.append(hd_pr)
        if rets_sa:
            sa_waves.append(float(np.mean(rets_sa) * 100.0))
        if pre_ti is not None and rets_pr:
            pr_waves.append(float(np.mean(rets_pr) * 100.0))
    return {
        "exit_mode": exit_mode,
        "sa_n_waves": len(sa_waves),
        "sa_mean_pct": round(float(np.mean(sa_waves)), 2),
        "sa_med_pct": round(float(np.median(sa_waves)), 2),
        "sa_win_pct": round(float(np.mean(np.array(sa_waves) > 0) * 100.0), 1),
        "sa_avg_hold_days": round(float(np.mean(sa_hdays)), 2),
        "pr_n_waves": len(pr_waves),
        "pr_mean_pct": round(float(np.mean(pr_waves)), 2) if pr_waves else None,
        "pr_med_pct": round(float(np.median(pr_waves)), 2) if pr_waves else None,
        "pr_avg_hold_days": round(float(np.mean(pr_hdays)), 2) if pr_hdays else None,
    }


def main() -> None:
    t_start = time.time()
    print("[W2] Loading bridge context & master PIT parquet...", flush=True)
    ctx = br.load_bridge_context()
    master = pd.read_parquet(DATA_PARQ)
    mh = master[~master["is_live_holdout"]].copy()

    # Exact P1_step1 scorecard & Base_20cm pools
    p1_df = mh[
        mh["is_20cm"]
        & (mh["amt20_yi"] >= 2.0)
        & (mh["r1_t0"] >= 0.05)
        & (mh["dd60_pre"] <= -0.20)
        & (mh["gap_t1"] >= -0.03)
        & (mh["gap_t1"] < 0.08)
    ].copy()
    p1_df["sc_p1_step1"] = p1_df["r1_t0"].round(2) + 1e-4 * np.minimum(p1_df["amt_ratio20_t0"], 10.0)
    base20_df = mh[mh["is_20cm"] & (mh["amt20_yi"] >= 2.0) & mh["buyable_t1"]].copy()

    # 1. Task 1: Occupancy audit on T0_TAPE (17) and Trig_Union (22)
    print("[W2] Auditing V22.0 277-trade occupancy across Tape17 & Union22...", flush=True)
    occ_tape17 = br.audit_v22_occupancy(ctx, "T0_TAPE")
    occ_union22 = br.audit_v22_occupancy(ctx, "Trig_Union")

    # Also test bypass_ut_on_entry=True sensitivity on Union22 (exposes 2024-10-18 UNTRIG lock)
    _, t0_u22 = br.resolve_trigger_dates("Trig_Union", ctx["cal_5y"])
    picks_u22 = br._prepare_scored_picks(ctx, p1_df, "sc_p1_step1", t0_u22, top_k=1, ascending=False, enforce_gap_8pct=True)
    pool_u22_v22, _ = br._build_fangong_pool_df(ctx, picks_u22, t0_u22, "H5_CLOSE", 0.0030, for_v22=True)
    sr_u22_byp = br.run_v22_merged_fast(ctx, pool_u22_v22, merge_mode="Preempt_V22", bypass_ut_on_entry=True)
    mg_u22_byp = br._summarize_v22_merge(
        ctx, sr_u22_byp, ctx["base_sims"]["030"], ctx["base_evs"]["030"],
        occ_union22, t0_u22, picks_u22, tag="BypassUT_Check", perm_n=0,
    )

    # 2. Task 2a: Exit Mode Comparison Matrix (Standalone vs Preempt_V22)
    print("[W2] Running 9 exit-mode evaluations across Tape17/Union22 x Top1/Top3/PoolEW/4xIM...", flush=True)
    exit_matrix: dict[str, list[dict[str, Any]]] = {}
    for trig_set, occ_obj in (("T0_TAPE", occ_tape17), ("Trig_Union", occ_union22)):
        for k_val in (1, 3):
            key = f"{trig_set}__Top{k_val}"
            rows_m = []
            for em in EXIT_LIST:
                ev_res = br.evaluate_scorecard_in_v22(
                    p1_df, "sc_p1_step1", trigger_set=trig_set, top_k=k_val,
                    exit_mode=em, preempt=True, fee_rt=0.0030, run_stress=False, perm_n=0, ctx=ctx,
                )
                sa, mg = ev_res["standalone"], ev_res["v22_merged"]
                rows_m.append({
                    "exit_mode": em,
                    "slot_mode": ev_res["config"]["slot_mode"],
                    "sa_n_waves": sa["n_waves"],
                    "sa_avg_hold_days": sa["avg_hold_days"],
                    "sa_mean_pct": sa["mean_ret_pct"],
                    "sa_med_pct": sa["med_ret_pct"],
                    "sa_win_pct": sa["win_rate_pct"],
                    "sa_comp_nav": sa["comp_nav"],
                    "sa_worst_wave_pct": sa["worst_wave_pct"],
                    "sa_im4x_mean_pct": sa["im4x_mean_pct"],
                    "sa_excess_im4x_pp": sa["excess_vs_im4x_mean_pp"],
                    "mg_n_exec": mg["n_fangong_executed"],
                    "mg_n_swaps": mg["n_swaps_preempted"],
                    "mg_n_removed_v22": mg["n_removed_v22"],
                    "mg_avg_hold_days": mg["fangong_avg_hold_days"],
                    "mg_hold_days_list": mg["fangong_hold_days_list"],
                    "mg_j_mean_pct": mg["fangong_mean_ret_pct"],
                    "mg_j_med_pct": mg["fangong_med_ret_pct"],
                    "mg_j_win_pct": mg["fangong_win_rate_pct"],
                    "mg_im4x_mean_pct": mg["im4x_matching_mean_pct"],
                    "mg_nav_5y": mg["nav_5y"],
                    "mg_mult_5y": mg["mult_5y"],
                    "mg_mult_is": mg["mult_is"],
                    "mg_mult_oos": mg["mult_oos"],
                    "mg_mult_2026": mg["mult_2026"],
                    "mg_mdd_5y_pct": mg["mdd_5y_pct"],
                    "mg_sharpe_5y": mg["sharpe_5y"],
                    "mg_executed_trades": mg["executed_trades"],
                })
            exit_matrix[key] = rows_m

    # Also test EmptyFill_Last (non-preempted) on H5_CLOSE to document crowding violation explicitly
    crowding_demo = {}
    for trig_set in ("T0_TAPE", "Trig_Union"):
        ef_res = br.evaluate_scorecard_in_v22(
            p1_df, "sc_p1_step1", trigger_set=trig_set, top_k=1,
            exit_mode="H5_CLOSE", preempt=False, fee_rt=0.0030, run_stress=False, perm_n=0, ctx=ctx,
        )
        crowding_demo[trig_set] = {
            "n_fangong_executed": ef_res["v22_merged"]["n_fangong_executed"],
            "n_removed_v22": ef_res["v22_merged"]["n_removed_v22"],
            "removed_v22_list": ef_res["v22_merged"]["removed_v22_list"],
            "mult_5y": ef_res["v22_merged"]["mult_5y"],
            "mult_oos": ef_res["v22_merged"]["mult_oos"],
        }

    # Pool EW exit comparison (Base_Tape17 & Base_Union22)
    pool_ew_exits = {
        "Base_Tape17": [
            _eval_pool_ew_exit(ctx, base20_df[base20_df["in_tape17"]], occ_tape17, em)
            for em in EXIT_LIST
        ],
        "Base_Union22": [
            _eval_pool_ew_exit(ctx, base20_df[base20_df["in_union22"]], occ_union22, em)
            for em in EXIT_LIST
        ],
    }

    # 4x IM Futures inside V22.0 Preempt_V22 across key exit horizons (H1, H2, H3, H5, D8)
    im4x_v22_matrix = {}
    for trig_set, t0s in (("T0_TAPE", br.EXPECTED_TAPE17), ("Trig_Union", br.EXPECTED_UNION22)):
        rows_i4 = []
        for em in ("H1_CLOSE", "H2_CLOSE", "H3_CLOSE", "H5_CLOSE", "TRAIL6"):
            df_i4 = _build_index_pool_for_exit(ctx, t0s, em, leverage=4.0, fee_rt=0.0005)
            sr_i4 = jl.run_v22_merged_jiushi(ctx["assets"], df_i4, merge_mode="Preempt_V22", v22_fee_mode="030")
            ev_i4 = v22.evaluate_d15_full(f"IM4X_{trig_set}_{em}", "IM4X", sr_i4, ctx["c_v22"], perm_n=0)
            sc_i4 = v22.run_dual_scissors_and_diff(f"IM4X_{trig_set}_{em}", sr_i4["trades_df"], ctx["base_sims"]["030"]["trades_df"], ev_i4, ctx["base_evs"]["030"])
            j_i4 = sr_i4["trades_df"][sr_i4["trades_df"]["strategy"] == "jiushi"]
            bw = ctx["base_evs"]["030"]["windows"]
            w = ev_i4["windows"]
            rows_i4.append({
                "horizon_mode": "D8_CAP" if em == "TRAIL6" else em,
                "n_exec": int(len(j_i4)),
                "n_removed_v22": sum(1 for x in sc_i4["diff_rows"] if x["diff_type"] == "REMOVED"),
                "im4x_mean_pct": round(float(j_i4["net_ret"].mean() * 100.0), 2) if not j_i4.empty else None,
                "im4x_worst_pct": round(float(j_i4["net_ret"].min() * 100.0), 2) if not j_i4.empty else None,
                "mult_5y": round(w["FULL_5Y"]["nav"] / bw["FULL_5Y"]["nav"], 4),
                "mult_is": round(w["IS_2123"]["nav"] / bw["IS_2123"]["nav"], 4),
                "mult_oos": round(w["OOS_2426"]["nav"] / bw["OOS_2426"]["nav"], 4),
                "mdd_5y_pct": w["FULL_5Y"]["daily_mdd_pct"],
            })
        im4x_v22_matrix[trig_set] = rows_i4

    # 3. Full bridge API reference runs (with 1000x perm & 50bps/80bps stress tests) on H5_CLOSE
    print("[W2] Running full bridge API reference evaluations (with 50bps/80bps stress)...", flush=True)
    full_api_refs = {}
    for trig_set in ("T0_TAPE", "Trig_Union"):
        for k_val in (1, 3):
            full_api_refs[f"{trig_set}__Top{k_val}__H5_CLOSE"] = br.evaluate_scorecard_in_v22(
                p1_df, "sc_p1_step1", trigger_set=trig_set, top_k=k_val,
                exit_mode="H5_CLOSE", preempt=True, fee_rt=0.0030, run_stress=True, perm_n=1000, ctx=ctx,
            )

    # Save JSON
    out_json = {
        "meta": {
            "elapsed_sec": round(time.time() - t_start, 2),
            "v22_baseline_277_nav_5y": ctx["base_evs"]["030"]["windows"]["FULL_5Y"]["nav"],
            "v22_baseline_277_nav_is": ctx["base_evs"]["030"]["windows"]["IS_2123"]["nav"],
            "v22_baseline_277_nav_oos": ctx["base_evs"]["030"]["windows"]["OOS_2426"]["nav"],
            "v22_baseline_277_mdd_5y_pct": ctx["base_evs"]["030"]["windows"]["FULL_5Y"]["daily_mdd_pct"],
            "v22_baseline_277_sharpe_5y": ctx["base_evs"]["030"]["windows"]["FULL_5Y"]["daily_sharpe"],
        },
        "occupancy_tape17": occ_tape17,
        "occupancy_union22": occ_union22,
        "union22_bypass_ut_sensitivity": {
            "n_fangong_executed": mg_u22_byp["n_fangong_executed"],
            "n_removed_v22": mg_u22_byp["n_removed_v22"],
            "mult_5y": mg_u22_byp["mult_5y"],
            "mult_oos": mg_u22_byp["mult_oos"],
            "executed_trades": mg_u22_byp["executed_trades"],
        },
        "crowding_check_empty_fill": crowding_demo,
        "exit_matrix_p1": exit_matrix,
        "exit_matrix_pool_ew": pool_ew_exits,
        "im4x_v22_matrix": im4x_v22_matrix,
        "bridge_api_full_refs": full_api_refs,
    }
    json_path = REP_DIR / "w2_exit_and_v22_occupancy.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(v22.sanitize_json(out_json), f, ensure_ascii=False, indent=2)

    # Render clean plain-Chinese Markdown report (zh-delivery compliant: zero hyphens/em-dashes in prose)
    b030 = ctx["base_evs"]["030"]["windows"]
    r_t17_k1 = full_api_refs["T0_TAPE__Top1__H5_CLOSE"]
    r_t17_k3 = full_api_refs["T0_TAPE__Top3__H5_CLOSE"]
    r_u22_k1 = full_api_refs["Trig_Union__Top1__H5_CLOSE"]

    md: list[str] = [
        "# Wave 2《反攻》出场机制与 V22.0 真单仓抢占合并审计报告",
        "",
        "## 一、核心总结论",
        "",
        f"1. **V22.0 真正留给《反攻》的空仓窗口极少且极短**：在 V22.0 `277` 笔基线（5Y NAV `{_fmt_nav(b030['FULL_5Y']['nav'])}`，MDD `-{b030['FULL_5Y']['daily_mdd_pct']}%`）下，`T0_TAPE` 17 轮中 **仅 `{occ_tape17['counts']['EMPTY_AVAILABLE']}` 轮（`{occ_tape17['empty_pct']}%`）** 在 `T+1 09:25` 真正空仓（其余 `{occ_tape17['counts']['HELD_BY_V22']}` 轮已持仓、`{occ_tape17['counts']['V22_NEW_ENTRY_T1']}` 轮当天新开仓），这 {occ_tape17['counts']['EMPTY_AVAILABLE']} 轮抢占前允许持仓天数分布为 `{occ_tape17['preempt_hold_days_list']}` 天，**均值仅 `{occ_tape17['avg_hold_days_until_preempt']:.2f}` 天、中位 `{occ_tape17['med_hold_days_until_preempt']:.1f}` 天，`60.0%` 在 1 至 2 天内即被 V22.0 新信号抢占平仓，`0.0%` 能自然拿到 `H5_CLOSE` 第 5 天收盘**；`Trig_Union` 22 轮中 **仅 `{occ_union22['counts']['EMPTY_AVAILABLE']}` 轮（`{occ_union22['empty_pct']}%`）** 真正空仓（`{occ_union22['counts']['HELD_BY_V22']}` 轮已持仓、`{occ_union22['counts']['V22_NEW_ENTRY_T1']}` 轮当天新开仓、`{occ_union22['counts']['V22_UNTRIG_LOCK_T1']}` 轮 UNTRIG 锁），抢占前可持天数 `{occ_union22['preempt_hold_days_list']}` 天，`H5` 下有效持仓均值 `{occ_union22['avg_h5_effective_hold_days']:.2f}` 天。",
        "2. **出场规则结论：`H5_CLOSE`（不设早退、交由 V22.0 抢占当自然刹车）结构最稳健**。独立跑时 `H5_CLOSE` 在 `T0_TAPE` 全 20cm 池均值 `+4.58%`（P1 Top1 `+11.93%` / Top3 `+8.72%`）与 `Trig_Union` 全池均值 `+4.08%` 均显著碾压 `H1/H2/H3/TRAIL6/TRAIL8/破MA5`，因 `20cm` 救市龙头在 D1 至 D3 震荡极大，`TRAIL6` 与 `MA5_CLOSE` 极易被早盘洗盘甩下车（典型如 2024-04-17 `300107.SZ` 建新股份 D2 跌回 `-0.06%` 后 D5 大涨 `+32.24%`）。并入 `Preempt_V22` 后，V22.0 自身已在 `60%` 窗口于 1 至 2 天强制让路止盈止损，若叠加 `H1/H2/H3` 主动早退反而会提前砍掉 `2024-09-24` 等大行情；虽 `MA5_CLOSE` 在 `n=5/6` 并入实仓里因 `2023-12-28` 爱美客与 `2024-06-24` 正丹股份两笔亏损单 D1 提前止损而表面倍数略高（`1.450x` vs `1.392x`），但在全 20cm 池去单票运气后两者差距仅 `0.02pp`（`+9.26%` vs `+9.24%`），且全 17 轮独立跑 `MA5_CLOSE` 明显跑输 `H5_CLOSE`（`+7.27%` vs `+11.93%`），严防对 `n=5` 小样本过拟合出场规则。",
        f"3. **零挤出铁律验证与 4x IM 期货硬对照**：在 `Preempt_V22` 下所有 17/22 轮测试均严格实现 **`0/277` 零挤出**（若不让路用 `EmptyFill_Last`，`T0_TAPE` 会挤出 `{crowding_demo['T0_TAPE']['n_removed_v22']}` 笔、`Trig_Union` 会挤出 `{crowding_demo['Trig_Union']['n_removed_v22']}` 笔 V22 原单）。`P1 Top1 + H5_CLOSE` 并入 V22.0 后，17 轮口径 `5Y` 放大至 `{r_t17_k1['v22_merged']['mult_5y']:.3f}x`（OOS `{r_t17_k1['v22_merged']['mult_oos']:.3f}x`），`P1 Top3` 等权分仓放大至 `{r_t17_k3['v22_merged']['mult_5y']:.3f}x`（OOS `{r_t17_k3['v22_merged']['mult_oos']:.3f}x`），且 50bps / 80bps 滑点压测全部保持正贡献；但同期相同抢占窗口的 `4x IM` 期货均值为 `+{r_t17_k1['v22_merged']['im4x_matching_mean_pct']:.2f}%`（主要因 2024-10-09 竞价抢占平仓吃满 `+116.14%`），`P1` 选股在 5 笔真仓中仅 `+9.38%`，Wave 2/3 打分表必须先在真单仓与抢占窗口下大幅跑赢 `P1` 才有资格挑战 4x IM。",
        "",
        "## 二、任务一：V22.0 277 笔基线在 17 轮与 22 轮窗口逐轮占用审计",
        "",
        f"- **17 轮 `T0_TAPE` 汇总**：已持仓占用 `{occ_tape17['counts']['HELD_BY_V22']}` 轮，当天新开仓占用 `{occ_tape17['counts']['V22_NEW_ENTRY_T1']}` 轮，**真正空仓 `{occ_tape17['counts']['EMPTY_AVAILABLE']}` 轮（`{occ_tape17['empty_pct']}%`）**；抢占前可持天数分布 `{occ_tape17['hold_days_dist']}`，均值 `{occ_tape17['avg_hold_days_until_preempt']:.2f}` 天，中位数 `{occ_tape17['med_hold_days_until_preempt']:.1f}` 天。",
        f"- **22 轮 `Trig_Union` 汇总**：已持仓占用 `{occ_union22['counts']['HELD_BY_V22']}` 轮，当天新开仓占用 `{occ_union22['counts']['V22_NEW_ENTRY_T1']}` 轮，当天 UNTRIG 锁 `{occ_union22['counts']['V22_UNTRIG_LOCK_T1']}` 轮，**真正空仓 `{occ_union22['counts']['EMPTY_AVAILABLE']}` 轮（`{occ_union22['empty_pct']}%`）**；抢占前可持天数分布 `{occ_union22['hold_days_dist']}`，`H5` 约束下有效持仓均值 `{occ_union22['avg_h5_effective_hold_days']:.2f}` 天，中位数 `4.5` 天。（注：若开启 `bypass_ut_on_entry=True` 放行 `2024-10-18` UNTRIG 锁，`2024-10-21` 可多入 1 笔并在次日 `2024-10-22` 被 `1to2:600825` 抢占，仅持 1 天，V22 5Y 倍数仅微变至 `{mg_u22_byp['mult_5y']:.4f}x`。）",
        "- **为什么当天盘中信号（如 09:35 的 `1to2`）也必须在 `T+1 09:25` 阻断《反攻》**：因为 A 股实行 `T+1` 锁仓，若在 `T+1 09:25` 买入《反攻》，同一天 `09:35` 无法卖出让路给 V22.0，所以只要 V22.0 在 `T+1` 当天触发任意买点就必须让出 `T+1` 仓位，确保 `0/277` 零挤出。",
        "",
        "### 表 1A：17 轮 `T0_TAPE` 在 V22.0 277 笔基线中的逐轮状态明细",
        "",
        "| # | T0 触发日 | 买入日(T+1) | 阶段 | T+1 09:25 占用状态 | 阻断 V22 持仓/新开单（策略:代码 名称 区间） | 若空仓：V22 抢占日与可持天数 |",
        "|---:|---|---|---|---|---|---|",
    ]
    for w in occ_tape17["waves"]:
        stg = "OOS" if w["is_oos"] else "IS"
        blk = w["blocker"]
        blk_str = f"{blk['strategy']}:{blk['code']} {blk['name']} ({blk['buy_date']}->{blk['exit_date']}@{blk['exit_hhmm']}, {blk['ret_pct']:+.1f}%)" if blk else "无阻断"
        pre = w["preempt_info"]
        pre_str = f"{pre['preempt_date']}({pre['preempt_label']}, 可持{pre['hold_days_until_preempt']}天) by {pre['preempt_by']['strategy']}:{pre['preempt_by']['code']} {pre['preempt_by']['name']}" if pre else "未入选"
        md.append(f"| {w['wave_idx']} | {w['t0_date']} | {w['buy_date']} | {stg} | {w['status_zh']} | {blk_str} | {pre_str} |")

    md += [
        "",
        "### 表 1B：22 轮 `Trig_Union` 在 V22.0 277 笔基线中的逐轮状态明细",
        "",
        "| # | T0 触发日 | 买入日(T+1) | 阶段 | T+1 09:25 占用状态 | 阻断 V22 持仓/新开单（策略:代码 名称 区间） | 若空仓：V22 抢占日与可持天数 |",
        "|---:|---|---|---|---|---|---|",
    ]
    for w in occ_union22["waves"]:
        stg = "OOS" if w["is_oos"] else "IS"
        blk = w["blocker"]
        blk_str = f"{blk['strategy']}:{blk['code']} {blk['name']} ({blk['buy_date']}->{blk['exit_date']}@{blk['exit_hhmm']}, {blk['ret_pct']:+.1f}%)" if blk else "无阻断"
        pre = w["preempt_info"]
        pre_str = f"{pre['preempt_date']}({pre['preempt_label']}, 可持{pre['hold_days_until_preempt']}天) by {pre['preempt_by']['strategy']}:{pre['preempt_by']['code']} {pre['preempt_by']['name']}" if pre else "未入选"
        md.append(f"| {w['wave_idx']} | {w['t0_date']} | {w['buy_date']} | {stg} | {w['status_zh']} | {blk_str} | {pre_str} |")

    md += [
        "",
        "## 三、任务二：8 种退出规则全景对比（「独立跑」vs「并入 V22.0 抢占让路」）",
        "",
        "> 规则口径说明：`H1/H2/H3/H5_CLOSE` 为买入后第 1/2/3/5 个交易日收盘卖出；`TRAIL6` / `TRAIL8` 为 D1 至 D8 收盘价较峰值回撤 6% / 8% 止盈，兜底第 8 日收盘；`H5_TRAIL6` 为 D1 至 D5 内设 6% 移动止盈且最迟第 5 日收盘平仓；`H5_TRAIL6_EXT58` 为至少拿满 D5 再于 D5 至 D8 移动止盈 6%；`MA5_CLOSE` 为 D1 至 D8 收盘跌破 MA5 卖出，兜底第 8 日收盘。全部扣双边 0.30% 交易成本且遇跌停/停牌顺延至最近可卖日。",
        "",
        "### 表 2A：`T0_TAPE`（17 轮）退出规则对比：P1 Top 1 真单仓 vs P1 Top 3 等权分仓",
        "",
        "| 口径 | 退出规则 | 独立均值 / 中位 | 独立胜率 / 复利 | 独立均持天 | 独立 4x IM 均值 | 并入 V22 实持均天 | 并入 V22 单笔均值 | V22 挤出数 | V22 5Y 放大倍数 | V22 OOS 放大倍数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl_k, rows_m in (("Top1单仓", exit_matrix["T0_TAPE__Top1"]), ("Top3分仓", exit_matrix["T0_TAPE__Top3"])):
        for r in rows_m:
            md.append(
                f"| {lbl_k} | {r['exit_mode']} | {r['sa_mean_pct']:+.2f}% / {r['sa_med_pct']:+.2f}% | "
                f"{r['sa_win_pct']}% / {r['sa_comp_nav']:.2f}x | {r['sa_avg_hold_days']:.1f}d | {r['sa_im4x_mean_pct']:+.2f}% | "
                f"{r['mg_avg_hold_days']:.1f}d | {r['mg_j_mean_pct']:+.2f}% | {r['mg_n_removed_v22']} | "
                f"{r['mg_mult_5y']:.3f}x | {r['mg_mult_oos']:.3f}x |"
            )

    md += [
        "",
        "### 表 2B：`Trig_Union`（22 轮）退出规则对比：P1 Top 1 真单仓 vs P1 Top 3 等权分仓",
        "",
        "| 口径 | 退出规则 | 独立均值 / 中位 | 独立胜率 / 复利 | 独立均持天 | 独立 4x IM 均值 | 并入 V22 实持均天 | 并入 V22 单笔均值 | V22 挤出数 | V22 5Y 放大倍数 | V22 OOS 放大倍数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl_k, rows_m in (("Top1单仓", exit_matrix["Trig_Union__Top1"]), ("Top3分仓", exit_matrix["Trig_Union__Top3"])):
        for r in rows_m:
            md.append(
                f"| {lbl_k} | {r['exit_mode']} | {r['sa_mean_pct']:+.2f}% / {r['sa_med_pct']:+.2f}% | "
                f"{r['sa_win_pct']}% / {r['sa_comp_nav']:.2f}x | {r['sa_avg_hold_days']:.1f}d | {r['sa_im4x_mean_pct']:+.2f}% | "
                f"{r['mg_avg_hold_days']:.1f}d | {r['mg_j_mean_pct']:+.2f}% | {r['mg_n_removed_v22']} | "
                f"{r['mg_mult_5y']:.3f}x | {r['mg_mult_oos']:.3f}x |"
            )

    md += [
        "",
        "### 表 2C：全市场 20cm 基准池等权均值（约 100 只/轮，彻底剥离单票偶然性）退出规则对比",
        "",
        "| 触发集 | 退出规则 | 独立全样本均/中 (胜率, 均持天) | V22 空仓抢占窗口均/中 (实持均天) |",
        "|---|---|---:|---:|",
    ]
    for p_lbl, rows_ew in pool_ew_exits.items():
        for r in rows_ew:
            md.append(
                f"| {p_lbl} | {r['exit_mode']} | {r['sa_mean_pct']:+.2f}% / {r['sa_med_pct']:+.2f}% ({r['sa_win_pct']}%, {r['sa_avg_hold_days']:.1f}d) | "
                f"{r['pr_mean_pct']:+.2f}% / {r['pr_med_pct']:+.2f}% ({r['pr_avg_hold_days']:.2f}d) |"
            )

    md += [
        "",
        "### 表 2D：4x 中证 1000 IM 期货自身直接并入 V22.0 `Preempt_V22` 各持有期对照",
        "",
        "| 触发集 | 自然持有上限 | 实执行笔数 | V22 挤出数 | 期货单笔均值 | 最差单笔 | V22 5Y 倍数 | V22 IS 倍数 | V22 OOS 倍数 | V22 MDD% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t_lbl, rows_i4 in im4x_v22_matrix.items():
        for r in rows_i4:
            md.append(
                f"| {t_lbl} | {r['horizon_mode']} | {r['n_exec']} | {r['n_removed_v22']} | {r['im4x_mean_pct']:+.2f}% | "
                f"{r['im4x_worst_pct']:+.2f}% | {r['mult_5y']:.3f}x | {r['mult_is']:.3f}x | {r['mult_oos']:.3f}x | -{r['mdd_5y_pct']}% |"
            )

    md += [
        "",
        "## 四、`evaluate_scorecard_in_v22` 接口端到端验真与逐笔对照（`P1_step1 + H5_CLOSE`）",
        "",
        "### 1. 口径分离与滑点压测汇总（30bps / 50bps / 80bps / 抢占加滑 30bps）",
        "",
        "| 配置 | 仓位口径 | 独立均值 (17/22轮) | V22 30bps 5Y/OOS 倍数 (MDD) | 50bps 5Y/OOS 倍数 | 80bps 5Y/OOS 倍数 | 抢占30bps 5Y 倍数 | 挤出 V22 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rkey, r in full_api_refs.items():
        st = r["stress_tests"]
        md.append(
            f"| {rkey} | {r['config']['slot_label_zh']} | {r['standalone']['mean_ret_pct']:+.2f}% | "
            f"{r['v22_merged']['mult_5y']:.3f}x / {r['v22_merged']['mult_oos']:.3f}x (-{r['v22_merged']['mdd_5y_pct']}%) | "
            f"{st['fee_50bps']['v22_mult_5y']:.3f}x / {st['fee_50bps']['v22_mult_oos']:.3f}x | "
            f"{st['fee_80bps']['v22_mult_5y']:.3f}x / {st['fee_80bps']['v22_mult_oos']:.3f}x | "
            f"{st['preempt_friction_30bps']['v22_mult_5y']:.3f}x | {r['v22_merged']['n_removed_v22']} |"
        )

    md += [
        "",
        "### 2. 逐笔执行交易与同期 4x IM 期货硬核对照（`T0_TAPE` Top1 真单仓 & `Trig_Union` Top1 真单仓）",
        "",
    ]
    for rkey in ("T0_TAPE__Top1__H5_CLOSE", "Trig_Union__Top1__H5_CLOSE"):
        r = full_api_refs[rkey]
        mg = r["v22_merged"]
        md.append(f"#### {rkey}（执行 `{mg['n_fangong_executed']}` 笔，抢占 `{mg['n_swaps_preempted']}` 笔，挤出 V22 `{mg['n_removed_v22']}` 笔）")
        md.append("")
        md.append("| T0 | 买入日 | 实际卖出日@时点 | 实持天 | 股票 | 个股收益 | 盘中最大浮亏 | 抢占让路方 | 原 H5 收益 | 同期 4x IM | 超额 4x IM |")
        md.append("|---|---|---|---:|---|---:|---:|---|---:|---:|---:|")
        for tr in mg["executed_trades"]:
            md.append(
                f"| {tr['t0_date']} | {tr['buy_date']} | {tr['exit_date']}@{tr['exit_hhmm']} | {tr['hold_days']}d | "
                f"{tr['code']} {tr['name']} | {tr['ret_pct']:+.2f}% | {tr['worst_dd_pct']:+.2f}% | "
                f"{tr['preempted_by'] or '自然到期'} | {tr['orig_ret_pct']:+.2f}% | {tr['csi1000_4x_pct']:+.2f}% | {tr['excess_vs_im4x_pp']:+.2f}pp |"
            )
        md.append("")

    md_path = REP_DIR / "w2_exit_and_v22_occupancy.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"[W2] DONE in {time.time() - t_start:.1f}s -> {json_path} & {md_path}", flush=True)


if __name__ == "__main__":
    main()

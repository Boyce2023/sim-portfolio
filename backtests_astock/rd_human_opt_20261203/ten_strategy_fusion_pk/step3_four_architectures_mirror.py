#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_four_architectures_mirror.py — Module 3:
Comprehensive 5-Year (2021-11-16..2026-11-16, T=1212) Forward Mirror across ALL 4 Architectures:
  - Arch 0: Baseline V23.0 (282 trades, 8 strategies)
  - Arch 1: 100% Single-Slot 10-Strategy Unified Queue (1A Optimal PK, 1B Empty-Fill No-Preempt, 1C Empty-Fill Always-Preempt)
  - Arch 2: Dual/Tri-Track Independent Parallel Sleeves (85/15, 80/20, 75/25, 70/30, 80/10/10)
            under Daily Rebalance, Quarterly Rebalance (with 30bps rebal fee), and No-Rebalance Drift
  - Arch 3: Zero-Leverage 2-Slot Synergy (3A Dedicated 2x50%, 3B Dynamic Cash-Sharing V23<=100% + Swing<=w_sw,
            3C 3-Slot Cash-Sharing V23 + E2 + E3, testing E2>E3 vs E3>E2 & idle-day triggers)
Zero yfinance (D12). 100% causal. Zero T+0 violations.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
V23_CACHE_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline")

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402


def _fmt_pct(w: float) -> str:
    v = round(w * 100.0, 2)
    return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:g}"


def _summarize_run(
    arch_id: str,
    group: str,
    label: str,
    dr: np.ndarray,
    cal_5y_arr: np.ndarray,
    c300_5y: np.ndarray,
    c1k_5y: np.ndarray,
    dr_v23: np.ndarray,
    trades_df: pd.DataFrame,
    hold_mask: np.ndarray | None = None,
    extra: dict[str, Any] | None = None,
    trade_segs: list[list[tuple[int, float]]] | None = None,
    trade_port_segs: list[list[tuple[int, float]]] | None = None,
    arch2_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    wins_res = {}
    for wn, lo, hi, ex9 in met.WINS_5Y:
        wins_res[wn] = met.eval_window_metrics(
            dr, cal_5y_arr, c300_5y, c1k_5y, trades_df,
            lo, hi, ex924=ex9, dr_v23=dr_v23, hold_mask=hold_mask,
            trade_segs=trade_segs, trade_port_segs=trade_port_segs, arch2_ctx=arch2_ctx,
        )
    perm_5y = met.paired_perm_test(dr, dr_v23, n_perm=2000)
    m_v = (cal_5y_arr >= "2025-07-01")
    perm_vault = met.paired_perm_test(dr[m_v], dr_v23[m_v], n_perm=2000)

    v23_nav_5y = float(np.prod(1.0 + dr_v23))
    v23_mdd_5y, _ = met.calc_top2_dd(dr_v23)
    w_full = wins_res["FULL_5Y"]
    return {
        "arch_id": arch_id,
        "group": group,
        "label": label,
        "windows": wins_res,
        "ratio_vs_v23_5y": round(w_full["nav"] / v23_nav_5y, 6),
        "delta_mdd_pp_5y": round(w_full["mdd_pct"] - v23_mdd_5y, 2),
        "perm_vs_v23_5y": perm_5y,
        "perm_vs_v23_vault": perm_vault,
        "extra": extra or {},
    }


def main() -> None:
    t0 = time.time()
    px = pickle.load(open(CACHE_DIR / "px_compact_full.pkl", "rb"))
    v23_pools = pickle.load(open(CACHE_DIR / "v23_pools_full.pkl", "rb"))
    e3_cand = pd.read_parquet(CACHE_DIR / "e3_cand_full.parquet")
    e2_cand = pd.read_parquet(CACHE_DIR / "e2_cand_full.parquet")
    st_dr = pickle.load(open(CACHE_DIR / "step1_standalone_dr_5y.pkl", "rb"))

    cal_5y = v23_pools["cal_5y"]
    cal_5y_arr = np.array(cal_5y, dtype="<U10")
    bench5 = pd.read_parquet(V23_CACHE_DIR / "cal_benchmarks.parquet")
    c300_5y = bench5["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)
    c1k_5y = bench5["csi1000_cc_ret"].fillna(0.0).to_numpy(np.float64)
    dr_v23 = np.load(V23_CACHE_DIR / "dr_v23.npy")

    results: list[dict[str, Any]] = []
    dr_store: dict[str, np.ndarray] = {}
    trades_store: dict[str, pd.DataFrame] = {}

    # =========================================================================
    # Arch 0: Baseline V23.0 (282 trades)
    # =========================================================================
    sr0 = sim.run_ten_strategy_single_slot(cal_5y, px, v23_pools, allowed_v23=set(sim.V23_STRATS))
    results.append(_summarize_run(
        "Arch0_V23_Base", "Arch0", "现役 V23.0 八策略基准 (282笔, 30bps)",
        sr0["dr"], cal_5y_arr, c300_5y, c1k_5y, dr_v23, sr0["trades_df"], sr0["hold_mask"],
        trade_segs=sr0["trade_segs"],
    ))
    dr_store["Arch0_V23_Base"] = sr0["dr"]
    trades_store["Arch0_V23_Base"] = sr0["trades_df"]

    # =========================================================================
    # Arch 1: Single-Slot 100%-Capital 10-Strategy Unified Queue
    # =========================================================================
    # Rank dicts
    rk_1a_e2gt3 = {**{s: i + 1 for i, s in enumerate(sim.V23_STRATS)}, "E2": 9, "E3": 10}
    rk_1a_e3gt2 = {**{s: i + 1 for i, s in enumerate(sim.V23_STRATS)}, "E3": 9, "E2": 10}
    rk_1a_above_js = {"3to4": 1, "high": 2, "pry": 3, "2to3": 4, "1to2": 5, "20cm": 6, "4to5": 7, "E3": 8, "E2": 9, "jiushi": 10}
    rk_1b_nopre = {"E2": 1, "E3": 2, **{s: i + 3 for i, s in enumerate(sim.V23_STRATS)}}
    rk_1b_e3gt2_nopre = {"E3": 1, "E2": 2, **{s: i + 3 for i, s in enumerate(sim.V23_STRATS)}}

    arch1_specs = [
        ("Arch1A_Rank9_10_E3gtE2_0925", "Arch 1A: 顺位9/10(E3>E2), 09:25确认信号踢出换仓", rk_1a_e3gt2, "CONFIRMED_0925"),
        ("Arch1A_Rank9_10_E3gtE2_AllV23", "Arch 1A: 顺位9/10(E3>E2), 全V23高于新策略踢出换仓", rk_1a_e3gt2, "V23_ALL_HIGH_RANK"),
        ("Arch1A_Rank9_10_E2gtE3_AllV23", "Arch 1A: 顺位9/10(E2>E3), 全V23高于新策略踢出换仓", rk_1a_e2gt3, "V23_ALL_HIGH_RANK"),
        ("Arch1A_AboveJiushi_E3gtE2_All", "Arch 1A: 顺位8/9高于反攻(E3>E2), 1-7踢出", rk_1a_above_js, "V23_ALL_HIGH_RANK"),
        ("Arch1B_NoPreempt_E2gtE3", "Arch 1B: 尾盘空槽补位且永不踢出 (E2>E3)", rk_1b_nopre, "CONFIRMED_0925"),
        ("Arch1B_NoPreempt_E3gtE2", "Arch 1B: 尾盘空槽补位且永不踢出 (E3>E2)", rk_1b_e3gt2_nopre, "CONFIRMED_0925"),
        ("Arch1C_AlwaysPreempt_E3gtE2", "Arch 1C: 尾盘空槽补位且遇任一V23即09:25让位 (E3>E2)", rk_1a_e3gt2, "V23_ALL_HIGH_RANK"),
    ]
    for aid, lbl, rmap, pmode in arch1_specs:
        sr = sim.run_ten_strategy_single_slot(
            cal_5y, px, v23_pools, e3_cand=e3_cand, e2_cand=e2_cand,
            strat_ranks=rmap, allowed_v23=set(sim.V23_STRATS),
            e3_fee_bps=50.0, e2_fee_bps=30.0, preempt_trigger_mode=pmode,
        )
        tdf = sr["trades_df"]
        n_e3 = int((tdf["strategy"] == "E3").sum()) if not tdf.empty else 0
        n_e2 = int((tdf["strategy"] == "E2").sum()) if not tdf.empty else 0
        n_sw = sum(1 for sw in sr["swaps"] if sw["sold_strat"] in ("E3", "E2"))
        results.append(_summarize_run(
            aid, "Arch1", lbl, sr["dr"], cal_5y_arr, c300_5y, c1k_5y, dr_v23, tdf, sr["hold_mask"],
            extra={"n_e3": n_e3, "n_e2": n_e2, "n_swaps_new": n_sw, "n_ldt_blocked": len(sr["limitdown_blocked"])},
            trade_segs=sr["trade_segs"],
        ))
        dr_store[aid] = sr["dr"]
        trades_store[aid] = tdf

    # =========================================================================
    # Arch 2: Dual-Track & Tri-Track Independent Parallel Sleeves
    # =========================================================================
    # Build combined 1-slot swing sleeve (E2 > E3 vs E3 > E2) on 5Y
    sr_sw_e2gt3 = sim.run_ten_strategy_single_slot(
        cal_5y, px, v23_pools, e3_cand=e3_cand, e2_cand=e2_cand,
        strat_ranks={**{s: 99 for s in sim.V23_STRATS}, "E2": 1, "E3": 2},
        allowed_v23=set(), e3_fee_bps=50.0, e2_fee_bps=30.0,
    )
    sr_sw_e3gt2 = sim.run_ten_strategy_single_slot(
        cal_5y, px, v23_pools, e3_cand=e3_cand, e2_cand=e2_cand,
        strat_ranks={**{s: 99 for s in sim.V23_STRATS}, "E3": 1, "E2": 2},
        allowed_v23=set(), e3_fee_bps=50.0, e2_fee_bps=30.0,
    )
    sr_e3_5y = sim.run_ten_strategy_single_slot(cal_5y, px, v23_pools, e3_cand=e3_cand, allowed_v23=set(), e3_fee_bps=50.0)
    sr_e2_5y = sim.run_ten_strategy_single_slot(cal_5y, px, v23_pools, e2_cand=e2_cand, allowed_v23=set(), e2_fee_bps=30.0)

    # Combined trade ledgers for dual/tri sleeves
    tr_dual_e2gt3 = pd.concat([sr0["trades_df"], sr_sw_e2gt3["trades_df"]], ignore_index=True).sort_values(["buy_date", "buy_hhmm"]).reset_index(drop=True)
    tr_dual_e3gt2 = pd.concat([sr0["trades_df"], sr_sw_e3gt2["trades_df"]], ignore_index=True).sort_values(["buy_date", "buy_hhmm"]).reset_index(drop=True)
    tr_tri = pd.concat([sr0["trades_df"], sr_e3_5y["trades_df"], sr_e2_5y["trades_df"]], ignore_index=True).sort_values(["buy_date", "buy_hhmm"]).reset_index(drop=True)

    hold_dual_e2gt3 = sr0["hold_mask"] | sr_sw_e2gt3["hold_mask"]
    hold_dual_e3gt2 = sr0["hold_mask"] | sr_sw_e3gt2["hold_mask"]
    hold_tri = sr0["hold_mask"] | sr_e3_5y["hold_mask"] | sr_e2_5y["hold_mask"]

    for w_v23, w_sw, sw_tag, sr_sw, tr_comb, hm_comb in [
        (0.85, 0.15, "E2gtE3", sr_sw_e2gt3, tr_dual_e2gt3, hold_dual_e2gt3),
        (0.80, 0.20, "E2gtE3", sr_sw_e2gt3, tr_dual_e2gt3, hold_dual_e2gt3),
        (0.75, 0.25, "E2gtE3", sr_sw_e2gt3, tr_dual_e2gt3, hold_dual_e2gt3),
        (0.70, 0.30, "E2gtE3", sr_sw_e2gt3, tr_dual_e2gt3, hold_dual_e2gt3),
        (0.80, 0.20, "E3gtE2", sr_sw_e3gt2, tr_dual_e3gt2, hold_dual_e3gt2),
        (0.85, 0.15, "E3gtE2", sr_sw_e3gt2, tr_dual_e3gt2, hold_dual_e3gt2),
    ]:
        dr_sw = sr_sw["dr"]
        for rmode in ("DAILY", "QUARTERLY", "NO_REBAL"):
            rb = sim.simulate_dual_track_rebal(dr_v23, dr_sw, w_v23, w_sw, cal_5y, rebal_mode=rmode, rebal_fee_bps=30.0)
            aid = f"Arch2_{int(w_v23*100)}_{int(w_sw*100)}_{sw_tag}_{rmode}"
            lbl = f"Arch 2: {int(w_v23*100)}% V23 + {int(w_sw*100)}% ({sw_tag}) [{rmode}]"
            ctx2 = {
                "dr_sleeves": [sr0["dr"], sr_sw["dr"]],
                "tr_sleeves": [sr0["trades_df"], sr_sw["trades_df"]],
                "segs_sleeves": [sr0["trade_segs"], sr_sw["trade_segs"]],
                "weights": [w_v23, w_sw],
                "w_hist": rb["w_hist"],
                "rebal_mode": rmode, "rebal_fee_bps": 30.0,
                "cal": cal_5y, "rebal_fn": sim.simulate_dual_track_rebal,
            }
            results.append(_summarize_run(
                aid, "Arch2", lbl, rb["dr"], cal_5y_arr, c300_5y, c1k_5y, dr_v23, tr_comb, hm_comb,
                extra={"w_v23": w_v23, "w_swing": w_sw, "rebal": rmode, "rebal_events": rb["rebal_events"], "tot_turnover": rb["tot_rebal_turnover"]},
                arch2_ctx=ctx2,
            ))
            dr_store[aid] = rb["dr"]
            trades_store[aid] = tr_comb

    # Independent 3-Sleeve: 80/10/10, 85/7.5/7.5, 75/12.5/12.5
    for w_v, w3, w2 in [(0.80, 0.10, 0.10), (0.85, 0.075, 0.075), (0.75, 0.125, 0.125)]:
        for rmode in ("DAILY", "QUARTERLY", "NO_REBAL"):
            rb = sim.simulate_dual_track_rebal(dr_v23, sr_e3_5y["dr"], w_v, w3, cal_5y, rebal_mode=rmode, rebal_fee_bps=30.0, dr_c=sr_e2_5y["dr"], w_c=w2)
            aid = f"Arch2_Tri_{_fmt_pct(w_v)}_{_fmt_pct(w3)}_{_fmt_pct(w2)}_{rmode}"
            lbl = f"Arch 2 三仓: {_fmt_pct(w_v)}% V23 + {_fmt_pct(w3)}% E3 + {_fmt_pct(w2)}% E2 [{rmode}]"
            ctx3 = {
                "dr_sleeves": [sr0["dr"], sr_e3_5y["dr"], sr_e2_5y["dr"]],
                "tr_sleeves": [sr0["trades_df"], sr_e3_5y["trades_df"], sr_e2_5y["trades_df"]],
                "segs_sleeves": [sr0["trade_segs"], sr_e3_5y["trade_segs"], sr_e2_5y["trade_segs"]],
                "weights": [w_v, w3, w2],
                "w_hist": rb["w_hist"],
                "rebal_mode": rmode, "rebal_fee_bps": 30.0,
                "cal": cal_5y, "rebal_fn": sim.simulate_dual_track_rebal,
            }
            results.append(_summarize_run(
                aid, "Arch2_Tri", lbl, rb["dr"], cal_5y_arr, c300_5y, c1k_5y, dr_v23, tr_tri, hold_tri,
                extra={"w_v23": w_v, "w_e3": w3, "w_e2": w2, "rebal": rmode, "rebal_events": rb["rebal_events"], "tot_turnover": rb["tot_rebal_turnover"]},
                arch2_ctx=ctx3,
            ))
            dr_store[aid] = rb["dr"]
            trades_store[aid] = tr_tri

    # =========================================================================
    # Arch 3: Zero-Leverage 2-Slot Synergy (<=100% Exposure)
    # =========================================================================
    arch3_specs = [
        ("Arch3A_Ded50_50_E2gtE3", "Arch 3A: 2×50% 专槽共享现金池 (50% V23 + 50% E2>E3)", "DEDICATED_50_50", 0.50, 0.50, ("E2", "E3"), 0),
        ("Arch3A_Ded50_50_E3gtE2", "Arch 3A: 2×50% 专槽共享现金池 (50% V23 + 50% E3>E2)", "DEDICATED_50_50", 0.50, 0.50, ("E3", "E2"), 0),
        ("Arch3B_DynCash_V100_SW50_E2gtE3", "Arch 3B: 动态现金共享 (V23<=100%, E2>E3<=50%, 零打断)", "DYNAMIC_CASH_SHARE", 1.00, 0.50, ("E2", "E3"), 0),
        ("Arch3B_DynCash_V100_SW50_E3gtE2", "Arch 3B: 动态现金共享 (V23<=100%, E3>E2<=50%, 零打断)", "DYNAMIC_CASH_SHARE", 1.00, 0.50, ("E3", "E2"), 0),
        ("Arch3B_DynCash_V100_SW30_E2gtE3", "Arch 3B: 动态现金共享 (V23<=100%, E2>E3<=30%, 零打断)", "DYNAMIC_CASH_SHARE", 1.00, 0.30, ("E2", "E3"), 0),
        ("Arch3B_DynCash_V100_SW25_E2gtE3", "Arch 3B: 动态现金共享 (V23<=100%, E2>E3<=25%, 零打断)", "DYNAMIC_CASH_SHARE", 1.00, 0.25, ("E2", "E3"), 0),
        ("Arch3B_DynCash_V100_SW20_E2gtE3", "Arch 3B: 动态现金共享 (V23<=100%, E2>E3<=20%, 零打断)", "DYNAMIC_CASH_SHARE", 1.00, 0.20, ("E2", "E3"), 0),
        ("Arch3B_DynCash_V100_SW15_E2gtE3", "Arch 3B: 动态现金共享 (V23<=100%, E2>E3<=15%, 零打断)", "DYNAMIC_CASH_SHARE", 1.00, 0.15, ("E2", "E3"), 0),
        ("Arch3B_DynCash_V100_SW10_E2gtE3", "Arch 3B: 动态现金共享 (V23<=100%, E2>E3<=10%, 零打断)", "DYNAMIC_CASH_SHARE", 1.00, 0.10, ("E2", "E3"), 0),
        ("Arch3B_DynCash_V100_SW25_E3gtE2", "Arch 3B: 动态现金共享 (V23<=100%, E3>E2<=25%, 零打断)", "DYNAMIC_CASH_SHARE", 1.00, 0.25, ("E3", "E2"), 0),
        ("Arch3B_DynCash_V100_SW20_E3gtE2", "Arch 3B: 动态现金共享 (V23<=100%, E3>E2<=20%, 零打断)", "DYNAMIC_CASH_SHARE", 1.00, 0.20, ("E3", "E2"), 0),
        ("Arch3B_DynCash_V100_SW30_Idle2d", "Arch 3B: 动态现金共享 (V23空仓>=2日触发Swing<=30%)", "DYNAMIC_CASH_SHARE", 1.00, 0.30, ("E2", "E3"), 2),
        ("Arch3B_DynCash_V100_SW20_E2Only", "Arch 3B: 动态现金共享消融 (仅E2<=20%)", "DYNAMIC_CASH_SHARE", 1.00, 0.20, ("E2",), 0),
        ("Arch3B_DynCash_V100_SW20_E3Only", "Arch 3B: 动态现金共享消融 (仅E3<=20%)", "DYNAMIC_CASH_SHARE", 1.00, 0.20, ("E3",), 0),
    ]
    for aid, lbl, md, vc, sc, so, idl in arch3_specs:
        sr = sim.simulate_two_slot_synergy(
            cal_5y, px, v23_pools, e3_cand=e3_cand, e2_cand=e2_cand,
            mode=md, swing_cap=sc, v23_cap=vc, swing_order=so, v23_idle_min_days=idl,
        )
        tdf = sr["trades_df"]
        avg_exp = round(float(sr["exp_daily"].mean() * 100.0), 2)
        max_exp = round(float(sr["exp_daily"].max() * 100.0), 2)
        results.append(_summarize_run(
            aid, "Arch3", lbl, sr["dr"], cal_5y_arr, c300_5y, c1k_5y, dr_v23, tdf, sr["hold_mask"],
            extra={"n_v23": sr["n_v23"], "n_swing": sr["n_swing"], "avg_exp_pct": avg_exp, "max_exp_pct": max_exp},
            trade_port_segs=sr["trade_port_segs"],
        ))
        dr_store[aid] = sr["dr"]
        trades_store[aid] = tdf

    # Print comparison matrix
    print("\n=== MODULE 3: FOUR-ARCHITECTURE 5Y COMPARISON (2021-11-16 .. 2026-11-16, T=1212) ===")
    tbl = []
    for r in results:
        wf = r["windows"]["FULL_5Y"]
        wo = r["windows"]["OOS_24_26"]
        wv = r["windows"]["VAULT_25H2_26"]
        tbl.append({
            "Arch": r["arch_id"], "n": wf["n"], "WR%": wf["wr_pct"], "Mean%": wf["mean_pct"],
            "5Y_Mult": wf["nav"], "ex3_5Y": wf["ex3_mult"], "vsV23": r["ratio_vs_v23_5y"], "MDD%": wf["mdd_pct"], "dMDD": r["delta_mdd_pp_5y"],
            "Sharpe": wf["sharpe"], "Calmar": wf["calmar"], "Util%": wf["util_pct"],
            "OOS24_26": wo["nav"], "VAULT": wv["nav"], "V_MDD": wv["mdd_pct"], "V_Sh": wv["sharpe"],
            "p_1s_5Y": r["perm_vs_v23_5y"]["perm_p_1sided"],
        })
    df_tbl = pd.DataFrame(tbl)
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 220)
    print(df_tbl.to_string(index=False))

    (CACHE_DIR / "step3_arch_results.json").write_text(json.dumps(met.sanitize_json(results), ensure_ascii=False, indent=2), encoding="utf-8")
    with open(CACHE_DIR / "step3_dr_and_trades.pkl", "wb") as f:
        pickle.dump({"dr": dr_store, "trades": trades_store}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\n[Step 3 COMPLETE in {time.time() - t0:.2f}s]", flush=True)


if __name__ == "__main__":
    main()

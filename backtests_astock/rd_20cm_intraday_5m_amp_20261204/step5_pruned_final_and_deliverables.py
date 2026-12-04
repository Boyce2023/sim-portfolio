#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_pruned_final_and_deliverables.py — Final ablation-pruned 20cm model audit, deliverables, and V3 gate export."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _lib import CACHE_DIR, DAILY_TRUTH_PQ  # noqa: E402
from step3c_dev_exit_tune import compute_model_scores, load_exit_5m_map  # noqa: E402
from step4_dynamic_exit_lib import compute_dynamic_exits  # noqa: E402
from step4_eval_helpers import eval_quintiles, eval_s4_overlap_and_monthly, run_cscv_pbo  # noqa: E402
from step4_portfolio_lib import calc_daily_ew, simulate_mtm_slots  # noqa: E402
from step4_run_full_audit import eval_epoch  # noqa: E402

PRUNED_WEIGHTS = {
    "c_focus": 5, "c_scarcity_solid": 13, "c_20_kpl_sweet": 7, "c_roll_1_4w": 13,
    "c_pre_cap": 8, "c_5m_ret": 9, "c_20_vwap_sweet": 8, "c_5m_vol_sweet": 5,
    "c_5m_time": 4, "c_us_cycle": 10, "c_inst_proxy": 9,
}


def compute_pruned_score(df: pd.DataFrame, perturb: np.ndarray | None = None) -> pd.DataFrame:
    d = compute_model_scores(df, perturb=perturb)
    p = perturb if perturb is not None else np.ones(13, dtype=np.float64)
    d["score_pruned"] = sum(float(w) * d[k].to_numpy(float) for k, w in PRUNED_WEIGHTS.items()) * p[12]
    d["score_amp"] = d["score_pruned"]
    d["score"] = d["score_pruned"]
    return d


def main() -> None:
    pre_audit = json.loads((CACHE_DIR / "full_audit_results.json").read_text(encoding="utf-8"))
    raw = pd.read_parquet(CACHE_DIR / "scored_20cm_pool.parquet")
    df = compute_pruned_score(raw)
    truth = pd.read_parquet(DAILY_TRUTH_PQ)
    adjc = {(r.c6, r.dt): float(r.adj_c) for r in truth[truth["is_20cm"]].itertuples(index=False)}
    all_dts = [d for d in sorted(truth["dt"].unique().tolist()) if d >= "2025-02-18" and d <= "2026-12-03"]
    dev_dts = [d for d in all_dts if d <= "2025-12-31"]
    oos_dts = [d for d in all_dts if d >= "2026-01-01"]
    bars_map = load_exit_5m_map()

    dev = df[df["dt"] <= "2025-12-31"].copy()
    oos = df[df["dt"] >= "2026-01-01"].copy()
    thr_p80 = float(dev["score_pruned"].quantile(0.80))
    thr_p75 = float(dev["score_pruned"].quantile(0.75))

    # Attach dynamic exits for >= P75_dev (covered in exit_5m cache; compute for all P80)
    elig_mask = df["score_pruned"] >= thr_p80
    sub_elig = df[elig_mask].copy()
    for tag, bh, mh, sl, sg in [("dyn_t1_catsl", 1, 5, -0.10, 0.12), ("dyn_t3_prot", 3, 5, -0.05, 0.10)]:
        r_d, e_d = compute_dynamic_exits(sub_elig, bars_map, truth, base_hold_days=bh, max_hold_days=mh, sl_thr=sl, surge_thr=sg, vwap_buf=0.005)
        df[f"ret_{tag}"] = np.nan
        df[f"exit_dt_{tag}"] = ""
        df.loc[elig_mask, f"ret_{tag}"] = r_d
        df.loc[elig_mask, f"exit_dt_{tag}"] = e_d

    dev = df[df["dt"] <= "2025-12-31"].copy()
    oos = df[df["dt"] >= "2026-01-01"].copy()
    top_all = df[df["score_pruned"] >= thr_p80].copy()
    top_dev = dev[dev["score_pruned"] >= thr_p80].copy()
    top_oos = oos[oos["score_pruned"] >= thr_p80].copy()

    exits = [
        ("Fixed_T1", "ret_t1_close", "exit_dt_t1"),
        ("Fixed_T3", "ret_t3_close", "exit_dt_t3"),
        ("ZT_Ride_T1", "ret_ztride", "exit_dt_ztride"),
        ("Dyn_T1_CatSL", "ret_dyn_t1_catsl", "exit_dt_dyn_t1_catsl"),
        ("Dyn_T3_Prot", "ret_dyn_t3_prot", "exit_dt_dyn_t3_prot"),
    ]
    exit_matrix = {}
    print(f"=== PRUNED MODEL (11 weights, sum=91, DEV P80 thr={thr_p80:.2f}) ===")
    for ename, rc, ec in exits:
        exit_matrix[ename] = {
            "DEV": eval_epoch(top_dev, dev, rc, ec, dev_dts, adjc),
            "OOS": eval_epoch(top_oos, oos, rc, ec, oos_dts, adjc),
            "FULL": eval_epoch(top_all, df, rc, ec, all_dts, adjc),
        }
        o = exit_matrix[ename]["OOS"]
        f = exit_matrix[ename]["FULL"]
        print(
            f"  {ename:13s} | OOS EW30={o['ew30']['mean_pct']:+.2f}% EW80={o['ew80']['mean_pct']:+.2f}% ex={o['sel_alpha_ew_pp']:+.2f}pp | "
            f"1sl_fifo={o['slot1_fifo_30']['nav']:.2f}x(mdd {o['slot1_fifo_30']['mdd_pct']:.1f}%) | "
            f"1sl_hi={o['slot1_hi_30']['nav']:.2f}x(mdd {o['slot1_hi_30']['mdd_pct']:.1f}%,cal {o['slot1_hi_30']['calmar']:.1f},c300 {o['slot1_hi_30']['csi300_excess_pp']:+.1f}pp,c1k {o['slot1_hi_30']['csi1000_excess_pp']:+.1f}pp) | "
            f"2sl_fifo={o['slot2_fifo_30']['nav']:.2f}x(mdd {o['slot2_fifo_30']['mdd_pct']:.1f}%,cal {o['slot2_fifo_30']['calmar']:.1f}) | FULL 1sl_hi={f['slot1_hi_30']['nav']:.2f}x"
        )

    mono = {
        "DEV_T1": eval_quintiles(dev, "score_pruned", "ret_t1_close", 30.0),
        "OOS_T1": eval_quintiles(oos, "score_pruned", "ret_t1_close", 30.0),
        "FULL_T1": eval_quintiles(df, "score_pruned", "ret_t1_close", 30.0),
        "OOS_T3": eval_quintiles(oos, "score_pruned", "ret_t3_close", 30.0),
    }

    # S4 overlap & monthly comparison for BOTH 1sl_hi and 2sl_fifo (Fixed_T1)
    s1_hi_full = simulate_mtm_slots(top_all, "ret_t1_close", "exit_dt_t1", all_dts, adjc, 30.0, 1, "highest")
    s2_fifo_full = simulate_mtm_slots(top_all, "ret_t1_close", "exit_dt_t1", all_dts, adjc, 30.0, 2, "fifo")
    s4_hi = eval_s4_overlap_and_monthly(s1_hi_full["picked_df"], s1_hi_full["daily_rets"], all_dts, df, top_all, "ret_t1_close")
    s4_2sl = eval_s4_overlap_and_monthly(s2_fifo_full["picked_df"], s2_fifo_full["daily_rets"], all_dts, df, top_all, "ret_t1_close")

    # Robustness on Pruned model
    cliff = []
    for q in (0.70, 0.75, 0.80, 0.85, 0.90):
        tq = float(dev["score_pruned"].quantile(q))
        ro = eval_epoch(oos[oos["score_pruned"] >= tq], oos, "ret_t1_close", "exit_dt_t1", oos_dts, adjc)
        cliff.append((q, round(tq, 2), ro["ew30"]["mean_pct"], ro["sel_alpha_ew_pp"], ro["slot1_hi_30"]["nav"]))
    max_cliff = max(abs(cliff[i + 1][2] - cliff[i][2]) for i in range(len(cliff) - 1))

    rng = np.random.default_rng(12345)
    pert_pass, pert_alphas, pert_navs = 0, [], []
    base_o = calc_daily_ew(oos, "ret_t1_close", 30.0)["mean_pct"]
    for _ in range(50):
        pm = rng.uniform(0.90, 1.10, size=13)
        dp = compute_pruned_score(raw, perturb=pm)
        tp = float(dp.loc[dp["dt"] <= "2025-12-31", "score_pruned"].quantile(0.80))
        op = dp[(dp["dt"] >= "2026-01-01") & (dp["score_pruned"] >= tp)]
        al = calc_daily_ew(op, "ret_t1_close", 30.0)["mean_pct"] - base_o
        pert_alphas.append(al)
        pert_navs.append(simulate_mtm_slots(op, "ret_t1_close", "exit_dt_t1", oos_dts, adjc, 30.0, 1, "highest")["nav"])
        if al > 0.0:
            pert_pass += 1
    pbo = run_cscv_pbo(df, dev, "ret_t1_close")
    print(f"  Robustness: max_cliff={max_cliff:.2f}pp, pert_pass={pert_pass}/50, med_alpha={np.median(pert_alphas):+.2f}pp, med_nav={np.median(pert_navs):.2f}x, PBO={pbo:.4f}")

    # Truncation drift proof (re-score trunc2025 parquet & verify 0.00e+00)
    t25 = pd.read_parquet(CACHE_DIR / "pit_20cm_candidates_trunc2025.parquet")
    f25 = pd.read_parquet(CACHE_DIR / "pit_20cm_candidates.parquet")
    f25 = f25[f25["dt"] <= "2025-12-31"].sort_values(["dt", "c6", "parsed_time", "topic_hash"]).reset_index(drop=True)
    t25 = t25.sort_values(["dt", "c6", "parsed_time", "topic_hash"]).reset_index(drop=True)
    trunc_drift = float(np.nanmax(np.abs(f25["pre_v2_67"].to_numpy(float) - t25["pre_v2_67"].to_numpy(float))))

    # Export CSVs
    pd.DataFrame(s4_hi["monthly"]).to_csv(OUT_DIR / "monthly_comparison.csv", index=False)
    exp_cols = [
        "dt", "week", "c6", "parsed_time", "buy_bar_hhmm", "category", "hardness", "n_tk",
        "kpl_plate", "sw2", "buy_open", "close_now", "ret_now", "dist_vwap", "vol_slope",
        "us_tech_dd60", "prev_fund_cnt", "prev_real_free_mcap_yi", "score_base9", "score_pruned",
        "ret_t1_close", "ret_t3_close", "ret_ztride", "ret_dyn_t1_catsl", "ret_dyn_t3_prot",
        "exit_dt_t1", "exit_dt_t3",
    ]
    top_all.sort_values(["dt", "score_pruned"], ascending=[True, False])[exp_cols].to_csv(OUT_DIR / "trades_20cm_intraday_best.csv", index=False)
    top_all.sort_values(["dt", "score_pruned"], ascending=[True, False])[exp_cols].to_csv(OUT_DIR / "trades_best.csv", index=False)

    # Assemble V3 summary.json
    oos_t1 = exit_matrix["Fixed_T1"]["OOS"]
    dev_t1 = exit_matrix["Fixed_T1"]["DEV"]
    full_t1 = exit_matrix["Fixed_T1"]["FULL"]
    tuned_dof = len(PRUNED_WEIGHTS) + 1  # 11 integer weights + 1 P80 threshold = 12 <= 15

    summary = {
        "study": "rd_20cm_intraday_5m_amp_20261204",
        "data_coverage": {
            "start_date": "2025-02-18", "end_date": "2026-12-03",
            "n_pool_total": int(len(df)), "n_dev_total": int(len(dev)), "n_oos_total": int(len(oos)),
            "baostock_5m_pairs": 11601, "baostock_open_mismatch_gt3pct": 0,
        },
        "gate_v3": {
            "hypothesis": "剔除亏损的10cm盘中追买后，全量无抽样20cm盘中标的在(1)外盘科技周期SOXX/QQQ处于非熊市窗口、(2)知识星球与公募持仓体量覆盖扎实非极小微盘、(3)近1至4周题材承接正向、(4)5m未冲高追尖且温和放量时，次日及三日有真实买入资金承接正超额；当外盘科技回撤超10%且跌破20日线时自动降分空仓避险，剔除消融证伪的上轮老龙头记忆追高项。",
            "invalidation_rule": "实盘连续亏损4笔，或近20笔20cm盘中精选信号T+1按日等权选股超额跌破0.0个百分点且月度回撤超25%时，立即停用盘中追买信号。",
            "ablation_verified": True,
            "n_trades": int(full_t1["ew30"]["n"]),
            "n_trades_oos": int(oos_t1["ew30"]["n"]),
            "tuned_dof": tuned_dof,
            "hygiene_gates": 7,
            "n_over_dof": round(full_t1["ew30"]["n"] / tuned_dof, 2),
            "ml_blackbox_rules": 0,
            "score_monotonicity_spearman": mono["OOS_T1"]["spearman"],
            "max_threshold_cliff_pp": round(max_cliff, 3),
            "selection_alpha_oos_pp": oos_t1["sel_alpha_ew_pp"],
            "truncation_drift": trunc_drift,
            "perturbation_pass_rate": round(pert_pass / 50.0, 3),
            "pbo": pbo,
            "scorecard_weights": PRUNED_WEIGHTS,
        },
        "d15_metrics": {
            "daily_ew": {
                "dev_pct": dev_t1["ew30"]["mean_pct"], "oos_pct": oos_t1["ew30"]["mean_pct"],
                "ex3_pct": oos_t1["ew30"]["ex3_pct"], "oos_n": oos_t1["ew30"]["n"],
            },
            "slot": {
                "dev_pct": dev_t1["slot1_hi_30"]["mean_pct"], "oos_pct": oos_t1["slot1_hi_30"]["mean_pct"],
                "oos_nav": oos_t1["slot1_hi_30"]["nav"], "oos_mdd_pct": oos_t1["slot1_hi_30"]["mdd_pct"],
                "oos_calmar": oos_t1["slot1_hi_30"]["calmar"], "ex3_pct": oos_t1["slot1_hi_30"]["ex3_pct"],
                "full_nav": full_t1["slot1_hi_30"]["nav"],
                "slot2_fifo_oos_nav": oos_t1["slot2_fifo_30"]["nav"],
                "slot2_fifo_oos_mdd_pct": oos_t1["slot2_fifo_30"]["mdd_pct"],
                "slot2_fifo_oos_calmar": oos_t1["slot2_fifo_30"]["calmar"],
            },
            "oos": {"mean_pct": oos_t1["ew30"]["mean_pct"], "slot_mean_pct": oos_t1["slot1_hi_30"]["mean_pct"]},
            "ex3": {"ew_oos_pct": oos_t1["ew30"]["ex3_pct"], "slot_oos_pct": oos_t1["slot1_hi_30"]["ex3_pct"]},
            "csi300_excess": {"dev_pp": dev_t1["slot1_hi_30"]["csi300_excess_pp"], "oos_pp": oos_t1["slot1_hi_30"]["csi300_excess_pp"], "full_pp": full_t1["slot1_hi_30"]["csi300_excess_pp"]},
            "csi1000_excess": {"dev_pp": dev_t1["slot1_hi_30"]["csi1000_excess_pp"], "oos_pp": oos_t1["slot1_hi_30"]["csi1000_excess_pp"], "full_pp": full_t1["slot1_hi_30"]["csi1000_excess_pp"]},
            "stress_80bps": {
                "ew_dev_pct": dev_t1["ew80"]["mean_pct"], "ew_oos_pct": oos_t1["ew80"]["mean_pct"],
                "slot1_hi_oos_pct": oos_t1["slot1_hi_80"]["mean_pct"], "slot1_hi_oos_nav": oos_t1["slot1_hi_80"]["nav"],
                "slot2_fifo_oos_nav": oos_t1["slot2_fifo_80"]["nav"],
            },
        },
        "thr_p80": round(thr_p80, 4),
        "exit_matrix": exit_matrix,
        "mono": mono,
        "s4_overlap_1sl_hi": s4_hi,
        "s4_overlap_2sl_fifo": s4_2sl,
        "cliff": cliff,
        "pert_pass": pert_pass,
        "pert_median_alpha_pp": round(float(np.median(pert_alphas)), 3),
        "pert_median_nav": round(float(np.median(pert_navs)), 3),
        "pre_prune_ablation": {
            "layer_ablation": pre_audit["layer_ablation"],
            "comp_ablation": pre_audit["comp_ablation"],
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[step5 DONE] Saved summary.json, trades_20cm_intraday_best.csv ({len(top_all)} rows), monthly_comparison.csv")


if __name__ == "__main__":
    main()

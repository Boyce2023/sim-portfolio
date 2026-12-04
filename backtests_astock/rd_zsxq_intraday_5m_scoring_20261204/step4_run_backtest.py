#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_run_backtest.py — Score continuous model (frozen on 2025 DEV), run Q1-Q5, monthly/weekly, adaptive vs static, and V3 robustness."""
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

from _lib import CACHE_DIR, calc_daily_ew, calc_slot_nav, pwl  # noqa: E402
from step4_eval_lib import (  # noqa: E402
    add_causal_weekly_regime_score,
    compute_csi300_excess,
    eval_monthly_weekly,
    eval_quintiles,
)

WEIGHTS = {
    "c_focus": 10,
    "c_scarcity_solid": 15,
    "c_kpl_solid": 10,
    "c_roll_1_4w": 15,
    "c_pre_cap": 10,
    "c_5m_ret": 15,
    "c_5m_vwap": 12,
    "c_5m_vol_sweet": 6,
    "c_5m_time": 7,
}


def compute_v2_continuous_score(df: pd.DataFrame, perturb: np.ndarray | None = None) -> pd.DataFrame:
    """Compute 0-100 pruned continuous score (9 integer-weighted components, zero hard cutoffs)."""
    d = df.copy()
    p = perturb if perturb is not None else np.ones(11, dtype=np.float64)

    r_norm = d["ret_now"].to_numpy(np.float64) / np.where(d["is_20cm"].to_numpy(bool), 0.20, 0.10)
    d["c_focus"] = d["f_focus"].to_numpy(np.float64)
    d["c_scarcity_solid"] = 0.55 * d["f_scarcity"].to_numpy(np.float64) + 0.45 * d["f_solid"].to_numpy(np.float64)
    d["c_kpl_solid"] = d["f_kpl_solid"].to_numpy(np.float64)
    d["c_roll_1_4w"] = d["f_roll_1_4w"].to_numpy(np.float64)
    d["c_pre_cap"] = (
        0.55 * d["f_pre_cap"].to_numpy(np.float64)
        + 0.25 * d["is_20cm"].astype(np.float64).to_numpy()
        + 0.20 * pwl(d["prev_ret_5d"].to_numpy(np.float64), [-0.10, 0.05 * p[0], 0.25 * p[1]], [0.20, 0.60, 1.00])
    )
    d["c_5m_ret"] = pwl(
        r_norm,
        [-0.40, -0.05, 0.20 * p[2], 0.45 * p[3], 0.75 * p[4], 0.98],
        [0.15, 0.30, 0.75, 1.00, 0.70, 0.25],
    )
    d["c_5m_vwap"] = (
        0.65 * pwl(d["dist_vwap"].to_numpy(np.float64), [-0.025, -0.003, 0.005 * p[5], 0.030 * p[6], 0.070], [0.10, 0.35, 0.75, 1.00, 0.75])
        + 0.35 * np.clip(d["day_pos"].to_numpy(np.float64), 0.0, 1.0)
    )
    d["c_5m_vol_sweet"] = pwl(d["vol_slope"].to_numpy(np.float64), [0.0, 0.6 * p[7], 1.4 * p[8], 2.2 * p[9], 4.5], [0.35, 0.55, 1.00, 0.45, 0.20])
    d["c_5m_time"] = pwl(d["hhmm_int"].to_numpy(np.float64), [930, 1020, 1045, 1200, 1345, 1445], [0.30, 0.20, 1.00, 1.00, 0.65, 0.45])

    total = np.zeros(len(d), dtype=np.float64)
    for k, w in WEIGHTS.items():
        total += float(w) * d[k].to_numpy(np.float64)
    d["score_v2"] = total * p[10]
    return d


def summarize_subset(df: pd.DataFrame, thr: float, score_col: str, ret_col: str, cal_dates: list[str]) -> dict:
    sub = df[df[score_col] >= thr].copy()
    sub["score"] = sub[score_col]
    ew30 = calc_daily_ew(sub, ret_col, 30.0)
    ew80 = calc_daily_ew(sub, ret_col, 80.0)
    sl30 = calc_slot_nav(sub, ret_col, 30.0)
    sl80 = calc_slot_nav(sub, ret_col, 80.0)
    base_ew30 = calc_daily_ew(df, ret_col, 30.0)
    csi_ex = compute_csi300_excess(sl30.get("picked_dates", []), sl30.get("picked_rets", []), cal_dates)
    return {
        "n_pool": int(len(df)),
        "base_ew30_pct": base_ew30["mean_pct"],
        "ew30": ew30,
        "ew80": ew80,
        "sel_alpha_ew_pp": round(ew30["mean_pct"] - base_ew30["mean_pct"], 3),
        "slot30": {k: v for k, v in sl30.items() if k not in ("picked_dates", "picked_rets")},
        "slot80": {k: v for k, v in sl80.items() if k not in ("picked_dates", "picked_rets")},
        "csi300_excess_pp": csi_ex,
    }


def main() -> None:
    raw = pd.read_parquet(CACHE_DIR / "scored_intraday_trades.parquet")
    truth_dts = sorted(pd.read_parquet(CACHE_DIR / "daily_truth_2025_2026.parquet", columns=["dt"])["dt"].unique().tolist())

    df = compute_v2_continuous_score(raw)
    df["score_adaptive"] = add_causal_weekly_regime_score(df, "score_v2", "ret_t1_close", dev_end="2025-12-31")

    dev = df[df["dt"] <= "2025-12-31"].copy()
    oos = df[df["dt"] >= "2026-01-01"].copy()
    strat_all = df[df["sample_type"] == "stratified_q1_q5"].copy()
    strat_dev = strat_all[strat_all["dt"] <= "2025-12-31"].copy()
    strat_oos = strat_all[strat_all["dt"] >= "2026-01-01"].copy()

    # Freeze top-20% (P80) and top-10% (P90) thresholds STRICTLY on 2025 DEV stratified pool!
    thr_p80 = float(strat_dev["score_v2"].quantile(0.80))
    thr_p90 = float(strat_dev["score_v2"].quantile(0.90))
    thr_p80_adp = float(strat_dev["score_adaptive"].quantile(0.80))

    print(f"[Frozen on 2025 DEV stratified] thr_p80={thr_p80:.2f}, thr_p90={thr_p90:.2f}, thr_p80_adp={thr_p80_adp:.2f}")

    # 1. Q1..Q5 Monotonicity across ALL 5 horizons (on PURE stratified sample AND full unbiased pool!)
    horizons = ["ret_t0_close", "ret_t1_open", "ret_t1_close", "ret_t3_close", "ret_t5_close"]
    mono = {}
    for pool_tag, pdf in [("strat_DEV", strat_dev), ("strat_OOS", strat_oos), ("full_DEV", dev), ("full_OOS", oos), ("full_ALL", df)]:
        mono[pool_tag] = {}
        for h in horizons:
            mono[pool_tag][h] = eval_quintiles(pdf, "score_v2", h, 30.0)
        q_t1 = mono[pool_tag]["ret_t1_close"]
        print(f"  Quintiles [{pool_tag:9s}] ret_t1_close: spearman={q_t1['spearman']:+.3f}, Q5-Q1={q_t1['q5_minus_q1_pp']:+.2f}pp | Qs={[x['daily_ew_pct'] for x in q_t1['quintiles']]}")

    # 2. Top 20% (P80) and Top 10% (P90) across all 5 horizons (30bps & 80bps)
    top_perf = {"thr_p80": round(thr_p80, 3), "thr_p90": round(thr_p90, 3), "horizons": {}}
    for h in horizons:
        top_perf["horizons"][h] = {
            "DEV_2025_P80": summarize_subset(dev, thr_p80, "score_v2", h, truth_dts),
            "OOS_2026_P80": summarize_subset(oos, thr_p80, "score_v2", h, truth_dts),
            "FULL_P80": summarize_subset(df, thr_p80, "score_v2", h, truth_dts),
            "OOS_2026_P90": summarize_subset(oos, thr_p90, "score_v2", h, truth_dts),
            "OOS_2026_ADAPTIVE_P80": summarize_subset(oos, thr_p80_adp, "score_adaptive", h, truth_dts),
            "DEV_2025_ADAPTIVE_P80": summarize_subset(dev, thr_p80_adp, "score_adaptive", h, truth_dts),
        }
        x_d = top_perf["horizons"][h]["DEV_2025_P80"]
        x_o = top_perf["horizons"][h]["OOS_2026_P80"]
        x_a = top_perf["horizons"][h]["OOS_2026_ADAPTIVE_P80"]
        print(f"  [{h:13s}] P80 DEV: ew30={x_d['ew30']['mean_pct']:+.2f}% (ex={x_d['sel_alpha_ew_pp']:+.2f}pp), sl30={x_d['slot30']['mean_pct']:+.2f}% | "
              f"OOS: ew30={x_o['ew30']['mean_pct']:+.2f}% (ew80={x_o['ew80']['mean_pct']:+.2f}%, ex={x_o['sel_alpha_ew_pp']:+.2f}pp), sl30={x_o['slot30']['mean_pct']:+.2f}% (nav={x_o['slot30']['nav']:.2f}) | "
              f"ADP_OOS: ew30={x_a['ew30']['mean_pct']:+.2f}%, sl30={x_a['slot30']['mean_pct']:+.2f}% (nav={x_a['slot30']['nav']:.2f})")

    # 3. Monthly & Weekly Rolling Decomposition (Static vs Adaptive on ret_t1_close)
    mw_static = eval_monthly_weekly(df, df["score_v2"] >= thr_p80, "ret_t1_close", 30.0)
    mw_adapt = eval_monthly_weekly(df, df["score_adaptive"] >= thr_p80_adp, "ret_t1_close", 30.0)
    print(f"  Monthly Static P80: pos_months={mw_static['n_pos_months']}/{mw_static['n_total_months']} | Weekly: pos={mw_static['n_pos_weeks']}/{mw_static['n_total_weeks']}, pos_ex={mw_static['n_pos_ex_weeks']}/{mw_static['n_total_weeks']}")
    print(f"  Monthly Adapt  P80: pos_months={mw_adapt['n_pos_months']}/{mw_adapt['n_total_months']} | Weekly: pos={mw_adapt['n_pos_weeks']}/{mw_adapt['n_total_weeks']}, pos_ex={mw_adapt['n_pos_ex_weeks']}/{mw_adapt['n_total_weeks']}")

    # 4. Leave-one-out ablation on OOS & DEV
    ablations = {}
    for wk in WEIGHTS:
        d_ab = df.copy()
        d_ab["_ab"] = d_ab["score_v2"] - WEIGHTS[wk] * d_ab[wk]
        t_ab = float(d_ab.loc[d_ab["sample_type"].eq("stratified_q1_q5") & (d_ab["dt"] <= "2025-12-31"), "_ab"].quantile(0.80))
        r_dev = summarize_subset(d_ab[d_ab["dt"] <= "2025-12-31"], t_ab, "_ab", "ret_t1_close", truth_dts)
        r_oos = summarize_subset(d_ab[d_ab["dt"] >= "2026-01-01"], t_ab, "_ab", "ret_t1_close", truth_dts)
        ablations[f"drop_{wk}"] = {
            "dev_ew30": r_dev["ew30"]["mean_pct"], "dev_ex_pp": r_dev["sel_alpha_ew_pp"],
            "oos_ew30": r_oos["ew30"]["mean_pct"], "oos_ex_pp": r_oos["sel_alpha_ew_pp"],
        }

    # 5. Threshold cliff check (P70, P75, P80, P85, P90 on OOS ret_t1_close)
    cliff_vals = []
    for q in (0.70, 0.75, 0.80, 0.85, 0.90):
        tq = float(strat_dev["score_v2"].quantile(q))
        ro = summarize_subset(oos, tq, "score_v2", "ret_t1_close", truth_dts)
        cliff_vals.append((q, round(tq, 2), ro["ew30"]["mean_pct"], ro["sel_alpha_ew_pp"]))
    max_cliff = max(abs(cliff_vals[i + 1][2] - cliff_vals[i][2]) for i in range(len(cliff_vals) - 1))

    # 6. 50x +/-10% perturbation test + 8-block CSCV PBO
    rng = np.random.default_rng(12345)
    pert_pass = 0
    pert_alphas = []
    for _ in range(50):
        pm = rng.uniform(0.90, 1.10, size=11)
        dp = compute_v2_continuous_score(raw, perturb=pm)
        tp = float(dp.loc[dp["sample_type"].eq("stratified_q1_q5") & (dp["dt"] <= "2025-12-31"), "score_v2"].quantile(0.80))
        oos_p = dp[dp["dt"] >= "2026-01-01"]
        rp = summarize_subset(oos_p, tp, "score_v2", "ret_t1_close", truth_dts)
        pert_alphas.append(rp["sel_alpha_ew_pp"])
        if rp["sel_alpha_ew_pp"] > 0.0:
            pert_pass += 1

    # 8-block CSCV PBO across 12 candidate thresholds/variants
    from itertools import combinations
    blocks = np.array_split(df.sort_values("dt").index.to_numpy(), 8)
    variants = [(col, float(strat_dev[col].quantile(q))) for col in ("score_v2", "score_adaptive") for q in (0.70, 0.75, 0.80, 0.85, 0.90)]
    mat = np.zeros((8, len(variants)), dtype=np.float64)
    for bi, b_idx in enumerate(blocks):
        bdf = df.loc[b_idx]
        for vi, (col, tval) in enumerate(variants):
            sub_v = bdf[bdf[col] >= tval]
            mat[bi, vi] = float((sub_v["ret_t1_close"].mean() - 0.003) * 100.0) if len(sub_v) > 0 else -1.0
    n_over = 0
    combos = list(combinations(range(8), 4))
    for is_idx in combos:
        oos_idx = [j for j in range(8) if j not in is_idx]
        is_m = mat[list(is_idx)].mean(axis=0)
        best_v = int(np.argmax(is_m))
        oos_m = mat[oos_idx].mean(axis=0)
        rank_oos = float(np.sum(oos_m <= oos_m[best_v])) / len(variants)
        if rank_oos < 0.5:
            n_over += 1
    pbo = n_over / len(combos)

    print(f"  [Robustness] max_cliff={max_cliff:.2f}pp, pert_pass={pert_pass}/50 ({pert_pass/50:.2f}), median_pert_alpha={np.median(pert_alphas):+.2f}pp, PBO={pbo:.3f}")

    # Export trades_intraday_top.csv and trades_best.csv (Top P80 trades, strictly causal)
    top_df = df[df["score_v2"] >= thr_p80].sort_values(["dt", "score_v2"], ascending=[True, False]).copy()
    export_cols = [
        "dt", "week", "c6", "parsed_time", "buy_bar_hhmm", "sample_type", "is_20cm",
        "category", "hardness", "n_tk", "kpl_plate", "sw2",
        "buy_open", "close_now", "ret_now", "dist_vwap", "vol_slope",
        "score_v2", "score_adaptive", "ret_t0_close", "ret_t1_open", "ret_t1_close", "ret_t3_close", "ret_t5_close", "exit_dt",
    ]
    top_df[export_cols].to_csv(OUT_DIR / "trades_intraday_top.csv", index=False)
    top_df[export_cols].to_csv(OUT_DIR / "trades_best.csv", index=False)

    # Save complete structured results for step5 summary.json & report.md
    full_res = {
        "weights": WEIGHTS,
        "thr_p80": thr_p80,
        "thr_p90": thr_p90,
        "thr_p80_adp": thr_p80_adp,
        "mono": mono,
        "top_perf": top_perf,
        "mw_static": mw_static,
        "mw_adapt": mw_adapt,
        "ablations": ablations,
        "cliff_vals": cliff_vals,
        "max_cliff_pp": round(max_cliff, 3),
        "pert_pass": pert_pass,
        "pert_pass_rate": round(pert_pass / 50.0, 3),
        "pert_median_alpha_pp": round(float(np.median(pert_alphas)), 3),
        "pbo": round(pbo, 4),
    }
    (CACHE_DIR / "backtest_results.json").write_text(json.dumps(full_res, indent=2, ensure_ascii=False))
    print(f"[step4 DONE] Saved {OUT_DIR / 'trades_intraday_top.csv'} ({len(top_df)} rows)")


if __name__ == "__main__":
    main()

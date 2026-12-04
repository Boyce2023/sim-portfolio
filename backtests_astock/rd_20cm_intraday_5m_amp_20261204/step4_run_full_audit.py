#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_run_full_audit.py — Run frozen 2026 BLIND OOS evaluation, slot/exit comparisons, S4 overlap, and ablations."""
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

from _lib import CACHE_DIR, DAILY_TRUTH_PQ, pwl  # noqa: E402
from step3c_dev_exit_tune import compute_model_scores, load_exit_5m_map  # noqa: E402
from step4_dynamic_exit_lib import compute_dynamic_exits  # noqa: E402
from step4_eval_helpers import eval_quintiles, eval_s4_overlap_and_monthly, run_cscv_pbo  # noqa: E402
from step4_portfolio_lib import calc_daily_ew, simulate_mtm_slots  # noqa: E402

WEIGHTS = {
    "c_focus": 5, "c_scarcity_solid": 13, "c_20_kpl_sweet": 7, "c_roll_1_4w": 13,
    "c_pre_cap": 8, "c_5m_ret": 9, "c_20_vwap_sweet": 8, "c_5m_vol_sweet": 5,
    "c_5m_time": 4, "c_us_cycle": 10, "c_inst_proxy": 9, "c_leader_echelon": 9,
}


def strip_arr(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("daily_rets", "picked_df")}


def eval_epoch(sub: pd.DataFrame, base_pool: pd.DataFrame, rc: str, ec: str, dts: list[str], adjc: dict) -> dict:
    ew30 = calc_daily_ew(sub, rc, 30.0)
    ew80 = calc_daily_ew(sub, rc, 80.0)
    base_ew30 = calc_daily_ew(base_pool, rc, 30.0)
    s1_fifo_30 = simulate_mtm_slots(sub, rc, ec, dts, adjc, 30.0, 1, "fifo")
    s1_fifo_80 = simulate_mtm_slots(sub, rc, ec, dts, adjc, 80.0, 1, "fifo")
    s1_hi_30 = simulate_mtm_slots(sub, rc, ec, dts, adjc, 30.0, 1, "highest")
    s1_hi_80 = simulate_mtm_slots(sub, rc, ec, dts, adjc, 80.0, 1, "highest")
    s2_fifo_30 = simulate_mtm_slots(sub, rc, ec, dts, adjc, 30.0, 2, "fifo")
    s2_fifo_80 = simulate_mtm_slots(sub, rc, ec, dts, adjc, 80.0, 2, "highest" if False else "fifo")
    s2_hi_30 = simulate_mtm_slots(sub, rc, ec, dts, adjc, 30.0, 2, "highest")
    return {
        "ew30": ew30, "ew80": ew80,
        "base_ew30_pct": base_ew30["mean_pct"],
        "sel_alpha_ew_pp": round(ew30["mean_pct"] - base_ew30["mean_pct"], 3),
        "slot1_fifo_30": strip_arr(s1_fifo_30), "slot1_fifo_80": strip_arr(s1_fifo_80),
        "slot1_hi_30": strip_arr(s1_hi_30), "slot1_hi_80": strip_arr(s1_hi_80),
        "slot2_fifo_30": strip_arr(s2_fifo_30), "slot2_fifo_80": strip_arr(s2_fifo_80),
        "slot2_hi_30": strip_arr(s2_hi_30),
    }


def main() -> None:
    raw = pd.read_parquet(CACHE_DIR / "scored_20cm_pool.parquet")
    df = compute_model_scores(raw)
    truth = pd.read_parquet(DAILY_TRUTH_PQ)
    adjc = {(r.c6, r.dt): float(r.adj_c) for r in truth[truth["is_20cm"]].itertuples(index=False)}
    all_dts = [d for d in sorted(truth["dt"].unique().tolist()) if d >= "2025-02-18" and d <= "2026-12-03"]
    dev_dts = [d for d in all_dts if d <= "2025-12-31"]
    oos_dts = [d for d in all_dts if d >= "2026-01-01"]
    bars_map = load_exit_5m_map()

    dev = df[df["dt"] <= "2025-12-31"].copy()
    oos = df[df["dt"] >= "2026-01-01"].copy()
    thr_p80 = float(dev["score_amp"].quantile(0.80))
    thr_p85 = float(dev["score_amp"].quantile(0.85))
    thr_base_p80 = float(dev["score_base9"].quantile(0.80))
    print(f"[Frozen 2025 DEV] thr_p80={thr_p80:.2f}, thr_p85={thr_p85:.2f}, thr_base_p80={thr_base_p80:.2f}")

    # Attach dynamic exit variants ONLY for candidates >= P75_dev (all covered by step2b!)
    thr_p75 = float(dev["score_amp"].quantile(0.75))
    elig_mask = df["score_amp"] >= thr_p75
    sub_elig = df[elig_mask].copy()
    dyn_configs = [
        ("dyn_t1_catsl", 1, 5, -0.10, 0.12),
        ("dyn_t1_tight", 1, 5, -0.06, 0.08),
        ("dyn_t3_prot", 3, 5, -0.05, 0.10),
    ]
    for tag, bh, mh, sl, sg in dyn_configs:
        r_d, e_d = compute_dynamic_exits(sub_elig, bars_map, truth, base_hold_days=bh, max_hold_days=mh, sl_thr=sl, surge_thr=sg, vwap_buf=0.005)
        df[f"ret_{tag}"] = np.nan
        df[f"exit_dt_{tag}"] = ""
        df.loc[elig_mask, f"ret_{tag}"] = r_d
        df.loc[elig_mask, f"exit_dt_{tag}"] = e_d

    dev = df[df["dt"] <= "2025-12-31"].copy()
    oos = df[df["dt"] >= "2026-01-01"].copy()
    top_all = df[df["score_amp"] >= thr_p80].copy()
    top_dev = dev[dev["score_amp"] >= thr_p80].copy()
    top_oos = oos[oos["score_amp"] >= thr_p80].copy()

    # 1. Exit & Slot Matrix across DEV, OOS, FULL (using P80 frozen threshold)
    exits = [
        ("Fixed_T1", "ret_t1_close", "exit_dt_t1"),
        ("Fixed_T3", "ret_t3_close", "exit_dt_t3"),
        ("ZT_Ride_T1", "ret_ztride", "exit_dt_ztride"),
        ("Dyn_T1_CatSL", "ret_dyn_t1_catsl", "exit_dt_dyn_t1_catsl"),
        ("Dyn_T1_Tight", "ret_dyn_t1_tight", "exit_dt_dyn_t1_tight"),
        ("Dyn_T3_Prot", "ret_dyn_t3_prot", "exit_dt_dyn_t3_prot"),
    ]
    exit_matrix = {}
    print("\n=== 1. EXIT & SLOT MATRIX (P80 frozen thr=%.2f) ===" % thr_p80)
    for ename, rc, ec in exits:
        exit_matrix[ename] = {
            "DEV": eval_epoch(top_dev, dev, rc, ec, dev_dts, adjc),
            "OOS": eval_epoch(top_oos, oos, rc, ec, oos_dts, adjc),
            "FULL": eval_epoch(top_all, df, rc, ec, all_dts, adjc),
        }
        o = exit_matrix[ename]["OOS"]
        d = exit_matrix[ename]["DEV"]
        f = exit_matrix[ename]["FULL"]
        print(
            f"  {ename:13s} | OOS EW30={o['ew30']['mean_pct']:+.2f}% EW80={o['ew80']['mean_pct']:+.2f}% ex={o['sel_alpha_ew_pp']:+.2f}pp | "
            f"1sl_fifo={o['slot1_fifo_30']['nav']:.2f}x(mdd {o['slot1_fifo_30']['mdd_pct']:.1f}%,cal {o['slot1_fifo_30']['calmar']:.1f}) | "
            f"1sl_hi={o['slot1_hi_30']['nav']:.2f}x(mdd {o['slot1_hi_30']['mdd_pct']:.1f}%,cal {o['slot1_hi_30']['calmar']:.1f}) | "
            f"2sl_fifo={o['slot2_fifo_30']['nav']:.2f}x(mdd {o['slot2_fifo_30']['mdd_pct']:.1f}%,cal {o['slot2_fifo_30']['calmar']:.1f}) | "
            f"FULL 1sl_hi={f['slot1_hi_30']['nav']:.2f}x"
        )

    # 2. Quintiles on DEV, OOS, FULL + Stratified subset
    mono = {
        "DEV_T1": eval_quintiles(dev, "score_amp", "ret_t1_close", 30.0),
        "OOS_T1": eval_quintiles(oos, "score_amp", "ret_t1_close", 30.0),
        "FULL_T1": eval_quintiles(df, "score_amp", "ret_t1_close", 30.0),
        "OOS_T3": eval_quintiles(oos, "score_amp", "ret_t3_close", 30.0),
        "STRAT_OOS_T1": eval_quintiles(oos[oos["is_stratified"]], "score_amp", "ret_t1_close", 30.0),
    }
    print("\n=== 2. QUINTILES (ret_t1_close 30bps) ===")
    for k, v in mono.items():
        print(f"  {k:14s} (n={v['n']:4d}): spearman={v['spearman']:+.3f}, Q5-Q1={v['q5_minus_q1_pp']:+.2f}pp | {[q['daily_ew_pct'] for q in v['quintiles']]}")

    # 3. Incremental Layer Ablation & Drop-one Component Ablation (2026 OOS)
    print("\n=== 3. LAYER & COMPONENT ABLATION (2025 DEV -> 2026 OOS) ===")
    # 3a. Stepwise build-up from Base9
    layer_variants = {}
    # Pure Base9
    layer_variants["L0_Base9_Only"] = df["score_base9"]
    # Base9 structure with 20cm vwap & kpl sweet spots (sum=72 scaled to 100)
    s_base_sweet = (
        5 * df["c_focus"] + 13 * df["c_scarcity_solid"] + 7 * df["c_20_kpl_sweet"] + 13 * df["c_roll_1_4w"]
        + 8 * df["c_pre_cap"] + 9 * df["c_5m_ret"] + 8 * df["c_20_vwap_sweet"] + 5 * df["c_5m_vol_sweet"] + 4 * df["c_5m_time"]
    )
    layer_variants["L1_Base_20cmSweet"] = s_base_sweet * (100.0 / 72.0)
    layer_variants["L2_+US_Cycle"] = (s_base_sweet + 10 * df["c_us_cycle"]) * (100.0 / 82.0)
    layer_variants["L3_+Inst_Proxy"] = (s_base_sweet + 9 * df["c_inst_proxy"]) * (100.0 / 81.0)
    layer_variants["L4_+Leader_Echelon"] = (s_base_sweet + 9 * df["c_leader_echelon"]) * (100.0 / 81.0)
    layer_variants["L5_Full_Amp_Model"] = df["score_amp"]

    layer_ablation = {}
    for lname, ser in layer_variants.items():
        d_tmp = df.assign(_s=ser, score=ser)
        t_l = float(d_tmp.loc[d_tmp["dt"] <= "2025-12-31", "_s"].quantile(0.80))
        d_sub = d_tmp[(d_tmp["dt"] <= "2025-12-31") & (d_tmp["_s"] >= t_l)]
        o_sub = d_tmp[(d_tmp["dt"] >= "2026-01-01") & (d_tmp["_s"] >= t_l)]
        r_d = eval_epoch(d_sub, dev, "ret_t1_close", "exit_dt_t1", dev_dts, adjc)
        r_o = eval_epoch(o_sub, oos, "ret_t1_close", "exit_dt_t1", oos_dts, adjc)
        r_o3 = eval_epoch(o_sub, oos, "ret_t3_close", "exit_dt_t3", oos_dts, adjc)
        layer_ablation[lname] = {"thr": round(t_l, 2), "DEV_T1": r_d, "OOS_T1": r_o, "OOS_T3": r_o3}
        print(
            f"  {lname:20s}: OOS_T1 EW={r_o['ew30']['mean_pct']:+.2f}% (ex={r_o['sel_alpha_ew_pp']:+.2f}pp) "
            f"1sl_hi={r_o['slot1_hi_30']['nav']:.2f}x(mdd {r_o['slot1_hi_30']['mdd_pct']:.1f}%) "
            f"2sl_fifo={r_o['slot2_fifo_30']['nav']:.2f}x | OOS_T3 EW={r_o3['ew30']['mean_pct']:+.2f}%"
        )

    # 3b. Drop-one component ablation from Full_Amp_Model
    comp_ablation = {}
    full_oos_t1 = exit_matrix["Fixed_T1"]["OOS"]
    for wk, wv in WEIGHTS.items():
        s_ab = df["score_amp"] - float(wv) * df[wk]
        d_tmp = df.assign(_s=s_ab, score=s_ab)
        t_ab = float(d_tmp.loc[d_tmp["dt"] <= "2025-12-31", "_s"].quantile(0.80))
        o_sub = d_tmp[(d_tmp["dt"] >= "2026-01-01") & (d_tmp["_s"] >= t_ab)]
        r_o = eval_epoch(o_sub, oos, "ret_t1_close", "exit_dt_t1", oos_dts, adjc)
        diff_ew = round(r_o["ew30"]["mean_pct"] - full_oos_t1["ew30"]["mean_pct"], 3)
        diff_nav = round(r_o["slot1_hi_30"]["nav"] - full_oos_t1["slot1_hi_30"]["nav"], 3)
        comp_ablation[f"drop_{wk}"] = {
            "oos_ew30": r_o["ew30"]["mean_pct"], "oos_ex_pp": r_o["sel_alpha_ew_pp"],
            "oos_1sl_hi_nav": r_o["slot1_hi_30"]["nav"], "oos_2sl_fifo_nav": r_o["slot2_fifo_30"]["nav"],
            "delta_ew_pp": diff_ew, "delta_1sl_nav": diff_nav,
        }
        print(f"  drop_{wk:17s}: OOS_EW={r_o['ew30']['mean_pct']:+.2f}% (dEW={diff_ew:+.2f}pp), 1sl_hi={r_o['slot1_hi_30']['nav']:.2f}x (dNAV={diff_nav:+.2f}x)")

    # 4. S4 Overlap & Monthly / Weekly comparison (using Fixed_T1 1sl_hi AND 1sl_fifo AND 2sl_fifo)
    s1_hi_full = simulate_mtm_slots(top_all, "ret_t1_close", "exit_dt_t1", all_dts, adjc, 30.0, 1, "highest")
    s1_fifo_full = simulate_mtm_slots(top_all, "ret_t1_close", "exit_dt_t1", all_dts, adjc, 30.0, 1, "fifo")
    s2_fifo_full = simulate_mtm_slots(top_all, "ret_t1_close", "exit_dt_t1", all_dts, adjc, 30.0, 2, "fifo")
    s4_cmp_hi = eval_s4_overlap_and_monthly(s1_hi_full["picked_df"], s1_hi_full["daily_rets"], all_dts, df, top_all, "ret_t1_close")
    s4_cmp_2sl = eval_s4_overlap_and_monthly(s2_fifo_full["picked_df"], s2_fifo_full["daily_rets"], all_dts, df, top_all, "ret_t1_close")
    print("\n=== 4. S4 OVERLAP & MONTHLY/WEEKLY (2025-02..2026-12) ===")
    print(f"  1sl_hi  vs S4: trades={s4_cmp_hi['strat_total_trades']} (S4={s4_cmp_hi['s4_total_trades']}), buy_on_S4_busy={s4_cmp_hi['buy_on_s4_busy_days']}/{len(set(s1_hi_full['picked_df']['dt']))} ({s4_cmp_hi['buy_on_s4_busy_pct']}%), hold_overlap={s4_cmp_hi['hold_day_overlap_pct_of_strat']}%, corr={s4_cmp_hi['daily_ret_corr_all']}")
    print(f"  1sl_hi  pos_months={s4_cmp_hi['n_pos_months']}/{s4_cmp_hi['n_active_months']}, pos_weeks={s4_cmp_hi['n_pos_weeks']}/{s4_cmp_hi['n_active_weeks']} ({s4_cmp_hi['weekly_wr_pct']}%), 50/50 blend OOS={s4_cmp_hi['blend_50_50_oos_nav']:.2f}x (mdd {s4_cmp_hi['blend_50_50_oos_mdd_pct']:.1f}%) vs S4 OOS={s4_cmp_hi['s4_oos_nav']:.2f}x (mdd {s4_cmp_hi['s4_oos_mdd_pct']:.1f}%)")
    print(f"  2sl_fifo vs S4: trades={s4_cmp_2sl['strat_total_trades']}, pos_months={s4_cmp_2sl['n_pos_months']}/{s4_cmp_2sl['n_active_months']}, pos_weeks={s4_cmp_2sl['n_pos_weeks']}/{s4_cmp_2sl['n_active_weeks']} ({s4_cmp_2sl['weekly_wr_pct']}%)")

    # 5. Threshold cliff, 50x +-10% joint perturbations, and 8-block CSCV PBO
    cliff = []
    for q in (0.70, 0.75, 0.80, 0.85, 0.90):
        tq = float(dev["score_amp"].quantile(q))
        ro = eval_epoch(oos[oos["score_amp"] >= tq], oos, "ret_t1_close", "exit_dt_t1", oos_dts, adjc)
        cliff.append((q, round(tq, 2), ro["ew30"]["mean_pct"], ro["sel_alpha_ew_pp"], ro["slot1_hi_30"]["nav"]))
    max_cliff = max(abs(cliff[i + 1][2] - cliff[i][2]) for i in range(len(cliff) - 1))

    rng = np.random.default_rng(12345)
    pert_pass, pert_alphas, pert_navs = 0, [], []
    for _ in range(50):
        pm = rng.uniform(0.90, 1.10, size=13)
        dp = compute_model_scores(raw, perturb=pm)
        tp = float(dp.loc[dp["dt"] <= "2025-12-31", "score_amp"].quantile(0.80))
        op = dp[(dp["dt"] >= "2026-01-01") & (dp["score_amp"] >= tp)]
        ew_p = calc_daily_ew(op, "ret_t1_close", 30.0)
        base_o = calc_daily_ew(oos, "ret_t1_close", 30.0)["mean_pct"]
        al = ew_p["mean_pct"] - base_o
        pert_alphas.append(al)
        sl_p = simulate_mtm_slots(op, "ret_t1_close", "exit_dt_t1", oos_dts, adjc, 30.0, 1, "highest")
        pert_navs.append(sl_p["nav"])
        if al > 0.0:
            pert_pass += 1
    pbo = run_cscv_pbo(df, dev, "ret_t1_close")
    print(f"\n=== 5. ROBUSTNESS ===\n  cliff={cliff}\n  max_cliff={max_cliff:.2f}pp, pert_pass={pert_pass}/50, med_alpha={np.median(pert_alphas):+.2f}pp, med_nav={np.median(pert_navs):.2f}x, PBO={pbo:.4f}")

    # Export deliverables
    pd.DataFrame(s4_cmp_hi["monthly"]).to_csv(OUT_DIR / "monthly_comparison.csv", index=False)
    exp_cols = [
        "dt", "week", "c6", "parsed_time", "buy_bar_hhmm", "category", "hardness", "n_tk",
        "kpl_plate", "sw2", "buy_open", "close_now", "ret_now", "dist_vwap", "vol_slope",
        "us_tech_dd60", "prev_fund_cnt", "prev_real_free_mcap_yi", "prev_ret_60d", "prev_ret_250d",
        "score_base9", "score_amp", "ret_t1_close", "ret_t3_close", "ret_ztride",
        "ret_dyn_t1_catsl", "ret_dyn_t3_prot", "exit_dt_t1", "exit_dt_t3",
    ]
    top_all.sort_values(["dt", "score_amp"], ascending=[True, False])[exp_cols].to_csv(OUT_DIR / "trades_20cm_intraday_best.csv", index=False)
    top_all.sort_values(["dt", "score_amp"], ascending=[True, False])[exp_cols].to_csv(OUT_DIR / "trades_best.csv", index=False)

    res_out = {
        "weights": WEIGHTS, "thr_p80": thr_p80, "thr_p85": thr_p85, "thr_base_p80": thr_base_p80,
        "exit_matrix": exit_matrix, "mono": mono, "layer_ablation": layer_ablation,
        "comp_ablation": comp_ablation, "s4_cmp_1sl_hi": s4_cmp_hi, "s4_cmp_2sl_fifo": s4_cmp_2sl,
        "cliff": cliff, "max_cliff_pp": round(max_cliff, 3),
        "pert_pass": pert_pass, "pert_pass_rate": round(pert_pass / 50.0, 3),
        "pert_median_alpha_pp": round(float(np.median(pert_alphas)), 3),
        "pert_median_nav": round(float(np.median(pert_navs)), 3),
        "pbo": pbo,
        "n_pool_total": int(len(df)), "n_dev_total": int(len(dev)), "n_oos_total": int(len(oos)),
    }
    (CACHE_DIR / "full_audit_results.json").write_text(json.dumps(res_out, indent=2, ensure_ascii=False))
    print(f"[step4 DONE] Saved full_audit_results.json, monthly_comparison.csv, trades_20cm_intraday_best.csv")


if __name__ == "__main__":
    main()

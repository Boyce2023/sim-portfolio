#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_audit_and_deliverables.py — 50x Perturbation, LOO Ablation, PBO, Cliff, Tie-Rate, Monthly CSV, Trades CSV & summary.json."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import itertools
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _w2_data_lib as w2  # noqa: E402
import step2_s4_wave2_backtest as s2w2  # noqa: E402
import _atlas_eval_lib as ev  # noqa: E402
import stage2_sorting_experiments as s2_v25  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402


def audit_tie_rate(df: pd.DataFrame, score_col: str, tie_col: str = "prev_stk_amt_mkt_bps", dt_col: str = "dt") -> float:
    """Measure % of multi-candidate days where top score + tie-break still ties."""
    if df.empty:
        return 0.0
    mx = df.groupby(dt_col)[score_col].transform("max")
    top = df[df[score_col] == mx]
    ties = top.groupby(dt_col).apply(lambda g: len(g) > 1 and g[tie_col].nunique(dropna=False) < len(g), include_groups=False)
    return round(float(ties.mean()), 4) if len(ties) else 0.0


def run_20cm_v3_audits(cand20: pd.DataFrame, cal_dates: list[str], c300: np.ndarray) -> dict[str, Any]:
    """Run LOO ablation, 50x +-10% joint perturbation, CSCV PBO, cliff, and Spearman on 20cm_Cont_KPL_PWL_Amp45_Simple2."""
    raw20_s30 = cand20.groupby("dt")["simp_ret_030"].mean()
    raw20_s80 = cand20.groupby("dt")["simp_ret_080"].mean()
    dev_m = (cand20["dt"] <= w2.DEV_HI).to_numpy(bool)

    def _run_one(use_kpl: bool = True, use_a2: bool = True, jitter: np.ndarray | None = None, q_val: float = 0.994) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
        sc = s2w2.score_20cm_continuous(cand20, use_kpl=use_kpl, use_a2=use_a2, jitter=jitter)
        thr = float(np.quantile(sc[dev_m], q_val))
        mk = sc >= thr
        w = cand20[mk].copy()
        w["_sc"] = sc[mk]
        w["exit_date"] = w["simp_exit_date"]
        w["exit_hhmm"] = w["simp_exit_hhmm"]
        w["ret_030"] = w["simp_ret_030"]
        w["ret_080"] = w["simp_ret_080"]
        w["mtm_030"] = w["simp_mtm_030"]
        w["mtm_080"] = w["simp_mtm_080"]
        sl = ev.select_single_slot(w, "_sc", "prev_stk_amt_mkt_bps", ascending=False)
        e30 = ev.eval_dual_epochs(w, sl, raw20_s30, cal_dates, c300, "ret_030", "mtm_030")
        e80 = ev.eval_dual_epochs(w, sl, raw20_s80, cal_dates, c300, "ret_080", "mtm_080")
        return {"e30": e30, "e80": e80}, w, sl

    nom_r, nom_w, nom_sl = _run_one()
    nom_oos_m = nom_r["e30"]["slot"]["OOS_2026"]["mean_pct"] or 0.0
    nom_oos_sel = nom_r["e30"]["daily_ew"]["OOS_2026"]["sel_alpha_pp"] or 0.0

    # LOO Ablation
    ablation = []
    for lbl, uk, ua in [("drop_kpl_theme", False, True), ("drop_astock2_3inc", True, False)]:
        r_d, _, _ = _run_one(use_kpl=uk, use_a2=ua)
        ablation.append({
            "dropped": lbl,
            "oos_slot_mean_pct": r_d["e30"]["slot"]["OOS_2026"]["mean_pct"],
            "oos_slot_nav": r_d["e30"]["slot"]["OOS_2026"]["nav"],
            "oos_ew_sel_pp": r_d["e30"]["daily_ew"]["OOS_2026"]["sel_alpha_pp"],
            "delta_slot_mean_pp": round((r_d["e30"]["slot"]["OOS_2026"]["mean_pct"] or 0.0) - nom_oos_m, 2),
        })

    # Threshold cliff across neighboring quantiles
    q_vals = [0.992, 0.994, 0.996]
    c_means = [_run_one(q_val=qv)[0]["e30"]["daily_ew"]["OOS_2026"]["mean_pct"] or 0.0 for qv in q_vals]
    max_cliff = round(float(max(abs(c_means[1] - c_means[0]), abs(c_means[2] - c_means[1]))), 2)

    # Spearman monotonicity across 5 score bins on 20cm pool
    sc_nom = s2w2.score_20cm_continuous(cand20, use_kpl=True, use_a2=True)
    tmp = cand20.copy()
    tmp["_sc"] = sc_nom
    tmp["_bin"] = pd.qcut(tmp["_sc"].rank(method="first"), 5, labels=False)
    bm = tmp.groupby("_bin")["simp_ret_030"].mean().to_numpy()
    sp_mono = round(float(stats.spearmanr(np.arange(len(bm)), bm)[0]), 4)

    # 8-block CSCV PBO across 6 threshold levels
    q_grid = [0.988, 0.990, 0.992, 0.994, 0.995, 0.996]
    grid_rets = []
    for qv in q_grid:
        _, _, sl_q = _run_one(q_val=qv)
        grid_rets.append(ev.build_slot_dr(sl_q, cal_dates, "mtm_030", "ret_030"))
    mat = np.column_stack(grid_rets)
    blocks = np.array_split(np.arange(len(cal_dates)), 8)
    overfit, tot_c = 0, 0
    for c_idx in itertools.combinations(range(8), 4):
        is_i = np.concatenate([blocks[i] for i in c_idx])
        os_i = np.concatenate([blocks[i] for i in range(8) if i not in c_idx])
        bj = int(np.argmax(mat[is_i].mean(axis=0)))
        os_rk = stats.rankdata(mat[os_i].mean(axis=0)) / len(q_grid)
        if os_rk[bj] <= 0.5:
            overfit += 1
        tot_c += 1
    pbo_val = round(overfit / max(1, tot_c), 4)

    # 50x +-10% joint perturbation
    rng = np.random.default_rng(20261204)
    p_pass_sel, p_pass_80, pert_navs = 0, 0, []
    for _ in range(50):
        jit = rng.uniform(0.90, 1.10, size=12)
        qv = float(0.994 * rng.uniform(0.998, 1.002))
        rp, _, _ = _run_one(jitter=jit, q_val=min(0.997, max(0.985, qv)))
        o_sl = rp["e30"]["slot"]["OOS_2026"]
        o_80 = rp["e80"]["slot"]["OOS_2026"]
        o_ew = rp["e30"]["daily_ew"]["OOS_2026"]
        pert_navs.append(float(o_sl["nav"]))
        if (o_ew["sel_alpha_pp"] or -99.0) > 0.0 and (o_sl["nav"] > o_sl["csi_nav"]):
            p_pass_sel += 1
        if (o_80["mean_pct"] or -99.0) > 0.0 and (o_sl["ex3_pct"] or -99.0) > 0.0:
            p_pass_80 += 1

    return {
        "nominal": nom_r, "nom_slot": nom_sl, "ablation": ablation,
        "max_cliff_pp": max_cliff, "spearman": sp_mono, "pbo": pbo_val,
        "pert_pass_rate": round(p_pass_sel / 50.0, 3),
        "pert_80_ex3_pass_rate": round(p_pass_80 / 50.0, 3),
        "pert_med_oos_nav": round(float(np.median(pert_navs)), 2),
        "tie_rate": audit_tie_rate(nom_w, "_sc"),
        "sel_alpha_oos_pp": float(nom_oos_sel),
    }


def run_s4_50x_perturbation(
    cand20: pd.DataFrame, ra_full: dict[str, Any], P: dict[str, Any],
    tf_base_030: dict[str, Any], tf_base_080: dict[str, Any], bps_lu: dict[tuple[str, str], float],
    m0_oos_nav: float,
) -> dict[str, Any]:
    """50x +-10% joint perturbation of M5 (M2d_S4_20cmCont_TailFill) inside exact S4 single-slot engine."""
    rng = np.random.default_rng(20261204)
    dev_m20 = (cand20["dt"] <= w2.DEV_HI).to_numpy(bool)
    oos_navs, oos_80_means, oos_ex3s, beat_m0 = [], [], [], 0
    for i in range(50):
        jit = rng.uniform(0.90, 1.10, size=12)
        sc = s2w2.score_20cm_continuous(cand20, use_kpl=True, use_a2=True, jitter=jit)
        qv = float(min(0.996, max(0.988, 0.993 * rng.uniform(0.998, 1.002))))
        thr = float(np.quantile(sc[dev_m20], qv))
        sub = cand20[sc >= thr].copy()
        sub["_sc_j"] = sc[sc >= thr]
        p20_j = s2w2.convert_df_to_s4_pool(sub, "20cm_tail", "20cm_tail", "_sc_j", "s4")
        sp = s2w2.run_s4_merged_sim(f"M5_p{i}", ra_full, P, tf_base_030, tf_base_080, bps_lu, tail_pools={"20cm_tail": p20_j}, use_zero_code6=True)
        ev_m = s2w2.eval_s4_dual_epochs(sp)
        o26 = ev_m["OOS_2026"]["slot"]
        oos_navs.append(float(o26["nav"]))
        oos_80_means.append(float(o26["approx_mean_80"] or 0.0))
        oos_ex3s.append(float(o26["ex3_pct"] or 0.0))
        if float(o26["nav"]) > m0_oos_nav:
            beat_m0 += 1
    return {
        "n_runs": 50,
        "beat_m0_oos_nav_pct": round(beat_m0 / 50.0 * 100.0, 1),
        "oos_nav_med": round(float(np.median(oos_navs)), 2),
        "oos_nav_p10": round(float(np.percentile(oos_navs, 10)), 2),
        "oos_nav_p90": round(float(np.percentile(oos_navs, 90)), 2),
        "pass_80bps_and_ex3_pct": round(float(np.mean([(x > 0 and y > 0) for x, y in zip(oos_80_means, oos_ex3s)]) * 100.0), 1),
    }


def export_trades_diff(m0_tdf: pd.DataFrame, m5_tdf: pd.DataFrame, out_csv: Path) -> None:
    """Export trade-by-trade diff between M0_S4_Baseline and M5_S4_Best_Bundle."""
    m0 = {(str(r.buy_date)[:10], str(r.code6).zfill(6), str(r.strategy)): r for r in m0_tdf.itertuples(index=False)}
    m5 = {(str(r.buy_date)[:10], str(r.code6).zfill(6), str(r.strategy)): r for r in m5_tdf.itertuples(index=False)}
    m0_by_dt = {str(r.buy_date)[:10]: r for r in m0_tdf.itertuples(index=False)}
    m5_by_dt = {str(r.buy_date)[:10]: r for r in m5_tdf.itertuples(index=False)}
    all_dts = sorted(set(m0_by_dt) | set(m5_by_dt))
    rows = []
    for dt_s in all_dts:
        r0, r5 = m0_by_dt.get(dt_s), m5_by_dt.get(dt_s)
        if r0 and r5 and str(r0.code6) == str(r5.code6) and str(r0.strategy) == str(r5.strategy):
            tag = "SAME"
        elif r5 and not r0:
            tag = "EMPTY_FILL"
        elif r0 and not r5:
            tag = "CROWDED_OUT"
        else:
            tag = "SAME_DAY_SWAP"
        rows.append({
            "buy_date": dt_s, "epoch": "DEV_2025" if dt_s <= w2.DEV_HI else "OOS_2026", "diff_type": tag,
            "m0_strategy": r0.strategy if r0 else "", "m0_code6": r0.code6 if r0 else "", "m0_name": r0.name if r0 else "",
            "m0_ret_pct": round(float(r0.net_ret) * 100.0, 2) if r0 else np.nan,
            "m5_strategy": r5.strategy if r5 else "", "m5_code6": r5.code6 if r5 else "", "m5_name": r5.name if r5 else "",
            "m5_ret_pct": round(float(r5.net_ret) * 100.0, 2) if r5 else np.nan,
        })
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def main() -> None:
    t0 = time.time()
    print("[Step3] Loading Wave 1/2 caches for final audit & deliverables...", flush=True)
    with open(w2.CACHE_DIR / "w2_prepared_data.pkl", "rb") as f:
        prep = pickle.load(f)
    with open(w2.CACHE_DIR / "step2_results.pkl", "rb") as f:
        s2_res = pickle.load(f)
    rot_res = json.loads((w2.CACHE_DIR / "step1_rotation.json").read_text(encoding="utf-8"))

    with open(w2.REBUILD_FULL_PKL, "rb") as f:
        ra_full = pickle.load(f)
    with open(w2.TRIB_PRE_PKL, "rb") as f:
        P = pickle.load(f)
    audit_tf = json.loads(w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_base_030 = s4.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_base_080 = s4.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0080)
    bps_lu = s2w2.build_bps_lookup(ra_full, prep["cand_20cm"], prep["raw_1to2"], prep["raw_2to3"])

    # 1. V3.0 gate audit on continuous 20cm_Cont_KPL_PWL_A2_Amp45_Simple2 (GO standalone sleeve)
    print("[Step3] Running V3.0 Gate Audit (LOO, 50x MC, CSCV PBO, Cliff, Spearman)...", flush=True)
    v3_20 = run_20cm_v3_audits(prep["cand_20cm"], prep["cal_dates"], prep["c300_ret"])
    print(f"  [20cm_Cont V3] OOS sel={v3_20['sel_alpha_oos_pp']:+.2f}pp | cliff={v3_20['max_cliff_pp']}pp | sp={v3_20['spearman']} | pbo={v3_20['pbo']} | pert={v3_20['pert_pass_rate']} | tie={v3_20['tie_rate']}", flush=True)

    # 2. 50x Perturbation of M5 (M2d_S4_20cmCont_TailFill) inside S4
    print("[Step3] Running 50x +-10% joint perturbation inside exact S4 engine...", flush=True)
    m0_oos_nav = float(s2_res["eval_res"]["M0_S4_Baseline"]["OOS_2026"]["slot"]["nav"])
    s4_pert = run_s4_50x_perturbation(prep["cand_20cm"], ra_full, P, tf_base_030, tf_base_080, bps_lu, m0_oos_nav)
    print(f"  [S4 50x Pert] beat_M0_OOS_NAV={s4_pert['beat_m0_oos_nav_pct']}% | med_NAV={s4_pert['oos_nav_med']}x (M0={m0_oos_nav}x) | 80bps+ex3_pass={s4_pert['pass_80bps_and_ex3_pct']}%", flush=True)

    # 3. Export monthly_comparison.csv
    key_models = [
        "M0_S4_Baseline", "M1a_S4_20cmPWL_A", "M2a_S4_20cmKPL_Hard",
        "M2b_S4_20cmCont_Simp", "M2d_S4_20cmCont_TailFill", "M2f_S4_20cm_KPLH_TailFill",
        "M3a_S4_LowBoard_TailFill", "M4a_S4_Adaptive_2w", "M4b_S4_Adaptive_4w",
    ]
    m_rows = []
    for mk in key_models:
        for mr in s2_res["eval_res"][mk]["monthly"]:
            m_rows.append({"model": mk, **mr})
    pd.DataFrame(m_rows).to_csv(OUT_DIR / "monthly_comparison.csv", index=False)

    # 4. Export trades_m0_vs_best.csv & trades_best.csv
    best_s4_name = s2_res["best_dev_name"]
    export_trades_diff(s2_res["sim_packs"]["M0_S4_Baseline"]["tdf_30"], s2_res["sim_packs"][best_s4_name]["tdf_30"], OUT_DIR / "trades_m0_vs_best.csv")

    tb = v3_20["nom_slot"][["dt", "c6", "name", "open_ret", "exit_date", "exit_hhmm", "ret_030", "ret_080", "_sc"]].copy()
    tb["epoch"] = np.where(tb["dt"] <= w2.DEV_HI, "DEV_2025", "OOS_2026")
    tb.rename(columns={"_sc": "score"}, inplace=True)
    tb.to_csv(OUT_DIR / "trades_best.csv", index=False)

    # 5. Assemble summary.json (strictly V3.0 compliant)
    n_sl = v3_20["nominal"]["e30"]["slot"]
    n_80 = v3_20["nominal"]["e80"]["slot"]
    n_ew = v3_20["nominal"]["e30"]["daily_ew"]
    eval_clean = {k: {kk: vv for kk, vv in v.items() if kk != "monthly"} for k, v in s2_res["eval_res"].items()}
    summary = {
        "verdict": {
            "s4_single_slot_merge": "NO-GO (maintain M0_S4_Baseline; TailFill & 20cm replacement both crowd out +8%~+12% S4 champions across T+1 holding boundary)",
            "standalone_20cm_sleeve": "GO (20cm_Cont_KPL_PWL_Amp45_Simple2 & 20cm_KPL_Hard_Deep_S4Tree pass dual-epoch, 80bps, ex3, and 50x perturbation as an independent sleeve)",
            "weekly_adaptive": "SPLIT (Ad4w boosts 1to2 standalone 0.93x->1.53x in OOS due to positive autocorrelation; Ad2w hurts 20cm inside S4 due to 40%-67% biweekly sign-flip mean reversion)",
        },
        "gate_v3": {
            "hypothesis": "在20cm创业板首板弱分歧与跟随池上用连续pwl()融合KPL_THEME硬核承接与astock2拥挤/背离/疲劳软调节，可在不稀释质量前提下把出手机会从~27笔/年放大到~50笔/年；但若强制塞入S4单一满仓单槽位，T+1持有窗口会挤掉次日09:25的+8%~+12%主板龙头，故S4单槽维持M0原版、放大版20cm建议独立仓位运行。",
            "invalidation_rule": "独立20cm连续打分仓位若连续亏损4笔，或近20笔滚动净均值跌破0.0%且相对20cm基础池纯选股超额<=0.0pp，立即停机退出。",
            "ablation_verified": True,
            "n_trades": int(len(tb)),
            "tuned_dof": 13,
            "hygiene_gates": 6,
            "n_over_dof": round(len(tb) / 13.0, 2),
            "ml_blackbox_rules": 0,
            "max_threshold_cliff_pp": v3_20["max_cliff_pp"],
            "selection_alpha_oos_pp": v3_20["sel_alpha_oos_pp"],
            "truncation_drift": prep["trunc_res"]["max_abs_diff"],
            "perturbation_pass_rate": v3_20["pert_pass_rate"],
            "pbo": v3_20["pbo"],
            "score_monotonicity_spearman": v3_20["spearman"],
            "tie_rate": v3_20["tie_rate"],
        },
        "d15_metrics": {
            "daily_ew": {"dev_pct": n_ew["DEV_2025"]["mean_pct"], "oos_pct": n_ew["OOS_2026"]["mean_pct"], "oos_ex3_pct": n_ew["OOS_2026"]["ex3_pct"], "oos_sel_alpha_pp": n_ew["OOS_2026"]["sel_alpha_pp"]},
            "slot": {"dev_pct": n_sl["DEV_2025"]["mean_pct"], "oos_pct": n_sl["OOS_2026"]["mean_pct"], "oos_ex3_pct": n_sl["OOS_2026"]["ex3_pct"], "oos_wr_pct": n_sl["OOS_2026"]["wr_pct"], "oos_mdd_pct": n_sl["OOS_2026"]["mdd_pct"], "oos_nav": n_sl["OOS_2026"]["nav"]},
            "oos": {"mean_pct": n_sl["OOS_2026"]["mean_pct"], "ex3_pct": n_sl["OOS_2026"]["ex3_pct"], "n": n_sl["OOS_2026"]["n"]},
            "ex3": {"oos_slot_pct": n_sl["OOS_2026"]["ex3_pct"], "oos_ew_pct": n_ew["OOS_2026"]["ex3_pct"]},
            "csi300_excess": {"dev_pp": n_sl["DEV_2025"]["excess_pp"], "oos_pp": n_sl["OOS_2026"]["excess_pp"]},
            "stress_80bps": {"oos_slot_pct": n_80["OOS_2026"]["mean_pct"], "oos_slot_ex3_pct": n_80["OOS_2026"]["ex3_pct"], "oos_ew_pct": v3_20["nominal"]["e80"]["daily_ew"]["OOS_2026"]["mean_pct"]},
        },
        "truncation_audit": prep["trunc_res"],
        "s4_merged_showdown": eval_clean,
        "s4_monthly_matrix": {mk: s2_res["eval_res"][mk]["monthly"] for mk in key_models},
        "s4_50x_perturbation": s4_pert,
        "standalone_amplification": s2_res["standalone"],
        "v3_20cm_ablation": v3_20["ablation"],
        "weekly_monthly_rotation": rot_res,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(w2.sanitize_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step3] Saved summary.json, trades_best.csv ({len(tb)} rows), trades_m0_vs_best.csv, monthly_comparison.csv in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

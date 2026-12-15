#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_build_summary_and_trades.py — Assemble code-verified summary.json & trades_best.csv for 独立卡异动."""
from __future__ import annotations

import json, os, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
sys.path.insert(0, str(CUR))
import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402
from step3_stage34_oos_and_robustness import _build_trades  # noqa: E402


def main() -> None:
    best_pq = lp.CACHE_DIR / "trades_RA_Wide_PWAll_3_5B_1.3T_WC5.parquet"
    df_best = pd.read_parquet(best_pq).copy()
    df_best["sig_date"] = df_best["orig_sig_date"].astype(str).str[:10]
    df_best["strategy"] = "duli_ka_yidong_ra"
    keep_cols = [
        "sig_date", "buy_date", "buy_hhmm", "exit_date", "exit_hhmm",
        "code6", "name", "strategy", "streak", "pre_stk", "gap_days",
        "sp10_t", "mkt_t", "t_amt_yi", "t1_open_ret", "exit_reason",
        "hold_days", "gross_ret", "net_ret_080", "net_ret_120",
    ]
    df_best[keep_cols].to_csv(CUR / "trades_best.csv", index=False)

    d15 = pd.read_csv(CUR / "stage3_oos_d15_matrix.csv")
    ra_rows = {r["window"]: r for r in d15[d15["candidate"] == "RA_Wide_PWAll_3_5B_1.3T_WC5"].to_dict("records")}
    pert = pd.read_csv(CUR / "stage4_ra_wide_perturbations.csv")
    aud = json.loads((CUR / "stage4_ra_wide_audit.json").read_text(encoding="utf-8"))
    pit0 = json.loads((CUR / "step0_pit_audit.json").read_text(encoding="utf-8"))
    g5 = pd.read_csv(CUR / "gate5_s6_placements.csv")
    sub = pd.read_csv(CUR / "gate5_subaccount_comparison.csv")

    # Compute exact max_threshold_cliff_pp across ordered numeric sweeps
    cliffs = []
    for pfx in ("sp10<=", "Mkt>=", "wc=", "amt>=", "opMax<="):
        vals = pert[pert["pert_id"].str.startswith(pfx)]["avg80_25_26%"].to_numpy(float)
        if pfx == "wc=":
            vals = vals[1:]  # ordered -3%, -4%, -5%, -6%, -7%
        if len(vals) >= 2:
            cliffs.append(float(np.max(np.abs(np.diff(vals)))))
    max_cliff = round(max(cliffs), 2)

    # Exact selection_alpha_oos_pp vs matched raw base (RAW_10cm_Near12_RA_1.3T_WC5)
    bms, c3_px, c3_ret, d2prev = lp.load_indices()
    cal = sorted(c3_px.keys())
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal], dtype=np.float64) for k in ("60", "00")}
    pool = pd.read_parquet(lp.CACHE_DIR / "prewave_mother_pool.parquet")
    oh = pd.read_parquet(lp.CACHE_DIR / "prewave_cand_ohlc.parquet")
    stk_map = ls.build_stk_dict(oh, cal)
    a14 = pool["a14_t_ok"] & (pool["sp10_t"] > 0.0) & (pool["sp10_t"] <= 12.0)
    raw_df = _build_trades(pool, stk_map, imaps, False, {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}, a14 & (pool["mkt_t"] >= 1.3))
    raw26 = ls.eval_d15(raw_df, cal, c3_px, c3_ret, d2prev, "2026-01-01", "2026-12-14", 1, 80)
    raw2526 = ls.eval_d15(raw_df, cal, c3_px, c3_ret, d2prev, "2025-01-01", "2026-12-14", 1, 80)
    sel_alpha_26 = round(float(ra_rows["P3_2026_OOS"]["avg80%"]) - float(raw26["avg%"]), 2)

    n_trades, tuned_dof = int(len(df_best)), 5
    summary = {
        "strategy_name_cn": "独立卡异动",
        "project_id": "PreWave_Abn_T1_T3",
        "verdict": "PASS_SUBACCOUNT",
        "verdict_detail": {
            "s6_main_tier1_or_tier2": "FAIL",
            "subaccount_ra_wide_10pct": "PASS_SUBACCOUNT",
            "tail_route_b": "WATCH",
        },
        "gate_v3": {
            "hypothesis": "1-2板预热后洗盘1-8天再连板至3-5板时，因前期垫高10日涨幅基准导致提前贴近10日100%异动线（<=12%），早盘兑现与控异动预期抛压在T+1上午09:25形成低吸承接点，而主升筹码尚未派发完毕；待T+3走完主升末段卖出，次日低开<=-5%则认错斩仓，昨市场成交额<1.3T低量期停机。",
            "invalidation_rule": "硬开关：昨全市场成交额<1.3T停机；个股破位：买后次日09:25低开<=-5%直接斩仓；策略级失效：120bps下连续亏损>=3笔或滚动10笔胜率<50%立即降为纸盘观察（2025-2026最大连亏仅2笔）。",
            "ablation_verified": True,
            "n_trades": n_trades,
            "tuned_dof": tuned_dof,
            "hygiene_gates": 6,
            "n_over_dof": round(n_trades / tuned_dof, 2),
            "ml_blackbox_rules": 0,
            "max_threshold_cliff_pp": max_cliff,
            "selection_alpha_oos_pp": sel_alpha_26,
            "selection_alpha_oos_dew_pp": round(float(ra_rows["P3_2026_OOS"]["dew80%"]) - float(raw26["dew%"]), 2),
            "selection_alpha_2526_pp": round(float(ra_rows["M3_25_26"]["avg80%"]) - float(raw2526["avg%"]), 2),
            "truncation_drift": float(pit0["truncation_drift_20241231"]),
            "perturbation_pass_rate": float(aud["pass80_26"]),
            "perturbation_pass_rate_2526_120bps": float(aud["pass120_2526"]),
            "pbo": float(aud["pbo_pert"]),
        },
        "d15_metrics": {
            "daily_ew": {k: {"n": int(v["n_raw"]), "wr%": v["wr80%"], "dew80%": v["dew80%"], "dew_ex300_pp": v["dew_ex300_pp"]} for k, v in ra_rows.items()},
            "slot": {k: {"n_slot": int(v["n_slot"]), "nav80x": v["nav80x"], "nav120x": v["nav120x"], "s2_nav80x": v["s2_nav80x"], "mdd80%": v["mdd80%"], "mdd120%": v["mdd120%"]} for k, v in ra_rows.items()},
            "oos": {k: ra_rows[k] for k in ("P3_2026_OOS", "P4_2026H2", "P5_2610_Plus")},
            "ex3": {k: {"ex1_80x": v["ex1_80x"], "ex3_80x": v["ex3_80x"], "ex1_120x": v["ex1_120x"], "ex3_120x": v["ex3_120x"]} for k, v in ra_rows.items()},
            "csi300_excess": {k: {"c300x": v["c300x"], "ex300_80pp": v["ex300_80pp"], "ex300_120pp": v["ex300_120pp"]} for k, v in ra_rows.items()},
            "stress_80bps": {k: {"nav80x": v["nav80x"], "ex3_80x": v["ex3_80x"], "mdd80%": v["mdd80%"]} for k, v in ra_rows.items()},
        },
        "gate5_s6_summary": g5[["spec", "pw_n_m3", "M2_nav80", "M3_nav80", "M3_stripCasc80", "M3_nav120", "M3_stripCasc120", "P3_26_nav80", "MC150_p10_M3"]].to_dict("records"),
        "subaccount_v3_summary": sub[sub["window"].isin(["E25_26", "E26", "ALL_5Y"])].to_dict("records"),
    }
    (CUR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote trades_best.csv ({n_trades} rows) & summary.json (cliff={max_cliff}pp, sel_alpha_26={sel_alpha_26:+.2f}pp)")


if __name__ == "__main__":
    main()

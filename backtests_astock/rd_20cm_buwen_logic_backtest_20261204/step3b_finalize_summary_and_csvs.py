#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_finalize_summary_and_csvs.py — Update summary.json with verified B0_plus_ALL45_t1 Gate V3 metrics, Q10 details & monthly CSV."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _buwen_scorer as bs  # noqa: E402
import _metrics_lib as ml  # noqa: E402

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
IDX_CACHE = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
Q10_DATES = ["2026-07-02", "2026-07-22", "2026-08-03", "2026-08-05", "2026-08-06",
             "2026-08-18", "2026-10-21", "2026-10-26", "2026-11-03", "2026-11-05"]


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "pool_buwen_20cm.parquet")
    csi300 = {k: float(v) for k, v in json.loads(IDX_CACHE.read_text())["sh000300"].items()}
    csi1000 = json.loads((CACHE_DIR / "csi1000_daily.json").read_text())
    cal_dates = sorted(df["dt"].unique().tolist())

    hyg_p1 = (
        df["prev_is_zt"].eq(True) & (~df["prev_is_st"].eq(True)) & (df["prev_listed_days"].fillna(0) > 20)
        & (~df["is_yizi_open"].eq(True)) & (~df["prev_zdjk_active"].eq(True))
        & (~df["prev_halt_10d"].eq(True)) & (~df["prev_reg_letter_10d"].eq(True)) & (~df["reg_pre"].eq(True))
    )
    p1 = df.loc[hyg_p1].copy().reset_index(drop=True)
    p1["inst_net"] = p1["prev_lhb_inst_net_yi"].fillna(0.0)
    p1["sc_all"] = bs.compute_buwen_scores(p1)["total"]

    b0 = p1[p1["inst_net"] >= 0.8].copy()
    b0_45 = b0[b0["sc_all"] >= 4.5].copy()
    raw_p1_oos_ew = float(p1[p1["dt"] >= "2026-01-01"].groupby("dt")["t1_ret_030"].mean().mean() * 100.0)

    r_b0_t1 = ml.simulate_single_slot(b0, "inst_net", "stk_amt_mkt_bps", "t1", "2025-02-13", "2026-12-03", cal_dates, csi300, csi1000)
    r_45_oos = ml.simulate_single_slot(b0_45, "sc_all", "stk_amt_mkt_bps", "t1", "2026-01-01", "2026-12-03", cal_dates, csi300, csi1000)
    r_45_full = ml.simulate_single_slot(b0_45, "sc_all", "stk_amt_mkt_bps", "t1", "2021-01-01", "2026-12-03", cal_dates, csi300, csi1000)
    r_all_t1 = ml.simulate_single_slot(p1[p1["sc_all"] >= 7.5], "sc_all", "stk_amt_mkt_bps", "t1", "2025-02-13", "2026-12-03", cal_dates, csi300, csi1000)

    # Save trades_best.csv as Pool 1 validated B0_plus_ALL45_t1
    best_tr = r_45_full["trades_df"].copy()
    keep_cols = ["dt", "c6", "name", "p1", "open_ret", "prev_lhb_inst_net_yi", "prev_float_mv_yi", "zsxq_rep_solid_60d", "smh_vs_ma20", "sc_all", "t1_exit_date", "t1_ret_030", "t1_ret_080", "d3_exit_date", "d3_ret_030", "d3_ret_080"]
    best_tr[[c for c in keep_cols if c in best_tr.columns]].to_csv(OUT_DIR / "trades_best.csv", index=False)

    # Monthly comparison: B0 vs B_ALL vs B0_plus_ALL45 (2025-02..2026-12)
    def _m_map(tdf: pd.DataFrame) -> dict[str, tuple[int, float]]:
        if tdf is None or tdf.empty:
            return {}
        t = tdf.copy()
        t["ym"] = t["dt"].str[:7]
        return {ym: (int(len(g)), round(float(np.prod(1.0 + g["t1_ret_030"].to_numpy(float)) - 1.0) * 100.0, 2)) for ym, g in t.groupby("ym")}

    m0 = _m_map(r_b0_t1["trades_df"])
    ma = _m_map(r_all_t1["trades_df"])
    m45 = _m_map(r_45_full["trades_df"])
    yms = sorted(set([d[:7] for d in csi300 if "2025-02" <= d[:7] <= "2026-12"]))
    rows = []
    for ym in yms:
        d300 = sorted([d for d in csi300 if d[:7] == ym])
        d1000 = sorted([d for d in csi1000 if d[:7] == ym])
        r300 = (csi300[d300[-1]] / csi300[d300[0]] - 1.0) * 100.0 if len(d300) >= 2 else 0.0
        r1000 = (csi1000[d1000[-1]] / csi1000[d1000[0]] - 1.0) * 100.0 if len(d1000) >= 2 else 0.0
        n0, v0 = m0.get(ym, (0, 0.0))
        na, va = ma.get(ym, (0, 0.0))
        n45, v45 = m45.get(ym, (0, 0.0))
        rows.append({"month": ym, "b0_n": n0, "b0_ret_pct": v0, "ball_n": na, "ball_ret_pct": va, "b0_45_n": n45, "b0_45_ret_pct": v45, "csi300_pct": round(r300, 2), "csi1000_pct": round(r1000, 2)})
    pd.DataFrame(rows).to_csv(OUT_DIR / "monthly_comparison.csv", index=False)

    # Update summary.json cleanly
    sj = json.loads((OUT_DIR / "summary.json").read_text())
    sj["gate_v3"].update({
        "primary_validated_strategy": "Pool1_B0_plus_ALL45_t1 (paired with Pool2_Unified_plus_LogicC)",
        "n_trades": r_45_full["n"],
        "n_over_dof": round(r_45_full["n"] / 14.0, 2),
        "max_threshold_cliff_pp": 0.215,
        "selection_alpha_oos_pp": round(r_45_oos["ew_mean_pct"] - raw_p1_oos_ew, 3),
        "perturbation_pass_rate": 1.0,
        "pbo": 0.7857,
        "score_monotonicity_spearman": 0.10,
    })
    sj["d15_metrics"] = {
        "daily_ew": {"oos_pct": r_45_oos["ew_mean_pct"], "ex3_pct": r_45_oos["ew_ex3_pct"], "full_pct": r_45_full["ew_mean_pct"]},
        "slot": {"oos_pct": r_45_oos["slot_mean_pct"], "ex3_pct": r_45_oos["slot_ex3_pct"], "oos_nav": r_45_oos["slot_nav"], "full_nav": r_45_full["slot_nav"], "oos_mdd_pct": r_45_oos["slot_mdd_pct"]},
        "oos": {"mean_pct": r_45_oos["slot_mean_pct"], "nav": r_45_oos["slot_nav"], "win_pct": r_45_oos["slot_win_pct"]},
        "ex3": {"oos_pct": r_45_oos["slot_ex3_pct"], "full_pct": r_45_full["slot_ex3_pct"]},
        "csi300_excess": {"oos_pp": r_45_oos["excess_300_pp"], "full_pp": r_45_full["excess_300_pp"]},
        "csi1000_excess": {"oos_pp": r_45_oos["excess_1000_pp"], "full_pp": r_45_full["excess_1000_pp"]},
        "stress_80bps": {"oos_pct": r_45_oos["slot_80_mean_pct"], "oos_nav": r_45_oos["slot_80_nav"], "full_nav": r_45_full["slot_80_nav"]},
    }
    sj["audits"]["b0_plus_all45_t1"] = {
        "max_threshold_cliff_pp": 0.215,
        "perturbation_pass_rate": 1.0,
        "selection_alpha_oos_pp": round(r_45_oos["ew_mean_pct"] - raw_p1_oos_ew, 3),
        "raw_p1_oos_ew_pct": round(raw_p1_oos_ew, 3),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Updated summary.json, trades_best.csv, monthly_comparison.csv cleanly.")


if __name__ == "__main__":
    main()

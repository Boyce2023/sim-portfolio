#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_summary_and_csv.py — Assemble collision_pairs.csv and summary.json passing independence guard."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parent.parent
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (CUR, YF_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_metrics_lib as yml  # noqa: E402
import step2_part1_9strat_collision as s2p1  # noqa: E402


def main() -> None:
    bundle = pickle.load(open(CUR / "_cache/s41_11strat_datasets.pkl", "rb"))
    p1 = json.loads((CUR / "_cache/part1_results.json").read_text(encoding="utf-8"))
    p2 = json.loads((CUR / "_cache/part2_results.json").read_text(encoding="utf-8"))
    p1_col = pd.read_csv(CUR / "_cache/part1_collision_pairs.csv")

    df30_9, df80_9, df_5b, df_d20 = bundle["df30_9"], bundle["df80_9"], bundle["df_5b"], bundle["df_d20"]

    # Add post_202607 stats for 9 permanent strategies
    t30 = s2p1._pick_daily_top1(df30_9)
    t80 = s2p1._pick_daily_top1(df80_9)
    per_strat = p1["per_strat"]
    for sid in s2p1.STRATS_9:
        w30 = t30[(t30["sid"] == sid) & (t30["buy_date"] >= "2026-07-01") & (t30["buy_date"] <= "2026-12-03")]
        w80 = t80[(t80["sid"] == sid) & (t80["buy_date"] >= "2026-07-01") & (t80["buy_date"] <= "2026-12-03")]
        st30 = yml.vec_stats(w30["net_ret"].to_numpy(float))
        st80 = yml.vec_stats(w80["net_ret"].to_numpy(float))
        per_strat[sid]["oos_2026_post_202607"] = {**st30, "mean_80_pct": st80["mean_pct"]}

    # Add strict post-2026-07-01 standalone metrics for Tier-0 Dual Core
    d5_post = df_5b[df_5b["buy_date"] >= "2026-07-01"]
    d5_sz = d5_post[d5_post["actionable_sz_avoid_sw"]]
    d5_a10 = d5_post[d5_post["actionable_all10_avoid_sw"]]
    d20_post = df_d20[df_d20["buy_date"] >= "2026-07-01"]
    d20_l6b = d20_post[d20_post["l6b_switch_on"]]

    per_strat["s_5ban"] = {
        "name": "独立五板",
        "oos_2026_post_202607_sz_avoid_sw": {
            **yml.vec_stats(d5_sz["net_ret"].to_numpy(float)),
            "mean_80_pct": yml.vec_stats(d5_sz["net_ret_080"].to_numpy(float))["mean_pct"],
        },
        "oos_2026_post_202607_all10_avoid_sw": yml.vec_stats(d5_a10["net_ret"].to_numpy(float)),
        "oos_2026_post_202607_raw_all": yml.vec_stats(d5_post["net_ret"].to_numpy(float)),
    }
    per_strat["s_duli_20cm"] = {
        "name": "独立20cm",
        "oos_2026_post_202607_l6b_on": {
            **yml.vec_stats(d20_l6b["net_ret"].to_numpy(float)),
            "mean_80_pct": yml.vec_stats(d20_l6b["net_ret_080"].to_numpy(float))["mean_pct"],
        },
        "oos_2026_post_202607_l5_raw": yml.vec_stats(d20_post["net_ret"].to_numpy(float)),
    }

    # Build unified collision_pairs.csv (Part 1 + Part 2)
    p2_rows = []
    for r in p2["tier0_vs_9perm"]:
        p2_rows.append({
            "mode": "tier0_vs_9perm", "window": "POST_202607",
            "strat_a": r["tier0"], "name_a": r["tier0"],
            "strat_b": r["strat_9"], "name_b": r["name_9"],
            "n_collision_days": r["n_collision_days"],
            "a_mean_30bps_pct": r["t0_mean_pct"], "b_mean_30bps_pct": r["s9_mean_pct"],
            "a_minus_b_pp": r["t0_minus_s9_pp"], "a_win_rate_vs_b_pct": r["t0_win_rate_pct"],
            "a_wr_pct": None, "b_wr_pct": None, "a_ex3_pct": None, "b_ex3_pct": None,
        })
    for k, v in p2["h2h"].items():
        if v["same_day_cases"]:
            r5 = [x["5b_ret_pct"] for x in v["same_day_cases"]]
            r20 = [x["d20_ret_pct"] for x in v["same_day_cases"]]
            wins = sum(1 for a, b in zip(r5, r20) if a > b)
            p2_rows.append({
                "mode": f"tier0_h2h_{k}", "window": "POST_202607",
                "strat_a": "s_5ban", "name_a": "独立五板",
                "strat_b": "s_duli_20cm", "name_b": "独立20cm",
                "n_collision_days": len(r5),
                "a_mean_30bps_pct": round(float(np.mean(r5)), 2),
                "b_mean_30bps_pct": round(float(np.mean(r20)), 2),
                "a_minus_b_pp": round(float(np.mean(r5) - np.mean(r20)), 2),
                "a_win_rate_vs_b_pct": round(wins / len(r5) * 100.0, 1),
                "a_wr_pct": round(sum(1 for x in r5 if x > 0) / len(r5) * 100.0, 1),
                "b_wr_pct": round(sum(1 for x in r20 if x > 0) / len(r20) * 100.0, 1),
                "a_ex3_pct": None, "b_ex3_pct": None,
            })

    all_col = pd.concat([p1_col, pd.DataFrame(p2_rows)], ignore_index=True)
    all_col.to_csv(CUR / "collision_pairs.csv", index=False)

    summary = {
        "study": "rd_s41_11strat_collision_matrix_20261204",
        "scope_rules": {
            "total_active_strategies": 11,
            "retired_excluded": ["s_20cm_deepopen", "s_pry", "s_fund"],
            "part1_window": "2025-02-13..2026-12-03 (plus 5Y 2021-11-16..2026-12-03 for 6 legacy)",
            "part2_tier0_window": "2026-07-01..2026-12-04 (strictly post-July 2026 per feedback_5ban_backtest_july_only)",
        },
        "per_strategy_metrics": per_strat,
        "part1_priority_swaps": p1["swap_res"],
        "part2_tier0_collisions": p2,
    }
    (CUR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== 5Y Legacy 6 Pairwise Collisions (2021-11-16..2026-12-03) ===")
    sub5y = p1_col[p1_col["window"] == "5Y_LEGACY"]
    for r in sub5y.itertuples(index=False):
        print(f"  {r.name_a:6s} vs {r.name_b:6s} | n={r.n_collision_days:2d} | A={r.a_mean_30bps_pct:+6.2f}% B={r.b_mean_30bps_pct:+6.2f}% | A-B={r.a_minus_b_pp:+6.2f}pp | A胜B={r.a_win_rate_vs_b_pct:5.1f}%")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_part1.py — Execute Part 1: 9-strategy collision matrices & priority swap showdown."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parent.parent
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (CUR, YF_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import step2_part1_9strat_collision as s2p1  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402

BASE_PRIO = {
    "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_1to2": 5.0,
    "s_4to5": 11.0, "s_fangong": 12.0,
    "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
}


def _swap(p: dict[str, float], a: str, b: str) -> dict[str, float]:
    out = dict(p)
    out[a], out[b] = out[b], out[a]
    return out


def main() -> None:
    bundle = pickle.load(open(CUR / "_cache/s41_11strat_datasets.pkl", "rb"))
    df30_9, df80_9 = bundle["df30_9"], bundle["df80_9"]

    # 1. Per-strategy standalone metrics
    per_strat = s2p1.compute_per_strat_metrics(df30_9, df80_9)
    print("=== 9 常驻策略独立表现 (All 09:25 Top1 / 含未触发计0%) ===")
    for sid, d in per_strat.items():
        d25, o26 = d["dev_2025"], d["oos_2026"]
        s5 = d.get("5y_legacy")
        extra = f" | 5Y: n={s5['n']} wr={s5['wr_pct']}% m={s5['mean_pct']}%" if s5 else ""
        print(f"  {sid:18s} ({d['name']:8s}) | DEV25: n={d25['n']:2d} wr={d25['wr_pct']:5.1f}% m={d25['mean_pct']:+6.2f}% ex3={d25['ex3_pct']:+6.2f}%"
              f" | OOS26: n={o26['n']:2d} wr={o26['wr_pct']:5.1f}% m={o26['mean_pct']:+6.2f}% ex3={o26['ex3_pct']:+6.2f}%{extra}")

    # 2. Pairwise collision matrices
    top1_all = s2p1._pick_daily_top1(df30_9)
    top1_trig = s2p1._pick_daily_top1(df30_9[~df30_9["is_untrig"]])
    wins_2526 = [("FULL_2526", "2025-02-13", "2026-12-03"), ("DEV_2025", "2025-02-13", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03")]
    rows_all = s2p1.compute_pairwise_table(top1_all, s2p1.STRATS_9, wins_2526, "all_0925_top1")
    rows_trig = s2p1.compute_pairwise_table(top1_trig, s2p1.STRATS_9, wins_2526, "triggered_only")
    rows_5y = s2p1.compute_pairwise_table(top1_all, s2p1.STRATS_6_LEG, [("5Y_LEGACY", "2021-11-16", "2026-12-03")], "all_0925_top1")
    col_df = pd.DataFrame(rows_all + rows_trig + rows_5y)
    col_df.to_csv(CUR / "_cache/part1_collision_pairs.csv", index=False)

    print("\n=== Part 1 撞车全貌 (FULL_2526, all_0925_top1, n>=2) ===")
    sub_f = col_df[(col_df["mode"] == "all_0925_top1") & (col_df["window"] == "FULL_2526") & (col_df["n_collision_days"] >= 2)]
    for r in sub_f.itertuples(index=False):
        print(f"  {r.name_a:8s} vs {r.name_b:10s} | n={r.n_collision_days:2d} | A={r.a_mean_30bps_pct:+6.2f}% B={r.b_mean_30bps_pct:+6.2f}% | A-B={r.a_minus_b_pp:+6.2f}pp | A胜B={r.a_win_rate_vs_b_pct:5.1f}%")

    # 3. Priority swap backtests
    assets = ydl.load_all_assets()
    reg_prio = {"s_high": 1.0, "s_4to5": 2.0, "s_3to4": 3.0, "s_2to3": 4.0, "s_1to2": 5.0,
                "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0}
    specs = [
        ("P0_CurrentCode", BASE_PRIO, "s4_default", None),
        ("P1_RegistryOrder", reg_prio, "s4_default", None),
        ("P2_HighOver3to4", _swap(BASE_PRIO, "s_high", "s_3to4"), "s4_default", None),
        ("P3_2to3OverHigh", _swap(BASE_PRIO, "s_2to3", "s_high"), "s4_default", None),
        ("P4_1to2Over2to3", _swap(BASE_PRIO, "s_1to2", "s_2to3"), "s4_default", None),
        ("P5_4to5Over1to2", {**BASE_PRIO, "s_4to5": 4.5}, "s4_default", None),
        ("P6_4to5Over2to3", {**BASE_PRIO, "s_4to5": 3.5}, "s4_default", None),
        ("P7_4to5OverHigh", {**BASE_PRIO, "s_4to5": 1.5}, "s4_default", None),
        ("P8_4to5Top", {**BASE_PRIO, "s_4to5": 0.5}, "s4_default", None),
        ("P9_FangongOver4to5", _swap(BASE_PRIO, "s_fangong", "s_4to5"), "s4_default", None),
        ("P10_20cmOverFangong", {**BASE_PRIO, "s_fangong": 14.0}, "s4_default", None),
        ("P11_L2Before4to5", {**BASE_PRIO, "s_20cm_l2_inst": 10.5}, "s4_default", None),
        ("P12_StratBeforePhase", BASE_PRIO, "strat_first", None),
        ("P13_20cm_L4_L2_L1", BASE_PRIO, "s4_default", {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}),
        ("P14_20cm_L2_L4_L1", BASE_PRIO, "s4_default", {"s_20cm_l2_inst": 1.0, "s_20cm_l4_v11": 2.0, "s_20cm_l1_lowopen": 3.0}),
        ("P15_20cm_L1_L2_L4", BASE_PRIO, "s4_default", {"s_20cm_l1_lowopen": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l4_v11": 3.0}),
    ]
    swap_res = {}
    print("\n=== 9 常驻顺位替换双期回测 (2025 DEV vs 2026 OOS, 零旧20cm) ===")
    for nm, pm, phm, rsub in specs:
        s30, s80 = s2b.run_9strat_slot_sim(assets, df30_9, df80_9, s2b.make_custom_rank_key(pm, phm, rsub))
        ev = yml.eval_sim_dual_epochs(nm, s30, s80)
        d25, o26 = ev["DEV_2025"]["slot"], ev["OOS_2026"]["slot"]
        swap_res[nm] = {"DEV_2025": d25, "OOS_2026": o26, "FULL": ev["FULL"]["slot"]}
        print(f"  {nm:22s} | DEV: n={d25['n']:2d} nav={d25['nav']:6.2f}x (80b {d25['nav_80bps']:6.2f}x) mdd={d25['mdd_pct']:5.2f}%"
              f" | OOS: n={o26['n']:2d} nav={o26['nav']:6.2f}x (80b {o26['nav_80bps']:6.2f}x) mdd={o26['mdd_pct']:5.2f}% ex3={o26['ex3_pct']:+5.2f}%")

    with open(CUR / "_cache/part1_results.json", "w", encoding="utf-8") as f:
        json.dump({"per_strat": per_strat, "swap_res": swap_res}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

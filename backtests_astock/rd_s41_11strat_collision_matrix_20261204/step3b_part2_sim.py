#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_part2_sim.py — Run Part 2 Tier-0 collisions, 5B deferral audit & 2026-07-01..12-03 single-slot portfolio sims."""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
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

import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step3_part2_tier0_collision as s3p2  # noqa: E402


def _prep_t0_records(df: pd.DataFrame, sid: str, score_col: str, lo: str, hi: str) -> list[dict[str, Any]]:
    sub = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)].copy()
    recs = []
    for r in sub.to_dict("records"):
        recs.append({
            "buy_date": str(r["buy_date"])[:10],
            "buy_hhmm": 925,
            "exit_date": str(r["exit_date"])[:10],
            "exit_hhmm": int(r["exit_hhmm"]),
            "code6": str(r["code6"]).zfill(6),
            "name": str(r["name"]),
            "strategy": sid,
            "sid": sid,
            "tier": sid,
            "score": float(r[score_col]),
            "net_ret": float(r["net_ret"]),
            "is_untrig": False,
            "mtm_pairs_json": r["mtm_pairs_json"],
            "tie_amt_bps": float(r.get("amt_yi_sig", r.get("amt_yi", 0.0))),
        })
    return recs


def run_s41_with_tier0(
    assets: dict[str, Any],
    df30_9: pd.DataFrame,
    df80_9: pd.DataFrame,
    t0_recs_30: list[dict[str, Any]],
    t0_recs_80: list[dict[str, Any]],
    prio_map: dict[str, float],
    lo_dt: str = "2026-07-01",
    hi_dt: str = "2026-12-03",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run exact single-slot simulator on [lo_dt..hi_dt] with Tier-0 + 9 permanent strategies."""
    d30 = pd.concat([df30_9, pd.DataFrame(t0_recs_30)], ignore_index=True) if t0_recs_30 else df30_9.copy()
    d80 = pd.concat([df80_9, pd.DataFrame(t0_recs_80)], ignore_index=True) if t0_recs_80 else df80_9.copy()
    rk = s2b.make_custom_rank_key(prio_map, "s4_default", None)
    return s2b.run_9strat_slot_sim(assets, d30, d80, rk, lo_dt=lo_dt, hi_dt=hi_dt)


def main() -> None:
    bundle = pickle.load(open(CUR / "_cache/s41_11strat_datasets.pkl", "rb"))
    df30_9, df80_9, df_5b, df_d20 = bundle["df30_9"], bundle["df80_9"], bundle["df_5b"], bundle["df_d20"]

    # 1. Forensic check: 独立五板 一字>=3天顺延6板+ vs 纯5板 (2026-07-01..2026-12-04)
    fb_audit = s3p2.audit_5b_yizi_deferral(df_5b)
    print("=== [Bonus Forensic] 独立五板 纯5板 vs 一字>=3天顺延6板+ (2026-07-01..2026-12-04) ===")
    for sc_nm, cats in fb_audit.items():
        print(f"  Scope={sc_nm}:")
        for cn, st in cats.items():
            print(f"    {cn:34s} | n={st['n']:2d} wr={st['wr_pct']:5.1f}% mean={st['mean_pct']:+6.2f}% med={st['med_pct']:+6.2f}% ex3={st['ex3_pct']:+6.2f}%")

    # 2. Head-to-head 独立五板 vs 独立20cm (2026-07-01..2026-12-04)
    h2h = s3p2.head_to_head_5b_vs_d20(df_5b, df_d20)
    print("\n=== [Part 2a] 独立五板 vs 独立20cm 对撞 (2026-07-01..2026-12-04) ===")
    for k, v in h2h.items():
        print(f"  [{v['tag']}] 5B_days={v['n_5b_days']} D20_days={v['n_d20_days']} | same_day={v['n_same_day']} | 5B_blocks_D20={v['n_5b_blocks_d20']} | D20_blocks_5B={v['n_d20_blocks_5b']}")
        for sc in v["same_day_cases"]:
            print(f"    SAME {sc['date']}: 5B={sc['5b_code']}{sc['5b_name']}({sc['5b_ret_pct']:+.2f}%) vs D20={sc['d20_code']}{sc['d20_name']}({sc['d20_ret_pct']:+.2f}%) -> Winner={sc['winner']}")

    # 3. Tier-0 vs 9 permanent same-day collisions (2026-07-01..2026-12-03)
    d5_sz = df_5b[df_5b["actionable_sz_avoid_sw"]]
    d5_all10 = df_5b[df_5b["actionable_all10_avoid_sw"]]
    d20_l6b = df_d20[df_d20["l6b_switch_on"]]
    c_5b_sz = s3p2.tier0_vs_9perm_collisions(d5_sz, "独立五板(SZ避函+开关)", (["buy_date", "sig_streak", "amt_yi_sig", "code6"], [True, False, False, True]), df30_9)
    c_5b_all10 = s3p2.tier0_vs_9perm_collisions(d5_all10, "独立五板(全市场避函+开关)", (["buy_date", "sig_streak", "amt_yi_sig", "code6"], [True, False, False, True]), df30_9)
    c_d20_l6b = s3p2.tier0_vs_9perm_collisions(d20_l6b, "独立20cm(L6b开关ON)", (["buy_date", "rank_score", "amt_yi", "code6"], [True, False, False, True]), df30_9)
    c_d20_raw = s3p2.tier0_vs_9perm_collisions(df_d20, "独立20cm(L5无开关)", (["buy_date", "rank_score", "amt_yi", "code6"], [True, False, False, True]), df30_9)

    print("\n=== [Part 2b/2c] Tier-0 vs 常驻9策略 同日撞车 (2026-07-01..2026-12-03) ===")
    for row in c_5b_sz + c_5b_all10 + c_d20_l6b:
        print(f"  {row['tier0']:18s} vs {row['name_9']:10s} | n={row['n_collision_days']:2d} | T0={row['t0_mean_pct']:+6.2f}% vs S9={row['s9_mean_pct']:+6.2f}% | diff={row['t0_minus_s9_pp']:+6.2f}pp | T0胜={row['t0_win_rate_pct']:5.1f}%")

    # 4. Portfolio Simulation 2026-07-01..2026-12-03
    assets = ydl.load_all_assets()
    base_p = {
        "s_5ban": 0.1, "s_duli_20cm": 0.2,
        "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_1to2": 5.0,
        "s_4to5": 11.0, "s_fangong": 12.0,
        "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
    }
    r_5b_sz_30 = _prep_t0_records(d5_sz, "s_5ban", "sig_streak", "2026-07-01", "2026-12-03")
    r_5b_sz_80 = _prep_t0_records(d5_sz.assign(net_ret=d5_sz["net_ret_080"], mtm_pairs_json=d5_sz["mtm_pairs_080_json"]), "s_5ban", "sig_streak", "2026-07-01", "2026-12-03")
    r_5b_a10_30 = _prep_t0_records(d5_all10, "s_5ban", "sig_streak", "2026-07-01", "2026-12-03")
    r_5b_a10_80 = _prep_t0_records(d5_all10.assign(net_ret=d5_all10["net_ret_080"], mtm_pairs_json=d5_all10["mtm_pairs_080_json"]), "s_5ban", "sig_streak", "2026-07-01", "2026-12-03")
    r_d20_30 = _prep_t0_records(d20_l6b, "s_duli_20cm", "rank_score", "2026-07-01", "2026-12-03")
    r_d20_80 = _prep_t0_records(d20_l6b.assign(net_ret=d20_l6b["net_ret_080"], mtm_pairs_json=d20_l6b["mtm_pairs_080_json"]), "s_duli_20cm", "rank_score", "2026-07-01", "2026-12-03")

    port_specs = [
        ("S4.1_NoTier0", [], [], base_p),
        ("S4.1_Tier0_5bSZ_Only", r_5b_sz_30, r_5b_sz_80, base_p),
        ("S4.1_Tier0_D20_Only", r_d20_30, r_d20_80, base_p),
        ("S4.1_Tier0_5bSZFirst", r_5b_sz_30 + r_d20_30, r_5b_sz_80 + r_d20_80, base_p),
        ("S4.1_Tier0_20cmFirst_SZ", r_5b_sz_30 + r_d20_30, r_5b_sz_80 + r_d20_80, {**base_p, "s_duli_20cm": 0.1, "s_5ban": 0.2}),
        ("S4.1_Tier0_All10_5bFirst", r_5b_a10_30 + r_d20_30, r_5b_a10_80 + r_d20_80, base_p),
        ("S4.1_Tier0_All10_20cmFirst", r_5b_a10_30 + r_d20_30, r_5b_a10_80 + r_d20_80, {**base_p, "s_duli_20cm": 0.1, "s_5ban": 0.2}),
    ]
    port_res = {}
    print("\n=== [Part 2 Portfolio] 2026-07-01..2026-12-03 单槽实盘模拟对比 ===")
    for nm, t30, t80, pm in port_specs:
        s30, s80 = run_s41_with_tier0(assets, df30_9, df80_9, t30, t80, pm, "2026-07-01", "2026-12-03")
        ev = yml.eval_sim_dual_epochs(nm, s30, s80)
        sl = ev["OOS_2026"]["slot"]
        port_res[nm] = sl
        print(f"  {nm:28s} | n={sl['n']:2d} wr={sl['wr_pct']:5.1f}% m={sl['mean_pct']:+5.2f}% ex3={sl['ex3_pct']:+5.2f}% nav={sl['nav']:6.2f}x (80b {sl['nav_80bps']:6.2f}x) mdd={sl['mdd_pct']:5.2f}% cal={sl['calmar']:7.1f} | {sl['strats']}")

    with open(CUR / "_cache/part2_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "fb_audit": fb_audit, "h2h": h2h,
            "tier0_vs_9perm": c_5b_sz + c_5b_all10 + c_d20_l6b + c_d20_raw,
            "port_res": port_res,
        }, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

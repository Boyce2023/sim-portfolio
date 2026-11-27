#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD051 Step 3B: Pure Scumbag Penalty-Only & Pure Same-Day Tiebreak Ablations + Case Completion."""

import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 violation"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
P2_V22 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p2_rd049_falsekill_audit"
OUT_DIR = f"{SIM}/backtests_astock2/rd051_self_pattern_memory_6strat_20261127"

for p in (OUT_DIR, RD038, RD049, P2_V22):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd038_engine as eng
import _rd049_common as cm49
import step2_targeted_rescue_and_truncation as p2s
import step3_portfolio_and_cases as s3


def main():
    t0 = time.time()
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    feat_df = pd.read_parquet(f"{OUT_DIR}/rd051_self_pattern_features_pit.parquet")

    # Map features onto cache["pools_ext"]
    fmap = {}
    cols = ["c6", "bd", "strategy", "same_scene_n", "same_scene_t1_ret", "same_scene_damian_rate",
            "same_scene_ret_eb_m3", "knn2_k5_n", "knn2_k5_damian_rate", "knn2_k5_ret_eb_m3", "knn1_k5_t0_intr"]
    for st, g in feat_df[cols].groupby("strategy"):
        fmap[st] = g.drop(columns=["strategy"])

    ep_map = {}
    for st in ("1to2", "2to3", "3to4", "high", "pry", "20cm"):
        dp = cache["pools_ext"][st][["code", "buy_date"]].copy()
        dp["c6"] = dp["code"].astype(str).str.zfill(6)
        dp["bd"] = dp["buy_date"].astype(str).str[:10]
        ep_map[st] = dp.merge(fmap[st], on=["c6", "bd"], how="left")

    # Define pure penalty-only & pure tiebreak-only deltas
    def _pen_only(st, w_pen, dm_cut=0.45):
        d = ep_map[st]
        bad = (d["same_scene_n"].fillna(0).to_numpy(float) >= 2) & (
            (d["same_scene_damian_rate"].fillna(0).to_numpy(float) >= dm_cut)
            | (d["same_scene_t1_ret"].fillna(0).to_numpy(float) <= -0.03)
        )
        return np.where(bad, -float(w_pen), 0.0)

    def _tiebreak(st):
        d = ep_map[st]
        # Pure tiebreak within integer-scored days: +/- 0.05 pts so integer thresholds (>=80, >=82, >=90) NEVER cross!
        val = np.clip(d["same_scene_ret_eb_m3"].fillna(0.0).to_numpy(float), -0.10, 0.10)
        return val * 0.4  # in [-0.04, +0.04]

    ablation_sets = {
        "PenOnly_20cm_w4": {"20cm": _pen_only("20cm", 4.0)},
        "PenOnly_20cm_w8": {"20cm": _pen_only("20cm", 8.0)},
        "PenOnly_All6_w6": {st: _pen_only(st, 15.0 if st == "1to2" else 6.0) for st in ep_map},
        "Tiebreak_20cm": {"20cm": _tiebreak("20cm")},
        "Tiebreak_All6": {st: _tiebreak(st) for st in ep_map},
    }

    def _run_sys(sys_name, c_in):
        if sys_name == "V20_76":
            return eng.run_bundle_sim(c_in, cm49.CFG_V20, fee_mode="030")
        if sys_name == "V21":
            return eng.run_bundle_sim(c_in, cm49.CFG_V21, fee_mode="030")
        if sys_name == "V22_2D":
            c_rd = cm49.apply_rd049_filter(c_in, reg_idx, mode="tier", d_l4=12.0, d_l3=9.0, d_l2=9.0, af03_weak=True, pry_cold=True)
            return eng.run_bundle_sim(c_rd, cm49.CFG_V21, fee_mode="030")
        c_p2 = p2s.apply_rescue_filter(c_in, reg_idx, pos_cut=0.50, pry_mkt_cut=50.0, pry_dt_climax=100.0)
        return eng.run_bundle_sim(c_p2, cm49.CFG_V21, fee_mode="030")

    rows = []
    for sys_nm in ("V20_76", "V21", "V22_2D", "V22_P2"):
        sb = _run_sys(sys_nm, cache)
        eb = s3.eval_portfolio_windows(sb, cache)
        for wn in ("WF_2326", "Y2025_2026"):
            m = eb[wn]
            rows.append({"system": sys_nm, "variant": "BASE", "window": wn, "n": m["n"], "wr": m["wr_pct"], "nav": m["nav"], "ex5": m["ex_top5_nav"], "sh": m["sharpe"], "mdd": m["mdd_pct"], "p_wf": 1.0})
        for v_nm, d_dict in ablation_sets.items():
            cm = s3.clone_cache_with_deltas(cache, d_dict, apply_20cm_on="both")
            sv = _run_sys(sys_nm, cm)
            ev = s3.eval_portfolio_windows(sv, cache, ref_dr_wf=sb["dr_wf"], ref_dr_5y=sb["dr_5y"])
            for wn in ("WF_2326", "Y2025_2026"):
                m = ev[wn]
                rows.append({"system": sys_nm, "variant": v_nm, "window": wn, "n": m["n"], "wr": m["wr_pct"], "nav": m["nav"], "ex5": m["ex_top5_nav"], "sh": m["sharpe"], "mdd": m["mdd_pct"], "p_wf": ev["paired"]["wf"]["p"]})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(f"{OUT_DIR}/rd051_step3b_penalty_tiebreak_ablations.csv", index=False, encoding="utf-8-sig")
    print("=== Pure Penalty-Only & Pure Tiebreak-Only Ablations (WF_2326) ===")
    print(res_df[res_df["window"] == "WF_2326"].to_string(index=False))
    print("\n=== Pure Penalty-Only & Pure Tiebreak-Only Ablations (Y2025_2026) ===")
    print(res_df[res_df["window"] == "Y2025_2026"].to_string(index=False))

    # Inspect V20_76 M1_ISLocked_All6 trade diffs
    td = pd.read_csv(f"{OUT_DIR}/rd051_step3_portfolio_trade_diffs.csv")
    print("\n=== V20_76 M1_ISLocked_All6 Trade Diffs ===")
    print(td[(td["system"] == "V20_76") & (td["variant"] == "M1_ISLocked_All6")].to_string(index=False))

    print("\n=== Micro Cases (from JSON) ===")
    with open(f"{OUT_DIR}/rd051_step3_micro_cases.json", encoding="utf-8") as f:
        cs = json.load(f)
    for c in cs:
        print(f"  {c['case_tag']:20s} | {c['strategy']:4s} {c['code']} {c['name']:8s} {c['buy_date']} | zt1y={c['oh_zt_cnt_1y']:2d} ss_n={c['same_scene_n']:2d} ss_ret={c['same_scene_t1_ret_pct']}% dm={c['same_scene_damian_pct']}% -> t0={c['actual_t0_intraday_pct']}% net={c['actual_net_ret_030_pct']}%")
        for h in c["last_up_to_5_same_scene_events"]:
            print(f"      hist {h['date']}: t0={h['t0_intraday_pct']}%, t1_buy={h['t1_buy_ret_pct']}%, zt={h['hit_zt_t0']}")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r1_surgical_cal_is_val.py — Strictly IS (2020-08..2023-12) + VAL_EX924 (2024-01..2025-06) ONLY (ZERO VAULT!).
Tests Round 2's three surgical operations:
  1. Remove STOP_3DLOW whipsaw -> benchmark F8/F9 hard stops + TP16/20/25 + Uncapped ZT + P12/P14/P15 Trailing.
  2. Enforce 20-trading-day cooldown after STOP/STALL exit across Track A-R2, Track B-Fixed (+G16), and Hybrid.
  3. Benchmark thresholds >=82 / 84 / 85 & shrink amount filters (amt >= 1.5 vs >= 0.8 vs 0.8..3.5).
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
R1_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
R2_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2"
R2_CACHE = R2_DIR / "_cache"

sys.path.insert(0, str(OLD500))
sys.path.insert(0, str(R1_DIR))
sys.path.insert(0, str(R2_DIR))

from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers
from _feat_name_consensus import add_name_and_consensus_factors
from _scorecard_human import compute_sc_human, compute_sc_deep_quant
from _exits_and_cooldown_r2 import R2_EXIT_SPECS, eval_d15_r2, simulate_r2_exits


def build_liq08_is_val(hub: dict) -> pd.DataFrame:
    R2_CACHE.mkdir(parents=True, exist_ok=True)
    cp = R2_CACHE / "liq08_is_val.parquet"
    if cp.exists():
        df = pd.read_parquet(cp)
        assert df["date"].max() <= "2025-06-30"
        return df

    d = hub["d"]
    src = pd.read_parquet(OLD500 / "_cache/modern_candidates_600f.parquet")
    src = src[src["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    src["ti_hub"] = src["date"].map(d["d2i"]).astype(np.int32)
    src["j_hub"] = src["code"].map(d["c2j"]).astype(np.int32)
    src["buy_ti_hub"] = src["ti_hub"]
    src["days_listed_hub"] = d["days_listed"][src["ti_hub"].to_numpy(), src["j_hub"].to_numpy()]

    liq08 = src[
        (src["is_20"] == 0)
        & (src["amt_t_yi"] >= 0.8)
        & (src["days_listed_hub"] >= 180)
        & (src["true_veto_eod"] == 0)
    ].copy().reset_index(drop=True)
    del src

    nc_df, _, pit_nm = add_name_and_consensus_factors(liq08, hub, end_cutoff="2025-06-30")
    extra_cols = {c: nc_df[c].to_numpy() for c in nc_df.columns}
    extra_cols["pit_name"] = pit_nm.to_numpy()
    liq08 = pd.concat([liq08, pd.DataFrame(extra_cols, index=liq08.index)], axis=1)
    liq08["sc_human"], _ = compute_sc_human(liq08)
    liq08.to_parquet(cp, index=False)
    print(f"[Liq08 IS+VAL Built] {len(liq08)} rows (amt<1.5={int((liq08['amt_t_yi']<1.5).sum())})")
    return liq08


def main() -> None:
    t0 = time.time()
    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    df_a = build_liq08_is_val(hub)
    assert df_a["date"].max() <= "2025-06-30"
    g16_a = (df_a["d8_mkt_ew_ret_5d"] > -0.03) & (df_a["d8_mkt_zhaban_rate_t"] < 0.36)

    # Simulate all 12 exit trees on sc_human >= 78 (superset of 82/84/85)
    all_rules = list(R2_EXIT_SPECS.keys())
    sub_a = df_a[g16_a & (df_a["sc_human"] >= 78.0)].copy().reset_index(drop=True)
    sub_a = simulate_r2_exits(sh, sub_a, all_rules)

    p_a = {
        "IS_20_23": ("2020-08-24", "2023-12-31", None),
        "VAL_EX924": ("2024-01-01", "2025-06-30", "short"),
        "IS_VAL_EX924": ("2020-08-24", "2025-06-30", "short"),
        "Y25H1": ("2025-01-01", "2025-06-30", None),
    }

    print("=== SURGERY 1: TRACK A EXIT TREE COMPARISON (amt>=1.5, sc>=82, Cooldown=0 vs Cooldown=20) ===")
    m15 = sub_a["amt_t_yi"] >= 1.5
    for cd in (0, 20):
        print(f"\n--- Cooldown = {cd}d (STOP/STALL) ---")
        for rule in all_rules:
            ev = eval_d15_r2(sub_a[m15 & (sub_a["sc_human"] >= 82.0)], f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "sc_human", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=cd)
            is1, vx1, tot1 = ev["IS_20_23"]["costs"]["30bps"]["s1"], ev["VAL_EX924"]["costs"]["30bps"]["s1"], ev["IS_VAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"  {rule:15s} | IS:n={is1['n']:2d} wr={is1['wr_pct']:4.1f}% m={is1['mean_pct']:+5.2f}% {is1['mult']:5.2f}x mdd={is1['mdd_pct']:4.1f}% | VAL:n={vx1['n']:2d} wr={vx1['wr_pct']:4.1f}% m={vx1['mean_pct']:+5.2f}% {vx1['mult']:4.2f}x | TOT:{tot1['mult']:5.2f}x(ex3={tot1['ex3_mult']:4.2f}x,wr={tot1['wr_pct']:4.1f}%,m={tot1['mean_pct']:+5.2f}%,S2={ev['IS_VAL_EX924']['costs']['30bps']['s2']['mult']:4.2f}x)")

    print("\n=== SURGERY 3: THRESHOLD (80/82/84/85) & SHRINK AMOUNT PURITY IN IS + VAL_EX924 (Cooldown=20) ===")
    top_rules = ["TP16_D7_3DLOW", "TP16_F8_D7", "TP20_F8_D7", "ZTU16_NOCAP_F8", "P12_TRAIL_F8", "P14_TRAIL_F9"]
    amt_cuts = [
        ("amt>=1.5", sub_a["amt_t_yi"] >= 1.5),
        ("amt>=0.8", sub_a["amt_t_yi"] >= 0.8),
        ("amt[0.8,3.5]", (sub_a["amt_t_yi"] >= 0.8) & (sub_a["amt_t_yi"] <= 3.5)),
        ("amt[0.8,2.5]", (sub_a["amt_t_yi"] >= 0.8) & (sub_a["amt_t_yi"] <= 2.5)),
    ]
    for ac_nm, ac_m in amt_cuts:
        print(f"\n  [{ac_nm}]")
        for thr in (82.0, 84.0, 85.0):
            for rule in top_rules:
                ev = eval_d15_r2(sub_a[ac_m & (sub_a["sc_human"] >= thr)], f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "sc_human", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=20)
                is1, vx1, tot1 = ev["IS_20_23"]["costs"]["30bps"]["s1"], ev["VAL_EX924"]["costs"]["30bps"]["s1"], ev["IS_VAL_EX924"]["costs"]["30bps"]["s1"]
                print(f"    >={thr:.0f} {rule:15s} | IS:n={is1['n']:2d},wr={is1['wr_pct']:4.1f}%,m={is1['mean_pct']:+5.2f}%,{is1['mult']:5.2f}x | VAL:n={vx1['n']:2d},wr={vx1['wr_pct']:4.1f}%,m={vx1['mean_pct']:+5.2f}%,{vx1['mult']:4.2f}x | TOT:{tot1['mult']:5.2f}x(ex3={tot1['ex3_mult']:4.2f}x,mdd={tot1['mdd_pct']:4.1f}%)")

    # ---- SURGERY 2: Track B-Fixed (+G16 + Cooldown=20) & Hybrid in IS + VAL_EX924 ----
    df_w = pd.read_parquet(R1_DIR / "_cache/wide_pool_enriched_20250630.parquet")
    assert df_w["date"].max() <= "2025-06-30"
    df_w["sc_deep_quant"], _ = compute_sc_deep_quant(df_w)
    g16_b = (df_w["mew5"] > -0.03) & (df_w["zb"] < 0.36)

    sub_b = df_w[df_w["sc_deep_quant"] >= 72.0].copy().reset_index(drop=True)
    sub_b = simulate_r2_exits(sh, sub_b, ["ZTU16_NOCAP_F8", "ZTU16_28_F8", "TP16_F8_D7", "P12_TRAIL_F8"])

    p_b = {
        "IS_20_23": ("2020-08-24", "2023-12-31", None),
        "VAL_EX924": ("2024-01-01", "2025-06-30", "short"),
        "Y24H1": ("2024-01-01", "2024-06-30", None),
        "Y24H2_EX924": ("2024-07-01", "2024-12-31", "short"),
        "Y25H1": ("2025-01-01", "2025-06-30", None),
    }
    print("\n=== SURGERY 2: TRACK B-FIXED (+G16 + 20D COOLDOWN) IN IS & VAL_EX924 ===")
    for gnm, gm in [("NO_G16", np.ones(len(sub_b), bool)), ("WITH_G16", g16_b.loc[sub_b.index] if False else (sub_b["mew5"] > -0.03) & (sub_b["zb"] < 0.36))]:
        for cd in (0, 20):
            for thr in (76.0, 78.0):
                for rule in ("ZTU16_28_F8", "ZTU16_NOCAP_F8", "TP16_F8_D7"):
                    ev = eval_d15_r2(sub_b[gm & (sub_b["sc_deep_quant"] >= thr)], f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "sc_deep_quant", d["dates"], d["csi300_c"], p_b, costs_bps=(30,), cooldown_days=cd)
                    is1, vx1 = ev["IS_20_23"]["costs"]["30bps"]["s1"], ev["VAL_EX924"]["costs"]["30bps"]["s1"]
                    h1, h2, h3 = ev["Y24H1"]["costs"]["30bps"]["s1"], ev["Y24H2_EX924"]["costs"]["30bps"]["s1"], ev["Y25H1"]["costs"]["30bps"]["s1"]
                    print(f"  {gnm:8s} cd={cd:2d} >={thr:.0f} {rule:14s} | IS:n={is1['n']:2d},{is1['mult']:4.2f}x | VAL:n={vx1['n']:2d},wr={vx1['wr_pct']:4.1f}%,m={vx1['mean_pct']:+5.2f}%,{vx1['mult']:4.2f}x(ex3={vx1['ex3_mult']:4.2f}x,mdd={vx1['mdd_pct']:4.1f}%) | {h1['mult']:4.2f}/{h2['mult']:4.2f}/{h3['mult']:4.2f}")

    # Test Hybrid Merge: Track A-R2 (priority=100+sc_human) + Track B-Fixed (WITH_G16, 70+sc_deep_quant) on same S1/S2 + 20d Cooldown!
    print("\n=== HYBRID MERGE: Track A-R2 + Track B-Fixed (+G16, Cooldown=20d) ===")
    for a_thr, b_thr, rule in [(82.0, 78.0, "ZTU16_NOCAP_F8"), (82.0, 76.0, "ZTU16_NOCAP_F8"), (84.0, 78.0, "ZTU16_NOCAP_F8"), (82.0, 78.0, "TP16_F8_D7"), (84.0, 78.0, "P14_TRAIL_F9")]:
        a_sel = sub_a[(sub_a["amt_t_yi"] >= 1.5) & (sub_a["sc_human"] >= a_thr)].copy()
        a_sel["rk_hyb"] = 100.0 + a_sel["sc_human"]
        b_sel = sub_b[((sub_b["mew5"] > -0.03) & (sub_b["zb"] < 0.36)) & (sub_b["sc_deep_quant"] >= b_thr)].copy()
        b_sel["rk_hyb"] = b_sel["sc_deep_quant"]
        common_cols = ["date", "code", "buy_ti_hub", "j_hub", "amt_t_yi", "rk_hyb", f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn"]
        if f"{rule}_ret" not in b_sel.columns:
            b_sel = simulate_r2_exits(sh, b_sel, [rule])
        hyb = pd.concat([a_sel[common_cols], b_sel[common_cols]], ignore_index=True).sort_values(["buy_ti_hub", "rk_hyb"], ascending=[True, False]).drop_duplicates(["date", "code"])
        ev = eval_d15_r2(hyb, f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "rk_hyb", d["dates"], d["csi300_c"], p_a, costs_bps=(30,), cooldown_days=20)
        is1, vx1, tot1 = ev["IS_20_23"]["costs"]["30bps"]["s1"], ev["VAL_EX924"]["costs"]["30bps"]["s1"], ev["IS_VAL_EX924"]["costs"]["30bps"]["s1"]
        print(f"  Hyb A>={a_thr:.0f}+B>={b_thr:.0f} {rule:14s} | IS:n={is1['n']:2d},wr={is1['wr_pct']:4.1f}%,{is1['mult']:5.2f}x | VAL:n={vx1['n']:2d},wr={vx1['wr_pct']:4.1f}%,m={vx1['mean_pct']:+5.2f}%,{vx1['mult']:4.2f}x | TOT:{tot1['mult']:5.2f}x(ex3={tot1['ex3_mult']:4.2f}x,mdd={tot1['mdd_pct']:4.1f}%)")

    print(f"\n[Done in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()

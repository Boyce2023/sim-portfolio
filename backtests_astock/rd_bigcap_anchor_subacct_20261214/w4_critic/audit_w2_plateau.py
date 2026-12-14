#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_w2_plateau.py — Independent parameter plateau, ds_zt breakdown, and monthly stability for M5b & M2."""
from __future__ import annotations

import json, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W4 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w4_critic")
W2 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
for p in (W4, W2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _audit_core import WINDOWS_5P, load_cal_hs300, sim_portfolio_mtm  # noqa: E402
from _sim_exits import load_panel_dict, simulate_trade  # noqa: E402


def eval_mask(p: pd.DataFrame, mask: pd.Series, exit_m: str, panel: dict, cal: list[str]) -> dict:
    sub = p[mask.fillna(False)].copy()
    recs = []
    for r in sub.itertuples(index=False):
        stk = panel.get(r.code6)
        if stk is None:
            continue
        res = simulate_trade(stk, str(r.date), exit_m, entry_mode="open", fee_rt=0.0080)
        if res.get("ok"):
            recs.append({
                "buy_date": str(r.date), "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
                "code6": r.code6, "name": r.name, "score": float(r.t1_yz_cum_pos_net_20d),
                "gross_ret": res["gross_ret"], "mtm_pairs_json": res["mtm_pairs_json"],
            })
    tdf = pd.DataFrame(recs)
    out = {"pool_n": len(tdf)}
    for wn, lo, hi in [("ALL_5Y", "2021-11-01", "2026-12-11"), ("P1a", "2021-11-01", "2024-09-23"),
                       ("P2", "2025-01-01", "2025-12-31"), ("P3", "2026-01-01", "2026-12-11"), ("E25_26", "2025-01-01", "2026-12-11")]:
        cw = [d for d in cal if lo <= d <= hi]
        sw = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
        r1 = sim_portfolio_mtm(sw, cw, 1, 120.0)
        r2 = sim_portfolio_mtm(sw, cw, 2, 120.0)
        out[f"{wn}_n1"] = r1["n"]
        out[f"{wn}_s1"] = r1["nav"]
        out[f"{wn}_s2"] = r2["nav"]
    return out


def main() -> None:
    p = pd.read_parquet(W2 / "bigcap_youzi_anchor_pit.parquet")
    panel = load_panel_dict()
    cal, _ = load_cal_hs300()

    b_open = p["t0_buyable_open"].fillna(False)
    a14 = p["a14_pass"].fillna(False)
    is_s4 = p["t1_days_since_zt"].isin([1, 2]) & (p["t1_real_turn"] > 35.0) & p["t1_min_abn_space"].between(0.01, 12.0)

    # 1. M5b plateau & ds_zt breakdown
    m5b_base = b_open & a14 & (~is_s4) & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 15.0) & (p["t1_vol_ratio_5d"] >= 1.20) & p["t0_open_ret"].between(-0.03, 0.03)
    m5_grid = [
        ("M5b_BASE(amt20,vr1.2,sp15,T1)", m5b_base & (p["t1_amt_20d_max"] >= 20.0), "T1_C"),
        ("M5b_amt15", m5b_base & (p["t1_amt_20d_max"] >= 15.0), "T1_C"),
        ("M5b_amt25", m5b_base & (p["t1_amt_20d_max"] >= 25.0), "T1_C"),
        ("M5b_amt30", m5b_base & (p["t1_amt_20d_max"] >= 30.0), "T1_C"),
        ("M5b_vr1.0", b_open & a14 & (~is_s4) & (p["t1_amt_20d_max"] >= 20.0) & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 15.0) & (p["t1_vol_ratio_5d"] >= 1.00) & p["t0_open_ret"].between(-0.03, 0.03), "T1_C"),
        ("M5b_vr1.1", b_open & a14 & (~is_s4) & (p["t1_amt_20d_max"] >= 20.0) & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 15.0) & (p["t1_vol_ratio_5d"] >= 1.10) & p["t0_open_ret"].between(-0.03, 0.03), "T1_C"),
        ("M5b_vr1.3", b_open & a14 & (~is_s4) & (p["t1_amt_20d_max"] >= 20.0) & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 15.0) & (p["t1_vol_ratio_5d"] >= 1.30) & p["t0_open_ret"].between(-0.03, 0.03), "T1_C"),
        ("M5b_sp12", b_open & a14 & (~is_s4) & (p["t1_amt_20d_max"] >= 20.0) & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 12.0) & (p["t1_vol_ratio_5d"] >= 1.20) & p["t0_open_ret"].between(-0.03, 0.03), "T1_C"),
        ("M5b_sp18", b_open & a14 & (~is_s4) & (p["t1_amt_20d_max"] >= 20.0) & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 18.0) & (p["t1_vol_ratio_5d"] >= 1.20) & p["t0_open_ret"].between(-0.03, 0.03), "T1_C"),
        ("M5b_open4", b_open & a14 & (~is_s4) & (p["t1_amt_20d_max"] >= 20.0) & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 15.0) & (p["t1_vol_ratio_5d"] >= 1.20) & p["t0_open_ret"].between(-0.04, 0.04), "T1_C"),
        ("M5b_open_all", b_open & a14 & (~is_s4) & (p["t1_amt_20d_max"] >= 20.0) & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 15.0) & (p["t1_vol_ratio_5d"] >= 1.20), "T1_C"),
        ("M5b_ex_dszt0", m5b_base & (p["t1_amt_20d_max"] >= 20.0) & (p["t1_days_since_zt"] >= 1), "T1_C"),
        ("M5b_only_dszt0", m5b_base & (p["t1_amt_20d_max"] >= 20.0) & (p["t1_days_since_zt"] == 0), "T1_C"),
        ("M5b_exit_T3", m5b_base & (p["t1_amt_20d_max"] >= 20.0), "T3_C"),
        ("M5b_exit_ZT93", m5b_base & (p["t1_amt_20d_max"] >= 20.0), "ZT93"),
    ]
    # 2. M2 plateau
    anc3 = b_open & a14 & (p["t1_amt_20d_max"] >= 20.0) & (p["t1_anchor_cnt_30d"] >= 3)
    m2_grid = [
        ("M2_BASE(anc3,vr80,adv45,dip[-5,-1],T5)", anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.80) & p["t0_open_ret"].between(-0.05, -0.01) & (p["t1_mkt_adv_pct"] >= 45.0), "T5_C"),
        ("M2_anc2", b_open & a14 & (p["t1_amt_20d_max"] >= 20.0) & (p["t1_anchor_cnt_30d"] >= 2) & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.80) & p["t0_open_ret"].between(-0.05, -0.01) & (p["t1_mkt_adv_pct"] >= 45.0), "T5_C"),
        ("M2_vr75", anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.75) & p["t0_open_ret"].between(-0.05, -0.01) & (p["t1_mkt_adv_pct"] >= 45.0), "T5_C"),
        ("M2_vr85", anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.85) & p["t0_open_ret"].between(-0.05, -0.01) & (p["t1_mkt_adv_pct"] >= 45.0), "T5_C"),
        ("M2_vr90", anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.90) & p["t0_open_ret"].between(-0.05, -0.01) & (p["t1_mkt_adv_pct"] >= 45.0), "T5_C"),
        ("M2_adv35", anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.80) & p["t0_open_ret"].between(-0.05, -0.01) & (p["t1_mkt_adv_pct"] >= 35.0), "T5_C"),
        ("M2_adv40", anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.80) & p["t0_open_ret"].between(-0.05, -0.01) & (p["t1_mkt_adv_pct"] >= 40.0), "T5_C"),
        ("M2_open[-4,0]", anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.80) & p["t0_open_ret"].between(-0.04, 0.00) & (p["t1_mkt_adv_pct"] >= 45.0), "T5_C"),
        ("M2_open[-5,+2]", anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.80) & p["t0_open_ret"].between(-0.05, 0.02) & (p["t1_mkt_adv_pct"] >= 45.0), "T5_C"),
        ("M2_exit_T3", anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.80) & p["t0_open_ret"].between(-0.05, -0.01) & (p["t1_mkt_adv_pct"] >= 45.0), "T3_C"),
        ("M2_exit_T10", anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.80) & p["t0_open_ret"].between(-0.05, -0.01) & (p["t1_mkt_adv_pct"] >= 45.0), "T10_C"),
    ]
    rows = []
    for name, m, exm in m5_grid + m2_grid:
        r = eval_mask(p, m, exm, panel, cal)
        r["cfg"] = name
        rows.append(r)
    rdf = pd.DataFrame(rows)
    rdf.to_csv(W4 / "_w2_plateau_audit.csv", index=False)
    print(rdf[["cfg", "pool_n", "ALL_5Y_s1", "P1a_s1", "P2_s1", "P3_s1", "E25_26_n1", "E25_26_s1", "E25_26_s2"]].to_string(index=False))


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""05_unbiased_factor_atlas.py — Unbiased single-factor & 2D regime scan on Species 1 & Species 2 across P1..P4."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"))
sys.path.insert(0, str(OUT_DIR))
import _common_26h2 as c26  # noqa: E402
import eval_lib as ev  # noqa: E402


def eval_slice(df: pd.DataFrame, mask: pd.Series, label: str, gc: str = "g_t1c", ec: str = "ed_t1c", hc: str = "hs_t1c") -> dict:
    sub = df.loc[mask].copy()
    sub["_rank_score"] = sub["t1_amt_yi"].fillna(0.0)
    res = ev.eval_all_windows(sub, c26_cal, c26_c3, gc, ec, hc, "_rank_score")
    row = {"label": label, "exit": gc}
    for wn in ("P1_21_24", "P2_2025", "P3_2026", "P4_26H2", "ALL_5Y"):
        d = res[wn]
        row[f"{wn}_n"] = d["n"]
        row[f"{wn}_wr"] = d.get("wr%", 0.0)
        row[f"{wn}_dew"] = d.get("dew_avg80%", 0.0)
        row[f"{wn}_s1"] = d.get("s1_nav80x", 1.0)
        row[f"{wn}_ex3"] = d.get("hold_ex300_pp", 0.0)
    return row


if __name__ == "__main__":
    ctx = c26.load_market_context()
    c26_cal, c26_c3 = ctx["cal"], ctx["c3_ret"]
    u = pd.read_parquet(CACHE_DIR / "univ_full_pit.parquet")
    base = (~u["is_shigh_d1"]) & u["buyable_open"] & u["a14_pass"]
    sp1 = base & u["is_species1"]
    sp2 = base & u["is_species2"]

    rows = []
    # 1. Baseline & ds_zt buckets on Species 1
    for lo, hi in [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 25)]:
        rows.append(eval_slice(u, sp1 & u["t1_ds_zt"].between(lo, hi), f"sp1_dszt_{lo}_{hi}"))
    # 2. T-1 ret buckets on Species 1
    for nm, m in [
        ("sp1_t1ret_lt_m7", u["t1_ret"] <= -0.07),
        ("sp1_t1ret_m7_m3", u["t1_ret"].between(-0.07, -0.03)),
        ("sp1_t1ret_m3_0", u["t1_ret"].between(-0.03, 0.0)),
        ("sp1_t1ret_0_p4", u["t1_ret"].between(0.0, 0.04)),
        ("sp1_t1ret_p4_zt", (u["t1_ret"] > 0.04) & (~u["t1_is_zt"].fillna(False))),
    ]:
        rows.append(eval_slice(u, sp1 & m, nm))
    # 3. T0 open_ret buckets on Species 1 (after T-1 drop)
    for nm, m in [
        ("sp1_dn_op_m7_m3", (u["t1_ret"] < -0.02) & u["open_ret"].between(-0.07, -0.03)),
        ("sp1_dn_op_m3_0", (u["t1_ret"] < -0.02) & u["open_ret"].between(-0.03, 0.0)),
        ("sp1_dn_op_0_p3", (u["t1_ret"] < -0.02) & u["open_ret"].between(0.0, 0.03)),
        ("sp1_dn_op_p3_p6", (u["t1_ret"] < -0.02) & u["open_ret"].between(0.03, 0.06)),
    ]:
        rows.append(eval_slice(u, sp1 & m, nm))
    # 4. Volume shrink & Wave Elo & Lasa & AntiWhitehorse on Species 1 & 2
    for nm, m, gc, ec, hc in [
        ("sp1_shrink07", sp1 & (u["t1_amt_vs_ma5"] <= 0.70), "g_t1c", "ed_t1c", "hs_t1c"),
        ("sp1_miss0_shrink", sp1 & (u["we_miss_streak"].fillna(99) == 0) & (u["t1_amt_vs_ma5"] <= 0.85), "g_t1c", "ed_t1c", "hs_t1c"),
        ("sp1_miss0_noLasa", sp1 & (u["we_miss_streak"].fillna(99) == 0) & (u["t1_lhb_lasa_buy_pct"].fillna(0) < 15), "g_t1c", "ed_t1c", "hs_t1c"),
        ("sp1_miss2p_fatigue", sp1 & (u["we_miss_streak"].fillna(0) >= 2), "g_t1c", "ed_t1c", "hs_t1c"),
        ("sp1_lasa_ge20", sp1 & (u["t1_lhb_lasa_buy_pct"].fillna(0) >= 20), "g_t1c", "ed_t1c", "hs_t1c"),
        ("sp1_lasa_lt10", sp1 & (u["t1_lhb_lasa_buy_pct"].fillna(99) < 10), "g_t1c", "ed_t1c", "hs_t1c"),
        ("sp2_t1c_base", sp2, "g_t1c", "ed_t1c", "hs_t1c"),
        ("sp2_t3c_base", sp2, "g_t3c", "ed_t3c", "hs_t3c"),
        ("sp2_shrink_dn_t1c", sp2 & (u["t1_ret"] < 0) & (u["t1_amt_vs_ma5"] <= 0.85), "g_t1c", "ed_t1c", "hs_t1c"),
        ("sp2_shrink_dn_t3c", sp2 & (u["t1_ret"] < 0) & (u["t1_amt_vs_ma5"] <= 0.85), "g_t3c", "ed_t3c", "hs_t3c"),
        ("sp2_awB_miss0_t3c", sp2 & (u["aw_tag"] == "B_游资中腰活龙") & (u["we_miss_streak"].fillna(99) == 0), "g_t3c", "ed_t3c", "hs_t3c"),
        ("sp1_mkt13T_shrink", sp1 & (u["t1_mkt_t"] >= 1.3) & (u["t1_amt_vs_ma5"] <= 0.80) & (u["t1_ret"] < 0), "g_t1c", "ed_t1c", "hs_t1c"),
        ("sp1_mktLT13T_shrink", sp1 & (u["t1_mkt_t"] < 1.3) & (u["t1_amt_vs_ma5"] <= 0.80) & (u["t1_ret"] < 0), "g_t1c", "ed_t1c", "hs_t1c"),
    ]:
        rows.append(eval_slice(u, m, nm, gc, ec, hc))

    out = pd.DataFrame(rows)
    out.to_csv(CACHE_DIR / "unbiased_factor_atlas.csv", index=False)
    print(out[["label", "P1_21_24_n", "P1_21_24_dew", "P1_21_24_s1", "P2_2025_n", "P2_2025_dew", "P2_2025_s1", "P3_2026_n", "P3_2026_dew", "P3_2026_s1", "P4_26H2_dew", "P4_26H2_s1"]].to_string(index=False))

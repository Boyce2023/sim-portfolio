#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_mine_w1_w4_w5_daily.py — 5Y strict PIT test of W1, W2a, W4, W5a across L60_Pool."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W2B_DIR = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2b_long_life_waves")
if str(W2B_DIR) not in sys.path:
    sys.path.insert(0, str(W2B_DIR))

from _w2b_sim import WINDOWS_W2B, load_cal_hs300_full, load_l60_panel_dict, sim_w2b_exit  # noqa: E402
from _w2b_eval import eval_w2b_window, rand_order_p10  # noqa: E402

POOL_PQ = W2B_DIR / "l60_long_life_pit.parquet"


def build_daily_specs(p: pd.DataFrame) -> list[tuple[str, str, pd.Series, pd.Series, list[str]]]:
    bo = p["t0_buyable_open"].fillna(False)
    a14 = p["a14_pass"].fillna(False)
    a13 = p["a13_pass"].fillna(False)
    pa = p["in_pool_A"].fillna(False)
    pb = p["in_pool_B"].fillna(False)
    ds5_60 = p["t1_days_since_zt"].between(5, 60)
    ds5_18 = p["t1_days_since_zt"].between(5, 18)
    ds19_60 = p["t1_days_since_zt"].between(19, 60)

    # W1: Second/third wave first-ZT (T-1 was ZT after >=5d rest)
    w1_base = bo & (p["t1_is_zt"].fillna(False)) & (p["t2_days_since_zt"] >= 5)
    # W2a: Strong non-ZT yang on T-1 (10cm: 4..9.5%, 20cm: 6..18%, vol_ratio >= 1.2)
    is_20 = p["mkt"] == "20cm"
    big_yang = (~p["t1_is_zt"].fillna(False)) & (p["t1_vol_ratio_5d"] >= 1.2) & (
        ((~is_20) & p["t1_ret"].between(0.04, 0.095)) | (is_20 & p["t1_ret"].between(0.06, 0.18))
    )
    w2a_base = bo & a14 & ds5_60 & big_yang & p["t0_open_ret"].between(-0.02, 0.035)
    # W4: Moderate yang confirmation on MA10/MA20 pullback
    near_ma = p["t1_dist_ma10"].between(-0.03, 0.04) | p["t1_dist_ma20"].between(-0.03, 0.05)
    w4_base = bo & a14 & ds5_60 & near_ma & (p["t1_dd_from_20d_high"] <= -0.05) & p["t1_is_yang"].fillna(False) & p["t1_ret"].between(0.005, 0.045) & p["t0_open_ret"].between(-0.02, 0.03)
    # W5a: N-shape reversal after <= -4% drop in D3..D45
    w5a_base = bo & a14 & p["t1_days_since_zt"].between(3, 45) & (p["t1_ret"] <= -0.04) & p["t0_open_ret"].between(0.01, 0.05)

    return [
        ("W1_All_A14", "W1", w1_base & a14, p["t1_amt_yi"], ["T1_C", "ZT_LOCK_C", "T3_C"]),
        ("W1_All_A13", "W1", w1_base & a13, p["t1_amt_yi"], ["T1_C", "ZT_LOCK_C"]),
        ("W1_HighOpen_A14", "W1", w1_base & a14 & p["t0_open_ret"].between(0.02, 0.07), p["t1_amt_yi"], ["T1_C", "ZT_LOCK_C"]),
        ("W1_FlatOpen_A14", "W1", w1_base & a14 & p["t0_open_ret"].between(-0.02, 0.02), p["t1_amt_yi"], ["T1_C", "ZT_LOCK_C"]),
        ("W1_LowOpen_A14", "W1", w1_base & a14 & p["t0_open_ret"].between(-0.06, -0.01), p["t1_amt_yi"], ["T1_C", "ZT_LOCK_C"]),
        ("W1_BoxBreak_MA20_A14", "W1", w1_base & a14 & (p["t1_dist_ma20"] > 0) & (p["t1_adj_close"] > p["t1_high_20d_prev"]), p["t1_amt_yi"], ["T1_C", "ZT_LOCK_C", "T3_C"]),
        ("W1_PoolB_BigCap_A14", "W1", w1_base & a14 & pb, p["t1_amt_yi"], ["T1_C", "ZT_LOCK_C", "T3_C"]),
        ("W1_Rest5_18_A14", "W1", w1_base & a14 & p["t2_days_since_zt"].between(5, 18), p["t1_amt_yi"], ["T1_C", "ZT_LOCK_C"]),
        ("W1_Rest19_60_A14", "W1", w1_base & a14 & p["t2_days_since_zt"].between(19, 60), p["t1_amt_yi"], ["T1_C", "ZT_LOCK_C"]),
        ("W2a_TrendAccel_AB", "W2a", w2a_base & (p["t1_ret_5d"] >= 0.0) & (p["t1_dist_ma20"] > 0), p["t1_amt_yi"], ["T1_C", "T3_C", "T5_C"]),
        ("W2a_DeepBounce_AB", "W2a", w2a_base & (p["t1_ret_5d"] <= -0.05), p["t1_amt_yi"], ["T1_C", "T3_C", "T5_C"]),
        ("W2a_PoolB_Trend", "W2a", w2a_base & pb & (p["t1_ret_5d"] >= 0.0) & (p["t1_dist_ma20"] > 0), p["t1_amt_yi"], ["T1_C", "T3_C", "T5_C"]),
        ("W2a_20cm_Trend", "W2a", w2a_base & is_20 & (p["t1_ret_5d"] >= 0.0) & (p["t1_dist_ma20"] > 0), p["t1_amt_yi"], ["T1_C", "T3_C", "T5_C"]),
        ("W4_ModYang_MA_D5_60", "W4", w4_base, p["t1_amt_yi"], ["T3_C", "T5_C", "SL6_MA20_5"]),
        ("W4_ModYang_PoolB", "W4", w4_base & pb, p["t1_amt_yi"], ["T3_C", "T5_C", "SL6_MA20_5"]),
        ("W4_ModYang_D5_18", "W4", w4_base & ds5_18, p["t1_amt_yi"], ["T3_C", "T5_C"]),
        ("W4_ModYang_D19_60", "W4", w4_base & ds19_60, p["t1_amt_yi"], ["T3_C", "T5_C"]),
        ("W5a_NRev_OpenGap_AB", "W5a", w5a_base, p["t1_amt_yi"], ["T1_C", "T3_C", "ZT_LOCK_C"]),
        ("W5a_NRev_PoolB", "W5a", w5a_base & pb, p["t1_amt_yi"], ["T1_C", "T3_C", "ZT_LOCK_C"]),
        ("W5a_NRev_PoolA_D3_18", "W5a", w5a_base & pa & p["t1_days_since_zt"].between(3, 18), p["t1_amt_yi"], ["T1_C", "ZT_LOCK_C"]),
    ]


def main() -> None:
    t0 = time.time()
    p = pd.read_parquet(POOL_PQ)
    panel = load_l60_panel_dict()
    cal, c3 = load_cal_hs300_full()
    specs = build_daily_specs(p)

    need: set[tuple[str, str, str]] = set()
    spec_idx = []
    for sid, fam, m, sc, exits in specs:
        idx = np.where(m.fillna(False).to_numpy(bool))[0]
        spec_idx.append((sid, fam, idx, sc.fillna(0.0).to_numpy(float), exits))
        for i in idx:
            bd, c6 = str(p["date"].iat[i]), str(p["code6"].iat[i])
            for ex in exits:
                need.add((bd, c6, ex))
    print(f"Unique (buy_date, code6, exit) to simulate: {len(need)}")

    sim_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    op_map = {(str(d), str(c)): float(o) for d, c, o in zip(p["date"], p["code6"], p["t0_open"])}
    for bd, c6, ex in need:
        stk = panel.get(c6)
        bpx = op_map.get((bd, c6), 0.0)
        if stk is None or bpx <= 0:
            continue
        res = sim_w2b_exit(stk, bd, bpx, 925, ex, 0.0080, is_intraday=False)
        if res.get("ok"):
            sim_cache[(bd, c6, ex)] = res
    print(f"Simulated {len(sim_cache)} outcomes in {time.time()-t0:.1f}s")

    dts = p["date"].astype(str).to_numpy()
    c6s = p["code6"].astype(str).to_numpy()
    nms = p["name"].astype(str).to_numpy()
    ovs = {k: p[k].fillna(False).to_numpy(bool) for k in ("ov_s5", "ov_sabn12", "ov_c3", "ov_m5b")}
    rows = []
    for sid, fam, idx, sc_arr, exits in spec_idx:
        for ex in exits:
            recs = []
            for i in idx:
                res = sim_cache.get((dts[i], c6s[i], ex))
                if res is None:
                    continue
                recs.append({
                    "buy_date": dts[i], "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
                    "code6": c6s[i], "name": nms[i], "score": float(sc_arr[i]), "gross_ret": res["gross_ret"],
                    "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"],
                    "ov_s5": ovs["ov_s5"][i], "ov_sabn12": ovs["ov_sabn12"][i], "ov_c3": ovs["ov_c3"][i], "ov_m5b": ovs["ov_m5b"][i],
                })
            tdf = pd.DataFrame(recs)
            if tdf.empty:
                continue
            for n_sl in (1, 2):
                rec: dict[str, Any] = {"strategy_id": sid, "family": fam, "exit_mode": ex, "slots": n_sl, "raw_n": len(tdf)}
                for k in ("ov_s5", "ov_sabn12", "ov_c3", "ov_m5b"):
                    rec[f"{k}%"] = round(float(tdf[k].mean() * 100.0), 1)
                for wn, lo, hi in WINDOWS_W2B:
                    m = eval_w2b_window(tdf, cal, c3, lo, hi, n_slots=n_sl)
                    for mk in ("exec_n", "wr%", "dew80%", "avg80%", "plr", "nav80", "nav120", "nav150", "nav200", "ex300_120", "mdd80%", "exTop1", "exTop3", "exTopStk"):
                        rec[f"{wn}_{mk}"] = m[mk]
                rows.append(rec)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(W2B_DIR / "_cache_w1_w4_w5_daily.csv", index=False)
    s1 = res_df[res_df["slots"] == 1]
    cols = ["strategy_id", "exit_mode", "ALL_21_26_exec_n", "ALL_21_26_nav120", "P1a_Pre924_nav80", "P1b_924_nav80", "P2_2025_nav80", "P3_2026_nav80", "P4_26H2_nav80", "E25_26_exec_n", "E25_26_wr%", "E25_26_dew80%", "E25_26_nav120", "E25_26_exTopStk", "ov_s5%", "ov_c3%"]
    print("\n=== Top 15 Daily W1/W2a/W4/W5a by E25_26_nav120 (1-slot) ===")
    print(s1.sort_values("E25_26_nav120", ascending=False).head(15)[cols].to_string(index=False))
    print("\n=== Top 15 Daily W1/W2a/W4/W5a by ALL_21_26_nav120 (1-slot) ===")
    print(s1.sort_values("ALL_21_26_nav120", ascending=False).head(15)[cols].to_string(index=False))


if __name__ == "__main__":
    main()

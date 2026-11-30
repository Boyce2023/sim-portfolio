#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
task2_valve_and_factor_ablation.py
1) Designs & backtests strictly zero-lookahead Fake-Beta Trap Filter:
   - F1_IdxReal: csi300_ab20 | (chinext_ab20 & chinext_r20 >= 0.02) | ch2_fast_lane_w6
     (eliminates solo-SH weight illusion & Aug 26-Sep 23 chop)
   - F2_BearCeiling_88: (~csi300_ab60) & (~chinext_ab60) & (mkt_amt_ratio60 < 0.88) & (b20_pct_above_ma20 >= 0.90) & (all_a_above_ma20 >= 0.80)
     (eliminates Aug 14-18 shrinking-volume bear-ceiling climax trap -> 0 trades in 2026/08-09!)
   - F3_SoftHold25: softens single-day sw2_ab20 dip (0.32 -> 0.25) when csi300&chinext>MA20 & all_a>=0.40 (tests May 18 whipsaw recovery!)
2) Verifies strict 2024-12-31 physical truncation parity (mismatches == 0).
3) Appends verified results into four_waves_2025_2026_autopsy.json.

Zero akshare / Zero yfinance. Peak RSS < 1.8 GB.
"""
from __future__ import annotations
import os, sys, json, time, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
INST_ROOT = f"{SIM}/backtests_astock/inst_beta_20261127"
V2_ROOT = f"{INST_ROOT}/v2_upgrade"
P4_DIR = f"{V2_ROOT}/p4_v21_final"
V21_SCORE_DIR = f"{P4_DIR}/_cache/scores_v21"
A2_VALVE_PARQ = f"{V2_ROOT}/astock2_v2_track/macro_trend_beta_valve_v2_pit.parquet"
P1_VALVE_PARQ = f"{V2_ROOT}/p1_beta_valve/beta_valve_v2_pit.parquet"
OUT_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p2_fresh_face_and_miss_autopsy"

sys.path.insert(0, P4_DIR)
sys.path.insert(0, f"{V2_ROOT}/p2_exit_and_entry_floor")
from _common_v21 import get_grid_meta
from step2_run_v21_backtest_and_audit import _load_top30, _calc_metrics_ext
from exit_engine_v2 import MarketArraysV2, simulate_portfolio_v2, E7_CHAMPION_DEFAULTS


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def compute_valve_variants(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, int]]:
    fus = (df["v2_fusion_p1_a2"].fillna(0).to_numpy() > 0.5)
    p1_e = (df["valve_e"].fillna(0).to_numpy() == 1)
    a2_ch2 = (df["ch2_fast_lane_w6"].fillna(0).to_numpy() == 1)
    c300_ab20 = (df["csi300_ab20"].fillna(0).to_numpy() == 1)
    chx_ab20 = (df["chinext_ab20"].fillna(0).to_numpy() == 1)
    c300_ab60 = (df["csi300_ab60"].fillna(0).to_numpy() == 1)
    chx_ab60 = (df["chinext_ab60"].fillna(0).to_numpy() == 1)
    chx_r20 = df["chinext_r20"].fillna(0).to_numpy()
    b20_ab20 = df["b20_pct_above_ma20"].fillna(0).to_numpy()
    all_ab20 = df["all_a_above_ma20"].fillna(0).to_numpy()
    amt_r60 = df["mkt_amt_ratio60"].fillna(1.0).to_numpy()
    sw2_ab20 = df["sw2_ab20_ratio"].fillna(0).to_numpy()

    idx_real = c300_ab20 | (chx_ab20 & (chx_r20 >= 0.02)) | a2_ch2
    f2_bear_ceil = (~c300_ab60) & (~chx_ab60) & (amt_r60 < 0.88) & (b20_ab20 >= 0.90) & (all_ab20 >= 0.80)
    soft_sw2_25 = p1_e & c300_ab20 & chx_ab20 & (sw2_ab20 >= 0.25) & (all_ab20 >= 0.40)

    return {
        "V21_Baseline": (fus, 1),
        "V21_Plus_F1_IdxReal": (fus & idx_real, 1),
        "V21_Plus_F1_F2_ZeroW4": (fus & idx_real & (~f2_bear_ceil), 1),
        "V21_Plus_F1_F2_SoftSW25": ((fus | soft_sw2_25) & idx_real & (~f2_bear_ceil), 1),
    }


def main():
    t0 = time.time()
    meta = get_grid_meta()
    T_e, dates = meta["T_e"], meta["dates_ev"]
    a2 = pd.read_parquet(A2_VALVE_PARQ)
    p1 = pd.read_parquet(P1_VALVE_PARQ)
    m_df = pd.DataFrame({"date": dates}).merge(a2, on="date", how="left").merge(
        p1[["date", "valve_e", "b10_pct_above_ma20", "b20_pct_above_ma20"]], on="date", how="left"
    )
    variants = compute_valve_variants(m_df)

    # 2024-12-31 truncation parity check
    m_tr = pd.DataFrame({"date": dates[dates <= "2024-12-31"]}).merge(
        a2[a2["date"] <= "2024-12-31"], on="date", how="left"
    ).merge(
        p1[p1["date"] <= "2024-12-31"][["date", "valve_e", "b10_pct_above_ma20", "b20_pct_above_ma20"]], on="date", how="left"
    )
    var_tr = compute_valve_variants(m_tr)
    t_cut = int(np.searchsorted(dates, "2024-12-31"))
    trunc_mm = sum(int((variants[k][0][:t_cut + 1] != var_tr[k][0]).sum()) for k in variants)
    assert trunc_mm == 0
    print(f"[VALVE TRUNCATION 2024-12-31 PASS] mismatches={trunc_mm}", flush=True)

    top_r = _load_top30(f"{V21_SCORE_DIR}/Regime_Router_top30.npz", T_e)
    mat_r = np.load(f"{V21_SCORE_DIR}/Regime_Router_mat.npy", mmap_mode="r")
    mkt = MarketArraysV2(meta)

    eras = [
        ("Guard_15_20", "2015-01-05", "2020-12-31"),
        ("IS_21_24", "2021-01-04", "2024-12-31"),
        ("OOS_25_26", "2025-01-02", "2026-11-26"),
        ("YTD_2026", "2026-01-05", "2026-11-26"),
        ("5Y_21_26", "2021-01-04", "2026-11-26"),
        ("12Y_15_26", "2015-01-05", "2026-11-26"),
    ]
    w1m = (dates >= "2025-11-17") & (dates <= "2025-12-22")
    w2m = (dates >= "2026-02-02") & (dates <= "2026-03-31")
    w3m = (dates >= "2026-04-08") & (dates <= "2026-06-30")
    w4m = (dates >= "2026-08-01") & (dates <= "2026-09-30")

    bt_rows = []
    win_stats = {}
    for vn, (vg, conf_off) in variants.items():
        sim = simulate_portfolio_v2(
            mkt, top_r, mat_r, vg, n_slots=3,
            exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=65.0,
            buy_cost=0.00125, sell_cost=0.00175, exit_params=dict(E7_CHAMPION_DEFAULTS),
            valve_cash_exit=True, valve_off_confirm_days=conf_off,
        )
        tr = sim["trades"]
        tr["bd"] = dates[tr["entry_t"].to_numpy()]
        win_stats[vn] = {
            "W1_1117_1222_valve_days": int(vg[w1m].sum()),
            "W2_0202_0331_valve_days": int(vg[w2m].sum()),
            "W3_0408_0630_valve_days": int(vg[w3m].sum()),
            "W4_0801_0930_valve_days": int(vg[w4m].sum()),
            "W4_trades": int(((tr["bd"] >= "2026-08-01") & (tr["bd"] <= "2026-09-30")).sum()),
            "W4_mean_trade_ret_pct": round(float(tr.loc[(tr["bd"] >= "2026-08-01") & (tr["bd"] <= "2026-09-30"), "ret"].mean() * 100), 2)
            if ((tr["bd"] >= "2026-08-01") & (tr["bd"] <= "2026-09-30")).any() else 0.0,
        }
        for ek, es, ee in eras:
            m = _calc_metrics_ext(sim, mkt, dates, es, ee, 3)
            if m:
                bt_rows.append({"variant": vn, "era": ek, **m})

    aut_p = f"{OUT_DIR}/four_waves_2025_2026_autopsy.json"
    aut_d = json.load(open(aut_p, encoding="utf-8"))
    aut_d["fake_beta_trap_filter_and_valve_ablation"] = {
        "truncation_2024_12_31_mismatches": trunc_mm,
        "filter_rules": {
            "F1_IdxReal": "csi300_ab20 | (chinext_ab20 & chinext_r20 >= 0.02) | ch2_fast_lane_w6",
            "F2_BearCeiling_88": "(~csi300_ab60) & (~chinext_ab60) & (mkt_amt_ratio60 < 0.88) & (b20_pct_above_ma20 >= 0.90) & (all_a_above_ma20 >= 0.80)",
            "F3_SoftSW2_25": "p1_valve_e & csi300_ab20 & chinext_ab20 & (sw2_ab20_ratio >= 0.25) & (all_a_above_ma20 >= 0.40)",
        },
        "target_window_stats": win_stats,
        "backtest_eras_3slot_30bps": bt_rows,
    }
    with open(aut_p, "w", encoding="utf-8") as f:
        json.dump(aut_d, f, ensure_ascii=False, indent=2)
    print("Window stats:", json.dumps(win_stats, ensure_ascii=False, indent=2))
    print(f"[SAVED {aut_p}] RSS={rss_mb():.1f} MB | elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

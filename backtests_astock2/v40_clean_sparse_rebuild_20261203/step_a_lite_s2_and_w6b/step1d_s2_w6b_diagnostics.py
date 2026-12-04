#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1d_s2_w6b_diagnostics.py — Diagnose S2 Stage2B real alpha drivers (IS+VAL only)
and W6B W2/W3 Leave-One-Out & PBO drivers (IS+VAL only). ZERO VAULT ACCESS!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
V32_DIR = SIM_DIR / "backtests_astock2/v32_s2_sector_first_leader_20261202"
V33_DIR = SIM_DIR / "backtests_astock2/v33_e2_e3_swing_fusion_20261203"
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(WORK_DIR), str(W2B_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from step1_is_and_val_design import compute_cscv_pbo, run_s2_fast_sim, slice_metrics_and_sel_alpha  # noqa: E402
from _wave6b_metrics import compute_metrics_slice  # noqa: E402
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b  # noqa: E402


def diag_s2_stage2b_anatomy() -> None:
    print("=== DIAGNOSE S2_Stage2B IN IS + VAL_EX924 (VAULT SEALED) ===", flush=True)
    import wave2b_coev_harness as harn
    import run_s2_wave2b_10rounds as rs2

    with open(V33_DIR / "_cache/px_hub_20261202.pkl", "rb") as f:
        hub = pickle.load(f)
    p2_iv = pd.read_parquet(W2B_DIR / "_cache/pool_s2_isval.parquet")
    p2_iv["date"] = p2_iv["date"].astype(str).str[:10]
    p2_iv["code6"] = p2_iv["ticker"].astype(str).str[:6].str.zfill(6)
    s2_terms = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    p2_iv["sc_2b"] = harn.score_from_terms(p2_iv, "sc_orig", s2_terms, w_mult=1.0)

    # Run S2_Stage2B on IS + VAL_EX924 without s5a_strict vs with s5a_strict to see exact driver
    df_enr = pd.read_parquet(CACHE_DIR / "s2_full_enriched.parquet")
    df_iv = df_enr[df_enr["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df_enr; gc.collect()

    raw_ok = df_iv[df_iv["buyable_v3"].astype(bool) & np.isfinite(df_iv["ret_10d_net"])].copy()
    raw_ew_map = raw_ok.groupby("date")["ret_10d_net"].mean().to_dict()

    # Merge sc_2b onto df_iv
    p2_m = p2_iv[["date", "ticker", "sc_2b"]].drop_duplicates(["date", "ticker"])
    m_df = df_iv.merge(p2_m, on=["date", "ticker"], how="left")
    m_df["sc_2b"] = m_df["sc_2b"].fillna(m_df["sc_orig"].astype(float))

    # Check S2_Stage2B trades (both with and without s5a_strict!)
    for label, sub in [("S2_2B_noS5A", m_df), ("S2_2B_withS5A", m_df[~m_df["s5a_strict"].astype(bool)])]:
        sim = run_s2_fast_sim(sub, hub, "sc_2b", 91.0, "tie_orig", "2021-01-04", "2025-06-30", 10, 30.0, use_buyable_next=True)
        mis = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        print(f"  {label:16s}: IS={mis['mult']:.3f}x(n={mis['n']},sel={mis['sel_alpha_pp']:+.2f}) | VALex={mvx['mult']:.3f}x(n={mvx['n']},sel={mvx['sel_alpha_pp']:+.2f})")
        if label == "S2_2B_withS5A":
            tr = sim["trades"]
            # Join feature profile of S2_2B selected trades vs raw pool in IS+VAL
            tr_feat = tr.merge(m_df, left_on=["sig_date", "ticker"], right_on=["date", "ticker"], how="left")
            print("\n  Sample S2_2B winning & losing trades & key physical features (IS+VAL):")
            cols_show = ["sig_date", "ticker", "name_x", "ret_pct", "sc_orig", "sc_2b", "rk_wave", "brk180", "pos180", "r20", "r1_col", "sw2_rk_el", "sw2_sh_ratio", "turn_20d_mean", "rfmv_mkt_pct", "d11_pm_hold", "d11_fh_sweet_qoq", "dead_sw2"]
            print(tr_feat[[c for c in cols_show if c in tr_feat.columns]].head(20).to_string(index=False))
            print("\n  Summary quantiles of S2_2B trades vs raw pool (IS+VAL):")
            for fc in ["rk_wave", "brk180", "pos180", "r20", "r1_col", "sw2_rk_el", "sw2_sh_ratio", "turn_20d_mean", "rfmv_mkt_pct", "d11_pm_hold", "d11_fh_sweet_qoq", "d11_fund_cnt", "zt_cnt_60d", "dead_sw2"]:
                t_med = tr_feat[fc].median()
                r_med = m_df[fc].median()
                t_q25, t_q75 = tr_feat[fc].quantile([0.25, 0.75]).tolist()
                print(f"    {fc:18s}: trades_med={t_med:6.3f} (IQR=[{t_q25:6.3f}, {t_q75:6.3f}]) vs raw_med={r_med:6.3f}")

    # Test clean sparse primitives COMBINING Wave/Breakout + Inst/Turnover + Sector (ZERO sc_orig!)
    # Notice in S2_Stage2B: it buys STRONG MULTI-WAVE / BREAKOUT stocks (rk_wave high, brk180 high, pos180 healthy, amt20v60 high)
    # Wait: let's check what happens when we add `amt_rel_20d` / `rk_wave` + `brk180` + `sw2` + `d11_fh_sweet` / `d11_pm_hold`!
    print("\n  --- Testing sparse S2 combos inspired by S2 physical thesis (IS + VAL_EX924 only) ---")
    # Attach exact amt20v60 and amtr20 from raw pool_s2_isval if missing, or compute from stock_flow_chip_pit!
    # Wait: let's check if m_df has turn_rel_20d and amt_rel_20d and zt_cnt_20d!
    # Build candidate rules on m_df:
    def mk_rules(d: pd.DataFrame, m: float = 1.0) -> dict[str, pd.Series]:
        return {
            "wave_hi": (d["rk_wave"].fillna(0.0) >= min(0.95, 0.75 * m)),
            "brk_hi": (d["brk180"].fillna(0.0) >= min(0.95, 0.86 * m)),
            "pos_ok": (d["pos180"].fillna(1.0) <= 0.85 * m),
            "r1_up": (d["r1_col"].fillna(0.0) >= 0.02 * m),
            "r1_outp": ((d["r1_col"].fillna(0.0) - d["mr_theme_r1"].fillna(0.0)) >= 0.01 * m),
            "amt_exp": (d["amt_rel_20d"].fillna(1.0) >= 1.25 * m),
            "turn_sweet": ((d["turn_pct"].fillna(0.0) >= 1.0) & (d["turn_pct"].fillna(99.0) <= 8.0 * m)),
            "turn20_le5": (d["turn_20d_mean"].fillna(99.0) <= 5.0 * m),
            "sw2_top15": ((d["valid_sw2"] > 0.5) & (d["sw2_rk_el"] <= int(round(15 * m)))),
            "sw2_vol": ((d["valid_sw2"] > 0.5) & (d["sw2_sh_ratio"].fillna(1.0) >= 1.05)),
            "fh_sweet": (d["d11_fh_sweet_qoq"].fillna(0.0) >= 0.70 / max(m, 0.5)),
            "pm_hold": (d["d11_pm_hold"].fillna(0.0) >= 1.0),
            "pm_newface": (d["d11_pm_newface_anti_old"].fillna(0.0) >= 0.5),
            "not_crowd": (d["d11_fund_cnt"].fillna(0.0) < 100.0) & (d["d11_pm_old_crowded_trap"].fillna(0.0) < 0.5),
            "no_lhasa": (d["lhb_lasa_fill"].fillna(0.0) < 0.12),
            "dead_sw2": (d["dead_sw2"].fillna(0.0) > 0.5),
            "cap_mid": (d["rfmv_mkt_pct"].fillna(0.0) >= 0.40 * m),
        }

    rb = mk_rules(m_df, 1.0)
    m_df["tie_w_sw2"] = m_df["rk_wave"].fillna(0.0) + 0.2 * m_df["sw2_el"].fillna(0.0)
    m_df["tie_pm_w"] = m_df["d11_pm_hold"].fillna(0.0) * 0.25 + m_df["rk_wave"].fillna(0.0) + 0.2 * m_df["sw2_el"].fillna(0.0)

    tests = [
        ("T1_orig_like_6F_ge6", ["wave_hi", "brk_hi", "amt_exp", "fh_sweet", "sw2_top15", "not_crowd"], 6.0, "tie_w_sw2"),
        ("T2_orig_like_6F_ge5", ["wave_hi", "brk_hi", "amt_exp", "fh_sweet", "sw2_top15", "not_crowd"], 5.0, "tie_w_sw2"),
        ("T3_7F_rot_ge6", ["wave_hi", "brk_hi", "r1_outp", "amt_exp", "fh_sweet", "sw2_top15", "not_crowd"], 6.0, "tie_w_sw2"),
        ("T4_7F_rot_ge7", ["wave_hi", "brk_hi", "r1_outp", "amt_exp", "fh_sweet", "sw2_top15", "not_crowd"], 7.0, "tie_w_sw2"),
        ("T5_7F_pm_ge6", ["wave_hi", "brk_hi", "r1_outp", "amt_exp", "fh_sweet", "pm_hold", "sw2_top15"], 6.0, "tie_pm_w"),
        ("T6_6F_pm_ge5", ["wave_hi", "brk_hi", "amt_exp", "fh_sweet", "pm_hold", "sw2_top15"], 5.0, "tie_pm_w"),
        ("T7_6F_turn_ge6", ["wave_hi", "brk_hi", "turn20_le5", "fh_sweet", "sw2_top15", "not_crowd"], 6.0, "tie_w_sw2"),
        ("T8_7F_turn_ge6", ["wave_hi", "brk_hi", "turn20_le5", "fh_sweet", "pm_hold", "sw2_top15", "not_crowd"], 6.0, "tie_pm_w"),
        ("T9_6F_dead_ge5", ["wave_hi", "brk_hi", "fh_sweet", "sw2_top15", "not_crowd", "dead_sw2"], 5.0, "tie_pm_w"),
        ("T10_7F_noS5_ge6", ["wave_hi", "brk_hi", "r1_outp", "turn20_le5", "fh_sweet", "sw2_top15", "cap_mid"], 6.0, "tie_pm_w"),
    ]
    for nm, fks, thr, tc in tests:
        m_df["_sc"] = sum(rb[k].astype(int) for k in fks)
        sim = run_s2_fast_sim(m_df, hub, "_sc", thr, tc, "2021-01-04", "2025-06-30", 10, 30.0)
        mis = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2021-01-04", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        yrs = [slice_metrics_and_sel_alpha(sim, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]
        print(f"  {nm:20s}: n={mis['n']:2d}+{mvx['n']:2d} | IS={mis['mult']:5.2f}x(sel={mis['sel_alpha_pp']:+5.2f}) yrs={yrs} | VALex={mvx['mult']:5.2f}x(sel={mvx['sel_alpha_pp']:+5.2f})")

    del hub, m_df, df_iv, p2_iv; gc.collect()


def diag_w6b_loo_and_pbo() -> None:
    print("\n=== DIAGNOSE W6B W2/W3 LOO & PBO IN IS+VAL (VAULT SEALED) ===", flush=True)
    pool = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    fwd = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    cal_df = pd.read_parquet(W6B_DIR / "_cache/cal_full.parquet")
    cal_iv = cal_df[cal_df["date"].astype(str) <= "2025-06-30"].reset_index(drop=True)
    cal_is = cal_iv[cal_iv["date"].astype(str) <= "2023-12-31"].reset_index(drop=True)

    is20 = pool["is_20cm"].to_numpy(int) == 1
    d60 = pool["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(is20, 0.08, 0.0)
    pt = pool["prev_turn"].fillna(4.0).to_numpy(float) / np.where(is20, 1.4, 1.0)
    rt = pool["real_turn_pct"].fillna(10.0).to_numpy(float) / np.where(is20, 1.45, 1.0)

    pool["tie_bcn"] = pool["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0)
    oc_ez = precompute_swing_outcomes(pool, fwd, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    buy_r, sell_r = 0.00125, 0.00175
    pool["raw_net"] = np.where(oc_ez["ok"].to_numpy(bool), (1.0 + oc_ez["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    ew_map = pool[np.isfinite(pool["raw_net"])].groupby("sig_date")["raw_net"].mean().to_dict()
    gm_hyg = (pool["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5) & (pool["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= 10.0)

    rw = {
        "W_d60": (d60 <= 0.12).astype(int),
        "W_pt": (pt <= 4.0).astype(int),
        "W_rt": (rt <= 12.0).astype(int),
        "W_seal": (pool["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 1.0).astype(int),
        "W_bcn": (pool["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0).to_numpy(float) >= 0.05).astype(int),
        "W_lhb_thm": (pool["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float) > 0.0).astype(int),
        "W_mkt_up": (pool["mkt_up_ratio"].fillna(0.5).to_numpy(float) >= 0.42).astype(int),
    }

    # Check threshold sweep 0..7 on W3_7F!
    pool["_sc7"] = sum(rw.values())
    print("  --- Threshold Sweep on W3_7F (with hyg gate) ---")
    for thr in (3.0, 4.0, 5.0, 6.0, 7.0):
        sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc7", thr, "tie_bcn", gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
        mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        print(f"    thr>={thr:.0f}: IS={mis['mult']:.3f}x(n={mis['n']},sel={mis['sel_alpha_pp']:+.2f},mean={mis['mean_pct']:+.2f}%) | VALex={mvx['mult']:.3f}x(n={mvx['n']},sel={mvx['sel_alpha_pp']:+.2f},mean={mvx['mean_pct']:+.2f}%)")

    # Check threshold sweep 0..6 on W2_6F!
    w2_keys = ["W_d60", "W_pt", "W_rt", "W_seal", "W_bcn", "W_lhb_thm"]
    pool["_sc6"] = sum(rw[k] for k in w2_keys)
    print("  --- Threshold Sweep on W2_6F (with hyg gate) ---")
    for thr in (3.0, 4.0, 5.0, 6.0):
        sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc6", thr, "tie_bcn", gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
        mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        print(f"    thr>={thr:.0f}: IS={mis['mult']:.3f}x(n={mis['n']},sel={mis['sel_alpha_pp']:+.2f},mean={mis['mean_pct']:+.2f}%) | VALex={mvx['mult']:.3f}x(n={mvx['n']},sel={mvx['sel_alpha_pp']:+.2f},mean={mvx['mean_pct']:+.2f}%)")

    # LOO Ablation on W2_6F (ge5) and W3_7F (ge6)
    print("  --- LOO Ablation on W2_6F (thr>=5 -> drop 1 rule, thr>=4) ---")
    for drop_k in ["NONE"] + w2_keys:
        ks = [k for k in w2_keys if k != drop_k]
        t_use = 5.0 if drop_k == "NONE" else 4.0
        pool["_sc_l"] = sum(rw[k] for k in ks)
        sim = run_single_slot_wave6b(pool, fwd, oc_ez, cal_iv, "_sc_l", t_use, "tie_bcn", gm_hyg, "2021-03-01", "2025-06-30", rt_bps=30.0)
        mis = slice_metrics_and_sel_alpha(sim, ew_map, "2021-03-01", "2023-12-31")
        mvx = slice_metrics_and_sel_alpha(sim, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        print(f"    drop {drop_k:10s} (thr>={t_use:.0f}): IS={mis['mult']:.3f}x(sel={mis['sel_alpha_pp']:+.2f}) | VALex={mvx['mult']:.3f}x(sel={mvx['sel_alpha_pp']:+.2f})")

    # Check PBO across boundary perturbations ONLY at fixed prod thr (thr=5, mb in 0.85..1.15) vs narrow thr (5, 6)!
    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_is = oc_ez.loc[is_m].reset_index(drop=True)
    gm_is = gm_hyg[is_m]
    dr_w2_b = []
    for mb in (0.80, 0.90, 1.0, 1.10, 1.20):
        i20_is = pool_is["is_20cm"].to_numpy(int) == 1
        rw_is = {
            "W_d60": ((pool_is["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(i20_is, 0.08, 0.0)) <= 0.12 * mb).astype(int),
            "W_pt": ((pool_is["prev_turn"].fillna(4.0).to_numpy(float) / np.where(i20_is, 1.4, 1.0)) <= 4.0 * mb).astype(int),
            "W_rt": ((pool_is["real_turn_pct"].fillna(10.0).to_numpy(float) / np.where(i20_is, 1.45, 1.0)) <= 12.0 * mb).astype(int),
            "W_seal": (pool_is["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= 1.0 * mb).astype(int),
            "W_bcn": (pool_is["t2_bcn_rel_net_mkt_bps_max"].fillna(0.0).to_numpy(float) >= 0.05 / mb).astype(int),
            "W_lhb_thm": (pool_is["t2_bsub_lhb_net_thm_bps"].fillna(0.0).to_numpy(float) > 0.0).astype(int),
        }
        pool_is["_sc_b"] = sum(rw_is.values())
        for to in (0.0, 1.0):
            rg = run_single_slot_wave6b(pool_is, fwd_is, oc_is, cal_is, "_sc_b", 5.0 + to, "tie_bcn", gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
            dr_w2_b.append(rg["daily_ret"])
    print(f"  W2_6F IS PBO (5 boundaries x thr 5,6 = 10 configs): {compute_cscv_pbo(np.column_stack(dr_w2_b), S=8)}")


if __name__ == "__main__":
    diag_s2_stage2b_anatomy()
    diag_w6b_loo_and_pbo()

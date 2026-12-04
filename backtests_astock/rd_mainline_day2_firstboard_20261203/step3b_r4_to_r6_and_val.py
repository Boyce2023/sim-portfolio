#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3b_r4_to_r6_and_val.py
===========================
Rounds 4 to 6 Directed Evolution under strict 3-stage Physical Lockbox:
  - R4 & R5: IS_21_23 (<= 2023-12-31) ONLY! Includes quiet-precursor, beacon-net,
    anti-exhaustion, liquidity sanity, exit-tree & dual-slot surgery + IS Top-15 autopsy.
  - R6: VAL Checkpoint #2 (2024-01-01..2025-06-30 ex924 + VAL_24Q4_25H1).
  - VAULT (>= 2025-07-01) PHYSICALLY EXCLUDED!
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import _engine as eng


def plin(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.interp(np.nan_to_num(x.astype(np.float64), nan=xp[len(xp) // 2]), xp, fp)


# --- 10CM_HIT_ZT R4..R6 ---
def score_10cm_hitz_r4(df: pd.DataFrame) -> np.ndarray:
    """R4: Continuous low-pos catch-up + institutional mainline + quiet T-1 precursor + regime-invariant poisons."""
    sc = np.full(len(df), 50.0, dtype=np.float64)
    # Pillar 1: Mainline Resonance & 20cm Beacon & Rotation
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-4.0, 3.0, 7.0, 10.0])
    sc += np.where(df["any_q1"] == 1, 3.5, np.where(df["any_q2"] == 1, 2.5, 0.0))
    sc += np.where(df["any_bcn08"] == 1, 6.5, np.where(df["any_bcn05"] == 1, 4.0, 0.0))
    sc += plin(df["best_sub_bcn08_net"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [0.0, 2.5, 4.5, 6.0])
    sc += plin(df["best_sub_rk_rot"].to_numpy(), [1.0, 5.0, 15.0, 35.0], [4.5, 2.5, 0.0, -3.0])
    sc += plin(df["ih_inst_minus_retail"].to_numpy(), [-1.5, 0.0, 1.0, 2.5], [-2.5, 0.0, 2.5, 4.0])
    # Pillar 2: Anti-Crowding Pioneer Structure
    sc += plin(df["t_pion_hiop_0925"].to_numpy(), [0.0, 2.0, 5.0, 10.0], [2.5, 0.0, -4.5, -8.0])
    sc += plin(df["ix_pion_yizi_ratio"].to_numpy(), [0.0, 0.25, 0.6, 1.0], [2.5, 0.0, -4.0, -7.0])
    sc += plin(df["t_pion_max_streak_t1"].to_numpy(), [0.0, 2.0, 4.0, 7.0], [2.5, 0.5, -2.5, -5.0])
    # Pillar 3: Low-Position Quiet-Precursor Catch-Up
    sc += plin(df["dist_ma5"].to_numpy(), [-0.06, -0.01, 0.03, 0.09], [6.0, 3.5, -2.5, -8.0])
    sc += plin(df["pos_20d_box"].to_numpy(), [0.15, 0.50, 0.80, 1.0], [5.5, 2.5, -3.5, -7.5])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.05, 0.15], [-4.5, 0.0, 3.5, 6.5])
    sc += plin(df["ret"].to_numpy(), [-0.04, 0.0, 0.025, 0.06], [2.5, 1.5, -2.0, -5.0])
    sc += plin(df["clv"].to_numpy(), [-0.8, 0.0, 0.6, 1.0], [1.5, 0.5, -1.5, -3.0])
    # Pillar 4: Sweet-Spot Open & Friday Fermentation
    sc += plin(df["buy_op_ret"].to_numpy(), [-0.06, -0.015, 0.015, 0.045, 0.08], [-4.0, 2.0, 4.5, 1.0, -4.5])
    sc += np.where(df["t_is_friday"] == 1, 5.5, 0.0)
    # Pillar 5: Regime-Invariant Physical Poisons
    sc += plin(df["lhb_lasa_buy_pct"].to_numpy(), [0.0, 10.0, 25.0, 45.0], [0.0, -2.0, -8.0, -14.0])
    sc += plin(df["lhb_lasa_5d_max"].to_numpy(), [0.0, 15.0, 30.0, 50.0], [0.0, -1.5, -4.5, -8.0])
    sc += plin(df["ths_cap_inflow_yi"].to_numpy(), [-0.5, 0.0, 0.3, 1.2], [0.0, 0.0, -2.5, -6.0])
    sc += np.where(df["broker_up_30d"] >= 1, -3.5, 0.0)
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    sc += np.where(df["best_sub_brk"] == 1, -3.5, 0.0)
    sc += np.where(df["close"] < 3.0, -4.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


# --- 20CM_HIT_ZT R4..R6 (Rebuilt strictly from R3 physical survival audit!) ---
def score_20cm_hitz_r4(df: pd.DataFrame) -> np.ndarray:
    """
    R4: Removes sparse/noisy factors that flipped in VAL; focuses purely on
    regime-invariant 20cm physics:
      1) Institutional 20cm Beacon (any_bcn08, best_sub_bcn08_net) + Mainline T4 + Rotation turnover
      2) Quiet T-1 precursor (ret < 2%, amt_ratio_20d moderate) + Low-Pos Catch-up (dist_ma5, pos_20d_box, ix_rel_lag_5d)
      3) Non-exhausted Mainline (ml_t4_1d_chg <= 10, t_pion_yizi_0925 == 0) + Moderate Open [-2%,+6%] + Friday
      4) Reasonable float mcap [8, 80亿] (excludes mega-cap 中芯国际 -14.4%) + Physical Poisons (reg/lasa/youzi3d)
    """
    sc = np.full(len(df), 50.0, dtype=np.float64)
    # Pillar 1: Institutional Beacon & Mainline Quality
    sc += plin(df["best_sub_bcn08_net"].to_numpy(), [0.0, 0.8, 2.0, 5.0], [-2.0, 5.0, 8.5, 11.0])
    sc += np.where(df["any_bcn08"] == 1, 5.0, np.where(df["any_bcn05"] == 1, 2.5, -2.0))
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-3.0, 2.0, 5.0, 7.0])
    sc += plin(df["reg_leader_turnover_20d"].to_numpy(), [0.2, 0.5, 0.8], [-2.5, 2.0, 6.0])
    sc += plin(df["ml_t4_1d_chg"].to_numpy(), [-15.0, 0.0, 12.0, 30.0], [3.5, 1.5, -3.0, -7.0])
    # Pillar 2: Quiet T-1 Precursor & Low-Position Catch-Up
    sc += plin(df["dist_ma5"].to_numpy(), [-0.06, 0.01, 0.06, 0.14], [5.5, 3.0, -3.5, -8.0])
    sc += plin(df["pos_20d_box"].to_numpy(), [0.15, 0.55, 0.82, 1.0], [5.0, 2.5, -4.0, -8.5])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.06, 0.16], [-4.5, 0.0, 4.0, 7.0])
    sc += plin(df["ret"].to_numpy(), [-0.04, 0.0, 0.03, 0.08], [3.5, 2.0, -3.5, -7.5])
    sc += plin(df["amt_ratio_20d"].to_numpy(), [0.5, 1.1, 2.0, 3.5], [3.0, 1.0, -3.0, -6.5])
    # Pillar 3: Auction Open Sweet Spot, Pioneer Crowding, Cap Sweet Spot, Friday
    sc += plin(df["buy_op_ret"].to_numpy(), [-0.08, -0.02, 0.025, 0.065, 0.12], [-5.0, 2.5, 5.0, 1.5, -4.5])
    sc += plin(df["t_pion_yizi_0925"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [2.5, 0.0, -4.5, -8.0])
    sc += plin(df["real_free_mcap_yi"].fillna(30.0).to_numpy(), [5.0, 15.0, 50.0, 150.0, 400.0], [1.0, 3.5, 1.5, -3.5, -8.0])
    sc += np.where(df["t_is_friday"] == 1, 5.0, 0.0)
    # Pillar 4: Physical Poisons
    sc += plin(df["zt_cnt_120d"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [2.5, 0.0, -3.5, -6.5])
    sc += plin(df["lhb_youzi_3d_sum"].to_numpy(), [-0.5, 0.0, 0.5, 1.5], [1.0, 0.0, -4.5, -8.5])
    sc += plin(df["lhb_lasa_buy_pct"].to_numpy(), [0.0, 12.0, 25.0, 40.0], [0.0, -2.0, -7.0, -12.0])
    sc += plin(df["best_sub_reg5"].to_numpy(), [0.0, 1.0, 3.0], [1.0, -4.5, -9.0])
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


# --- 20CM_EOD_D4C R4..R6 (Cleaned of microcap trash & 100.0 score saturation!) ---
def score_20cm_eod_r4(df: pd.DataFrame) -> np.ndarray:
    """R4: Smooth continuous scoring centered around 50-95 (never saturating 100.0), penalizing microcap/ST-risk junk."""
    sc = np.full(len(df), 50.0, dtype=np.float64)
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-4.0, 3.0, 6.5, 9.5])
    sc += plin(df["best_sub_inst2"].to_numpy(), [-0.5, 0.0, 1.0, 3.0], [-2.5, 0.0, 4.0, 6.5])
    sc += np.where(df["any_bcn08"] == 1, 5.5, np.where(df["any_bcn05"] == 1, 2.5, 0.0))
    sc += plin(df["dist_ma60"].to_numpy(), [-0.25, -0.05, 0.12, 0.35], [7.0, 3.5, -5.0, -11.0])
    sc += plin(df["dist_ma20"].to_numpy(), [-0.15, 0.0, 0.10, 0.25], [4.5, 2.0, -4.0, -8.5])
    sc += plin(df["real_turn_pct"].to_numpy(), [1.0, 4.0, 12.0, 25.0], [4.5, 2.0, -4.5, -10.0])
    sc += plin(df["eod_amt_ratio_20d"].to_numpy(), [0.5, 1.0, 2.5, 5.0], [2.5, 1.0, -3.5, -7.0])
    sc += plin(df["eod_amp_pct"].to_numpy(), [0.02, 0.05, 0.09, 0.15], [3.5, 1.5, -3.5, -7.5])
    sc += plin(df["eod_clv"].to_numpy(), [-0.8, 0.0, 0.5, 0.9], [-3.0, 0.0, 2.5, 3.5])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.06, 0.16], [-4.5, 0.0, 4.0, 7.0])
    sc += plin(df["days_since_prev_zt"].to_numpy(), [1.0, 10.0, 30.0, 90.0], [-5.0, 0.0, 3.0, 4.5])
    sc += plin(df["eod_sub_zt_cnt"].to_numpy(), [0.0, 2.0, 5.0, 10.0], [-2.5, 1.5, 4.0, 5.5])
    # Liquidity & Zombie Safety (prevents microcap trash like 新研/越博/ST纳川 hitting top score!)
    sc += plin(df["amt_20d_mean"].to_numpy(), [0.2, 0.8, 2.5, 10.0], [-7.0, 2.0, 3.0, -3.0])
    sc += plin(df["close"].to_numpy(), [2.0, 4.0, 8.0, 60.0], [-8.0, 0.0, 2.5, 1.0])
    sc += plin(df["lhb_lasa_5d_max"].to_numpy(), [0.0, 10.0, 25.0, 40.0], [0.5, -2.5, -7.5, -13.0])
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def show_windows(res: dict, is_hitz: bool, label: str, wins=("IS_21_23", "Y2021", "Y2022", "Y2023", "VAL_EX924", "VAL_24Q4_25H1")) -> None:
    print(f"\n  --- [{label}] ---")
    for wn in wins:
        if is_hitz:
            ew = res["ew"].get(wn, {})
            mc = res["mc_windows"].get(wn, {})
            wf = res["worst_windows"].get(wn, {})
            print(f"    {wn:13s} | EW: n={ew.get('n_trades',0):3d}, seal={ew.get('seal_pct',0):4.1f}%, wr={ew.get('wr_pct',0):4.1f}%, m={ew.get('mean_pct',0):+5.2f}%, mult={ew.get('ew_cohort_mult',1):5.2f}x (xs={ew.get('excess_csi300_pp',0):+5.1f}) | MC: n={mc.get('n',0):3d} nav={mc.get('nav',1):5.2f}x ex3={mc.get('ex3_mult',1):5.2f}x mdd={mc.get('mdd_pct',0):4.1f}% | WF={wf.get('nav',1):5.2f}x")
        else:
            w = res["windows"].get(wn, {})
            ew = res["ew"].get(wn, {})
            print(f"    {wn:13s} | Slot: n={w.get('n',0):3d}, wr={w.get('wr_pct',0):4.1f}%, m={w.get('mean_pct',0):+5.2f}%, plr={w.get('plr',0):4.2f}, nav={w.get('nav',1):5.2f}x (xs={w.get('excess_csi300_pp',0):+5.1f}), ex3={w.get('ex3_mult',1):5.2f}x, mdd={w.get('mdd_pct',0):4.1f}% | EW: m={ew.get('mean_pct',0):+5.2f}%, mult={ew.get('ew_cohort_mult',1):5.2f}x")


def main():
    t0 = time.time()
    # Physical lockbox: strictly <= 2025-06-30! ZERO VAULT rows loaded!
    ctx = eng.build_pit_context("2025-06-30")
    df_tr = pd.read_parquet(CACHE_DIR / "mother_pool_trunc2024.parquet")
    df_full = pd.read_parquet(CACHE_DIR / "mother_pool_full_230plus.parquet")
    df_25h1 = df_full[(df_full["buy_date"] >= "2025-01-01") & (df_full["buy_date"] <= "2025-06-30")].copy()
    del df_full
    df = pd.concat([df_tr[df_tr["buy_date"] <= "2024-12-31"], df_25h1], ignore_index=True)
    del df_tr, df_25h1
    df["buy_ti"] = df["buy_date"].map(ctx["d2i"]).astype(np.int32)
    df["j"] = df["code6"].map(ctx["c2j"]).astype(np.int32)

    # 1. Track A: 10CM_HIT_ZT (R4..R5 IS Exit & Dual-Slot surgery -> R6 VAL Checkpoint)
    p10 = df[(df["is_20cm"] == 0) & df["buy_touch_zt"]].copy().reset_index(drop=True)
    p10["sc_r4"] = score_10cm_hitz_r4(p10)
    is10 = p10[p10["buy_date"] <= "2023-12-31"]
    print("\n==================== [10CM_HIT_ZT R4..R5 IS SURGERY] ====================")
    for thr in (73.0, 75.0, 77.0, 79.0):
        for ds_flag, ds_lbl in [(False, "S1"), (True, "S2")]:
            for ex_nm, ecfg in [
                ("ZT_EXT4", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}),
                ("ZT_STOP5", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4, "stop_close_pct": -0.05}),
                ("ZT_BRKCUT4", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4, "broken_open_cut": -0.04}),
            ]:
                if ds_flag and ex_nm != "ZT_EXT4":
                    continue
                if not ds_flag and thr != 75.0 and ex_nm != "ZT_EXT4":
                    continue
                r_is = eng.run_hitz_causal_sim(ctx, is10[is10["sc_r4"] >= thr], "sc_r4", exit_cfg=ecfg, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2023-12-31", n_mc=20, dual_slot=ds_flag)
                ew = r_is["ew"].get("IS_21_23", {}); mc = r_is["mc_windows"].get("IS_21_23", {})
                print(f"  IS {ds_lbl} {ex_nm:10s} thr>={thr:.0f} | EW: n={ew.get('n_trades',0):3d}, seal={ew.get('seal_pct',0):4.1f}%, wr={ew.get('wr_pct',0):4.1f}%, m={ew.get('mean_pct',0):+5.2f}%, mult={ew.get('ew_cohort_mult',1):5.2f}x | MC: nav={mc.get('nav',1):5.2f}x, ex3={mc.get('ex3_mult',1):5.2f}x, mdd={mc.get('mdd_pct',0):4.1f}%")

    print("\n==================== [10CM_HIT_ZT R6 VAL CHECKPOINT #2] ====================")
    for thr in (73.0, 75.0, 77.0):
        for ds_flag, ds_lbl in [(False, "S1"), (True, "S2")]:
            r_val = eng.run_hitz_causal_sim(ctx, p10[p10["sc_r4"] >= thr], "sc_r4", exit_cfg={"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2025-06-30", n_mc=20, dual_slot=ds_flag)
            show_windows(r_val, True, f"10CM_HIT_ZT R6 {ds_lbl} thr>={thr:.0f}")

    # 2. Track B: 20CM_HIT_ZT (R4..R5 IS Exit & Dual-Slot surgery -> R6 VAL Checkpoint)
    p20 = df[(df["is_20cm"] == 1) & df["buy_touch_zt"]].copy().reset_index(drop=True)
    p20["sc_r4"] = score_20cm_hitz_r4(p20)
    is20 = p20[p20["buy_date"] <= "2023-12-31"]
    print("\n==================== [20CM_HIT_ZT R4..R5 IS SURGERY] ====================")
    for thr in (70.0, 72.0, 74.0, 76.0):
        for ds_flag, ds_lbl in [(False, "S1"), (True, "S2")]:
            if ds_flag and thr not in (72.0, 74.0):
                continue
            r_is = eng.run_hitz_causal_sim(ctx, is20[is20["sc_r4"] >= thr], "sc_r4", exit_cfg={"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2023-12-31", n_mc=20, dual_slot=ds_flag)
            ew = r_is["ew"].get("IS_21_23", {}); mc = r_is["mc_windows"].get("IS_21_23", {})
            print(f"  IS {ds_lbl} ZT_EXT4 thr>={thr:.0f} | EW: n={ew.get('n_trades',0):3d}, seal={ew.get('seal_pct',0):4.1f}%, wr={ew.get('wr_pct',0):4.1f}%, m={ew.get('mean_pct',0):+5.2f}%, mult={ew.get('ew_cohort_mult',1):5.2f}x | MC: nav={mc.get('nav',1):5.2f}x, ex3={mc.get('ex3_mult',1):5.2f}x, mdd={mc.get('mdd_pct',0):4.1f}%")

    print("\n==================== [20CM_HIT_ZT R6 VAL CHECKPOINT #2] ====================")
    for thr in (70.0, 72.0, 74.0, 76.0):
        r_val = eng.run_hitz_causal_sim(ctx, p20[p20["sc_r4"] >= thr], "sc_r4", exit_cfg={"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2025-06-30", n_mc=20, dual_slot=False)
        show_windows(r_val, True, f"20CM_HIT_ZT R6 S1 thr>={thr:.0f}")

    # 3. Track C: 20CM_EOD_D4C (R4..R5 IS Exit & Liquidity surgery -> R6 VAL Checkpoint)
    e20 = df[(df["is_20cm"] == 1) & df["eod_ok"] & (df["eod_cl_ret"] >= -0.01) & (df["eod_cl_ret"] <= 0.08) & (df["close"] >= 3.5) & (df["amt_20d_mean"] >= 0.5)].copy().reset_index(drop=True)
    e20["sc_r4"] = score_20cm_eod_r4(e20)
    print("\n==================== [20CM_EOD_D4C R6 VAL CHECKPOINT #2] ====================")
    for thr in (70.0, 72.0, 74.0, 76.0):
        for ds_flag, ds_lbl in [(False, "S1"), (True, "S2")]:
            if ds_flag and thr != 72.0:
                continue
            r_val = eng.run_standalone_sim(ctx, e20[e20["sc_r4"] >= thr], "sc_r4", buy_mode="EOD_1455", exit_cfg={"mode": "ZT_EXTEND", "hold_days": 4, "max_hold": 6}, fee_rt=0.0030, lo_cal="2021-03-01", hi_cal="2025-06-30", dual_slot=ds_flag)
            show_windows(r_val, False, f"20CM_EOD_D4C R6 {ds_lbl} thr>={thr:.0f}")

    print(f"\n[Step 3b COMPLETE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

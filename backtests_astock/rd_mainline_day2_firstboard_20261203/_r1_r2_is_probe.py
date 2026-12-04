#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r1_r2_is_probe.py
==================
Strictly IS_21_23 (`<= 2023-12-31`) Round 1-2 continuous 0-100 scorecard probe across
all 6 (Board x Mode) tracks:
  10CM_HIT_ZT, 20CM_HIT_ZT, 10CM_OPEN, 20CM_OPEN, 10CM_EOD, 20CM_EOD.
ZERO anti-bull/market-level penalties! ZERO peeking at VAL or VAULT!
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import _engine as eng


def plin(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    """Smooth continuous piecewise-linear scoring with 0.1 granularity (zero step cliffs)."""
    return np.interp(np.nan_to_num(x.astype(np.float64), nan=xp[len(xp)//2]), xp, fp)


def score_10cm_hit_zt_r1(df: pd.DataFrame) -> np.ndarray:
    sc = np.full(len(df), 50.0, dtype=np.float64)
    # P1: Mainline Resonance + Institutional Beacon + Rotation (regime-invariant)
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-4.0, 3.0, 8.0, 12.0])
    sc += np.where(df["any_q1"] == 1, 4.0, np.where(df["any_q2"] == 1, 3.0, 0.0))
    sc += np.where(df["any_bcn08"] == 1, 6.0, np.where(df["any_bcn05"] == 1, 4.0, 0.0))
    sc += plin(df["best_sub_rk_rot"].to_numpy(), [1.0, 5.0, 15.0, 35.0], [5.0, 3.0, 0.0, -3.0])
    # P2: Anti-Crowding / Non-Overheated Mainline Pioneers
    sc += plin(df["t_pion_hiop_0925"].to_numpy(), [0.0, 2.0, 5.0, 10.0], [3.0, 0.0, -5.0, -9.0])
    sc += plin(df["ix_pion_yizi_ratio"].to_numpy(), [0.0, 0.25, 0.6, 1.0], [3.0, 0.0, -5.0, -8.0])
    sc += plin(df["t_pion_max_streak_t1"].to_numpy(), [0.0, 2.0, 4.0, 7.0], [3.0, 1.0, -3.0, -6.0])
    # P3: True Low-Position Catch-Up vs Extended Chase
    sc += plin(df["dist_ma5"].to_numpy(), [-0.05, 0.0, 0.04, 0.10], [6.0, 4.0, -3.0, -9.0])
    sc += plin(df["pos_20d_box"].to_numpy(), [0.20, 0.55, 0.85, 1.0], [6.0, 3.0, -4.0, -8.0])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.05, 0.15], [-5.0, 0.0, 4.0, 7.0])
    # P4: Sweet-Spot Open & Calendar
    op = df["buy_op_ret"].to_numpy()
    sc += plin(op, [-0.06, -0.02, 0.02, 0.05, 0.08], [-4.0, 2.0, 5.0, 1.0, -5.0])
    sc += np.where(df["t_is_friday"] == 1, 6.0, 0.0)
    # P5: Regime-Invariant Physical Poisons
    sc += plin(df["lhb_lasa_buy_pct"].to_numpy(), [0.0, 10.0, 25.0, 45.0], [0.0, -2.0, -8.0, -14.0])
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    sc += np.where(df["best_sub_brk"] == 1, -4.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_20cm_hit_zt_r1(df: pd.DataFrame) -> np.ndarray:
    sc = np.full(len(df), 50.0, dtype=np.float64)
    # P1: Mainline Resonance + 20cm Institutional Beacon
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-4.0, 4.0, 9.0, 13.0])
    sc += np.where(df["any_bcn08"] == 1, 9.0, np.where(df["any_bcn05"] == 1, 5.0, 0.0))
    sc += plin(df["best_sub_bcn08_net"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [0.0, 4.0, 7.0, 10.0])
    sc += plin(df["reg_leader_turnover_20d"].to_numpy(), [0.2, 0.5, 0.8], [-3.0, 2.0, 7.0])
    # P2: Non-Overheated Pioneer & Mainline Delta
    sc += plin(df["t_pion_yizi_0925"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [3.0, 0.0, -5.0, -9.0])
    sc += plin(df["best_sub_reg5"].to_numpy(), [0.0, 1.0, 3.0], [2.0, -5.0, -10.0])
    # P3: Fresh Catch-Up vs Stale Serial ZT
    sc += plin(df["zt_cnt_120d"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [4.0, 1.0, -4.0, -8.0])
    sc += plin(df["dist_ma5"].to_numpy(), [-0.05, 0.02, 0.08, 0.16], [4.0, 2.0, -3.0, -7.0])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.05, 0.15], [-4.0, 0.0, 4.0, 7.0])
    # P4: Smart Flow & Open & Friday
    sc += plin(df["lhb_quant_net_yi"].to_numpy(), [-0.3, 0.0, 0.2, 0.8], [-4.0, 0.0, 5.0, 9.0])
    sc += plin(df["lhb_youzi_3d_sum"].to_numpy(), [-0.5, 0.0, 0.5, 1.5], [2.0, 0.0, -5.0, -9.0])
    sc += plin(df["buy_op_ret"].to_numpy(), [-0.08, -0.02, 0.03, 0.09], [-4.0, 2.0, 5.0, -3.0])
    sc += np.where(df["t_is_friday"] == 1, 6.0, 0.0)
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_open_r1(df: pd.DataFrame, is_20: bool = False) -> np.ndarray:
    sc = np.full(len(df), 50.0, dtype=np.float64)
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-4.0, 3.0, 8.0, 12.0])
    sc += np.where(df["any_q1"] == 1, 4.0, np.where(df["any_q2"] == 1, 3.0, 0.0))
    sc += np.where(df["any_bcn08"] == 1, 5.0, np.where(df["any_bcn05"] == 1, 3.0, 0.0))
    sc += plin(df["best_sub_amt_surge20"].to_numpy(), [0.8, 1.2, 1.8, 2.5], [-3.0, 2.0, 6.0, 8.0])
    sc += plin(df["ih_surge_5v60"].to_numpy(), [0.5, 1.2, 2.5, 4.0], [-3.0, 1.0, 5.0, 7.0])
    sc += plin(df["dist_ma60"].to_numpy(), [-0.20, 0.0, 0.15, 0.35], [7.0, 3.0, -5.0, -10.0])
    sc += plin(df["log_real_mcap"].to_numpy(), [2.5, 3.5, 4.5, 5.5], [6.0, 3.0, -3.0, -7.0])
    sc += plin(df["amt_20d_mean"].to_numpy(), [0.3, 1.5, 5.0, 15.0], [5.0, 2.0, -4.0, -8.0])
    sc += plin(df["t_sub_op_rank_pct"].to_numpy(), [0.0, 0.35, 0.70, 1.0], [5.0, 2.0, -3.0, -7.0])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.06, 0.15], [-4.0, 0.0, 4.0, 7.0])
    sc += np.where(df["best_sub_usdec"] == 1, -6.0, 0.0)
    sc += plin(df["lhb_lasa_buy_pct"].to_numpy(), [0.0, 15.0, 30.0], [0.0, -5.0, -12.0])
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_eod_r1(df: pd.DataFrame) -> np.ndarray:
    sc = np.full(len(df), 50.0, dtype=np.float64)
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-4.0, 3.0, 7.0, 11.0])
    sc += plin(df["best_sub_inst2"].to_numpy(), [-0.5, 0.0, 1.0, 3.0], [-3.0, 0.0, 5.0, 8.0])
    sc += np.where(df["any_bcn08"] == 1, 5.0, 0.0)
    sc += plin(df["dist_ma60"].to_numpy(), [-0.20, 0.0, 0.15, 0.35], [8.0, 3.0, -6.0, -12.0])
    sc += plin(df["real_turn_pct"].to_numpy(), [1.0, 5.0, 15.0, 30.0], [6.0, 2.0, -6.0, -12.0])
    sc += plin(df["eod_amt_yi"].to_numpy(), [0.5, 2.0, 8.0, 20.0], [5.0, 2.0, -5.0, -10.0])
    sc += plin(df["eod_amp_pct"].to_numpy(), [0.02, 0.05, 0.10, 0.15], [4.0, 1.0, -4.0, -8.0])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.06, 0.15], [-5.0, 0.0, 5.0, 8.0])
    sc += plin(df["days_since_prev_zt"].to_numpy(), [1.0, 10.0, 30.0, 90.0], [-6.0, 0.0, 4.0, 6.0])
    sc += plin(df["lhb_lasa_5d_max"].to_numpy(), [0.0, 10.0, 25.0, 40.0], [1.0, -3.0, -9.0, -15.0])
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    # Mild intraday EOD confirmation (not huge spike!)
    sc += plin(df["eod_sub_zt_cnt"].to_numpy(), [0.0, 2.0, 5.0, 10.0], [-3.0, 2.0, 5.0, 7.0])
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def check_mono(sub: pd.DataFrame, sc: np.ndarray, ret_col: str) -> str:
    bins = [(-1, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 101, ">=80")]
    parts = []
    for lo, hi, lbl in bins:
        m = (sc >= lo) & (sc < hi) & sub[ret_col].notna().to_numpy()
        if m.sum() == 0:
            parts.append(f"{lbl}:0")
            continue
        r = sub.loc[m, ret_col].to_numpy(float)
        parts.append(f"{lbl}:{r.mean()*100:+.2f}%({int(m.sum())})")
    return " | ".join(parts)


def main():
    t0 = time.time()
    ctx = eng.build_pit_context("2023-12-31")
    df_all = pd.read_parquet(CACHE_DIR / "mother_pool_trunc2024.parquet")
    is_df = df_all[df_all["buy_date"] <= "2023-12-31"].copy().reset_index(drop=True)
    is_df["buy_ti"] = is_df["buy_date"].map(ctx["d2i"]).astype(np.int32)
    is_df["j"] = is_df["code6"].map(ctx["c2j"]).astype(np.int32)
    del df_all

    configs = [
        ("10CM_HIT_ZT", is_df[(is_df["is_20cm"] == 0) & is_df["buy_ok_0925"]].copy(), score_10cm_hit_zt_r1, "TOUCH_ZT", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, 0.0080, "r_touch_ztext", [65.0, 70.0, 75.0]),
        ("20CM_HIT_ZT", is_df[(is_df["is_20cm"] == 1) & is_df["buy_ok_0925"]].copy(), score_20cm_hit_zt_r1, "TOUCH_ZT", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, 0.0080, "r_touch_ztext", [65.0, 70.0, 75.0]),
        ("10CM_OPEN_D5C", is_df[(is_df["is_20cm"] == 0) & is_df["buy_ok_0925"]].copy(), lambda d: score_open_r1(d, False), "OPEN", {"mode": "FIXED_HOLD", "hold_days": 4, "max_hold": 4}, 0.0080, "r_open_d5c", [68.0, 74.0, 80.0]),
        ("20CM_OPEN_D5C", is_df[(is_df["is_20cm"] == 1) & is_df["buy_ok_0925"]].copy(), lambda d: score_open_r1(d, True), "OPEN", {"mode": "FIXED_HOLD", "hold_days": 4, "max_hold": 4}, 0.0080, "r_open_d5c", [68.0, 74.0, 80.0]),
        ("10CM_EOD_D4C", is_df[(is_df["is_20cm"] == 0) & is_df["eod_ok"] & (is_df["eod_cl_ret"] >= -0.01) & (is_df["eod_cl_ret"] <= 0.06)].copy(), score_eod_r1, "EOD_1455", {"mode": "ZT_EXTEND", "hold_days": 4, "max_hold": 6}, 0.0030, "r_eod_d4c", [68.0, 74.0, 78.0]),
        ("20CM_EOD_D4C", is_df[(is_df["is_20cm"] == 1) & is_df["eod_ok"] & (is_df["eod_cl_ret"] >= -0.01) & (is_df["eod_cl_ret"] <= 0.09)].copy(), score_eod_r1, "EOD_1455", {"mode": "ZT_EXTEND", "hold_days": 4, "max_hold": 6}, 0.0030, "r_eod_d4c", [68.0, 74.0, 78.0]),
    ]

    for name, sub, sfn, bmode, ecfg, fee, rcol, thrs in configs:
        sub = sub.reset_index(drop=True)
        sub["_sc"] = sfn(sub)
        mono_sub = sub[sub["buy_touch_zt"]] if bmode == "TOUCH_ZT" else sub
        print(f"\n================ {name} (IS_21_23, fee={int(fee*1e4)}bps) ================")
        print("  IS Mono:", check_mono(mono_sub, mono_sub["_sc"].to_numpy(), rcol))
        for thr in thrs:
            pass_df = sub[sub["_sc"] >= thr]
            res = eng.run_standalone_sim(ctx, pass_df, "_sc", buy_mode=bmode, exit_cfg=ecfg, fee_rt=fee, lo_cal="2021-03-01", hi_cal="2023-12-31", watch_k=1)
            w = res["windows"]["IS_21_23"]
            ew = res["ew"].get("IS_21_23", {})
            print(f"  thr>={thr:4.1f} | S1: n={w['n']:3d}, wr={w['wr_pct']:4.1f}%, mean={w['mean_pct']:+5.2f}%, plr={w['plr']:4.2f}, nav={w['nav']:6.3f}x, ex3={w['ex3_mult']:6.3f}x, mdd={w['mdd_pct']:4.1f}% | EW: n={ew.get('n_trades',0):4d}, wr={ew.get('wr_pct',0):4.1f}%, mean={ew.get('mean_pct',0):+5.2f}%, mult={ew.get('ew_cohort_mult',1):6.3f}x")
    print(f"\nElapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

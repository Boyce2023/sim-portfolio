#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3a_r1_to_r3_and_val_chk.py
==============================
Rounds 1 to 3 strictly inside IS_21_23 (<= 2023-12-31), followed by
R3 VAL Checkpoint (2024-01-01..2025-06-30 ex924 + VAL_24Q4_25H1 non-bear).
VAULT (>= 2025-07-01) IS PHYSICALLY EXCLUDED!
Outputs Top-15 Worst Losses & Top-15 Best Winners IS autopsy for R2 -> R3 surgery.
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


# --- Track 1: 10CM_HIT_ZT ---
def score_10cm_hitz_r1(df: pd.DataFrame) -> np.ndarray:
    sc = np.full(len(df), 50.0, dtype=np.float64)
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-4.0, 3.0, 8.0, 12.0])
    sc += np.where(df["any_q1"] == 1, 4.0, np.where(df["any_q2"] == 1, 3.0, 0.0))
    sc += np.where(df["any_bcn08"] == 1, 6.0, np.where(df["any_bcn05"] == 1, 4.0, 0.0))
    sc += plin(df["best_sub_rk_rot"].to_numpy(), [1.0, 5.0, 15.0, 35.0], [5.0, 3.0, 0.0, -3.0])
    sc += plin(df["t_pion_hiop_0925"].to_numpy(), [0.0, 2.0, 5.0, 10.0], [3.0, 0.0, -5.0, -9.0])
    sc += plin(df["ix_pion_yizi_ratio"].to_numpy(), [0.0, 0.25, 0.6, 1.0], [3.0, 0.0, -5.0, -8.0])
    sc += plin(df["t_pion_max_streak_t1"].to_numpy(), [0.0, 2.0, 4.0, 7.0], [3.0, 1.0, -3.0, -6.0])
    sc += plin(df["dist_ma5"].to_numpy(), [-0.05, 0.0, 0.04, 0.10], [6.0, 4.0, -3.0, -9.0])
    sc += plin(df["pos_20d_box"].to_numpy(), [0.20, 0.55, 0.85, 1.0], [6.0, 3.0, -4.0, -8.0])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.05, 0.15], [-5.0, 0.0, 4.0, 7.0])
    sc += plin(df["buy_op_ret"].to_numpy(), [-0.06, -0.02, 0.02, 0.05, 0.08], [-4.0, 2.0, 5.0, 1.0, -5.0])
    sc += np.where(df["t_is_friday"] == 1, 6.0, 0.0)
    sc += plin(df["lhb_lasa_buy_pct"].to_numpy(), [0.0, 10.0, 25.0, 45.0], [0.0, -2.0, -8.0, -14.0])
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    sc += np.where(df["best_sub_brk"] == 1, -4.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_10cm_hitz_r3(df: pd.DataFrame) -> np.ndarray:
    """R3 salvage from 322-atlas: adds best_sub_zt1 anti-crowding, ih_inst_minus_retail, broker_up poison, ths_cap_inflow_yi dump penalty, and buy_op_break_hi20 check."""
    sc = score_10cm_hitz_r1(df).astype(np.float64)
    sc += plin(df["ih_inst_minus_retail"].to_numpy(), [-1.5, 0.0, 1.0, 2.5], [-3.0, 0.0, 3.0, 5.0])
    sc += plin(df["best_sub_zt1"].to_numpy(), [0.0, 3.0, 8.0, 15.0], [2.0, 0.0, -3.0, -6.0])
    sc += plin(df["ths_cap_inflow_yi"].to_numpy(), [-0.5, 0.0, 0.3, 1.2], [0.0, 0.0, -3.0, -7.0])
    sc += np.where(df["broker_up_30d"] >= 1, -4.0, 0.0)
    sc += np.where(df["buy_op_break_hi20"] == 1, -3.5, 0.0)
    sc += plin(df["lhb_lasa_5d_max"].to_numpy(), [0.0, 15.0, 30.0, 50.0], [0.0, -1.5, -5.0, -9.0])
    return np.clip(np.round(sc, 2), 0.0, 100.0)


# --- Track 2: 20CM_HIT_ZT ---
def score_20cm_hitz_r1(df: pd.DataFrame) -> np.ndarray:
    sc = np.full(len(df), 50.0, dtype=np.float64)
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-4.0, 4.0, 9.0, 13.0])
    sc += np.where(df["any_bcn08"] == 1, 9.0, np.where(df["any_bcn05"] == 1, 5.0, 0.0))
    sc += plin(df["best_sub_bcn08_net"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [0.0, 4.0, 7.0, 10.0])
    sc += plin(df["reg_leader_turnover_20d"].to_numpy(), [0.2, 0.5, 0.8], [-3.0, 2.0, 7.0])
    sc += plin(df["t_pion_yizi_0925"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [3.0, 0.0, -5.0, -9.0])
    sc += plin(df["best_sub_reg5"].to_numpy(), [0.0, 1.0, 3.0], [2.0, -5.0, -10.0])
    sc += plin(df["zt_cnt_120d"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [4.0, 1.0, -4.0, -8.0])
    sc += plin(df["dist_ma5"].to_numpy(), [-0.05, 0.02, 0.08, 0.16], [4.0, 2.0, -3.0, -7.0])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.05, 0.15], [-4.0, 0.0, 4.0, 7.0])
    sc += plin(df["lhb_quant_net_yi"].to_numpy(), [-0.3, 0.0, 0.2, 0.8], [-4.0, 0.0, 5.0, 9.0])
    sc += plin(df["lhb_youzi_3d_sum"].to_numpy(), [-0.5, 0.0, 0.5, 1.5], [2.0, 0.0, -5.0, -9.0])
    sc += plin(df["buy_op_ret"].to_numpy(), [-0.08, -0.02, 0.03, 0.09], [-4.0, 2.0, 5.0, -3.0])
    sc += np.where(df["t_is_friday"] == 1, 6.0, 0.0)
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_20cm_hitz_r3(df: pd.DataFrame) -> np.ndarray:
    """R3 salvage: adds ml_t4_1d_chg exhaustion guard, prev_any_brk recovery, ih_top3_streak, and Lasa/hot-money poison."""
    sc = score_20cm_hitz_r1(df).astype(np.float64)
    sc += plin(df["ml_t4_1d_chg"].to_numpy(), [-20.0, 0.0, 15.0, 35.0], [3.0, 1.0, -3.0, -6.0])
    sc += np.where(df["prev_any_brk"] == 1, 4.0, 0.0)
    sc += plin(df["ih_top3_streak"].to_numpy(), [0.0, 2.0, 6.0], [0.0, 3.0, 6.0])
    sc += plin(df["lhb_lasa_buy_pct"].to_numpy(), [0.0, 12.0, 25.0, 40.0], [0.0, -2.0, -7.0, -12.0])
    sc += plin(df["ths_cap_ev_tot"].to_numpy(), [0.0, 1.0, 4.0, 10.0], [2.0, 0.0, -3.0, -6.0])
    return np.clip(np.round(sc, 2), 0.0, 100.0)


# --- Track 3: 10CM_OPEN_D5C ---
def score_10cm_open_r1(df: pd.DataFrame) -> np.ndarray:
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


# --- Track 4: EOD_1455 ---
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
    sc += plin(df["eod_sub_zt_cnt"].to_numpy(), [0.0, 2.0, 5.0, 10.0], [-3.0, 2.0, 5.0, 7.0])
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def inspect_autopsy(tdf: pd.DataFrame, pool: pd.DataFrame, title: str) -> None:
    if tdf.empty:
        return
    m = tdf.merge(pool[["buy_date", "code6", "name", "best_sub_id_nb", "best_sub_t4_nb", "any_bcn08", "dist_ma5", "pos_20d_box", "ret_20d", "lhb_lasa_buy_pct", "zt_cnt_60d", "t_pion_hiop_0925", "reg_total_10d"]], on=["buy_date", "code6"], how="left")
    m["ret_pct"] = (m["net_ret"] * 100).round(2)
    m["op_pct"] = (m["op_ret"] * 100).round(2) if "op_ret" in m.columns else 0.0
    cols = ["buy_date", "code6", "name", "best_sub_id_nb", "ret_pct", "score", "hold_days", "exit_rsn", "best_sub_t4_nb", "any_bcn08", "dist_ma5", "pos_20d_box", "op_pct", "lhb_lasa_buy_pct"]
    print(f"\n  --- [{title}] IS Top-15 Worst Losses ---")
    print(m.sort_values("net_ret").head(15)[cols].to_string(index=False))
    print(f"\n  --- [{title}] IS Top-15 Best Winners ---")
    print(m.sort_values("net_ret", ascending=False).head(15)[cols].to_string(index=False))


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

    # 1. HIT_ZT R1 -> R2 (Exit compare in IS) -> R3 + VAL Checkpoint #1
    for brd, m_b, s_r1, s_r3, thrs in [
        ("10CM_HIT_ZT", (df["is_20cm"] == 0) & df["buy_touch_zt"], score_10cm_hitz_r1, score_10cm_hitz_r3, [76.0, 78.0, 80.0]),
        ("20CM_HIT_ZT", (df["is_20cm"] == 1) & df["buy_touch_zt"], score_20cm_hitz_r1, score_20cm_hitz_r3, [74.0, 76.0, 78.0, 80.0]),
    ]:
        sub = df[m_b].copy().reset_index(drop=True)
        sub["sc_r1"] = s_r1(sub)
        sub["sc_r3"] = s_r3(sub)
        is_sub = sub[sub["buy_date"] <= "2023-12-31"]
        print(f"\n==================== {brd} R1..R3 & VAL CHECKPOINT #1 ====================")
        # R2 Exit check on IS (>=78 for 10cm, >=76 for 20cm)
        t_cut = thrs[1]
        for ex_nm, ecfg in [
            ("D2C", {"mode": "FIXED_HOLD", "hold_days": 1, "max_hold": 1}),
            ("ZT_EXT4", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}),
            ("ZT_BRKCUT0", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4, "broken_open_cut": 0.0}),
            ("SMART_TR5", {"mode": "SMART_ZT_TRAIL", "hold_days": 1, "max_hold": 5, "ma_len": 5, "trail_arm": 0.12, "trail_dd": 0.05}),
        ]:
            res = eng.run_hitz_causal_sim(ctx, is_sub[is_sub["sc_r1"] >= t_cut], "sc_r1", exit_cfg=ecfg, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2023-12-31", n_mc=20)
            ew = res["ew"].get("IS_21_23", {})
            mc = res["mc_windows"].get("IS_21_23", {})
            wf = res["worst_windows"].get("IS_21_23", {})
            print(f"  [R2 IS Exit {ex_nm:10s}] EW: n={ew.get('n_trades',0):3d}, seal={ew.get('seal_pct',0):4.1f}%, wr={ew.get('wr_pct',0):4.1f}%, mean={ew.get('mean_pct',0):+5.2f}%, mult={ew.get('ew_cohort_mult',1):5.2f}x | MC_S1: nav={mc.get('nav',1):5.2f}x, wr={mc.get('wr_pct',0):4.1f}% | Worst_S1: nav={wf.get('nav',1):5.2f}x")

        # R3 vs R1 across IS & VAL_EX924 & VAL_24Q4_25H1
        for rlbl, scol in [("R1", "sc_r1"), ("R3", "sc_r3")]:
            for thr in thrs:
                res = eng.run_hitz_causal_sim(ctx, sub[sub[scol] >= thr], scol, exit_cfg={"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2025-06-30", n_mc=20)
                for wn in ("IS_21_23", "Y2021", "Y2022", "Y2023", "VAL_EX924", "VAL_24Q4_25H1"):
                    if rlbl == "R1" and wn not in ("IS_21_23", "VAL_EX924"):
                        continue
                    ew = res["ew"].get(wn, {})
                    mc = res["mc_windows"].get(wn, {})
                    print(f"  [{rlbl} thr>={thr:.0f} {wn:13s}] EW: n={ew.get('n_trades',0):3d}, wr={ew.get('wr_pct',0):4.1f}%, mean={ew.get('mean_pct',0):+5.2f}%, mult={ew.get('ew_cohort_mult',1):5.2f}x (xs={ew.get('excess_csi300_pp',0):+5.1f}pp) | MC_S1: nav={mc.get('nav',1):5.2f}x, ex3={mc.get('ex3_mult',1):5.2f}x")
                if rlbl == "R3" and thr == thrs[1]:
                    res_is_aut = eng.run_hitz_causal_sim(ctx, is_sub[is_sub[scol] >= thr], scol, exit_cfg={"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2023-12-31", n_mc=1)
                    inspect_autopsy(res_is_aut["worst_trades"], is_sub, f"{brd}_R3_IS_WorstFirst")

    # 2. Check OPEN_D5C & EOD_D4C at R3 VAL Checkpoint #1!
    for lbl, m_df, sfn, bmode, ecfg, fee, thr in [
        ("10CM_OPEN_D5C", (df["is_20cm"] == 0) & df["buy_ok_0925"], score_10cm_open_r1, "OPEN", {"mode": "FIXED_HOLD", "hold_days": 4, "max_hold": 4}, 0.0080, 78.0),
        ("20CM_OPEN_D5C", (df["is_20cm"] == 1) & df["buy_ok_0925"], score_10cm_open_r1, "OPEN", {"mode": "FIXED_HOLD", "hold_days": 4, "max_hold": 4}, 0.0080, 78.0),
        ("10CM_EOD_D4C", (df["is_20cm"] == 0) & df["eod_ok"] & (df["eod_cl_ret"] >= -0.01) & (df["eod_cl_ret"] <= 0.06), score_eod_r1, "EOD_1455", {"mode": "ZT_EXTEND", "hold_days": 4, "max_hold": 6}, 0.0030, 76.0),
        ("20CM_EOD_D4C", (df["is_20cm"] == 1) & df["eod_ok"] & (df["eod_cl_ret"] >= -0.01) & (df["eod_cl_ret"] <= 0.09), score_eod_r1, "EOD_1455", {"mode": "ZT_EXTEND", "hold_days": 4, "max_hold": 6}, 0.0030, 76.0),
    ]:
        sub = df[m_df].copy().reset_index(drop=True)
        sub["sc_r1"] = sfn(sub)
        res = eng.run_standalone_sim(ctx, sub[sub["sc_r1"] >= thr], "sc_r1", buy_mode=bmode, exit_cfg=ecfg, fee_rt=fee, lo_cal="2021-03-01", hi_cal="2025-06-30")
        print(f"\n==================== {lbl} (thr>={thr:.0f}) R3 VAL CHECKPOINT ====================")
        for wn in ("IS_21_23", "Y2021", "Y2022", "Y2023", "VAL_EX924", "VAL_24Q4_25H1"):
            w = res["windows"].get(wn, {})
            ew = res["ew"].get(wn, {})
            print(f"  [{wn:13s}] S1: n={w.get('n',0):3d}, wr={w.get('wr_pct',0):4.1f}%, mean={w.get('mean_pct',0):+5.2f}%, nav={w.get('nav',1):5.2f}x (xs={w.get('excess_csi300_pp',0):+5.1f}pp), ex3={w.get('ex3_mult',1):5.2f}x | EW: mult={ew.get('ew_cohort_mult',1):5.2f}x, mean={ew.get('mean_pct',0):+5.2f}%")
        if "10CM_OPEN" in lbl or "20CM_EOD" in lbl:
            inspect_autopsy(res["trades_df"][res["trades_df"]["buy_date"] <= "2023-12-31"], sub, f"{lbl}_R3_IS")

    print(f"\n[Step 3a COMPLETE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

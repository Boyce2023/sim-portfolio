#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3c_r7_to_r9_and_val.py
===========================
Rounds 7 to 9 Directed Evolution under strict 3-stage Physical Lockbox:
  - R7 & R8: Strictly IS_21_23 (<= 2023-12-31) scorecard salvage, exit-tree & dual-slot polish,
    plus IS Top-15 worst/best ledger autopsy.
  - R9: Final VAL Checkpoint #3 (2024-01-01..2025-06-30 ex924 + VAL_24Q4_25H1) & Parameter Freeze!
  - VAULT (>= 2025-07-01) STILL PHYSICALLY EXCLUDED!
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
import step3a_r1_to_r3_and_val_chk as s3a
import step3b_r4_to_r6_and_val as s3b


def plin(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.interp(np.nan_to_num(x.astype(np.float64), nan=xp[len(xp) // 2]), xp, fp)


def score_10cm_hitz_r7(df: pd.DataFrame) -> np.ndarray:
    """R7: R4 base + R6 autopsy salvage (lock_top10, mainop purity, KPL new-add, active ZT gene, real turnover, anti-falling-knife)."""
    sc = np.full(len(df), 50.0, dtype=np.float64)
    # Pillar 1: Mainline Resonance + 20cm Beacon + Rotation
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-4.0, 3.0, 7.0, 10.0])
    sc += np.where(df["any_q1"] == 1, 3.0, np.where(df["any_q2"] == 1, 2.0, 0.0))
    sc += np.where(df["any_bcn08"] == 1, 6.0, np.where(df["any_bcn05"] == 1, 3.5, 0.0))
    sc += plin(df["best_sub_bcn08_net"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [0.0, 2.0, 4.0, 5.5])
    sc += plin(df["best_sub_rk_rot"].to_numpy(), [1.0, 5.0, 15.0, 35.0], [4.0, 2.5, 0.0, -3.0])
    sc += plin(df["ih_inst_minus_retail"].to_numpy(), [-1.5, 0.0, 1.0, 2.5], [-2.0, 0.0, 2.0, 3.5])
    # Pillar 2: Anti-Crowding Pioneer Structure
    sc += plin(df["t_pion_hiop_0925"].to_numpy(), [0.0, 2.0, 5.0, 10.0], [2.5, 0.0, -4.5, -8.0])
    sc += plin(df["ix_pion_yizi_ratio"].to_numpy(), [0.0, 0.25, 0.6, 1.0], [2.5, 0.0, -4.0, -7.0])
    sc += plin(df["t_pion_max_streak_t1"].to_numpy(), [0.0, 2.0, 4.0, 7.0], [2.0, 0.5, -2.5, -5.0])
    # Pillar 3: Low-Position Quiet-Precursor Catch-Up + Chip Lock + Active Gene
    sc += plin(df["dist_ma5"].to_numpy(), [-0.06, -0.01, 0.03, 0.09], [5.5, 3.0, -2.5, -7.5])
    sc += plin(df["pos_20d_box"].to_numpy(), [0.15, 0.50, 0.80, 1.0], [5.0, 2.5, -3.5, -7.5])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.05, 0.15], [-4.0, 0.0, 3.5, 6.0])
    sc += plin(df["ret"].to_numpy(), [-0.08, -0.03, 0.0, 0.025, 0.06], [-3.5, 1.5, 2.0, -2.0, -5.0])
    sc += plin(df["lock_top10_pct"].fillna(35.0).to_numpy(), [15.0, 35.0, 50.0, 65.0], [-2.0, 0.5, 3.0, 4.5])
    sc += plin(df["real_turn_pct"].to_numpy(), [0.5, 3.0, 10.0, 25.0], [-3.0, 2.0, 1.5, -2.5])
    sc += plin(df["days_since_prev_zt"].to_numpy(), [1.0, 5.0, 45.0, 150.0, 999.0], [-1.5, 2.5, 1.5, 0.0, -1.5])
    # Pillar 4: Concept Purity, KPL New-Add, Sweet-Spot Open & Friday
    sc += plin(df["mainop_max_rev_pct"].to_numpy(), [0.0, 0.30, 0.65, 1.0], [0.0, 1.0, 2.5, 3.0])
    sc += np.where(df["kpl_add_20d"] >= 1, 2.5, 0.0)
    sc += plin(df["buy_op_ret"].to_numpy(), [-0.06, -0.015, 0.015, 0.045, 0.08], [-4.0, 2.0, 4.0, 1.0, -4.5])
    sc += np.where(df["t_is_friday"] == 1, 5.0, 0.0)
    # Pillar 5: Regime-Invariant Physical Poisons
    sc += plin(df["lhb_lasa_buy_pct"].to_numpy(), [0.0, 10.0, 25.0, 45.0], [0.0, -2.0, -8.0, -14.0])
    sc += plin(df["lhb_lasa_5d_max"].to_numpy(), [0.0, 15.0, 30.0, 50.0], [0.0, -1.5, -4.5, -8.0])
    sc += plin(df["ths_cap_inflow_yi"].to_numpy(), [-0.5, 0.0, 0.3, 1.2], [0.0, 0.0, -2.5, -6.0])
    sc += np.where(df["broker_up_30d"] >= 1, -3.5, 0.0)
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    sc += np.where(df["best_sub_brk"] == 1, -3.5, 0.0)
    sc += np.where(df["close"] < 3.0, -4.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_20cm_hitz_r7(df: pd.DataFrame) -> np.ndarray:
    """
    R7: R4 base + R6 autopsy surgery:
      - Eliminates falling-knife T-1 crashes (ret < -2.5%) & sub-IPOs (listed_days < 60 / missing real_mcap)
      - Rewards genuine 09:25 positive auction intent ([+0.8%, +6.5%] & peer open rank >= 0.65)
      - Keeps 20cm institutional beacon, low-position catch-up, chip lock, Friday & physical poisons.
    """
    sc = np.full(len(df), 50.0, dtype=np.float64)
    # Pillar 1: Institutional Beacon & Mainline Quality
    sc += plin(df["best_sub_bcn08_net"].to_numpy(), [0.0, 0.8, 2.0, 5.0], [-2.0, 5.0, 8.0, 10.5])
    sc += np.where(df["any_bcn08"] == 1, 5.0, np.where(df["any_bcn05"] == 1, 2.5, -2.0))
    sc += plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-3.0, 2.0, 4.5, 6.5])
    sc += plin(df["reg_leader_turnover_20d"].to_numpy(), [0.2, 0.5, 0.8], [-2.0, 2.0, 5.0])
    sc += plin(df["ml_t4_1d_chg"].to_numpy(), [-15.0, 0.0, 12.0, 30.0], [3.0, 1.5, -3.0, -6.5])
    # Pillar 2: Quiet T-1 Precursor (NO falling knives!) & Low-Position Catch-Up
    sc += plin(df["dist_ma5"].to_numpy(), [-0.05, 0.01, 0.06, 0.14], [4.5, 2.5, -3.5, -8.0])
    sc += plin(df["pos_20d_box"].to_numpy(), [0.15, 0.55, 0.82, 1.0], [4.5, 2.5, -4.0, -8.5])
    sc += plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.06, 0.16], [-4.0, 0.0, 4.0, 6.5])
    sc += plin(df["ret"].to_numpy(), [-0.10, -0.025, 0.0, 0.025, 0.08], [-9.0, 0.5, 3.0, 0.0, -6.0])
    sc += plin(df["amt_ratio_20d"].to_numpy(), [0.5, 1.1, 2.0, 3.5], [2.5, 1.0, -3.0, -6.0])
    # Pillar 3: 09:25 Positive Auction Intent & Peer Rank + Cap & Chip Lock + Friday
    sc += plin(df["buy_op_ret"].to_numpy(), [-0.06, -0.005, 0.012, 0.055, 0.10], [-6.0, -1.0, 4.5, 5.5, -3.5])
    sc += plin(df["t_sub_op_rank_pct"].to_numpy(), [0.0, 0.45, 0.72, 1.0], [-3.0, 0.0, 3.5, 4.5])
    sc += plin(df["t_pion_yizi_0925"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [2.0, 0.0, -4.0, -7.5])
    sc += plin(df["real_free_mcap_yi"].fillna(80.0).to_numpy(), [5.0, 15.0, 45.0, 120.0, 350.0], [0.5, 3.5, 1.5, -3.5, -8.5])
    sc += plin(df["lock_top10_pct"].fillna(35.0).to_numpy(), [15.0, 35.0, 50.0], [-1.5, 0.5, 2.5])
    sc += np.where(df["t_is_friday"] == 1, 4.5, 0.0)
    # Pillar 4: Sub-IPO & Physical Poisons
    sc += np.where((df["listed_days"] < 60) | df["real_free_mcap_yi"].isna(), -6.5, 0.0)
    sc += plin(df["zt_cnt_120d"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [2.0, 0.0, -3.5, -6.5])
    sc += plin(df["lhb_youzi_3d_sum"].to_numpy(), [-0.5, 0.0, 0.5, 1.5], [1.0, 0.0, -4.5, -8.5])
    sc += plin(df["lhb_lasa_buy_pct"].to_numpy(), [0.0, 12.0, 25.0, 40.0], [0.0, -2.0, -7.0, -12.0])
    sc += plin(df["best_sub_reg5"].to_numpy(), [0.0, 1.0, 3.0], [1.0, -4.5, -9.0])
    sc += np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def calc_mono_touch(sub: pd.DataFrame, scol: str, lo: str, hi: str, ex924: bool = False) -> list[dict]:
    m = (sub["buy_date"] >= lo) & (sub["buy_date"] <= hi) & sub["r_touch_ztext"].notna()
    if ex924:
        m &= ~((sub["buy_date"] >= "2024-09-24") & (sub["buy_date"] <= "2024-10-10"))
    g = sub[m].copy()
    sc = g[scol].to_numpy(float)
    r80 = g["r_touch_ztext"].to_numpy(float) - 0.0050
    bins = [(-1, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 101, ">=80")]
    out = []
    for blo, bhi, lbl in bins:
        bm = (sc >= blo) & (sc < bhi)
        if not bm.any():
            out.append({"bin": lbl, "n": 0, "seal_pct": 0.0, "wr_pct": 0.0, "mean_80bps_pct": 0.0})
            continue
        rb = r80[bm]
        out.append({
            "bin": lbl, "n": int(bm.sum()),
            "seal_pct": round(float(g.loc[bm, "buy_is_zt"].mean() * 100), 1),
            "wr_pct": round(float((rb > 0).mean() * 100), 1),
            "mean_80bps_pct": round(float(rb.mean() * 100), 2),
        })
    return out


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

    p10 = df[(df["is_20cm"] == 0) & df["buy_touch_zt"]].copy().reset_index(drop=True)
    p20 = df[(df["is_20cm"] == 1) & df["buy_touch_zt"]].copy().reset_index(drop=True)
    p10["sc_r7"] = score_10cm_hitz_r7(p10)
    p20["sc_r7"] = score_20cm_hitz_r7(p20)

    is10 = p10[p10["buy_date"] <= "2023-12-31"]
    is20 = p20[p20["buy_date"] <= "2023-12-31"]

    print("==================== [R7 & R8 STRICTLY IS_21_23 SURGERY & EXIT POLISH] ====================")
    for brd, sub_is, thrs in [("10CM_HIT_ZT", is10, (74.0, 76.0, 78.0, 80.0)), ("20CM_HIT_ZT", is20, (70.0, 72.0, 74.0, 76.0))]:
        print(f"\n  -- {brd} R7 IS_21_23 Threshold & Exit Matrix --")
        for thr in thrs:
            for ds_flag, ds_lbl in [(False, "S1"), (True, "S2")]:
                for ex_nm, ecfg in [
                    ("ZT_EXT4", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}),
                    ("ZT_EXT5", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 5}),
                ]:
                    if ex_nm == "ZT_EXT5" and thr != thrs[1]:
                        continue
                    r_is = eng.run_hitz_causal_sim(ctx, sub_is[sub_is["sc_r7"] >= thr], "sc_r7", exit_cfg=ecfg, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2023-12-31", n_mc=20, dual_slot=ds_flag)
                    ew = r_is["ew"].get("IS_21_23", {}); mc = r_is["mc_windows"].get("IS_21_23", {}); wf = r_is["worst_windows"].get("IS_21_23", {})
                    print(f"    {ds_lbl} {ex_nm} thr>={thr:.0f} | EW: n={ew.get('n_trades',0):3d}, seal={ew.get('seal_pct',0):4.1f}%, wr={ew.get('wr_pct',0):4.1f}%, m={ew.get('mean_pct',0):+5.2f}%, mult={ew.get('ew_cohort_mult',1):5.2f}x | MC: nav={mc.get('nav',1):5.2f}x, ex3={mc.get('ex3_mult',1):5.2f}x, mdd={mc.get('mdd_pct',0):4.1f}% | WF={wf.get('nav',1):5.2f}x")

    print("\n==================== [R9 FINAL VAL CHECKPOINT #3 (<= 2025-06-30 ONLY)] ====================")
    frozen = {}
    for brd, sub, thrs in [
        ("10CM_HIT_ZT", p10, (74.0, 76.0, 78.0)),
        ("20CM_HIT_ZT", p20, (70.0, 72.0, 74.0)),
    ]:
        print(f"\n  === {brd} R9 Monotonicity (IS & VAL_EX924 @80bps) ===")
        print("    IS :", calc_mono_touch(sub, "sc_r7", "2021-03-01", "2023-12-31"))
        print("    VAL:", calc_mono_touch(sub, "sc_r7", "2024-01-01", "2025-06-30", ex924=True))
        for thr in thrs:
            for ds_flag, ds_lbl in [(False, "S1"), (True, "S2")]:
                r = eng.run_hitz_causal_sim(ctx, sub[sub["sc_r7"] >= thr], "sc_r7", exit_cfg={"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2025-06-30", n_mc=20, dual_slot=ds_flag)
                s3b.show_windows(r, True, f"{brd} R9 {ds_lbl} thr>={thr:.0f}")
                frozen[f"{brd}_{ds_lbl}_thr{int(thr)}"] = {"ew": r["ew"], "mc": r["mc_windows"], "worst": r["worst_windows"]}

    # Also build R1..R9 evolution summary ledger for round_k_diagnosis.md
    # Run R1, R3, R4, R7 cleanly across fixed benchmark (10cm thr>=76 S2, 20cm thr>=74 S1) on IS & VAL
    evo_rows = []
    for brd, sub, thr, ds_flag, rounds in [
        ("10CM_HIT_ZT", p10, 76.0, True, [("R1", s3a.score_10cm_hitz_r1), ("R3", s3a.score_10cm_hitz_r3), ("R4", s3b.score_10cm_hitz_r4), ("R7_R9", score_10cm_hitz_r7)]),
        ("20CM_HIT_ZT", p20, 74.0, False, [("R1", s3a.score_20cm_hitz_r1), ("R3", s3a.score_20cm_hitz_r3), ("R4", s3b.score_20cm_hitz_r4), ("R7_R9", score_20cm_hitz_r7)]),
    ]:
        for rlbl, sfn in rounds:
            tmp = sub.copy()
            tmp["_s"] = sfn(tmp)
            rr = eng.run_hitz_causal_sim(ctx, tmp[tmp["_s"] >= thr], "_s", exit_cfg={"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2025-06-30", n_mc=20, dual_slot=ds_flag)
            evo_rows.append({
                "track": brd, "round": rlbl, "thr": thr, "slot": "S2" if ds_flag else "S1",
                "is_ew_n": rr["ew"]["IS_21_23"]["n_trades"], "is_ew_m": rr["ew"]["IS_21_23"]["mean_pct"], "is_ew_mult": rr["ew"]["IS_21_23"]["ew_cohort_mult"],
                "is_mc_nav": rr["mc_windows"]["IS_21_23"]["nav"], "is_mc_ex3": rr["mc_windows"]["IS_21_23"]["ex3_mult"],
                "val_ew_n": rr["ew"]["VAL_EX924"]["n_trades"], "val_ew_m": rr["ew"]["VAL_EX924"]["mean_pct"], "val_ew_mult": rr["ew"]["VAL_EX924"]["ew_cohort_mult"],
                "val_mc_nav": rr["mc_windows"]["VAL_EX924"]["nav"], "val_24q4_ew_m": rr["ew"]["VAL_24Q4_25H1"]["mean_pct"], "val_24q4_mc_nav": rr["mc_windows"]["VAL_24Q4_25H1"]["nav"],
            })

    (CACHE_DIR / "frozen_r9_summary.json").write_text(json.dumps({"evolution": evo_rows, "r9_grid": frozen}, indent=2), encoding="utf-8")
    print("\n=== [R1..R9 EVOLUTION COMPARISON TABLE (IS & VAL @80bps)] ===")
    print(pd.DataFrame(evo_rows).to_string(index=False))
    print(f"\n[Step 3c COMPLETE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

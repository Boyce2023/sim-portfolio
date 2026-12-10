#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Batch-1 evaluation of 6 Taoguba mid-term/trend/mainline clues against L5.0 (L5_CORE_CLEAN)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb30_l50_eval_20261210"
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402


def build_clue_features(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build strictly PIT feature arrays for all 6 Taoguba clues."""
    # 1. Market limit-down count (PIT from stock_flow_chip_pit.parquet)
    sfc_dt = pd.read_parquet(
        ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "is_dt"],
    )
    sfc_dt["date"] = pd.to_datetime(sfc_dt["date"]).dt.strftime("%Y-%m-%d")
    dt_daily = sfc_dt.groupby("date")["is_dt"].sum().sort_index()
    prev_dt_daily = dt_daily.shift(1)
    d_str = df["date"].astype(str)
    mkt_dt = d_str.map(dt_daily).fillna(0.0).to_numpy(np.float64)
    prev_mkt_dt = d_str.map(prev_dt_daily).fillna(0.0).to_numpy(np.float64)

    # 2. Same-day SW2 max streak & yizi count (strictly PIT)
    sw2_max_streak = df.groupby(["date", "sw2"])["streak"].transform("max").fillna(0).to_numpy(np.float64)
    sw2_yizi_cnt = df.groupby(["date", "sw2"])["is_yizi"].transform("sum").fillna(0).to_numpy(np.float64)

    # 3. Stock lagged volume surge & return (strictly PIT via sorted code6/date shift)
    ord_idx = np.lexsort((df["date"].astype(str).to_numpy(), df["code6"].astype(str).to_numpy()))
    inv_idx = np.empty_like(ord_idx)
    inv_idx[ord_idx] = np.arange(len(ord_idx))
    c_s = df["code6"].astype(str).to_numpy()[ord_idx]
    avm_s = df["amt_vs_ma20"].to_numpy(np.float64)[ord_idx]
    r1_s = df["ret1"].to_numpy(np.float64)[ord_idx]
    same_prev = np.concatenate(([False], c_s[1:] == c_s[:-1]))
    prev_avm_s = np.where(same_prev, np.roll(avm_s, 1), np.nan)
    prev_r1_s = np.where(same_prev, np.roll(r1_s, 1), np.nan)
    prev_avm = prev_avm_s[inv_idx]
    prev_r1 = prev_r1_s[inv_idx]

    streak = df["streak"].fillna(0).to_numpy(np.float64)
    ma_bull = df["ma_bull"].fillna(0).to_numpy(np.float64)
    ma20_60 = df["ma20_gt_ma60"].fillna(0).to_numpy(np.float64)
    rk_abps = df["mkt_rk_abps"].fillna(0).to_numpy(np.float64)
    pos60 = df["pos60"].fillna(0).to_numpy(np.float64)
    brk180 = df["brk_180d"].fillna(0).to_numpy(np.float64)
    r1 = df["ret1"].fillna(0).to_numpy(np.float64)
    r20 = df["ret20"].fillna(0).to_numpy(np.float64)
    dd60 = df["dd60"].fillna(0).to_numpy(np.float64)
    zt60 = df["zt_cnt_60d"].fillna(0).to_numpy(np.float64)
    d_prev_zt = df["days_since_prev_zt"].fillna(999).to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].fillna(0).to_numpy(np.float64)
    clv = df["clv"].fillna(0).to_numpy(np.float64)
    d_ma5 = df["dist_ma5"].fillna(0).to_numpy(np.float64)
    d_ma20 = df["dist_ma20"].fillna(0).to_numpy(np.float64)
    mkt_up = df["mkt_up_ratio"].fillna(0.5).to_numpy(np.float64)
    ew_r5 = df["ew_r5"].fillna(0).to_numpy(np.float64)
    t2_t4 = df["t2_dual_t4"].fillna(0).to_numpy(np.float64)
    is_zt = df["is_zt"].fillna(0).to_numpy(np.float64)

    return {
        "C1_trend_brk": (streak == 0) & (ma_bull == 1) & (rk_abps >= 0.88) & ((pos60 >= 0.95) | (brk180 >= 0.98)) & (r1 >= 0.03) & (r1 <= 0.095) & (r20 < 0.45),
        "C2_wave2_dragon": (zt60 >= 3) & (d_prev_zt >= 8) & (dd60 <= -0.15) & (dd60 >= -0.45) & (pos60 >= 0.55) & (d_ma20 >= -0.03) & (r1 >= 0.03) & (avm20 >= 1.2) & (streak <= 1),
        "C3_lead4_mid_dip": (sw2_max_streak >= 4) & (streak == 0) & (rk_abps >= 0.85) & (ma20_60 == 1) & (r1 >= -0.04) & (r1 <= 0.03) & (d_ma5 >= -0.04) & (d_ma5 <= 0.05),
        "C4a_yizi_pioneer": (sw2_yizi_cnt >= 1) & (is_zt == 0) & (rk_abps >= 0.85) & (r1 >= 0.02) & (ma20_60 == 1),
        "C4b_counter_idx": (mkt_up < 0.25) & (r1 >= 0.03) & (t2_t4 < 0.5),
        "C4c_pro_idx_res": (mkt_up >= 0.60) & (ew_r5 < 0.0) & (rk_abps >= 0.85) & (r1 >= 0.03),
        "C5_dt_clear": (prev_mkt_dt >= 20) & (mkt_dt <= prev_mkt_dt * 0.5) & (mkt_dt <= 12) & (rk_abps >= 0.85) & (r1 >= 0.03) & (ma20_60 == 1),
        "C5_dt_day_flag": (prev_mkt_dt >= 20) & (mkt_dt <= prev_mkt_dt * 0.5) & (mkt_dt <= 12),
        "C6_vol2d_confirm": (streak <= 1) & (rk_abps >= 0.80) & (prev_avm >= 1.8) & (avm20 >= 1.8) & (r1 > 0.0) & (clv >= 0.55) & (ma20_60 == 1),
        "C6_vol1d_first": (streak <= 1) & (rk_abps >= 0.80) & (prev_avm < 1.5) & (avm20 >= 1.8) & (r1 > 0.0) & (clv >= 0.55) & (ma20_60 == 1),
    }


def eval_standalone_table(df: pd.DataFrame, masks: dict[str, np.ndarray], l5_pass: np.ndarray) -> pd.DataFrame:
    """Compute 3-window daily-EW alpha (5d, 10d, L41-10d) and L5.0 overlap for each clue."""
    hyg = (
        (df["buyable_t1o"].fillna(0).to_numpy() == 1)
        & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0)
        & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)
        & (df["t1_open_gap_pct"].fillna(99).to_numpy() >= -2.0)
        & (df["t1_open_gap_pct"].fillna(99).to_numpy() <= 4.5)
    )
    d = df["date"].astype(str).to_numpy()
    ex924 = ~((d >= "2024-09-24") & (d <= "2024-10-08"))
    wins = {
        "TR": (d >= "2021-01-01") & (d <= "2023-12-31"),
        "VAL": (d >= "2024-01-01") & (d <= "2025-12-31") & ex924,
        "O26": (d >= "2026-01-01") & (d <= "2026-12-02"),
    }
    r5 = df["fwd_open_5d_net30"].to_numpy(np.float64) * 100.0
    r10 = df["fwd_l41exit_10d_net30"].to_numpy(np.float64) * 100.0
    # Daily universe baseline under identical hygiene
    base_df = pd.DataFrame({"d": d[hyg], "r5": r5[hyg], "r10": r10[hyg]}).groupby("d").mean()
    b_r5 = pd.Series(d).map(base_df["r5"]).to_numpy(np.float64)
    b_r10 = pd.Series(d).map(base_df["r10"]).to_numpy(np.float64)

    rows = []
    for name, m in masks.items():
        if name == "C5_dt_day_flag":
            continue
        mh = m & hyg
        ov = float((mh & l5_pass).sum() / max(int(mh.sum()), 1) * 100.0)
        rec: dict[str, Any] = {"Clue": name, "N_row": int(mh.sum()), "N_day": int(len(np.unique(d[mh]))), "OvL5%": round(ov, 1)}
        for wn, wm in wins.items():
            mw = mh & wm & np.isfinite(r10)
            if mw.sum() == 0:
                rec[f"{wn}_d"] = 0
                rec[f"{wn}_r10"] = np.nan
                rec[f"{wn}_a10"] = np.nan
                rec[f"{wn}_a5"] = np.nan
                rec[f"{wn}_wr"] = np.nan
                continue
            tmp = pd.DataFrame({"d": d[mw], "r10": r10[mw], "a10": r10[mw] - b_r10[mw], "a5": r5[mw] - b_r5[mw]}).groupby("d").mean()
            rec[f"{wn}_d"] = len(tmp)
            rec[f"{wn}_r10"] = round(float(tmp["r10"].mean()), 2)
            rec[f"{wn}_a10"] = round(float(tmp["a10"].mean()), 2)
            rec[f"{wn}_a5"] = round(float(tmp["a5"].mean()), 2)
            rec[f"{wn}_wr"] = round(float((tmp["r10"] > 0).mean() * 100.0), 1)
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    df_all = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    end_date = "2026-12-02"
    px = ref._get_px("2026-12-09")
    m2 = s4a.build_m2_seesaw_pit(px, "2026-12-09")
    m3 = s4a.build_m3_resid_pit(px, "2026-12-09")
    bun = s4a.build_pit_bundle(df_all, px, end_date, m2_daily=m2, m3_mat=m3)
    base = s4a.apply_spec(df_all, bun, "L5_CORE_CLEAN")

    masks = build_clue_features(df_all)
    l5_pass = base["sc"] >= 95.0
    st_df = eval_standalone_table(df_all, masks, l5_pass)
    st_df.to_csv(OUT_DIR / "batch1_standalone_alpha.csv", index=False)
    print("=== PART 1: STANDALONE 3-WINDOW DAILY-EW ALPHA (L41-10d net30, %) ===")
    print(st_df.to_string(index=False))

    # Check conditional L5_CORE_CLEAN performance split by each clue flag (diagnostic!)
    print("\n=== PART 1B: CONDITIONAL PERFORMANCE INSIDE L5_CORE_CLEAN PASSED POOL (sc >= 95) ===")
    d_arr = df_all["date"].astype(str).to_numpy()
    r10_arr = df_all["fwd_l41exit_10d_net30"].to_numpy(np.float64) * 100.0
    hyg_l5 = l5_pass & (df_all["buyable_t1o"].fillna(0).to_numpy() == 1) & (df_all["t1_open_gap_pct"].fillna(99).to_numpy() >= -2.0) & (df_all["t1_open_gap_pct"].fillna(99).to_numpy() <= 4.5) & np.isfinite(r10_arr)
    for k, m in masks.items():
        mh = hyg_l5 & m
        mn = hyg_l5 & (~m)
        if mh.sum() < 5:
            print(f"  {k:<18}: HIT n={int(mh.sum())} (too few inside L5.0)")
            continue
        def _w(mm, d0, d1):
            w = mm & (d_arr >= d0) & (d_arr <= d1)
            return f"{r10_arr[w].mean():+.2f}%(n={int(w.sum())})" if w.sum() else "n=0"
        print(f"  {k:<18}: HIT n={int(mh.sum()):4d} ALL={r10_arr[mh].mean():+.2f}% [21-23:{_w(mh,'2021-01-01','2023-12-31')} 24-25:{_w(mh,'2024-01-01','2025-12-31')} 26:{_w(mh,'2026-01-01','2026-12-02')}] | MISS={r10_arr[mn].mean():+.2f}%")

    # Part 2: Bidirectional Overlay & Additive tests directly on L5_CORE_CLEAN via l50_referee_ext
    br = base["br"]
    rk_abps = df_all["mkt_rk_abps"].fillna(0).to_numpy(np.float64)
    not_veto = (~base["veto"]) if base["veto"] is not None else np.ones(len(df_all), dtype=bool)
    variants: list[tuple[str, np.ndarray, np.ndarray]] = [("L5_CORE_CLEAN", base["sc"].copy(), base["hd"].copy())]
    for tag, m, delta in [
        ("OVR_C1_boost3", masks["C1_trend_brk"], 3.0),
        ("OVR_C2_pen5", masks["C2_wave2_dragon"], -5.0),
        ("OVR_C3_boost3", masks["C3_lead4_mid_dip"], 3.0),
        ("OVR_C4a_yizi3", masks["C4a_yizi_pioneer"], 3.0),
        ("OVR_C4b_veto", (br != "POL") & masks["C4b_counter_idx"], -1e9),
        ("OVR_C5_dtday3", masks["C5_dt_day_flag"], 3.0),
        ("OVR_C6_vol2d_p3", masks["C6_vol2d_confirm"], 3.0),
        ("OVR_C6_vol2d_m3", (br != "POL") & masks["C6_vol2d_confirm"], -3.0),
        ("OVR_C6_vol2d_veto", (br != "POL") & masks["C6_vol2d_confirm"], -1e9),
        ("OVR_C6_vol1d_m3", (br != "POL") & masks["C6_vol1d_first"], -3.0),
        ("OVR_C6_vol1d_veto", (br != "POL") & masks["C6_vol1d_first"], -1e9),
        ("OVR_C6_vol1d_allv", masks["C6_vol1d_first"], -1e9),
    ]:
        sc = base["sc"].copy()
        if delta <= -1e8:
            sc[l5_pass & m] = -1e9
        else:
            sc[l5_pass & m] += delta
        variants.append((tag, sc, base["hd"].copy()))

    # Additive empty-day branch tests with mainline quality gate (t2_dual_t4 >= 1)
    l5_has_day = pd.Series(l5_pass).groupby(df_all["date"]).transform("any").to_numpy()
    t2_ok = df_all["t2_dual_t4"].fillna(0).to_numpy(np.float64) >= 1.0
    for tag, m, hd_v in [
        ("ADD_C1_mainline", masks["C1_trend_brk"] & t2_ok, 10),
        ("ADD_C3_mainline", masks["C3_lead4_mid_dip"] & t2_ok, 10),
        ("ADD_C4a_mainline", masks["C4a_yizi_pioneer"] & t2_ok, 10),
        ("ADD_C5_mainline", masks["C5_dt_clear"] & t2_ok, 10),
    ]:
        sc = base["sc"].copy()
        hd = base["hd"].copy()
        add_m = (~l5_has_day) & m & not_veto
        sc[add_m] = 95.0 + rk_abps[add_m] * 3.0
        hd[add_m] = hd_v
        variants.append((tag, sc, hd))

    ref_rows = []
    p5_ref = None
    for nm, sc, hd in variants:
        r = rext.evaluate_strategy_ext(
            df_all, sc, hd, sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
            tier_vec=base["tr"], tie_vec=base["tie"], veto_mask=base["veto"],
            px=px, l48_p5_ref=p5_ref, end_date=end_date, return_vectors=False,
        )
        if nm == "L5_CORE_CLEAN":
            p5_ref = r["perturb5_raw_mults"]
        ew = r["EW_Top1"]
        s2 = r["TwoSlot"]["30bps"]
        p5f = r["MC50_Perturb5"]["FULL"]
        p5o = r["MC50_Perturb5"]["OOS26"]
        ref_rows.append({
            "Spec": nm, "nDays": int(ew["n_signal_days"]),
            "EW_TR": ew["TRAIN_30"]["mult"], "EW_VAL": ew["VAL_30"]["mult"],
            "EW_26": ew["OOS26_30"]["mult"], "EW_FU": ew["FULL_30"]["mult"],
            "EW_120": ew["FULL_120"]["mult"],
            "2S_FU": s2["FULL"]["mult"], "2S_26": s2["OOS26"]["mult"],
            "P5_Med": p5f["Perturb5_Med"], "Act1S": p5f["Actual_Start0"],
            "Act26": p5o["Actual_Start0"], "WR26": p5o["Actual_Start0_WR"],
        })
    rdf = pd.DataFrame(ref_rows)
    rdf.to_csv(OUT_DIR / "batch1_l50_referee.csv", index=False)
    print("\n=== PART 2: L5_CORE_CLEAN OVERLAY & ADDITIVE REFEREE ===")
    print(rdf.to_string(index=False))
    # Branch split of C6_vol1d_first inside L5_CORE_CLEAN
    m_c6 = hyg_l5 & masks["C6_vol1d_first"]
    print("\n=== C6_vol1d_first inside L5_CORE_CLEAN by branch ===")
    for b in ["POL", "US", "SG", "PB"]:
        mb = m_c6 & (br == b)
        if mb.sum():
            print(f"  {b}: n={int(mb.sum())} mean_r10={r10_arr[mb].mean():+.2f}% wr={(r10_arr[mb]>0).mean()*100:.0f}%")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

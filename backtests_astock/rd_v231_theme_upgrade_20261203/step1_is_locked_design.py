#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_is_locked_design.py
STRICTLY IN-SAMPLE (<= 2024-12-31 ONLY) comparative design for the 3 target strategies:
  1. 20cm: T2 4-factor additive vs T2 filter + pure original sort vs T1 mild floor filter
  2. fangong: Base M4_PureTape_Integer Top3 vs M4 + T2 5-factor re-ranking (Tape17 & Union22)
  3. high_dragon: Base vs T1 Dual Mine-Clear vs + T2 M1 3d pioneer share sweet zone (4%, 22%] (bonus vs filter)

Zero 2025-2026 data is read or inspected here! Locks exact specification before blind OOS.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

T1_PARQ = SIM / "backtests_astock/rd_universal_theme_engine_20261203/_cache/trades_with_mutual_feed.parquet"
T2_TRUNC_PKL = SIM / "backtests_astock/rd_dynamic_theme_scorecards_20261203/_cache/pit_enriched_trunc2024.pkl"
RD38_PKL = SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl"
V11_CSV = SIM / "backtests_astock2/rd022_20cm_strategy_suite_20261124/v11_unified_redteam_attack/final_v11_all_scored_signals.csv"

CUTOFF = "2024-12-31"


def score_20cm_4f(df: pd.DataFrame) -> np.ndarray:
    fa = (df["m2_sw2_flash_avail"] == 1).to_numpy(bool)
    zt1 = df["m1_zt_1d"].to_numpy(float)
    et1 = df["m1_early_turn_1d"].to_numpy(float)
    hz = df["m2_sw2_heat_z60"].to_numpy(float)
    px5 = df["m2_sw2_ew_ret5"].to_numpy(float)
    op_avg = df["m4_t1_peer_open_avg"].to_numpy(float)

    s_et0 = np.where((zt1 >= 1) & (et1 == 0), 4.0, 0.0)
    s_zt0 = np.where(zt1 == 0, -4.0, 0.0)
    s_dead = np.where(fa & np.isfinite(hz) & np.isfinite(px5) & (hz >= 0.8) & (px5 <= 0.01), -5.0, 0.0)
    s_crash = np.where(np.isfinite(op_avg) & (op_avg < -0.02), -6.0, 0.0)
    return s_et0 + s_zt0 + s_dead + s_crash


def score_fangong_5f(df: pd.DataFrame) -> np.ndarray:
    fa = (df["m2_sw2_flash_avail"] == 1).to_numpy(bool)
    zt1 = df["m1_zt_1d"].to_numpy(float)
    byz = df["m1_big_yizi_1d"].to_numpy(float)
    nmp = df["m2_sw2_news_minus_px"].to_numpy(float)
    gap_ml = df["m3_best_ml_gap"].to_numpy(float)
    t0yz = df["m4_t0_yizi_cnt"].to_numpy(float)

    s_zt = np.where(zt1 >= 3, 2.0, np.where((zt1 == 1) | (zt1 == 2), -2.0, 0.0))
    s_byz = np.where(byz >= 1, -3.0, 0.0)
    s_nmp = np.where(fa & np.isfinite(nmp) & (nmp >= 0.30), 2.0, 0.0)
    s_old = np.where(gap_ml > 90, -2.0, 0.0)
    s_t0yz = np.where(t0yz >= 1, -2.0, 0.0)
    return s_zt + s_byz + s_nmp + s_old + s_t0yz


def calc_quick_metrics(df: pd.DataFrame, ret_col: str, c3_map: dict[str, float]) -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "plr": 0.0, "s1_mult": 1.0, "ew_mult": 1.0, "mdd": 0.0}
    r = df[ret_col].to_numpy(float)
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
    day_r = df.groupby("buy_date", sort=True)[ret_col].mean().to_numpy(float)
    ew_mult = float(np.prod(1.0 + day_r))
    cv = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0
    mult = float(np.prod(1.0 + r))
    dts = sorted(c3_map.keys())
    lo, hi = str(df["buy_date"].min()), str(df["exit_date"].max())
    c3_m = float(np.prod(1.0 + np.array([c3_map[d] for d in dts if lo <= d <= hi]))) if dts else 1.0
    return {
        "n": int(len(df)),
        "wr": round(float((r > 0).mean() * 100.0), 2),
        "mean": round(float(r.mean() * 100.0), 2),
        "med": round(float(np.median(r) * 100.0), 2),
        "plr": round(plr, 2),
        "mult": round(mult, 3),
        "ew_mult": round(ew_mult, 3),
        "mdd": round(mdd, 2),
        "ex_c3_pp": round((mult - c3_m) * 100.0, 1),
    }


def sim_1slot(df: pd.DataFrame, rank_col: str, tie_col: str = "c6") -> pd.DataFrame:
    if df.empty:
        return df.copy()
    srt = df.sort_values(["buy_date", rank_col, tie_col], ascending=[True, False, True], kind="mergesort")
    kept, last_ex = [], ""
    for bdt, grp in srt.groupby("buy_date", sort=True):
        if last_ex and bdt <= last_ex:
            continue
        row = grp.iloc[0]
        kept.append(row)
        last_ex = str(row["exit_date"])[:10]
    return pd.DataFrame(kept).reset_index(drop=True)


def main() -> None:
    tr = pickle.load(open(T2_TRUNC_PKL, "rb"))
    c3_map = dict(zip(tr["bench"]["date"], tr["bench"]["csi300_ret"]))
    t1_all = pd.read_parquet(T1_PARQ)
    t1_is = t1_all[t1_all["buy_date"] <= CUTOFF].copy()
    rd38 = pickle.load(open(RD38_PKL, "rb"))

    report: dict[str, Any] = {}

    # =========================================================================
    # 1. 20cm IS-LOCKED ABLATION (<= 2024-12-31)
    # =========================================================================
    print("=== 1. 20cm STRICTLY IS (<= 2024-12-31) COMPARISON ===")
    d20 = tr["pools"]["20cm"].copy()
    d20["c6"] = d20["c6"].astype(str).str.zfill(6)
    d20 = d20[d20["exit_date"] <= CUTOFF].copy().reset_index(drop=True)
    # Attach stack_c50_avg & uts_20cm strictly <= CUTOFF
    d20_rd = rd38["pools_ext"]["20cm"].copy()
    d20_rd["c6"] = d20_rd["code"].astype(str).str.zfill(6)
    d20_rd["stack_c50"] = rd38["sc20_aligned"]["stack_c50_avg"]
    d20_rd = d20_rd[d20_rd["buy_date"] <= CUTOFF][["buy_date", "c6", "stack_c50", "orig_score"]].copy()
    d20 = d20.merge(d20_rd, on=["buy_date", "c6"], how="left")

    # Attach T1 uts_20cm
    t1_20 = t1_is[t1_is["pool"] == "20cm_v11"][[
        "buy_date", "code6", "us_overnight_ret", "a2_us_s4_1d", "a2_us_s4_20d",
        "lifecycle_stage", "news_regime_m1", "a2_sw2_inst_lead3_t1", "a2_sw2_heat_z60_t1",
        "a2_kpl_in20_r20", "a2_kpl_in20_nliq", "a2_tox_30d", "fine_ml_match",
        "fine_ml2_match", "coarse_only_pseudo", "stk_24h_denial", "us_sector",
        "cs_same_theme_20cm_zt_t1", "cs_in_fangong_5d",
    ]].rename(columns={"code6": "c6"})
    d20 = d20.merge(t1_20, on=["buy_date", "c6"], how="left")
    d20["delta_4f"] = score_20cm_4f(d20)
    d20["sc_v11"] = d20["score"].astype(float)
    d20["sc_v11_new"] = d20["sc_v11"] + d20["delta_4f"]
    d20["sc_v23"] = np.where(d20["buy_date"] < "2023-01-03", np.where(d20["orig_score"] >= 82.0, d20["orig_score"], -999.0), d20["stack_c50"])
    d20["sc_v23_new"] = d20["sc_v23"] + d20["delta_4f"]
    d20["rk_amt"] = d20["sc_v11"] + 1e-12 * d20["amount"].astype(float)
    d20["rk_amt_new"] = d20["sc_v11_new"] + 1e-12 * d20["amount"].astype(float)

    # Multi-stock day dates in v11>=80 IS
    s80_is = d20[d20["sc_v11"] >= 80.0].copy()
    multi_is_dts = set(s80_is.groupby("buy_date").filter(lambda g: len(g) > 1)["buy_date"].unique())

    variants_20 = []
    # Base v11 >= 80
    for nm, filt, rk_col in [
        ("V11>=80_Base", d20["sc_v11"] >= 80.0, "rk_amt"),
        ("V11>=80_T2_Additive_SortNew", d20["sc_v11_new"] >= 80.0, "rk_amt_new"),
        ("V11>=80_T2_Filter_PureSort", d20["sc_v11_new"] >= 80.0, "rk_amt"),
        ("V11>=80_T1_MildFloor_PureSort", (d20["sc_v11"] >= 80.0) & (d20["delta_4f"] >= -6.0), "rk_amt"),
        ("V11>=80_T2_NoDeadCrashOnly_PureSort", (d20["sc_v11"] >= 80.0) & (d20["delta_4f"] > -5.0), "rk_amt"),
        ("V23_Stack_Base", d20["sc_v23"] >= 80.0, "sc_v23"),
        ("V23_Stack_T2_Additive", d20["sc_v23_new"] >= 80.0, "sc_v23_new"),
        ("V23_Stack_T2_Filter_PureSort", d20["sc_v23_new"] >= 80.0, "sc_v23"),
    ]:
        sub = d20[filt].copy()
        s1 = sim_1slot(sub, rk_col, "c6")
        m_s1 = calc_quick_metrics(s1, "net_ret", c3_map)
        m_pool = calc_quick_metrics(sub, "net_ret", c3_map)
        # Multi-stock day subset (only for V11>=80 comparisons)
        m_sub = sub[sub["buy_date"].isin(multi_is_dts)]
        m_pick = m_sub.sort_values(["buy_date", rk_col, "c6"], ascending=[True, False, True]).groupby("buy_date", sort=True).head(1)
        mm = calc_quick_metrics(m_pick, "net_ret", c3_map)
        row = {
            "variant": nm, "pool_n": m_pool["n"], "ew_mult": m_pool["ew_mult"],
            "s1_n": m_s1["n"], "s1_wr": m_s1["wr"], "s1_mean": m_s1["mean"],
            "s1_plr": m_s1["plr"], "s1_mult": m_s1["mult"], "s1_mdd": m_s1["mdd"],
            "multi_is_n": mm["n"], "multi_is_wr": mm["wr"], "multi_is_mean": mm["mean"], "multi_is_mult": mm["mult"],
        }
        variants_20.append(row)
        print(f"  {nm:35s} | pool={row['pool_n']:3d} ew={row['ew_mult']:7.2f}x | S1 n={row['s1_n']:3d} wr={row['s1_wr']:5.1f}% mean={row['s1_mean']:+5.2f}% plr={row['s1_plr']:4.2f} mult={row['s1_mult']:7.2f}x mdd={row['s1_mdd']:4.1f}% | MultiIS n={row['multi_is_n']:2d} wr={row['multi_is_wr']:5.1f}% mult={row['multi_is_mult']:6.2f}x")
    report["20cm_is"] = variants_20

    # =========================================================================
    # 2. FANGONG IS-LOCKED ABLATION (<= 2024-12-31)
    # =========================================================================
    print("\n=== 2. FANGONG STRICTLY IS (<= 2024-12-31) COMPARISON ===")
    fg = tr["pools"]["fangong"].copy()
    fg = fg[fg["exit_date_h5"] <= CUTOFF].copy().reset_index(drop=True)
    fg["delta_5f"] = score_fangong_5f(fg)
    fg["sc_base"] = fg["M4_PureTape_Integer"].astype(float)
    fg["sc_new"] = fg["sc_base"] + fg["delta_5f"]

    fg_rows = []
    for c_nm, mask in [("Tape17", fg["in_tape17"]), ("Union22", fg["in_union22"])]:
        sub_fg = fg[mask].copy()
        for v_nm, rk in [("Base_M4", "sc_base"), ("New_M4_Plus_5F", "sc_new")]:
            srt = sub_fg.sort_values(["t0_date", rk, "ticker"], ascending=[True, False, True], kind="mergesort")
            top3 = srt.groupby("t0_date", sort=True).head(3)
            waves = top3.groupby("t0_date", sort=True).agg(
                buy_date=("buy_date", "min"),
                exit_date=("exit_date_h5", "max"),
                ret_h5=("ret_h5", "mean"),
            ).reset_index()
            mw = calc_quick_metrics(waves, "ret_h5", c3_map)
            fg_rows.append({"cohort": c_nm, "variant": v_nm, **mw})
            print(f"  {c_nm:8s} {v_nm:15s}: waves={mw['n']:2d} wr={mw['wr']:5.1f}% mean={mw['mean']:+5.2f}% med={mw['med']:+5.2f}% plr={mw['plr']:4.2f} mult={mw['mult']:5.3f}x mdd={mw['mdd']:4.1f}% exC3={mw['ex_c3_pp']:+6.1f}pp")
    report["fangong_is"] = fg_rows

    # =========================================================================
    # 3. HIGH DRAGON IS-LOCKED ABLATION (<= 2024-12-31)
    # =========================================================================
    print("\n=== 3. HIGH DRAGON STRICTLY IS (<= 2024-12-31) COMPARISON ===")
    # 3A: Official RD38 Pool (24 rows IS)
    dh = tr["pools"]["high"].copy()
    dh["c6"] = dh["c6"].astype(str).str.zfill(6)
    dh = dh[dh["exit_date"] <= CUTOFF].copy().reset_index(drop=True)
    t1_hi_p6 = t1_is[(t1_is["pool"] == "pool6") & (t1_is["strategy"] == "high")][
        ["buy_date", "code6", "lifecycle_stage", "us_overnight_ret", "a2_us_s4_1d"]
    ].drop_duplicates(["buy_date", "code6"]).rename(columns={"code6": "c6"})
    t1_hi_119 = t1_is[t1_is["pool"] == "high_v5_119"][
        ["buy_date", "code6", "lifecycle_stage", "us_overnight_ret", "a2_us_s4_1d", "score"]
    ].drop_duplicates(["buy_date", "code6"]).rename(columns={"code6": "c6"})
    dh = dh.merge(t1_hi_119[["buy_date", "c6", "lifecycle_stage", "us_overnight_ret", "a2_us_s4_1d"]], on=["buy_date", "c6"], how="left")
    # Fill any remaining from pool6
    dh["us_drop"] = (dh["us_overnight_ret"].fillna(0.0) < -0.03) | (dh["a2_us_s4_1d"].fillna(0.0) < -0.03)
    dh["is_early"] = (dh["lifecycle_stage"] == "Early_Launch_D1_D3")
    dh["dual_mine_ok"] = (~dh["us_drop"]) & (~dh["is_early"])
    dh["in_pion_sweet"] = (dh["m1_pion_sh_3d"] > 0.04) & (dh["m1_pion_sh_3d"] <= 0.22)
    dh["sc_v20"] = dh["v20_score"].astype(float)

    # Also build high_v5_119 IS from t2 high_sy_wide + t1_hi_119
    v5 = pd.read_pickle(SIM / "backtests_astock/sandbox_lab/high_dragon_scorecard_20261113/v5_enriched_119.pkl")
    v5["c6"] = v5["code"].astype(str).str.zfill(6)
    v5_is = v5[v5["buy_date"] <= CUTOFF].copy().reset_index(drop=True)
    # Match m1_pion_sh_3d from tr["pools"]["high_sy_wide"] or tr["pools"]["high"]
    dw = tr["pools"]["high_sy_wide"][["buy_date", "c6", "m1_pion_sh_3d"]].copy()
    dw["c6"] = dw["c6"].astype(str).str.zfill(6)
    pion_map = {}
    for src_df in (dw, dh):
        for r in src_df.itertuples(index=False):
            pion_map[(str(r.buy_date)[:10], str(r.c6))] = float(r.m1_pion_sh_3d)
    v5_is["m1_pion_sh_3d"] = [pion_map.get((str(r.buy_date)[:10], str(r.c6)), np.nan) for r in v5_is.itertuples(index=False)]
    v5_is = v5_is.merge(t1_hi_119[["buy_date", "c6", "lifecycle_stage", "us_overnight_ret", "a2_us_s4_1d"]], on=["buy_date", "c6"], how="left")
    v5_is["us_drop"] = (v5_is["us_overnight_ret"].fillna(0.0) < -0.03) | (v5_is["a2_us_s4_1d"].fillna(0.0) < -0.03)
    v5_is["is_early"] = (v5_is["lifecycle_stage"] == "Early_Launch_D1_D3")
    v5_is["dual_mine_ok"] = (~v5_is["us_drop"]) & (~v5_is["is_early"])
    v5_is["in_pion_sweet"] = (v5_is["m1_pion_sh_3d"] > 0.04) & (v5_is["m1_pion_sh_3d"] <= 0.22)
    v5_is["exit_date"] = v5_is["buy_date"]

    hi_rows = []
    # Official >=88 (n_is=18/19 in dh)
    for nm, sub in [
        ("Off_Base>=88", dh[dh["sc_v20"] >= 88.0]),
        ("Off_DualMine_Only", dh[(dh["sc_v20"] >= 88.0) & dh["dual_mine_ok"]]),
        ("Off_DualMine_Plus_M1Bonus(+5)", dh[dh["dual_mine_ok"] & ((dh["sc_v20"] + np.where(dh["in_pion_sweet"], 5.0, 0.0)) >= 88.0)]),
        ("Off_DualMine_Plus_M1Bonus5_Pen5", dh[dh["dual_mine_ok"] & ((dh["sc_v20"] + np.where(dh["in_pion_sweet"], 5.0, -5.0)) >= 88.0)]),
        ("Off_DualMine_Plus_M1SweetFilter", dh[(dh["sc_v20"] >= 88.0) & dh["dual_mine_ok"] & dh["in_pion_sweet"]]),
        ("V5_119_BaseAll", v5_is),
        ("V5_119_DualMine_Only", v5_is[v5_is["dual_mine_ok"]]),
        ("V5_119_DualMine_M1SweetFilter", v5_is[v5_is["dual_mine_ok"] & v5_is["in_pion_sweet"]]),
        ("V5_119_sc4>=88_Base", v5_is[v5_is["sc4"] >= 88]),
        ("V5_119_sc4>=88_DualMine", v5_is[(v5_is["sc4"] >= 88) & v5_is["dual_mine_ok"]]),
        ("V5_119_sc4>=88_DualMine_M1Bonus5", v5_is[v5_is["dual_mine_ok"] & ((v5_is["sc4"] + np.where(v5_is["in_pion_sweet"], 5.0, 0.0)) >= 88)]),
        ("V5_119_sc4>=88_DualMine_M1SweetFilter", v5_is[(v5_is["sc4"] >= 88) & v5_is["dual_mine_ok"] & v5_is["in_pion_sweet"]]),
    ]:
        rc = "net_ret_030" if "net_ret_030" in sub.columns else "ret_e2"
        mw = calc_quick_metrics(sub, rc, c3_map)
        hi_rows.append({"variant": nm, **mw})
        print(f"  {nm:38s}: n={mw['n']:2d} wr={mw['wr']:5.1f}% mean={mw['mean']:+5.2f}% med={mw['med']:+5.2f}% plr={mw['plr']:4.2f} mult={mw['mult']:5.3f}x mdd={mw['mdd']:4.1f}%")
    report["high_is"] = hi_rows

    with open(OUT_DIR / "step1_is_locked_design.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved -> {OUT_DIR / 'step1_is_locked_design.json'}")


if __name__ == "__main__":
    main()

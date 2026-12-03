#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_universal_score_and_pk.py — Module 5: Strictly IS-locked (<=2024-12-31)
Universal Theme Score (UTS_Core + Strategy Adapters) & Cross-Strategy PK across:
  #1: 20cm (floor veto + pure v11.score 57 multi-stock days & S1 PK + 76-79 Early+Fresh rescue)
  #2: fangong (17-wave deduplicated Top-3 basket re-ranking on w2 1687 & t0 4298)
  #3: high_dragon (p6 41, v5 119, yang 614 error-trade filtering & S1)
  Controls: 1to2, 2to3, 3to4, 4to5, pry, jiushi
"""
from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd

from eval_lib import build_csi_lookup, eval_all_windows, sim_s1_rotation, sim_top_k_per_wave
from theme_config import CACHE_DIR, OUT_DIR, PX_PKL, V11_20CM_CSV


def compute_uts_scores(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    f_ml = d["fine_ml_match"].to_numpy(float)
    f_ml2 = d["fine_ml2_match"].to_numpy(float)
    pseudo = d["coarse_only_pseudo"].to_numpy(float)
    stg = d["lifecycle_stage"].astype(str)
    is_early = (stg == "Early_Launch_D1_D3").to_numpy(float)
    is_climax = (stg == "Climax_Accel").to_numpy(float)
    is_restart = (stg == "Dormant_Restart_15_59d").to_numpy(float)
    is_orphan = (stg == "Orphan_OneDay_Niche").to_numpy(float)

    nreg = d["news_regime_m1"].astype(str)
    is_fresh = (nreg == "Fresh_Burst_7d").to_numpy(float)
    is_mid = (nreg == "Mid_Normal").to_numpy(float)
    is_stale = (nreg == "Stale_Rehash_7d").to_numpy(float)
    is_znews = (nreg == "Zero_News_Orphan").to_numpy(float)
    has_den = (d["stk_24h_denial"].to_numpy(float) >= 1).astype(float)

    k20_r20 = d["a2_kpl_in20_r20"].fillna(-9.0).to_numpy(float)
    k20_nliq = d["a2_kpl_in20_nliq"].fillna(0).to_numpy(float)
    k20_r5 = d["a2_kpl_in20_r5"].fillna(-9.0).to_numpy(float)
    k20_dd120 = d["a2_kpl_in20_dd120"].fillna(0.0).to_numpy(float)
    k20_2stg = ((k20_dd120 <= -0.20) & (k20_r5 > 0.0)).astype(float)

    us_1d = d["us_overnight_ret"].fillna(0.0).to_numpy(float)
    us_s4_1d = d["a2_us_s4_1d"].fillna(0.0).to_numpy(float)
    us_s4_20d = d["a2_us_s4_20d"].fillna(0.0).to_numpy(float)
    has_us = (d["us_sector"].astype(str) != "").to_numpy(float)

    sw2_inst = d["a2_sw2_inst_lead3_t1"].fillna(0.0).to_numpy(float)
    sw2_hz = d["a2_sw2_heat_z60_t1"].fillna(0.0).to_numpy(float)
    t30 = (d["a2_tox_30d"].to_numpy(float) >= 1).astype(float)
    t60 = (d["a2_tox_60d"].to_numpy(float) >= 1).astype(float)

    core = (
        50.0 + 10.0 * f_ml + 4.0 * f_ml2 - 10.0 * pseudo
        + 8.0 * is_early + 6.0 * is_restart - 8.0 * is_orphan
        + 8.0 * is_fresh + 4.0 * is_mid - 8.0 * is_stale - 6.0 * is_znews - 15.0 * has_den
        + 6.0 * (k20_r20 >= 0.05) + 4.0 * (k20_r20 >= 0.10) - 4.0 * (k20_nliq < 5)
        + 5.0 * (us_s4_20d > 0.05) + 2.0 * has_us
        - 12.0 * t30 - 6.0 * ((t30 == 0) & (t60 == 1))
    )
    d["uts_core"] = np.clip(core, 0.0, 100.0)

    sc_orig = d["score"].fillna(80.0).to_numpy(float)
    u20 = (
        core + 10.0 * (us_1d < -0.03) + 6.0 * (us_1d > 0.03)
        - 8.0 * (sw2_hz >= 1.5) + 6.0 * (sw2_hz < 0.0) - 4.0 * (sw2_inst > 0.0)
        + 6.0 * (k20_r20 >= 0.10) - 6.0 * (is_climax * (sc_orig < 80.0))
    )
    d["uts_20cm"] = np.clip(u20, 0.0, 100.0)

    ufg = (
        core + 8.0 * (sw2_inst > 0.0) - 6.0 * (sw2_hz >= 1.5)
        + 6.0 * (us_s4_20d > 0.05) + 4.0 * has_us
        + 4.0 * is_early + 4.0 * is_restart - 6.0 * is_orphan + 4.0 * k20_2stg
    )
    d["uts_fangong"] = np.clip(ufg, 0.0, 100.0)

    uhd = (
        core - 22.0 * ((us_1d < -0.03) | (us_s4_1d < -0.03))
        + 8.0 * ((us_1d > 0.03) | (us_s4_20d > 0.05))
        - 14.0 * is_early - 8.0 * is_znews
        + 8.0 * (sw2_hz >= 1.5) - 8.0 * (sw2_hz < 0.0)
        + 6.0 * (sw2_inst > 0.0) + 6.0 * (1.0 - t30)
    )
    d["uts_high"] = np.clip(uhd, 0.0, 100.0)
    return d


def run_pk() -> dict[str, Any]:
    df = pd.read_parquet(CACHE_DIR / "trades_full_unified.parquet")
    # Ensure strict deduplication on (pool, t0_date, buy_date, code6)
    df_fg = df[df["pool"] == "fangong_w2"].drop_duplicates(["t0_date", "code6"])
    df = pd.concat([df[df["pool"] != "fangong_w2"], df_fg], ignore_index=True)
    df = compute_uts_scores(df)
    df.to_parquet(CACHE_DIR / "trades_with_uts.parquet", index=False)

    with open(PX_PKL, "rb") as f:
        px = pickle.load(f)
    cal, c3, d2i, _ = build_csi_lookup(px)
    res: dict[str, Any] = {"exp1_20cm": {}, "exp2_fangong": {}, "exp3_high": {}, "exp4_controls": {}}

    # === EXP 1: 20cm ===
    v11 = df[df["pool"] == "20cm_v11"].copy()
    v11_amt = pd.read_csv(V11_20CM_CSV)
    amt_map = {(r.buy_date, str(r.c6).zfill(6)): float(r.amount) for r in v11_amt.itertuples(index=False)}
    v11["amt"] = [amt_map.get((r.buy_date, r.code6), 0.0) for r in v11.itertuples(index=False)]
    v11["rk_pure"] = v11["score"] + 1e-12 * v11["amt"]
    s80 = v11[v11["score"] >= 80].copy()
    multi_dts = set(s80.groupby("buy_date").filter(lambda g: len(g) > 1)["buy_date"].unique())

    for nm, sub in [
        ("Base_S80_All335", s80),
        ("S80_UTSCore>=45", s80[s80["uts_core"] >= 45]),
        ("S80_UTS20>=45", s80[s80["uts_20cm"] >= 45]),
        ("S80_UTS20>=50", s80[s80["uts_20cm"] >= 50]),
        ("S80_UTS20>=55", s80[s80["uts_20cm"] >= 55]),
    ]:
        res["exp1_20cm"][nm] = eval_all_windows(sub, cal, c3, d2i)

    # Floor veto BEFORE pure v11.score ranking + blend comparison
    for cut in (0, 45, 50, 55):
        sub = s80[s80["uts_20cm"] >= cut]
        m_t1 = sub[sub["buy_date"].isin(multi_dts)].sort_values(["buy_date", "rk_pure"], ascending=[True, False]).groupby("buy_date", sort=True).head(1)
        a_t1 = sub.sort_values(["buy_date", "rk_pure"], ascending=[True, False]).groupby("buy_date", sort=True).head(1)
        s1 = sim_s1_rotation(sub, "rk_pure")
        res["exp1_20cm"][f"Multi57_Pure_cut{cut}"] = eval_all_windows(m_t1, cal, c3, d2i)
        res["exp1_20cm"][f"All257_Pure_cut{cut}"] = eval_all_windows(a_t1, cal, c3, d2i)
        res["exp1_20cm"][f"S1_Pure_cut{cut}"] = eval_all_windows(s1, cal, c3, d2i)

    s80_b = s80.copy()
    s80_b["rk_blend"] = s80_b["score"] + 0.15 * s80_b["uts_20cm"] + 1e-12 * s80_b["amt"]
    res["exp1_20cm"]["Multi57_Blend015_UTS20"] = eval_all_windows(s80_b[s80_b["buy_date"].isin(multi_dts)].sort_values(["buy_date", "rk_blend"], ascending=[True, False]).groupby("buy_date").head(1), cal, c3, d2i)

    b76 = v11[(v11["score"] >= 76) & (v11["score"] < 80)].copy()
    b76_efc = b76[(b76["lifecycle_stage"] == "Early_Launch_D1_D3") & (b76["news_regime_m1"] == "Fresh_Burst_7d") & (b76["a2_tox_30d"] == 0)]
    res["exp1_20cm"]["B76_79_Base"] = eval_all_windows(b76, cal, c3, d2i)
    res["exp1_20cm"]["B76_79_EarlyFreshClean"] = eval_all_windows(b76_efc, cal, c3, d2i)
    res["exp1_20cm"]["S80cut55_Plus_B76_EFC_S1"] = eval_all_windows(sim_s1_rotation(pd.concat([s80[s80["uts_20cm"] >= 55], b76_efc]), "rk_pure"), cal, c3, d2i)

    # === EXP 2: Fangong 17 waves Top-3 EW Basket (deduped 1687 & t0 4298) ===
    fg_w2 = df[df["pool"] == "fangong_w2"].copy()
    fg_t0 = df[df["pool"] == "fangong_t0_20cm"].copy()
    fg_w2["rk_m4"] = fg_w2["score"]
    fg_w2["rk_m4_core025"] = fg_w2["score"] + 0.25 * (fg_w2["uts_core"] - 50.0)
    fg_w2["rk_m4_fg025"] = fg_w2["score"] + 0.25 * (fg_w2["uts_fangong"] - 50.0)
    fg_w2["rk_m4_fg040"] = fg_w2["score"] + 0.40 * (fg_w2["uts_fangong"] - 50.0)
    fg_w2["rk_pure_fg"] = fg_w2["uts_fangong"] + 1e-4 * fg_w2["score"]
    for nm, sub_df, rc in [
        ("W2_Base_M4_Top3", fg_w2, "rk_m4"),
        ("W2_M4_Core025_Top3", fg_w2, "rk_m4_core025"),
        ("W2_M4_FG025_Top3", fg_w2, "rk_m4_fg025"),
        ("W2_M4_FG040_Top3", fg_w2, "rk_m4_fg040"),
        ("W2_Pure_UTSFG_Top3", fg_w2, "rk_pure_fg"),
        ("W2_VetoDenial_FG040_Top3", fg_w2[fg_w2["stk_24h_denial"] == 0], "rk_m4_fg040"),
    ]:
        res["exp2_fangong"][nm] = eval_all_windows(sim_top_k_per_wave(sub_df, "t0_date", rc, 3), cal, c3, d2i)

    fg_t0["rk_r1"] = fg_t0["score"]
    fg_t0["rk_fg"] = fg_t0["uts_fangong"] + 0.05 * fg_t0["score"]
    res["exp2_fangong"]["T0Full_Base_R1_Top3"] = eval_all_windows(sim_top_k_per_wave(fg_t0, "t0_date", "rk_r1", 3), cal, c3, d2i)
    res["exp2_fangong"]["T0Full_UTSFG_Top3"] = eval_all_windows(sim_top_k_per_wave(fg_t0, "t0_date", "rk_fg", 3), cal, c3, d2i)

    # === EXP 3: High Dragon ===
    p6 = df[df["pool"] == "pool6"].copy()
    h41 = p6[p6["strategy"] == "high"].copy()
    h119 = df[df["pool"] == "high_v5_119"].copy()
    hy = df[(df["pool"] == "high_cand_all") & (df["d1_yang"] == 1)].copy()
    for nm, sub in [
        ("H41_Base", h41),
        ("H41_UTSCore>=45", h41[h41["uts_core"] >= 45]),
        ("H41_UTSHigh>=45", h41[h41["uts_high"] >= 45]),
        ("H41_UTSHigh>=50", h41[h41["uts_high"] >= 50]),
        ("H41_NoUSDrop_NotEarly", h41[(h41["us_overnight_ret"].fillna(0) >= -0.03) & (h41["a2_us_s4_1d"].fillna(0) >= -0.03) & (h41["lifecycle_stage"] != "Early_Launch_D1_D3")]),
        ("H119_Base", h119),
        ("H119_UTSHigh>=50", h119[h119["uts_high"] >= 50]),
        ("H119_UTSHigh>=55", h119[h119["uts_high"] >= 55]),
        ("HYang_Base", hy),
        ("HYang_UTSHigh>=55", hy[hy["uts_high"] >= 55]),
        ("HYang_UTSHigh>=60", hy[hy["uts_high"] >= 60]),
    ]:
        res["exp3_high"][nm] = eval_all_windows(sub, cal, c3, d2i)

    # === EXP 4: V23 Controls ===
    for st, sdf in [
        ("1to2", p6[p6["strategy"] == "1to2"]),
        ("2to3", p6[p6["strategy"] == "2to3"]),
        ("3to4", p6[p6["strategy"] == "3to4"]),
        ("4to5", df[df["pool"] == "ep45"]),
        ("pry", p6[p6["strategy"] == "pry"]),
        ("jiushi", df[df["pool"] == "fangong"]),
    ]:
        res["exp4_controls"][f"{st}_Base"] = eval_all_windows(sdf, cal, c3, d2i)
        res["exp4_controls"][f"{st}_UTSCore>=45"] = eval_all_windows(sdf[sdf["uts_core"] >= 45], cal, c3, d2i)

    with open(OUT_DIR / "module5_pk_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"Saved clean Module 5 PK results -> {OUT_DIR / 'module5_pk_results.json'}")
    return res


if __name__ == "__main__":
    run_pk()

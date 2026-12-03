#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r6_regime_and_val2.py — Rounds 5 (Final |r|<=0.55 Lock), 6 (Regime/Switch + Exit/Tiebreak Optimization in IS),
7 (S1/S2 & Tiebreak), and VAL Checkpoint 2 (2024-01-01..2025-06-30 ex924).
STRICT LOCK: VAULT (>= 2025-07-01) PHYSICALLY EXCLUDED!
Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, WORK_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, VAL_PERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"

# Strictly pruned |r| <= 0.55 orthogonal conditional vector set (verified in IS)
CAND_ORTHO_POOL = [
    "d1_pk_tot_open_cnt",
    "alt_fh_heat_20d_z",
    "d6_rzyezb_pct",
    "v33_etf22_amt_spike",
    "d3_org_in_eod",
    "d2_vol_shrink_slope",
    "d1_m_trend_monster",
    "v33_sw2_dd120",
    "vec_cs_alt_xq_surge_5v60",
    "vec_cs_d1_wave_gain",
    "d4_kpl_w1_plate_zt_t",
    "d2_lsh_t",
    "d2_amp_ratio",
    "v33_pos180",
    "cs_3to4_day_surf_yz",
    "cs_4to5_quant_sell",
    "rd51_hist_zt_lb_rate",
    "rd35_l1_smb_20d",
]


def prune_ortho_corr(df_is: pd.DataFrame, cols: list[str], max_r: float = 0.55) -> tuple[list[str], float]:
    corr = df_is[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).corr(method="spearman").to_numpy()
    kept_idx: list[int] = []
    for i in range(len(cols)):
        if not kept_idx:
            kept_idx.append(i)
            continue
        if float(np.max(np.abs(corr[i, kept_idx]))) <= max_r:
            kept_idx.append(i)
    kept = [cols[i] for i in kept_idx]
    sub_c = corr[np.ix_(kept_idx, kept_idx)].copy()
    np.fill_diagonal(sub_c, 0.0)
    return kept, float(np.nanmax(np.abs(sub_c)))


def fit_ridge_is_and_apply(df_is: pd.DataFrame, df_all: pd.DataFrame, feats: list[str], alpha: float = 250.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit Ridge strictly on IS (<=2023-12-31) with 3-fold OOF inside IS, and frozen-apply to VAL."""
    Xc_is = df_is[feats].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y12 = (1.0 + df_is["r4_TP12D5_ret"].to_numpy(float)) * 0.997 - 1.0
    y15 = (1.0 + df_is["r4_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    y_dual = 0.45 * np.clip(y12 * 10.0, -1.5, 2.0) + 0.35 * ((y12 > 0).astype(float) - 0.40) + 0.20 * np.clip(y15 * 10.0, -1.5, 2.0)
    yr_a = df_is["date"].str[:4].to_numpy()

    oof_is = np.zeros(len(df_is), dtype=np.float64)
    for vm in (yr_a <= "2021", yr_a == "2022", yr_a == "2023"):
        tm = ~vm
        mu = np.nanmean(Xc_is[tm], axis=0)
        sd = np.where(np.nanstd(Xc_is[tm], axis=0) > 1e-8, np.nanstd(Xc_is[tm], axis=0), 1.0)
        Xtr = np.clip(np.nan_to_num((Xc_is[tm] - mu) / sd, nan=0.0), -3.0, 3.0)
        Xva = np.clip(np.nan_to_num((Xc_is[vm] - mu) / sd, nan=0.0), -3.0, 3.0)
        yt = np.nan_to_num(y_dual[tm] - np.nanmean(y_dual[tm]), nan=0.0)
        beta = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ yt)
        oof_is[vm] = Xva @ beta

    mu_all = np.nanmean(Xc_is, axis=0)
    sd_all = np.where(np.nanstd(Xc_is, axis=0) > 1e-8, np.nanstd(Xc_is, axis=0), 1.0)
    X_az = np.clip(np.nan_to_num((Xc_is - mu_all) / sd_all, nan=0.0), -3.0, 3.0)
    beta_all = np.linalg.solve(X_az.T @ X_az + alpha * np.eye(X_az.shape[1]), X_az.T @ np.nan_to_num(y_dual - np.nanmean(y_dual), nan=0.0))

    med_oof = float(np.median(oof_is))
    sd_oof = float(np.std(oof_is))

    # Apply frozen IS weights to all locked rows (use OOF inside IS, frozen beta_all on VAL!)
    Xc_all = df_all[feats].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    X_all_z = np.clip(np.nan_to_num((Xc_all - mu_all) / sd_all, nan=0.0), -3.0, 3.0)
    raw_all = X_all_z @ beta_all
    is_mask = df_all["date"].to_numpy(dtype=str) <= "2023-12-31"
    # Match exact OOF values on IS W2>=75 rows, and frozen beta_all on VAL
    z_all = (raw_all - med_oof) / max(sd_oof, 1e-9)
    # Replace IS training rows with true 3-fold OOF z so IS numbers are 100% OOF honest!
    is_idx_map = {(r.date, r.code): oof_z for r, oof_z in zip(df_is[["date", "code"]].itertuples(index=False), (oof_is - med_oof) / max(sd_oof, 1e-9))}
    for i, r in enumerate(df_all[["date", "code"]].itertuples(index=False)):
        if is_mask[i] and (r.date, r.code) in is_idx_map:
            z_all[i] = is_idx_map[(r.date, r.code)]

    spec = {
        "features": feats,
        "mu": [round(float(x), 6) for x in mu_all],
        "sd": [round(float(x), 6) for x in sd_all],
        "beta": [round(float(x), 6) for x in beta_all],
        "med_oof": med_oof,
        "sd_oof": sd_oof,
        "alpha": alpha,
    }
    return z_all, spec


def main() -> None:
    t0 = time.time()
    df_all = pd.read_parquet(CACHE_DIR / "modern_candidates_600f.parquet")
    # HARD VAULT LOCK: physically exclude >= 2025-07-01!
    df_lock = df_all[df_all["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df_all
    assert df_lock["date"].max() <= "2025-06-30"

    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_lock["ti_hub"] = df_lock["date"].map(d["d2i"]).astype(np.int32)
    df_lock["j_hub"] = df_lock["code"].map(d["c2j"]).astype(np.int32)
    df_lock["buy_ti_hub"] = df_lock["ti_hub"]
    df_lock["days_listed_hub"] = d["days_listed"][df_lock["ti_hub"].to_numpy(), df_lock["j_hub"].to_numpy()]
    df_lock["sc_w2"], _ = compute_w2_14f_pro(df_lock)

    # Filter base liquid 10cm pool (W2 >= 75) to simulate exits cleanly for IS+VAL
    m75_all = (
        (df_lock["is_20"] == 0) & (df_lock["amt_t_yi"] >= 1.5) & (df_lock["days_listed_hub"] >= 180)
        & (df_lock["true_veto_eod"] == 0) & (df_lock["sc_w2"] >= 75)
    )
    sub = df_lock[m75_all].copy().reset_index(drop=True)

    # Simulate EOD exits on sub (IS+VAL)
    eod_specs = [
        ("eod_TP15D7", "X_TP_STALL_15_7", None),
        ("eod_TP12D5", "X_TP_STALL_12_5", None),
        ("eod_BE715D5", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.015, "stall_day": 5}),
        ("eod_SPL716D5", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.50, "be_floor": 1.005, "stall_day": 5}),
        ("eod_SPL818D5", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.18, "w1": 0.50, "be_floor": 1.01, "stall_day": 5}),
    ]
    sub = simulate_exits_batch(sh, sub, eod_specs, is_eod=True)
    # Rename columns for fit_ridge helper
    sub["r4_TP12D5_ret"] = sub["eod_TP12D5_ret"]
    sub["r4_TP15D7_ret"] = sub["eod_TP15D7_ret"]

    # Prune orthogonal conditional vectors strictly in IS (G16 subset)
    is_g16 = (sub["date"] <= "2023-12-31") & (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36)
    sub_is_g16 = sub[is_g16].copy().reset_index(drop=True)
    kept_feats, max_r = prune_ortho_corr(sub_is_g16, CAND_ORTHO_POOL, max_r=0.55)
    print(f"[Ortho Pruned |r|<=0.55] {len(kept_feats)} vectors, max |Spearman r| = {max_r:.4f}: {kept_feats}")

    ridge_z, spec = fit_ridge_is_and_apply(sub_is_g16, sub, kept_feats, alpha=250.0)
    sub["ridge_z"] = ridge_z
    sub["no_mine"] = ((sub["v33_clx_mine"] < 0.5) & (sub["alt_xq_crowd_trap"] < 0.5)).astype(np.int8)
    sub["sc_blend"] = np.clip(sub["sc_w2"] + 4.0 * np.clip(sub["ridge_z"], -2.0, 2.0), 0.0, 100.0)

    # Save frozen spec & R5 clean ledger
    (CACHE_DIR / "ortho16_ridge_spec_is.json").write_text(json.dumps({**spec, "max_abs_corr_is": round(max_r, 4)}, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- ROUND 6: Regime Switch Study inside IS ----------------
    print("\n=== ROUND 6: Regime & Crowding Switch Study in IS (W2>=85 & ridge_z>=-0.4, TP12D5) ===")
    base_is_m = (sub["date"] <= "2023-12-31") & (sub["sc_w2"] >= 85) & (sub["no_mine"] == 1) & (sub["ridge_z"] >= -0.4)
    regimes = [
        ("R0_NoSwitch", np.ones(len(sub), dtype=bool)),
        ("R1_G16_Base", (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36)),
        ("R2_G16_plus_ZB3<0.36", (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36) & (sub["d8_mkt_zb_3d_avg"] < 0.36)),
        ("R3_G16_plus_noRedFloor", (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36) & (sub["rd49_is_red_floor"] < 0.5)),
        ("R4_G16_plus_Runion<68", (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36) & (sub["rd49_r_union"] < 68.0)),
        ("R5_G16_plus_ZB3_Runion", (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36) & (sub["d8_mkt_zb_3d_avg"] < 0.36) & (sub["rd49_r_union"] < 68.0)),
    ]
    r6_rows = []
    for rname, rm in regimes:
        ev = eval_d15_modern(sub[base_is_m & rm], "eod_TP12D5_ret", "eod_TP12D5_ex", "sc_w2", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
        s1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        r6_rows.append({"regime": rname, **s1})
        print(f"  {rname:22s}: n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% mean={s1['mean_pct']:+5.2f}% med={s1['med_pct']:+5.2f}% mult={s1['mult']:5.2f}x mdd={s1['mdd_pct']:4.1f}%")

    # ---------------- ROUND 7: Same-Day Rank & S1 vs S2 in IS ----------------
    print("\n=== ROUND 7: Tiebreak & S1 vs S2 in IS (R1_G16_Base, TP12D5 & SPL818D5) ===")
    g16_m = (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36)
    m_is_cand = (sub["date"] <= "2023-12-31") & g16_m & (sub["sc_w2"] >= 85) & (sub["no_mine"] == 1) & (sub["ridge_z"] >= -0.4)
    for rk_col, tie_col, lbl in [
        ("sc_w2", "amt_t_yi", "rank=W2_tie=Amt"),
        ("sc_w2", "ridge_z", "rank=W2_tie=Ridge"),
        ("sc_blend", "amt_t_yi", "rank=Blend_tie=Amt"),
        ("ridge_z", "amt_t_yi", "rank=Ridge_tie=Amt"),
    ]:
        ev = eval_d15_modern(sub[m_is_cand], "eod_TP12D5_ret", "eod_TP12D5_ex", rk_col, d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,), tie_col=tie_col)
        c30 = ev["IS_20_23"]["costs"]["30bps"]
        print(f"  {lbl:20s} | S1: n={c30['s1']['n']:2d} wr={c30['s1']['wr_pct']:5.1f}% mean={c30['s1']['mean_pct']:+5.2f}% mult={c30['s1']['mult']:5.2f}x mdd={c30['s1']['mdd_pct']:4.1f}% | S2: mult={c30['s2']['mult']:5.2f}x wr={c30['s2']['wr_pct']:5.1f}%")

    # ---------------- VAL CHECKPOINT 2 (2024-01-01 .. 2025-06-30 ex924 & VAL_ALL) ----------------
    print("\n=== VAL CHECKPOINT 2: Frozen IS Specs Generalized to VAL (EOD + T+1 Open!) ===")
    # Also simulate T+1 Open on sub[sc_w2 >= 82 & can_t1o == 1 & true_veto_t1 == 0]
    sub_t1 = sub[(sub["sc_w2"] >= 82) & (sub["can_t1o"] == 1) & (sub["true_veto_t1"] == 0)].copy().reset_index(drop=True)
    sub_t1["buy_ti_hub"] = sub_t1["ti_hub"] + 1
    sub_t1 = simulate_exits_batch(
        sh, sub_t1,
        [
            ("t1_TP15D7", "X_TP_STALL_15_7", None),
            ("t1_TP12D5", "X_TP_STALL_12_5", None),
            ("t1_BE715D5", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.015, "stall_day": 5}),
            ("t1_SPL716D5", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.50, "be_floor": 1.005, "stall_day": 5}),
            ("t1_SPL818D5", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.18, "w1": 0.50, "be_floor": 1.01, "stall_day": 5}),
        ],
        is_eod=False,
    )

    eval_periods = {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "VAL_EX924": VAL_PERIODS["VAL_EX924"], "VAL_ALL": VAL_PERIODS["VAL_ALL"]}

    eod_candidates = [
        ("BASE_EOD_W2>=85_TP15D7", (sub["sc_w2"] >= 85) & g16_m, "eod_TP15D7", "sc_w2"),
        ("C1_EOD_W2>=85_r>-0.4_TP12D5", (sub["sc_w2"] >= 85) & g16_m & (sub["no_mine"] == 1) & (sub["ridge_z"] >= -0.4), "eod_TP12D5", "sc_w2"),
        ("C2_EOD_W2>=85_r>0.0_TP12D5", (sub["sc_w2"] >= 85) & g16_m & (sub["no_mine"] == 1) & (sub["ridge_z"] >= 0.0), "eod_TP12D5", "sc_w2"),
        ("C3_EOD_W2>=85_r>-0.4_SPL818", (sub["sc_w2"] >= 85) & g16_m & (sub["no_mine"] == 1) & (sub["ridge_z"] >= -0.4), "eod_SPL818D5", "sc_w2"),
        ("C4_EOD_W2>=85_r>0.0_SPL818", (sub["sc_w2"] >= 85) & g16_m & (sub["no_mine"] == 1) & (sub["ridge_z"] >= 0.0), "eod_SPL818D5", "sc_w2"),
        ("C5_EOD_W2>=83_r>0.3_TP12D5", (sub["sc_w2"] >= 83) & g16_m & (sub["no_mine"] == 1) & (sub["ridge_z"] >= 0.3), "eod_TP12D5", "sc_blend"),
        ("C6_EOD_W2>=83_r>0.3_SPL818", (sub["sc_w2"] >= 83) & g16_m & (sub["no_mine"] == 1) & (sub["ridge_z"] >= 0.3), "eod_SPL818D5", "sc_blend"),
        ("C7_EOD_W2>=85_r>-0.4_BE715", (sub["sc_w2"] >= 85) & g16_m & (sub["no_mine"] == 1) & (sub["ridge_z"] >= -0.4), "eod_BE715D5", "sc_w2"),
    ]
    val_summary = []
    for nm, m, ex_p, rk in eod_candidates:
        ev = eval_d15_modern(sub[m], f"{ex_p}_ret", f"{ex_p}_ex", rk, d["dates"], d["csi300_c"], eval_periods, costs_bps=(30,))
        is_s1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        vx_s1 = ev["VAL_EX924"]["costs"]["30bps"]["s1"]
        va_s1 = ev["VAL_ALL"]["costs"]["30bps"]["s1"]
        print(f"  {nm:30s} | IS: n={is_s1['n']:2d} wr={is_s1['wr_pct']:4.1f}% m={is_s1['mean_pct']:+4.2f}% md={is_s1['med_pct']:+5.2f}% {is_s1['mult']:5.2f}x | VALx: n={vx_s1['n']:2d} wr={vx_s1['wr_pct']:4.1f}% m={vx_s1['mean_pct']:+4.2f}% md={vx_s1['med_pct']:+5.2f}% {vx_s1['mult']:4.2f}x mdd={vx_s1['mdd_pct']:4.1f}%")
        val_summary.append({"name": nm, "is": is_s1, "val_ex924": vx_s1, "val_all": va_s1})

    g16_t1 = (sub_t1["d8_mkt_ew_ret_5d"] > -0.03) & (sub_t1["d8_mkt_zhaban_rate_t"] < 0.36)
    t1_candidates = [
        ("T1_BASE_W2>=85_TP15D7", (sub_t1["sc_w2"] >= 85) & g16_t1, "t1_TP15D7", "sc_w2"),
        ("T2_W2>=85_r>-0.4_TP12D5", (sub_t1["sc_w2"] >= 85) & g16_t1 & (sub_t1["no_mine"] == 1) & (sub_t1["ridge_z"] >= -0.4), "t1_TP12D5", "sc_w2"),
        ("T3_W2>=85_r>-0.4_SPL716", (sub_t1["sc_w2"] >= 85) & g16_t1 & (sub_t1["no_mine"] == 1) & (sub_t1["ridge_z"] >= -0.4), "t1_SPL716D5", "sc_w2"),
        ("T4_W2>=85_r>0.0_SPL716", (sub_t1["sc_w2"] >= 85) & g16_t1 & (sub_t1["no_mine"] == 1) & (sub_t1["ridge_z"] >= 0.0), "t1_SPL716D5", "sc_w2"),
        ("T5_W2>=85_r>0.0_BE715", (sub_t1["sc_w2"] >= 85) & g16_t1 & (sub_t1["no_mine"] == 1) & (sub_t1["ridge_z"] >= 0.0), "t1_BE715D5", "sc_w2"),
        ("T6_W2>=83_r>0.3_SPL716", (sub_t1["sc_w2"] >= 83) & g16_t1 & (sub_t1["no_mine"] == 1) & (sub_t1["ridge_z"] >= 0.3), "t1_SPL716D5", "sc_blend"),
        ("T7_W2>=83_r>0.3_TP12D5", (sub_t1["sc_w2"] >= 83) & g16_t1 & (sub_t1["no_mine"] == 1) & (sub_t1["ridge_z"] >= 0.3), "t1_TP12D5", "sc_blend"),
    ]
    for nm, m, ex_p, rk in t1_candidates:
        ev = eval_d15_modern(sub_t1[m], f"{ex_p}_ret", f"{ex_p}_ex", rk, d["dates"], d["csi300_c"], eval_periods, costs_bps=(30,))
        is_s1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
        vx_s1 = ev["VAL_EX924"]["costs"]["30bps"]["s1"]
        va_s1 = ev["VAL_ALL"]["costs"]["30bps"]["s1"]
        print(f"  {nm:30s} | IS: n={is_s1['n']:2d} wr={is_s1['wr_pct']:4.1f}% m={is_s1['mean_pct']:+4.2f}% md={is_s1['med_pct']:+5.2f}% {is_s1['mult']:5.2f}x | VALx: n={vx_s1['n']:2d} wr={vx_s1['wr_pct']:4.1f}% m={vx_s1['mean_pct']:+4.2f}% md={vx_s1['med_pct']:+5.2f}% {vx_s1['mult']:4.2f}x mdd={vx_s1['mdd_pct']:4.1f}%")
        val_summary.append({"name": nm, "is": is_s1, "val_ex924": vx_s1, "val_all": va_s1})

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] not in (5, 6)]
    ledger["rounds"].append({
        "round": 5, "name": "Orthogonal Vector Clustering (|r|<=0.55) & OOF Conditional Ridge Projection",
        "kept_ortho_vectors": kept_feats, "max_abs_corr_is": round(max_r, 4), "ridge_betas_is": spec["beta"],
    })
    ledger["rounds"].append({
        "round": 6, "name": "Regime Switch (IS) + VAL Checkpoint 2 (EOD vs T1O & High-WR Exits)",
        "regime_is": r6_rows, "val_cp2": val_summary,
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R6+VAL2 Done] Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

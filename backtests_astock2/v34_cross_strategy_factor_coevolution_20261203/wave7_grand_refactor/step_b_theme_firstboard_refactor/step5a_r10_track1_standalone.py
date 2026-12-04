#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5a_r10_track1_standalone.py — Single Blind R10 VAULT Unboxing for Track 1 Standalone & Slim Track 2 Export."""
from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from _w7b_common import ANCHORS, CACHE_DIR, FULL_START, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO, W7B_DIR, load_parquet_smart, rss_mb
from _w7b_metrics import compute_6bin_monotonicity, compute_metrics_slice
from _w7b_scorecard import compute_w7b_pillars
from _w7b_sim import precompute_swing_outcomes, run_single_slot_w7b

assert "yfinance" not in sys.modules, "D12 VIOLATION"

META_COLS = [
    "sig_ti", "sig_date", "t1_date", "t2_date", "t1_op_ret", "t2_op_ret", "code6", "ticker", "name",
    "mkt", "is_20cm", "best_sub_id", "kpl_best_plate", "pol_super_amp", "pol_macro_amp", "amt_yi",
    "t1_buyable_open", "t1_eod_ok", "t2_buyable_open", "ix_rel_lag_10d",
]


def main() -> None:
    locked = json.loads((W7B_DIR / "r9_locked_params.json").read_text(encoding="utf-8"))
    t1_cfg = locked["track1_standalone"]
    thr = float(t1_cfg["min_score"])
    ecfg = dict(t1_cfg["exit_cfg"])
    weights = dict(t1_cfg["weights"])

    pool_all = pd.concat([
        load_parquet_smart(CACHE_DIR / "pool_isval.parquet"),
        load_parquet_smart(CACHE_DIR / "pool_vault.parquet"),
    ], ignore_index=True)
    fwd_all = pd.concat([
        load_parquet_smart(CACHE_DIR / "fwd_isval.parquet"),
        load_parquet_smart(CACHE_DIR / "fwd_vault.parquet"),
    ], ignore_index=True)
    cal_df = pd.read_parquet(CACHE_DIR / "cal_full.parquet")

    sig_d = pool_all["sig_date"].astype(str).to_numpy()
    m_is = sig_d <= IS_HI
    m_val = (sig_d >= VAL_LO) & (sig_d <= VAL_HI)
    m_vlt = sig_d >= VLT_LO
    gate_all = np.ones(len(pool_all), dtype=bool)
    gate_10 = pool_all["is_20cm"].to_numpy(int) == 0
    gate_20 = pool_all["is_20cm"].to_numpy(int) == 1

    # 1. Track 1 Frozen Standalone Evaluation (MODE_B POL_AMP_HOLD 5/10)
    sc_b = compute_w7b_pillars(pool_all, "MODE_B", use_policy=True, weights=weights)
    sc_b_np = compute_w7b_pillars(pool_all, "MODE_B", use_policy=False, weights=weights)
    pool_all["sc_w7b"] = sc_b["sc_w7b"].to_numpy()
    pool_all["tie_w7b"] = sc_b["tie_w7b"].to_numpy()
    pool_all["sc_nopol"] = sc_b_np["sc_w7b"].to_numpy()

    out_pah = precompute_swing_outcomes(pool_all, fwd_all, "MODE_B", ecfg)
    out_fix5 = precompute_swing_outcomes(pool_all, fwd_all, "MODE_B", {"mode": "FIXED", "h": 5, "ext_zt": True})

    r30 = run_single_slot_w7b(pool_all, fwd_all, out_pah, cal_df, "sc_w7b", thr, "tie_w7b", gate_all, IS_LO, VLT_HI, 30.0)
    r50 = run_single_slot_w7b(pool_all, fwd_all, out_pah, cal_df, "sc_w7b", thr, "tie_w7b", gate_all, IS_LO, VLT_HI, 50.0)
    r120 = run_single_slot_w7b(pool_all, fwd_all, out_pah, cal_df, "sc_w7b", thr, "tie_w7b", gate_all, IS_LO, VLT_HI, 120.0)
    r_vlt_rst = run_single_slot_w7b(pool_all, fwd_all, out_pah, cal_df, "sc_w7b", thr, "tie_w7b", gate_all, VLT_LO, VLT_HI, 30.0)
    r_vlt_rst_120 = run_single_slot_w7b(pool_all, fwd_all, out_pah, cal_df, "sc_w7b", thr, "tie_w7b", gate_all, VLT_LO, VLT_HI, 120.0)

    r10 = run_single_slot_w7b(pool_all, fwd_all, out_pah, cal_df, "sc_w7b", thr, "tie_w7b", gate_10, IS_LO, VLT_HI, 30.0)
    r20 = run_single_slot_w7b(pool_all, fwd_all, out_pah, cal_df, "sc_w7b", thr, "tie_w7b", gate_20, IS_LO, VLT_HI, 30.0)

    # Policy Ablation Full 2021-2026
    r_nopol = run_single_slot_w7b(pool_all, fwd_all, out_fix5, cal_df, "sc_nopol", 62.0, "tie_w7b", gate_all, IS_LO, VLT_HI, 30.0)
    r_polsc = run_single_slot_w7b(pool_all, fwd_all, out_fix5, cal_df, "sc_w7b", thr, "tie_w7b", gate_all, IS_LO, VLT_HI, 30.0)

    # 6 Independent 2025 Reset Anchors
    anchors_t1 = {}
    for ad in ANCHORS:
        ra = run_single_slot_w7b(pool_all, fwd_all, out_pah, cal_df, "sc_w7b", thr, "tie_w7b", gate_all, ad, VLT_HI, 30.0)
        anchors_t1[ad] = compute_metrics_slice(ra, ad, VLT_HI)

    # 15-cell Perturbation Grid (w_pol in {0.8, 1.0, 1.2} x off in {-2..+2})
    grid15 = []
    for wp in (0.8, 1.0, 1.2):
        scp = compute_w7b_pillars(pool_all, "MODE_B", True, {**weights, "w_pol": wp})
        pool_all["sc_tmp"] = scp["sc_w7b"].to_numpy()
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            rg = run_single_slot_w7b(pool_all, fwd_all, out_pah, cal_df, "sc_tmp", thr + off, "tie_w7b", gate_all, IS_LO, VLT_HI, 30.0)
            rg_v = run_single_slot_w7b(pool_all, fwd_all, out_pah, cal_df, "sc_tmp", thr + off, "tie_w7b", gate_all, VLT_LO, VLT_HI, 30.0)
            mg = compute_metrics_slice(rg, IS_LO, VLT_HI)
            grid15.append({
                "w_pol": wp, "off": off, "full": mg["mult"], "ex3": mg["ex3_mult"], "mdd": mg["mdd_pct"],
                "is": compute_metrics_slice(rg, IS_LO, IS_HI)["mult"],
                "val_ex924": compute_metrics_slice(rg, VAL_LO, VAL_HI, exclude_924=True)["mult"],
                "vault_cont": compute_metrics_slice(rg, VLT_LO, VLT_HI)["mult"],
                "vault_reset": compute_metrics_slice(rg_v, VLT_LO, VLT_HI)["mult"],
            })

    ok_b = out_pah["ok"].to_numpy(bool)
    g_b = out_pah["g_ret"].to_numpy(float)
    mono = {
        "is": compute_6bin_monotonicity(pool_all.loc[m_is & ok_b, "sc_w7b"].to_numpy(), g_b[m_is & ok_b]),
        "val_ex924": compute_6bin_monotonicity(pool_all.loc[m_val & ok_b, "sc_w7b"].to_numpy(), g_b[m_val & ok_b]),
        "vault": compute_6bin_monotonicity(pool_all.loc[m_vlt & ok_b, "sc_w7b"].to_numpy(), g_b[m_vlt & ok_b]),
    }

    tr_best = r30["trades"].copy()
    tr_best.to_csv(W7B_DIR / "trades_standalone_best.csv", index=False)

    t1_res = {
        "config": t1_cfg,
        "full_30bps": compute_metrics_slice(r30, IS_LO, VLT_HI),
        "full_50bps": compute_metrics_slice(r50, IS_LO, VLT_HI),
        "full_120bps": compute_metrics_slice(r120, IS_LO, VLT_HI),
        "slices": {
            "IS": compute_metrics_slice(r30, IS_LO, IS_HI),
            "VAL_EX924": compute_metrics_slice(r30, VAL_LO, VAL_HI, exclude_924=True),
            "VAL_FULL": compute_metrics_slice(r30, VAL_LO, VAL_HI),
            "VAULT_cont": compute_metrics_slice(r30, VLT_LO, VLT_HI),
            "VAULT_reset": compute_metrics_slice(r_vlt_rst, VLT_LO, VLT_HI),
            "VAULT_reset_120bps": compute_metrics_slice(r_vlt_rst_120, VLT_LO, VLT_HI),
        },
        "board_slices": {
            "10cm_full": compute_metrics_slice(r10, IS_LO, VLT_HI),
            "10cm_vault": compute_metrics_slice(r10, VLT_LO, VLT_HI),
            "20cm_full": compute_metrics_slice(r20, IS_LO, VLT_HI),
            "20cm_vault": compute_metrics_slice(r20, VLT_LO, VLT_HI),
        },
        "yearly": {str(y): compute_metrics_slice(r30, f"{y}-01-01", f"{y}-12-31") for y in range(2021, 2027)},
        "policy_ablation_full": {
            "NoPol_FIX5": compute_metrics_slice(r_nopol, IS_LO, VLT_HI),
            "PolScoreOnly_FIX5": compute_metrics_slice(r_polsc, IS_LO, VLT_HI),
            "PolSuperAmp_PAH5_10": compute_metrics_slice(r30, IS_LO, VLT_HI),
        },
        "anchors": anchors_t1,
        "grid15_med": round(float(np.median([g["full"] for g in grid15])), 4),
        "grid15_min": round(min(g["full"] for g in grid15), 4),
        "grid15_max": round(max(g["full"] for g in grid15), 4),
        "grid15_vlt_med": round(float(np.median([g["vault_reset"] for g in grid15])), 4),
        "grid15_vlt_min": round(min(g["vault_reset"] for g in grid15), 4),
        "grid15": grid15,
        "monotonicity": mono,
        "rss_mb": rss_mb(),
    }
    (W7B_DIR / "r10_track1_results.json").write_text(json.dumps(t1_res, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Export slim Track 2 dataset (ONLY candidate rows sc >= 66.0) so step5b uses minimal RSS!
    slim = pool_all[META_COLS].copy()
    for wl_tag, wl in [("L00", 0.0), ("L06", 0.6)]:
        for wp_tag, wp in [("08", 0.8), ("10", 1.0), ("12", 1.2)]:
            sca = compute_w7b_pillars(pool_all, "MODE_A", True, {"w_lhb": wl, "w_core": 0.0, "w_pol": wp})
            slim[f"scA_{wl_tag}_{wp_tag}"] = sca["sc_w7b"].to_numpy()
            slim[f"tieA_{wl_tag}_{wp_tag}"] = sca["tie_w7b"].to_numpy()
    out_a1 = precompute_swing_outcomes(pool_all, fwd_all, "MODE_A", {"mode": "FIXED", "h": 1, "ext_zt": True})
    keep = out_a1["ok"].to_numpy(bool) & ((slim["scA_L06_12"] >= 65.5) | (slim["scA_L00_12"] >= 65.5) | (slim["scA_L06_08"] >= 65.5))
    slim_sub = slim.loc[keep].reset_index(drop=True)
    out_sub = out_a1.loc[keep].reset_index(drop=True)
    slim_sub.to_parquet(CACHE_DIR / "w7b_t2_slim.parquet", index=False)
    out_sub.to_parquet(CACHE_DIR / "w7b_t2_out.parquet", index=False)

    f30 = t1_res["full_30bps"]
    vlt = t1_res["slices"]["VAULT_cont"]
    vrst = t1_res["slices"]["VAULT_reset"]
    print(f"[TRACK 1 R10] Full={f30['mult']:.2f}x (ex3={f30['ex3_mult']:.2f}x, 120bps={t1_res['full_120bps']['mult']:.2f}x, mdd={f30['mdd_pct']}%, n={f30['n']}, wr={f30['wr_pct']}%) | IS={t1_res['slices']['IS']['mult']:.2f}x VALex924={t1_res['slices']['VAL_EX924']['mult']:.2f}x VAULT_cont={vlt['mult']:.2f}x VAULT_rst={vrst['mult']:.2f}x", flush=True)
    print(f"[TRACK 1 R10] 10cm={t1_res['board_slices']['10cm_full']['mult']:.2f}x 20cm={t1_res['board_slices']['20cm_full']['mult']:.2f}x | 15grid med={t1_res['grid15_med']:.2f}x min={t1_res['grid15_min']:.2f}x | NoPol={t1_res['policy_ablation_full']['NoPol_FIX5']['mult']:.2f}x PolSc={t1_res['policy_ablation_full']['PolScoreOnly_FIX5']['mult']:.2f}x | SlimT2={len(slim_sub)} rows RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()

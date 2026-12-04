#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_freeze_l42_iv.py — Freeze L4.2 exit architectures strictly on IS + VAL_EX924 (<= 2025-06-30, ZERO VAULT)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L42 = Path(__file__).resolve().parent
sys.path.insert(0, str(L42))

from l42_common import (  # noqa: E402
    B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, EX_C6, IS_HI, IS_LO, L42_CACHE,
    VAL_HI, VAL_LO, build_exit_ctx, compute_cscv_pbo, load_l41_fwd,
    load_l41_pool, load_px_hub, prepare_l41_extras, prepare_w10_features,
    score_l41_scheme, slice_d15_metrics,
)
from l42_sim_engine import (  # noqa: E402
    build_l41_queue, eval_l42_paired_diff, prepare_ext_siphon, prepare_px_tech, run_l42_sim,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"

FROZEN_EXITS: dict[str, dict[str, Any]] = {
    "E0": {
        "label": "E0: L4.1 Baseline (Fixed Clocks + ThickTrail)",
        "cfg": {"mode": "e0", **EX_C6},
    },
    "E1": {
        "label": "E1: Pure_Trend_Ride (MA10 2d, pk>=8%)",
        "cfg": {"mode": "e1_ma", "ma_key": "ma10", "confirm_days": 2, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60},
    },
    "E2": {
        "label": "E2: Divergence_Continuation (ShrinkDip Hold + Vol/2d Break)",
        "cfg": {"mode": "e2_div", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "early_days": 5, "early_max_ret": -0.05, "sharp_r1": -0.05, "vol_mult": 1.0, "confirm_days": 2, "max_hold": 60},
    },
    "E3": {
        "label": "E3: Profit_Tiered_MA (8-25% MA10_2d / >=25% MA5)",
        "cfg": {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "tier2_pk": 0.25, "tier2_dd": 0.05, "confirm_days": 2, "max_hold": 60},
    },
    "E3b": {
        "label": "E3b: HighBar_TailRide (cr>=25% at H_base -> MA5)",
        "cfg": {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.25, "launch_by_pk": False, "flat_cr": 0.25, "tier2_pk": 0.25, "tier2_dd": 0.05, "confirm_days": 1, "max_hold": 45},
    },
    "E4": {
        "label": "E4: Sector_Breath_Trend (SW2>MA10->MA10_2d / Weak->MA5)",
        "cfg": {"mode": "e4_sector", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "confirm_days": 2, "max_hold": 60},
    },
    "ES": {
        "label": "E_SuddenCrash (Zero-MA, r1<=-8.5% or r2<=-12%)",
        "cfg": {"mode": "buwen_crash", "crash_r1": -0.085, "crash_r2": -0.12, "crash_min_age": 1, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60},
    },
    "EM": {
        "label": "E_NewMainline (Zero-MA, Ext SW2 t4>=80 & Gap>=50)",
        "cfg": {"mode": "buwen_mainline", "ext_t4_thr": 80.0, "t4_gap": 50.0, "own_fade_t4": 25.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.05, "max_hold": 60},
    },
    "ED": {
        "label": "E_Buwen_DualBreak (Zero-MA, Mainline OR Crash, obs 10d)",
        "cfg": {"mode": "buwen_dual", "crash_r1": -0.085, "crash_r2": -0.12, "crash_min_age": 4, "ext_t4_thr": 80.0, "t4_gap": 50.0, "own_fade_t4": 25.0, "ml_min_age": 4, "own_protect_r1": 0.03, "obs_days": 10, "launch_thr": 0.08, "flat_cr": 0.04, "max_hold": 60},
    },
    "EDb": {
        "label": "E_Buwen_HighBar (cr>=15% at H_base -> Strict DualBreak)",
        "cfg": {"mode": "buwen_dual", "crash_r1": -0.085, "crash_r2": -0.12, "cliff_dd": 0.10, "crash_min_age": 4, "ext_t4_thr": 85.0, "t4_gap": 55.0, "own_fade_t4": 20.0, "ml_min_age": 6, "own_protect_r1": 0.0, "obs_days": 0, "launch_thr": 0.15, "launch_by_pk": False, "flat_cr": 0.15, "max_hold": 45},
    },
    "E5": {
        "label": "E5: E3_Tiered + Stagnant_Switch (>=5d <+2% & B1>=105)",
        "cfg": {"mode": "e3_tiered", "obs_days": 0, "launch_thr": 0.08, "flat_cr": 0.04, "tier2_pk": 0.25, "tier2_dd": 0.05, "confirm_days": 2, "stagnant_switch_sc": 105.0, "max_hold": 60},
    },
}


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI, "VAULT leakage forbidden!"
    fwd = load_l41_fwd("iv")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc, hd, br, rcnt, tier = score_l41_scheme(feat, extras, B1_SPEC)
    qd = build_l41_queue(df, px, sc, B1_SPEC["thr"], hd, br, feat["tie_ortho"], rcnt, tier_arr=tier, end_cutoff=VAL_HI)
    tech = prepare_px_tech(px)
    ctx = build_exit_ctx(px, VAL_HI)
    siph = prepare_ext_siphon(ctx, df, sc)

    gap = fwd["gap_pct"].to_numpy(float)
    sig_m = (sc >= B1_SPEC["thr"]) & (gap >= B1_SPEC["min_gap"]) & (gap <= B1_SPEC["max_gap"])
    df_sig = pd.DataFrame({
        "ds": feat["ds"][sig_m], "tier": tier[sig_m], "sc": sc[sig_m], "tie": feat["tie_ortho"][sig_m],
        "ent": df["sig_ti"].to_numpy(np.int32)[sig_m] + 1, "jj": df["j"].to_numpy(np.int32)[sig_m], "hd": hd[sig_m],
    })
    df_t1 = df_sig.sort_values(["ds", "tier", "sc", "tie"], ascending=[True, False, False, False], kind="mergesort").groupby("ds", sort=True).first().reset_index()

    ds_a, ent_a, jj_a, hd_a = df_sig["ds"].to_numpy(), df_sig["ent"].to_numpy(np.int32), df_sig["jj"].to_numpy(np.int32), df_sig["hd"].to_numpy(np.int16)
    ds_1, ent_1, jj_1, hd_1 = df_t1["ds"].to_numpy(), df_t1["ent"].to_numpy(np.int32), df_t1["jj"].to_numpy(np.int32), df_t1["hd"].to_numpy(np.int16)
    cfg_e0 = FROZEN_EXITS["E0"]["cfg"]

    iv_summary: dict[str, Any] = {}
    daily_cols: list[np.ndarray] = []
    for eid, sp in FROZEN_EXITS.items():
        cfg = sp["cfg"]
        pda = eval_l42_paired_diff(px, tech, ctx, siph, ds_a, ent_a, jj_a, hd_a, cfg_e0, cfg)
        pdt = eval_l42_paired_diff(px, tech, ctx, siph, ds_1, ent_1, jj_1, hd_1, cfg_e0, cfg)
        riv = run_l42_sim(px, qd, tech, ctx, siph, IS_LO, VAL_HI, 30.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        assert riv["n_code6_ties"] == 0, f"{eid} code6 tie violation"
        mi = slice_d15_metrics(riv, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
        ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        daily_cols.append(riv["daily_ret"])
        iv_summary[eid] = {
            "label": sp["label"], "is_mult": mi["mult"], "val_mult": mv["mult"], "iv_mult": ma["mult"],
            "ex3_mult": ma["ex3_mult"], "mdd_pct": ma["mdd_pct"], "calmar": ma["calmar"], "n": ma["n"],
            "pd_all": pda["iv"], "pd_top1": pdt["iv"],
            "pd_top1_is": pdt["is"]["d_mean_pp"], "pd_top1_val": pdt["val_ex924"]["d_mean_pp"],
        }
        print(f"  {eid:4s} | ALL_IV={pda['iv']['d_mean_pp']:+5.2f}p | T1=({pdt['is']['d_mean_pp']:+5.2f}/{pdt['val_ex924']['d_mean_pp']:+5.2f}/IV={pdt['iv']['d_mean_pp']:+5.2f}p wr={pdt['iv']['chg_wr_pct']:4.1f}%) | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x(ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,n={ma['n']:2d})")

    pbo = compute_cscv_pbo(np.column_stack(daily_cols), S=8)
    print(f"  [CSCV PBO across 11 frozen L4.2 exit schemes on IS+VAL] PBO={pbo:.4f}")
    out = {"frozen_at_cutoff": VAL_HI, "base_entry": "L4.1 B1 (L41_5Core_NoIGN)", "cscv_pbo_iv": pbo, "specs": FROZEN_EXITS, "iv_summary": iv_summary}
    (L42_CACHE / "l42_frozen_specs.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("[FROZEN] Saved -> _cache/l42_frozen_specs.json (VAULT still sealed)")


if __name__ == "__main__":
    main()

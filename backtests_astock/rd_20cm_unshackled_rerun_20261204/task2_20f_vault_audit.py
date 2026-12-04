#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""task2_20f_vault_audit.py — Single-shot VAULT (2025-2026) unlock for Task 2 (Frozen 20-Clue Equal-Weight Ensemble)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _lib_rerun as rr  # noqa: E402
import _lib_20cm_metrics as met  # noqa: E402
import _lib_20cm_audit as aud  # noqa: E402
import task2_20f_ensemble_dev as t2  # noqa: E402


def _eval_variant(
    nm: str,
    cl_f: pd.DataFrame, cl_t: pd.DataFrame,
    raw_f: pd.DataFrame, raw_t: pd.DataFrame,
    cal_f: list[str], c300_f: np.ndarray,
    cal_t: list[str], c300_t: np.ndarray,
    sc_f: np.ndarray, sc_t: np.ndarray,
    op_lo: float, op_hi: float, thr: float,
    mode_lbl: str,
) -> dict[str, Any]:
    pm_f = (cl_f["prev_streak"] == 1).to_numpy() & (cl_f["open_ret"].to_numpy() >= op_lo) & (cl_f["open_ret"].to_numpy() < op_hi) & (sc_f >= thr)
    pm_t = (cl_t["prev_streak"] == 1).to_numpy() & (cl_t["open_ret"].to_numpy() >= op_lo) & (cl_t["open_ret"].to_numpy() < op_hi) & (sc_t >= thr)
    ev = rr.eval_mask_full(nm, cl_f, pm_f, sc_f, raw_f, cal_f, c300_f, cl_t, pm_t, sc_t, cal_t, c300_t, raw_t, dof=20)
    return ev


def main() -> None:
    t0 = time.time()
    u_full = pickle.load(open(rr.D20_DIR / "_cache/universe_full.pkl", "rb"))
    u_tr = pickle.load(open(rr.D20_DIR / "_cache/universe_trunc2024.pkl", "rb"))

    cal_f, c300_f = u_full["cal_dates"], u_full["csi300_ret"]
    cal_t, c300_t = u_tr["cal_dates"], u_tr["csi300_ret"]
    cl_f = u_full["elig"][u_full["elig"]["non_yizi_prev"]].copy().reset_index(drop=True)
    cl_t = u_tr["elig"][u_tr["elig"]["non_yizi_prev"]].copy().reset_index(drop=True)
    raw12_f = cl_f[cl_f["prev_streak"] == 1].copy()
    raw12_t = cl_t[cl_t["prev_streak"] == 1].copy()

    pwl_f = t2.compute_20f_clues(cl_f, mode="pwl")
    pwl_t = t2.compute_20f_clues(cl_t, mode="pwl")
    bin_f = t2.compute_20f_clues(cl_f, mode="bin")
    bin_t = t2.compute_20f_clues(cl_t, mode="bin")

    frozen_specs = [
        ("Ens20F_PWL_m8m2_ge13", pwl_f["score_20f"].to_numpy(float), pwl_t["score_20f"].to_numpy(float), -0.080, -0.020, 13.0, "pwl"),
        ("Ens20F_PWL_m8m2_ge14_5", pwl_f["score_20f"].to_numpy(float), pwl_t["score_20f"].to_numpy(float), -0.080, -0.020, 14.5, "pwl"),
        ("Ens20F_PWL_m8m2_ge11_5", pwl_f["score_20f"].to_numpy(float), pwl_t["score_20f"].to_numpy(float), -0.080, -0.020, 11.5, "pwl"),
        ("Ens20F_BIN_m8m2_ge15", bin_f["score_20f"].to_numpy(float), bin_t["score_20f"].to_numpy(float), -0.080, -0.020, 15.0, "bin"),
        ("Ens20F_PWL_m7m3_ge13", pwl_f["score_20f"].to_numpy(float), pwl_t["score_20f"].to_numpy(float), -0.070, -0.030, 13.0, "pwl"),
    ]

    print("================ TASK 2 SINGLE-SHOT VAULT UNLOCK ================", flush=True)
    models_out: dict[str, Any] = {}
    for nm, sc_f, sc_t, lo, hi, thr, ml in frozen_specs:
        ev = _eval_variant(nm, cl_f, cl_t, raw12_f, raw12_t, cal_f, c300_f, cal_t, c300_t, sc_f, sc_t, lo, hi, thr, ml)
        s_is = ev["r30"]["slot"]["IS_21_23"]
        s_val = ev["r30"]["slot"]["VAL_2024"]
        s_vlt = ev["r30"]["slot"]["VAULT_25_26"]
        s_v80 = ev["r80"]["slot"]["VAULT_25_26"]
        e_vlt = ev["r30"]["daily_ew"]["VAULT_25_26"]
        print(
            f"  {nm:24s} | n={ev['n_slot']:3d}(N/D={ev['n_over_dof']:4.1f}) | "
            f"IS21-23={s_is['mean_pct']:+.2f}% | VAL24={s_val['mean_pct']:+.2f}% | "
            f"VAULT={s_vlt['mean_pct']:+.2f}%(n={s_vlt['n']},ex3={s_vlt['ex3_mean_pct']:+.2f}%,nav={s_vlt['nav']:.2f}x,mdd={s_vlt['mdd_pct']:.1f}%,sel={s_vlt['sel_alpha_simp_pp']:+.2f}pp) | "
            f"EW={e_vlt['mean_pct']:+.2f}% | 80b={s_v80['mean_pct']:+.2f}% | dr={ev['truncation_drift']:.1e}",
            flush=True,
        )
        models_out[nm] = {
            "dof": 20,
            "n_pool": ev["n_pool"],
            "n_slot": ev["n_slot"],
            "n_over_dof": ev["n_over_dof"],
            "truncation_drift": ev["truncation_drift"],
            "slot_030": {k: rr.compact_ep(v) for k, v in ev["r30"]["slot"].items()},
            "daily_ew_030": {k: rr.compact_ep(v) for k, v in ev["r30"]["daily_ew"].items()},
            "slot_080": {k: rr.compact_ep(v) for k, v in ev["r80"]["slot"].items()},
            "q4_2026_trades": ev["sl_df"][ev["sl_df"]["dt"] >= "2026-10-01"][["dt", "c6", "name", "simp_exit_date", "simp_ret_030", "simp_ret_080"]].to_dict("records"),
        }

    # 2. Pillar-level ablation on primary Ens20F_PWL_m8m2_ge13 (rescale remaining 4 pillars by 20/16 = 1.25 so cutoff=13.0 stays aligned!)
    print("\n--- Pillar-Level Ablation (Ens20F_PWL_m8m2_ge13, drop each 4-clue pillar & rescale 5/4) ---", flush=True)
    pil_ablation = []
    pm_base = (cl_f["prev_streak"] == 1).to_numpy() & (cl_f["open_ret"].to_numpy() >= -0.080) & (cl_f["open_ret"].to_numpy() < -0.020)
    full_sc = pwl_f["score_20f"].to_numpy(float)
    r_full = aud.eval_frozen_model("FULL", cl_f, pm_base & (full_sc >= 13.0), full_sc, raw12_f, cal_f, c300_f, 20, exit_prefix="simp")
    pil_ablation.append({
        "dropped": "NONE",
        "n_slot": r_full["n_slot"],
        "is24_mean": r_full["r30"]["slot"]["IS_21_24"]["mean_pct"],
        "vault_mean": r_full["r30"]["slot"]["VAULT_25_26"]["mean_pct"],
        "vault_ex3": r_full["r30"]["slot"]["VAULT_25_26"]["ex3_mean_pct"],
        "vault_nav": r_full["r30"]["slot"]["VAULT_25_26"]["nav"],
        "vault_ew": r_full["r30"]["daily_ew"]["VAULT_25_26"]["mean_pct"],
    })
    for pil in t2.PILLAR_MAP:
        sc_drop = (full_sc - pwl_f[pil].to_numpy(float)) * (20.0 / 16.0)
        r_d = aud.eval_frozen_model(f"drop_{pil}", cl_f, pm_base & (sc_drop >= 13.0), sc_drop, raw12_f, cal_f, c300_f, 16, exit_prefix="simp")
        pil_ablation.append({
            "dropped": pil,
            "n_slot": r_d["n_slot"],
            "is24_mean": r_d["r30"]["slot"]["IS_21_24"]["mean_pct"],
            "vault_mean": r_d["r30"]["slot"]["VAULT_25_26"]["mean_pct"],
            "vault_ex3": r_d["r30"]["slot"]["VAULT_25_26"]["ex3_mean_pct"],
            "vault_nav": r_d["r30"]["slot"]["VAULT_25_26"]["nav"],
            "vault_ew": r_d["r30"]["daily_ew"]["VAULT_25_26"]["mean_pct"],
        })
    for pa in pil_ablation:
        print(f"  {pa['dropped']:16s} | n={pa['n_slot']:3d} | IS24={pa['is24_mean']:+5.2f}% | VAULT={pa['vault_mean']:+5.2f}%(ex3={pa['vault_ex3']:+5.2f}%,nav={pa['vault_nav']:.2f}x,ew={pa['vault_ew']:+5.2f}%)", flush=True)

    # 3. Monotonicity across score bins in VAULT (2025-2026) & IS (2021-2024)
    print("\n--- Score Bin Monotonicity in VAULT (2025-2026) on [-8%,-2%) ---", flush=True)
    sub_vlt = cl_f[pm_base & (cl_f["dt"] >= "2025-01-01")].copy()
    sub_vlt["sc_pwl"] = pwl_f.loc[sub_vlt.index, "score_20f"].to_numpy(float)
    sub_vlt["sc_bin"] = bin_f.loc[sub_vlt.index, "score_20f"].to_numpy(float)

    bins_vlt = []
    for lbl, lo_s, hi_s in [("<10", -1.0, 10.0), ("[10,11.5)", 10.0, 11.5), ("[11.5,13)", 11.5, 13.0), ("[13,14.5)", 13.0, 14.5), (">=14.5", 14.5, 25.0)]:
        bs = sub_vlt[(sub_vlt["sc_pwl"] >= lo_s) & (sub_vlt["sc_pwl"] < hi_s)]
        mn = float(bs["simp_ret_030"].mean() * 100.0) if len(bs) else None
        wr = float((bs["simp_ret_030"] > 0).mean() * 100.0) if len(bs) else None
        bins_vlt.append({"bin": lbl, "n": int(len(bs)), "wr_pct": round(wr, 1) if wr is not None else None, "mean_pct": round(mn, 2) if mn is not None else None})
        print(f"  VAULT bin {lbl:10s} | n={len(bs):3d} | wr={bins_vlt[-1]['wr_pct']}% | mean={bins_vlt[-1]['mean_pct']}%", flush=True)

    cliff_vlt = met.eval_threshold_cliff(sub_vlt, "sc_pwl", [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 14.5], 13.0)
    cliff_bin_vlt = met.eval_threshold_cliff(sub_vlt, "sc_bin", [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0], 15.0)
    print(f"  VAULT PWL20 Spearman={cliff_vlt['spearman']} max_cum_cliff={cliff_vlt['max_cum_step_pp']}pp | BIN20 Spearman={cliff_bin_vlt['spearman']} max_cum_cliff={cliff_bin_vlt['max_cum_step_pp']}pp", flush=True)

    # 4. 50x Joint ±10% Monte Carlo on Ens20F_PWL_m8m2_ge13 & ge14.5
    print("\n--- 50x Joint ±10% Perturbation Monte Carlo ---", flush=True)
    def _mk_builder(thr_use: float):
        def _b(df: pd.DataFrame, pp: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
            sc = t2.compute_20f_clues(df, params=pp, mode="pwl")["score_20f"].to_numpy(float)
            m = (df["prev_streak"] == 1).to_numpy() & (df["open_ret"].to_numpy() >= -0.080) & (df["open_ret"].to_numpy() < -0.020) & (sc >= thr_use)
            return m, sc
        return _b

    mc50_ge13 = rr.run_mc50_joint(cl_f, raw12_f, cal_f, c300_f, t2.DEFAULT_20F_PARAMS, _mk_builder(13.0), n_trials=50, seed=42)
    mc50_ge145 = rr.run_mc50_joint(cl_f, raw12_f, cal_f, c300_f, t2.DEFAULT_20F_PARAMS, _mk_builder(14.5), n_trials=50, seed=43)
    print(f"  Ens20F_ge13  MC50: pass={mc50_ge13['pass_rate']*100:.0f}% | v_med={mc50_ge13['vault_mean_median_pct']:+.2f}% | v_ret={mc50_ge13['vault_retention_ratio']:.2f} | beat_300={mc50_ge13['pct_beat_csi300_vault']*100:.0f}%", flush=True)
    print(f"  Ens20F_ge145 MC50: pass={mc50_ge145['pass_rate']*100:.0f}% | v_med={mc50_ge145['vault_mean_median_pct']:+.2f}% | v_ret={mc50_ge145['vault_retention_ratio']:.2f} | beat_300={mc50_ge145['pct_beat_csi300_vault']*100:.0f}%", flush=True)

    # 5. IS CSCV PBO across threshold grid for 20F ensemble
    pm_is_base = (cl_t["prev_streak"] == 1).to_numpy() & (cl_t["open_ret"].to_numpy() >= -0.080) & (cl_t["open_ret"].to_numpy() < -0.020)
    sc_t_v = pwl_t["score_20f"].to_numpy(float)
    cscv_grid = [(f"pwl>={th}", pm_is_base & (sc_t_v >= th)) for th in (10.5, 11.5, 12.5, 13.0, 13.5, 14.0, 14.5)]
    pbo_is = met.compute_cscv_pbo_is(cl_t, cal_t, cscv_grid, ret_col="simp_ret_030", exit_col="simp_exit_date", n_groups=8)
    print(f"  IS CSCV PBO (7 thresholds): {pbo_is['pbo']:.3f}", flush=True)

    out = {
        "models": models_out,
        "pillar_ablation": pil_ablation,
        "vault_bins": bins_vlt,
        "vault_cliff_pwl": cliff_vlt,
        "vault_cliff_bin": cliff_bin_vlt,
        "mc50_ge13": mc50_ge13,
        "mc50_ge145": mc50_ge145,
        "pbo_is": pbo_is,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CACHE_DIR / "task2_vault_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Task 2 VAULT DONE in {time.time() - t0:.1f}s] Saved task2_vault_results.json", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_nested_scorer_dev.py — Step 3: DEV-Only Nested Atomic Core Verification, LOO Pillar Ablation,
Zero-Code6-Lottery Audit & Entry Parameter Freeze (STRICTLY <= 2024-12-31, ZERO VAULT exposure).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))

import atomic_core_lib as ac  # noqa: E402
import eval_lib as ev  # noqa: E402

FROZEN_ENTRY = dict(ac.DEFAULT_PARAMS, thr_s1=2.95, thr_div=2.50, thr_high=2.35)


def run_eval(df: pd.DataFrame, base: pd.DataFrame, params: dict[str, float], drop_pillar: str | None = None):
    sc = ac.score_unified_4in1(df, params, drop_pillar=drop_pillar)
    md = pd.concat([df[["buy_date", "c6", "prev_streak", "hygiene_ok", "dly_ret_030", "dly_ret_080", "dly_exit_date"]], sc], axis=1)
    el = md[md["eligible"]].copy()
    sl = ev.sim_single_slot(el)
    mi = ev.calc_slice_metrics(el, sl, base, "dly_ret_030", "dly_ret_080", "2021-11-16", "2023-12-31", False)
    mv = ev.calc_slice_metrics(el, sl, base, "dly_ret_030", "dly_ret_080", "2024-01-01", "2024-12-31", True)
    return el, sl, mi, mv, md


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "_cache/univ_trunc2024.parquet")
    df = df[(df["buy_date"] >= "2021-11-16") & df["dly_ret_030"].notna()].copy().reset_index(drop=True)
    assert df["buy_date"].max() <= "2024-12-31", "VAULT LEAK!"
    base = df[df["hygiene_ok"]].copy()

    el0, sl0, mi0, mv0, md0 = run_eval(df, base, FROZEN_ENTRY)
    lot = ev.audit_zero_code6_lottery(el0)

    # 20x random code6 shuffle check
    shuf_means = []
    for seed in range(20):
        sl_s = ev.sim_single_slot(el0, code_order_seed=seed)
        shuf_means.append(float(sl_s["dly_ret_030"].mean() * 100.0))
    shuf_spread = float(max(shuf_means) - min(shuf_means))

    # Leave-one-out pillar ablation on DEV
    ablation = {}
    for pil in ("p_launch", "p_chip", "p_echelon", "p_guardrail"):
        _, _, mi_p, mv_p, _ = run_eval(df, base, FROZEN_ENTRY, drop_pillar=pil)
        ablation[pil] = {
            "d_is_ew_pp": round(mi_p["ew_pct"] - mi0["ew_pct"], 2),
            "d_val_ew_pp": round(mv_p["ew_pct"] - mv0["ew_pct"], 2),
            "d_is_slot_pp": round(mi_p["slot_mean_pct"] - mi0["slot_mean_pct"], 2),
            "d_val_slot_pp": round(mv_p["slot_mean_pct"] - mv0["slot_mean_pct"], 2),
        }

    # Threshold cliff check (+/- 0.05 and +/- 0.10 around plateau center)
    ew_grid = []
    for dt in (-0.10, -0.05, 0.0, 0.05, 0.10):
        p = {k: (v + dt if k.startswith("thr_") else v) for k, v in FROZEN_ENTRY.items()}
        _, _, mi_g, mv_g, _ = run_eval(df, base, p)
        ew_grid.append((dt, mi_g["ew_pct"], mv_g["ew_pct"]))
    is_cliff = max(abs(ew_grid[i + 1][1] - ew_grid[i][1]) for i in range(len(ew_grid) - 1))
    val_cliff = max(abs(ew_grid[i + 1][2] - ew_grid[i][2]) for i in range(len(ew_grid) - 1))

    # Spearman monotonicity on gated pool (DEV)
    g_dev = md0[md0["hygiene_ok"] & (md0["smooth_gate"] >= 0.55) & ~((md0["buy_date"] >= ev.EX924_LO) & (md0["buy_date"] <= ev.EX924_HI))].copy()
    g_dev["q"] = pd.qcut(g_dev["base_score"], 5, labels=False)
    sp_dev = float(g_dev.groupby("q")["dly_ret_030"].mean().corr(pd.Series(range(5)), method="spearman"))

    res = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "tuned_dof_entry": len(FROZEN_ENTRY),
        "hygiene_gates": 7,
        "params": FROZEN_ENTRY,
        "scorecard_weights": ac.SCORECARD_WEIGHTS,
        "dev_is": mi0,
        "dev_val_ex924": mv0,
        "dev_streak_counts_slot": sl0["prev_streak"].value_counts().sort_index().to_dict(),
        "code6_lottery": {**lot, "shuffle20_spread_pp": round(shuf_spread, 6)},
        "dev_spearman_5q": round(sp_dev, 3),
        "dev_cliff_pp": {"is_step005_max": round(is_cliff, 2), "val_step005_max": round(val_cliff, 2)},
        "pillar_loo_ablation": ablation,
    }
    (OUT_DIR / "step3_dev_audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

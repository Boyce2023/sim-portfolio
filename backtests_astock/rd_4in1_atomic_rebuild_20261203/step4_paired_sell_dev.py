#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_paired_sell_dev.py — Step 4: Paired 5m Intraday Sell Audit strictly on DEV (<= 2024-12-31)
and final parameter freeze to frozen_params.json BEFORE single-shot VAULT unbox.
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
import sell_5m_lib as s5  # noqa: E402


def paired_dev_audit(r_old: np.ndarray, r_new: np.ndarray, is_val_mask: np.ndarray) -> dict:
    delta = r_new - r_old
    chg = np.abs(delta) > 1e-7
    n_chg = int(chg.sum())
    if n_chg < 5:
        return {"passed_dev": False, "n_changed": n_chg, "reason": "n_changed < 5"}
    d_all = float(np.mean(delta) * 100.0)
    d_ex1 = float(np.mean(np.sort(delta)[:-1]) * 100.0)
    d_is = float(np.mean(delta[~is_val_mask]) * 100.0)
    d_val = float(np.mean(delta[is_val_mask]) * 100.0)
    win_chg = float(np.mean(delta[chg] > 0))
    q05_shift = float((np.quantile(r_new, 0.05) - np.quantile(r_old, 0.05)) * 100.0)
    passed = (d_all > 0) and (d_ex1 > 0) and (d_is > 0) and (d_val > 0) and (win_chg >= 0.55) and (q05_shift >= -0.01)
    return {
        "passed_dev": bool(passed),
        "n_changed": n_chg,
        "delta_all_pp": round(d_all, 3),
        "delta_ex1_pp": round(d_ex1, 3),
        "delta_is_pp": round(d_is, 3),
        "delta_val_pp": round(d_val, 3),
        "changed_win_rate": round(win_chg, 3),
        "q05_shift_pp": round(q05_shift, 3),
    }


def main() -> None:
    s3 = json.loads((OUT_DIR / "step3_dev_audit.json").read_text(encoding="utf-8"))
    entry_params = s3["params"]

    df = pd.read_parquet(OUT_DIR / "_cache/univ_trunc2024.parquet")
    df = df[(df["buy_date"] >= "2021-11-16") & df["dly_ret_030"].notna()].copy().reset_index(drop=True)
    assert df["buy_date"].max() <= "2024-12-31", "VAULT LEAK!"

    sc = ac.score_unified_4in1(df, entry_params)
    md = pd.concat([df[["buy_date", "c6", "prev_streak", "dly_ret_030", "dly_ret_080", "dly_exit_date", "dly_exit_hhmm", "dly_exit_reason"]], sc], axis=1)
    el = md[md["eligible"]].copy().reset_index(drop=True)
    # Exclude 924 macro distortion from DEV paired audit
    el_dev = el[~((el["buy_date"] >= ev.EX924_LO) & (el["buy_date"] <= ev.EX924_HI))].copy().reset_index(drop=True)
    is_val = (el_dev["buy_date"] >= "2024-01-01").to_numpy(bool)

    bars_lu = s5.load_5m_for_trades(el_dev, max_date="2024-12-31")
    eod_mask = (el_dev["dly_exit_hhmm"] == 1500)
    cov_5m = float(sum((str(r.c6).zfill(6), str(r.dly_exit_date)[:10]) in bars_lu for r in el_dev[eod_mask].itertuples()) / max(int(eod_mask.sum()), 1))
    print(f"[Step 4] DEV eligible ex924={len(el_dev)}, EOD exits={int(eod_mask.sum())}, 5m bar coverage={cov_5m:.1%}")

    r_old = el_dev["dly_ret_030"].to_numpy(float)
    audits = {}
    adopted_modes = []
    for mode in ("E1_2to3_vwap1030", "E2_thick1345_vwap", "E3_zt_rebreak_vwap"):
        r_new, _, _ = s5.eval_5m_sell_variant(el_dev, bars_lu, mode, fee_rt=0.0030)
        a = paired_dev_audit(r_old, r_new, is_val)
        audits[mode] = a
        if a["passed_dev"]:
            adopted_modes.append(mode)

    # Freeze final params BEFORE Step 5 VAULT unbox
    # If a 5m exit passes DEV paired audit, add +1 DOF per adopted rule (still <= 15 if <=1 adopted)
    final_exit_mode = adopted_modes[0] if len(adopted_modes) >= 1 else "DAILY_ZT_CHAIN_ONLY"
    extra_dof = 1 if final_exit_mode != "DAILY_ZT_CHAIN_ONLY" else 0
    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "vault_opened": False,
        "hygiene_gates": 7,
        "tuned_dof": len(entry_params) + extra_dof,
        "entry_params": entry_params,
        "scorecard_weights": ac.SCORECARD_WEIGHTS,
        "exit_mode": final_exit_mode,
        "dev_5m_coverage": round(cov_5m, 4),
        "dev_paired_sell_audits": audits,
    }
    (OUT_DIR / "frozen_params.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(frozen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

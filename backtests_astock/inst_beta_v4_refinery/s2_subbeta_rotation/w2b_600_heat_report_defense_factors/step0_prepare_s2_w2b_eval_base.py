#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_prepare_s2_w2b_eval_base.py
Aligns W2B evaluation base seamlessly to W2A's 530 weekly rebalance dates (2016-01-04..2026-11-25),
hard `amt20 >= 2.0e8` + ex-ST/suspended/T+1-YZ/BSE/listed<60/close<1.2/PIT-U pool,
realizable [T+1 open -> T+H close] - 30bps net returns, `Unipolar` vs `FastRot` masks,
AND strictly causal `Tech Early-Break Defense` (`mask_defense`, `mask_defense_strict`, `mask_tmt_rebound`)
verified 0.0 diff under `2024-12-31` physical truncation!
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w2b_common import S2_W1B_DIR, W2A_DIR, W2B_DIR, check_mem


def _compute_causal_defense_masks(union_dates: np.ndarray, reg_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Extract strictly causal EOD-T defensive/rebound masks known BEFORE T+1 09:30 entry.
    Columns in `s2_4state_regime_2016_2026_pit.parquet` without `_t1` are EOD-T values (known at T 15:00).
    """
    sub = pd.DataFrame({"date": union_dates}).merge(reg_df, on="date", how="left")
    s4_bear = (
        ((sub["csi300_ab60_eod"] == 0) & (sub["csi300_r60_eod"] < -0.03))
        | ((sub["csi300_ab60_eod"] == 0) & (sub["all_a_ab60_ratio"] < 0.30) & (sub["mkt_amt_pct250"] < 0.45))
    )
    tmt20 = sub["tmt_ret20"].fillna(0.0)
    mask_defense = (
        (sub["tmt_ret60"] > 0.03)
        & (sub["tmt_amt_share_pct250"] >= 0.65)
        & (sub["tmt_below_ma20"] == 1)
        & (tmt20 >= -0.08)
    ).to_numpy(bool)

    mask_defense_strict = (
        (~s4_bear)
        & (sub["tmt_ret60"] > 0.03)
        & (sub["tmt_amt_share_pct250"] >= 0.65)
        & (sub["tmt_below_ma10"] == 1)
        & (sub["tmt_below_ma20"] == 1)
        & ((sub["tmt_ret5"] < -0.02) | (sub["tmt_ret10"] < -0.03) | (sub["tmt_vol_stall"] == 1))
        & (tmt20 >= -0.08)
    ).to_numpy(bool)

    mask_tmt_rebound = (tmt20 < -0.08).to_numpy(bool)
    return {
        "mask_defense": mask_defense,
        "mask_defense_strict": mask_defense_strict,
        "mask_tmt_rebound": mask_tmt_rebound,
    }


def main() -> None:
    t0 = time.time()
    W2B_DIR.mkdir(parents=True, exist_ok=True)
    w2a_base = np.load(W2A_DIR / "s2_w2a_eval_base.npz", allow_pickle=False)
    union_dates = np.array([str(d) for d in w2a_base["union_dates"]], dtype="<U10")
    M = len(union_dates)

    reg_cols = [
        "date", "csi300_ab60_eod", "csi300_r60_eod", "all_a_ab60_ratio", "mkt_amt_pct250",
        "tmt_ret60", "tmt_amt_share_pct250", "tmt_below_ma10", "tmt_below_ma20",
        "tmt_ret5", "tmt_ret10", "tmt_ret20", "tmt_vol_stall",
    ]
    reg_full = pd.read_parquet(S2_W1B_DIR / "s2_4state_regime_2016_2026_pit.parquet", columns=reg_cols)
    d_full = _compute_causal_defense_masks(union_dates, reg_full)

    # Physical 2024-12-31 truncation parity proof for defense masks
    u_tr = union_dates[union_dates <= "2024-12-31"]
    reg_tr = reg_full[reg_full["date"] <= "2024-12-31"].copy()
    d_tr = _compute_causal_defense_masks(u_tr, reg_tr)
    M_tr = len(u_tr)
    for k in ("mask_defense", "mask_defense_strict", "mask_tmt_rebound"):
        assert np.array_equal(d_full[k][:M_tr], d_tr[k]), f"Truncation mismatch in {k}!"

    payload = {k: w2a_base[k] for k in w2a_base.files}
    payload.update(d_full)
    np.savez(W2B_DIR / "s2_w2b_eval_base.npz", **payload)

    eras = {
        "All": np.ones(M, dtype=bool),
        "Guard": union_dates <= "2020-12-31",
        "IS": (union_dates >= "2021-01-01") & (union_dates <= "2024-12-31"),
        "OOS": union_dates >= "2025-01-01",
    }
    w2a_sum = json.loads((W2A_DIR / "s2_w2a_regime_summary.json").read_text(encoding="utf-8"))
    reg_summary = {
        **w2a_sum,
        "defense_trunc_20241231_pass": True,
        "defense_counts_by_era": {
            e_nm: {
                "Def_crowded_early_break": int((em & d_full["mask_defense"]).sum()),
                "Def_strict_state3": int((em & d_full["mask_defense_strict"]).sum()),
                "Tmt_oversold_rebound": int((em & d_full["mask_tmt_rebound"]).sum()),
            }
            for e_nm, em in eras.items()
        },
        "defense_benchmarks": {},
    }
    for r_nm, rm in [
        ("Def", d_full["mask_defense"]),
        ("DefStrict", d_full["mask_defense_strict"]),
        ("TmtRev", d_full["mask_tmt_rebound"]),
    ]:
        b = {}
        for H in (10, 15, 20, 30):
            cs = payload[f"csi300_fwd_{H}"][rm]; cs = cs[np.isfinite(cs)]
            pe = payload[f"pool_ew_fwd_{H}"][rm]; pe = pe[np.isfinite(pe)]
            b[f"csi300_{H}d_mean_pct"] = round(float(np.mean(cs)) * 100.0, 2) if len(cs) else None
            b[f"pool_ew_{H}d_mean_pct"] = round(float(np.mean(pe)) * 100.0, 2) if len(pe) else None
        reg_summary["defense_benchmarks"][r_nm] = b
    reg_summary["w2b_step0_elapsed_sec"] = round(time.time() - t0, 2)

    with open(W2B_DIR / "s2_w2b_regime_summary.json", "w", encoding="utf-8") as f:
        json.dump(reg_summary, f, ensure_ascii=False, indent=2)

    check_mem("step0_s2_w2b_base")
    print("[Step0 W2B DONE]", json.dumps(reg_summary["defense_counts_by_era"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_freeze_l4_iv.py — Freeze all C0..C6 (L4) specs strictly on IS + VAL_EX924 (ZERO VAULT)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

W10 = Path(__file__).resolve().parent
sys.path.insert(0, str(W10))

from w10_common import (
    CACHE_DIR, CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO,
    compute_cscv_pbo, compute_quantile_mono, load_parquet_sharded, load_px_hub, slice_d15_metrics,
)
from w10_common_scorers import prepare_w10_features, score_l4_scheme
from w10_sim_engine import build_w10_queue, eval_exit_paired_diff, run_w10_sim

FROZEN_SPECS: dict[str, dict[str, Any]] = {
    "C0": {
        "label": "L4_Base (A1_Orig_5Branch)",
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": 38.0,
        "thr": 93.96, "use_resonance": False, "use_code6_tie": True,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06},
    },
    "C1": {
        "label": "Rot_Clean_Solo",
        "rot_hold": 10, "thr": 89.17, "use_resonance": False, "use_code6_tie": False,
        "min_gap": -2.0, "max_gap": 3.5, "branch_gaps": {},
        "exit_cfg": {"zt_ext_max": 3},
    },
    "C2": {
        "label": "L4_Plus_Rot (A1_Plus_6Branch)",
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": 38.0,
        "rot_off": -3.0, "rot_hold": 10, "thr": 93.96, "use_resonance": False, "use_code6_tie": False,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06},
    },
    "C3": {
        "label": "A1_Plus_6Branch_10cmFB",
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": 38.0,
        "rot_off": -3.0, "rot_hold": 10, "ign10_off": 35.0, "thr": 93.96, "use_resonance": False, "use_code6_tie": False,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06},
    },
    "C4": {
        "label": "A1_Plus_6Branch_Tidy",
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": 38.0,
        "rot_off": 8.0, "rot_hold": 10, "thr": 93.96, "use_resonance": False, "use_code6_tie": False,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06},
    },
    "C5": {
        "label": "L4_Plus_Resonance",
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": 38.0,
        "rot_off": -3.0, "rot_hold": 10, "thr": 95.0,
        "use_resonance": True, "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "use_code6_tie": False,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06},
    },
    "C6": {
        "label": "L4_Full (Resonance + Entry/Exit)",
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": 38.0,
        "rot_off": -3.0, "rot_hold": 8, "thr": 95.0,
        "use_resonance": True, "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "use_code6_tie": False,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09},
    },
}


def main() -> None:
    px = load_px_hub("2025-06-30")
    df = load_parquet_sharded(CACHE_DIR / "w10_feat_iv.parquet")
    assert str(df["date"].max()) <= VAL_HI, "VAULT leakage forbidden in Step 2!"
    fwd = pd.read_parquet(CACHE_DIR / "w10_fwd_iv.parquet")
    feat = prepare_w10_features(df, px)
    ds, gap, y10 = feat["ds"], fwd["gap_pct"].to_numpy(float), fwd["fwd_10d"].to_numpy(float)
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))

    summary: dict[str, Any] = {}
    daily_mat_cols = []
    for cid, spec in FROZEN_SPECS.items():
        sc, hd, br, rcnt = score_l4_scheme(feat, cid, spec)
        qd = build_w10_queue(
            df, px, sc, spec["thr"], hd, br,
            tie_arr=None if spec["use_code6_tie"] else feat["tie_ortho"],
            res_cnt_arr=rcnt, end_cutoff=VAL_HI, use_code6_tie=spec["use_code6_tie"],
        )
        riv = run_w10_sim(
            px, qd, IS_LO, VAL_HI, 30.0, spec["thr"], spec["exit_cfg"], True,
            spec["min_gap"], spec["max_gap"], spec["branch_gaps"],
        )
        if not spec["use_code6_tie"]:
            assert riv["n_code6_ties"] == 0, f"{cid} code6 tie violation: {riv['n_code6_ties']}"
        mi, mv, ma = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        daily_mat_cols.append(riv["daily_ret"])

        gm_ok = (sc >= spec["thr"]) & (gap >= spec["min_gap"]) & (gap <= spec["max_gap"]) & np.isfinite(y10)
        di = float(pd.Series(y10[gm_ok & m_is]).groupby(ds[gm_ok & m_is]).mean().mean() * 100.0) if (gm_ok & m_is).any() else 0.0
        dv = float(pd.Series(y10[gm_ok & m_val]).groupby(ds[gm_ok & m_val]).mean().mean() * 100.0) if (gm_ok & m_val).any() else 0.0
        summary[cid] = {
            "label": spec["label"], "is_mult": mi["mult"], "val_mult": mv["mult"],
            "iv_mult": ma["mult"], "ex3_mult": ma["ex3_mult"], "mdd_pct": ma["mdd_pct"],
            "n": ma["n"], "dew_is_pct": round(di, 2), "dew_val_pct": round(dv, 2), "ties": riv["n_code6_ties"],
        }
        print(f"  {cid} ({spec['label']:32s}): DEW=({di:+.2f}%/{dv:+.2f}%) | IS={mi['mult']:5.2f}x VAL={mv['mult']:5.2f}x IV={ma['mult']:5.2f}x(ex3={ma['ex3_mult']:4.2f}x,mdd={ma['mdd_pct']:5.1f}%,n={ma['n']:2d}) ties={riv['n_code6_ties']}")

    pbo = compute_cscv_pbo(np.column_stack(daily_mat_cols), S=8)
    print(f"  [CSCV PBO across 7 frozen schemes C0..C6 on IS+VAL] PBO={pbo:.4f}")
    out_obj = {"frozen_at_cutoff": VAL_HI, "cscv_pbo_iv": pbo, "specs": FROZEN_SPECS, "iv_summary": summary}
    (CACHE_DIR / "l4_frozen_specs.json").write_text(json.dumps(out_obj, indent=2, ensure_ascii=False))
    print("[FROZEN] Saved -> _cache/l4_frozen_specs.json (VAULT remains sealed)")


if __name__ == "__main__":
    main()
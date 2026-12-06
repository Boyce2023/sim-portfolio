#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_freeze_w3_iv.py — Freeze L4.6 Wave 3 specs strictly on IS+VAL (<= 2025-06-30, ZERO VAULT)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

L46_W3 = Path(__file__).resolve().parent
sys.path.insert(0, str(L46_W3))

from l46_w3_common import (  # noqa: E402
    E0_EXIT, IS_HI, IS_LO, L46_CACHE, VAL_HI, VAL_LO, build_l45_bundle,
    build_l45_queue, build_paired_inputs_l45, build_row_maps, build_wave1_features,
    compute_cscv_pbo, eval_paired_diff_l43, rss_mb, run_l43_sim, slice_d15_metrics,
)
from l46_w3_features import build_wave3_features  # noqa: E402
from l46_w3_schemes import FROZEN_W3_SPECS, apply_w3_scheme  # noqa: E402


def main() -> None:
    t0 = time.time()
    b = build_l45_bundle(VAL_HI, "iv")
    assert str(b["df"]["date"].max()) <= VAL_HI
    w1 = build_wave1_features(b, VAL_HI)
    w3 = build_wave3_features(b, VAL_HI)
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)

    sp_base = FROZEN_W3_SPECS["BASE_L45"]
    sc_base, tr_base, tk_base = apply_w3_scheme(b, w1, w3, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VAL_HI)

    iv_summary: dict[str, Any] = {}
    daily_cols: list[np.ndarray] = []
    print("=== [L4.6 Wave 3 Step 1: Strictly IS+VAL Freeze (<= 2025-06-30, ZERO VAULT)] ===")
    for eid, sp in FROZEN_W3_SPECS.items():
        sc, tier, tk = apply_w3_scheme(b, w1, w3, sp)
        qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VAL_HI)
        riv = run_l43_sim(b["px"], qd, b["ma5"], b["ctx43"], b["max_sc"], IS_LO, VAL_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5)
        assert riv["n_code6_ties"] == 0, f"{eid} code6 tie violation"
        mi = slice_d15_metrics(riv, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
        ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        pi = build_paired_inputs_l45(b, sc_base, qd_base, sc, qd, 95.0, -2.0, 4.5)
        pdt = eval_paired_diff_l43(
            b["px"], b["ma5"], b["ctx43"], pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"],
            pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], b["max_sc"], b["max_sc"], E0_EXIT, sp["exit"],
        )
        iv_summary[eid] = {
            "label": sp["label"], "is_mult": mi["mult"], "val_mult": mv["mult"], "iv_mult": ma["mult"],
            "mdd_pct": ma["mdd_pct"], "calmar": ma["calmar"], "n": ma["n"],
            "pd_top1_is": pdt["is"], "pd_top1_val": pdt["val_ex924"], "pd_top1_iv": pdt["iv"],
        }
        daily_cols.append(riv["daily_ret"])
        t1i, t1v = pdt["is"], pdt["val_ex924"]
        print(
            f"  {eid:18s} | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:6.2f}x "
            f"(MDD={ma['mdd_pct']:5.1f}% Cal={ma['calmar']:4.2f}) | "
            f"T1_IS={t1i['d_mean_pp']:+5.2f}pp({t1i['n_chg']:2d},{t1i['chg_wr_pct']:4.0f}%) "
            f"T1_VAL={t1v['d_mean_pp']:+5.2f}pp({t1v['n_chg']:2d},{t1v['chg_wr_pct']:4.0f}%)"
        )

    assert abs(iv_summary["BASE_L45"]["is_mult"] - 29.778) < 0.01
    assert abs(iv_summary["BASE_L45"]["val_mult"] - 2.7108) < 0.01
    assert abs(iv_summary["W1_C3"]["is_mult"] - 31.179) < 0.02
    pbo = compute_cscv_pbo(np.column_stack(daily_cols), S=8)
    print(f"  [CSCV PBO across {len(FROZEN_W3_SPECS)} frozen specs on IS+VAL] PBO={pbo:.4f} | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    out = {"frozen_at_cutoff": VAL_HI, "cscv_pbo_iv": round(float(pbo), 4), "specs": FROZEN_W3_SPECS, "iv_summary": iv_summary}
    (L46_CACHE / "w3_frozen_specs.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

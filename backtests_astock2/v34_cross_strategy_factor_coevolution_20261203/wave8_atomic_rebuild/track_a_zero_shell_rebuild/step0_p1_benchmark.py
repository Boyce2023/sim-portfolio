#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_p1_benchmark.py — Verify w8_px_hub + w8_sim_engine parity on P1_V34_Base & lock 5-gate targets."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _w8_build_px_hub import load_px_hub
from w8_common import (
    ANCHORS_12, ANCHORS_6, CACHE_DIR, IS_HI, IS_LO, P1_TRADES_REF, SIM_DIR,
    VAL_HI, VAL_LO, VLT_HI, VLT_LO, rss_mb, slice_d15_metrics,
)
from w8_sim_engine import run_w8_sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    px = load_px_hub("2026-12-02")
    p1_tr = pd.read_csv(P1_TRADES_REF)

    # Reconstruct exact P1 deterministic sequence from its trades to audit w8_px_hub + w8_sim_engine
    d2i, c2m = px["d2i"], px["c2m"]
    q_p1: dict[str, dict[int, list[dict]]] = {"P1": {}}
    for r in p1_tr.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        st = d2i[str(r.signal_date)]
        et = d2i[str(r.entry_date)]
        m = c2m[c6]
        assert px["buyable_open"][et, m], f"Not buyable in w8_px_hub: {r.entry_date} {c6}"
        p_in = float(px["ao"][et, m])
        rel_err = abs(p_in - float(r.entry_adj_px)) / float(r.entry_adj_px)
        assert rel_err < 1e-6, f"Entry price mismatch {c6} {r.entry_date}: {rel_err}"
        hb_use = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}.get(str(r.strat), 10) if str(r.exit_reason) == "HOLDING_OPEN_EOD" else int(r.hold_days)
        q_p1["P1"].setdefault(et, []).append({
            "m": m, "code": c6, "sig_t": st, "ent_t": et, "core": str(r.strat),
            "score": float(r.score), "u_score": float(r.score), "tie": 0.0, "rank": int(r.pick_rank),
            "p_in": p_in, "gap_pct": float(r.open_gap_pct),
            "hold_days": hb_use, "name": str(r.name), "sw2": str(r.sw2),
        })

    r30 = run_w8_sim(px, q_p1, ("P1",), IS_LO, VLT_HI, 30.0)
    r50 = run_w8_sim(px, q_p1, ("P1",), IS_LO, VLT_HI, 50.0)
    r120 = run_w8_sim(px, q_p1, ("P1",), IS_LO, VLT_HI, 120.0)
    m_full = slice_d15_metrics(r30, IS_LO, VLT_HI)
    m_50 = slice_d15_metrics(r50, IS_LO, VLT_HI)
    m_120 = slice_d15_metrics(r120, IS_LO, VLT_HI)
    m_is = slice_d15_metrics(r30, IS_LO, IS_HI)
    m_val = slice_d15_metrics(r30, VAL_LO, VAL_HI, exclude_924=False)
    m_valx = slice_d15_metrics(r30, VAL_LO, VAL_HI, exclude_924=True)
    m_vlt = slice_d15_metrics(r30, VLT_LO, VLT_HI)

    # Load authoritative P1 12-anchor & 15-cell numbers from Wave 7C & Critic 7A
    w7c_s = pd.read_csv(SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/step_c_unified_reassembly/architecture_showdown.csv").iloc[0].to_dict()
    c7a = json.loads((SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/critic_7a_policy_amp/audit_gate3_4.json").read_text())

    assert abs(m_full["mult"] - 158.4283) < 0.05, f"Parity drift: {m_full['mult']}"
    assert m_full["n"] == 85

    yearly = {}
    for y in range(2021, 2027):
        ylo, yhi = f"{y}-01-01", (VLT_HI if y == 2026 else f"{y}-12-31")
        yearly[str(y)] = slice_d15_metrics(r30, ylo, yhi)["mult"]

    bench = {
        "p1_replay_check": {
            "full_30": m_full, "full_50": m_50, "full_120": m_120,
            "is_30": m_is, "val_30": m_val, "val_ex924_30": m_valx, "vault_30": m_vlt,
            "yearly_30": yearly,
        },
        "p1_official": w7c_s,
        "p1_anchors_12": {k: v["mult"] for k, v in c7a["gate3_anchors_12"]["P1_Base"].items()},
        "p1_anchors_12_summary": c7a["gate3_summary"]["P1_Base"],
    }
    (CACHE_DIR / "p1_benchmark.json").write_text(json.dumps(bench, indent=2, ensure_ascii=False))
    print(f"[Step 0 P1 Parity] w8_sim={m_full['mult']:.4f}x (ex3={m_full['ex3_mult']:.4f}x, 50bp={m_50['mult']:.4f}x, 120bp={m_120['mult']:.4f}x, MDD={m_full['mdd_pct']}%) | yrs={yearly} | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

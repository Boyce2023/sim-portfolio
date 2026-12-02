#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Unit & parity tests for _v22_fangong_bridge.py."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
JIUSHI_DIR = HERE.parents[1] / "backtests_astock/v22_jiushi_short_20261201"
for p in (str(HERE), str(JIUSHI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import _v22_fangong_bridge as br  # noqa: E402
import _jiushi_lib as jl  # noqa: E402


def test_bridge_parity_and_invariants():
    ctx = br.load_bridge_context()
    master = pd.read_parquet(HERE / "data/fangong_master_pit.parquet")

    # 1. Verify live holdout (2026-11-27) is NEVER included even if passed in score_df
    p1 = master[
        master["is_20cm"]
        & (master["amt20_yi"] >= 2.0)
        & (master["r1_t0"] >= 0.05)
        & (master["dd60_pre"] <= -0.20)
        & (master["gap_t1"] >= -0.03)
        & (master["gap_t1"] < 0.08)
    ].copy()
    p1["sc_p1_step1"] = p1["r1_t0"].round(2) + 1e-4 * np.minimum(p1["amt_ratio20_t0"], 10.0)
    assert (p1["t0_date"] == "2026-11-27").any(), "Expected live holdout rows in input df to test isolation"

    # 2. Exact Wave 1 exit parity across H1, H2, H3, H5, TRAIL6 (< 1e-12)
    mh_p1_17 = p1[p1["in_tape17"] & (~p1["is_live_holdout"])].copy()
    for mode, col in [("H1_CLOSE", "ret_h1"), ("H2_CLOSE", "ret_h2"), ("H3_CLOSE", "ret_h3"), ("H5_CLOSE", "ret_h5"), ("TRAIL6", "ret_trail6")]:
        max_err = 0.0
        for r in mh_p1_17.itertuples(index=False):
            ex = br.eval_stock_natural_exit(ctx, ctx["d2i"][str(r.buy_date)], ctx["t2j"][str(r.ticker)], mode, fee_rt=0.0030)
            val = float(getattr(r, col))
            assert (ex is None) == (not np.isfinite(val)), f"Nullity mismatch on {mode} {r.t0_date} {r.ticker}"
            if ex is not None:
                max_err = max(max_err, abs(ex["net_ret"] - val))
        assert max_err < 1e-12, f"Parity failed for {mode}: {max_err}"

    # 3. Bit-for-bit parity between run_v22_merged_fast and _jiushi_lib.run_v22_merged_jiushi on top_k=1
    picks_17 = br._prepare_scored_picks(ctx, p1, "sc_p1_step1", br.EXPECTED_TAPE17, top_k=1, ascending=False, enforce_gap_8pct=True)
    pool_v22, _ = br._build_fangong_pool_df(ctx, picks_17, br.EXPECTED_TAPE17, "H5_CLOSE", 0.0030, for_v22=True)
    sr_fast = br.run_v22_merged_fast(ctx, pool_v22, merge_mode="Preempt_V22", v22_fee_mode="030", stock_fee_rt=0.0030)
    sr_ref = jl.run_v22_merged_jiushi(ctx["assets"], pool_v22, merge_mode="Preempt_V22", v22_fee_mode="030", stock_fee_rt=0.0030)
    assert np.max(np.abs(sr_fast["dr_5y"] - sr_ref["dr_5y"])) < 1e-12
    assert len(sr_fast["trades_df"]) == len(sr_ref["trades_df"]) == 282
    assert sr_fast["swaps"] == sr_ref["swaps"]

    # 4. End-to-end API checks for top_k=1 (SINGLE_STOCK_TOP1) and top_k=3 (EW_BASKET_TOP3)
    res1 = br.evaluate_scorecard_in_v22(p1, "sc_p1_step1", trigger_set="T0_TAPE", top_k=1, exit_mode="H5_CLOSE", preempt=True, run_stress=True, perm_n=0, ctx=ctx)
    assert res1["config"]["slot_mode"] == "SINGLE_STOCK_TOP1"
    assert res1["standalone"]["n_waves"] == 17
    assert abs(res1["standalone"]["mean_ret_pct"] - 11.93) < 1e-9
    assert res1["v22_merged"]["n_removed_v22"] == 0
    assert res1["v22_merged"]["n_fangong_executed"] == 5
    assert "fee_50bps" in res1["stress_tests"] and "fee_80bps" in res1["stress_tests"]
    assert all(tr["t0_date"] != "2026-11-27" for tr in res1["v22_merged"]["executed_trades"])

    res3 = br.evaluate_scorecard_in_v22(p1, "sc_p1_step1", trigger_set="T0_TAPE", top_k=3, exit_mode="TRAIL6", preempt=True, run_stress=False, perm_n=0, ctx=ctx)
    assert res3["config"]["slot_mode"] == "EW_BASKET_TOP3"
    assert res3["standalone"]["n_waves"] == 17
    assert res3["standalone"]["n_trades"] == 51
    assert res3["v22_merged"]["n_removed_v22"] == 0
    assert res3["v22_merged"]["n_fangong_executed"] == 5
    # Verify basket multi-leg return equals exact arithmetic mean of its 3 legs
    for tr in res3["v22_merged"]["executed_trades"]:
        assert tr["legs"] is not None and len(tr["legs"]) == 3
        leg_mean = np.mean([lg["ret_pct"] for lg in tr["legs"]])
        assert abs(tr["ret_pct"] - leg_mean) <= 0.02, f"Basket return mismatch: {tr['ret_pct']} vs {leg_mean}"

    # 5. All 8+ exit mode aliases normalize cleanly
    for alias in ("H1_CLOSE", "H2_CLOSE", "H3_CLOSE", "H5_CLOSE", "TRAIL6", "TRAIL8", "H5+TRAIL6", "H5_TRAIL6_EXT58", "破 MA5"):
        mode_n = br.normalize_exit_mode(alias)
        r_tmp = br.evaluate_scorecard_in_v22(p1, "sc_p1_step1", trigger_set="Trig_Union", top_k=1, exit_mode=alias, preempt=True, run_stress=False, perm_n=0, ctx=ctx)
        assert r_tmp["config"]["exit_mode"] == mode_n
        assert r_tmp["v22_merged"]["n_removed_v22"] == 0

    print("ALL BRIDGE UNIT & PARITY TESTS PASSED!")


if __name__ == "__main__":
    test_bridge_parity_and_invariants()

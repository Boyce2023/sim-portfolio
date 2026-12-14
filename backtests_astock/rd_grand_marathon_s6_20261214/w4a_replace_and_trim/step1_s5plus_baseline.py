#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_s5plus_baseline.py — Task 1: Build and verify S5_PLUS clean baseline (T9a/T9b + L2_WEAK_OPEN_M30)."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _w4a_lib import (  # noqa: E402
    FEES,
    build_or_load_s5plus_pools,
    eval_scenario,
    load_track1_fast_ctx,
    run_s5_tier2_forward_mirror,
)


def main() -> None:
    t0 = time.time()
    ctx = load_track1_fast_ctx()
    pools, stk_map = build_or_load_s5plus_pools(ctx)
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]

    v2_0, v3_0 = pools["00_S5_BASE"]
    base_res = {}
    for fb in FEES:
        base_res[fb] = {
            "r2": run_s5_tier2_forward_mirror(base["assets"], v2_0, None, stk_map, ctx["rk_h"], cache["cal_h"], prev_all, rp["hs300_map"], fee_bps=fb, ice_3d_map=rp["ice_3d_max"]),
            "r3": run_s5_tier2_forward_mirror(base["assets"], v3_0, None, stk_map, ctx["rk_l"], cache["cal_l"], prev_all, rp["hs300_map"], fee_bps=fb, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"]),
        }

    rows = []
    order = [
        "00_S5_BASE", "01_S5_T9a", "02_S5_T9b",
        "03_S5_L2_M30", "04_S5_PLUS_T9a_L2M30", "05_S5_PLUS_T9b_L2M30",
    ]
    for tag in order:
        v2_s5, v3_s5 = pools[tag]
        rows.extend(eval_scenario(ctx, stk_map, base_res, v2_s5, v3_s5, None, ctx["rk_h"], ctx["rk_l"], tag, yield_mode="no_yield", target_sid=None, fees=FEES))

    df = pd.DataFrame(rows)
    df.to_csv(CUR / "w4a_s5plus_baseline.csv", index=False)

    # Compact summary printout at 80bps & 120bps
    for fb in (80, 120):
        sub = df[(df["fee_bps"] == fb) & (df["period"].isin(["M2", "P1a", "P2_2025", "P3_2026_OOS", "P4_26H2", "M3"]))]
        piv = sub.pivot(index="tag", columns="period", values="nav").reindex(order)
        mdd = sub.pivot(index="tag", columns="period", values="mdd%").reindex(order)
        stc = sub.pivot(index="tag", columns="period", values="stripCasc_nav").reindex(order)
        casc = sub.pivot(index="tag", columns="period", values="casc_n").reindex(order)
        print(f"\n=== S5_PLUS BASELINE PARITY & ADDITIVITY ({fb}bps) ===")
        for t in order:
            print(
                f"  {t:22s} | M2={piv.loc[t,'M2']:9.2f}x (stC={stc.loc[t,'M2']:9.2f}x c={int(casc.loc[t,'M2'])}) "
                f"P1a={piv.loc[t,'P1a']:8.2f}x | P2={piv.loc[t,'P2_2025']:6.2f}x P3={piv.loc[t,'P3_2026_OOS']:6.2f}x P4={piv.loc[t,'P4_26H2']:5.2f}x "
                f"| M3={piv.loc[t,'M3']:9.2f}x (stC={stc.loc[t,'M3']:9.2f}x c={int(casc.loc[t,'M3'])}) MDD(M2/M3)={mdd.loc[t,'M2']:.2f}%/{mdd.loc[t,'M3']:.2f}%"
            )
    print(f"\n[STEP 1 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

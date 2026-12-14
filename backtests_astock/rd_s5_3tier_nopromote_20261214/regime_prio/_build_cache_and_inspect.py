#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_build_cache_and_inspect.py — Save filtered S5 pools cache & inspect Tier-0 / 20cm ties / untrigs."""
from __future__ import annotations

import pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _rp_atlas_lib as al  # noqa: E402
import _rp_common as rpc  # noqa: E402


def main() -> None:
    t0 = time.time()
    env = rpc.gh.load_track1_env()
    st = env["st"]
    base = st["ctx"]["base"]
    pools = {}
    for bname in ("00_BASE", "BND4_Lean3_Ortho", "BND1_TIERED_HYBRID", "BND2_TIERED_HYBRID"):
        v2, v3 = rpc.get_filtered_pools(env, bname)
        pools[bname] = {"v2": v2, "v3": v3}
    cache_p = rpc.OUT_DIR / "_rp_pools_cache.pkl"
    with open(cache_p, "wb") as f:
        pickle.dump({
            "b2_rk1": st["b2_rk1"], "b3_rk1": st["b3_rk1"],
            "thr_1to2": st["thr_1to2"], "pools": pools,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[CACHE SAVED in {time.time()-t0:.1f}s] {cache_p.stat().st_size/1e6:.2f} MB", flush=True)

    # 1. Inspect L4 vs L1 exact stock ties vs non-ties in 00_BASE
    g2 = al.filter_pit_gates(pools["00_BASE"]["v2"], base, False)
    g3 = al.filter_pit_gates(pools["00_BASE"]["v3"], base, True)
    p = pd.concat([g2, g3], ignore_index=True)
    tr = p[~p["is_untrig"].fillna(False)].copy()
    l4 = tr[tr["sid"] == "s_20cm_l4_v11"].set_index("buy_date")
    l1 = tr[tr["sid"] == "s_20cm_l1_lowopen"].set_index("buy_date")
    cmn = sorted(set(l4.index) & set(l1.index))
    ties = sum(1 for d in cmn if str(l4.loc[d, "code6"]) == str(l1.loc[d, "code6"]))
    print(f"\n=== L4 vs L1 collisions: total={len(cmn)}, same_code6_ties={ties}, diff_code6={len(cmn)-ties} ===")
    for d in cmn:
        r4, r1 = l4.loc[d], l1.loc[d]
        if str(r4["code6"]) != str(r1["code6"]):
            print(f"  DIFF {d} (amt={r4['amt_t1_T']:.2f}T): L4={r4['code6']} {r4['name']} {r4['net_ret']*100:+.2f}% vs L1={r1['code6']} {r1['name']} {r1['net_ret']*100:+.2f}%")

    # 2. Check 5ban_trades & duli20cm_trades collisions across 2025-2026
    t5 = pd.read_parquet(rpc.TRANS / "5ban_trades.parquet")
    t20 = pd.read_parquet(rpc.TRANS / "duli20cm_trades.parquet")
    t5s = t5[t5["actionable_sz_avoid_sw"]].copy()
    t20s = t20[t20["l6b_switch_on"]].copy()
    ov_dts = sorted(set(t5s["buy_date"]) & set(t20s["buy_date"]))
    print(f"\n=== 5ban(SZ_act) vs duli20cm(L6bON) 2025-2026 same-day collisions: {len(ov_dts)} days ===")
    for d in ov_dts:
        sub5 = t5s[t5s["buy_date"] == d].sort_values("amt_yi_sig", ascending=False)
        sub20 = t20s[t20s["buy_date"] == d].sort_values("rank_score", ascending=False)
        r5 = sub5.iloc[0]
        r20 = sub20.iloc[0]
        print(f"  {d} (amt={r5['t1_mkt_t']:.3f}T): 5ban={r5['code6']} {r5['name']} {r5['net_ret_080']*100:+.2f}% (n={len(sub5)}) | d20={r20['code6']} {r20['name']} {r20['net_ret_080']*100:+.2f}% (n={len(sub20)})")


if __name__ == "__main__":
    main()

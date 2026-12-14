#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_verify_auth_g1_5seg.py — Verify all mined AUTH_G1 clues across 5 periods + turnover regime."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _miner_common import OUT_DIR, SIM, eval_dew_spread_5seg, load_mkt_amt_t1_map

G14_DIR = SIM / "backtests_astock/rd_authenticity_5y_20261214/gate1_4"
T1_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track1_family_gate01234"
for _p in (G14_DIR, T1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _g_common import AUTH_PQ, build_auth_lookup, clean_sentinel_cols, collect_needed_keys  # noqa: E402
from _g1_scanner import _make_factor_buckets  # noqa: E402
from _g1_transitions import build_unbiased_transitions  # noqa: E402


def main() -> None:
    t0 = time.time()
    clues = json.loads((OUT_DIR / "_mined_raw_pool.json").read_text(encoding="utf-8"))
    g1_clues = [c for c in clues if c["source"] == "AUTH_G1"]
    f_cols = sorted({c["factor"] for c in g1_clues})
    needed_keys = collect_needed_keys()
    auth = clean_sentinel_cols(pd.read_parquet(AUTH_PQ, columns=["date", "code6"] + f_cols))
    auth["date"] = auth["date"].astype(str).str[:10]
    auth["code6"] = auth["code6"].astype(str).str.zfill(6)
    lu, f_cols = build_auth_lookup(auth, f_cols, "date", needed_keys=needed_keys)
    del auth

    fm = build_unbiased_transitions(lu, f_cols, "buy_date")
    amt_map = load_mkt_amt_t1_map()
    arch_masks = {
        "10cm_1B->2B": fm["grp"] == "10cm_1B->2B",
        "10cm_1B->2B_首阴反包": (fm["grp"] == "10cm_1B->2B") & fm["d0_prev_zt"],
        "10cm_2B->3B": fm["grp"] == "10cm_2B->3B",
        "10cm_3B->4B": fm["grp"] == "10cm_3B->4B",
        "10cm_4B+": fm["grp"] == "10cm_4B+",
        "20cm_1B": fm["grp"] == "20cm_1B",
        "20cm_2B+": fm["grp"] == "20cm_2B+",
    }
    bkt_map: dict[tuple[str, str], Any] = {}
    for fc in f_cols:
        for bn, bfn in _make_factor_buckets(fm, fc):
            bkt_map[(fc, bn)] = bfn(fm).fillna(False).to_numpy(bool)

    verified = []
    for c in g1_clues:
        am = arch_masks.get(c["strategy"])
        bm = bkt_map.get((c["factor"], c["variant"]))
        if am is None or bm is None:
            continue
        sub = fm.loc[am].copy()
        m_sub = bm[am.to_numpy(bool)]
        seg5 = eval_dew_spread_5seg(sub, m_sub, ~m_sub, amt_map, "buy_date", "net_ret_080")
        verified.append({**c, "seg5": seg5})

    (OUT_DIR / "_verified_auth_g1_5seg.json").write_text(json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Verified {len(verified)} AUTH_G1 clues in {time.time()-t0:.1f}s")
    for r in sorted(verified, key=lambda x: x["score"], reverse=True)[:15]:
        s = r["seg5"]
        sp = lambda k: s.get(k, {}).get("sp")
        print(f"  {r['strategy']:14s} | {r['factor']:24s} | {r['variant']:18s} | "
              f"21Q3/24Q4/25/26/26H2: {sp('P1a_21_24Q3')}/{sp('P1b_24Q4')}/{sp('P2_2025')}/{sp('P3_2026OOS')}/{sp('P4_26H2')} "
              f"| AMT(<1.3/ge1.3): {sp('AMT_LT_13T')}/{sp('AMT_GE_13T')} (Y25:{sp('Y25_LT_13T')}/{sp('Y25_GE_13T')})")


if __name__ == "__main__":
    main()

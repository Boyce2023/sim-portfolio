#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2d_verify_registry_5seg.py — Verify mined F004..F039, F061, F066, F075 across 5 periods + turnover regime."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _miner_common import OUT_DIR, load_mkt_amt_t1_map
from _verify_reg_20cm import verify_f061_f075_diffs
from _verify_reg_plugins import verify_reg_plugins


def main() -> None:
    t0 = time.time()
    clues = json.loads((OUT_DIR / "_mined_raw_pool.json").read_text(encoding="utf-8"))
    amt_map = load_mkt_amt_t1_map()
    reg_res = verify_reg_plugins(clues, amt_map)
    diff_res = verify_f061_f075_diffs(amt_map)
    payload = {"reg_plugins": reg_res, "gate5_diffs": diff_res}
    (OUT_DIR / "_verified_registry_5seg.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Verified {len(reg_res)} registry plugin clues + {len(diff_res)} Gate5 diffs in {time.time()-t0:.1f}s")
    for r in reg_res:
        if "g23_5seg" in r:
            s = r["g23_5seg"]
            dn = lambda k: s.get(k, {}).get("d_nav_pct")
            st1 = lambda k: s.get(k, {}).get("st1_d_nav_pct")
            print(f"  [G23] {r['fid']:4s} | {r['strategy']:8s} | {r['variant']:10s} | "
                  f"dn(21Q3/24Q4/25/26/26H2): {dn('P1a_21_24Q3')}/{dn('P1b_24Q4')}/{dn('P2_2025')}/{dn('P3_2026OOS')}/{dn('P4_26H2')} "
                  f"| st1(25/26): {st1('P2_2025')}/{st1('P3_2026OOS')} | AMT(<1.3/ge1.3): {dn('AMT_LT_13T')}/{dn('AMT_GE_13T')}")
    for d in diff_res:
        print(f"  [G5DIFF] {d['fid']} {d['tag']}:", d["diffs_5seg"])


if __name__ == "__main__":
    main()

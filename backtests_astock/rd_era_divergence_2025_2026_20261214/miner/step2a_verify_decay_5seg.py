#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2a_verify_decay_5seg.py — Verify all 32 mined active decay clues across 5 periods + turnover regime."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _miner_common import OUT_DIR
from _verify_decay_10cm import verify_10cm_clues
from _verify_decay_20cm import verify_20cm_clues


def main() -> None:
    t0 = time.time()
    clues = json.loads((OUT_DIR / "_mined_raw_pool.json").read_text(encoding="utf-8"))
    c10 = [c for c in clues if c["source"] == "DECAY_10CM"]
    c20 = [c for c in clues if c["source"] == "DECAY_20CM"]
    res = verify_10cm_clues(c10) + verify_20cm_clues(c20)
    (OUT_DIR / "_verified_decay_5seg.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Verified {len(res)} decay clues in {time.time()-t0:.1f}s")
    for r in res:
        da = r.get("dim_a_5seg", {})
        db = r.get("dim_b_5seg", {})
        def sp(k): return da.get(k, {}).get("sp")
        def dn(k): return db.get(k, {}).get("d_nav_pct")
        print(f"  {r['strategy']:16s} | {r['factor']:26s} | A_sp(21Q3/24Q4/25/26/26H2): "
              f"{sp('P1a_21_24Q3')}/{sp('P1b_24Q4')}/{sp('P2_2025')}/{sp('P3_2026OOS')}/{sp('P4_26H2')} "
              f"| AMT(<1.3/ge1.3): {sp('AMT_LT_13T')}/{sp('AMT_GE_13T')} (Y25:{sp('Y25_LT_13T')}/{sp('Y25_GE_13T')}) "
              f"| B_dn: {dn('P1a_21_24Q3')}/{dn('P1b_24Q4')}/{dn('P2_2025')}/{dn('P3_2026OOS')}/{dn('P4_26H2')}")


if __name__ == "__main__":
    main()

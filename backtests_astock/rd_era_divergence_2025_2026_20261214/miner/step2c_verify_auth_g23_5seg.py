#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2c_verify_auth_g23_5seg.py — Verify mined AUTH_G23 clues across 5 periods + turnover regime."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _miner_common import OUT_DIR, SIM, load_mkt_amt_t1_map
from _verify_auth_g23_10cm import verify_auth_10cm_shigh
from _verify_auth_g23_20cm import verify_auth_20cm

G14_DIR = SIM / "backtests_astock/rd_authenticity_5y_20261214/gate1_4"
T1_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track1_family_gate01234"
for _p in (G14_DIR, T1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _g_common import AUTH_PQ, build_auth_lookup, clean_sentinel_cols, collect_needed_keys, is_binary_series  # noqa: E402
from _g23_helpers import build_strong_day_lookup  # noqa: E402

NEG_KEYS = ("cold", "deny", "neg", "warn", "water", "fake", "ceng", "not_involve", "disclaim", "falsify", "toxic", "clarify", "first_label")
RANK_KEYS = ("_rank", "corr_rank")


def main() -> None:
    t0 = time.time()
    clues = json.loads((OUT_DIR / "_mined_raw_pool.json").read_text(encoding="utf-8"))
    g23_10 = [c for c in clues if c["source"] in ("AUTH_G23_10CM", "AUTH_G23_SHIGH")]
    g23_20 = [c for c in clues if c["source"] == "AUTH_G23_20CM"]
    f_cols = sorted({c["factor"] for c in g23_10 + g23_20})

    needed_keys = collect_needed_keys()
    auth = clean_sentinel_cols(pd.read_parquet(AUTH_PQ, columns=["date", "code6"] + f_cols))
    auth["date"] = auth["date"].astype(str).str[:10]
    auth["code6"] = auth["code6"].astype(str).str.zfill(6)
    f_meta = {c: (is_binary_series(auth[c]), any(k in c.lower() for k in NEG_KEYS), any(k in c.lower() for k in RANK_KEYS)) for c in f_cols}
    lu, f_cols = build_auth_lookup(auth, f_cols, "date", needed_keys=needed_keys)
    del auth

    strong_lu = build_strong_day_lookup()
    amt_map = load_mkt_amt_t1_map()
    res = verify_auth_10cm_shigh(g23_10, lu, f_cols, f_meta, strong_lu, amt_map) + verify_auth_20cm(g23_20, lu, f_cols, f_meta, strong_lu, amt_map)
    (OUT_DIR / "_verified_auth_g23_5seg.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Verified {len(res)} AUTH_G23 clues in {time.time()-t0:.1f}s")
    for r in sorted(res, key=lambda x: x["score"], reverse=True)[:20]:
        s = r["g23_5seg"]
        dn = lambda k: s.get(k, {}).get("d_nav_pct")
        st1 = lambda k: s.get(k, {}).get("st1_d_nav_pct")
        print(f"  {r['strategy']:11s} | {r['factor'][:24]:24s} | {r['variant']:16s} | "
              f"dn(21Q3/24Q4/25/26/26H2): {dn('P1a_21_24Q3')}/{dn('P1b_24Q4')}/{dn('P2_2025')}/{dn('P3_2026OOS')}/{dn('P4_26H2')} "
              f"| st1(25/26): {st1('P2_2025')}/{st1('P3_2026OOS')} | AMT(<1.3/ge1.3): {dn('AMT_LT_13T')}/{dn('AMT_GE_13T')}")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_cb_verify_abn.py — Cross-verify causal A3/A4 space parity vs s44_rules_engine."""
from __future__ import annotations

import pickle
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _cb_common import CACHE_DIR, SIM

sys.path.insert(0, str(SIM / "scripts"))
import s44_rules_engine as eng  # noqa: E402

pkg = pickle.load(open(CACHE_DIR / "_enriched_pools.pkl", "rb"))
df = pkg["sup_c"].sample(min(20, len(pkg["sup_c"])), random_state=42)
max_d10, max_d30 = 0.0, 0.0
for r in df.itertuples(index=False):
    ref = eng.compute_abn_spaces_with_reset(r.code6, str(r.t1_date))
    d10 = abs(float(r.space_10d100_t1) - float(ref["space_10d100"]))
    d30 = abs(float(r.space_30d200_t1) - float(ref["space_30d200"]))
    max_d10, max_d30 = max(max_d10, d10), max(max_d30, d30)
print(f"[VerifyABN] checked={len(df)}, max_d10={max_d10:.4f}, max_d30={max_d30:.4f}")
assert max_d10 < 1e-4 and max_d30 < 1e-4, f"Mismatch: {max_d10}, {max_d30}"

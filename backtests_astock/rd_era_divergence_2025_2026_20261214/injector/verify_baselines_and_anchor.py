#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_baselines_and_anchor.py — Verify all 8 S4.5+F061 5-era baselines & G14_2to3_auth_nf_pen10 anchor across 3 tracks."""
from __future__ import annotations

import json
import sys
import time

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np

from _era_common import INJ_DIR, apply_regime_switch, normalize_pit_21_24
from _era_engines import ALL_STRATS, load_all_engines
from _era_feature_hub import EraFeatureHub


def main() -> None:
    t0 = time.time()
    engines, amt_map = load_all_engines(ALL_STRATS)
    print(f"[Boot] Loaded {len(engines)} S4.5+F061 engines in {time.time()-t0:.1f}s", flush=True)

    # 1. Print 5-era baselines for all 8 strategies
    base_summary = {}
    for s in ALL_STRATS:
        bm = engines[s].base_metrics
        base_summary[s] = bm
        print(
            f"  BASE {s:12s} | 21-24Q3:{bm['21_24Q3_nav80']:7.2f}x(n={bm['21_24Q3_n']:3d})"
            f" | 24Q4:{bm['24Q4_nav80']:5.2f}x(n={bm['24Q4_n']:2d})"
            f" | 2025:{bm['2025_nav80']:6.2f}x(n={bm['2025_n']:2d},st1={bm['2025_st1_nav80']:5.2f}x)"
            f" | 2026:{bm['2026_nav80']:6.2f}x(n={bm['2026_n']:2d},st1={bm['2026_st1_nav80']:5.2f}x)"
            f" | 26H2:{bm['26H2_nav80']:5.2f}x(n={bm['26H2_n']:2d})",
            flush=True,
        )

    # 2. Verify anchor G14_2to3_auth_nf_pen10 across ALL_TIME / AMT_11T..15T / ERA_2025P
    eng23 = engines["2to3"]
    buy_keys = set(zip(eng23.dts_buy.tolist(), eng23.c6s.tolist()))
    sig_keys = set(zip(eng23.dts_sig.tolist(), eng23.c6s.tolist()))
    hub = EraFeatureHub(buy_keys, sig_keys)
    v_auth = hub.get_vector("auth", "auth_tape_nonfin_score", eng23.dts_buy, eng23.dts_sig, eng23.c6s)
    _, low_tail, st = normalize_pit_21_24(v_auth, eng23.dts_buy)
    ortho = eng23.check_ortho(v_auth)
    print(f"\n[Anchor] G14_2to3_auth_nf_pen10: 21-24 q25={st['q25']:.2f}, ortho={ortho}", flush=True)

    raw_delta = np.where(low_tail, -10.0, 0.0)
    anchor_out = {"q25_21_24": st["q25"], "ortho": ortho, "tracks": {}}
    for trk in ("ALL_TIME", "AMT_11T", "AMT_12T", "AMT_13T", "AMT_14T", "AMT_15T", "ERA_2025P"):
        d_tr, _ = apply_regime_switch(raw_delta, None, eng23.dts_buy, eng23.mkt_amt_t1, trk)
        m, _ = eng23.eval_variant(d_tr, None)
        anchor_out["tracks"][trk] = m
        print(
            f"  {trk:10s} | 21-24Q3:{m['21_24Q3_nav80']:7.2f}x(d={m['21_24Q3_drop_n']}/{m['21_24Q3_add_n']})"
            f" | 24Q4:{m['24Q4_nav80']:5.2f}x(d={m['24Q4_drop_n']}/{m['24Q4_add_n']})"
            f" | 2025:{m['2025_nav80']:6.2f}x(st1m={m['2025_st1_marg_ratio']:.3f},d={m['2025_drop_n']}/{m['2025_add_n']})"
            f" | 2026:{m['2026_nav80']:6.2f}x(st1m={m['2026_st1_marg_ratio']:.3f},d={m['2026_drop_n']}/{m['2026_add_n']})"
            f" | 26H2:{m['26H2_nav80']:5.2f}x | 5Y:{m['5Y_nav80']:8.2f}x",
            flush=True,
        )

    (INJ_DIR / "baselines_and_anchor_check.json").write_text(
        json.dumps({"baselines": base_summary, "anchor_G14_2to3": anchor_out}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[Done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()

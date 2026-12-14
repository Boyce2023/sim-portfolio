#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_gate1_to_4_authenticity.py — Standardized Gate 1..4 Audit for 5Y PIT Industry Authenticity."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _g_common import AUTH_PQ, OUT_DIR, RD_DIR, W2A_DIR, build_auth_lookup, clean_sentinel_cols, collect_needed_keys, discover_factor_cols, is_binary_series
from _g1_scanner import run_gate1_scan
from _g1_transitions import build_unbiased_transitions
from _g23_10cm_a import run_1to2_2to3
from _g23_10cm_b import run_3to4_4to5
from _g23_20cm import run_20cm
from _g23_helpers import build_strong_day_lookup
from _g23_shigh import run_shigh
from _g4_ortho import run_gate4_all
import step1_lo_factor_ablation as s1  # noqa: E402
from _s7b_common import REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402

NEG_KEYS = ("cold", "deny", "neg", "warn", "water", "fake", "ceng", "not_involve", "disclaim", "falsify", "toxic", "clarify", "first_label")
RANK_KEYS = ("_rank", "corr_rank")


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 1..4 Audit for Authenticity 5Y PIT")
    ap.add_argument("--gates", default="1,23,4")
    ap.add_argument("--key-on", default="buy_date", choices=["buy_date", "sig_date"])
    args = ap.parse_args()
    gates = {g.strip() for g in args.gates.split(",") if g.strip()}
    t0 = time.time()

    assert AUTH_PQ.exists(), f"Missing {AUTH_PQ}; wait for @data-architect"
    needed_keys = collect_needed_keys() if args.key_on == "buy_date" else None
    auth = clean_sentinel_cols(pd.read_parquet(AUTH_PQ))
    auth["date"] = auth["date"].astype(str).str[:10]
    auth["code6"] = auth["code6"].astype(str).str.zfill(6)
    f_cols = discover_factor_cols(auth)
    f_meta = {
        c: (is_binary_series(auth[c]), any(k in c.lower() for k in NEG_KEYS), any(k in c.lower() for k in RANK_KEYS))
        for c in f_cols
    }
    lu, f_cols = build_auth_lookup(auth, f_cols, "date", needed_keys=needed_keys)
    print(f"[AuthG1-4] Loaded {len(auth):,} rows (indexed {len(lu):,}), {len(f_cols)} factors, key_on={args.key_on} ({time.time()-t0:.1f}s)", flush=True)
    del auth

    summary: dict[str, Any] = {"key_on": args.key_on, "n_factors": len(f_cols), "factors": f_cols, "f_meta": {k: {"is_bin": v[0], "is_neg": v[1], "is_rank": v[2]} for k, v in f_meta.items()}}
    if "1" not in gates and (OUT_DIR / "gate1_4_results.json").exists():
        prev = json.loads((OUT_DIR / "gate1_4_results.json").read_text(encoding="utf-8"))
        if "gate1" in prev:
            summary["gate1"] = prev["gate1"]
    if "1" in gates:
        fm = build_unbiased_transitions(lu, f_cols, args.key_on)
        g1_df, g1_hits = run_gate1_scan(fm, f_cols)
        g1_df.to_csv(OUT_DIR / "gate1_fullmarket.csv", index=False)
        summary["gate1"] = {"n_transitions": len(fm), "n_rows": len(g1_df), "n_robust_hits": len(g1_hits), "robust_hits": g1_hits}
        print(f"  [Gate 1 DONE in {time.time()-t0:.1f}s] transitions={len(fm):,} robust_hits={len(g1_hits)}", flush=True)

    if "23" in gates or "4" in gates:
        strong_lu = build_strong_day_lookup()
        s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
        ra_full = pickle.load(open(REBUILD_PKL, "rb"))
        p_trib = pickle.load(open(TRIB_PKL, "rb"))
        audit_tf = json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
        tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030).get("1to2", [])}
        tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080).get("1to2", [])}
        df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")
        cal_all = [str(d)[:10] for d in s42["cal"]]
        prev_map = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}

        r12, v12, mt12 = run_1to2_2to3(lu, f_cols, f_meta, strong_lu, s42, ra_full, p_trib, tf30_12, tf80_12, df_d18, args.key_on)
        r34, v34, mt34 = run_3to4_4to5(lu, f_cols, f_meta, strong_lu, s42, prev_map, args.key_on)
        r20, v20, mt20, leg_dfs_20 = run_20cm(lu, f_cols, f_meta, strong_lu, args.key_on)
        rsh, vsh, mtsh, hv_ok = run_shigh(lu, f_cols, f_meta, strong_lu, args.key_on)

        pd.DataFrame(r12 + r34).to_csv(OUT_DIR / "gate23_10cm.csv", index=False)
        pd.DataFrame(r20).to_csv(OUT_DIR / "gate23_20cm.csv", index=False)
        pd.DataFrame(rsh).to_csv(OUT_DIR / "gate23_shigh.csv", index=False)
        pd.DataFrame(mt12 + mt34 + mt20 + mtsh).to_csv(OUT_DIR / "gate23_marginal_trades.csv", index=False)
        all_vd = v12 + v34 + v20 + vsh
        summary["gate23"] = {"verdicts": all_vd, "passes": [v for v in all_vd if v["pass"]], "near": [v for v in all_vd if (not v["pass"]) and v["passing_variants"]]}
        print(f"  [Gate 2+3 DONE in {time.time()-t0:.1f}s] passes={len(summary['gate23']['passes'])} near={len(summary['gate23']['near'])}", flush=True)

        if "4" in gates:
            g4_df, g4_sum = run_gate4_all(lu, f_cols, strong_lu, leg_dfs_20, hv_ok, prev_map, args.key_on)
            g4_df.to_csv(OUT_DIR / "gate4_ortho.csv", index=False)
            summary["gate4"] = g4_sum
            print(f"  [Gate 4 DONE in {time.time()-t0:.1f}s] dups={g4_sum['n_dups']}", flush=True)

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT_DIR / "gate1_4_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ALL DONE in {summary['elapsed_sec']}s] -> {OUT_DIR / 'gate1_4_results.json'}", flush=True)


if __name__ == "__main__":
    main()

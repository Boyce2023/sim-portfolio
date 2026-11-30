#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w567a_verify_trunc.py
End-to-end physical 2024-12-31 truncation proof for all 5 S2-W567A Champions:
  - Rebuilds isolated S2-W567A cache AND Wave 6 cache strictly with cutoff=2024-12-31
  - Runs all 5 Champions on truncated environment vs full 10Y trade ledger & NAV
  - Verifies max_abs_nav_diff == 0.0 and trade_mismatches == 0
  - Cleans temporary truncated caches and writes `trunc_20241231_proof_s2_w567a.json`
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w567a_sim_engine import S1_W6_CACHE, S2MktEnv, rss_mb, simulate_s2

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = Path(__file__).resolve().parent
CACHE_BUILDER = OUT_DIR / "s2_w567a_cache_builder.py"
W6_BUILDER = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_crossdomain_master/build_w6_cache.py"


def main() -> None:
    t0 = time.time()
    meta = json.loads((OUT_DIR / "s2_w567a_champions_meta.json").read_text(encoding="utf-8"))
    chosen = meta["chosen_champions"]
    trades_10y = pd.read_csv(OUT_DIR / "s2_w567a_champions_trades_10y.csv")

    trun_s2 = OUT_DIR / "_cache_trunc24"
    trun_w6 = OUT_DIR / "_tmp_w6_trunc24"
    shutil.rmtree(trun_s2, ignore_errors=True)
    shutil.rmtree(trun_w6, ignore_errors=True)

    env_os = dict(os.environ)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env_os[_k] = "1"

    print("[1/3] Building isolated 2024-12-31 truncated S2 & Wave 6 caches...", flush=True)
    subprocess.run([sys.executable, str(CACHE_BUILDER), "--build-only", "--out", str(trun_s2), "--cutoff", "2024-12-31"], check=True, env=env_os)
    subprocess.run([sys.executable, str(W6_BUILDER), "--build-only", "--out", str(trun_w6), "--cutoff", "2024-12-31"], check=True, env=env_os)

    print("[2/3] Verifying zero NAV & closed-trade divergence across all 5 Champions...", flush=True)
    env_full = S2MktEnv(OUT_DIR / "_cache", S1_W6_CACHE)
    full_dates = env_full.dates.copy()
    full_sims = {cid: simulate_s2(env_full, cid, meta["champions"][cid]["cfg"], cost_bps=30) for cid in chosen}
    del env_full
    gc.collect()

    env_trun = S2MktEnv(trun_s2, trun_w6, cutoff_date="2024-12-31")
    T_tr = env_trun.T
    assert np.array_equal(full_dates[:T_tr], env_trun.dates)

    max_nav_diff_all = 0.0
    total_mismatches = 0
    per_champ = {}

    for cid in chosen:
        cfg = meta["champions"][cid]["cfg"]
        sim_f = full_sims[cid]
        sim_t = simulate_s2(env_trun, cid, cfg, cost_bps=30)

        nav_diff = float(np.max(np.abs(sim_f["nav"][:T_tr] - sim_t["nav"][:T_tr])))
        max_nav_diff_all = max(max_nav_diff_all, nav_diff)

        tr_f_full = trades_10y[trades_10y["config_id"] == cid].copy()
        # Closed trades cleanly exited by 2024-12-31 (or excluding EOD_OPEN at 2024-12-31)
        tr_f_sub = tr_f_full[(tr_f_full["exit_date"] <= "2024-12-31") & (tr_f_full["reason"] != "EOD_OPEN")].sort_values(["entry_date", "ticker"]).reset_index(drop=True)
        tr_t_all = sim_t["trades"]
        tr_t_sub = tr_t_all[(tr_t_all["exit_date"] <= "2024-12-31") & (tr_t_all["reason"] != "EOD_OPEN")].sort_values(["entry_date", "ticker"]).reset_index(drop=True)

        mm = 0
        if len(tr_f_sub) != len(tr_t_sub):
            mm += abs(len(tr_f_sub) - len(tr_t_sub)) + 100
        else:
            for col in ("signal_date", "entry_date", "exit_date", "ticker", "reason"):
                mm += int((tr_f_sub[col].astype(str) != tr_t_sub[col].astype(str)).sum())
            mm += int((np.abs(tr_f_sub["ret"].to_numpy(np.float64) - tr_t_sub["ret"].to_numpy(np.float64)) > 1e-12).sum())
            mm += int((np.abs(tr_f_sub["alloc_frac"].to_numpy(np.float64) - tr_t_sub["alloc_frac"].to_numpy(np.float64)) > 1e-9).sum())

        total_mismatches += mm
        per_champ[cid] = {
            "trunc_rows": int(T_tr),
            "closed_trades_matched": int(len(tr_t_sub)),
            "max_abs_nav_diff": nav_diff,
            "trade_mismatches": int(mm),
            "trunc_nav_20241231": round(float(sim_t["nav"][-1]), 6),
        }

    del env_trun, full_sims
    gc.collect()
    shutil.rmtree(trun_s2, ignore_errors=True)
    shutil.rmtree(trun_w6, ignore_errors=True)

    assert max_nav_diff_all == 0.0 and total_mismatches == 0, f"TRUNCATION FAIL: nav_diff={max_nav_diff_all}, mm={total_mismatches}, detail={per_champ}"

    proof = {
        "trunc_date": "2024-12-31",
        "trunc_rows": int(T_tr),
        "champions_verified": len(chosen),
        "trunc_max_abs_diff": float(max_nav_diff_all),
        "max_abs_nav_diff": float(max_nav_diff_all),
        "trade_mismatches": int(total_mismatches),
        "status": "PASS",
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
        "per_champion": per_champ,
    }
    (OUT_DIR / "trunc_20241231_proof_s2_w567a.json").write_text(json.dumps(proof, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[3/3] S2-W567A End-to-End Truncation PASS | 5 Champions x {T_tr} days | max_abs_nav_diff={max_nav_diff_all} | mismatches={total_mismatches} | {proof['elapsed_sec']}s | RSS={proof['peak_rss_mb']} MB", flush=True)


if __name__ == "__main__":
    main()

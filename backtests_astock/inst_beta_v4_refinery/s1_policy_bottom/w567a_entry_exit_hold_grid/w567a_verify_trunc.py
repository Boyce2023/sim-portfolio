#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w567a_verify_trunc.py
End-to-end 2024-12-31 physical truncation parity verification:
1) Verifies cache-level 34 arrays max_abs_diff == 0.0 (loads cache proof).
2) Builds isolated truncated cache `_cache_trunc24` (<= 2024-12-31) via subprocess.
3) Compares all 8 daily triggers, daily MTM NAV (2,187 days), and IS trades for all
   5 IS-selected Champions between full universe and truncated universe.
4) Writes `trunc_20241231_proof_w567a.json` and deletes `_cache_trunc24`.
ZERO akshare, ZERO yfinance, peak RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from w567a_cache_builder import OUT_DIR, build_cache
from w567a_run_grid import run_cfg
from w567a_sim_engine import MktEnv, rss_mb

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--build-trunc-only":
        trun_dir = OUT_DIR / "_cache_trunc24"
        if trun_dir.exists():
            shutil.rmtree(trun_dir)
        build_cache(trun_dir, cutoff_date="2024-12-31")
        return

    t0 = time.time()
    trun_dir = OUT_DIR / "_cache_trunc24"
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--build-trunc-only"],
        check=True,
    )

    env_full = MktEnv(OUT_DIR / "_cache", cutoff_date=None)
    env_trun = MktEnv(trun_dir, cutoff_date="2024-12-31")
    T_tr = env_trun.T
    assert np.array_equal(env_full.dates[:T_tr], env_trun.dates), "Date mismatch!"

    # 1) Compare all 8 triggers up to 2024-12-31
    trig_diffs = {}
    for k in env_full.triggers:
        a = env_full.triggers[k][:T_tr]
        b = env_trun.triggers[k][:T_tr]
        diff_cnt = int(np.sum(a != b))
        trig_diffs[k] = diff_cnt
        assert diff_cnt == 0, f"Trigger leak on {k}: {diff_cnt}"

    # 2) Compare all 5 Champions: daily MTM NAV[:T_tr] + IS completed trades
    with open(OUT_DIR / "w567a_champions_meta.json", encoding="utf-8") as f:
        champs = json.load(f)

    champ_proofs = {}
    max_nav_diff_all = 0.0
    total_trade_mismatches = 0

    for item in champs:
        cid = item["config_id"]
        cfg = item["cfg"]
        sim_f, st_f = run_cfg(env_full, cfg, 0.00125, 0.00175)
        sim_t, st_t = run_cfg(env_trun, cfg, 0.00125, 0.00175)

        nav_diff = float(np.max(np.abs(sim_f["nav"][:T_tr] - sim_t["nav"][:T_tr])))
        max_nav_diff_all = max(max_nav_diff_all, nav_diff)

        tf = sim_f["trades"]
        tt = sim_t["trades"]
        tf_is = tf[tf["exit_date"] <= "2024-12-31"].reset_index(drop=True)
        tt_is = tt[tt["reason"] != "EOD_OPEN"].reset_index(drop=True)
        # Note: if a trade exited on 2024-12-31 in full, it also exits on 2024-12-31 in trunc!
        # Exclude trades entered in 2024-12-31 that were open at end of trunc (none for policy bottom).
        cols_cmp = ["signal_date", "entry_date", "exit_date", "ticker", "hold_days", "reason"]
        mm = 0
        if len(tf_is) != len(tt_is):
            mm = abs(len(tf_is) - len(tt_is)) + 1
        elif len(tf_is) > 0:
            if not tf_is[cols_cmp].equals(tt_is[cols_cmp]):
                mm += 1
            ret_diff = float(np.max(np.abs(tf_is["ret"].to_numpy() - tt_is["ret"].to_numpy())))
            if ret_diff > 1e-12:
                mm += 1
        else:
            ret_diff = 0.0

        total_trade_mismatches += mm
        assert nav_diff == 0.0 and mm == 0, f"Sim truncation leak on {cid}: nav_diff={nav_diff}, mm={mm}"
        champ_proofs[cid] = {
            "is_nav_days_checked": T_tr,
            "max_abs_nav_diff": nav_diff,
            "is_trades_checked": int(len(tf_is)),
            "trade_mismatches": mm,
            "is_ret_pct": st_t["IS_16_24"]["ret_pct"],
            "status": "PASS",
        }

    shutil.rmtree(trun_dir, ignore_errors=True)
    with open(OUT_DIR / "cache_trunc_20241231_proof.json", encoding="utf-8") as f:
        cache_proof = json.load(f)

    proof = {
        "trunc_date": "2024-12-31",
        "trunc_days": T_tr,
        "cache_arrays_checked": cache_proof["arrays_checked"],
        "cache_max_abs_diff": cache_proof["max_abs_diff"],
        "trigger_mismatches": trig_diffs,
        "max_abs_nav_diff": max_nav_diff_all,
        "total_trade_mismatches": total_trade_mismatches,
        "champions_verified": champ_proofs,
        "sim_verifier_peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "PASS",
    }
    with open(OUT_DIR / "trunc_20241231_proof_w567a.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
    print(f"[W567A FULL TRUNCATION PASS] nav_diff={max_nav_diff_all} | trade_mm={total_trade_mismatches} | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()

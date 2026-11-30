#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_pillar_cache.py
Precomputes 8 orthogonal float16 cross-sectional steel sub-pillars from W2A Top 60
(strictly on causal sig_liq[t]) into a2_w2_frontier/_cache_pillars/ and proves
2024-12-31 physical truncation max_abs_diff == 0.0.
ZERO yfinance, ZERO akshare, OMP_NUM_THREADS=1, peak RSS < 1.5 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_frontier_env import FRONTIER_DIR, PILLAR_SPECS, S2FrontierEnv, W2A_CACHE, rss_mb


def build_cache(out_dir: Path, cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Build minimal env without W1A/PM/pillars to compute exact causal sig_liq[t]
    env = S2FrontierEnv(cutoff_date=cutoff_date, load_w1a=False, load_pm=False, load_pillars=False)
    sig_liq = env.sig_liq
    T_ev, N = env.T, env.N
    t_max_w2a = min(T_ev, 2647)

    # Free heavy arrays not needed for ranking
    del env.ao, env.ac_ff, env.fmv, env.pe, env.r5, env.r20, env.ab10, env.ab20, env.buy_ok, env.sell_ok, env.sw1, env.sw2, env.sw3
    gc.collect()

    for p_name, items in PILLAR_SPECS.items():
        mm_out = np.lib.format.open_memmap(str(out_dir / f"{p_name}.npy"), mode="w+", dtype=np.float16, shape=(T_ev, N))
        mm_out[:] = np.float16(0.0)
        acc = np.zeros((T_ev, N), dtype=np.float32)
        w_sum = 0.0
        for fn, wt in items:
            fp = W2A_CACHE / f"{fn}.npy"
            if not fp.exists():
                continue
            mm = np.load(fp, mmap_mode="r")
            for t in range(t_max_w2a):
                m = sig_liq[t]
                if not m.any():
                    continue
                row = np.asarray(mm[t, m], dtype=np.float32)
                fin = np.isfinite(row)
                k_fin = int(fin.sum())
                if k_fin < 20:
                    continue
                xv = row[fin].astype(np.float64)
                if xv.std() <= 1e-9:
                    continue
                rk = rankdata(xv, method="average") / float(k_fin) - 0.5
                cols_fin = np.flatnonzero(m)[fin]
                acc[t, cols_fin] += np.float32(wt * rk)
            w_sum += wt
            del mm
            gc.collect()
        if w_sum > 0:
            acc /= np.float32(w_sum)
        mm_out[:] = acc.astype(np.float16)
        mm_out.flush()
        del acc, mm_out
        gc.collect()

    meta = {
        "cutoff_date": cutoff_date or str(env.dates[-1]),
        "T_ev": int(T_ev),
        "N": int(N),
        "dates": env.dates.tolist(),
        "pillars": list(PILLAR_SPECS.keys()),
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[PillarCache] cutoff={cutoff_date or 'FULL'} T={T_ev} RSS={meta['peak_rss_mb']} MB in {meta['elapsed_sec']}s", flush=True)
    return meta


def verify_trunc() -> None:
    full_dir = FRONTIER_DIR / "_cache_pillars"
    tr_dir = FRONTIER_DIR / "_tmp_pillars_trunc24"
    if tr_dir.exists():
        shutil.rmtree(tr_dir)
    env = dict(os.environ)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[_k] = "1"
    subprocess.run([sys.executable, __file__, "--build-only", "--out", str(full_dir)], check=True, env=env)
    subprocess.run([sys.executable, __file__, "--build-only", "--out", str(tr_dir), "--cutoff", "2024-12-31"], check=True, env=env)

    mf = json.loads((full_dir / "_meta.json").read_text())
    mt = json.loads((tr_dir / "_meta.json").read_text())
    T_tr = int(mt["T_ev"])
    assert mf["dates"][:T_tr] == mt["dates"], "Date mismatch!"
    max_diff = 0.0
    for p in mf["pillars"]:
        af = np.load(full_dir / f"{p}.npy", mmap_mode="r")
        at = np.load(tr_dir / f"{p}.npy", mmap_mode="r")
        d = float(np.max(np.abs(np.asarray(af[:T_tr], np.float32) - np.asarray(at, np.float32))))
        max_diff = max(max_diff, d)
        del af, at
    shutil.rmtree(tr_dir, ignore_errors=True)
    assert max_diff == 0.0, f"PILLAR TRUNCATION LEAK: max_diff={max_diff}"
    proof = {"trunc_date": "2024-12-31", "rows_checked": T_tr, "max_abs_diff": max_diff, "full_rss_mb": mf["peak_rss_mb"], "trunc_rss_mb": mt["peak_rss_mb"], "status": "PASS"}
    (FRONTIER_DIR / "_pillar_trunc_proof.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(f"[PillarCache Truncation PASS] rows={T_tr} max_abs_diff={max_diff} full_RSS={mf['peak_rss_mb']} MB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--out", default=str(FRONTIER_DIR / "_cache_pillars"))
    ap.add_argument("--cutoff", default=None)
    args = ap.parse_args()
    if args.build_only:
        build_cache(Path(args.out), cutoff_date=args.cutoff)
    else:
        verify_trunc()

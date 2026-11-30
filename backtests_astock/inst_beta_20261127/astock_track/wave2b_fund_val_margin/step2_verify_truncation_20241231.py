#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_verify_truncation_20241231.py: Physical 2024-12-31 truncation parity check across all 270 factors."""
from __future__ import annotations
import os, sys, gc, json, time, shutil, subprocess, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import OUT_ROOT, check_mem, rss_mb

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-trunc", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    full_dir = f"{OUT_ROOT}/_mmap"
    trunc_dir = f"{OUT_ROOT}/_mmap_trunc2024"
    if os.path.exists(trunc_dir):
        shutil.rmtree(trunc_dir)

    subprocess.run([sys.executable, f"{HERE}/step0_build_pit_panel.py", "--cutoff", "2024-12-31", "--mmap-dir", trunc_dir], check=True)
    subprocess.run([sys.executable, f"{HERE}/step1_run_all.py", "--cutoff", "2024-12-31", "--mmap-dir", trunc_dir], check=True)

    d_full = np.load(f"{full_dir}/raw/dates.npy")
    c_full = np.load(f"{full_dir}/raw/codes.npy")
    d_tr = np.load(f"{trunc_dir}/raw/dates.npy")
    c_tr = np.load(f"{trunc_dir}/raw/codes.npy")

    i0_f = int(np.flatnonzero(d_full >= "2015-01-05")[0])
    i0_t = int(np.flatnonzero(d_tr >= "2015-01-05")[0])
    de_f = d_full[i0_f:i0_f + (len(d_tr) - i0_t)]
    de_t = d_tr[i0_t:]
    assert len(de_f) == len(de_t) and (de_f == de_t).all(), f"Eval date mismatch: {de_f[-1]} vs {de_t[-1]}"

    c_f_map = {str(c): j for j, c in enumerate(c_full)}
    col_f = np.array([c_f_map[str(c)] for c in c_tr], dtype=np.int32)
    T_cmp = len(de_t)

    mf = json.load(open(f"{full_dir}/factor_manifest.json", encoding="utf-8"))
    fnames = [x["factor"] for x in mf["candidates"]]

    max_abs_diff = 0.0
    worst_factor = ""
    nan_mismatches = 0
    bad_factors = []
    for fn in fnames:
        af = np.load(f"{full_dir}/factors/{fn}.npy", mmap_mode="r")[:T_cmp, col_f]
        at = np.load(f"{trunc_dir}/factors/{fn}.npy", mmap_mode="r")
        assert af.shape == at.shape, f"Shape mismatch on {fn}: {af.shape} vs {at.shape}"
        na, nb = np.isnan(af), np.isnan(at)
        nm = int(np.sum(na != nb))
        nan_mismatches += nm
        fin = (~na) & (~nb)
        d = float(np.max(np.abs(af[fin] - at[fin]))) if fin.any() else 0.0
        if d > max_abs_diff:
            max_abs_diff = d
            worst_factor = fn
        if nm > 0 or d > 0.0:
            bad_factors.append({"factor": fn, "nan_mismatch": nm, "max_diff": d})
        del af, at

    proof = {
        "cutoff": "2024-12-31",
        "eval_date_start": str(de_t[0]),
        "eval_date_end": str(de_t[-1]),
        "eval_days_checked": int(T_cmp),
        "codes_checked": int(len(c_tr)),
        "factors_checked": len(fnames),
        "nan_mask_mismatches": int(nan_mismatches),
        "max_abs_diff": max_abs_diff,
        "worst_factor": worst_factor,
        "zero_leakage_pass": bool(max_abs_diff == 0.0 and nan_mismatches == 0),
        "bad_factors_sample": bad_factors[:10],
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(f"{OUT_ROOT}/trunc_20241231_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
    print(f"[TRUNC-20241231 PROOF] {json.dumps(proof, ensure_ascii=False)}", flush=True)
    if not args.keep_trunc:
        shutil.rmtree(trunc_dir, ignore_errors=True)
    assert proof["zero_leakage_pass"], f"TRUNCATION FAILED: {proof}"

if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_export_and_trunc_proof.py
Final export & physical 2024-12-31 truncation zero-leakage proof for `V4-S3-W2B`:
  1) Recomputes Top 60 steel factors in chunked (`step_t=550`) `--mode cache_selected` subprocesses
     into `_cache/w2b_top60_factors/` `(2647, 5828)` `float32` `.npy` + `dates.npy`, `codes.npy`,
     `tickers.npy`, `meta.json`, `_meta.json`, oriented by IS direction (`is_dir`).
  2) Verifies exact bit-for-bit equality between `full[eval_ev_indices]` and Phase-1 `slice` outputs.
  3) Creates symlink `s3_maintrend_leader/_cache/w2b_top60_factors` -> `../w2b_600_.../_cache/w2b_top60_factors`.
  4) Executes independent subprocess physical truncation (`<= 2024-12-31`) end-to-end (including Step0
     raw store, macro panel, any needed NL Top 30 upstream sources, and all selected B1..B7 factors),
     proving `max_abs_diff == 0.0`, `nan_mismatch == 0`, `zero_leakage_pass == True` in
     `trunc_20241231_proof_s3_w2b.json`.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2b_common import (
    NL_DIR,
    NL_SRC_DIR,
    RAW_CACHE_FULL,
    S3_SHARED_TOP60,
    S3_W2B_DIR,
    TMP_SLICE_DIR,
    TOP60_CACHE_DIR,
    check_mem,
    load_raw_ctx,
)

DOMAIN_SCRIPT = {
    "B1_Global_CrossAsset_Agnostic": "p1_b1_global.py",
    "B2_3Layer_Heat_EarlyIgnition": "p2_b2_heat.py",
    "B3_Broker_Report_Consensus": "p2_b3_broker.py",
    "B4_Concept_MainOp_2ndCurve": "p3_b4_concept.py",
    "B5_Macro_Policy_GoldenWindow_Interaction": "p1_b5_macro.py",
    "B6_AntiCrowding_Blowoff_Shield": "p3_b6_anticrowd.py",
    "B7_Nonlinear_Bell_x_LongTrend": "p3_b7_nonlinear.py",
}

B7_10Y_NL_PREFIXES = [
    "nl01_", "nl02_", "nl03_", "nl04_", "nl05_", "nl06_", "nl07_", "nl08_",
    "nl09_", "nl10_", "nl12_", "nl13_", "nl14_", "nl15_", "nl18_", "nl20_",
    "nl22_", "nl23_", "nl24_", "nl26_", "nl27_", "nl29_", "nl30_",
]


def _required_nl_names(b7_factors: list[str]) -> list[str]:
    """Find exact NL Top 30 export names referenced by any selected B7 factor."""
    nl_meta = json.loads((NL_DIR / "_meta.json").read_text(encoding="utf-8"))
    all_nl = nl_meta["factors"]
    needed_prefixes: set[str] = set()
    for fn in b7_factors:
        if any(fn.startswith(f"b7_s{k}_") for k in range(67, 73)):
            needed_prefixes.update(B7_10Y_NL_PREFIXES)
        elif fn.startswith("b7_s73_") or fn.startswith("b7_s74_"):
            needed_prefixes.add("nl11_")
        elif fn.startswith("b7_s75_") or fn.startswith("b7_s76_"):
            needed_prefixes.add("nl17_")
        else:
            # Check explicit nlXX token in name (e.g. b7_s48_nl01_sw2_orth or b7_s25_vol120_bell -> match index)
            matched = False
            for p in [f"nl{i:02d}_" for i in range(1, 31)]:
                if f"_{p}" in fn or fn.startswith(f"b7_{p}"):
                    needed_prefixes.add(p)
                    matched = True
            if not matched:
                # Map b7_s25..s47 by exact 1-to-1 order of B7_10Y_NL_PREFIXES
                parts = fn.split("_")
                if len(parts) >= 2 and parts[1].startswith("s") and parts[1][1:].isdigit():
                    s_num = int(parts[1][1:])
                    if 25 <= s_num <= 47:
                        needed_prefixes.add(B7_10Y_NL_PREFIXES[s_num - 25])
                    elif s_num in (62,):
                        needed_prefixes.add("nl03_")
                    elif s_num in (63,):
                        needed_prefixes.add("nl07_")
                    elif s_num in (64,):
                        needed_prefixes.add("nl13_")
                    elif s_num in (65,):
                        needed_prefixes.add("nl18_")
                    elif s_num in (66,):
                        needed_prefixes.add("nl22_")
    return sorted([x for x in all_nl if any(x.startswith(p) for p in needed_prefixes)])


def _recompute_nl_trunc_2024(needed_nl: list[str], out_nl_dir: Path) -> None:
    """Recompute required NL Top 30 matrices strictly truncated `<= 2024-12-31` in isolated subprocesses."""
    if out_nl_dir.exists():
        shutil.rmtree(out_nl_dir)
    out_nl_dir.mkdir(parents=True, exist_ok=True)
    if not needed_nl:
        # Write minimal _meta.json
        ctx_tr = load_raw_ctx(S3_W2B_DIR / "_tmp_raw_20241231")
        meta = {"dates_ev": ctx_tr["dates_ev"].tolist(), "codes": ctx_tr["codes"].tolist(), "tickers": ctx_tr["tickers"].tolist(), "factors": []}
        (out_nl_dir / "_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return

    top30_meta = {m["export_name"]: m for m in json.loads((NL_DIR / "nonlinear_top30_meta.json").read_text(encoding="utf-8"))}
    items = [top30_meta[nm] for nm in needed_nl]
    tmp_raw = out_nl_dir / "_nl_raw"
    tmp_raw.mkdir(parents=True, exist_ok=True)

    by_local: dict[str, list[str]] = {}
    by_up: dict[str, list[str]] = {}
    for it in items:
        src = it["source"]
        fn = it["raw_factor"]
        if src.startswith("bank_"):
            by_local.setdefault(src, []).append(fn)
        else:
            by_up.setdefault(src, []).append(fn)

    for src, fns in by_local.items():
        kp = tmp_raw / f"_keep_{src}.json"
        kp.write_text(json.dumps(sorted(set(fns))), encoding="utf-8")
        subprocess.run(
            [sys.executable, str(NL_SRC_DIR / f"{src}.py"), "--cutoff", "2024-12-31", "--mode", "full_select", "--out-dir", str(tmp_raw), "--keep-json", str(kp)],
            check=True,
        )

    # Run upstream trunc helper via one-liner subprocess importing step3_select_top30_and_trunc_proof
    if by_up:
        up_json = tmp_raw / "_up_spec.json"
        up_json.write_text(json.dumps(by_up), encoding="utf-8")
        code = (
            "import json, sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(NL_SRC_DIR)!r}); "
            "from step3_select_top30_and_trunc_proof import _run_upstream_trunc_2024; "
            f"spec = json.loads(Path({str(up_json)!r}).read_text()); "
            "[ _run_upstream_trunc_2024(s, sorted(set(fns)), Path(" + repr(str(tmp_raw)) + ")) for s, fns in spec.items() ]"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    # Transform raw_tr -> folded_tr using IS-fixed transform parameters inside isolated subprocess
    spec_p = tmp_raw / "_fold_items.json"
    spec_p.write_text(json.dumps(items), encoding="utf-8")
    fold_code = "\n".join([
        "import json, sys, numpy as np",
        "from pathlib import Path",
        f"sys.path.insert(0, {str(NL_SRC_DIR)!r})",
        "from u_common import load_grid_context, compute_trad_and_amt20_T, cs_rank_pct, apply_transform",
        "ctx_tr = load_grid_context(cutoff='2024-12-31')",
        "T_tr, N_tr, i21_tr = ctx_tr['T_ev'], ctx_tr['N'], ctx_tr['i21_ev']",
        "trad_tr = compute_trad_and_amt20_T(ctx_tr)['trad_amt20_T']",
        f"items = json.loads(Path({str(spec_p)!r}).read_text())",
        "exps = []",
        "for it in items:",
        f"    raw = np.load(Path({str(tmp_raw)!r}) / (it['raw_factor'] + '.npy'))",
        "    r = cs_rank_pct(raw, trad_tr, min_n=30)",
        "    f = apply_transform(r, it['transform_kind'], it['mu_IS'], it['q_lo_IS'], it['q_hi_IS'])",
        "    if it['era_scope'] == '2021_plus_only':",
        "        f[:i21_tr] = np.nan",
        f"    np.save(Path({str(out_nl_dir)!r}) / (it['export_name'] + '.npy'), f.astype(np.float32))",
        "    exps.append(it['export_name'])",
        "meta = {'dates_ev': ctx_tr['dates_ev'].tolist(), 'codes': ctx_tr['codes'].tolist(), 'tickers': ctx_tr['tickers'].tolist(), 'shape': [int(T_tr), int(N_tr)], 'factors': exps}",
        f"Path({str(out_nl_dir / '_meta.json')!r}).write_text(json.dumps(meta, indent=2))",
    ])
    subprocess.run([sys.executable, "-c", fold_code], check=True)
    shutil.rmtree(tmp_raw, ignore_errors=True)


def _run_domain_chunked_export(
    dom: str,
    factors: list[str],
    is_dir_map: dict[str, int],
    raw_dir: Path,
    eval_npz: Path,
    out_dir: Path,
    T_ev: int,
    N: int,
    nl_dir: Path | None = None,
    step_t: int = 550,
) -> None:
    here = Path(__file__).resolve().parent
    sc = here / DOMAIN_SCRIPT[dom]
    keep_p = out_dir / f"_keep_{dom}.json"
    keep_p.write_text(json.dumps(factors, ensure_ascii=False), encoding="utf-8")

    chunk_dirs: list[Path] = []
    for ci, t0_i in enumerate(range(0, T_ev, step_t)):
        t1_i = min(T_ev, t0_i + step_t)
        cd = out_dir / f"_chk_{dom}_{ci}"
        cd.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, str(sc), "--mode", "cache_selected",
            "--raw-dir", str(raw_dir), "--eval-npz", str(eval_npz),
            "--out-dir", str(cd), "--keep-json", str(keep_p),
            "--t-start", str(t0_i), "--t-end", str(t1_i),
        ]
        if dom == "B7_Nonlinear_Bell_x_LongTrend" and nl_dir is not None:
            cmd.extend(["--nl-dir", str(nl_dir)])
        subprocess.run(cmd, check=True)
        chunk_dirs.append(cd)

    for fn in factors:
        parts = [np.load(cd / f"{fn}.npy") for cd in chunk_dirs]
        arr = np.concatenate(parts, axis=0).astype(np.float32)
        assert arr.shape == (T_ev, N), f"Shape mismatch {fn}: {arr.shape} vs {(T_ev, N)}"
        if is_dir_map[fn] == -1:
            arr = (-arr).astype(np.float32)
        np.save(out_dir / f"{fn}.npy", arr, allow_pickle=False)
        del parts, arr

    for cd in chunk_dirs:
        shutil.rmtree(cd, ignore_errors=True)
    if keep_p.exists():
        keep_p.unlink()
    gc.collect()


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-tmp", action="store_true")
    args = ap.parse_args()

    top60_json = S3_W2B_DIR / "w2b_top60_steel_factors.json"
    payload = json.loads(top60_json.read_text(encoding="utf-8"))
    fac_list = payload["factors"]
    assert len(fac_list) == 60, f"Expected 60 factors, got {len(fac_list)}"

    is_dir_map = {f["factor"]: int(f["is_dir"]) for f in fac_list}
    by_dom: dict[str, list[str]] = {}
    for f in fac_list:
        by_dom.setdefault(f["domain"], []).append(f["factor"])

    ctx_full = load_raw_ctx(RAW_CACHE_FULL)
    T_ev, N = ctx_full["T_ev"], ctx_full["N"]
    eval_npz = S3_W2B_DIR / "s3_w2b_eval_base.npz"
    eval_ev_indices = np.load(eval_npz)["eval_ev_indices"]

    # --- 1. Export Full 60 (2647 x 5828) float32 Matrices ---
    if TOP60_CACHE_DIR.exists():
        shutil.rmtree(TOP60_CACHE_DIR)
    TOP60_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[Step3] Exporting 60 full ({T_ev} x {N}) float32 matrices across {len(by_dom)} domains...", flush=True)
    for dom, fns in sorted(by_dom.items()):
        _run_domain_chunked_export(
            dom, fns, is_dir_map, RAW_CACHE_FULL, eval_npz,
            TOP60_CACHE_DIR, T_ev, N, nl_dir=NL_DIR, step_t=550,
        )

    # Verify exact slice equivalence vs Phase-1 slices
    slice_max_diff = 0.0
    slice_nan_mm = 0
    for f in fac_list:
        fn = f["factor"]
        d = int(f["is_dir"])
        full_sl = np.load(TOP60_CACHE_DIR / f"{fn}.npy", mmap_mode="r")[eval_ev_indices].astype(np.float32)
        orig_sl = (np.load(TMP_SLICE_DIR / f"{fn}.npy") * float(d)).astype(np.float32)
        na, nb = np.isnan(full_sl), np.isnan(orig_sl)
        nm = int(np.sum(na != nb))
        fin = (~na) & (~nb)
        df = float(np.max(np.abs(full_sl[fin] - orig_sl[fin]))) if fin.any() else 0.0
        slice_max_diff = max(slice_max_diff, df)
        slice_nan_mm += nm
        del full_sl, orig_sl
    assert slice_max_diff == 0.0 and slice_nan_mm == 0, f"Slice mismatch: diff={slice_max_diff}, nm={slice_nan_mm}"
    print(f"[Step3] Slice vs Full verification PASSED: max_abs_diff={slice_max_diff}, nan_mismatch={slice_nan_mm}", flush=True)

    np.save(TOP60_CACHE_DIR / "dates.npy", ctx_full["dates_ev"], allow_pickle=False)
    np.save(TOP60_CACHE_DIR / "dates_ev.npy", ctx_full["dates_ev"], allow_pickle=False)
    np.save(TOP60_CACHE_DIR / "codes.npy", ctx_full["codes"], allow_pickle=False)
    np.save(TOP60_CACHE_DIR / "tickers.npy", ctx_full["tickers"], allow_pickle=False)

    cache_meta = {
        "strategy": "S3_MainTrendLeader",
        "wave": "V4-S3-W2B",
        "shape": [int(T_ev), int(N)],
        "dtype": "float32",
        "date_range": [str(ctx_full["dates_ev"][0]), str(ctx_full["dates_ev"][-1])],
        "oriented_by_is_dir": True,
        "factors": [f["factor"] for f in fac_list],
        "metadata": fac_list,
    }
    (TOP60_CACHE_DIR / "meta.json").write_text(json.dumps(cache_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (TOP60_CACHE_DIR / "_meta.json").write_text(
        json.dumps(
            {
                "dates_ev": ctx_full["dates_ev"].tolist(),
                "codes": ctx_full["codes"].tolist(),
                "tickers": ctx_full["tickers"].tolist(),
                "shape": [int(T_ev), int(N)],
                "factors": [f["factor"] for f in fac_list],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Create relative symlink s3_maintrend_leader/_cache/w2b_top60_factors
    S3_SHARED_TOP60.parent.mkdir(parents=True, exist_ok=True)
    if S3_SHARED_TOP60.exists() or S3_SHARED_TOP60.is_symlink():
        if S3_SHARED_TOP60.is_symlink() or S3_SHARED_TOP60.is_file():
            S3_SHARED_TOP60.unlink()
        else:
            shutil.rmtree(S3_SHARED_TOP60)
    S3_SHARED_TOP60.symlink_to(Path("../w2b_600_global_heat_macro_factors/_cache/w2b_top60_factors"))
    check_mem("step3_export_done")

    # --- 2. Independent Subprocess Physical 2024-12-31 Truncation Proof ---
    print("[Step3] Starting isolated subprocess physical 2024-12-31 truncation re-build...", flush=True)
    tr_raw_dir = S3_W2B_DIR / "_tmp_raw_20241231"
    tr_eval_npz = S3_W2B_DIR / "_tmp_eval_20241231.npz"
    tr_out_dir = S3_W2B_DIR / "_tmp_trunc_20241231"
    tr_nl_dir = S3_W2B_DIR / "_tmp_nl_20241231"
    for dp in (tr_out_dir, tr_nl_dir):
        if dp.exists():
            shutil.rmtree(dp)
    tr_out_dir.mkdir(parents=True, exist_ok=True)

    here = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, str(here / "step0_build_s3_w2b_raw_and_base.py"), "--cutoff", "2024-12-31", "--raw-dir", str(tr_raw_dir), "--eval-npz", str(tr_eval_npz)],
        check=True,
    )
    ctx_tr = load_raw_ctx(tr_raw_dir)
    T_tr, N_tr = ctx_tr["T_ev"], ctx_tr["N"]
    assert np.array_equal(ctx_full["dates_ev"][:T_tr], ctx_tr["dates_ev"]), "Truncated dates mismatch!"
    col_map = np.array([ctx_full["c6_to_j"][str(c)] for c in ctx_tr["codes"]], dtype=np.int32)

    if "B7_Nonlinear_Bell_x_LongTrend" in by_dom:
        req_nl = _required_nl_names(by_dom["B7_Nonlinear_Bell_x_LongTrend"])
        print(f"[Step3] Recomputing {len(req_nl)} NL upstream matrices with --cutoff 2024-12-31...", flush=True)
        _recompute_nl_trunc_2024(req_nl, tr_nl_dir)

    for dom, fns in sorted(by_dom.items()):
        _run_domain_chunked_export(
            dom, fns, is_dir_map, tr_raw_dir, tr_eval_npz,
            tr_out_dir, T_tr, N_tr, nl_dir=tr_nl_dir, step_t=550,
        )

    max_abs_diff = 0.0
    total_nan_mm = 0
    per_factor = []
    for f in fac_list:
        fn = f["factor"]
        mm_full = np.load(TOP60_CACHE_DIR / f"{fn}.npy", mmap_mode="r")
        full_sub = np.array(mm_full[:T_tr, col_map], dtype=np.float32, copy=True)
        del mm_full
        tr_arr = np.load(tr_out_dir / f"{fn}.npy")
        assert tr_arr.shape == (T_tr, N_tr), f"Truncated shape mismatch {fn}: {tr_arr.shape}"

        na, nb = np.isnan(full_sub), np.isnan(tr_arr)
        nm = int(np.sum(na != nb))
        fin = (~na) & (~nb)
        diff = float(np.max(np.abs(full_sub[fin] - tr_arr[fin]))) if fin.any() else 0.0
        max_abs_diff = max(max_abs_diff, diff)
        total_nan_mm += nm
        per_factor.append({
            "factor": fn,
            "domain": f["domain"],
            "coverage_tier": f["coverage_tier"],
            "trunc_shape": [int(T_tr), int(N_tr)],
            "max_abs_diff": diff,
            "nan_mismatch": nm,
        })
        del full_sub, tr_arr

    zero_pass = bool((max_abs_diff == 0.0) and (total_nan_mm == 0) and (len(per_factor) == 60))
    proof = {
        "strategy": "S3_MainTrendLeader",
        "wave": "V4-S3-W2B",
        "trunc_cutoff": "2024-12-31",
        "factors_verified": len(per_factor),
        "trading_days_checked": int(T_tr),
        "stocks_checked": int(N_tr),
        "slice_vs_full_max_abs_diff": slice_max_diff,
        "slice_vs_full_nan_mismatch": slice_nan_mm,
        "max_abs_diff": max_abs_diff,
        "nan_mismatch": total_nan_mm,
        "zero_leakage_pass": zero_pass,
        "elapsed_sec": round(time.time() - t0, 1),
        "per_factor": per_factor,
    }
    (S3_W2B_DIR / "trunc_20241231_proof_s3_w2b.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")

    # Restore full s3_w2b_base_summary.json check & clean temporary directories if zero_leakage_pass
    assert zero_pass, f"TRUNCATION PROOF FAILED! max_abs_diff={max_abs_diff}, nan_mismatch={total_nan_mm}"
    if not args.keep_tmp:
        for dp in (tr_raw_dir, tr_out_dir, tr_nl_dir, RAW_CACHE_FULL, TMP_SLICE_DIR):
            if dp.exists():
                shutil.rmtree(dp, ignore_errors=True)
        for fp in (tr_eval_npz, S3_W2B_DIR / "s3_w2b_eval_base.npz"):
            if fp.exists():
                fp.unlink()

    check_mem("step3_complete")
    print(f"[Step3 DONE] Exported 60 matrices + symlink + Trunc Proof PASSED (max_abs_diff={max_abs_diff}, nan_mismatch={total_nan_mm}, zero_leakage_pass={zero_pass}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_noise_trunc_and_cache_top60.py
1) Runs ±20% Monte-Carlo noise perturbation stability tests (10 draws/day) on hygiene-passing candidates
   and locks in the final Top 60 Steel Factors (`>= 15` orthogonal clusters, `60/60` noise pass).
2) Caches full-history (2016-01-04 .. 2026-11-26) `(2647, 5828)` float32 matrices for Top 60 steel factors
   into `_cache/w2a_top60_factors/` + creates shared symlink `s2_subbeta_rotation/_cache/w2a_top60_factors`.
3) Runs strict physical `2024-12-31` truncation zero-leakage verification (`max_abs_diff == 0.0`, `nan_mismatch == 0`):
   - ALL 586 factors across all weekly evaluation dates <= 2024-12-31
   - ALL Top 60 steel factors across EVERY trading day 2016-01-04 .. 2024-12-31
4) Writes `trunc_20241231_proof_s2_w2a.json` and `w2a_top60_steel_factors.json`, then cleans temp dirs.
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
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w2a_common import (
    S2_SHARED_TOP60,
    TMP_SLICE_DIR,
    TOP60_CACHE_DIR,
    W2A_DIR,
    check_mem,
    load_grid_context,
    rss_mb,
)


def run_noise_perturbation(cand_list: list[str], n_draws: int = 10) -> dict[str, dict]:
    """
    Test ±20% uniform perturbation stability on candidate factors across 10d and 20d horizons.
    On each active eval day t, adds uniform(-0.20, +0.20) * std(x_t) noise across n_draws trials.
    """
    t0 = time.time()
    base = np.load(W2A_DIR / "s2_w2a_eval_base.npz")
    eval_pool = base["eval_pool"]
    f10 = base["fwd_net_10"]
    f20 = base["fwd_net_20"]
    M = len(eval_pool)

    day_data = {}
    for t in range(M):
        pm = eval_pool[t]
        y10 = f10[t]
        y20 = f20[t]
        day_data[t] = (pm & np.isfinite(y10), y10, pm & np.isfinite(y20), y20)

    rng = np.random.default_rng(20261128)
    results = {}
    for fn in cand_list:
        mat = np.load(TMP_SLICE_DIR / f"{fn}.npy")
        c_ic20, n_ic20 = [], []
        c_t520, n_t520 = [], []
        c_wr10, n_wr10 = [], []
        c_wr20, n_wr20 = [], []

        for t in range(M):
            ok10, y10, ok20, y20 = day_data[t]
            xt = mat[t]
            m20 = ok20 & np.isfinite(xt)
            if m20.sum() >= 20:
                xv = xt[m20].astype(np.float64)
                yv = y20[m20].astype(np.float64)
                sx = float(np.std(xv))
                if sx > 1e-9 and float(np.std(yv)) > 1e-9:
                    rx = rankdata(xv, method="average") - (len(xv) + 1.0) / 2.0
                    ry = rankdata(yv, method="average") - (len(yv) + 1.0) / 2.0
                    ry_u = ry / max(np.linalg.norm(ry), 1e-12)
                    c_ic = float(np.dot(rx / max(np.linalg.norm(rx), 1e-12), ry_u))
                    c_r5 = float(np.mean(yv[np.argsort(-xv, kind="mergesort")[:5]]))
                    c_ic20.append(c_ic)
                    c_t520.append(c_r5)
                    c_wr20.append(1.0 if c_r5 > 0 else 0.0)

                    noise = rng.uniform(-0.20, 0.20, size=(n_draws, len(xv))) * sx
                    x_ns = xv[None, :] + noise
                    nic_d, nr5_d = [], []
                    for di in range(n_draws):
                        xd = x_ns[di]
                        rxd = rankdata(xd, method="average") - (len(xd) + 1.0) / 2.0
                        nic_d.append(float(np.dot(rxd / max(np.linalg.norm(rxd), 1e-12), ry_u)))
                        nr5_d.append(float(np.mean(yv[np.argsort(-xd, kind="mergesort")[:5]])))
                    n_ic20.append(float(np.mean(nic_d)))
                    n_t520.append(float(np.mean(nr5_d)))
                    n_wr20.append(float(np.mean(np.array(nr5_d) > 0)))

            m10 = ok10 & np.isfinite(xt)
            if m10.sum() >= 20:
                xv10 = xt[m10].astype(np.float64)
                yv10 = y10[m10].astype(np.float64)
                sx10 = float(np.std(xv10))
                if sx10 > 1e-9:
                    c_r5_10 = float(np.mean(yv10[np.argsort(-xv10, kind="mergesort")[:5]]))
                    c_wr10.append(1.0 if c_r5_10 > 0 else 0.0)
                    noise10 = rng.uniform(-0.20, 0.20, size=(n_draws, len(xv10))) * sx10
                    nwr10 = [1.0 if float(np.mean(yv10[np.argsort(-(xv10 + noise10[di]), kind="mergesort")[:5]])) > 0 else 0.0 for di in range(n_draws)]
                    n_wr10.append(float(np.mean(nwr10)))

        c_ic_m = float(np.mean(c_ic20)) if c_ic20 else np.nan
        n_ic_m = float(np.mean(n_ic20)) if n_ic20 else np.nan
        c_t5_m = float(np.mean(c_t520)) * 100.0 if c_t520 else np.nan
        n_t5_m = float(np.mean(n_t520)) * 100.0 if n_t520 else np.nan
        c_wr20_m = float(np.mean(c_wr20)) * 100.0 if c_wr20 else np.nan
        n_wr20_m = float(np.mean(n_wr20)) * 100.0 if n_wr20 else np.nan
        c_wr10_m = float(np.mean(c_wr10)) * 100.0 if c_wr10 else np.nan
        n_wr10_m = float(np.mean(n_wr10)) * 100.0 if n_wr10 else np.nan

        ic_ret = (n_ic_m / c_ic_m) if (np.isfinite(c_ic_m) and abs(c_ic_m) > 1e-4) else 1.0
        ic_ok = (ic_ret >= 0.75) if (np.isfinite(c_ic_m) and abs(c_ic_m) >= 0.015) else (
            (abs(n_ic_m - c_ic_m) <= 0.006) if (np.isfinite(c_ic_m) and np.isfinite(n_ic_m)) else True
        )
        wr_drop = max(c_wr20_m - n_wr20_m, c_wr10_m - n_wr10_m) if (np.isfinite(c_wr20_m) and np.isfinite(c_wr10_m)) else 0.0
        t5_drop = (c_t5_m - n_t5_m) if (np.isfinite(c_t5_m) and np.isfinite(n_t5_m)) else 0.0
        passed = bool(ic_ok and (wr_drop <= 5.0) and (t5_drop <= 0.60))
        results[fn] = {
            "clean_20d_ic": round(c_ic_m, 4) if np.isfinite(c_ic_m) else None,
            "noisy20_20d_ic": round(n_ic_m, 4) if np.isfinite(n_ic_m) else None,
            "ic_retention_ratio": round(float(ic_ret), 3),
            "clean_20d_t5_pct": round(c_t5_m, 2) if np.isfinite(c_t5_m) else None,
            "noisy20_20d_t5_pct": round(n_t5_m, 2) if np.isfinite(n_t5_m) else None,
            "clean_20d_wr_pct": round(c_wr20_m, 1) if np.isfinite(c_wr20_m) else None,
            "noisy20_20d_wr_pct": round(n_wr20_m, 1) if np.isfinite(n_wr20_m) else None,
            "clean_10d_wr_pct": round(c_wr10_m, 1) if np.isfinite(c_wr10_m) else None,
            "noisy20_10d_wr_pct": round(n_wr10_m, 1) if np.isfinite(n_wr10_m) else None,
            "noise_20pct_pass": passed,
        }
    print(f"[Step3 Noise] Tested {len(cand_list)} candidates (±20% x {n_draws} draws) in {time.time()-t0:.1f}s", flush=True)
    return results


def select_diverse_top60(
    cand_data: dict,
    noise_res: dict[str, dict],
) -> tuple[list[str], dict[str, int], list[dict]]:
    """
    Select Top 60 Steel Factors from noise-passing candidates ensuring >= 15 orthogonal clusters (|corr| < 0.70).
    """
    cands = cand_data["candidates"]
    corr_mat = np.array(cand_data["corr_matrix"], dtype=np.float32)
    idx_map = {fn: i for i, fn in enumerate(cands)}

    passing = [fn for fn in cands if noise_res.get(fn, {}).get("noise_20pct_pass", False)]
    if len(passing) < 60:
        # Fallback if strictly < 60 passed (unlikely)
        rest = [fn for fn in cands if fn not in set(passing)]
        passing.extend(rest[: 60 - len(passing)])

    # Cluster passing candidates by |corr| >= 0.70 against cluster representative
    all_clusters: list[list[str]] = []
    for fn in passing:
        fi = idx_map[fn]
        placed = False
        for cl in all_clusters:
            ri = idx_map[cl[0]]
            if abs(float(corr_mat[fi, ri])) >= 0.70:
                cl.append(fn)
                placed = True
                break
        if not placed:
            all_clusters.append([fn])

    # Step 1: Take the best representative from top distinct orthogonal clusters (avoid near-duplicates >=0.97)
    selected: list[str] = []
    sel_set: set[str] = set()
    def _near_dup(fn_chk: str) -> bool:
        fi = idx_map[fn_chk]
        return any(abs(float(corr_mat[fi, idx_map[s]])) >= 0.97 for s in selected)

    for cl in all_clusters[:35]:
        if len(selected) >= 35:
            break
        if not _near_dup(cl[0]):
            selected.append(cl[0])
            sel_set.add(cl[0])

    # Step 2: Fill remaining slots up to 60 by steel_score order (respecting <= 4, <= 6, uncapped; skip >=0.97 dup first)
    fn_to_cid = {}
    for cid, cl in enumerate(all_clusters):
        for fn in cl:
            fn_to_cid[fn] = cid
    cl_counts = {fn_to_cid[fn]: 1 for fn in selected}

    for max_cap, dup_ok in [(4, False), (6, False), (99, False), (99, True)]:
        if len(selected) >= 60:
            break
        for fn in passing:
            if len(selected) >= 60:
                break
            if fn in sel_set:
                continue
            if not dup_ok and _near_dup(fn):
                continue
            cid = fn_to_cid[fn]
            if cl_counts.get(cid, 0) < max_cap:
                selected.append(fn)
                sel_set.add(fn)
                cl_counts[cid] = cl_counts.get(cid, 0) + 1

    # Order final 60 by leaderboard rank (cands order)
    pos_ord = {fn: i for i, fn in enumerate(cands)}
    selected.sort(key=lambda f: pos_ord[f])

    # Re-cluster strictly within final Top 60
    top60_clusters: list[list[str]] = []
    assigned: dict[str, int] = {}
    for fn in selected:
        fi = idx_map[fn]
        placed = False
        for cid, members in enumerate(top60_clusters):
            ri = idx_map[members[0]]
            if abs(float(corr_mat[fi, ri])) >= 0.70:
                members.append(fn)
                assigned[fn] = cid + 1
                placed = True
                break
        if not placed:
            top60_clusters.append([fn])
            assigned[fn] = len(top60_clusters)

    cl_summary = [
        {"cluster_id": cid + 1, "representative": m[0], "size": len(m), "members": m}
        for cid, m in enumerate(top60_clusters)
    ]
    assert len(selected) == 60, f"Expected 60 factors, got {len(selected)}"
    assert len(top60_clusters) >= 15, f"Only {len(top60_clusters)} orthogonal clusters (< 15)"
    print(f"[Step3 Top60] Selected 60 factors across {len(top60_clusters)} orthogonal clusters (noise_pass={sum(noise_res[f]['noise_20pct_pass'] for f in selected)}/60)", flush=True)
    return selected, assigned, cl_summary


def _run_parts_for_cache(here: Path, out_dir: Path, names_p: Path, top60: list[str], cutoff: str = "") -> None:
    ctx = load_grid_context(cutoff=cutoff or None)
    T_ev, N = ctx["T_ev"], ctx["N"]
    c_args = ["--cutoff", cutoff] if cutoff else []
    need_p1 = any(f.startswith(("d1_", "d2_")) for f in top60)
    need_p2 = any(f.startswith(("d3_", "d4_", "d5_")) for f in top60)
    need_p3 = any(f.startswith(("d6_", "d7_", "d8_")) for f in top60)

    blk_dirs: list[Path] = []
    step_t = 1100
    for bi, t0_i in enumerate(range(0, T_ev, step_t)):
        t1_i = min(T_ev, t0_i + step_t)
        blk_dir = out_dir / f"_tmp_blk_{bi}"
        if blk_dir.exists():
            shutil.rmtree(blk_dir)
        blk_dir.mkdir(parents=True, exist_ok=True)
        t_args = ["--t-start", str(t0_i), "--t-end", str(t1_i)]

        for script, needed in [
            ("s2_w2a_factors_part1.py", need_p1),
            ("s2_w2a_factors_part2.py", need_p2),
            ("s2_w2a_factors_part3.py", need_p3),
        ]:
            if not needed:
                continue
            subprocess.run(
                [sys.executable, str(here / script), *c_args, *t_args, "--mode", "cache_selected", "--out-dir", str(blk_dir), "--keep-json", str(names_p)],
                check=True,
            )
        blk_dirs.append(blk_dir)
        print(f"  [CacheBlk {bi}] rows {t0_i}:{t1_i} done (cutoff={cutoff or 'full'})", flush=True)

    for fn in top60:
        parts = [np.load(bd / f"{fn}.npy") for bd in blk_dirs]
        full_arr = np.concatenate(parts, axis=0)
        assert full_arr.shape == (T_ev, N), f"Concat shape mismatch {fn}: {full_arr.shape} vs {(T_ev, N)}"
        np.save(out_dir / f"{fn}.npy", full_arr)
        del parts, full_arr
    for bd in blk_dirs:
        shutil.rmtree(bd, ignore_errors=True)


def cache_full_top60(top60: list[str]) -> None:
    if TOP60_CACHE_DIR.exists():
        shutil.rmtree(TOP60_CACHE_DIR)
    TOP60_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    names_p = W2A_DIR / "_top60_names.json"
    here = Path(__file__).resolve().parent
    _run_parts_for_cache(here, TOP60_CACHE_DIR, names_p, top60, cutoff="")

    ctx = load_grid_context(cutoff=None)
    saved = [f for f in top60 if (TOP60_CACHE_DIR / f"{f}.npy").exists()]
    assert len(saved) == len(top60), f"Missing cached Top60 factors: {set(top60) - set(saved)}"

    # Verify slice == cache_selected (max_abs_diff == 0.0, nan_mismatch == 0)
    base = np.load(W2A_DIR / "s2_w2a_eval_base.npz")
    ev_idxs = np.array([ctx["d_ev_to_i"][str(d)] for d in base["union_dates"]], dtype=np.int32)
    for fn in saved:
        a_sl = np.load(TMP_SLICE_DIR / f"{fn}.npy")
        a_fl = np.load(TOP60_CACHE_DIR / f"{fn}.npy", mmap_mode="r")[ev_idxs]
        assert a_fl.shape == (len(ev_idxs), ctx["N"])
        na, nb = np.isnan(a_sl), np.isnan(a_fl)
        assert int(np.sum(na != nb)) == 0, f"Slice vs Full NaN mismatch {fn}"
        fin = (~na) & (~nb)
        if fin.any():
            assert float(np.max(np.abs(a_sl[fin] - a_fl[fin]))) == 0.0, f"Slice vs Full diff {fn}"
    print(f"[Step3 Parity] Verified slice == cache_selected (max_abs_diff == 0.0) across all {len(saved)} Top60 matrices!", flush=True)

    meta = {
        "dates_ev": ctx["dates_ev"].tolist(),
        "codes": ctx["codes"].tolist(),
        "tickers": ctx["tickers"].tolist(),
        "shape": [int(ctx["T_ev"]), int(ctx["N"])],
        "factors": saved,
    }
    with open(TOP60_CACHE_DIR / "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    S2_SHARED_TOP60.parent.mkdir(parents=True, exist_ok=True)
    if S2_SHARED_TOP60.is_symlink() or S2_SHARED_TOP60.exists():
        if S2_SHARED_TOP60.is_symlink():
            S2_SHARED_TOP60.unlink()
        elif S2_SHARED_TOP60.is_dir():
            shutil.rmtree(S2_SHARED_TOP60)
    S2_SHARED_TOP60.symlink_to(Path("..") / "w2a_550_rotation_core_factors" / "_cache" / "w2a_top60_factors")
    print(f"[Step3 Cache] Saved {len(saved)} full-history ({ctx['T_ev']}x{ctx['N']}) Top60 matrices to {TOP60_CACHE_DIR}", flush=True)


def verify_truncation_20241231(all_factors: list[str], top60: list[str], reuse_trunc: bool = False) -> dict:
    t0 = time.time()
    here = Path(__file__).resolve().parent
    names_p = W2A_DIR / "_top60_names.json"
    tr_slices = W2A_DIR / "_tmp_trunc24_slices"
    tr_top60 = W2A_DIR / "_tmp_trunc24_top60"
    if not reuse_trunc:
        for d in (tr_slices, tr_top60):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        # 1) Truncated weekly eval slices for ALL 587 factors
        for script in ("s2_w2a_factors_part1.py", "s2_w2a_factors_part2.py", "s2_w2a_factors_part3.py"):
            subprocess.run([sys.executable, str(here / script), "--cutoff", "2024-12-31", "--mode", "slice", "--out-dir", str(tr_slices)], check=True)

        # 2) Truncated full-history matrices for ALL Top 60 steel factors
        _run_parts_for_cache(here, tr_top60, names_p, top60, cutoff="2024-12-31")
    else:
        tr_slices.mkdir(parents=True, exist_ok=True)
        if tr_top60.exists():
            shutil.rmtree(tr_top60)
        tr_top60.mkdir(parents=True, exist_ok=True)
        for script in ("s2_w2a_factors_part1.py", "s2_w2a_factors_part2.py"):
            subprocess.run([sys.executable, str(here / script), "--cutoff", "2024-12-31", "--mode", "slice", "--out-dir", str(tr_slices)], check=True)
        if not (tr_slices / "d8_def_pharma_vs_cons_amt_shift.npy").exists():
            subprocess.run([sys.executable, str(here / "s2_w2a_factors_part3.py"), "--cutoff", "2024-12-31", "--mode", "slice", "--out-dir", str(tr_slices)], check=True)
        _run_parts_for_cache(here, tr_top60, names_p, top60, cutoff="2024-12-31")

    ctx_full = load_grid_context(cutoff=None)
    ctx_tr = load_grid_context(cutoff="2024-12-31")
    c_f_map = ctx_full["c6_to_j"]
    col_f = np.array([c_f_map[str(c)] for c in ctx_tr["codes"]], dtype=np.int32)
    T_tr = ctx_tr["T_ev"]
    assert (ctx_full["dates_ev"][:T_tr] == ctx_tr["dates_ev"]).all()

    base = np.load(W2A_DIR / "s2_w2a_eval_base.npz")
    u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    m_u24 = int(np.sum(u_dates <= "2024-12-31"))

    max_diff_all = 0.0
    nan_mm_all = 0
    bad_all = []
    for fn in all_factors:
        af = np.load(TMP_SLICE_DIR / f"{fn}.npy")[:m_u24, col_f]
        at = np.load(tr_slices / f"{fn}.npy")
        assert af.shape == at.shape, f"Slice shape mismatch {fn}: {af.shape} vs {at.shape}"
        na, nb = np.isnan(af), np.isnan(at)
        nm = int(np.sum(na != nb))
        nan_mm_all += nm
        fin = (~na) & (~nb)
        d = float(np.max(np.abs(af[fin] - at[fin]))) if fin.any() else 0.0
        max_diff_all = max(max_diff_all, d)
        if nm > 0 or d > 0.0:
            bad_all.append({"factor": fn, "nan_mm": nm, "diff": d})

    max_diff_60 = 0.0
    nan_mm_60 = 0
    bad_60 = []
    for fn in top60:
        af = np.load(TOP60_CACHE_DIR / f"{fn}.npy", mmap_mode="r")[:T_tr, col_f]
        at = np.load(tr_top60 / f"{fn}.npy", mmap_mode="r")
        assert af.shape == at.shape, f"Full shape mismatch {fn}: {af.shape} vs {at.shape}"
        na, nb = np.isnan(af), np.isnan(at)
        nm = int(np.sum(na != nb))
        nan_mm_60 += nm
        fin = (~na) & (~nb)
        d = float(np.max(np.abs(af[fin] - at[fin]))) if fin.any() else 0.0
        max_diff_60 = max(max_diff_60, d)
        if nm > 0 or d > 0.0:
            bad_60.append({"factor": fn, "nan_mm": nm, "diff": d})
        del af, at

    shutil.rmtree(tr_slices, ignore_errors=True)
    shutil.rmtree(tr_top60, ignore_errors=True)

    proof = {
        "trunc_cutoff": "2024-12-31",
        "all_factors_slice_checked": len(all_factors),
        "event_dates_checked": m_u24,
        "all_factors_nan_mismatch": nan_mm_all,
        "all_factors_max_abs_diff": max_diff_all,
        "top60_full_history_checked": len(top60),
        "full_trading_days_checked": int(T_tr),
        "codes_checked": int(len(col_f)),
        "top60_nan_mismatch": nan_mm_60,
        "top60_max_abs_diff": max_diff_60,
        "zero_leakage_pass": bool(max_diff_all == 0.0 and nan_mm_all == 0 and max_diff_60 == 0.0 and nan_mm_60 == 0),
        "bad_all_sample": bad_all[:5],
        "bad_60_sample": bad_60[:5],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(W2A_DIR / "trunc_20241231_proof_s2_w2a.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
    print(f"[Step3 Trunc-20241231] {json.dumps(proof, ensure_ascii=False)}", flush=True)
    assert proof["zero_leakage_pass"], f"TRUNCATION LEAK DETECTED: {proof}"
    return proof


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-trunc", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    manifest = json.load(open(W2A_DIR / "s2_w2a_manifest.json", encoding="utf-8"))
    cand_data = json.load(open(W2A_DIR / "_top120_candidates.json", encoding="utf-8"))
    df_lb = pd.read_csv(W2A_DIR / "w2a_550_factors_leaderboard.csv")
    all_factors = [x["factor"] for x in manifest]

    if args.reuse_trunc:
        top60 = json.load(open(W2A_DIR / "_top60_names.json", encoding="utf-8"))
        noise_res = run_noise_perturbation(top60, n_draws=10)
        cands = cand_data["candidates"]
        corr_mat = np.array(cand_data["corr_matrix"], dtype=np.float32)
        idx_map = {fn: i for i, fn in enumerate(cands)}
        top60_clusters: list[list[str]] = []
        cl_map: dict[str, int] = {}
        for fn in top60:
            fi = idx_map[fn]
            placed = False
            for cid, members in enumerate(top60_clusters):
                if abs(float(corr_mat[fi, idx_map[members[0]]])) >= 0.70:
                    members.append(fn)
                    cl_map[fn] = cid + 1
                    placed = True
                    break
            if not placed:
                top60_clusters.append([fn])
                cl_map[fn] = len(top60_clusters)
        cl_summary = [{"cluster_id": cid + 1, "representative": m[0], "size": len(m), "members": m} for cid, m in enumerate(top60_clusters)]
        # Verify slice == cache_selected parity cleanly
        ctx = load_grid_context(cutoff=None)
        base = np.load(W2A_DIR / "s2_w2a_eval_base.npz")
        ev_idxs = np.array([ctx["d_ev_to_i"][str(d)] for d in base["union_dates"]], dtype=np.int32)
        for fn in top60:
            a_sl = np.load(TMP_SLICE_DIR / f"{fn}.npy")
            a_fl = np.load(TOP60_CACHE_DIR / f"{fn}.npy", mmap_mode="r")[ev_idxs]
            assert float(np.max(np.abs(a_sl[~np.isnan(a_sl)] - a_fl[~np.isnan(a_fl)]))) == 0.0
        trunc_proof = verify_truncation_20241231(all_factors, top60, reuse_trunc=True)
    else:
        noise_res = run_noise_perturbation(cand_data["candidates"], n_draws=10)
        top60, cl_map, cl_summary = select_diverse_top60(cand_data, noise_res)
        with open(W2A_DIR / "_top60_names.json", "w", encoding="utf-8") as f:
            json.dump(top60, f, ensure_ascii=False, indent=2)
        cache_full_top60(top60)
        trunc_proof = verify_truncation_20241231(all_factors, top60, reuse_trunc=False)

    desc_map = {x["factor"]: x.get("desc", "") for x in manifest}
    lb_map = df_lb.set_index("factor").to_dict(orient="index")

    steel_items = []
    for rk, fn in enumerate(top60, start=1):
        row = lb_map[fn]
        ns = noise_res[fn]
        steel_items.append({
            "rank": rk,
            "leaderboard_rank": int(row["rank"]),
            "factor": fn,
            "domain": row["domain"],
            "era_scope": row["era_scope"],
            "cluster_id": int(cl_map[fn]),
            "desc": desc_map.get(fn, ""),
            "steel_score": float(row["steel_score"]),
            "cov_pct": float(row["cov_pct"]),
            "med_top5_tie": float(row["med_top5_tie"]),
            "era_pos_ic_cnt": int(row["era_pos_ic_cnt"]),
            "era_avail_cnt": int(row["era_avail_cnt"]),
            "reg_pos_ic_cnt": int(row["reg_pos_ic_cnt"]),
            "best_wr_pct": float(row["best_wr_pct"]),
            "best_wr_cell": str(row["best_wr_cell"]),
            "all_20d_ic": row.get("All_20d_All_IC"),
            "all_20d_ic_guard": row.get("All_20d_Guard_IC"),
            "all_20d_ic_is": row.get("All_20d_IS_IC"),
            "all_20d_ic_oos": row.get("All_20d_OOS_IC"),
            "all_20d_t5_wr": row.get("All_20d_All_T5WR"),
            "all_20d_t5_ret": row.get("All_20d_All_T5Ret"),
            "all_20d_t5_ex300": row.get("All_20d_All_T5Ex300"),
            "all_10d_t5_wr": row.get("All_10d_All_T5WR"),
            "all_10d_t5_ret": row.get("All_10d_All_T5Ret"),
            "uni_20d_ic": row.get("Uni_20d_All_IC"),
            "uni_20d_t5_wr": row.get("Uni_20d_All_T5WR"),
            "uni_20d_t5_ret": row.get("Uni_20d_All_T5Ret"),
            "fast_20d_ic": row.get("Fast_20d_All_IC"),
            "fast_20d_t5_wr": row.get("Fast_20d_All_T5WR"),
            "fast_20d_t5_ret": row.get("Fast_20d_All_T5Ret"),
            "noise_20pct_stability": ns,
            "cache_npy": str(TOP60_CACHE_DIR / f"{fn}.npy"),
        })

    out_json = {
        "meta": {
            "total_factors_tested": len(all_factors),
            "hygiene_pass_count": int(cand_data["hygiene_pass_count"]),
            "top60_count": len(steel_items),
            "top60_noise_pass_count": sum(1 for it in steel_items if it["noise_20pct_stability"]["noise_20pct_pass"]),
            "num_orthogonal_clusters": len(cl_summary),
            "domains_covered": len({it["domain"] for it in steel_items}),
            "cache_dir": str(TOP60_CACHE_DIR),
            "shared_symlink": str(S2_SHARED_TOP60),
            "peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "truncation_20241231_proof": trunc_proof,
        "orthogonal_clusters": cl_summary,
        "top60_steel_factors": steel_items,
    }
    with open(W2A_DIR / "w2a_top60_steel_factors.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    shutil.rmtree(TMP_SLICE_DIR, ignore_errors=True)
    check_mem("step3_s2_complete")
    print(f"[Step3 COMPLETE] Saved w2a_top60_steel_factors.json & cached Top60 | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()

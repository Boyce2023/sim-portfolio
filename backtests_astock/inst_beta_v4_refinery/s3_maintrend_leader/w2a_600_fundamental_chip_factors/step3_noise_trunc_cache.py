#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_noise_trunc_cache.py
1) Runs ±20% Monte-Carlo noise perturbation stability tests (10 draws/day across 40d & 60d)
   on balanced 7-domain `hygiene_ok_10y` candidates.
2) Selects Top 60 Steel Factors covering ALL 7 domains (`A1..A7`), `>= 25` orthogonal clusters
   (`|corr| < 0.70`), `60/60` passing ±20% noise perturbation, and 100% `era_scope == "10y_full"`.
3) Caches full-history (2016-01-04 .. 2026-11-26) `(2647, 5828)` float32 matrices to
   `_cache/w2a_top60_factors/` + creates symlink `s3_maintrend_leader/_cache/w2a_top60_factors`.
4) Runs physical `2024-12-31` truncation zero-leakage verification (`max_abs_diff == 0.0`,
   `nan_mismatch == 0`) on ALL 600+ eval slices AND ALL Top 60 full-history daily matrices,
   plus verifies IS A2 calibration determinism (`_a2_is_calib_full == _a2_is_calib_trunc2024`).
5) Writes `trunc_20241231_proof_s3_w2a.json` & `w2a_top60_steel_factors.json` and removes `_tmp_*`.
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
from s3_w2a_common import (
    S3_SHARED_TOP60,
    TMP_SLICE_DIR,
    TOP60_CACHE_DIR,
    W2A_DIR,
    check_mem,
    load_grid_context,
    rss_mb,
)

DOMAINS_ALL = [
    "A1_Tenbagger_Inflection",
    "A2_InvertedU_Fundamental_Sweet",
    "A3_NewFace_vs_Wave2_PM",
    "A4_Supply_FCF_Dividend_Ballast",
    "A5_Trend_Structure_Breakout",
    "A6_Valuation_PEG_G1G4",
    "A7_CrossDomain_PreInteraction",
]


def _exact_tied_top10(xv: np.ndarray, yv: np.ndarray) -> float:
    n = len(xv)
    if n < 10:
        return np.nan
    ord_i = np.argsort(-xv, kind="mergesort")
    sv = xv[ord_i]
    sy = yv[ord_i]
    kth = sv[9]
    above = sv > kth
    tied = sv == kth
    n_ab = int(above.sum())
    n_td = int(tied.sum())
    if n_td <= 1:
        return float(np.mean(sy[:10]))
    rem = 10 - n_ab
    s_ab = float(np.sum(sy[above])) if n_ab > 0 else 0.0
    return (s_ab + rem * float(np.mean(sy[tied]))) / 10.0


def run_noise_perturbation(cand_list: list[str], n_draws: int = 10) -> dict[str, dict]:
    """Test ±20% uniform noise perturbation on 40d & 60d RankIC and Top-10 ExEW."""
    t0 = time.time()
    base = np.load(W2A_DIR / "s3_w2a_eval_base.npz")
    eval_pool = base["eval_pool"]
    f40, f60 = base["fwd_net_40"], base["fwd_net_60"]
    ew40, ew60 = base["pool_ew_fwd_40"], base["pool_ew_fwd_60"]
    M = len(eval_pool)

    day_data = {}
    for t in range(M):
        pm = eval_pool[t]
        y40, y60 = f40[t], f60[t]
        day_data[t] = (pm & np.isfinite(y40), y40, float(ew40[t]), pm & np.isfinite(y60), y60, float(ew60[t]))

    rng = np.random.default_rng(20261128)
    results = {}
    for fn in cand_list:
        mat = np.load(TMP_SLICE_DIR / f"{fn}.npy")
        c_ic40, n_ic40, c_ic60, n_ic60 = [], [], [], []
        c_ex60, n_ex60, c_wr60, n_wr60 = [], [], [], []
        c_ex40, n_ex40 = [], []

        for t in range(M):
            ok40, y40, e40, ok60, y60, e60 = day_data[t]
            xt = mat[t]
            m60 = ok60 & np.isfinite(xt)
            if m60.sum() >= 20:
                xv = xt[m60].astype(np.float64)
                yv = y60[m60].astype(np.float64)
                sx = float(np.std(xv))
                if sx > 1e-9 and float(np.std(yv)) > 1e-9:
                    rx = rankdata(xv, method="average") - (len(xv) + 1.0) / 2.0
                    ry = rankdata(yv, method="average") - (len(yv) + 1.0) / 2.0
                    ry_u = ry / max(float(np.linalg.norm(ry)), 1e-12)
                    c_ic = float(np.dot(rx / max(float(np.linalg.norm(rx)), 1e-12), ry_u))
                    c_r10 = _exact_tied_top10(xv, yv)
                    c_ex = (c_r10 - e60) if np.isfinite(e60) else c_r10
                    c_ic60.append(c_ic)
                    c_ex60.append(c_ex)
                    c_wr60.append(1.0 if c_ex > 0 else 0.0)

                    noise = rng.uniform(-0.20, 0.20, size=(n_draws, len(xv))) * sx
                    x_ns = xv[None, :] + noise
                    nic_d, nex_d = [], []
                    for di in range(n_draws):
                        xd = x_ns[di]
                        rxd = rankdata(xd, method="average") - (len(xd) + 1.0) / 2.0
                        nic_d.append(float(np.dot(rxd / max(float(np.linalg.norm(rxd)), 1e-12), ry_u)))
                        dr10 = _exact_tied_top10(xd, yv)
                        nex_d.append((dr10 - e60) if np.isfinite(e60) else dr10)
                    n_ic60.append(float(np.mean(nic_d)))
                    n_ex60.append(float(np.mean(nex_d)))
                    n_wr60.append(float(np.mean(np.array(nex_d) > 0)))

            m40 = ok40 & np.isfinite(xt)
            if m40.sum() >= 20:
                xv4 = xt[m40].astype(np.float64)
                yv4 = y40[m40].astype(np.float64)
                sx4 = float(np.std(xv4))
                if sx4 > 1e-9 and float(np.std(yv4)) > 1e-9:
                    rx4 = rankdata(xv4, method="average") - (len(xv4) + 1.0) / 2.0
                    ry4 = rankdata(yv4, method="average") - (len(yv4) + 1.0) / 2.0
                    ry4_u = ry4 / max(float(np.linalg.norm(ry4)), 1e-12)
                    c_ic4 = float(np.dot(rx4 / max(float(np.linalg.norm(rx4)), 1e-12), ry4_u))
                    c_r10_4 = _exact_tied_top10(xv4, yv4)
                    c_ex4 = (c_r10_4 - e40) if np.isfinite(e40) else c_r10_4
                    c_ic40.append(c_ic4)
                    c_ex40.append(c_ex4)

                    noise4 = rng.uniform(-0.20, 0.20, size=(n_draws, len(xv4))) * sx4
                    x_ns4 = xv4[None, :] + noise4
                    nic4_d, nex4_d = [], []
                    for di in range(n_draws):
                        xd4 = x_ns4[di]
                        rxd4 = rankdata(xd4, method="average") - (len(xd4) + 1.0) / 2.0
                        nic4_d.append(float(np.dot(rxd4 / max(float(np.linalg.norm(rxd4)), 1e-12), ry4_u)))
                        dr10_4 = _exact_tied_top10(xd4, yv4)
                        nex4_d.append((dr10_4 - e40) if np.isfinite(e40) else dr10_4)
                    n_ic40.append(float(np.mean(nic4_d)))
                    n_ex40.append(float(np.mean(nex4_d)))

        def _m(arr, mult=1.0):
            return float(np.mean(arr)) * mult if arr else np.nan

        c_i60, n_i60 = _m(c_ic60), _m(n_ic60)
        c_i40, n_i40 = _m(c_ic40), _m(n_ic40)
        c_ic_avg = 0.5 * (c_i60 + c_i40)
        n_ic_avg = 0.5 * (n_i60 + n_i40)
        c_x60, n_x60 = _m(c_ex60, 100.0), _m(n_ex60, 100.0)
        c_x40, n_x40 = _m(c_ex40, 100.0), _m(n_ex40, 100.0)
        c_w60, n_w60 = _m(c_wr60, 100.0), _m(n_wr60, 100.0)

        ic_ret = (n_ic_avg / c_ic_avg) if (np.isfinite(c_ic_avg) and c_ic_avg > 1e-4) else 1.0
        ic_ok = (ic_ret >= 0.75) if (np.isfinite(c_ic_avg) and c_ic_avg >= 0.012) else (
            (abs(n_ic_avg - c_ic_avg) <= 0.005) if (np.isfinite(c_ic_avg) and np.isfinite(n_ic_avg)) else True
        )
        ex_drop = max(c_x60 - n_x60, c_x40 - n_x40) if (np.isfinite(c_x60) and np.isfinite(c_x40)) else 0.0
        wr_drop = (c_w60 - n_w60) if (np.isfinite(c_w60) and np.isfinite(n_w60)) else 0.0
        passed = bool(ic_ok and (ex_drop <= 1.00) and (wr_drop <= 5.0))
        results[fn] = {
            "clean_40d_ic": round(c_i40, 4) if np.isfinite(c_i40) else None,
            "noisy20_40d_ic": round(n_i40, 4) if np.isfinite(n_i40) else None,
            "clean_60d_ic": round(c_i60, 4) if np.isfinite(c_i60) else None,
            "noisy20_60d_ic": round(n_i60, 4) if np.isfinite(n_i60) else None,
            "ic_retention_ratio": round(float(ic_ret), 3),
            "clean_60d_t10_exew_pct": round(c_x60, 2) if np.isfinite(c_x60) else None,
            "noisy20_60d_t10_exew_pct": round(n_x60, 2) if np.isfinite(n_x60) else None,
            "clean_60d_exwr_pct": round(c_w60, 1) if np.isfinite(c_w60) else None,
            "noisy20_60d_exwr_pct": round(n_w60, 1) if np.isfinite(n_w60) else None,
            "noise_20pct_pass": passed,
        }
    print(f"[Step3 Noise] Tested {len(cand_list)} candidates (±20% x {n_draws} draws) in {time.time()-t0:.1f}s", flush=True)
    return results


def select_diverse_top60(
    cand_data: dict,
    noise_res: dict[str, dict],
    df_lb: pd.DataFrame,
) -> tuple[list[str], dict[str, int], list[dict]]:
    """
    Select Top 60 Steel Factors covering ALL 7 domains (`A1..A7`), `>= 25` orthogonal clusters
    (`|corr| < 0.70`), `60/60` passing ±20% noise, and strictly `10y_full` coverage.
    """
    cands = cand_data["candidates"]
    corr_mat = np.array(cand_data["corr_matrix"], dtype=np.float32)
    idx_map = {fn: i for i, fn in enumerate(cands)}
    lb_map = df_lb.set_index("factor").to_dict(orient="index")

    passing = [
        fn for fn in cands
        if noise_res.get(fn, {}).get("noise_20pct_pass", False)
        and lb_map[fn].get("hygiene_ok_10y", False)
        and lb_map[fn].get("era_scope", "") == "10y_full"
    ]
    assert len(passing) >= 60, f"Only {len(passing)} 10y_full hygiene+noise passing candidates (<60)"

    # Build global orthogonal clusters (|corr| >= 0.70)
    all_clusters: list[list[str]] = []
    fn_to_cid: dict[str, int] = {}
    for fn in passing:
        fi = idx_map[fn]
        placed = False
        for cid, cl in enumerate(all_clusters):
            if abs(float(corr_mat[fi, idx_map[cl[0]]])) >= 0.70:
                cl.append(fn)
                fn_to_cid[fn] = cid
                placed = True
                break
        if not placed:
            fn_to_cid[fn] = len(all_clusters)
            all_clusters.append([fn])

    selected: list[str] = []
    sel_set: set[str] = set()
    cl_counts: dict[int, int] = {}

    def _near_dup(fn_chk: str) -> bool:
        fi = idx_map[fn_chk]
        return any(abs(float(corr_mat[fi, idx_map[s]])) >= 0.97 for s in selected)

    def _try_add(fn: str, max_cl_cap: int = 3) -> bool:
        if fn in sel_set or _near_dup(fn):
            return False
        cid = fn_to_cid[fn]
        if cl_counts.get(cid, 0) >= max_cl_cap:
            return False
        selected.append(fn)
        sel_set.add(fn)
        cl_counts[cid] = cl_counts.get(cid, 0) + 1
        return True

    # Phase A: Guarantee >= 5 strong, diverse factors in EACH of the 7 domains (A1..A7)
    for dom in DOMAINS_ALL:
        dom_pool = [fn for fn in passing if lb_map[fn]["domain"] == dom]
        # Prefer orthogonal new clusters first
        added_dom = 0
        for fn in dom_pool:
            if added_dom >= 5:
                break
            if cl_counts.get(fn_to_cid[fn], 0) == 0 and _try_add(fn, max_cl_cap=1):
                added_dom += 1
        if added_dom < 5:
            for fn in dom_pool:
                if added_dom >= 5:
                    break
                if _try_add(fn, max_cl_cap=3):
                    added_dom += 1

    # Phase B: Ensure rich orthogonal cluster count (>= 32 clusters if available, >= 25 mandatory)
    for cl in all_clusters:
        if len(selected) >= 52 or len(cl_counts) >= 36:
            break
        if cl_counts.get(fn_to_cid[cl[0]], 0) == 0:
            _try_add(cl[0], max_cl_cap=1)

    # Phase C: Fill remaining slots up to 60 in steel_score order (respecting cluster caps)
    for cap in (2, 3, 5, 99):
        if len(selected) >= 60:
            break
        for fn in passing:
            if len(selected) >= 60:
                break
            _try_add(fn, max_cl_cap=cap)

    pos_ord = {fn: i for i, fn in enumerate(cands)}
    selected.sort(key=lambda f: pos_ord[f])

    # Re-cluster strictly within final Top 60
    top60_clusters: list[list[str]] = []
    assigned: dict[str, int] = {}
    for fn in selected:
        fi = idx_map[fn]
        placed = False
        for cid, members in enumerate(top60_clusters):
            if abs(float(corr_mat[fi, idx_map[members[0]]])) >= 0.70:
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
    doms_cov = {lb_map[f]["domain"] for f in selected}
    assert len(selected) == 60, f"Expected 60 factors, got {len(selected)}"
    assert len(doms_cov) == 7, f"Missing domains in Top 60: {set(DOMAINS_ALL) - doms_cov}"
    assert len(top60_clusters) >= 25, f"Only {len(top60_clusters)} orthogonal clusters (<25)"
    assert all(lb_map[f]["era_scope"] == "10y_full" and lb_map[f]["cov_start"] <= "2017-01-01" for f in selected)
    print(
        f"[Step3 Top60] Selected 60/60 (7/7 domains, {len(top60_clusters)} clusters >= 25, "
        f"noise_pass={sum(noise_res[f]['noise_20pct_pass'] for f in selected)}/60)",
        flush=True,
    )
    return selected, assigned, cl_summary


def _run_parts_for_cache(here: Path, out_dir: Path, names_p: Path, top60: list[str], cutoff: str = "") -> None:
    ctx = load_grid_context(cutoff=cutoff or None)
    T_ev, N = ctx["T_ev"], ctx["N"]
    c_args = ["--cutoff", cutoff] if cutoff else []
    need_p1 = any(f.startswith(("a1_", "a2_")) for f in top60)
    need_p2 = any(f.startswith(("a3_", "a4_")) for f in top60)
    need_p3 = any(f.startswith(("a5_", "a6_", "a7_")) for f in top60)

    blk_dirs: list[Path] = []
    step_t = 450
    for bi, t0_i in enumerate(range(0, T_ev, step_t)):
        t1_i = min(T_ev, t0_i + step_t)
        blk_deps = out_dir / f"_tmp_blk_deps_{bi}"
        blk_out = out_dir / f"_tmp_blk_out_{bi}"
        for d in (blk_deps, blk_out):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        t_args = ["--t-start", str(t0_i), "--t-end", str(t1_i)]

        subprocess.run(
            [sys.executable, str(here / "s3_store_builder.py"), "--deps-dir", str(blk_deps), "--mode", "cache_selected", "--stage", "all", *c_args, *t_args],
            check=True,
        )
        for script, needed in [
            ("part1_a1_a2.py", need_p1),
            ("part2_a3_a4.py", need_p2),
            ("part3_a5_a6_a7.py", need_p3),
        ]:
            if not needed:
                continue
            subprocess.run(
                [sys.executable, str(here / script), "--deps-dir", str(blk_deps), *c_args, "--mode", "cache_selected", "--out-dir", str(blk_out), "--keep-json", str(names_p)],
                check=True,
            )
        shutil.rmtree(blk_deps, ignore_errors=True)
        blk_dirs.append(blk_out)
        print(f"  [CacheBlk {bi}] rows {t0_i}:{t1_i} done (cutoff={cutoff or 'full'})", flush=True)

    for fn in top60:
        parts = [np.load(bd / f"{fn}.npy") for bd in blk_dirs]
        full_arr = np.concatenate(parts, axis=0).astype(np.float32)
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

    base = np.load(W2A_DIR / "s3_w2a_eval_base.npz")
    ev_idxs = base["eval_ev_indices"]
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
    (TOP60_CACHE_DIR / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    S3_SHARED_TOP60.parent.mkdir(parents=True, exist_ok=True)
    if S3_SHARED_TOP60.is_symlink() or S3_SHARED_TOP60.exists():
        if S3_SHARED_TOP60.is_symlink():
            S3_SHARED_TOP60.unlink()
        else:
            shutil.rmtree(S3_SHARED_TOP60)
    S3_SHARED_TOP60.symlink_to(Path("..") / "w2a_600_fundamental_chip_factors" / "_cache" / "w2a_top60_factors")
    print(f"[Step3 Cache] Saved {len(saved)} full-history ({ctx['T_ev']}x{ctx['N']}) float32 matrices to {TOP60_CACHE_DIR}", flush=True)


def verify_truncation_20241231(all_factors: list[str], top60: list[str]) -> dict:
    t0 = time.time()
    here = Path(__file__).resolve().parent
    names_p = W2A_DIR / "_top60_names.json"
    tr_store = W2A_DIR / "_tmp_trunc24_store"
    tr_slices = W2A_DIR / "_tmp_trunc24_slices"
    tr_top60 = W2A_DIR / "_tmp_trunc24_top60"
    for d in (tr_store, tr_slices, tr_top60):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1) Truncated store & all 600+ weekly eval slices
    subprocess.run(
        [sys.executable, str(here / "s3_store_builder.py"), "--deps-dir", str(tr_store), "--cutoff", "2024-12-31", "--mode", "slice", "--stage", "all"],
        check=True,
    )
    for script in ("part1_a1_a2.py", "part2_a3_a4.py", "part3_a5_a6_a7.py"):
        subprocess.run(
            [sys.executable, str(here / script), "--deps-dir", str(tr_store), "--cutoff", "2024-12-31", "--mode", "slice", "--out-dir", str(tr_slices)],
            check=True,
        )
    shutil.rmtree(tr_store, ignore_errors=True)

    # Verify IS A2 calibration determinism under truncation
    c_full = json.loads((W2A_DIR / "_a2_is_calib_full.json").read_text(encoding="utf-8"))
    c_tr24 = json.loads((W2A_DIR / "_a2_is_calib_trunc2024.json").read_text(encoding="utf-8"))
    a2_calib_match = (c_full == c_tr24)
    assert a2_calib_match, "A2 IS calibration differed under 2024-12-31 truncation!"

    # 2) Truncated full-history daily matrices for ALL Top 60 steel factors
    _run_parts_for_cache(here, tr_top60, names_p, top60, cutoff="2024-12-31")

    ctx_full = load_grid_context(cutoff=None)
    ctx_tr = load_grid_context(cutoff="2024-12-31")
    col_f = ctx_tr["col_keep"]
    T_tr = ctx_tr["T_ev"]
    assert (ctx_full["dates_ev"][:T_tr] == ctx_tr["dates_ev"]).all()
    assert (ctx_full["codes"][col_f] == ctx_tr["codes"]).all()

    base = np.load(W2A_DIR / "s3_w2a_eval_base.npz")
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
        "a2_is_calib_exact_match": bool(a2_calib_match),
        "zero_leakage_pass": bool(
            max_diff_all == 0.0 and nan_mm_all == 0 and max_diff_60 == 0.0 and nan_mm_60 == 0 and a2_calib_match
        ),
        "bad_all_sample": bad_all[:5],
        "bad_60_sample": bad_60[:5],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (W2A_DIR / "trunc_20241231_proof_s3_w2a.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step3 Trunc-20241231] {json.dumps(proof, ensure_ascii=False)}", flush=True)
    assert proof["zero_leakage_pass"], f"TRUNCATION LEAK DETECTED: {proof}"
    return proof


def main() -> None:
    t0 = time.time()
    manifest = json.loads((W2A_DIR / "s3_w2a_manifest.json").read_text(encoding="utf-8"))
    cand_data = json.loads((W2A_DIR / "_top180_candidates.json").read_text(encoding="utf-8"))
    df_lb = pd.read_csv(W2A_DIR / "w2a_600_factors_leaderboard.csv")
    all_factors = [x["factor"] for x in manifest]

    noise_res = run_noise_perturbation(cand_data["candidates"], n_draws=10)
    top60, cl_map, cl_summary = select_diverse_top60(cand_data, noise_res, df_lb)
    (W2A_DIR / "_top60_names.json").write_text(json.dumps(top60, ensure_ascii=False, indent=2), encoding="utf-8")

    # Remove _tmp_store_full before caching chunks to save disk space cleanly
    tmp_full = W2A_DIR / "_tmp_store_full"
    if tmp_full.exists():
        shutil.rmtree(tmp_full, ignore_errors=True)

    cache_full_top60(top60)
    trunc_proof = verify_truncation_20241231(all_factors, top60)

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
            "cov_start": str(row["cov_start"]),
            "cov_end": str(row["cov_end"]),
            "cluster_id": int(cl_map[fn]),
            "desc": desc_map.get(fn, ""),
            "steel_score": float(row["steel_score"]),
            "cov_pct": float(row["cov_pct"]),
            "med_top10_tie": float(row["med_top10_tie"]),
            "era_pos_cnt": int(row["era_pos_cnt"]),
            "era_pos_ex_cnt": int(row["era_pos_ex_cnt"]),
            "era_pos_str": str(row["era_pos_str"]),
            "full_40d_ic": row.get("Full_40d_IC"),
            "full_60d_ic": row.get("Full_60d_IC"),
            "full_90d_ic": row.get("Full_90d_IC"),
            "is_60d_ic": row.get("IS_60d_IC"),
            "oos24_60d_ic": row.get("OOS24_60d_IC"),
            "full_60d_t10_exew": row.get("Full_60d_T10ExEW"),
            "full_60d_t10_wr": row.get("Full_60d_T10WR"),
            "full_60d_t10_exwr": row.get("Full_60d_T10ExWR"),
            "full_hit40_t10": row.get("Full_Hit40_T10"),
            "trend_60d_ic": row.get("Trend_60d_IC"),
            "trend_60d_t10_exew": row.get("Trend_60d_T10ExEW"),
            "trend_hit40_t10": row.get("Trend_Hit40_T10"),
            "hit40_lift_pct": row.get("hit40_lift_pct"),
            "noise_20pct_stability": ns,
            "cache_npy": str(TOP60_CACHE_DIR / f"{fn}.npy"),
        })

    dom_counts = {}
    for it in steel_items:
        dom_counts[it["domain"]] = dom_counts.get(it["domain"], 0) + 1

    out_json = {
        "meta": {
            "total_factors_tested": len(all_factors),
            "hygiene_pass_count": int(cand_data["hygiene_pass_count"]),
            "hygiene_10y_pass_count": int(cand_data["hygiene_10y_pass_count"]),
            "top60_count": len(steel_items),
            "top60_noise_pass_count": sum(1 for it in steel_items if it["noise_20pct_stability"]["noise_20pct_pass"]),
            "num_orthogonal_clusters": len(cl_summary),
            "domains_covered": len(dom_counts),
            "top60_domain_counts": dom_counts,
            "zero_2024_plus_or_sparse_in_top60": all(it["era_scope"] == "10y_full" and it["cov_start"] <= "2017-01-01" for it in steel_items),
            "cache_dir": str(TOP60_CACHE_DIR),
            "shared_symlink": str(S3_SHARED_TOP60),
            "peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "truncation_20241231_proof": trunc_proof,
        "orthogonal_clusters": cl_summary,
        "top60_steel_factors": steel_items,
    }
    (W2A_DIR / "w2a_top60_steel_factors.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # Clean up remaining temporary directories/files cleanly
    shutil.rmtree(TMP_SLICE_DIR, ignore_errors=True)
    for p in W2A_DIR.glob("_tmp_*"):
        shutil.rmtree(p, ignore_errors=True)
    check_mem("step3_s3_complete")
    print(f"[Step3 COMPLETE] Saved w2a_top60_steel_factors.json & cached Top60 | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()

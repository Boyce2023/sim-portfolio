#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_noise_trunc_and_cache_top60.py
1) Runs ±20% Monte-Carlo noise perturbation stability tests (10 draws/day) on Top 60 steel factors.
2) Caches full-history (2016-01-04 .. 2026-11-26) daily matrices for Top 60 steel factors into
   `_cache/w2a_top60_factors/` (plus symlink at `s1_policy_bottom/_cache/w2a_top60_factors`).
3) Runs strict physical `2024-12-31` truncation parity verification (`max_abs_diff == 0.0`):
   - All ~570 factors across all event-window dates <= 2024-12-31
   - All Top 60 steel factors across EVERY trading day 2016-01-04 .. 2024-12-31
4) Writes `w2a_top60_steel_factors.json` and cleans up temporary slice caches.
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
from w2a_common import (
    S1_SHARED_TOP60,
    TMP_SLICE_DIR,
    TOP60_CACHE_DIR,
    W2A_DIR,
    check_mem,
    load_grid_context,
    rss_mb,
)


def run_noise_perturbation(top60: list[str], n_draws: int = 10) -> dict[str, dict]:
    """
    Test ±20% perturbation stability on each of the Top 60 steel factors across TA_W5 & TB_W5 (10d & 20d).
    On each active day t, adds uniform(-0.20, +0.20) * std(x_t) noise across n_draws Monte Carlo trials.
    """
    t0 = time.time()
    base = np.load(W2A_DIR / "w2a_eval_base.npz")
    eval_pool = base["eval_pool"]
    f10 = base["fwd_net_10"]
    f20 = base["fwd_net_20"]
    m_ta = base["mask_ta_win5"]
    m_tb = base["mask_tb_win5"]
    m_all = m_ta | m_tb
    ev_idxs = np.flatnonzero(m_all)

    # Precompute daily valid masks & clean y ranks for 10d and 20d
    day_data = {}
    for t in ev_idxs:
        pm = eval_pool[t]
        y10 = f10[t]
        y20 = f20[t]
        ok10 = pm & np.isfinite(y10)
        ok20 = pm & np.isfinite(y20)
        day_data[int(t)] = (ok10, y10, ok20, y20)

    rng = np.random.default_rng(20261128)
    results = {}
    for idx_f, fn in enumerate(top60):
        mat = np.load(TMP_SLICE_DIR / f"{fn}.npy")
        clean_ics_20, noisy_ics_20 = [], []
        clean_t5_20, noisy_t5_20 = [], []
        clean_wr_10, noisy_wr_10 = [], []
        clean_wr_20, noisy_wr_20 = [], []

        for t in ev_idxs:
            ok10, y10, ok20, y20 = day_data[int(t)]
            xt = mat[t]
            # 20d eval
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
                    ord_c = np.argsort(-xv, kind="mergesort")[:5]
                    c_r5 = float(np.mean(yv[ord_c]))
                    clean_ics_20.append(c_ic)
                    clean_t5_20.append(c_r5)
                    clean_wr_20.append(1.0 if c_r5 > 0 else 0.0)

                    noise = rng.uniform(-0.20, 0.20, size=(n_draws, len(xv))) * sx
                    x_ns = xv[None, :] + noise
                    n_ic_d, n_r5_d = [], []
                    for d_i in range(n_draws):
                        xd = x_ns[d_i]
                        rxd = rankdata(xd, method="average") - (len(xd) + 1.0) / 2.0
                        n_ic_d.append(float(np.dot(rxd / max(np.linalg.norm(rxd), 1e-12), ry_u)))
                        ord_d = np.argsort(-xd, kind="mergesort")[:5]
                        n_r5_d.append(float(np.mean(yv[ord_d])))
                    noisy_ics_20.append(float(np.mean(n_ic_d)))
                    nr5 = float(np.mean(n_r5_d))
                    noisy_t5_20.append(nr5)
                    noisy_wr_20.append(float(np.mean(np.array(n_r5_d) > 0)))

            # 10d WR check
            m10 = ok10 & np.isfinite(xt)
            if m10.sum() >= 20:
                xv10 = xt[m10].astype(np.float64)
                yv10 = y10[m10].astype(np.float64)
                sx10 = float(np.std(xv10))
                if sx10 > 1e-9:
                    c_r5_10 = float(np.mean(yv10[np.argsort(-xv10, kind="mergesort")[:5]]))
                    clean_wr_10.append(1.0 if c_r5_10 > 0 else 0.0)
                    noise10 = rng.uniform(-0.20, 0.20, size=(n_draws, len(xv10))) * sx10
                    n_wr10 = [1.0 if float(np.mean(yv10[np.argsort(-(xv10 + noise10[di]), kind="mergesort")[:5]])) > 0 else 0.0 for di in range(n_draws)]
                    noisy_wr_10.append(float(np.mean(n_wr10)))

        c_ic_m = float(np.mean(clean_ics_20)) if clean_ics_20 else np.nan
        n_ic_m = float(np.mean(noisy_ics_20)) if noisy_ics_20 else np.nan
        c_t5_m = float(np.mean(clean_t5_20)) * 100.0 if clean_t5_20 else np.nan
        n_t5_m = float(np.mean(noisy_t5_20)) * 100.0 if noisy_t5_20 else np.nan
        c_wr20_m = float(np.mean(clean_wr_20)) * 100.0 if clean_wr_20 else np.nan
        n_wr20_m = float(np.mean(noisy_wr_20)) * 100.0 if noisy_wr_20 else np.nan
        c_wr10_m = float(np.mean(clean_wr_10)) * 100.0 if clean_wr_10 else np.nan
        n_wr10_m = float(np.mean(noisy_wr_10)) * 100.0 if noisy_wr_10 else np.nan

        ic_ret = (n_ic_m / c_ic_m) if (np.isfinite(c_ic_m) and abs(c_ic_m) > 1e-4) else 1.0
        wr_drop = max(c_wr20_m - n_wr20_m, c_wr10_m - n_wr10_m) if (np.isfinite(c_wr20_m) and np.isfinite(c_wr10_m)) else 0.0
        passed = bool((ic_ret >= 0.75) and (wr_drop <= 5.0))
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
    print(f"[Step3 Noise] Tested {len(top60)} factors (±20% x {n_draws} draws) in {time.time()-t0:.1f}s", flush=True)
    return results


def _run_staged_cache(here: Path, out_dir: Path, names_p: Path, top60: list[str], cutoff: str = "") -> None:
    ctx = load_grid_context(cutoff=cutoff or None)
    T_ev, N = ctx["T_ev"], ctx["N"]
    c_args = ["--cutoff", cutoff] if cutoff else []
    blk_dirs = []
    step_t = 670
    for bi, t0_i in enumerate(range(0, T_ev, step_t)):
        t1_i = min(T_ev, t0_i + step_t)
        blk_dir = out_dir / f"_tmp_blk_{bi}"
        deps_dir = blk_dir / "_deps"
        if blk_dir.exists(): shutil.rmtree(blk_dir)
        deps_dir.mkdir(parents=True, exist_ok=True)
        t_args = ["--t-start", str(t0_i), "--t-end", str(t1_i)]
        for st in ("1", "2", "3"):
            subprocess.run([sys.executable, str(here / "w2a_factors_part1.py"), *c_args, *t_args, "--mode", "cache_selected", "--stage", st, "--deps-dir", str(deps_dir), "--out-dir", str(blk_dir), "--keep-json", str(names_p)], check=True)
        shutil.rmtree(deps_dir, ignore_errors=True)
        for st in ("1", "2", "3"):
            subprocess.run([sys.executable, str(here / "w2a_factors_part2.py"), *c_args, *t_args, "--mode", "cache_selected", "--stage", st, "--out-dir", str(blk_dir), "--keep-json", str(names_p)], check=True)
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
    _run_staged_cache(here, TOP60_CACHE_DIR, names_p, top60, cutoff="")

    ctx = load_grid_context(cutoff=None)
    saved = [f for f in top60 if (TOP60_CACHE_DIR / f"{f}.npy").exists()]
    assert len(saved) == len(top60), f"Missing cached Top60 factors: {set(top60) - set(saved)}"

    # Verify slice vs cache_selected exact 0.0 parity on Top60 before truncation check
    base = np.load(W2A_DIR / "w2a_eval_base.npz")
    ev_idxs = np.array([ctx["d_ev_to_i"][str(d)] for d in base["union_dates"]], dtype=np.int32)
    for fn in saved:
        a_sl = np.load(TMP_SLICE_DIR / f"{fn}.npy")
        a_fl = np.load(TOP60_CACHE_DIR / f"{fn}.npy", mmap_mode="r")[ev_idxs]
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

    S1_SHARED_TOP60.parent.mkdir(parents=True, exist_ok=True)
    if S1_SHARED_TOP60.is_symlink():
        S1_SHARED_TOP60.unlink()
    if not S1_SHARED_TOP60.exists():
        S1_SHARED_TOP60.symlink_to(Path("..") / "w2a_500_pv_chip_pm_factors" / "_cache" / "w2a_top60_factors")
    print(f"[Step3 Cache] Saved {len(saved)} full-history ({ctx['T_ev']}x{ctx['N']}) Top60 matrices to {TOP60_CACHE_DIR}", flush=True)


def verify_truncation_20241231(all_factors: list[str], top60: list[str]) -> dict:
    t0 = time.time()
    here = Path(__file__).resolve().parent
    names_p = W2A_DIR / "_top60_names.json"
    tr_slices = W2A_DIR / "_tmp_trunc24_slices"
    tr_top60 = W2A_DIR / "_tmp_trunc24_top60"
    for d in (tr_slices, tr_top60):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1) Truncated event slices for ALL 570 factors
    subprocess.run([sys.executable, str(here / "w2a_factors_part1.py"), "--cutoff", "2024-12-31", "--mode", "slice", "--out-dir", str(tr_slices)], check=True)
    subprocess.run([sys.executable, str(here / "w2a_factors_part2.py"), "--cutoff", "2024-12-31", "--mode", "slice", "--out-dir", str(tr_slices)], check=True)

    # 2) Truncated full-history matrices for ALL Top 60 steel factors (staged)
    _run_staged_cache(here, tr_top60, names_p, top60, cutoff="2024-12-31")

    ctx_full = load_grid_context(cutoff=None)
    ctx_tr = load_grid_context(cutoff="2024-12-31")
    c_f_map = ctx_full["c6_to_j"]
    col_f = np.array([c_f_map[str(c)] for c in ctx_tr["codes"]], dtype=np.int32)
    T_tr = ctx_tr["T_ev"]
    assert (ctx_full["dates_ev"][:T_tr] == ctx_tr["dates_ev"]).all()

    base = np.load(W2A_DIR / "w2a_eval_base.npz")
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
    print(f"[Step3 Trunc-20241231] {json.dumps(proof, ensure_ascii=False)}", flush=True)
    assert proof["zero_leakage_pass"], f"TRUNCATION LEAK DETECTED: {proof}"
    return proof


def main() -> None:
    t0 = time.time()
    manifest = json.load(open(W2A_DIR / "w2a_manifest.json", encoding="utf-8"))
    prelim = json.load(open(W2A_DIR / "_top60_prelim.json", encoding="utf-8"))
    df_lb = pd.read_csv(W2A_DIR / "w2a_520_factors_leaderboard.csv")
    top60 = prelim["top60_factors"]
    all_factors = [x["factor"] for x in manifest]

    noise_res = run_noise_perturbation(top60, n_draws=10)
    cache_full_top60(top60)
    trunc_proof = verify_truncation_20241231(all_factors, top60)

    # Assemble rich w2a_top60_steel_factors.json
    desc_map = {x["factor"]: x.get("desc", "") for x in manifest}
    lb_map = df_lb.set_index("factor").to_dict(orient="index")
    cl_map = prelim["top60_cluster_map"]

    steel_items = []
    for rk, fn in enumerate(top60, start=1):
        row = lb_map[fn]
        ns = noise_res[fn]
        steel_items.append({
            "rank": rk,
            "factor": fn,
            "domain": row["domain"],
            "cluster_id": int(cl_map[fn]),
            "desc": desc_map.get(fn, ""),
            "steel_score": float(row["steel_score"]),
            "cov_pct": float(row["cov_pct"]),
            "med_top5_tie": float(row["med_top5_tie"]),
            "era_pos_ic_cnt_of6": int(row["era_pos_ic_cnt_of6"]),
            "best_wr_pct": float(row["best_wr_pct"]),
            "best_wr_cell": str(row["best_wr_cell"]),
            "ta_w5_20d_ic_all": row.get("TA_W5_20d_All_IC"),
            "ta_w5_20d_ic_guard": row.get("TA_W5_20d_Guard_IC"),
            "ta_w5_20d_ic_is": row.get("TA_W5_20d_IS_IC"),
            "ta_w5_20d_ic_oos": row.get("TA_W5_20d_OOS_IC"),
            "ta_w5_20d_t5_wr": row.get("TA_W5_20d_All_T5WR"),
            "ta_w5_20d_t5_ret": row.get("TA_W5_20d_All_T5Ret"),
            "tb_w5_20d_ic_all": row.get("TB_W5_20d_All_IC"),
            "tb_w5_20d_t5_wr": row.get("TB_W5_20d_All_T5WR"),
            "tb_w5_20d_t5_ret": row.get("TB_W5_20d_All_T5Ret"),
            "tb_d0_10d_t5_wr": row.get("TB_D0_10d_All_T5WR"),
            "tb_d0_20d_t5_wr": row.get("TB_D0_20d_All_T5WR"),
            "noise_20pct_stability": ns,
            "cache_npy": str(TOP60_CACHE_DIR / f"{fn}.npy"),
        })

    out_json = {
        "meta": {
            "total_factors_tested": len(all_factors),
            "top60_count": len(steel_items),
            "top50_noise_pass_count": sum(1 for it in steel_items[:50] if it["noise_20pct_stability"]["noise_20pct_pass"]),
            "top60_noise_pass_count": sum(1 for it in steel_items if it["noise_20pct_stability"]["noise_20pct_pass"]),
            "num_orthogonal_clusters": prelim["num_orthogonal_clusters_top60"],
            "cache_dir": str(TOP60_CACHE_DIR),
            "shared_symlink": str(S1_SHARED_TOP60),
            "peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "truncation_20241231_proof": trunc_proof,
        "orthogonal_clusters": prelim["clusters"],
        "top60_steel_factors": steel_items,
    }
    with open(W2A_DIR / "w2a_top60_steel_factors.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    # Clean up temporary event-slice directory once all validations pass
    shutil.rmtree(TMP_SLICE_DIR, ignore_errors=True)
    check_mem("step3_complete")
    print(f"[Step3 COMPLETE] Saved w2a_top60_steel_factors.json & cached Top60 | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()

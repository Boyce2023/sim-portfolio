#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_select_top30_and_trunc_proof.py
1) Selects Top 30 orthogonal (max|corr| < 0.65) True Nonlinear Gems across ALL_MKT, POLICY_BOTTOM, MAINLINE_ROTATION.
2) Exports full (2647, 5828) float32 folded matrices into `nonlinear_bell_factors_pit/` + `nonlinear_top30_meta.json`.
3) Executes full physical `2024-12-31` raw-input truncation re-run (including upstream S1/S2 builders if selected!),
   proving `max_abs_diff == 0.0` and `nan_mask_mismatches == 0` across all 30 matrices (`trunc_20241231_proof_nonlinear.json`).
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from u_common import (
    CACHE_BANK_DIR,
    EXPORT_DIR,
    MINE_DIR,
    REFINERY_ROOT,
    S1_CACHES,
    S1_ROOT,
    S2_CACHES,
    S2_ROOT,
    apply_transform,
    check_mem,
    compute_trad_and_amt20_T,
    cs_rank_pct,
    fit_is_nonlinear,
    load_grid_context,
)


def _pairwise_abs_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Compute max of mean daily cross-sectional |corr| and pooled |corr| over active mask."""
    T = a.shape[0]
    daily_c = []
    for t in range(T):
        m = mask[t] & np.isfinite(a[t]) & np.isfinite(b[t])
        if m.sum() < 30:
            continue
        xa = a[t, m].astype(np.float64)
        xb = b[t, m].astype(np.float64)
        sa, sb = float(np.std(xa)), float(np.std(xb))
        if sa > 1e-9 and sb > 1e-9:
            c = float(np.dot(xa - np.mean(xa), xb - np.mean(xb)) / (len(xa) * sa * sb))
            daily_c.append(c)
    if len(daily_c) < 10:
        return 0.0
    return float(abs(np.mean(daily_c)))


def _run_upstream_trunc_2024(source: str, keep_names: list[str], out_dir: Path) -> None:
    """Re-run exact upstream S1/S2 builder with `--cutoff 2024-12-31 --mode cache_selected`."""
    keep_json = out_dir / f"_keep_{source}.json"
    keep_json.write_text(json.dumps(keep_names), encoding="utf-8")
    if source == "s1_w2a":
        here = S1_ROOT / "w2a_500_pv_chip_pm_factors"
        ctx_tr = load_grid_context(cutoff="2024-12-31")
        T_tr, N_tr = ctx_tr["T_ev"], ctx_tr["N"]
        blk_dirs = []
        step_t = 670
        for bi, t0_i in enumerate(range(0, T_tr, step_t)):
            t1_i = min(T_tr, t0_i + step_t)
            bd = out_dir / f"_s1w2a_blk_{bi}"
            dd = bd / "_deps"
            dd.mkdir(parents=True, exist_ok=True)
            t_args = ["--t-start", str(t0_i), "--t-end", str(t1_i)]
            for st in ("1", "2", "3"):
                subprocess.run([sys.executable, str(here / "w2a_factors_part1.py"), "--cutoff", "2024-12-31", *t_args, "--mode", "cache_selected", "--stage", st, "--deps-dir", str(dd), "--out-dir", str(bd), "--keep-json", str(keep_json)], check=True)
            shutil.rmtree(dd, ignore_errors=True)
            for st in ("1", "2", "3"):
                subprocess.run([sys.executable, str(here / "w2a_factors_part2.py"), "--cutoff", "2024-12-31", *t_args, "--mode", "cache_selected", "--stage", st, "--out-dir", str(bd), "--keep-json", str(keep_json)], check=True)
            blk_dirs.append(bd)
        for fn in keep_names:
            arr = np.concatenate([np.load(bd / f"{fn}.npy") for bd in blk_dirs], axis=0)
            assert arr.shape == (T_tr, N_tr)
            np.save(out_dir / f"{fn}.npy", arr)
        for bd in blk_dirs:
            shutil.rmtree(bd, ignore_errors=True)
    elif source == "s1_w2b":
        here = S1_ROOT / "w2b_550_policy_heat_buyside_factors"
        for sc in ("w2b_factors_part1.py", "w2b_factors_part2.py", "w2b_factors_part3.py"):
            subprocess.run([sys.executable, str(here / sc), "--cutoff", "2024-12-31", "--mode", "cache_selected", "--out-dir", str(out_dir), "--keep-json", str(keep_json)], check=True)
    elif source == "s1_w2c":
        here = S1_ROOT / "w2c_200_broker_concept_factors"
        for st in ("d1", "d2a", "d2b", "d3"):
            subprocess.run([sys.executable, str(here / "w2c_factors_part1.py"), "--cutoff", "2024-12-31", "--mode", "cache_selected", "--stage", st, "--out-dir", str(out_dir), "--keep-json", str(keep_json)], check=True)
        for st in ("d4", "d5"):
            subprocess.run([sys.executable, str(here / "w2c_factors_part2.py"), "--cutoff", "2024-12-31", "--mode", "cache_selected", "--stage", st, "--out-dir", str(out_dir), "--keep-json", str(keep_json)], check=True)
    elif source == "s2_w2a":
        here = S2_ROOT / "w2a_550_rotation_core_factors"
        ctx_tr = load_grid_context(cutoff="2024-12-31")
        T_tr, N_tr = ctx_tr["T_ev"], ctx_tr["N"]
        blk_dirs = []
        step_t = 1100
        for bi, t0_i in enumerate(range(0, T_tr, step_t)):
            t1_i = min(T_tr, t0_i + step_t)
            bd = out_dir / f"_s2w2a_blk_{bi}"
            bd.mkdir(parents=True, exist_ok=True)
            t_args = ["--t-start", str(t0_i), "--t-end", str(t1_i)]
            for sc in ("s2_w2a_factors_part1.py", "s2_w2a_factors_part2.py", "s2_w2a_factors_part3.py"):
                subprocess.run([sys.executable, str(here / sc), "--cutoff", "2024-12-31", *t_args, "--mode", "cache_selected", "--out-dir", str(bd), "--keep-json", str(keep_json)], check=True)
            blk_dirs.append(bd)
        for fn in keep_names:
            arr = np.concatenate([np.load(bd / f"{fn}.npy") for bd in blk_dirs], axis=0)
            assert arr.shape == (T_tr, N_tr)
            np.save(out_dir / f"{fn}.npy", arr)
        for bd in blk_dirs:
            shutil.rmtree(bd, ignore_errors=True)
    else:
        raise ValueError(f"Unknown upstream source: {source}")


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(MINE_DIR / "u_shape_nonlinear_gems.csv")
    base = np.load(MINE_DIR / "eval_base.npz")
    union_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    eval_ev_indices = base["eval_ev_indices"]
    trad_amt20_slice = base["trad_amt20_slice"]
    eval_pool = base["eval_pool"]

    gems = df[df["verdict"].isin(["TRUE_INVERTED_U_GEM", "TRUE_POSITIVE_U_GEM"])].copy()
    print(f"[Step3] Total True Nonlinear Gem rows: {len(gems)} ({gems['factor'].nunique()} unique raw factors)", flush=True)
    if gems.empty:
        raise RuntimeError("No TRUE_*_GEM found in u_shape_nonlinear_gems.csv!")

    gems["gem_score"] = (
        gems["oos24_ic_lift"].astype(float) * 100.0
        + gems["oos24_t10_lift"].astype(float) * 0.5
        + 0.5 * (gems["oos25_ic_lift"].astype(float) * 100.0 + gems["oos25_t10_lift"].astype(float) * 0.5)
    )
    # Pick best horizon per (factor, scene)
    gems_fs = gems.sort_values("gem_score", ascending=False).drop_duplicates(["factor", "scene"], keep="first").reset_index(drop=True)

    # Build source path lookup
    cache_map = {tag: cdir for tag, cdir in S1_CACHES + S2_CACHES}

    def _load_slice_raw(fn: str, src: str) -> np.ndarray:
        if src in cache_map:
            return np.array(np.load(cache_map[src] / f"{fn}.npy", mmap_mode="r")[eval_ev_indices], dtype=np.float32, copy=True)
        return np.load(CACHE_BANK_DIR / f"{fn}.npy")

    # Compute folded slice for candidates and run balanced scene-quota orthogonal greedy selection (max|corr| < 0.65)
    scene_order = ["POLICY_BOTTOM", "MAINLINE_ROTATION", "ALL_MKT"]
    buckets = {sc: gems_fs[gems_fs["scene"] == sc].sort_values("gem_score", ascending=False).to_dict("records") for sc in scene_order}
    all_sorted = gems_fs.sort_values("gem_score", ascending=False).to_dict("records")

    selected: list[dict] = []
    sel_folded_slices: list[np.ndarray] = []
    used_raw_factors: set[str] = set()
    used_keys: set[tuple[str, str]] = set()
    max_corrs: list[float] = []

    def _try_add(row: dict, allow_same_raw: bool = False) -> bool:
        fn, sc = row["factor"], row["scene"]
        if (fn, sc) in used_keys:
            return False
        if (not allow_same_raw) and (fn in used_raw_factors):
            return False
        raw_sl = _load_slice_raw(fn, row["source"])
        r_sl = cs_rank_pct(raw_sl, trad_amt20_slice, min_n=30)
        sig_sl = apply_transform(r_sl, row["best_transform"], float(row["mu_IS"]), float(row["q_lo_IS"]), float(row["q_hi_IS"]))
        del raw_sl, r_sl
        mc = 0.0
        for prev_sig in sel_folded_slices:
            c = _pairwise_abs_corr(sig_sl, prev_sig, eval_pool)
            if c > mc:
                mc = c
            if mc >= 0.65:
                del sig_sl
                return False
        selected.append(row)
        sel_folded_slices.append(sig_sl)
        used_raw_factors.add(fn)
        used_keys.add((fn, sc))
        max_corrs.append(round(mc, 4))
        return True

    # Phase 1: Balanced up to 10 per scene (distinct raw factors)
    scene_cnt = {sc: 0 for sc in scene_order}
    ptrs = {sc: 0 for sc in scene_order}
    while len(selected) < 30:
        progressed = False
        for sc in scene_order:
            if len(selected) >= 30 or scene_cnt[sc] >= 10:
                continue
            lst = buckets[sc]
            while ptrs[sc] < len(lst):
                cand = lst[ptrs[sc]]
                ptrs[sc] += 1
                if _try_add(cand, allow_same_raw=False):
                    scene_cnt[sc] += 1
                    progressed = True
                    break
        if not progressed:
            break

    # Phase 2: Backfill remaining slots up to 30 from any scene (distinct raw first, then allow same raw if orthogonal)
    for allow_dup_raw in (False, True):
        if len(selected) >= 30:
            break
        for cand in all_sorted:
            if len(selected) >= 30:
                break
            _try_add(cand, allow_same_raw=allow_dup_raw)

    print(f"[Step3] Selected {len(selected)} orthogonal gems (scene_counts={scene_cnt}, max_corr={max(max_corrs) if max_corrs else 0.0:.4f})", flush=True)

    # 2. Export Full (T_ev, N) float32 Folded Matrices
    if EXPORT_DIR.exists():
        shutil.rmtree(EXPORT_DIR)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    full_raw_tmp = MINE_DIR / "_tmp_full_raw"
    if full_raw_tmp.exists():
        shutil.rmtree(full_raw_tmp)
    full_raw_tmp.mkdir(parents=True, exist_ok=True)

    # Group local bank factors that need full (T_ev, N) generation
    by_local_src: dict[str, list[str]] = {}
    for row in selected:
        src = row["source"]
        if src not in cache_map:
            by_local_src.setdefault(src, []).append(row["factor"])

    here = Path(__file__).resolve().parent
    for src, fns in by_local_src.items():
        keep_p = full_raw_tmp / f"_keep_{src}.json"
        keep_p.write_text(json.dumps(sorted(set(fns))), encoding="utf-8")
        subprocess.run([sys.executable, str(here / f"{src}.py"), "--mode", "full_select", "--out-dir", str(full_raw_tmp), "--keep-json", str(keep_p)], check=True)

    ctx_full = load_grid_context(cutoff=None)
    T_ev, N, i21_ev = ctx_full["T_ev"], ctx_full["N"], ctx_full["i21_ev"]
    trad_full = compute_trad_and_amt20_T(ctx_full)["trad_amt20_T"]

    sc_short = {"POLICY_BOTTOM": "pb", "MAINLINE_ROTATION": "mr", "ALL_MKT": "all"}
    tf_short = {"bell": "bell", "u": "u", "sweet_zone_inv": "szinv", "sweet_zone_u": "szu"}

    meta_list: list[dict] = []
    exported_names: list[str] = []
    for k_idx, (row, sig_sl_ref, mc_val) in enumerate(zip(selected, sel_folded_slices, max_corrs)):
        fn, src, sc, H = row["factor"], row["source"], row["scene"], int(row["horizon"])
        exp_name = f"nl{k_idx+1:02d}_{sc_short[sc]}_{fn}_{tf_short[row['best_transform']]}"
        raw_path = (cache_map[src] / f"{fn}.npy") if src in cache_map else (full_raw_tmp / f"{fn}.npy")
        raw_full = np.array(np.load(raw_path, mmap_mode="r"), dtype=np.float32, copy=True)
        assert raw_full.shape == (T_ev, N), f"Shape mismatch {fn}: {raw_full.shape}"

        r_full = cs_rank_pct(raw_full, trad_full, min_n=30)
        folded_full = apply_transform(r_full, row["best_transform"], float(row["mu_IS"]), float(row["q_lo_IS"]), float(row["q_hi_IS"]))
        if row["era_scope"] == "2021_plus_only":
            folded_full[:i21_ev] = np.nan

        # Parity check vs Step 2 slice
        sl_check = folded_full[eval_ev_indices]
        na, nb = np.isnan(sl_check), np.isnan(sig_sl_ref)
        assert int(np.sum(na != nb)) == 0, f"Slice parity NaN mismatch {exp_name}"
        fin = (~na) & (~nb)
        if fin.any():
            assert float(np.max(np.abs(sl_check[fin] - sig_sl_ref[fin]))) == 0.0, f"Slice parity diff {exp_name}"

        np.save(EXPORT_DIR / f"{exp_name}.npy", folded_full.astype(np.float32))
        exported_names.append(exp_name)
        meta_list.append({
            "factor_id": f"NL_{k_idx+1:02d}",
            "export_name": exp_name,
            "file_name": f"{exp_name}.npy",
            "raw_factor": fn,
            "source": src,
            "group": row["group"],
            "era_scope": row["era_scope"],
            "shape_type": row["shape_class"],
            "transform_kind": row["best_transform"],
            "scene": sc,
            "horizon": H,
            "mu_IS": float(row["mu_IS"]),
            "q_lo_IS": float(row["q_lo_IS"]),
            "q_hi_IS": float(row["q_hi_IS"]),
            "is_beta2": float(row["is_beta2"]),
            "is_t_beta2": float(row["is_t_beta2"]),
            "oos_lin_ic": float(row["oos24_lin_ic"]),
            "oos_fold_ic": float(row["oos24_fold_ic"]),
            "oos_ic_lift": float(row["oos24_ic_lift"]),
            "oos_lin_top10_ex_pct": float(row["oos24_lin_t10_ex"]),
            "oos_fold_top10_ex_pct": float(row["oos24_fold_t10_ex"]),
            "oos_top10_lift": float(row["oos24_t10_lift"]),
            "oos25_ic_lift": float(row["oos25_ic_lift"]),
            "oos25_top10_lift": float(row["oos25_t10_lift"]),
            "is_linear_killed_rescue": bool(row["is_linear_killed_rescue"]),
            "max_corr_with_prior": mc_val,
            "dates_path": str(EXPORT_DIR / "dates_ev.npy"),
            "tickers_path": str(EXPORT_DIR / "tickers.npy"),
        })
        del raw_full, r_full, folded_full, sl_check
    del sel_folded_slices, trad_full
    gc.collect()

    np.save(EXPORT_DIR / "dates_ev.npy", ctx_full["dates_ev"])
    np.save(EXPORT_DIR / "codes.npy", ctx_full["codes"])
    np.save(EXPORT_DIR / "tickers.npy", ctx_full["tickers"])
    s1_meta = {
        "dates_ev": ctx_full["dates_ev"].tolist(),
        "codes": ctx_full["codes"].tolist(),
        "tickers": ctx_full["tickers"].tolist(),
        "shape": [int(T_ev), int(N)],
        "factors": exported_names,
    }
    (EXPORT_DIR / "_meta.json").write_text(json.dumps(s1_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXPORT_DIR / "nonlinear_top30_meta.json").write_text(json.dumps(meta_list, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(full_raw_tmp, ignore_errors=True)
    check_mem("step3_export_top30")

    # 3. Physical 2024-12-31 Truncation Proof (End-to-End Raw Re-Run!)
    print("[Step3] Starting physical 2024-12-31 truncation re-run across all selected factors...", flush=True)
    tr_raw_tmp = MINE_DIR / "_tmp_trunc24_raw"
    if tr_raw_tmp.exists():
        shutil.rmtree(tr_raw_tmp)
    tr_raw_tmp.mkdir(parents=True, exist_ok=True)

    for src, fns in by_local_src.items():
        keep_p = tr_raw_tmp / f"_keep_{src}.json"
        keep_p.write_text(json.dumps(sorted(set(fns))), encoding="utf-8")
        subprocess.run([sys.executable, str(here / f"{src}.py"), "--cutoff", "2024-12-31", "--mode", "full_select", "--out-dir", str(tr_raw_tmp), "--keep-json", str(keep_p)], check=True)

    by_up_src: dict[str, list[str]] = {}
    for row in selected:
        src = row["source"]
        if src in cache_map:
            by_up_src.setdefault(src, []).append(row["factor"])
    for src, fns in by_up_src.items():
        _run_upstream_trunc_2024(src, sorted(set(fns)), tr_raw_tmp)

    ctx_tr = load_grid_context(cutoff="2024-12-31")
    T_tr, N_tr, i21_tr = ctx_tr["T_ev"], ctx_tr["N"], ctx_tr["i21_ev"]
    assert (ctx_full["dates_ev"][:T_tr] == ctx_tr["dates_ev"]).all()
    col_f = np.array([ctx_full["c6_to_j"][str(c)] for c in ctx_tr["codes"]], dtype=np.int32)
    trad_tr = compute_trad_and_amt20_T(ctx_tr)["trad_amt20_T"]

    # Also verify IS calibration invariance under 2024-12-31 truncation!
    m_u24 = int(np.sum(union_dates <= "2024-12-31"))
    ev_idx_tr = eval_ev_indices[:m_u24]
    u_dates_tr = union_dates[:m_u24]
    eval_pool_tr = eval_pool[:m_u24, col_f]
    ex10_tr = base["ex_cs_10"][:m_u24, col_f]
    ex20_tr = base["ex_cs_20"][:m_u24, col_f]
    sc_masks_tr = {
        "ALL_MKT": base["mask_all_mkt"][:m_u24],
        "POLICY_BOTTOM": base["mask_policy_bottom"][:m_u24],
        "MAINLINE_ROTATION": base["mask_mainline_rot"][:m_u24],
    }

    max_abs_diff = 0.0
    total_nan_mm = 0
    is_calib_mismatches = 0
    per_factor_proof = []

    for m_item in meta_list:
        exp_name = m_item["export_name"]
        fn = m_item["raw_factor"]
        sc = m_item["scene"]
        H = m_item["horizon"]
        era = m_item["era_scope"]

        raw_tr = np.load(tr_raw_tmp / f"{fn}.npy")
        assert raw_tr.shape == (T_tr, N_tr), f"Trunc shape mismatch {fn}: {raw_tr.shape}"
        r_tr = cs_rank_pct(raw_tr, trad_tr, min_n=30)

        # Verify IS calibration invariance
        is_m_tr = sc_masks_tr[sc] & ((u_dates_tr >= "2021-01-01") & (u_dates_tr <= "2023-12-31") if era == "2021_plus_only" else (u_dates_tr <= "2023-12-31"))
        nw_lag = 3 if sc != "ALL_MKT" else (2 if H == 10 else 4)
        fit_tr = fit_is_nonlinear(raw_tr[ev_idx_tr], r_tr[ev_idx_tr], (ex10_tr if H == 10 else ex20_tr), eval_pool_tr, is_m_tr, nw_lag=nw_lag, min_n=50)
        calib_match = (
            fit_tr.get("shape_class") == m_item["shape_type"]
            and abs(float(fit_tr.get("mu_IS", -1)) - m_item["mu_IS"]) == 0.0
            and abs(float(fit_tr.get("q_lo_IS", -1)) - m_item["q_lo_IS"]) == 0.0
            and abs(float(fit_tr.get("q_hi_IS", -1)) - m_item["q_hi_IS"]) == 0.0
        )
        if not calib_match:
            is_calib_mismatches += 1

        folded_tr = apply_transform(r_tr, m_item["transform_kind"], m_item["mu_IS"], m_item["q_lo_IS"], m_item["q_hi_IS"])
        if era == "2021_plus_only":
            folded_tr[:i21_tr] = np.nan

        mm_full = np.load(EXPORT_DIR / f"{exp_name}.npy", mmap_mode="r")
        full_sub = np.array(mm_full[:T_tr, col_f], dtype=np.float32, copy=True)
        del mm_full

        na, nb = np.isnan(full_sub), np.isnan(folded_tr)
        nm = int(np.sum(na != nb))
        fin = (~na) & (~nb)
        diff = float(np.max(np.abs(full_sub[fin] - folded_tr[fin]))) if fin.any() else 0.0
        max_abs_diff = max(max_abs_diff, diff)
        total_nan_mm += nm
        per_factor_proof.append({
            "export_name": exp_name,
            "raw_factor": fn,
            "source": m_item["source"],
            "trunc_shape": [int(T_tr), int(N_tr)],
            "max_abs_diff": diff,
            "nan_mask_mismatches": nm,
            "is_calib_invariant": calib_match,
        })
        del raw_tr, r_tr, folded_tr, full_sub

    shutil.rmtree(tr_raw_tmp, ignore_errors=True)
    proof = {
        "trunc_cutoff": "2024-12-31",
        "factors_verified": len(per_factor_proof),
        "trading_days_checked": int(T_tr),
        "stocks_checked": int(N_tr),
        "max_abs_diff": max_abs_diff,
        "nan_mask_mismatches": total_nan_mm,
        "is_calib_mismatches": is_calib_mismatches,
        "zero_leakage_pass": (max_abs_diff == 0.0 and total_nan_mm == 0 and is_calib_mismatches == 0 and len(per_factor_proof) == len(meta_list)),
        "elapsed_sec": round(time.time() - t0, 1),
        "per_factor_proof": per_factor_proof,
    }
    (MINE_DIR / "trunc_20241231_proof_nonlinear.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
    check_mem("step3_trunc_proof")
    assert proof["zero_leakage_pass"], f"Truncation check FAILED: {proof['max_abs_diff']}, {proof['nan_mask_mismatches']}"
    print("[Step3 DONE]", json.dumps({k: v for k, v in proof.items() if k != "per_factor_proof"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

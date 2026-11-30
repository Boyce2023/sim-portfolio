#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 5 (Streaming < 1.3 GB Peak RSS):
1) Assemble:
   - astock2_track/inst_alt_factors_500_pit.parquet (2021-01-04..2026-11-26, 550+ float32 PIT factors, all tradable pool)
   - astock2_track/inst_alt_factors_long_2015_2026_pit.parquet (2015-01-05..2026-11-26, ~210 long-cycle float32 PIT factors)
2) When --verify-trunc is passed:
   - Re-runs Steps 0..5 under --cutoff 2024-12-31
   - Compares EVERY SINGLE factor column on dt <= 2024-12-31 against full version in column batches
   - Verifies exact (dt, c6) alignment, NaN mask parity, and max_abs_diff == 0.0!
"""
import argparse
import gc
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TRACK_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track")
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

import _common_2b as cm

import pyarrow.compute as pc

META_COLS = ["dt", "c6", "is_bj", "is_20cm", "is_cyb", "is_kcb", "mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1"]


def _assemble_arrow_2m(u_path: Path, part_paths: list[Path], out_path: Path, yr_start: int, yr_end: int, min_dt: str, label: str) -> list[str]:
    """Assemble row-aligned parquets in 2-month windows using pure PyArrow C++ (< 1.0 GB Peak RSS)."""
    t0 = time.time()
    windows = []
    for yr in range(yr_start, yr_end + 1):
        for m0, m1 in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)):
            d0 = max(min_dt, f"{yr}-{m0:02d}-01")
            d1 = f"{yr}-{m1:02d}-31"
            if d0 <= d1:
                windows.append((d0, d1))

    writer = None
    factor_cols: list[str] = []
    n_rows = 0
    meta_f32 = {"mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1"}

    for d0, d1 in windows:
        t_u = pq.read_table(u_path, columns=META_COLS, filters=[("dt", ">=", d0), ("dt", "<=", d1)]).combine_chunks()
        if t_u.num_rows == 0:
            del t_u
            continue
        ref_dt = t_u["dt"]
        ref_c6 = t_u["c6"]
        arrays = []
        names = []
        for mc in META_COLS:
            col = t_u[mc]
            if mc in meta_f32 and col.type != pa.float32():
                col = pc.cast(col, pa.float32())
            arrays.append(col)
            names.append(mc)
        del t_u

        for pk in part_paths:
            tk = pq.read_table(pk, filters=[("dt", ">=", d0), ("dt", "<=", d1)]).combine_chunks()
            assert tk.num_rows == len(ref_dt), f"{pk.name} [{d0}..{d1}] rows {tk.num_rows} != {len(ref_dt)}"
            assert pc.all(pc.equal(tk["dt"], ref_dt)).as_py(), f"{pk.name} [{d0}..{d1}] dt mismatch"
            assert pc.all(pc.equal(tk["c6"], ref_c6)).as_py(), f"{pk.name} [{d0}..{d1}] c6 mismatch"
            for cname in tk.schema.names:
                if cname in ("dt", "c6"):
                    continue
                col = tk[cname]
                if col.type != pa.float32():
                    col = pc.cast(col, pa.float32())
                arrays.append(col)
                names.append(cname)
            del tk
            pa.default_memory_pool().release_unused()

        if not factor_cols:
            factor_cols = [c for c in names if c not in META_COLS]
        tbl = pa.Table.from_arrays(arrays, names=names)
        n_rows += tbl.num_rows
        if writer is None:
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del arrays, tbl, ref_dt, ref_c6
        pa.default_memory_pool().release_unused()
        gc.collect()

    if writer:
        writer.close()
    cm.check_mem_guard(f"{label} {out_path.name}")
    print(f"[{label}] Saved {out_path} rows={n_rows}, factors={len(factor_cols)} in {time.time()-t0:.1f}s | RSS={cm.rss_mb()} MB", flush=True)
    return factor_cols


def assemble_long(tag: str, out_path: Path) -> list[str]:
    """Assemble 2015-2026 long-horizon matrix in 2-month Arrow windows (< 900 MB RSS)."""
    u_path = cm.CACHE_DIR / f"univ_{tag}.parquet"
    parts = [
        cm.CACHE_DIR / f"f3_top10_long_{tag}.parquet",
        cm.CACHE_DIR / f"f5_long_{tag}.parquet",
        cm.CACHE_DIR / f"f6_long_{tag}.parquet",
        cm.CACHE_DIR / f"f7_long_{tag}.parquet",
    ]
    return _assemble_arrow_2m(u_path, parts, out_path, 2015, 2026, "2015-01-01", f"Step5-Long-{tag}")


def assemble_500_21(tag: str, out_path: Path) -> list[str]:
    """Assemble 2021-2026 600+ factor matrix in 2-month Arrow windows (< 1.1 GB RSS)."""
    u_path = cm.CACHE_DIR / f"univ_{tag}.parquet"
    parts = [
        cm.CACHE_DIR / f"f1_{tag}.parquet",
        cm.CACHE_DIR / f"f2_{tag}.parquet",
        cm.CACHE_DIR / f"f3_top10_long_{tag}.parquet",
        cm.CACHE_DIR / f"f3_lhb_21_{tag}.parquet",
        cm.CACHE_DIR / f"f4_{tag}.parquet",
        cm.CACHE_DIR / f"f5_long_{tag}.parquet",
        cm.CACHE_DIR / f"f5_21_ext_{tag}.parquet",
        cm.CACHE_DIR / f"f6_long_{tag}.parquet",
        cm.CACHE_DIR / f"f7_long_{tag}.parquet",
    ]
    return _assemble_arrow_2m(u_path, parts, out_path, 2021, 2026, "2021-01-04", f"Step5-500-{tag}")


def verify_truncation_parity(full_p: Path, trunc_p: Path, label: str) -> dict:
    """Compare ALL factor columns on dt <= 2024-12-31 in column batches of 45 cols (< 1.1 GB RSS)."""
    t0 = time.time()
    pf_full = pq.ParquetFile(full_p)
    pf_tr = pq.ParquetFile(trunc_p)
    cols_tr = pf_tr.schema_arrow.names
    cols_full = pf_full.schema_arrow.names
    assert cols_tr == cols_full, f"Schema mismatch in {label}: {set(cols_tr)^set(cols_full)}"

    # Check key alignment first
    k_full = pd.read_parquet(full_p, columns=["dt", "c6"], filters=[("dt", "<=", "2024-12-31")])
    k_tr = pd.read_parquet(trunc_p, columns=["dt", "c6"])
    assert len(k_full) == len(k_tr), f"{label} row count mismatch: {len(k_full)} vs {len(k_tr)}"
    assert (k_full["dt"].to_numpy() == k_tr["dt"].to_numpy()).all() and (k_full["c6"].to_numpy() == k_tr["c6"].to_numpy()).all(), f"{label} key mismatch"
    n_rows = len(k_tr)
    del k_full, k_tr; gc.collect()

    factor_cols = [c for c in cols_tr if c not in ("dt", "c6")]
    max_diff_overall = 0.0
    worst_col = ""
    nan_mismatches = 0

    for i in range(0, len(factor_cols), 10):
        batch_cols = factor_cols[i : i + 10]
        df_f = pd.read_parquet(full_p, columns=batch_cols, filters=[("dt", "<=", "2024-12-31")])
        df_t = pd.read_parquet(trunc_p, columns=batch_cols)
        for c in batch_cols:
            a = df_f[c].to_numpy(dtype=np.float32)
            b = df_t[c].to_numpy(dtype=np.float32)
            na = np.isnan(a); nb = np.isnan(b)
            if not np.array_equal(na, nb):
                nan_mismatches += int(np.sum(na != nb))
            fin = (~na) & (~nb)
            if fin.any():
                d = float(np.max(np.abs(a[fin].astype(np.float64) - b[fin].astype(np.float64))))
                if d > max_diff_overall:
                    max_diff_overall = d
                    worst_col = c
        del df_f, df_t
        pa.default_memory_pool().release_unused()
        gc.collect()

    res = {
        "label": label,
        "rows_le_20241231": n_rows,
        "columns_checked": len(factor_cols),
        "nan_mask_mismatches": nan_mismatches,
        "max_abs_diff": max_diff_overall,
        "worst_col": worst_col,
        "zero_leakage_pass": (max_diff_overall == 0.0 and nan_mismatches == 0),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"[TRUNC-VERIFY {label}] {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


def _run_assemble_long(tag: str, out_s: str, res_s: str):
    cols = assemble_long(tag, Path(out_s))
    with open(res_s, "w") as f:
        json.dump(cols, f)


def _run_assemble_500(tag: str, out_s: str, res_s: str):
    cols = assemble_500_21(tag, Path(out_s))
    with open(res_s, "w") as f:
        json.dump(cols, f)


def _run_verify(full_s: str, tr_s: str, label: str, res_s: str):
    res = verify_truncation_parity(Path(full_s), Path(tr_s), label)
    with open(res_s, "w") as f:
        json.dump(res, f)


def spawn_call(fn, *args):
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=fn, args=args)
    p.start(); p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"Step5 {fn.__name__} failed exitcode={p.exitcode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-trunc", action="store_true")
    ap.add_argument("--skip-full", action="store_true")
    args = ap.parse_args()

    out_500 = cm.TRACK_DIR / "inst_alt_factors_500_pit.parquet"
    out_long = cm.TRACK_DIR / "inst_alt_factors_long_2015_2026_pit.parquet"
    tmp_r1 = cm.CACHE_DIR / "_tmp_r1.json"
    tmp_r2 = cm.CACHE_DIR / "_tmp_r2.json"

    if args.skip_full and out_500.exists() and out_long.exists():
        f_long_cols = [c for c in pq.ParquetFile(out_long).schema_arrow.names if c not in META_COLS]
        f_500_cols = [c for c in pq.ParquetFile(out_500).schema_arrow.names if c not in META_COLS]
    else:
        spawn_call(_run_assemble_long, "full", str(out_long), str(tmp_r1))
        spawn_call(_run_assemble_500, "full", str(out_500), str(tmp_r2))
        f_long_cols = json.load(open(tmp_r1))
        f_500_cols = json.load(open(tmp_r2))
        tmp_r1.unlink(missing_ok=True); tmp_r2.unlink(missing_ok=True)

    audit = {
        "full_500_cols": len(f_500_cols),
        "full_long_cols": len(f_long_cols),
        "out_500_mb": round(out_500.stat().st_size / 1e6, 2),
        "out_long_mb": round(out_long.stat().st_size / 1e6, 2),
    }

    if args.verify_trunc:
        cutoff = "2024-12-31"
        t_tag = cm.tag_for_cutoff(cutoff)
        for script in [
            "step0_build_universe.py",
            "step1_build_f1_f2_cninfo.py",
            "step2_build_f3_top10_lhb.py",
            "step3_build_f4_sentiment_news.py",
            "step4_build_f5_f6_f7_cluster_rd_gene.py",
        ]:
            cmd = [sys.executable, str(cm.TRACK_DIR / script), "--cutoff", cutoff]
            print(f"[TRUNC-RUN] {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)

        tr_long = cm.CACHE_DIR / f"inst_alt_factors_long_{t_tag}.parquet"
        tr_500 = cm.CACHE_DIR / f"inst_alt_factors_500_{t_tag}.parquet"
        spawn_call(_run_assemble_long, t_tag, str(tr_long), str(tmp_r1))
        spawn_call(_run_assemble_500, t_tag, str(tr_500), str(tmp_r2))
        spawn_call(_run_verify, str(out_500), str(tr_500), "500_2021_2026", str(tmp_r1))
        spawn_call(_run_verify, str(out_long), str(tr_long), "long_2015_2026", str(tmp_r2))
        v_500 = json.load(open(tmp_r1))
        v_long = json.load(open(tmp_r2))
        tmp_r1.unlink(missing_ok=True); tmp_r2.unlink(missing_ok=True)
        audit["truncation_2024_12_31"] = {"panel_500": v_500, "panel_long": v_long}

    with open(cm.CACHE_DIR / "step5_assembly_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"[Step5] Assembly Audit: {json.dumps(audit, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()

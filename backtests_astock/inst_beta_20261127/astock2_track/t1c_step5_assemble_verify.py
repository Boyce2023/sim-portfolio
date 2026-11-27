#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1C Step 5 (Spawn-Isolated Half-Year Streaming < 1.3 GB Peak RSS):
1) Assemble astock2_track/inst_fund_us_factors_2015_2026_pit.parquet (2015-2026, float32, snappy).
2) When --verify-trunc is passed:
   - Re-run Steps 0..4 under --cutoff 2024-12-31
   - Assemble truncated matrix and check EVERY SINGLE factor column on dt <= 2024-12-31
   - Enforce exact (dt, c6) alignment, 0 NaN mask mismatches, and max_abs_diff == 0.0!
"""
import argparse
import gc
import json
import multiprocessing as mp
import shutil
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

import t1c_common as cm

META_COLS = ["dt", "c6", "is_bj", "is_20cm", "is_cyb", "is_kcb", "mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1"]


def _worker_assemble_half(args_t: tuple) -> tuple[str, list[str], int, float]:
    tag, s_d, e_d, out_part = args_t
    flt = [("dt", ">=", s_d), ("dt", "<=", e_d)]
    du = pd.read_parquet(cm.CACHE_DIR / f"univ_{tag}.parquet", columns=META_COLS, filters=flt).reset_index(drop=True)
    if du.empty:
        return "", [], 0, cm.rss_mb()

    dt_u = du["dt"].to_numpy()
    c6_u = du["c6"].to_numpy()
    n_rows = len(du)

    arrs: dict[str, pa.Array] = {}
    for c in META_COLS:
        if c in ("mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1"):
            arrs[c] = pa.array(du[c].to_numpy(dtype=np.float32), type=pa.float32())
        elif c in ("is_bj", "is_20cm", "is_cyb", "is_kcb"):
            arrs[c] = pa.array(du[c].to_numpy(dtype=np.int8), type=pa.int8())
        else:
            arrs[c] = pa.array(du[c].astype(str).tolist(), type=pa.string())
    del du
    gc.collect()

    fcols: list[str] = []
    for fi in range(1, 7):
        df_i = pd.read_parquet(cm.CACHE_DIR / f"fam_f{fi}_{tag}.parquet", filters=flt).reset_index(drop=True)
        assert len(df_i) == n_rows, f"fam_f{fi} row mismatch in {s_d}..{e_d}: {len(df_i)} vs {n_rows}"
        assert (dt_u == df_i["dt"].to_numpy()).all() and (c6_u == df_i["c6"].to_numpy()).all(), f"fam_f{fi} key mismatch in {s_d}..{e_d}"
        for c in df_i.columns:
            if c in ("dt", "c6"):
                continue
            fcols.append(c)
            arrs[c] = pa.array(df_i[c].to_numpy(dtype=np.float32), type=pa.float32())
        del df_i
        pa.default_memory_pool().release_unused()
        gc.collect()

    tbl = pa.table(arrs)
    del arrs, dt_u, c6_u
    pq.write_table(tbl, out_part, compression="snappy", use_dictionary=["dt", "c6"], row_group_size=120_000)
    del tbl
    pa.default_memory_pool().release_unused()
    gc.collect()
    cm.check_mem_guard(f"assemble_half {tag} {s_d}")
    return str(out_part), fcols, n_rows, cm.rss_mb()


def _worker_stitch(args_t: tuple) -> float:
    part_paths, out_path_str = args_t
    out_path = Path(out_path_str)
    writer = None
    for p in part_paths:
        tbl = pq.read_table(p)
        if writer is None:
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="snappy", use_dictionary=["dt", "c6"])
        writer.write_table(tbl, row_group_size=120_000)
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
    if writer is not None:
        writer.close()
    cm.check_mem_guard(f"stitch {out_path.name}")
    return cm.rss_mb()


def assemble_matrix(tag: str, out_path: Path, max_yr: int) -> tuple[list[str], int]:
    t0 = time.time()
    tmp_dir = cm.CACHE_DIR / f"_tmp_s5_{tag}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for yr in range(2015, max_yr + 1):
        for half, (sd, ed) in enumerate(((f"{yr}-01-01", f"{yr}-06-30"), (f"{yr}-07-01", f"{yr}-12-31"))):
            tasks.append((tag, sd, ed, str(tmp_dir / f"part_{yr}_{half}.parquet")))

    ctx = mp.get_context("spawn")
    part_paths = []
    factor_cols = []
    n_rows = 0
    max_w_rss = 0.0
    with ctx.Pool(processes=1, maxtasksperchild=1) as pool:
        for p_str, fcols, nr, wrss in pool.map(_worker_assemble_half, tasks):
            if nr > 0:
                part_paths.append(p_str)
                if not factor_cols:
                    factor_cols = fcols
                n_rows += nr
                max_w_rss = max(max_w_rss, wrss)

    with ctx.Pool(processes=1, maxtasksperchild=1) as pool:
        stitch_rss = pool.apply(_worker_stitch, ((part_paths, str(out_path)),))

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(
        f"[1C-Step5] Saved {out_path} rows={n_rows:,}, factors={len(factor_cols)} in {time.time()-t0:.1f}s "
        f"| half_peak={max_w_rss:.1f} MB | stitch_peak={stitch_rss:.1f} MB",
        flush=True,
    )
    return factor_cols, n_rows


def _worker_verify_year(args_t: tuple) -> dict:
    yr, full_s, trunc_s, factor_cols = args_t
    flt = [("dt", ">=", f"{yr}-01-01"), ("dt", "<=", f"{yr}-12-31")]
    kf = pd.read_parquet(full_s, columns=["dt", "c6"], filters=flt).reset_index(drop=True)
    kt = pd.read_parquet(trunc_s, columns=["dt", "c6"], filters=flt).reset_index(drop=True)
    assert len(kf) == len(kt), f"{yr} row mismatch: {len(kf)} vs {len(kt)}"
    assert (kf["dt"].to_numpy() == kt["dt"].to_numpy()).all() and (kf["c6"].to_numpy() == kt["c6"].to_numpy()).all(), f"{yr} key mismatch"
    n_yr = len(kt)
    del kf, kt

    max_diff = 0.0
    worst_col = ""
    nan_mm = 0
    bad_cols = []
    for i in range(0, len(factor_cols), 30):
        bcols = factor_cols[i : i + 30]
        df_f = pd.read_parquet(full_s, columns=bcols, filters=flt)
        df_t = pd.read_parquet(trunc_s, columns=bcols, filters=flt)
        for c in bcols:
            a = df_f[c].to_numpy(dtype=np.float64)
            b = df_t[c].to_numpy(dtype=np.float64)
            na = np.isnan(a)
            nb = np.isnan(b)
            nm = int(np.sum(na != nb))
            if nm > 0:
                nan_mm += nm
                bad_cols.append((yr, c, "nan_mismatch", nm))
            fin = (~na) & (~nb)
            if fin.any():
                d = float(np.max(np.abs(a[fin] - b[fin])))
                if d > 0.0:
                    bad_cols.append((yr, c, "val_diff", d))
                if d > max_diff:
                    max_diff = d
                    worst_col = c
        del df_f, df_t
        pa.default_memory_pool().release_unused()
        gc.collect()

    cm.check_mem_guard(f"verify_trunc {yr}")
    return {"yr": yr, "n_yr": n_yr, "nan_mm": nan_mm, "max_diff": max_diff, "worst_col": worst_col, "bad": bad_cols[:5], "rss": cm.rss_mb()}


def verify_truncation_parity(full_p: Path, trunc_p: Path) -> dict:
    t0 = time.time()
    pf_full = pq.ParquetFile(full_p)
    pf_tr = pq.ParquetFile(trunc_p)
    cols_tr = pf_tr.schema_arrow.names
    cols_full = pf_full.schema_arrow.names
    assert cols_tr == cols_full, f"Schema mismatch: {set(cols_tr)^set(cols_full)}"
    del pf_full, pf_tr

    factor_cols = [c for c in cols_tr if c not in ("dt", "c6")]
    tasks = [(yr, str(full_p), str(trunc_p), factor_cols) for yr in range(2015, 2025)]

    ctx = mp.get_context("spawn")
    n_rows = 0
    nan_mismatches = 0
    max_diff = 0.0
    worst_col = ""
    bad_cols = []
    peak_v_rss = 0.0
    with ctx.Pool(processes=1, maxtasksperchild=1) as pool:
        for r in pool.map(_worker_verify_year, tasks):
            n_rows += r["n_yr"]
            nan_mismatches += r["nan_mm"]
            if r["max_diff"] > max_diff:
                max_diff = r["max_diff"]
                worst_col = r["worst_col"]
            bad_cols.extend(r["bad"])
            peak_v_rss = max(peak_v_rss, r["rss"])

    res = {
        "cutoff": "2024-12-31",
        "rows_le_20241231": n_rows,
        "columns_checked": len(factor_cols),
        "nan_mask_mismatches": nan_mismatches,
        "max_abs_diff": max_diff,
        "worst_col": worst_col,
        "bad_cols_sample": bad_cols[:10],
        "zero_leakage_pass": (max_diff == 0.0 and nan_mismatches == 0),
        "verify_peak_rss_mb": round(peak_v_rss, 1),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"[TRUNC-VERIFY] {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-trunc", action="store_true")
    args = ap.parse_args()

    out_full = cm.TRACK_DIR / "inst_fund_us_factors_2015_2026_pit.parquet"
    fcols, n_rows = assemble_matrix("full", out_full, 2026)

    audit = {
        "output_parquet": str(out_full),
        "rows_2015_2026": n_rows,
        "factor_count": len(fcols),
        "size_mb": round(out_full.stat().st_size / 1e6, 2),
    }

    if args.verify_trunc:
        cutoff = "2024-12-31"
        t_tag = cm.tag_for_cutoff(cutoff)
        for sc in [
            "t1c_step0_universe.py",
            "t1c_step1_fund_f1_f2_f3.py",
            "t1c_step2_preannounce_f4.py",
            "t1c_step3_us_macro_f5.py",
            "t1c_step4_fund_holdings_f6.py",
        ]:
            cmd = [sys.executable, str(cm.TRACK_DIR / sc), "--cutoff", cutoff]
            print(f"[TRUNC-RUN] {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)

        tr_out = cm.CACHE_DIR / f"inst_fund_us_factors_{t_tag}.parquet"
        assemble_matrix(t_tag, tr_out, 2024)
        v_res = verify_truncation_parity(out_full, tr_out)
        audit["truncation_2024_12_31"] = v_res
        assert v_res["zero_leakage_pass"], f"TRUNCATION CHECK FAILED: {v_res}"

    with open(cm.CACHE_DIR / "step5_assembly_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"[1C-Step5] Audit: {json.dumps(audit, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()

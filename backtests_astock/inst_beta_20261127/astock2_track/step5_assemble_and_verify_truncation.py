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

META_COLS = ["dt", "c6", "is_bj", "is_20cm", "is_cyb", "is_kcb", "mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1"]


def assemble_long(tag: str, out_path: Path) -> list[str]:
    """Assemble 2015-2026 long-horizon matrix (f3_top10 + f5_long + f6_long + f7_long) in 300k streaming batches."""
    t0 = time.time()
    p_u = cm.CACHE_DIR / f"univ_{tag}.parquet"
    p_3 = cm.CACHE_DIR / f"f3_top10_long_{tag}.parquet"
    p_5 = cm.CACHE_DIR / f"f5_long_{tag}.parquet"
    p_6 = cm.CACHE_DIR / f"f6_long_{tag}.parquet"
    p_7 = cm.CACHE_DIR / f"f7_long_{tag}.parquet"

    pf_u = pq.ParquetFile(p_u)
    pf_3 = pq.ParquetFile(p_3)
    pf_5 = pq.ParquetFile(p_5)
    pf_6 = pq.ParquetFile(p_6)
    pf_7 = pq.ParquetFile(p_7)

    bs = 300_000
    writer = None
    factor_cols = []
    it_u = pf_u.iter_batches(batch_size=bs, columns=META_COLS)
    it_3 = pf_3.iter_batches(batch_size=bs)
    it_5 = pf_5.iter_batches(batch_size=bs)
    it_6 = pf_6.iter_batches(batch_size=bs)
    it_7 = pf_7.iter_batches(batch_size=bs)

    n_rows = 0
    for bu, b3, b5, b6, b7 in zip(it_u, it_3, it_5, it_6, it_7):
        du = bu.to_pandas()
        d3 = b3.to_pandas(); d5 = b5.to_pandas(); d6 = b6.to_pandas(); d7 = b7.to_pandas()
        assert (du["dt"].to_numpy() == d3["dt"].to_numpy()).all() and (du["c6"].to_numpy() == d3["c6"].to_numpy()).all(), "f3 alignment mismatch"
        assert (du["dt"].to_numpy() == d5["dt"].to_numpy()).all() and (du["c6"].to_numpy() == d5["c6"].to_numpy()).all(), "f5 alignment mismatch"
        assert (du["dt"].to_numpy() == d6["dt"].to_numpy()).all() and (du["c6"].to_numpy() == d6["c6"].to_numpy()).all(), "f6 alignment mismatch"
        assert (du["dt"].to_numpy() == d7["dt"].to_numpy()).all() and (du["c6"].to_numpy() == d7["c6"].to_numpy()).all(), "f7 alignment mismatch"

        for dsub in (d3, d5, d6, d7):
            dsub.drop(columns=["dt", "c6"], inplace=True)
            for c in dsub.columns:
                if dsub[c].dtype != np.float32:
                    dsub[c] = dsub[c].astype(np.float32)
        for mc in ("mcap_yi_t1", "amt5_yi_t1", "amt20_yi_t1", "mcap_pct_t1"):
            du[mc] = du[mc].astype(np.float32)

        df_m = pd.concat([du, d3, d5, d6, d7], axis=1)
        if not factor_cols:
            factor_cols = [c for c in df_m.columns if c not in META_COLS]
        n_rows += len(df_m)
        tbl = pa.Table.from_pandas(df_m, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del du, d3, d5, d6, d7, df_m, tbl
        pa.default_memory_pool().release_unused()
    if writer:
        writer.close()
    gc.collect()
    cm.check_mem_guard(f"assemble_long {tag}")
    print(f"[Step5-Long] Saved {out_path} rows={n_rows}, factors={len(factor_cols)} in {time.time()-t0:.1f}s", flush=True)
    return factor_cols


def _iter_2021_plus(path: Path, batch_size: int, columns=None):
    """Yield DataFrame chunks >= 2021-01-04 of exact size up to batch_size."""
    pf = pq.ParquetFile(path)
    buf = []
    buf_n = 0
    for b in pf.iter_batches(batch_size=batch_size, columns=columns):
        df = b.to_pandas()
        sub = df[df["dt"] >= "2021-01-04"]
        if sub.empty:
            continue
        buf.append(sub)
        buf_n += len(sub)
        while buf_n >= batch_size:
            cat = pd.concat(buf, ignore_index=True)
            yield cat.iloc[:batch_size].reset_index(drop=True)
            rem = cat.iloc[batch_size:].reset_index(drop=True)
            buf = [rem] if len(rem) > 0 else []
            buf_n = len(rem)
    if buf_n > 0:
        yield pd.concat(buf, ignore_index=True)


def assemble_500_21(tag: str, out_path: Path) -> list[str]:
    """Assemble 2021-2026 550+ factor matrix in 150k streaming batches (< 1.1 GB RSS)."""
    t0 = time.time()
    bs = 150_000
    it_u = _iter_2021_plus(cm.CACHE_DIR / f"univ_{tag}.parquet", bs, columns=META_COLS)
    it_1 = pq.ParquetFile(cm.CACHE_DIR / f"f1_{tag}.parquet").iter_batches(batch_size=bs)
    it_2 = pq.ParquetFile(cm.CACHE_DIR / f"f2_{tag}.parquet").iter_batches(batch_size=bs)
    it_3t = _iter_2021_plus(cm.CACHE_DIR / f"f3_top10_long_{tag}.parquet", bs)
    it_3l = pq.ParquetFile(cm.CACHE_DIR / f"f3_lhb_21_{tag}.parquet").iter_batches(batch_size=bs)
    it_4 = pq.ParquetFile(cm.CACHE_DIR / f"f4_{tag}.parquet").iter_batches(batch_size=bs)
    it_5l = _iter_2021_plus(cm.CACHE_DIR / f"f5_long_{tag}.parquet", bs)
    it_5e = pq.ParquetFile(cm.CACHE_DIR / f"f5_21_ext_{tag}.parquet").iter_batches(batch_size=bs)
    it_6 = _iter_2021_plus(cm.CACHE_DIR / f"f6_long_{tag}.parquet", bs)
    it_7 = _iter_2021_plus(cm.CACHE_DIR / f"f7_long_{tag}.parquet", bs)

    # Note: batch sizes on 21-only parquets might not align 1:1 with _iter_2021_plus if their internal row groups are 400k/500k!
    # Re-align cleanly by wrapping ALL streams in a uniform exact-size slicer!
    def exact_chunks(gen, is_arrow_batch: bool):
        buf = []
        buf_n = 0
        for item in gen:
            df = item.to_pandas() if is_arrow_batch else item
            buf.append(df)
            buf_n += len(df)
            while buf_n >= bs:
                cat = pd.concat(buf, ignore_index=True)
                yield cat.iloc[:bs].reset_index(drop=True)
                rem = cat.iloc[bs:].reset_index(drop=True)
                buf = [rem] if len(rem) > 0 else []
                buf_n = len(rem)
        if buf_n > 0:
            yield pd.concat(buf, ignore_index=True)

    s_u = exact_chunks(it_u, False)
    s_1 = exact_chunks(it_1, True)
    s_2 = exact_chunks(it_2, True)
    s_3t = exact_chunks(it_3t, False)
    s_3l = exact_chunks(it_3l, True)
    s_4 = exact_chunks(it_4, True)
    s_5l = exact_chunks(it_5l, False)
    s_5e = exact_chunks(it_5e, True)
    s_6 = exact_chunks(it_6, False)
    s_7 = exact_chunks(it_7, False)

    writer = None
    factor_cols = []
    n_rows = 0
    for du, d1, d2, d3t, d3l, d4, d5l, d5e, d6, d7 in zip(s_u, s_1, s_2, s_3t, s_3l, s_4, s_5l, s_5e, s_6, s_7):
        for nm, ds in [("f1", d1), ("f2", d2), ("f3t", d3t), ("f3l", d3l), ("f4", d4), ("f5l", d5l), ("f5e", d5e), ("f6", d6), ("f7", d7)]:
            assert len(ds) == len(du), f"{nm} len mismatch {len(ds)} vs {len(du)}"
            assert (du["dt"].to_numpy() == ds["dt"].to_numpy()).all() and (du["c6"].to_numpy() == ds["c6"].to_numpy()).all(), f"{nm} key mismatch"
            ds.drop(columns=["dt", "c6"], inplace=True)
            for c in ds.columns:
                if ds[c].dtype != np.float32:
                    ds[c] = ds[c].astype(np.float32)

        df_m = pd.concat([du, d1, d2, d3t, d3l, d4, d5l, d5e, d6, d7], axis=1)
        if not factor_cols:
            factor_cols = [c for c in df_m.columns if c not in META_COLS]
        n_rows += len(df_m)
        tbl = pa.Table.from_pandas(df_m, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del du, d1, d2, d3t, d3l, d4, d5l, d5e, d6, d7, df_m, tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
    if writer:
        writer.close()
    cm.check_mem_guard(f"assemble_500_21 {tag}")
    print(f"[Step5-500] Saved {out_path} rows={n_rows}, factors={len(factor_cols)} in {time.time()-t0:.1f}s", flush=True)
    return factor_cols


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
    args = ap.parse_args()

    out_500 = cm.TRACK_DIR / "inst_alt_factors_500_pit.parquet"
    out_long = cm.TRACK_DIR / "inst_alt_factors_long_2015_2026_pit.parquet"
    tmp_r1 = cm.CACHE_DIR / "_tmp_r1.json"
    tmp_r2 = cm.CACHE_DIR / "_tmp_r2.json"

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

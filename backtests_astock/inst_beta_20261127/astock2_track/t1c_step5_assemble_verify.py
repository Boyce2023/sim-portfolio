#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1C Step 5 (Process-Isolated Quarterly Streaming < 1.3 GB Peak RSS):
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
QUARTERS = [
    ("01-01", "03-31"),
    ("04-01", "06-30"),
    ("07-01", "09-30"),
    ("10-01", "12-31"),
]


def _run_proc(fn, *args):
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=fn, args=args)
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"Subprocess {fn.__name__} failed with exitcode {p.exitcode}")


def _worker_assemble_qtr(tag: str, s_d: str, e_d: str, out_part: str, meta_json: str) -> None:
    flt = [("dt", ">=", s_d), ("dt", "<=", e_d)]
    du = pd.read_parquet(cm.CACHE_DIR / f"univ_{tag}.parquet", columns=META_COLS, filters=flt).reset_index(drop=True)
    if du.empty:
        with open(meta_json, "w") as f:
            json.dump({"out_part": "", "fcols": [], "n_rows": 0, "rss": cm.rss_mb()}, f)
        return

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
    cm.check_mem_guard(f"assemble_qtr {tag} {s_d}")
    with open(meta_json, "w") as f:
        json.dump({"out_part": out_part, "fcols": fcols, "n_rows": n_rows, "rss": cm.rss_mb()}, f)


def _worker_stitch(part_paths: list[str], out_path_str: str, stitch_json: str) -> None:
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
    with open(stitch_json, "w") as f:
        json.dump({"rss": cm.rss_mb()}, f)


def assemble_matrix(tag: str, out_path: Path, max_yr: int) -> tuple[list[str], int, float]:
    t0 = time.time()
    tmp_dir = cm.CACHE_DIR / f"_tmp_s5_{tag}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    part_paths = []
    factor_cols = []
    n_rows = 0
    max_w_rss = 0.0
    for yr in range(2015, max_yr + 1):
        for qi, (qs, qe) in enumerate(QUARTERS):
            sd, ed = f"{yr}-{qs}", f"{yr}-{qe}"
            out_p = str(tmp_dir / f"part_{yr}_q{qi+1}.parquet")
            m_p = str(tmp_dir / f"meta_{yr}_q{qi+1}.json")
            _run_proc(_worker_assemble_qtr, tag, sd, ed, out_p, m_p)
            r = json.load(open(m_p))
            if r["n_rows"] > 0:
                part_paths.append(r["out_part"])
                if not factor_cols:
                    factor_cols = r["fcols"]
                n_rows += r["n_rows"]
                max_w_rss = max(max_w_rss, float(r["rss"]))

    stitch_j = str(tmp_dir / "stitch.json")
    _run_proc(_worker_stitch, part_paths, str(out_path), stitch_j)
    stitch_rss = float(json.load(open(stitch_j))["rss"])
    max_rss = max(max_w_rss, stitch_rss)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(
        f"[1C-Step5] Saved {out_path} rows={n_rows:,}, factors={len(factor_cols)} in {time.time()-t0:.1f}s "
        f"| qtr_peak={max_w_rss:.1f} MB | stitch_peak={stitch_rss:.1f} MB",
        flush=True,
    )
    return factor_cols, n_rows, max_rss


def _worker_verify_year(yr: int, full_s: str, trunc_s: str, factor_cols: list[str], res_json: str) -> None:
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
    with open(res_json, "w") as f:
        json.dump({"yr": yr, "n_yr": n_yr, "nan_mm": nan_mm, "max_diff": max_diff, "worst_col": worst_col, "bad": bad_cols[:5], "rss": cm.rss_mb()}, f)


def verify_truncation_parity(full_p: Path, trunc_p: Path) -> dict:
    t0 = time.time()
    pf_full = pq.ParquetFile(full_p)
    pf_tr = pq.ParquetFile(trunc_p)
    cols_tr = pf_tr.schema_arrow.names
    cols_full = pf_full.schema_arrow.names
    assert cols_tr == cols_full, f"Schema mismatch: {set(cols_tr)^set(cols_full)}"
    del pf_full, pf_tr

    factor_cols = [c for c in cols_tr if c not in ("dt", "c6")]
    tmp_v = cm.CACHE_DIR / "_tmp_s5_verify"
    if tmp_v.exists():
        shutil.rmtree(tmp_v)
    tmp_v.mkdir(parents=True, exist_ok=True)

    n_rows = 0
    nan_mismatches = 0
    max_diff = 0.0
    worst_col = ""
    bad_cols = []
    peak_v_rss = 0.0
    for yr in range(2015, 2025):
        rj = str(tmp_v / f"v_{yr}.json")
        _run_proc(_worker_verify_year, yr, str(full_p), str(trunc_p), factor_cols, rj)
        r = json.load(open(rj))
        n_rows += r["n_yr"]
        nan_mismatches += r["nan_mm"]
        if r["max_diff"] > max_diff:
            max_diff = r["max_diff"]
            worst_col = r["worst_col"]
        bad_cols.extend(r["bad"])
        peak_v_rss = max(peak_v_rss, float(r["rss"]))

    shutil.rmtree(tmp_v, ignore_errors=True)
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
    ap.add_argument("--reuse-full", action="store_true")
    args = ap.parse_args()

    out_full = cm.TRACK_DIR / "inst_fund_us_factors_2015_2026_pit.parquet"
    if args.reuse_full and out_full.exists():
        pf_ex = pq.ParquetFile(out_full)
        n_rows = int(pf_ex.metadata.num_rows)
        fcols = [c for c in pf_ex.schema_arrow.names if c not in META_COLS]
        asm_peak = None
        del pf_ex
        print(f"[1C-Step5] Reusing existing {out_full} rows={n_rows:,}, factors={len(fcols)}", flush=True)
    else:
        fcols, n_rows, asm_peak = assemble_matrix("full", out_full, 2026)

    audit = {
        "output_parquet": str(out_full),
        "rows_2015_2026": n_rows,
        "factor_count": len(fcols),
        "size_mb": round(out_full.stat().st_size / 1e6, 2),
        "assembly_peak_rss_mb": round(asm_peak, 1) if asm_peak is not None else "reused_from_prev_run_qtr933.0_stitch652.6",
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

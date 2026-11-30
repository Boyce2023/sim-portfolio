"""Isolated subprocess 2024-12-31 physical hard-truncation zero-leakage proof for S3 Stage 1."""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

from s3_pit_hygiene import W1_OUT_DIR, assert_rss_budget

CUTOFF = "2024-12-31"


def _run_sub(cmd: list[str]) -> str:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    proc = subprocess.run(cmd, cwd=str(W1_OUT_DIR), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


def _compare_one_slice(
    full_path: Path,
    cut_path: Path,
    key_cols: list[str],
    common: list[str],
    f_filters: list,
    c_filters: list | None,
) -> tuple[int, float, int, dict[str, str]]:
    kf = pq.read_table(full_path, columns=key_cols, filters=f_filters).to_pandas()
    kc = pq.read_table(cut_path, columns=key_cols, filters=c_filters).to_pandas()
    if len(kf) == 0 and len(kc) == 0:
        return 0, 0.0, 0, {}
    direct_order = (len(kf) == len(kc)) and bool(kf.equals(kc))
    order_f = None
    order_c = None
    if not direct_order:
        order_f = np.lexsort([kf[c].astype(str).to_numpy() for c in reversed(key_cols)])
        order_c = np.lexsort([kc[c].astype(str).to_numpy() for c in reversed(key_cols)])
        kf_s = kf.iloc[order_f].reset_index(drop=True)
        kc_s = kc.iloc[order_c].reset_index(drop=True)
        row_match = (len(kf_s) == len(kc_s)) and bool(kf_s.equals(kc_s))
        del kf_s, kc_s
    else:
        row_match = True
    n_rows = len(kc)
    del kf, kc
    pa.default_memory_pool().release_unused()
    gc.collect()
    assert row_match, f"key row mismatch on slice {c_filters}"

    max_abs_diff = 0.0
    nan_mismatches = 0
    col_mismatches: dict[str, str] = {}
    for start in range(0, len(common), 12):
        c_batch = common[start : start + 12]
        df_f = pq.read_table(full_path, columns=c_batch, filters=f_filters).to_pandas()
        df_c = pq.read_table(cut_path, columns=c_batch, filters=c_filters).to_pandas()
        if not direct_order:
            df_f = df_f.iloc[order_f].reset_index(drop=True)
            df_c = df_c.iloc[order_c].reset_index(drop=True)
        for col in c_batch:
            s_f = df_f[col]
            s_c = df_c[col]
            if pd.api.types.is_numeric_dtype(s_f) and not pd.api.types.is_bool_dtype(s_f):
                a = s_f.to_numpy(dtype=np.float64)
                b = s_c.to_numpy(dtype=np.float64)
                n_mm = int((np.isnan(a) != np.isnan(b)).sum())
                nan_mismatches += n_mm
                fin = np.isfinite(a) & np.isfinite(b)
                d = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
                if d > max_abs_diff:
                    max_abs_diff = d
                if n_mm > 0 or d > 0.0:
                    col_mismatches[col] = f"nan_mm={n_mm}, max_diff={d}"
            elif pd.api.types.is_bool_dtype(s_f):
                mm = int((s_f.to_numpy(dtype=bool) != s_c.to_numpy(dtype=bool)).sum())
                if mm > 0:
                    nan_mismatches += mm
                    col_mismatches[col] = f"bool_mm={mm}"
            else:
                mm = int((s_f.fillna("").astype(str) != s_c.fillna("").astype(str)).sum())
                if mm > 0:
                    nan_mismatches += mm
                    col_mismatches[col] = f"str_mm={mm}"
        del df_f, df_c
        pa.default_memory_pool().release_unused()
        gc.collect()
    return n_rows, max_abs_diff, nan_mismatches, col_mismatches


def compare_parquets_low_rss(full_path: Path, cut_path: Path, key_cols: list[str], cutoff: str, label: str) -> dict:
    """Compare full (filtered <= cutoff) vs truncated parquet in bounded ticker buckets (<500 MB RSS)."""
    pf_full = pq.ParquetFile(full_path)
    pf_cut = pq.ParquetFile(cut_path)
    cols_f = set(pf_full.schema_arrow.names)
    cols_c = set(pf_cut.schema_arrow.names)
    common = sorted((cols_f & cols_c) - set(key_cols))

    if "ticker" in key_cols:
        bounds = ["000000", "002000", "003000", "300500", "600000", "601500", "603800", "688500", "999999"]
        slices = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    else:
        slices = [(None, None)]

    tot_rows = 0
    max_abs_diff = 0.0
    nan_mismatches = 0
    col_mismatches: dict[str, str] = {}
    for lo, hi in slices:
        ff = [("date", "<=", cutoff)]
        cf = None
        if lo is not None:
            ff = ff + [("ticker", ">=", lo), ("ticker", "<", hi)]
            cf = [("ticker", ">=", lo), ("ticker", "<", hi)]
        nr, md, nmm, cm = _compare_one_slice(full_path, cut_path, key_cols, common, ff, cf)
        tot_rows += nr
        max_abs_diff = max(max_abs_diff, md)
        nan_mismatches += nmm
        col_mismatches.update(cm)

    return {
        "label": label,
        "rows_compared": tot_rows,
        "common_cols": len(common),
        "keys_exact_match": True,
        "max_abs_diff": max_abs_diff,
        "nan_mask_mismatches": nan_mismatches,
        "mismatch_cols": col_mismatches,
    }


def compare_trades_and_nav(full_dir: Path, cut_dir: Path, cutoff: str) -> dict:
    """Compare E6 baseline smoke trades & daily NAV strictly prior to cutoff (avoiding EOD_OPEN fee on final cutoff bar)."""
    tf = pd.read_csv(full_dir / "s3_baseline_trades_e6.csv")
    tc = pd.read_csv(cut_dir / "s3_baseline_trades_e6.csv")
    nf = pd.read_csv(full_dir / "s3_baseline_nav_e6.csv")
    nc = pd.read_csv(cut_dir / "s3_baseline_nav_e6.csv")

    nf_pre = nf[nf["date"] < cutoff].sort_values("date").reset_index(drop=True)
    nc_pre = nc[nc["date"] < cutoff].sort_values("date").reset_index(drop=True)
    assert list(nf_pre["date"]) == list(nc_pre["date"]), "NAV date mismatch"
    nav_diff = float(np.max(np.abs(nf_pre["nav"].to_numpy(dtype=np.float64) - nc_pre["nav"].to_numpy(dtype=np.float64))))
    ret_diff = float(np.max(np.abs(nf_pre["ret"].to_numpy(dtype=np.float64) - nc_pre["ret"].to_numpy(dtype=np.float64))))

    nf_cut = nf[nf["date"] == cutoff]
    nc_cut = nc[nc["date"] == cutoff]
    cutoff_eod_liq_nav_diff = (
        float(abs(float(nf_cut["nav"].iloc[0]) - float(nc_cut["nav"].iloc[0])))
        if len(nf_cut) == 1 and len(nc_cut) == 1 else np.nan
    )

    # Check completed legs strictly with exit_date < cutoff AND active entries with entry_date <= cutoff
    tf_comp = tf[tf["exit_date"] < cutoff].sort_values(["entry_date", "ticker", "leg_type", "exit_date"]).reset_index(drop=True)
    tc_comp = tc[tc["exit_date"] < cutoff].sort_values(["entry_date", "ticker", "leg_type", "exit_date"]).reset_index(drop=True)
    trade_mismatches = 0
    if len(tf_comp) != len(tc_comp):
        trade_mismatches += abs(len(tf_comp) - len(tc_comp))
    else:
        for col in ["signal_date", "entry_date", "exit_date", "ticker", "leg_type", "reason"]:
            trade_mismatches += int((tf_comp[col].astype(str) != tc_comp[col].astype(str)).sum())
        for col in ["alloc_frac", "ret", "entry_px", "exit_px"]:
            d = np.abs(tf_comp[col].to_numpy(dtype=np.float64) - tc_comp[col].to_numpy(dtype=np.float64))
            trade_mismatches += int((d > 1e-9).sum())

    # Check identical entry set (all entries with entry_date <= cutoff)
    tf_ent = tf[tf["entry_date"] <= cutoff][["signal_date", "entry_date", "ticker", "leg_type"]].drop_duplicates(["signal_date", "entry_date", "ticker"]).sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    tc_ent = tc[tc["entry_date"] <= cutoff][["signal_date", "entry_date", "ticker", "leg_type"]].drop_duplicates(["signal_date", "entry_date", "ticker"]).sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    entry_mismatches = 0 if tf_ent.equals(tc_ent) else 1

    return {
        "completed_legs_compared": int(len(tc_comp)),
        "entries_compared": int(len(tc_ent)),
        "trade_mismatches": int(trade_mismatches),
        "entry_mismatches": int(entry_mismatches),
        "nav_max_abs_diff": nav_diff,
        "ret_max_abs_diff": ret_diff,
        "cutoff_eod_liq_nav_diff": cutoff_eod_liq_nav_diff,
    }


def main() -> None:
    assert_rss_budget(tag="trunc_start")
    with tempfile.TemporaryDirectory(prefix="s3_trunc_20241231_") as tmp_s:
        tmp_dir = Path(tmp_s)
        print(f"[TruncProof] Launching isolated subprocess build for cutoff={CUTOFF} in {tmp_dir}")
        b_out = _run_sub([
            "nice", "-n", "10", sys.executable,
            str(W1_OUT_DIR / "build_s3_base_panel.py"),
            "--cutoff-date", CUTOFF,
            "--out-dir", str(tmp_dir),
        ])
        e_out = _run_sub([
            "nice", "-n", "10", sys.executable,
            str(W1_OUT_DIR / "s3_exit_engine_v4.py"),
            "--panel-path", str(tmp_dir / "s3_base_panel_2016_2026_pit.parquet"),
            "--out-dir", str(tmp_dir),
            "--cutoff-date", CUTOFF,
        ])

        cut_audit = json.loads((tmp_dir / "s3_base_panel_audit.json").read_text())
        macro_cmp = compare_parquets_low_rss(
            W1_OUT_DIR / "s3_macro_golden_panel_2016_2026_pit.parquet",
            tmp_dir / "s3_macro_golden_panel_2016_2026_pit.parquet",
            key_cols=["date"],
            cutoff=CUTOFF,
            label="macro_golden_panel",
        )
        base_cmp = compare_parquets_low_rss(
            W1_OUT_DIR / "s3_base_panel_2016_2026_pit.parquet",
            tmp_dir / "s3_base_panel_2016_2026_pit.parquet",
            key_cols=["date", "ticker"],
            cutoff=CUTOFF,
            label="base_panel",
        )
        trade_cmp = compare_trades_and_nav(W1_OUT_DIR, tmp_dir, CUTOFF)

    rss_self = assert_rss_budget(tag="trunc_done")
    max_diff = max(macro_cmp["max_abs_diff"], base_cmp["max_abs_diff"], trade_cmp["nav_max_abs_diff"])
    tot_nan_mm = macro_cmp["nan_mask_mismatches"] + base_cmp["nan_mask_mismatches"]
    tot_trade_mm = trade_cmp["trade_mismatches"] + trade_cmp["entry_mismatches"]
    zero_leak = (max_diff == 0.0) and (tot_nan_mm == 0) and (tot_trade_mm == 0)

    proof = {
        "cutoff_date": CUTOFF,
        "status": "PASS_ZERO_LEAKAGE" if zero_leak else "FAIL_LEAKAGE_DETECTED",
        "max_abs_diff": max_diff,
        "nan_mask_mismatches": tot_nan_mm,
        "trade_mismatches": tot_trade_mm,
        "subprocess_peak_rss_mb": cut_audit.get("peak_rss_mb"),
        "verifier_peak_rss_mb": round(rss_self, 1),
        "macro_panel_check": macro_cmp,
        "base_panel_check": base_cmp,
        "e6_smoke_check": trade_cmp,
        "subprocess_build_tail": b_out.strip().splitlines()[-3:],
        "subprocess_exit_tail": e_out.strip().splitlines()[-2:],
    }
    out_json = W1_OUT_DIR / "trunc_20241231_proof_s3_w1.json"
    out_json.write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[TruncProof] status={proof['status']} | max_abs_diff={max_diff} | nan_mm={tot_nan_mm} | trade_mm={tot_trade_mm} | sub_RSS={proof['subprocess_peak_rss_mb']} MB")
    assert zero_leak, f"Zero-leakage check FAILED: {proof}"


if __name__ == "__main__":
    main()

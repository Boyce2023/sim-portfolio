#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_wave6b_pit_pool.py — 4-stage low-RSS builder & 2024-12-31 truncation verifier."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _wave6b_common import CACHE_DIR, VAL_HI, rss_mb
from _wave6b_data_builder import build_subproc1a
from _wave6b_t1_stream import run_subproc1b_t1
from _wave6b_aux_features import run_subproc2a_t2, run_subproc2b_aux

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def run_stage1a(cutoff: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cand, fwd, cal_df = build_subproc1a(cutoff)
    cand.to_parquet(f"/tmp/w6b_base_{tag}.parquet", index=False)
    fwd.to_parquet(f"/tmp/w6b_fwd_{tag}.parquet", index=False)
    cal_df.to_parquet(f"/tmp/w6b_cal_{tag}.parquet", index=False)


def run_stage1b(cutoff: str) -> None:
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cand = pd.read_parquet(f"/tmp/w6b_base_{tag}.parquet")
    cand = run_subproc1b_t1(cand, cutoff)
    cand.to_parquet(f"/tmp/w6b_base_{tag}.parquet", index=False)


def run_stage2a(cutoff: str) -> None:
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cand = pd.read_parquet(f"/tmp/w6b_base_{tag}.parquet")
    fwd = pd.read_parquet(f"/tmp/w6b_fwd_{tag}.parquet")
    cal_df = pd.read_parquet(f"/tmp/w6b_cal_{tag}.parquet")
    cand, fwd = run_subproc2a_t2(cand, fwd, cal_df, cutoff)
    cand.to_parquet(f"/tmp/w6b_base_{tag}.parquet", index=False)
    fwd.to_parquet(f"/tmp/w6b_fwd_{tag}.parquet", index=False)


def run_stage2b(cutoff: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cand = pd.read_parquet(f"/tmp/w6b_base_{tag}.parquet")
    fwd = pd.read_parquet(f"/tmp/w6b_fwd_{tag}.parquet")
    cal_df = pd.read_parquet(f"/tmp/w6b_cal_{tag}.parquet")
    cand = run_subproc2b_aux(cand, cal_df, cutoff)
    for c in cand.columns:
        assert not c.startswith("fwd_"), f"FORBIDDEN FWD COL: {c}"

    if cutoff == "2026-12-02":
        m_iv = cand["sig_date"].astype(str).to_numpy() <= VAL_HI
        cand.loc[m_iv].reset_index(drop=True).to_parquet(CACHE_DIR / "pool_isval.parquet", index=False, compression="zstd")
        fwd.loc[m_iv].reset_index(drop=True).to_parquet(CACHE_DIR / "fwd_isval.parquet", index=False, compression="zstd")
        cand.loc[~m_iv].reset_index(drop=True).to_parquet(CACHE_DIR / "pool_vault.parquet", index=False, compression="zstd")
        fwd.loc[~m_iv].reset_index(drop=True).to_parquet(CACHE_DIR / "fwd_vault.parquet", index=False, compression="zstd")
        cal_df.to_parquet(CACHE_DIR / "cal_full.parquet", index=False)
        meta = {
            "n_isval": int(m_iv.sum()), "n_vault": int((~m_iv).sum()),
            "n_10cm_isval": int((cand.loc[m_iv, "is_20cm"] == 0).sum()),
            "n_20cm_isval": int((cand.loc[m_iv, "is_20cm"] == 1).sum()),
            "n_pool_cols": int(cand.shape[1]), "n_fwd_cols": int(fwd.shape[1]),
            "rss_mb": rss_mb(),
        }
        (CACHE_DIR / "pool_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    else:
        cand.to_parquet(CACHE_DIR / "pool_trunc2024.parquet", index=False, compression="zstd")
        fwd.to_parquet(CACHE_DIR / "fwd_trunc2024.parquet", index=False, compression="zstd")
        cal_df.to_parquet(CACHE_DIR / "cal_trunc2024.parquet", index=False)

    for p in (f"/tmp/w6b_base_{tag}.parquet", f"/tmp/w6b_fwd_{tag}.parquet", f"/tmp/w6b_cal_{tag}.parquet", f"/tmp/w6b_bcn_{tag}.npz"):
        Path(p).unlink(missing_ok=True)


def verify_trunc() -> None:
    pf = pd.read_parquet(CACHE_DIR / "pool_isval.parquet")
    pt = pd.read_parquet(CACHE_DIR / "pool_trunc2024.parquet")
    safe_cut = "2024-12-27"
    a = pf[pf["sig_date"].astype(str) <= safe_cut].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    b = pt[pt["sig_date"].astype(str) <= safe_cut].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(a) == len(b), f"Row mismatch: {len(a)} vs {len(b)}"
    assert (a["sig_date"].to_numpy() == b["sig_date"].to_numpy()).all()
    assert (a["code6"].to_numpy() == b["code6"].to_numpy()).all()

    excl = {"date", "code6", "name", "mkt", "sig_date", "t1_date", "t2_date", "ticker", "best_sub_id", "j"}
    max_diff = 0.0
    worst = ""
    n_chk = 0
    for c in a.columns:
        if c in excl:
            continue
        if pd.api.types.is_numeric_dtype(a[c]) or a[c].dtype == bool:
            n_chk += 1
            va = a[c].to_numpy(np.float64)
            vb = b[c].to_numpy(np.float64)
            bn = np.isnan(va) & np.isnan(vb)
            d = float(np.max(np.where(bn, 0.0, np.abs(np.nan_to_num(va, nan=1e9) - np.nan_to_num(vb, nan=1e9)))))
            if d > max_diff:
                max_diff = d
                worst = c
    print(f"[Trunc Check <= {safe_cut}] rows={len(a):,} cols={n_chk} max_diff={max_diff:.2e} (worst={worst})", flush=True)
    assert max_diff < 1e-5, f"Truncation drift on {worst}: {max_diff}"
    (CACHE_DIR / "trunc_step1_audit.json").write_text(json.dumps({
        "safe_cut": safe_cut, "rows": int(len(a)), "cols_checked": n_chk, "max_diff": max_diff, "worst_col": worst,
    }, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "s1a_full", "s1b_full", "s2a_full", "s2b_full", "s1a_trunc", "s1b_trunc", "s2a_trunc", "s2b_trunc", "verify"], default="all")
    args = ap.parse_args()
    if args.stage == "all":
        for st in ("s1a_full", "s1b_full", "s2a_full", "s2b_full", "s1a_trunc", "s1b_trunc", "s2a_trunc", "s2b_trunc"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
        verify_trunc()
    elif args.stage == "s1a_full": run_stage1a("2026-12-02")
    elif args.stage == "s1b_full": run_stage1b("2026-12-02")
    elif args.stage == "s2a_full": run_stage2a("2026-12-02")
    elif args.stage == "s2b_full": run_stage2b("2026-12-02")
    elif args.stage == "s1a_trunc": run_stage1a("2024-12-31")
    elif args.stage == "s1b_trunc": run_stage1b("2024-12-31")
    elif args.stage == "s2a_trunc": run_stage2a("2024-12-31")
    elif args.stage == "s2b_trunc": run_stage2b("2024-12-31")
    elif args.stage == "verify": verify_trunc()


if __name__ == "__main__":
    main()

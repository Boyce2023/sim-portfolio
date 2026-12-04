#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_w7b_pit_pool.py — 4-stage low-RSS builder & 2024-12-31 physical truncation verifier."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _w7b_common import CACHE_DIR, VAL_HI, load_parquet_smart, rss_mb, save_parquet_smart
from _w7b_data_builder import build_subproc1a
from _w7b_t1_stream import run_subproc1b_t1
from _w7b_theme_kpl_policy import run_subproc2a_ctx, run_subproc2a_intra, run_subproc2b_kpl_policy_aux

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def run_stage1a(cutoff: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cand, fwd, cal_df, zt_snap = build_subproc1a(cutoff)
    cand.to_parquet(f"/tmp/w7b_base_{tag}.parquet", index=False)
    fwd.to_parquet(f"/tmp/w7b_fwd_{tag}.parquet", index=False)
    cal_df.to_parquet(f"/tmp/w7b_cal_{tag}.parquet", index=False)
    zt_snap.to_parquet(f"/tmp/w7b_zt_{tag}.parquet", index=False)


def run_stage1b(cutoff: str) -> None:
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cand = pd.read_parquet(f"/tmp/w7b_base_{tag}.parquet")
    cand = run_subproc1b_t1(cand, cutoff)
    cand.to_parquet(f"/tmp/w7b_base_{tag}.parquet", index=False)


def run_stage2a1(cutoff: str) -> None:
    run_subproc2a_ctx(cutoff)


def run_stage2a2(cutoff: str) -> None:
    run_subproc2a_intra(cutoff)


S2B_REQ_COLS = [
    "sig_date", "t1_date", "t2_date", "code6", "mkt_amt_yi", "real_free_mcap_yi", "float_mv_yi",
    "amt_yi", "amt_20d_mean", "t2_bsub_amt_sh", "seal_to_fmv_pct", "seal_ratio", "seal_sec",
    "zt_open_cnt", "is_yizi", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi",
    "lhb_north_net_yi", "lhb_inst_3d_sum", "lhb_inst_10d_sum", "lhb_lasa_buy_pct", "rzye_yi",
    "rzjme_yi", "reg_risk_10d", "reg_letter_10d", "zdjk_active", "sw2_name", "best_sub_id",
    "zt_plate", "zt_rsn_policy", "zt_rsn_ma", "t1_op_ret", "t1_buyable_open", "t2_buyable_open",
    "prev_pos_60d_box", "t2_bsub_cold_ign", "intra_sub_fb_time_rk", "t2_bsub_t4_nb",
    "t2_dual_t4_nb", "t2_any_brk", "t2_bcn_rel_mkt_2d_max", "t2_bsub_sp2", "t2_any_q1q2_nobrk",
    "t2_scis_t4", "t2_bsub_rel_10d", "ret_10d_ex_t0",
]


def run_stage2b(cutoff: str) -> None:
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cand_thin = pd.read_parquet(f"/tmp/w7b_base_{tag}.parquet", columns=S2B_REQ_COLS)
    cal_df = pd.read_parquet(f"/tmp/w7b_cal_{tag}.parquet")
    zt_snap = pd.read_parquet(f"/tmp/w7b_zt_{tag}.parquet")
    s2b_out = run_subproc2b_kpl_policy_aux(cand_thin, zt_snap, cal_df, cutoff)
    for c in s2b_out.columns:
        assert not c.startswith("fwd_"), f"FORBIDDEN FWD COL: {c}"
    s2b_out.to_parquet(f"/tmp/w7b_s2b_{tag}.parquet", index=False)


def run_stage2c(cutoff: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    cand = pd.read_parquet(f"/tmp/w7b_base_{tag}.parquet")
    s2b = pd.read_parquet(f"/tmp/w7b_s2b_{tag}.parquet")
    for c in ("t1_buyable_open", "t2_buyable_open"):
        cand[c] = s2b[c].to_numpy()
    add_cols = [c for c in s2b.columns if c not in cand.columns]
    cand = pd.concat([cand, s2b[add_cols]], axis=1)
    del s2b
    fwd = pd.read_parquet(f"/tmp/w7b_fwd_{tag}.parquet")
    cal_df = pd.read_parquet(f"/tmp/w7b_cal_{tag}.parquet")

    if cutoff == "2026-12-02":
        m_iv = cand["sig_date"].astype(str).to_numpy() <= VAL_HI
        save_parquet_smart(cand.loc[m_iv].reset_index(drop=True), CACHE_DIR / "pool_isval.parquet", max_rows=20_000)
        save_parquet_smart(fwd.loc[m_iv].reset_index(drop=True), CACHE_DIR / "fwd_isval.parquet", max_rows=25_000)
        save_parquet_smart(cand.loc[~m_iv].reset_index(drop=True), CACHE_DIR / "pool_vault.parquet", max_rows=20_000)
        save_parquet_smart(fwd.loc[~m_iv].reset_index(drop=True), CACHE_DIR / "fwd_vault.parquet", max_rows=25_000)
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
        save_parquet_smart(cand, CACHE_DIR / "pool_trunc2024.parquet", max_rows=20_000)
        save_parquet_smart(fwd, CACHE_DIR / "fwd_trunc2024.parquet", max_rows=25_000)
        cal_df.to_parquet(CACHE_DIR / "cal_trunc2024.parquet", index=False)

    for p in (f"/tmp/w7b_base_{tag}.parquet", f"/tmp/w7b_s2b_{tag}.parquet", f"/tmp/w7b_fwd_{tag}.parquet", f"/tmp/w7b_cal_{tag}.parquet", f"/tmp/w7b_zt_{tag}.parquet", f"/tmp/w7b_bcn_{tag}.npz"):
        Path(p).unlink(missing_ok=True)
    print(f"  [Stage2c {cutoff}] total_cols={cand.shape[1]} RSS={rss_mb()} MB", flush=True)


def verify_trunc() -> None:
    pf = load_parquet_smart(CACHE_DIR / "pool_isval.parquet")
    pt = load_parquet_smart(CACHE_DIR / "pool_trunc2024.parquet")
    safe_cut = "2024-12-27"
    a = pf[pf["sig_date"].astype(str) <= safe_cut].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    b = pt[pt["sig_date"].astype(str) <= safe_cut].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(a) == len(b), f"Row mismatch: {len(a)} vs {len(b)}"
    assert (a["sig_date"].to_numpy() == b["sig_date"].to_numpy()).all()
    assert (a["code6"].to_numpy() == b["code6"].to_numpy()).all()

    excl = {"date", "code6", "name", "mkt", "sig_date", "t1_date", "t2_date", "ticker", "best_sub_id", "sw2_name", "kpl_best_plate", "zt_plate", "j", "best_sub_k", "sw2_id"}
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
    ap.add_argument("--stage", choices=["all", "s1a_full", "s1b_full", "s2a1_full", "s2a2_full", "s2b_full", "s2c_full", "s1a_trunc", "s1b_trunc", "s2a1_trunc", "s2a2_trunc", "s2b_trunc", "s2c_trunc", "verify"], default="all")
    args = ap.parse_args()
    if args.stage == "all":
        for st in ("s1a_full", "s1b_full", "s2a1_full", "s2a2_full", "s2b_full", "s2c_full", "s1a_trunc", "s1b_trunc", "s2a1_trunc", "s2a2_trunc", "s2b_trunc", "s2c_trunc"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
        verify_trunc()
    elif args.stage == "s1a_full": run_stage1a("2026-12-02")
    elif args.stage == "s1b_full": run_stage1b("2026-12-02")
    elif args.stage == "s2a1_full": run_stage2a1("2026-12-02")
    elif args.stage == "s2a2_full": run_stage2a2("2026-12-02")
    elif args.stage == "s2b_full": run_stage2b("2026-12-02")
    elif args.stage == "s2c_full": run_stage2c("2026-12-02")
    elif args.stage == "s1a_trunc": run_stage1a("2024-12-31")
    elif args.stage == "s1b_trunc": run_stage1b("2024-12-31")
    elif args.stage == "s2a1_trunc": run_stage2a1("2024-12-31")
    elif args.stage == "s2a2_trunc": run_stage2a2("2024-12-31")
    elif args.stage == "s2b_trunc": run_stage2b("2024-12-31")
    elif args.stage == "s2c_trunc": run_stage2c("2024-12-31")
    elif args.stage == "verify": verify_trunc()


if __name__ == "__main__":
    main()

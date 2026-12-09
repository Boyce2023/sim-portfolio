#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_attention_cache.py — Build F5A + strictly PIT 5-dim attention cache & Layer-1 audit."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
for p in (str(OUT_DIR), str(SEESAW_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import attention_pit_lib as apl  # noqa: E402
import run_block1_l47_joint as rb1  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _save_npz(path: Path, sc0: np.ndarray, tr0: np.ndarray, br0: np.ndarray, hd0: np.ndarray, bun: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, sc0=sc0, tr0=tr0, br0=br0.astype("<U4"), hd0=hd0, **bun)


def main() -> None:
    t0 = time.time()
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ROOT / "sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)

    (_, _, _), (f5a_ctx, f5a_pctx, f5a_zf) = rb1.build_f5a_pair(full_cut, "full")
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0_f, tr0_f, _, br_f, hd_f = c2.apply_l47_scheme(f5a_ctx, f5a_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_f = s2.apply_zsxq_overlay(sc0_f, br_f, f5a_zf, rpit.ZCFG)

    # Parity check: build_queue_fast vs build_l45_queue
    qs_f = c2.build_fast_queue_static(f5a_ctx, full_cut)
    qd_fast = c2.build_queue_fast(qs_f, sc0_f, tr0_f, br_f, hd_f, f5a_ctx["b"]["rc0"], 95.0, top_k=int(sp["cfg"].get("top_k", 999)))
    r30 = rpit.run_l47_sim_h4(f5a_ctx, qd_fast, c2.IS_LO, full_cut, 30.0, 95.0, vf, None)
    mf = p2c.slice_d15_metrics(r30, c2.IS_LO, full_cut, True)
    md = p2c.slice_d15_metrics(r30, c2.IS_LO, "2025-12-31", True)
    mo = p2c.slice_d15_metrics(r30, "2026-01-01", full_cut, True)
    mv = p2c.slice_d15_metrics(r30, c2.VLT_LO, full_cut, True)
    print(f"[Parity build_queue_fast] DEV={md['mult']:.2f}x OOS26={mo['mult']:.2f}x VLT={mv['mult']:.2f}x FULL={mf['mult']:.2f}x")
    assert abs(mf["mult"] - 828.79) < 0.02 and abs(mv["mult"] - 6.81) < 0.02

    bun_f = apl.build_attention_bundle(f5a_ctx, sc0_f, full_cut)
    _save_npz(CACHE_DIR / "attn_full.npz", sc0_f, tr0_f, br_f, hd_f, bun_f)

    # Build trunc bundle & verify 100% zero-drift on <= 2024-12-31
    (_, _, _), (tr_ctx, tr_pctx, tr_zf) = rb1.build_f5a_pair(trunc_cut, "trunc")
    sc0_t, tr0_t, _, br_t, hd_t = c2.apply_l47_scheme(tr_ctx, tr_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_t = s2.apply_zsxq_overlay(sc0_t, br_t, tr_zf, rpit.ZCFG)
    bun_t = apl.build_attention_bundle(tr_ctx, sc0_t, trunc_cut)
    _save_npz(CACHE_DIR / "attn_trunc.npz", sc0_t, tr0_t, br_t, hd_t, bun_t)

    # Zero-drift assertion between full<=2024-12-31 and trunc
    df_f, df_t = f5a_ctx["b"]["df"], tr_ctx["b"]["df"]
    m_f24 = (df_f["date"].astype(str).to_numpy() <= trunc_cut) & (sc0_f > -1e8)
    m_t24 = sc0_t > -1e8
    assert int(m_f24.sum()) == int(m_t24.sum()), f"Elig count drift: {m_f24.sum()} vs {m_t24.sum()}"
    for k in bun_f:
        a, b = bun_f[k][m_f24], bun_t[k][m_t24]
        if a.dtype == bool:
            assert np.array_equal(a, b), f"Drift in {k}"
        else:
            assert np.allclose(a, b, atol=1e-5, equal_nan=True), f"Drift in {k}"
    print(f"[Trunc Zero-Drift Check] All {len(bun_f)} attention arrays 100% identical on <= {trunc_cut}!")

    # Merge onto cand_pool_f5a.parquet for ultra-fast Layer-1 inspection
    cand = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/fund_all_signals_l47_20261209/cand_pool_f5a.parquet")
    el_idx = np.flatnonzero(sc0_f > -1e8)
    att_df = pd.DataFrame({
        "date": df_f["date"].astype(str).to_numpy()[el_idx],
        "code6": df_f["code6"].astype(str).str.zfill(6).to_numpy()[el_idx],
    })
    for k, arr in bun_f.items():
        att_df[k] = arr[el_idx]
    merged = cand.merge(att_df, on=["date", "code6"], how="left", suffixes=("", "_recomp"))
    assert np.allclose(merged["fc_full"].fillna(0), merged["fc_full_recomp"].fillna(0), atol=1e-4)
    assert np.allclose(merged["pm_nh"].fillna(0), merged["pm_nh_recomp"].fillna(0), atol=1e-4)
    merged.drop(columns=[c for c in merged.columns if c.endswith("_recomp")], inplace=True)
    merged.to_parquet(OUT_DIR / "cand_attention_f5a.parquet", index=False)
    print(f"Saved cand_attention_f5a.parquet ({len(merged)} rows) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

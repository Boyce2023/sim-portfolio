#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2a_check_iv.py — Calibrate & freeze L4.4-B strictly on IS+VAL (<=2025-06-30, ZERO VAULT)."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L44B = Path(__file__).resolve().parent
if str(L44B) not in sys.path:
    sys.path.insert(0, str(L44B))

from l44b_common import (  # noqa: E402
    B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, EX_C6, IS_HI, IS_LO, L44B_CACHE,
    VAL_HI, VAL_LO, build_l41_queue, build_t2_theme_mats, compute_cscv_pbo,
    load_gap_pct_only, load_l41_fwd, load_l41_mkt_ew, load_l41_pool,
    load_px_hub, prepare_l41_extras, prepare_w10_features, rss_mb,
    run_l41_sim, score_l41_scheme, slice_d15_metrics,
)
from l44b_paired import compute_top1_paired_diff  # noqa: E402
from l44b_project import build_d5_open0925, project_t2_atoms_to_df  # noqa: E402
from l44b_scorers import score_l44b_scheme  # noqa: E402
from step1a_iv_diagnostics import eval_daily_top1_ew  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

MODELS = ["E0", "D_CLEAN", "D_STAGE", "D_BRANCH", "D_OPEN", "D_SPARSE2", "D_SPARSE2_OPEN"]


def main() -> None:
    t0 = time.time()
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI, "VAULT LEAKAGE FORBIDDEN"
    fwd = load_l41_fwd("iv")
    mkt_df = load_l41_mkt_ew("iv")
    gap = load_gap_pct_only("iv")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    tctx = build_t2_theme_mats(px, VAL_HI)
    proj = project_t2_atoms_to_df(df, tctx)
    d5 = build_d5_open0925(px, tctx, df, proj)
    del tctx
    gc.collect()

    sc_b1, hd_b1, br_b1, _, _ = score_l41_scheme(feat, extras, B1_SPEC)
    sc_e0, hd_e0, br_e0, rc_e0, tr_e0 = score_l44b_scheme(feat, proj, d5, "E0")
    max_e0_diff = float(np.max(np.abs(sc_b1 - sc_e0)))
    assert max_e0_diff < 1e-5, f"E0 parity mismatch: {max_e0_diff}"

    ds = feat["ds"]
    m_iv = ((ds >= IS_LO) & (ds <= IS_HI)) | ((ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI))))
    fwd_cols = {h: fwd[f"fwd_{h}d"].to_numpy(float) for h in (5, 8, 10, 15, 20)}
    mkt_maps = {h: dict(zip(mkt_df["date"].astype(str), mkt_df[f"ew_{h}d"].astype(float))) for h in (5, 8, 10, 15, 20)}

    iv_res: dict[str, Any] = {}
    daily_cols: list[np.ndarray] = []
    print(f"=== [L4.4-B IS+VAL Check (E0 parity diff={max_e0_diff:.1e})] ===")
    for mid in MODELS:
        sc, hd, br, rc, tr = score_l44b_scheme(feat, proj, d5, mid)
        qd = build_l41_queue(df, px, sc, 95.0, hd, br, feat["tie_ortho"], rc, tier_arr=tr, end_cutoff=VAL_HI)
        riv = run_l41_sim(px, qd, IS_LO, VAL_HI, 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5)
        assert riv["n_code6_ties"] == 0, f"{mid} code6 tie violation"
        mi = slice_d15_metrics(riv, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
        ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        t1 = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, m_iv)
        pd_stat, _ = compute_top1_paired_diff(px, df, ds, feat["tie_ortho"], gap, sc_e0, hd_e0, br_e0, sc, hd, br, include_vault=False)
        n_cand = int(((sc >= 95.0) & (gap >= -2.0) & (gap <= 4.5) & m_iv).sum())
        br_c = pd.Series(br[(sc >= 95.0) & (gap >= -2.0) & (gap <= 4.5) & m_iv]).value_counts().to_dict()
        daily_cols.append(riv["daily_ret"])
        p_iv = pd_stat["iv"]
        iv_res[mid] = {"is": mi, "val": mv, "iv": ma, "top1_ew": t1, "paired_iv": pd_stat, "n_cand": n_cand, "br_cand": br_c}
        print(
            f"  {mid:14s}: cand={n_cand:4d} | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x"
            f"(ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,cal={ma['calmar']:4.2f},n={ma['n']:2d})"
            f" | T1_EW={t1['mean']:+.2f}%(a={t1['alpha']:+.2f}%)"
            f" | PD_chg={p_iv['n_chg']:3d} d={p_iv['d_chg_pct']:+.2f}%(ex1={p_iv['d_chg_ex1_pct']:+.2f}%,wr={p_iv['chg_wr_pct']:4.1f}%)"
        )
        print(f"     br_cand={br_c}")

    pbo = compute_cscv_pbo(np.column_stack(daily_cols), S=8)
    print(f"  [CSCV PBO across {len(MODELS)} models on IS+VAL] PBO={pbo:.4f} | time={time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    (L44B_CACHE / "l44b_iv_check.json").write_text(json.dumps({"pbo": pbo, "results": iv_res}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

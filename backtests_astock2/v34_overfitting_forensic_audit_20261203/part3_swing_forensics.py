#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part3_swing_forensics.py — G7/G8/G9/G10 Forensic Overfitting Audit
for Objects 6-8: ERBO (W4B Base 89.5 / 89.0 & W2A 88.0), CM20 (W4B H4 C5 84.0), W6B (MODE_B + FIX_10D_EZ 59.0).

Runs each strategy in a clean memory-isolated subprocess (--only erbo|cm20|w6b).
Zero yfinance (D12). OMP_NUM_THREADS=1. Peak RSS <= 1600 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import itertools
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

AUDIT_DIR = Path(__file__).resolve().parent
TMP_CACHE = AUDIT_DIR / "_tmp_cache"
SIM_DIR = AUDIT_DIR.parent.parent
COEV_DIR = SIM_DIR / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203"
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W3_CACHE = COEV_DIR / "wave3b_cliff_hold_exit_opt" / "_cache"
W4B_DIR = COEV_DIR / "wave4b_erbo_20cm_mainline_reflexivity"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

for _p in (str(COEV_DIR), str(W2_DIR), str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo"), str(W4B_DIR), str(W6B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


DOF_SWING: dict[str, dict[str, Any]] = {
    "ERBO_W4B_Base_895": {
        "gate_and_cooldown": 2,      # d1_amt_yi >= 0.50, cd_stop=3
        "layer1_e2_base": 45,        # scorecards_e2 active path to sc_inst_t1o: 34 clip + 17 where across 53 cols (135 consts -> 45 eff DOFs)
        "layer2_thermo": 17,         # scorecards_erbo_thermo: 16 thermo/t1o rules + 1 tie bonus (37 consts)
        "layer3_w4b_readout": 8,     # 4 active readout terms (q1_decay, ma20, inst, q1_stk) x (weight + shape) (28 consts)
        "exit_and_thr": 9,           # E2_EXITS['BASE'] 8 params + thr=89.5
        "dof_eff": 81,
        "raw_ast_consts": 210,
        "ml_blackbox_rules": 0,
        "notes": "4-layer stack: E2_Inst_T1O(45) + Thermo(17) + W4B_Readout(8) + E2_BASE_Exit(8)+Thr(1)+Gate(2).",
    },
    "ERBO_W4B_Base_890": {
        "gate_and_cooldown": 2,
        "layer1_e2_base": 45,
        "layer2_thermo": 17,
        "layer3_w4b_readout": 8,
        "exit_and_thr": 9,
        "dof_eff": 81,
        "raw_ast_consts": 210,
        "ml_blackbox_rules": 0,
        "notes": "Post-hoc neighbor threshold thr=89.0 variant on identical W4B ERBO 4-layer stack.",
    },
    "ERBO_W2A_Inst_T1O": {
        "gate_and_cooldown": 2,
        "layer1_e2_base": 45,
        "layer2_thermo": 17,
        "layer3_w4b_readout": 0,
        "exit_and_thr": 9,           # E2_BASE(8) + thr=88.0
        "dof_eff": 73,
        "raw_ast_consts": 182,
        "ml_blackbox_rules": 0,
        "notes": "Wave 2A ERBO baseline without Wave 4B delta_erbo_primary layer.",
    },
    "CM20_W4B_H4_C5_840": {
        "gate_and_cooldown": 2,      # d1_amt_yi >= 0.35, d1_fmv_yi <= 150.0
        "layer1_e3_base": 40,        # scorecards_e3 active path to sc_inst_t1o: 31 clip + 14 where across 48 cols (117 consts -> 40 eff DOFs)
        "layer2_thermo": 22,         # scorecards_20cm_thermo: 21 thermo/t1o rules + 1 tie bonus (42 consts)
        "layer3_w4b_readout": 24,    # 12 active C5 terms x (weight + shape/PWL) (100+ consts)
        "exit_and_thr": 2,           # OPEN_CAUSAL_H4 (h=4) + thr=84.0
        "dof_eff": 90,
        "raw_ast_consts": 265,
        "ml_blackbox_rules": 0,
        "notes": "4-layer stack: E3_Inst_T1O(40) + Thermo(22) + W4B_C5_12Terms(24) + H4(1)+Thr(1)+Gate(2).",
    },
    "W6B_MODEB_590": {
        "gates_and_board_adj": 6,    # Table2 mainline + 1st board + MODE_B timing + 4 board-norm shifts
        "active_pwl_terms": 43,      # 27 active PWLs/binaries (after stripping 3 w=0 blocks) + 15 active tunable weights + t1_is_zt (-8)
        "exit_and_thr": 3,           # FIX_10D_EZ (h=10, ext_zt=True, zt_cap=15 -> 2) + min_score=59.0
        "dof_eff": 52,
        "raw_ast_consts": 215,
        "ml_blackbox_rules": 0,
        "notes": "27 active 0.1-pt PWL curves + 15 tunable weights + 4 board shifts + FIX_10D_EZ + thr=59.0.",
    },
}

EPOCHS = [
    ("FULL", "2021-01-04", "2026-12-02", False),
    ("IS", "2021-01-04", "2023-12-31", False),
    ("VAL_EX924", "2024-01-01", "2025-06-30", True),
    ("VAULT", "2025-07-01", "2026-12-02", False),
    ("Q4_2026", "2026-10-01", "2026-12-02", False),
]


def _slice_ep(df: pd.DataFrame, dcol: str, lo: str, hi: str, ex924: bool) -> pd.DataFrame:
    s = df[dcol].astype(str)
    m = (s >= lo) & (s <= hi)
    if ex924:
        m &= ~((s >= "2024-09-24") & (s <= "2024-10-10"))
    return df.loc[m]


def compute_mono(df: pd.DataFrame, sc_col: str, rcol: str, dcol: str = "sig_date") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ep, lo, hi, ex924 in EPOCHS:
        sub = _slice_ep(df, dcol, lo, hi, ex924)
        x = pd.to_numeric(sub[sc_col], errors="coerce").to_numpy(float)
        y = pd.to_numeric(sub[rcol], errors="coerce").to_numpy(float)
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        if len(x) < 12 or np.std(x) < 1e-12:
            out[ep] = {"n": int(len(x)), "bin_spearman": None, "row_spearman": None, "bins": []}
            continue
        row_sp = float(spearmanr(x, y).statistic)
        n_bins = 6 if len(x) >= 36 else max(2, min(4, len(x) // 4))
        q_idx = pd.qcut(pd.Series(x).rank(method="first"), n_bins, labels=False)
        bins, br, bm = [], [], []
        for b in sorted(np.unique(q_idx)):
            msk = (q_idx == b).to_numpy() if hasattr(q_idx, "to_numpy") else (q_idx == b)
            mn = float(np.mean(y[msk]) * 100.0)
            bins.append({
                "bin": int(b + 1), "n": int(msk.sum()),
                "sc_min": round(float(np.min(x[msk])), 3), "sc_max": round(float(np.max(x[msk])), 3),
                "mean_pct": round(mn, 3), "wr_pct": round(float(np.mean(y[msk] > 0) * 100.0), 2),
            })
            br.append(int(b + 1))
            bm.append(mn)
        bsp = float(spearmanr(br, bm).statistic)
        out[ep] = {
            "n": int(len(x)),
            "bin_spearman": round(bsp, 4) if np.isfinite(bsp) else None,
            "row_spearman": round(row_sp, 4) if np.isfinite(row_sp) else None,
            "mean_pct": round(float(np.mean(y) * 100.0), 3),
            "bins": bins,
        }
    return out


def compute_sel_alpha_df(
    trades: pd.DataFrame,
    raw_df: pd.DataFrame,
    rcol_raw: str,
    dcol_tr: str = "sig_date",
    dcol_raw: str = "sig_date",
    code_col_raw: str = "code",
    sc_col: str | None = None,
    thr: float | None = None,
) -> dict[str, Any]:
    ew_df = raw_df[np.isfinite(raw_df[rcol_raw])].groupby(dcol_raw, as_index=False).agg(
        n_raw=(rcol_raw, "size"),
        raw_ew=(rcol_raw, "mean"),
    )
    ew_map = dict(zip(ew_df[dcol_raw].astype(str), ew_df["raw_ew"].astype(float)))
    n_map = dict(zip(ew_df[dcol_raw].astype(str), ew_df["n_raw"].astype(int)))

    # Unchosen mean
    tr = trades.copy()
    tr["_sd"] = tr[dcol_tr].astype(str).str[:10]
    tr["_c6"] = tr["code"].astype(str).str.zfill(6)
    chosen_keys = set(zip(tr["_sd"], tr["_c6"]))
    sig_days = set(tr["_sd"])
    rp_sub = raw_df[raw_df[dcol_raw].astype(str).isin(sig_days) & np.isfinite(raw_df[rcol_raw])].copy()
    rp_sub["_c6"] = rp_sub[code_col_raw].astype(str).str.zfill(6)
    rp_unch = rp_sub[~rp_sub.apply(lambda r: (str(r[dcol_raw])[:10], r["_c6"]) in chosen_keys, axis=1)]
    unch_map = rp_unch.groupby(dcol_raw)[rcol_raw].mean().to_dict()

    tr["raw_ew"] = tr["_sd"].map(ew_map)
    tr["unch_ew"] = tr["_sd"].map(unch_map)
    tr["n_raw_day"] = tr["_sd"].map(n_map)

    # Also compute all-candidate-day signal EW alpha (sc >= thr vs raw_ew on days with signals >= thr)
    uncond_sig_ew: dict[str, Any] = {}
    if sc_col is not None and thr is not None:
        sig_pass = raw_df[np.isfinite(raw_df[rcol_raw]) & (pd.to_numeric(raw_df[sc_col], errors="coerce") >= float(thr))].copy()
        sig_pass["_raw_day"] = sig_pass[dcol_raw].astype(str).map(ew_map)
        for ep, lo, hi, ex924 in EPOCHS:
            sp_ep = _slice_ep(sig_pass, dcol_raw, lo, hi, ex924)
            if len(sp_ep):
                c_m = float(sp_ep[rcol_raw].mean() * 100.0)
                r_m = float(sp_ep["_raw_day"].mean() * 100.0)
                uncond_sig_ew[ep] = {"n_cand": int(len(sp_ep)), "cand_mean_pct": round(c_m, 3), "raw_matched_pct": round(r_m, 3), "alpha_pp": round(c_m - r_m, 3)}
            else:
                uncond_sig_ew[ep] = {"n_cand": 0, "alpha_pp": None}

    rcol_tr = "net_ret" if "net_ret" in tr.columns else "ret"
    ed_col = "entry_date" if "entry_date" in tr.columns else dcol_tr

    out: dict[str, Any] = {"uncond_pass_pool": uncond_sig_ew}
    for ep, lo, hi, ex924 in EPOCHS:
        sub = _slice_ep(tr, ed_col, lo, hi, ex924)
        if ep == "Q4_2026" and sub.empty:
            sub = _slice_ep(tr, "_sd", lo, hi, ex924)
        s_ok = sub[sub[rcol_tr].notna() & sub["raw_ew"].notna()]
        rp_ep = _slice_ep(ew_df, dcol_raw, lo, hi, ex924)
        if s_ok.empty:
            out[ep] = {
                "n_trades": 0, "chosen_mean_pct": None, "matched_raw_pool_pct": None,
                "unchosen_raw_pool_pct": None, "selection_alpha_pp": None,
                "all_gate_days_in_ep": int(len(rp_ep)),
                "all_gate_days_raw_ew_pct": round(float(rp_ep["raw_ew"].mean() * 100.0), 3) if len(rp_ep) else None,
            }
            continue
        cm = float(s_ok[rcol_tr].mean() * 100.0)
        rm = float(s_ok["raw_ew"].mean() * 100.0)
        um = float(s_ok["unch_ew"].mean() * 100.0) if s_ok["unch_ew"].notna().any() else None
        out[ep] = {
            "n_trades": int(len(s_ok)),
            "chosen_mean_pct": round(cm, 3),
            "matched_raw_pool_pct": round(rm, 3),
            "unchosen_raw_pool_pct": round(um, 3) if um is not None else None,
            "selection_alpha_pp": round(cm - rm, 3),
            "win_alpha_rate_pct": round(float(((s_ok[rcol_tr] - s_ok["raw_ew"]) > 0).mean() * 100.0), 2),
            "avg_raw_pool_n_per_day": round(float(s_ok["n_raw_day"].mean()), 1),
            "all_gate_days_in_ep": int(len(rp_ep)),
            "all_gate_days_raw_ew_pct": round(float(rp_ep["raw_ew"].mean() * 100.0), 3) if len(rp_ep) else None,
        }
    return out


def compute_cscv_pbo(daily_ret_matrix: np.ndarray, S: int = 8) -> dict[str, Any]:
    T, K = daily_ret_matrix.shape
    blk_len = T // S
    blocks = [daily_ret_matrix[i * blk_len : (i + 1) * blk_len] for i in range(S)]
    blk_log_sum = np.array([np.sum(np.log1p(np.clip(b, -0.95, 5.0)), axis=0) for b in blocks])
    blk_sum = np.array([np.sum(b, axis=0) for b in blocks])
    blk_sq = np.array([np.sum(b * b, axis=0) for b in blocks])
    blk_n = np.array([len(b) for b in blocks], dtype=float)
    combos = list(itertools.combinations(range(S), S // 2))
    n_lt, logits = 0, []
    for is_idx in combos:
        oos_idx = [i for i in range(S) if i not in is_idx]
        is_n, oos_n = blk_n[list(is_idx)].sum(), blk_n[oos_idx].sum()
        is_mu = blk_sum[list(is_idx)].sum(axis=0) / is_n
        is_sh = is_mu / np.sqrt(np.maximum(blk_sq[list(is_idx)].sum(axis=0) / is_n - is_mu ** 2, 1e-12))
        oos_mu = blk_sum[oos_idx].sum(axis=0) / oos_n
        oos_sh = oos_mu / np.sqrt(np.maximum(blk_sq[oos_idx].sum(axis=0) / oos_n - oos_mu ** 2, 1e-12))
        n_star = int(np.argmax(is_sh + 1e-9 * blk_log_sum[list(is_idx)].sum(axis=0)))
        rk = float(np.flatnonzero(np.argsort(oos_sh, kind="mergesort") == n_star)[0] + 1)
        wb = rk / float(K + 1)
        logits.append(math.log(wb / (1.0 - wb)))
        if wb <= 0.5:
            n_lt += 1
    return {
        "pbo": round(n_lt / len(combos), 4),
        "S": S, "n_splits": len(combos), "K_configs": K,
        "median_logit": round(float(np.median(logits)), 4),
    }


def _sim_daily_returns(sim: dict[str, Any]) -> np.ndarray:
    nav = sim["nav"].astype(np.float64)
    prev = np.r_[1.0, nav[:-1]]
    return nav / np.maximum(prev, 1e-12) - 1.0


def _summarize_coev(ce, sim: dict[str, Any], cal_df: pd.DataFrame, is_lo: str = "2021-01-04") -> dict[str, Any]:
    mf = ce.compute_metrics(sim, is_lo, "2026-12-02")
    mis = ce.compute_metrics(sim, is_lo, "2023-12-31")
    mvx = _compute_metrics_ex924(ce, sim, "2024-01-01", "2025-06-30")
    mvlt = ce.compute_metrics(sim, "2025-07-01", "2026-12-02")
    mq4 = ce.compute_metrics(sim, "2026-10-01", "2026-12-02")
    return {
        "full_n": mf["n"], "full_mult": mf["mult"], "full_ex3": mf["ex3_mult"],
        "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_wr_pct": mf["wr_pct"],
        "full_mean_pct": mf["avg_ret_pct"], "full_cagr_pct": mf["cagr_pct"],
        "is_mult": mis["mult"], "is_n": mis["n"],
        "val924_mult": mvx["mult"], "val924_n": mvx["n"],
        "vault_mult": mvlt["mult"], "vault_n": mvlt["n"], "vault_ex3": mvlt["ex3_mult"],
        "vault_mdd_pct": mvlt["mdd_pct"], "vault_wr_pct": mvlt["wr_pct"], "vault_mean_pct": mvlt["avg_ret_pct"],
        "vault_csi300_mult": mvlt["csi300_mult"],
        "vault_excess_csi300_pp": round((mvlt["mult"] - mvlt["csi300_mult"]) * 100.0, 2),
        "q4_2026_mult": mq4["mult"], "q4_2026_n": mq4["n"],
    }


def _compute_metrics_ex924(ce, sim: dict[str, Any], lo: str, hi: str) -> dict[str, Any]:
    # Recompute sim skipping 924 window trades cleanly via filtered nav ratio or re-running with exclude_924
    # For consistent grid evaluation, compute directly using ce.compute_metrics with 2024-01-01..2025-06-30 minus 924 trades
    dates = sim["cal_dates"]
    tr = sim["trades"]
    # Exact compound excluding trades whose signal_date in 2024-09-24..2024-10-10
    if tr.empty:
        return {"n": 0, "mult": 1.0}
    sub = tr[(tr["entry_date"] >= lo) & (tr["exit_date"] <= hi)].copy()
    sub_ex = sub[~((sub["sig_date"] >= "2024-09-24") & (sub["sig_date"] <= "2024-10-10"))]
    mult_ex = float((1.0 + sub_ex["net_ret"].astype(float)).prod()) if len(sub_ex) else 1.0
    return {"n": int(len(sub_ex)), "mult": round(mult_ex, 4)}


def _build_erbo_cm20_thermo(kind: str) -> None:
    """Subprocess A1: Compute W2A thermo scores only (no mainline/SFC loaded)."""
    import pyarrow.parquet as pq
    from scorecards_erbo_thermo import compute_erbo_thermo_scorecards
    from scorecards_20cm_thermo import compute_20cm_thermo_scorecards

    t0 = time.time()
    pfx = "erbo" if kind == "erbo" else "20cm"
    all_cols = pq.ParquetFile(W3_CACHE / f"pool_{pfx}_is.parquet").schema_arrow.names
    keep = [c for c in all_cols if c.startswith(("w1a_", "thm_", "t1o_")) or c in ("sig_date", "code", "d1_amt_yi", "d1_fmv_yi", "t1o_gap_pct")]
    df = pd.concat([pd.read_parquet(W3_CACHE / f"pool_{pfx}_{s}.parquet", columns=keep) for s in ("is", "val", "vault")], ignore_index=True)
    df = df.loc[:, ~df.columns.duplicated()].sort_values(["sig_date", "code"]).reset_index(drop=True)
    th_df = compute_erbo_thermo_scorecards(df) if kind == "erbo" else compute_20cm_thermo_scorecards(df)
    out = pd.DataFrame({
        "sig_date": df["sig_date"], "code": df["code"],
        "d1_fmv_yi": df["d1_fmv_yi"],
        "sc_final_eod": th_df["sc_final_eod"].to_numpy(),
        "sc_inst_eod": th_df["sc_inst_eod"].to_numpy(),
        "sc_inst_t1o": th_df["sc_inst_t1o"].to_numpy(),
        "tie_thermo": th_df["tie_thermo"].to_numpy(),
    })
    out.to_parquet(TMP_CACHE / f"_tmp_thermo_{kind}.parquet", index=False)
    print(f"[{kind}-thermo] rows={len(out):,} {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1600.0, f"RSS > 1600 MB in {kind}-thermo: {rss_mb()}"


def _build_erbo_cm20_mr(kind: str) -> None:
    """Subprocess A2: Attach mainline reflexivity (include_sfc=False) in fresh process (RSS ~ 1080 MB)."""
    import wave4b_features as w4f

    t0 = time.time()
    cal_df = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")
    end_dt = str(cal_df["date"].max())[:10]
    df = pd.read_parquet(TMP_CACHE / f"_tmp_thermo_{kind}.parquet")
    df = w4f.attach_features_to_df(df, cutoff=end_dt, include_sfc=False)
    keep_mr = [
        "sig_date", "code", "d1_fmv_yi", "sc_final_eod", "sc_inst_eod", "sc_inst_t1o", "tie_thermo",
        "mr_bsub_tr_q1_to_q34", "mr_bsub_q1_streak", "mr_bsub_score_track2_money",
        "mr_max_el20_2d", "mr_any_q2q1", "mr_max_b05_2d", "mr_dual_F_lhb_inst_cnt_2d",
        "mr_dual_score_track4_reflex", "mr_any_q1", "mr_any_q2", "mr_any_brk", "mr_max_b08_2d",
        "mr_any_brk_rec", "mr_sw2_F_us_decouple_signal", "mr_dual_F_big_core_dn", "mr_dual_other_top1_r1",
        "mr_scis_rel5", "mr_sw2_F_flash_1d_z60", "mr_dual_F_rel_spread_ratio_2d",
    ]
    keep_mr = [c for c in dict.fromkeys(keep_mr) if c in df.columns]
    df[keep_mr].to_parquet(TMP_CACHE / f"_tmp_mr_{kind}.parquet", index=False)
    print(f"[{kind}-mr] rows={len(df):,} cols={len(keep_mr)} {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1600.0, f"RSS > 1600 MB in {kind}-mr: {rss_mb()}"


def _build_erbo_cm20_sfc(kind: str) -> None:
    """Subprocess A3: Stream SFC features + compute W4B readouts in fresh process (RSS ~ 1050 MB)."""
    import wave4b_features as w4f
    import step3_r10_standalone as s3r
    from readout_erbo import compute_erbo_readouts
    from readout_20cm import compute_cm20_readouts

    t0 = time.time()
    cal_df = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")
    cal = [str(d)[:10] for d in cal_df["date"].tolist()]
    end_dt = cal[-1]
    df = pd.read_parquet(TMP_CACHE / f"_tmp_mr_{kind}.parquet")
    keys_df = pd.DataFrame({
        "date": df["sig_date"].astype(str).str[:10].values,
        "code6": df["code"].astype(str).str.zfill(6).values,
    })
    sfc_df = w4f._stream_sfc_for_keys(keys_df, end_dt, s3r.SFC_COMPACT_COLS, cal)
    for c in sfc_df.columns:
        df[c] = sfc_df[c].to_numpy()
    del sfc_df, keys_df; gc.collect()

    ro = compute_erbo_readouts(df) if kind == "erbo" else compute_cm20_readouts(df)
    out = pd.DataFrame({
        "sig_date": df["sig_date"], "code": df["code"],
        "sc_final_eod": df["sc_final_eod"], "sc_inst_eod": df["sc_inst_eod"],
        "sc_inst_t1o": df["sc_inst_t1o"], "tie_thermo": df["tie_thermo"],
    })
    for c in ro.columns:
        if c not in out.columns:
            out[c] = ro[c].to_numpy()
    out.to_parquet(TMP_CACHE / f"_tmp_ro_{kind}.parquet", index=False)
    print(f"[{kind}-sfc] rows={len(out):,} {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1600.0, f"RSS > 1600 MB in {kind}-sfc: {rss_mb()}"


def audit_erbo() -> dict[str, Any]:
    t0 = time.time()
    import _coev_engine as ce
    import pyarrow.parquet as pq
    from run_erbo_r1_to_r9 import gate_erbo, E2_EXITS
    from readout_erbo import compute_erbo_with_weight

    cal_df = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")
    end_dt = str(cal_df["date"].max())[:10]

    all_cols = pq.ParquetFile(W3_CACHE / "pool_erbo_is.parquet").schema_arrow.names
    keep_cols = [c for c in all_cols if c.startswith("f_") or c in ("sig_date", "code", "ticker", "pit_name", "best_theme", "t0_p_in", "t1_p_in", "t0_sell_c_str", "t1_buyable_open", "t1o_gap_pct", "d1_amt_yi", "d1_fmv_yi")]
    df = pd.concat([pd.read_parquet(W3_CACHE / f"pool_erbo_{s}.parquet", columns=keep_cols) for s in ("is", "val", "vault")], ignore_index=True)
    df = df.loc[:, ~df.columns.duplicated()].sort_values(["sig_date", "code"]).reset_index(drop=True)

    ro = pd.read_parquet(TMP_CACHE / "_tmp_ro_erbo.parquet")
    for c in ro.columns:
        if c not in ("sig_date", "code"):
            df[c] = ro[c].to_numpy()
    del ro; gc.collect()

    gate = np.asarray(gate_erbo(df, 0.50, 1e9), dtype=bool)
    out_base = ce.precompute_exit_outcomes(df, "OPEN", E2_EXITS["BASE"])
    buy_r, sell_r = ce.calc_fee_rates(30)
    raw_net = np.where(out_base["ok"].to_numpy(bool) & gate, (1.0 + out_base["g_ret"].to_numpy(float)) * (1.0 - buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    df["raw_net_open_base"] = raw_net
    # Also fixed 5d close-to-open net return (f_ac_6 / t1_p_in)
    p5_ok = gate & (df["t1_buyable_open"].to_numpy(np.int8) == 1) & np.isfinite(df["f_ac_6"].to_numpy(float)) & np.isfinite(df["t1_p_in"].to_numpy(float)) & (df["t1_p_in"].to_numpy(float) > 0)
    df["raw_net_5d"] = np.where(p5_ok, (df["f_ac_6"].to_numpy(float) / np.maximum(df["t1_p_in"].to_numpy(float), 1e-6)) * (1.0 - buy_r) * (1.0 - sell_r) - 1.0, np.nan)

    raw_ok_df = df[np.isfinite(df["raw_net_open_base"])].copy()
    w2a_ok_df = df[np.isfinite(df["raw_net_open_base"]) & (df["sc_inst_t1o"] >= 88.0)].copy()

    trunc_j = json.loads((W4B_DIR / "trunc_20241231_results.json").read_text())["erbo"]

    out_objects = {}
    variants = [
        ("ERBO_W4B_Base_895", "sc_w4b_erbo_base", "delta_erbo_primary", 89.5, True),
        ("ERBO_W4B_Base_890", "sc_w4b_erbo_base", "delta_erbo_primary", 89.0, True),
        ("ERBO_W2A_Inst_T1O", "sc_inst_t1o", None, 88.0, False),
    ]

    for nm, sc_c, delta_c, thr0, has_w in variants:
        sim0 = ce.run_single_slot_sim(df, out_base, cal_df, sc_c, thr0, "tie_thermo", gate, "2021-01-04", end_dt, 30, cd_stop=3, cd_all=1, exclude_924=False)
        sim0_vx = ce.run_single_slot_sim(df, out_base, cal_df, sc_c, thr0, "tie_thermo", gate, "2024-01-01", "2025-06-30", 30, cd_stop=3, cd_all=1, exclude_924=True)
        m0 = _summarize_coev(ce, sim0, cal_df)
        m0["val924_mult"] = ce.compute_metrics(sim0_vx, "2024-01-01", "2025-06-30")["mult"]
        m0["val924_n"] = ce.compute_metrics(sim0_vx, "2024-01-01", "2025-06-30")["n"]

        mono = compute_mono(raw_ok_df, sc_c, "raw_net_open_base", dcol="sig_date")
        # Threshold cliff sweep thr0 - 3 .. thr0 + 3 (step 0.5)
        offs = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        cliff_rows = []
        for off in offs:
            th_t = thr0 + off
            st = ce.run_single_slot_sim(df, out_base, cal_df, sc_c, th_t, "tie_thermo", gate, "2021-01-04", end_dt, 30, cd_stop=3, cd_all=1, exclude_924=False)
            mt = _summarize_coev(ce, st, cal_df)
            mt["thr"] = th_t
            cliff_rows.append(mt)

        # Restrict 1-step cliff calculation to adjacent 1.0-pt steps matching standard thr+-1/2/3 AND inspect 0.5-pt steps separately!
        step1_rows = [r for r in cliff_rows if abs((r["thr"] - thr0) % 1.0) < 1e-6]
        cliff_1pt_mean = max(abs(b["full_mean_pct"] - a["full_mean_pct"]) for a, b in zip(step1_rows[:-1], step1_rows[1:]))
        cliff_1pt_vlt = max([abs(b["vault_mean_pct"] - a["vault_mean_pct"]) for a, b in zip(step1_rows[:-1], step1_rows[1:]) if a["vault_n"] > 0 and b["vault_n"] > 0] or [0.0])
        cliff_05_mean = max(abs(b["full_mean_pct"] - a["full_mean_pct"]) for a, b in zip(cliff_rows[:-1], cliff_rows[1:]))
        cliff_1pt_cagr = max(abs(b["full_cagr_pct"] - a["full_cagr_pct"]) for a, b in zip(step1_rows[:-1], step1_rows[1:]))

        sel_alpha = compute_sel_alpha_df(sim0["trades"], raw_ok_df, "raw_net_open_base", sc_col=sc_c, thr=thr0)
        sel_5d = compute_sel_alpha_df(sim0["trades"], df[np.isfinite(df["raw_net_5d"])], "raw_net_5d")
        marg_w2a = compute_sel_alpha_df(sim0["trades"], w2a_ok_df, "raw_net_open_base") if has_w else {}

        # 15-cell perturbation + CSCV PBO
        w_grid = (0.8, 1.0, 1.2) if has_w else (0.9, 1.0, 1.1)
        t_grid = (-2.0, -1.0, 0.0, 1.0, 2.0)
        grid15, dr_cols = [], []
        n_strict = n_pos = 0
        for wm in w_grid:
            if has_w:
                df["_sc_p"] = compute_erbo_with_weight(df, "sc_inst_t1o", delta_c, wm)
            else:
                df["_sc_p"] = np.round(np.clip(50.0 + wm * (df[sc_c].to_numpy(float) - 50.0), 0.0, 100.0), 1)
            for off in t_grid:
                rg = ce.run_single_slot_sim(df, out_base, cal_df, "_sc_p", thr0 + off, "tie_thermo", gate, "2021-01-04", end_dt, 30, cd_stop=3, cd_all=1, exclude_924=False)
                rg_vx = ce.run_single_slot_sim(df, out_base, cal_df, "_sc_p", thr0 + off, "tie_thermo", gate, "2024-01-01", "2025-06-30", 30, cd_stop=3, cd_all=1, exclude_924=True)
                mg = _summarize_coev(ce, rg, cal_df)
                mg["val924_mult"] = ce.compute_metrics(rg_vx, "2024-01-01", "2025-06-30")["mult"]
                dr_cols.append(_sim_daily_returns(rg))
                ok_pos = (mg["val924_mult"] > 1.0) and (mg["vault_mult"] > 1.0)
                ok_st = ok_pos and (mg["vault_mult"] > mg["vault_csi300_mult"]) and (mg["full_mult"] >= 0.50 * m0["full_mult"])
                if ok_pos: n_pos += 1
                if ok_st: n_strict += 1
                grid15.append({"wm": wm, "off": off, "full_mult": mg["full_mult"], "val924_mult": mg["val924_mult"], "vault_mult": mg["vault_mult"], "pass_strict": ok_st, "pass_pos": ok_pos})

        cscv = compute_cscv_pbo(np.column_stack(dr_cols), S=8)
        dof_info = DOF_SWING[nm]
        dof = dof_info["dof_eff"]
        vlt_sp = mono["VAULT"]["bin_spearman"]
        vlt_al = sel_alpha["VAULT"]["selection_alpha_pp"]
        trunc_final = float(trunc_j["col_diffs_le_20241230"].get(sc_c, 0.0))

        gate_v2 = {
            "dof": dof, "n_trades": m0["full_n"],
            "n_over_dof": round(m0["full_n"] / float(dof), 3),
            "vault_n_over_dof": round(m0["vault_n"] / float(dof), 3),
            "ml_blackbox_rules": 0,
            "score_monotonicity_spearman": float(vlt_sp) if vlt_sp is not None else -1.0,
            "score_monotonicity_is_spearman": mono["IS"]["bin_spearman"],
            "score_monotonicity_val924_spearman": mono["VAL_EX924"]["bin_spearman"],
            "score_monotonicity_vault_spearman": mono["VAULT"]["bin_spearman"],
            "score_monotonicity_q4_2026_spearman": mono["Q4_2026"]["bin_spearman"],
            "max_threshold_cliff_pp": round(max(cliff_1pt_mean, cliff_1pt_vlt), 2),
            "max_threshold_cliff_1pt_full_pp": round(cliff_1pt_mean, 2),
            "max_threshold_cliff_1pt_vault_pp": round(cliff_1pt_vlt, 2),
            "max_threshold_cliff_05pt_full_pp": round(cliff_05_mean, 2),
            "max_threshold_cliff_cagr_pp": round(cliff_1pt_cagr, 2),
            "selection_alpha_oos_pp": float(vlt_al) if vlt_al is not None else -99.0,
            "selection_alpha_is_pp": sel_alpha["IS"]["selection_alpha_pp"],
            "selection_alpha_val924_pp": sel_alpha["VAL_EX924"]["selection_alpha_pp"],
            "selection_alpha_vault_pp": sel_alpha["VAULT"]["selection_alpha_pp"],
            "selection_alpha_q4_2026_pp": sel_alpha["Q4_2026"]["selection_alpha_pp"],
            "pbo": cscv["pbo"],
            "perturbation_pass_rate": round(n_strict / len(grid15), 4),
            "perturbation_pos_rate": round(n_pos / len(grid15), 4),
            "truncation_drift": trunc_final,
            "truncation_drift_sc_inst_t1o_note": float(trunc_j["col_diffs_le_20241230"].get("sc_inst_t1o", 0.0)),
        }

        out_objects[nm] = {
            "base_metrics": m0, "dof_inventory": dof_info, "monotonicity": mono,
            "threshold_cliff": cliff_rows, "selection_alpha": sel_alpha,
            "selection_alpha_fixed5d": sel_5d, "marginal_vs_w2a": marg_w2a,
            "grid15": grid15, "cscv": cscv, "gate_v2": gate_v2,
            "trades_csv_head_tail": sim0["trades"].tail(5).to_dict("records"),
        }
        sim0["trades"].to_csv(TMP_CACHE / f"trades_{nm}.csv", index=False)
        print(
            f"  [ERBO {nm}] N={m0['full_n']} FULL={m0['full_mult']:.3f}x VLT={m0['vault_mult']:.3f}x | "
            f"N/DOF={gate_v2['n_over_dof']:.2f} | Sp(IS/VLT/Q4)={mono['IS']['bin_spearman']}/{vlt_sp}/{mono['Q4_2026']['bin_spearman']} | "
            f"Cliff={gate_v2['max_threshold_cliff_pp']:.2f}pp (0.5pt={cliff_05_mean:.2f}pp) | SelAlpha(IS/VAL/VLT)={sel_alpha['IS']['selection_alpha_pp']}/{sel_alpha['VAL_EX924']['selection_alpha_pp']}/{vlt_al}pp | "
            f"Pert={gate_v2['perturbation_pass_rate']:.2f} PBO={cscv['pbo']} Trunc={trunc_final:.1e}",
            flush=True,
        )

    out_path = TMP_CACHE / "_part3_erbo.json"
    out_path.write_text(json.dumps(out_objects, ensure_ascii=False, indent=2))
    print(f"[ERBO done] {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1600.0, f"RSS > 1600 MB: {rss_mb()}"
    return out_objects


def audit_cm20() -> dict[str, Any]:
    t0 = time.time()
    import _coev_engine as ce
    import pyarrow.parquet as pq
    from run_20cm_r1_to_r9 import gate_20cm
    import step3_r10_standalone as s3r
    from readout_20cm import compute_cm20_with_weight

    cal_df = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")
    end_dt = str(cal_df["date"].max())[:10]

    all_cols = pq.ParquetFile(W3_CACHE / "pool_20cm_is.parquet").schema_arrow.names
    keep_cols = [c for c in all_cols if c.startswith("f_") or c in ("sig_date", "code", "ticker", "pit_name", "best_theme", "t0_p_in", "t1_p_in", "t0_sell_c_str", "t1_buyable_open", "t1o_gap_pct", "d1_amt_yi", "d1_fmv_yi")]
    df = pd.concat([pd.read_parquet(W3_CACHE / f"pool_20cm_{s}.parquet", columns=keep_cols) for s in ("is", "val", "vault")], ignore_index=True)
    df = df.loc[:, ~df.columns.duplicated()].sort_values(["sig_date", "code"]).reset_index(drop=True)

    ro = pd.read_parquet(TMP_CACHE / "_tmp_ro_cm20.parquet")
    for c in ro.columns:
        if c not in ("sig_date", "code"):
            df[c] = ro[c].to_numpy()
    del ro; gc.collect()

    gate = np.asarray(gate_20cm(df, 0.35, 150.0), dtype=bool)
    out_h4 = s3r.compute_causal_open_h_outcomes(df, 4, "OPEN")
    buy_r, sell_r = ce.calc_fee_rates(30)
    df["raw_net_h4"] = np.where(out_h4["ok"].to_numpy(bool) & gate, (1.0 + out_h4["g_ret"].to_numpy(float)) * (1.0 - buy_r) * (1.0 - sell_r) - 1.0, np.nan)

    raw_ok_df = df[np.isfinite(df["raw_net_h4"])].copy()
    w2a_ok_df = df[np.isfinite(df["raw_net_h4"]) & (df["sc_inst_t1o"] >= 84.0)].copy()

    trunc_j = json.loads((W4B_DIR / "trunc_20241231_results.json").read_text())["cm20"]

    nm = "CM20_W4B_H4_C5_840"
    sc_c, delta_c, thr0 = "sc_w4b_cm20_h4_c5", "delta_cm20_c5", 84.0
    sim0 = ce.run_single_slot_sim(df, out_h4, cal_df, sc_c, thr0, "tie_thermo", gate, "2021-01-04", end_dt, 30, cd_stop=0, cd_all=1, exclude_924=False)
    sim0_vx = ce.run_single_slot_sim(df, out_h4, cal_df, sc_c, thr0, "tie_thermo", gate, "2024-01-01", "2025-06-30", 30, cd_stop=0, cd_all=1, exclude_924=True)
    m0 = _summarize_coev(ce, sim0, cal_df)
    m0["val924_mult"] = ce.compute_metrics(sim0_vx, "2024-01-01", "2025-06-30")["mult"]
    m0["val924_n"] = ce.compute_metrics(sim0_vx, "2024-01-01", "2025-06-30")["n"]

    mono = compute_mono(raw_ok_df, sc_c, "raw_net_h4", dcol="sig_date")
    offs = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]
    cliff_rows = []
    for off in offs:
        th_t = thr0 + off
        st = ce.run_single_slot_sim(df, out_h4, cal_df, sc_c, th_t, "tie_thermo", gate, "2021-01-04", end_dt, 30, cd_stop=0, cd_all=1, exclude_924=False)
        mt = _summarize_coev(ce, st, cal_df)
        mt["thr"] = th_t
        cliff_rows.append(mt)
    step1_rows = [r for r in cliff_rows if abs((r["thr"] - thr0) % 1.0) < 1e-6]
    cliff_1pt_mean = max(abs(b["full_mean_pct"] - a["full_mean_pct"]) for a, b in zip(step1_rows[:-1], step1_rows[1:]))
    cliff_1pt_vlt = max([abs(b["vault_mean_pct"] - a["vault_mean_pct"]) for a, b in zip(step1_rows[:-1], step1_rows[1:]) if a["vault_n"] > 0 and b["vault_n"] > 0] or [0.0])
    cliff_05_mean = max(abs(b["full_mean_pct"] - a["full_mean_pct"]) for a, b in zip(cliff_rows[:-1], cliff_rows[1:]))
    cliff_1pt_cagr = max(abs(b["full_cagr_pct"] - a["full_cagr_pct"]) for a, b in zip(step1_rows[:-1], step1_rows[1:]))

    sel_alpha = compute_sel_alpha_df(sim0["trades"], raw_ok_df, "raw_net_h4", sc_col=sc_c, thr=thr0)
    marg_w2a = compute_sel_alpha_df(sim0["trades"], w2a_ok_df, "raw_net_h4")

    grid15, dr_cols = [], []
    n_strict = n_pos = 0
    for wm in (0.8, 1.0, 1.2):
        df["_sc_p"] = compute_cm20_with_weight(df, "sc_inst_t1o", delta_c, wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            rg = ce.run_single_slot_sim(df, out_h4, cal_df, "_sc_p", thr0 + off, "tie_thermo", gate, "2021-01-04", end_dt, 30, cd_stop=0, cd_all=1, exclude_924=False)
            rg_vx = ce.run_single_slot_sim(df, out_h4, cal_df, "_sc_p", thr0 + off, "tie_thermo", gate, "2024-01-01", "2025-06-30", 30, cd_stop=0, cd_all=1, exclude_924=True)
            mg = _summarize_coev(ce, rg, cal_df)
            mg["val924_mult"] = ce.compute_metrics(rg_vx, "2024-01-01", "2025-06-30")["mult"]
            dr_cols.append(_sim_daily_returns(rg))
            ok_pos = (mg["val924_mult"] > 1.0) and (mg["vault_mult"] > 1.0)
            ok_st = ok_pos and (mg["vault_mult"] > mg["vault_csi300_mult"]) and (mg["full_mult"] >= 0.50 * m0["full_mult"])
            if ok_pos: n_pos += 1
            if ok_st: n_strict += 1
            grid15.append({"wm": wm, "off": off, "full_mult": mg["full_mult"], "val924_mult": mg["val924_mult"], "vault_mult": mg["vault_mult"], "pass_strict": ok_st, "pass_pos": ok_pos})

    cscv = compute_cscv_pbo(np.column_stack(dr_cols), S=8)
    dof_info = DOF_SWING[nm]
    dof = dof_info["dof_eff"]
    vlt_sp = mono["VAULT"]["bin_spearman"]
    vlt_al = sel_alpha["VAULT"]["selection_alpha_pp"]
    trunc_final = float(trunc_j["col_diffs_le_20241230"].get(sc_c, 0.0))

    gate_v2 = {
        "dof": dof, "n_trades": m0["full_n"],
        "n_over_dof": round(m0["full_n"] / float(dof), 3),
        "vault_n_over_dof": round(m0["vault_n"] / float(dof), 3),
        "ml_blackbox_rules": 0,
        "score_monotonicity_spearman": float(vlt_sp) if vlt_sp is not None else -1.0,
        "score_monotonicity_is_spearman": mono["IS"]["bin_spearman"],
        "score_monotonicity_val924_spearman": mono["VAL_EX924"]["bin_spearman"],
        "score_monotonicity_vault_spearman": mono["VAULT"]["bin_spearman"],
        "score_monotonicity_q4_2026_spearman": mono["Q4_2026"]["bin_spearman"],
        "max_threshold_cliff_pp": round(max(cliff_1pt_mean, cliff_1pt_vlt), 2),
        "max_threshold_cliff_1pt_full_pp": round(cliff_1pt_mean, 2),
        "max_threshold_cliff_1pt_vault_pp": round(cliff_1pt_vlt, 2),
        "max_threshold_cliff_05pt_full_pp": round(cliff_05_mean, 2),
        "max_threshold_cliff_cagr_pp": round(cliff_1pt_cagr, 2),
        "selection_alpha_oos_pp": float(vlt_al) if vlt_al is not None else -99.0,
        "selection_alpha_is_pp": sel_alpha["IS"]["selection_alpha_pp"],
        "selection_alpha_val924_pp": sel_alpha["VAL_EX924"]["selection_alpha_pp"],
        "selection_alpha_vault_pp": sel_alpha["VAULT"]["selection_alpha_pp"],
        "selection_alpha_q4_2026_pp": sel_alpha["Q4_2026"]["selection_alpha_pp"],
        "pbo": cscv["pbo"],
        "perturbation_pass_rate": round(n_strict / len(grid15), 4),
        "perturbation_pos_rate": round(n_pos / len(grid15), 4),
        "truncation_drift": trunc_final,
        "truncation_drift_sc_inst_t1o_note": float(trunc_j["col_diffs_le_20241230"].get("sc_inst_t1o", 0.0)),
    }

    sim0["trades"].to_csv(TMP_CACHE / f"trades_{nm}.csv", index=False)
    obj = {
        nm: {
            "base_metrics": m0, "dof_inventory": dof_info, "monotonicity": mono,
            "threshold_cliff": cliff_rows, "selection_alpha": sel_alpha,
            "marginal_vs_w2a": marg_w2a, "grid15": grid15, "cscv": cscv, "gate_v2": gate_v2,
            "trades_csv_head_tail": sim0["trades"].tail(5).to_dict("records"),
        }
    }
    print(
        f"  [CM20 {nm}] N={m0['full_n']} FULL={m0['full_mult']:.3f}x VLT={m0['vault_mult']:.3f}x | "
        f"N/DOF={gate_v2['n_over_dof']:.2f} | Sp(IS/VLT/Q4)={mono['IS']['bin_spearman']}/{vlt_sp}/{mono['Q4_2026']['bin_spearman']} | "
        f"Cliff={gate_v2['max_threshold_cliff_pp']:.2f}pp | SelAlpha(IS/VAL/VLT/Q4)={sel_alpha['IS']['selection_alpha_pp']}/{sel_alpha['VAL_EX924']['selection_alpha_pp']}/{vlt_al}/{sel_alpha['Q4_2026']['selection_alpha_pp']}pp | "
        f"Pert={gate_v2['perturbation_pass_rate']:.2f} PBO={cscv['pbo']} Trunc={trunc_final:.1e}",
        flush=True,
    )
    (TMP_CACHE / "_part3_cm20.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    print(f"[CM20 done] {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1600.0, f"RSS > 1600 MB: {rss_mb()}"
    return obj


def audit_w6b() -> dict[str, Any]:
    t0 = time.time()
    import _wave6b_common as c6
    from _wave6b_metrics import compute_metrics_slice
    from _wave6b_scorecard import compute_wave6b_scorecard
    from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b

    frz = json.loads((W6B_DIR / "round_9_frozen_params.json").read_text())
    need_p6 = [
        "sig_date", "code6", "sig_ti", "j", "ticker", "name", "mkt", "best_sub_id", "is_20cm",
        "t1_intraday_ret", "dist_ma60", "ret_20d_ex_t0", "prev_pos_60d_box", "prev_turn", "ret_5d_ex_t0", "up_days_5d",
        "t2_bsub_sp1", "t2_dual_ext_zt_sh", "t2_bcn_rel_net_mkt_bps_max", "t2_bsub_other_top1_r1", "t2_bsub_t4_chg3",
        "t2_bsub_theme_r1", "t2_sw2_other_top1_r1", "t2_bsub_el20_2d",
        "top50_pm_cnt", "fund_hold_pct_float", "stk_fmv_mkt_ratio", "stk_seal_to_fmv_pct",
        "ix_rel_lag_10d", "ix_sp_x_lowpos60", "t1_op_vs_ma5", "t1_op_vs_lim", "t1_cl_ret",
        "t2_op_ret", "t1_is_zt", "mkt_up_ratio", "lhb_lasa_5d_max", "t2_dual_trans_12_brk", "t2_bsub_brk",
        "real_turn_pct", "t2_dual_ex10_prior", "t2_bsub_early_r", "t2_sw2_news_z7",
        "t1_buyable_open", "t2_buyable_open", "t1_eod_ok", "t1_date", "t2_date", "t1_op_ret",
    ]
    import pyarrow.parquet as pq
    avail_p6 = set(pq.ParquetFile(c6.CACHE_DIR / "pool_isval.parquet").schema_arrow.names)
    use_p6 = [c for c in need_p6 if c in avail_p6]
    pool_f = pd.concat([
        pd.read_parquet(c6.CACHE_DIR / "pool_isval.parquet", columns=use_p6),
        pd.read_parquet(c6.CACHE_DIR / "pool_vault.parquet", columns=use_p6),
    ], ignore_index=True)
    fwd_f = pd.concat([
        pd.read_parquet(c6.CACHE_DIR / "fwd_isval.parquet"),
        pd.read_parquet(c6.CACHE_DIR / "fwd_vault.parquet"),
    ], ignore_index=True)
    cal_f = pd.read_parquet(c6.CACHE_DIR / "cal_full.parquet")
    # Ensure zero date duplicates
    pool_f["sig_date"] = pool_f["sig_date"].astype(str).str[:10]
    pool_f["code6"] = pool_f["code6"].astype(str).str.zfill(6)

    thr0 = float(frz["min_score"])
    bm = frz["buy_mode"]
    ecfg = frz["exit_cfg"]
    params0 = frz["params"]

    pool_f["_sc"] = compute_wave6b_scorecard(pool_f, params0)
    oc_f = precompute_swing_outcomes(pool_f, fwd_f, bm, ecfg)
    gm_all = np.ones(len(pool_f), dtype=bool)

    buy_r, sell_r = c6.calc_fee_rates(30.0, fee_mode="fusion")
    pool_f["raw_net_fix10"] = np.where(
        oc_f["ok"].to_numpy(bool),
        (1.0 + oc_f["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0,
        np.nan,
    )
    pool_f["code"] = pool_f["code6"]
    raw_ok_df = pool_f[np.isfinite(pool_f["raw_net_fix10"])].copy()

    def _sum_w6b(sim: dict[str, Any]) -> dict[str, Any]:
        mf = compute_metrics_slice(sim, c6.IS_LO, c6.VLT_HI)
        mis = compute_metrics_slice(sim, c6.IS_LO, c6.IS_HI)
        mvx = compute_metrics_slice(sim, c6.VAL_LO, c6.VAL_HI, exclude_924=True)
        mvlt = compute_metrics_slice(sim, c6.VLT_LO, c6.VLT_HI)
        mq4 = compute_metrics_slice(sim, "2026-10-01", c6.VLT_HI)
        c3_vlt = cal_f[(cal_f["date"] >= c6.VLT_LO) & (cal_f["date"] <= c6.VLT_HI)]["c300"].to_numpy(float)
        i_prev = max(0, int(np.flatnonzero(cal_f["date"] >= c6.VLT_LO)[0]) - 1)
        c3_base = float(cal_f["c300"].iloc[i_prev])
        c3_m = float(c3_vlt[-1] / max(c3_base, 1e-9)) if len(c3_vlt) else 1.0
        return {
            "full_n": mf["n"], "full_mult": mf["mult"], "full_ex3": mf["ex3_mult"],
            "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_wr_pct": mf["wr_pct"],
            "full_mean_pct": mf["mean_pct"], "full_cagr_pct": round((mf["mult"] ** (242.0 / 1397.0) - 1.0) * 100.0, 2),
            "is_mult": mis["mult"], "is_n": mis["n"],
            "val924_mult": mvx["mult"], "val924_n": mvx["n"],
            "vault_mult": mvlt["mult"], "vault_n": mvlt["n"], "vault_ex3": mvlt["ex3_mult"],
            "vault_mdd_pct": mvlt["mdd_pct"], "vault_wr_pct": mvlt["wr_pct"], "vault_mean_pct": mvlt["mean_pct"],
            "vault_csi300_mult": round(c3_m, 4),
            "vault_excess_csi300_pp": round((mvlt["mult"] - c3_m) * 100.0, 2),
            "q4_2026_mult": mq4["mult"], "q4_2026_n": mq4["n"],
        }

    sim0 = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc", thr0, "_sc", gm_all, c6.IS_LO, c6.VLT_HI, rt_bps=30.0)
    m0 = _sum_w6b(sim0)

    mono = compute_mono(raw_ok_df, "_sc", "raw_net_fix10", dcol="sig_date")
    offs = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]
    cliff_rows = []
    for off in offs:
        st = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc", thr0 + off, "_sc", gm_all, c6.IS_LO, c6.VLT_HI, rt_bps=30.0)
        mt = _sum_w6b(st)
        mt["thr"] = thr0 + off
        cliff_rows.append(mt)
    step1_rows = [r for r in cliff_rows if abs((r["thr"] - thr0) % 1.0) < 1e-6]
    cliff_1pt_mean = max(abs(b["full_mean_pct"] - a["full_mean_pct"]) for a, b in zip(step1_rows[:-1], step1_rows[1:]))
    cliff_1pt_vlt = max([abs(b["vault_mean_pct"] - a["vault_mean_pct"]) for a, b in zip(step1_rows[:-1], step1_rows[1:]) if a["vault_n"] > 0 and b["vault_n"] > 0] or [0.0])
    cliff_05_mean = max(abs(b["full_mean_pct"] - a["full_mean_pct"]) for a, b in zip(cliff_rows[:-1], cliff_rows[1:]))
    cliff_1pt_cagr = max(abs(b["full_cagr_pct"] - a["full_cagr_pct"]) for a, b in zip(step1_rows[:-1], step1_rows[1:]))

    sel_alpha = compute_sel_alpha_df(sim0["trades"], raw_ok_df, "raw_net_fix10", sc_col="_sc", thr=thr0)

    # 15-cell perturbation across w_demine (0.8, 1.0, 1.2) x thr_off (-2..+2), plus check w_wash grid!
    grid15, dr_cols = [], []
    n_strict = n_pos = 0
    for mw in (0.8, 1.0, 1.2):
        gp = {**params0, "w_demine": round(params0["w_demine"] * mw, 3), "w_wash": round(params0["w_wash"] * mw, 3)}
        pool_f["_sc_g"] = compute_wave6b_scorecard(pool_f, gp)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            rg = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc_g", thr0 + off, "_sc_g", gm_all, c6.IS_LO, c6.VLT_HI, rt_bps=30.0)
            mg = _sum_w6b(rg)
            dr_cols.append(rg["daily_ret"].astype(np.float64))
            ok_pos = (mg["val924_mult"] > 1.0) and (mg["vault_mult"] > 1.0)
            ok_st = ok_pos and (mg["vault_mult"] > mg["vault_csi300_mult"]) and (mg["full_mult"] >= 0.50 * m0["full_mult"])
            if ok_pos: n_pos += 1
            if ok_st: n_strict += 1
            grid15.append({"mw": mw, "off": off, "full_mult": mg["full_mult"], "val924_mult": mg["val924_mult"], "vault_mult": mg["vault_mult"], "pass_strict": ok_st, "pass_pos": ok_pos})

    cscv = compute_cscv_pbo(np.column_stack(dr_cols), S=8)
    s6_trunc = json.loads((W6B_DIR / "summary.json").read_text())["trunc"]
    trunc_val = max(float(s6_trunc.get("max_score_diff", 0.0)), float(s6_trunc.get("max_daily_ret_diff", 0.0)))

    nm = "W6B_MODEB_590"
    dof_info = DOF_SWING[nm]
    dof = dof_info["dof_eff"]
    vlt_sp = mono["VAULT"]["bin_spearman"]
    vlt_al = sel_alpha["VAULT"]["selection_alpha_pp"]

    gate_v2 = {
        "dof": dof, "n_trades": m0["full_n"],
        "n_over_dof": round(m0["full_n"] / float(dof), 3),
        "vault_n_over_dof": round(m0["vault_n"] / float(dof), 3),
        "ml_blackbox_rules": 0,
        "score_monotonicity_spearman": float(vlt_sp) if vlt_sp is not None else -1.0,
        "score_monotonicity_is_spearman": mono["IS"]["bin_spearman"],
        "score_monotonicity_val924_spearman": mono["VAL_EX924"]["bin_spearman"],
        "score_monotonicity_vault_spearman": mono["VAULT"]["bin_spearman"],
        "score_monotonicity_q4_2026_spearman": mono["Q4_2026"]["bin_spearman"],
        "max_threshold_cliff_pp": round(max(cliff_1pt_mean, cliff_1pt_vlt), 2),
        "max_threshold_cliff_1pt_full_pp": round(cliff_1pt_mean, 2),
        "max_threshold_cliff_1pt_vault_pp": round(cliff_1pt_vlt, 2),
        "max_threshold_cliff_05pt_full_pp": round(cliff_05_mean, 2),
        "max_threshold_cliff_cagr_pp": round(cliff_1pt_cagr, 2),
        "selection_alpha_oos_pp": float(vlt_al) if vlt_al is not None else -99.0,
        "selection_alpha_is_pp": sel_alpha["IS"]["selection_alpha_pp"],
        "selection_alpha_val924_pp": sel_alpha["VAL_EX924"]["selection_alpha_pp"],
        "selection_alpha_vault_pp": sel_alpha["VAULT"]["selection_alpha_pp"],
        "selection_alpha_q4_2026_pp": sel_alpha["Q4_2026"]["selection_alpha_pp"],
        "pbo": cscv["pbo"],
        "perturbation_pass_rate": round(n_strict / len(grid15), 4),
        "perturbation_pos_rate": round(n_pos / len(grid15), 4),
        "truncation_drift": trunc_val,
    }

    sim0["trades"].to_csv(TMP_CACHE / f"trades_{nm}.csv", index=False)
    obj = {
        nm: {
            "base_metrics": m0, "dof_inventory": dof_info, "monotonicity": mono,
            "threshold_cliff": cliff_rows, "selection_alpha": sel_alpha,
            "grid15": grid15, "cscv": cscv, "gate_v2": gate_v2,
            "trades_csv_head_tail": sim0["trades"].tail(5).to_dict("records"),
        }
    }
    print(
        f"  [W6B {nm}] N={m0['full_n']} FULL={m0['full_mult']:.3f}x VLT={m0['vault_mult']:.3f}x | "
        f"N/DOF={gate_v2['n_over_dof']:.2f} | Sp(IS/VAL/VLT/Q4)={mono['IS']['bin_spearman']}/{mono['VAL_EX924']['bin_spearman']}/{vlt_sp}/{mono['Q4_2026']['bin_spearman']} | "
        f"Cliff={gate_v2['max_threshold_cliff_pp']:.2f}pp | SelAlpha(IS/VAL/VLT/Q4)={sel_alpha['IS']['selection_alpha_pp']}/{sel_alpha['VAL_EX924']['selection_alpha_pp']}/{vlt_al}/{sel_alpha['Q4_2026']['selection_alpha_pp']}pp | "
        f"Pert={gate_v2['perturbation_pass_rate']:.2f} PBO={cscv['pbo']} Trunc={trunc_val:.1e}",
        flush=True,
    )
    (TMP_CACHE / "_part3_w6b.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    print(f"[W6B done] {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1600.0, f"RSS > 1600 MB: {rss_mb()}"
    return obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("erbo-thermo", "erbo-mr", "erbo-sfc", "erbo", "cm20-thermo", "cm20-mr", "cm20-sfc", "cm20", "w6b"), default=None)
    args = parser.parse_args()

    TMP_CACHE.mkdir(parents=True, exist_ok=True)
    if args.only == "erbo-thermo":
        _build_erbo_cm20_thermo("erbo"); return
    if args.only == "erbo-mr":
        _build_erbo_cm20_mr("erbo"); return
    if args.only == "erbo-sfc":
        _build_erbo_cm20_sfc("erbo"); return
    if args.only == "cm20-thermo":
        _build_erbo_cm20_thermo("cm20"); return
    if args.only == "cm20-mr":
        _build_erbo_cm20_mr("cm20"); return
    if args.only == "cm20-sfc":
        _build_erbo_cm20_sfc("cm20"); return
    if args.only == "erbo":
        audit_erbo(); return
    if args.only == "cm20":
        audit_cm20(); return
    if args.only == "w6b":
        audit_w6b(); return

    t0 = time.time()
    for part in ("erbo-thermo", "erbo-mr", "erbo-sfc", "erbo", "cm20-thermo", "cm20-mr", "cm20-sfc", "cm20", "w6b"):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--only", part], check=True)

    for fn in ("_tmp_thermo_erbo.parquet", "_tmp_mr_erbo.parquet", "_tmp_ro_erbo.parquet",
               "_tmp_thermo_cm20.parquet", "_tmp_mr_cm20.parquet", "_tmp_ro_cm20.parquet"):
        p = TMP_CACHE / fn
        if p.exists():
            p.unlink()

    merged = {"objects": {}}
    for part in ("erbo", "cm20", "w6b"):
        d = json.loads((TMP_CACHE / f"_part3_{part}.json").read_text())
        merged["objects"].update(d)
    (TMP_CACHE / "part3_swing_results.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2))
    print(f"[part3 ALL DONE] elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

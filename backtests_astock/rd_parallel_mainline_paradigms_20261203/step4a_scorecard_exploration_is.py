#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4a_scorecard_exploration_is.py
==================================
Strictly IS_21_23 (`2021-03-01 .. 2023-12-31`) decorrelation (`|r| <= 0.65`)
and initial 0-100 Scorecard construction + monotonicity check across P1..P4.
ZERO VAL or VAULT peeking.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _parallel_engine as pe  # noqa: E402


def select_decorrelated_factors(
    sub: pd.DataFrame,
    atlas: pd.DataFrame,
    track: str,
    max_k: int = 14,
    corr_thr: float = 0.65,
    exclude_prefix: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Select top IS factors with yr_same_sign>=2, cov>=20%, pairwise |r| <= corr_thr."""
    a = atlas[(atlas["track"] == track) & (atlas["yr_same_sign"] >= 2) & (atlas["cov_pct"] >= 20.0)].copy()
    for p in exclude_prefix:
        a = a[~a["factor"].str.startswith(p)]
    a["abs_t"] = a["t_stat"].abs()
    a = a.sort_values("abs_t", ascending=False).reset_index(drop=True)

    chosen = []
    chosen_vecs: list[np.ndarray] = []
    for r in a.itertuples(index=False):
        f = r.factor
        if f not in sub.columns:
            continue
        x = pd.to_numeric(sub[f], errors="coerce").to_numpy(np.float64)
        med = np.nanmedian(x)
        x = np.where(np.isfinite(x), x, med if np.isfinite(med) else 0.0)
        if np.std(x) < 1e-12:
            continue
        ok = True
        for v in chosen_vecs:
            c = np.corrcoef(x, v)[0, 1]
            if np.isfinite(c) and abs(c) > corr_thr:
                ok = False
                break
        if ok:
            chosen.append(r)
            chosen_vecs.append(x)
            if len(chosen) >= max_k:
                break
    return pd.DataFrame(chosen)


def fit_is_quantile_scorecard(
    is_sub: pd.DataFrame,
    chosen_df: pd.DataFrame,
    ret_col: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Fit strictly-IS continuous 0-100 scorecard using IS percentiles (p10..p90)
    weighted proportionally to IS |t_stat| (capped for robustness against outlier overfitting).
    Returns scores in [0, 100] and frozen IS calibration spec.
    """
    specs = []
    raw_w = []
    for r in chosen_df.itertuples(index=False):
        f = r.factor
        sign = 1.0 if r.ic >= 0 else -1.0
        # For low-cardinality or sparse features, use empirical spread sign if IC ~ 0
        if abs(r.ic) < 0.005:
            sign = 1.0 if r.spread_bps >= 0 else -1.0
        w = min(abs(float(r.t_stat)), 6.0)
        xv = pd.to_numeric(is_sub[f], errors="coerce").to_numpy(np.float64)
        fin = xv[np.isfinite(xv)]
        q10, q50, q90 = np.quantile(fin, [0.10, 0.50, 0.90])
        if q90 <= q10:
            q10, q90 = float(np.min(fin)), float(np.max(fin))
        specs.append({
            "factor": f, "dim": r.dim, "sign": sign, "w": round(w, 3),
            "q10": float(q10), "q50": float(q50), "q90": float(q90),
            "is_ic": float(r.ic), "is_t": float(r.t_stat), "is_sp_bps": float(r.spread_bps),
        })
        raw_w.append(w)

    tot_w = sum(raw_w)
    for sp in specs:
        sp["weight_100"] = round(sp["w"] / max(tot_w, 1e-9) * 100.0, 2)

    scores = apply_scorecard_spec(is_sub, specs)
    return scores, {"specs": specs, "ret_col": ret_col}


def apply_scorecard_spec(df: pd.DataFrame, specs: list[dict[str, Any]]) -> np.ndarray:
    """Apply frozen IS scorecard spec to any slice (0..100 scale)."""
    total = np.zeros(len(df), dtype=np.float64)
    tot_w = sum(sp["weight_100"] for sp in specs)
    for sp in specs:
        xv = pd.to_numeric(df[sp["factor"]], errors="coerce").to_numpy(np.float64)
        xv = np.where(np.isfinite(xv), xv, sp["q50"])
        span = max(sp["q90"] - sp["q10"], 1e-9)
        u = np.clip((xv - sp["q10"]) / span, 0.0, 1.0)
        if sp["sign"] < 0:
            u = 1.0 - u
        total += u * sp["weight_100"]
    return np.round(total / max(tot_w, 1e-9) * 100.0, 2)


def print_monotonicity_and_s1(
    ctx: dict[str, Any],
    sub: pd.DataFrame,
    scores: np.ndarray,
    ret_col: str,
    buy_mode: str,
    exit_cfg: dict[str, Any],
    label: str,
) -> None:
    s = sub.copy()
    s["_sc"] = scores
    g = s[s[ret_col].notna()].copy()
    # Quintiles + fixed bins
    g["q_bin"] = pd.qcut(g["_sc"].rank(method="first"), 5, labels=["Q1_Bot", "Q2", "Q3", "Q4", "Q5_Top"])
    print(f"\n=== [{label}] IS_21_23 Monotonicity (n={len(g)}, target={ret_col}) ===")
    q_rows = []
    for qb, grp in g.groupby("q_bin", observed=True):
        r = grp[ret_col].to_numpy(float)
        ew_d = grp.groupby("buy_date")[ret_col].mean()
        q_rows.append({
            "bin": str(qb), "sc_min": round(grp["_sc"].min(), 1), "sc_max": round(grp["_sc"].max(), 1),
            "n": len(grp), "wr": round((r > 0).mean() * 100, 1),
            "mean_pct": round(r.mean() * 100, 2), "ew_mult": round(float(np.prod(1 + ew_d)), 3),
        })
    print(pd.DataFrame(q_rows).to_string(index=False))

    # Also test Top score thresholds in S1 causal engine
    print(f"--- [{label}] Top-Score Single-Slot Causal Backtest (IS_21_23) ---")
    for thr_lbl, thr in [("All", 0.0), ("Top40% (>=p60)", float(np.quantile(scores, 0.60))), ("Top25% (>=p75)", float(np.quantile(scores, 0.75))), ("Top15% (>=p85)", float(np.quantile(scores, 0.85))), ("Top10% (>=p90)", float(np.quantile(scores, 0.90)))]:
        sub_t = s[s["_sc"] >= thr].copy()
        if buy_mode == "EOD_1455":
            sub_t["buy_ti"] = sub_t["sig_ti"]
            sub_t["buy_date"] = sub_t["sig_date"]
        res = pe.run_standalone_sim(ctx, sub_t, rank_col="_sc", buy_mode=buy_mode, exit_cfg=exit_cfg, lo_cal="2021-03-01", hi_cal="2023-12-31")
        w = res["windows"]["IS_21_23"]
        ew = res["ew"]["IS_21_23"]
        print(f"  {thr_lbl:16s} (sc>={thr:4.1f}, cand={len(sub_t):5d}) | S1: n={w['n']:3d} wr={w['wr_pct']:4.1f}% mean={w['mean_pct']:+5.2f}% plr={w['plr']:4.2f} nav={w['nav']:7.2f}x ex3={w['ex3_mult']:6.2f}x mdd={w['mdd_pct']:4.1f}% | EW: {ew['ew_cohort_mult']:6.2f}x")


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "mother_pool_full_200plus.parquet")
    atlas = pd.read_csv(OUT_DIR / "factor_atlas_200plus.csv")
    is_df = df[df["buy_date"] <= "2023-12-31"].copy().reset_index(drop=True)
    ctx_is = pe.build_pit_context(cutoff="2023-12-31")

    configs = [
        ("P1_10cm_1B_Open", is_df["in_p1"] & is_df["buy_ok_0925"], "r_open_ztext", "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, ()),
        ("P2_20cm_ZT_NonDeep", is_df["in_p2_zt"] & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] > -0.03), "r_open_ztext", "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, ()),
        ("P2B_20cm_Surge_Open", is_df["in_p2_sg"] & is_df["buy_ok_0925"], "r_open_ztext", "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, ()),
        ("P3_Midcap_Open", is_df["in_p3"] & is_df["buy_ok_0925"], "r_open_d2c", "OPEN", {"mode": "HOLD_CLOSE", "hold_days": 1}, ()),
        ("P3_Midcap_EOD", is_df["in_p3"] & is_df["eod_ok"], "r_eod_d3c", "EOD_1455", {"mode": "HOLD_CLOSE", "hold_days": 3}, ("buy_op_", "ix_op_", "lhb_", "ths_", "best_sub_", "sw2_", "dual_", "any_", "all_", "ih_")),
        ("P4A_10cm_2B_Open", is_df["in_p4_2b"] & is_df["buy_ok_0925"], "r_open_ztext", "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, ()),
        ("P4B_FirstBreak_Open", is_df["in_p4_fb"] & is_df["buy_ok_0925"], "r_open_d2c", "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, ()),
        ("P4C_Pullback_Open", is_df["in_p4_pb"] & is_df["buy_ok_0925"], "r_open_ztext", "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, ()),
    ]

    for trk, mask, rcol, bmode, ex_cfg, excl in configs:
        sub = is_df[mask].copy().reset_index(drop=True)
        chosen = select_decorrelated_factors(sub, atlas, trk, max_k=12, corr_thr=0.65, exclude_prefix=excl)
        print(f"\n>>> [{trk}] Selected {len(chosen)} decorrelated factors:")
        print(chosen[["factor", "dim", "ic", "spread_bps", "t_stat", "yr_same_sign"]].to_string(index=False))
        sc, _ = fit_is_quantile_scorecard(sub, chosen, rcol)
        print_monotonicity_and_s1(ctx_is, sub, sc, rcol, bmode, ex_cfg, trk)

    print(f"\n[Step 4a COMPLETE in {time.time()-t0:.2f}s]")


if __name__ == "__main__":
    main()

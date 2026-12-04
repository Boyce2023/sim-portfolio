#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_greeks_probe.py — Strictly causal stock-level Greeks (Alpha/Beta/Gamma/Vega/Skew/UpVol) anatomy on IS+VAL."""
from __future__ import annotations

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
L44C = THIS.parent / "l44c_vol_anomaly_tiered_exit_20261204"
L43 = THIS.parent / "l43_resonance_climax_and_clock_switches_20261204"
L41 = THIS.parent / "l41_spiral_resonance_sorting_exits_20261203"
W10 = THIS.parent / "v40_a1_plus_nested_rotation_20261203"
for p in (THIS, L44C, L43, L41, W10):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from l43_common import (
    B1_SPEC, IS_LO, VAL_HI, VLT_HI, load_l41_pool, load_px_hub,
    prepare_l41_extras, prepare_w10_features, score_l41_scheme,
)
from l41_common import load_l41_fwd

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def compute_row_greeks(px: dict, df: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """Compute strictly causal (<= sig_t) stock-level Greeks for candidate rows."""
    T, N = int(px["T"]), int(px["N"])
    ac, ah, al, pac, ht = px["ac_ff"], px["ah"], px["al"], px["pac"], px["ht"]
    c3 = px["c300_c"].astype(np.float64)
    c3_r = np.zeros(T, dtype=np.float64)
    c3_r[1:] = c3[1:] / np.maximum(c3[:-1], 1e-6) - 1.0

    # Precompute daily stock returns & intraday amp
    sr = np.zeros((T, N), dtype=np.float32)
    valid = ht & np.isfinite(ac) & np.isfinite(pac) & (pac > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = np.where(valid, ac / pac - 1.0, np.nan).astype(np.float32)
        amp = np.where(valid & np.isfinite(ah) & np.isfinite(al), np.clip((ah - al) / pac, 0.0, 0.5), np.nan).astype(np.float32)

    d2i, c2m = px["d2i"], px["c2m"]
    idxs = np.flatnonzero(mask)
    recs = []
    for i in idxs:
        t = d2i.get(str(df["date"].iat[i]), -1)
        m = c2m.get(str(df["code6"].iat[i]).zfill(6), -1)
        if t < 25 or m < 0:
            continue
        r20 = sr[t - 19 : t + 1, m].astype(np.float64)
        a20 = amp[t - 19 : t + 1, m].astype(np.float64)
        m20 = c3_r[t - 19 : t + 1]
        ok = np.isfinite(r20) & np.isfinite(a20)
        if ok.sum() < 12:
            continue
        rv, av, mv = r20[ok], a20[ok], m20[ok]
        vol20 = float(np.std(rv))
        amp20 = float(np.mean(av))
        vol5 = float(np.std(rv[-5:])) if len(rv) >= 5 else vol20
        amp5 = float(np.mean(av[-5:])) if len(av) >= 5 else amp20

        # 1. Beta & Alpha & Information Ratio (Alpha/Vol)
        vm_var = float(np.var(mv))
        beta = float(np.cov(rv, mv)[0, 1] / vm_var) if vm_var > 1e-10 else 1.0
        alpha_sum = float(np.sum(rv - beta * mv))
        alpha_ir = alpha_sum / max(vol20 * np.sqrt(len(rv)), 1e-4)

        # 2. Stock Gamma (Convexity = Up-Beta - Down-Beta) + Momentum Acceleration
        up_m = mv > 0.002
        dn_m = mv < -0.002
        up_b = float(np.mean(rv[up_m]) / np.mean(mv[up_m])) if up_m.sum() >= 3 else beta
        dn_b = float(np.mean(rv[dn_m]) / np.mean(mv[dn_m])) if dn_m.sum() >= 3 else beta
        gamma_conv = float(np.clip(up_b - dn_b, -5.0, 5.0))
        gamma_accel = float(np.mean(rv[-5:]) - np.mean(rv[:-5])) if len(rv) >= 10 else 0.0

        # 3. Stock Vega (vol expansion + directional vega: corr(ret, amp))
        vega_exp = float(np.clip(amp5 / max(amp20, 0.01), 0.2, 4.0))
        vega_dir = float(np.corrcoef(rv, av)[0, 1]) if (np.std(rv) > 1e-6 and np.std(av) > 1e-6) else 0.0

        # 4. Higher moments: Skewness & Upside-Vol Share
        z = (rv - np.mean(rv)) / max(vol20, 1e-5)
        skew = float(np.mean(z ** 3))
        pos_sq = float(np.sum(rv[rv > 0] ** 2))
        tot_sq = float(np.sum(rv ** 2))
        up_vol_sh = pos_sq / max(tot_sq, 1e-8)

        recs.append({
            "row_i": i, "date": str(df["date"].iat[i]), "amp20": amp20, "vol20": vol20,
            "alpha_20d": alpha_sum, "alpha_ir": alpha_ir, "beta_20d": float(np.clip(beta, -2, 5)),
            "gamma_conv": gamma_conv, "gamma_accel": gamma_accel,
            "vega_exp": vega_exp, "vega_dir": vega_dir, "skew_20d": skew, "up_vol_sh": up_vol_sh,
        })
    return pd.DataFrame(recs)


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    fwd = load_l41_fwd("iv")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, extras, B1_SPEC)

    mask = sc0 >= 90.0
    g = compute_row_greeks(px, df, mask)
    g["score"] = sc0[g["row_i"]]
    g["branch"] = br0[g["row_i"]]
    g["r10"] = fwd["fwd_10d"].to_numpy()[g["row_i"]] * 100.0
    g["r15"] = fwd["fwd_15d"].to_numpy()[g["row_i"]] * 100.0
    g = g[np.isfinite(g["r10"])].copy()

    print(f"=== STOCK-LEVEL GREEKS ANATOMY ON IS+VAL (<=2025-06-30, score>=90, n={len(g)}) ===")
    cols = ["amp20", "vol20", "alpha_20d", "alpha_ir", "beta_20d", "gamma_conv", "gamma_accel", "vega_exp", "vega_dir", "skew_20d", "up_vol_sh"]
    for c in cols:
        q = pd.qcut(g[c].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
        m10 = g.groupby(q, observed=False)["r10"].mean()
        w10 = g.groupby(q, observed=False)["r10"].apply(lambda s: (s > 0).mean() * 100.0)
        m15 = g.groupby(q, observed=False)["r15"].mean()
        sp10 = float(m10["Q4"] - m10["Q1"])
        sp15 = float(m15["Q4"] - m15["Q1"])
        wd10 = float(w10["Q4"] - w10["Q1"])
        print(f"  {c:12s} | Q1={m10['Q1']:+5.2f}% Q2={m10['Q2']:+5.2f}% Q3={m10['Q3']:+5.2f}% Q4={m10['Q4']:+5.2f}% | 10d_sp={sp10:+5.2f}% wrd={wd10:+5.1f}pp | 15d_sp={sp15:+5.2f}%")

    # Also check score>=95 subset (exact live pass pool!)
    g95 = g[g["score"] >= 95.0]
    print(f"\n=== SCORE >= 95 LIVE POOL (n={len(g95)}) ===")
    for c in cols:
        q = pd.qcut(g95[c].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
        m10 = g95.groupby(q, observed=False)["r10"].mean()
        w10 = g95.groupby(q, observed=False)["r10"].apply(lambda s: (s > 0).mean() * 100.0)
        print(f"  {c:12s} | Q1={m10['Q1']:+5.2f}% Q2={m10['Q2']:+5.2f}% Q3={m10['Q3']:+5.2f}% Q4={m10['Q4']:+5.2f}% | 10d_sp={float(m10['Q4']-m10['Q1']):+5.2f}% wrd={float(w10['Q4']-w10['Q1']):+5.1f}pp")

    g.to_parquet(THIS / "greeks_isval_cand90.parquet", index=False)

if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44c_vol_features.py — Strictly causal 20d volatility, vol-of-vol, and anomaly distance."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_vol_anomaly_mats(px: dict) -> dict[str, np.ndarray]:
    """Compute strictly causal (<= t) volatility, vol-of-vol, 20d range, and 10d/30d deviation."""
    T, N = int(px["T"]), int(px["N"])
    ht = px["ht"]
    ah, al, ac, pac = px["ah"], px["al"], px["ac_ff"], px["pac"]
    c3 = px["c300_c"].astype(np.float64)

    amp = np.zeros((T, N), dtype=np.float32)
    valid = ht & np.isfinite(ah) & np.isfinite(al) & np.isfinite(pac) & (pac > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = np.where(valid, np.clip((ah - al) / pac, 0.0, 0.50), np.nan).astype(np.float32)

    amp20 = np.full((T, N), np.nan, dtype=np.float32)
    amp20_std = np.full((T, N), np.nan, dtype=np.float32)
    amp_z = np.zeros((T, N), dtype=np.float32)
    rng20 = np.full((T, N), np.nan, dtype=np.float32)
    dev10 = np.zeros((T, N), dtype=np.float32)
    dev30 = np.zeros((T, N), dtype=np.float32)

    c3_r10 = np.zeros(T, dtype=np.float64)
    c3_r30 = np.zeros(T, dtype=np.float64)
    c3_r10[10:] = c3[10:] / np.maximum(c3[:-10], 1e-6) - 1.0
    c3_r30[30:] = c3[30:] / np.maximum(c3[:-30], 1e-6) - 1.0

    for m in range(N):
        idx = np.flatnonzero(ht[:, m])
        L = len(idx)
        if L < 5:
            continue
        a = np.nan_to_num(amp[idx, m].astype(np.float64), nan=0.04)
        c = ac[idx, m].astype(np.float64)
        h = np.where(np.isfinite(ah[idx, m]) & (ah[idx, m] > 0), ah[idx, m], c).astype(np.float64)
        lo = np.where(np.isfinite(al[idx, m]) & (al[idx, m] > 0), al[idx, m], c).astype(np.float64)

        cs1 = np.concatenate([[0.0], np.cumsum(a)])
        cs2 = np.concatenate([[0.0], np.cumsum(a * a)])
        hi_i = np.arange(1, L + 1)
        lo_i = np.maximum(0, hi_i - 20)
        cnt = np.maximum(hi_i - lo_i, 1)
        mu = (cs1[hi_i] - cs1[lo_i]) / cnt
        var = np.maximum((cs2[hi_i] - cs2[lo_i]) / cnt - mu * mu, 0.0)
        sd = np.sqrt(var)

        amp20[idx, m] = mu.astype(np.float32)
        amp20_std[idx, m] = sd.astype(np.float32)
        # Strictly causal z-score against PRIOR 20d mean & std (t-1 window)
        mu_p = np.concatenate([[mu[0]], mu[:-1]])
        sd_p = np.concatenate([[max(sd[0], 0.01)], np.maximum(sd[:-1], 0.01)])
        amp_z[idx, m] = np.clip((a - mu_p) / sd_p, -5.0, 10.0).astype(np.float32)

        # 20d high-low range (vectorized via pandas rolling)
        mn20 = pd.Series(lo).rolling(20, min_periods=1).min().to_numpy()
        mx20 = pd.Series(h).rolling(20, min_periods=1).max().to_numpy()
        rng20[idx, m] = np.where(mn20 > 0, mx20 / mn20 - 1.0, 0.0).astype(np.float32)

        # 10d and 30d cumulative excess return (severe deviation proxy)
        if L > 10:
            s10 = np.zeros(L, dtype=np.float64)
            s10[10:] = c[10:] / np.maximum(c[:-10], 1e-6) - 1.0
            dev10[idx, m] = (s10 - c3_r10[idx]).astype(np.float32)
        if L > 30:
            s30 = np.zeros(L, dtype=np.float64)
            s30[30:] = c[30:] / np.maximum(c[:-30], 1e-6) - 1.0
            dev30[idx, m] = (s30 - c3_r30[idx]).astype(np.float32)

    return {
        "amp": amp, "amp20": amp20, "amp20_std": amp20_std,
        "amp_z": amp_z, "rng20": rng20, "dev10": dev10, "dev30": dev30,
    }

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""resid_alpha_lib.py — Strictly causal Rolling Leave-One-Out PCA Residual Alpha."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from typing import Any
import numpy as np
import pandas as pd


def compute_causal_loo_pca_residuals(
    excess_mat: np.ndarray,
    window: int = 120,
    refit_step: int = 20,
    n_pcs: int = 6,
    min_y_obs: int = 60,
) -> dict[str, np.ndarray]:
    """Compute strictly causal (<= t-1) LOO-PCA residuals and derived features.

    At each refit date t0 (every `refit_step` days starting at `window`), fit
    standardized PCA (top `n_pcs`) on the OTHER 59 concepts over `[t0-window, t0-1]`,
    regress target concept i on [1, F_train], and project OOS daily residuals
    `eps[s, i] = y[s, i] - F_s @ beta_i` on `s in [t0, min(t0+refit_step, T))`.
    All output feature matrices at day `t` use strictly `s <= t - 1`.
    """
    E = np.asarray(excess_mat, dtype=np.float64)
    T, KS = E.shape
    eps_oos = np.full((T, KS), np.nan, dtype=np.float64)
    unexp_raw = np.full((T, KS), np.nan, dtype=np.float64)

    for t0 in range(window, T, refit_step):
        t1 = min(t0 + refit_step, T)
        X_tr = E[t0 - window : t0]  # strictly <= t0 - 1
        valid_peers = np.all(np.isfinite(X_tr), axis=0)
        for i in range(KS):
            y_tr = X_tr[:, i]
            ok_y = np.isfinite(y_tr)
            if int(ok_y.sum()) < min_y_obs:
                continue
            p_mask = valid_peers.copy()
            p_mask[i] = False
            if int(p_mask.sum()) <= n_pcs:
                continue
            Xp = X_tr[ok_y][:, p_mask]
            yp = y_tr[ok_y]
            mu = Xp.mean(axis=0)
            sd = Xp.std(axis=0)
            sd = np.where(sd > 1e-8, sd, 1.0)
            Zp = (Xp - mu) / sd
            _, _, Vt = np.linalg.svd(Zp, full_matrices=False)
            Vk = Vt[:n_pcs].T
            F_tr = Zp @ Vk
            F_des = np.column_stack([np.ones(len(yp), dtype=np.float64), F_tr])
            coef, *_ = np.linalg.lstsq(F_des, yp, rcond=None)
            beta = coef[1:]
            var_y = float(np.var(yp))
            var_res = float(np.var(yp - F_des @ coef))
            r2_in = 1.0 - var_res / max(var_y, 1e-12)
            unexp_raw[t0:t1, i] = max(0.0, 1.0 - r2_in)

            Xs = E[t0:t1][:, p_mask]
            ys = E[t0:t1, i]
            ok_s = np.isfinite(ys) & np.all(np.isfinite(Xs), axis=1)
            if ok_s.any():
                Fs = ((Xs[ok_s] - mu) / sd) @ Vk
                eps_oos[t0:t1, i][ok_s] = ys[ok_s] - (Fs @ beta)

    df_e = pd.DataFrame(eps_oos)
    log_e = np.log1p(np.clip(df_e, -0.99, 5.0))
    resid_r20 = np.expm1(log_e.rolling(20, min_periods=20).sum()).shift(1).to_numpy(np.float32)
    resid_r60 = np.expm1(log_e.rolling(60, min_periods=60).sum()).shift(1).to_numpy(np.float32)
    m60 = df_e.rolling(60, min_periods=60).mean().shift(1).to_numpy(np.float64)
    s60 = df_e.rolling(60, min_periods=60).std().shift(1).to_numpy(np.float64)
    resid_sh60 = np.where(np.isfinite(m60) & np.isfinite(s60) & (s60 > 1e-8), (m60 / np.maximum(s60, 1e-8)) * np.sqrt(252.0), np.nan).astype(np.float32)
    resid_unexp = pd.DataFrame(unexp_raw).shift(1).to_numpy(np.float32)

    return {
        "eps_oos": eps_oos.astype(np.float32),
        "resid_r20": resid_r20,
        "resid_r60": resid_r60,
        "resid_sh60": resid_sh60,
        "resid_unexp": resid_unexp,
    }


RESID_VARIANT_IDS = [
    "BASELINE",
    "R1_RESID_R60_BON3_NP",
    "R2_RESID_R60_BON5_NP",
    "R3_RESID_NEG_PEN6_NP",
    "R3b_RESID_NEG_PEN6_CLAMP_NP",
    "R4a_RESID_NEG_VETO_3PCT_NP",
    "R4_RESID_NEG_VETO_NP",
    "R4b_RESID_NEG_VETO_8PCT_NP",
    "R5_RESID_SH60_RERANK",
    "R6_RESID_HIGH_UNEXP_BON",
]


def apply_resid_variant(
    vid: str,
    sc_base: np.ndarray,
    br_base: np.ndarray,
    row_sub: np.ndarray,
    sig_ti: np.ndarray,
    resid_feats: dict[str, np.ndarray],
) -> np.ndarray:
    """Apply clean, low-parameter causal LOO-PCA residual alpha modifier to L4.7 scores."""
    sc = sc_base.astype(np.float64, copy=True)
    if vid == "BASELINE":
        return sc

    T_lim = resid_feats["resid_r60"].shape[0]
    ti_c = np.clip(sig_ti, 0, T_lim - 1)
    has_s = (row_sub >= 0) & (sig_ti >= 0) & (sig_ti < T_lim)
    s_safe = np.maximum(row_sub, 0)

    def _row_feat(key: str) -> np.ndarray:
        arr = resid_feats[key]
        return np.where(has_s, arr[ti_c, s_safe], np.nan)

    elig = sc >= 95.0
    is_np = br_base != "POL"
    r60 = _row_feat("resid_r60")
    r20 = _row_feat("resid_r20")
    sh60 = _row_feat("resid_sh60")
    unexp = _row_feat("resid_unexp")

    if vid == "R1_RESID_R60_BON3_NP":
        hit = elig & is_np & np.isfinite(r60) & (r60 >= 0.05)
        return np.where(hit, np.maximum(sc + 3.0, 95.01), sc)
    if vid == "R2_RESID_R60_BON5_NP":
        hit = elig & is_np & np.isfinite(r60) & (r60 >= 0.05)
        return np.where(hit, np.maximum(sc + 5.0, 95.01), sc)
    if vid == "R3_RESID_NEG_PEN6_NP":
        hit = elig & is_np & np.isfinite(r60) & (r60 <= -0.05)
        return np.where(hit, sc - 6.0, sc)
    if vid == "R3b_RESID_NEG_PEN6_CLAMP_NP":
        hit = elig & is_np & np.isfinite(r60) & (r60 <= -0.05)
        return np.where(hit, np.maximum(sc - 6.0, 95.01), sc)
    if vid == "R4a_RESID_NEG_VETO_3PCT_NP":
        hit = elig & is_np & np.isfinite(r60) & (r60 <= -0.03)
        return np.where(hit, -1e9, sc)
    if vid == "R4_RESID_NEG_VETO_NP":
        hit = elig & is_np & np.isfinite(r60) & (r60 <= -0.05)
        return np.where(hit, -1e9, sc)
    if vid == "R4b_RESID_NEG_VETO_8PCT_NP":
        hit = elig & is_np & np.isfinite(r60) & (r60 <= -0.08)
        return np.where(hit, -1e9, sc)
    if vid == "R5_RESID_SH60_RERANK":
        ok = elig & np.isfinite(sh60)
        delta = np.where(ok, 3.0 * np.clip(sh60, -2.0, 2.0), 0.0)
        return np.where(ok, np.maximum(sc + delta, 95.01), sc)
    if vid == "R6_RESID_HIGH_UNEXP_BON":
        hit = elig & np.isfinite(unexp) & np.isfinite(r20) & (unexp >= 0.50) & (r20 > 0.0)
        return np.where(hit, np.maximum(sc + 4.0, 95.01), sc)
    raise ValueError(f"Unknown resid variant: {vid}")

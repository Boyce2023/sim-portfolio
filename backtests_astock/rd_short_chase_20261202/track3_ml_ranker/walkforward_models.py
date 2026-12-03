#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Track 3: Strict Rolling Walk-Forward Models (5-day Purge + Embargo):
  - Base_R1: Naive 1d momentum baseline
  - M1_Ridge: Strongly L2-regularized Ridge (alpha tuned strictly inside IS via purged TimeSeriesSplit)
  - M1B_RankIC: IS Spearman Rank-IC weighted linear scorecard
  - M2_HistGBDT: Depth-3, min_samples_leaf=150, L2=30 regularized HistGradientBoostingRegressor + monotonic constraints
  - M3A_PhysCard_7F: 7-factor integer physical scorecard extracted strictly from each rolling IS window
  - M3B_Ortho_4Lever: astock2-style <=4-lever coarse orthogonal integer scorecard
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_and_features import MODEL_FEATURES

WINDOWS = [
    ("W1_2024", "2023-12-31", "2024-01-01", "2024-12-31"),
    ("W2_2025", "2024-12-31", "2025-01-01", "2025-12-31"),
    ("W3_2026", "2025-12-31", "2026-01-01", "2026-11-30"),
]

# Orthogonal candidate bank for rolling IS-extracted 7-factor integer scorecard (Model 3A)
PHYS_BANK = [
    ("abn_headroom_min", "raw_headroom"),
    ("ret_20d", "ret_20d"),
    ("volat_20d", "volat_20d"),
    ("turn_T", "turn_T"),
    ("pb_vol_shrink", "raw_pb_vol_shrink"),
    ("reaccel_vol_ratio", "reaccel_vol_ratio"),
    ("log_float_mv", "log_float_mv"),
    ("pos180_bell", "pos180_bell"),
    ("intra_sw2_r20_pct", "intra_sw2_r20_pct"),
    ("sw2_rk_r5_pct", "sw2_rk_r5_pct"),
    ("kpl_best_5d_heat", "kpl_best_5d_heat"),
    ("double_hottest_flag", "double_hottest_flag"),
    ("s5a_trap_risk", "s5a_trap_risk"),
    ("open_gap_T1", "open_gap_T1"),
]


def _purged_train_mask(df: pd.DataFrame, cal_df: pd.DataFrame, test_start: str, embargo: int = 5) -> np.ndarray:
    """Strict ML4T purge + 5-day embargo: training labels must close >= 5 trading days before test_start."""
    dates = cal_df["date"].to_numpy()
    test_first_t = int(np.searchsorted(dates, test_start, side="left"))
    max_sig_t = test_first_t - 1 - embargo
    return (
        (df["t"].to_numpy() <= max_sig_t)
        & (df["ex_h3"].to_numpy() < test_first_t - embargo + 3)  # H3 exit strictly < test_first_t - 1
        & (df["ex_dyn"].to_numpy() < test_first_t)                # DynTree exit strictly before test_start
    )


def _fit_ridge_is(X_tr: np.ndarray, y_tr: np.ndarray) -> Pipeline:
    """Tune heavy Ridge alpha strictly inside IS with gap=5 TimeSeriesSplit."""
    tscv = TimeSeriesSplit(n_splits=4, gap=5)
    best_a, best_mse = 2000.0, 1e9
    for alpha in (300.0, 1000.0, 3000.0, 8000.0):
        mses = []
        for tr_i, va_i in tscv.split(X_tr):
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", Ridge(alpha=alpha, random_state=42)),
            ])
            pipe.fit(X_tr[tr_i], y_tr[tr_i])
            pred = pipe.predict(X_tr[va_i])
            mses.append(float(np.mean((y_tr[va_i] - pred) ** 2)))
        m_mse = float(np.mean(mses))
        if m_mse < best_mse:
            best_mse = m_mse
            best_a = alpha
    final_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("m", Ridge(alpha=best_a, random_state=42)),
    ])
    final_pipe.fit(X_tr, y_tr)
    return final_pipe


def _score_m3a_rolling_is(train_df: pd.DataFrame, y_tr: np.ndarray, test_df: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
    """Select top 7 orthogonal physical factors purely inside IS and build coarse integer scorecard."""
    scored_bank = []
    for feat, col in PHYS_BANK:
        v = train_df[feat].to_numpy(np.float64)
        r, _ = spearmanr(v, y_tr)
        if np.isfinite(r):
            scored_bank.append((feat, col, float(r)))
    scored_bank.sort(key=lambda x: -abs(x[2]))
    chosen = scored_bank[:7]

    sc_test = np.full(len(test_df), 50.0, dtype=np.float64)
    rules_log = []
    for feat, col, ic in chosen:
        sgn = 1.0 if ic >= 0 else -1.0
        tr_vals = train_df[feat].to_numpy(np.float64)
        te_vals = test_df[feat].to_numpy(np.float64)
        if feat in ("double_hottest_flag", "s5a_trap_risk"):
            # Binary penalty/bonus strictly following IS direction
            delta = np.where(te_vals > 0.5, 10.0 * sgn, 0.0)
            rules_log.append({"feat": feat, "is_ic": round(ic, 4), "rule": f"binary({'+' if sgn>0 else '-'}10)"})
        elif feat == "open_gap_T1":
            # In IS, sweet open gap [-2%, +2%] vs high gap (>4%)
            delta = np.where((te_vals >= -0.025) & (te_vals <= 0.02), 8.0, np.where(te_vals > 0.045, -10.0, 0.0))
            rules_log.append({"feat": feat, "is_ic": round(ic, 4), "rule": "sweet[-2.5%,+2%]+8 / >4.5%-10"})
        else:
            q33, q67 = float(np.nanpercentile(tr_vals, 33.3)), float(np.nanpercentile(tr_vals, 66.7))
            if sgn > 0:
                delta = np.where(te_vals >= q67, 8.0, np.where(te_vals <= q33, -6.0, 0.0))
            else:
                delta = np.where(te_vals <= q33, 8.0, np.where(te_vals >= q67, -6.0, 0.0))
            rules_log.append({"feat": feat, "is_ic": round(ic, 4), "q33": round(q33, 4), "q67": round(q67, 4), "sign": int(sgn)})
        sc_test += delta
    return sc_test, rules_log


def _score_m3b_ortho_4lever(df: pd.DataFrame) -> np.ndarray:
    """astock2-inspired <=4-lever coarse orthogonal integer scorecard (zero fine-tuned ML weights):
    Axis 1 (Sector/Anti-DoubleHot) + Axis 2 (Intra-SW2 Lead) + Axis 3 (Pos180 Sweet Zone) + Axis 4 (Headroom & Pullback Gap)."""
    sw2_rk = df["sw2_rk_r5_pct"].to_numpy()
    dhot = df["double_hottest_flag"].to_numpy()
    intra20 = df["intra_sw2_r20_pct"].to_numpy()
    pos180 = df["raw_pos180"].to_numpy()
    ma_ok = df["raw_ma20_gt_ma60"].to_numpy() > 0.5
    hd = df["raw_headroom"].to_numpy()
    pb = df["raw_pb_vol_shrink"].to_numpy()
    gap = df["open_gap_T1"].to_numpy()

    l1_sector = np.where(dhot > 0.5, -12, np.where(sw2_rk >= 0.65, 8, np.where(sw2_rk < 0.35, -4, 0)))
    l2_intra = np.where(intra20 >= 0.85, 10, np.where(intra20 >= 0.70, 5, np.where(intra20 < 0.40, -6, 0)))
    l3_sweet = np.where(ma_ok & (pos180 >= 0.55) & (pos180 <= 0.88), 10, np.where(pos180 > 0.92, -10, 0))
    l4_exec = np.where((hd >= 0.25) & (gap >= -0.025) & (gap <= 0.03) & (pb <= 0.85), 10, np.where(gap > 0.05, -12, 0))
    return (60 + l1_sector + l2_intra + l3_sweet + l4_exec).astype(np.float64)



def _score_m3c_chase_4lever(df: pd.DataFrame) -> np.ndarray:
    """<=4-lever coarse orthogonal integer scorecard calibrated strictly from IS(21-23) chase physics:
    L1 (Low-Extension + Headroom) + L2 (Pullback Contraction + Real Float) + L3 (Anti-DoubleHot Crowding) + L4 (Non-Chase T+1 Open)."""
    hd = df["raw_headroom"].to_numpy()
    r20_rk = df["ret_20d"].to_numpy()
    volat_rk = df["volat_20d"].to_numpy()
    pb = df["raw_pb_vol_shrink"].to_numpy()
    reacc_rk = df["reaccel_vol_ratio"].to_numpy()
    fmv_rk = df["log_float_mv"].to_numpy()
    dhot = df["double_hottest_flag"].to_numpy()
    kpl = df["kpl_best_5d_heat"].to_numpy()
    gap = df["open_gap_T1"].to_numpy()

    l1 = np.where((hd >= 0.45) & (r20_rk <= 0.0), 10, np.where((hd < 0.15) | (r20_rk >= 0.30), -10, 0))
    l2 = np.where((pb <= 0.70) & (reacc_rk >= 0.0) & (fmv_rk >= 0.0), 10, np.where(volat_rk >= 0.25, -8, 0))
    l3 = np.where(dhot > 0.5, -12, np.where(kpl <= 0.01, 6, 0))
    l4 = np.where((gap >= -0.025) & (gap <= 0.015), 10, np.where(gap > 0.045, -12, 0))
    return (60 + l1 + l2 + l3 + l4).astype(np.float64)


def run_walkforward_models(cand_df: pd.DataFrame, cal_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run strict 3-window expanding Walk-Forward with 5-day Purge/Embargo across all models."""
    oof_parts = []
    win_diags = {}
    imp_vectors = {}
    ridge_coef_vectors = {}

    # Conservative monotonic priors verified in IS & domain: +1 headroom, -1 double_hottest, -1 s5a_trap_risk
    mono_map = {"abn_headroom_min": 1, "double_hottest_flag": -1, "s5a_trap_risk": -1}
    mono_cst = [mono_map.get(f, 0) for f in MODEL_FEATURES]

    for wname, tr_end, te_start, te_end in WINDOWS:
        tr_mask = _purged_train_mask(cand_df, cal_df, te_start, embargo=5)
        te_mask = (cand_df["date"] >= te_start) & (cand_df["date"] <= te_end)
        tr_df = cand_df[tr_mask].copy()
        te_df = cand_df[te_mask].copy()

        # Target: cross-sectional demeaned winsorized T+1o -> T+3c gross return
        y_raw = tr_df["ret_h2"].to_numpy(np.float64)
        y_xs = y_raw - tr_df.groupby("t")["ret_h2"].transform("mean").to_numpy(np.float64)
        y_tr = np.clip(y_xs, -0.25, 0.40)

        X_tr = tr_df[MODEL_FEATURES].to_numpy(np.float64)
        X_te = te_df[MODEL_FEATURES].to_numpy(np.float64)

        # Model 1: Regularized Ridge
        ridge_pipe = _fit_ridge_is(X_tr, y_tr)
        pred_ridge = ridge_pipe.predict(X_te)
        ridge_alpha = float(ridge_pipe.named_steps["m"].alpha)
        ridge_coef_vectors[wname] = ridge_pipe.named_steps["m"].coef_.copy()

        # Model 1B: IS Spearman Rank-IC weighted linear scorecard
        ic_w = np.zeros(len(MODEL_FEATURES), dtype=np.float64)
        for idx_f, f in enumerate(MODEL_FEATURES):
            r, _ = spearmanr(X_tr[:, idx_f], y_tr)
            ic_w[idx_f] = float(r) if np.isfinite(r) else 0.0
        ic_w = ic_w / max(float(np.sum(np.abs(ic_w))), 1e-6)
        pred_rankic = np.nan_to_num(X_te, nan=0.0) @ ic_w

        # Model 2: Shallow regularized HistGradientBoostingRegressor (depth=3, min_samples_leaf=150)
        hgbt = HistGradientBoostingRegressor(
            max_depth=3, min_samples_leaf=150, max_leaf_nodes=7,
            l2_regularization=30.0, learning_rate=0.04, max_iter=100,
            monotonic_cst=mono_cst, random_state=42, early_stopping=False,
        )
        hgbt.fit(X_tr, y_tr)
        pred_hgbt = hgbt.predict(X_te)

        # Permutation feature importance on IS tail & OOS test fold
        y_te_xs = te_df["ret_h2"].to_numpy(np.float64) - te_df.groupby("t")["ret_h2"].transform("mean").to_numpy(np.float64)
        y_te_xs = np.clip(y_te_xs, -0.25, 0.40)
        pi_is = permutation_importance(hgbt, X_tr[-min(len(X_tr), 10000):], y_tr[-min(len(y_tr), 10000):], n_repeats=5, random_state=42)
        pi_oos = permutation_importance(hgbt, X_te, y_te_xs, n_repeats=5, random_state=42)
        imp_vectors[wname] = pi_is.importances_mean

        # Model 3A: Rolling-IS 7-factor integer physical scorecard
        pred_m3a, m3a_rules = _score_m3a_rolling_is(tr_df, y_tr, te_df)

        # Model 3B: Ultra-lean <=4-lever coarse orthogonal scorecard + s5a veto
        pred_m3b = _score_m3b_ortho_4lever(te_df) - np.where(te_df["s5a_trap_risk"].to_numpy() > 0.5, 12.0, 0.0)

        te_df["wf_window"] = wname
        te_df["score_base_r1"] = te_df["raw_r1"].to_numpy(np.float64)
        te_df["score_m1_ridge"] = pred_ridge
        te_df["score_m1b_rankic"] = pred_rankic
        te_df["score_m2_hgbt"] = pred_hgbt
        te_df["score_m3a_phy7"] = pred_m3a
        te_df["score_m3b_ortho4"] = pred_m3b
        te_df["score_m3c_chase4"] = _score_m3c_chase_4lever(te_df)
        oof_parts.append(te_df)

        # Compute OOS Rank-IC for every model on this window (against ret_h1, ret_h2, ret_dyn)
        model_ics = {}
        for sc_col in ("score_base_r1", "score_m1_ridge", "score_m1b_rankic", "score_m2_hgbt", "score_m3a_phy7", "score_m3b_ortho4", "score_m3c_chase4"):
            model_ics[sc_col] = {
                t_col: round(float(spearmanr(te_df[sc_col], te_df[t_col])[0]), 4)
                for t_col in ("ret_h1", "ret_h2", "ret_h3", "ret_dyn")
            }

        top10_is = sorted(zip(MODEL_FEATURES, pi_is.importances_mean), key=lambda x: -x[1])[:10]
        top10_oos = sorted(zip(MODEL_FEATURES, pi_oos.importances_mean), key=lambda x: -x[1])[:10]
        top10_ridge = sorted(zip(MODEL_FEATURES, ridge_coef_vectors[wname]), key=lambda x: -abs(x[1]))[:10]
        win_diags[wname] = {
            "n_train": int(len(tr_df)),
            "train_max_date": str(tr_df["date"].max()),
            "n_test": int(len(te_df)),
            "test_min_date": str(te_df["date"].min()),
            "test_max_date": str(te_df["date"].max()),
            "purge_gap_trading_days": int(te_df["t"].min() - tr_df["t"].max()),
            "ridge_alpha": ridge_alpha,
            "model_oos_rank_ics": model_ics,
            "m3a_rules": m3a_rules,
            "hgbt_top10_is_imp": [(f, round(float(v), 6)) for f, v in top10_is],
            "hgbt_top10_oos_imp": [(f, round(float(v), 6)) for f, v in top10_oos],
            "ridge_top10_coef": [(f, round(float(v), 5)) for f, v in top10_ridge],
        }

    # Feature importance stability across rolling windows
    w_keys = [w[0] for w in WINDOWS]
    stab = {}
    for i in range(len(w_keys)):
        for j in range(i + 1, len(w_keys)):
            a, b = w_keys[i], w_keys[j]
            stab[f"hgbt_imp_spearman_{a}_vs_{b}"] = round(float(spearmanr(imp_vectors[a], imp_vectors[b])[0]), 4)
            stab[f"ridge_coef_spearman_{a}_vs_{b}"] = round(float(spearmanr(ridge_coef_vectors[a], ridge_coef_vectors[b])[0]), 4)

    oos_df = pd.concat(oof_parts, ignore_index=True)
    return oos_df, {"windows": win_diags, "feature_stability": stab}

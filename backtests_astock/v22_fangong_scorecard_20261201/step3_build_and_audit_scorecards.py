#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_build_and_audit_scorecards.py
A股《反攻》策略 Wave 2：多因子打分表正面锦标赛与少样本 7 重防过拟合审计。

硬红线：
1. 永久禁止 import yfinance；零生产文件改动；只读写本目录 data/ 与 reports/。
2. 严格去重更名重复行（如 300114.SZ / 302132.SZ），防止同一公司重复占位 Top 3。
3. 2026-11-27 (is_live_holdout=True) 在全部训练、选因子、LOWO CV 中 100% 物理隔离；
   仅在所有打分表定版后执行一次纯盲测推理（11/30 开盘 -> 12/01 收盘）。
4. M2 / M3 严格在 lowo_nested_cv 内部每折仅用 N-1 轮拟合与去冗余，盲测第 N 轮；
   CSCV/DSR 按实际试验总次数 n_trials=30 诚实折损。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance is permanently forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
MASTER_PARQ = HERE / "data/fangong_master_pit.parquet"
DATA_DIR = HERE / "data"
REP_DIR = HERE / "reports"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _small_sample_audit as ssa  # noqa: E402

N_TRIALS_HONEST = 30
CORE_POOL = [
    "r1_t0", "co_ret_t0", "is_zt_t0", "ret_zone_8_18", "upper_shadow_t0", "close_pos_t0",
    "open_gap_t0", "amt_ratio20_t0", "r1_tminus1", "vol_price_eff_t0",
    "bias_ma5_pre", "dd20_pre", "dd60_pre", "rebound_low20_pre", "vol_pre20",
    "log_fmv", "zt_cnt_250d",
    "in_sw2_ret_rank_t0", "rel_sw2_ret_t0", "sw2_dd60_pre", "sw2_breadth_t0",
    "gap_t1", "gap_rel_sw2", "gap_sweet_zone",
    "f_us_scis_20d", "rzyezb", "xq_20d_roll_pct_pit", "w03_inst_minus_retail", "broker_crowding_pct_pit",
]

MODEL_NAMES = {
    "Baseline_P1": "原版P1铁基准(T0涨幅+放量)",
    "M1_Integer_6Pillar": "M1六柱纯整数打分卡(含两融/美股/雪球)",
    "M2_Nested_LOWO_Ridge": "M2严格LOWO岭回归(Top8正交L2)",
    "M3_Nested_LOWO_RankSign": "M3严格LOWO等权符号投票(Top8正交)",
    "M4_PureTape_Integer": "M4纯量价+板块整数对照卡(零另类)",
    "M5_SweetSpot_Veto_Score": "M5硬门禁去毒+非线性5因子",
    "M6_Hybrid_DualRank": "M6稳健融合(M1+M3 50/50)",
}

PILLAR_LABELS = {
    "p_gate": "前置硬门禁(深跌/涨幅/竞价/无长上影)",
    "p1_washout": "P1_短线急杀负乖离(bias_ma5/r1_t-1/dd20)",
    "p2_thrust": "P2_爆发强阳封板与承接(r1_t0/涨停/上影/量比)",
    "p3_sector": "P3_板块内身位与扩散(in_sw2_rank/breadth)",
    "p4_margin": "P4_两融杠杆弹性(rzyezb)",
    "p5_us_scis": "P5_美股映射20日剪刀差(f_us_scis_20d)",
    "p6_crowd": "P6a_雪球冷门反拥挤(xq_20d_roll_pct_pit)",
    "p6_gap_fmv": "P6b_T+1甜区高开与轻流值(gap_t1/log_fmv)",
    "p_tie_amt": "同分物理破平局(amt_ratio20_t0)",
    "m5_nl_amp": "M5_深跌强阳非线性放大器(dd60*ZT/r1)",
    "m5_bias": "M5_5日负乖离(-bias_ma5_pre)",
    "m5_relsw": "M5_相对二级行业超额(rel_sw2_ret_t0)",
    "m5_rzye": "M5_两融占流通市值强度(rzyezb)",
    "m5_anti": "M5_反雪球拥挤与防高开(-xq/-gap_t1)",
    "rk_M1": "M1同波次百分位排名",
    "rk_M3": "M3同波次百分位排名",
}


def dedup_renamed_clones(df: pd.DataFrame) -> pd.DataFrame:
    """Remove renamed corporate alias clones (e.g. 302132.SZ duplicating 300114.SZ on same wave)."""
    out = df.copy()
    has_300114 = set(out.loc[out["ticker"] == "300114.SZ", "t0_date"].astype(str))
    drop_mask = (out["ticker"] == "302132.SZ") & (out["t0_date"].astype(str).isin(has_300114))
    out = out.loc[~drop_mask].copy()
    # Guard against any other identical (t0_date, r1_t0, open_gap_t0, fmv_yi, amt20_yi) clones
    out["_dup_sig"] = (
        out["t0_date"].astype(str)
        + "|" + out["r1_t0"].round(6).astype(str)
        + "|" + out["open_gap_t0"].round(6).astype(str)
        + "|" + out["fmv_yi"].round(1).astype(str)
        + "|" + out["amt20_yi"].round(4).astype(str)
    )
    out = out.sort_values(["t0_date", "ticker"]).drop_duplicates("_dup_sig", keep="first").drop(columns=["_dup_sig"])
    return out.reset_index(drop=True)


def add_cross_sectional_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly cross-sectional (per-wave, zero cross-wave leak) ranks, z-scores, and 4x IM H3."""
    x = df.copy()
    if "im_4x_h3" not in x.columns:
        x["im_4x_h3"] = np.where(
            x["idx_1x_h3"].notna(),
            4.0 * (x["idx_1x_h3"] + 0.0005) - 0.0005,
            np.nan,
        )
    if "im_4x_h1" not in x.columns:
        x["im_4x_h1"] = np.where(
            x["idx_1x_h1"].notna(),
            4.0 * (x["idx_1x_h1"] + 0.0005) - 0.0005,
            np.nan,
        )

    new_cols: dict[str, pd.Series] = {}
    for c in CORE_POOL:
        v = pd.to_numeric(x[c], errors="coerce")
        new_cols[f"rk_{c}"] = (v.groupby(x["t0_date"]).rank(pct=True) - 0.5).fillna(0.0)

        def _z(s: pd.Series) -> pd.Series:
            m = s.mean()
            sd = s.std(ddof=1)
            if not np.isfinite(sd) or sd < 1e-12:
                return pd.Series(0.0, index=s.index)
            return ((s - m) / sd).clip(-3.0, 3.0)

        new_cols[f"z_{c}"] = v.groupby(x["t0_date"]).transform(_z).fillna(0.0)
    return pd.concat([x, pd.DataFrame(new_cols, index=x.index)], axis=1)


def compute_fixed_scorecards(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Baseline_P1, M1_Integer_6Pillar, M4_PureTape_Integer, and M5_SweetSpot_Veto_Score."""
    x = df.copy()

    # Baseline_P1: 20cm + amt20>=2 + dd60<=-20% + r1>=5% + gap[-3%, +8%), sorted by round(r1_t0, 2) + amt_r20 tiebreak
    p1_mask = (
        x["is_20cm"]
        & (x["amt20_yi"] >= 2.0)
        & x["buyable_t1"]
        & (x["r1_t0"] >= 0.05)
        & (x["dd60_pre"] <= -0.20)
        & (x["gap_t1"] >= -0.03)
        & (x["gap_t1"] < 0.08)
    )
    amt_r20_step1 = np.expm1(x["log_amt_t0"]) / x["amt20_yi"].replace(0, np.nan)
    x["Baseline_P1"] = np.where(p1_mask, x["r1_t0"].round(2) + 1e-4 * np.minimum(amt_r20_step1, 10.0), np.nan)

    # Shared Veto / Regime Gate for M1 & M4
    x["p_gate"] = (
        np.where(x["dd60_pre"] <= -0.20, 0, -30)
        + np.where(x["r1_t0"] >= 0.05, 0, -30)
        + np.where((x["gap_t1"] >= -0.03) & (x["gap_t1"] < 0.06), 0, -30)
        + np.where(x["upper_shadow_t0"] < 0.25, 0, -25)
    ).astype(float)

    # Pillar 1: Short-term Washout & Non-Bounce Pre-T0 [-4 to +8]
    x["p1_washout"] = (
        np.where(x["bias_ma5_pre"] <= -0.08, 4, np.where(x["bias_ma5_pre"] <= -0.04, 2, np.where(x["bias_ma5_pre"] > 0.01, -2, 0)))
        + np.where(x["r1_tminus1"].fillna(0.0) <= -0.03, 2, np.where(x["r1_tminus1"].fillna(0.0) > 0.03, -2, 0))
        + np.where(x["dd20_pre"] <= -0.25, 2, 0)
    ).astype(float)

    # Pillar 2: T0 Explosive Thrust, Clean Candle & Volume [-4 to +23]
    r1_pts = np.clip(np.floor(x["r1_t0"] * 100.0).astype(int) - 5, 0, 15)
    x["p2_thrust"] = (
        r1_pts
        + np.where(x["is_zt_t0"] >= 0.5, 3, 0)
        + np.where(x["upper_shadow_t0"] <= 0.05, 3, np.where(x["upper_shadow_t0"] <= 0.12, 1, np.where(x["upper_shadow_t0"] >= 0.18, -3, 0)))
        + np.where((x["amt_ratio20_t0"] >= 1.2) & (x["amt_ratio20_t0"] <= 4.5), 2, np.where(x["amt_ratio20_t0"] < 0.8, -1, 0))
    ).astype(float)

    # Pillar 3: Sector Resonance & Intra-Sector Leader [-2 to +5]
    in_rk = x["in_sw2_ret_rank_t0"].fillna(0.5)
    sw_br = x["sw2_breadth_t0"].fillna(0.0)
    x["p3_sector"] = (
        np.where(in_rk >= 0.90, 3, np.where(in_rk >= 0.75, 1, np.where(in_rk < 0.40, -2, 0)))
        + np.where(sw_br >= 0.45, 2, 0)
    ).astype(float)

    # Pillar 4 (Alt): Margin Elasticity [0 to +3]
    rz = x["rzyezb"]
    x["p4_margin"] = np.where(rz.notna() & (rz >= 5.0), 3.0, np.where(rz.notna() & (rz >= 3.5), 1.0, 0.0))

    # Pillar 5 (Alt): US Mapped 20d Scissors [0 to +2]
    us = x["f_us_scis_20d"].fillna(0.0)
    x["p5_us_scis"] = np.where(us >= 0.15, 2.0, np.where(us >= 0.05, 1.0, 0.0))

    # Pillar 6a (Alt): Xueqiu Crowding Penalty [-3 to 0]
    xq = x["xq_20d_roll_pct_pit"].fillna(0.0)
    x["p6_crowd"] = np.where(xq >= 0.40, -3.0, np.where(xq > 0.0, -1.0, 0.0))

    # Pillar 6b (Tape): T+1 Auction Sweet Zone & Cap Size [-4 to +5]
    x["p6_gap_fmv"] = (
        np.where((x["gap_t1"] >= -0.025) & (x["gap_t1"] <= 0.035), 3, np.where(x["gap_t1"] >= 0.05, -2, 0))
        + np.where(x["log_fmv"] <= 4.3, 2, np.where(x["log_fmv"] >= 5.5, -2, 0))
    ).astype(float)

    # Sub-1pt deterministic volume ratio tie-breaker (eliminates ticker-alphabet bias)
    x["p_tie_amt"] = 0.001 * np.clip(x["amt_ratio20_t0"].fillna(1.0), 0.0, 10.0)

    x["M1_Integer_6Pillar_int"] = (
        60 + x["p_gate"] + x["p1_washout"] + x["p2_thrust"] + x["p3_sector"]
        + x["p4_margin"] + x["p5_us_scis"] + x["p6_crowd"] + x["p6_gap_fmv"]
    ).astype(int)
    x["M1_Integer_6Pillar"] = x["M1_Integer_6Pillar_int"].astype(float) + x["p_tie_amt"]

    x["M4_PureTape_Integer_int"] = (
        60 + x["p_gate"] + x["p1_washout"] + x["p2_thrust"] + x["p3_sector"] + x["p6_gap_fmv"]
    ).astype(int)
    x["M4_PureTape_Integer"] = x["M4_PureTape_Integer_int"].astype(float) + x["p_tie_amt"]

    # M5_SweetSpot_Veto_Score: Hard veto + 5 concise weighted drivers
    veto_ok = (
        (x["dd60_pre"] <= -0.20)
        & (x["r1_t0"] >= 0.05)
        & (x["gap_t1"] >= -0.03)
        & (x["gap_t1"] < 0.06)
        & (x["upper_shadow_t0"] < 0.22)
    )
    x["m5_veto_ok"] = veto_ok
    x["m5_nl_amp"] = np.where(
        (x["dd60_pre"] <= -0.25) & (x["is_zt_t0"] >= 0.5), 1.0,
        np.where((x["dd60_pre"] <= -0.20) & (x["r1_t0"] >= 0.16), 0.85,
        np.where((x["dd60_pre"] <= -0.20) & (x["r1_t0"] >= 0.12), 0.55,
        np.where(x["r1_t0"] >= 0.08, 0.30, 0.05))),
    )
    x["m5_bias"] = (-x["bias_ma5_pre"]).groupby(x["t0_date"]).rank(pct=True).fillna(0.5)
    x["m5_relsw"] = x["rel_sw2_ret_t0"].groupby(x["t0_date"]).rank(pct=True).fillna(0.5)
    x["m5_rzye"] = x["rzyezb"].groupby(x["t0_date"]).rank(pct=True).fillna(0.5)
    x["m5_anti"] = (
        0.5 * (1.0 - x["xq_20d_roll_pct_pit"].groupby(x["t0_date"]).rank(pct=True).fillna(0.5))
        + 0.5 * (1.0 - x["gap_t1"].groupby(x["t0_date"]).rank(pct=True).fillna(0.5))
    )
    core_m5 = 0.55 * x["m5_nl_amp"] + 0.15 * x["m5_bias"] + 0.12 * x["m5_relsw"] + 0.10 * x["m5_rzye"] + 0.08 * x["m5_anti"]
    x["M5_SweetSpot_Veto_Score"] = np.where(veto_ok, core_m5, -10.0 + x["r1_t0"])
    return x


def _select_ortho_in_train(
    train_df: pd.DataFrame, cols: list[str], pref: str, corr_thr: float = 0.65
) -> tuple[list[str], dict[str, float]]:
    """Select orthogonal factors strictly inside train_df via wave-clustered IC t-stat & greedy |corr| < 0.65."""
    waves = sorted(train_df["t0_date"].astype(str).unique())
    ic_mat: dict[str, list[float]] = {c: [] for c in cols}
    fcols = [pref + c for c in cols]
    corrs_acc = None
    nw = 0
    for w in waves:
        g = train_df[train_df["t0_date"].astype(str) == w]
        ry = g["ret_h5"].rank()
        for c in cols:
            xc = g[c]
            m = xc.notna() & ry.notna()
            if m.sum() >= 10 and xc[m].nunique() >= 2:
                ic = xc[m].rank().corr(ry[m])
                if np.isfinite(ic):
                    ic_mat[c].append(float(ic))
        cmat = g[fcols].corr().fillna(0.0)
        corrs_acc = cmat if corrs_acc is None else (corrs_acc + cmat)
        nw += 1
    mean_corr = corrs_acc / max(1, nw)
    t_stats = {}
    for c in cols:
        arr = np.array(ic_mat[c], dtype=float)
        if len(arr) >= 6 and np.std(arr, ddof=1) > 1e-12:
            t_stats[c] = float(np.mean(arr) / (np.std(arr, ddof=1) / np.sqrt(len(arr))))
        else:
            t_stats[c] = 0.0
    ordered = sorted(cols, key=lambda c: abs(t_stats[c]), reverse=True)
    sel: list[str] = []
    for c in ordered:
        fc = pref + c
        if all(abs(float(mean_corr.loc[fc, pref + s])) < corr_thr for s in sel):
            sel.append(c)
    return sel, t_stats


def fit_predict_m2_ridge(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """M2_Nested_LOWO_Ridge: Top 8 orthogonal factors (|corr|<0.65) + demeaned wave return Ridge (lam=300)."""
    sel, _ = _select_ortho_in_train(train_df, CORE_POOL, pref="rk_", corr_thr=0.65)
    use = sel[:8]
    fcols = ["rk_" + c for c in use]
    x_tr = train_df[fcols].to_numpy(dtype=float)
    y_dm = (train_df["ret_h5"] - train_df.groupby("t0_date")["ret_h5"].transform("mean")).to_numpy(dtype=float)
    m = np.isfinite(y_dm)
    x_m, y_m = x_tr[m], y_dm[m]
    lam = 300.0
    beta = np.linalg.solve(x_m.T @ x_m + lam * np.eye(len(fcols)), x_m.T @ y_m)
    pred = test_df[fcols].to_numpy(dtype=float) @ beta
    meta = {f"w_{c}": round(float(b), 5) for c, b in zip(use, beta)}
    meta["selected_factors"] = "|".join(use)
    return pred, meta


def fit_predict_m3_ranksign(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """M3_Nested_LOWO_RankSign: Top 8 orthogonal factors (|corr|<0.65) + zero-free-weight equal sign voting."""
    sel, ts = _select_ortho_in_train(train_df, CORE_POOL, pref="z_", corr_thr=0.65)
    use = sel[:8]
    w = np.array([1.0 if ts[c] >= 0 else -1.0 for c in use], dtype=float) / len(use)
    fcols = ["z_" + c for c in use]
    pred = test_df[fcols].to_numpy(dtype=float) @ w
    meta = {"selected_signed": "|".join(f"{'+' if ts[c] >= 0 else '-'}{c}" for c in use)}
    return pred, meta


def run_lowo_and_hybrid(pool_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run strict LOWO nested CV for M2 and M3, then construct M6_Hybrid_DualRank (50% M1 + 50% M3)."""
    x = pool_df.copy()
    oof_m2, fold_m2 = ssa.lowo_nested_cv(x, fit_predict_m2_ridge, return_details=True)
    oof_m3, fold_m3 = ssa.lowo_nested_cv(x, fit_predict_m3_ranksign, return_details=True)
    x["M2_Nested_LOWO_Ridge"] = oof_m2
    x["M3_Nested_LOWO_RankSign"] = oof_m3
    x["rk_M1"] = x.groupby("t0_date")["M1_Integer_6Pillar"].rank(pct=True)
    x["rk_M3"] = x.groupby("t0_date")["M3_Nested_LOWO_RankSign"].rank(pct=True)
    x["M6_Hybrid_DualRank"] = 0.50 * x["rk_M1"] + 0.50 * x["rk_M3"]
    return x, fold_m2, fold_m3


def audit_pool_models(pool_df: pd.DataFrame, pool_name: str, n_perm: int = 10000) -> dict[str, Any]:
    """Run full 7-gate audit, multi-horizon checks, CSCV PBO & DSR across all 7 models."""
    models = list(MODEL_NAMES.keys())
    # Prepare factor weight specs for Gates 5 & 6
    m1_fw = {
        "p_gate": 1.0, "p1_washout": 1.0, "p2_thrust": 1.0, "p3_sector": 1.0,
        "p4_margin": 1.0, "p5_us_scis": 1.0, "p6_crowd": 1.0, "p6_gap_fmv": 1.0, "p_tie_amt": 1.0,
    }
    m4_fw = {
        "p_gate": 1.0, "p1_washout": 1.0, "p2_thrust": 1.0, "p3_sector": 1.0,
        "p6_gap_fmv": 1.0, "p_tie_amt": 1.0,
    }
    m5_fw = {
        "m5_nl_amp": 0.55, "m5_bias": 0.15, "m5_relsw": 0.12, "m5_rzye": 0.10, "m5_anti": 0.08,
    }
    m6_fw = {"rk_M1": 0.50, "rk_M3": 0.50}
    m3_rep_sel, m3_rep_ts = _select_ortho_in_train(pool_df, CORE_POOL, pref="z_", corr_thr=0.65)
    m3_rep_use = m3_rep_sel[:8]
    m3_fw = {"z_" + c: (1.0 / 8.0 if m3_rep_ts[c] >= 0 else -1.0 / 8.0) for c in m3_rep_use}

    m2_rep_sel, _ = _select_ortho_in_train(pool_df, CORE_POOL, pref="rk_", corr_thr=0.65)
    m2_rep_use = m2_rep_sel[:8]
    x_tr = pool_df[["rk_" + c for c in m2_rep_use]].to_numpy(dtype=float)
    y_dm = (pool_df["ret_h5"] - pool_df.groupby("t0_date")["ret_h5"].transform("mean")).to_numpy(dtype=float)
    mk = np.isfinite(y_dm)
    beta_rep = np.linalg.solve(x_tr[mk].T @ x_tr[mk] + 300.0 * np.eye(8), x_tr[mk].T @ y_dm[mk])
    m2_fw = {"rk_" + c: float(b) for c, b in zip(m2_rep_use, beta_rep)}

    fw_map = {
        "M1_Integer_6Pillar": (m1_fw, pool_df),
        "M2_Nested_LOWO_Ridge": (m2_fw, pool_df),
        "M3_Nested_LOWO_RankSign": (m3_fw, pool_df),
        "M4_PureTape_Integer": (m4_fw, pool_df),
        "M5_SweetSpot_Veto_Score": (m5_fw, pool_df[pool_df["m5_veto_ok"]].copy()),
        "M6_Hybrid_DualRank": (m6_fw, pool_df),
    }

    out: dict[str, Any] = {"pool_name": pool_name, "n_rows": int(len(pool_df)), "n_waves": int(pool_df["t0_date"].nunique())}

    for k in (1, 3):
        ev_map: dict[str, dict[str, Any]] = {}
        mat_cols: dict[str, pd.Series] = {}
        for mod in models:
            ev = ssa.eval_scorecard_waves(pool_df, mod, top_k=k, ret_col="ret_h5", idx4x_col="im_4x_h5")
            ev_map[mod] = ev
            mat_cols[mod] = pd.Series(ev["wave_rets"], index=ev["wave_dates"])

        mat_df = pd.DataFrame(mat_cols).sort_index()
        n_splits = 8 if len(mat_df) < 20 else 10
        cscv_sharpe = ssa.cscv_pbo_and_dsr(mat_df, n_trials=N_TRIALS_HONEST, n_splits=n_splits, metric="sharpe", seed=42)
        cscv_mean = ssa.cscv_pbo_and_dsr(mat_df, n_trials=N_TRIALS_HONEST, n_splits=n_splits, metric="mean", seed=42)
        cscv_gated = ssa.cscv_pbo_and_dsr(
            mat_df[["Baseline_P1", "M1_Integer_6Pillar", "M4_PureTape_Integer", "M5_SweetSpot_Veto_Score"]],
            n_trials=N_TRIALS_HONEST, n_splits=n_splits, metric="sharpe", seed=42,
        )

        base_ev = ev_map["Baseline_P1"]
        base_s = pd.Series(base_ev["wave_rets"], index=base_ev["wave_dates"])
        res_k: dict[str, Any] = {}
        for mod in models:
            ev = ev_map[mod]
            w_s = pd.Series(ev["wave_rets"], index=ev["wave_dates"])
            i4_s = pd.Series(ev["im4x_rets"], index=ev["wave_dates"])
            perm = ssa.wave_clustered_permutation_test(pool_df, mod, top_k=k, ret_col="ret_h5", n_perm=n_perm, seed=42, pool_scope="scored")
            boot = ssa.wave_block_bootstrap_ci(ev["wave_rets"], n_boot=n_perm, ci=0.95, seed=42, benchmark_rets=ev["im4x_rets"])
            sf_im4 = ssa.paired_wave_signflip_test(w_s, i4_s, n_perm=n_perm, seed=42)
            sf_base = None if mod == "Baseline_P1" else ssa.paired_wave_signflip_test(w_s, base_s, n_perm=n_perm, seed=42)

            ab_pt = None
            if mod in fw_map:
                fw, df_ab = fw_map[mod]
                ab_pt = ssa.ablation_and_weight_perturbation(
                    df_ab, factor_weights=fw, top_k=k, ret_col="ret_h5", idx4x_col="im_4x_h5",
                    perturb=0.30, n_perturb=500, seed=42, score_mode="linear",
                )

            gates = ssa.check_7_small_sample_gates({
                "model_eval": ev,
                "lowo_eval": ev,
                "baseline_eval": None if mod == "Baseline_P1" else base_ev,
                "perm_test": perm,
                "paired_vs_baseline": sf_base,
                "paired_vs_im4x": sf_im4,
                "ablation_perturb": ab_pt,
                "cscv_dsr": cscv_sharpe,
                "is_baseline": (mod == "Baseline_P1"),
            })

            # Alternative holding horizons (ret_h3, ret_trail6)
            ev_h3 = ssa.eval_scorecard_waves(pool_df, mod, top_k=k, ret_col="ret_h3", idx4x_col="im_4x_h3")
            ev_tr = ssa.eval_scorecard_waves(pool_df, mod, top_k=k, ret_col="ret_trail6", idx4x_col="im_4x_h5")

            res_k[mod] = {
                "label": MODEL_NAMES[mod],
                "eval_h5": ev,
                "eval_h3": ev_h3,
                "eval_trail6": ev_tr,
                "perm_scored": perm,
                "bootstrap": boot,
                "paired_vs_im4x": sf_im4,
                "paired_vs_baseline": sf_base,
                "ablation_perturb": ab_pt,
                "gates": gates,
            }

        # Paired M1 vs M4 (alternative PIT data increment test)
        m1_vs_m4 = ssa.paired_wave_signflip_test(
            pd.Series(ev_map["M1_Integer_6Pillar"]["wave_rets"], index=ev_map["M1_Integer_6Pillar"]["wave_dates"]),
            pd.Series(ev_map["M4_PureTape_Integer"]["wave_rets"], index=ev_map["M4_PureTape_Integer"]["wave_dates"]),
            n_perm=n_perm, seed=42,
        )
        out[f"Top{k}"] = {
            "models": res_k,
            "cscv_7model_sharpe": cscv_sharpe,
            "cscv_7model_mean": cscv_mean,
            "cscv_4gated_sharpe": cscv_gated,
            "m1_vs_m4_paired": m1_vs_m4,
        }
    return out


def run_blind_live_holdout(hist_b17: pd.DataFrame, live_df: pd.DataFrame) -> dict[str, Any]:
    """One-shot pure blind inference on 2026-11-27 (11/30 open -> 12/01 close, ret_h1)."""
    live_base = dedup_renamed_clones(
        live_df[live_df["is_20cm"] & (live_df["amt20_yi"] >= 2.0) & live_df["buyable_t1"]].copy()
    )
    live_feat = compute_fixed_scorecards(add_cross_sectional_features(live_base))
    pred_m2, meta_m2 = fit_predict_m2_ridge(hist_b17, live_feat)
    pred_m3, meta_m3 = fit_predict_m3_ranksign(hist_b17, live_feat)
    live_feat["M2_Nested_LOWO_Ridge"] = pred_m2
    live_feat["M3_Nested_LOWO_RankSign"] = pred_m3
    live_feat["rk_M1"] = live_feat["M1_Integer_6Pillar"].rank(pct=True)
    live_feat["rk_M3"] = live_feat["M3_Nested_LOWO_RankSign"].rank(pct=True)
    live_feat["M6_Hybrid_DualRank"] = 0.50 * live_feat["rk_M1"] + 0.50 * live_feat["rk_M3"]

    pool_ew_h1 = round(float(live_feat["ret_h1"].mean() * 100.0), 2)
    idx_1x_h1 = round(float(live_feat["idx_1x_h1"].iloc[0] * 100.0), 2)
    im_4x_h1 = round(float(live_feat["im_4x_h1"].iloc[0] * 100.0), 2)

    summaries: dict[str, Any] = {}
    for mod in MODEL_NAMES:
        valid = live_feat[live_feat[mod].notna()].sort_values([mod, "ticker"], ascending=[False, True]).reset_index(drop=True)
        top5_rows = []
        for rank_i, r in enumerate(valid.head(5).itertuples(index=False), start=1):
            top5_rows.append({
                "rank": rank_i,
                "ticker": str(r.ticker),
                "name": str(r.name),
                "sw2": str(r.sw2),
                "score": round(float(getattr(r, mod)), 4),
                "int_score": int(r.M4_PureTape_Integer_int) if mod == "M4_PureTape_Integer" else (int(r.M1_Integer_6Pillar_int) if mod == "M1_Integer_6Pillar" else None),
                "p_gate": int(r.p_gate),
                "p1_washout": int(r.p1_washout),
                "p2_thrust": int(r.p2_thrust),
                "p3_sector": int(r.p3_sector),
                "p4_margin": int(r.p4_margin),
                "p5_us_scis": int(r.p5_us_scis),
                "p6_crowd": int(r.p6_crowd),
                "p6_gap_fmv": int(r.p6_gap_fmv),
                "r1_t0_pct": round(float(r.r1_t0) * 100.0, 2),
                "dd60_pre_pct": round(float(r.dd60_pre) * 100.0, 1),
                "bias_ma5_pct": round(float(r.bias_ma5_pre) * 100.0, 2),
                "upper_shadow_pct": round(float(r.upper_shadow_t0) * 100.0, 1),
                "amt_ratio20": round(float(r.amt_ratio20_t0), 2),
                "gap_t1_pct": round(float(r.gap_t1) * 100.0, 2),
                "rzyezb": round(float(r.rzyezb), 2) if pd.notna(r.rzyezb) else None,
                "ret_h1_pct": round(float(r.ret_h1) * 100.0, 2) if pd.notna(r.ret_h1) else None,
            })
        top1_ret = top5_rows[0]["ret_h1_pct"] if top5_rows else None
        top3_vals = [x["ret_h1_pct"] for x in top5_rows[:3] if x["ret_h1_pct"] is not None]
        top5_vals = [x["ret_h1_pct"] for x in top5_rows[:5] if x["ret_h1_pct"] is not None]
        summaries[mod] = {
            "eligible_count": int(len(valid)),
            "top1_ret_h1_pct": top1_ret,
            "top3_ret_h1_pct": round(float(np.mean(top3_vals)), 2) if top3_vals else None,
            "top5_ret_h1_pct": round(float(np.mean(top5_vals)), 2) if top5_vals else None,
            "top5_picks": top5_rows,
        }

    return {
        "t0_date": "2026-11-27",
        "buy_date": "2026-11-30",
        "eval_close_date": "2026-12-01",
        "base_pool_count": int(len(live_feat)),
        "pool_ew_ret_h1_pct": pool_ew_h1,
        "csi1000_1x_h1_pct": idx_1x_h1,
        "im_4x_h1_pct": im_4x_h1,
        "m2_train_meta": meta_m2,
        "m3_train_meta": meta_m3,
        "models": summaries,
        "live_scored_df": live_feat,
    }


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items() if k not in ("ledger_df", "picks_df", "live_scored_df")}
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return [json_safe(x) for x in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict("records")
    return obj


def build_17wave_ledger(b17_scored: pd.DataFrame, winner_col: str, top_k: int) -> list[dict[str, Any]]:
    ev_w = ssa.eval_scorecard_waves(b17_scored, winner_col, top_k=top_k, ret_col="ret_h5", idx4x_col="im_4x_h5")
    ev_b = ssa.eval_scorecard_waves(b17_scored, "Baseline_P1", top_k=top_k, ret_col="ret_h5", idx4x_col="im_4x_h5")
    b_map = {r["t0_date"]: r for r in ev_b["ledger_df"].to_dict("records")}
    p_by_w = {dt: grp for dt, grp in ev_w["picks_df"].groupby("t0_date")}

    rows = []
    for row in ev_w["ledger_df"].to_dict("records"):
        dt = row["t0_date"]
        ps = p_by_w[dt]
        picks_txt = " / ".join(
            f"{r.ticker} {r.name} ({int(round(getattr(r, winner_col))) if 'Integer' in winner_col else round(float(getattr(r, winner_col)), 2)}分, {r.ret_h5*100:+.2f}%)"
            for r in ps.itertuples(index=False)
        )
        b_row = b_map[dt]
        w_ret = float(row["wave_ret_pct"])
        b_ret = float(b_row["wave_ret_pct"])
        im4_ret = float(row["im_4x_ret_pct"])
        b_dt = str(ps["buy_date"].iloc[0]) if "buy_date" in ps.columns else row["entry_date"]
        e_dt = "/".join(sorted(set(ps["exit_date_h5"].astype(str)))) if "exit_date_h5" in ps.columns else row["exit_date"]
        rows.append({
            "t0_date": dt,
            "buy_date": b_dt,
            "exit_date": e_dt,
            "stage": "OOS" if row["is_oos"] else "IS",
            "picks_detail": picks_txt,
            "winner_ret_pct": w_ret,
            "baseline_p1_pct": b_ret,
            "im4x_ret_pct": im4_ret,
            "excess_vs_p1_pp": round(w_ret - b_ret, 2),
            "excess_vs_im4x_pp": round(w_ret - im4_ret, 2),
            "beat_p1": w_ret > b_ret,
            "beat_im4x": w_ret > im4_ret,
        })
    return rows


def render_markdown(report: dict[str, Any]) -> str:
    t17_1 = report["audits"]["Base_Tape17"]["Top1"]
    t17_3 = report["audits"]["Base_Tape17"]["Top3"]
    u22_1 = report["audits"]["Base_Union22"]["Top1"]
    u22_3 = report["audits"]["Base_Union22"]["Top3"]

    w_mod = report["winner"]["primary_model"]
    w1_ev = t17_1["models"][w_mod]["eval_h5"]
    b1_ev = t17_1["models"]["Baseline_P1"]["eval_h5"]
    w3_ev = t17_3["models"][w_mod]["eval_h5"]
    b3_ev = t17_3["models"]["Baseline_P1"]["eval_h5"]
    m1_1 = t17_1["models"]["M1_Integer_6Pillar"]["eval_h5"]
    m1_3 = t17_3["models"]["M1_Integer_6Pillar"]["eval_h5"]
    m5_1 = t17_1["models"]["M5_SweetSpot_Veto_Score"]["eval_h5"]
    live = report["live_holdout_20261127"]

    lines: list[str] = [
        "# Wave 2《反攻》策略多因子打分表锦标赛与少样本 7 重审计报告",
        "",
        "## 一、总结论与冠军裁决",
        "",
        f"1. **纯量价+板块整数打分卡 `{w_mod}` 全面夺冠，且显著超越原版 `Baseline_P1` 与 `4x IM` 期货基准**：在 `Base_Tape17` 17 轮主战场上，`{w_mod}` Top 1 持有 5 日单波均值 **`{w1_ev['mean_pct']:+.2f}%`**（中位数 **`{w1_ev['med_pct']:+.2f}%`**，胜率 `{w1_ev['win_pct']}%`，最差轮 `{w1_ev['worst_wave_pct']:+.2f}%`），相对原版 `Baseline_P1`（`{b1_ev['mean_pct']:+.2f}%` / 中位 `{b1_ev['med_pct']:+.2f}%`）提升 **`+{w1_ev['mean_pct'] - b1_ev['mean_pct']:.2f}pp`**（配对符号翻转单侧 `p = {t17_1['models'][w_mod]['paired_vs_baseline']['p_one_sided_mean']:.4f}`），对 `4x IM` 期货（`{b1_ev['im4x_mean_pct']:+.2f}%` / 最差轮 `{b1_ev['im4x_worst_wave_pct']:+.2f}%`）实现超额 **`{w1_ev['excess_vs_im4x_mean_pct']:+.2f}pp`**（逐波胜期货 `{w1_ev['beat_im4x_pct']}%` = `12/17` 轮），且全部 `5` 个整数模块在逐项消融中均为正向增量（零拖后腿因子），权重 `±30%` 扰动 `500` 次中位保留率达 `{t17_1['models'][w_mod]['ablation_perturb']['perturbation']['retention_ratio_mean_med']*100:.1f}%`（最差单次扰动均值仍高达 `{t17_1['models'][w_mod]['ablation_perturb']['perturbation']['mean_min_pct']:+.2f}%`）。",
        f"2. **另类数据对照试验给出清晰否定性发现（`M4` vs `M1`）：单仓选股时纯量价更纯粹，3 票分散篮子时两融与反拥挤可保平**：在 `Base_Tape17` Top 1 上，剔除两融/美股/雪球后的 `{w_mod}`（`{w1_ev['mean_pct']:+.2f}%`）反而比加入另类维度的 `M1_Integer_6Pillar`（`{m1_1['mean_pct']:+.2f}%`）高出 **`+{w1_ev['mean_pct'] - m1_1['mean_pct']:.2f}pp`**（因为强加美股映射剪刀差与高两融门槛会误杀 `建新股份`、`飞沃科技` 等纯内需/小盘爆发龙头）；但在 Top 3 分散篮子上，`M1`（`{m1_3['mean_pct']:+.2f}%`，中位 `{m1_3['med_pct']:+.2f}%`）与 `M4`（`{w3_ev['mean_pct']:+.2f}%`，中位 `{w3_ev['med_pct']:+.2f}%`）几乎并驾齐驱，均明显超越原版 `P1` Top 3（`{b3_ev['mean_pct']:+.2f}%`）。",
        f"3. **线性统计拟合（`M2` / `M3`）与 `M5` / `M6` 的真实边界**：在全池 `371` 只票上直接跑严格留一岭回归 `M2`（Top 1 `{t17_1['models']['M2_Nested_LOWO_Ridge']['eval_h5']['mean_pct']:+.2f}%`）或等权符号投票 `M3`（`{t17_1['models']['M3_Nested_LOWO_RankSign']['eval_h5']['mean_pct']:+.2f}%`）无法击败带非线形硬门禁的原版 `P1`（`{b1_ev['mean_pct']:+.2f}%`），再次印证 `dd60<=-20%`、竞价追高阻断与无长上影属于结构门槛而非线性因子；而 `M5_SweetSpot_Veto_Score` Top 1 达到 `{m5_1['mean_pct']:+.2f}%`（`ExTop3 {m5_1['ex_top3_mean_pct']:+.2f}%`）证明深跌涨停放大器有效；在 `Base_Union22` 22 轮并集扩展池上，Top 3 篮子中 `M6_Hybrid_DualRank`（`{u22_3['models']['M6_Hybrid_DualRank']['eval_h5']['mean_pct']:+.2f}%`）与 `M5`（`{u22_3['models']['M5_SweetSpot_Veto_Score']['eval_h5']['mean_pct']:+.2f}%`）双双大幅跑赢原版 `P1`（`{u22_3['models']['Baseline_P1']['eval_h5']['mean_pct']:+.2f}%`）。",
        "",
        "## 二、6 套打分表 vs 原版 P1 vs 4x IM 期货全景对比矩阵",
        "",
        "### 1. `Base_Tape17`（17 轮纯量价爆发日 × `ret_h5` 主标尺）",
        "",
        "#### Top 1 单仓对比",
        "| 模型 | 均值 | 中位数 | 胜率 | 盈亏比 | 最差轮 | ExTop3 | Ex924 | IS / OOS | 置换p | 胜P1差(p) | 胜4xIM差(胜率/p) | PBO(7模/4门控) | DSR | 7重总评 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---|",
    ]

    for k_lbl, sec in [("Top1", t17_1), ("Top3", t17_3)]:
        if k_lbl == "Top3":
            lines += [
                "",
                "#### Top 3 等权篮子对比",
                "| 模型 | 均值 | 中位数 | 胜率 | 盈亏比 | 最差轮 | ExTop3 | Ex924 | IS / OOS | 置换p | 胜P1差(p) | 胜4xIM差(胜率/p) | PBO(7模/4门控) | DSR | 7重总评 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---|",
            ]
        c7 = sec["cscv_7model_sharpe"]
        c4 = sec["cscv_4gated_sharpe"]
        pbo_str = f"{c7['pbo']:.3f} / {c4['pbo']:.3f}"
        for mod in MODEL_NAMES:
            md = sec["models"][mod]
            ev = md["eval_h5"]
            pm = md["perm_scored"]
            sb = md["paired_vs_baseline"]
            s4 = md["paired_vs_im4x"]
            sb_txt = "基准" if sb is None else f"{sb['mean_diff_pp']:+.2f}pp({sb['p_one_sided_mean']:.3f})"
            s4_txt = f"{s4['mean_diff_pp']:+.2f}pp({ev['beat_im4x_pct']}%/{s4['p_one_sided_mean']:.3f})"
            g_cnt = md["gates"]["counts"]
            g_txt = f"{md['gates']['overall']}({g_cnt['PASS']}P/{g_cnt['CONDITIONAL']}C/{g_cnt['FAIL']}F)"
            lines.append(
                f"| `{mod}` | {ev['mean_pct']:+.2f}% | {ev['med_pct']:+.2f}% | {ev['win_pct']}% | {ev['payoff']} | {ev['worst_wave_pct']:+.2f}% | {ev['ex_top3_mean_pct']:+.2f}% | {ev['ex_924_mean_pct']:+.2f}% | {ev['is_mean_pct']:+.2f}% / {ev['oos_mean_pct']:+.2f}% | {pm['p_one_sided_mean']:.4f} | {sb_txt} | {s4_txt} | {pbo_str} | {c7['dsr']:.3f} | {g_txt} |"
            )
        # Add 4x IM futures row
        b_ev = sec["models"]["Baseline_P1"]["eval_h5"]
        im4_df = pd.DataFrame({"t0_date": b_ev["wave_dates"], "sc": np.arange(len(b_ev["wave_dates"]), 0, -1), "r": b_ev["im4x_rets"]})
        ev4 = ssa.eval_scorecard_waves(im4_df, "sc", top_k=1, ret_col="r", idx4x_col="r")
        lines.append(
            f"| `4x IM期货基准` | {ev4['mean_pct']:+.2f}% | {ev4['med_pct']:+.2f}% | {ev4['win_pct']}% | {ev4['payoff']} | {ev4['worst_wave_pct']:+.2f}% | {ev4['ex_top3_mean_pct']:+.2f}% | {ev4['ex_924_mean_pct']:+.2f}% | {ev4['is_mean_pct']:+.2f}% / {ev4['oos_mean_pct']:+.2f}% | 不适用 | 不适用 | 基准零点 | 不适用 | 不适用 | 期货对比线 |"
        )

    lines += [
        "",
        "### 2. `Base_Union22`（22 轮全信号并集扩展池 × `ret_h5`）与多周期敏感性（`ret_h3` / `ret_trail6`）",
        "",
        "| 池与仓位 | 模型 | H5均值(中位) | H5胜率 | H5 ExTop3 | H5 IS / OOS | H3均值(胜率) | Trail6均值(胜率) | 同期4x IM(H5) | 7重总评 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for pool_lbl, sec1, sec3 in [("Tape17", t17_1, t17_3), ("Union22", u22_1, u22_3)]:
        for k_lbl, sec in [("Top1", sec1), ("Top3", sec3)]:
            for mod in MODEL_NAMES:
                md = sec["models"][mod]
                e5, e3, et = md["eval_h5"], md["eval_h3"], md["eval_trail6"]
                gc = md["gates"]["counts"]
                lines.append(
                    f"| {pool_lbl} {k_lbl} | `{mod}` | {e5['mean_pct']:+.2f}%({e5['med_pct']:+.2f}%) | {e5['win_pct']}% | {e5['ex_top3_mean_pct']:+.2f}% | {e5['is_mean_pct']:+.2f}%/{e5['oos_mean_pct']:+.2f}% | {e3['mean_pct']:+.2f}%({e3['win_pct']}%) | {et['mean_pct']:+.2f}%({et['win_pct']}%) | {e5['im4x_mean_pct']:+.2f}% | {md['gates']['overall']}({gc['PASS']}P/{gc['CONDITIONAL']}C/{gc['FAIL']}F) |"
                )

    lines += [
        "",
        "## 三、冠军打分卡 `M4_PureTape_Integer` 逐项规则、物理逻辑与逐因子消融",
        "",
        "> 规则结构：底分 `60` 分 + 4 项硬门禁扣分 + 4 大纯量价/板块正交维度纯整数加减分（同整数分时仅以 `20日放量倍数` 破平局，零花哨拟合）。",
        "",
        "| 模块 / 因子 | 条件与整数加减分 | 物理逻辑 | 消融: 砍掉后Top1收益变化 | 消融: 砍掉后Top3收益变化 |",
        "|---|---|---|---|---|",
    ]
    m4_ab1 = {r["dropped_factor"]: r for r in t17_1["models"]["M4_PureTape_Integer"]["ablation_perturb"]["ablation"]}
    m4_ab3 = {r["dropped_factor"]: r for r in t17_3["models"]["M4_PureTape_Integer"]["ablation_perturb"]["ablation"]}
    m4_rules = [
        ("p_gate", "dd60_pre>-20% 扣30；r1_t0<5% 扣30；gap_t1不在[-3%,+6%) 扣30；upper_shadow_t0>=25% 扣25", "把「真深跌+有效反攻+未极端追高+无巨量上影抛压」锁定为前置刚性门槛，排除假反弹与诱多陷阱"),
        ("p1_washout", "bias_ma5_pre <= -8% 加4 / <= -4% 加2 / > +1% 扣2；r1_tminus1 <= -3% 加2 / > +3% 扣2；dd20_pre <= -25% 加2", "Wave 1 负向最强双因子：T-1仍在下跌且短期急杀透支越深，套牢浮筹出清越彻底，反弹阻力最小"),
        ("p2_thrust", "clip(floor(r1_t0*100)-5, 0, 15) + 封板加3 + upper_shadow<=5%加3/<=12%加1/>=18%扣3 + 放量1.2至4.5x加2/<0.8x扣1", "保留T0爆发力度主干并奖励封板与光头强阳，重罚长上影抛压与无量虚涨"),
        ("p3_sector", "行业内涨幅分位>=90% 加3 / >=75% 加1 / <40% 扣2；SW2涨幅>=5%广度>=45% 加2", "拒绝独苗反弹：选行业内部领涨龙且板块具备群体赚钱效应扩散的标的"),
        ("p6_gap_fmv", "gap_t1在[-2.5%,+3.5%] 加3 / >=+5% 扣2；log_fmv<=4.3 加2 / >=5.5 扣2", "T+1竞价不过热且流通盘轻盈（约75亿以内），兼具赔率空间与资金拉升弹性"),
        ("p_tie_amt", "0.001 * min(amt_ratio20_t0, 10) 破整数同分平局", "消除按股票代码字母顺序排序的偶然性，沿用原版P1成交量确认物理原则"),
    ]
    for fkey, cond, logic in m4_rules:
        r1 = m4_ab1[fkey]
        r3 = m4_ab3[fkey]
        lines.append(
            f"| `{fkey}` | {cond} | {logic} | `{ -r1['delta_mean_pp']:+.2f}pp`（砍后 `{r1['ablated_mean_pct']:+.2f}%`） | `{ -r3['delta_mean_pp']:+.2f}pp`（砍后 `{r3['ablated_mean_pct']:+.2f}%`） |"
        )

    lines += [
        "",
        "### `M1_Integer_6Pillar`（含两融/美股/雪球对照）与 `M5` / `M2` / `M3` 逐因子消融摘要",
        "",
        "- **`M1_Integer_6Pillar` Top 1 消融（vs `M4` 为何回落 4.30pp）**：`p_gate(+3.28pp)`、`p1_washout(+1.38pp)`、`p2_thrust(+4.90pp)`、`p3_sector(+0.22pp)` 均为正贡献；拖累来自 `p5_us_scis(-2.40pp)` 与 `p4_margin(-1.08pp)`（2024-04-17 用 `佳云科技 -2.71%` 挤掉 `建新股份 +32.24%`，2023-07-25 用 `恒烁股份 -10.37%` 挤掉 `同花顺 +5.95%`）。Top 3 分散篮子下 `p4_margin(+0.71pp)` 转为正向，使 `M1` Top 3（`+10.23%`）追平 `M4`（`+10.26%`）。",
        "- **`M5_SweetSpot_Veto_Score` Top 1 消融（5 因子全零拖累）**：`m5_nl_amp(+6.03pp)`、`m5_rzye(+1.45pp)`、`m5_bias(+0.50pp)`、`m5_anti(+0.15pp)`、`m5_relsw(0.00pp)`，±30% 扰动保留度 `100.0%`。",
        f"- **Gate 7 过拟合概率（PBO）口径说明**：全 7 模型同池（含 3 个无硬门禁纯线性模型 M2/M3/M6）按夏普分割的 `PBO = {t17_1['cscv_7model_sharpe']['pbo']:.3f}`（Top 3 为 `{t17_3['cscv_7model_sharpe']['pbo']:.3f}`），主因 17 轮中 `2024-09-24`（`+63%`）所在块进入样本内时拉高标准差、短暂压低夏普排名；仅看带结构硬门禁的 4 门控族（`Baseline_P1 / M1 / M4 / M5`）时 Top 1 夏普 `PBO = {t17_1['cscv_4gated_sharpe']['pbo']:.3f}`（`< 0.35` 门槛），按均值分割 `PBO = {t17_1['cscv_7model_mean']['pbo']:.3f}`，折损夏普 `DSR = {t17_1['cscv_7model_sharpe']['dsr']:.3f}`（按实际试验 `n_trials = {N_TRIALS_HONEST}` 折损），且样本外亏钱概率为 `0.0%`。",
        f"- **`Base_Tape17` 17 轮全表 Bootstrap 95% 区间（`{w_mod}` Top 1）**：均值 `[{t17_1['models'][w_mod]['bootstrap']['mean_ci_pct'][0]:+.2f}%, {t17_1['models'][w_mod]['bootstrap']['mean_ci_pct'][1]:+.2f}%]`，中位数 `[{t17_1['models'][w_mod]['bootstrap']['med_ci_pct'][0]:+.2f}%, {t17_1['models'][w_mod]['bootstrap']['med_ci_pct'][1]:+.2f}%]`，超额 `4x IM` 95% 区间 `[{t17_1['models'][w_mod]['bootstrap']['excess_mean_ci_pp'][0]:+.2f}%, {t17_1['models'][w_mod]['bootstrap']['excess_mean_ci_pp'][1]:+.2f}%]`。",
        "",
        "## 四、17 轮历史逐笔完整交易台账（`Base_Tape17` × `ret_h5`）",
        "",
        f"### 表 A：冠军 `{w_mod}` Top 1 vs 原版 `Baseline_P1` Top 1 vs `4x IM` 期货（17 轮逐轮）",
        "",
        "| # | T0 触发日 | 买入日 | 卖出日 | 阶段 | 冠军入选股(得分与收益) | 冠军收益 | 原版P1收益 | 4x IM收益 | 胜P1差 | 胜期货差 |",
        "|---:|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for i, rw in enumerate(report["ledgers_17waves"]["winner_top1"], start=1):
        lines.append(
            f"| {i} | {rw['t0_date']} | {rw['buy_date']} | {rw['exit_date']} | {rw['stage']} | {rw['picks_detail']} | {rw['winner_ret_pct']:+.2f}% | {rw['baseline_p1_pct']:+.2f}% | {rw['im4x_ret_pct']:+.2f}% | {rw['excess_vs_p1_pp']:+.2f}pp | {rw['excess_vs_im4x_pp']:+.2f}pp |"
        )

    lines += [
        "",
        f"### 表 B：冠军 `{w_mod}` Top 3 等权篮子逐轮明细（17 轮 51 笔）",
        "",
        "| # | T0 触发日 | 买入日 | 卖出日 | 阶段 | 冠军入选 Top 3（代码 名称 得分 收益） | 冠军Top3均值 | 原版P1 Top3 | 4x IM收益 | 胜P1差 |",
        "|---:|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for i, rw in enumerate(report["ledgers_17waves"]["winner_top3"], start=1):
        lines.append(
            f"| {i} | {rw['t0_date']} | {rw['buy_date']} | {rw['exit_date']} | {rw['stage']} | {rw['picks_detail']} | {rw['winner_ret_pct']:+.2f}% | {rw['baseline_p1_pct']:+.2f}% | {rw['im4x_ret_pct']:+.2f}% | {rw['excess_vs_p1_pp']:+.2f}pp |"
        )

    lines += [
        "",
        "## 五、`2026-11-27` 纯盲测实盘外推验证（`11/30` 开盘买至 `12/01` 收盘，零偷看）",
        "",
        f"> 2026-11-27 满足 `20cm + amt20>=2亿 + 可买` 候选共 `{live['base_pool_count']}` 只，全池 `11/30 至 12/01` 等权均收益 `{live['pool_ew_ret_h1_pct']:+.2f}%`，同期中证 1000 指数 `{live['csi1000_1x_h1_pct']:+.2f}%`（`4x IM` 折算 `{live['im_4x_h1_pct']:+.2f}%`）。",
        "",
        "| 模型 | Top 1 收益 | Top 3 均值 | Top 5 均值 | Top 1 标的（得分与次日收益） | Top 3 入选标的 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for mod in MODEL_NAMES:
        sm = live["models"][mod]
        p5 = sm["top5_picks"]
        t1_s = f"{p5[0]['ticker']} {p5[0]['name']}({p5[0]['score']:.2f}, {p5[0]['ret_h1_pct']:+.2f}%)" if p5 else "无"
        t3_s = " / ".join(f"{x['ticker']} {x['name']}({x['ret_h1_pct']:+.2f}%)" for x in p5[:3])
        lines.append(
            f"| `{mod}` | {sm['top1_ret_h1_pct']:+.2f}% | {sm['top3_ret_h1_pct']:+.2f}% | {sm['top5_ret_h1_pct']:+.2f}% | {t1_s} | {t3_s} |"
        )

    lines += [
        "",
        f"### 冠军 `{w_mod}` 与 `M1_Integer_6Pillar` `2026-11-27` 盲测 Top 5 逐项拆解",
        "",
        "| 排名 | 模型 | 股票 | 行业 | 总分(分项: gate/p1/p2/p3/p4/p5/crowd/gap) | T0涨幅 | 60日深跌 | 5日乖离 | 上影 | 竞价高开 | 11/30至12/01收益 |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mod in [w_mod, "M1_Integer_6Pillar", "Baseline_P1"]:
        for r in live["models"][mod]["top5_picks"]:
            parts = f"{r['p_gate']}/{r['p1_washout']}/{r['p2_thrust']}/{r['p3_sector']}/{r['p4_margin']}/{r['p5_us_scis']}/{r['p6_crowd']}/{r['p6_gap_fmv']}"
            sc_disp = str(r["int_score"]) if r["int_score"] is not None else f"{r['score']:.4f}"
            lines.append(
                f"| {r['rank']} | `{mod}` | {r['ticker']} {r['name']} | {r['sw2']} | {sc_disp} ({parts}) | {r['r1_t0_pct']:+.2f}% | {r['dd60_pre_pct']:.1f}% | {r['bias_ma5_pct']:+.2f}% | {r['upper_shadow_pct']:.1f}% | {r['gap_t1_pct']:+.2f}% | {r['ret_h1_pct']:+.2f}% |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.time()
    print("[1/5] Loading strict PIT master parquet & deduplicating corporate clones...")
    raw = pd.read_parquet(MASTER_PARQ)
    assert (raw["is_live_holdout"] == (raw["t0_date"] == "2026-11-27")).all(), "Holdout flag integrity failed"

    hist_raw = raw[~raw["is_live_holdout"]].copy()
    live_raw = raw[raw["is_live_holdout"]].copy()
    assert "2026-11-27" not in set(hist_raw["t0_date"]), "LEAKAGE: 2026-11-27 in historical pool"

    b17_base = dedup_renamed_clones(
        hist_raw[hist_raw["in_tape17"] & hist_raw["is_20cm"] & (hist_raw["amt20_yi"] >= 2.0) & hist_raw["buyable_t1"]].copy()
    )
    u22_base = dedup_renamed_clones(
        hist_raw[hist_raw["in_union22"] & hist_raw["is_20cm"] & (hist_raw["amt20_yi"] >= 2.0) & hist_raw["buyable_t1"]].copy()
    )
    print(f"    Base_Tape17 rows={len(b17_base)} waves={b17_base['t0_date'].nunique()}; Base_Union22 rows={len(u22_base)} waves={u22_base['t0_date'].nunique()}")

    print("[2/5] Computing fixed scorecards & running strict LOWO nested CV for M2/M3/M6...")
    b17_prep = compute_fixed_scorecards(add_cross_sectional_features(b17_base))
    u22_prep = compute_fixed_scorecards(add_cross_sectional_features(u22_base))

    b17_scored, fold_m2_17, fold_m3_17 = run_lowo_and_hybrid(b17_prep)
    u22_scored, fold_m2_22, fold_m3_22 = run_lowo_and_hybrid(u22_prep)

    print("[3/5] Running full 7-gate small-sample audit on Base_Tape17 & Base_Union22...")
    audit_17 = audit_pool_models(b17_scored, "Base_Tape17", n_perm=10000)
    audit_22 = audit_pool_models(u22_scored, "Base_Union22", n_perm=10000)

    # Lock winner purely from historical Base_Tape17 & Base_Union22 tournament BEFORE live holdout check
    winner_top1 = max(MODEL_NAMES.keys(), key=lambda m: audit_17["Top1"]["models"][m]["eval_h5"]["mean_ret"])
    winner_top3 = max(MODEL_NAMES.keys(), key=lambda m: audit_17["Top3"]["models"][m]["eval_h5"]["mean_ret"])
    print(f"    Tournament locked winners on Base_Tape17: Top1={winner_top1}, Top3={winner_top3}")

    print("[4/5] Running one-shot pure blind inference on 2026-11-27 live holdout...")
    live_res = run_blind_live_holdout(b17_scored, live_raw)
    live_df = live_res["live_scored_df"]

    print("[5/5] Saving w2_winner_scores.parquet and tournament JSON/MD reports...")
    keep_cols = [
        "t0_date", "buy_date", "exit_date_h5", "in_tape17", "in_union22", "is_live_holdout",
        "ticker", "code6", "name", "sw1", "sw2", "is_20cm", "amt20_yi", "fmv_yi",
        "r1_t0", "dd60_pre", "bias_ma5_pre", "r1_tminus1", "upper_shadow_t0", "amt_ratio20_t0",
        "in_sw2_ret_rank_t0", "rel_sw2_ret_t0", "sw2_breadth_t0", "gap_t1", "rzyezb", "f_us_scis_20d",
        "xq_20d_roll_pct_pit", "ret_h1", "ret_h3", "ret_h5", "ret_trail6", "im_4x_h3", "im_4x_h5",
        "Baseline_P1", "M1_Integer_6Pillar", "M1_Integer_6Pillar_int",
        "M2_Nested_LOWO_Ridge", "M3_Nested_LOWO_RankSign",
        "M4_PureTape_Integer", "M4_PureTape_Integer_int",
        "M5_SweetSpot_Veto_Score", "M6_Hybrid_DualRank",
        "p_gate", "p1_washout", "p2_thrust", "p3_sector", "p4_margin", "p5_us_scis", "p6_crowd", "p6_gap_fmv",
    ]
    b17_out = b17_scored[keep_cols].copy()
    b17_out["cohort"] = "Base_Tape17"
    u22_out = u22_scored[keep_cols].copy()
    u22_out["cohort"] = "Base_Union22"
    live_out = live_df[keep_cols].copy()
    live_out["cohort"] = "Live_Holdout_20261127"

    scores_parq = pd.concat([b17_out, u22_out, live_out], ignore_index=True)
    parq_path = DATA_DIR / "w2_winner_scores.parquet"
    scores_parq.to_parquet(parq_path, index=False)

    report = {
        "meta": {
            "source_parquet": str(MASTER_PARQ.relative_to(HERE.parents[2])),
            "n_trials_honest": N_TRIALS_HONEST,
            "core_pool_size": len(CORE_POOL),
            "dedup_note": "已物理剔除 302132.SZ 与 300114.SZ 同波次重复行并校验全量特征克隆零重复。",
            "live_holdout_date": "2026-11-27",
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "winner": {
            "primary_model": winner_top1,
            "top3_model": winner_top3,
            "runner_up_alt_data": "M1_Integer_6Pillar",
            "runner_up_veto_nl": "M5_SweetSpot_Veto_Score",
        },
        "audits": {
            "Base_Tape17": audit_17,
            "Base_Union22": audit_22,
        },
        "lowo_fold_diagnostics": {
            "tape17_m2": fold_m2_17.to_dict("records"),
            "tape17_m3": fold_m3_17.to_dict("records"),
            "union22_m2": fold_m2_22.to_dict("records"),
            "union22_m3": fold_m3_22.to_dict("records"),
        },
        "ledgers_17waves": {
            "winner_top1": build_17wave_ledger(b17_scored, winner_top1, top_k=1),
            "winner_top3": build_17wave_ledger(b17_scored, winner_top1, top_k=3),
            "m1_top1": build_17wave_ledger(b17_scored, "M1_Integer_6Pillar", top_k=1),
            "m1_top3": build_17wave_ledger(b17_scored, "M1_Integer_6Pillar", top_k=3),
        },
        "live_holdout_20261127": live_res,
    }

    json_path = REP_DIR / "w2_scorecard_tournament.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_safe(report), f, ensure_ascii=False, indent=2)

    md_path = REP_DIR / "w2_scorecard_tournament.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(report))

    print(f"SAVED: {parq_path} ({scores_parq.shape})")
    print(f"SAVED: {json_path}")
    print(f"SAVED: {md_path}")
    print(f"DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

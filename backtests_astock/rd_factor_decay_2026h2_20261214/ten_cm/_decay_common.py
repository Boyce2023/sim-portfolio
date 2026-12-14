#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_decay_common.py — Shared constants, windows, D15 & Dimension A/B metrics for 10cm factor decay audit."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SYS_PATHS = [
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit",
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track1_10cm_ladder",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine",
    SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207",
    SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204",
    SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
    SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204",
    SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209",
    SIM / "backtests_astock/rd_high_dragon_playbooks_20261209",
    SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209",
    SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave1b_kol_regime_structure",
    SIM / "scripts",
]
for _p in SYS_PATHS:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Forced 4 windows + 2 sensitivity windows (effective data cutoff: 2026-12-03 in frozen 5Y PIT pool)
WINDOWS = [
    ("P1_Old", "2021-01-04", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_1Y", "2025-12-14", "2026-12-03"),
    ("P3_26YTD", "2026-01-01", "2026-12-03"),
    ("P4_Recent", "2026-07-01", "2026-12-03"),
    ("P4_Aug", "2026-08-01", "2026-12-03"),
    ("P0_5Y", "2021-11-16", "2026-12-03"),
]


def attach_w1_a18(df: pd.DataFrame, dt_col: str, sd_col: str | None, c6_col: str,
                  prev_all: dict[str, str], zd_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly PIT A1..A4<=18.0 flags onto any candidate dataframe."""
    import _fm_pit_audit as pa
    import _wave1c_lib as wlib

    zdjk_fn = pa.make_strict_zdjk_checker(zd_df)
    dts = df[dt_col].astype(str).str[:10].tolist()
    c6s = df[c6_col].astype(str).str.zfill(6).tolist()
    if sd_col and sd_col in df.columns:
        sds = [str(s)[:10] if (pd.notna(s) and str(s)[:4].isdigit()) else prev_all.get(d, "") for s, d in zip(df[sd_col], dts)]
    else:
        sds = [prev_all.get(d, "") for d in dts]
    pairs = sorted({(sd, c6) for sd, c6 in zip(sds, c6s) if sd})
    abn_df = wlib.compute_pit_abn_for_pairs(pairs)
    abn_map = {(str(r.sig_date)[:10], str(r.code6).zfill(6)): r for r in abn_df.itertuples(index=False)}
    out = df.copy()
    sp10, sp30, rl10, zd_a, w1_a = [], [], [], [], []
    for bd, sd, c6 in zip(dts, sds, c6s):
        ar = abn_map.get((sd, c6))
        s10 = float(ar.space_10d100_t1) if (ar is not None and pd.notna(ar.space_10d100_t1)) else 100.0
        s30 = float(ar.space_30d200_t1) if (ar is not None and pd.notna(ar.space_30d200_t1)) else 200.0
        rl = int(ar.reg_letter_10d) if (ar is not None and pd.notna(ar.reg_letter_10d)) else 0
        zd = bool(zdjk_fn(sd, bd, c6)) if sd else False
        w1 = zd or (rl > 0) or (s10 <= 0.0) or (s30 <= 18.0)
        sp10.append(s10); sp30.append(s30); rl10.append(rl); zd_a.append(zd); w1_a.append(w1)
    out["space_10d100_t1"] = sp10
    out["space_30d200_t1"] = sp30
    out["reg_letter_10d"] = rl10
    out["zdjk_active"] = zd_a
    out["w1_veto_a18"] = w1_a
    return out


def build_c300_array(cal: list[str], hs300_map: dict[str, float]) -> np.ndarray:
    """Compute daily HS300 return array aligned to cal."""
    c300 = np.zeros(len(cal), dtype=np.float64)
    for i in range(1, len(cal)):
        p0, p1 = hs300_map.get(cal[i - 1], 0.0), hs300_map.get(cal[i], 0.0)
        if p0 > 0 and p1 > 0:
            c300[i] = p1 / p0 - 1.0
    return c300


def eval_windows_from_daily(tdf: pd.DataFrame, dr80: np.ndarray, cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    """Compute D15 metrics across all 7 windows (P1..P4 + P3_26YTD + P4_Aug + P0_5Y)."""
    cal_arr = np.array(cal, dtype="<U10")
    out: dict[str, Any] = {}
    for ep, lo, hi in WINDOWS:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s80, c3 = dr80[m], c300[m]
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        c3_nav = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        cv = np.cumprod(1.0 + s80) if len(s80) else np.array([1.0])
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd80 = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0

        st = tdf[(tdf["dt"] >= lo) & (tdf["dt"] <= hi)] if not tdf.empty else tdf
        r80 = st["net_ret_080"].to_numpy(float) if not st.empty else np.array([], dtype=float)
        r80 = r80[np.isfinite(r80)]
        w, l = r80[r80 > 0], r80[r80 <= 0]
        plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else (9.99 if len(w) else 0.0)
        dew = float(st.groupby("dt")["net_ret_080"].mean().mean() * 100.0) if not st.empty else 0.0
        sr = np.sort(r80)
        st1_nav = float(nav80 / (1.0 + sr[-1])) if (len(sr) > 0 and sr[-1] > 0) else nav80
        st1_tr = float(np.prod(1.0 + sr[:-1])) if len(sr) > 1 else 1.0
        out[ep] = {
            "n": int(len(r80)),
            "wr80": round(float(np.mean(r80 > 0) * 100.0), 2) if len(r80) else 0.0,
            "avg80": round(float(np.mean(r80) * 100.0), 2) if len(r80) else 0.0,
            "dew_avg80": round(dew, 2),
            "bl7": round(float(np.mean(r80 <= -0.07) * 100.0), 2) if len(r80) else 0.0,
            "plr80": round(plr, 2),
            "nav80": round(nav80, 4),
            "c300": round(c3_nav, 4),
            "geo_ex300_x": round(nav80 / max(c3_nav, 1e-8), 4),
            "ex300_pp": round((nav80 - c3_nav) * 100.0, 2),
            "mdd80": round(mdd80, 2),
            "stripTop1_nav80": round(st1_nav, 4),
            "stripTop1_tr80": round(st1_tr, 4),
        }
    return out


def welch_t_stat(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Welch t-statistic (mean(a) - mean(b)) / se."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return 0.0
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se = float(np.sqrt(va / len(a) + vb / len(b)))
    return float((np.mean(a) - np.mean(b)) / se) if se > 1e-12 else 0.0


def dim_a_group_stats(df: pd.DataFrame, good_mask: np.ndarray, bad_mask: np.ndarray,
                      dt_col: str = "dt", ret_col: str = "net_ret_080") -> dict[str, Any]:
    """Compute Dimension A mother-pool daily-equal-weight spread, WR diff, N, and t-stat (good - bad)."""
    out: dict[str, Any] = {}
    dts = df[dt_col].astype(str).str[:10]
    rets = df[ret_col].to_numpy(float)
    valid = np.isfinite(rets)
    for ep, lo, hi in WINDOWS:
        w = (dts >= lo) & (dts <= hi) & valid
        mg = w & good_mask
        mb = w & bad_mask
        ng, nb = int(mg.sum()), int(mb.sum())
        if ng == 0 or nb == 0:
            out[ep] = {"n_good": ng, "n_bad": nb, "dew_good": None, "dew_bad": None,
                       "dew_spread_pp": None, "wr_diff_pp": None, "t_stat": None, "avg_spread_pp": None}
            continue
        dg = df.loc[mg].groupby(dts[mg])[ret_col].mean()
        db = df.loc[mb].groupby(dts[mb])[ret_col].mean()
        dew_g = float(dg.mean() * 100.0)
        dew_b = float(db.mean() * 100.0)
        rg, rb = rets[mg], rets[mb]
        wr_g = float(np.mean(rg > 0) * 100.0)
        wr_b = float(np.mean(rb > 0) * 100.0)
        out[ep] = {
            "n_good": ng, "n_bad": nb,
            "dew_good": round(dew_g, 2), "dew_bad": round(dew_b, 2),
            "dew_spread_pp": round(dew_g - dew_b, 2),
            "avg_spread_pp": round(float((np.mean(rg) - np.mean(rb)) * 100.0), 2),
            "wr_diff_pp": round(wr_g - wr_b, 2),
            "t_stat": round(welch_t_stat(rg, rb), 2),
        }
    return out

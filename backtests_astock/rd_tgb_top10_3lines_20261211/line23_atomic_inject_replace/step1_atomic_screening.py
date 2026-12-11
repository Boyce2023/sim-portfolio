#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_atomic_screening.py — Stage 1: Full atomic PIT factor screening across Layer A (passed) & Layer B (boundary)."""
from __future__ import annotations

import pickle
import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _atomic_common import CACHE_DIR, OUT_DIR, SPLITS_A, SPLITS_B, calc_trade_stats

# Factor bucket definitions: (factor_col, [(bucket_label, lo, hi, inc_lo, inc_hi), ...])
FACTOR_SPECS: list[tuple[str, list[tuple[str, float, float, bool, bool]]]] = [
    ("t1_fund_cnt_strict_pit", [("0", -1e9, 0.5, True, False), ("1-4", 0.5, 4.5, True, False), (">=5", 4.5, 1e9, True, True)]),
    ("t1_top50_pm_curr_yr_cnt", [("0", -1e9, 0.5, True, False), (">=1", 0.5, 1e9, True, True)]),
    ("t1_margin_elig", [("no(0)", -1e9, 0.5, True, False), ("yes(1)", 0.5, 1e9, True, True)]),
    ("t1_rz_amt_share", [("<0.05", -1e9, 0.05, True, False), ("0.05-0.10", 0.05, 0.10, True, False), (">=0.10", 0.10, 1e9, True, True)]),
    ("t1_amt_yi", [("<5", -1e9, 5.0, True, False), ("5-12", 5.0, 12.0, True, False), (">=12", 12.0, 1e9, True, True)]),
    ("t1_amt_ratio20", [("<1.0", -1e9, 1.0, True, False), ("1.0-2.0", 1.0, 2.0, True, False), (">=2.0", 2.0, 1e9, True, True)]),
    ("t1_amt_rk_pct", [("<85", -1e9, 85.0, True, False), ("85-95", 85.0, 95.0, True, False), (">=95", 95.0, 1e9, True, True)]),
    ("t1_turn_pct", [("<8", -1e9, 8.0, True, False), ("8-18", 8.0, 18.0, True, False), (">=18", 18.0, 1e9, True, True)]),
    ("t1_turn_20d_mean", [("<4", -1e9, 4.0, True, False), ("4-10", 4.0, 10.0, True, False), (">=10", 10.0, 1e9, True, True)]),
    ("t1_turn_ratio20", [("<1.5", -1e9, 1.5, True, False), ("1.5-3.0", 1.5, 3.0, True, False), (">=3.0", 3.0, 1e9, True, True)]),
    ("t1_ret_5d", [("<0.05", -1e9, 0.05, True, False), ("0.05-0.25", 0.05, 0.25, True, False), (">=0.25", 0.25, 1e9, True, True)]),
    ("t1_ret_20d", [("<0.10", -1e9, 0.10, True, False), ("0.10-0.40", 0.10, 0.40, True, False), (">=0.40", 0.40, 1e9, True, True)]),
    ("t1_dd_from_20d_high", [("<-0.12", -1e9, -0.12, True, False), ("-0.12_to_-0.02", -0.12, -0.02, True, False), (">=-0.02", -0.02, 1e9, True, True)]),
    ("t1_dist_ma5", [("<0.03", -1e9, 0.03, True, False), ("0.03-0.12", 0.03, 0.12, True, False), (">=0.12", 0.12, 1e9, True, True)]),
    ("t1_dist_ma20", [("<0.05", -1e9, 0.05, True, False), ("0.05-0.25", 0.05, 0.25, True, False), (">=0.25", 0.25, 1e9, True, True)]),
    ("t1_dist_ma60", [("<0.10", -1e9, 0.10, True, False), ("0.10-0.35", 0.10, 0.35, True, False), (">=0.35", 0.35, 1e9, True, True)]),
    ("t1_zt_cnt_20d", [("0", -1e9, 0.5, True, False), ("1-2", 0.5, 2.5, True, False), (">=3", 2.5, 1e9, True, True)]),
    ("t1_zt_cnt_60d", [("0-1", -1e9, 1.5, True, False), ("2-3", 1.5, 3.5, True, False), (">=4", 3.5, 1e9, True, True)]),
    ("t1_lhb_inst_net_yi", [("<0", -1e9, -1e-6, True, False), ("0", -1e-6, 1e-6, True, True), (">0", 1e-6, 1e9, False, True)]),
    ("t1_lhb_5d_inst_yi", [("<0", -1e9, -1e-6, True, False), ("0", -1e-6, 1e-6, True, True), (">0", 1e-6, 1e9, False, True)]),
    ("t1_lhb_youzi_net_yi", [("<0", -1e9, -1e-6, True, False), ("0", -1e-6, 1e-6, True, True), (">0", 1e-6, 1e9, False, True)]),
    ("t1_lhb_lasa_buy_pct", [("0", -1e9, 1e-6, True, True), ("(0,15)", 1e-6, 15.0, False, False), (">=15", 15.0, 1e9, True, True)]),
    ("t1_real_free_mcap_yi", [("<25", -1e9, 25.0, True, False), ("25-60", 25.0, 60.0, True, False), (">=60", 60.0, 1e9, True, True)]),
    ("t1_lock_top10_pct", [("<30", -1e9, 30.0, True, False), ("30-50", 30.0, 50.0, True, False), (">=50", 50.0, 1e9, True, True)]),
    ("t1_listed_days", [("<=250", -1e9, 250.5, True, True), ("251-1000", 250.5, 1000.5, False, True), (">1000", 1000.5, 1e9, False, True)]),
    ("t1_adv_pct", [("<35", -1e9, 35.0, True, False), ("35-55", 35.0, 55.0, True, False), (">=55", 55.0, 1e9, True, True)]),
    ("t1_adv_3d_ma", [("<38", -1e9, 38.0, True, False), ("38-55", 38.0, 55.0, True, False), (">=55", 55.0, 1e9, True, True)]),
    ("t1_mkt_amt_ratio_20d", [("<0.90", -1e9, 0.90, True, False), ("0.90-1.15", 0.90, 1.15, True, False), (">=1.15", 1.15, 1e9, True, True)]),
    ("t1_t2_rk_s4", [("top10", 0.5, 10.5, True, True), ("11-30", 10.5, 30.5, False, True), (">30", 30.5, 1e9, False, True)]),
    ("t1_t2_s4", [("<0", -1e9, 0.0, True, False), ("0-1.5", 0.0, 1.5, True, False), (">=1.5", 1.5, 1e9, True, True)]),
    ("t1_t2_s2", [("<0", -1e9, 0.0, True, False), ("0-1.5", 0.0, 1.5, True, False), (">=1.5", 1.5, 1e9, True, True)]),
    ("t1_tox_90d", [("clean(0)", -1e9, 0.5, True, False), ("tox(1)", 0.5, 1e9, True, True)]),
    ("t1_reg_risk_10d", [("clean(0)", -1e9, 0.5, True, False), ("risk>=1", 0.5, 1e9, True, True)]),
]


def _mask_bin(vals: np.ndarray, lo: float, hi: float, ilo: bool, ihi: bool) -> np.ndarray:
    ok = np.isfinite(vals)
    ok &= (vals >= lo) if ilo else (vals > lo)
    ok &= (vals <= hi) if ihi else (vals < hi)
    return ok


def _eval_bucket_table(df: pd.DataFrame, layer: str, leg: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if df.empty or len(df) < 10:
        return rows
    dts = df["buy_date"].astype(str).str[:10].to_numpy()
    r80 = df["net_ret_080"].to_numpy(float)
    for fcol, bins in FACTOR_SPECS:
        if fcol not in df.columns:
            continue
        vals = pd.to_numeric(df[fcol], errors="coerce").to_numpy(float)
        if np.isfinite(vals).sum() < 10:
            continue
        for b_lbl, lo, hi, ilo, ihi in bins:
            mb = _mask_bin(vals, lo, hi, ilo, ihi)
            rec: dict[str, Any] = {"layer": layer, "leg": leg, "factor": fcol, "bucket": b_lbl}
            st_all = calc_trade_stats(r80[mb], b_lbl)
            rec.update({f"ALL_{k}": st_all[k] for k in ("n", "wr%", "mean%", "med%", "bl7%", "plr", "mean120%")})
            for ep, elo, ehi in SPLITS_A + SPLITS_B[:2]:
                me = mb & (dts >= elo) & (dts <= ehi)
                st = calc_trade_stats(r80[me], b_lbl)
                rec[f"{ep}_n"] = st["n"]
                rec[f"{ep}_wr%"] = st["wr%"]
                rec[f"{ep}_mean%"] = st["mean%"]
                rec[f"{ep}_bl7%"] = st["bl7%"]
            rows.append(rec)
    return rows


def _eval_summary_matrix(df: pd.DataFrame, layer: str, leg: str) -> list[dict[str, Any]]:
    """Compute Spearman rank corr + top-vs-bottom bucket spread + IS/VAL directional consistency."""
    rows: list[dict[str, Any]] = []
    if df.empty or len(df) < 15:
        return rows
    dts = df["buy_date"].astype(str).str[:10].to_numpy()
    r80 = df["net_ret_080"].to_numpy(float)
    m_is = (dts >= "2021-01-04") & (dts <= "2023-12-31")
    m_val = (dts >= "2024-01-01") & (dts <= "2025-12-31")
    m_oos = (dts >= "2026-01-01") & (dts <= "2026-12-03")
    m_2124 = (dts >= "2021-01-04") & (dts <= "2024-12-31")
    m_25 = (dts >= "2025-01-01") & (dts <= "2025-12-31")

    for fcol, bins in FACTOR_SPECS:
        if fcol not in df.columns:
            continue
        vals = pd.to_numeric(df[fcol], errors="coerce").to_numpy(float)
        fin = np.isfinite(vals) & np.isfinite(r80)
        if fin.sum() < 15 or np.nanstd(vals[fin]) < 1e-12:
            continue

        def _sp(msk: np.ndarray) -> float:
            mk = fin & msk
            if mk.sum() < 8 or np.std(vals[mk]) < 1e-12:
                return np.nan
            return round(float(pd.Series(vals[mk]).corr(pd.Series(r80[mk]), method="spearman")), 4)

        b_lo, b_hi = bins[0], bins[-1]
        mlo = _mask_bin(vals, b_lo[1], b_lo[2], b_lo[3], b_lo[4])
        mhi = _mask_bin(vals, b_hi[1], b_hi[2], b_hi[3], b_hi[4])

        def _spread(msk: np.ndarray) -> tuple[float, int, int]:
            v_hi = r80[mhi & msk & np.isfinite(r80)]
            v_lo = r80[mlo & msk & np.isfinite(r80)]
            if len(v_hi) < 3 or len(v_lo) < 3:
                return np.nan, int(len(v_hi)), int(len(v_lo))
            return round(float((v_hi.mean() - v_lo.mean()) * 100.0), 2), int(len(v_hi)), int(len(v_lo))

        sp_all, n_hi, n_lo = _spread(np.ones(len(df), dtype=bool))
        sp_is, nh_is, nl_is = _spread(m_is)
        sp_val, nh_val, nl_val = _spread(m_val)
        sp_oos, nh_oos, nl_oos = _spread(m_oos)
        sp_2124, _, _ = _spread(m_2124)
        sp_25, _, _ = _spread(m_25)
        rho_is, rho_val, rho_oos = _sp(m_is), _sp(m_val), _sp(m_oos)
        is_val_dir = (
            "POS_PASS" if (np.isfinite(sp_is) and np.isfinite(sp_val) and sp_is > 0.5 and sp_val > 0.5)
            else ("NEG_PASS" if (np.isfinite(sp_is) and np.isfinite(sp_val) and sp_is < -0.5 and sp_val < -0.5) else "MIXED_OR_FLAT")
        )
        rows.append({
            "layer": layer, "leg": leg, "factor": fcol, "n_fin": int(fin.sum()),
            "hi_bin": b_hi[0], "lo_bin": b_lo[0], "n_hi": n_hi, "n_lo": n_lo,
            "rho_all": _sp(np.ones(len(df), dtype=bool)), "rho_is": rho_is, "rho_val": rho_val, "rho_oos": rho_oos,
            "spread_all_pp": sp_all, "spread_is_pp": sp_is, "spread_val_pp": sp_val, "spread_oos_pp": sp_oos,
            "spread_2124_pp": sp_2124, "spread_25_pp": sp_25,
            "is_val_consistency": is_val_dir,
        })
    return rows


def _eval_sameday_rerank(df: pd.DataFrame, leg: str) -> list[dict[str, Any]]:
    """Test if ranking same-day >=2 passing candidates by atomic factor beats baseline score."""
    rows: list[dict[str, Any]] = []
    if df.empty or "gap" not in df.columns:
        return rows
    p = df[(df["gap"] >= 0.0) & df["net_ret_080"].notna()].copy()
    vc = p["buy_date"].value_counts()
    multi_dts = set(vc[vc >= 2].index)
    sub = p[p["buy_date"].isin(multi_dts)].copy()
    if len(multi_dts) < 5:
        return rows
    base_pick = sub.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).drop_duplicates("buy_date", keep="first")
    b_mean = float(base_pick["net_ret_080"].mean() * 100.0)
    b_wr = float((base_pick["net_ret_080"] > 0).mean() * 100.0)
    for fcol, _ in FACTOR_SPECS:
        if fcol not in sub.columns:
            continue
        for asc, dir_lbl in [(False, "HI"), (True, "LO")]:
            s_pick = sub.sort_values(["buy_date", fcol, "score", "code6"], ascending=[True, asc, False, True], na_position="last").drop_duplicates("buy_date", keep="first")
            diff_n = int((s_pick["code6"].to_numpy() != base_pick["code6"].to_numpy()).sum())
            if diff_n < 3:
                continue
            m_ret = float(s_pick["net_ret_080"].mean() * 100.0)
            m_wr = float((s_pick["net_ret_080"] > 0).mean() * 100.0)
            dts = s_pick["buy_date"].astype(str).to_numpy()
            b_r = base_pick["net_ret_080"].to_numpy(float)
            s_r = s_pick["net_ret_080"].to_numpy(float)
            d_is = float((s_r[(dts <= "2023-12-31")].mean() - b_r[(dts <= "2023-12-31")].mean()) * 100.0) if (dts <= "2023-12-31").any() else np.nan
            d_val = float((s_r[(dts >= "2024-01-01") & (dts <= "2025-12-31")].mean() - b_r[(dts >= "2024-01-01") & (dts <= "2025-12-31")].mean()) * 100.0) if ((dts >= "2024-01-01") & (dts <= "2025-12-31")).any() else np.nan
            d_oos = float((s_r[(dts >= "2026-01-01")].mean() - b_r[(dts >= "2026-01-01")].mean()) * 100.0) if (dts >= "2026-01-01").any() else np.nan
            rows.append({
                "leg": leg, "factor": fcol, "dir": dir_lbl, "multi_days": len(multi_dts), "changed_days": diff_n,
                "base_wr%": round(b_wr, 1), "base_mean%": round(b_mean, 2),
                "new_wr%": round(m_wr, 1), "new_mean%": round(m_ret, 2),
                "delta_all_pp": round(m_ret - b_mean, 2), "delta_is_pp": round(d_is, 2) if np.isfinite(d_is) else np.nan,
                "delta_val_pp": round(d_val, 2) if np.isfinite(d_val) else np.nan, "delta_oos_pp": round(d_oos, 2) if np.isfinite(d_oos) else np.nan,
            })
    return rows


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(CACHE_DIR / "_atomic_pools_cache.pkl", "rb"))
    s45_passed = pkg["s45_passed"]
    s45_exec = pkg["s45_exec"]
    leg_pools = pkg["leg_pools"]

    b_rows, m_rows, r_rows = [], [], []
    # Layer A: Passed S4.5 all + exec + per-leg
    b_rows.extend(_eval_bucket_table(s45_passed, "LayerA_PassedAll", "ALL_1051"))
    m_rows.extend(_eval_summary_matrix(s45_passed, "LayerA_PassedAll", "ALL_1051"))
    b_rows.extend(_eval_bucket_table(s45_exec, "LayerA_ExecJoint", "EXEC_326"))
    m_rows.extend(_eval_summary_matrix(s45_exec, "LayerA_ExecJoint", "EXEC_326"))
    for sid, sub in s45_passed.groupby("sid"):
        if len(sub) >= 15:
            b_rows.extend(_eval_bucket_table(sub, "LayerA_PassedLeg", str(sid)))
            m_rows.extend(_eval_summary_matrix(sub, "LayerA_PassedLeg", str(sid)))

    # Layer B: Near-threshold boundary pools & all-eligible pools per leg
    for leg, df in leg_pools.items():
        w = 25.0 if leg == "s_1to2" else 15.0
        df_near_lo = df[df["gap"].between(-w, -1e-6)].copy()
        df_near_hi = df[df["gap"].between(0.0, w)].copy()
        df_band = df[df["gap"].between(-w, w)].copy()
        df_elig = df[df["gap"] >= -w].copy()
        for tag, sub in [("LayerB_NearBelow", df_near_lo), ("LayerB_NearAbove", df_near_hi), ("LayerB_Band", df_band), ("LayerB_EligAll", df_elig)]:
            b_rows.extend(_eval_bucket_table(sub, tag, leg))
            m_rows.extend(_eval_summary_matrix(sub, tag, leg))
        r_rows.extend(_eval_sameday_rerank(df, leg))

    df_b = pd.DataFrame(b_rows)
    df_m = pd.DataFrame(m_rows)
    df_r = pd.DataFrame(r_rows)
    df_b.to_csv(OUT_DIR / "stage1_layerAB_buckets.csv", index=False)
    df_m.to_csv(OUT_DIR / "stage1_factor_leg_matrix.csv", index=False)
    df_r.to_csv(OUT_DIR / "stage1_sameday_rerank.csv", index=False)

    print(f"[Step 1 DONE in {time.time()-t0:.1f}s] buckets={len(df_b)}, matrix={len(df_m)}, rerank={len(df_r)}")
    cons = df_m[df_m["is_val_consistency"] != "MIXED_OR_FLAT"].sort_values(["layer", "leg", "spread_val_pp"], ascending=[True, True, False])
    print("=== IS+VAL CONSISTENT SIGNALS (top 35) ===")
    print(cons[["layer", "leg", "factor", "n_fin", "spread_is_pp", "spread_val_pp", "spread_oos_pp", "rho_is", "rho_val", "rho_oos", "is_val_consistency"]].head(35).to_string(index=False))
    if not df_r.empty:
        r_cons = df_r[(df_r["delta_is_pp"] > 0) & (df_r["delta_val_pp"] > 0)].sort_values("delta_all_pp", ascending=False)
        print("=== SAMEDAY RERANK IS+VAL POS ===")
        print(r_cons.head(20).to_string(index=False))


if __name__ == "__main__":
    main()

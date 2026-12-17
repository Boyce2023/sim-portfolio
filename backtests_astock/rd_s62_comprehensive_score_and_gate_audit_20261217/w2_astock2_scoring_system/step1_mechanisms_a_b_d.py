#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_mechanisms_a_b_d.py — Test Mechanisms A (near-threshold), B (same-strat rerank), D (pos vs neg)."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _w2_common import (  # noqa: E402
    CACHE_DIR, OUT_DIR, STRAT_SCALE, TIME_WINDOWS, bh_fdr, calc_metrics_with_ctrl,
)

SIGNALS = [
    "ai_r1", "ai_top2", "ai_top3",
    "ai_r1_tech", "ai_top2_tech", "ai_top3_tech", "ai_top3_nontech",
    "ai_r1_no_r2r1", "ai_top2_no_r2r1", "ai_top3_no_r2r1",
    "ai_r1_no_r2r1_tech", "ai_top2_no_r2r1_tech",
    "d1_first_top2", "consec_r1_2d", "consec_top2_2d", "R2_to_R1", "ai_avoid",
]

BONUS_TIERS = [
    ("T_plus3_pct", 3.0),   # 100pt:+3, 300pt:+9, 70pt:+2.1
    ("T_plus5_pct", 5.0),   # 100pt:+5, 300pt:+15, 70pt:+3.5
    ("T_plus8_pct", 8.0),   # 100pt:+8, 300pt:+24, 70pt:+5.6
    ("T_plus10_pct", 10.0), # 100pt:+10, 300pt:+30, 70pt:+7.0
]


def _near_mask(df: pd.DataFrame) -> pd.Series:
    lo = np.where(df["sid"] == "s_1to2", -35.0, -25.0)
    return (df["margin"] < 0.0) & (df["margin"] >= lo)


def run_mech_a_signal_scan(pool: pd.DataFrame) -> pd.DataFrame:
    """Scan all resonance signals in near-threshold pool vs in_l3_nonhit across IS/OOS/2026H2."""
    near = pool.loc[_near_mask(pool)].copy()
    rows: list[dict[str, Any]] = []
    scopes = [("ALL_8STRATS", near)] + [(sid, near[near["sid"] == sid]) for sid in sorted(near["sid"].unique())]
    for scope, df_s in scopes:
        for wn, lo, hi in TIME_WINDOWS:
            dw = df_s[(df_s["sig_date"] >= lo) & (df_s["sig_date"] <= hi)]
            # Baseline & L3 baselines
            m_all = calc_metrics_with_ctrl(dw, None)
            rows.append({"scope": scope, "window": wn, "signal": "_NEAR_BASE", **m_all})
            m_inl3 = calc_metrics_with_ctrl(dw[dw["in_l3"]], dw[~dw["in_l3"]])
            rows.append({"scope": scope, "window": wn, "signal": "_IN_L3_ALL", **m_inl3})
            m_notl3 = calc_metrics_with_ctrl(dw[~dw["in_l3"]], dw[dw["in_l3"]])
            rows.append({"scope": scope, "window": wn, "signal": "_NOT_IN_L3", **m_notl3})
            for sig in SIGNALS:
                hit = dw[dw[sig].fillna(False)]
                ctrl = dw[dw["in_l3"] & (~dw[sig].fillna(False))]
                met = calc_metrics_with_ctrl(hit, ctrl)
                rows.append({
                    "scope": scope, "window": wn, "signal": sig,
                    "ctrl_N": len(ctrl), "ctrl_mean_80": calc_metrics_with_ctrl(ctrl, None)["mean_80"],
                    **met,
                })
    out = pd.DataFrame(rows)
    # Apply BH-FDR across signal tests within ALL_8STRATS ALL_2Y & OOS_2026
    for wn in ("ALL_2Y", "IS_2025", "OOS_2026"):
        m = (out["scope"] == "ALL_8STRATS") & (out["window"] == wn) & (~out["signal"].str.startswith("_"))
        out.loc[m, "bh_q_val"] = bh_fdr(out.loc[m, "p_vs_ctrl"].tolist())
    out.to_csv(OUT_DIR / "w2_mech_a_near_threshold_resonance.csv", index=False)
    return out


def run_mech_a_bonus_grid(pool: pd.DataFrame) -> pd.DataFrame:
    """Test unified proportional bonus grid on promoted (margin < 0 & margin + bonus >= 0) trades."""
    key_sigs = [
        "ai_r1", "ai_top2", "ai_top3", "ai_r1_tech", "ai_top2_tech", "ai_top3_tech",
        "ai_r1_no_r2r1", "ai_top2_no_r2r1", "ai_top3_no_r2r1", "consec_r1_2d", "consec_top2_2d", "d1_first_top2",
    ]
    rows: list[dict[str, Any]] = []
    scales = pool["sid"].map(STRAT_SCALE).to_numpy(float) / 100.0
    for sig in key_sigs:
        hit = pool[sig].fillna(False).to_numpy(bool)
        for tname, base_pts in BONUS_TIERS:
            bonus = np.where(hit, base_pts * scales, 0.0)
            promo_m = (pool["margin"].to_numpy(float) < 0.0) & ((pool["margin"].to_numpy(float) + bonus) >= 0.0)
            promo = pool.loc[promo_m]
            # Control: near-threshold in_l3_nonhit within same margin band [-base_pts*scale, 0)
            ctrl_m = (pool["margin"].to_numpy(float) < 0.0) & ((pool["margin"].to_numpy(float) + base_pts * scales) >= 0.0) & pool["in_l3"].to_numpy(bool) & (~hit)
            ctrl = pool.loc[ctrl_m]
            for wn, lo, hi in TIME_WINDOWS:
                pw = promo[(promo["sig_date"] >= lo) & (promo["sig_date"] <= hi)]
                cw = ctrl[(ctrl["sig_date"] >= lo) & (ctrl["sig_date"] <= hi)]
                met = calc_metrics_with_ctrl(pw, cw)
                rows.append({"scope": "ALL_8STRATS", "signal": sig, "bonus_tier": tname, "base_100pt": base_pts, "window": wn, **met})
                # Per-strategy breakdown for ALL_2Y, IS_2025, OOS_2026
                if wn in ("ALL_2Y", "IS_2025", "OOS_2026"):
                    for sid, gs in pw.groupby("sid"):
                        gc = cw[cw["sid"] == sid]
                        rows.append({"scope": sid, "signal": sig, "bonus_tier": tname, "base_100pt": base_pts, "window": wn, **calc_metrics_with_ctrl(gs, gc)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "w2_mech_a_bonus_grid_promoted.csv", index=False)
    return out


def run_mech_b_rerank(pool: pd.DataFrame) -> pd.DataFrame:
    """Mechanism B: On same-strategy multi-candidate passing days, test score + astock2_bonus Rank #1."""
    passed = pool[pool["margin"] >= 0.0].copy()
    scales = passed["sid"].map(STRAT_SCALE).to_numpy(float) / 100.0
    rows: list[dict[str, Any]] = []
    for sig in ("ai_r1", "ai_top2", "ai_top3", "ai_top2_no_r2r1", "ai_top3_tech", "consec_top2_2d"):
        hit = passed[sig].fillna(False).to_numpy(bool)
        for tname, base_pts in (("T_plus5_pct", 5.0), ("T_plus10_pct", 10.0), ("T_tiebreak_100", 100.0)):
            passed["_new_sc"] = passed["score"].to_numpy(float) + np.where(hit, base_pts * scales, 0.0)
            for scope_name, df_s in [("ALL_8STRATS", passed)] + [(s, passed[passed["sid"] == s]) for s in sorted(passed["sid"].unique())]:
                # Multi-candidate same-(sid, buy_date) groups
                grp_sizes = df_s.groupby(["sid", "buy_date"]).size()
                multi_keys = set(grp_sizes[grp_sizes >= 2].index)
                if not multi_keys:
                    continue
                sub = df_s[df_s.set_index(["sid", "buy_date"]).index.isin(multi_keys)].copy()
                orig_top = sub.sort_values(["sid", "buy_date", "score", "code6"], ascending=[True, True, False, True]).drop_duplicates(["sid", "buy_date"])
                new_top = sub.sort_values(["sid", "buy_date", "_new_sc", "code6"], ascending=[True, True, False, True]).drop_duplicates(["sid", "buy_date"])
                merged = orig_top[["sid", "buy_date", "sig_date", "code6", "net_ret_080"]].merge(
                    new_top[["sid", "buy_date", "code6", "net_ret_080"]], on=["sid", "buy_date"], suffixes=("_orig", "_new")
                )
                swaps = merged[merged["code6_orig"] != merged["code6_new"]]
                for wn, lo, hi in TIME_WINDOWS:
                    mw = merged[(merged["sig_date"] >= lo) & (merged["sig_date"] <= hi)]
                    sw = swaps[(swaps["sig_date"] >= lo) & (swaps["sig_date"] <= hi)]
                    if mw.empty:
                        continue
                    r_o = mw["net_ret_080_orig"].dropna().to_numpy(float)
                    r_n = mw["net_ret_080_new"].dropna().to_numpy(float)
                    rows.append({
                        "scope": scope_name, "signal": sig, "bonus_tier": tname, "window": wn,
                        "multi_days": len(mw), "swap_n": len(sw),
                        "orig_wr80%": round(float(np.mean(r_o > 0) * 100), 2) if len(r_o) else np.nan,
                        "new_wr80%": round(float(np.mean(r_n > 0) * 100), 2) if len(r_n) else np.nan,
                        "orig_mean80%": round(float(np.mean(r_o) * 100), 2) if len(r_o) else np.nan,
                        "new_mean80%": round(float(np.mean(r_n) * 100), 2) if len(r_n) else np.nan,
                        "delta_mean_pp": round(float((np.mean(r_n) - np.mean(r_o)) * 100), 2) if len(r_o) else np.nan,
                        "swap_orig_mean%": round(float(sw["net_ret_080_orig"].mean() * 100), 2) if len(sw) else np.nan,
                        "swap_new_mean%": round(float(sw["net_ret_080_new"].mean() * 100), 2) if len(sw) else np.nan,
                    })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "w2_mech_b_same_strategy_rerank.csv", index=False)
    return out


def run_mech_d_pos_vs_neg(pool: pd.DataFrame) -> pd.DataFrame:
    """Mechanism D: Compare pure positive bonus vs negative penalty (non-res, ai_avoid, R2_to_R1)."""
    scales = pool["sid"].map(STRAT_SCALE).to_numpy(float) / 100.0
    passed = pool["margin"] >= 0.0
    rows: list[dict[str, Any]] = []
    configs = [
        ("D0_Baseline", np.zeros(len(pool))),
        ("D1_PosOnly_aiTop2_5pct", np.where(pool["ai_top2"].fillna(False), 5.0 * scales, 0.0)),
        ("D2_PosOnly_aiTop2NoR2R1_5pct", np.where(pool["ai_top2_no_r2r1"].fillna(False), 5.0 * scales, 0.0)),
        ("D3_Pos_plus_NegNonRes3pct", np.where(pool["ai_top2"].fillna(False), 5.0 * scales, -3.0 * scales)),
        ("D4_Pos_plus_NegNonRes5pct", np.where(pool["ai_top2"].fillna(False), 5.0 * scales, -5.0 * scales)),
        ("D5_Pos_plus_AvoidR2R1Pen5pct", np.where(pool["ai_top2_no_r2r1"].fillna(False), 5.0 * scales, 0.0) - np.where(pool["ai_avoid"].fillna(False) | pool["R2_to_R1"].fillna(False), 5.0 * scales, 0.0)),
        ("D6_NegOnly_NonInL3_3pct", np.where(~pool["in_l3"].fillna(False), -3.0 * scales, 0.0)),
    ]
    base_pass = pool.loc[passed]
    for cname, adj in configs:
        kept = (pool["margin"].to_numpy(float) + adj) >= 0.0
        sub = pool.loc[kept]
        for wn, lo, hi in TIME_WINDOWS:
            sw = sub[(sub["sig_date"] >= lo) & (sub["sig_date"] <= hi)]
            bw = base_pass[(base_pass["sig_date"] >= lo) & (base_pass["sig_date"] <= hi)]
            m = calc_metrics_with_ctrl(sw, bw)
            rows.append({
                "config": cname, "window": wn,
                "kept_N": len(sw), "added_N": int((kept & (~passed) & (pool["sig_date"] >= lo) & (pool["sig_date"] <= hi)).sum()),
                "dropped_N": int((passed & (~kept) & (pool["sig_date"] >= lo) & (pool["sig_date"] <= hi)).sum()),
                **m,
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "w2_mech_d_pos_vs_neg.csv", index=False)
    return out


def main() -> None:
    pack = pickle.load(open(CACHE_DIR / "w2_scored_pools_2y.pkl", "rb"))
    pool = pack["pool"]
    a_sig = run_mech_a_signal_scan(pool)
    a_grd = run_mech_a_bonus_grid(pool)
    b_df = run_mech_b_rerank(pool)
    d_df = run_mech_d_pos_vs_neg(pool)

    print("=== MECH A: ALL_8STRATS Near-Threshold Signal Scan (ALL_2Y / IS_2025 / OOS_2026) ===")
    sub_a = a_sig[(a_sig["scope"] == "ALL_8STRATS") & (a_sig["window"].isin(["ALL_2Y", "IS_2025", "OOS_2026", "OOS_2026H2"]))]
    key = sub_a[sub_a["signal"].isin(["_NEAR_BASE", "_IN_L3_ALL", "ai_r1", "ai_top2", "ai_top3", "ai_r1_tech", "ai_top2_tech", "ai_top3_tech", "ai_r1_no_r2r1", "ai_top2_no_r2r1", "R2_to_R1", "consec_r1_2d", "consec_top2_2d", "d1_first_top2"])]
    print(key[["window", "signal", "N", "WR_80", "mean_80", "dew_80", "trim2_mean_80", "L8_pct", "p_vs_ctrl", "bh_q_val"]].to_string(index=False))

    print("\n=== MECH B: Same-Strategy Rerank Summary (ALL_8STRATS, ALL_2Y) ===")
    print(b_df[(b_df["scope"] == "ALL_8STRATS") & (b_df["window"].isin(["ALL_2Y", "IS_2025", "OOS_2026"]))].to_string(index=False))

    print("\n=== MECH D: Pos-Only vs Neg Deduction ===")
    print(d_df[d_df["window"].isin(["ALL_2Y", "IS_2025", "OOS_2026"])].to_string(index=False))


if __name__ == "__main__":
    main()

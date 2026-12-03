#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3_stage2_discover.py
Stage 1 PK (Windows x Pools x Entry Modes) + Stage 2 IS-only 25+ PIT Factor Discovery
& Crawler-Drift Audit + Scorecard Construction.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_data_loader as dl  # noqa: E402
import e3_eval_lib as el  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def _quick_stats(sub: pd.DataFrame, ret_col: str, ex_col: str, bps: int = 30) -> dict[str, Any]:
    s = sub[np.isfinite(sub[ret_col]) & (sub[ex_col] > sub["t1"])].copy()
    if s.empty:
        return {"n": 0, "ew_days": 0, "wr": 0.0, "plr": 0.0, "gross_mean": 0.0, "net_mean": 0.0, "ew_mult": 1.0, "s1_mult": 1.0}
    cost = bps / 10000.0
    s["net"] = (1.0 + s[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0
    s = s.sort_values(["t1", "cand_amt_yi"], ascending=[True, True])
    ew_g = s.groupby("t1")[ret_col].mean().to_numpy(float)
    ew_n = s.groupby("t1")["net"].mean().to_numpy(float)
    s1_n = []
    free_ti = -1
    for t1_i, grp in s.groupby("t1", sort=True):
        if int(t1_i) >= free_ti:
            r0 = grp.iloc[0]
            s1_n.append(float(r0["net"]))
            free_ti = int(r0[ex_col]) + 1
    s1_a = np.asarray(s1_n, dtype=float)
    return {
        "n": int(len(s)),
        "ew_days": int(len(ew_n)),
        "wr": round(float((ew_n > 0).mean() * 100.0), 1),
        "plr": el._plr(ew_n),
        "gross_mean": round(float(ew_g.mean() * 100.0), 2),
        "net_mean": round(float(ew_n.mean() * 100.0), 2),
        "ew_mult": round(float(np.prod(1.0 + ew_n)), 3),
        "s1_n": int(len(s1_a)),
        "s1_mult": round(float(np.prod(1.0 + s1_a)), 3) if len(s1_a) else 1.0,
    }


def run_stage1_pk(df: pd.DataFrame, d: dict[str, Any], v23_tr: pd.DataFrame) -> pd.DataFrame:
    """PK across Windows (W1/W2/W3) x Pools (10cm_1B, 10cm_2B, 20cm_1B) x Entry Modes."""
    v23_pairs = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): str(r.strategy) for r in v23_tr.itertuples(index=False)}

    clean = df[df["veto_t1"] == 0].copy()
    windows = [
        ("W1_T_yizi", (clean["W1_T_yizi"] == 1)),
        ("W1_T1_yizi", (clean["W1_T1_yizi"] == 1)),
        ("W1_any_yizi", (clean["W1_any_yizi"] == 1)),
        ("W2_hr10", (clean["W2_hr10"] == 1)),
        ("W2_5B", (clean["W2_5B"] == 1)),
        ("W3_break", (clean["W3_break"] == 1)),
        ("W3_strict", (clean["W3_strict"] == 1)),
        ("W_ALL_HILO", ((clean["W1_any_yizi"] == 1) | (clean["W2_any"] == 1) | (clean["W3_break"] == 1))),
    ]
    pools = ["10cm_1B", "10cm_2B", "20cm_1B"]
    entries = [
        ("OPEN_ALL[-5,+8]", (clean["buyable_open_t1"] == 1) & (clean["gap_t1_pct"].between(-5.0, 8.0)), "g_3t4", "ex_3t4"),
        ("OPEN_LOW[-5,0]", (clean["buyable_open_t1"] == 1) & (clean["gap_t1_pct"].between(-5.0, 0.0)), "g_3t4", "ex_3t4"),
        ("OPEN_MILD[0,+4]", (clean["buyable_open_t1"] == 1) & (clean["gap_t1_pct"].between(0.0, 4.0)), "g_3t4", "ex_3t4"),
        ("OPEN_HIGH[+4,+8]", (clean["buyable_open_t1"] == 1) & (clean["gap_t1_pct"].between(4.0, 8.0)), "g_3t4", "ex_3t4"),
        ("OPEN_T2C[-5,+8]", (clean["buyable_open_t1"] == 1) & (clean["gap_t1_pct"].between(-5.0, 8.0)), "g_t2c", "ex_t2c"),
        ("BRK_65_12", (clean["hit_brk65"] == 1), "g_brk65_tree", "ex_brk65_tree"),
        ("BRK_ZT_SEAL", (clean["hit_brk_zt"] == 1), "g_brkzt_tree", "ex_brkzt_tree"),
    ]

    rows = []
    for p_name in pools:
        pm = (clean["pool"] == p_name)
        for w_name, wm in windows:
            for e_name, em, rcol, ecol in entries:
                # For 20cm_1B open entries, also test X_20CM_TREE vs X_3TO4_TREE
                use_rcol = "g_20cm" if (p_name == "20cm_1B" and rcol == "g_3t4") else rcol
                use_ecol = "ex_20cm" if (p_name == "20cm_1B" and ecol == "ex_3t4") else ecol
                sub = clean[pm & wm & em]
                if len(sub) < 10:
                    continue
                pre = sub[(sub["buy_date"] >= "2018-04-03") & (sub["buy_date"] <= "2020-12-31")]
                is_ = sub[(sub["buy_date"] >= "2021-01-01") & (sub["buy_date"] <= "2023-12-31")]
                oos = sub[(sub["buy_date"] >= "2024-01-01") & (sub["buy_date"] <= "2026-12-01")]
                ex9 = oos[~((oos["buy_date"] >= "2024-09-24") & (oos["buy_date"] <= "2024-11-15"))]
                r25 = sub[(sub["buy_date"] >= "2025-01-01") & (sub["buy_date"] <= "2026-12-01")]

                s_pre = _quick_stats(pre, use_rcol, use_ecol, 30)
                s_is = _quick_stats(is_, use_rcol, use_ecol, 30)
                s_ex9 = _quick_stats(ex9, use_rcol, use_ecol, 30)
                s_ex9_100 = _quick_stats(ex9, use_rcol, use_ecol, 100)
                s_r25 = _quick_stats(r25, use_rcol, use_ecol, 30)
                s_all100 = _quick_stats(sub, use_rcol, use_ecol, 100)

                # V23 exact overlap in 5Y window
                sub5 = sub[(sub["buy_date"] >= "2021-11-16") & (sub["buy_date"] <= "2026-11-16")]
                hits = sum(1 for r in sub5.itertuples(index=False) if (str(r.buy_date)[:10], str(r.code).zfill(6)) in v23_pairs)
                ov_pct = round(hits / max(1, len(sub5)) * 100.0, 1)

                rows.append({
                    "pool": p_name, "window": w_name, "entry": e_name,
                    "n_8y": len(sub), "v23_overlap_pct": ov_pct, "v23_hits": hits,
                    "pre_n": s_pre["ew_days"], "pre_mean30": s_pre["net_mean"], "pre_mult30": s_pre["ew_mult"],
                    "is_n": s_is["ew_days"], "is_wr30": s_is["wr"], "is_mean30": s_is["net_mean"], "is_mult30": s_is["ew_mult"],
                    "ex9_n": s_ex9["ew_days"], "ex9_wr30": s_ex9["wr"], "ex9_mean30": s_ex9["net_mean"], "ex9_mult30": s_ex9["ew_mult"],
                    "ex9_mean100": s_ex9_100["net_mean"], "ex9_mult100": s_ex9_100["ew_mult"],
                    "r25_n": s_r25["ew_days"], "r25_mean30": s_r25["net_mean"], "r25_mult30": s_r25["ew_mult"],
                    "all_mean100": s_all100["net_mean"], "all_ew_mult100": s_all100["ew_mult"],
                })
    return pd.DataFrame(rows)


def run_stage2_factor_scan(df: pd.DataFrame, pool_mask: pd.Series, ret_col: str, ex_col: str) -> pd.DataFrame:
    """
    Strictly evaluate 28+ PIT factors on IS (2021-2023) ONLY for direction/selection,
    while auditing coverage across PRE / IS / OOS to flag any crawler drift!
    """
    sub = df[pool_mask & np.isfinite(df[ret_col]) & (df[ex_col] > df["t1"])].copy()
    sub["net30"] = (1.0 + sub[ret_col]) * 0.997 - 1.0
    is_df = sub[(sub["buy_date"] >= "2021-01-01") & (sub["buy_date"] <= "2023-12-31")].copy()
    pre_df = sub[(sub["buy_date"] >= "2018-04-03") & (sub["buy_date"] <= "2020-12-31")].copy()
    oos_df = sub[(sub["buy_date"] >= "2024-01-01") & (sub["buy_date"] <= "2026-12-01")].copy()
    ex9_df = oos_df[~((oos_df["buy_date"] >= "2024-09-24") & (oos_df["buy_date"] <= "2024-11-15"))].copy()

    # Define 30 binary factor conditions (all strictly causal <= T or <= T+1 09:25)
    f_defs = [
        ("F01_ldr_streak_ge5", lambda x: x["ldr_streak"] >= 5),
        ("F02_ldr_W1_T_yizi", lambda x: x["W1_T_yizi"] == 1),
        ("F03_ldr_W1_T1_yizi", lambda x: x["W1_T1_yizi"] == 1),
        ("F04_ldr_hr10_lt15", lambda x: x["ldr_hr10_pit"] < 15.0),
        ("F05_ldr_W3_break", lambda x: x["W3_break"] == 1),
        ("F06_ldr_break_green_or_up", lambda x: (x["W3_break"] == 1) & (x["ldr_break_ret1"] >= 0.0)),
        ("F07_plate_zt_ge5", lambda x: x["plate_zt_cnt"] >= 5),
        ("F08_plate_zt_ge6", lambda x: x["plate_zt_cnt"] >= 6),
        ("F09_plate_rk1_top2", lambda x: x["plate_rk1"] <= 2),
        ("F10_plate_tier_comp_ge3", lambda x: x["plate_tier_comp"] >= 3),
        ("F11_plate_ge2b_ge2", lambda x: x["plate_ge2b"] >= 2),
        ("F12_plate_days5_ge3", lambda x: x["plate_days5"] >= 3),
        ("F13_cand_rel_fmv_le05", lambda x: x["cand_rel_fmv_ldr"] <= 0.50),
        ("F14_cand_fmv_le35", lambda x: x["cand_fmv_yi"] <= 35.0),
        ("F15_cand_pos60_le045", lambda x: x["cand_pos60"] <= 0.45),
        ("F16_cand_pos60_gt085", lambda x: x["cand_pos60"] > 0.85),
        ("F17_cand_zt60d_ge2", lambda x: x["cand_zt60d"] >= 2),
        ("F18_cand_is_ow_t", lambda x: x["cand_is_ow_t"] == 1),
        ("F19_cand_early_seal_1000", lambda x: (x["has_tape"] == 1) & (x["fst_sec"] <= 1800)),
        ("F20_cand_seal_ratio_ge010", lambda x: (x["has_tape"] == 1) & (x["seal_amt_ratio"] >= 0.10)),
        ("F21_cand_open_board_0", lambda x: (x["has_tape"] == 1) & (x["open_board_cnt"] == 0)),
        ("F22_dual_concept_plus", lambda x: (x["n_kpl_plates"] >= 2) | (x["has_kpl_plus_tag"] == 1)),
        ("F23_biz_purity_match", lambda x: (x["biz_max_rev_pct"] >= 20.0) | (x["biz_concept_match"] == 1)),
        ("F24_double_hot_trap", lambda x: x["double_hot_trap"] == 1),
        ("F25_veto_tox_reg", lambda x: x["veto_t1"] == 1),
        ("F26_lhb_lhasa_ge2", lambda x: (x["has_lhb"] == 1) & (x["lhb_lhasa_cnt"] >= 2)),
        ("F27_lhb_inst_net_pos", lambda x: (x["has_lhb"] == 1) & (x["lhb_inst_net_wan"] > 0.0)),
        ("F28_xq_5d_ge2_crowd", lambda x: x["xq_5d"] >= 2),
        ("F29_gb_5d_ge5_crowd", lambda x: x["gb_5d"] >= 5),
        ("F30_gap_t1_mild_0_4", lambda x: x["gap_t1_pct"].between(0.0, 4.0)),
        ("F31_gap_t1_low_n5_0", lambda x: x["gap_t1_pct"].between(-5.0, 0.0)),
        ("F32_gap_t1_high_4_8", lambda x: x["gap_t1_pct"].between(4.0, 8.0)),
        ("F33_vol_ma20_ge2", lambda x: x["cand_vol_ma20_r"] >= 2.0),
        ("F34_mkt_zt10_ge50", lambda x: x["mkt_zt10"] >= 50),
        ("F35_monday_t1", lambda x: x["weekday_t1"] == 0),
    ]

    rows = []
    for fname, fn in f_defs:
        m_is = fn(is_df).to_numpy(bool)
        m_pre = fn(pre_df).to_numpy(bool)
        m_ex9 = fn(ex9_df).to_numpy(bool)

        n1 = int(m_is.sum())
        n0 = int((~m_is).sum())
        if n1 < 10 or n0 < 10:
            diff_is = np.nan
            t_is = np.nan
            m1_is = float(is_df.loc[m_is, "net30"].mean() * 100.0) if n1 > 0 else np.nan
            m0_is = float(is_df.loc[~m_is, "net30"].mean() * 100.0) if n0 > 0 else np.nan
            wr1_is = float((is_df.loc[m_is, "net30"] > 0).mean() * 100.0) if n1 > 0 else np.nan
        else:
            a1 = is_df.loc[m_is, "net30"].to_numpy(float)
            a0 = is_df.loc[~m_is, "net30"].to_numpy(float)
            m1_is, m0_is = float(a1.mean() * 100.0), float(a0.mean() * 100.0)
            diff_is = m1_is - m0_is
            se = math.sqrt(np.var(a1, ddof=1) / n1 + np.var(a0, ddof=1) / n0)
            t_is = diff_is / (se * 100.0) if se > 1e-9 else 0.0
            wr1_is = float((a1 > 0).mean() * 100.0)

        cov_pre = round(float(m_pre.mean() * 100.0), 1) if len(pre_df) else 0.0
        cov_is = round(float(m_is.mean() * 100.0), 1) if len(is_df) else 0.0
        cov_ex9 = round(float(m_ex9.mean() * 100.0), 1) if len(ex9_df) else 0.0
        m1_ex9 = float(ex9_df.loc[m_ex9, "net30"].mean() * 100.0) if m_ex9.sum() >= 5 else np.nan
        m0_ex9 = float(ex9_df.loc[~m_ex9, "net30"].mean() * 100.0) if (~m_ex9).sum() >= 5 else np.nan
        diff_ex9 = (m1_ex9 - m0_ex9) if (np.isfinite(m1_ex9) and np.isfinite(m0_ex9)) else np.nan

        rows.append({
            "factor": fname,
            "is_n1": n1, "is_n0": n0,
            "is_m1_pct": round(m1_is, 2) if np.isfinite(m1_is) else None,
            "is_m0_pct": round(m0_is, 2) if np.isfinite(m0_is) else None,
            "is_diff_pp": round(diff_is, 2) if np.isfinite(diff_is) else None,
            "is_wr1_pct": round(wr1_is, 1) if np.isfinite(wr1_is) else None,
            "is_t": round(t_is, 2) if np.isfinite(t_is) else None,
            "cov_pre_pct": cov_pre, "cov_is_pct": cov_is, "cov_ex9_pct": cov_ex9,
            "ex9_diff_pp_diag": round(diff_ex9, 2) if np.isfinite(diff_ex9) else None,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = dl.load_8y_pit_data(use_cache=True)
    df = pd.read_parquet(dl.CACHE_DIR / "e3_candidates_8y.parquet")
    v23_tr = pd.read_parquet(dl.V23_TRADES_PARQ)
    pk_df = run_stage1_pk(df, d, v23_tr)
    pk_df.to_csv(dl.CACHE_DIR / "stage1_pk_matrix.csv", index=False)
    print("\n=== TOP 25 STAGE 1 PK BY OOS_ex924 100bps MEAN (n_8y >= 30) ===")
    top_pk = pk_df[pk_df["n_8y"] >= 30].sort_values(["ex9_mean100", "is_mean30"], ascending=False).head(25)
    print(top_pk[["pool", "window", "entry", "n_8y", "v23_overlap_pct", "pre_mean30", "is_mean30", "ex9_mean30", "ex9_mean100", "ex9_mult100", "r25_mean30"]].to_string(index=False))

    print("\n=== STAGE 1 PK BY IS 30bps MEAN (ZERO OOS PEEKING, n_is >= 20) ===")
    top_is = pk_df[pk_df["is_n"] >= 20].sort_values(["is_mean30", "is_mult30"], ascending=False).head(25)
    print(top_is[["pool", "window", "entry", "n_8y", "v23_overlap_pct", "pre_mean30", "is_mean30", "is_mult30", "ex9_mean100", "r25_mean30"]].to_string(index=False))

    # Factor scans per pool (using OPEN_ALL[-5,+8] clean)
    for p_name, rcol, ecol in [("10cm_1B", "g_3t4", "ex_3t4"), ("10cm_2B", "g_3t4", "ex_3t4"), ("20cm_1B", "g_20cm", "ex_20cm")]:
        m_p = (df["pool"] == p_name) & (df["buyable_open_t1"] == 1) & (df["gap_t1_pct"].between(-5.0, 8.0))
        fdf = run_stage2_factor_scan(df, m_p, rcol, ecol)
        fdf.to_csv(dl.CACHE_DIR / f"stage2_factors_{p_name}.csv", index=False)
        print(f"\n=== STAGE 2 IS FACTOR SCAN ({p_name}, sorted by |is_t|) ===")
        print(fdf.dropna(subset=["is_t"]).assign(abs_t=lambda x: x["is_t"].abs()).sort_values("abs_t", ascending=False).head(15).drop(columns=["abs_t"]).to_string(index=False))

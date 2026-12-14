#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Mechanism Dim 5: Exit-Tree Mismatch Hypothesis (Active S4.5 vs Trend/FirstYin/TrueYang/T+3 in Authentic vs Fringe)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_loader as ml  # noqa: E402

EXIT_COLS = [
    ("active_s45", "net_ret_080"),
    ("t1_close", "ex80_t1_close"),
    ("t2_close", "ex80_t2_close"),
    ("t3_close", "ex80_t3_close"),
    ("t5_close", "ex80_t5_close"),
    ("zt_ride", "ex80_zt_ride"),
    ("true_yang", "ex80_true_yang"),
    ("first_yin_ma5", "ex80_first_yin_ma5"),
    ("ma5_trail", "ex80_ma5_trail"),
]

def main() -> None:
    _, led, _, _ = ml.load_enriched_pools_and_ledgers()
    rows = []
    for st in ("1to2", "2to3", "3to4", "4to5", "20cm_L4", "20cm_L2", "20cm_L1"):
        df = led[st].copy()
        splits = {
            "is_orthodox_union": (df["is_orthodox_union"].fillna(0) >= 1),
            "mainbiz_match_kpl": (df["mainbiz_match_kpl"].fillna(0) >= 1),
            "tape_sync_high": (df["tape_main_up_sync_score"].fillna(-99) >= df["tape_main_up_sync_score"].median()),
            "tape_corr60_ge020": (df["tape_corr_60d"].fillna(-1) >= 0.20),
            "NEG_CTRL_fund_ge5": (df["fund_cnt_pit"].fillna(0) >= 5),
        }
        for sp_name, mask in splits.items():
            for reg_nm, rm in [("ALL_5Y", pd.Series(True, index=df.index)),
                               ("21_24", df["dt"] <= "2024-12-31"),
                               ("25_26", df["dt"] >= "2025-01-01")]:
                sub_r = df.loc[rm]
                m_r = mask.loc[rm]
                g_auth = sub_r.loc[m_r]
                g_frin = sub_r.loc[~m_r]
                if len(g_auth) < 5 or len(g_frin) < 5:
                    continue
                base_auth = float(g_auth["net_ret_080"].mean() * 100)
                base_frin = float(g_frin["net_ret_080"].mean() * 100)
                for ex_nm, col in EXIT_COLS:
                    if col not in sub_r.columns:
                        continue
                    a_s = ml.dew_stats(g_auth, col)
                    f_s = ml.dew_stats(g_frin, col)
                    # Interaction: (Auth_alt - Auth_active) - (Fringe_alt - Fringe_active)
                    a_gain = round(a_s["avg_pct"] - base_auth, 2) if pd.notna(a_s["avg_pct"]) else np.nan
                    f_gain = round(f_s["avg_pct"] - base_frin, 2) if pd.notna(f_s["avg_pct"]) else np.nan
                    inter = round(a_gain - f_gain, 2) if (pd.notna(a_gain) and pd.notna(f_gain)) else np.nan
                    rows.append({
                        "strat": st, "split": sp_name, "regime": reg_nm, "exit_rule": ex_nm,
                        "auth_n": a_s["n"], "auth_avg80": a_s["avg_pct"], "auth_dew80": a_s["dew_pct"],
                        "auth_wr80": a_s["wr_pct"], "auth_vs_active_pp": a_gain,
                        "frin_n": f_s["n"], "frin_avg80": f_s["avg_pct"], "frin_dew80": f_s["dew_pct"],
                        "frin_wr80": f_s["wr_pct"], "frin_vs_active_pp": f_gain,
                        "auth_minus_frin_pp": round(a_s["avg_pct"] - f_s["avg_pct"], 2) if (pd.notna(a_s["avg_pct"]) and pd.notna(f_s["avg_pct"])) else np.nan,
                        "interaction_pp": inter,
                    })
    pd.DataFrame(rows).to_csv(ml.OUT / "dim5_exit_mismatch.csv", index=False)
    print(f"DONE dim5 rows={len(rows)}")

if __name__ == "__main__":
    main()

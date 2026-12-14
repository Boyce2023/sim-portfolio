#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_build_deliverables.py — Build integration_summary.csv & final_candidates_ledger.parquet."""
from __future__ import annotations

import os, sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W3_DIR = Path(__file__).resolve().parent
W2_DIR = W3_DIR.parent / "w2_patterns"
if str(W3_DIR) not in sys.path:
    sys.path.insert(0, str(W3_DIR))

from _w3_sub_and_exits import pick_nslot_fifo, scale_ret_bps  # noqa: E402


def build_summary() -> pd.DataFrame:
    t1 = pd.read_csv(W3_DIR / "track1_s5_filler_results.csv").set_index("tag")
    t2 = pd.read_csv(W3_DIR / "track2_subaccount_results.csv")
    ov = pd.read_csv(W3_DIR / "track2_overlaps.csv").set_index("cand")
    ex = pd.read_csv(W3_DIR / "track3_exit_trees.csv")
    pl = pd.read_csv(W3_DIR / "track3_plateau.csv")

    cands = [
        ("C1_DeepDip", "C1_FamA_20cm_DeepDip_ZT93", "5Y_PERMANENT", "E4_ZT_RIDE_93", "PASS_SUB_5Y_2SLOT_GE13T (FAIL_MAIN_FILLER)"),
        ("C1b_DeepDipBroad", "C1b_FamA_20cm_DeepDip_Broad", "5Y_FAIL_25", "E4_ZT_RIDE_93", "FAIL (2025<1.0, MDD -84%)"),
        ("C3_AbnCtrl_Full", "C3_FamC_AbnCtrl_Wave2_T3C", "TRANSIENT_2025_2026", "E8_T3_CLOSE", "PASS_SUB_25_26_1SLOT (A4_EXEMPT_LIKE_ABN12)"),
        ("C3_AbnCtrl_A14", "C3_FamC_AbnCtrl_Wave2_T3C_A14", "TRANSIENT_2025_2026", "E8_T3_CLOSE", "PASS_SUB_25_26_1SLOT_STRICT_A14"),
        ("C4_ZYDL_Flat", "C4_FamE_ZYDL_FlatOpen_T3C", "TRANSIENT_2026", "E8_T3_CLOSE", "WATCH_DOWNGRADE (2SLOT_COLLAPSE & 68%F064 & 1SEAT)"),
        ("C2b_PlatGap", "C2b_FamB_All_Plat_VolExp_Gap", "TRANSIENT_2026", "E2_T1_1455", "WATCH (P2<1.0, 1/4 plateau)"),
        ("C5_TGB_Bull", "C5_FamF_TGB_CoreBull_NoBear", "FAIL", "E2_T1_1455", "FAIL (E25_26 80bps=0.968x, 85%F064)"),
        ("C4b_ZYDL_Dip", "C4b_FamE_ZYDL_DropDip_T1C", "TRANSIENT_2026_THIN", "E2_T1_1455", "WATCH_THIN (n=4 in 2026)"),
    ]
    rows = []
    for cnm, pid, era, best_ex, rec in cands:
        t1_nat = t1.loc[f"{cnm}_NATIVE"] if f"{cnm}_NATIVE" in t1.index else None
        t1_kz = t1.loc[f"{cnm}_KEEPZT"] if f"{cnm}_KEEPZT" in t1.index else None
        t1_o = t1.loc[f"{cnm}_T1_0925"] if f"{cnm}_T1_0925" in t1.index else None
        ov_r = ov.loc[cnm]

        def _g2(stype: str, sl: str) -> pd.Series:
            sub = t2[(t2["cand"] == cnm) & (t2["slice_type"] == stype) & (t2["slice"] == sl)]
            return sub.iloc[0] if not sub.empty else pd.Series(dtype=object)

        s1_5y, s1_p1, s1_p2, s1_p3, s1_p4, s1_e25 = [_g2("WIN_S1", s) for s in ("ALL_5Y", "P1_21_24", "P2_2025", "P3_2026", "P4_26H2", "E25_26")]
        s2_5y, s2_p3, s2_e25 = [_g2("WIN_S2", s) for s in ("ALL_5Y", "P3_2026", "E25_26")]
        ge13 = _g2("AMT_E25_26", "GE_1.3T")

        pl_sub = pl[(pl["cand"] == cnm) & (pl["tree"] == best_ex)]
        if not pl_sub.empty:
            pass_col = "ALL_120x" if cnm == "C1_DeepDip" else "E25_26_120x"
            pl_pass = f"{int((pl_sub[pass_col] > 1.0).sum())}/{len(pl_sub)}"
        else:
            pl_pass = "NA"

        rows.append({
            "cand": cnm, "pattern_id": pid, "era_scope": era, "best_exit_tree": best_ex,
            "recommendation": rec,
            "s1_5Y_n": s1_5y.get("exec_n"), "s1_5Y_80x": s1_5y.get("nav_80x"), "s1_5Y_120x": s1_5y.get("nav_120x"), "s1_5Y_150x": s1_5y.get("nav_150x"), "s1_5Y_mdd": s1_5y.get("mdd_80%"),
            "s1_P1_80x": s1_p1.get("nav_80x"), "s1_P2_80x": s1_p2.get("nav_80x"), "s1_P3_80x": s1_p3.get("nav_80x"), "s1_P4_80x": s1_p4.get("nav_80x"),
            "s1_E25_26_n": s1_e25.get("exec_n"), "s1_E25_26_wr": s1_e25.get("wr%"), "s1_E25_26_80x": s1_e25.get("nav_80x"), "s1_E25_26_120x": s1_e25.get("nav_120x"), "s1_E25_26_150x": s1_e25.get("nav_150x"), "s1_E25_26_st1": s1_e25.get("exTop1_80x"), "s1_E25_26_stStk": s1_e25.get("exTop1_stock_80x"), "s1_E25_26_mdd": s1_e25.get("mdd_80%"),
            "s1_E25_26_GE13T_80x": ge13.get("nav_80x"), "s1_E25_26_GE13T_120x": ge13.get("nav_120x"),
            "s2_5Y_80x": s2_5y.get("nav_80x"), "s2_5Y_mdd": s2_5y.get("mdd_80%"),
            "s2_P3_80x": s2_p3.get("nav_80x"), "s2_P3_120x": s2_p3.get("nav_120x"),
            "s2_E25_26_80x": s2_e25.get("nav_80x"), "s2_E25_26_120x": s2_e25.get("nav_120x"), "s2_E25_26_mdd": s2_e25.get("mdd_80%"),
            "t1_M2_nat_80x": t1_nat.get("M2_80x") if t1_nat is not None else np.nan,
            "t1_M3_nat_80x": t1_nat.get("M3_80x") if t1_nat is not None else np.nan,
            "t1_M3_nat_stC": t1_nat.get("stC_M3") if t1_nat is not None else np.nan,
            "t1_M3_nat_drop": t1_nat.get("drop_M3") if t1_nat is not None else np.nan,
            "t1_M3_kz_80x": t1_kz.get("M3_80x") if t1_kz is not None else np.nan,
            "t1_M3_kz_stC": t1_kz.get("stC_M3") if t1_kz is not None else np.nan,
            "t1_M3_t1_0925_80x": t1_o.get("M3_80x") if t1_o is not None else np.nan,
            "ov_s5_idle%": ov_r.get("in_s5_idle_pct"), "ov_shigh%": ov_r.get("ov_s_high_pair_pct"),
            "ov_abn12%": ov_r.get("ov_s_abn12_pair_pct"), "ov_duli4b%": ov_r.get("ov_s_duli4b_pair_pct"),
            "ov_core30%": ov_r.get("ov_Core30_pair_pct"), "ov_f064%": ov_r.get("f064_pair_pct"),
            "plateau_120bps_pass": pl_pass,
        })
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(W3_DIR / "integration_summary.csv", index=False)
    return df_sum


def build_ledger() -> pd.DataFrame:
    df_all = pd.read_parquet(W2_DIR / "top_candidates_trades.parquet")
    s5_cal = pd.read_parquet(W3_DIR / "s5_daily_occupancy_calendar.parquet")
    idle_set = set(s5_cal.loc[s5_cal["s5_is_idle_0925"], "date"].astype(str))

    keep_pids = {
        "C1_FamA_20cm_DeepDip_ZT93",
        "C3_FamC_AbnCtrl_Wave2_T3C",
        "C4_FamE_ZYDL_FlatOpen_T3C",
        "C2b_FamB_All_Plat_VolExp_Gap",
        "C5_FamF_TGB_CoreBull_NoBear",
        "C4b_FamE_ZYDL_DropDip_T1C",
    }
    sub = df_all[df_all["pattern_id"].isin(keep_pids)].copy()
    sub = sub[sub["gross_ret"].notna() & np.isfinite(sub["gross_ret"].astype(float))].copy()
    sub["net_ret_080"] = (1.0 + sub["gross_ret"].astype(float)) * 0.992 - 1.0
    sub["net_ret_120"] = scale_ret_bps(sub["net_ret_080"].to_numpy(float), 120.0)
    sub["net_ret_150"] = scale_ret_bps(sub["net_ret_080"].to_numpy(float), 150.0)
    sub["s5_idle_0925"] = sub["buy_date"].astype(str).str[:10].isin(idle_set)

    # Mark 1-slot & 2-slot FIFO selection per pattern_id
    s1_keys, s2_keys = set(), set()
    for pid, g in sub.groupby("pattern_id"):
        p1 = pick_nslot_fifo(g, n_slots=1, lock_same_stock=True)
        p2 = pick_nslot_fifo(g, n_slots=2, lock_same_stock=True)
        for r in p1.itertuples(index=False):
            s1_keys.add((str(pid), str(r.buy_date)[:10], str(r.code6).zfill(6)))
        for r in p2.itertuples(index=False):
            s2_keys.add((str(pid), str(r.buy_date)[:10], str(r.code6).zfill(6)))
    sub["picked_1slot"] = [(str(r.pattern_id), str(r.buy_date)[:10], str(r.code6).zfill(6)) in s1_keys for r in sub.itertuples(index=False)]
    sub["picked_2slot"] = [(str(r.pattern_id), str(r.buy_date)[:10], str(r.code6).zfill(6)) in s2_keys for r in sub.itertuples(index=False)]
    sub.to_parquet(W3_DIR / "final_candidates_ledger.parquet", index=False)
    return sub


if __name__ == "__main__":
    s = build_summary()
    l = build_ledger()
    print(f"[STEP5 DONE] integration_summary.csv rows={len(s)}, final_candidates_ledger.parquet rows={len(l)}")
    print(s[["cand", "era_scope", "s1_5Y_80x", "s1_E25_26_80x", "s1_E25_26_120x", "s2_E25_26_80x", "t1_M3_nat_80x", "t1_M3_nat_stC", "plateau_120bps_pass", "recommendation"]].to_string(index=False))

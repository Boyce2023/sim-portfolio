#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_track2_subaccount.py — Track 2: 1-slot/2-slot subaccount, 3-tier switches, overlaps & C3/C4 audits."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W3_DIR = Path(__file__).resolve().parent
W2_DIR = W3_DIR.parent / "w2_patterns"
S5_DIR = W3_DIR.parent.parent / "rd_s5_3tier_nopromote_20261214"
if str(W3_DIR) not in sys.path:
    sys.path.insert(0, str(W3_DIR))
if str(S5_DIR / "transient_26h2") not in sys.path:
    sys.path.insert(0, str(S5_DIR / "transient_26h2"))

from _w3_s5_loader import build_and_cache_s5_p13  # noqa: E402
from _w3_sub_and_exits import compute_overlap_stats, compute_sub_window_metrics  # noqa: E402
from step1_build_s5_calendar import load_subaccount_ledgers  # noqa: E402
import _common_26h2 as c26  # noqa: E402


WINDOWS = [
    ("P1_21_24", "2021-11-01", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
    ("M3_Live2Y", "2025-02-13", "2026-12-03"),
    ("E25_26", "2025-01-01", "2026-12-11"),
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
]

AMT_REGIMES = [
    ("ALL_AMT", -1e9, 1e9),
    ("GE_1.3T", 1.3, 1e9),
    ("GE_1.7T", 1.7, 1e9),
    ("GE_2.0T", 2.0, 1e9),
    ("B_1.3_2.0T", 1.3, 2.0),
    ("B_1.3_1.7T", 1.3, 1.7),
    ("LT_1.3T", -1e9, 1.3),
]


def _c3_vs_s3only_audit(c3_df: pd.DataFrame) -> None:
    abn = pd.read_parquet(S5_DIR / "transient_26h2/abn12_purify_trades.parquet")
    s3o = abn[abn["ds_zt"].between(3, 5) & abn["open_ret"].between(-0.035 - 1e-9, 0.035 + 1e-9)].copy()
    c3_pairs = set(zip(c3_df["buy_date"].astype(str), c3_df["code6"].astype(str).str.zfill(6)))
    s3_pairs = set(zip(s3o["buy_date"].astype(str), s3o["code6"].astype(str).str.zfill(6)))
    abn_s4 = abn[abn["ds_zt"].between(1, 2) & abn["open_ret"].between(-0.045 - 1e-9, 0.040 + 1e-9)]
    s4_pairs = set(zip(abn_s4["buy_date"].astype(str), abn_s4["code6"].astype(str).str.zfill(6)))
    print(f"\n=== C3 vs S3only / S4_Pure Audit ===")
    print(f"  C3 total={len(c3_df)}, S3only total={len(s3o)}, overlap(C3 & S3only)={len(c3_pairs & s3_pairs)}, overlap(C3 & S4_Pure)={len(c3_pairs & s4_pairs)}")
    s3_26h2 = s3o[s3o["buy_date"] >= "2026-07-01"][["buy_date", "code6", "name", "ds_zt", "real_turn", "min_abn_space", "net_ret_080"]]
    print("  Retired S3only 26H2 trades (all high-turnover >35%):")
    print(s3_26h2.round(4).to_string(index=False))


def _c4_lhb_1d3d_audit(c4_df: pd.DataFrame) -> None:
    lhb = pd.read_parquet(S5_DIR.parent.parent / "backtest/2026-10-20-lhasa/lhb_buy.parquet")
    z = lhb[lhb["OPERATEDEPT_CODE"].astype(str) == "10026937"].copy()
    z["sd"] = z["TRADE_DATE"].astype(str).str[:10]
    z["c6"] = z["SECURITY_CODE"].astype(str).str.zfill(6)
    z["is_3d"] = z["EXPLANATION"].astype(str).str.contains("三日")
    m = c4_df.merge(
        z.groupby(["sd", "c6"])["is_3d"].agg(has_1d=lambda s: bool((~s).any()), has_3d=lambda s: bool(s.any())).reset_index(),
        left_on=["sig_date", "code6"], right_on=["sd", "c6"], how="left",
    )
    print("\n=== C4 (ZYDL) 1D vs 3D LHB Split (2026) ===")
    m26 = m[m["buy_date"] >= "2026-01-01"]
    for lbl, mask in [("1D_list", m26["has_1d"].fillna(False)), ("3D_only", (~m26["has_1d"].fillna(False)) & m26["has_3d"].fillna(False))]:
        sub = m26[mask]
        r = sub["net_ret_080"].to_numpy(float)
        print(f"  {lbl:10s}: n={len(r):3d} WR={(r>0).mean()*100 if len(r) else 0:4.1f}% avg={r.mean()*100 if len(r) else 0:+.2f}% med={np.median(r)*100 if len(r) else 0:+.2f}%")


def main() -> None:
    t0 = time.time()
    cache = build_and_cache_s5_p13()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    s5_cal = pd.read_parquet(W3_DIR / "s5_daily_occupancy_calendar.parquet")
    subs = load_subaccount_ledgers()

    # Build s_high pool from cache v2_p13 + v3_clean
    v_all = pd.concat([cache["v2_p13"], cache["v3_clean"]], ignore_index=True)
    s_high_df = v_all[v_all["sid"] == "s_high"].copy()
    ref_ledgers = {
        "s_high": s_high_df,
        "s_abn12": subs["sub_abn12"],
        "s_duli4b": subs["sub_duli4b"],
        "Core30": subs["sub_core30"],
        "s_5ban": subs["sub_5ban"],
        "s_duli20cm": subs["sub_duli20cm"],
    }

    df_all = pd.read_parquet(W2_DIR / "top_candidates_trades.parquet")
    cands = [
        ("C1_DeepDip", df_all[df_all["pattern_id"] == "C1_FamA_20cm_DeepDip_ZT93"].copy()),
        ("C1b_DeepDipBroad", df_all[df_all["pattern_id"] == "C1b_FamA_20cm_DeepDip_Broad"].copy()),
        ("C3_AbnCtrl_Full", df_all[df_all["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"].copy()),
        ("C3_AbnCtrl_A14", df_all[(df_all["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C") & df_all["a14_pass"]].copy()),
        ("C4_ZYDL_Flat", df_all[df_all["pattern_id"] == "C4_FamE_ZYDL_FlatOpen_T3C"].copy()),
        ("C2b_PlatGap", df_all[df_all["pattern_id"] == "C2b_FamB_All_Plat_VolExp_Gap"].copy()),
        ("C5_TGB_Bull", df_all[df_all["pattern_id"] == "C5_FamF_TGB_CoreBull_NoBear"].copy()),
        ("C4b_ZYDL_Dip", df_all[df_all["pattern_id"] == "C4b_FamE_ZYDL_DropDip_T1C"].copy()),
    ]

    _c3_vs_s3only_audit(cands[2][1])
    _c4_lhb_1d3d_audit(cands[4][1])

    rows = []
    ov_rows = []
    for cname, cdf in cands:
        ov = compute_overlap_stats(cdf, s5_cal, ref_ledgers)
        ov["f064_pair_n"] = int(cdf["is_f064_pool"].fillna(False).sum()) if "is_f064_pool" in cdf.columns else 0
        ov["f064_pair_pct"] = round(100.0 * ov["f064_pair_n"] / max(len(cdf), 1), 1)
        ov["cand"] = cname
        ov_rows.append(ov)

        # 1-slot & 2-slot across 7 windows
        for n_slots in (1, 2):
            for wnm, lo, hi in WINDOWS:
                st = compute_sub_window_metrics(cdf, cal, c3_ret, lo, hi, n_slots=n_slots, lock_same_stock=True)
                rows.append({"cand": cname, "slice_type": f"WIN_S{n_slots}", "slice": wnm, **st})

        # 3-tier turnover switches (1-slot) on ALL_5Y and E25_26
        for ptag, lo, hi in [("ALL_5Y", "2021-11-01", "2026-12-11"), ("E25_26", "2025-01-01", "2026-12-11")]:
            for rnm, alo, ahi in AMT_REGIMES:
                sub_r = cdf[(cdf["t1_mkt_t"] >= alo) & (cdf["t1_mkt_t"] < ahi)].copy()
                st = compute_sub_window_metrics(sub_r, cal, c3_ret, lo, hi, n_slots=1, lock_same_stock=True)
                rows.append({"cand": cname, "slice_type": f"AMT_{ptag}", "slice": rnm, **st})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(W3_DIR / "track2_subaccount_results.csv", index=False)
    ov_df = pd.DataFrame(ov_rows)
    ov_df.to_csv(W3_DIR / "track2_overlaps.csv", index=False)
    print(f"\n[TRACK 2 DONE in {time.time()-t0:.1f}s] rows={len(out_df)}")
    print("\n=== OVERLAP AUDIT ===")
    print(ov_df[["cand", "n_cand", "in_s5_idle_n", "in_s5_idle_pct", "ov_s_high_pair_pct", "ov_s_abn12_pair_pct", "ov_s_duli4b_pair_pct", "ov_Core30_pair_pct", "f064_pair_pct"]].to_string(index=False))
    print("\n=== 1-SLOT vs 2-SLOT SUMMARY (P1/P2/P3/P4/E25_26) ===")
    sw = out_df[out_df["slice_type"].isin(["WIN_S1", "WIN_S2"]) & out_df["slice"].isin(["P1_21_24", "P2_2025", "P3_2026", "P4_26H2", "E25_26", "ALL_5Y"])]
    print(sw[["cand", "slice_type", "slice", "pool_n", "exec_n", "wr%", "dew_avg80%", "nav_80x", "nav_120x", "nav_150x", "exTop1_80x", "exTop1_stock_80x", "mdd_80%"]].to_string(index=False))
    print("\n=== TURNOVER REGIME SWITCHES (1-SLOT E25_26) ===")
    sa = out_df[out_df["slice_type"] == "AMT_E25_26"]
    print(sa[["cand", "slice", "exec_n", "wr%", "dew_avg80%", "nav_80x", "nav_120x", "mdd_80%"]].to_string(index=False))


if __name__ == "__main__":
    main()



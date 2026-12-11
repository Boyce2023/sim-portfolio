#!/opt/homebrew/bin/python3.13
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_c_swing_3_5d")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import w1c_data_hub as hub  # noqa: E402
import w1c_exec_eval as ev  # noqa: E402


def _eval_mask_ew(
    label: str, mask: np.ndarray, df: pd.DataFrame, px: dict[str, Any],
    i1_cut: int, c3_crash_dates: set[str], exit_mode: str = "D3",
) -> dict[str, Any]:
    dates = px["dates"][: i1_cut + 1]
    c300 = px["c300_c"][: i1_cut + 1]
    tie = df["amt_pct_rk"].fillna(0.0).to_numpy(np.float64) * 1e-2 + df["ret20_pct_rk"].fillna(0.0).to_numpy(np.float64) * 1e-3
    sc = np.where(mask, 100.0, -1e9)
    pool = ev.build_pool_by_ent(df, mask, sc, tie, i1_cut)
    row: dict[str, Any] = {"Contrast": label, "Exit": exit_mode, "nDays_ISVAL": len(pool)}

    for bps in (30, 80, 120):
        dr, hf, tr_df = ev.eval_ew_pool(px, df, pool, exit_mode, -0.01, float(bps), i1_cut, max_per_day=999, excl_924=True)
        for wnm, lo, hi, ex924 in [
            ("IS", "2021-01-04", "2023-12-31", True),
            ("VAL", "2024-01-01", "2025-12-31", True),
            ("VAL_FULL", "2024-01-01", "2025-12-31", False),
        ]:
            m = ev.slice_metrics(dates, dr, hf, c300, tr_df, lo, hi, excl_924=ex924)
            row[f"{wnm}_{bps}_mult"] = m["mult"]
            row[f"{wnm}_{bps}_mean%"] = m["mean_ret_pct"]
            row[f"{wnm}_{bps}_wr%"] = m["wr_pct"]
            row[f"{wnm}_{bps}_xs300"] = m["ex300_pct"]
            if bps == 80:
                row[f"{wnm}_n"] = m["n"]
                # Daily EW stats stripping top-5 crowded days & CSI300 crash days
                if not tr_df.empty:
                    sub = tr_df[(tr_df["entry_date"] >= lo) & (tr_df["entry_date"] <= hi)].copy()
                    if ex924:
                        sub = sub[~((sub["entry_date"] >= ev.CUTOFF_924_LO) & (sub["entry_date"] <= ev.CUTOFF_924_HI))]
                    d_grp = sub.groupby("entry_date").agg(n=("ret", "count"), r=("ret", "mean"))
                    top5_crowd = set(d_grp.sort_values("n", ascending=False).head(5).index)
                    clean_d = d_grp[~d_grp.index.isin(top5_crowd) & ~d_grp.index.isin(c3_crash_dates)]
                    row[f"{wnm}_80_day_mean%"] = round(float(d_grp["r"].mean() * 100.0), 3) if len(d_grp) else 0.0
                    row[f"{wnm}_80_strip_mean%"] = round(float(clean_d["r"].mean() * 100.0), 3) if len(clean_d) else 0.0
                    row[f"{wnm}_80_strip_mult"] = round(float(np.prod(1.0 + clean_d["r"].to_numpy())), 4) if len(clean_d) else 1.0
                    row[f"{wnm}_nDays"] = int(len(d_grp))
                else:
                    row[f"{wnm}_80_day_mean%"] = 0.0
                    row[f"{wnm}_80_strip_mean%"] = 0.0
                    row[f"{wnm}_80_strip_mult"] = 1.0
                    row[f"{wnm}_nDays"] = 0
    return row


def main() -> None:
    t0 = time.time()
    px = hub.load_exec_px("2026-12-10")
    df_all = hub.build_mother_pool(px, "2026-12-10", use_cache=True)

    # STRICT TEMPORAL LOCK: IS (2021-2023) + VAL (2024-2025) ONLY — ZERO 2026 PEERING!
    cut_val = "2025-12-31"
    i1_cut = int(np.searchsorted(px["dates"], cut_val, side="right")) - 1
    df = df_all[df_all["date"] <= cut_val].reset_index(drop=True)
    del df_all

    # CSI300 crash days (daily drop <= -2.0% on signal date S or entry date S+1)
    c300 = px["c300_c"][: i1_cut + 1]
    c3_ret = np.zeros_like(c300)
    c3_ret[1:] = c300[1:] / np.maximum(c300[:-1], 1e-6) - 1.0
    crash_idx = np.flatnonzero(c3_ret <= -0.02)
    c3_crash_dates = {str(px["dates"][i]) for i in crash_idx} | {str(px["dates"][min(i + 1, i1_cut)]) for i in crash_idx}

    is_zt = df["is_zt"].fillna(0).to_numpy(np.int8) == 1
    is20 = df["is_20cm"].to_numpy(np.int8) == 1
    amt_rk = df["amt_pct_rk"].fillna(0).to_numpy(np.float64)
    r20_rk = df["ret20_pct_rk"].fillna(0).to_numpy(np.float64)
    r20 = df["ret_20d"].fillna(0).to_numpy(np.float64)
    r1 = df["ret"].fillna(0).to_numpy(np.float64)
    dm20 = df["dist_ma20"].fillna(-99).to_numpy(np.float64)
    dd20 = df["dd_from_20d_high"].fillna(-99).to_numpy(np.float64)
    zt20 = df["zt_cnt_20d"].fillna(0).to_numpy(np.float64)
    avm = df["avm20"].fillna(0).to_numpy(np.float64)
    prev_avm = df["prev_avm20"].fillna(0).to_numpy(np.float64)
    rfm = df["rfm_yi"].fillna(999).to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].fillna(99).to_numpy(np.float64)
    adv = df["adv_pct"].fillna(50).to_numpy(np.float64)

    # Core #3-like momentum pullback base (broad enough for clean contrasts)
    base_core = (amt_rk >= 0.85) & (r20_rk >= 0.94) & (dm20 > 0.0) & (dd20 >= -0.15) & (dd20 <= -0.01) & (zt20 >= 1)
    base_strict = (amt_rk >= 0.85) & (r20_rk >= 0.97) & (dm20 > 0.05) & (dd20 >= -0.12) & (dd20 <= -0.015) & (zt20 >= 1)
    cont_vol = (prev_avm >= 1.2) & (avm >= 1.5)
    first_surge = (prev_avm < 1.5) & (avm >= 1.8)
    shrink_vol = avm < 1.2

    tests: list[tuple[str, np.ndarray, str]] = [
        # (a) Non-ZT vs Prior-ZT
        ("A1_BaseCore_All", base_core, "D3"),
        ("A2_BaseCore_NonZT", base_core & (~is_zt), "D3"),
        ("A3_BaseCore_PriorZT", base_core & is_zt, "D3"),
        ("A4_BaseStrict_NonZT", base_strict & (~is_zt), "D3"),
        ("A5_BaseStrict_PriorZT", base_strict & is_zt, "D3"),
        ("A6_BaseCore_NonZT_D5", base_core & (~is_zt), "D5"),
        ("A7_BaseCore_PriorZT_D5", base_core & is_zt, "D5"),
        # (b) Continuous volume vs First-day sudden surge (inside Non-ZT & All)
        ("B1_NonZT_ContVol", base_core & (~is_zt) & cont_vol, "D3"),
        ("B2_NonZT_FirstSurge", base_core & (~is_zt) & first_surge, "D3"),
        ("B3_NonZT_ShrinkVol", base_core & (~is_zt) & shrink_vol, "D3"),
        ("B4_All_ContVol", base_core & cont_vol, "D3"),
        ("B5_All_FirstSurge", base_core & first_surge, "D3"),
        ("B6_NonZT_ContVol_D5", base_core & (~is_zt) & cont_vol, "D5"),
        ("B7_NonZT_FirstSurge_D5", base_core & (~is_zt) & first_surge, "D5"),
        # (c) 10cm vs 20cm & open-gap zones (on NonZT & NonZT+ContVol)
        ("C1_NonZT_10cm", base_core & (~is_zt) & (~is20), "D3"),
        ("C2_NonZT_20cm", base_core & (~is_zt) & is20, "D3"),
        ("C3_NonZT_ContVol_10cm", base_core & (~is_zt) & cont_vol & (~is20), "D3"),
        ("C4_NonZT_ContVol_20cm", base_core & (~is_zt) & cont_vol & is20, "D3"),
        ("C5_Gap_M35_P05", base_core & (~is_zt) & (gap >= -3.5) & (gap <= 0.5), "D3"),
        ("C6_Gap_M25_P10", base_core & (~is_zt) & (gap >= -2.5) & (gap <= 1.0), "D3"),
        ("C7_Gap_M40_P20", base_core & (~is_zt) & (gap >= -4.0) & (gap <= 2.0), "D3"),
        ("C8_Gap_Up_P10_P45", base_core & (~is_zt) & (gap > 1.0) & (gap <= 4.5), "D3"),
        ("C9_Gap_DeepDown_LT_M35", base_core & (~is_zt) & (gap < -3.5), "D3"),
        ("C10_ContVol_Gap_M35_P05", base_core & (~is_zt) & cont_vol & (gap >= -3.5) & (gap <= 0.5), "D3"),
        ("C11_ContVol_Gap_M40_P20", base_core & (~is_zt) & cont_vol & (gap >= -4.0) & (gap <= 2.0), "D3"),
        # (d) Breadth gate (W1_D: adv_pct on signal date S) + mcap + pullbacks
        ("D1_NonZT_AdvGE30", base_core & (~is_zt) & (adv >= 30.0), "D3"),
        ("D2_NonZT_AdvGE35", base_core & (~is_zt) & (adv >= 35.0), "D3"),
        ("D3_NonZT_AdvGE40", base_core & (~is_zt) & (adv >= 40.0), "D3"),
        ("D4_NonZT_AdvLT30", base_core & (~is_zt) & (adv < 30.0), "D3"),
        ("D5_ContVol_AdvGE35", base_core & (~is_zt) & cont_vol & (adv >= 35.0), "D3"),
        ("D6_NonZT_Ret1Neg", base_core & (~is_zt) & (r1 <= 0.0), "D3"),
        ("D7_NonZT_Ret1Pos", base_core & (~is_zt) & (r1 > 0.0), "D3"),
        ("D8_NonZT_RFM_LT60", base_core & (~is_zt) & (rfm <= 60.0), "D3"),
        ("D9_NonZT_RFM_GT60", base_core & (~is_zt) & (rfm > 60.0), "D3"),
        ("D10_NonZT_DM20_GE15", base_core & (~is_zt) & (dm20 >= 0.15), "D3"),
        ("D11_NonZT_DM20_0_15", base_core & (~is_zt) & (dm20 > 0.0) & (dm20 < 0.15), "D3"),
    ]

    rows = [_eval_mask_ew(lbl, m, df, px, i1_cut, c3_crash_dates, exm) for lbl, m, exm in tests]
    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "step1_anatomy_isval.csv", index=False)

    show = [
        "Contrast", "Exit", "IS_n", "IS_80_mult", "IS_80_day_mean%", "IS_80_strip_mean%", "IS_120_mult",
        "VAL_n", "VAL_80_mult", "VAL_80_day_mean%", "VAL_80_strip_mean%", "VAL_120_mult", "VAL_FULL_80_mult",
    ]
    print(f"=== STEP 1 UNBIASED ANATOMY (IS 21-23 & VAL 24-25 ONLY, elapsed={time.time()-t0:.1f}s) ===")
    print(res_df[show].to_string(index=False))


if __name__ == "__main__":
    main()

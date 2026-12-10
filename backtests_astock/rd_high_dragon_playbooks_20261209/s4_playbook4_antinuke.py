#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""s4_playbook4_antinuke.py — Playbook 4: Old high-dragon extreme crash / limit-down anti-nuclear vs ordinary bleed."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_high_dragon_playbooks_20261209")
sys.path.insert(0, str(OUT_DIR))
import _hd_common as hdc  # noqa: E402


def main() -> None:
    df = pd.read_parquet(hdc.CACHE_DIR / "hd_candidates_enriched.parquet")
    base_ok = (
        (~df["open_zt"].astype(bool))
        & (~df["open_dt"].astype(bool))
        & (df["open_ret"] > -0.095)
        & (df["t1_amt_yi"] >= 5.0)
        & df["d2_oc"].notna()
    )
    hd4 = base_ok & (df["t1_max_streak_20d"] >= 4) & df["t1_days_since_last_zt"].between(1, 10)
    hd4_clean = hd4 & (~df["t1_zdjk_active"].astype(bool)) & (~df["t1_tox_90d"].astype(bool))

    # Also test amt>=3 when max_amt_20d>=8 (shrunken lock-down limit-down)
    base_shrk = (
        (~df["open_zt"].astype(bool))
        & (~df["open_dt"].astype(bool))
        & (df["open_ret"] > -0.095)
        & (df["t1_max_amt_20d"] >= 8.0) & (df["t1_amt_yi"] >= 2.0)
        & (df["t1_max_streak_20d"] >= 4) & df["t1_days_since_last_zt"].between(1, 10)
        & df["d2_oc"].notna()
    )

    rules = [
        # Extreme Anti-Nuclear setups
        ("01_HD4_BigDn2d(2x<=-5%)", hd4 & (df["t1_big_dn_cnt_2d"] >= 2)),
        ("02_HD4_Crash2d(<=-14%)", hd4 & (df["t1_neg_cnt_2d"] == 2) & (df["t1_ret_2d"] <= -0.14)),
        ("03_HD4_Crash3d(<=-20%)", hd4 & (df["t1_neg_cnt_3d"] == 3) & (df["t1_ret_3d"] <= -0.20)),
        ("04_HD4_AnyDT3d(>=1DT)", hd4 & (df["t1_dt_cnt_3d"] >= 1)),
        ("05_HD4_T1_DT(YesterdayDT)", hd4 & df["t1_is_dt"].astype(bool)),
        ("06_HD4_2DT_3d(>=2DT)", hd4 & (df["t1_dt_cnt_3d"] >= 2)),
        ("07_HD4_ShrkAmt_T1_DT", base_shrk & df["t1_is_dt"].astype(bool)),
        ("08_HD4_AnyDT3d_NoZDJK", hd4_clean & (df["t1_dt_cnt_3d"] >= 1)),
        # Open auction states on extreme selloff (Crash2d or AnyDT3d)
        ("09_HD4_Ext_Open_NoNuke(-5..+4.5)", hd4 & ((df["t1_dt_cnt_3d"] >= 1) | (df["t1_ret_2d"] <= -0.14)) & df["open_ret"].between(-0.05, 0.045)),
        ("10_HD4_Ext_RZQ_HiOpen(0..+5)", hd4 & ((df["t1_dt_cnt_3d"] >= 1) | (df["t1_ret_2d"] <= -0.14)) & df["open_ret"].between(0.0, 0.05)),
        ("11_HD4_Ext_LowNoNuke(-5..0)", hd4 & ((df["t1_dt_cnt_3d"] >= 1) | (df["t1_ret_2d"] <= -0.14)) & df["open_ret"].between(-0.05, 0.0)),
        ("12_HD4_Ext_DeepPry(-9.5..-5)", hd4 & ((df["t1_dt_cnt_3d"] >= 1) | (df["t1_ret_2d"] <= -0.14)) & df["open_ret"].between(-0.094, -0.05)),
        ("13_HD4_T1DT_RZQ(open>=-3%)", hd4 & df["t1_is_dt"].astype(bool) & df["open_ret"].between(-0.03, 0.05)),
        ("14_HD4_T1DT_Pry(-9.4..-3%)", hd4 & df["t1_is_dt"].astype(bool) & df["open_ret"].between(-0.094, -0.03)),
        ("15_HD4_Ext_Plus_Ice3", hd4 & ((df["t1_dt_cnt_3d"] >= 1) | (df["t1_ret_2d"] <= -0.14)) & (df["mkt_ice_3d_max"] >= 3)),
        ("16_HD4_Ext_NoIce(ice==0)", hd4 & ((df["t1_dt_cnt_3d"] >= 1) | (df["t1_ret_2d"] <= -0.14)) & (df["mkt_ice_3d_max"] == 0)),
        ("17_HD4_Ext_OpenGtT1Ret", hd4 & ((df["t1_dt_cnt_3d"] >= 1) | (df["t1_ret_2d"] <= -0.14)) & (df["open_ret"] > df["t1_ret"])),
        # Controls: Ordinary bleed / weak streak
        ("C1_Ctrl_Weak1to2_Crash2d", base_ok & df["t1_max_streak_20d"].isin([1, 2]) & (df["t1_neg_cnt_2d"] == 2) & (df["t1_ret_2d"] <= -0.14)),
        ("C2_Ctrl_Weak1to2_T1DT", base_ok & df["t1_max_streak_20d"].isin([1, 2]) & df["t1_is_dt"].astype(bool)),
        ("C3_Ctrl_HD4_GradualBleed(0DT)", hd4 & (df["t1_neg_cnt_3d"] == 3) & (df["t1_dt_cnt_3d"] == 0) & (df["t1_ret_3d"] > -0.15)),
        ("C4_Ctrl_HD4_1dDropOnly", hd4 & (df["t1_ret"] <= -0.05) & (df["t1_prev1_ret"] >= 0.0)),
    ]

    rows = []
    for rc, hc, htag in [("d2_oc", "hs_d2_oc", "D2"), ("ret_zt_ride", "hs_zt_ride", "ZTRide"), ("d5_oc", "hs_d5_oc", "D5")]:
        for nm, m in rules:
            for pn, lo, hi in hdc.PERIODS_4:
                pm = (df["buy_d"] >= lo) & (df["buy_d"] <= hi)
                rows.append(hdc.eval_slice(df[m & pm], rc, hc, f"{htag}_{nm}", pn))
    pd.DataFrame(rows).to_csv(OUT_DIR / "p4_antinuke_4periods.csv", index=False)
    print("Playbook 4 analysis saved.", flush=True)


if __name__ == "__main__":
    main()

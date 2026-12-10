#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""s1_playbook1_abn.py — Playbook 1: Abn_le12_WithReg anatomy, exits, plateau & IS(21-25)->OOS(26) selection test."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_high_dragon_playbooks_20261209")
sys.path.insert(0, str(OUT_DIR))
import _hd_common as hdc  # noqa: E402


def eval_grid(df: pd.DataFrame, rules: list[tuple[str, pd.Series]], periods: list, ret_col: str = "d2_oc", hs_col: str = "hs_d2_oc") -> pd.DataFrame:
    rows = []
    for nm, m in rules:
        for pn, lo, hi in periods:
            pm = (df["buy_d"] >= lo) & (df["buy_d"] <= hi)
            rows.append(hdc.eval_slice(df[m & pm], ret_col, hs_col, nm, pn))
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(hdc.CACHE_DIR / "hd_candidates_enriched.parquet")
    # Exact Abn_le12_WithReg base from s3b (note s3b did NOT exclude t1_zdjk_active in p_brk, check both!)
    p_brk = (
        (df["t1_max_streak_20d"] >= 3)
        & df["t1_days_since_last_zt"].between(1, 5)
        & (df["t1_amt_yi"] >= 8.0)
        & (~df["open_zt"].astype(bool))
        & df["open_ret"].between(-0.055, 0.045)
        & df["d2_oc"].notna()
    )
    abn12_raw = p_brk & (df["t1_min_abn_space"] <= 12.0) & (df["t1_reg_risk_10d"] > 0)
    abn12_nozd = abn12_raw & (~df["t1_zdjk_active"].astype(bool))
    pure_risk = abn12_nozd & (df["t1_reg_letter_10d"] == 0)

    # 1. Core structure & 4-period audit
    rules_core = [
        ("01_Abn12_WithReg_Raw(s3b)", abn12_raw),
        ("02_Abn12_WithReg_NoZDJK", abn12_nozd),
        ("03_PureRisk_NoLetter(letter==0)", pure_risk),
        ("04_WithLetter(letter>0)", abn12_nozd & (df["t1_reg_letter_10d"] > 0)),
        ("05_PureRisk_NoTox90", pure_risk & (~df["t1_tox_90d"].astype(bool))),
        ("06_NoZDJK_TrueYin(t1_ret<0)", abn12_nozd & (df["t1_ret"] < 0)),
        ("07_NoZDJK_IntradayGreen(intra<=0)", abn12_nozd & (df["t1_intraday_ret"] <= 0)),
        ("08_NoZDJK_BothNeg(ret<0&intra<=0)", abn12_nozd & (df["t1_ret"] < 0) & (df["t1_intraday_ret"] <= 0)),
        ("09_NoZDJK_RedDiv(intra>0)", abn12_nozd & (df["t1_intraday_ret"] > 0)),
        ("10_NoZDJK_RedDay(t1_ret>=0)", abn12_nozd & (df["t1_ret"] >= 0)),
        ("11_NoZDJK_dsZT==1", abn12_nozd & (df["t1_days_since_last_zt"] == 1)),
        ("12_NoZDJK_dsZT_2to5", abn12_nozd & df["t1_days_since_last_zt"].between(2, 5)),
        ("13_PureRisk_dsZT==1", pure_risk & (df["t1_days_since_last_zt"] == 1)),
        ("14_PureRisk_dsZT_2to5", pure_risk & df["t1_days_since_last_zt"].between(2, 5)),
        ("15_PureRisk_TrueYin", pure_risk & (df["t1_ret"] < 0)),
        ("16_PureRisk_RedDiv", pure_risk & (df["t1_intraday_ret"] > 0)),
        ("17_Plat_Abn<=8", p_brk & (~df["t1_zdjk_active"].astype(bool)) & (df["t1_min_abn_space"] <= 8.0) & (df["t1_reg_risk_10d"] > 0)),
        ("18_Plat_Abn<=10", p_brk & (~df["t1_zdjk_active"].astype(bool)) & (df["t1_min_abn_space"] <= 10.0) & (df["t1_reg_risk_10d"] > 0)),
        ("19_Plat_Abn<=12", abn12_nozd),
        ("20_Plat_Abn<=15", p_brk & (~df["t1_zdjk_active"].astype(bool)) & (df["t1_min_abn_space"] <= 15.0) & (df["t1_reg_risk_10d"] > 0)),
        ("21_Abn_0to6(ApproachingTight)", p_brk & (~df["t1_zdjk_active"].astype(bool)) & df["t1_min_abn_space"].gt(0.0) & df["t1_min_abn_space"].le(6.0) & (df["t1_reg_risk_10d"] > 0)),
        ("22_Abn_6to12(ApproachingMid)", p_brk & (~df["t1_zdjk_active"].astype(bool)) & df["t1_min_abn_space"].gt(6.0) & df["t1_min_abn_space"].le(12.0) & (df["t1_reg_risk_10d"] > 0)),
        ("23_Abn_le0(TriggeredAlready)", p_brk & (~df["t1_zdjk_active"].astype(bool)) & (df["t1_min_abn_space"] <= 0.0) & (df["t1_reg_risk_10d"] > 0)),
    ]
    res_core = eval_grid(df, rules_core, hdc.PERIODS_4)
    res_core.to_csv(OUT_DIR / "p1_abn_anatomy_4periods.csv", index=False)

    # 2. Exit comparisons (D1, D2_raw, D2_defer, ZT-ride, ZT-ride_93, D3_defer, D5_defer)
    ex_rows = []
    for base_nm, m_base in [("Abn12_NoZDJK", abn12_nozd), ("PureRisk_NoLetter", pure_risk)]:
        for ex_nm, rc, hc in [
            ("D1_close", "d1_oc", "hs_d1_oc"),
            ("D2_raw", "d2_oc", "hs_d2_oc"),
            ("D2_defer", "ret_d2_defer", "hs_d2_defer"),
            ("ZT_ride", "ret_zt_ride", "hs_zt_ride"),
            ("ZT_ride_93", "ret_zt_ride_93", "hs_zt_ride_93"),
            ("D3_defer", "ret_d3_defer", "hs_d3_defer"),
            ("D5_defer", "ret_d5_defer", "hs_d5_defer"),
        ]:
            for pn, lo, hi in hdc.PERIODS_4:
                pm = (df["buy_d"] >= lo) & (df["buy_d"] <= hi)
                ex_rows.append(hdc.eval_slice(df[m_base & pm], rc, hc, f"{base_nm}_{ex_nm}", pn))
    res_ex = pd.DataFrame(ex_rows)
    res_ex.to_csv(OUT_DIR / "p1_abn_exits_4periods.csv", index=False)


    # 3. IS (2021-2025) -> OOS (2026) Single-Factor Selection Scan on Abn12_NoZDJK
    sub_base = df[abn12_nozd].copy()
    sub_base.to_parquet(hdc.CACHE_DIR / "p1_abn12_trades_full.parquet", index=False)

    f1_defs = [
        ("00_BASE_Abn12_NoZDJK", pd.Series(True, index=sub_base.index)),
        ("F01_PureRisk(letter==0)", sub_base["t1_reg_letter_10d"] == 0),
        ("F02_NoTox90", ~sub_base["t1_tox_90d"].astype(bool)),
        ("F03_TrueYin(t1_ret<0)", sub_base["t1_ret"] < 0),
        ("F04_IntraGreen(intra<=0)", sub_base["t1_intraday_ret"] <= 0),
        ("F05_RedDiv(intra>0)", sub_base["t1_intraday_ret"] > 0),
        ("F06_dsZT==1", sub_base["t1_days_since_last_zt"] == 1),
        ("F07_dsZT_2to5", sub_base["t1_days_since_last_zt"].between(2, 5)),
        ("F08_MaxStreak>=4", sub_base["t1_max_streak_20d"] >= 4),
        ("F09_MaxStreak>=5", sub_base["t1_max_streak_20d"] >= 5),
        ("F10_Abn_0to12", sub_base["t1_min_abn_space"] > 0.0),
        ("F11_Abn_0to6", sub_base["t1_min_abn_space"].gt(0.0) & sub_base["t1_min_abn_space"].le(6.0)),
        ("F12_Abn_le0", sub_base["t1_min_abn_space"] <= 0.0),
        ("F13_Abn_le8", sub_base["t1_min_abn_space"] <= 8.0),
        ("F14_Open_-4.5_to_+2.5", sub_base["open_ret"].between(-0.045, 0.025)),
        ("F15_Open_-3_to_+3", sub_base["open_ret"].between(-0.03, 0.03)),
        ("F16_Open_Green(<0)", sub_base["open_ret"] < 0.0),
        ("F17_Open_Ge_m2(>=-2%)", sub_base["open_ret"] >= -0.02),
        ("F18_Open_Gt_T1Ret", sub_base["open_ret"] > sub_base["t1_ret"]),
        ("F19_RealTurn<=35%", sub_base["t1_real_turn_pct"] <= 35.0),
        ("F20_RealTurn<=45%", sub_base["t1_real_turn_pct"] <= 45.0),
        ("F21_Turn<=35%", sub_base["t1_turn_pct"] <= 35.0),
        ("F22_Amt>=12yi", sub_base["t1_amt_yi"] >= 12.0),
        ("F23_Amt>=15yi", sub_base["t1_amt_yi"] >= 15.0),
        ("F24_Abps>=10", sub_base["t1_abps"] >= 10.0),
        ("F25_Abps>=15", sub_base["t1_abps"] >= 15.0),
        ("F26_LHB_Youzi>0", sub_base["t1_lhb_youzi_3d"] > 0),
        ("F27_LHB_Inst>0", sub_base["t1_lhb_inst_3d"] > 0),
        ("F28_LHB_Lasa<20%", sub_base["t1_lhb_lasa_max_3d"].fillna(0) < 20.0),
        ("F29_LowerShadow>=2%", sub_base["t1_lower_shadow"] >= 0.02),
        ("F30_NotZT_Broken(~t1_zt)", ~sub_base["t1_is_zt"].astype(bool)),
        ("F31_Broken_And_NoTox", (~sub_base["t1_is_zt"].astype(bool)) & (~sub_base["t1_tox_90d"].astype(bool))),
    ]
    sel_d2 = eval_grid(sub_base, f1_defs, hdc.IS_OOS_2, "d2_oc", "hs_d2_oc")
    sel_zt = eval_grid(sub_base, f1_defs, hdc.IS_OOS_2, "ret_zt_ride", "hs_zt_ride")
    sel_d2.to_csv(OUT_DIR / "p1_selection_1f_d2.csv", index=False)
    sel_zt.to_csv(OUT_DIR / "p1_selection_1f_ztride.csv", index=False)

    # 4. Pre-registered Clean 2-3 Factor Combos (evaluated IS 21-25 vs OOS 2026)
    m_pure = (sub_base["t1_reg_letter_10d"] == 0) & (~sub_base["t1_tox_90d"].astype(bool))
    combos = [
        ("C0_PureNoTox", m_pure),
        ("C1_Pure_Abn0to12", m_pure & (sub_base["t1_min_abn_space"] > 0)),
        ("C2_Pure_OpenGe_m2", m_pure & (sub_base["open_ret"] >= -0.02)),
        ("C3_Pure_Amt12_OpenGe_m2", m_pure & (sub_base["t1_amt_yi"] >= 12.0) & (sub_base["open_ret"] >= -0.02)),
        ("C4_Pure_Strk4_OpenGe_m2", m_pure & (sub_base["t1_max_streak_20d"] >= 4) & (sub_base["open_ret"] >= -0.02)),
        ("C5_Pure_Broken_OpenGe_m2", m_pure & (~sub_base["t1_is_zt"].astype(bool)) & (sub_base["open_ret"] >= -0.02)),
        ("C6_Pure_Open_m3_p3", m_pure & sub_base["open_ret"].between(-0.03, 0.03)),
        ("C7_Pure_Abps10_NoLasa20", m_pure & (sub_base["t1_abps"] >= 10.0) & (sub_base["t1_lhb_lasa_max_3d"].fillna(0) < 20.0)),
        ("C8_Pure_Abnle8_Open_m45_p25", m_pure & (sub_base["t1_min_abn_space"] <= 8.0) & sub_base["open_ret"].between(-0.045, 0.025)),
        ("C9_NoZDJK_Strk4_Amt12", (sub_base["t1_max_streak_20d"] >= 4) & (sub_base["t1_amt_yi"] >= 12.0)),
        ("C10_NoZDJK_Broken_NoTox_Abps10", (~sub_base["t1_is_zt"].astype(bool)) & (~sub_base["t1_tox_90d"].astype(bool)) & (sub_base["t1_abps"] >= 10.0)),
        ("C11_Pure_TrueYin_OpenGtRet", m_pure & (sub_base["t1_ret"] < 0) & (sub_base["open_ret"] > sub_base["t1_ret"])),
        ("C12_Pure_ds1_OpenGe_m2", m_pure & (sub_base["t1_days_since_last_zt"] == 1) & (sub_base["open_ret"] >= -0.02)),
    ]
    c_d2 = eval_grid(sub_base, combos, hdc.IS_OOS_2, "d2_oc", "hs_d2_oc")
    c_zt = eval_grid(sub_base, combos, hdc.IS_OOS_2, "ret_zt_ride", "hs_zt_ride")
    c_d2.to_csv(OUT_DIR / "p1_selection_combos_d2.csv", index=False)
    c_zt.to_csv(OUT_DIR / "p1_selection_combos_ztride.csv", index=False)
    print("Playbook 1 analysis saved.", flush=True)


if __name__ == "__main__":
    main()

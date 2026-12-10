#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""s3_playbook3_pullback_a2.py — Playbook 3: High-dragon pullback/2nd-wave + astock2 mainline & anti-guba filters."""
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
    base_pb = (
        (df["t1_max_streak_20d"] >= 3)
        & df["t1_days_since_last_zt"].between(2, 10)
        & (df["t1_amt_yi"] >= 8.0)
        & (~df["open_zt"].astype(bool))
        & (~df["t1_zdjk_active"].astype(bool))
        & df["open_ret"].between(-0.055, 0.045)
        & df["d2_oc"].notna()
    )
    ma5 = base_pb & df["t1_dist_ma5"].between(-0.05, 0.05)
    ma10 = base_pb & df["t1_dist_ma10"].between(-0.06, 0.06)
    ma5_10 = base_pb & (df["t1_dist_ma5"].between(-0.05, 0.06) | df["t1_dist_ma10"].between(-0.06, 0.06))
    ma5_amt5 = (
        (df["t1_max_streak_20d"] >= 3)
        & df["t1_days_since_last_zt"].between(2, 10)
        & (df["t1_amt_yi"] >= 5.0)
        & (~df["open_zt"].astype(bool))
        & (~df["t1_zdjk_active"].astype(bool))
        & df["open_ret"].between(-0.055, 0.045)
        & df["t1_dist_ma5"].between(-0.05, 0.05)
        & df["d2_oc"].notna()
    )

    f_a2_5y = (df["t1_abps"] >= 8.0) & (df["t1_lhb_inst_cnt60"] >= 2)
    f_mr5 = df["t1_mr_amt_share"] >= 0.05
    f_no_gb = (df["t1_guba_spike"].fillna(1.0) < 3.0) & (df["t1_lhb_lasa_max_3d"].fillna(0.0) < 20.0) & (df["t1_hn_chg_pct"].fillna(0.0) < 10.0)
    f_no_tox = ~df["t1_tox_90d"].astype(bool)

    rules_5y = [
        ("00_Ctrl_MA5_Pure(8yi+)", ma5),
        ("01_Ctrl_MA10_Pure(8yi+)", ma10),
        ("02_Ctrl_MA5or10_Pure(5yi+)", ma5_amt5),
        ("03_MA5_Abps>=8", ma5 & (df["t1_abps"] >= 8.0)),
        ("04_MA5_LhbInstCnt60>=2", ma5 & (df["t1_lhb_inst_cnt60"] >= 2)),
        ("05_MA5_A2Core(abps>=8&inst60>=2)", ma5 & f_a2_5y),
        ("06_MA5or10_A2Core", ma5_10 & f_a2_5y),
        ("07_MA5or10_A2Core_MR>=5%", ma5_10 & f_a2_5y & f_mr5),
        ("08_MA5or10_A2Core_NoGuba", ma5_10 & f_a2_5y & f_no_gb & f_no_tox),
        ("09_MA5or10_A2Core_MR5_NoGuba", ma5_10 & f_a2_5y & f_mr5 & f_no_gb & f_no_tox),
        ("10_MA5or10_A2Core_MR5_Red", ma5_10 & f_a2_5y & f_mr5 & (df["t1_intraday_ret"] > 0)),
        ("11_MA5or10_A2Core_MR5_ShrinkVol", ma5_10 & f_a2_5y & f_mr5 & (df["t1_amt_ratio_5d"] <= 0.90)),
        ("12_MA5or10_A2Core_ds2to5", ma5_10 & f_a2_5y & df["t1_days_since_last_zt"].between(2, 5)),
        ("13_MA5or10_A2Core_ds6to10", ma5_10 & f_a2_5y & df["t1_days_since_last_zt"].between(6, 10)),
        ("14_MA5or10_A2Core_OpenGtRet", ma5_10 & f_a2_5y & (df["open_ret"] > df["t1_ret"])),
    ]
    rows_5y = []
    for rc, hc, htag in [("d2_oc", "hs_d2_oc", "D2"), ("ret_zt_ride", "hs_zt_ride", "ZTRide"), ("d5_oc", "hs_d5_oc", "D5"), ("d10_oc", "hs_d10_oc", "D10")]:
        for nm, m in rules_5y:
            for pn, lo, hi in hdc.PERIODS_4:
                pm = (df["buy_d"] >= lo) & (df["buy_d"] <= hi)
                rows_5y.append(hdc.eval_slice(df[m & pm], rc, hc, f"{htag}_{nm}", pn))
    pd.DataFrame(rows_5y).to_csv(OUT_DIR / "p3_pullback_5y_4periods.csv", index=False)

    # 2025.02 - 2026.12 ZSXQ + MR + Anti-Guba window
    df_z = df[df["buy_d"] >= "2025-02-13"].copy()
    z_pb = (
        (df_z["t1_max_streak_20d"] >= 3)
        & df_z["t1_days_since_last_zt"].between(2, 10)
        & (df_z["t1_amt_yi"] >= 8.0)
        & (~df_z["open_zt"].astype(bool))
        & (~df_z["t1_zdjk_active"].astype(bool))
        & df_z["open_ret"].between(-0.055, 0.045)
        & (df_z["t1_dist_ma5"].between(-0.05, 0.06) | df_z["t1_dist_ma10"].between(-0.06, 0.06))
        & df_z["d2_oc"].notna()
    )
    z_a2 = (df_z["t1_abps"] >= 8.0) & (df_z["t1_lhb_inst_cnt60"] >= 2)
    z_c30 = df_z["t1_zsxq_cnt30"].fillna(0) >= 30
    z_mr5 = df_z["t1_mr_amt_share"] >= 0.05
    z_nogb = (df_z["t1_guba_spike"].fillna(1.0) < 3.0) & (df_z["t1_lhb_lasa_max_3d"].fillna(0.0) < 20.0) & (df_z["t1_hn_chg_pct"].fillna(0.0) < 10.0) & (~df_z["t1_tox_90d"].astype(bool))
    z_noz60 = df_z["eod_all_z60"].fillna(0.0) < 2.5

    periods_z = [
        ("Z1_2025", "2025-02-13", "2025-12-31"),
        ("Z2_26_01_09", "2026-01-01", "2026-09-30"),
        ("Z3_26_1015", "2026-10-15", "2026-12-08"),
        ("Z4_ALL_25_26", "2025-02-13", "2026-12-08"),
    ]
    rules_z = [
        ("Z00_MA5or10_Base", z_pb),
        ("Z01_MA5or10_ZSXQ>=30", z_pb & z_c30),
        ("Z02_MA5or10_MR>=5%", z_pb & z_mr5),
        ("Z03_MA5or10_ZSXQ30_MR5", z_pb & z_c30 & z_mr5),
        ("Z04_MA5or10_A2Core_ZSXQ30_MR5", z_pb & z_a2 & z_c30 & z_mr5),
        ("Z05_MA5or10_A2Core_ZSXQ30_MR5_NoGuba", z_pb & z_a2 & z_c30 & z_mr5 & z_nogb),
        ("Z06_MA5or10_ZSXQ30_MR5_NoGuba_NoZ60", z_pb & z_c30 & z_mr5 & z_nogb & z_noz60),
        ("Z07_MA5or10_A2Core_ZSXQ20_MR5_NoGuba", z_pb & z_a2 & (df_z["t1_zsxq_cnt30"].fillna(0) >= 20) & z_mr5 & z_nogb),
        ("Z08_MA5or10_A2Core_ZSXQ30_NoGuba", z_pb & z_a2 & z_c30 & z_nogb),
        ("Z09_MA5or10_A2Core_ZSXQ30_MR5_Red", z_pb & z_a2 & z_c30 & z_mr5 & z_nogb & (df_z["t1_intraday_ret"] > 0)),
        ("Z10_MA5or10_A2Core_ZSXQ30_MR5_Shrink", z_pb & z_a2 & z_c30 & z_mr5 & z_nogb & (df_z["t1_amt_ratio_5d"] <= 1.0)),
    ]
    rows_z = []
    for rc, hc, htag in [("d2_oc", "hs_d2_oc", "D2"), ("ret_zt_ride", "hs_zt_ride", "ZTRide"), ("d5_oc", "hs_d5_oc", "D5")]:
        for nm, m in rules_z:
            for pn, lo, hi in periods_z:
                pm = (df_z["buy_d"] >= lo) & (df_z["buy_d"] <= hi)
                rows_z.append(hdc.eval_slice(df_z[m & pm], rc, hc, f"{htag}_{nm}", pn))
    pd.DataFrame(rows_z).to_csv(OUT_DIR / "p3_pullback_zsxq25_26.csv", index=False)
    print("Playbook 3 analysis saved.", flush=True)


if __name__ == "__main__":
    main()

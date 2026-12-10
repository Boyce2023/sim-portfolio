#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""s2_playbook2_shigh.py — Playbook 2: s_high reg_risk_10d > 0 anatomy & turn_pct / real_turn > 35% relaxation audit."""
from __future__ import annotations
import pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"
sys.path.insert(0, str(OUT_DIR))
import _hd_common as hdc  # noqa: E402


def audit_live_s_high_41(cand: pd.DataFrame) -> None:
    b = pickle.load(open(SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204/_cache/s41_11strat_datasets.pkl", "rb"))
    sh = b["df80_9"][b["df80_9"]["sid"] == "s_high"].copy()
    sh["buy_date"] = sh["buy_date"].astype(str).str[:10]
    sh["code6"] = sh["code6"].astype(str).str.zfill(6)
    m = sh.merge(
        cand[["buy_d", "code6", "t1_date", "open_ret", "is_zt", "t1_amt_yi", "t1_turn_pct", "t1_real_turn_pct",
              "t1_lock_top10_pct", "t1_reg_risk_10d", "t1_reg_letter_10d", "t1_min_abn_space", "t1_space_10d100",
              "t1_space_30d200", "t1_max_streak_20d", "t1_intraday_ret", "t1_ret"]],
        left_on=["buy_date", "code6"], right_on=["buy_d", "code6"], how="left",
    )
    m["has_reg"] = m["t1_reg_risk_10d"].fillna(0) > 0
    m.to_csv(OUT_DIR / "p2_live_shigh_41_details.csv", index=False)
    print("\n=== LIVE S_HIGH 41 TRADES: reg_risk_10d > 0 vs == 0 ===")
    print(m.groupby(["has_reg", "is_untrig"]).agg(
        n=("net_ret", "count"), mean_80=("net_ret", lambda x: round(x.mean() * 100, 2)),
        wr=("net_ret", lambda x: round((x > 0).mean() * 100, 1)),
        min_abn_med=("t1_min_abn_space", "median"),
    ))
    print("\n--- 8 trades with reg_risk_10d > 0 ---")
    cols = ["buy_date", "code6", "name", "net_ret", "t1_reg_risk_10d", "t1_reg_letter_10d", "t1_min_abn_space", "t1_turn_pct", "t1_real_turn_pct", "is_zt"]
    print(m.loc[m["has_reg"], cols].to_string(index=False))


def test_turnover_relaxation(df: pd.DataFrame) -> None:
    # Build daily market top_streak (D0 = prev1_streak on t1_date!) and Pool A/B approximation
    # On t1_date, stock had prev1_zt == True and prev1_streak >= 4
    # Market D0 max streak on t1_date (among stocks with t1_prev1_streak >= 1)
    d0_max_map = df.groupby("t1_date")["t1_prev1_streak"].max().to_dict()
    df["d0_mkt_max_streak"] = df["t1_date"].map(d0_max_map).fillna(0)
    is_top_d0 = (df["t1_prev1_streak"] >= 4) & (df["t1_prev1_streak"] == df["d0_mkt_max_streak"])

    # V5.1 causal static score approx (base=60 + testable PIT components)
    sc = np.full(len(df), 60.0)
    sc += np.where(df["mkt_zt"] < 70, 10.0, np.where(df["mkt_zt"] >= 95, -10.0, 0.0))
    sc += np.where(df["t1_open_ret"] < 0, 8.0, 0.0)
    sc += np.where(df["t1_lhb_lasa_max_3d"].fillna(0) == 0, 6.0, np.where(df["t1_lhb_lasa_max_3d"].fillna(0) >= 20, -10.0, 0.0))
    sc += np.where(df["t1_lhb_inst_3d"] < -0.1, -6.0, 0.0)
    sc += np.where(df["t1_lower_shadow"] >= 0.04, 5.0, 0.0)
    f1_ok = (df["t1_lock_top10_pct"].fillna(38.0) >= 45.0) | (df["t1_real_free_mcap_yi"].fillna(30.0) >= 45.0)
    sc += np.where(f1_ok, 6.0, -6.0)
    sc += np.where(df["t1_quant_in_flag"] if "t1_quant_in_flag" in df.columns else (df["t1_lhb_quant_3d"] > 0), 4.0, 0.0)
    sc += np.where(df["open_ret"] < 0, 8.0, np.where(df["open_ret"] <= 0.025, 6.0, 0.0))
    df["approx_v51_sc"] = sc

    # Base s_high structural mask (relaxing turn_pct and reg_risk)
    sh_struct = (
        (df["t1_days_since_last_zt"] == 1)
        & (df["t1_max_streak_20d"] >= 4)
        & (df["t1_intraday_ret"] > 0)
        & (df["t1_reg_letter_10d"] == 0)
        & (~df["t1_zdjk_active"].astype(bool))
        & (~df["t1_tox_90d"].astype(bool))
        & (df["t1_halt_10d"] == 0)
        & (~df["open_zt"].astype(bool))
        & df["open_ret"].between(-0.065, 0.045)
        & df["d2_oc"].notna()
    )
    sh_top = sh_struct & is_top_d0

    tests = [
        ("01_SHigh_Struct_Turn<=35", sh_struct & (df["t1_turn_pct"] <= 35.0)),
        ("02_SHigh_Struct_Turn_35to50", sh_struct & (df["t1_turn_pct"] > 35.0) & (df["t1_turn_pct"] <= 50.0)),
        ("03_SHigh_Struct_Turn>35", sh_struct & (df["t1_turn_pct"] > 35.0)),
        ("04_SHigh_Struct_Turn>50", sh_struct & (df["t1_turn_pct"] > 50.0)),
        ("05_SHigh_Struct_RealTurn<=35", sh_struct & (df["t1_real_turn_pct"] <= 35.0)),
        ("06_SHigh_Struct_RealTurn_35to55", sh_struct & (df["t1_real_turn_pct"] > 35.0) & (df["t1_real_turn_pct"] <= 55.0)),
        ("07_SHigh_Struct_RealTurn>55", sh_struct & (df["t1_real_turn_pct"] > 55.0)),
        ("08_SHigh_Struct_Turn>35_Real<=55", sh_struct & (df["t1_turn_pct"] > 35.0) & (df["t1_real_turn_pct"] <= 55.0)),
        ("09_TopD0_Turn<=35", sh_top & (df["t1_turn_pct"] <= 35.0)),
        ("10_TopD0_Turn>35", sh_top & (df["t1_turn_pct"] > 35.0)),
        ("11_TopD0_RealTurn<=45", sh_top & (df["t1_real_turn_pct"] <= 45.0)),
        ("12_TopD0_RealTurn>45", sh_top & (df["t1_real_turn_pct"] > 45.0)),
        ("13_SHigh_Struct_RegRisk>0", sh_struct & (df["t1_reg_risk_10d"] > 0)),
        ("14_SHigh_Struct_RegRisk==0", sh_struct & (df["t1_reg_risk_10d"] == 0)),
        ("15_SHigh_Struct_Reg>0_Turn>35", sh_struct & (df["t1_reg_risk_10d"] > 0) & (df["t1_turn_pct"] > 35.0)),
        ("16_SHigh_Sc>=76_Turn<=35", sh_struct & (df["approx_v51_sc"] >= 76.0) & (df["t1_turn_pct"] <= 35.0)),
        ("17_SHigh_Sc>=76_Turn>35", sh_struct & (df["approx_v51_sc"] >= 76.0) & (df["t1_turn_pct"] > 35.0)),
    ]

    rows = []
    for rc, hc, ex_tag in [("d2_oc", "hs_d2_oc", "D2"), ("ret_zt_ride_93", "hs_zt_ride_93", "ZTRide93")]:
        for nm, m in tests:
            for pn, lo, hi in hdc.PERIODS_4:
                pm = (df["buy_d"] >= lo) & (df["buy_d"] <= hi)
                rows.append(hdc.eval_slice(df[m & pm], rc, hc, f"{ex_tag}_{nm}", pn))
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "p2_shigh_turnover_4periods.csv", index=False)
    print("Playbook 2 analysis saved.", flush=True)


def main() -> None:
    cand = pd.read_parquet(hdc.CACHE_DIR / "hd_candidates_enriched.parquet")
    audit_live_s_high_41(cand)
    test_turnover_relaxation(cand)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_task3_recond.py — Task 3: Strict re-conditioning & conditional 09:25 yield tests for Y4a/M5b/C1/Duli20cm."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w4b_data as wd  # noqa: E402
import _w4b_eval as we  # noqa: E402


def build_recond_cases(v3: dict[str, pd.DataFrame]) -> list[tuple[str, str, pd.DataFrame, str, float]]:
    """Return (strat_family, case_tag, filtered_df, t2_yield_rule, t2_yield_thr)."""
    y4, m5, c1, d20 = v3["Y4a_V3"], v3["M5b_V3"], v3["C1_V3"], v3["Duli20cm_V3"]
    cases: list[tuple[str, str, pd.DataFrame, str, float]] = [
        # 1. Y4a
        ("Y4a", "Y4a_Raw_Uncond", y4, "uncond", 0.0),
        ("Y4a", "Y4a_Open_15_60", y4[y4["t0_open_ret"].between(0.015, 0.06)].copy(), "uncond", 0.0),
        ("Y4a", "Y4a_Open_20_60", y4[y4["t0_open_ret"].between(0.020, 0.06)].copy(), "uncond", 0.0),
        ("Y4a", "Y4a_Open_25_60", y4[y4["t0_open_ret"].between(0.025, 0.06)].copy(), "uncond", 0.0),
        ("Y4a", "Y4a_Amt_15", y4[y4["t1_amt_yi"] >= 15.0].copy(), "uncond", 0.0),
        ("Y4a", "Y4a_Amt_20", y4[y4["t1_amt_yi"] >= 20.0].copy(), "uncond", 0.0),
        ("Y4a", "Y4a_Amt_25", y4[y4["t1_amt_yi"] >= 25.0].copy(), "uncond", 0.0),
        ("Y4a", "Y4a_GE13T", y4[y4["t1_mkt_t"] >= 1.3].copy(), "uncond", 0.0),
        ("Y4a", "Y4a_GE15T", y4[y4["t1_mkt_t"] >= 1.5].copy(), "uncond", 0.0),
        ("Y4a", "Y4a_Open20_Amt20", y4[y4["t0_open_ret"].between(0.020, 0.06) & (y4["t1_amt_yi"] >= 20.0)].copy(), "uncond", 0.0),
        ("Y4a", "Y4a_Open20_GE13T", y4[y4["t0_open_ret"].between(0.020, 0.06) & (y4["t1_mkt_t"] >= 1.3)].copy(), "uncond", 0.0),
        ("Y4a", "Y4a_OnlyHighOpen_00", y4, "only_high_open", 0.0),
        ("Y4a", "Y4a_OnlyHighOpen_05", y4, "only_high_open", 0.005),
        ("Y4a", "Y4a_OnlyHighOpen_10", y4, "only_high_open", 0.01),
        ("Y4a", "Y4a_OnlyHighOpen_20", y4, "only_high_open", 0.02),
        ("Y4a", "Y4a_OnlyWeakOpen_00", y4, "only_weak_open", 0.0),
        ("Y4a", "Y4a_KeepZT", y4, "keep_zt", 0.0),
        ("Y4a", "Y4a_KeepZT_TY1", y4, "keep_zt_ty1", 0.0),
        ("Y4a", "Y4a_GE13T_HighOpen10", y4[y4["t1_mkt_t"] >= 1.3].copy(), "only_high_open", 0.01),
        # 2. M5b
        ("M5b", "M5b_Raw_Uncond", m5, "uncond", 0.0),
        ("M5b", "M5b_GE13T", m5[m5["t1_mkt_t"] >= 1.3].copy(), "uncond", 0.0),
        ("M5b", "M5b_GE15T", m5[m5["t1_mkt_t"] >= 1.5].copy(), "uncond", 0.0),
        ("M5b", "M5b_VR13", m5[m5["t1_vol_ratio_5d"] >= 1.3].copy(), "uncond", 0.0),
        ("M5b", "M5b_VR15", m5[m5["t1_vol_ratio_5d"] >= 1.5].copy(), "uncond", 0.0),
        ("M5b", "M5b_VR18", m5[m5["t1_vol_ratio_5d"] >= 1.8].copy(), "uncond", 0.0),
        ("M5b", "M5b_GE13T_VR13", m5[(m5["t1_mkt_t"] >= 1.3) & (m5["t1_vol_ratio_5d"] >= 1.3)].copy(), "uncond", 0.0),
        ("M5b", "M5b_GE13T_VR15", m5[(m5["t1_mkt_t"] >= 1.3) & (m5["t1_vol_ratio_5d"] >= 1.5)].copy(), "uncond", 0.0),
        ("M5b", "M5b_GE13T_VR18", m5[(m5["t1_mkt_t"] >= 1.3) & (m5["t1_vol_ratio_5d"] >= 1.8)].copy(), "uncond", 0.0),
        ("M5b", "M5b_GE13T_Sp20", m5[(m5["t1_mkt_t"] >= 1.3) & (m5["t1_min_abn_space"] >= 2.0)].copy(), "uncond", 0.0),
        ("M5b", "M5b_OnlyHighOpen_10", m5, "only_high_open", 0.01),
        ("M5b", "M5b_OnlyWeakOpen_00", m5, "only_weak_open", 0.0),
        ("M5b", "M5b_KeepZT", m5, "keep_zt", 0.0),
        ("M5b", "M5b_GE13T_VR15_KeepZT", m5[(m5["t1_mkt_t"] >= 1.3) & (m5["t1_vol_ratio_5d"] >= 1.5)].copy(), "keep_zt", 0.0),
        ("M5b", "M5b_GE13T_VR15_HighOpen10", m5[(m5["t1_mkt_t"] >= 1.3) & (m5["t1_vol_ratio_5d"] >= 1.5)].copy(), "only_high_open", 0.01),
    ]
    return cases


def build_recond_cases_part2(v3: dict[str, pd.DataFrame]) -> list[tuple[str, str, pd.DataFrame, str, float]]:
    """C1 and Duli20cm re-conditioning and conditional 09:25 yield variants."""
    c1, d20 = v3["C1_V3"], v3["Duli20cm_V3"]
    return [
        # 3. C1_DeepDip (V3 already has dt_cnt >= 10 & >= 1.3T)
        ("C1", "C1_Raw_DT10_GE13T", c1, "uncond", 0.0),
        ("C1", "C1_DT12", c1[c1["t1_dt_cnt"] >= 12].copy(), "uncond", 0.0),
        ("C1", "C1_DT15", c1[c1["t1_dt_cnt"] >= 15].copy(), "uncond", 0.0),
        ("C1", "C1_DT20", c1[c1["t1_dt_cnt"] >= 20].copy(), "uncond", 0.0),
        ("C1", "C1_DT25", c1[c1["t1_dt_cnt"] >= 25].copy(), "uncond", 0.0),
        ("C1", "C1_DT30", c1[c1["t1_dt_cnt"] >= 30].copy(), "uncond", 0.0),
        ("C1", "C1_GE15T", c1[c1["t1_mkt_t"] >= 1.5].copy(), "uncond", 0.0),
        ("C1", "C1_DT15_GE15T", c1[(c1["t1_dt_cnt"] >= 15) & (c1["t1_mkt_t"] >= 1.5)].copy(), "uncond", 0.0),
        ("C1", "C1_DT20_GE15T", c1[(c1["t1_dt_cnt"] >= 20) & (c1["t1_mkt_t"] >= 1.5)].copy(), "uncond", 0.0),
        ("C1", "C1_KeepZT", c1, "keep_zt", 0.0),
        ("C1", "C1_OnlyHighOpen_10", c1, "only_high_open", 0.01),
        ("C1", "C1_OnlyWeakOpen_00", c1, "only_weak_open", 0.0),
        ("C1", "C1_DT15_KeepZT", c1[c1["t1_dt_cnt"] >= 15].copy(), "keep_zt", 0.0),
        # 4. Duli20cm
        ("Duli20cm", "D20_Raw_Uncond", d20, "uncond", 0.0),
        ("Duli20cm", "D20_GE13T_Uncond", d20[d20["t1_mkt_t"] >= 1.3].copy(), "uncond", 0.0),
        ("Duli20cm", "D20_GE17T_Uncond", d20[d20["t1_mkt_t"] >= 1.7].copy(), "uncond", 0.0),
        ("Duli20cm", "D20_L6b_GE17T_Uncond", d20[d20["l6b_on"].fillna(False) & (d20["t1_mkt_t"] >= 1.7)].copy(), "uncond", 0.0),
        ("Duli20cm", "D20_Raw_KeepZT", d20, "keep_zt", 0.0),
        ("Duli20cm", "D20_GE13T_KeepZT", d20[d20["t1_mkt_t"] >= 1.3].copy(), "keep_zt", 0.0),
        ("Duli20cm", "D20_GE17T_KeepZT", d20[d20["t1_mkt_t"] >= 1.7].copy(), "keep_zt", 0.0),
        ("Duli20cm", "D20_L6b_GE17T_KeepZT", d20[d20["l6b_on"].fillna(False) & (d20["t1_mkt_t"] >= 1.7)].copy(), "keep_zt", 0.0),
        ("Duli20cm", "D20_Raw_OnlyWeakOpen_M30", d20, "only_weak_open", -0.03),
        ("Duli20cm", "D20_Raw_OnlyWeakOpen_00", d20, "only_weak_open", 0.0),
        ("Duli20cm", "D20_Raw_OnlyHighOpen_10", d20, "only_high_open", 0.01),
        ("Duli20cm", "D20_GE17T_OnlyWeakOpen_00", d20[d20["t1_mkt_t"] >= 1.7].copy(), "only_weak_open", 0.0),
        ("Duli20cm", "D20_GE17T_KeepZT_OpenLt2", d20[d20["t1_mkt_t"] >= 1.7].copy(), "keep_zt_or_strong_open", 0.02),
    ]


def main() -> None:
    t0 = time.time()
    env = wd.load_w4b_env()
    base = env["ctx"]["base"]
    prev_all, ice_3d = base["prev_all"], base["raw_pit"]["ice_3d_max"]
    base_res = we.build_base_res(env)
    v3 = env["v3"]
    cases = build_recond_cases(v3) + build_recond_cases_part2(v3)

    rows: list[dict[str, Any]] = [
        we.eval_w4b_row(env, base_res, "00_S5_BASE", None, yield_mode="plan_A", extra_meta={"family": "BASE", "pool_n": 0, "rule": "none"})
    ]
    b_m2, b_p1a, b_m3 = rows[0]["M2_120x"], rows[0]["P1a_120x"], rows[0]["M3_120x"]

    for fam, ctag, cdf, yrule, ythr in cases:
        inj = wd.make_cand_rows(cdf, ctag, prev_all, ice_3d, is_tier2=True, sub_prio=0.0, t2_yield_rule=yrule, t2_yield_thr=ythr)
        for ym in ("plan_A", "plan_B"):
            rows.append(we.eval_w4b_row(
                env, base_res, f"{ctag}_{ym}", inj, yield_mode=ym,
                extra_meta={"family": fam, "pool_n": int(len(cdf)), "rule": f"{yrule}({ythr})"},
            ))

    df = pd.DataFrame(rows)
    df["M2_lift120%"] = ((df["M2_120x"] / b_m2 - 1.0) * 100.0).round(2)
    df["P1a_lift120%"] = ((df["P1a_120x"] / b_p1a - 1.0) * 100.0).round(2)
    df["M3_lift120%"] = ((df["M3_120x"] / b_m3 - 1.0) * 100.0).round(2)
    df["IS_21_25_120x"] = (df["M2_120x"] * df["P2_120x"]).round(2)
    df.to_csv(CUR / "w4b_recond_entry_matrix.csv", index=False)
    print(f"[TASK 3 DONE in {time.time()-t0:.1f}s] rows={len(df)}")
    cols = ["tag", "pool_n", "M2_lift120%", "P1a_lift120%", "M3_inj_n", "M3_inj_wr", "M3_drop", "M3_casc", "M3_120x", "M3_lift120%", "M3_stCasc_120x", "M3_inj_ex1", "M3_inj_ex3", "M3_mdd120", "P3_120x", "P4_120x"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()

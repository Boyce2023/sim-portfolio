#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage3_is_combo_search.py — STRICTLY IS (2021-2023) Exploration:
1. Case-study famous 2021-2023 IS monsters (九安医疗/中通客车/浙江建投/鸿博股份/剑桥科技/捷荣技术/圣龙股份/中际旭创).
2. Systematically scan interpretable physical regimes, low-turnover / volume-dryup / deep-washout / LHB / SW2 heat / press-abn intersections in IS ONLY.
3. Also check what happens when we fix the `股票交易风险提示` veto vs true poison (`减持/立案/退市`) in IS!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, load_hub
from _stage3_deep_is_probe import sim_extra_exits
from _wave2_exits import build_sell_helpers, eval_d15_v2

IS_PERIOD = {"IS_21_23": ("2021-01-01", "2023-12-31", None)}


def main() -> None:
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    dates, csi = d["dates"], d["csi300_c"]

    df = pd.read_parquet(CACHE_DIR / "v2_candidates_10y.parquet")
    df_is = df[(df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31")].copy()
    df_is["hr10_released"] = df_is["hr10_t"] - df_is["min_hr10_wave"]

    # 1. Case study famous IS 2021-2023 monster trajectories directly from matrix!
    print("=== 1. Famous IS (2021-2023) Monster Trajectories in Raw Price Matrix ===")
    famous_is = [
        ("002432", "九安医疗", "2021-11-15", "2022-01-31"),
        ("000957", "中通客车", "2022-05-13", "2022-07-15"),
        ("002761", "浙江建投", "2022-02-07", "2022-05-31"),
        ("002229", "鸿博股份", "2023-02-01", "2023-06-30"),
        ("603083", "剑桥科技", "2023-02-01", "2023-06-30"),
        ("002855", "捷荣技术", "2023-08-25", "2023-10-31"),
        ("603178", "圣龙股份", "2023-09-25", "2023-11-30"),
        ("300308", "中际旭创", "2023-02-01", "2023-06-30"),
    ]
    for c6, nm, s_dt, e_dt in famous_is:
        j = d["c2j"].get(c6)
        if j is None:
            continue
        idxs = np.flatnonzero((dates >= s_dt) & (dates <= e_dt))
        in_pool = df_is[(df_is["code"] == c6) & (df_is["date"] >= s_dt) & (df_is["date"] <= e_dt)]
        print(f"\n  {c6} {nm}: pool_rows={len(in_pool)}, veto0={(in_pool['veto_eod']==0).sum()}")
        if len(in_pool) > 0:
            sub_e = sim_extra_exits(sh, in_pool[in_pool["can_eod"] == 1].head(12).copy(), is_eod=True)
            for r in sub_e.itertuples(index=False):
                print(
                    f"    {r.date} w={r.w_days:2d} B=[{r.b1_eod}{r.b2_eod}{r.b4_eod}{r.b5_eod}] veto={r.veto_eod} "
                    f"r1={r.ret1_t*100:+5.1f}% dist10={r.dist_ma10_t*100:+5.1f}% dist20={r.dist_ma20_t*100:+5.1f}% "
                    f"vpk={r.vol_ratio_pk:.2f} turn={r.turn_pct_t:4.1f}% hr10={r.hr10_t*100:+5.1f}% "
                    f"-> T5={r.ext_X_T5_ret*100:+6.1f}% T10={r.ext_X_T10_ret*100:+6.1f}% MA10G3={r.ext_X_MA10_G3_ret*100:+6.1f}%"
                )

    # 2. Build full EOD & T1O exit tables in IS (including veto==1 so we check pure vs vetoed)
    eod_mask = (df_is["b1_eod"] == 1) | (df_is["b2_eod"] == 1) | (df_is["b4_eod"] == 1) | (df_is["b5_eod"] == 1)
    df_eod = sim_extra_exits(sh, df_is[eod_mask].copy(), is_eod=True)
    df_eod["buy_ti"] = df_eod["ti"]

    t1o_mask = (df_is["b3_zt_t1"] == 1) | (df_is["b5_t1"] == 1) | (df_is["b1_t1"] == 1)
    df_t1o = sim_extra_exits(sh, df_is[t1o_mask].copy(), is_eod=False)
    df_t1o["buy_ti"] = df_t1o["t1"]

    # Helper to test any filter in IS across multiple exits
    def eval_rule(sub_df: pd.DataFrame, name: str, is_eod: bool = True, rank_col: str = "rk_def", bps: int = 30) -> list[dict]:
        if len(sub_df) < 15:
            return []
        sub_df = sub_df.copy()
        if rank_col not in sub_df.columns:
            sub_df[rank_col] = -sub_df["turn_pct_t"].fillna(50.0) - sub_df["dist_ma10_t"].fillna(0.0) * 100.0
        pfx = "eod" if is_eod else "t1o"
        ex_list = [
            ("X_T5", "ext_X_T5_ret", "ext_X_T5_ex"),
            ("X_T10", "ext_X_T10_ret", "ext_X_T10_ex"),
            ("X_MA10_G3", "ext_X_MA10_G3_ret", "ext_X_MA10_G3_ex"),
            ("X_MA20_TR", "ext_X_MA20_TR_ret", "ext_X_MA20_TR_ex"),
            ("X_ASYM_V2", "ext_X_ASYM_V2_ret", "ext_X_ASYM_V2_ex"),
            ("X_TP15", f"{pfx}_X_TP15_ret", f"{pfx}_X_TP15_ex"),
            ("X_TP25", f"{pfx}_X_TP25_ret", f"{pfx}_X_TP25_ex"),
        ]
        res_rows = []
        for ex_nm, rc, ec in ex_list:
            ev = eval_d15_v2(sub_df, rc, ec, rank_col, dates, csi, sh, costs_bps=(bps, 50, 100), periods=IS_PERIOD)["IS_21_23"]
            if ev.get("days", 0) == 0:
                continue
            c_b = ev["costs"][f"{bps}bps"]
            c_100 = ev["costs"]["100bps"]
            res_rows.append({
                "rule": name, "exit": ex_nm, "bps": bps, "n_cand": len(sub_df),
                "med_amt": round(float(sub_df["amt_t_yi"].median()), 2),
                "ew_days": c_b["ew_days"], "ew_mean": c_b["ew_mean_pct"], "ew_wr": c_b["ew_wr_pct"],
                "ew_mult": c_b["ew_mult"], "ew_ex3": c_b["ew_ex3_mult"],
                "s1_n": c_b["s1"]["n"], "s1_mean": c_b["s1"]["mean_pct"], "s1_wr": c_b["s1"]["wr_pct"],
                "s1_plr": c_b["s1"]["plr"], "s1_mult": c_b["s1"]["mult"], "s1_ex3": c_b["s1"]["ex3_mult"],
                "s1_mdd": c_b["s1"]["mdd_pct"], "s1_hold": c_b["s1"]["avg_hold"],
                "s2_mult": c_b["s2"]["mult"], "s2_ex3": c_b["s2"]["ex3_mult"],
                "s1_100": c_100["s1"]["mult"], "ew_100": c_100["ew_mult"],
            })
        return res_rows

    print("\n=== 2. Systematic Structural Hypothesis Search in IS (2021-2023) ===")
    all_res = []
    e0 = df_eod[df_eod["veto_eod"] == 0]
    t0 = df_t1o[df_t1o["veto_t1"] == 0]

    # Hypothesis families grounded in IS factor physics:
    specs_eod = [
        # H1: Extreme volume contraction + low turnover + near/below MA10 or MA20 + cool hr10
        ("H1a_B1_LowTurn5_Vol025_10cm", e0[(e0["b1_eod"]==1) & (e0["is_20"]==0) & (e0["turn_pct_t"]<5.0) & (e0["vol_ratio_pk"]<0.25) & (e0["hr10_t"]>=0.35)]),
        ("H1b_B1_LowTurn5_MA20_Cool", e0[(e0["b1_eod"]==1) & (e0["turn_pct_t"]<5.0) & (e0["dist_ma20_t"].between(-0.04, 0.04)) & (e0["vol_ratio_pk"]<0.30) & (e0["hr10_t"]>=0.35)]),
        ("H1c_B1_LowTurn4_DeepRetrace", e0[(e0["b1_eod"]==1) & (e0["turn_pct_t"]<4.5) & (e0["retrace_fib"]>=0.50) & (e0["vol_ratio_pk"]<0.30) & (e0["hr10_t"]>=0.40)]),
        ("H1d_B1_LowTurn5_BullMkt", e0[(e0["b1_eod"]==1) & (e0["turn_pct_t"]<5.0) & (e0["vol_ratio_pk"]<0.30) & (e0["mkt_ew_ret_t"]>=0.002) & (e0["hr10_t"]>=0.35)]),
        ("H1e_B1_HighBoard_LowTurn6", e0[(e0["b1_eod"]==1) & (e0["m_high_board"]==1) & (e0["turn_pct_t"]<6.0) & (e0["vol_ratio_pk"]<0.30) & (e0["hr10_t"]>=0.35)]),
        ("H1f_B1_BigCap_DryVol022", e0[(e0["b1_eod"]==1) & (e0["m_big_capacity"]==1) & (e0["vol_ratio_pk"]<0.22) & (e0["hr10_t"]>=0.35)]),
        # H2: Reclaim MA5 (B2) after genuine cooling / low turnover / no Lhasa / positive market
        ("H2a_B2_LowTurn6_CoolMA20", e0[(e0["b2_eod"]==1) & (e0["turn_pct_t"]<6.0) & (e0["dist_ma20_t"]<=0.06) & (e0["hr10_t"]>=0.40)]),
        ("H2b_B2_Vol030_NoLhasa_BullMkt", e0[(e0["b2_eod"]==1) & (e0["vol_ratio_pk"]<0.30) & (e0["lhb_lhasa_max_eod"]<0.15) & (e0["mkt_ew_ret_t"]>=0.0)]),
        ("H2c_B2_DeepRetr_LowTurn8_10cm", e0[(e0["b2_eod"]==1) & (e0["is_20"]==0) & (e0["retrace_fib"]>=0.45) & (e0["turn_pct_t"]<8.0) & (e0["hr10_t"]>=0.40)]),
        ("H2d_B2_LateWindow_10_15_LowT", e0[(e0["b2_eod"]==1) & (e0["w_days"]>=9) & (e0["turn_pct_t"]<8.0) & (e0["hr10_t"]>=0.40)]),
        # H3: Press-Abnormal Restart (B4) with low turnover / released hr10 / no Lhasa
        ("H3a_B4_LowTurn8", e0[(e0["b4_eod"]==1) & (e0["turn_pct_t"]<8.0)]),
        ("H3b_B4_Vol035_BullMkt", e0[(e0["b4_eod"]==1) & (e0["vol_ratio_pk"]<0.35) & (e0["mkt_ew_ret_t"]>=0.0)]),
        ("H3c_B4_Released40_10cm_NoLhasa", e0[(e0["b4_eod"]==1) & (e0["is_20"]==0) & (e0["hr10_t"]>=0.40) & (e0["lhb_lhasa_max_eod"]<0.20)]),
        # H4: Big-Capacity Dip (B5) with extreme dry volume / low turnover / no Lhasa
        ("H4a_B5_DryVol025", e0[(e0["b5_eod"]==1) & (e0["vol_ratio_pk"]<0.25) & (e0["hr10_t"]>=0.35)]),
        ("H4b_B5_LowTurn5_NearMA10", e0[(e0["b5_eod"]==1) & (e0["turn_pct_t"]<5.0) & (e0["dist_ma10_t"].between(-0.04, 0.03)) & (e0["hr10_t"]>=0.35)]),
        ("H4c_B5_NoLhasa_Vol030_10cm", e0[(e0["b5_eod"]==1) & (e0["is_20"]==0) & (e0["vol_ratio_pk"]<0.30) & (e0["lhb_lhasa_max_eod"]<0.15) & (e0["hr10_t"]>=0.40)]),
        # H5: Union EOD (B1|B2|B4|B5) with strict supply-exhaustion physics
        ("H5a_Union_Dry022_Turn5_Cool", e0[(e0["vol_ratio_pk"]<0.22) & (e0["turn_pct_t"]<5.0) & (e0["dist_ma20_t"]<=0.05) & (e0["hr10_t"]>=0.40) & (e0["lhb_lhasa_max_eod"]<0.20)]),
        ("H5b_Union_BigCap_Dry025_NoLh", e0[(e0["m_big_capacity"]==1) & (e0["vol_ratio_pk"]<0.25) & (e0["turn_pct_t"]<6.0) & (e0["hr10_t"]>=0.40) & (e0["lhb_lhasa_max_eod"]<0.20)]),
        ("H5c_Union_HighAmt_Rank50_LowVol", e0[(e0["amt_rank_t"]<=50) & (e0["vol_ratio_pk"]<0.35) & (e0["dist_ma10_t"]<=0.03) & (e0["hr10_t"]>=0.40)]),
        ("H5d_Union_OrgIn_LowVol_Cool", e0[(e0["lhb_org_pre_eod"]>0) & (e0["vol_ratio_pk"]<0.30) & (e0["turn_pct_t"]<6.0) & (e0["hr10_t"]>=0.40)]),
        ("H5e_Union_10cm_DeepWash_Turn4", e0[(e0["is_20"]==0) & (e0["retrace_fib"]>=0.55) & (e0["turn_pct_t"]<4.0) & (e0["vol_ratio_pk"]<0.25) & (e0["hr10_t"]>=0.45)]),
    ]
    for nm, sub in specs_eod:
        all_res.extend(eval_rule(sub, nm, is_eod=True, bps=30))

    specs_t1o = [
        ("T1_B3_ZT_LowTurn_Cool_HHI", t0[(t0["b3_zt_t1"]==1) & (t0["gap_t1"].between(-0.05, 0.03)) & (t0["hr10_t"]>=0.40) & (t0["turn_pct_t"]<12.0) & (t0["lhb_lhasa_max_eod"]<0.20)]),
        ("T2_B5_T1O_DryVol025", t0[(t0["b5_t1"]==1) & (t0["vol_ratio_pk"]<0.25) & (t0["hr10_t"]>=0.40)]),
        ("T3_B5_T1O_LowTurn5_NoLh", t0[(t0["b5_t1"]==1) & (t0["turn_pct_t"]<5.0) & (t0["lhb_lhasa_max_eod"]<0.15) & (t0["hr10_t"]>=0.40)]),
        ("T4_B1_T1O_LowTurn45_Vol025", t0[(t0["b1_t1"]==1) & (t0["gap_t1"].between(-0.04, 0.01)) & (t0["turn_pct_t"]<4.5) & (t0["vol_ratio_pk"]<0.25) & (t0["hr10_t"]>=0.40)]),
    ]
    for nm, sub in specs_t1o:
        all_res.extend(eval_rule(sub, nm, is_eod=False, bps=80))

    res_df = pd.DataFrame(all_res)
    res_df.to_csv(CACHE_DIR / "is_combo_search.csv", index=False)
    print("\n--- TOP 35 Hypothesis x Exit in IS (2021-2023) sorted by s1_ex3 (n_s1 >= 15) ---")
    top = res_df[res_df["s1_n"] >= 15].sort_values(["s1_ex3", "s1_mult"], ascending=[False, False]).head(35)
    print(top[["rule", "exit", "bps", "n_cand", "med_amt", "ew_days", "ew_mean", "ew_wr", "ew_mult", "s1_n", "s1_mean", "s1_wr", "s1_plr", "s1_mult", "s1_ex3", "s1_mdd", "s1_hold", "s2_mult", "s1_100"]].to_string(index=False))

    print("\n--- Best by ew_mult (Daily Equal Weight, n_cand >= 30) in IS (2021-2023) ---")
    top_ew = res_df[res_df["n_cand"] >= 30].sort_values(["ew_ex3", "ew_mult"], ascending=[False, False]).head(20)
    print(top_ew[["rule", "exit", "bps", "n_cand", "med_amt", "ew_days", "ew_mean", "ew_wr", "ew_mult", "ew_ex3", "s1_n", "s1_mult", "s1_ex3", "ew_100"]].to_string(index=False))


if __name__ == "__main__":
    main()

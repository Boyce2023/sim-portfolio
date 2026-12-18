#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Stage 4: Pure governance sub-buckets + first-wave vs late-stage + BigCap*PIT_Loss deep audit & LOTO."""
from __future__ import annotations
import pickle, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path.insert(0, str(SIM / "backtests_astock/rd_1to2_nextday_untrig_red_20261218"))
from _d15_metrics import summarize_trades, split_periods


def main() -> None:
    ssot = pickle.load(open(SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl", "rb"))
    hs300 = ssot["hs300_map"]
    df = pd.read_parquet(HERE / "_cache/gov_panel_5y.parquet")
    s1 = df[(df["streak"] == 1) & (~df["is_20cm"]) & (~df["is_yizi_d1"]) & (~df["d2_yizi_buy"])].copy()

    txt = (s1["sample_txt"].fillna("") + " " + s1["kpl_plate"].fillna("")).astype(str)
    s1["p_op_reform"] = txt.str.contains(r"胖东来|调改|爆改|帮扶|店型改革|业态升级|零售改革|名创优品|管理变革|组织架构|渠道改革", regex=True)
    s1["p_huawei_car"] = txt.str.contains(r"华为汽车|华为智选|鸿蒙智行", regex=True)
    s1["p_ctrl"] = s1["g2_ctrl"].astype(bool) & (~s1["p_op_reform"])
    s1["p_soe"] = txt.str.contains(r"国企改革|央企改革|国资改革|混改|混合所有制|专业化整合", regex=True)
    s1["p_distress_cln"] = txt.str.contains(r"重整|摘帽|剥离|置出|债务重组|债转股", regex=True)
    s1["p_general_ma"] = txt.str.contains(r"并购重组|资产重组", regex=True) & (~s1["p_ctrl"]) & (~s1["p_soe"]) & (~s1["p_distress_cln"])
    s1["p_incentive"] = txt.str.contains(r"股权激励|员工持股", regex=True) & (~s1["p_ctrl"]) & (~s1["p_soe"]) & (~s1["p_distress_cln"]) & (~s1["p_op_reform"])
    s1["p_true_gov"] = s1["p_op_reform"] | s1["p_ctrl"] | s1["p_soe"] | s1["p_distress_cln"]

    s1["is_loss"] = s1["pit_loss"].fillna(0.0) > 0.5
    s1["is_big"] = s1["float_mv_yi"] >= 80.0
    s1["first_wave"] = (s1["ret_60d"] < 0.25) & (s1["zt_cnt_20d"] <= 1)
    s1["no_retail_loto"] = ~(txt.str.contains(r"胖东来|调改|永辉|步步高|中百|东百|零售|商超", regex=True))
    s1["has_big_ally"] = (s1["top_yz_buy_yi"] >= 0.10) | (s1["north_buy_yi"] >= 0.20) | (s1["inst_buy_yi"] >= 0.20) | (s1["lhb_inst_1d_yi"] >= 0.15)
    s1["d2_owin"] = s1["d2_o_pct"].between(0.02, 0.08)

    print("================ [1] PURE SUB-BUCKETS: ALL 10cm 1B vs BIGCAP(>=80亿)+PIT_LOSS (120bp) ================")
    buckets = [
        ("C0_NonGov (Control)", ~s1["gov_any"]),
        ("Pure_OpReform (胖东来/调改/门店改革)", s1["p_op_reform"]),
        ("Pure_ControlChange (易主/股转/战投)", s1["p_ctrl"]),
        ("Pure_SOEReform (国企/央企/混改)", s1["p_soe"]),
        ("Pure_DistressClean (重整/剥离/摘帽)", s1["p_distress_cln"]),
        ("PURE_GOV_ALL (上述4类纯净治理)", s1["p_true_gov"]),
        ("Noise_HuaweiCar (华为汽车)", s1["p_huawei_car"]),
        ("Noise_GeneralMA (泛并购重组)", s1["p_general_ma"]),
        ("Noise_Incentive (常规股权激励)", s1["p_incentive"]),
    ]
    for scope_nm, smk in [("ALL 10cm 1B", pd.Series(True, index=s1.index)), ("BigCap(>=80亿) + PIT_Loss", s1["is_big"] & s1["is_loss"])]:
        print(f"\n--- Scope: {scope_nm} ---")
        for bnm, bmk in buckets:
            sub = s1[smk & bmk]
            if len(sub) == 0:
                print(f"  {bnm:38s} | n=0")
                continue
            r_o = summarize_trades(sub, "ro_ride", "dt2", "dt_o_ride", hs300, 120.0, "amt_yi")
            r_b = summarize_trades(sub[sub["bo_hit"]], "rb_ride", "dt2", "dt_b_ride", hs300, 120.0, "amt_yi")
            r_b80 = summarize_trades(sub[sub["bo_hit"]], "rb_ride", "dt2", "dt_b_ride", hs300, 80.0, "amt_yi")
            r_m = summarize_trades(sub, "ro_ma5", "dt2", "dt_o_ma5", hs300, 120.0, "amt_yi")
            hi5 = sub["max_hi_5d"].mean() * 100.0; p2 = sub["d2_is_zt"].mean() * 100.0
            print(
                f"  {bnm:38s} | n={len(sub):5d} 2B={p2:4.1f}% hi5={hi5:+5.1f}% | "
                f"OpenRide:{r_o.get('wr%',0):4.1f}%/{r_o.get('avg%',0):+5.2f}% | "
                f"BO(n={r_b.get('n',0):4d}): wr={r_b.get('wr%',0):4.1f}% 120bp={r_b.get('avg%',0):+5.2f}% 80bp={r_b80.get('avg%',0):+5.2f}% plr={r_b.get('plr',0):.2f} | "
                f"MA5:{r_m.get('avg%',0):+5.2f}%"
            )

    print("\n================ [2] DEEP DISSECT: BigCap + PIT_Loss + PURE_GOV (Periods, LOTO, FirstWave, OpenBand) ================")
    base_g = s1["is_big"] & s1["is_loss"] & s1["p_true_gov"]
    base_ng = s1["is_big"] & s1["is_loss"] & (~s1["gov_any"])
    variants = [
        ("A. BigCap>=80 + Loss + PureGov | BO->Ride", base_g & s1["bo_hit"], "rb_ride", "dt_b_ride"),
        ("A-ctrl. BigCap>=80 + Loss + NonGov | BO->Ride", base_ng & s1["bo_hit"], "rb_ride", "dt_b_ride"),
        ("B. BigCap>=80 + Loss + PureGov + FirstWave | BO->Ride", base_g & s1["first_wave"] & s1["bo_hit"], "rb_ride", "dt_b_ride"),
        ("C. BigCap>=80 + Loss + PureGov + D2Open[2..8%] | BO->Ride", base_g & s1["d2_owin"] & s1["bo_hit"], "rb_ride", "dt_b_ride"),
        ("D. BigCap>=80 + Loss + PureGov + BigAlly | BO->Ride", base_g & s1["has_big_ally"] & s1["bo_hit"], "rb_ride", "dt_b_ride"),
        ("E. BigCap>=50 + Loss + PureGov + D2Open[2..8%] | BO->Ride", (s1["float_mv_yi"]>=50) & s1["is_loss"] & s1["p_true_gov"] & s1["d2_owin"] & s1["bo_hit"], "rb_ride", "dt_b_ride"),
        ("F. BigCap>=80 + Loss + PureGov | BO->MA5(Trend)", base_g & s1["bo_hit"], "rb_ma5", "dt_b_ma5"),
        ("G. BigCap>=80 + Loss + PureGov | Open->Ride", base_g, "ro_ride", "dt_o_ride"),
        ("H. BigCap>=80 + Loss + PureGov + D2Open[2..8%] | Open->Ride", base_g & s1["d2_owin"], "ro_ride", "dt_o_ride"),
    ]
    for nm, mk, rcol, ecol in variants:
        sub = s1[mk]
        sub_l = s1[mk & s1["no_retail_loto"]]
        m120 = summarize_trades(sub, rcol, "dt2", ecol, hs300, 120.0, "amt_yi")
        m80 = summarize_trades(sub, rcol, "dt2", ecol, hs300, 80.0, "amt_yi")
        ml = summarize_trades(sub_l, rcol, "dt2", ecol, hs300, 120.0, "amt_yi")
        print(f"\n  [{nm}]")
        if m120["n"] > 0:
            print(f"    ALL 120bp: n={m120['n']:4d} wr={m120['wr%']:4.1f}% avg={m120['avg%']:+5.2f}% med={m120['med%']:+5.2f}% p10={m120['p10%']:+5.2f}% plr={m120['plr']:.2f} | dew={m120['dew_avg%']:+5.2f}%(nav={m120['dew_nav']:.2f}x) ss={m120['ss_nav']:.2f}x(mdd={m120['ss_mdd%']:.1f}%,ex300={m120['ex300_pp']:+.0f}pp) | 80bp_avg={m80['avg%']:+5.2f}%(ss={m80['ss_nav']:.2f}x)")
            parts = []
            for pn, pf in split_periods(sub, "dt2"):
                sp = summarize_trades(pf, rcol, "dt2", ecol, hs300, 120.0, "amt_yi")
                if sp["n"] > 0:
                    parts.append(f"{pn}:n={sp['n']},wr={sp['wr%']}%,avg={sp['avg%']:+.2f}%,plr={sp['plr']:.2f}")
            print("    PERIODS  : " + " | ".join(parts))
        if ml["n"] > 0:
            print(f"    LOTO120bp: n={ml['n']:4d} wr={ml['wr%']:4.1f}% avg={ml['avg%']:+5.2f}% med={ml['med%']:+5.2f}% plr={ml['plr']:.2f} | dew={ml['dew_avg%']:+5.2f}% ss={ml['ss_nav']:.2f}x(ex300={ml['ex300_pp']:+.0f}pp)")

    print("\n================ [3] Q8 SPOTCHECK: BigCap>=80 + Loss + PureGov + BO_Hit (Top 25 by D1 Amt) ================")
    show = s1[base_g & s1["bo_hit"]].sort_values("amt_yi", ascending=False).head(25)
    for r in show.itertuples(index=False):
        tgs = ("Op" if r.p_op_reform else "") + ("Ctrl" if r.p_ctrl else "") + ("SOE" if r.p_soe else "") + ("Cln" if r.p_distress_cln else "")
        print(f"  {r.dt1}->{r.dt2} {r.c6} {r.name:6s} [{tgs:7s}] mv={r.float_mv_yi:4.0f}亿 amt={r.amt_yi:4.1f}亿 o={r.d2_o_pct*100:+4.1f}% | 2B={int(r.d2_is_zt)} hi5={r.max_hi_5d*100:+5.1f}% bo_ride={(r.rb_ride*100):+5.1f}% bo_ma5={(r.rb_ma5*100):+5.1f}% | {r.sample_txt[:38]}")


if __name__ == "__main__":
    main()

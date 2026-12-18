#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Stage 3: LOTO (excl. Pangdonglai/Retail), M2/M3/1Y/3Y/5Y splits, S6.2 1to2 overlay & Q8 text-purity audit."""
from __future__ import annotations
import pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
QUAR_POOL = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_1to2.pkl")
sys.path.insert(0, str(SIM / "backtests_astock/rd_1to2_nextday_untrig_red_20261218"))
from _d15_metrics import summarize_trades, split_periods


def main() -> None:
    ssot = pickle.load(open(SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl", "rb"))
    hs300 = ssot["hs300_map"]
    df = pd.read_parquet(HERE / "_cache/gov_panel_5y.parquet")
    df["is_d2_buyable"] = ~df["d2_yizi_buy"].astype(bool)
    df["has_top_yz"] = df["top_yz_buy_yi"] >= 0.20
    df["has_big_ally"] = (df["top_yz_buy_yi"] >= 0.20) | (df["north_buy_yi"] >= 0.30) | (df["inst_buy_yi"] >= 0.30) | (df["lhb_inst_1d_yi"] >= 0.20)
    df["clean_lhb"] = df["lhb_lasa_pct"].fillna(0.0) < 0.15
    df["is_loss"] = df["pit_loss"].fillna(0.0) > 0.5
    df["low_pos"] = df["ret_60d"] < 0.20
    df["no_retail_loto"] = ~(df["kpl_plate"].str.contains("零售|商超|胖东来", na=False) | df["sample_txt"].str.contains("胖东来|调改|永辉|步步高|中百|东百", na=False))
    df["g_core"] = df["g1_op"] | df["g2_ctrl"] | df["g3_kpl"] | df["g3_not"]

    s1_10 = df[(df["streak"] == 1) & (~df["is_20cm"]) & (~df["is_yizi_d1"]) & df["is_d2_buyable"]].copy()

    print("================ [1] LOTO (EXCL. PANGDONGLAI/RETAIL) & MULTI-PERIOD AUDIT (120bp) ================")
    combos = [
        ("G1_OpTurnaround (All)", s1_10["g1_op"], "ro_ride", "dt_o_ride"),
        ("G1_OpTurnaround (Open->MA5)", s1_10["g1_op"], "ro_ma5", "dt_o_ma5"),
        ("G2_ControlChange (All Open->Ride)", s1_10["g2_ctrl"], "ro_ride", "dt_o_ride"),
        ("G3_Restr/SOE (Notice+KPL Open->Ride)", s1_10["g3_kpl"] | s1_10["g3_not"], "ro_ride", "dt_o_ride"),
        ("G_Core BigCap>=80 & Amt>=8 (Open->Ride)", s1_10["g_core"] & (s1_10["float_mv_yi"] >= 80) & (s1_10["amt_yi"] >= 8), "ro_ride", "dt_o_ride"),
        ("G_Core BigCap>=80 & Amt>=8 (Open->MA5)", s1_10["g_core"] & (s1_10["float_mv_yi"] >= 80) & (s1_10["amt_yi"] >= 8), "ro_ma5", "dt_o_ma5"),
        ("G_Core BigAmt>=10 & BigAlly (Open->Ride)", s1_10["g_core"] & (s1_10["amt_yi"] >= 10) & s1_10["has_big_ally"], "ro_ride", "dt_o_ride"),
        ("G_Core BigAmt>=10 & BigAlly (Open->MA5)", s1_10["g_core"] & (s1_10["amt_yi"] >= 10) & s1_10["has_big_ally"], "ro_ma5", "dt_o_ma5"),
        ("NonGov BigAmt>=10 & BigAlly (Open->MA5)", (~s1_10["gov_any"]) & (s1_10["amt_yi"] >= 10) & s1_10["has_big_ally"], "ro_ma5", "dt_o_ma5"),
        ("G_Core BigCap>=80 & Loss (Open->MA5)", s1_10["g_core"] & (s1_10["float_mv_yi"] >= 80) & s1_10["is_loss"], "ro_ma5", "dt_o_ma5"),
        ("G_Core BigCap>=80 & BO_Hit (BO->Ride)", s1_10["g_core"] & (s1_10["float_mv_yi"] >= 80) & s1_10["bo_hit"], "rb_ride", "dt_b_ride"),
        ("NonGov BigCap>=80 & BO_Hit (BO->Ride)", (~s1_10["gov_any"]) & (s1_10["float_mv_yi"] >= 80) & s1_10["bo_hit"], "rb_ride", "dt_b_ride"),
    ]
    for nm, mk, rcol, ecol in combos:
        sub_all = s1_10[mk]
        sub_loto = s1_10[mk & s1_10["no_retail_loto"]]
        m_all = summarize_trades(sub_all, rcol, "dt2", ecol, hs300, 120.0, "amt_yi")
        m_loto = summarize_trades(sub_loto, rcol, "dt2", ecol, hs300, 120.0, "amt_yi")
        print(f"  {nm:42s}")
        if m_all["n"] > 0:
            print(f"    ALL : n={m_all['n']:4d} wr={m_all['wr%']:4.1f}% avg={m_all['avg%']:+5.2f}% med={m_all['med%']:+5.2f}% plr={m_all['plr']:.2f} dew={m_all['dew_avg%']:+5.2f}% ss={m_all['ss_nav']:.2f}x(ex300={m_all['ex300_pp']:+.0f}pp)")
            parts = []
            for pn, pf in split_periods(sub_all, "dt2"):
                sp = summarize_trades(pf, rcol, "dt2", ecol, hs300, 120.0, "amt_yi")
                if sp["n"] > 0:
                    parts.append(f"{pn}:n={sp['n']},wr={sp['wr%']}%,avg={sp['avg%']:+.2f}%")
            print("    PER : " + " | ".join(parts))
        if m_loto["n"] > 0:
            print(f"    LOTO: n={m_loto['n']:4d} wr={m_loto['wr%']:4.1f}% avg={m_loto['avg%']:+5.2f}% med={m_loto['med%']:+5.2f}% plr={m_loto['plr']:.2f} dew={m_loto['dew_avg%']:+5.2f}% ss={m_loto['ss_nav']:.2f}x")

    # =========================================================================
    # BLOCK 2: Overlay on current S6.2 pool_1to2.pkl (Why did Yonghui pass/fail?)
    # =========================================================================
    print("\n================ [2] OVERLAY ON S6.2 pool_1to2.pkl (49k 5Y scored 1to2) ================")
    if QUAR_POOL.exists():
        p12 = pickle.load(open(QUAR_POOL, "rb"))["df_h"].copy()
        p12["c6"] = p12["c6"].astype(str).str.zfill(6)
        p12["dt1"] = p12["dt_str"].astype(str).str[:10]
        m = p12[["c6", "dt1", "d2_dt", "name", "plate", "score_active", "thr_vec", "common_ok", "open_in_win", "pass_l1", "pass_l2", "pass_l3", "pass_nd", "f_sp_outsider", "f_sq_mcap"]].merge(
            s1_10[["c6", "dt1", "g1_op", "g2_ctrl", "g3_restr", "g_core", "gov_any", "amt_yi", "float_mv_yi", "has_big_ally", "ro_ride", "ro_ma5", "rb_ride", "bo_hit", "dt2", "dt_o_ride", "dt_o_ma5", "dt_b_ride", "sample_txt"]],
            on=["c6", "dt1"], how="inner"
        )
        m["gate_ok"] = m["common_ok"].astype(bool) & m["open_in_win"].astype(bool) & m["pass_l1"].astype(bool) & m["pass_l2"].astype(bool) & m["pass_l3"].astype(bool) & m["pass_nd"].astype(bool)
        for lbl, mk in [
            ("S6.2 GateOK & Score>=Thr | GOV", m["gate_ok"] & (m["score_active"] >= m["thr_vec"]) & m["g_core"]),
            ("S6.2 GateOK & Score>=Thr | NonGOV", m["gate_ok"] & (m["score_active"] >= m["thr_vec"]) & (~m["gov_any"])),
            ("S6.2 GateOK (All 6k)     | GOV", m["gate_ok"] & m["g_core"]),
            ("S6.2 GateOK (All 6k)     | NonGOV", m["gate_ok"] & (~m["gov_any"])),
            ("S6.2 Blocked (Not GateOK)| GOV BigCap>=80", (~m["gate_ok"]) & m["g_core"] & (m["float_mv_yi"] >= 80)),
        ]:
            sub = m[mk]
            ro = summarize_trades(sub, "ro_ride", "dt2", "dt_o_ride", hs300, 120.0, "score_active")
            rb = summarize_trades(sub[sub["bo_hit"]], "rb_ride", "dt2", "dt_b_ride", hs300, 120.0, "score_active")
            rm = summarize_trades(sub, "ro_ma5", "dt2", "dt_o_ma5", hs300, 120.0, "score_active")
            print(f"  {lbl:42s} | n={len(sub):4d} | OpenRide:{ro.get('wr%',0):4.1f}%/{ro.get('avg%',0):+5.2f}% | OpenMA5:{rm.get('wr%',0):4.1f}%/{rm.get('avg%',0):+5.2f}% | BO_Ride(n={rb.get('n',0):3d}):{rb.get('wr%',0):4.1f}%/{rb.get('avg%',0):+5.2f}%")

        # Yonghui 2024 diagnostic inside current s_1to2!
        yh = m[(m["c6"] == "601933") & (m["dt1"].str.startswith("2024"))]
        print(f"\n  [Yonghui 601933 in current S6.2 s_1to2 (n={len(yh)})]:")
        if not yh.empty:
            print(yh[["dt1", "plate", "score_active", "thr_vec", "gate_ok", "open_in_win", "pass_l1", "pass_l2", "f_sp_outsider", "f_sq_mcap"]].to_string(index=False))

    # =========================================================================
    # BLOCK 3: Q8 TEXT PURITY & REAL BATTLE CASE AUDIT (Top 25 BigCap Governance 1B)
    # =========================================================================
    print("\n================ [3] Q8 AUDIT: TOP 25 BIG-CAP GOVERNANCE 1B BATTLES (MV>=80亿 & Amt>=8亿) ================")
    big_g = s1_10[s1_10["g_core"] & (s1_10["float_mv_yi"] >= 80) & (s1_10["amt_yi"] >= 8)].sort_values("amt_yi", ascending=False).head(25)
    for r in big_g.itertuples(index=False):
        gt = ("G1" if r.g1_op else "") + ("G2" if r.g2_ctrl else "") + ("G3" if (r.g3_kpl or r.g3_not) else "")
        print(f"  {r.dt1} {r.c6} {r.name:6s} [{gt:4s}] mv={r.float_mv_yi:5.0f}亿 amt={r.amt_yi:4.1f}亿 yz={r.top_yz_buy_yi:.2f}亿({r.top_yz_names[:14]:14s}) | 2B={int(r.d2_is_zt)} hi5={r.max_hi_5d*100:+5.1f}% ride={r.ro_ride*100:+5.1f}% ma5={r.ro_ma5*100:+5.1f}% | {r.sample_txt[:42]}")


if __name__ == "__main__":
    main()

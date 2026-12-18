#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Stage 2: Comprehensive 5Y governance narrative backtest across 10cm/20cm/2B/3B/swing + ablation + LOTO."""
from __future__ import annotations
import pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path.insert(0, str(SIM / "backtests_astock/rd_1to2_nextday_untrig_red_20261218"))
from _d15_metrics import summarize_trades, split_periods


def stats_line(df: pd.DataFrame, ret_col: str, exit_col: str, hs300: dict, fee: float = 120.0, buy_col: str = "dt2") -> str:
    sub = df[df[ret_col].notna()].copy()
    if sub.empty:
        return "n=0"
    promo = sub["d2_is_zt"].mean() * 100.0 if "d2_is_zt" in sub.columns else np.nan
    hi5 = sub["max_hi_5d"].mean() * 100.0 if "max_hi_5d" in sub.columns else np.nan
    zt5 = sub["zt_next5d"].mean() if "zt_next5d" in sub.columns else np.nan
    m = summarize_trades(sub, ret_col, buy_col, exit_col, hs300, fee, score_col="amt_yi")
    return (
        f"n={m['n']:5d} | 2B={promo:4.1f}% hi5={hi5:+5.1f}% zt5={zt5:.2f} | "
        f"wr={m['wr%']:4.1f}% avg={m['avg%']:+5.2f}% med={m['med%']:+5.2f}% p10={m['p10%']:+5.2f}% plr={m['plr']:.2f} | "
        f"dew={m['dew_avg%']:+5.2f}%(nav={m['dew_nav']:.2f}x) ss={m['ss_nav']:.2f}x(mdd={m['ss_mdd%']:.1f}%,ex300={m['ex300_pp']:+.0f}pp)"
    )


def main() -> None:
    ssot = pickle.load(open(SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl", "rb"))
    hs300 = ssot["hs300_map"]
    df = pd.read_parquet(HERE / "_cache/gov_panel_5y.parquet")
    df["is_d2_buyable"] = ~df["d2_yizi_buy"].astype(bool)
    df["d2_o_ok_10"] = df["d2_o_pct"].between(0.022, 0.078)
    df["d2_dip_10"] = df["d2_o_pct"].between(-0.04, 0.02)
    df["has_top_yz"] = df["top_yz_buy_yi"] >= 0.20
    df["has_big_ally"] = (df["top_yz_buy_yi"] >= 0.20) | (df["north_buy_yi"] >= 0.30) | (df["inst_buy_yi"] >= 0.30) | (df["lhb_inst_1d_yi"] >= 0.20)
    df["clean_lhb"] = df["lhb_lasa_pct"].fillna(0.0) < 0.15
    df["is_loss"] = df["pit_loss"].fillna(0.0) > 0.5
    df["is_low_roe"] = df["pit_roe"].fillna(99.0) < 3.0
    df["low_pos"] = df["ret_60d"] < 0.20
    df["no_retail_loto"] = ~(df["kpl_plate"].str.contains("零售|商超|胖东来", na=False) | df["sample_txt"].str.contains("胖东来|调改|永辉|步步高|中百|东百", na=False))

    # =========================================================================
    # BLOCK 1: 10cm First-Board Continuation & Taxonomy (Buyable D2 Open & D2 Breakout, 120bp)
    # =========================================================================
    s1_10 = df[(df["streak"] == 1) & (~df["is_20cm"]) & (~df["is_yizi_d1"]) & df["is_d2_buyable"]].copy()
    print(f"================ [1] 10cm 1B TAXONOMY & CONTINUATION (buyable n={len(s1_10):,}, 120bp) ================")
    groups = [
        ("C0_NonGov (Control)", ~s1_10["gov_any"]),
        ("G_Any (All Gov)", s1_10["gov_any"]),
        ("  G1_OpTurnaround (胖东来/调改/赋能)", s1_10["g1_op"]),
        ("  G2_ControlChange (易主/股转/战投)", s1_10["g2_ctrl"]),
        ("  G3_Restructure/SOE (国改/重整/剥离)", s1_10["g3_restr"]),
        ("  G_MultiSource (>=2 PIT sources)", s1_10["gov_src_cnt"] >= 2),
        ("  G_StrictNotice+KPL (No pure broker)", s1_10["g1_op"] | s1_10["g2_ctrl"] | s1_10["g3_kpl"] | s1_10["g3_not"]),
    ]
    print("--- (1A) Entry: D2_OPEN -> Exit: S1TO2_RIDE (120bp) ---")
    for nm, mk in groups:
        print(f"  {nm:40s} | {stats_line(s1_10[mk], 'ro_ride', 'dt_o_ride', hs300, 120.0)}")
    print("--- (1B) Entry: D2_OPEN -> Exit: MA5_TREND (5-day trend hold, 120bp) ---")
    for nm, mk in groups:
        print(f"  {nm:40s} | {stats_line(s1_10[mk], 'ro_ma5', 'dt_o_ma5', hs300, 120.0)}")
    print("--- (1C) Entry: D2_BREAKOUT(+6.5% / open+1.2%) -> Exit: S1TO2_RIDE (120bp) ---")
    for nm, mk in groups:
        print(f"  {nm:40s} | {stats_line(s1_10[mk & s1_10['bo_hit']], 'rb_ride', 'dt_b_ride', hs300, 120.0)}")
    print("--- (1D) Multi-Horizon Raw Continuation (D2_OPEN -> T+1O / T+3C / T+5C, 120bp avg%) ---")
    for nm, mk in groups:
        sub = s1_10[mk]
        if sub.empty: continue
        vals = [((1 + sub[c].dropna()) * 0.988 - 1).mean() * 100.0 for c in ("ro_t1o", "ro_t1c", "ro_t3c", "ro_t5c", "ro_ma5")]
        br_post = sub["b_post5"].mean()
        print(f"  {nm:40s} | n={len(sub):5d} | T+1O={vals[0]:+5.2f}% T+1C={vals[1]:+5.2f}% T+3C={vals[2]:+5.2f}% T+5C={vals[3]:+5.2f}% MA5={vals[4]:+5.2f}% | post5d_broker={br_post:.3f}")

    # =========================================================================
    # BLOCK 2: CONFOUNDING ABLATION (Gov vs NonGov across Big Cap / Top Youzi / Distress / Diffusion)
    # =========================================================================
    print("\n================ [2] 10cm 1B CONFOUNDING ABLATION: GOV vs NON-GOV (D2_OPEN -> RIDE & MA5, 120bp) ================")
    g_core = s1_10["g1_op"] | s1_10["g2_ctrl"] | s1_10["g3_kpl"] | s1_10["g3_not"]
    dims = [
        ("SmallCap (MV < 40亿)", s1_10["float_mv_yi"] < 40),
        ("MidCap (40 <= MV < 100亿)", s1_10["float_mv_yi"].between(40, 100)),
        ("BigCap (MV >= 100亿)", s1_10["float_mv_yi"] >= 100),
        ("BigAmt (D1 Amt >= 10亿)", s1_10["amt_yi"] >= 10),
        ("HugeAmt (D1 Amt >= 20亿)", s1_10["amt_yi"] >= 20),
        ("TopYouzi D1 (>=2000万)", s1_10["has_top_yz"]),
        ("BigAlly (TopYZ/North/Inst)", s1_10["has_big_ally"]),
        ("BigCap(>=80亿) + BigAmt(>=8亿)", (s1_10["float_mv_yi"] >= 80) & (s1_10["amt_yi"] >= 8)),
        ("BigAmt(>=10亿) + BigAlly", (s1_10["amt_yi"] >= 10) & s1_10["has_big_ally"]),
        ("PIT Loss (Distressed)", s1_10["is_loss"]),
        ("Traditional Industry + LowPos60", s1_10["is_trad"] & s1_10["low_pos"]),
        ("BigCap(>=80亿) + PIT Loss", (s1_10["float_mv_yi"] >= 80) & s1_10["is_loss"]),
        ("BigCap(>=80亿) + LowPos60 + CleanLHB", (s1_10["float_mv_yi"] >= 80) & s1_10["low_pos"] & s1_10["clean_lhb"]),
        ("Sector Diffusion (gov_plate_sz>=3)", s1_10["gov_plate_sz"] >= 3),
    ]
    for dname, dmk in dims:
        for tag, gmk in [("GOV   ", g_core), ("NonGOV", ~s1_10["gov_any"])]:
            sub = s1_10[dmk & gmk]
            if len(sub) == 0:
                continue
            r_ride = summarize_trades(sub, "ro_ride", "dt2", "dt_o_ride", hs300, 120.0, "amt_yi")
            r_ma5 = summarize_trades(sub, "ro_ma5", "dt2", "dt_o_ma5", hs300, 120.0, "amt_yi")
            r_bo = summarize_trades(sub[sub["bo_hit"]], "rb_ride", "dt2", "dt_b_ride", hs300, 120.0, "amt_yi")
            hi5 = sub["max_hi_5d"].mean() * 100.0
            p2 = sub["d2_is_zt"].mean() * 100.0
            print(
                f"  {dname:36s} [{tag}] n={len(sub):4d} 2B={p2:4.1f}% hi5={hi5:+5.1f}% | "
                f"OpenRide:{r_ride.get('wr%',0):4.1f}%/{r_ride.get('avg%',0):+5.2f}%(dew={r_ride.get('dew_avg%',0):+5.2f}%) | "
                f"OpenMA5:{r_ma5.get('wr%',0):4.1f}%/{r_ma5.get('avg%',0):+5.2f}% | "
                f"BO_Ride(n={r_bo.get('n',0):3d}):{r_bo.get('wr%',0):4.1f}%/{r_bo.get('avg%',0):+5.2f}%"
            )

    # =========================================================================
    # BLOCK 3: 20cm FIRST BOARD (1to2 / Deep Dip / MA5 Trend)
    # =========================================================================
    s1_20 = df[(df["streak"] == 1) & df["is_20cm"] & (~df["is_yizi_d1"]) & df["is_d2_buyable"]].copy()
    print(f"\n================ [3] 20cm 1B GOVERNANCE vs CONTROL (buyable n={len(s1_20):,}, 120bp) ================")
    g20_core = s1_20["g1_op"] | s1_20["g2_ctrl"] | s1_20["g3_kpl"] | s1_20["g3_not"]
    for nm, mk, rcol, ecol in [
        ("20cm C0_NonGov | D2_Open->Ride", ~s1_20["gov_any"], "ro_ride", "dt_o_ride"),
        ("20cm G_Core    | D2_Open->Ride", g20_core, "ro_ride", "dt_o_ride"),
        ("20cm C0_NonGov | D2_Open->MA5", ~s1_20["gov_any"], "ro_ma5", "dt_o_ma5"),
        ("20cm G_Core    | D2_Open->MA5", g20_core, "ro_ma5", "dt_o_ma5"),
        ("20cm G_Core BigAmt(>=10亿) | Open->MA5", g20_core & (s1_20["amt_yi"] >= 10), "ro_ma5", "dt_o_ma5"),
        ("20cm C0_NonGov BigAmt(>=10亿) | Open->MA5", (~s1_20["gov_any"]) & (s1_20["amt_yi"] >= 10), "ro_ma5", "dt_o_ma5"),
        ("20cm G_Core LowOpen(<-2%) | Open->Ride", g20_core & (s1_20["d2_o_pct"] < -0.02), "ro_ride", "dt_o_ride"),
        ("20cm C0_NonGov LowOpen(<-2%) | Open->Ride", (~s1_20["gov_any"]) & (s1_20["d2_o_pct"] < -0.02), "ro_ride", "dt_o_ride"),
        ("20cm G_Core + BigAlly | Open->MA5", g20_core & s1_20["has_big_ally"], "ro_ma5", "dt_o_ma5"),
        ("20cm C0_NonGov + BigAlly | Open->MA5", (~s1_20["gov_any"]) & s1_20["has_big_ally"], "ro_ma5", "dt_o_ma5"),
    ]:
        print(f"  {nm:44s} | {stats_line(s1_20[mk], rcol, ecol, hs300, 120.0)}")

    # =========================================================================
    # BLOCK 4: OTHER STRATEGIES (2to3, 3to4, D2 Dip, D3 Fanbao Reversal)
    # =========================================================================
    print("\n================ [4] OTHER STRATEGIES: 2to3 / 3to4 / D2-Dip / D3-Fanbao (10cm, 120bp) ================")
    for stk, lbl in [(2, "2to3"), (3, "3to4")]:
        ss = df[(df["streak"] == stk) & (~df["is_20cm"]) & df["is_d2_buyable"]].copy()
        gc = ss["g1_op"] | ss["g2_ctrl"] | ss["g3_kpl"] | ss["g3_not"]
        for tag, mk in [(f"{lbl} C0_NonGov", ~ss["gov_any"]), (f"{lbl} G_Core", gc), (f"{lbl} G_Core BigCap(>=80亿)", gc & (ss["float_mv_yi"] >= 80)), (f"{lbl} NonGov BigCap(>=80亿)", (~ss["gov_any"]) & (ss["float_mv_yi"] >= 80))]:
            print(f"  {tag:32s} [Open->Ride] | {stats_line(ss[mk], 'ro_ride', 'dt_o_ride', hs300, 120.0)}")

    # D2 Dip (-4%..+2%) & D3 Fanbao on 10cm 1B
    for tag, mk, rcol, ecol, bcol in [
        ("10cm 1B D2_Dip(-4..+2) C0_NonGov -> MA5", (~s1_10["gov_any"]) & s1_10["d2_dip_10"], "ro_ma5", "dt_o_ma5", "dt2"),
        ("10cm 1B D2_Dip(-4..+2) G_Core -> MA5", g_core & s1_10["d2_dip_10"], "ro_ma5", "dt_o_ma5", "dt2"),
        ("10cm 1B D2_Dip BigCap(>=80) G_Core -> MA5", g_core & s1_10["d2_dip_10"] & (s1_10["float_mv_yi"] >= 80), "ro_ma5", "dt_o_ma5", "dt2"),
        ("10cm 1B D2_Dip BigCap(>=80) NonGov -> MA5", (~s1_10["gov_any"]) & s1_10["d2_dip_10"] & (s1_10["float_mv_yi"] >= 80), "ro_ma5", "dt_o_ma5", "dt2"),
        ("10cm 1B D3_Fanbao(+5%) C0_NonGov -> Ride", (~s1_10["gov_any"]) & s1_10["fb_hit"], "rf_ride", "dt_f_ride", "dt3"),
        ("10cm 1B D3_Fanbao(+5%) G_Core -> Ride", g_core & s1_10["fb_hit"], "rf_ride", "dt_f_ride", "dt3"),
        ("10cm 1B D3_Fanbao BigCap(>=80) G_Core -> Ride", g_core & s1_10["fb_hit"] & (s1_10["float_mv_yi"] >= 80), "rf_ride", "dt_f_ride", "dt3"),
    ]:
        print(f"  {tag:45s} | {stats_line(s1_10[mk], rcol, ecol, hs300, 120.0, bcol)}")


if __name__ == "__main__":
    main()

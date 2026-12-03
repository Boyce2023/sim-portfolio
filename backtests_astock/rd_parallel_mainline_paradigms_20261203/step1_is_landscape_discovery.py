#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_is_landscape_discovery.py
===============================
STRICTLY IS-ONLY (`2021-03-01 .. 2024-12-31`) exploration of Tracks P1..P4!
ZERO OOS (2025-2026) data is read or evaluated in this discovery script.
"""
from __future__ import annotations

import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _parallel_engine as pe  # noqa: E402


def build_is_signals_df(ctx: dict[str, Any]) -> pd.DataFrame:
    """
    Build IS-only (sig_date <= 2024-12-30, buy_date <= 2024-12-31) base pool
    covering ALL potential P1..P4 signal triggers from stock_flow_chip_pit + mainline_reflexivity_pit.
    """
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "float_mv_yi",
        "lock_top10_pct", "real_free_mcap_yi",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60",
        "turn_20d_mean", "amt_20d_mean",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi",
        "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
        "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
    ]
    df = pq.read_table(
        pe.STOCK_PQ,
        columns=cols,
        filters=[("date", ">=", "2021-02-20"), ("date", "<=", "2024-12-31")],
    ).to_pandas()
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    # Strictly causal prior-day features within each stock (t-1 relative to sig_date t)
    g = df.groupby("code6", sort=False)
    df["prev_streak"] = g["streak"].shift(1).fillna(0).astype(np.int16)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    df["prev_is_yizi"] = g["is_yizi"].shift(1).fillna(False).astype(bool)
    df["prev_amt_yi"] = g["amt_yi"].shift(1).fillna(0.0).astype(np.float32)
    df["prev_ret"] = g["ret"].shift(1).fillna(0.0).astype(np.float32)

    # Candidate superset on sig_date t (all <= 2024-12-30):
    # (1) ZT on day t (covers P1 1to2, P2 20cm ZT, P4 2to3 / 3to4, P3 ZT midcaps)
    # (2) 20cm big gain >= +10% (covers P2 20cm strong trend/non-ZT)
    # (3) Big midcap surge: amt_yi >= 8.0 and ret >= +5.0% (covers P3 Switch-Leader-Midcap)
    # (4) First-break leader: prev_streak >= 2 and not is_zt (covers P4 first-break rebound)
    cand_mask = (
        (~df["is_st"])
        & (df["listed_days"] >= 10)
        & (df["date"] >= "2021-03-01")
        & (df["date"] <= "2024-12-30")
        & (
            df["is_zt"]
            | ((df["mkt"] == "20cm") & (df["ret"] >= 0.10))
            | ((df["amt_yi"] >= 8.0) & (df["ret"] >= 0.05))
            | (df["prev_streak"] >= 2)
        )
    )
    cand = df[cand_mask].copy().reset_index(drop=True)
    d2i = ctx["d2i"]
    c2j = ctx["c2j"]
    cand = cand[cand["code6"].isin(c2j) & cand["date"].isin(d2i)].copy().reset_index(drop=True)
    cand["sig_ti"] = cand["date"].map(d2i).astype(np.int32)
    cand["j"] = cand["code6"].map(c2j).astype(np.int32)
    cand["buy_ti"] = cand["sig_ti"] + 1
    cal = ctx["cal"]
    cand["sig_date"] = cand["date"]
    cand["buy_date"] = [cal[t] for t in cand["buy_ti"].to_numpy()]

    # Attach t+1 09:25 auction status (strictly observable at 09:25 on buy_date)
    bti = cand["buy_ti"].to_numpy(np.int32)
    jj = cand["j"].to_numpy(np.int32)
    cand["buy_has_trade"] = ctx["has_trade"][bti, jj]
    cand["buy_is_st"] = ctx["is_st"][bti, jj]
    cand["buy_is_yizi"] = ctx["is_yizi"][bti, jj]
    cand["buy_lim"] = ctx["lim"][bti, jj]
    cand["buy_op_ret"] = (ctx["ao"][bti, jj] / ctx["pac"][bti, jj] - 1.0).astype(np.float32)
    cand["buy_hi_ret"] = (ctx["ah"][bti, jj] / ctx["pac"][bti, jj] - 1.0).astype(np.float32)
    cand["buy_close_ret"] = (ctx["ac"][bti, jj] / ctx["pac"][bti, jj] - 1.0).astype(np.float32)
    cand["buy_is_zt"] = ctx["is_zt"][bti, jj]

    # Filter strictly buyable at 09:25 (traded, non-ST, non-yizi, open < limit-up)
    buyable_0925 = (
        cand["buy_has_trade"]
        & (~cand["buy_is_st"])
        & (~cand["buy_is_yizi"])
        & np.isfinite(cand["buy_op_ret"])
        & (cand["buy_op_ret"] < cand["buy_lim"] - 0.004)
        & (cand["buy_op_ret"] > -cand["buy_lim"] + 0.004)
    )
    cand = cand[buyable_0925].copy().reset_index(drop=True)

    # Attach strictly PIT mainline features at sig_ti
    ml_df = pe.attach_mainline_vec(ctx, cand["sig_ti"].to_numpy(np.int32), cand["j"].to_numpy(np.int32))
    cand = pd.concat([cand, ml_df], axis=1)

    # Attach market context at sig_date
    mc = ctx["mkt_ctx"].rename(columns={"date": "sig_date"})
    cand = cand.merge(mc, on="sig_date", how="left")

    # Derived strictly causal micro features on sig_date
    cand["amt_ratio_20d"] = (cand["amt_yi"] / np.maximum(cand["amt_20d_mean"], 0.05)).astype(np.float32)
    cand["turn_ratio_20d"] = (cand["turn_pct"] / np.maximum(cand["turn_20d_mean"], 0.1)).astype(np.float32)
    cand["clean_risk"] = (
        (cand["reg_risk_10d"] == 0)
        & (cand["reg_letter_10d"] == 0)
        & (cand["halt_10d"] == 0)
        & (~cand["zdjk_active"])
        & (~cand["tox_90d"])
    )
    return cand


def main() -> None:
    t0 = time.time()
    print("[Step 1] Building IS-only PIT context (<= 2024-12-31)...", flush=True)
    ctx = pe.build_pit_context(cutoff="2024-12-31")
    print(f"  Context built in {time.time() - t0:.2f}s (T={ctx['T']}, N={ctx['N']})", flush=True)

    cand = build_is_signals_df(ctx)
    print(f"  IS candidate superset rows: {len(cand)} in {time.time() - t0:.2f}s", flush=True)

    # Load V23.2 U5_Full IS trades & empty days (2021-11-16..2024-12-31) to measure IS overlap & empty-day fill
    ra = pickle.load(open(pe.SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/research_assets_trunc2024.pkl", "rb"))
    sys.path.insert(0, str(pe.SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"))
    sys.path.insert(0, str(pe.SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"))
    sys.path.insert(0, str(pe.SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"))
    import step3_v231_merged_verification as s3m
    import _sim_engine as sim
    elig = s3m.build_elig_lookup(ra)
    strict_base_cfgs = {"3to4": ({}, True), "2to3": ({}, True), "4to5": ({}, True)}
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    r_34_full = {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}
    r_23_combo = {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}
    u5_cfgs = {**strict_base_cfgs, "20cm": (r_20_tr, True), "3to4": (r_34_full, True), "2to3": (r_23_combo, True)}
    vp_u5 = s3m.build_upgraded_v231_pools(ra, elig, u5_cfgs, fees=("030",))
    sr_u5 = sim.run_ten_strategy_single_slot(ra["cal_5y"], ra["px"], vp_u5, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    v23_pairs = set(zip(sr_u5["trades_df"]["buy_date"], sr_u5["trades_df"]["code6"]))
    cal_v23 = ra["cal_5y"]
    hm_v23 = sr_u5["hold_mask"]
    v23_empty_dts = {cal_v23[i] for i in range(len(cal_v23)) if not hm_v23[i]}
    print(f"  V23.2 IS trades={len(sr_u5['trades_df'])}, V23_IS empty days={len(v23_empty_dts)}/{len(cal_v23)}", flush=True)

    # Probe baseline & factor slices in IS ONLY across Tracks P1..P4!
    def _probe(name: str, sub: pd.DataFrame, rank_col: str, exit_cfg: dict[str, Any], buy_mode: str = "OPEN") -> None:
        if len(sub) < 15:
            print(f"  {name:38s} | n_cand={len(sub):5d} (too small)")
            return
        res = pe.run_standalone_sim(ctx, sub, rank_col=rank_col, buy_mode=buy_mode, exit_cfg=exit_cfg, fee_rt=0.0030, lo_cal="2021-03-01", hi_cal="2024-12-31")
        w = res["windows"]["IS"]
        ew = res["ew"]["IS"]
        tdf = res["trades_df"]
        ov = sum(1 for r in tdf.itertuples(index=False) if (r.buy_date, r.code6) in v23_pairs) if not tdf.empty else 0
        emp = sum(1 for r in tdf.itertuples(index=False) if r.buy_date in v23_empty_dts) if not tdf.empty else 0
        print(
            f"  {name:38s} | cand={len(sub):5d} | S1: n={w['n']:3d} wr={w['wr_pct']:4.1f}% mean={w['mean_pct']:+5.2f}% plr={w['plr']:4.2f} nav={w['nav']:7.2f}x mdd={w['mdd_pct']:4.1f}% cal={w['calmar']:5.1f} | EW: {ew['ew_cohort_mult']:6.2f}x ({ew['mean_pct']:+5.2f}%) | ov={ov} emp={emp}"
        )

    # Base sub-universes in IS
    p1_base = cand[cand["mkt"].isin(["SH10", "SZ10"]) & cand["is_zt"] & (cand["streak"] == 1) & (~cand["is_yizi"]) & cand["clean_risk"]].copy()
    p2_base = cand[(cand["mkt"] == "20cm") & cand["is_zt"] & (cand["streak"] == 1) & (~cand["is_yizi"]) & cand["clean_risk"]].copy()
    p3_base = cand[(cand["amt_yi"] >= 10.0) & (cand["ret"] >= 0.05) & cand["clean_risk"]].copy()
    p4a_base = cand[cand["mkt"].isin(["SH10", "SZ10"]) & cand["is_zt"] & (cand["streak"] == 2) & (~cand["is_yizi"]) & cand["clean_risk"]].copy()
    p4b_base = cand[cand["mkt"].isin(["SH10", "SZ10"]) & (cand["prev_streak"].isin([2, 3])) & (~cand["is_zt"]) & (~cand["is_dt"]) & cand["clean_risk"]].copy()

    print("\n=== [IS ONLY] P1: 10cm 1-board Mainline Resonance (Resonance-1to2B) ===", flush=True)
    _probe("P1_All_Open[-3%,+8%]_D2C", p1_base[(p1_base["buy_op_ret"] >= -0.03) & (p1_base["buy_op_ret"] <= 0.08)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P1_FlatWeak[-2%,+2.2%]_NoBrk_T4>=55", p1_base[(p1_base["buy_op_ret"] >= -0.02) & (p1_base["buy_op_ret"] < 0.022) & (p1_base["dual_t4_nb"] >= 55) & (p1_base["best_sub_nb_brk"] == 0)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P1_FlatWeak[-2%,+2.2%]_Q1Q2_Sp>0", p1_base[(p1_base["buy_op_ret"] >= -0.02) & (p1_base["buy_op_ret"] < 0.022) & ((p1_base["any_q1"] == 1) | (p1_base["any_q2"] == 1)) & (p1_base["best_sub_sp"] >= 1.0) & (p1_base["any_brk"] == 0)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P1_ModGreen[0%,+5%]_Q1_Sp>=1.5_NoBrk", p1_base[(p1_base["buy_op_ret"] >= 0.0) & (p1_base["buy_op_ret"] <= 0.05) & (p1_base["any_q1"] == 1) & (p1_base["best_sub_sp"] >= 1.5) & (p1_base["any_brk"] == 0)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P1_BigCore>150yi_or_>50px_Q1Q2", p1_base[((p1_base["float_mv_yi"] > 150) | (p1_base["close"] > 50)) & (p1_base["buy_op_ret"] >= -0.02) & (p1_base["buy_op_ret"] <= 0.06) & (p1_base["dual_t4_nb"] >= 50) & (cand.loc[p1_base.index, "any_brk"] == 0)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P1_Bcn08_FlatRed[-3%,+4%]_NoLasa", p1_base[(p1_base["any_bcn08"] == 1) & (p1_base["any_brk"] == 0) & (p1_base["buy_op_ret"] >= -0.03) & (p1_base["buy_op_ret"] <= 0.04) & (p1_base["lhb_lasa_buy_pct"].fillna(0) < 15)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P1_Top3Sub_EarlySeal_Lock35_Open[0,5]", p1_base[(p1_base["best_sub_rk_t4_nb"] <= 3) & (p1_base["any_brk"] == 0) & (p1_base["first_seal_hhmm"].fillna(1500) <= 1030) & (p1_base["lock_top10_pct"].fillna(0) >= 35) & (p1_base["buy_op_ret"] >= 0.0) & (p1_base["buy_op_ret"] <= 0.05)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})

    print("\n=== [IS ONLY] P2: 20cm Non-DeepOpen Mainline Resonance (Resonance-20cmB) ===", flush=True)
    _probe("P2_All_NonDeep[-2.9%,+8%]_D2C", p2_base[(p2_base["buy_op_ret"] > -0.03) & (p2_base["buy_op_ret"] <= 0.08)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P2_NonDeep[-2.9%,+6%]_T4>=50_NoBrk", p2_base[(p2_base["buy_op_ret"] > -0.03) & (p2_base["buy_op_ret"] <= 0.06) & (p2_base["dual_t4_nb"] >= 50) & (p2_base["any_brk"] == 0)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P2_NonDeep_Inst>0.3_NoBrk_D4C", p2_base[(p2_base["buy_op_ret"] > -0.03) & (p2_base["buy_op_ret"] <= 0.08) & (p2_base["lhb_inst_net_yi"].fillna(0) >= 0.3) & (p2_base["any_brk"] == 0)], "lhb_inst_net_yi", {"mode": "HOLD_CLOSE", "hold_days": 3})
    _probe("P2_NonDeep_YouziOrInst_Q1Q2_NoBrk", p2_base[(p2_base["buy_op_ret"] > -0.03) & (p2_base["buy_op_ret"] <= 0.06) & ((p2_base["lhb_inst_net_yi"].fillna(0) >= 0.2) | (p2_base["lhb_youzi_net_yi"].fillna(0) >= 0.3)) & ((p2_base["any_q1"] == 1) | (p2_base["any_q2"] == 1)) & (p2_base["any_brk"] == 0)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P2_Strong陽>=12%_Q1_NoBrk_Open[-2,4]", cand[(cand["mkt"] == "20cm") & (cand["ret"] >= 0.12) & (~cand["is_zt"]) & cand["clean_risk"] & (cand["any_q1"] == 1) & (cand["any_brk"] == 0) & (cand["buy_op_ret"] >= -0.02) & (cand["buy_op_ret"] <= 0.04)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})

    print("\n=== [IS ONLY] P3: Mainline Switch Ignition Midcap Leader (Switch-Leader-Midcap) ===", flush=True)
    _probe("P3_Amt>=15_Ret>=5_Top3_Rot>0.2_D3C", p3_base[(p3_base["amt_yi"] >= 15.0) & (p3_base["best_sub_rk_t4_nb"] <= 3) & (p3_base["best_sub_rot"] >= 0.20) & (p3_base["any_brk"] == 0) & (p3_base["buy_op_ret"] >= -0.02) & (p3_base["buy_op_ret"] <= 0.05)], "amt_yi", {"mode": "HOLD_CLOSE", "hold_days": 2})
    _probe("P3_Amt>=12_Q1_Top2_NoBrk_D3C", p3_base[(p3_base["amt_yi"] >= 12.0) & (p3_base["best_sub_rk_t4_nb"] <= 2) & (p3_base["any_q1"] == 1) & (p3_base["any_brk"] == 0) & (p3_base["buy_op_ret"] >= -0.02) & (p3_base["buy_op_ret"] <= 0.05)], "amt_yi", {"mode": "HOLD_CLOSE", "hold_days": 2})
    _probe("P3_Amt>=10_ZT_Top3_Q1Q2_D2C", p3_base[(p3_base["amt_yi"] >= 10.0) & (p3_base["is_zt"]) & (p3_base["best_sub_rk_t4_nb"] <= 3) & ((p3_base["any_q1"] == 1) | (p3_base["any_q2"] == 1)) & (p3_base["any_brk"] == 0) & (p3_base["buy_op_ret"] >= -0.02) & (p3_base["buy_op_ret"] <= 0.06)], "amt_yi", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P3_Amt>=10_Rot>=0.25_InstOrRz_D4C", p3_base[(p3_base["amt_yi"] >= 10.0) & (p3_base["best_sub_rot"] >= 0.25) & (p3_base["any_brk"] == 0) & ((p3_base["lhb_inst_net_yi"].fillna(0) >= 0.3) | (p3_base["rzjme_yi"].fillna(0) >= 0.5)) & (p3_base["buy_op_ret"] >= -0.02) & (p3_base["buy_op_ret"] <= 0.05)], "dual_t4_nb", {"mode": "HOLD_CLOSE", "hold_days": 3})

    print("\n=== [IS ONLY] P4: Mainline Multi-Wave Relay / First-Break Rebound (Resonance-Relay) ===", flush=True)
    _probe("P4A_2to3_HiOpen[+2.5%,+8%]_All", p4a_base[(p4a_base["buy_op_ret"] > 0.025) & (p4a_base["buy_op_ret"] <= 0.08)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P4A_2to3_HiOpen[+2.5%,+8%]_Q1_Sp>=1.5", p4a_base[(p4a_base["buy_op_ret"] > 0.025) & (p4a_base["buy_op_ret"] <= 0.08) & (p4a_base["any_q1"] == 1) & (p4a_base["best_sub_sp"] >= 1.5) & (p4a_base["any_brk"] == 0)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P4A_2to3_MidOpen[-3%,+8%]_Sp>=1.5_NoLasa", p4a_base[(p4a_base["buy_op_ret"] >= -0.03) & (p4a_base["buy_op_ret"] <= 0.08) & (p4a_base["best_sub_sp"] >= 1.5) & (p4a_base["any_brk"] == 0) & (p4a_base["lhb_lasa_buy_pct"].fillna(0) < 15)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P4B_Prev23_FirstBreak_RealRed_Q1", p4b_base[(p4b_base["close"] > p4b_base["open"]) & (p4b_base["any_q1"] == 1) & (p4b_base["any_brk"] == 0) & (p4b_base["buy_op_ret"] >= -0.04) & (p4b_base["buy_op_ret"] <= 0.04)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})
    _probe("P4B_Prev23_FirstBreak_All_T4>=50", p4b_base[(p4b_base["dual_t4_nb"] >= 50) & (p4b_base["any_brk"] == 0) & (p4b_base["buy_op_ret"] >= -0.05) & (p4b_base["buy_op_ret"] <= 0.03)], "dual_t4_nb", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4})

    # Save IS cand cache for fast deep factor-matrix research in Step 2!
    cand.to_parquet(CACHE_DIR / "is_candidates_cache.parquet", index=False)
    print(f"\n[SAVED] {CACHE_DIR / 'is_candidates_cache.parquet'} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()

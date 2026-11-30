#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
task2_four_waves_autopsy.py
Deep forensic autopsy of the 4 major 2025-11 .. 2026-09 waves in V2.1 Regime_Router:
  1) 2025-11..12: Commercial Aerospace / Defense (why cash until 2025-12-22?)
  2) 2026-02..03: Energy / Resources (why bought 旗滨/天海防务 instead of true energy/resource dragons?)
  3) 2026-04..06: Optics -> PCB -> MLCC -> Specialty Gas (13 named stocks: rank, gate block, & sell-away profit)
  4) 2026-08..09: Fake Beta chop trap (index-weight illusion vs true breadth; zero-lookahead filter design)

Zero akshare / Zero yfinance. Peak RSS < 1.8 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
INST_ROOT = f"{SIM}/backtests_astock/inst_beta_20261127"
W2B_MMAP = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap"
W3_CACHE = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards/_cache"
C1_FAC_DIR = f"{W3_CACHE}/1c_factors"
W3_ALT_DIR = f"{W3_CACHE}/alt_factors"
V2_ROOT = f"{INST_ROOT}/v2_upgrade"
P4_DIR = f"{V2_ROOT}/p4_v21_final"
V21_SCORE_DIR = f"{P4_DIR}/_cache/scores_v21"
A2_VALVE_PARQ = f"{V2_ROOT}/astock2_v2_track/macro_trend_beta_valve_v2_pit.parquet"
P1_VALVE_PARQ = f"{V2_ROOT}/p1_beta_valve/beta_valve_v2_pit.parquet"

OUT_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p2_fresh_face_and_miss_autopsy"
CACHE_DIR = f"{OUT_DIR}/_cache"

sys.path.insert(0, P4_DIR)
sys.path.insert(0, f"{V2_ROOT}/p2_exit_and_entry_floor")
from _common_v21 import get_grid_meta
from step2_run_v21_backtest_and_audit import _load_top30
from exit_engine_v2 import MarketArraysV2, simulate_portfolio_v2, E7_CHAMPION_DEFAULTS


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def diagnose_gate_failure(t: int, j2b: int, v2b: dict, strat: str = "IB2") -> list[str]:
    """Return exact V2.1 entry/gate blockers for stock j2b at day t close."""
    reasons = []
    if not bool(v2b["trad"][t, j2b]):
        reasons.append("NOT_TRADABLE")
    if bool(v2b["is_st"][t, j2b]):
        reasons.append("IS_ST")
    if int(v2b["pit_u_star"][t, j2b]) == 1:
        reasons.append("IS_U_PIT")
    hp = float(np.nan_to_num(v2b["hp"][t, j2b], nan=0.0))
    if hp >= 25.0:
        reasons.append(f"HP>=25({hp:.1f}%)")
    ld = float(np.nan_to_num(v2b["ldays"][t, j2b], nan=0.0))
    if ld < 120:
        reasons.append(f"LDAYS<120({int(ld)})")
    fmv = float(np.nan_to_num(v2b["fmv"][t, j2b], nan=0.0))
    if fmv < 60.0:
        reasons.append(f"FMV<60({fmv:.1f})")
    amt20 = float(np.nan_to_num(v2b["amt20"][t, j2b], nan=0.0)) / 1e8
    if amt20 < 3.0:
        reasons.append(f"AMT20<3yi({amt20:.2f})")
    amt20_60 = float(np.nan_to_num(v2b["amt20_60"][t, j2b], nan=0.8))
    if amt20_60 < 0.70:
        reasons.append(f"AMT20_60<0.70({amt20_60:.2f})")
    amt_spk = float(np.nan_to_num(v2b["amt_spk"][t, j2b], nan=1.0))
    if amt_spk >= 3.20:
        reasons.append(f"AMT_SPK>=3.2({amt_spk:.2f})")
    zt5 = int(np.nan_to_num(v2b["zt_5d"][t, j2b], nan=0))
    if zt5 > 2:
        reasons.append(f"ZT5D>2({zt5})")
    c_t = float(v2b["ac"][t, j2b])
    m20 = float(v2b["ma20"][t, j2b])
    cma20 = (c_t / m20 - 1.0) if (np.isfinite(c_t) and np.isfinite(m20) and m20 > 0) else -1.0
    if cma20 < -0.02:
        reasons.append(f"CMA20<-2%({cma20*100:.1f}%)")
    sw3 = float(np.nan_to_num(v2b["sw3_sc"][t, j2b], nan=0.35))
    sw2 = float(np.nan_to_num(v2b["sw2_sc"][t, j2b], nan=0.35))
    in3_r20 = float(np.nan_to_num(v2b["in3_r20"][t, j2b], nan=0.35))
    in3_r5 = float(np.nan_to_num(v2b["in3_r5"][t, j2b], nan=0.35))
    in3_fmv = float(np.nan_to_num(v2b["in3_fmv"][t, j2b], nan=0.40))
    if strat == "IB2":
        if sw3 < 0.75 and sw2 < 0.80:
            reasons.append(f"SW_IGNIT_LOW(sw3={sw3:.2f},sw2={sw2:.2f})")
        if not ((in3_r20 >= 0.65) or (in3_r5 >= 0.72 and in3_r20 >= 0.50)):
            reasons.append(f"IN_SW3_LAG(r20={in3_r20:.2f},r5={in3_r5:.2f})")
        if fmv < 100.0 and in3_fmv < 0.65:
            reasons.append(f"FMV<100&IN3_FMV<0.65({fmv:.0f},{in3_fmv:.2f})")
    elif strat == "IB3":
        if sw3 < 0.78:
            reasons.append(f"SW3<0.78({sw3:.2f})")
        if not ((in3_r20 >= 0.65) or (in3_r5 >= 0.72 and in3_r20 >= 0.50)):
            reasons.append(f"IN_SW3_LAG(r20={in3_r20:.2f},r5={in3_r5:.2f})")
        if in3_fmv < 0.40:
            reasons.append(f"IN3_FMV<0.40({in3_fmv:.2f})")
    gm_trap = float(np.nan_to_num(v2b["gm_trap"][t, j2b], nan=0.0))
    gm_qoq = float(np.nan_to_num(v2b["gm_qoq"][t, j2b], nan=0.0))
    ocf_np = float(np.nan_to_num(v2b["ocf_np"][t, j2b], nan=0.5))
    np_qoq = float(np.nan_to_num(v2b["np_qoq"][t, j2b], nan=0.0))
    if ((gm_trap >= 1.0) and (ocf_np < 0.0)) or ((gm_qoq < -5.0) and (np_qoq < -20.0) and (ocf_np < 0.0)):
        reasons.append("GM_OCF_BAD")
    return reasons


def main():
    t0 = time.time()
    meta = get_grid_meta()
    i0_2b = meta["i0_2b"]
    T_e, N, dates = meta["T_e"], meta["N"], meta["dates_ev"]
    codes_2b = meta["codes_2b"]
    c6_to_j2b = {str(c): j for j, c in enumerate(codes_2b)}
    names = json.load(open(f"{W3_CACHE}/stock_names_map.json", encoding="utf-8"))
    vocab = json.load(open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8"))
    sw1_names, sw2_names, sw3_names = vocab["sw1"], vocab["sw2"], vocab["sw3"]

    # Load mmap'd V2.1 score matrices + raw feature handles
    mat_r = np.load(f"{V21_SCORE_DIR}/Regime_Router_mat.npy", mmap_mode="r")
    mat_ib1 = np.load(f"{V21_SCORE_DIR}/IB1_PolicySurge_mat.npy", mmap_mode="r")
    mat_ib2 = np.load(f"{V21_SCORE_DIR}/IB2_MainTrend_mat.npy", mmap_mode="r")
    mat_ib3 = np.load(f"{V21_SCORE_DIR}/IB3_SubBetaRotation_mat.npy", mmap_mode="r")
    mat_ib4 = np.load(f"{V21_SCORE_DIR}/IB4_USMappingScissor_mat.npy", mmap_mode="r")
    mat_ib5 = np.load(f"{V21_SCORE_DIR}/IB5_SlowBullQuality_mat.npy", mmap_mode="r")

    v2b = {
        "trad": np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0_2b:],
        "buy_T1": np.load(f"{W2B_MMAP}/raw/buyable_T1.npy", mmap_mode="r")[i0_2b:],
        "is_st": np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0_2b:],
        "bt": np.load(f"{W2B_MMAP}/raw/board_type.npy"),
        "ldays": np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0_2b:],
        "fmv": np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0_2b:],
        "amt20": np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0_2b:],
        "amt20_60": np.load(f"{W3_CACHE}/amt20_60_ratio.npy", mmap_mode="r"),
        "amt_spk": np.load(f"{W3_CACHE}/amt_spike_t0.npy", mmap_mode="r"),
        "zt_5d": np.load(f"{W3_CACHE}/zt_cnt_5d.npy", mmap_mode="r"),
        "ac": np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0_2b:],
        "ao": np.load(f"{W2B_MMAP}/raw/adj_open.npy", mmap_mode="r")[i0_2b:],
        "ac_ff": np.load(f"{W3_CACHE}/adj_c_ff.npy", mmap_mode="r"),
        "ma20": np.load(f"{W3_CACHE}/ma_20.npy", mmap_mode="r"),
        "ma60": np.load(f"{W3_CACHE}/ma_60.npy", mmap_mode="r"),
        "r1d": np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0_2b:],
        "r20d": np.load(f"{W2B_MMAP}/raw/ret_20d.npy", mmap_mode="r")[i0_2b:],
        "pit_u_star": np.load(f"{P4_DIR}/_cache/pit_unprofitable_star.npy", mmap_mode="r"),
        "hp": np.load(f"{C1_FAC_DIR}/f6_fund_hold_pct_float.npy", mmap_mode="r"),
        "sw1": np.load(f"{W2B_MMAP}/raw/sw_l1.npy", mmap_mode="r")[i0_2b:],
        "sw2": np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[i0_2b:],
        "sw3": np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[i0_2b:],
        "sw3_sc": np.load(f"{W3_CACHE}/sw3_ignit_score.npy", mmap_mode="r"),
        "sw2_sc": np.load(f"{W3_CACHE}/sw2_sector_score.npy", mmap_mode="r"),
        "in3_r20": np.load(f"{W3_CACHE}/in_sw3_ret20_rank.npy", mmap_mode="r"),
        "in3_r5": np.load(f"{W3_CACHE}/in_sw3_ret5_rank.npy", mmap_mode="r"),
        "in3_fmv": np.load(f"{W3_CACHE}/in_sw3_fmv_rank.npy", mmap_mode="r"),
        "gm_trap": np.load(f"{C1_FAC_DIR}/f2_trap_gm_collapse_h09.npy", mmap_mode="r"),
        "gm_qoq": np.load(f"{C1_FAC_DIR}/f2_gm_q_chg_qoq.npy", mmap_mode="r"),
        "ocf_np": np.load(f"{C1_FAC_DIR}/f2_ocf_ttm_to_np_ttm.npy", mmap_mode="r"),
        "np_qoq": np.load(f"{C1_FAC_DIR}/f1_np_qoq.npy", mmap_mode="r"),
        "cl_qoq": np.load(f"{W2B_MMAP}/factors/f1_cl_qoq.npy", mmap_mode="r"),
        "rev_acc": np.load(f"{C1_FAC_DIR}/f1_rev_yoy_chg_ytd.npy", mmap_mode="r"),
        "ac_qoq": np.load(f"{C1_FAC_DIR}/f6_anti_crowd_cnt_qoq.npy", mmap_mode="r"),
    }

    # Load full semi-annual fund holding from our PIT cache for cross-reference
    hp_semi_5471 = np.load(f"{CACHE_DIR}/full/hp_semi.npy", mmap_mode="r")
    codes_5471 = np.array([str(x) for x in np.load(f"{CACHE_DIR}/full/codes.npy")])
    c6_to_j5471 = {c: j for j, c in enumerate(codes_5471)}

    # Load valves
    a2 = pd.read_parquet(A2_VALVE_PARQ)
    p1 = pd.read_parquet(P1_VALVE_PARQ)
    reg = pd.read_parquet(f"{INST_ROOT}/astock2_track/beta_regimes_2015_2026_pit.parquet")
    vm = pd.DataFrame({"date": dates}).merge(a2, on="date", how="left").merge(
        p1[["date", "valve_e", "valve_e_10cm", "valve_e_20cm", "valve_h", "b10_pct_above_ma20", "b20_pct_above_ma20", "mkt_nhnl250_rat", "mkt_nhnl60_rat", "mkt_up_ratio_ma5"]],
        on="date", how="left"
    ).merge(
        reg[["date", "driver_regime", "pace_regime", "top3_l2_sectors", "top3_panel_sectors", "growth_vs_value_20d", "sector_dispersion_20d", "top3_sector_excess_20d", "largecap_200y_above_ma60", "pct_above_ma60"]],
        on="date", how="left", suffixes=("", "_reg")
    )

    # =========================================================================
    # WAVE 1: 2025-11 .. 2025-12 Commercial Aerospace / Defense
    # =========================================================================
    t_w1_0 = int(np.searchsorted(dates, "2025-10-31"))
    t_w1_1 = int(np.searchsorted(dates, "2025-12-31"))
    ret_w1 = v2b["ac_ff"][t_w1_1] / np.maximum(v2b["ac_ff"][t_w1_0], 1e-6) - 1.0
    ok_w1 = (v2b["bt"] != 2) & (~v2b["is_st"][t_w1_1]) & (v2b["ldays"][t_w1_1] >= 120) & (v2b["fmv"][t_w1_0] >= 30.0) & (v2b["amt20"][t_w1_1] / 1e8 >= 2.0) & np.isfinite(ret_w1)
    idx_w1 = np.flatnonzero(ok_w1)
    top15_w1 = idx_w1[np.argsort(-ret_w1[idx_w1])[:15]]
    # Also include Aerospace/Defense specific top winners in 2025-11..12
    aero_sw1 = set([i for i, n in enumerate(sw1_names) if n in ("国防军工",)] + [i for i, n in enumerate(sw2_names) if "航天" in n or "军工" in n])
    is_aero = np.array([sw1_names[v2b["sw1"][t_w1_1, j]] == "国防军工" or "航天" in sw2_names[v2b["sw2"][t_w1_1, j]] or "航天" in names.get(codes_2b[j], "") for j in range(N)])
    ok_aero = ok_w1 & is_aero
    idx_aero = np.flatnonzero(ok_aero)
    top15_aero = idx_aero[np.argsort(-ret_w1[idx_aero])[:15]]

    # Audit scores of Top 15 overall & Top 15 Aerospace during 2025-11-17 .. 2025-12-22 (the 26-day blackout window!)
    t_blk_0 = int(np.searchsorted(dates, "2025-11-17"))
    t_blk_1 = int(np.searchsorted(dates, "2025-12-22"))
    def _audit_w1_list(j_list):
        out = []
        for j in j_list:
            c6 = codes_2b[j]
            sc_r = mat_r[t_blk_0:t_blk_1 + 1, j]
            sc_ib2 = mat_ib2[t_blk_0:t_blk_1 + 1, j]
            sc_ib3 = mat_ib3[t_blk_0:t_blk_1 + 1, j]
            sc_ib1 = mat_ib1[t_blk_0:t_blk_1 + 1, j]
            pos_days = int((sc_r >= 65.0).sum())
            max_r = float(np.max(sc_r))
            t_best = t_blk_0 + int(np.argmax(sc_r))
            # Check what blocked it on day with highest sw3_sc or mid-wave 2025-12-10
            t_mid = int(np.searchsorted(dates, "2025-12-10"))
            blk_mid = diagnose_gate_failure(t_mid, j, v2b, "IB2")
            blk_best = diagnose_gate_failure(t_best, j, v2b, "IB2")
            # Rank among all stocks on t_best
            row_r = mat_r[t_best]
            rk_best = int((row_r > max_r).sum()) + 1 if max_r > 0 else 9999
            j54 = c6_to_j5471.get(c6, -1)
            hp_s = float(hp_semi_5471[t_w1_0, j54]) if j54 >= 0 else np.nan
            out.append({
                "c6": c6, "name": names.get(c6, "?"),
                "sw2": sw2_names[v2b["sw2"][t_w1_1, j]],
                "sw3": sw3_names[v2b["sw3"][t_w1_1, j]],
                "ret_11_12_pct": round(float(ret_w1[j] * 100), 1),
                "fmv_start_yi": round(float(v2b["fmv"][t_w1_0, j]), 1),
                "amt20_end_yi": round(float(v2b["amt20"][t_w1_1, j] / 1e8), 1),
                "hp_semi_start_pct": round(hp_s, 2),
                "days_router_ge65_in_blackout": pos_days,
                "max_router_in_blackout": round(max_r, 1) if max_r > 0 else -1e4,
                "best_day_in_blackout": str(dates[t_best]),
                "router_rank_on_best_day": rk_best,
                "max_ib2": round(float(np.max(sc_ib2)), 1) if np.max(sc_ib2) > 0 else -1e4,
                "max_ib3": round(float(np.max(sc_ib3)), 1) if np.max(sc_ib3) > 0 else -1e4,
                "ib2_blockers_1210": blk_mid,
                "ib2_blockers_best_day": blk_best,
            })
        return out

    w1_top15_all = _audit_w1_list(top15_w1)
    w1_top15_aero = _audit_w1_list(top15_aero)

    # Daily valve breakdown during 2025-11-17 .. 2025-12-23
    w1_valve_daily = vm[(vm["date"] >= "2025-11-17") & (vm["date"] <= "2025-12-24")][[
        "date", "v2_fusion_p1_a2", "valve_e", "ch1_c1k_clean", "ch2_fast_lane_w6",
        "csi300_ab20", "csi300_ma20_slope5", "sh_ab20", "sh_slp", "chinext_ab20", "chinext_ma20_slope5",
        "largecap_200y_above_ma20", "all_a_above_ma20", "sw2_ab20_ratio", "b10_pct_above_ma20", "b20_pct_above_ma20",
        "mkt_amt_ratio20", "up_ratio", "driver_regime", "pace_regime"
    ]].round(3).to_dict(orient="records")

    # =========================================================================
    # WAVE 2: 2026-02 .. 2026-03 Energy / Cyclical Resources vs V2.1 Picks
    # =========================================================================
    t_w2_0 = int(np.searchsorted(dates, "2026-01-30"))
    t_w2_1 = int(np.searchsorted(dates, "2026-03-31"))
    ret_w2 = v2b["ac_ff"][t_w2_1] / np.maximum(v2b["ac_ff"][t_w2_0], 1e-6) - 1.0
    ok_w2 = (v2b["bt"] != 2) & (~v2b["is_st"][t_w2_1]) & (v2b["ldays"][t_w2_1] >= 120) & (v2b["fmv"][t_w2_0] >= 30.0) & (v2b["amt20"][t_w2_1] / 1e8 >= 2.0) & np.isfinite(ret_w2)
    idx_w2 = np.flatnonzero(ok_w2)
    top15_w2 = idx_w2[np.argsort(-ret_w2[idx_w2])[:15]]

    # Energy / Resources specific top 15
    er_sw1 = {"煤炭", "石油石化", "公用事业", "有色金属", "基础化工"}
    is_er = np.array([(sw1_names[v2b["sw1"][t_w2_1, j]] in er_sw1) or (sw2_names[v2b["sw2"][t_w2_1, j]] == "电网设备") for j in range(N)])
    idx_er = np.flatnonzero(ok_w2 & is_er)
    top15_er = idx_er[np.argsort(-ret_w2[idx_er])[:15]]

    # Compare V2.1 buys on 2026-02-24 close (buy 02-25) & 2026-03-11 close (buy 03-12) vs Top15 ER
    t_0224 = int(np.searchsorted(dates, "2026-02-24"))
    t_0311 = int(np.searchsorted(dates, "2026-03-11"))
    v21_picks_w2 = ["601636", "300008", "002008", "001389", "002812", "301358"]

    def _inspect_w2_stock(c6: str, t_sig: int) -> dict:
        j = c6_to_j2b[c6]
        j54 = c6_to_j5471.get(c6, -1)
        return {
            "c6": c6, "name": names.get(c6, "?"),
            "sw1": sw1_names[v2b["sw1"][t_sig, j]],
            "sw2": sw2_names[v2b["sw2"][t_sig, j]],
            "sw3": sw3_names[v2b["sw3"][t_sig, j]],
            "sig_date": str(dates[t_sig]),
            "ret_w2_pct": round(float(ret_w2[j] * 100), 1),
            "fmv_yi": round(float(v2b["fmv"][t_sig, j]), 1),
            "amt20_yi": round(float(v2b["amt20"][t_sig, j] / 1e8), 2),
            "hp_all_pct": round(float(np.nan_to_num(v2b["hp"][t_sig, j], nan=0.0)), 2),
            "hp_semi_pct": round(float(hp_semi_5471[t_sig, j54]), 2) if j54 >= 0 else np.nan,
            "router_sc": round(float(mat_r[t_sig, j]), 2) if mat_r[t_sig, j] > 0 else -1e4,
            "ib2_sc": round(float(mat_ib2[t_sig, j]), 2) if mat_ib2[t_sig, j] > 0 else -1e4,
            "ib3_sc": round(float(mat_ib3[t_sig, j]), 2) if mat_ib3[t_sig, j] > 0 else -1e4,
            "ib4_sc": round(float(mat_ib4[t_sig, j]), 2) if mat_ib4[t_sig, j] > 0 else -1e4,
            "sw3_sc": round(float(np.nan_to_num(v2b["sw3_sc"][t_sig, j], nan=0.0)), 3),
            "sw2_sc": round(float(np.nan_to_num(v2b["sw2_sc"][t_sig, j], nan=0.0)), 3),
            "in3_r20": round(float(np.nan_to_num(v2b["in3_r20"][t_sig, j], nan=0.0)), 3),
            "in3_fmv": round(float(np.nan_to_num(v2b["in3_fmv"][t_sig, j], nan=0.0)), 3),
            "zt_5d": int(np.nan_to_num(v2b["zt_5d"][t_sig, j], nan=0)),
            "amt_spk": round(float(np.nan_to_num(v2b["amt_spk"][t_sig, j], nan=1.0)), 2),
            "f1_cl_qoq": round(float(v2b["cl_qoq"][t_sig, j]), 3) if np.isfinite(v2b["cl_qoq"][t_sig, j]) else None,
            "f1_rev_acc": round(float(v2b["rev_acc"][t_sig, j]), 3) if np.isfinite(v2b["rev_acc"][t_sig, j]) else None,
            "ib2_blockers": diagnose_gate_failure(t_sig, j, v2b, "IB2"),
            "ib3_blockers": diagnose_gate_failure(t_sig, j, v2b, "IB3"),
        }

    w2_v21_picks_0224 = [_inspect_w2_stock(c, t_0224) for c in v21_picks_w2[:3]]
    w2_v21_picks_0311 = [_inspect_w2_stock(c, t_0311) for c in v21_picks_w2[3:]]
    w2_top15_er_0224 = [_inspect_w2_stock(codes_2b[j], t_0224) for j in top15_er]
    # Also check peak Router score across entire Feb-Mar for Top15 ER
    w2_top15_er_peak = []
    for j in top15_er:
        c6 = codes_2b[j]
        sc_win = mat_r[t_w2_0:t_w2_1 + 1, j]
        tb = t_w2_0 + int(np.argmax(sc_win))
        mx = float(np.max(sc_win))
        w2_top15_er_peak.append({
            "c6": c6, "name": names.get(c6, "?"), "sw2": sw2_names[v2b["sw2"][t_w2_1, j]],
            "ret_w2_pct": round(float(ret_w2[j] * 100), 1),
            "days_router_ge65": int((sc_win >= 65.0).sum()),
            "max_router_feb_mar": round(mx, 2) if mx > 0 else -1e4,
            "best_date": str(dates[tb]),
            "rank_on_best_date": int((mat_r[tb] > mx).sum()) + 1 if mx > 0 else 9999,
            "blockers_on_0224": diagnose_gate_failure(t_0224, j, v2b, "IB2"),
            "blockers_on_0311": diagnose_gate_failure(t_0311, j, v2b, "IB2"),
        })

    # =========================================================================
    # WAVE 3: 2026-04 .. 2026-07 Optics -> PCB -> MLCC -> Specialty Gas (13 Stocks)
    # =========================================================================
    w3_targets = [
        ("300308", "中际旭创", "光模块"),
        ("300502", "新易盛", "光模块"),
        ("300394", "天孚通信", "光模块"),
        ("300570", "太辰光", "光模块"),
        ("002428", "云南锗业", "光模块上游/小金属"),
        ("688183", "生益电子", "PCB"),
        ("002463", "沪电股份", "PCB"),
        ("002938", "鹏鼎控股", "PCB"),
        ("603186", "华正新材", "PCB"),
        ("603678", "火炬电子", "MLCC"),
        ("300408", "三环集团", "MLCC"),
        ("688146", "中船特气", "特气"),
        ("603629", "利通电子", "算力/消费电子"),
    ]
    t_w3_0 = int(np.searchsorted(dates, "2026-03-31"))
    t_w3_1 = int(np.searchsorted(dates, "2026-07-15"))
    t_w3_end_0630 = int(np.searchsorted(dates, "2026-06-30"))
    fus_gate = (vm["v2_fusion_p1_a2"].fillna(0).to_numpy() > 0.5)

    w3_stock_audit = []
    for c6, nm_lbl, theme in w3_targets:
        j = c6_to_j2b[c6]
        j54 = c6_to_j5471[c6]
        p_win = v2b["ac_ff"][t_w3_0:t_w3_1 + 1, j]
        r_04_06 = float(v2b["ac_ff"][t_w3_end_0630, j] / v2b["ac_ff"][t_w3_0, j] - 1.0) * 100.0
        r_peak = float(np.max(p_win) / v2b["ac_ff"][t_w3_0, j] - 1.0) * 100.0
        t_pk = t_w3_0 + int(np.argmax(p_win))

        sc_r = mat_r[t_w3_0 + 1:t_w3_1 + 1, j]
        sc_2 = mat_ib2[t_w3_0 + 1:t_w3_1 + 1, j]
        sc_3 = mat_ib3[t_w3_0 + 1:t_w3_1 + 1, j]
        sc_4 = mat_ib4[t_w3_0 + 1:t_w3_1 + 1, j]

        # Valve-ON days only in Apr-Jul
        fus_win = fus_gate[t_w3_0 + 1:t_w3_1 + 1]
        best_idx = int(np.argmax(sc_r))
        t_best = t_w3_0 + 1 + best_idx
        mx_r = float(sc_r[best_idx])

        # Best rank on Valve-ON days
        on_ts = [t_w3_0 + 1 + k for k, flg in enumerate(fus_win) if flg]
        best_rk_on = 9999
        best_rk_day = None
        best_sc_on = -1e4
        days_top3_on = 0
        days_ge65_on = 0
        for ton in on_ts:
            s_v = float(mat_r[ton, j])
            if s_v >= 65.0:
                days_ge65_on += 1
            if s_v > 0:
                rk = int((mat_r[ton] > s_v).sum()) + 1
                if rk <= 3:
                    days_top3_on += 1
                if rk < best_rk_on:
                    best_rk_on = rk
                    best_rk_day = str(dates[ton])
                    best_sc_on = s_v

        # Count exact days blocked by each reason across 2026-04-01..2026-06-30
        blk_counts = {}
        for td in range(t_w3_0 + 1, t_w3_end_0630 + 1):
            blks = diagnose_gate_failure(td, j, v2b, "IB2")
            for b in blks:
                bk = b.split("(")[0]
                blk_counts[bk] = blk_counts.get(bk, 0) + 1

        w3_stock_audit.append({
            "c6": c6, "name": nm_lbl, "theme": theme,
            "sw2": sw2_names[v2b["sw2"][t_w3_end_0630, j]],
            "sw3": sw3_names[v2b["sw3"][t_w3_end_0630, j]],
            "ret_0401_0630_pct": round(r_04_06, 1),
            "ret_peak_0401_0715_pct": round(r_peak, 1),
            "peak_date": str(dates[t_pk]),
            "hp_semi_start_pct": round(float(hp_semi_5471[t_w3_0 + 1, j54]), 2),
            "hp_all_0415_pct": round(float(v2b["hp"][int(np.searchsorted(dates, "2026-04-15")), j]), 2),
            "hp_all_0515_pct": round(float(v2b["hp"][int(np.searchsorted(dates, "2026-05-15")), j]), 2),
            "days_router_ge65_all": int((sc_r >= 65.0).sum()),
            "days_router_ge65_valve_on": days_ge65_on,
            "days_top3_valve_on": days_top3_on,
            "max_router_04_07": round(mx_r, 2) if mx_r > 0 else -1e4,
            "max_router_date": str(dates[t_best]),
            "best_rank_valve_on": best_rk_on,
            "best_rank_day_valve_on": best_rk_day,
            "best_score_valve_on": round(best_sc_on, 2) if best_sc_on > 0 else -1e4,
            "max_ib2": round(float(np.max(sc_2)), 1) if np.max(sc_2) > 0 else -1e4,
            "max_ib3": round(float(np.max(sc_3)), 1) if np.max(sc_3) > 0 else -1e4,
            "max_ib4": round(float(np.max(sc_4)), 1) if np.max(sc_4) > 0 else -1e4,
            "top_gate_blockers_04_06": sorted(blk_counts.items(), key=lambda x: -x[1])[:4],
        })

    # Audit ACTUAL V2.1 past-1y trades & compute exact "卖飞利润" (post-exit 20d/40d/60d and peak-through-0715 profit missed!)
    tr_csv = pd.read_csv(f"{P4_DIR}/v21_past1y_trades_3slot_20251127_20261126.csv")
    sold_away_audit = []
    for r in tr_csv.itertuples(index=False):
        j = int(r.j)
        ex_t = int(r.exit_t)
        sell_px = float(v2b["ao"][ex_t, j]) if np.isfinite(v2b["ao"][ex_t, j]) else float(v2b["ac_ff"][ex_t, j])
        post_rets = {}
        for H in (10, 20, 40, 60):
            if ex_t + H < T_e:
                post_rets[f"post_{H}d_pct"] = round(float(v2b["ac_ff"][ex_t + H, j] / sell_px - 1.0) * 100.0, 1)
            else:
                post_rets[f"post_{H}d_pct"] = None
        hi_end = min(T_e - 1, ex_t + 60)
        pk_post = float(np.max(v2b["ac_ff"][ex_t:hi_end + 1, j]) / sell_px - 1.0) * 100.0
        sold_away_audit.append({
            "c6": str(r.c6).zfill(6), "name": str(r.name), "sw3": str(r.sw3),
            "buy_date": str(r.buy_date), "sell_date": str(r.sell_date),
            "hold_days": int(r.hold_days), "reason": str(r.reason),
            "realized_ret_pct": round(float(r.ret_pct), 2),
            "post_60d_peak_pct": round(pk_post, 1),
            **post_rets,
        })

    # =========================================================================
    # WAVE 4: 2026-08 .. 2026-09 Fake Beta Chop Trap Diagnostics
    # =========================================================================
    w4_sub = vm[(vm["date"] >= "2026-07-29") & (vm["date"] <= "2026-09-30")].copy()
    w4_diag_cols = [
        "date", "v2_fusion_p1_a2", "valve_e", "ch1_c1k_clean",
        "csi300_ab20", "chinext_ab20", "sh_ab20", "csi1000_ab20",
        "csi300_ma20_slope5", "chinext_ma20_slope5", "sh_slp",
        "csi300_r1", "csi300_r20", "chinext_r20", "all_a_ew_cc_ret",
        "largecap_200y_above_ma20", "all_a_above_ma20", "sw2_ab20_ratio", "sw2_up5d_ratio",
        "b10_pct_above_ma20", "b20_pct_above_ma20",
        "mkt_amt_ratio20", "mkt_amt_ratio60", "up_ratio", "mkt_up_ratio_ma5",
        "mkt_nhnl250_rat", "mkt_nhnl60_rat", "growth_vs_value_20d", "driver_regime", "pace_regime"
    ]
    w4_daily = w4_sub[w4_diag_cols].round(4).to_dict(orient="records")

    out_json = {
        "wave1_2025_11_12_aerospace": {
            "blackout_window": "2025-11-17 to 2025-12-22",
            "top15_all_winners": w1_top15_all,
            "top15_aerospace_winners": w1_top15_aero,
            "valve_daily": w1_valve_daily,
        },
        "wave2_2026_02_03_energy": {
            "v21_picks_0224": w2_v21_picks_0224,
            "v21_picks_0311": w2_v21_picks_0311,
            "top15_energy_resources_on_0224": w2_top15_er_0224,
            "top15_energy_resources_peak_scores": w2_top15_er_peak,
        },
        "wave3_2026_04_06_optics_pcb_mlcc_gas": {
            "13_named_stocks_audit": w3_stock_audit,
            "past1y_sold_away_audit": sold_away_audit,
        },
        "wave4_2026_08_09_fake_beta": {
            "daily_diagnostics": w4_daily,
        },
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(f"{OUT_DIR}/four_waves_2025_2026_autopsy.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    print("=== W1 TOP 15 AEROSPACE WINNERS (2025-11..12) IN BLACKOUT 11-17..12-22 ===")
    print(pd.DataFrame(w1_top15_aero)[["c6","name","sw2","ret_11_12_pct","hp_semi_start_pct","days_router_ge65_in_blackout","max_router_in_blackout","best_day_in_blackout","ib2_blockers_1210"]].to_string(index=False))

    print("\n=== W2 V2.1 PICKS (02-24 / 03-11) vs TOP 10 ENERGY/RESOURCE WINNERS ===")
    print(pd.DataFrame(w2_v21_picks_0224 + w2_v21_picks_0311)[["sig_date","c6","name","sw2","ret_w2_pct","router_sc","ib2_sc","ib3_sc","sw3_sc","in3_r20","in3_fmv","f1_cl_qoq"]].to_string(index=False))
    print("--- Top 15 Energy/Resources on 2026-02-24 ---")
    print(pd.DataFrame(w2_top15_er_0224)[["c6","name","sw2","ret_w2_pct","hp_semi_pct","router_sc","sw3_sc","in3_r20","ib2_blockers"]].to_string(index=False))

    print("\n=== W3 13 NAMED STOCKS AUDIT (2026-04..07) ===")
    print(pd.DataFrame(w3_stock_audit)[["c6","name","theme","ret_0401_0630_pct","ret_peak_0401_0715_pct","hp_semi_start_pct","hp_all_0415_pct","days_router_ge65_valve_on","best_rank_valve_on","max_router_04_07","top_gate_blockers_04_06"]].to_string(index=False))

    print("\n=== PAST 1Y SOLD-AWAY PROFIT AUDIT (ALL 2026 TRADES) ===")
    sa_df = pd.DataFrame(sold_away_audit)
    print(sa_df[sa_df["buy_date"] >= "2026-01-01"][["c6","name","buy_date","sell_date","reason","realized_ret_pct","post_20d_pct","post_40d_pct","post_60d_pct","post_60d_peak_pct"]].to_string(index=False))
    print(f"\n[TASK2 AUTOPSY COMPLETE] RSS={rss_mb():.1f} MB | elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

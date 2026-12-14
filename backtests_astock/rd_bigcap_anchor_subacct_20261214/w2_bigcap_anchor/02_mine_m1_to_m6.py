#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_mine_m1_to_m6.py — Systematic 5Y PIT scan of M1..M6 across 10 multi-cycle exit modes."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W2_DIR = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
if str(W2_DIR) not in sys.path:
    sys.path.insert(0, str(W2_DIR))

from _sim_exits import load_panel_dict, simulate_trade  # noqa: E402
from _eval_d15 import WINDOWS_5P, eval_window, load_cal_and_c300  # noqa: E402

POOL_PQ = W2_DIR / "bigcap_youzi_anchor_pit.parquet"
EXIT_MODES = ["T1_C", "T3_C", "T5_C", "T10_C", "T15_C", "MA5_BRK", "MA10_BRK", "MA20_BRK", "VOL_STALL", "T5_ZT_EXT", "ZT93"]


def build_strategy_masks(df: pd.DataFrame) -> list[tuple[str, str, str, pd.Series, pd.Series]]:
    """Return list of (strat_id, family, entry_mode, mask, score_series)."""
    b_open = df["t0_buyable_open"].fillna(False)
    b_close = df["t0_buyable_close"].fillna(False)
    a14 = df["a14_pass"].fillna(False)
    amt25 = df["t1_amt_20d_max"] >= 25.0
    amt30 = df["t1_amt_20d_max"] >= 30.0
    no_lasa = df["t1_lasa_amt_pct_mean5"] < 10.0
    wave0 = df["t1_wave_miss_streak"].fillna(99) == 0
    o_band = df["t0_open_ret"].between(-0.015, 0.035)
    o_wide = df["t0_open_ret"].between(-0.04, 0.04)

    specs: list[tuple[str, str, str, pd.Series, pd.Series]] = []

    # M1: Cost anchor trap & rescue
    m1_base = b_open & a14 & amt25 & no_lasa & df["t1_days_since_anchor_80m"].between(1, 10)
    specs.append(("M1a_Trap80m_OpenBand", "M1", "open", m1_base & df["t1_pnl_vs_anchor80_close"].between(-0.16, -0.04) & (df["t1_vol_ratio_5d"] <= 0.85) & o_band, df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M1a2_Trap80m_OpenWide", "M1", "open", m1_base & df["t1_pnl_vs_anchor80_close"].between(-0.16, -0.04) & (df["t1_vol_ratio_5d"] <= 0.85) & o_wide, df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M1b_Trap80m_EodYang", "M1", "close", b_close & a14 & amt25 & no_lasa & df["t1_days_since_anchor_80m"].between(1, 10) & df["t0_eod_pnl_vs_anchor50_close"].between(-0.16, -0.02) & df["t0_eod_is_yang"] & (df["t0_eod_vol_ratio_5d"] <= 0.90), df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M1c_Trap50m_T1Yang", "M1", "open", b_open & a14 & amt25 & no_lasa & df["t1_days_since_anchor_50m"].between(1, 10) & df["t1_pnl_vs_anchor50_close"].between(-0.15, -0.04) & df["t1_is_yang"] & (df["t1_vol_ratio_5d"] <= 0.85) & o_band, df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M1d_Trap1Y_30Y", "M1", "open", b_open & a14 & amt30 & no_lasa & df["t1_days_since_anchor_1y"].between(1, 10) & df["t1_pnl_vs_anchor50_close"].between(-0.15, -0.03) & o_band, df["t1_yz_cum_pos_net_20d"]))

    # M2: Big-cap deep pullback to MA10/MA20 + shrink + confirm
    m2_anc = a14 & amt25 & no_lasa & df["t1_days_since_anchor_50m"].between(1, 20) & wave0
    near_ma10_t1 = df["t1_dist_ma10"].between(-0.03, 0.04)
    near_ma20_t1 = df["t1_dist_ma20"].between(-0.03, 0.05)
    near_ma10_eod = df["t0_eod_dist_ma10"].between(-0.025, 0.04)
    near_ma20_eod = df["t0_eod_dist_ma20"].between(-0.03, 0.05)
    specs.append(("M2a_MA10_EodConfirm", "M2", "close", b_close & m2_anc & df["t1_dd_from_20d_high"].between(-0.22, -0.08) & near_ma10_eod & (df["t0_eod_is_yang"] | df["t0_eod_cross_ma5"]) & (df["t0_eod_vol_ratio_5d"] <= 0.85), df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M2a2_MA10_EodShrink65", "M2", "close", b_close & m2_anc & df["t1_dd_from_20d_high"].between(-0.22, -0.10) & (near_ma10_eod | near_ma20_eod) & (df["t0_eod_is_yang"] | df["t0_eod_cross_ma5"]) & (df["t0_eod_vol_ratio_5d"] <= 0.65), df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M2b_MA10_NextOpen", "M2", "open", b_open & m2_anc & df["t1_dd_from_20d_high"].between(-0.22, -0.08) & (near_ma10_t1 | near_ma20_t1) & (df["t1_vol_ratio_5d"] <= 0.80) & (df["t1_is_yang"] | df["t1_cross_ma5"]) & o_band, df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M2c_MA20_DeepEod", "M2", "close", b_close & m2_anc & df["t1_dd_from_20d_high"].between(-0.25, -0.10) & near_ma20_eod & df["t0_eod_is_yang"] & (df["t0_eod_vol_ratio_5d"] <= 0.80), df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M2d_TGB_A4_NextOpen", "M2", "open", b_open & a14 & amt25 & no_lasa & df["t1_days_since_anchor_50m"].between(1, 20) & df["t1_dd_from_20d_high"].between(-0.22, -0.05) & (near_ma10_t1 | near_ma20_t1) & (df["t1_vol_ratio_5d"] <= 0.85) & df["t1_ret"].between(-0.03, 0.04) & o_band, df["t1_yz_cum_pos_net_20d"]))

    # M3: Post-sell wash + no A-kill + youzi reflow / yang engulf
    m3_base = a14 & amt25 & no_lasa & df["t1_days_since_anchor_50m"].between(1, 30) & df["t1_days_since_yz_sell"].between(3, 25) & (df["t1_dist_ma20"] >= -0.03)
    no_akill = df["t1_min_low_since_yz_sell"] >= 0.96 * df["t1_start_yang_low_25d"]
    specs.append(("M3a_SellWash_YzReflow", "M3", "open", b_open & m3_base & no_akill & ((df["t1_lhb1d_yz_max_net_yi"] >= 0.30) | (df["t1_lhb1d_yz_pos_net_yi"] >= 0.50)) & o_band, df["t1_lhb1d_yz_pos_net_yi"]))
    specs.append(("M3b_SellWash_EngulfEod", "M3", "close", b_close & m3_base & no_akill & (df["t0_eod_yang_engulf"] | (df["t0_eod_cross_ma5"] & df["t0_eod_is_yang"])) & (df["t0_eod_vol_ratio_5d"] >= 1.05), df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M3c_RepeatSeats_ReIgnite", "M3", "open", b_open & a14 & amt25 & no_lasa & (df["t1_yz_distinct_seats_20d"] >= 2) & df["t1_dd_from_20d_high"].between(-0.20, -0.02) & (df["t1_ret"] >= 0.03) & o_band, df["t1_yz_cum_pos_net_20d"]))

    # M4: Top 5 / Top 10 dynamic crowding rotation
    top10 = a14 & amt25 & no_lasa & (df["t1_mkt_yz_20d_rank"] <= 10) & (df["t1_dist_ma20"] >= -0.03)
    specs.append(("M4a_Top10_MktIce", "M4", "open", b_open & top10 & (df["t1_mkt_adv_pct"] < 38.0) & df["t0_open_ret"].between(-0.02, 0.02), -df["t1_mkt_yz_20d_rank"]))
    specs.append(("M4b_Top10_DipEod", "M4", "close", b_close & top10 & (df["t0_eod_ret"] < 0) & df["t0_eod_dist_ma5"].between(-0.04, 0.01) & (df["t0_eod_dist_ma20"] >= -0.03), -df["t1_mkt_yz_20d_rank"]))
    specs.append(("M4c_Top10_L1Resonance", "M4", "open", b_open & top10 & wave0 & (df["t1_l1_zt_cnt"].fillna(0) >= 3) & df["t1_ret"].between(-0.03, 0.05) & o_band, df["t1_l1_zt_cnt"].fillna(0)))
    specs.append(("M4d_Top5_PullbackOpen", "M4", "open", b_open & a14 & amt25 & no_lasa & (df["t1_mkt_yz_20d_rank"] <= 5) & df["t1_dd_from_20d_high"].between(-0.18, -0.04) & o_band, -df["t1_mkt_yz_20d_rank"]))

    # M5: Big-cap anchor x anomaly space interaction (shrink vs expand)
    m5_base = b_open & df["a13_pass"].fillna(False) & (df["t1_amt_20d_max"] >= 20.0) & no_lasa & df["t1_days_since_anchor_50m"].between(1, 25)
    specs.append(("M5a_AbnCtrl_Shrink", "M5", "open", m5_base & df["t1_min_abn_space"].between(0.01, 15.0) & (df["t1_vol_ratio_5d"] <= 0.85) & df["t0_open_ret"].between(-0.03, 0.03), df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M5b_AbnCtrl_Expand", "M5", "open", m5_base & df["t1_min_abn_space"].between(0.01, 15.0) & (df["t1_vol_ratio_5d"] >= 1.20) & df["t0_open_ret"].between(-0.03, 0.03), df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M5c_AbnSafe_GT15", "M5", "open", m5_base & (df["t1_min_abn_space"] > 15.0) & (df["t1_vol_ratio_5d"] <= 0.85) & df["t1_dd_from_20d_high"].between(-0.20, -0.05) & o_band, df["t1_yz_cum_pos_net_20d"]))

    # M6: Pure youzi vs Quant/North backed vs Pure Quant/North vs No-Seat ablation
    m6_swing = a14 & amt25 & no_lasa & df["t1_dd_from_20d_high"].between(-0.22, -0.05) & (df["t1_dist_ma20"] >= -0.03)
    specs.append(("M6a_PureYz_Open", "M6", "open", b_open & m6_swing & (df["t1_yz_cum_pos_net_20d"] >= 1.5) & ((df["t1_quant_cum_net_20d"] + df["t1_north_cum_net_20d"]) <= 0.20) & o_band, df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M6b_YzPlusQN_Open", "M6", "open", b_open & m6_swing & (df["t1_yz_cum_pos_net_20d"] >= 1.0) & ((df["t1_quant_cum_net_20d"] >= 0.50) | (df["t1_north_cum_net_20d"] >= 0.50)) & o_band, df["t1_yz_cum_pos_net_20d"]))
    specs.append(("M6c_PureQN_NoYz_Open", "M6", "open", b_open & m6_swing & (df["t1_yz_cum_pos_net_20d"] < 0.5) & ((df["t1_quant_cum_net_20d"] + df["t1_north_cum_net_20d"]) >= 1.0) & o_band, df["t1_quant_cum_net_20d"] + df["t1_north_cum_net_20d"]))
    specs.append(("M6d_NoSeat_PriceVol_Abl", "M6", "open", b_open & m6_swing & (df["t1_zt_cnt_20d"] >= 1) & (df["t1_vol_ratio_5d"] <= 0.85) & o_band, df["t1_amt_20d_max"]))
    return specs


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(POOL_PQ)
    panel = load_panel_dict()
    cal, c3 = load_cal_and_c300()
    specs = build_strategy_masks(df)

    # Collect unique (buy_date, code6, entry_mode) across all masks to simulate once
    need_keys: set[tuple[str, str, str]] = set()
    mask_indices: list[tuple[str, str, str, np.ndarray, np.ndarray]] = []
    for sid, fam, emode, m, sc in specs:
        idx = np.where(m.fillna(False).to_numpy(bool))[0]
        mask_indices.append((sid, fam, emode, idx, sc.fillna(0.0).to_numpy(float)))
        for i in idx:
            need_keys.add((str(df["date"].iat[i]), str(df["code6"].iat[i]), emode))
    print(f"Specs={len(specs)}, unique (buy_date, code6, entry_mode)={len(need_keys)}, elapsed={time.time()-t0:.1f}s")

    # Simulate all exit modes for needed keys
    sim_cache: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for bd, c6, emode in need_keys:
        stk = panel.get(c6)
        if stk is None:
            continue
        for exm in EXIT_MODES:
            res = simulate_trade(stk, bd, exm, entry_mode=emode, fee_rt=0.0080)
            if res.get("ok"):
                sim_cache[(bd, c6, emode, exm)] = res
    print(f"Simulated {len(sim_cache)} trade-exit outcomes in {time.time()-t0:.1f}s")

    # Evaluate every (strategy, exit_mode) across 5 periods + ALL_5Y + E25_26 (1-slot & 2-slot)
    rows: list[dict[str, Any]] = []
    dts_arr = df["date"].astype(str).to_numpy()
    c6_arr = df["code6"].astype(str).to_numpy()
    nm_arr = df["name"].astype(str).to_numpy()
    mkt_arr = df["mkt"].astype(str).to_numpy()
    t1d_arr = df["t1_date"].astype(str).to_numpy()
    anc_arr = df["t1_anchor_50m_date"].astype(str).to_numpy()
    amt_t1_arr = df["t1_mkt_amt_yi"].fillna(0.0).to_numpy(float) / 10000.0
    a14_arr = df["a14_pass"].fillna(False).to_numpy(bool)

    for sid, fam, emode, idx, sc_arr in mask_indices:
        if len(idx) == 0:
            continue
        for exm in EXIT_MODES:
            recs = []
            for i in idx:
                res = sim_cache.get((dts_arr[i], c6_arr[i], emode, exm))
                if res is None:
                    continue
                recs.append({
                    "strategy_id": sid, "family": fam, "exit_mode": exm,
                    "signal_date": t1d_arr[i], "buy_date": dts_arr[i], "buy_hhmm": res["buy_hhmm"],
                    "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
                    "code6": c6_arr[i], "name": nm_arr[i], "mkt": mkt_arr[i],
                    "lhb_anchor_date": anc_arr[i], "score": float(sc_arr[i]),
                    "t1_mkt_t": float(amt_t1_arr[i]), "a14_pass": bool(a14_arr[i]),
                    "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
                    "hold_days": res["hold_days"], "gross_ret": res["gross_ret"],
                    "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"],
                })
            tdf = pd.DataFrame(recs)
            if tdf.empty:
                continue
            for regime_lbl, lo_t in [("ALL_AMT", -1.0), ("GE_1.3T", 1.3), ("GE_1.5T", 1.5)]:
                sub_r = tdf if lo_t < 0 else tdf[tdf["t1_mkt_t"] >= lo_t]
                if len(sub_r) < 10 and regime_lbl != "ALL_AMT":
                    continue
                for n_sl in (1, 2):
                    rec_m: dict[str, Any] = {"strategy_id": sid, "family": fam, "entry": emode, "exit_mode": exm, "regime": regime_lbl, "slots": n_sl}
                    for wname, wlo, whi in WINDOWS_5P:
                        m = eval_window(sub_r, cal, c3, wlo, whi, n_slots=n_sl)
                        for k in ("exec_n", "wr%", "dew80%", "avg80%", "plr", "nav80", "nav120", "nav150", "ex300_80", "mdd80%", "exTop1", "exTopStk"):
                            rec_m[f"{wname}_{k}"] = m[k]
                    rows.append(rec_m)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(W2_DIR / "_cache_m1_m6_scan.csv", index=False)
    print(f"Saved _cache_m1_m6_scan.csv: {len(res_df)} rows in {time.time()-t0:.1f}s")

    # Print top performers in ALL_5Y and E25_26 (1-slot, 120bps > 1.2x & exTopStk > 1.0x)
    s1 = res_df[(res_df["slots"] == 1) & (res_df["regime"] == "ALL_AMT")].copy()
    print("\n=== Top 15 by E25_26_nav120 (ALL_AMT, 1-slot) ===")
    cols_show = ["strategy_id", "exit_mode", "ALL_5Y_exec_n", "ALL_5Y_nav80", "ALL_5Y_nav120", "P1a_Pre924_nav80", "P1b_924_nav80", "P2_2025_nav80", "P3_2026_nav80", "P4_26H2_nav80", "E25_26_exec_n", "E25_26_wr%", "E25_26_nav120", "E25_26_exTopStk"]
    print(s1.sort_values("E25_26_nav120", ascending=False).head(15)[cols_show].to_string(index=False))
    print("\n=== Top 15 by ALL_5Y_nav120 (ALL_AMT, 1-slot) ===")
    print(s1.sort_values("ALL_5Y_nav120", ascending=False).head(15)[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()

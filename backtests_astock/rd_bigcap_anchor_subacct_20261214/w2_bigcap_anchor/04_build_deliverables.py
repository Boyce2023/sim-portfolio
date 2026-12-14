#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_build_deliverables.py — Build auditable bigcap_anchor_matrix.csv and bigcap_anchor_trades.parquet."""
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
from _eval_d15 import WINDOWS_5P, eval_window, load_cal_and_c300, pick_nslot_fifo  # noqa: E402

POOL_PQ = W2_DIR / "bigcap_youzi_anchor_pit.parquet"


def get_final_specs(p: pd.DataFrame) -> list[dict[str, Any]]:
    b_open = p["t0_buyable_open"].fillna(False)
    b_close = p["t0_buyable_close"].fillna(False)
    a13 = p["a13_pass"].fillna(False)
    a14 = p["a14_pass"].fillna(False)
    amt20 = p["t1_amt_20d_max"] >= 20.0
    amt25 = p["t1_amt_20d_max"] >= 25.0
    amt30 = p["t1_amt_20d_max"] >= 30.0
    no_lasa = p["t1_lasa_amt_pct_mean5"] < 10.0
    is_s4 = p["t1_days_since_zt"].isin([1, 2]) & (p["t1_real_turn"] > 35.0) & p["t1_min_abn_space"].between(0.01, 12.0)
    is_c3 = p["t1_days_since_zt"].between(3, 18) & p["t1_min_abn_space"].between(0.01, 12.0) & (p["t1_vol_ratio_5d"] <= 0.90)

    anc3 = b_open & a14 & amt20 & (p["t1_anchor_cnt_30d"] >= 3)
    ma20_80 = p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.80)
    dip_o = p["t0_open_ret"].between(-0.05, -0.01)
    flat_o = p["t0_open_ret"].between(-0.015, 0.035)

    return [
        {"id": "M2_Anc3_MA20_Shrink80_Adv45_T5", "fam": "M2", "entry": "open", "exit": "T5_C", "verdict": "WATCH_CANDIDATE_2026", "era": "2026_ONLY_WATCH",
         "mask": anc3 & ma20_80 & dip_o & (p["t1_mkt_adv_pct"] >= 45.0), "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M2_Anc3_MA20_Shrink80_Adv50_T5", "fam": "M2", "entry": "open", "exit": "T5_C", "verdict": "WATCH_NEIGHBOR", "era": "2026_ONLY_WATCH",
         "mask": anc3 & ma20_80 & dip_o & (p["t1_mkt_adv_pct"] >= 50.0), "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M2_Anc3_MA20_Shrink85_Adv45_T5", "fam": "M2", "entry": "open", "exit": "T5_C", "verdict": "NEIGHBOR_CLIFF_AUDIT", "era": "FAIL_CLIFF",
         "mask": anc3 & p["t1_dist_ma20"].between(-0.03, 0.04) & (p["t1_vol_ratio_5d"] <= 0.85) & dip_o & (p["t1_mkt_adv_pct"] >= 45.0), "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M2_Anc3_MA20_Shrink80_NoAdv_T5", "fam": "M2", "entry": "open", "exit": "T5_C", "verdict": "FAIL_ABLATION", "era": "FAIL",
         "mask": anc3 & ma20_80 & dip_o, "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M2_PurePV_MA20_Adv45_T5", "fam": "M2", "entry": "open", "exit": "T5_C", "verdict": "FAIL_NO_LHB_ABL", "era": "FAIL",
         "mask": b_open & a14 & amt20 & (p["t1_zt_cnt_20d"] >= 1) & ma20_80 & dip_o & (p["t1_mkt_adv_pct"] >= 45.0), "score": p["t1_amt_20d_max"]},
        {"id": "M2a_MA10_EodConfirm_T5", "fam": "M2", "entry": "close", "exit": "T5_C", "verdict": "FAIL", "era": "FAIL",
         "mask": b_close & a14 & amt25 & no_lasa & p["t1_days_since_anchor_50m"].between(1, 20) & (p["t1_wave_miss_streak"] == 0) & p["t1_dd_from_20d_high"].between(-0.22, -0.08) & p["t0_eod_dist_ma10"].between(-0.025, 0.04) & (p["t0_eod_is_yang"] | p["t0_eod_cross_ma5"]) & (p["t0_eod_vol_ratio_5d"] <= 0.85), "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M1a_Trap80m_OpenBand_T10", "fam": "M1", "entry": "open", "exit": "T10_C", "verdict": "FAIL", "era": "FAIL",
         "mask": b_open & a14 & amt25 & no_lasa & p["t1_days_since_anchor_80m"].between(1, 10) & p["t1_pnl_vs_anchor80_close"].between(-0.16, -0.04) & (p["t1_vol_ratio_5d"] <= 0.85) & flat_o, "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M1d_Trap1Y_30Y_GE13T_T15", "fam": "M1", "entry": "open", "exit": "T15_C", "verdict": "FAIL_RAND_LOTTERY", "era": "FAIL",
         "mask": b_open & a14 & amt30 & no_lasa & p["t1_days_since_anchor_1y"].between(1, 10) & p["t1_pnl_vs_anchor50_close"].between(-0.15, -0.03) & flat_o & (p["t1_mkt_amt_yi"] >= 13000), "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M3a_SellWash_YzReflow_T3", "fam": "M3", "entry": "open", "exit": "T3_C", "verdict": "FAIL", "era": "FAIL",
         "mask": b_open & a14 & amt25 & p["t1_days_since_anchor_50m"].between(1, 30) & p["t1_days_since_yz_sell"].between(2, 30) & (p["t1_dist_ma20"] >= -0.03) & (p["t1_min_low_since_yz_sell"] >= 0.95 * p["t1_start_yang_low_25d"]) & ((p["t1_lhb1d_yz_max_net_yi"] >= 0.25) | (p["t1_lhb1d_yz_pos_net_yi"] >= 0.40)) & p["t0_open_ret"].between(-0.02, 0.04), "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M4c_Top10_L1Resonance_T15", "fam": "M4", "entry": "open", "exit": "T15_C", "verdict": "FAIL", "era": "FAIL",
         "mask": b_open & a14 & amt25 & (p["t1_mkt_yz_20d_rank"] <= 10) & (p["t1_wave_miss_streak"] == 0) & (p["t1_l1_zt_cnt"].fillna(0) >= 3) & p["t1_ret"].between(-0.03, 0.05) & flat_o, "score": p["t1_l1_zt_cnt"].fillna(0)},
        {"id": "M5a_AbnCtrl_Shrink_MA20BRK", "fam": "M5", "entry": "open", "exit": "MA20_BRK", "verdict": "DUP_C3_FAIL_A4", "era": "OVERLAP_C3",
         "mask": b_open & a13 & amt20 & no_lasa & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 15.0) & (p["t1_vol_ratio_5d"] <= 0.85) & p["t0_open_ret"].between(-0.03, 0.03), "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M5b_AbnCtrl_Expand_exS4_T1", "fam": "M5", "entry": "open", "exit": "T1_C", "verdict": "CANDIDATE_A13_SUBACCT", "era": "2025_2026_TRANSIENT",
         "mask": b_open & a13 & amt20 & (~is_s4) & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 15.0) & (p["t1_vol_ratio_5d"] >= 1.20) & p["t0_open_ret"].between(-0.03, 0.03), "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M5b_AbnCtrl_Expand_exS4_A14_T1", "fam": "M5", "entry": "open", "exit": "T1_C", "verdict": "CANDIDATE_A14_SUBACCT", "era": "2026_STRONG_WATCH",
         "mask": b_open & a14 & amt20 & (~is_s4) & p["t1_days_since_anchor_50m"].between(1, 25) & p["t1_min_abn_space"].between(0.01, 15.0) & (p["t1_vol_ratio_5d"] >= 1.20) & p["t0_open_ret"].between(-0.03, 0.03), "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M6a_PureYz_Swing_T5", "fam": "M6", "entry": "open", "exit": "T5_C", "verdict": "FAIL_DIAG", "era": "FAIL",
         "mask": b_open & a14 & amt25 & no_lasa & p["t1_dd_from_20d_high"].between(-0.22, -0.05) & (p["t1_dist_ma20"] >= -0.03) & (p["t1_yz_cum_pos_net_20d"] >= 1.5) & ((p["t1_quant_cum_net_20d"] + p["t1_north_cum_net_20d"]) <= 0.20) & flat_o, "score": p["t1_yz_cum_pos_net_20d"]},
        {"id": "M6b_YzPlusQN_Swing_T5", "fam": "M6", "entry": "open", "exit": "T5_C", "verdict": "FAIL_DIAG", "era": "FAIL",
         "mask": b_open & a14 & amt25 & no_lasa & p["t1_dd_from_20d_high"].between(-0.22, -0.05) & (p["t1_dist_ma20"] >= -0.03) & (p["t1_yz_cum_pos_net_20d"] >= 1.0) & ((p["t1_quant_cum_net_20d"] >= 0.50) | (p["t1_north_cum_net_20d"] >= 0.50)) & flat_o, "score": p["t1_yz_cum_pos_net_20d"]},
    ]


def main() -> None:
    t0 = time.time()
    p = pd.read_parquet(POOL_PQ)
    panel = load_panel_dict()
    cal, c3 = load_cal_and_c300()
    specs = get_final_specs(p)

    all_trades: list[pd.DataFrame] = []
    matrix_rows: list[dict[str, Any]] = []

    for sp in specs:
        sub = p[sp["mask"].fillna(False)].copy()
        sub["score"] = sp["score"].loc[sub.index].fillna(0.0)
        recs = []
        for r in sub.itertuples(index=False):
            stk = panel.get(r.code6)
            if stk is None:
                continue
            res = simulate_trade(stk, str(r.date), sp["exit"], entry_mode=sp["entry"], fee_rt=0.0080)
            if not res.get("ok"):
                continue
            gr = float(res["gross_ret"])
            recs.append({
                "strategy_id": sp["id"], "family": sp["fam"], "verdict": sp["verdict"], "era_scope": sp["era"],
                "entry_mode": sp["entry"], "exit_mode": sp["exit"],
                "code6": r.code6, "name": r.name, "mkt": r.mkt,
                "signal_date": str(r.t1_date), "buy_date": str(r.date), "buy_hhmm": res["buy_hhmm"],
                "sell_date": res["exit_date"], "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
                "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
                "hold_days": res["hold_days"], "gross_ret": gr,
                "net_ret_080": (1.0 + gr) * 0.992 - 1.0, "net_ret_120": (1.0 + gr) * 0.988 - 1.0,
                "net_ret_150": (1.0 + gr) * 0.985 - 1.0, "net_ret_200": (1.0 + gr) * 0.980 - 1.0,
                "lhb_anchor_date": str(r.t1_anchor_50m_date), "t1_mkt_t": float(r.t1_mkt_amt_yi) / 10000.0,
                "score": float(r.score), "a14_pass": bool(r.a14_pass),
                "ov_s5": bool(r.occ_s5), "ov_core30": bool(r.occ_core30), "ov_sabn12": bool(r.occ_sabn12),
                "ov_c3": bool(r.occ_c3), "ov_duli4b": bool(r.occ_duli4b), "ov_duli20cm": bool(r.occ_duli20cm),
                "mtm_pairs_json": res["mtm_pairs_json"],
            })
        tdf = pd.DataFrame(recs)
        if tdf.empty:
            continue

        # Mark 1-slot and 2-slot FIFO picked flags
        p1 = pick_nslot_fifo(tdf, 1)
        p2 = pick_nslot_fifo(tdf, 2)
        k1 = set(zip(p1["buy_date"], p1["code6"])) if not p1.empty else set()
        k2 = set(zip(p2["buy_date"], p2["code6"])) if not p2.empty else set()
        tdf["slot_1_picked"] = [((d, c) in k1) for d, c in zip(tdf["buy_date"], tdf["code6"])]
        tdf["slot_2_picked"] = [((d, c) in k2) for d, c in zip(tdf["buy_date"], tdf["code6"])]
        all_trades.append(tdf)

        n_all = max(len(tdf), 1)
        ov_stats = {
            "ov_s5%": round(tdf["ov_s5"].mean() * 100, 1),
            "ov_core30%": round(tdf["ov_core30"].mean() * 100, 1),
            "ov_sabn12%": round(tdf["ov_sabn12"].mean() * 100, 1),
            "ov_c3%": round(tdf["ov_c3"].mean() * 100, 1),
            "ov_duli4b%": round(tdf["ov_duli4b"].mean() * 100, 1),
        }
        for n_sl in (1, 2):
            row: dict[str, Any] = {
                "strategy_id": sp["id"], "family": sp["fam"], "verdict": sp["verdict"], "era_scope": sp["era"],
                "entry_mode": sp["entry"], "exit_mode": sp["exit"], "slots": n_sl, "raw_pool_n": len(tdf), **ov_stats,
            }
            for wname, wlo, whi in WINDOWS_5P:
                m = eval_window(tdf, cal, c3, wlo, whi, n_slots=n_sl)
                for k in ("exec_n", "wr%", "dew80%", "avg80%", "med80%", "plr", "nav80", "nav120", "nav150", "nav200", "c300", "ex300_80", "ex300_120", "mdd80%", "exTop1", "exTop3", "exTopStk", "top1_stk"):
                    row[f"{wname}_{k}"] = m[k]
            matrix_rows.append(row)

    trades_out = pd.concat(all_trades, ignore_index=True)
    trades_out.to_parquet(W2_DIR / "bigcap_anchor_trades.parquet", index=False, compression="zstd")
    mat_df = pd.DataFrame(matrix_rows)
    mat_df.to_csv(W2_DIR / "bigcap_anchor_matrix.csv", index=False)
    print(f"Saved bigcap_anchor_matrix.csv ({len(mat_df)} rows) & bigcap_anchor_trades.parquet ({len(trades_out)} trades) in {time.time()-t0:.1f}s")

    # Print crisp 1-slot summary across 5 periods
    s1 = mat_df[mat_df["slots"] == 1]
    cols = ["strategy_id", "verdict", "P1a_Pre924_nav80", "P1b_924_nav80", "P2_2025_nav80", "P3_2026_nav80", "P4_26H2_nav80", "E25_26_exec_n", "E25_26_wr%", "E25_26_nav80", "E25_26_nav120", "E25_26_nav150", "E25_26_ex300_120", "E25_26_exTop1", "E25_26_exTopStk", "ov_s5%", "ov_c3%"]
    print(s1[cols].to_string(index=False))


if __name__ == "__main__":
    main()

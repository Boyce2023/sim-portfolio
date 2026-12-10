#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_factor_and_exit_ablation.py — 5Y LOO factor ablation & exit tree audit for L4, L2, L1, s_duli_20cm."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2b_lib as w2b  # noqa: E402
import _buwen_scorer as bs  # noqa: E402
import _u31_data_lib as pdl_u  # noqa: E402
import _step7c_pit_lib as s7p  # noqa: E402
from _unified_core import compute_unified_scores  # noqa: E402
from step2_s4_wave2_backtest import compute_a2_continuous_adj, score_20cm_continuous  # noqa: E402
import engine_eval as d_ev  # noqa: E402
from step2_exit_tree_and_switch_is import make_equity_switch  # noqa: E402

SD_L4, THR_L4 = 6.324420882616706, 76.0
SD_L2, THR_L2 = 5.979453827899261, 4.5
SD_L1, THR_L1 = 6.102494720850167, 20.21573693817147


def _eval_leg_var(
    leg: str, var: str, df: pd.DataFrame, sc_arr: np.ndarray, km_arr: np.ndarray,
    pack: dict[str, Any], ret_col: str = "ret_use", ed_col: str = "ed_use", thr: float = 70.0,
) -> dict[str, Any]:
    mask = km_arr & (sc_arr >= thr) & df[ret_col].notna()
    sub = df.loc[mask].copy()
    if sub.empty:
        cands = pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"])
    else:
        sub["__sc"] = sc_arr[mask]
        cands = pd.DataFrame({
            "dt": sub["dt"].astype(str).str[:10],
            "exit_dt": sub[ed_col].astype(str).str[:10],
            "hhmm": 925,
            "c6": sub["c6"].astype(str).str.zfill(6),
            "name": sub["name"].astype(str),
            "ret_gross": (1.0 + sub[ret_col].astype(float)) / 0.997 - 1.0,
            "score": sub["__sc"].astype(float),
            "tie_bps": sub["tie_bps"].fillna(0.0).astype(float),
            "buy_ao": sub["adj_open"].astype(float),
            "leg": leg,
        }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
        cands = cands.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
    ev = w2b.calc_slot1_5y_metrics(cands, pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"])
    row: dict[str, Any] = {"leg": leg, "variant": var}
    for ep in ("Y21_24", "Y2025", "IS_21_25", "OOS_2026", "LAST_2Y", "FULL_5Y"):
        for k, v in ev[ep].items():
            row[f"{ep}_{k}"] = v
    return row


def audit_l4(pack: dict[str, Any]) -> list[dict[str, Any]]:
    l4 = pack["l4"].copy().reset_index(drop=True)
    _, _, sz399107 = pdl_u.load_benchmarks("2026-12-03")
    f_l4 = pdl_u.compute_v11_factors_and_score(l4, sz399107)
    assert float(np.max(np.abs(f_l4["v11_score"].to_numpy() - l4["v11_score"].to_numpy()))) < 1e-6
    km0 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    p1 = l4["old_p1_d"].fillna(0.0).to_numpy(float)
    b1 = l4["b1_pen"].fillna(0.0).to_numpy(float)
    sc0 = l4["old_score_uni"].to_numpy(float)
    is_688 = l4["c6"].astype(str).str.startswith(("688", "689")).to_numpy(bool)

    rows = [_eval_leg_var("L4", "M0_Base", l4, sc0, km0, pack)]
    # 1. LOO on 9 v11 factors + P1 + B1 + C1K_OV
    f_cols = [c for c in f_l4.columns if c.startswith("v11_F")]
    for fc in f_cols:
        v11_d = f_l4["v11_score"].to_numpy(float) - f_l4[fc].to_numpy(float)
        sc_d = 70.0 + (v11_d - THR_L4) / SD_L4 * 10.0 + p1 - b1
        rows.append(_eval_leg_var("L4", f"LOO_drop_{fc}", l4, sc_d, km0, pack))
    rows.append(_eval_leg_var("L4", "LOO_drop_P1_short", l4, sc0 - p1, km0, pack))
    rows.append(_eval_leg_var("L4", "LOO_drop_B1_250pen", l4, sc0 + b1, km0, pack))
    rows.append(_eval_leg_var("L4", "LOO_drop_C1K_OV_veto", l4, sc0, np.ones(len(l4), bool), pack))
    # Board / Turnover / Amt / C2
    rows.append(_eval_leg_var("L4", "Board_300_Only", l4, sc0, km0 & (~is_688), pack))
    rows.append(_eval_leg_var("L4", "Board_688_Only", l4, sc0, km0 & is_688, pack))
    rows.append(_eval_leg_var("L4", "Board_688_Pen_-4", l4, sc0 - np.where(is_688, 4.0, 0.0), km0, pack))
    rows.append(_eval_leg_var("L4", "Amt_ge_3yi", l4, sc0, km0 & (l4["prev_amt_yi"].fillna(0) >= 3.0).to_numpy(), pack))
    rows.append(_eval_leg_var("L4", "Turn_ge_5pct", l4, sc0, km0 & (l4["prev_turn_pct"].fillna(0) >= 5.0).to_numpy(), pack))
    rows.append(_eval_leg_var("L4", "Turn_lt_20pct", l4, sc0, km0 & (l4["prev_turn_pct"].fillna(0) < 20.0).to_numpy(), pack))
    rows.append(_eval_leg_var("L4", "C2_Veto_FundSameGe8", l4, sc0, km0 & (l4["fund_same_chg"].fillna(0) < 8.0).to_numpy(), pack))
    rows.append(_eval_leg_var("L4", "C2_Veto_HNGe10", l4, sc0, km0 & (l4["hn_chg_pct"].fillna(0) < 10.0).to_numpy(), pack))
    # Alternative exits
    for ex_nm, rc, ec in [
        ("Exit_t1_close", "ex_t1_close_r30", "ex_t1_close_ed"),
        ("Exit_simple2", "ex_simple2_r30", "ex_simple2_ed"),
        ("Exit_d3_close", "ex_t3_close_r30", "ex_t3_close_ed"),
        ("Exit_d3_ztride", "ex_d3_ztride_r30", "ex_d3_ztride_ed"),
        ("Exit_d4_close", "ex_d4_close_r30", "ex_d4_close_ed"),
        ("Exit_ma5_trail", "ex_ma5_trail_r30", "ex_ma5_trail_ed"),
        ("Exit_peak20_dd9", "ex_peak20_dd9_ma5_r30", "ex_peak20_dd9_ma5_ed"),
    ]:
        rows.append(_eval_leg_var("L4", ex_nm, l4, sc0, km0, pack, ret_col=rc, ed_col=ec))
    return rows


def audit_l2(pack: dict[str, Any]) -> list[dict[str, Any]]:
    l2 = pack["l2"].copy().reset_index(drop=True)
    km0 = np.ones(len(l2), dtype=bool)
    sc_base = l2["score_l2_orig"].to_numpy(float)
    dp1 = l2["old_d_p1"].fillna(0.0).to_numpy(float)
    dp2 = l2["old_d_p2"].fillna(0.0).to_numpy(float)
    dp3a = l2["d_p3a"].fillna(0.0).to_numpy(float)
    sc0 = l2["old_score_uni"].to_numpy(float)
    is_688 = l2["c6"].astype(str).str.startswith(("688", "689")).to_numpy(bool)

    rows = [_eval_leg_var("L2", "M0_Base_NoC2", l2, sc0, km0, pack)]
    # 5Y C2 rules (exact live rules!)
    f_same = l2["fund_same_chg"].fillna(0.0).to_numpy(float)
    hn = l2["hn_chg_pct"].fillna(0.0).to_numpy(float)
    br = l2["brok_orgs90"].fillna(0.0).to_numpy(float)
    km_c2 = f_same < 8.0
    sc_c2 = np.where((hn >= 10.0) | (br >= 2.0), np.maximum(70.01, sc0 - 5.0), sc0)
    rows.append(_eval_leg_var("L2", "Live_C2_Full(F8+Rank)", l2, sc_c2, km_c2, pack))
    rows.append(_eval_leg_var("L2", "C2_FundSameGe8_Only", l2, sc0, km_c2, pack))
    rows.append(_eval_leg_var("L2", "C2_Veto_HNorBrok_Hard", l2, sc0, (hn < 10.0) & (br < 2.0), pack))
    # LOO on _buwen_scorer sub-logics
    for dr_key in ["A_bear", "A_bounce", "B_def", "B_kpl", "B_air", "C_micro", "C_chip", "C_open", "D_old", "D_core", "D_inst", "D_zsxq", "NO_TAPE"]:
        sub_tot = bs.compute_buwen_scores(l2, drops={dr_key})["total"]
        sc_d = sc0 + (sub_tot - sc_base) / SD_L2 * 10.0
        rows.append(_eval_leg_var("L2", f"LOO_drop_{dr_key}", l2, sc_d, km0, pack))
    rows.append(_eval_leg_var("L2", "LOO_drop_dP1_short", l2, sc0 - dp1, km0, pack))
    rows.append(_eval_leg_var("L2", "LOO_drop_dP2_10to20", l2, sc0 - dp2, km0, pack))
    rows.append(_eval_leg_var("L2", "LOO_drop_dP3a_fund4y", l2, sc0 - dp3a, km0, pack))
    # Board / Amt / Turn
    rows.append(_eval_leg_var("L2", "Board_688_Only", l2, sc0, is_688, pack))
    rows.append(_eval_leg_var("L2", "Board_300_Only", l2, sc0, ~is_688, pack))
    rows.append(_eval_leg_var("L2", "Amt_ge_5yi", l2, sc0, l2["prev_amt_yi"].fillna(0).to_numpy() >= 5.0, pack))
    rows.append(_eval_leg_var("L2", "Turn_lt_15pct", l2, sc0, l2["prev_turn_pct"].fillna(0).to_numpy() < 15.0, pack))
    # Alternative exits
    for ex_nm, rc, ec in [
        ("Exit_t1_close", "ex_t1_close_r30", "ex_t1_close_ed"),
        ("Exit_d3_close", "ex_t3_close_r30", "ex_t3_close_ed"),
        ("Exit_d3_ztride", "ex_d3_ztride_r30", "ex_d3_ztride_ed"),
        ("Exit_d4_close", "ex_d4_close_r30", "ex_d4_close_ed"),
        ("Exit_v11_4b", "ex_v11_r30", "ex_v11_ed"),
        ("Exit_ma5_trail", "ex_ma5_trail_r30", "ex_ma5_trail_ed"),
        ("Exit_peak20_dd9", "ex_peak20_dd9_ma5_r30", "ex_peak20_dd9_ma5_ed"),
        ("Exit_1345_NoZT_2Y5m", "ex_1345_r30", "ex_1345_ed"),
    ]:
        rows.append(_eval_leg_var("L2", ex_nm, l2, sc0, km0, pack, ret_col=rc, ed_col=ec))
    return rows


def _l1_rescore(l1: pd.DataFrame, drop_tag: str = "") -> np.ndarray:
    from _unified_core import pwl as u_pwl
    op = l1["open_ret"].fillna(0.0).to_numpy(float)
    sr = l1["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    zt60 = l1["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    yz20 = l1["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    el_a = l1["old_elig_a"].fillna(False).to_numpy(bool)
    el_b = l1["old_elig_b"].fillna(False).to_numpy(bool)

    if drop_tag.startswith("B_") or drop_tag == "yz20":
        m = l1.copy()
        m["d10_max_streak"] = m["old_d10_max_streak"].fillna(0.0)
        m["d10_open_ret"] = m["old_d10_open_ret"].fillna(-1.0)
        m["d10_yizi_open"] = m["old_d10_yizi_open"].fillna(0.0)
        m["d10_ret5_rk"] = m["old_d10_ret5_rk"].fillna(999.0)
        m["plate_0925_strong_cnt_ex"] = m["old_p_str_ex"].fillna(0.0)
        m["plate_0925_strong_frac_ex"] = 0.0
        dk = {"yz20": "yz20", "B_d10st": "b_d10st", "B_d10op": "b_d10op", "B_pcnt": "b_pcnt",
              "B_pr1": "b_pr1", "B_rk5": "b_rk5", "B_op": "b_op", "B_amt": "b_amt"}[drop_tag]
        raw_b = compute_unified_scores(m, drops={dk})["raw_b"]
    else:
        raw_b = l1["old_raw_b"].fillna(-10.0).to_numpy(float)

    sc_a = (
        (0.0 if drop_tag == "A_op" else u_pwl(op, [-0.10, -0.06, -0.04, -0.02, 0.0, 0.025, 0.05], [4.0, 9.0, 11.5, 8.5, 5.5, 1.5, -8.0]))
        + (0.0 if drop_tag == "A_sr" else u_pwl(sr, [0.0, 0.05, 0.11, 0.22], [5.0, 4.0, 0.0, -6.0]))
        + (0.0 if drop_tag == "A_zt60" else u_pwl(zt60, [1.0, 2.0, 4.0], [-4.0, 4.0, 6.0]))
        + (0.0 if drop_tag == "yz20" else u_pwl(yz20, [0.0, 0.5, 1.5], [0.0, -1.5, -10.0]))
    )
    sc = np.where(el_a, sc_a, -12.0)
    b_contrib = u_pwl(raw_b, [8.0, 12.0, 16.0, 22.0], [-4.0, 3.0, 11.0, 16.0])
    if drop_tag == "ONLY_A":
        sc = np.where(el_a, sc_a, -99.0)
    elif drop_tag == "ONLY_B":
        sc = np.where(el_b, b_contrib, -99.0)
    else:
        sc = np.where(el_a & el_b, np.maximum(sc, sc + 0.35 * np.maximum(0.0, b_contrib)), np.where(el_b & (~el_a), b_contrib, sc))

    sol = l1["old_k20_sol7"].fillna(0.0).to_numpy(float)
    mon = l1["old_k20_mon5"].fillna(0.0).to_numpy(float)
    flk = l1["old_k20_flk5"].fillna(0.5).to_numpy(float)
    spb = l1["old_k20_spb"].fillna(False).to_numpy(bool)
    has_k = l1["old_k20_sol7"].notna().to_numpy(bool)
    k_pts = (
        (0.0 if drop_tag in ("KPL_ALL", "KPL_sol") else u_pwl(sol, [0.0, 40.0, 80.0, 140.0], [-1.5, 0.0, 4.5, 6.5]))
        + (0.0 if drop_tag in ("KPL_ALL", "KPL_mon") else u_pwl(mon, [-0.03, -0.005, 0.0, 0.008, 0.025], [-5.0, -1.5, 0.0, 3.5, 6.0]))
        + (0.0 if drop_tag in ("KPL_ALL", "KPL_flk") else u_pwl(flk, [0.15, 0.35, 0.50, 0.75], [2.5, 1.0, -1.5, -4.5]))
        + (0.0 if drop_tag in ("KPL_ALL", "KPL_spb") else np.where(spb, -4.0, 0.0))
    )
    sc = sc + np.where(has_k, k_pts, 0.0)
    if drop_tag != "A2_ALL":
        tmp = l1.copy()
        tmp["kpl_ind_money_confirm_5d"] = l1["old_k20_mon5"]
        tmp["kpl_spiral_break_flag"] = l1["old_k20_spb"]
        a2 = np.where((l1["dt"] >= "2025-02-13").to_numpy(bool), compute_a2_continuous_adj(tmp), 0.0)
        sc = sc + a2
    dp1 = 0.0 if drop_tag == "dP1_short" else l1["old_d_p1"].fillna(0.0).to_numpy(float)
    dp2 = 0.0 if drop_tag == "dP2_siph" else l1["old_d_p2_siph"].fillna(0.0).to_numpy(float)
    return 70.0 + (sc - THR_L1) / SD_L1 * 10.0 + dp1 + dp2


def audit_l1(pack: dict[str, Any]) -> list[dict[str, Any]]:
    l1 = pack["l1"].copy().reset_index(drop=True)
    km0 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
    sc0 = l1["old_score_uni"].to_numpy(float)
    is_688 = l1["c6"].astype(str).str.startswith(("688", "689")).to_numpy(bool)
    rows = [_eval_leg_var("L1", "M0_Base", l1, sc0, km0, pack)]
    rows.append(_eval_leg_var("L1", "Branch_A_Only", l1, _l1_rescore(l1, "ONLY_A"), km0 & l1["old_elig_a"].to_numpy(bool), pack))
    rows.append(_eval_leg_var("L1", "Branch_B_Only", l1, _l1_rescore(l1, "ONLY_B"), km0 & l1["old_elig_b"].to_numpy(bool), pack))
    for tag in ["yz20", "A_op", "A_sr", "A_zt60", "B_d10st", "B_d10op", "B_pcnt", "B_pr1", "B_rk5", "B_op", "B_amt",
                "KPL_ALL", "KPL_sol", "KPL_mon", "KPL_flk", "KPL_spb", "A2_ALL", "dP1_short", "dP2_siph"]:
        rows.append(_eval_leg_var("L1", f"LOO_drop_{tag}", l1, _l1_rescore(l1, tag), km0, pack))
    rows.append(_eval_leg_var("L1", "LOO_drop_C1K_OV_veto", l1, sc0, (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool), pack))
    rows.append(_eval_leg_var("L1", "Board_300_Only", l1, sc0, km0 & (~is_688), pack))
    rows.append(_eval_leg_var("L1", "Board_688_Only", l1, sc0, km0 & is_688, pack))
    rows.append(_eval_leg_var("L1", "Board_688_Pen_-4", l1, sc0 - np.where(is_688, 4.0, 0.0), km0, pack))
    rows.append(_eval_leg_var("L1", "Amt_ge_3yi", l1, sc0, km0 & (l1["prev_amt_yi"].fillna(0) >= 3.0).to_numpy(), pack))
    rows.append(_eval_leg_var("L1", "C2_Veto_FundSameGe8", l1, sc0, km0 & (l1["fund_same_chg"].fillna(0) < 8.0).to_numpy(), pack))
    rows.append(_eval_leg_var("L1", "C2_Veto_HNGe10", l1, sc0, km0 & (l1["hn_chg_pct"].fillna(0) < 10.0).to_numpy(), pack))
    for ex_nm, rc, ec in [
        ("Exit_t1_close", "ex_t1_close_r30", "ex_t1_close_ed"),
        ("Exit_simple2", "ex_simple2_r30", "ex_simple2_ed"),
        ("Exit_d3_close", "ex_t3_close_r30", "ex_t3_close_ed"),
        ("Exit_d3_ztride", "ex_d3_ztride_r30", "ex_d3_ztride_ed"),
        ("Exit_d4_close", "ex_d4_close_r30", "ex_d4_close_ed"),
        ("Exit_v11_4b", "ex_v11_r30", "ex_v11_ed"),
        ("Exit_ma5_trail", "ex_ma5_trail_r30", "ex_ma5_trail_ed"),
        ("Exit_1345_NoZT_2Y5m", "ex_1345_r30", "ex_1345_ed"),
    ]:
        rows.append(_eval_leg_var("L1", ex_nm, l1, sc0, km0, pack, ret_col=rc, ed_col=ec))
    return rows


def audit_duli(pack: dict[str, Any]) -> list[dict[str, Any]]:
    duli = pack["duli"].copy().reset_index(drop=True)
    fwd_paths = pickle.load(open(w2b.DULI_DIR / "_cache/fwd_paths_full.pkl", "rb"))
    mkt_df = pd.read_parquet(w2b.DULI_DIR / "_cache/market_daily_pit.parquet")
    cal = sorted(mkt_df["date"].unique().tolist())
    c300 = d_ev.load_csi300_daily(cal)
    l5_cfg = {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open"}
    sw_l6b = make_equity_switch("sym_dual", {"loss2": -3.0, "rec1": 3.0, "rec2": 1.0})

    def _run_duli_var(vname: str, sub: pd.DataFrame, ecfg: dict[str, Any] = l5_cfg, use_sw: bool = False) -> dict[str, Any]:
        t80 = d_ev.simulate_df(sub, fwd_paths, ecfg, fee_rt=0.008)
        t30 = d_ev.simulate_df(sub, fwd_paths, ecfg, fee_rt=0.003)
        row: dict[str, Any] = {"leg": "DULI_20CM", "variant": vname}
        swf = sw_l6b if use_sw else None
        for ep, lo, hi in w2b.EPOCHS_5Y:
            r80 = d_ev.eval_s1_and_ew(t80, cal, c300, lo, hi, rank_col="rank_score", same_stock_cooldown=4, switch_fn=swf)
            r30 = d_ev.eval_s1_and_ew(t30, cal, c300, lo, hi, rank_col="rank_score", same_stock_cooldown=4, switch_fn=swf)
            s8, s3 = r80["s1"], r30["s1"]
            row[f"{ep}_n"] = s8["n"]
            row[f"{ep}_wr80%"] = s8["wr"]
            row[f"{ep}_avg80%"] = s8["mean"]
            row[f"{ep}_avg30%"] = s3["mean"]
            row[f"{ep}_nav80x"] = s8["mult"]
            row[f"{ep}_nav30x"] = s3["mult"]
            row[f"{ep}_ex3_80x"] = s8["ex3_mult"]
            row[f"{ep}_mdd80%"] = s8["mdd"]
            row[f"{ep}_cal80"] = s8["calmar"]
            row[f"{ep}_c300_ex80_pp"] = round((s8["mult"] - r80.get("c300_mult", 1.0)) * 100.0, 1) if "c300_mult" in r80 else np.nan
            row[f"{ep}_ew80_n"] = r80["ew"]["n"]
            row[f"{ep}_ew80_avg%"] = round(float(t80[(t80["buy_date"] >= lo) & (t80["buy_date"] <= hi)]["net_ret"].mean() * 100.0), 2) if len(t80[(t80["buy_date"] >= lo) & (t80["buy_date"] <= hi)]) else 0.0
        return row

    base_ok = duli["p1_has_1d"] & duli["p1_mkt1t_ge05"] & duli["p2_amt_ge5"] & duli["p3_sub_unbroken"]
    l5 = duli[base_ok & (duli["sc_6pt"] >= 3)].copy()
    is_688 = l5["c6"].astype(str).str.startswith(("688", "689")).to_numpy(bool)
    rows = [
        _run_duli_var("L5_Base", l5, l5_cfg, False),
        _run_duli_var("L6b_SymDualEQ", l5, l5_cfg, True),
        _run_duli_var("LOO_drop_P1_mkt1t", duli[duli["p1_has_1d"] & duli["p2_amt_ge5"] & duli["p3_sub_unbroken"] & (duli["sc_6pt"] >= 3)].copy()),
        _run_duli_var("LOO_drop_P2_amt5", duli[duli["p1_has_1d"] & duli["p1_mkt1t_ge05"] & duli["p3_sub_unbroken"] & (duli["sc_6pt"] >= 3)].copy()),
        _run_duli_var("LOO_drop_P3_sub_brk", duli[duli["p1_has_1d"] & duli["p1_mkt1t_ge05"] & duli["p2_amt_ge5"] & (duli["sc_6pt"] >= 3)].copy()),
    ]
    # LOO on 6 scorecard bits (rescaled threshold >=2 when dropping a bit)
    b1 = (duli["inst_1d_mkt1t_norm"].fillna(0.0) >= 0.70).astype(int)
    b2 = (duli["lhb_1d_n_inst_neg"].fillna(1) == 0).astype(int)
    b3 = (duli["ret_20d"].fillna(99.0) <= 0.50).astype(int)
    b4 = (duli["sub_rk_spread_2d"].fillna(0.0) >= 0.50).astype(int)
    b5 = ((duli["sub_rk_rot_vel"].fillna(0.0) >= 0.50) & (duli["sub_ext_zt_amt_share"].fillna(1.0) <= 0.08)).astype(int)
    b6 = ((duli["dual_t4"].fillna(0.0) >= 50.0) & (duli["sub_F_spiral_break_alert"].fillna(1) == 0)).astype(int)
    bits = [("b1_mkt1t07", b1), ("b2_noSell", b2), ("b3_r20le50", b3), ("b4_spread50", b4), ("b5_rot_ext", b5), ("b6_dualt4", b6)]
    for bnm, barr in bits:
        sc_wo = duli["sc_6pt"] - barr
        rows.append(_run_duli_var(f"LOO_drop_{bnm}_thr2", duli[base_ok & (sc_wo >= 2)].copy()))
    rows.append(_run_duli_var("Board_688_Only", l5[is_688].copy()))
    rows.append(_run_duli_var("Board_300_Only", l5[~is_688].copy()))
    rows.append(_run_duli_var("C2_Veto_FundSameGe8", l5[l5["fund_same_chg"].fillna(0) < 8.0].copy()))
    rows.append(_run_duli_var("Exit_D2_Close", l5, {"base_h": 2}))
    rows.append(_run_duli_var("Exit_D3_Close", l5, {"base_h": 3}))
    rows.append(_run_duli_var("Exit_D4_Close", l5, {"base_h": 4}))
    rows.append(_run_duli_var("Exit_D4_ZTExt8_NoD1Cut", l5, {"base_h": 4, "zt_extend": True, "max_h": 8}))
    return rows


def main() -> None:
    t0 = time.time()
    pack = pickle.load(open(w2b.OUT_DIR / "_cache_w2b.pkl", "rb"))
    rows = audit_l4(pack) + audit_l2(pack) + audit_l1(pack) + audit_duli(pack)
    df = pd.DataFrame(rows)
    df.to_csv(w2b.OUT_DIR / "part1_factor_and_exit_ablation_5y.csv", index=False)
    print(f"[Part1 DONE in {time.time() - t0:.1f}s] rows={len(df)}")
    cols = ["leg", "variant", "Y21_24_n", "Y21_24_nav80x", "Y2025_n", "Y2025_nav80x", "OOS_2026_n", "OOS_2026_nav80x", "FULL_5Y_n", "FULL_5Y_nav80x", "FULL_5Y_ex3_80x", "FULL_5Y_mdd80%"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()

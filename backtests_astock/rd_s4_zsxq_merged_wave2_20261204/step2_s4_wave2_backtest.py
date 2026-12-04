#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_s4_wave2_backtest.py — Wave 2 S4 Merged Single-Slot Showdown (M0..M5) + 20cm/1to2 Continuous Amplification."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _w2_data_lib as w2  # noqa: E402
import stage2_sorting_experiments as s2_v25  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402
import _atlas_eval_lib as ev  # noqa: E402

ACTIVE7 = {"3to4", "high", "2to3", "1to2", "20cm", "4to5", "jiushi"}
V232_PRIO_EXT = {"3to4": 1, "high": 2, "pry": 3, "2to3": 4, "1to2": 5, "20cm": 6, "4to5": 7, "jiushi": 8, "20cm_tail": 9, "1to2_tail": 10}


def score_20cm_continuous(
    df: pd.DataFrame,
    use_kpl: bool = True,
    use_a2: bool = True,
    adapt_col: str | None = None,
    adapt_wt: float = 1.0,
    jitter: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-ML, zero-binary-cutoff continuous pwl() scorer for 20cm candidates."""
    j = jitter if jitter is not None else np.ones(12, dtype=np.float64)
    op = df["open_ret"].fillna(0.0).to_numpy(float)
    sr = df["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    zt60 = df["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    yz20 = df["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    elig_a = df["pwl_elig_a"].fillna(False).to_numpy(bool)
    elig_b = df["pwl_elig_b"].fillna(False).to_numpy(bool)
    raw_b = df["pwl_raw_b"].fillna(-10.0).to_numpy(float)

    # Smooth Branch A divergence + tape core (extends [-10%, -3%] smoothly up to +2%)
    sc_a = (
        w2.pwl(op, [-0.10 * j[0], -0.06 * j[1], -0.04 * j[2], -0.02 * j[3], 0.00, 0.025 * j[4], 0.05], [4.0, 9.0, 11.5, 8.5, 5.5, 1.5, -8.0])
        + w2.pwl(sr, [0.0, 0.05 * j[5], 0.11 * j[6], 0.22], [5.0, 4.0, 0.0, -6.0])
        + w2.pwl(zt60, [1.0, 2.0 * j[7], 4.0], [-4.0, 4.0, 6.0])
        + w2.pwl(yz20, [0.0, 0.5, 1.5], [0.0, -1.5, -10.0])
    )
    sc = np.where(elig_a, sc_a, -12.0)
    # Branch B continuous follow-effect contribution (either resonance on A or standalone B)
    b_contrib = w2.pwl(raw_b, [8.0, 12.0 * j[8], 16.0, 22.0], [-4.0, 3.0, 11.0, 16.0])
    sc = np.where(elig_a & elig_b, np.maximum(sc, sc + 0.35 * np.maximum(0.0, b_contrib)), np.where(elig_b & (~elig_a), b_contrib, sc))

    if use_kpl:
        sol = df["kpl_solid_ewma_7d"].fillna(0.0).to_numpy(float)
        mon = df["kpl_ind_money_confirm_5d"].fillna(0.0).to_numpy(float)
        flk = df["kpl_flaky_ratio_5d"].fillna(0.5).to_numpy(float)
        spb = df["kpl_spiral_break_flag"].fillna(False).to_numpy(bool)
        has_k = df["kpl_solid_ewma_7d"].notna().to_numpy(bool)
        k_pts = (
            w2.pwl(sol, [0.0, 40.0, 80.0 * j[9], 140.0], [-1.5, 0.0, 4.5, 6.5])
            + w2.pwl(mon, [-0.03, -0.005, 0.0, 0.008 * j[10], 0.025], [-5.0, -1.5, 0.0, 3.5, 6.0])
            + w2.pwl(flk, [0.15, 0.35, 0.50 * j[11], 0.75], [2.5, 1.0, -1.5, -4.5])
            + np.where(spb, -4.0, 0.0)
        )
        sc = sc + np.where(has_k, k_pts, 0.0)

    if use_a2:
        sc = sc + compute_a2_continuous_adj(df)

    if adapt_col and adapt_col in df.columns:
        ad = df[adapt_col].fillna(0.0).to_numpy(float)
        sc = sc + adapt_wt * w2.pwl(ad, [-2.0, -0.5, 0.0, 0.8, 2.5], [-3.5, -1.0, 0.0, 2.5, 5.0])

    return sc


def compute_a2_continuous_adj(df: pd.DataFrame) -> np.ndarray:
    """Compute astock2 3 continuous score adjustments (top3_sov crowding, hard_negdiv, fatigue+money exempt)."""
    # 1) Top3 SOV crowding soft penalty
    top3 = df["top3_sov_sub_5d"].fillna(0.20).to_numpy(float) if "top3_sov_sub_5d" in df.columns else np.full(len(df), 0.20)
    adj_top3 = w2.pwl(top3, [0.15, 0.28, 0.42], [0.0, -1.0, -3.0])

    # 2) Hard good news but negative divergence penalty
    has_hard = (df["ev_hard_cnt"].fillna(0.0).to_numpy(float) > 0.0)
    nd_stk = (
        has_hard & (
            (df["prev_ret"].fillna(0.0).to_numpy(float) < -0.01)
            | (df["sm_S_negdiv_5d"].fillna(0.0).to_numpy(float) > 1.0)
        )
    ) if "prev_ret" in df.columns else (has_hard & (df["sm_S_negdiv_5d"].fillna(0.0).to_numpy(float) > 1.0))
    adj_nd = np.where(nd_stk, -2.5, 0.0)

    # 3) Theme fatigue days + money confirmation exemption
    sd_b = df["sm_days_since_burst"].fillna(5.0).to_numpy(float) if "sm_days_since_burst" in df.columns else np.full(len(df), 5.0)
    mon5 = df["kpl_ind_money_confirm_5d"].fillna(0.0).to_numpy(float) if "kpl_ind_money_confirm_5d" in df.columns else np.zeros(len(df))
    spb = df["kpl_spiral_break_flag"].fillna(False).to_numpy(bool) if "kpl_spiral_break_flag" in df.columns else np.zeros(len(df), dtype=bool)
    fat_raw = w2.pwl(sd_b, [0.0, 1.0, 3.0, 8.0, 16.0, 30.0], [1.5, 1.5, 0.8, -0.5, -2.5, -3.5])
    # Exempt fatigue penalty if money_confirm_5d > 0 and no spiral break
    exempt = (fat_raw < 0.0) & (mon5 > 0.0) & (~spb)
    adj_fat = np.where(exempt, 0.0, fat_raw)

    return adj_top3 + adj_nd + adj_fat


def dev_frozen_zscore(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Equal-weight z-score using ONLY 2025 DEV mean/std (zero OOS leakage)."""
    dev_m = (df["dt"] <= w2.DEV_HI).to_numpy(bool)
    acc = np.zeros(len(df), dtype=np.float64)
    for c in cols:
        v = df[c].fillna(0.0).to_numpy(float) if c in df.columns else np.zeros(len(df), dtype=float)
        mu = float(np.mean(v[dev_m])) if dev_m.any() else float(np.mean(v))
        sd = max(1e-6, float(np.std(v[dev_m])) if dev_m.any() else float(np.std(v)))
        acc += np.clip((v - mu) / sd, -3.0, 5.0)
    return acc / max(1, len(cols))


def score_1to2_continuous(
    df: pd.DataFrame,
    use_kpl: bool = True,
    use_a2: bool = True,
    adapt_col: str | None = None,
    adapt_wt: float = 1.0,
    jitter: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-ML, zero-binary-cutoff continuous pwl() scorer for 1to2 low-board candidates."""
    j = jitter if jitter is not None else np.ones(10, dtype=np.float64)
    op = df["open_ret"].fillna(0.0).to_numpy(float)
    hh = df["prev_first_seal_hhmm"].fillna(1500.0).to_numpy(float)
    amtr = df["prev_amt_ratio_20d"].fillna(1.0).to_numpy(float)
    b_pos = df["f1_16_burst60_pos"].fillna(0.0).to_numpy(float)
    b_prc = df["f1_06_burst60_price"].fillna(0.0).to_numpy(float)
    b_max = np.maximum(b_pos, b_prc)

    sc = (
        w2.pwl(op, [-0.03, 0.005 * j[0], 0.015 * j[1], 0.045 * j[2], 0.065 * j[3], 0.09], [-6.0, -1.0, 3.5, 4.0, 0.5, -6.0])
        + w2.pwl(hh, [930.0, 1030.0 * j[4], 1130.0 * j[5], 1430.0], [3.5, 2.5, 1.0, -3.5])
        + w2.pwl(amtr, [0.5, 1.0 * j[6], 1.3 * j[7], 2.5, 5.0], [-5.0, -1.0, 2.5, 4.0, 2.0])
        + w2.pwl(b_max, [0.0, 1.0, 2.0 * j[8], 4.0, 8.0], [-2.5, 0.0, 3.0, 5.0, 6.0])
    )
    z5 = dev_frozen_zscore(df, [
        "f5_03_burst_x_money_up", "f5_23_order_x_midcap",
        "f5_17_burst_x_sw2_spread", "f5_14_burst_x_mkt_bps", "f5_22_price_hike_x_inst",
    ])
    sc += 1.8 * np.clip(z5, -2.5, 4.0)
    # Soft anti-crowding / spiral-break penalty
    crd = df["f6_03_crowd_top10_rally15"].fillna(0.0).to_numpy(float)
    spb_s = df["f4_13_spiral_break_stk"].fillna(0.0).to_numpy(float)
    sc += -3.5 * (crd > 0).astype(float) - 3.5 * (spb_s > 0).astype(float)

    if use_kpl:
        sol = df["kpl_solid_ewma_7d"].fillna(0.0).to_numpy(float)
        mon = df["kpl_ind_money_confirm_5d"].fillna(0.0).to_numpy(float)
        flk = df["kpl_flaky_ratio_5d"].fillna(0.5).to_numpy(float)
        has_k = df["kpl_solid_ewma_7d"].notna().to_numpy(bool)
        k_pts = (
            w2.pwl(sol, [0.0, 40.0, 80.0 * j[9], 140.0], [-1.0, 0.0, 2.5, 4.0])
            + w2.pwl(mon, [-0.03, 0.0, 0.01, 0.03], [-2.5, 0.0, 2.5, 4.0])
            + w2.pwl(flk, [0.2, 0.45, 0.70], [1.5, -0.5, -2.5])
        )
        sc += np.where(has_k, k_pts, 0.0)

    if use_a2:
        sc += 0.6 * compute_a2_continuous_adj(df)

    if adapt_col and adapt_col in df.columns:
        ad = df[adapt_col].fillna(0.0).to_numpy(float)
        sc += adapt_wt * w2.pwl(ad, [-2.0, -0.5, 0.0, 0.8, 2.5], [-3.0, -1.0, 0.0, 2.0, 4.0])
    return sc


def convert_df_to_s4_pool(
    df_in: pd.DataFrame,
    strategy_name: str,
    tier_name: str,
    score_col: str,
    exit_mode: str = "simp",
) -> tuple[dict[str, pd.DataFrame], dict[str, list[dict[str, Any]]]]:
    """Convert any Wave 2 candidate dataframe (with exit/mtm columns) into S4 pool6 + TF records."""
    df = df_in.copy()
    ed_c = f"{exit_mode}_exit_date" if f"{exit_mode}_exit_date" in df.columns else "exit_date"
    eh_c = f"{exit_mode}_exit_hhmm" if f"{exit_mode}_exit_hhmm" in df.columns else "exit_hhmm"
    r30_c = f"{exit_mode}_ret_030" if f"{exit_mode}_ret_030" in df.columns else "ret_030"
    r80_c = f"{exit_mode}_ret_080" if f"{exit_mode}_ret_080" in df.columns else "ret_080"
    m30_c = f"{exit_mode}_mtm_030" if f"{exit_mode}_mtm_030" in df.columns else "mtm_030"
    m80_c = f"{exit_mode}_mtm_080" if f"{exit_mode}_mtm_080" in df.columns else "mtm_080"

    out_pre: dict[str, pd.DataFrame] = {}
    out_tf: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
    tie_vals = df["prev_stk_amt_mkt_bps"].fillna(0.0).to_numpy(float) if "prev_stk_amt_mkt_bps" in df.columns else np.zeros(len(df))

    for fm, rc, mc in [("030", r30_c, m30_c), ("080", r80_c, m80_c)]:
        mc_use = mc if mc in df.columns else m30_c
        recs_pre = []
        for idx_i, r in enumerate(df.to_dict("records")):
            bd = str(r["dt"])[:10]
            ed = str(r[ed_c])[:10]
            eh = int(r[eh_c])
            nr = float(r[rc])
            pairs = r[mc_use]
            if isinstance(pairs, str):
                pairs_json = pairs
            else:
                pairs_json = json.dumps([[str(p[0])[:10], float(p[1])] for p in pairs])
            rec = {
                "buy_date": bd, "buy_hhmm": 925, "exit_date": ed, "exit_hhmm": eh,
                "code6": str(r["c6"]).zfill(6), "name": str(r.get("name", r["c6"])),
                "strategy": strategy_name, "tier": tier_name,
                "score": float(r[score_col]), "net_ret": nr, "is_untrig": False,
                "mtm_pairs_json": pairs_json, "tie_amt_bps": float(tie_vals[idx_i]),
            }
            if bd <= "2026-11-11":
                recs_pre.append(rec)
            if bd >= "2026-11-12":
                out_tf[fm].append({**rec, "is_open_mtm": (ed == "2026-12-03")})
        out_pre[fm] = pd.DataFrame(recs_pre) if recs_pre else pd.DataFrame(columns=[
            "buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code6", "name",
            "strategy", "tier", "score", "net_ret", "is_untrig", "mtm_pairs_json", "tie_amt_bps"
        ])
    return out_pre, out_tf


def s4_rank_key_amt(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
    """Zero-code6 S4 priority key: uses tie_amt_bps (prev_stk_amt_mkt_bps) instead of code6 lottery."""
    st = r["strategy"]
    bh = int(r["buy_hhmm"])
    sc = float(r["score"])
    tier = str(r.get("tier", st))
    tie = float(r.get("tie_amt_bps", 0.0))
    if st == "4to5":
        return (1, 7.0, 0.0, bh, -tie)
    if st == "jiushi":
        return (2, 8.0, 0.0, bh, -tie)
    if st in ("20cm_tail", "1to2_tail"):
        pr = 9.0 if st == "20cm_tail" else 10.0
        return (3, pr, -sc, bh, -tie)
    is_s = tier in ("3to4_S(>=102)", "high_S(>=96)")
    phase = 0 if (bh == 925 or is_s) else 1
    prio = float(V232_PRIO_EXT.get(st, 9))
    return (0, phase, prio, -sc, bh, -tie)


def run_s4_merged_sim(
    name: str,
    ra_full: dict[str, Any],
    P: dict[str, Any],
    tf_base_030: dict[str, list[dict[str, Any]]],
    tf_base_080: dict[str, list[dict[str, Any]]],
    bps_lookup: dict[tuple[str, str], float],
    ov_pools: dict[str, tuple[dict[str, pd.DataFrame], dict[str, list[dict[str, Any]]]]] | None = None,
    tail_pools: dict[str, tuple[dict[str, pd.DataFrame], dict[str, list[dict[str, Any]]]]] | None = None,
    keep_strats: set[str] | None = None,
    use_zero_code6: bool = True,
) -> dict[str, Any]:
    """Run exact S4 merged single-slot simulator over 2025-02-13..2026-12-03 (30bps & 80bps+swap30)."""
    ks = set(keep_strats) if keep_strats else set(ACTIVE7)
    vp_base = ra_full["vp_v232"]
    cal_pre = [d for d in ra_full["cal_5y"] if d >= w2.DEV_LO]
    off_cal = ra_full["cal_5y"].index(w2.DEV_LO)
    c300_pre = ra_full["c300_ret"][off_cal:]
    c1k_pre = ra_full["c1k_ret"][off_cal:]
    ov_p = ov_pools or {}
    tl_p = tail_pools or {}

    vp_mod = {"cal_5y": cal_pre, "pools_by_fee": {}}
    for fm in ("030", "080"):
        blk = vp_base["pools_by_fee"][fm]
        p6 = blk["pool6"][(blk["pool6"]["buy_date"] >= w2.DEV_LO) & blk["pool6"]["strategy"].isin(ks)].copy()
        ut = blk["ut_df"][(blk["ut_df"]["buy_date"] >= w2.DEV_LO) & blk["ut_df"]["strategy"].isin(ks)].copy()
        ep = blk["ep45"][blk["ep45"]["buy_date"] >= w2.DEV_LO].copy() if "4to5" in ks else blk["ep45"].iloc[0:0].copy()
        fg = blk["fangong"][blk["fangong"]["buy_date"] >= w2.DEV_LO].copy() if "jiushi" in ks else blk["fangong"].iloc[0:0].copy()

        for df_t in (p6, ut, ep, fg):
            if not df_t.empty:
                df_t["tie_amt_bps"] = [bps_lookup.get((str(bd)[:10], str(c6).zfill(6)), 0.0) for bd, c6 in zip(df_t["buy_date"], df_t["code6"])]

        for st, (pre_d, _) in ov_p.items():
            p6 = p6[p6["strategy"] != st].copy()
            ut = ut[ut["strategy"] != st].copy()
            df_ov = pre_d[fm].copy()
            if not df_ov.empty:
                p6 = pd.concat([p6, df_ov], ignore_index=True)
        for st_t, (pre_d, _) in tl_p.items():
            df_tl = pre_d[fm].copy()
            if not df_tl.empty:
                p6 = pd.concat([p6, df_tl], ignore_index=True)

        vp_mod["pools_by_fee"][fm] = {"pool6": p6, "ut_df": ut, "ep45": ep, "fangong": fg}

    # Ensure tail strategies map in V232_STRAT_PRIO & sim.S2C_MAP inside s2_v25 (in-memory only)
    import _sim_engine as sim_eng  # noqa: E402
    sim_eng.S2C_MAP.update({"20cm_tail": 9, "1to2_tail": 10})
    s2_v25.V232_STRAT_PRIO.update({"20cm_tail": 9, "1to2_tail": 10})
    rank_fn = s4_rank_key_amt if use_zero_code6 else s2_v25.v232_native_key

    sr_30 = s2_v25.run_sorted_single_slot(cal_pre, ra_full["c_assets_aug"]["px"], vp_mod, rank_fn=rank_fn, fee_mode="030", preempt_extra_bps=0.0)
    sr_80 = s2_v25.run_sorted_single_slot(cal_pre, ra_full["c_assets_aug"]["px"], vp_mod, rank_fn=rank_fn, fee_mode="080", preempt_extra_bps=30.0)

    def _mk_tf(fm: str) -> list[dict[str, Any]]:
        tb_d = tf_base_030 if fm == "030" else tf_base_080
        recs: list[dict[str, Any]] = []
        for sk in ks:
            if sk in ov_p:
                recs.extend(ov_p[sk][1][fm])
            else:
                for r in tb_d.get(sk, []):
                    rc = dict(r)
                    rc["tie_amt_bps"] = bps_lookup.get((str(rc["buy_date"])[:10], str(rc["code6"]).zfill(6)), 0.0)
                    recs.append(rc)
        for _, (_, tf_d) in tl_p.items():
            recs.extend(tf_d[fm])
        return recs

    # Monkey-patch s2_v25.v232_native_key temporarily if zero_code6 inside run_tf_continuation
    orig_key_fn = s2_v25.v232_native_key
    if use_zero_code6:
        s2_v25.v232_native_key = s4_rank_key_amt
    try:
        tf_30 = s4.run_tf_continuation(sr_30, _mk_tf("030"), P["tf_data_full"], fee_rt=0.0030, preempt_extra_bps=0.0)
        tf_80 = s4.run_tf_continuation(sr_80, _mk_tf("080"), P["tf_data_full"], fee_rt=0.0080, preempt_extra_bps=30.0)
    finally:
        s2_v25.v232_native_key = orig_key_fn

    u30 = s4.eval_unified_to_1203(sr_30, tf_30, cal_pre, c300_pre, c1k_pre, P["csi300_map"])
    u80 = s4.eval_unified_to_1203(sr_80, tf_80, cal_pre, c300_pre, c1k_pre, P["csi300_map"])

    # Compute Daily EW of the unified candidate pool (all 030 triggered candidates)
    blk30 = vp_mod["pools_by_fee"]["030"]
    all_cands_30 = pd.concat([blk30["pool6"], blk30["ep45"], blk30["fangong"]], ignore_index=True)
    all_cands_30 = all_cands_30[~all_cands_30["is_untrig"].fillna(False).to_numpy(bool)]
    tf_cands_30 = [r for r in _mk_tf("030") if not r.get("is_untrig", False) and str(r["buy_date"])[:10] > "2026-11-11"]
    if tf_cands_30:
        all_cands_30 = pd.concat([all_cands_30[all_cands_30["buy_date"] <= "2026-11-11"], pd.DataFrame(tf_cands_30)], ignore_index=True)

    return {
        "name": name, "u30": u30, "u80": u80, "all_cands_30": all_cands_30,
        "cal_arr": u30["cal_arr"], "dr_30": u30["dr"], "dr_80": u80["dr"],
        "tdf_30": u30["tdf_all"], "tdf_80": u80["tdf_all"],
        "c300": u30["c300_all"], "c1k": u30["c1k_all"],
    }


def eval_s4_dual_epochs(sim_pack: dict[str, Any], m0_pack: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute D15 dual-accounting metrics (Slot + Daily EW, 30bps & 80bps+swap30, ex3, CSI300/1000, monthly, crowding-out)."""
    cal_arr = sim_pack["cal_arr"]
    dr30, dr80 = sim_pack["dr_30"], sim_pack["dr_80"]
    c300, c1k = sim_pack["c300"], sim_pack["c1k"]
    tdf = sim_pack["tdf_30"]
    all_c = sim_pack["all_cands_30"]

    # Build Daily EW daily return series on all triggered candidates
    ew_s = all_c.groupby("buy_date")["net_ret"].mean() if not all_c.empty else pd.Series(dtype=float)
    d2i = {d: i for i, d in enumerate(cal_arr)}
    dr_ew = np.zeros(len(cal_arr), dtype=float)
    for dt_s, v in ew_s.items():
        if str(dt_s)[:10] in d2i:
            dr_ew[d2i[str(dt_s)[:10]]] = float(v)

    def _win_stats(lo: str, hi: str) -> dict[str, Any]:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s_30, s_80 = dr30[m], dr80[m]
        c3, c1 = c300[m], c1k[m]
        nav30, nav80 = float(np.prod(1.0 + s_30)), float(np.prod(1.0 + s_80))
        c3_nav, c1_nav = float(np.prod(1.0 + c3)), float(np.prod(1.0 + c1))
        sub_t = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)].copy() if not tdf.empty else tdf
        rets30 = sub_t["net_ret"].to_numpy(float) if not sub_t.empty else np.array([])
        vs = ev.vec_stats(rets30)
        # 80bps trade mean approximated via geometric ratio on period
        mean80 = round(float(((nav80 ** (1.0 / max(1, len(rets30)))) - 1.0) * 100.0), 2) if len(rets30) else None
        # exact trade-level 80bps if available
        cv = np.cumprod(1.0 + s_30)
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd30 = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0
        cv8 = np.cumprod(1.0 + s_80)
        pk8 = np.maximum.accumulate(np.concatenate([[1.0], cv8]))[1:]
        mdd80 = float(np.max((pk8 - cv8) / np.maximum(pk8, 1e-12)) * 100.0) if len(cv8) else 0.0
        nd = max(1, int(m.sum()))
        cagr30 = (nav30 ** (242.0 / nd) - 1.0) * 100.0 if nav30 > 0 else -100.0
        sd30 = float(np.std(s_30, ddof=1)) if len(s_30) > 1 else 0.0
        sh30 = float(np.mean(s_30) / sd30 * np.sqrt(242.0)) if sd30 > 1e-12 else 0.0
        calmar30 = cagr30 / max(mdd30, 1e-4)

        ew_sub = ew_s[(ew_s.index >= lo) & (ew_s.index <= hi)] if not ew_s.empty else ew_s
        ew_vs = ev.vec_stats(ew_sub.to_numpy(float))
        ew_nav = float(np.prod(1.0 + dr_ew[m]))
        return {
            "slot": {
                **vs, "nav": round(nav30, 4), "nav_80bps": round(nav80, 4), "approx_mean_80": mean80,
                "mdd_pct": round(mdd30, 2), "mdd_80_pct": round(mdd80, 2),
                "sharpe": round(sh30, 3), "calmar": round(calmar30, 2), "cagr_pct": round(cagr30, 2),
                "csi300_nav": round(c3_nav, 4), "csi300_ex_pp": round((nav30 - c3_nav) * 100.0, 2),
                "csi1000_nav": round(c1_nav, 4), "csi1000_ex_pp": round((nav30 - c1_nav) * 100.0, 2),
                "strats": sub_t["strategy"].value_counts().to_dict() if not sub_t.empty else {},
            },
            "daily_ew": {**ew_vs, "nav": round(ew_nav, 4), "csi300_ex_pp": round((ew_nav - c3_nav) * 100.0, 2)},
        }

    # Monthly table
    months = sorted(set(d[:7] for d in cal_arr))
    m_rows = []
    for ym in months:
        mm = np.array([d[:7] == ym for d in cal_arr], dtype=bool)
        mr = float(np.prod(1.0 + dr30[mm]) - 1.0) * 100.0
        mr80 = float(np.prod(1.0 + dr80[mm]) - 1.0) * 100.0
        mc3 = float(np.prod(1.0 + c300[mm]) - 1.0) * 100.0
        cv_m = np.cumprod(1.0 + dr30[mm])
        pk_m = np.maximum.accumulate(np.concatenate([[1.0], cv_m]))[1:]
        mdd_m = float(np.max((pk_m - cv_m) / np.maximum(pk_m, 1e-12)) * 100.0) if len(cv_m) else 0.0
        st_m = tdf[tdf["buy_date"].str[:7] == ym] if not tdf.empty else tdf
        m_rows.append({
            "ym": ym, "n": int(len(st_m)),
            "ret_30_pct": round(mr, 2), "ret_80_pct": round(mr80, 2),
            "csi300_pct": round(mc3, 2), "excess_pp": round(mr - mc3, 2),
            "mdd_pct": round(mdd_m, 2),
            "wr_pct": round(float((st_m["net_ret"] > 0).mean() * 100.0), 1) if len(st_m) else None,
        })

    # Crowding-out audit vs M0_S4_Baseline
    crowd = {}
    if m0_pack is not None:
        t0 = m0_pack["tdf_30"]
        for ep_n, lo, hi in [("DEV_2025", w2.DEV_LO, w2.DEV_HI), ("OOS_2026", w2.OOS_LO, w2.OOS_HI)]:
            a0 = t0[(t0["buy_date"] >= lo) & (t0["buy_date"] <= hi)]
            a1 = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
            m0_map = {str(r.buy_date)[:10]: r for r in a0.itertuples(index=False)}
            m1_map = {str(r.buy_date)[:10]: r for r in a1.itertuples(index=False)}
            empty_fill_rets, same_day_deltas, crowded_out_rets = [], [], []
            for dt_k, r1 in m1_map.items():
                if dt_k not in m0_map:
                    empty_fill_rets.append(float(r1.net_ret) * 100.0)
                else:
                    r0 = m0_map[dt_k]
                    if str(r0.code6) != str(r1.code6) or str(r0.strategy) != str(r1.strategy):
                        same_day_deltas.append((float(r1.net_ret) - float(r0.net_ret)) * 100.0)
            for dt_k, r0 in m0_map.items():
                if dt_k not in m1_map:
                    crowded_out_rets.append(float(r0.net_ret) * 100.0)
            crowd[ep_n] = {
                "empty_fill_n": len(empty_fill_rets),
                "empty_fill_mean_pct": round(float(np.mean(empty_fill_rets)), 2) if empty_fill_rets else 0.0,
                "same_day_swap_n": len(same_day_deltas),
                "same_day_delta_mean_pp": round(float(np.mean(same_day_deltas)), 2) if same_day_deltas else 0.0,
                "crowded_out_m0_n": len(crowded_out_rets),
                "crowded_out_m0_mean_pct": round(float(np.mean(crowded_out_rets)), 2) if crowded_out_rets else 0.0,
            }

    return {
        "name": sim_pack["name"],
        "DEV_2025": _win_stats(w2.DEV_LO, w2.DEV_HI),
        "OOS_2026": _win_stats(w2.OOS_LO, w2.OOS_HI),
        "FULL": _win_stats(w2.DEV_LO, w2.OOS_HI),
        "monthly": m_rows,
        "crowding_audit": crowd,
    }


def run_standalone_amp_tests(cand20: pd.DataFrame, raw12: pd.DataFrame, cal_dates: list[str], c300: np.ndarray) -> dict[str, Any]:
    """Test 20cm & 1to2 standalone quality-preserving continuous amplification (2025 DEV calibrated -> 2026 OOS)."""
    out: dict[str, Any] = {"20cm": [], "1to2": []}

    def _eval_df(tag: str, df_sub: pd.DataFrame, sc_vec: np.ndarray, exit_pfx: str, raw_day_030: pd.Series, raw_day_080: pd.Series) -> dict[str, Any]:
        w = df_sub.copy()
        w["_sc"] = sc_vec
        if exit_pfx != "raw":
            w["exit_date"] = w[f"{exit_pfx}_exit_date"]
            w["exit_hhmm"] = w[f"{exit_pfx}_exit_hhmm"]
            w["ret_030"] = w[f"{exit_pfx}_ret_030"]
            w["ret_080"] = w[f"{exit_pfx}_ret_080"]
            w["mtm_030"] = w[f"{exit_pfx}_mtm_030"]
            w["mtm_080"] = w[f"{exit_pfx}_mtm_080"]
        sl = ev.select_single_slot(w, "_sc", "prev_stk_amt_mkt_bps", ascending=False)
        e30 = ev.eval_dual_epochs(w, sl, raw_day_030, cal_dates, c300, "ret_030", "mtm_030")
        e80 = ev.eval_dual_epochs(w, sl, raw_day_080, cal_dates, c300, "ret_080", "mtm_080")
        d25, o26 = e30["slot"]["DEV_2025"], e30["slot"]["OOS_2026"]
        o80, ew26 = e80["slot"]["OOS_2026"], e30["daily_ew"]["OOS_2026"]
        row = {
            "variant": tag, "sig_n": int(len(w)),
            "dev_n": d25["n"], "dev_wr": d25["wr_pct"], "dev_mean": d25["mean_pct"], "dev_nav": d25["nav"], "dev_mdd": d25["mdd_pct"],
            "oos_n": o26["n"], "oos_wr": o26["wr_pct"], "oos_mean": o26["mean_pct"], "oos_ex3": o26["ex3_pct"],
            "oos_80": o80["mean_pct"], "oos_nav": o26["nav"], "oos_mdd": o26["mdd_pct"], "oos_ew_sel": ew26["sel_alpha_pp"],
        }
        print(f"  [SA] {tag:34s} | DEV n={d25['n']:2d} wr={d25['wr_pct']}% m={d25['mean_pct']}% nav={d25['nav']}x | OOS n={o26['n']:2d} wr={o26['wr_pct']}% m={o26['mean_pct']}% (80b={o80['mean_pct']}%, ex3={o26['ex3_pct']}%) nav={o26['nav']}x mdd={o26['mdd_pct']}%", flush=True)
        return row

    raw20_s30 = cand20.groupby("dt")["simp_ret_030"].mean()
    raw20_s80 = cand20.groupby("dt")["simp_ret_080"].mean()
    raw20_v30 = cand20.groupby("dt")["s4_ret_030"].mean()
    raw20_v80 = cand20.groupby("dt")["s4_ret_080"].mean()

    # 1) Legacy KPL Solid_Accepted 20cm low-open
    m_kpl_hard = (
        cand20["pwl_elig_a"].to_numpy(bool) & (cand20["open_ret"].between(-0.10, -0.03)).to_numpy(bool)
        & (cand20["kpl_solid_ewma_7d"].fillna(0) >= 80.0).to_numpy(bool)
        & (cand20["kpl_ind_money_confirm_5d"].fillna(0) > 0.0).to_numpy(bool)
        & (cand20["kpl_flaky_ratio_5d"].fillna(0.5) <= 0.45).to_numpy(bool)
        & (~cand20["kpl_spiral_break_flag"].fillna(False).to_numpy(bool))
    )
    sc_kpl = (0.5 * np.clip(cand20["kpl_solid_ewma_7d"].fillna(0) / 100.0, 0, 3) + 10.0 * np.clip(cand20["kpl_ind_money_confirm_5d"].fillna(0), -0.05, 0.05) - 0.8 * cand20["kpl_flaky_ratio_5d"].fillna(0.5)).to_numpy(float)
    out["20cm"].append(_eval_df("20cm_KPL_Hard_Deep_Simple2", cand20[m_kpl_hard], sc_kpl[m_kpl_hard], "simp", raw20_s30, raw20_s80))
    out["20cm"].append(_eval_df("20cm_KPL_Hard_Deep_S4Tree", cand20[m_kpl_hard], sc_kpl[m_kpl_hard], "s4", raw20_v30, raw20_v80))

    # 2) PWL Branch A & Unified A+B
    ma = cand20["pwl_hit_a"].to_numpy(bool)
    mu = cand20["pwl_hit_u"].to_numpy(bool)
    out["20cm"].append(_eval_df("20cm_PWL_BranchA_Simple2", cand20[ma], cand20.loc[ma, "pwl_raw_a"].to_numpy(float), "simp", raw20_s30, raw20_s80))
    out["20cm"].append(_eval_df("20cm_PWL_UnifiedAB_Simple2", cand20[mu], cand20.loc[mu, "pwl_sc_rank"].to_numpy(float), "simp", raw20_s30, raw20_s80))
    out["20cm"].append(_eval_df("20cm_PWL_UnifiedAB_S4Tree", cand20[mu], cand20.loc[mu, "pwl_sc_rank"].to_numpy(float), "s4", raw20_v30, raw20_v80))

    # 3) Continuous Amplified KPL + PWL (target ~45-70/yr via DEV quantile!)
    sc_c0 = score_20cm_continuous(cand20, use_kpl=True, use_a2=False)
    sc_ca2 = score_20cm_continuous(cand20, use_kpl=True, use_a2=True)
    sc_cad = score_20cm_continuous(cand20, use_kpl=True, use_a2=True, adapt_col="adapt_ev_10d", adapt_wt=0.6)
    dev_m20 = (cand20["dt"] <= w2.DEV_HI).to_numpy(bool)
    for lbl, vec in [("Cont_KPL_PWL", sc_c0), ("Cont_KPL_PWL_A2", sc_ca2), ("Cont_KPL_PWL_A2_Ad2w", sc_cad)]:
        # Calibrate strictly on 2025 DEV for ~45-65 slot trades/yr (q=0.990 ~65/yr, q=0.994 ~45/yr)
        for q_tag, q_val in [("Amp65", 0.990), ("Amp45", 0.994)]:
            thr_dev = float(np.quantile(vec[dev_m20], q_val))
            mk = vec >= thr_dev
            out["20cm"].append(_eval_df(f"20cm_{lbl}_{q_tag}_Simple2", cand20[mk], vec[mk], "simp", raw20_s30, raw20_s80))
            out["20cm"].append(_eval_df(f"20cm_{lbl}_{q_tag}_S4Tree", cand20[mk], vec[mk], "s4", raw20_v30, raw20_v80))

    # Also test Branch-A-focused continuous KPL+PWL amplification (only prev_streak==1 20cm, ~45-60 trades/yr)
    m_el_a = cand20["pwl_elig_a"].to_numpy(bool)
    dev_m20_a = dev_m20 & m_el_a
    for q_tag, q_val in [("EligA_Amp60", 0.920), ("EligA_Amp45", 0.945)]:
        thr_a = float(np.quantile(sc_ca2[dev_m20_a], q_val))
        mk_a = m_el_a & (sc_ca2 >= thr_a)
        out["20cm"].append(_eval_df(f"20cm_KPL_PWL_A2_{q_tag}_Simp", cand20[mk_a], sc_ca2[mk_a], "simp", raw20_s30, raw20_s80))
        out["20cm"].append(_eval_df(f"20cm_KPL_PWL_A2_{q_tag}_Tree", cand20[mk_a], sc_ca2[mk_a], "s4", raw20_v30, raw20_v80))

    # 4) 1to2 Continuous Amplification
    r12_30 = raw12.groupby("dt")["ret_030"].mean()
    r12_80 = raw12.groupby("dt")["ret_080"].mean()
    sc12_st = score_1to2_continuous(raw12, use_kpl=True, use_a2=False)
    sc12_a2 = score_1to2_continuous(raw12, use_kpl=True, use_a2=True)
    sc12_ad2 = score_1to2_continuous(raw12, use_kpl=True, use_a2=True, adapt_col="adapt_ev_10d", adapt_wt=0.8)
    sc12_ad4 = score_1to2_continuous(raw12, use_kpl=True, use_a2=True, adapt_col="adapt_ev_20d", adapt_wt=0.8)
    dev_m12 = (raw12["dt"] <= w2.DEV_HI).to_numpy(bool)
    for lbl, vec in [("1to2_Cont_Static", sc12_st), ("1to2_Cont_PlusA2", sc12_a2), ("1to2_Cont_Ad2w", sc12_ad2), ("1to2_Cont_Ad4w", sc12_ad4)]:
        thr12 = float(np.quantile(vec[dev_m12], 0.980))
        mk12 = vec >= thr12
        out["1to2"].append(_eval_df(lbl, raw12[mk12], vec[mk12], "raw", r12_30, r12_80))
    return out


def build_bps_lookup(ra_full: dict[str, Any], cand20: pd.DataFrame, raw12: pd.DataFrame, raw23: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Build (buy_date, code6) -> prev_stk_amt_mkt_bps lookup for zero-code6 tie-breaking across all S4 strategies."""
    lu: dict[tuple[str, str], float] = {}
    for df in (raw12, raw23, cand20):
        for dt_s, c6, v in zip(df["dt"], df["c6"], df["prev_stk_amt_mkt_bps"].fillna(0.0)):
            lu[(str(dt_s)[:10], str(c6).zfill(6))] = float(v)
    # Also supplement from market_panel_pit if any high/3to4/4to5 stock isn't in those 3
    mp_pq = w2.W1_MKT_PQ
    need_c = set()
    blk = ra_full["vp_v232"]["pools_by_fee"]["030"]
    for d in (blk["pool6"], blk["ep45"]):
        for dt_s, c6 in zip(d["buy_date"], d["code6"]):
            k = (str(dt_s)[:10], str(c6).zfill(6))
            if k not in lu:
                need_c.add(k[1])
    if need_c:
        mp = pd.read_parquet(mp_pq, columns=["dt", "c6", "stk_amt_mkt_bps"], filters=[("dt", ">=", "2025-02-01"), ("c6", "in", sorted(need_c))])
        mp = mp.sort_values(["c6", "dt"]).copy()
        mp["prev_bps"] = mp.groupby("c6")["stk_amt_mkt_bps"].shift(1).fillna(0.0)
        for dt_s, c6, v in zip(mp["dt"], mp["c6"], mp["prev_bps"]):
            lu.setdefault((str(dt_s)[:10], str(c6).zfill(6)), float(v))
    return lu


def main() -> None:
    t0 = time.time()
    print("[Step2] Loading prepared Wave 2 data & S4 assets...", flush=True)
    with open(w2.CACHE_DIR / "w2_prepared_data.pkl", "rb") as f:
        prep = pickle.load(f)
    with open(w2.REBUILD_FULL_PKL, "rb") as f:
        ra_full = pickle.load(f)
    with open(w2.TRIB_PRE_PKL, "rb") as f:
        P = pickle.load(f)
    audit_tf = json.loads(w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_base_030 = s4.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_base_080 = s4.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0080)

    cand20, raw12, raw23 = prep["cand_20cm"], prep["raw_1to2"], prep["raw_2to3"]
    cal_dates, c300 = prep["cal_dates"], prep["c300_ret"]
    bps_lu = build_bps_lookup(ra_full, cand20, raw12, raw23)

    print("\n=== [Part A] Standalone Quality-Preserving Amplification (20cm & 1to2) ===", flush=True)
    sa_res = run_standalone_amp_tests(cand20, raw12, cal_dates, c300)

    # Prepare S4 component pools calibrated ONLY on 2025 DEV
    dev_m20 = (cand20["dt"] <= w2.DEV_HI).to_numpy(bool)
    dev_m12 = (raw12["dt"] <= w2.DEV_HI).to_numpy(bool)

    # 20cm candidates
    c20_pwl_a = cand20[cand20["pwl_hit_a"]].copy()
    c20_pwl_ab = cand20[cand20["pwl_hit_u"]].copy()
    m_kpl_h = (
        cand20["pwl_elig_a"].to_numpy(bool) & cand20["open_ret"].between(-0.10, -0.03).to_numpy(bool)
        & (cand20["kpl_solid_ewma_7d"].fillna(0) >= 80.0).to_numpy(bool)
        & (cand20["kpl_ind_money_confirm_5d"].fillna(0) > 0.0).to_numpy(bool)
        & (cand20["kpl_flaky_ratio_5d"].fillna(0.5) <= 0.45).to_numpy(bool)
        & (~cand20["kpl_spiral_break_flag"].fillna(False).to_numpy(bool))
    )
    cand20["sc_kpl_h"] = (0.5 * np.clip(cand20["kpl_solid_ewma_7d"].fillna(0) / 100.0, 0, 3) + 10.0 * np.clip(cand20["kpl_ind_money_confirm_5d"].fillna(0), -0.05, 0.05) - 0.8 * cand20["kpl_flaky_ratio_5d"].fillna(0.5)).to_numpy(float)
    c20_kpl_hard = cand20[m_kpl_h].copy()

    cand20["sc_cont_a2"] = score_20cm_continuous(cand20, use_kpl=True, use_a2=True)
    cand20["sc_cont_ad2w"] = score_20cm_continuous(cand20, use_kpl=True, use_a2=True, adapt_col="adapt_ev_10d", adapt_wt=0.6)
    cand20["sc_cont_ad4w"] = score_20cm_continuous(cand20, use_kpl=True, use_a2=True, adapt_col="adapt_ev_20d", adapt_wt=0.6)
    cand20["sc_cont_adbl"] = 0.5 * (cand20["sc_cont_ad2w"] + cand20["sc_cont_ad4w"])
    # Calibrate on 2025 DEV to ~50-60 trades/yr (q=0.993 on cand20)
    thr20_60 = float(np.quantile(cand20.loc[dev_m20, "sc_cont_a2"], 0.993))
    c20_cont_top = cand20[cand20["sc_cont_a2"] >= thr20_60].copy()

    # 1to2 continuous fill-in candidates (calibrated on 2025 DEV, top ~2% = ~45-55 slot trades/yr)
    raw12["sc12_cont"] = score_1to2_continuous(raw12, use_kpl=True, use_a2=True)
    raw12["sc12_ad2w"] = score_1to2_continuous(raw12, use_kpl=True, use_a2=True, adapt_col="adapt_ev_10d", adapt_wt=0.8)
    raw12["sc12_ad4w"] = score_1to2_continuous(raw12, use_kpl=True, use_a2=True, adapt_col="adapt_ev_20d", adapt_wt=0.8)
    raw12["sc12_adbl"] = 0.5 * (raw12["sc12_ad2w"] + raw12["sc12_ad4w"])
    thr12_top = float(np.quantile(raw12.loc[dev_m12, "sc12_cont"], 0.980))
    c12_cont_top = raw12[raw12["sc12_cont"] >= thr12_top].copy()

    # Build pool dicts for S4
    p20_pwla_s = convert_df_to_s4_pool(c20_pwl_a, "20cm", "20cm_S(>=82)", "pwl_raw_a", "simp")
    p20_pwlab_s = convert_df_to_s4_pool(c20_pwl_ab, "20cm", "20cm_S(>=82)", "pwl_sc_rank", "simp")
    p20_pwlab_v = convert_df_to_s4_pool(c20_pwl_ab, "20cm", "20cm_S(>=82)", "pwl_sc_rank", "s4")
    p20_kplh_s = convert_df_to_s4_pool(c20_kpl_hard, "20cm", "20cm_S(>=82)", "sc_kpl_h", "simp")
    p20_cont_s = convert_df_to_s4_pool(c20_cont_top, "20cm", "20cm_S(>=82)", "sc_cont_a2", "simp")
    p20_cont_v = convert_df_to_s4_pool(c20_cont_top, "20cm", "20cm_S(>=82)", "sc_cont_a2", "s4")
    p20_tail_s = convert_df_to_s4_pool(c20_cont_top, "20cm_tail", "20cm_tail", "sc_cont_a2", "simp")
    p20_tail_v = convert_df_to_s4_pool(c20_cont_top, "20cm_tail", "20cm_tail", "sc_cont_a2", "s4")
    p12_tail = convert_df_to_s4_pool(c12_cont_top, "1to2_tail", "1to2_tail", "sc12_cont", "raw")

    # Adaptive 20cm & 1to2 pools (both Replace and TailFill)
    p20_ad2 = convert_df_to_s4_pool(cand20[cand20["sc_cont_ad2w"] >= thr20_60], "20cm", "20cm_S(>=82)", "sc_cont_ad2w", "s4")
    p20_ad4 = convert_df_to_s4_pool(cand20[cand20["sc_cont_ad4w"] >= thr20_60], "20cm", "20cm_S(>=82)", "sc_cont_ad4w", "s4")
    p20_adbl = convert_df_to_s4_pool(cand20[cand20["sc_cont_adbl"] >= thr20_60], "20cm", "20cm_S(>=82)", "sc_cont_adbl", "s4")
    p20_ad2_tail = convert_df_to_s4_pool(cand20[cand20["sc_cont_ad2w"] >= thr20_60], "20cm_tail", "20cm_tail", "sc_cont_ad2w", "s4")
    p12_ad2 = convert_df_to_s4_pool(raw12[raw12["sc12_ad2w"] >= thr12_top], "1to2_tail", "1to2_tail", "sc12_ad2w", "raw")
    p12_ad4 = convert_df_to_s4_pool(raw12[raw12["sc12_ad4w"] >= thr12_top], "1to2_tail", "1to2_tail", "sc12_ad4w", "raw")
    p12_adbl = convert_df_to_s4_pool(raw12[raw12["sc12_adbl"] >= thr12_top], "1to2_tail", "1to2_tail", "sc12_adbl", "raw")

    # M3b soft-rerank within active S4 1to2/2to3 (re-rank same-day collisions by ZSXQ/KPL/20d-silent continuous penalty)
    # Attach ZSXQ soft bonus onto active 1to2 and silent-board penalty onto active 2to3
    blk30_orig = ra_full["vp_v232"]["pools_by_fee"]["030"]["pool6"]
    z12_map = dict(zip(zip(raw12["dt"], raw12["c6"]), raw12["sc12_cont"]))
    sil23_map = dict(zip(zip(raw23["dt"], raw23["c6"]), w2.pwl(raw23["f4_01_days_since_last_pos"].fillna(20).to_numpy(float), [0, 5, 15, 20], [1.5, 0.5, -1.5, -4.0])))

    def _make_soft_ov(st_k: str, s_map: dict[tuple[str, str], float], mult: float) -> tuple[dict[str, pd.DataFrame], dict[str, list[dict[str, Any]]]]:
        pre_d, tf_d = {}, {"030": [], "080": []}
        for fm in ("030", "080"):
            p6 = ra_full["vp_v232"]["pools_by_fee"][fm]["pool6"]
            sub = p6[(p6["buy_date"] >= w2.DEV_LO) & (p6["strategy"] == st_k)].copy()
            sub["tie_amt_bps"] = [bps_lu.get((str(bd)[:10], str(c6).zfill(6)), 0.0) for bd, c6 in zip(sub["buy_date"], sub["code6"])]
            sub["score"] = [float(sc) + mult * s_map.get((str(bd)[:10], str(c6).zfill(6)), 0.0) for bd, c6, sc in zip(sub["buy_date"], sub["code6"], sub["score"])]
            pre_d[fm] = sub
            tb = tf_base_030 if fm == "030" else tf_base_080
            for r in tb.get(st_k, []):
                rc = dict(r)
                rc["tie_amt_bps"] = bps_lu.get((str(rc["buy_date"])[:10], str(rc["code6"]).zfill(6)), 0.0)
                rc["score"] = float(rc["score"]) + mult * s_map.get((str(rc["buy_date"])[:10], str(rc["code6"]).zfill(6)), 0.0)
                tf_d[fm].append(rc)
        return pre_d, tf_d

    ov12_soft = _make_soft_ov("1to2", z12_map, 0.5)
    ov23_soft = _make_soft_ov("2to3", sil23_map, 1.0)

    # Additional targeted surgical tests: EligA_Amp45_Tree replacing 20cm, KPLHard TailFill, 1to2_Ad4w TailFill
    m_el_a = cand20["pwl_elig_a"].to_numpy(bool)
    thr_ela_45 = float(np.quantile(cand20.loc[dev_m20 & m_el_a, "sc_cont_a2"], 0.945))
    c20_ela_45 = cand20[m_el_a & (cand20["sc_cont_a2"] >= thr_ela_45)].copy()
    p20_ela_v = convert_df_to_s4_pool(c20_ela_45, "20cm", "20cm_S(>=82)", "sc_cont_a2", "s4")
    p20_kplh_tail = convert_df_to_s4_pool(c20_kpl_hard, "20cm_tail", "20cm_tail", "sc_kpl_h", "s4")
    thr12_ad4 = float(np.quantile(raw12.loc[dev_m12, "sc12_ad4w"], 0.980))
    p12_ad4_tail = convert_df_to_s4_pool(raw12[raw12["sc12_ad4w"] >= thr12_ad4], "1to2_tail", "1to2_tail", "sc12_ad4w", "raw")

    print("\n=== [Part B] S4 Merged Single-Slot Showdown (2025 DEV -> 2026 BLIND OOS) ===", flush=True)
    models_spec = [
        ("M0_S4_Baseline", None, None, False),
        ("M0_S4_ZeroCode6", None, None, True),
        ("M1a_S4_20cmPWL_A", {"20cm": p20_pwla_s}, None, True),
        ("M1b_S4_20cmPWL_AB", {"20cm": p20_pwlab_s}, None, True),
        ("M1c_S4_20cmPWL_AB_Tree", {"20cm": p20_pwlab_v}, None, True),
        ("M2a_S4_20cmKPL_Hard", {"20cm": p20_kplh_s}, None, True),
        ("M2b_S4_20cmCont_Simp", {"20cm": p20_cont_s}, None, True),
        ("M2c_S4_20cmCont_Tree", {"20cm": p20_cont_v}, None, True),
        ("M2d_S4_20cmCont_TailFill", None, {"20cm_tail": p20_tail_v}, True),
        ("M2e_S4_20cm_EligA_Tree", {"20cm": p20_ela_v}, None, True),
        ("M2f_S4_20cm_KPLH_TailFill", None, {"20cm_tail": p20_kplh_tail}, True),
        ("M3a_S4_LowBoard_TailFill", {"2to3": ov23_soft}, {"1to2_tail": p12_tail}, True),
        ("M3b_S4_LowBoard_SoftRank", {"1to2": ov12_soft, "2to3": ov23_soft}, None, True),
        ("M3c_S4_1to2Ad4w_TailFill", {"2to3": ov23_soft}, {"1to2_tail": p12_ad4_tail}, True),
        ("M4a_S4_Adaptive_2w", {"20cm": p20_ad2, "2to3": ov23_soft}, {"1to2_tail": p12_ad2}, True),
        ("M4b_S4_Adaptive_4w", {"20cm": p20_ad4, "2to3": ov23_soft}, {"1to2_tail": p12_ad4}, True),
        ("M4c_S4_Adaptive_Blend", {"20cm": p20_adbl, "2to3": ov23_soft}, {"1to2_tail": p12_adbl}, True),
        ("M4d_S4_Ad2w_TailFill", {"2to3": ov23_soft}, {"20cm_tail": p20_ad2_tail, "1to2_tail": p12_ad2}, True),
    ]

    sim_packs: dict[str, Any] = {}
    eval_res: dict[str, Any] = {}
    m0_pack = None
    for mname, ov_p, tl_p, zc6 in models_spec:
        sp = run_s4_merged_sim(mname, ra_full, P, tf_base_030, tf_base_080, bps_lu, ov_pools=ov_p, tail_pools=tl_p, use_zero_code6=zc6)
        if mname == "M0_S4_Baseline":
            m0_pack = sp
        ev_m = eval_s4_dual_epochs(sp, m0_pack if mname != "M0_S4_Baseline" else None)
        sim_packs[mname] = sp
        eval_res[mname] = ev_m
        d25, o26 = ev_m["DEV_2025"]["slot"], ev_m["OOS_2026"]["slot"]
        cr26 = ev_m["crowding_audit"].get("OOS_2026", {})
        print(
            f"  {mname:26s} | DEV: n={d25['n']:2d} wr={d25['wr_pct']}% m={d25['mean_pct']}% nav={d25['nav']:7.2f}x mdd={d25['mdd_pct']:5.2f}% cal={d25['calmar']:6.1f}"
            f" | OOS: n={o26['n']:2d} wr={o26['wr_pct']}% m={o26['mean_pct']}% (ex3={o26['ex3_pct']}%) nav={o26['nav']:7.2f}x (80b={o26['nav_80bps']:7.2f}x) mdd={o26['mdd_pct']:5.2f}% cal={o26['calmar']:6.1f}"
            + (f" | fill={cr26.get('empty_fill_n',0)}({cr26.get('empty_fill_mean_pct',0):+.1f}%) swap={cr26.get('same_day_swap_n',0)}({cr26.get('same_day_delta_mean_pp',0):+.1f}pp) crd_out={cr26.get('crowded_out_m0_n',0)}({cr26.get('crowded_out_m0_mean_pct',0):+.1f}%)" if cr26 else ""),
            flush=True,
        )

    # Strictly pick M5_S4_Best_Bundle ONLY using 2025 DEV (NAV & Calmar beating M0_S4_Baseline!)
    m0_dev_nav = eval_res["M0_S4_Baseline"]["DEV_2025"]["slot"]["nav"]
    m0_dev_cal = eval_res["M0_S4_Baseline"]["DEV_2025"]["slot"]["calmar"]
    best_dev_name = max(
        [k for k in eval_res if k != "M0_S4_Baseline"],
        key=lambda k: (eval_res[k]["DEV_2025"]["slot"]["nav"] / m0_dev_nav) * 0.5 + (eval_res[k]["DEV_2025"]["slot"]["calmar"] / max(1.0, m0_dev_cal)) * 0.5,
    )
    print(f"\n[M5 Selection STRICTLY from 2025 DEV] Best candidate = {best_dev_name} (DEV NAV={eval_res[best_dev_name]['DEV_2025']['slot']['nav']}x vs M0={m0_dev_nav}x)", flush=True)

    # Save step2 cache
    with open(w2.CACHE_DIR / "step2_results.pkl", "wb") as f:
        pickle.dump({"standalone": sa_res, "eval_res": eval_res, "sim_packs": sim_packs, "best_dev_name": best_dev_name, "thr20_60": thr20_60, "thr12_top": thr12_top}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step2] DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

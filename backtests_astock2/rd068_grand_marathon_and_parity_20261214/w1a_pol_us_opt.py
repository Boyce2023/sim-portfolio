#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w1a_pol_us_opt.py — RD068 Wave 1A: POL + US + L6_POL_PURE + POL_MKT_REACTION_GUARD."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD068_DIR = ROOT / "sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
L51_DIR = ROOT / "sim-portfolio/l51_factor_lab"
RD062_DIR = ROOT / "sim-portfolio/backtests_astock2/rd062_mainline_master_l52_20261214"
RD067_DIR = ROOT / "sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214"

for _p in (str(RD068_DIR), str(L50_DIR), str(L51_DIR), str(RD062_DIR), str(RD067_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import w0_mother_panel_audit as w0  # noqa: E402
import w1a_pol_us_lib as w1lib  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402

FORBIDDEN_SUBSTRS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")
TABLE2_FWD7 = ("fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d", "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d")


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_stage_a_l6_pol_pure(px: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build L6_POL_PURE on FULL=2021-01-04..2026-12-08, verify 2024-12-31 zero drift, keep compact pit slice."""
    inst02 = _load_mod("inst02_w1a", RD067_DIR / "02_l6_inst_engine.py")
    syn04 = _load_mod("syn04_w1a", RD067_DIR / "04_l60_synthesizer.py")
    df_pit, _, mkt_ctx = inst02.load_all_pit_data(w1lib.FULL_HI)
    pol_full, _, _ = syn04.build_l6_pol_pure_candidates(w1lib.FULL_HI, df_pit, px, mkt_ctx)
    pol_tr, _, _ = syn04.build_l6_pol_pure_candidates(w1lib.IS_HI)
    f_sub = pol_full[pol_full["sig_date"] <= w1lib.IS_HI].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    t_sub = pol_tr.sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(f_sub) == len(t_sub), f"L6_POL_PURE trunc24 row mismatch: {len(f_sub)} vs {len(t_sub)}"
    sc_diff = float(np.max(np.abs(f_sub["score"].to_numpy(np.float64) - t_sub["score"].to_numpy(np.float64)))) if len(f_sub) else 0.0
    assert sc_diff == 0.0 and int((f_sub["code6"].astype(str) != t_sub["code6"].astype(str)).sum()) == 0

    # Keep slim slice for Joint50 without holding 7M rows
    m_slim = (df_pit["ew_dd20"].fillna(0) <= -0.05) & (df_pit["ret_20d"].fillna(0) <= -0.06) & (df_pit["pos60"].fillna(1) <= 0.70) & (df_pit["ret"].fillna(0) >= 0.025)
    df_pit_slim = df_pit.loc[m_slim].copy().reset_index(drop=True)
    del df_pit, pol_tr, f_sub, t_sub
    gc.collect()
    trunc_info = {"pass": True, "rows_2024": int((pol_full["sig_date"] <= w1lib.IS_HI).sum()), "max_diff": sc_diff}
    print(f"[STAGE A] L6_POL_PURE rows={len(pol_full)} ({pol_full['sig_date'].nunique()}d) trunc24={trunc_info}", flush=True)
    return pol_full, df_pit_slim, trunc_info


def run_stage_b_load_mother(px: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load master+sanity mother panel, hydrate sanity L4.8, verify compliance & 2024-12-31 zero drift."""
    df_m = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_s = pd.read_parquet(L50_DIR / "l50_sanity_20261208.parquet")
    assert not [c for c in df_m.columns if any(k in c.lower() for k in FORBIDDEN_SUBSTRS)], "Forbidden fin/val col"
    assert not [c for c in df_m.columns if c in TABLE2_FWD7], "Table 2 fwd_* leak"
    df_s_hyd = w0.hydrate_sanity_l48(df_s, px, w1lib.FULL_HI)
    df_all = pd.concat([df_m, df_s_hyd], ignore_index=True).sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_m, df_s, df_s_hyd
    gc.collect()
    assert int(df_all["code6"].astype(str).map(w0._is_bj).sum()) == 0, "BJ stock leak"

    bun_full = w0.compute_l53_bundle(df_all, px, w1lib.FULL_HI)
    bun_trunc = w0.compute_l53_bundle(df_all, px, w1lib.IS_HI)
    m24 = bun_full["df"]["date"].astype(str).str[:10].to_numpy() <= w1lib.IS_HI
    d52 = float(np.max(np.abs(np.where(bun_full["sc52"][m24] > -1e8, bun_full["sc52"][m24], 0.0) - np.where(bun_trunc["sc52"] > -1e8, bun_trunc["sc52"], 0.0))))
    d53 = float(np.max(np.abs(np.where(bun_full["sc53"][m24] > -1e8, bun_full["sc53"][m24], 0.0) - np.where(bun_trunc["sc53"] > -1e8, bun_trunc["sc53"], 0.0))))
    d53h = float(np.max(np.abs(np.where(bun_full["sc53_pol_hyb"][m24] > -1e8, bun_full["sc53_pol_hyb"][m24], 0.0) - np.where(bun_trunc["sc53_pol_hyb"] > -1e8, bun_trunc["sc53_pol_hyb"], 0.0))))
    br_eq = bool(np.array_equal(bun_full["b52"]["br"][m24], bun_trunc["b52"]["br"]))
    assert max(d52, d53, d53h) == 0.0 and br_eq, f"L5.3 trunc24 drift: {d52}, {d53}, {d53h}, {br_eq}"
    del df_all, bun_trunc
    gc.collect()
    trunc_info = {"pass": True, "rows_2024": int(m24.sum()), "d52": d52, "d53": d53, "d53h": d53h, "br_eq": br_eq}
    print(f"[STAGE B] Mother rows={len(bun_full['df'])} trunc24={trunc_info}", flush=True)
    return bun_full, trunc_info


def _eval_and_log(
    res_list: list[dict[str, Any]], df: pd.DataFrame, sc: np.ndarray,
    hd: np.ndarray, tr: np.ndarray, tie: np.ndarray, veto: np.ndarray | None,
    px: dict[str, Any], label: str, group: str,
    sweet_lo: float = -2.0, sweet_hi: float = 4.5, thr: float = 95.0,
    exit_cfg: dict[str, Any] | None = None, avm20_mat: np.ndarray | None = None,
    excl_924: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, dict[int, Any]]:
    row, tdf, tr80 = w1lib.evaluate_unified_from_arrays(
        df, sc, hd, tr, tie, veto, px, label, group,
        sweet_lo=sweet_lo, sweet_hi=sweet_hi, thr=thr,
        end_date=w1lib.FULL_HI, exit_cfg=exit_cfg, avm20_mat=avm20_mat, excl_924=excl_924,
    )
    res_list.append(row)
    print(
        f"  [{group:12s}] {label:30s} | n={row['nDays']:3d} "
        f"DEV(EW={row.get('DEV25_EW80_mult',1):.2f}x 1S={row.get('DEV25_1S80_mult',1):.2f}x) "
        f"O26(EW={row.get('OOS26_EW80_mult',1):.2f}x 1S={row.get('OOS26_1S80_mult',1):.2f}x) "
        f"H2({row.get('26H2_exJul_EW80_mult',1):.2f}x) "
        f"FULL(EW80={row.get('FULL_EW80_mult',1):.2f}x Ex3={row.get('FULL_EW80_Ex3',1):.2f}x "
        f"2S80={row.get('FULL_2S80_mult',1):.2f}x 1S80={row.get('FULL_1S80_mult',1):.2f}x)",
        flush=True,
    )
    return row, tdf, tr80


def run_stage_c_and_d_pol(
    bun: dict[str, Any], px: dict[str, Any], avm20_mat: np.ndarray, res_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Baseline decomposition + L5.3 POL entry cleaning & POL_MKT_REACTION_GUARD."""
    df = bun["df"]
    b52 = bun["b52"]
    br = b52["br"]
    hd, tr, tie, veto = b52["hd"], b52["tr"], b52["tie"], b52["veto"]
    sc53 = bun["sc53"]
    sc53h = bun["sc53_pol_hyb"]

    print("\n=== STAGE C: BASELINE & BRANCH DECOMPOSITION ===", flush=True)
    _eval_and_log(res_list, df, sc53, hd, tr, tie, veto, px, "L53_BASE", "BASELINE", avm20_mat=avm20_mat)
    _, tdf_hyb, _ = _eval_and_log(res_list, df, sc53h, hd, tr, tie, veto, px, "L53_POL_HYB", "BASELINE", avm20_mat=avm20_mat)
    _eval_and_log(res_list, df, sc53h, hd, tr, tie, veto, px, "L53_POL_HYB_INCL924", "BASELINE_924", avm20_mat=avm20_mat, excl_924=False)

    sc_pol_only = np.where(br == "POL", sc53h, -1e9)
    sc_us_only = np.where(br == "US", sc53h, -1e9)
    sc_sg_only = np.where(br == "SG", sc53h, -1e9)
    sc_pb_only = np.where(br == "PB", sc53h, -1e9)
    _, tdf_pol, _ = _eval_and_log(res_list, df, sc_pol_only, hd, tr, tie, veto, px, "L53_POL_ONLY", "BRANCH", avm20_mat=avm20_mat)
    _, tdf_us, _ = _eval_and_log(res_list, df, sc_us_only, hd, tr, tie, veto, px, "L53_US_ONLY", "BRANCH", avm20_mat=avm20_mat)
    _eval_and_log(res_list, df, sc_sg_only, hd, tr, tie, veto, px, "L53_SG_ONLY", "BRANCH", avm20_mat=avm20_mat)
    _eval_and_log(res_list, df, sc_pb_only, hd, tr, tie, veto, px, "L53_PB_ONLY", "BRANCH", avm20_mat=avm20_mat)

    print("\n=== STAGE D: POL ENTRY CLEANING & POL_MKT_REACTION_GUARD ===", flush=True)
    c3 = px["c300_c"]
    c3_r1 = np.zeros_like(c3)
    c3_r1[1:] = c3[1:] / np.maximum(c3[:-1], 1e-9) - 1.0
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    c3_r1_row = c3_r1[sig_ti]
    mkt_up = df["mkt_up_ratio"].to_numpy(np.float64)
    mkt_amt_r = df["mkt_amt_ratio"].to_numpy(np.float64)
    mshk = df["pol_macro_shock"].to_numpy(np.float64)
    pos60 = df["pos60"].to_numpy(np.float64)
    is_pol_pass = (br == "POL") & (sc53h >= 95.0)
    ent_ti = sig_ti + 1

    # 1) POL Entry Cleaning
    # a) Drop T4 completely
    sc_t4_drop = np.where(is_pol_pass & bun["is_t4"], -1e9, sc53h)
    # b) MSHK cap in sc_pol (remove excess mshk score above 1.3 or 1.8)
    mshk_orig_pt = np.interp(mshk, [0.2, 0.5, 1.0, 1.8], [10.0, 22.0, 34.0, 42.0])
    mshk_cap13_pt = np.interp(np.minimum(mshk, 1.3), [0.2, 0.5, 1.0, 1.8], [10.0, 22.0, 34.0, 42.0])
    sc_mshk_cap13 = np.where(is_pol_pass, sc53h - (mshk_orig_pt - mshk_cap13_pt), sc53h)
    # c) POL min_n >= 3
    m_pol_buy = is_pol_pass & (df["buyable_t1o"].to_numpy(np.int8) == 1) & df["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy()
    dc3 = df.loc[m_pol_buy, "date"].value_counts()
    d_ge3 = set(dc3[dc3 >= 3].index.astype(str))
    sc_n3 = np.where(is_pol_pass & (~df["date"].astype(str).isin(d_ge3).to_numpy()), -1e9, sc53h)
    # d) pos60 <= 0.45
    sc_pos45 = np.where(is_pol_pass & (pos60 > 0.45), -1e9, sc53h)

    for nm, sc_v in [
        ("POL_CLN_T4_DROP", sc_t4_drop),
        ("POL_CLN_MSHK_CAP13", sc_mshk_cap13),
        ("POL_CLN_N_GE3", sc_n3),
        ("POL_CLN_POS45", sc_pos45),
    ]:
        _eval_and_log(res_list, df, np.where(br == "POL", sc_v, -1e9), hd, tr, tie, veto, px, f"{nm}_POLONLY", "POL_CLEAN", avm20_mat=avm20_mat)
        _eval_and_log(res_list, df, sc_v, hd, tr, tie, veto, px, f"{nm}_L53", "POL_CLEAN", avm20_mat=avm20_mat)

    # 2) POL_MKT_REACTION_GUARD (veto & soft penalty)
    orig_pol_top1_ets = set(tdf_pol["et"].to_numpy(np.int32).tolist()) if not tdf_pol.empty else set()
    guard_conds: list[tuple[str, np.ndarray]] = [
        ("G_C3_LT_05", c3_r1_row < 0.005),
        ("G_C3_GE_05", c3_r1_row >= 0.005),
        ("G_C3_LT_08", c3_r1_row < 0.008),
        ("G_C3_GE_08", c3_r1_row >= 0.008),
        ("G_C3_LT_00", c3_r1_row < 0.0),
        ("G_C3_GE_15", c3_r1_row >= 0.015),
        ("G_UP_LT_50", mkt_up < 0.50),
        ("G_UP_LT_60", mkt_up < 0.60),
        ("G_UP_GE_60", mkt_up >= 0.60),
        ("G_AMT_SHRINK", mkt_amt_r < 1.0),
        ("G_AMT_EXPAND", mkt_amt_r >= 1.0),
        ("G_MSHK_GE_13", mshk >= 1.3),
        ("G_MSHK_GE_18", mshk >= 1.8),
        ("G_MSHK_GE_25", mshk >= 2.5),
        ("G_M13_C3LT05", (mshk >= 1.3) & (c3_r1_row < 0.005)),
        ("G_M13_C3GE08", (mshk >= 1.3) & (c3_r1_row >= 0.008)),
        ("G_M13_UPLT50", (mshk >= 1.3) & (mkt_up < 0.50)),
        ("G_M13_SHRINK", (mshk >= 1.3) & (mkt_amt_r < 1.0)),
    ]

    for g_nm, g_mask in guard_conds:
        # POL-only hard veto
        sc_po = np.where(is_pol_pass & g_mask, -1e9, np.where(br == "POL", sc53h, -1e9))
        _eval_and_log(res_list, df, sc_po, hd, tr, tie, veto, px, f"{g_nm}_PO", "POL_GUARD_PO", avm20_mat=avm20_mat)
        # Integrated into L5.3 (non-bumping when POL was Top1 -> cash; plus allow-fallback check on top candidates)
        bad_ets = set(ent_ti[is_pol_pass & g_mask].tolist()) & orig_pol_top1_ets
        sc_nb = np.where(np.isin(ent_ti, list(bad_ets)) & (br == "POL"), -1e9, sc53h)
        # Non-bumping means if POL was Top1 on that day and vetoed, day goes CASH (do not bump to non-POL)
        sc_nb_cash = np.where(np.isin(ent_ti, list(bad_ets)), -1e9, sc53h)
        _eval_and_log(res_list, df, sc_nb_cash, hd, tr, tie, veto, px, f"{g_nm}_L53NB", "POL_GUARD_L53", avm20_mat=avm20_mat)

    # Soft penalties (unclamped -12pt on POL)
    for p_nm, p_mask, pen in [
        ("PEN_C3GE08_12", c3_r1_row >= 0.008, 12.0),
        ("PEN_MSHK18_12", mshk >= 1.8, 12.0),
        ("PEN_M13_10", mshk >= 1.3, 10.0),
        ("PEN_C3GE08_OR_M18", (c3_r1_row >= 0.008) | (mshk >= 1.8), 12.0),
    ]:
        sc_pen = np.where(is_pol_pass & p_mask, sc53h - pen, sc53h)
        _eval_and_log(res_list, df, np.where(br == "POL", sc_pen, -1e9), hd, tr, tie, veto, px, f"{p_nm}_PO", "POL_PEN_PO", avm20_mat=avm20_mat)
        _eval_and_log(res_list, df, sc_pen, hd, tr, tie, veto, px, f"{p_nm}_L53", "POL_PEN_L53", avm20_mat=avm20_mat)

    return {"tdf_hyb": tdf_hyb, "tdf_pol": tdf_pol, "tdf_us": tdf_us, "c3_r1_row": c3_r1_row}


def run_stage_e_pol_exit_and_5m(
    bun: dict[str, Any], px: dict[str, Any], avm20_mat: np.ndarray,
    tdf_pol: pd.DataFrame, res_list: list[dict[str, Any]], paired_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fixed-buy paired Delta-r exit tree + has_5m intraday check on L5.3 POL."""
    print("\n=== STAGE E: L5.3 POL FIXED-BUY EXIT TREE & 5M CHECK ===", flush=True)
    df = bun["df"]
    b52 = bun["b52"]
    br, tr, tie, veto = b52["br"], b52["tr"], b52["tie"], b52["veto"]
    sc_pol_only = np.where(br == "POL", bun["sc53_pol_hyb"], -1e9)

    exit_specs: list[tuple[str, int, dict[str, Any] | None]] = [
        ("POL_E0_BASE_H15", 15, None),
        ("POL_H10_TRAIL", 10, {"mode": "trail"}),
        ("POL_H12_TRAIL", 12, {"mode": "trail"}),
        ("POL_H20_TRAIL", 20, {"mode": "trail"}),
        ("POL_H10_CLOSE", 10, {"mode": "close_n"}),
        ("POL_H12_CLOSE", 12, {"mode": "close_n"}),
        ("POL_H15_CLOSE", 15, {"mode": "close_n"}),
        ("POL_H20_CLOSE", 20, {"mode": "close_n"}),
        ("POL_TR_PK12_DD06", 15, {"mode": "trail", "pk_thr": 0.12, "dd_thr": 0.06}),
        ("POL_TR_PK15_DD07", 15, {"mode": "trail", "pk_thr": 0.15, "dd_thr": 0.07}),
        ("POL_TR_PK20_DD06", 15, {"mode": "trail", "pk_thr": 0.20, "dd_thr": 0.06}),
        ("POL_TR_PK25_DD10", 15, {"mode": "trail", "pk_thr": 0.25, "dd_thr": 0.10}),
        ("POL_TR_PK15_NOM5", 15, {"mode": "trail", "pk_thr": 0.15, "dd_thr": 0.08, "use_m5": False}),
        ("POL_VSPIKE_22_R5", 15, {"mode": "trail", "vspike": "22_r5"}),
        ("POL_VSPIKE_25_CLV", 15, {"mode": "trail", "vspike": "25_clv"}),
        ("POL_VSPIKE_20_CR15", 15, {"mode": "trail", "vspike": "20_cr15"}),
        ("POL_WEAK_D3_M5", 15, {"mode": "trail", "weak": "d3_m5"}),
        ("POL_WEAK_D5_M5", 15, {"mode": "trail", "weak": "d5_m5"}),
        ("POL_WEAK_D5_NEG6", 15, {"mode": "trail", "weak": "d5_neg6"}),
        ("POL_WEAK_D1_DROP5", 15, {"mode": "trail", "weak": "d1_drop5"}),
    ]

    for ex_nm, hd_i, ex_cfg in exit_specs:
        hd_arr = np.where(br == "POL", hd_i, b52["hd"]).astype(np.int16)
        _, tdf_x, _ = _eval_and_log(
            res_list, df, sc_pol_only, hd_arr, tr, tie, veto, px,
            ex_nm, "POL_EXIT", exit_cfg=ex_cfg, avm20_mat=avm20_mat,
        )
        p_row = w1lib.compute_paired_delta(tdf_pol, tdf_x, ex_nm)
        paired_list.append(p_row)
        print(
            f"    [PAIRED {ex_nm:20s}] chg={p_row['FULL_n_chg']:2d}/{p_row['n_paired']} "
            f"DEV={p_row['DEV25_all_pp']:+.3f}pp(chg={p_row['DEV25_chg_pp']:+.2f}pp wr={p_row['DEV25_chg_wr']:.1f}%) "
            f"O26={p_row['OOS26_all_pp']:+.3f}pp(chg={p_row['OOS26_chg_pp']:+.2f}pp wr={p_row['OOS26_chg_wr']:.1f}%) "
            f"FULL_ex1={p_row['FULL_chg_ex1_pp']:+.2f}pp",
            flush=True,
        )

    # 5m intraday exit check on has_5m == True union (strictly T+1 legal)
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, w1lib.FULL_HI, side="right")) - 1
    need_dates: set[str] = set()
    need_c6: set[str] = set()
    for r in tdf_pol.itertuples(index=False):
        need_c6.add(str(r.code6))
        for d_i in range(int(r.et), min(int(r.ex_t) + 1, i1_cut + 1)):
            need_dates.add(str(dates[d_i]))
    bars_5m = w1lib.load_5m_union_for_pairs(need_dates, need_c6)
    ent_has5m = [r for r in tdf_pol.itertuples(index=False) if (str(r.entry_date), str(r.code6)) in bars_5m]
    hold_5m_trades = []
    for r in tdf_pol.itertuples(index=False):
        has_later = any((str(dates[d_i]), str(r.code6)) in bars_5m for d_i in range(int(r.et) + 1, min(int(r.ex_t) + 1, i1_cut + 1)))
        if has_later:
            hold_5m_trades.append(r)

    cb80, cs80 = w1lib.calc_fee_rates(80.0)
    # Test T+1 (ent_date) 5m signals triggering T+2 open sell (strictly on ent_has5m batch, 92/92)
    m5_stats: dict[str, Any] = {
        "pol_top1_n": len(tdf_pol),
        "ent_has5m_n": len(ent_has5m),
        "later_hold_has5m_n": len(hold_5m_trades),
    }
    for rule_nm in ("5M_D1_WEAK_1455", "5M_D1_SPIKE_FADE"):
        diffs_dev, diffs_o26, diffs_full = [], [], []
        n_trig_d, n_trig_o = 0, 0
        for r in ent_has5m:
            b = bars_5m[(str(r.entry_date), str(r.code6))]
            op0 = float(b["open"][0])
            c_1455 = float(b["close"][46])
            vw_1455 = float(b["vwap"][46])
            hi_max = float(np.max(b["high"][:47]))
            trig = False
            if rule_nm == "5M_D1_WEAK_1455":
                trig = (c_1455 < vw_1455) and ((c_1455 / max(op0, 1e-6) - 1.0) <= -0.03)
            elif rule_nm == "5M_D1_SPIKE_FADE":
                trig = ((hi_max / max(op0, 1e-6) - 1.0) >= 0.07) and (c_1455 < vw_1455)
            et, mj = int(r.et), int(r.j)
            if trig and et + 1 <= i1_cut and px["ht"][et + 1, mj] and px["sellable_open"][et + 1, mj]:
                px_in = float(px["ao"][et, mj])
                px_out = float(px["ao"][et + 1, mj])
                new_ret = (px_out * (1.0 - cs80)) / (px_in * (1.0 + cb80)) - 1.0
                dr = (new_ret - float(r.ret)) * 100.0
                if str(r.entry_date) <= w1lib.DEV_HI:
                    n_trig_d += 1
                else:
                    n_trig_o += 1
            else:
                dr = 0.0
            diffs_full.append(dr)
            if str(r.entry_date) <= w1lib.DEV_HI:
                diffs_dev.append(dr)
            else:
                diffs_o26.append(dr)
        chg_all = [x for x in diffs_full if abs(x) > 1e-6]
        m5_stats[rule_nm] = {
            "n_same_batch": len(ent_has5m),
            "n_trig_dev": n_trig_d,
            "n_trig_oos": n_trig_o,
            "dev_all_pp": round(float(np.mean(diffs_dev)), 3) if diffs_dev else 0.0,
            "oos_all_pp": round(float(np.mean(diffs_o26)), 3) if diffs_o26 else 0.0,
            "full_all_pp": round(float(np.mean(diffs_full)), 3) if diffs_full else 0.0,
            "chg_mean_pp": round(float(np.mean(chg_all)), 3) if chg_all else 0.0,
            "chg_wr_pct": round(float(np.mean([x > 0 for x in chg_all]) * 100.0), 1) if chg_all else 0.0,
        }
    print(f"    [5M CHECK] {json.dumps(m5_stats, ensure_ascii=False)}", flush=True)
    return m5_stats


def run_stage_f_us_audit(
    bun: dict[str, Any], px: dict[str, Any], avm20_mat: np.ndarray,
    tdf_us: pd.DataFrame, res_list: list[dict[str, Any]], paired_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Full L5.3 US audit: scarcity, year-by-year, turnover regimes, gates, and exit tree."""
    print("\n=== STAGE F: L5.3 US AUDIT, GATES, REGIMES & EXIT TREE ===", flush=True)
    df = bun["df"]
    b52 = bun["b52"]
    br, tr, tie, veto = b52["br"], b52["tr"], b52["tie"], b52["veto"]
    sc53h = bun["sc53_pol_hyb"]
    mkt_yi = bun["ta_d"]["mkt"]

    # 1) Year-by-year & turnover regime stats on US Top1 & US buyable pool
    us_pool_m = (br == "US") & (sc53h >= 95.0) & (df["buyable_t1o"].to_numpy(np.int8) == 1) & df["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy()
    dates = px["dates"]
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = sig_ti + 1
    d2mkt = dict(zip(df["date"].astype(str), mkt_yi))
    us_diag: dict[str, Any] = {"pass_total": int(((br == "US") & (sc53h >= 95.0)).sum()), "buyable_total": int(us_pool_m.sum()), "top1_total": len(tdf_us)}

    if not tdf_us.empty:
        tu = tdf_us.copy()
        tu["yr"] = tu["sig_date"].str[:4]
        tu["mkt_yi"] = tu["sig_date"].map(d2mkt).fillna(10000.0)
        tu["regime"] = np.where(tu["mkt_yi"] < 13000, "LT13T", np.where(tu["mkt_yi"] < 17000, "13_17T", np.where(tu["mkt_yi"] < 20000, "17_20T", "GE20T")))
        us_diag["by_year"] = tu.groupby("yr").agg(n=("ret", "count"), wr=("ret", lambda x: round(float((x > 0).mean() * 100), 1)), mean_pct=("ret", lambda x: round(float(x.mean() * 100), 2)), med_pct=("ret", lambda x: round(float(x.median() * 100), 2))).to_dict("index")
        us_diag["by_regime"] = tu.groupby("regime").agg(n=("ret", "count"), wr=("ret", lambda x: round(float((x > 0).mean() * 100), 1)), mean_pct=("ret", lambda x: round(float(x.mean() * 100), 2)), med_pct=("ret", lambda x: round(float(x.median() * 100), 2))).to_dict("index")
        print(f"  [US BY YEAR]   {us_diag['by_year']}", flush=True)
        print(f"  [US BY REGIME] {us_diag['by_regime']}", flush=True)

    # 2) Gate variants (evaluated US-only & integrated into L5.3_POL_HYB)
    sc_pre_us = b52["sc_pre_l52"]
    m_us_elig = (br == "US") & (sc_pre_us > -1e8)
    sv30_hit = (b52["bun"]["sv_org_30d"] >= 20) | (b52["bun"]["sv_cnt_30d"] >= 2)
    pm1_hit = df["pm1_cnt"].to_numpy(np.float64) >= 1.0

    # Rebuild sc_us_r20_18 for relaxed r20 <= 0.18 test
    m_safe = (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0) & (df["is_yizi"].to_numpy() == 0) & ((df["lhb_lasa_1d"].to_numpy() <= 16.0) | ((df["abps"].to_numpy() >= 6.0) & (df["fund_cnt"].to_numpy() >= 20.0) & (df["lhb_lasa_1d"].to_numpy() <= 48.0)))
    m_r20_relax = m_safe & (df["abps"].to_numpy() >= 4.5) & (df["us_cid"].to_numpy() >= 0) & ((df["us_scissor_20d"].to_numpy() >= 0.06) | (df["us_scissor_60d"].to_numpy() >= 0.12)) & (df["us_chain_ex20"].to_numpy() >= 0.05) & (df["ret20"].to_numpy() <= 0.18) & (df["ret1"].to_numpy() >= 0.03) & (df["is_zt"].to_numpy() == 0) & (df["intra_sw2_rk_r1"].to_numpy() >= 0.85) & (df["amt_vs_ma20"].to_numpy() >= 1.15) & (df["real_turn"].to_numpy() <= 22.0) & ((df["ew_r5"].to_numpy() >= -0.002) | (df["us_r1"].to_numpy() >= 0.04))

    us_variants: list[tuple[str, np.ndarray, float, float]] = [
        ("US_NO_C6", np.where(m_us_elig & (sc_pre_us >= 95.0), sc_pre_us, -1e9), -2.0, 4.5),
        ("US_NO_C6_NOMISS2", np.where(m_us_elig & (sc_pre_us >= 95.0), sc_pre_us, -1e9), -2.0, 4.5),
        ("US_GAP_WIDE", np.where(br == "US", sc53h, -1e9), -6.0, 4.5),
        ("US_THR_90", np.where(m_us_elig & (~b52["c6_mask"]) & (sc_pre_us >= 90.0), sc_pre_us + 5.0, -1e9), -2.0, 4.5),
        ("US_THR_90_SV30", np.where(m_us_elig & (~b52["c6_mask"]) & sv30_hit & (sc_pre_us >= 90.0), sc_pre_us + 5.0, -1e9), -2.0, 4.5),
        ("US_SV30_ONLY", np.where((br == "US") & sv30_hit, sc53h, -1e9), -2.0, 4.5),
        ("US_PM1_ONLY", np.where((br == "US") & pm1_hit, sc53h, -1e9), -2.0, 4.5),
        ("US_GE13T_ONLY", np.where((br == "US") & (mkt_yi >= 13000.0), sc53h, -1e9), -2.0, 4.5),
        ("US_LT13T_ONLY", np.where((br == "US") & (mkt_yi < 13000.0), sc53h, -1e9), -2.0, 4.5),
    ]
    for u_nm, u_sc, s_lo, s_hi in us_variants:
        # Note: US_NO_C6 still respects L5.3 miss2 veto unless US_NO_C6_NOMISS2
        if u_nm == "US_NO_C6":
            u_sc = np.where((sc53h < 95.0) & (b52["sc_l52"] >= 95.0), -1e9, u_sc)
        _eval_and_log(res_list, df, u_sc, hd_arr := np.where(br == "US", 20, b52["hd"]).astype(np.int16), tr, tie, veto, px, u_nm, "US_GATE", sweet_lo=s_lo, sweet_hi=s_hi, avm20_mat=avm20_mat)
        if u_nm in ("US_NO_C6", "US_NO_C6_NOMISS2", "US_THR_90", "US_THR_90_SV30"):
            sc_comb = np.where(u_sc >= 95.0, np.maximum(sc53h, u_sc), sc53h)
            _eval_and_log(res_list, df, sc_comb, b52["hd"], tr, tie, veto, px, f"{u_nm}_L53", "US_GATE_L53", avm20_mat=avm20_mat)

    # Check r20<=0.18 raw pool quality
    r20_new = m_r20_relax & (df["ret20"].to_numpy() > 0.10) & (df["buyable_t1o"].to_numpy() == 1) & df["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy()
    us_diag["r20_10_to_18_pool_n"] = int(r20_new.sum())
    us_diag["r20_10_to_18_mean20_pct"] = round(float(df.loc[r20_new, "fwd_l41exit_20d_net30"].mean() * 100.0), 2) if r20_new.any() else 0.0

    # 3) US Fixed-Buy Exit Tree (locked 28 US Top1 buys)
    sc_us_only = np.where(br == "US", sc53h, -1e9)
    us_exits: list[tuple[str, int, dict[str, Any] | None]] = [
        ("US_E0_BASE_H20", 20, None),
        ("US_H10_TRAIL", 10, {"mode": "trail"}),
        ("US_H12_TRAIL", 12, {"mode": "trail"}),
        ("US_H15_TRAIL", 15, {"mode": "trail"}),
        ("US_H25_TRAIL", 25, {"mode": "trail"}),
        ("US_H15_CLOSE", 15, {"mode": "close_n"}),
        ("US_H20_CLOSE", 20, {"mode": "close_n"}),
        ("US_TR_PK15_DD07", 20, {"mode": "trail", "pk_thr": 0.15, "dd_thr": 0.07}),
        ("US_TR_PK20_DD06", 20, {"mode": "trail", "pk_thr": 0.20, "dd_thr": 0.06}),
        ("US_WEAK_D5_M5", 20, {"mode": "trail", "weak": "d5_m5"}),
    ]
    for ex_nm, hd_i, ex_cfg in us_exits:
        hd_u = np.where(br == "US", hd_i, b52["hd"]).astype(np.int16)
        _, tdf_ux, _ = _eval_and_log(res_list, df, sc_us_only, hd_u, tr, tie, veto, px, ex_nm, "US_EXIT", exit_cfg=ex_cfg, avm20_mat=avm20_mat)
        paired_list.append(w1lib.compute_paired_delta(tdf_us, tdf_ux, ex_nm))

    return us_diag


def _cands_to_eval_df(cands: pd.DataFrame) -> pd.DataFrame:
    """Adapt RD067 candidate DataFrame to w1lib.evaluate_unified_from_arrays schema."""
    return pd.DataFrame({
        "date": cands["sig_date"].astype(str).to_numpy(),
        "sig_ti": cands["sig_ti"].to_numpy(np.int32),
        "j": cands["j"].to_numpy(np.int32),
        "code6": cands["code6"].astype(str).str.zfill(6).to_numpy(),
        "name": cands["name"].astype(str).to_numpy(),
        "buyable_t1o": np.ones(len(cands), dtype=np.int8),
        "t1_open_gap_pct": np.zeros(len(cands), dtype=np.float32),
    })


def run_stage_g_l6_pol_pure(
    bun: dict[str, Any], pol_pure_cands: pd.DataFrame, px: dict[str, Any],
    avm20_mat: np.ndarray, tdf_hyb: pd.DataFrame, tdf_pol: pd.DataFrame,
    res_list: list[dict[str, Any]], paired_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate L6_POL_PURE on FULL=2021-01-04..2026-12-08, overlap, empty-slot fill, exit tree & combos."""
    print("\n=== STAGE G: RD067 L6_POL_PURE HEAD-TO-HEAD & COMBINATION ===", flush=True)
    p_df = _cands_to_eval_df(pol_pure_cands)
    p_sc = pol_pure_cands["score"].to_numpy(np.float64) + 100.0
    p_tr = np.ones(len(p_df), dtype=np.int32)
    p_tie = pol_pure_cands["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4

    # 1) Standalone L6_POL_PURE exit tree
    _, tdf_p15, _ = _eval_and_log(res_list, p_df, p_sc, np.full(len(p_df), 15, dtype=np.int16), p_tr, p_tie, None, px, "L6_POL_PURE_H15", "L6_POL_PURE", avm20_mat=avm20_mat)
    _eval_and_log(res_list, p_df, p_sc, np.full(len(p_df), 15, dtype=np.int16), p_tr, p_tie, None, px, "L6_POL_PURE_H15_INCL924", "L6_POL_PURE_924", avm20_mat=avm20_mat, excl_924=False)
    for ex_nm, hd_i, ex_cfg in [
        ("L6_POL_PURE_H10_TRAIL", 10, {"mode": "trail"}),
        ("L6_POL_PURE_H12_TRAIL", 12, {"mode": "trail"}),
        ("L6_POL_PURE_H20_TRAIL", 20, {"mode": "trail"}),
        ("L6_POL_PURE_H15_CLOSE", 15, {"mode": "close_n"}),
        ("L6_POL_PURE_PK15_DD07", 15, {"mode": "trail", "pk_thr": 0.15, "dd_thr": 0.07}),
        ("L6_POL_PURE_WEAK_D5M5", 15, {"mode": "trail", "weak": "d5_m5"}),
    ]:
        _, tdf_px, _ = _eval_and_log(res_list, p_df, p_sc, np.full(len(p_df), hd_i, dtype=np.int16), p_tr, p_tie, None, px, ex_nm, "L6_POL_EXIT", exit_cfg=ex_cfg, avm20_mat=avm20_mat)
        paired_list.append(w1lib.compute_paired_delta(tdf_p15, tdf_px, ex_nm))

    # 2) Overlap & Empty-Slot Fill Diagnostics vs L5.3_POL_HYB & L53_POL_ONLY
    pure_days = set(tdf_p15["sig_date"].astype(str)) if not tdf_p15.empty else set()
    l53_days = set(tdf_pol["sig_date"].astype(str)) if not tdf_pol.empty else set()
    hyb_days = set(tdf_hyb["sig_date"].astype(str)) if not tdf_hyb.empty else set()
    empty_fill = tdf_p15[~tdf_p15["sig_date"].isin(hyb_days)] if not tdf_p15.empty else pd.DataFrame()
    ov_stats = {
        "l6_pol_pure_days": len(pure_days),
        "l53_pol_days": len(l53_days),
        "l53_all_days": len(hyb_days),
        "overlap_vs_l53_pol": len(pure_days & l53_days),
        "overlap_vs_l53_all": len(pure_days & hyb_days),
        "empty_fill_days_vs_l53": int(len(empty_fill)),
        "empty_fill_dev25_n": int((empty_fill["sig_date"] <= w1lib.DEV_HI).sum()) if len(empty_fill) else 0,
        "empty_fill_dev25_mean_pct": round(float(empty_fill.loc[empty_fill["sig_date"] <= w1lib.DEV_HI, "ret"].mean() * 100), 2) if (len(empty_fill) and (empty_fill["sig_date"] <= w1lib.DEV_HI).any()) else 0.0,
        "empty_fill_oos26_n": int((empty_fill["sig_date"] >= w1lib.OOS26_LO).sum()) if len(empty_fill) else 0,
        "empty_fill_oos26_mean_pct": round(float(empty_fill.loc[empty_fill["sig_date"] >= w1lib.OOS26_LO, "ret"].mean() * 100), 2) if (len(empty_fill) and (empty_fill["sig_date"] >= w1lib.OOS26_LO).any()) else 0.0,
    }
    print(f"  [L6_POL_PURE OVERLAP] {json.dumps(ov_stats, ensure_ascii=False)}", flush=True)

    # 3) Combinations: L6_HYB_POLPURE (L5.3_POL_HYB priority + L6_POL_PURE fill) & L53_POL + L6_POL_PURE
    df = bun["df"]
    b52 = bun["b52"]
    sc53h = bun["sc53_pol_hyb"]
    m_l53 = np.isfinite(sc53h) & (sc53h >= 95.0) & (df["buyable_t1o"].to_numpy(np.int8) == 1) & df["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy()
    if b52["veto"] is not None:
        m_l53 = m_l53 & (~b52["veto"])

    l53_sub = pd.DataFrame({
        "date": df.loc[m_l53, "date"].astype(str).to_numpy(),
        "sig_ti": df.loc[m_l53, "sig_ti"].to_numpy(np.int32),
        "j": df.loc[m_l53, "j"].to_numpy(np.int32),
        "code6": df.loc[m_l53, "code6"].astype(str).str.zfill(6).to_numpy(),
        "name": df.loc[m_l53, "name"].astype(str).to_numpy(),
        "buyable_t1o": np.ones(int(m_l53.sum()), dtype=np.int8),
        "t1_open_gap_pct": np.zeros(int(m_l53.sum()), dtype=np.float32),
    })
    l53_sc = sc53h[m_l53]
    l53_hd = b52["hd"][m_l53]
    l53_tr = b52["tr"][m_l53]
    l53_tie = b52["tie"][m_l53]
    l53_br = b52["br"][m_l53]

    # Combined A: L6_HYB_POLPURE (L5.3_POL_HYB tier >=10, L6_POL_PURE tier 0 -> strict empty-slot fill)
    c_df = pd.concat([l53_sub, p_df], ignore_index=True)
    c_sc = np.concatenate([l53_sc, p_sc])
    c_hd = np.concatenate([l53_hd, np.full(len(p_df), 15, dtype=np.int16)])
    c_tr = np.concatenate([l53_tr + 10, np.zeros(len(p_df), dtype=np.int32)])
    c_tie = np.concatenate([l53_tie, p_tie])
    _eval_and_log(res_list, c_df, c_sc, c_hd, c_tr, c_tie, None, px, "L6_HYB_POLPURE", "COMBO", avm20_mat=avm20_mat)
    _eval_and_log(res_list, c_df, c_sc, c_hd, c_tr, c_tie, None, px, "L6_HYB_POLPURE_INCL924", "COMBO_924", avm20_mat=avm20_mat, excl_924=False)

    # Combined B: L53_POL + L6_POL_PURE (POL-only union)
    m_po = l53_br == "POL"
    cp_df = pd.concat([l53_sub.loc[m_po], p_df], ignore_index=True)
    cp_sc = np.concatenate([l53_sc[m_po], p_sc])
    cp_hd = np.concatenate([l53_hd[m_po], np.full(len(p_df), 15, dtype=np.int16)])
    cp_tr = np.concatenate([l53_tr[m_po] + 10, np.zeros(len(p_df), dtype=np.int32)])
    cp_tie = np.concatenate([l53_tie[m_po], p_tie])
    _eval_and_log(res_list, cp_df, cp_sc, cp_hd, cp_tr, cp_tie, None, px, "L53POL_PLUS_PURE", "COMBO", avm20_mat=avm20_mat)

    return ov_stats


def _quick_j50_metrics(
    df_sub: pd.DataFrame, sc_v: np.ndarray, hd_v: np.ndarray, tr_v: np.ndarray,
    tie_v: np.ndarray, px: dict[str, Any], sweet_lo: float, sweet_hi: float,
    exit_cfg: dict[str, Any] | None, excl_924: bool,
) -> dict[str, float]:
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, w1lib.FULL_HI, side="right")) - 1
    i0_full = int(np.searchsorted(dates, w1lib.FULL_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, w1lib.OOS26_LO, side="left"))
    Tw = i1_cut + 1
    ds = df_sub["date"].astype(str).to_numpy()
    sig_ti = df_sub["sig_ti"].to_numpy(np.int32)
    ent_ti = sig_ti + 1
    gap = df_sub["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df_sub["buyable_t1o"].to_numpy(np.int8) == 1
    m924 = (ds >= w1lib.CUTOFF_924_LO) & (ds <= w1lib.CUTOFF_924_HI) if excl_924 else np.zeros(len(df_sub), dtype=bool)
    m_ok = np.isfinite(sc_v) & (sc_v >= 95.0) & buy_ok & (ent_ti < i1_cut) & (~m924) & (gap >= sweet_lo) & (gap <= sweet_hi)
    idxs = np.flatnonzero(m_ok)
    if not len(idxs):
        return {"ew80_full": 1.0, "ew80_oos": 1.0, "s1_80_full": 1.0, "s1_80_oos": 1.0, "ex300_full": 0.0, "ex300_oos": 0.0}
    c6_v = df_sub["code6"].astype(str).to_numpy()
    order = np.lexsort((c6_v[idxs], -tie_v[idxs], -sc_v[idxs], -tr_v[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]
    et_s = ent_ti[idxs_s]
    splits = np.flatnonzero(np.diff(et_s)) + 1
    starts = np.concatenate([[0], splits])
    jj = df_sub["j"].to_numpy(np.int32)
    cb80, cs80 = w1lib.calc_fee_rates(80.0)
    day_r = [[] for _ in range(Tw)]
    tr80 = {}
    for r0 in idxs_s[starts]:
        et = int(ent_ti[r0])
        if excl_924 and (w1lib.CUTOFF_924_LO <= str(dates[et]) <= w1lib.CUTOFF_924_HI):
            continue
        ex_t, dr_t, net_r = w1lib.trace_exit_rule(px, int(jj[r0]), et, i1_cut, int(hd_v[r0]), cb80, cs80, exit_cfg, None)
        tr80[et] = (ex_t, dr_t, net_r, int(sig_ti[r0]))
        for si, rv in enumerate(dr_t):
            if et + si < Tw:
                day_r[et + si].append(float(rv))
    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    m_fu = w1lib.slice_metrics_full(dates[:Tw], p80, c300[:Tw], pd.DataFrame(), w1lib.FULL_LO, w1lib.FULL_HI, excl_924=excl_924)
    m_o26 = w1lib.slice_metrics_full(dates[:Tw], p80, c300[:Tw], pd.DataFrame(), w1lib.OOS26_LO, w1lib.OOS26_HI, excl_924=excl_924)

    def _s1(i0_w: int, lo_s: str, hi_s: str) -> float:
        dr1 = np.zeros(i1_cut - i0_w + 1, dtype=np.float64)
        t = i0_w
        while t < i1_cut:
            if excl_924 and (w1lib.CUTOFF_924_LO <= str(dates[t]) <= w1lib.CUTOFF_924_HI):
                t += 1
                continue
            tri = tr80.get(t)
            if tri is None or tri[3] < i0_w:
                t += 1
                continue
            dur = min(len(tri[1]), i1_cut - t + 1)
            dr1[t - i0_w : t - i0_w + dur] = tri[1][:dur]
            t = tri[0] + 1
        return w1lib.slice_metrics_full(dates[i0_w : i1_cut + 1], dr1, c300[i0_w : i1_cut + 1], pd.DataFrame(), lo_s, hi_s, excl_924=excl_924)["mult"]

    return {
        "ew80_full": m_fu["mult"], "ew80_oos": m_o26["mult"],
        "s1_80_full": _s1(i0_full, w1lib.FULL_LO, w1lib.FULL_HI),
        "s1_80_oos": _s1(i0_o26, w1lib.OOS26_LO, w1lib.OOS26_HI),
        "ex300_full": m_fu["ex300_pct"], "ex300_oos": m_o26["ex300_pct"],
    }


def run_stage_h_joint50(
    bun: dict[str, Any], df_pit_slim: pd.DataFrame, px: dict[str, Any], res_df: pd.DataFrame,
) -> dict[str, Any]:
    """50x +-10% joint parameter perturbation on passing candidates (both ex924 & incl924)."""
    print("\n=== STAGE H: 50x +-10% JOINT PERTURBATION (EX924 & INCL924) ===", flush=True)
    df = bun["df"]
    b52 = bun["b52"]
    br = b52["br"]
    # Slim slice for L5.3 Joint50 (all rows with sc_pre_l52 >= 80 or sc53_pol_hyb >= 80)
    m_slim53 = (b52["sc_pre_l52"] >= 80.0) | (bun["sc53_pol_hyb"] >= 80.0)
    idx53 = np.flatnonzero(m_slim53)
    df53 = df.iloc[idx53].reset_index(drop=True)
    sc_pre53 = b52["sc_pre_l52"][idx53]
    br53 = br[idx53]
    hd53 = b52["hd"][idx53]
    tr53 = b52["tr"][idx53]
    tie53 = b52["tie"][idx53]
    avm_c = b52["avm20"][idx53]
    avm_p = b52["prev_avm20"][idx53]
    mkt53 = bun["ta_d"]["mkt"][idx53]
    miss53 = bun["ta_d"]["miss_s"][idx53]
    is_t4_53 = bun["is_t4"][idx53]
    c3 = px["c300_c"]
    c3_r1 = np.zeros_like(c3); c3_r1[1:] = c3[1:] / np.maximum(c3[:-1], 1e-9) - 1.0
    c3_r1_53 = c3_r1[df53["sig_ti"].to_numpy(np.int32)]

    # Precompute base arrays for L6_POL_PURE slim
    T_cut = int(px["T"])
    ht, is_st = px["ht"][:T_cut], px["is_st"][:T_cut]
    ac = np.where(ht & (px["ac_ff"][:T_cut] > 0), px["ac_ff"][:T_cut].astype(np.float64), np.nan)
    pac = np.where(ht & (px["pac"][:T_cut] > 0), px["pac"][:T_cut].astype(np.float64), np.nan)
    r1_m = np.where(ht & np.isfinite(ac) & np.isfinite(pac) & (pac > 0), ac / pac - 1.0, np.nan)
    vm = (~is_st) & np.isfinite(r1_m)
    mkt_up_day = np.where(np.sum(vm, axis=1) > 0, np.sum(vm & (r1_m > 0), axis=1) / np.maximum(np.sum(vm, axis=1), 1), 0.5)
    si_p = df_pit_slim["sig_ti"].to_numpy(np.int32)
    p_mkt_up = mkt_up_day[si_p]
    p_ewdd = df_pit_slim["ew_dd20"].fillna(0).to_numpy(np.float64)
    p_r1 = df_pit_slim["ret"].fillna(0).to_numpy(np.float64)
    p_r20 = df_pit_slim["ret_20d"].fillna(0).to_numpy(np.float64)
    p_pos60 = df_pit_slim["pos60"].fillna(1.0).to_numpy(np.float64)
    p_clv = df_pit_slim["clv"].fillna(0.5).to_numpy(np.float64)
    p_t4 = np.isin(df_pit_slim["core_tier"].fillna("NONE").astype(str).to_numpy(), ["T4_边缘观察", "NONE"])
    p_hyg = (
        (df_pit_slim["buyable_t1o"].to_numpy() == 1) & (df_pit_slim["tox_90d"].fillna(0).to_numpy() == 0)
        & (df_pit_slim["reg_risk_10d"].fillna(0).to_numpy() == 0) & (df_pit_slim["listed_days"].fillna(0).to_numpy() >= 120)
        & (df_pit_slim["is_zt"].fillna(0).to_numpy() == 0) & (df_pit_slim["is_yizi"].fillna(0).to_numpy() == 0)
        & (df_pit_slim["is_financial"].fillna(0).to_numpy() == 0) & (df_pit_slim["lhb_lasa_buy_pct"].fillna(0).to_numpy() <= 16.0)
    )
    p_abps = df_pit_slim["abps"].fillna(0).to_numpy(np.float64)
    p_rt = df_pit_slim["real_turn"].fillna(99).to_numpy(np.float64)
    p_t12 = df_pit_slim["ml_any_t12"].fillna(0).to_numpy() == 1
    p_elo = df_pit_slim["wave_elo_score"].fillna(1000.0).to_numpy(np.float64)
    p_l2r1 = df_pit_slim["daily_l2_r1"].fillna(0.0).to_numpy(np.float64)
    p_df_eval = _cands_to_eval_df(df_pit_slim.rename(columns={"date": "sig_date"}))
    p_df_eval["t1_open_gap_pct"] = df_pit_slim["t1_open_gap_pct"].to_numpy(np.float32)

    rng = np.random.default_rng(20261214)
    runs: dict[str, dict[str, list[dict[str, float]]]] = {
        k: {"ex924": [], "incl924": []}
        for k in ("L53_POL_HYB", "L53_POL_HYB_C3LT08", "L6_POL_PURE_H15", "L6_HYB_POLPURE")
    }
    base_lookup = res_df.set_index("Spec").to_dict("index")

    for _ in range(50):
        u = lambda: float(rng.uniform(0.9, 1.1))
        m_c6l, m_c6h, m_mkt, m_t4, m_sw, m_pk, m_dd = u(), u(), u(), u(), u(), u(), u()
        m_pdd, m_pup, m_pr20, m_ppos, m_pab, m_prt, m_pw, m_c3 = u(), u(), u(), u(), u(), u(), u(), u()
        ex_cfg = {"mode": "trail", "pk_thr": 0.20 * m_pk, "dd_thr": 0.09 * m_dd}

        # Perturbed L5.3_POL_HYB
        c6_p = (br53 != "POL") & np.isfinite(avm_p) & (avm_p < 1.5 * m_c6l) & (avm_c >= 1.8 * m_c6h)
        sc_p = np.where((sc_pre53 >= 95.0) & c6_p, -1e9, sc_pre53)
        # Re-apply POL n>=2
        mp_p = (br53 == "POL") & (sc_p >= 95.0)
        dc_p = df53.loc[mp_p, "date"].value_counts()
        sc_p = np.where(mp_p & (~df53["date"].isin(dc_p[dc_p >= 2].index).to_numpy()), -1e9, sc_p)
        # Apply perturbed L5.3 nonpol miss2 veto
        sw_lo, sw_hi = -2.0 * m_sw, 4.5 * m_sw
        # Find perturbed orig_top1
        et53 = df53["sig_ti"].to_numpy(np.int32) + 1
        mok53 = np.isfinite(sc_p) & (sc_p >= 95.0) & (df53["buyable_t1o"].to_numpy() == 1) & df53["t1_open_gap_pct"].between(sw_lo, sw_hi).to_numpy()
        idx_o = np.flatnonzero(mok53)
        if len(idx_o):
            ord_o = np.lexsort((df53["code6"].astype(str).to_numpy()[idx_o], -tie53[idx_o], -sc_p[idx_o], -tr53[idx_o], et53[idx_o]))
            s_o = idx_o[ord_o]
            sp_o = np.concatenate([[0], np.flatnonzero(np.diff(et53[s_o])) + 1])
            bad_et = [int(et53[r0]) for r0 in s_o[sp_o] if br53[r0] != "POL" and mkt53[r0] >= 13000.0 * m_mkt and miss53[r0] >= 2.0]
            if bad_et:
                sc_p[np.isin(et53, bad_et)] = -1e9
        sc_hyb_p = np.where((br53 == "POL") & (sc_p >= 95.0), np.maximum(sc_p + np.where(is_t4_53, -10.0 * m_t4, 0.0), 95.01), sc_p)

        # Variant: POL C3 < +0.8% reaction guard (veto POL days with c3_r1 >= 0.008 * m_c3)
        sc_hyb_g = np.where((br53 == "POL") & (sc_hyb_p >= 95.0) & (c3_r1_53 >= 0.008 * m_c3), -1e9, sc_hyb_p)

        # Perturbed L6_POL_PURE
        mp_pure = p_hyg & (p_ewdd <= -0.08 * m_pdd) & (p_mkt_up >= 0.60 * m_pup) & (p_pos60 <= 0.55 * m_ppos) & (p_r20 <= -0.10 * m_pr20) & (p_r1 >= 0.035) & (p_clv >= 0.50) & (~p_t4) & (p_abps >= 2.5 * m_pab) & (p_rt <= 18.0 * m_prt)
        cnt_p = pd.Series(mp_pure.astype(np.int32)).groupby(si_p).transform("sum").to_numpy()
        mp_pure = mp_pure & (cnt_p >= 2)
        sc_pure_raw = (
            1.0 * np.clip(-p_r20 * 10.0, 0.0, 4.0) + 0.8 * np.clip(-p_ewdd * 20.0, 0.0, 4.0)
            + 0.8 * m_pw * np.where(p_t12, 1.5, 0.0) + 0.5 * m_pw * np.clip((p_elo - 1000.0) / 100.0, -1.0, 2.0)
            + 0.5 * m_pw * np.clip(p_l2r1 * 20.0, -1.0, 2.0)
        )
        sc_pure_v = np.where(mp_pure, sc_pure_raw + 100.0, -1e9)
        hd_pure_v = np.full(len(p_df_eval), 15, dtype=np.int16)
        tr_pure_v = np.ones(len(p_df_eval), dtype=np.int32)
        tie_pure_v = p_abps * 1e-4

        # Combined L6_HYB_POLPURE
        comb_df = pd.concat([df53[["date", "sig_ti", "j", "code6", "name", "buyable_t1o", "t1_open_gap_pct"]], p_df_eval], ignore_index=True)
        comb_sc = np.concatenate([sc_hyb_p, sc_pure_v])
        comb_hd = np.concatenate([hd53, hd_pure_v])
        comb_tr = np.concatenate([tr53 + 10, np.zeros(len(p_df_eval), dtype=np.int32)])
        comb_tie = np.concatenate([tie53, tie_pure_v])

        for ex924 in (True, False):
            tag = "ex924" if ex924 else "incl924"
            runs["L53_POL_HYB"][tag].append(_quick_j50_metrics(df53, sc_hyb_p, hd53, tr53, tie53, px, sw_lo, sw_hi, ex_cfg, ex924))
            runs["L53_POL_HYB_C3LT08"][tag].append(_quick_j50_metrics(df53, sc_hyb_g, hd53, tr53, tie53, px, sw_lo, sw_hi, ex_cfg, ex924))
            runs["L6_POL_PURE_H15"][tag].append(_quick_j50_metrics(p_df_eval, sc_pure_v, hd_pure_v, tr_pure_v, tie_pure_v, px, sw_lo, sw_hi, ex_cfg, ex924))
            runs["L6_HYB_POLPURE"][tag].append(_quick_j50_metrics(comb_df, comb_sc, comb_hd, comb_tr, comb_tie, px, sw_lo, sw_hi, ex_cfg, ex924))

    summary: dict[str, Any] = {}
    for nm, by_t in runs.items():
        b_key = "G_C3_GE_08_L53NB" if nm == "L53_POL_HYB_C3LT08" else nm
        base_ew = base_lookup.get(b_key, {}).get("FULL_EW80_mult", np.nan)
        base_s1 = base_lookup.get(b_key, {}).get("FULL_1S80_mult", np.nan)
        summary[nm] = {}
        for tag, lst in by_t.items():
            ew_f = np.array([x["ew80_full"] for x in lst])
            ew_o = np.array([x["ew80_oos"] for x in lst])
            s1_f = np.array([x["s1_80_full"] for x in lst])
            s1_o = np.array([x["s1_80_oos"] for x in lst])
            ex_f = np.array([x["ex300_full"] for x in lst])
            ex_o = np.array([x["ex300_oos"] for x in lst])
            summary[nm][tag] = {
                "ew80_full_med": round(float(np.median(ew_f)), 2),
                "ew80_full_p10": round(float(np.percentile(ew_f, 10)), 2),
                "ew80_full_p90": round(float(np.percentile(ew_f, 90)), 2),
                "ew80_ret_pct": round(float(np.median(ew_f) / max(base_ew, 1e-6) * 100.0), 1) if np.isfinite(base_ew) else None,
                "ew80_oos_med": round(float(np.median(ew_o)), 2),
                "s1_80_full_med": round(float(np.median(s1_f)), 2),
                "s1_80_full_p10": round(float(np.percentile(s1_f, 10)), 2),
                "s1_80_ret_pct": round(float(np.median(s1_f) / max(base_s1, 1e-6) * 100.0), 1) if np.isfinite(base_s1) else None,
                "s1_80_oos_med": round(float(np.median(s1_o)), 2),
                "beat_300_full_pct": round(float((ex_f > 0).mean() * 100.0), 1),
                "beat_300_oos_pct": round(float((ex_o > 0).mean() * 100.0), 1),
            }
    print(f"[JOINT50 DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> None:
    t0 = time.time()
    px = ref._get_px(w1lib.FULL_HI)
    avm20_mat = w1lib.compute_avm20_matrix(px)

    pol_pure_cands, df_pit_slim, trunc_l6 = run_stage_a_l6_pol_pure(px)
    bun, trunc_l53 = run_stage_b_load_mother(px)

    res_list: list[dict[str, Any]] = []
    paired_list: list[dict[str, Any]] = []

    cd_ctx = run_stage_c_and_d_pol(bun, px, avm20_mat, res_list)
    m5_stats = run_stage_e_pol_exit_and_5m(bun, px, avm20_mat, cd_ctx["tdf_pol"], res_list, paired_list)
    us_diag = run_stage_f_us_audit(bun, px, avm20_mat, cd_ctx["tdf_us"], res_list, paired_list)
    ov_stats = run_stage_g_l6_pol_pure(bun, pol_pure_cands, px, avm20_mat, cd_ctx["tdf_hyb"], cd_ctx["tdf_pol"], res_list, paired_list)

    res_df = pd.DataFrame(res_list)
    j50_summary = run_stage_h_joint50(bun, df_pit_slim, px, res_df)

    res_csv = RD068_DIR / "w1a_pol_us_results.csv"
    paired_csv = RD068_DIR / "w1a_pol_us_paired_exits.csv"
    sum_json = RD068_DIR / "w1a_pol_us_summary.json"

    res_df.to_csv(res_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(paired_list).to_csv(paired_csv, index=False, encoding="utf-8-sig")

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb,
        "truncation_2024_l53": trunc_l53,
        "truncation_2024_l6_pol_pure": trunc_l6,
        "pol_5m_stats": m5_stats,
        "us_diagnostics": us_diag,
        "l6_pol_pure_overlap": ov_stats,
        "joint50": j50_summary,
    }
    sum_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[W1A DONE] rows={len(res_df)} paired={len(paired_list)} elapsed={summary['elapsed_sec']}s rss={rss_mb}MB", flush=True)


if __name__ == "__main__":
    main()

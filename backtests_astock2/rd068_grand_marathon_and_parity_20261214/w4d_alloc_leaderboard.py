#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w4d_alloc_leaderboard.py — RD068 Wave 4D Capital Allocation, De-Cascade & Master 4-Hard-Numbers Leaderboard."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"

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
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
RD068_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

if str(RD068_DIR) not in sys.path:
    sys.path.insert(0, str(RD068_DIR))

import w3_unified_engine as eng  # noqa: E402
import w1a_pol_us_lib as w1lib  # noqa: E402
import w1c_builders as bld  # noqa: E402

W4D_WINDOWS = [
    ("DEV25", "2021-01-04", "2025-12-31"),
    ("NEAR3Y", "2023-12-01", "2026-12-08"),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("26_07", "2026-07-01", "2026-07-31"),
    ("26_0812", "2026-08-01", "2026-12-08"),
    ("OOS26", "2026-01-01", "2026-12-08"),
    ("FULL", "2021-01-04", "2026-12-08"),
]


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _calc_cagr_pct(mult: float, dates: np.ndarray, lo: str, hi: str, excl_924: bool) -> float:
    m = (dates >= lo) & (dates <= hi)
    if excl_924:
        m = m & ~((dates >= eng.CUTOFF_924_LO) & (dates <= eng.CUTOFF_924_HI))
    n_days = int(m.sum())
    if n_days == 0 or mult <= 0:
        return 0.0
    years = max(n_days / 242.0, 0.1)
    return round(float((mult ** (1.0 / years) - 1.0) * 100.0), 2)


def build_5m_overrides(
    px: dict[str, Any], *pools: pd.DataFrame,
) -> tuple[dict[tuple[int, str], float], dict[tuple[int, str], float], dict[tuple[int, str], bool], dict[tuple[int, str], float]]:
    """Preload 5m bar[1] (09:35) continuous-open prices for all candidate entry (et, code6) pairs."""
    need_d, need_c, pairs = set(), set(), {}
    for p in pools:
        if p is None or p.empty:
            continue
        for r in p.itertuples(index=False):
            k = (int(r.ent_ti), str(r.code6).zfill(6))
            if k not in pairs:
                pairs[k] = (str(r.ent_date), int(r.j))
                need_d.add(str(r.ent_date))
                need_c.add(k[1])
    bars_5m = w1lib.load_5m_union_for_pairs(need_d, need_c) if pairs else {}
    ovr_0, ovr_30, has_5m, slip_map = {}, {}, {}, {}
    for (et, c6), (dk, mj) in pairs.items():
        ao_ent = eng.lookup_open_px_strict(px, et, mj)
        b = bars_5m.get((dk, c6))
        if b is not None and float(b["open"][0]) > 0:
            px_0935 = float(b["open"][1]) * (ao_ent / float(b["open"][0]))
            ovr_0[(et, c6)] = px_0935
            ovr_30[(et, c6)] = px_0935 * 1.003
            has_5m[(et, c6)] = True
            slip_map[(et, c6)] = (px_0935 / ao_ent - 1.0) * 10000.0
        else:
            ovr_0[(et, c6)] = ao_ent * 1.003
            ovr_30[(et, c6)] = ao_ent * 1.003 * 1.003
            has_5m[(et, c6)] = False
            slip_map[(et, c6)] = 30.0
    return ovr_0, ovr_30, has_5m, slip_map


def rerun_ex_top_k_1s_w4d(
    main_pool: pd.DataFrame, base_1s_trades: pd.DataFrame, px: dict[str, Any],
    i0: int, i1_cut: int, rt_bps: float, k: int,
    filler_pool: pd.DataFrame | None = None, yield_mode: str = "none",
    eod_main_sig_tis: set[int] | None = None, yield_swap_slip_bps: float = 0.0,
    yield_entry_px_override: dict[tuple[int, str], float] | None = None,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None, excl_924: bool = True,
) -> float:
    """Reference control ONLY: mask top-k realized 1S trades and rerun (supports 09:35 5m override)."""
    if base_1s_trades is None or base_1s_trades.empty or len(base_1s_trades) <= k:
        return 1.0
    drop_ets = set(base_1s_trades.sort_values("ret", ascending=False)["et"].head(k).tolist())
    mp = main_pool[~main_pool["ent_ti"].isin(drop_ets)].copy()
    fp = filler_pool[~filler_pool["ent_ti"].isin(drop_ets)].copy() if (filler_pool is not None and not filler_pool.empty) else filler_pool
    dr, tdf, _ = eng.sim_1slot(
        mp, px, i0, i1_cut, rt_bps, fp, yield_mode, eod_main_sig_tis,
        yield_swap_slip_bps, yield_entry_px_override, exit_cfg_by_branch, avm20_mat, excl_924,
    )
    dates, c300 = px["dates"], px["c300_c"]
    return eng.slice_metrics_full(dates[i0 : i1_cut + 1], dr, c300[i0 : i1_cut + 1], tdf, str(dates[i0]), str(dates[i1_cut]), excl_924)["mult"]


def mc50_w4d(
    main_pool: pd.DataFrame, px: dict[str, Any], lo: str, hi: str, rt_bps: float = 80.0,
    filler_pool: pd.DataFrame | None = None, yield_mode: str = "none",
    eod_main_sig_tis: set[int] | None = None, yield_swap_slip_bps: float = 0.0,
    yield_entry_px_override: dict[tuple[int, str], float] | None = None,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None, ref_mults: list[float] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    """50 staggered start offsets for 1S (supports yield_swap_slip_bps & 09:35 5m override)."""
    dates, c300 = px["dates"], px["c300_c"]
    i0 = int(np.searchsorted(dates, lo, side="left"))
    i1 = int(np.searchsorted(dates, hi, side="right")) - 1
    offs = np.linspace(0, min(99, max(i1 - i0 - 10, 1)), 50, dtype=int) if (i1 - i0) > 150 else np.arange(min(50, max(i1 - i0 - 5, 1)), dtype=int)
    mults: list[float] = []
    for off in offs:
        ts = min(i0 + int(off), i1 - 1)
        dr, tdf, _ = eng.sim_1slot(
            main_pool, px, ts, i1, rt_bps, filler_pool, yield_mode, eod_main_sig_tis,
            yield_swap_slip_bps, yield_entry_px_override, exit_cfg_by_branch, avm20_mat, True,
        )
        mults.append(eng.slice_metrics_full(dates[ts : i1 + 1], dr, c300[ts : i1 + 1], tdf, str(dates[ts]), str(dates[i1]), True)["mult"])
    arr = np.asarray(mults, dtype=np.float64)
    beat = float(np.mean(arr > np.asarray(ref_mults, dtype=np.float64)) * 100.0) if (ref_mults is not None and len(ref_mults) == len(arr)) else 0.0
    return {
        "MC50_Med": round(float(np.median(arr)), 2),
        "MC50_P10": round(float(np.percentile(arr, 10)), 2),
        "MC50_P90": round(float(np.percentile(arr, 90)), 2),
        "Beat_Ref_Pct": round(beat, 1),
    }, mults


def eval_scheme_long_rows(
    pool_ex924: pd.DataFrame, pool_in924: pd.DataFrame, px: dict[str, Any],
    spec: str, group: str,
    filler_ex924: pd.DataFrame | None = None, filler_in924: pd.DataFrame | None = None,
    yield_mode: str = "none", eod_main_sig_tis: set[int] | None = None,
    yield_swap_slip_bps: float = 0.0, yield_entry_px_override: dict[tuple[int, str], float] | None = None,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None, has_5m_map: dict[tuple[int, str], bool] | None = None,
    slip_5m_map: dict[tuple[int, str], float] | None = None,
    comb_priority_merge: bool = False, run_1s: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate a scheme across EW/2S/1S, ex924/incl924, 7 windows, and 4 frictions (80/120/150/200bps)."""
    dates, c300 = px["dates"], px["c300_c"]
    i0_full = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_cut = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    Tw = i1_cut + 1
    rows: list[dict[str, Any]] = []
    art: dict[str, Any] = {"s1_dr_full": {}, "s1_trades": {}, "s1_stats": {}, "swap_diag": []}

    for excl_924 in (True, False):
        pool_df = pool_ex924 if excl_924 else pool_in924
        filler_pool = filler_ex924 if excl_924 else filler_in924
        if filler_pool is not None and not filler_pool.empty:
            if comb_priority_merge:
                mp = pool_df.copy(); mp["score"] = mp["score"] + 10000.0
                comb_pool = pd.concat([mp, filler_pool], ignore_index=True).sort_values(
                    ["ent_ti", "score", "tie", "code6"], ascending=[True, False, False, True], kind="mergesort"
                ).drop_duplicates(["ent_ti", "code6"], keep="first").reset_index(drop=True)
            else:
                main_ets = set(pool_df["ent_ti"].tolist()) if not pool_df.empty else set()
                f_emp = filler_pool[~filler_pool["ent_ti"].isin(main_ets)].copy()
                comb_pool = pd.concat([pool_df, f_emp], ignore_index=True).sort_values(
                    ["ent_ti", "score", "tie", "code6"], ascending=[True, False, False, True], kind="mergesort"
                ).reset_index(drop=True)
        else:
            comb_pool = pool_df

        tcache: dict[Any, Any] = {}
        for bps in eng.FRICTIONS:
            p_ew, ew_df, ew_tr = eng.sim_ew(comb_pool, px, i1_cut, bps, exit_cfg_by_branch, avm20_mat, tcache, excl_924)
            s2_dr, s2_df, s2_raw = eng.sim_2slot(comb_pool, px, i0_full, i1_cut, bps, exit_cfg_by_branch, avm20_mat, tcache, excl_924)

            for wn, lo, hi in W4D_WINDOWS:
                i0_w = int(np.searchsorted(dates, lo, side="left"))
                i1_w = int(np.searchsorted(dates, hi, side="right")) - 1
                m_ew = eng.slice_metrics_full(dates[:Tw], p_ew, c300[:Tw], ew_df, lo, hi, excl_924)
                m_2s = eng.slice_metrics_full(dates[:Tw], s2_dr, c300[:Tw], s2_df, lo, hi, excl_924)
                ew_dx = {k: eng.direct_ex_top_k_ew(ew_tr, dates[:Tw], c300[:Tw], lo, hi, k, excl_924) for k in (1, 3, 5)}
                s2_dx = {k: eng.direct_ex_top_k_2s(s2_raw, dates[:Tw], c300[:Tw], lo, hi, k, excl_924) for k in (1, 3, 5)}
                m_ew = {**m_ew, "direct_ex1": ew_dx[1], "direct_ex3": ew_dx[3], "direct_ex5": ew_dx[5]}
                m_2s = {**m_2s, "direct_ex1": s2_dx[1], "direct_ex3": s2_dx[3], "direct_ex5": s2_dx[5]}

                mode_packs = [
                    ("EW", m_ew, None, {"fill_n": 0, "yield_trig": 0, "yield_exec": 0, "yield_fa": 0, "main_missed": 0, "px_cov": 1.0, "cov_5m_pct": None}),
                    ("2S", m_2s, None, {"fill_n": 0, "yield_trig": 0, "yield_exec": 0, "yield_fa": 0, "main_missed": 0, "px_cov": 1.0, "cov_5m_pct": None}),
                ]
                if run_1s:
                    dr1, t1_df, st1 = eng.sim_1slot(
                        pool_df, px, i0_w, i1_w, bps, filler_pool, yield_mode,
                        eod_main_sig_tis, yield_swap_slip_bps, yield_entry_px_override,
                        exit_cfg_by_branch, avm20_mat, excl_924, close_at_end=(hi == eng.FULL_HI),
                    )
                    m_1s = eng.slice_metrics_full(dates[i0_w : i1_w + 1], dr1, c300[i0_w : i1_w + 1], t1_df, lo, hi, excl_924)
                    cov_5m = None
                    if yield_mode == "causal_eod_0930_override" and has_5m_map is not None and not t1_df.empty:
                        yd = set(t1_df.loc[t1_df["was_yield_exit"], "exit_date"].astype(str))
                        sw = t1_df[(t1_df["src"] == "MAIN") & (t1_df["entry_date"].isin(yd))]
                        if len(sw):
                            cov_5m = round(float(np.mean([has_5m_map.get((int(r.et), str(r.code6)), False) for r in sw.itertuples(index=False)]) * 100.0), 1)
                            if excl_924 and wn == "FULL" and bps == 80.0 and slip_5m_map is not None:
                                art["swap_diag"] = [
                                    {"entry_date": str(r.entry_date), "code6": str(r.code6), "has_5m": bool(has_5m_map.get((int(r.et), str(r.code6)), False)),
                                     "slip_bps": round(float(slip_5m_map.get((int(r.et), str(r.code6)), 30.0)), 1), "ret_pct": round(float(r.ret) * 100.0, 2)}
                                    for r in sw.itertuples(index=False)
                                ]
                    if wn == "FULL":
                        art["s1_dr_full"][(excl_924, bps)] = dr1
                    if wn in ("FULL", "DEV25", "OOS26") and bps in (80.0, 120.0):
                        art["s1_trades"][(excl_924, wn, bps)] = t1_df
                    if wn == "FULL" and bps == 80.0:
                        art["s1_stats"][excl_924] = st1
                    rex3 = None
                    if wn in ("FULL", "OOS26") and bps in (80.0, 120.0):
                        rex3 = rerun_ex_top_k_1s_w4d(
                            pool_df, t1_df, px, i0_w, i1_w, bps, 3, filler_pool, yield_mode,
                            eod_main_sig_tis, yield_swap_slip_bps, yield_entry_px_override,
                            exit_cfg_by_branch, avm20_mat, excl_924,
                        )
                    mode_packs.append((
                        "1S", m_1s, rex3,
                        {"fill_n": st1["n_fill"], "yield_trig": st1["n_yield_triggered"], "yield_exec": st1["n_yield_executed"],
                         "yield_fa": st1["n_yield_false_alarm"], "main_missed": st1["n_main_missed"],
                         "px_cov": st1["yield_coverage"], "cov_5m_pct": cov_5m},
                    ))
                for am, mm, rx3, st_d in mode_packs:
                    rows.append({
                        "group": group, "spec": spec, "alloc_mode": am, "ex924": excl_924,
                        "window": wn, "bps": int(bps), "mult": mm["mult"],
                        "cagr_pct": _calc_cagr_pct(mm["mult"], dates, lo, hi, excl_924),
                        "mdd_pct": mm["mdd_pct"], "calmar": mm["calmar"], "ex300_pct": mm["ex300_pct"],
                        "n": mm["n"], "wr_pct": mm["wr_pct"], "mean_pct": mm["mean_pct"], "med_pct": mm["med_pct"],
                        "direct_ex1": mm["direct_ex1"], "direct_ex3": mm["direct_ex3"], "direct_ex5": mm["direct_ex5"],
                        "rerun_ex3": rx3, **st_d,
                    })
    return rows, art


def _nav_to_slice_metrics(
    dates: np.ndarray, daily_ret: np.ndarray, c300: np.ndarray, lo: str, hi: str, excl_924: bool,
) -> dict[str, Any]:
    mm = eng.slice_metrics_full(dates, daily_ret, c300, pd.DataFrame(), lo, hi, excl_924)
    mm["cagr_pct"] = _calc_cagr_pct(mm["mult"], dates, lo, hi, excl_924)
    return mm


def eval_dual_sleeve_suite(
    px: dict[str, Any],
    main_drs: dict[str, dict[tuple[bool, float], np.ndarray]],
    sub_dr: dict[tuple[bool, float], np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate Dual-Sleeve Independent Accounts (Main 1S + T2_V2 1S) across weights, windows, frictions & rebalance freq."""
    dates, c300 = px["dates"], px["c300_c"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    d_full, c_full = dates[i0_f : i1_f + 1], c300[i0_f : i1_f + 1]
    rows: list[dict[str, Any]] = []
    rebal_cmp: list[dict[str, Any]] = []

    for m_nm, m_map in main_drs.items():
        for w_m, w_s in [(1.00, 0.00), (0.80, 0.20), (0.70, 0.30), (0.50, 0.50), (0.00, 1.00)]:
            spec = f"DUAL_{m_nm}_{int(w_m*100)}_{int(w_s*100)}_T2V2"
            for excl_924 in (True, False):
                for bps in eng.FRICTIONS:
                    dr_m = m_map[(excl_924, bps)]
                    dr_s = sub_dr[(excl_924, bps)]
                    dr_b = eng.sim_dual_sleeve(dr_m, dr_s, w_m, w_s)
                    for wn, lo, hi in W4D_WINDOWS:
                        mm = _nav_to_slice_metrics(d_full, dr_b, c_full, lo, hi, excl_924)
                        rows.append({
                            "group": "W4D_DUAL_SLEEVE", "spec": spec, "alloc_mode": f"DUAL_{int(w_m*100)}_{int(w_s*100)}",
                            "ex924": excl_924, "window": wn, "bps": int(bps),
                            "mult": mm["mult"], "cagr_pct": mm["cagr_pct"], "mdd_pct": mm["mdd_pct"],
                            "calmar": mm["calmar"], "ex300_pct": mm["ex300_pct"],
                            "n": None, "wr_pct": None, "mean_pct": None, "med_pct": None,
                            "direct_ex1": None, "direct_ex3": None, "direct_ex5": None, "rerun_ex3": None,
                            "fill_n": 0, "yield_trig": 0, "yield_exec": 0, "yield_fa": 0,
                            "main_missed": 0, "px_cov": 1.0, "cov_5m_pct": None,
                        })
                    if excl_924 and bps == 80.0 and w_m not in (1.0, 0.0):
                        # Compare daily rebal vs annual rebal vs static zero-rebal
                        mask_924 = ~((d_full >= eng.CUTOFF_924_LO) & (d_full <= eng.CUTOFF_924_HI))
                        r_m_cln = np.where(mask_924, dr_m, 0.0)
                        r_s_cln = np.where(mask_924, dr_s, 0.0)
                        nav_m = np.cumprod(1.0 + r_m_cln)
                        nav_s = np.cumprod(1.0 + r_s_cln)
                        nav_stat = w_m * nav_m + w_s * nav_s
                        dr_stat = np.empty_like(nav_stat)
                        dr_stat[0] = nav_stat[0] - 1.0
                        dr_stat[1:] = nav_stat[1:] / nav_stat[:-1] - 1.0
                        # Annual rebal on first trading day of each year
                        eq_m, eq_s = w_m, w_s
                        dr_ann = np.zeros_like(dr_m)
                        prev_yr = str(d_full[0])[:4]
                        for k in range(len(d_full)):
                            yr_k = str(d_full[k])[:4]
                            if yr_k != prev_yr:
                                tot = eq_m + eq_s
                                eq_m, eq_s = tot * w_m, tot * w_s
                                prev_yr = yr_k
                            tot_prev = eq_m + eq_s
                            eq_m *= (1.0 + r_m_cln[k])
                            eq_s *= (1.0 + r_s_cln[k])
                            dr_ann[k] = (eq_m + eq_s) / max(tot_prev, 1e-12) - 1.0
                        mf_d = _nav_to_slice_metrics(d_full, dr_b, c_full, eng.FULL_LO, eng.FULL_HI, True)
                        mf_a = _nav_to_slice_metrics(d_full, dr_ann, c_full, eng.FULL_LO, eng.FULL_HI, True)
                        mf_n = _nav_to_slice_metrics(d_full, dr_stat, c_full, eng.FULL_LO, eng.FULL_HI, True)
                        mo_d = _nav_to_slice_metrics(d_full, dr_b, c_full, eng.OOS26_LO, eng.OOS26_HI, True)
                        mo_a = _nav_to_slice_metrics(d_full, dr_ann, c_full, eng.OOS26_LO, eng.OOS26_HI, True)
                        rebal_cmp.append({
                            "spec": spec, "daily_FULL": mf_d["mult"], "daily_MDD": mf_d["mdd_pct"], "daily_Calmar": mf_d["calmar"],
                            "daily_OOS26": mo_d["mult"], "annual_FULL": mf_a["mult"], "annual_MDD": mf_a["mdd_pct"],
                            "annual_Calmar": mf_a["calmar"], "annual_OOS26": mo_a["mult"],
                            "static_FULL": mf_n["mult"], "static_MDD": mf_n["mdd_pct"], "static_Calmar": mf_n["calmar"],
                        })
    return rows, rebal_cmp


def run_finalist_mc50_and_decomp(
    px: dict[str, Any],
    finalist_cfgs: list[dict[str, Any]],
    arts: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run De-Cascade decomposition (vs M0) and MC50 (FULL & OOS26 @ 80/120bps) for all W4D finalists."""
    m0_art = arts["M0_L53_BASE"]
    decomp_res: dict[str, Any] = {}
    for cfg in finalist_cfgs:
        nm = cfg["spec"]
        if nm == "M0_L53_BASE":
            continue
        t_cand = arts[nm]["s1_trades"]
        t_base = m0_art["s1_trades"]
        decomp_res[nm] = {
            "FULL_80": eng.decompose_1s_delta(t_base[(True, "FULL", 80.0)], t_cand[(True, "FULL", 80.0)], eng.FULL_LO, eng.FULL_HI, True),
            "DEV25_80": eng.decompose_1s_delta(t_base[(True, "DEV25", 80.0)], t_cand[(True, "DEV25", 80.0)], eng.DEV_LO, eng.DEV_HI, True),
            "OOS26_80": eng.decompose_1s_delta(t_base[(True, "OOS26", 80.0)], t_cand[(True, "OOS26", 80.0)], eng.OOS26_LO, eng.OOS26_HI, True),
            "FULL_120": eng.decompose_1s_delta(t_base[(True, "FULL", 120.0)], t_cand[(True, "FULL", 120.0)], eng.FULL_LO, eng.FULL_HI, True),
        }

    mc50_res: dict[str, Any] = {}
    ref_mults: dict[tuple[str, float], list[float]] = {}
    for cfg in finalist_cfgs:
        nm = cfg["spec"]
        mc50_res[nm] = {}
        for wn, lo, hi in [("FULL", eng.FULL_LO, eng.FULL_HI), ("OOS26", eng.OOS26_LO, eng.OOS26_HI)]:
            for bps in (80.0, 120.0):
                refs = ref_mults.get((wn, bps)) if nm != "M0_L53_BASE" else None
                stat, mults = mc50_w4d(
                    cfg["pool_ex924"], px, lo, hi, bps,
                    cfg.get("filler_ex924"), cfg.get("yield_mode", "none"),
                    cfg.get("eod_sig"), cfg.get("slip_bps", 0.0), cfg.get("ovr"),
                    None, None, refs,
                )
                if nm == "M0_L53_BASE":
                    ref_mults[(wn, bps)] = mults
                    stat["Beat_Ref_Pct"] = 50.0
                mc50_res[nm][f"{wn}_{int(bps)}"] = stat
    return decomp_res, mc50_res


def run_finalist_joint50(
    ctx: dict[str, Any], df_pit: pd.DataFrame, mkt_ctx: dict[str, Any], syn04: Any,
    l53_pool_ex924: pd.DataFrame, m2_pool_ex924: pd.DataFrame,
    eod_l53_sig_tis: set[int], eod_m2_sig_tis: set[int],
    ovr_0: dict[tuple[int, str], float], ovr_30: dict[tuple[int, str], float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Module-level Joint50 and Full-System Joint50 (±10%, 50 draws) for W4D finalists."""
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    dates, c300 = px["dates"], px["c300_c"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    i0_o = int(np.searchsorted(dates, eng.OOS26_LO, side="left"))

    m_dd_df = df.groupby("date", sort=True).agg(ew_dd20=("ew_dd20", "mean"), ew_r5=("ew_r5", "mean")).reset_index()
    m_dd_df["ds"] = m_dd_df["date"].astype(str).str[:10]
    b52 = bun53["b52"]
    ds_all = df["date"].astype(str).str[:10].to_numpy()
    sc52 = bun53["sc52"]
    is_pol_all = b52["br"] == "POL"
    is_t4_all = bun53["is_t4"]

    sc53h_base = bun53["sc53_pol_hyb"]
    veto_base = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
    m_eod_base = np.isfinite(sc53h_base) & (sc53h_base >= 95.0) & (~veto_base) & (ds_all <= eng.FULL_HI)

    def _to_pol_pool(pf: pd.DataFrame, hd: int) -> pd.DataFrame:
        c = pd.DataFrame({
            "sig_date": pf["sig_date"].astype(str).to_numpy(),
            "code6": pf["code6"].astype(str).str.zfill(6).to_numpy(),
            "name": pf["name"].astype(str).to_numpy(),
            "score": pf["score"].to_numpy(np.float64) + 100.0,
            "tie": pf["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4,
            "hold_d": np.int16(hd), "exit_mode": "l52_trail", "branch": "L6_POL_PURE",
            "mkt_yi": pd.Series(pf["sig_date"].astype(str)).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
        })
        return eng.prep_cands_pool(c, px, eng.FULL_HI, excl_924=True)

    # 1) Module-level Joint50 (matching W3)
    def _eval_mod(p: dict[str, float]) -> dict[str, float]:
        hd_p = max(8, int(round(p["pol_hd"])))
        pf, _, _ = syn04.build_l6_pol_pure_candidates(
            eng.FULL_HI, df_pit, px, mkt_ctx,
            dd_thr=-abs(p["pol_dd"]), up_thr=p["pol_up"], ret20_thr=-abs(p["pol_r20"]),
            pos60_thr=p["pol_pos60"], hold_d=hd_p,
        )
        pp = _to_pol_pool(pf, hd_p)
        dd_ok = set(m_dd_df.loc[(m_dd_df["ew_dd20"] > -abs(p["np_dd"])) | (m_dd_df["ew_r5"] >= (p["np_r5_shift"] - 0.05)), "ds"])
        m2p = l53_pool_ex924[(l53_pool_ex924["branch"] == "POL") | (l53_pool_ex924["sig_date"].isin(dd_ok))].copy()
        eod_m2_p = set(df.loc[m_eod_base & (is_pol_all | np.isin(ds_all, list(dd_ok))), "sig_ti"].to_numpy(np.int32).tolist())
        out: dict[str, float] = {}
        cfgs = [
            ("M1_0935", l53_pool_ex924, pp, "causal_eod_0930_override", eod_l53_sig_tis, ovr_0),
            ("M1_0935_S30", l53_pool_ex924, pp, "causal_eod_0930_override", eod_l53_sig_tis, ovr_30),
            ("M2_DD6R5", m2p, None, "none", None, None),
            ("M3_0935", m2p, pp, "causal_eod_0930_override", eod_m2_p, ovr_0),
            ("M4_NOYIELD", l53_pool_ex924, pp, "none", None, None),
        ]
        for k, mp, fp, ym, es, ov in cfgs:
            dr_f, t_f, _ = eng.sim_1slot(mp, px, i0_f, i1_f, 80.0, fp, ym, es, 0.0, ov, None, None, True)
            dr_o, t_o, _ = eng.sim_1slot(mp, px, i0_o, i1_f, 80.0, fp, ym, es, 0.0, ov, None, None, True)
            out[f"{k}_FULL_1S80"] = eng.slice_metrics_full(dates[i0_f : i1_f + 1], dr_f, c300[i0_f : i1_f + 1], t_f, eng.FULL_LO, eng.FULL_HI, True)["mult"]
            out[f"{k}_OOS26_1S80"] = eng.slice_metrics_full(dates[i0_o : i1_f + 1], dr_o, c300[i0_o : i1_f + 1], t_o, eng.OOS26_LO, eng.OOS26_HI, True)["mult"]
        return out

    j50_mod = eng.run_joint50_perturbation(
        _eval_mod,
        {"pol_dd": 0.08, "pol_up": 0.60, "pol_r20": 0.10, "pol_pos60": 0.55, "pol_hd": 15.0, "np_dd": 0.06, "np_r5_shift": 0.05},
        n_draws=50, jitter=0.10, seed=6841,
    )

    # 2) Full-System Joint50 across ALL 5 finalists (perturbing L5.3 core + exit + POL_PURE + NONPOL_DD6R5)
    sys_cnt = [0]
    def _eval_sys(p: dict[str, float]) -> dict[str, float]:
        sys_cnt[0] += 1
        if sys_cnt[0] % 10 == 0 or sys_cnt[0] == 1:
            print(f"    [J50_SYS] draw {sys_cnt[0]}/51...", flush=True)
        veto_p = (bun53["ta_d"]["mkt"] >= 13000.0 * p["m_mkt"]) & (bun53["ta_d"]["miss_s"] >= 2.0)
        sc53_p = eng.w0m.exp_lib.apply_l52_variant(df, b52, veto_mask=veto_p, branch_target="NONPOL", mode="non_bumping")
        sc53_h = np.where(is_pol_all & (sc53_p >= 95.0), np.maximum(sc53_p + np.where(is_t4_all, -10.0 * p["m_t4"], 0.0), 95.01), sc53_p)
        c_l53 = eng.build_l53_cands_df(
            df, mkt_map, sc53_h, b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"],
            eng.FULL_HI, sweet_lo=-2.0 * p["m_sw"], sweet_hi=4.5 * p["m_sw"],
        )
        p_l53 = eng.prep_cands_pool(c_l53, px, eng.FULL_HI, excl_924=True)
        dd_ok = set(m_dd_df.loc[(m_dd_df["ew_dd20"] > -abs(p["np_dd"])) | (m_dd_df["ew_r5"] >= (p["np_r5_shift"] - 0.05)), "ds"])
        p_m2 = p_l53[(p_l53["branch"] == "POL") | (p_l53["sig_date"].isin(dd_ok))].copy()

        veto_a = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
        m_e1 = np.isfinite(sc53_h) & (sc53_h >= 95.0) & (~veto_a) & (ds_all <= eng.FULL_HI)
        eod_1 = set(df.loc[m_e1, "sig_ti"].to_numpy(np.int32).tolist())
        eod_2 = set(df.loc[m_e1 & (is_pol_all | np.isin(ds_all, list(dd_ok))), "sig_ti"].to_numpy(np.int32).tolist())

        hd_p = max(8, int(round(p["pol_hd"])))
        pf, _, _ = syn04.build_l6_pol_pure_candidates(
            eng.FULL_HI, df_pit, px, mkt_ctx,
            dd_thr=-abs(p["pol_dd"]), up_thr=p["pol_up"], ret20_thr=-abs(p["pol_r20"]),
            pos60_thr=p["pol_pos60"], hold_d=hd_p,
        )
        pp = _to_pol_pool(pf, hd_p)
        ex_c = {"mode": "trail", "pk_thr": 0.20 * p["m_pk"], "dd_thr": 0.09 * p["m_dd"]}
        ex_map = {br: ex_c for br in ("POL", "SG", "PB", "US", "L6_POL_PURE")}
        out: dict[str, float] = {}
        cfgs = [
            ("M0_BASE", p_l53, None, "none", None, None),
            ("M1_0935", p_l53, pp, "causal_eod_0930_override", eod_1, ovr_0),
            ("M2_DD6R5", p_m2, None, "none", None, None),
            ("M3_0935", p_m2, pp, "causal_eod_0930_override", eod_2, ovr_0),
            ("M4_NOYIELD", p_l53, pp, "none", None, None),
        ]
        for k, mp, fp, ym, es, ov in cfgs:
            dr_f, t_f, _ = eng.sim_1slot(mp, px, i0_f, i1_f, 80.0, fp, ym, es, 0.0, ov, ex_map, None, True)
            dr_o, t_o, _ = eng.sim_1slot(mp, px, i0_o, i1_f, 80.0, fp, ym, es, 0.0, ov, ex_map, None, True)
            out[f"{k}_FULL_1S80"] = eng.slice_metrics_full(dates[i0_f : i1_f + 1], dr_f, c300[i0_f : i1_f + 1], t_f, eng.FULL_LO, eng.FULL_HI, True)["mult"]
            out[f"{k}_OOS26_1S80"] = eng.slice_metrics_full(dates[i0_o : i1_f + 1], dr_o, c300[i0_o : i1_f + 1], t_o, eng.OOS26_LO, eng.OOS26_HI, True)["mult"]
        return out

    j50_sys = eng.run_joint50_perturbation(
        _eval_sys,
        {
            "m_mkt": 1.0, "m_t4": 1.0, "m_sw": 1.0, "m_pk": 1.0, "m_dd": 1.0,
            "pol_dd": 0.08, "pol_up": 0.60, "pol_r20": 0.10, "pol_pos60": 0.55, "pol_hd": 15.0,
            "np_dd": 0.06, "np_r5_shift": 0.05,
        },
        n_draws=50, jitter=0.10, seed=6842,
    )
    return j50_mod, j50_sys


def main() -> None:
    t0 = time.time()
    print("[W4D] Loading unified mother panel & verifying trunc24...", flush=True)
    ctx = eng.load_unified_mother_and_px(eng.FULL_HI, verify_trunc24=True, build_avm20=True)
    df, px, bun53, mkt_map, avm20 = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"], ctx["avm20_mat"]
    b52, sc53h = bun53["b52"], bun53["sc53_pol_hyb"]

    l53_cands = eng.build_l53_cands_df(df, mkt_map, sc53h, b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"], eng.FULL_HI)
    l53_ex = eng.prep_cands_pool(l53_cands, px, eng.FULL_HI, excl_924=True)
    l53_in = eng.prep_cands_pool(l53_cands, px, eng.FULL_HI, excl_924=False)

    ds_all = df["date"].astype(str).str[:10].to_numpy()
    veto_arr = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
    m_eod = np.isfinite(sc53h) & (sc53h >= 95.0) & (~veto_arr) & (ds_all <= eng.FULL_HI)
    eod_l53 = set(df.loc[m_eod, "sig_ti"].to_numpy(np.int32).tolist())

    m_dd = df.groupby("date", sort=True).agg(ew_dd20=("ew_dd20", "mean"), ew_r5=("ew_r5", "mean")).reset_index()
    dd_ok_dates = set(m_dd.loc[(m_dd["ew_dd20"] > -0.06) | (m_dd["ew_r5"] >= 0.0), "date"].astype(str).str[:10])
    m2_ex = l53_ex[(l53_ex["branch"] == "POL") | (l53_ex["sig_date"].isin(dd_ok_dates))].copy()
    m2_in = l53_in[(l53_in["branch"] == "POL") | (l53_in["sig_date"].isin(dd_ok_dates))].copy()
    m_eod_m2 = m_eod & ((b52["br"] == "POL") | np.isin(ds_all, list(dd_ok_dates)))
    eod_m2 = set(df.loc[m_eod_m2, "sig_ti"].to_numpy(np.int32).tolist())

    inst02 = _load_mod("inst02_w4d", RD067_DIR / "02_l6_inst_engine.py")
    syn04 = _load_mod("syn04_w4d", RD067_DIR / "04_l60_synthesizer.py")
    df_pit, _, mkt_ctx = inst02.load_all_pit_data(eng.FULL_HI)
    pol_full, _, _ = syn04.build_l6_pol_pure_candidates(eng.FULL_HI, df_pit, px, mkt_ctx)
    pol_tr, _, _ = syn04.build_l6_pol_pure_candidates(eng.IS_HI)
    f_s = pol_full[pol_full["sig_date"] <= eng.IS_HI].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    t_s = pol_tr.sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(f_s) == len(t_s) and float(np.max(np.abs(f_s["score"].to_numpy(np.float64) - t_s["score"].to_numpy(np.float64)))) == 0.0

    pol_c = pd.DataFrame({
        "sig_date": pol_full["sig_date"].astype(str).to_numpy(),
        "code6": pol_full["code6"].astype(str).str.zfill(6).to_numpy(),
        "name": pol_full["name"].astype(str).to_numpy(),
        "score": pol_full["score"].to_numpy(np.float64) + 100.0,
        "tie": pol_full["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4,
        "hold_d": np.int16(15), "exit_mode": "l52_trail", "branch": "L6_POL_PURE",
        "mkt_yi": pd.Series(pol_full["sig_date"].astype(str)).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
    })
    pol_ex = eng.prep_cands_pool(pol_c, px, eng.FULL_HI, excl_924=True)
    pol_in = eng.prep_cands_pool(pol_c, px, eng.FULL_HI, excl_924=False)

    w2b = _load_mod("w2b_w4d", RD068_DIR / "w2b_era_clash.py")
    t2_raw = w2b.build_t2_v2_spec(df, mkt_map)
    t2_ex = eng.prep_cands_pool(t2_raw, px, eng.FULL_HI, excl_924=True)
    t2_in = eng.prep_cands_pool(t2_raw, px, eng.FULL_HI, excl_924=False)

    pb15_ex = l53_ex.copy(); pb15_ex.loc[pb15_ex["branch"] == "PB", "hold_d"] = np.int16(15)
    pb15_in = l53_in.copy(); pb15_in.loc[pb15_in["branch"] == "PB", "hold_d"] = np.int16(15)
    bo_cfg = {"mode": "trail", "blowoff": "both", "bo_pk": 0.10, "bo_avm": 2.0, "bo_shad": 0.04, "bo_clv": 0.40}

    awh_raw = bld.build_rd064_awh_l53_specs(bun53, px, mkt_map, eng.FULL_HI)["RD064_AWH_RE_W8_13_20T_ALL"]
    awh_ex = eng.prep_cands_pool(awh_raw, px, eng.FULL_HI, excl_924=True)
    awh_in = eng.prep_cands_pool(awh_raw, px, eng.FULL_HI, excl_924=False)

    print("[W4D] Preloading 5m 09:35 overrides...", flush=True)
    ovr_0, ovr_30, has_5m, slip_5m = build_5m_overrides(px, l53_in, m2_in)

    finalist_cfgs = [
        {"spec": "M0_L53_BASE", "pool_ex924": l53_ex, "pool_in924": l53_in, "filler_ex924": None, "filler_in924": None, "yield_mode": "none", "eod_sig": None, "slip_bps": 0.0, "ovr": None},
        {"spec": "M1_0935_5M", "pool_ex924": l53_ex, "pool_in924": l53_in, "filler_ex924": pol_ex, "filler_in924": pol_in, "yield_mode": "causal_eod_0930_override", "eod_sig": eod_l53, "slip_bps": 0.0, "ovr": ovr_0},
        {"spec": "M1_0935_5M_SLIP30", "pool_ex924": l53_ex, "pool_in924": l53_in, "filler_ex924": pol_ex, "filler_in924": pol_in, "yield_mode": "causal_eod_0930_override", "eod_sig": eod_l53, "slip_bps": 0.0, "ovr": ovr_30},
        {"spec": "M1_0925_SLIP30", "pool_ex924": l53_ex, "pool_in924": l53_in, "filler_ex924": pol_ex, "filler_in924": pol_in, "yield_mode": "causal_eod_same0925", "eod_sig": eod_l53, "slip_bps": 30.0, "ovr": None},
        {"spec": "M2_NONPOL_DD6R5", "pool_ex924": m2_ex, "pool_in924": m2_in, "filler_ex924": None, "filler_in924": None, "yield_mode": "none", "eod_sig": None, "slip_bps": 0.0, "ovr": None},
        {"spec": "M3_0935_5M", "pool_ex924": m2_ex, "pool_in924": m2_in, "filler_ex924": pol_ex, "filler_in924": pol_in, "yield_mode": "causal_eod_0930_override", "eod_sig": eod_m2, "slip_bps": 0.0, "ovr": ovr_0},
        {"spec": "M3_0935_5M_SLIP30", "pool_ex924": m2_ex, "pool_in924": m2_in, "filler_ex924": pol_ex, "filler_in924": pol_in, "yield_mode": "causal_eod_0930_override", "eod_sig": eod_m2, "slip_bps": 0.0, "ovr": ovr_30},
        {"spec": "M4_NOYIELD", "pool_ex924": l53_ex, "pool_in924": l53_in, "filler_ex924": pol_ex, "filler_in924": pol_in, "yield_mode": "none", "eod_sig": None, "slip_bps": 0.0, "ovr": None},
    ]

    all_rows: list[dict[str, Any]] = []
    fin_arts: dict[str, dict[str, Any]] = {}
    dec_checks: dict[str, Any] = {}
    print("[W4D 1/4] Running W4D_1S_FINALISTS...", flush=True)
    for cfg in finalist_cfgs:
        r_list, art = eval_scheme_long_rows(
            cfg["pool_ex924"], cfg["pool_in924"], px, cfg["spec"], "W4D_1S_FINALISTS",
            cfg["filler_ex924"], cfg["filler_in924"], cfg["yield_mode"], cfg["eod_sig"],
            cfg["slip_bps"], cfg["ovr"], None, None, has_5m, slip_5m, False, True,
        )
        all_rows.extend(r_list)
        fin_arts[cfg["spec"]] = art
        dec_checks[cfg["spec"]] = eng.verify_trades_decimal_parity(art["s1_trades"][(True, "FULL", 80.0)], px)
        assert dec_checks[cfg["spec"]]["n_entry_violations"] == 0 and dec_checks[cfg["spec"]]["n_exit_violations"] == 0

    print("[W4D 2/4] Running W4D_2SLOT_BENCHMARKS...", flush=True)
    b2s_cfgs = [
        ("B2S_L53", l53_ex, l53_in, None, None, None, None, False),
        ("B2S_L53_T2V2_FILL", l53_ex, l53_in, t2_ex, t2_in, None, None, False),
        ("B2S_L53_T2V2_PRIO", l53_ex, l53_in, t2_ex, t2_in, None, None, True),
        ("B2S_L53_PB15_BO", pb15_ex, pb15_in, None, None, {"PB": bo_cfg}, avm20, False),
        ("B2S_L53_AWH", awh_ex, awh_in, None, None, None, None, False),
        ("B2S_L53_POLPURE", l53_ex, l53_in, pol_ex, pol_in, None, None, False),
    ]
    for nm, px_e, px_i, fl_e, fl_i, ex_c, av_m, c_prio in b2s_cfgs:
        r_list, _ = eval_scheme_long_rows(
            px_e, px_i, px, nm, "W4D_2SLOT_BENCHMARKS", fl_e, fl_i,
            "none", None, 0.0, None, ex_c, av_m, None, None, c_prio, False,
        )
        all_rows.extend(r_list)

    print("[W4D 3/4] Running W4D_DUAL_SLEEVE_INDEPENDENT_ACCOUNTS...", flush=True)
    _, t2_art = eval_scheme_long_rows(t2_ex, t2_in, px, "T2_V2_DD6R5_17T_5D", "W4D_SUB_STANDALONE")
    dec_checks["T2_V2_STANDALONE"] = eng.verify_trades_decimal_parity(t2_art["s1_trades"][(True, "FULL", 80.0)], px)
    assert dec_checks["T2_V2_STANDALONE"]["n_entry_violations"] == 0 and dec_checks["T2_V2_STANDALONE"]["n_exit_violations"] == 0
    main_drs = {
        "M0": fin_arts["M0_L53_BASE"]["s1_dr_full"],
        "M1": fin_arts["M1_0935_5M"]["s1_dr_full"],
        "M2": fin_arts["M2_NONPOL_DD6R5"]["s1_dr_full"],
        "M3": fin_arts["M3_0935_5M"]["s1_dr_full"],
    }
    dual_rows, dual_rebal_cmp = eval_dual_sleeve_suite(px, main_drs, t2_art["s1_dr_full"])
    all_rows.extend(dual_rows)

    print("[W4D 4/4] Running De-Cascade, MC50 & Joint50 (Module + Full-System)...", flush=True)
    decomp_res, mc50_res = run_finalist_mc50_and_decomp(px, finalist_cfgs, fin_arts)
    j50_mod, j50_sys = run_finalist_joint50(ctx, df_pit, mkt_ctx, syn04, l53_ex, m2_ex, eod_l53, eod_m2, ovr_0, ovr_30)

    df_lb = pd.DataFrame(all_rows)
    # Attach De-Cascade, MC50 & Joint50 fields on matching rows (1S ex924=True FULL/OOS26 80/120bps)
    j50_m_map = {"M1_0935_5M": "M1_0935", "M1_0935_5M_SLIP30": "M1_0935_S30", "M2_NONPOL_DD6R5": "M2_DD6R5", "M3_0935_5M": "M3_0935", "M4_NOYIELD": "M4_NOYIELD"}
    j50_s_map = {"M0_L53_BASE": "M0_BASE", "M1_0935_5M": "M1_0935", "M2_NONPOL_DD6R5": "M2_DD6R5", "M3_0935_5M": "M3_0935", "M4_NOYIELD": "M4_NOYIELD"}
    for col in ("total_ratio_vs_m0", "same_exit_ratio", "filler_ratio", "cascade_shift_ratio", "zero_clock_cascade", "mc50_med", "mc50_p10", "mc50_p90", "mc50_beat_m0_pct", "j50_mod_med", "j50_mod_p10", "j50_mod_ret_pct", "j50_sys_med", "j50_sys_p10", "j50_sys_ret_pct"):
        df_lb[col] = None
    for idx, row in df_lb.iterrows():
        if row["group"] != "W4D_1S_FINALISTS" or row["alloc_mode"] != "1S" or (not row["ex924"]):
            continue
        sp, wn, bp = row["spec"], row["window"], int(row["bps"])
        if sp in decomp_res and f"{wn}_{bp}" in decomp_res[sp]:
            dc = decomp_res[sp][f"{wn}_{bp}"]
            df_lb.at[idx, "total_ratio_vs_m0"] = dc["total_ratio"]
            df_lb.at[idx, "same_exit_ratio"] = dc["same_trade_exit_ratio"]
            df_lb.at[idx, "filler_ratio"] = dc["filler_additive_ratio"]
            df_lb.at[idx, "cascade_shift_ratio"] = dc["clock_cascade_shift_ratio"]
            df_lb.at[idx, "zero_clock_cascade"] = dc["zero_clock_cascade"]
        if sp in mc50_res and f"{wn}_{bp}" in mc50_res[sp]:
            mc = mc50_res[sp][f"{wn}_{bp}"]
            df_lb.at[idx, "mc50_med"] = mc["MC50_Med"]
            df_lb.at[idx, "mc50_p10"] = mc["MC50_P10"]
            df_lb.at[idx, "mc50_p90"] = mc["MC50_P90"]
            df_lb.at[idx, "mc50_beat_m0_pct"] = mc["Beat_Ref_Pct"]
        if bp == 80 and wn in ("FULL", "OOS26"):
            if sp in j50_m_map and f"{j50_m_map[sp]}_{wn}_1S80" in j50_mod:
                jm = j50_mod[f"{j50_m_map[sp]}_{wn}_1S80"]
                df_lb.at[idx, "j50_mod_med"] = jm["med"]
                df_lb.at[idx, "j50_mod_p10"] = jm["p10"]
                df_lb.at[idx, "j50_mod_ret_pct"] = jm["retention_pct"]
            if sp in j50_s_map and f"{j50_s_map[sp]}_{wn}_1S80" in j50_sys:
                js = j50_sys[f"{j50_s_map[sp]}_{wn}_1S80"]
                df_lb.at[idx, "j50_sys_med"] = js["med"]
                df_lb.at[idx, "j50_sys_p10"] = js["p10"]
                df_lb.at[idx, "j50_sys_ret_pct"] = js["retention_pct"]

    csv_p = RD068_DIR / "w4d_master_leaderboard.csv"
    df_lb.to_csv(csv_p, index=False)

    # Extract concise summary & trade diagnostics for w4d_finalists.json
    m1_tr = fin_arts["M1_0935_5M"]["s1_trades"][(True, "FULL", 80.0)]
    m3_tr = fin_arts["M3_0935_5M"]["s1_trades"][(True, "FULL", 80.0)]
    m2_tr = fin_arts["M2_NONPOL_DD6R5"]["s1_trades"][(True, "FULL", 80.0)]
    m0_tr = fin_arts["M0_L53_BASE"]["s1_trades"][(True, "FULL", 80.0)]
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb,
        "trunc24": ctx["trunc24"],
        "decimal_checks": dec_checks,
        "decomp_1s": decomp_res,
        "mc50_1s": mc50_res,
        "joint50_module": j50_mod,
        "joint50_system": j50_sys,
        "dual_sleeve_rebal_cmp_80bps": dual_rebal_cmp,
        "m1_swap_diag": fin_arts["M1_0935_5M"]["swap_diag"],
        "m3_swap_diag": fin_arts["M3_0935_5M"]["swap_diag"],
        "m1_fill_trades": m1_tr[m1_tr["src"] == "FILL"].to_dict("records"),
        "m3_fill_trades": m3_tr[m3_tr["src"] == "FILL"].to_dict("records"),
        "m2_dropped_vs_m0": m0_tr[~m0_tr.set_index(["entry_date", "code6"]).index.isin(m2_tr.set_index(["entry_date", "code6"]).index)].to_dict("records"),
        "m2_added_vs_m0": m2_tr[~m2_tr.set_index(["entry_date", "code6"]).index.isin(m0_tr.set_index(["entry_date", "code6"]).index)].to_dict("records"),
        "leaderboard_rows": int(len(df_lb)),
    }
    json_p = RD068_DIR / "w4d_finalists.json"
    json_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[W4D DONE] rows={len(df_lb)} elapsed={payload['elapsed_sec']}s rss={rss_mb}MB -> {csv_p.name}, {json_p.name}", flush=True)


if __name__ == "__main__":
    main()

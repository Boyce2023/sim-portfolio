#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w4b_filler_yield_prio.py — RD068 Wave 4B: Filler, Causal 5m Yield, Hold Sweep, Priority & PB15."""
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


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_polpure_pool(
    ctx: dict[str, Any], syn04: Any, df_pit: pd.DataFrame, mkt_ctx: dict[str, Any],
    hold_d: int = 15, exit_mode: str = "l52_trail",
    dd_thr: float = -0.08, up_thr: float = 0.60, ret20_thr: float = -0.10, pos60_thr: float = 0.55,
    score_offset: float = 100.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build L6_POL_PURE raw DataFrame and strict unified pool."""
    px, mkt_map = ctx["px"], ctx["mkt_map"]
    pf, _, _ = syn04.build_l6_pol_pure_candidates(
        eng.FULL_HI, df_pit, px, mkt_ctx,
        dd_thr=dd_thr, up_thr=up_thr, ret20_thr=ret20_thr, pos60_thr=pos60_thr,
        hold_d=hold_d, exit_mode=exit_mode,
    )
    if pf.empty:
        return pf, pd.DataFrame()
    c = pd.DataFrame({
        "sig_date": pf["sig_date"].astype(str).to_numpy(),
        "code6": pf["code6"].astype(str).str.zfill(6).to_numpy(),
        "name": pf["name"].astype(str).to_numpy(),
        "score": pf["score"].to_numpy(np.float64) + float(score_offset),
        "tie": pf["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4,
        "hold_d": np.int16(hold_d),
        "exit_mode": str(exit_mode),
        "branch": "L6_POL_PURE",
        "mkt_yi": pd.Series(pf["sig_date"].astype(str)).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
    })
    return pf, eng.prep_cands_pool(c, px, eng.FULL_HI, excl_924=True)


def prebuild_5m_maps(l53_pool: pd.DataFrame, px: dict[str, Any]) -> tuple[dict[tuple[int, str], float], dict[tuple[int, str], float], dict[tuple[int, str], dict[str, Any]]]:
    """Preload 5m bars for all L5.3 candidate entries to build exact causal 09:30 VWAP & 09:35 open maps."""
    pairs = set(zip(l53_pool["ent_date"].astype(str), l53_pool["code6"].astype(str)))
    bars = w1lib.load_5m_union_for_pairs({d for d, _ in pairs}, {c for _, c in pairs})
    px_vwap: dict[tuple[int, str], float] = {}
    px_0935: dict[tuple[int, str], float] = {}
    diag: dict[tuple[int, str], dict[str, Any]] = {}
    for r in l53_pool.drop_duplicates(["ent_ti", "code6"]).itertuples(index=False):
        et, mj, dk, c6 = int(r.ent_ti), int(r.j), str(r.ent_date), str(r.code6)
        ao_ent = eng.lookup_open_px_strict(px, et, mj)
        b = bars.get((dk, c6))
        if b is not None and float(b["open"][0]) > 0:
            qr = ao_ent / float(b["open"][0])
            p_vw = float(b["vwap"][0]) * qr
            p_35 = float(b["open"][1]) * qr
            px_vwap[(et, c6)] = p_vw
            px_0935[(et, c6)] = p_35
            diag[(et, c6)] = {
                "has_5m": True, "date": dk, "code6": c6, "ao_0925": round(ao_ent, 4),
                "open0": round(float(b["open"][0]), 4), "vwap0_0930": round(p_vw, 4),
                "open1_0935": round(p_35, 4),
                "slip_vwap_bps": round((p_vw / ao_ent - 1.0) * 10000.0, 2),
                "slip_0935_bps": round((p_35 / ao_ent - 1.0) * 10000.0, 2),
            }
        else:
            px_vwap[(et, c6)] = ao_ent * 1.003
            px_0935[(et, c6)] = ao_ent * 1.003
            diag[(et, c6)] = {
                "has_5m": False, "date": dk, "code6": c6, "ao_0925": round(ao_ent, 4),
                "vwap0_0930": round(ao_ent * 1.003, 4), "open1_0935": round(ao_ent * 1.003, 4),
                "slip_vwap_bps": 30.0, "slip_0935_bps": 30.0,
            }
    return px_vwap, px_0935, diag


def apply_extra_slip(px_map: dict[tuple[int, str], float] | None, extra_bps: float) -> dict[tuple[int, str], float] | None:
    if px_map is None or extra_bps == 0.0:
        return px_map
    fac = 1.0 + float(extra_bps) / 10000.0
    return {k: float(v) * fac for k, v in px_map.items()}


def rerun_ex_k_with_override(
    main_pool: pd.DataFrame, base_1s_trades: pd.DataFrame, px: dict[str, Any],
    i0: int, i1_cut: int, rt_bps: float, k: int,
    filler_pool: pd.DataFrame | None, yield_mode: str,
    eod_sig_tis: set[int] | None, slip_bps: float,
    px_override: dict[tuple[int, str], float] | None,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None,
    avm20_mat: np.ndarray | None,
) -> float:
    if base_1s_trades.empty or len(base_1s_trades) <= k:
        return 1.0
    drop_ets = set(base_1s_trades.sort_values("ret", ascending=False)["et"].head(k).tolist())
    mp = main_pool[~main_pool["ent_ti"].isin(drop_ets)].copy()
    fp = filler_pool[~filler_pool["ent_ti"].isin(drop_ets)].copy() if (filler_pool is not None and not filler_pool.empty) else filler_pool
    dr, tdf, _ = eng.sim_1slot(
        mp, px, i0, i1_cut, rt_bps, fp, yield_mode, eod_sig_tis,
        slip_bps, px_override, exit_cfg_by_branch, avm20_mat, True,
    )
    dates, c300 = px["dates"], px["c300_c"]
    return eng.slice_metrics_full(dates[i0 : i1_cut + 1], dr, c300[i0 : i1_cut + 1], tdf, str(dates[i0]), str(dates[i1_cut]), True)["mult"]


def mc50_with_override(
    main_pool: pd.DataFrame, px: dict[str, Any], lo: str, hi: str, rt_bps: float = 80.0,
    filler_pool: pd.DataFrame | None = None, yield_mode: str = "none",
    eod_sig_tis: set[int] | None = None, slip_bps: float = 0.0,
    px_override: dict[tuple[int, str], float] | None = None,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None, ref_mults: list[float] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    dates, c300 = px["dates"], px["c300_c"]
    i0 = int(np.searchsorted(dates, lo, side="left"))
    i1 = int(np.searchsorted(dates, hi, side="right")) - 1
    offs = np.linspace(0, min(99, max(i1 - i0 - 10, 1)), 50, dtype=int) if (i1 - i0) > 150 else np.arange(min(50, max(i1 - i0 - 5, 1)), dtype=int)
    mults: list[float] = []
    for off in offs:
        ts = min(i0 + int(off), i1 - 1)
        dr, tdf, _ = eng.sim_1slot(
            main_pool, px, ts, i1, rt_bps, filler_pool, yield_mode,
            eod_sig_tis, slip_bps, px_override, exit_cfg_by_branch, avm20_mat, True,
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


def eval_spec_full(
    main_pool: pd.DataFrame, px: dict[str, Any], label: str, group: str,
    filler_pool: pd.DataFrame | None = None, yield_mode: str = "none",
    eod_sig_tis: set[int] | None = None, swap_slip_bps: float = 0.0,
    px_override: dict[tuple[int, str], float] | None = None,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None,
    base_1s_trades: pd.DataFrame | None = None,
    base_mc50_full: list[float] | None = None,
    run_mc50: bool = True,
    assert_yield_trig: bool = False,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], dict[str, Any]]:
    base_ym = "causal_eod_same0925" if yield_mode == "causal_eod_0930_override" else yield_mode
    row, art_trades, st_full = eng.evaluate_full_report(
        main_pool, px, label, group, filler_pool=filler_pool, yield_mode=base_ym,
        eod_main_sig_tis=eod_sig_tis, yield_swap_slip_bps=0.0 if px_override is not None else swap_slip_bps,
        exit_cfg_by_branch=exit_cfg_by_branch, avm20_mat=avm20_mat, include_rerun_ex3=True,
    )
    row["YieldMode"] = yield_mode
    row["SwapSlipBps"] = float(swap_slip_bps)
    dates, c300 = px["dates"], px["c300_c"]
    if px_override is not None and yield_mode == "causal_eod_0930_override":
        for bps in eng.FRICTIONS:
            bt = f"{int(bps)}"
            for wn, lo, hi in eng.WINDOWS_ALL:
                i0_w = int(np.searchsorted(dates, lo, side="left"))
                i1_w = int(np.searchsorted(dates, hi, side="right")) - 1
                dr1, t1_df, st1 = eng.sim_1slot(
                    main_pool, px, i0_w, i1_w, bps, filler_pool, yield_mode,
                    eod_sig_tis, 0.0, px_override, exit_cfg_by_branch, avm20_mat, True,
                    close_at_end=(hi == eng.FULL_HI),
                )
                assert st1["yield_coverage"] == 1.0, f"YIELD_COV_FAIL {label}: {st1}"
                m1 = eng.slice_metrics_full(dates[i0_w : i1_w + 1], dr1, c300[i0_w : i1_w + 1], t1_df, lo, hi, True)
                for k_m, k_r in [("mult", "mult"), ("ex300_pct", "ex300"), ("mdd_pct", "mdd"), ("wr_pct", "wr"), ("mean_pct", "mean"), ("n", "n")]:
                    row[f"{wn}_1S{bt}_{k_r}"] = m1[k_m]
                if wn in ("DEV25", "OOS26", "FULL") and bps in (80.0, 120.0):
                    row[f"{wn}_1S{bt}_dEx1"] = m1["direct_ex1"]
                    row[f"{wn}_1S{bt}_dEx3"] = m1["direct_ex3"]
                    row[f"{wn}_1S{bt}_dEx5"] = m1["direct_ex5"]
                if bps == 80.0 and wn == "FULL":
                    art_trades["s1_80_full"] = t1_df
                    st_full = st1
                    row.update({
                        "1S_Yield_Trig": st1["n_yield_triggered"], "1S_Yield_Exec": st1["n_yield_executed"],
                        "1S_Yield_FalseAlarm": st1["n_yield_false_alarm"], "1S_Main_Missed": st1["n_main_missed"],
                        "1S_Fill_N": st1["n_fill"], "1S_Px_Cov": st1["yield_coverage"],
                        "FULL_1S80_calmar": m1["calmar"],
                        "FULL_1S80_rerunEx3": rerun_ex_k_with_override(
                            main_pool, t1_df, px, i0_w, i1_w, 80.0, 3, filler_pool, yield_mode,
                            eod_sig_tis, 0.0, px_override, exit_cfg_by_branch, avm20_mat,
                        ),
                    })
                if bps == 80.0 and wn == "OOS26":
                    art_trades["s1_80_oos26"] = t1_df
    assert row["1S_Px_Cov"] == 1.0, f"COV_FAIL {label}: {row['1S_Px_Cov']}"
    if assert_yield_trig:
        assert row["1S_Yield_Trig"] > 0, f"ZERO_YIELD_TRIGGER {label}"
    dec = eng.verify_trades_decimal_parity(art_trades["s1_80_full"], px)
    assert dec["n_entry_violations"] == 0 and dec["n_exit_violations"] == 0, f"DEC_VIOL {label}: {dec}"
    row["Decimal_Viol"] = 0
    if base_1s_trades is not None:
        dc = eng.decompose_1s_delta(base_1s_trades, art_trades["s1_80_full"])
        row.update({
            "Decomp_TotalRatio": dc["total_ratio"], "Decomp_SameExitRatio": dc["same_trade_exit_ratio"],
            "Decomp_FillerRatio": dc["filler_additive_ratio"], "Decomp_CascadeRatio": dc["clock_cascade_shift_ratio"],
            "Decomp_ZeroCascade": dc["zero_clock_cascade"],
        })
    if run_mc50:
        mc, _ = mc50_with_override(
            main_pool, px, eng.FULL_LO, eng.FULL_HI, 80.0, filler_pool, yield_mode,
            eod_sig_tis, 0.0 if px_override is not None else swap_slip_bps,
            px_override, exit_cfg_by_branch, avm20_mat, base_mc50_full,
        )
        row["MC50_Med"] = mc["MC50_Med"]
        row["MC50_P10"] = mc["MC50_P10"]
        row["MC50_Beat_Base_Pct"] = mc["Beat_Ref_Pct"]
    return row, art_trades, st_full


def collect_filler_yield_details(
    spec_label: str, s1_trades: pd.DataFrame, px: dict[str, Any],
    name_map: dict[str, str], diag_5m: dict[tuple[int, str], dict[str, Any]],
    main_pool: pd.DataFrame, filler_pool: pd.DataFrame, yield_mode: str,
    eod_sig_tis: set[int] | None, px_override: dict[tuple[int, str], float] | None,
    fill_exit_mode: str = "l52_trail",
) -> list[dict[str, Any]]:
    """Extract every filler trade, yield exit, and swapped-in L5.3 entry with 80/120/150/200bps returns."""
    if s1_trades.empty:
        return []
    dates = px["dates"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    rets_by_bps: dict[int, dict[tuple[int, str], float]] = {}
    for bps in eng.FRICTIONS:
        _, tf, _ = eng.sim_1slot(
            main_pool, px, i0_f, i1_f, bps, filler_pool, yield_mode,
            eod_sig_tis, 0.0, px_override, None, None, True,
        )
        rets_by_bps[int(bps)] = {(int(r.et), str(r.code6)): float(r.ret) for r in tf.itertuples(index=False)}

    fills = s1_trades[s1_trades["src"] == "FILL"].copy()
    yld_ex_dates = set(fills.loc[fills["was_yield_exit"], "exit_date"].astype(str))
    swaps = s1_trades[(s1_trades["src"] == "MAIN") & (s1_trades["entry_date"].isin(yld_ex_dates))].copy()
    focus = pd.concat([fills.assign(role="FILL"), swaps.assign(role="SWAP_IN_MAIN")], ignore_index=True)
    rows: list[dict[str, Any]] = []
    for r in focus.itertuples(index=False):
        et, ex_t, mj, c6 = int(r.et), int(r.ex_t), int(r.j), str(r.code6)
        ao_ent = eng.lookup_open_px_strict(px, et, mj)
        use_close = (ex_t == i1_f) or (r.role == "FILL" and fill_exit_mode == "close_n" and not bool(r.was_yield_exit))
        ex_px = float(px["ac_ff"][ex_t, mj]) if use_close else eng.lookup_open_px_strict(px, ex_t, mj)
        d5 = diag_5m.get((et, c6), {})
        used_px = px_override[(et, c6)] if (px_override is not None and r.role == "SWAP_IN_MAIN" and (et, c6) in px_override) else ao_ent
        rows.append({
            "Spec": spec_label, "Role": r.role, "Branch": str(r.branch), "Code6": c6,
            "Name": name_map.get(c6, ""), "EntryDate": str(r.entry_date), "ExitDate": str(r.exit_date),
            "HoldDays": int(ex_t - et), "WasYieldExit": bool(r.was_yield_exit),
            "Px_0925_Open": round(ao_ent, 4),
            "Px_5m_0930_VWAP": d5.get("vwap0_0930"),
            "Px_5m_0935_Open": d5.get("open1_0935"),
            "Slip_0935_Bps": d5.get("slip_0935_bps"),
            "Px_Entry_Used": round(float(used_px), 4),
            "Px_Exit": round(ex_px, 4),
            "Ret80_Pct": round(rets_by_bps[80].get((et, c6), float(r.ret)) * 100.0, 2),
            "Ret120_Pct": round(rets_by_bps[120].get((et, c6), 0.0) * 100.0, 2),
            "Ret150_Pct": round(rets_by_bps[150].get((et, c6), 0.0) * 100.0, 2),
            "Ret200_Pct": round(rets_by_bps[200].get((et, c6), 0.0) * 100.0, 2),
        })
    return rows


def run_exp1_causal_0935_5m(
    ctx: dict[str, Any], syn04: Any, df_pit: pd.DataFrame, mkt_ctx: dict[str, Any],
    l53_pool: pd.DataFrame, eod_sig_tis: set[int],
    px_vwap: dict[tuple[int, str], float], px_0935: dict[tuple[int, str], float],
    diag_5m: dict[tuple[int, str], dict[str, Any]], name_map: dict[str, str],
    base_trades: dict[str, pd.DataFrame], base_mc50_full: list[float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    print("\n=== EXP 1: W4B_L53_PLUS_POLPURE_CAUSAL_0935_5M ===", flush=True)
    px = ctx["px"]
    pol_full, pol_pool = build_polpure_pool(ctx, syn04, df_pit, mkt_ctx, 15, "l52_trail")
    pol_tr, _, _ = syn04.build_l6_pol_pure_candidates(eng.IS_HI)
    f_s = pol_full[pol_full["sig_date"] <= eng.IS_HI].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    t_s = pol_tr.sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(f_s) == len(t_s), f"POLPURE_TRUNC24_LEN: {len(f_s)} vs {len(t_s)}"
    t_diff = float(np.max(np.abs(f_s["score"].to_numpy(np.float64) - t_s["score"].to_numpy(np.float64))))
    assert t_diff == 0.0, f"POLPURE_TRUNC24_DRIFT: {t_diff}"
    name_map.update(dict(zip(pol_full["code6"].astype(str).str.zfill(6), pol_full["name"].astype(str))))

    configs = [
        ("E1_NOYIELD", "none", None, 0.0, None, False),
        ("E1_NO_SAMEDAY_SWAP", "causal_eod_no_sameday_swap", eod_sig_tis, 0.0, None, True),
        ("E1_CAUSAL_0925_THEO", "causal_eod_same0925", eod_sig_tis, 0.0, None, True),
        ("E1_CAUSAL_0925_SLIP30", "causal_eod_same0925", eod_sig_tis, 30.0, None, True),
        ("E1_CAUSAL_0925_SLIP50", "causal_eod_same0925", eod_sig_tis, 50.0, None, True),
        ("E1_CAUSAL_5M_0930VWAP_SLIP0", "causal_eod_0930_override", eod_sig_tis, 0.0, px_vwap, True),
        ("E1_CAUSAL_5M_0935_SLIP0", "causal_eod_0930_override", eod_sig_tis, 0.0, px_0935, True),
        ("E1_CAUSAL_5M_0935_SLIP30", "causal_eod_0930_override", eod_sig_tis, 30.0, apply_extra_slip(px_0935, 30.0), True),
        ("E1_CAUSAL_5M_0935_SLIP50", "causal_eod_0930_override", eod_sig_tis, 50.0, apply_extra_slip(px_0935, 50.0), True),
    ]
    rows, details = [], []
    base_1s = base_trades["s1_80_full"]
    for lbl, ym, esig, slip, ovr, atrig in configs:
        r, trs, _ = eval_spec_full(
            l53_pool, px, lbl, "EXP1_CAUSAL_5M", pol_pool, ym, esig, slip, ovr,
            None, None, base_1s, base_mc50_full, True, atrig,
        )
        rows.append(r)
        print(
            f"  [{lbl:28s}] DEV1S={r['DEV25_1S80_mult']:6.2f}x O26_1S={r['OOS26_1S80_mult']:5.2f}x "
            f"FULL_1S(80/120/150/200)={r['FULL_1S80_mult']:.1f}/{r['FULL_1S120_mult']:.1f}/{r['FULL_1S150_mult']:.1f}/{r['FULL_1S200_mult']:.1f}x "
            f"dEx1/3/5={r['FULL_1S80_dEx1']:.1f}/{r['FULL_1S80_dEx3']:.1f}/{r['FULL_1S80_dEx5']:.1f}x "
            f"reEx3={r['FULL_1S80_rerunEx3']:.1f}x fill={r['1S_Fill_N']} yld={r['1S_Yield_Exec']}/{r['1S_Yield_Trig']} fa={r['1S_Yield_FalseAlarm']}",
            flush=True,
        )
        if lbl in ("E1_NOYIELD", "E1_CAUSAL_0925_THEO", "E1_CAUSAL_5M_0930VWAP_SLIP0", "E1_CAUSAL_5M_0935_SLIP0", "E1_CAUSAL_5M_0935_SLIP30", "E1_CAUSAL_5M_0935_SLIP50"):
            details.extend(collect_filler_yield_details(
                lbl, trs["s1_80_full"], px, name_map, diag_5m, l53_pool, pol_pool, ym, esig, ovr,
            ))

    dates = px["dates"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    i0_o = int(np.searchsorted(dates, eng.OOS26_LO, side="left"))
    ovr_s30 = apply_extra_slip(px_0935, 30.0)
    def _eval_j50_e1(p: dict[str, float]) -> dict[str, float]:
        hb_p = max(8, int(round(p["hold_d"])))
        _, pp = build_polpure_pool(ctx, syn04, df_pit, mkt_ctx, hb_p, "l52_trail", -abs(p["dd_abs"]), p["up_thr"], -abs(p["ret20_abs"]), p["pos60_thr"])
        out_m: dict[str, float] = {}
        for tag, ym, ov in [("c0925", "causal_eod_same0925", None), ("m5_0935", "causal_eod_0930_override", px_0935), ("m5_0935_s30", "causal_eod_0930_override", ovr_s30)]:
            dr_f, tf, _ = eng.sim_1slot(l53_pool, px, i0_f, i1_f, 80.0, pp, ym, eod_sig_tis, 0.0, ov, None, None, True)
            dr_o, to, _ = eng.sim_1slot(l53_pool, px, i0_o, i1_f, 80.0, pp, ym, eod_sig_tis, 0.0, ov, None, None, True)
            out_m[f"{tag}_FULL_1S80"] = eng.slice_metrics_full(dates[i0_f : i1_f + 1], dr_f, px["c300_c"][i0_f : i1_f + 1], tf, eng.FULL_LO, eng.FULL_HI, True)["mult"]
            out_m[f"{tag}_OOS26_1S80"] = eng.slice_metrics_full(dates[i0_o : i1_f + 1], dr_o, px["c300_c"][i0_o : i1_f + 1], to, eng.OOS26_LO, eng.OOS26_HI, True)["mult"]
        return out_m
    j50 = _pb_j50_with_beat(_eval_j50_e1, {"dd_abs": 0.08, "up_thr": 0.60, "ret20_abs": 0.10, "pos60_thr": 0.55, "hold_d": 15.0}, 442.31, 6841)
    print(f"  [E1 Joint50] m5_0935_FULL={j50['m5_0935_FULL_1S80']} | m5_0935_s30_FULL={j50['m5_0935_s30_FULL_1S80']} | m5_0935_OOS26={j50['m5_0935_OOS26_1S80']}", flush=True)
    return rows, details, {"trunc24_diff": t_diff, "joint50": j50}


def run_exp2_polpure_hold_sweep(
    ctx: dict[str, Any], syn04: Any, df_pit: pd.DataFrame, mkt_ctx: dict[str, Any],
    l53_pool: pd.DataFrame, eod_sig_tis: set[int],
    px_0935: dict[tuple[int, str], float], diag_5m: dict[tuple[int, str], dict[str, Any]],
    name_map: dict[str, str], base_trades: dict[str, pd.DataFrame], base_mc50_full: list[float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    print("\n=== EXP 2: W4B_POLPURE_HOLD_SWEEP_10_12_15D ===", flush=True)
    px, dates = ctx["px"], ctx["px"]["dates"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    i0_o = int(np.searchsorted(dates, eng.OOS26_LO, side="left"))
    rows, details, j50_map = [], [], {}
    base_1s = base_trades["s1_80_full"]

    for hb in (10, 12, 15):
        for exm in ("l52_trail", "close_n"):
            _, pol_p = build_polpure_pool(ctx, syn04, df_pit, mkt_ctx, hb, exm)
            sa_r, _, _ = eval_spec_full(pol_p, px, f"E2_SA_POLPURE_{hb}D_{exm}", "EXP2_HOLD_SA", run_mc50=False)
            rows.append(sa_r)
            for tag, ym, ov in [("C0925", "causal_eod_same0925", None), ("5M0935", "causal_eod_0930_override", px_0935)]:
                lbl = f"E2_L53_POLPURE_{hb}D_{exm}_{tag}"
                r, trs, _ = eval_spec_full(
                    l53_pool, px, lbl, "EXP2_HOLD_COMB", pol_p, ym, eod_sig_tis,
                    0.0, ov, None, None, base_1s, base_mc50_full, True, True,
                )
                rows.append(r)
                if tag == "5M0935":
                    details.extend(collect_filler_yield_details(
                        lbl, trs["s1_80_full"], px, name_map, diag_5m, l53_pool, pol_p, ym, eod_sig_tis, ov, exm,
                    ))
                    print(
                        f"  [{lbl:36s}] SA_EW={sa_r['FULL_EW80_mult']:.2f}x | "
                        f"DEV1S={r['DEV25_1S80_mult']:6.2f}x O26_1S={r['OOS26_1S80_mult']:4.2f}x "
                        f"FULL_EW={r['FULL_EW80_mult']:.1f}x 2S={r['FULL_2S80_mult']:.1f}x "
                        f"1S(80/120)={r['FULL_1S80_mult']:.1f}/{r['FULL_1S120_mult']:.1f}x "
                        f"dEx3={r['FULL_1S80_dEx3']:.1f}x MC50={r['MC50_Med']:.1f}(beat={r['MC50_Beat_Base_Pct']}%)",
                        flush=True,
                    )

            def _eval_j50_h(p: dict[str, float], _hb: int = hb, _exm: str = exm) -> dict[str, float]:
                hb_j = max(6, int(round(p["hold_d"])))
                _, pp = build_polpure_pool(ctx, syn04, df_pit, mkt_ctx, hb_j, _exm, -abs(p["dd_abs"]), p["up_thr"], -abs(p["ret20_abs"]), p["pos60_thr"])
                dr_f, tf, _ = eng.sim_1slot(l53_pool, px, i0_f, i1_f, 80.0, pp, "causal_eod_0930_override", eod_sig_tis, 0.0, px_0935, None, None, True)
                dr_o, to, _ = eng.sim_1slot(l53_pool, px, i0_o, i1_f, 80.0, pp, "causal_eod_0930_override", eod_sig_tis, 0.0, px_0935, None, None, True)
                return {
                    "FULL_1S80": eng.slice_metrics_full(dates[i0_f : i1_f + 1], dr_f, px["c300_c"][i0_f : i1_f + 1], tf, eng.FULL_LO, eng.FULL_HI, True)["mult"],
                    "OOS26_1S80": eng.slice_metrics_full(dates[i0_o : i1_f + 1], dr_o, px["c300_c"][i0_o : i1_f + 1], to, eng.OOS26_LO, eng.OOS26_HI, True)["mult"],
                }
            j50 = _pb_j50_with_beat(_eval_j50_h, {"dd_abs": 0.08, "up_thr": 0.60, "ret20_abs": 0.10, "pos60_thr": 0.55, "hold_d": float(hb)}, 442.31, 6842 + hb)
            j50_map[f"{hb}D_{exm}"] = j50
            rows[-1]["J50_FULL_1S80_Med"] = j50["FULL_1S80"]["med"]
            rows[-1]["J50_FULL_1S80_P10"] = j50["FULL_1S80"]["p10"]
            rows[-1]["J50_FULL_1S80_RetPct"] = j50["FULL_1S80"]["retention_pct"]
            rows[-1]["J50_Beat_Ref_Pct"] = j50["FULL_1S80"]["beat_ref_pct"]
            rows[-1]["J50_OOS26_1S80_Med"] = j50["OOS26_1S80"]["med"]
            print(f"    -> Joint50({hb}D_{exm}) FULL_1S80={j50['FULL_1S80']} | OOS26={j50['OOS26_1S80']}", flush=True)
    return rows, details, j50_map


def run_exp3_priority_counterfactual(
    ctx: dict[str, Any], syn04: Any, df_pit: pd.DataFrame, mkt_ctx: dict[str, Any],
    l53_pool: pd.DataFrame, eod_sig_tis: set[int], px_0935: dict[tuple[int, str], float],
    base_trades: dict[str, pd.DataFrame], base_mc50_full: list[float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("\n=== EXP 3: W4B_PRIORITY_COUNTERFACTUAL_COMBINED ===", flush=True)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52, sc53h = bun53["b52"], bun53["sc53_pol_hyb"]
    _, pol_pool = build_polpure_pool(ctx, syn04, df_pit, mkt_ctx, 15, "l52_trail")
    pol_top1 = pol_pool.drop_duplicates("ent_ti", keep="first")
    l53_ets = set(l53_pool["ent_ti"].tolist())
    pol_col = pol_top1[pol_top1["ent_ti"].isin(l53_ets)].copy()

    # Build L6_POL_PURE > L5.3 on collision days (empty days stay filler with causal yield)
    col_ets = set(pol_col["ent_ti"].tolist())
    mp_pol_gt = pd.concat([l53_pool[~l53_pool["ent_ti"].isin(col_ets)], pol_col], ignore_index=True).sort_values(
        ["ent_ti", "score", "tie", "code6"], ascending=[True, False, False, True], kind="mergesort"
    ).reset_index(drop=True)
    fp_empty = pol_pool[~pol_pool["ent_ti"].isin(l53_ets)].copy()

    # Preload any 5m entry prices needed if new L5.3 priority picks a non-Top1 stock on a yield swap day
    prios = [
        ("E3_PRIO_BASE_POL_FIRST", b52["tr"]),
        ("E3_PRIO_SCORE_ONLY", np.ones_like(b52["tr"])),
        ("E3_PRIO_SG_GT_POL", np.where(b52["br"] == "SG", 4, b52["tr"])),
        ("E3_PRIO_PB_GT_SG_TR2", np.where(b52["br"] == "PB", 2, b52["tr"])),
        ("E3_PRIO_PB_FIRST_TR4", np.where(b52["br"] == "PB", 4, b52["tr"])),
        ("E3_PRIO_US_GT_POL", np.where(b52["br"] == "US", 4, b52["tr"])),
    ]
    rows: list[dict[str, Any]] = []
    base_1s = base_trades["s1_80_full"]
    ref_comb_trades = None
    diffs: dict[str, Any] = {}

    for p_nm, tr_alt in prios:
        raw_p = eng.build_l53_cands_df(df, mkt_map, sc53h, b52["br"], b52["hd"], tr_alt, b52["tie"], b52["veto"], eng.FULL_HI)
        pool_p = eng.prep_cands_pool(raw_p, px, eng.FULL_HI, excl_924=True)
        r, trs, _ = eval_spec_full(
            pool_p, px, p_nm, "EXP3_PRIORITY", pol_pool, "causal_eod_0930_override",
            eod_sig_tis, 0.0, px_0935, None, None, base_1s, base_mc50_full, True, True,
        )
        rows.append(r)
        if p_nm == "E3_PRIO_BASE_POL_FIRST":
            ref_comb_trades = trs["s1_80_full"]
        else:
            diffs[p_nm] = eng.decompose_1s_delta(ref_comb_trades, trs["s1_80_full"])
        print(
            f"  [{p_nm:26s}] EW={r['FULL_EW80_mult']:6.2f}x 2S={r['FULL_2S80_mult']:5.2f}x "
            f"DEV1S={r['DEV25_1S80_mult']:6.2f}x O26_1S={r['OOS26_1S80_mult']:4.2f}x "
            f"FULL_1S={r['FULL_1S80_mult']:6.2f}x dEx3={r['FULL_1S80_dEx3']:6.2f}x MC50={r['MC50_Med']:.1f}x",
            flush=True,
        )

    r_pg, trs_pg, _ = eval_spec_full(
        mp_pol_gt, px, "E3_PRIO_POLPURE_GT_L53", "EXP3_PRIORITY", fp_empty, "causal_eod_0930_override",
        eod_sig_tis, 0.0, px_0935, None, None, base_1s, base_mc50_full, True, True,
    )
    rows.append(r_pg)
    diffs["E3_PRIO_POLPURE_GT_L53"] = eng.decompose_1s_delta(ref_comb_trades, trs_pg["s1_80_full"])
    print(
        f"  [{'E3_PRIO_POLPURE_GT_L53':26s}] EW={r_pg['FULL_EW80_mult']:6.2f}x 2S={r_pg['FULL_2S80_mult']:5.2f}x "
        f"DEV1S={r_pg['DEV25_1S80_mult']:6.2f}x O26_1S={r_pg['OOS26_1S80_mult']:4.2f}x "
        f"FULL_1S={r_pg['FULL_1S80_mult']:6.2f}x dEx3={r_pg['FULL_1S80_dEx3']:6.2f}x MC50={r_pg['MC50_Med']:.1f}x",
        flush=True,
    )
    return rows, {"collision_days_l53_polpure": len(col_ets), "vs_base_combined_decomp": diffs}


def _pb_j50_with_beat(eval_fn: Any, base_params: dict[str, float], ref_val: float, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    base_res = eval_fn(dict(base_params))
    draws = [eval_fn({k: float(v) * float(rng.uniform(0.90, 1.10)) for k, v in base_params.items()}) for _ in range(50)]
    out: dict[str, Any] = {"base": base_res}
    for k, bv in base_res.items():
        vals = np.array([d[k] for d in draws], dtype=np.float64)
        out[k] = {
            "base": round(float(bv), 2), "med": round(float(np.median(vals)), 2),
            "p10": round(float(np.percentile(vals, 10)), 2), "p90": round(float(np.percentile(vals, 90)), 2),
            "retention_pct": round(float(np.median(vals) / bv * 100.0), 1) if bv > 0 else 0.0,
            "beat_ref_pct": round(float((vals > ref_val).mean() * 100.0), 1) if "FULL_1S80" in k else None,
        }
    return out


def run_exp4_pb15_stress_check(
    ctx: dict[str, Any], syn04: Any, df_pit: pd.DataFrame, mkt_ctx: dict[str, Any],
    l53_pool: pd.DataFrame, eod_sig_tis: set[int], px_0935: dict[tuple[int, str], float],
    base_trades: dict[str, pd.DataFrame], base_mc50_full: list[float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("\n=== EXP 4: W4B_PB15_STRESS_CHECK ===", flush=True)
    px, avm20 = ctx["px"], ctx["avm20_mat"]
    dates = px["dates"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    i0_o = int(np.searchsorted(dates, eng.OOS26_LO, side="left"))
    _, pol_pool = build_polpure_pool(ctx, syn04, df_pit, mkt_ctx, 15, "l52_trail")
    pb15_pool = l53_pool.copy()
    pb15_pool.loc[pb15_pool["branch"] == "PB", "hold_d"] = np.int16(15)
    base_1s = base_trades["s1_80_full"]

    specs = [
        ("E4_PB15_BO_AVM20", {"mode": "trail", "blowoff": "both", "bo_pk": 0.10, "bo_avm": 2.00, "bo_shad": 0.04, "bo_clv": 0.40},
         {"pb_hb": 15.0, "bo_avm": 2.00, "bo_pk": 0.10, "bo_shad": 0.04, "bo_clv": 0.40}, "bo", False, 6844),
        ("E4_PB15_NO_BO", None, {"pb_hb": 15.0, "pk_thr": 0.20, "dd_thr": 0.09, "m5_fac": 0.998}, "trail", False, 6845),
        ("E4_PB15_SMOOTH_AVM17", {"mode": "trail", "blowoff": "both", "bo_pk": 0.10, "bo_avm": 1.70, "bo_shad": 0.04, "bo_clv": 0.40},
         {"pb_hb": 15.0, "bo_avm": 1.70, "bo_pk": 0.10, "bo_shad": 0.04, "bo_clv": 0.40}, "bo", False, 6846),
        ("E4_PB15_SMOOTH_AVM16", {"mode": "trail", "blowoff": "both", "bo_pk": 0.10, "bo_avm": 1.60, "bo_shad": 0.04, "bo_clv": 0.40},
         {"pb_hb": 15.0, "bo_avm": 1.60, "bo_pk": 0.10, "bo_shad": 0.04, "bo_clv": 0.40}, "bo", False, 6847),
        ("E4_PB15_SMOOTH_TRAIL_15_7", {"mode": "trail", "pk_thr": 0.15, "dd_thr": 0.07, "min_age": 3, "zt_ride": 3, "use_m5": True},
         {"pb_hb": 15.0, "pk_thr": 0.15, "dd_thr": 0.07, "m5_fac": 0.998}, "trail", False, 6848),
        ("E4_PB15_SMOOTH_TRAIL_15_8", {"mode": "trail", "pk_thr": 0.15, "dd_thr": 0.08, "min_age": 3, "zt_ride": 3, "use_m5": True},
         {"pb_hb": 15.0, "pk_thr": 0.15, "dd_thr": 0.08, "m5_fac": 0.998}, "trail", False, 6849),
        ("E4_PB15_BO_AVM20_POLPURE", {"mode": "trail", "blowoff": "both", "bo_pk": 0.10, "bo_avm": 2.00, "bo_shad": 0.04, "bo_clv": 0.40},
         {"pb_hb": 15.0, "bo_avm": 2.00, "bo_pk": 0.10, "bo_shad": 0.04, "bo_clv": 0.40}, "bo", True, 6850),
        ("E4_PB15_SMOOTH_AVM17_POLPURE", {"mode": "trail", "blowoff": "both", "bo_pk": 0.10, "bo_avm": 1.70, "bo_shad": 0.04, "bo_clv": 0.40},
         {"pb_hb": 15.0, "bo_avm": 1.70, "bo_pk": 0.10, "bo_shad": 0.04, "bo_clv": 0.40}, "bo", True, 6851),
    ]
    rows, j50_all = [], {}
    for lbl, ecfg, jp, jtype, with_pp, seed in specs:
        fp = pol_pool if with_pp else None
        ym = "causal_eod_0930_override" if with_pp else "none"
        es = eod_sig_tis if with_pp else None
        ov = px_0935 if with_pp else None
        r, _, _ = eval_spec_full(
            pb15_pool, px, lbl, "EXP4_PB15", fp, ym, es, 0.0, ov,
            {"PB": ecfg} if ecfg is not None else None, avm20, base_1s, base_mc50_full, True, with_pp,
        )
        def _ev(p: dict[str, float], _jt: str = jtype, _fp: pd.DataFrame | None = fp, _ym: str = ym, _es: set[int] | None = es, _ov: dict | None = ov) -> dict[str, float]:
            pp = l53_pool.copy()
            pp.loc[pp["branch"] == "PB", "hold_d"] = np.int16(max(11, int(round(p["pb_hb"]))))
            bc = (
                {"mode": "trail", "blowoff": "both", "bo_pk": p["bo_pk"], "bo_avm": p["bo_avm"], "bo_shad": p["bo_shad"], "bo_clv": p["bo_clv"]}
                if _jt == "bo"
                else {"mode": "trail", "pk_thr": p["pk_thr"], "dd_thr": p["dd_thr"], "min_age": 3 if jp.get("pk_thr", 0.20) < 0.18 else 4, "zt_ride": 3, "use_m5": True, "m5_fac": p["m5_fac"]}
            )
            dr_f, tf, _ = eng.sim_1slot(pp, px, i0_f, i1_f, 80.0, _fp, _ym, _es, 0.0, _ov, {"PB": bc}, avm20, True)
            dr_o, to, _ = eng.sim_1slot(pp, px, i0_o, i1_f, 80.0, _fp, _ym, _es, 0.0, _ov, {"PB": bc}, avm20, True)
            return {
                "FULL_1S80": eng.slice_metrics_full(dates[i0_f : i1_f + 1], dr_f, px["c300_c"][i0_f : i1_f + 1], tf, eng.FULL_LO, eng.FULL_HI, True)["mult"],
                "OOS26_1S80": eng.slice_metrics_full(dates[i0_o : i1_f + 1], dr_o, px["c300_c"][i0_o : i1_f + 1], to, eng.OOS26_LO, eng.OOS26_HI, True)["mult"],
            }
        ref_target = 648.66 if with_pp else 442.31
        j50 = _pb_j50_with_beat(_ev, jp, ref_target, seed)
        j50_all[lbl] = j50
        r["J50_FULL_1S80_Med"] = j50["FULL_1S80"]["med"]
        r["J50_FULL_1S80_P10"] = j50["FULL_1S80"]["p10"]
        r["J50_FULL_1S80_RetPct"] = j50["FULL_1S80"]["retention_pct"]
        r["J50_Beat_Ref_Pct"] = j50["FULL_1S80"]["beat_ref_pct"]
        r["J50_OOS26_1S80_Med"] = j50["OOS26_1S80"]["med"]
        rows.append(r)
        print(
            f"  [{lbl:28s}] DEV1S={r['DEV25_1S80_mult']:6.2f}x O26_1S={r['OOS26_1S80_mult']:4.2f}x "
            f"FULL_1S={r['FULL_1S80_mult']:6.2f}x dEx3={r['FULL_1S80_dEx3']:6.2f}x "
            f"J50_Med={r['J50_FULL_1S80_Med']:6.2f}x(P10={r['J50_FULL_1S80_P10']:.1f}x,beat>{ref_target}={r['J50_Beat_Ref_Pct']}%) "
            f"cascade={r['Decomp_CascadeRatio']}",
            flush=True,
        )
    return rows, j50_all


def main() -> None:
    t0 = time.time()
    print("[W4B] Loading unified mother panel via w3_unified_engine...", flush=True)
    ctx = eng.load_unified_mother_and_px(eng.FULL_HI, verify_trunc24=True, build_avm20=True)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52, sc53h = bun53["b52"], bun53["sc53_pol_hyb"]

    l53_cands = eng.build_l53_cands_df(df, mkt_map, sc53h, b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"], eng.FULL_HI)
    l53_pool = eng.prep_cands_pool(l53_cands, px, eng.FULL_HI, excl_924=True)
    veto_arr = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
    m_eod = np.isfinite(sc53h) & (sc53h >= 95.0) & (~veto_arr) & (df["date"].astype(str).str[:10].to_numpy() <= eng.FULL_HI)
    eod_sig_tis = set(df.loc[m_eod, "sig_ti"].to_numpy(np.int32).tolist())
    name_map = dict(zip(df["code6"].astype(str).str.zfill(6), df["name"].astype(str)))

    print("[W4B] Prebuilding 5m price maps for L5.3 + L6_POL_PURE entries...", flush=True)
    inst02 = _load_mod("inst02_w4b", RD067_DIR / "02_l6_inst_engine.py")
    syn04 = _load_mod("syn04_w4b", RD067_DIR / "04_l60_synthesizer.py")
    df_pit, _, mkt_ctx = inst02.load_all_pit_data(eng.FULL_HI)
    _, pol_all = build_polpure_pool(ctx, syn04, df_pit, mkt_ctx, 15, "l52_trail")
    px_vwap, px_0935, diag_5m = prebuild_5m_maps(pd.concat([l53_pool, pol_all], ignore_index=True), px)
    _, base_mc50_full = eng.mc50_staggered_1s(l53_pool, px, eng.FULL_LO, eng.FULL_HI, 80.0)
    base_row, base_trades, _ = eval_spec_full(l53_pool, px, "W4B_BASE_L53_POL_HYB", "BASE", None, "none", None, 0.0, None, None, None, None, base_mc50_full, True, False)
    assert abs(base_row["FULL_1S80_mult"] - 442.31) < 0.02, f"PARITY_FAIL: {base_row['FULL_1S80_mult']}"
    print(f"[W4B BASE] FULL EW={base_row['FULL_EW80_mult']}x 2S={base_row['FULL_2S80_mult']}x 1S={base_row['FULL_1S80_mult']}x dEx3={base_row['FULL_1S80_dEx3']}x", flush=True)

    r1, d1, m1 = run_exp1_causal_0935_5m(ctx, syn04, df_pit, mkt_ctx, l53_pool, eod_sig_tis, px_vwap, px_0935, diag_5m, name_map, base_trades, base_mc50_full)
    r2, d2, m2 = run_exp2_polpure_hold_sweep(ctx, syn04, df_pit, mkt_ctx, l53_pool, eod_sig_tis, px_0935, diag_5m, name_map, base_trades, base_mc50_full)
    r3, m3 = run_exp3_priority_counterfactual(ctx, syn04, df_pit, mkt_ctx, l53_pool, eod_sig_tis, px_0935, base_trades, base_mc50_full)
    r4, m4 = run_exp4_pb15_stress_check(ctx, syn04, df_pit, mkt_ctx, l53_pool, eod_sig_tis, px_0935, base_trades, base_mc50_full)

    all_rows = [base_row] + r1 + r2 + r3 + r4
    all_details = d1 + d2
    pd.DataFrame(all_rows).to_csv(eng.RD068_DIR / "w4b_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_details).to_csv(eng.RD068_DIR / "w4b_trades_detail.csv", index=False, encoding="utf-8-sig")

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb,
        "trunc24": ctx["trunc24"],
        "exp1": m1, "exp2_joint50": m2, "exp3": m3, "exp4_joint50": m4,
    }
    (eng.RD068_DIR / "w4b_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    del df_pit
    gc.collect()
    print(f"\n[W4B DONE] rows={len(all_rows)} details={len(all_details)} elapsed={summary['elapsed_sec']}s peak_rss={rss_mb}MB", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w4c_regime_switches.py — RD068 Wave 4C Macro/Turnover Switches & Dynamic OOS Falsification."""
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
RD062_DIR = SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
RD068_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(RD068_DIR), str(RD062_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w3_unified_engine as eng  # noqa: E402
import w1a_pol_us_lib as w1lib  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BARS_5M_CACHE: dict[tuple[str, str], dict[str, np.ndarray]] = {}


def get_5m_bars_cached(need_dates: set[str], need_c6: set[str]) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Lazy-load 5m bars for required (date, code6) pairs without re-reading parquets unnecessarily."""
    missing_d = {d for d in need_dates if not any(k[0] == d and k[1] in need_c6 for k in _BARS_5M_CACHE)}
    if missing_d:
        loaded = w1lib.load_5m_union_for_pairs(need_dates, need_c6)
        _BARS_5M_CACHE.update(loaded)
    return _BARS_5M_CACHE


def compact_row(r: dict[str, Any]) -> dict[str, Any]:
    keep = [
        "Spec", "Group", "Excl924", "YieldMode", "nDays",
        "DEV25_EW80_mult", "DEV25_EW80_ex300", "DEV25_EW80_dEx3",
        "DEV25_2S80_mult", "DEV25_2S80_dEx3",
        "DEV25_1S80_mult", "DEV25_1S80_ex300", "DEV25_1S80_mdd", "DEV25_1S80_wr", "DEV25_1S80_mean", "DEV25_1S80_dEx3", "DEV25_1S80_n",
        "OOS26_EW80_mult", "OOS26_EW80_ex300", "OOS26_EW80_dEx3",
        "OOS26_2S80_mult", "OOS26_2S80_dEx3",
        "OOS26_1S80_mult", "OOS26_1S80_ex300", "OOS26_1S80_mdd", "OOS26_1S80_wr", "OOS26_1S80_mean", "OOS26_1S80_dEx3", "OOS26_1S80_n",
        "26H2_exJul_EW80_mult", "26H2_exJul_1S80_mult",
        "FULL_EW80_mult", "FULL_EW120_mult", "FULL_EW150_mult", "FULL_EW200_mult",
        "FULL_EW80_ex300", "FULL_EW80_dEx1", "FULL_EW80_dEx3", "FULL_EW80_dEx5", "FULL_EW80_mdd", "FULL_EW80_wr", "FULL_EW80_mean",
        "FULL_2S80_mult", "FULL_2S120_mult", "FULL_2S150_mult", "FULL_2S200_mult", "FULL_2S80_dEx3", "FULL_2S80_mdd",
        "FULL_1S80_mult", "FULL_1S120_mult", "FULL_1S150_mult", "FULL_1S200_mult",
        "FULL_1S80_ex300", "FULL_1S80_dEx1", "FULL_1S80_dEx3", "FULL_1S80_dEx5", "FULL_1S80_rerunEx3",
        "FULL_1S120_dEx3", "FULL_1S80_mdd", "FULL_1S80_wr", "FULL_1S80_mean", "FULL_1S80_n",
        "1S_Fill_N", "1S_Yield_Trig", "1S_Yield_Exec", "1S_Yield_FalseAlarm", "1S_Main_Missed", "1S_Px_Cov",
    ]
    return {k: r.get(k) for k in keep if k in r}


_ATTEMPTED_5M_PAIRS: set[tuple[str, str]] = set()


def get_5m_override_for_trades(
    px: dict[str, Any], s1_trades: pd.DataFrame,
) -> tuple[dict[tuple[int, str], float], list[dict[str, Any]]]:
    """Build strict causal 5m 09:35 entry price override dict for yield-swapped MAIN entries."""
    if s1_trades is None or s1_trades.empty:
        return {}, []
    fills = s1_trades[s1_trades["src"] == "FILL"]
    yld_ex_dates = set(fills.loc[fills["was_yield_exit"], "exit_date"].astype(str))
    if not yld_ex_dates:
        return {}, []
    swapped_main = s1_trades[(s1_trades["src"] == "MAIN") & (s1_trades["entry_date"].isin(yld_ex_dates))]
    if swapped_main.empty:
        return {}, []
    need_pairs = {(str(r.entry_date), str(r.code6)) for r in swapped_main.itertuples(index=False)}
    miss = need_pairs - _ATTEMPTED_5M_PAIRS
    if miss:
        loaded = w1lib.load_5m_union_for_pairs({p[0] for p in miss}, {p[1] for p in miss})
        _BARS_5M_CACHE.update(loaded)
        _ATTEMPTED_5M_PAIRS.update(miss)

    override: dict[tuple[int, str], float] = {}
    diag: list[dict[str, Any]] = []
    for r in swapped_main.itertuples(index=False):
        dk, c6, et, mj = str(r.entry_date), str(r.code6), int(r.et), int(r.j)
        ao_ent = eng.lookup_open_px_strict(px, et, mj)
        b = _BARS_5M_CACHE.get((dk, c6))
        if b is not None and float(b["open"][0]) > 0:
            qr = ao_ent / float(b["open"][0])
            px_0935 = float(b["open"][1]) * qr
            slip_bps = (px_0935 / ao_ent - 1.0) * 10000.0
            override[(et, c6)] = px_0935
            diag.append({"date": dk, "code6": c6, "has_5m": True, "slip_bps": round(slip_bps, 1)})
        else:
            override[(et, c6)] = ao_ent * 1.003
            diag.append({"date": dk, "code6": c6, "has_5m": False, "slip_bps": 30.0})
    return override, diag


def eval_with_0935_override(
    main_pool: pd.DataFrame, px: dict[str, Any], label: str, group: str,
    pol_pool: pd.DataFrame, eod_sig_tis: set[int], excl_924: bool = True,
    frictions: tuple[float, ...] = eng.FRICTIONS,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """Run full report under causal_eod_same0925 + real 5m 09:35 causal_eod_0930_override."""
    row_c, trs_c, _ = eng.evaluate_full_report(
        main_pool, px, f"{label}_0925", group, filler_pool=pol_pool,
        yield_mode="causal_eod_same0925", eod_main_sig_tis=eod_sig_tis,
        excl_924=excl_924, frictions=frictions, include_rerun_ex3=True,
    )
    override_0935, diag_5m = get_5m_override_for_trades(px, trs_c["s1_80_full"])
    # Also check OOS26 slice trades just in case OOS26 has a different yield swap
    ov_o26, _ = get_5m_override_for_trades(px, trs_c["s1_80_oos26"])
    override_0935.update(ov_o26)

    dates, c300 = px["dates"], px["c300_c"]
    row_35 = dict(row_c)
    row_35["Spec"] = f"{label}_0935_5M"
    row_35["YieldMode"] = "causal_eod_0930_override"
    s1_full_80_df = trs_c["s1_80_full"]
    s1_o26_80_df = trs_c["s1_80_oos26"]

    for bps in frictions:
        bt = f"{int(bps)}"
        for wn, lo, hi in eng.WINDOWS_ALL:
            i0_w = int(np.searchsorted(dates, lo, side="left"))
            i1_w = int(np.searchsorted(dates, hi, side="right")) - 1
            dr1, t1_df, st1 = eng.sim_1slot(
                main_pool, px, i0_w, i1_w, bps, pol_pool, "causal_eod_0930_override",
                eod_sig_tis, 0.0, override_0935, None, None, excl_924,
                close_at_end=(hi == eng.FULL_HI),
            )
            mm = eng.slice_metrics_full(dates[i0_w : i1_w + 1], dr1, c300[i0_w : i1_w + 1], t1_df, lo, hi, excl_924)
            row_35[f"{wn}_1S{bt}_mult"] = mm["mult"]
            row_35[f"{wn}_1S{bt}_ex300"] = mm["ex300_pct"]
            row_35[f"{wn}_1S{bt}_mdd"] = mm["mdd_pct"]
            row_35[f"{wn}_1S{bt}_wr"] = mm["wr_pct"]
            row_35[f"{wn}_1S{bt}_mean"] = mm["mean_pct"]
            row_35[f"{wn}_1S{bt}_n"] = mm["n"]
            if wn in ("DEV25", "OOS26", "FULL") and bps in (80.0, 120.0):
                row_35[f"{wn}_1S{bt}_dEx1"] = mm["direct_ex1"]
                row_35[f"{wn}_1S{bt}_dEx3"] = mm["direct_ex3"]
                row_35[f"{wn}_1S{bt}_dEx5"] = mm["direct_ex5"]
            if bps == 80.0 and wn == "FULL":
                s1_full_80_df = t1_df
                row_35["1S_Yield_Trig"] = st1["n_yield_triggered"]
                row_35["1S_Yield_Exec"] = st1["n_yield_executed"]
                row_35["1S_Yield_FalseAlarm"] = st1["n_yield_false_alarm"]
                row_35["1S_Main_Missed"] = st1["n_main_missed"]
                row_35["1S_Fill_N"] = st1["n_fill"]
                row_35["1S_Px_Cov"] = st1["yield_coverage"]
            if bps == 80.0 and wn == "OOS26":
                s1_o26_80_df = t1_df
    trs_out = dict(trs_c)
    trs_out["s1_80_full_0935"] = s1_full_80_df
    trs_out["s1_80_oos26_0935"] = s1_o26_80_df
    return row_c, row_35, trs_out, diag_5m


def _build_dd_pool_and_eod(
    df: pd.DataFrame, l53_pool: pd.DataFrame, m_eod_base: np.ndarray,
    br_row: np.ndarray, dd_thr: float, r5_thr: float | None,
) -> tuple[pd.DataFrame, set[int], set[str]]:
    """Filter NONPOL by (ew_dd20 > dd_thr) | (ew_r5 >= r5_thr); POL stays untouched."""
    m_dd = df.groupby("date", sort=True).agg(ew_dd20=("ew_dd20", "mean"), ew_r5=("ew_r5", "mean")).reset_index()
    cond = m_dd["ew_dd20"] > dd_thr
    if r5_thr is not None:
        cond = cond | (m_dd["ew_r5"] >= r5_thr)
    ok_dates = set(m_dd.loc[cond, "date"].astype(str).str[:10])
    p_dd = l53_pool[(l53_pool["branch"] == "POL") | (l53_pool["sig_date"].isin(ok_dates))].copy()
    row_ok = (br_row == "POL") | df["date"].astype(str).str[:10].isin(ok_dates).to_numpy()
    eod_tis = set(df.loc[m_eod_base & row_ok, "sig_ti"].to_numpy(np.int32).tolist())
    return p_dd, eod_tis, ok_dates


def _mc50_both(
    pool: pd.DataFrame, px: dict[str, Any], pol_pool: pd.DataFrame | None = None,
    ym: str = "none", eod_tis: set[int] | None = None,
    ref_full: list[float] | None = None, ref_o26: list[float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[float], list[float]]:
    sf, mf = eng.mc50_staggered_1s(pool, px, eng.FULL_LO, eng.FULL_HI, 80.0, pol_pool, ym, eod_tis, None, None, ref_full)
    so, mo = eng.mc50_staggered_1s(pool, px, eng.OOS26_LO, eng.OOS26_HI, 80.0, pol_pool, ym, eod_tis, None, None, ref_o26)
    return sf, so, mf, mo


def run_exp1_nonpol_dd6r5(
    ctx: dict[str, Any], l53_pool: pd.DataFrame, m_eod_base: np.ndarray,
    eod_base_tis: set[int], pol_pool: pd.DataFrame, pol_ctx: dict[str, Any],
    all_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exp 1: W4C_NONPOL_DD6R5_FULL_TEST across L5.3 & L5.3+L6_POL_PURE."""
    print("\n=== EXP 1: W4C_NONPOL_DD6R5_FULL_TEST ===", flush=True)
    df, px, b52 = ctx["df"], ctx["px"], ctx["bun53"]["b52"]
    br_row, dates, c300 = b52["br"], px["dates"], px["c300_c"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    i0_o = int(np.searchsorted(dates, eng.OOS26_LO, side="left"))

    p_dd, eod_dd_tis, ok_dates = _build_dd_pool_and_eod(df, l53_pool, m_eod_base, br_row, -0.06, 0.0)

    # Line 1: Standalone L5.3 (excl924=True & False)
    r_b, tr_b, _ = eng.evaluate_full_report(l53_pool, px, "L53_BASE", "W4C_EXP1_L53", excl_924=True)
    r_d, tr_d, _ = eng.evaluate_full_report(p_dd, px, "L53_NONPOL_DD6R5", "W4C_EXP1_L53", excl_924=True)
    r_b_924, _, _ = eng.evaluate_full_report(l53_pool, px, "L53_BASE_INCL924", "W4C_EXP1_924", excl_924=False)
    r_d_924, _, _ = eng.evaluate_full_report(p_dd, px, "L53_NONPOL_DD6R5_INCL924", "W4C_EXP1_924", excl_924=False)

    # Line 2: Combined L5.3 + L6_POL_PURE (0925 & 0935_5M, excl924=True & False)
    r_bc, r_b35, tr_bc, diag_b = eval_with_0935_override(l53_pool, px, "L53_POLPURE", "W4C_EXP1_COMB", pol_pool, eod_base_tis, True)
    r_dc, r_d35, tr_dc, diag_d = eval_with_0935_override(p_dd, px, "L53_DD6R5_POLPURE", "W4C_EXP1_COMB", pol_pool, eod_dd_tis, True)
    r_bc9, r_b359, _, _ = eval_with_0935_override(l53_pool, px, "L53_POLPURE_INCL924", "W4C_EXP1_924", pol_pool, eod_base_tis, False)
    r_dc9, r_d359, _, _ = eval_with_0935_override(p_dd, px, "L53_DD6R5_POLPURE_INCL924", "W4C_EXP1_924", pol_pool, eod_dd_tis, False)

    for rr in (r_b, r_d, r_b_924, r_d_924, r_bc, r_b35, r_dc, r_d35, r_bc9, r_b359, r_dc9, r_d359):
        all_rows.append(compact_row(rr))
        print(
            f"  [{rr['Spec']:32s}] DEV1S={rr['DEV25_1S80_mult']:6.2f}x O26_EW={rr['OOS26_EW80_mult']:.2f}x "
            f"O26_1S={rr['OOS26_1S80_mult']:.2f}x FULL(EW/2S/1S)={rr['FULL_EW80_mult']:.1f}/{rr['FULL_2S80_mult']:.1f}/{rr['FULL_1S80_mult']:.1f}x "
            f"1S_dEx3={rr['FULL_1S80_dEx3']:.1f}x 120={rr['FULL_1S120_mult']:.1f}x 200={rr['FULL_1S200_mult']:.1f}x",
            flush=True,
        )

    # Dropped Top1 trades inspection + Decimal limit parity
    m_dd_map = df.groupby("date", sort=True).agg(ew_dd20=("ew_dd20", "mean"), ew_r5=("ew_r5", "mean")).to_dict("index")
    ew_b = tr_b["ew80"]
    dropped_top1 = ew_b[(ew_b["branch"] != "POL") & (~ew_b["sig_date"].isin(ok_dates))].copy()
    dropped_list = [
        {
            "sig_date": str(r.sig_date), "entry_date": str(r.entry_date), "code6": str(r.code6),
            "name": str(r.name), "branch": str(r.branch), "ret_pct": round(float(r.ret) * 100.0, 2),
            "ew_dd20": round(float(m_dd_map[str(r.sig_date)]["ew_dd20"]) * 100.0, 2),
            "ew_r5": round(float(m_dd_map[str(r.sig_date)]["ew_r5"]) * 100.0, 2),
        }
        for r in dropped_top1.itertuples(index=False)
    ]
    dec_l53 = eng.verify_trades_decimal_parity(tr_d["s1_80_full"], px)
    dec_comb = eng.verify_trades_decimal_parity(tr_dc["s1_80_full_0935"], px)

    # De-cascade decomposition (L53 & L53+POLPURE)
    def _trade_diff(tb: pd.DataFrame, tc: pd.DataFrame) -> dict[str, Any]:
        bk = {(str(r.entry_date), str(r.code6)): r for r in tb.itertuples(index=False)}
        ck = {(str(r.entry_date), str(r.code6)): r for r in tc.itertuples(index=False)}
        ob = [{"entry": k[0], "code6": k[1], "br": bk[k].branch, "src": bk[k].src, "exit": bk[k].exit_date, "ret_pct": round(bk[k].ret * 100.0, 2)} for k in sorted(set(bk) - set(ck))]
        oc = [{"entry": k[0], "code6": k[1], "br": ck[k].branch, "src": ck[k].src, "exit": ck[k].exit_date, "ret_pct": round(ck[k].ret * 100.0, 2)} for k in sorted(set(ck) - set(bk))]
        return {"only_base": ob, "only_cand": oc}

    decomp_l53 = {
        "FULL": eng.decompose_1s_delta(tr_b["s1_80_full"], tr_d["s1_80_full"], eng.FULL_LO, eng.FULL_HI),
        "DEV25": eng.decompose_1s_delta(tr_b["s1_80_full"], tr_d["s1_80_full"], eng.DEV_LO, eng.DEV_HI),
        "OOS26": eng.decompose_1s_delta(tr_b["s1_80_oos26"], tr_d["s1_80_oos26"], eng.OOS26_LO, eng.OOS26_HI),
        "diff": _trade_diff(tr_b["s1_80_full"], tr_d["s1_80_full"]),
    }
    decomp_comb = {
        "FULL_0925": eng.decompose_1s_delta(tr_bc["s1_80_full"], tr_dc["s1_80_full"], eng.FULL_LO, eng.FULL_HI),
        "DEV25_0925": eng.decompose_1s_delta(tr_bc["s1_80_full"], tr_dc["s1_80_full"], eng.DEV_LO, eng.DEV_HI),
        "OOS26_0925": eng.decompose_1s_delta(tr_bc["s1_80_oos26"], tr_dc["s1_80_oos26"], eng.OOS26_LO, eng.OOS26_HI),
        "FULL_0935": eng.decompose_1s_delta(tr_bc["s1_80_full_0935"], tr_dc["s1_80_full_0935"], eng.FULL_LO, eng.FULL_HI),
        "diff_0935": _trade_diff(tr_bc["s1_80_full_0935"], tr_dc["s1_80_full_0935"]),
    }

    # MC50 staggered starts
    _, _, b_mc_f, b_mc_o = _mc50_both(l53_pool, px)
    d_mc_f, d_mc_o, _, _ = _mc50_both(p_dd, px, ref_full=b_mc_f, ref_o26=b_mc_o)
    _, _, bc_mc_f, bc_mc_o = _mc50_both(l53_pool, px, pol_pool, "causal_eod_same0925", eod_base_tis)
    dc_mc_f, dc_mc_o, _, _ = _mc50_both(p_dd, px, pol_pool, "causal_eod_same0925", eod_dd_tis, bc_mc_f, bc_mc_o)

    # Wide Plateau 2D Grid: dd_thr in [-0.08..-0.04] x r5_thr in [-0.01, 0.00, +0.01, None]
    grid_rows: list[dict[str, Any]] = []
    for dd_v in (-0.08, -0.07, -0.06, -0.05, -0.04):
        for r5_v in (-0.01, 0.00, 0.01, None):
            pg, eg, _ = _build_dd_pool_and_eod(df, l53_pool, m_eod_base, br_row, dd_v, r5_v)
            r_l53, _, _ = eng.evaluate_full_report(pg, px, f"GRID_DD{int(abs(dd_v)*100)}_R{r5_v}", "W4C_EXP1_GRID", frictions=(80.0,), include_rerun_ex3=False)
            r_cmb, _, _ = eng.evaluate_full_report(pg, px, f"GRID_CMB_DD{int(abs(dd_v)*100)}_R{r5_v}", "W4C_EXP1_GRID", filler_pool=pol_pool, yield_mode="causal_eod_same0925", eod_main_sig_tis=eg, frictions=(80.0,), include_rerun_ex3=False)
            grid_rows.append({
                "dd_thr": dd_v, "r5_thr": "NONE" if r5_v is None else r5_v, "nDays": r_l53["nDays"],
                "L53_DEV_EW": r_l53["DEV25_EW80_mult"], "L53_DEV_1S": r_l53["DEV25_1S80_mult"],
                "L53_O26_EW": r_l53["OOS26_EW80_mult"], "L53_O26_1S": r_l53["OOS26_1S80_mult"],
                "L53_FULL_EW": r_l53["FULL_EW80_mult"], "L53_FULL_2S": r_l53["FULL_2S80_mult"], "L53_FULL_1S": r_l53["FULL_1S80_mult"],
                "CMB_DEV_1S": r_cmb["DEV25_1S80_mult"], "CMB_O26_1S": r_cmb["OOS26_1S80_mult"],
                "CMB_FULL_EW": r_cmb["FULL_EW80_mult"], "CMB_FULL_1S": r_cmb["FULL_1S80_mult"],
            })

    # Joint50 perturbations (Line 1 ±10%, Line 1 Wide [-8%..-4%], Line 2 Combined ±10%)
    def _eval_dd_l53(p: dict[str, float]) -> dict[str, float]:
        r5_t = (float(p.get("r5_u", 1.0)) - 1.0) * 0.10  # ±10% jitter -> r5_thr in [-1%, +1%]
        pg, _, _ = _build_dd_pool_and_eod(df, l53_pool, m_eod_base, br_row, -abs(p["dd_abs"]), r5_t)
        p_ew, ew_df, _ = eng.sim_ew(pg, px, i1_f, 80.0)
        dr_f, tf, _ = eng.sim_1slot(pg, px, i0_f, i1_f, 80.0)
        dr_o, to, _ = eng.sim_1slot(pg, px, i0_o, i1_f, 80.0)
        return {
            "FULL_EW80": eng.slice_metrics_full(dates[: i1_f + 1], p_ew, c300[: i1_f + 1], ew_df, eng.FULL_LO, eng.FULL_HI)["mult"],
            "FULL_1S80": eng.slice_metrics_full(dates[i0_f : i1_f + 1], dr_f, c300[i0_f : i1_f + 1], tf, eng.FULL_LO, eng.FULL_HI)["mult"],
            "OOS26_1S80": eng.slice_metrics_full(dates[i0_o : i1_f + 1], dr_o, c300[i0_o : i1_f + 1], to, eng.OOS26_LO, eng.OOS26_HI)["mult"],
        }

    j50_l53_10 = eng.run_joint50_perturbation(_eval_dd_l53, {"dd_abs": 0.06, "r5_u": 1.0}, n_draws=50, jitter=0.10, seed=4801)
    # Wide perturbation: dd_abs in [0.04, 0.08] (±33.3%) and r5_thr in [-0.01, +0.01]
    j50_l53_wide = eng.run_joint50_perturbation(
        lambda p: _eval_dd_l53({"dd_abs": p["dd_abs"], "r5_u": 1.0 + (p["r5_u"] - 1.0) * 0.30}),
        {"dd_abs": 0.06, "r5_u": 1.0}, n_draws=50, jitter=0.3333, seed=4802,
    )

    syn04, df_pit, mkt_ctx = pol_ctx["syn04"], pol_ctx["df_pit"], pol_ctx["mkt_ctx"]
    mkt_map = ctx["mkt_map"]

    def _eval_dd_comb(p: dict[str, float]) -> dict[str, float]:
        r5_t = (float(p["r5_u"]) - 1.0) * 0.10  # ±10% jitter -> r5 in [-0.01, +0.01]
        pg, eg, _ = _build_dd_pool_and_eod(df, l53_pool, m_eod_base, br_row, -abs(p["sw_dd_abs"]), r5_t)
        pf, _, _ = syn04.build_l6_pol_pure_candidates(
            eng.FULL_HI, df_pit, px, mkt_ctx,
            dd_thr=-abs(p["pol_dd_abs"]), up_thr=p["pol_up_thr"], ret20_thr=-abs(p["pol_ret20_abs"]),
            pos60_thr=p["pol_pos60_thr"], hold_d=max(8, int(round(p["pol_hold_d"]))),
        )
        pp = pd.DataFrame({
            "sig_date": pf["sig_date"].astype(str).to_numpy(), "code6": pf["code6"].astype(str).str.zfill(6).to_numpy(),
            "name": pf["name"].astype(str).to_numpy(), "score": pf["score"].to_numpy(np.float64) + 100.0,
            "tie": pf["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4, "hold_d": np.int16(max(8, int(round(p["pol_hold_d"])))),
            "exit_mode": "l52_trail", "branch": "L6_POL_PURE",
            "mkt_yi": pd.Series(pf["sig_date"].astype(str)).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
        })
        pp = eng.prep_cands_pool(pp, px, eng.FULL_HI, excl_924=True)
        dr_f, tf, _ = eng.sim_1slot(pg, px, i0_f, i1_f, 80.0, pp, "causal_eod_same0925", eg)
        dr_o, to, _ = eng.sim_1slot(pg, px, i0_o, i1_f, 80.0, pp, "causal_eod_same0925", eg)
        return {
            "COMB_FULL_1S80": eng.slice_metrics_full(dates[i0_f : i1_f + 1], dr_f, c300[i0_f : i1_f + 1], tf, eng.FULL_LO, eng.FULL_HI)["mult"],
            "COMB_OOS26_1S80": eng.slice_metrics_full(dates[i0_o : i1_f + 1], dr_o, c300[i0_o : i1_f + 1], to, eng.OOS26_LO, eng.OOS26_HI)["mult"],
        }

    j50_comb_10 = eng.run_joint50_perturbation(
        _eval_dd_comb,
        {"sw_dd_abs": 0.06, "r5_u": 1.0, "pol_dd_abs": 0.08, "pol_up_thr": 0.60, "pol_ret20_abs": 0.10, "pol_pos60_thr": 0.55, "pol_hold_d": 15.0},
        n_draws=50, jitter=0.10, seed=4803,
    )
    print(f"  [EXP1 DECOMP L53] FULL={decomp_l53['FULL']}", flush=True)
    print(f"  [EXP1 DECOMP CMB] FULL_0935={decomp_comb['FULL_0935']}", flush=True)
    print(f"  [EXP1 MC50] L53={d_mc_f} | CMB={dc_mc_f}", flush=True)
    print(f"  [EXP1 J50] L53_10={j50_l53_10['FULL_1S80']} | WIDE={j50_l53_wide['FULL_1S80']} | CMB_10={j50_comb_10['COMB_FULL_1S80']}", flush=True)
    return {
        "dropped_top1_trades": dropped_list, "decimal_l53": dec_l53, "decimal_comb": dec_comb,
        "swap_5m_base": diag_b, "swap_5m_dd6r5": diag_d,
        "decomp_l53": decomp_l53, "decomp_comb": decomp_comb,
        "mc50_l53_full": d_mc_f, "mc50_l53_o26": d_mc_o, "mc50_comb_full": dc_mc_f, "mc50_comb_o26": dc_mc_o,
        "grid_2d": grid_rows, "joint50_l53_10": j50_l53_10, "joint50_l53_wide": j50_l53_wide, "joint50_comb_10": j50_comb_10,
    }


def _build_guard_variant(
    ctx: dict[str, Any], thr_yi: float, miss_thr: float = 2.0,
) -> tuple[pd.DataFrame, set[int]]:
    """Build L5.3 pool and causal EOD signal tis for a Track Guard threshold."""
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52, ta_d, is_t4 = bun53["b52"], bun53["ta_d"], bun53["is_t4"]
    br = b52["br"]
    veto_g = (ta_d["mkt"] >= thr_yi) & (ta_d["miss_s"] >= miss_thr)
    sc_g = exp_lib.apply_l52_variant(df, b52, veto_mask=veto_g, branch_target="NONPOL", mode="non_bumping")
    sc_g_h = np.where((br == "POL") & (sc_g >= 95.0), np.maximum(sc_g + np.where(is_t4, -10.0, 0.0), 95.01), sc_g)
    cands = eng.build_l53_cands_df(df, mkt_map, sc_g_h, br, b52["hd"], b52["tr"], b52["tie"], b52["veto"], eng.FULL_HI)
    pool = eng.prep_cands_pool(cands, px, eng.FULL_HI, excl_924=True)
    v_arr = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
    m_eod = np.isfinite(sc_g_h) & (sc_g_h >= 95.0) & (~v_arr) & (df["date"].astype(str).str[:10].to_numpy() <= eng.FULL_HI)
    eod_tis = set(df.loc[m_eod, "sig_ti"].to_numpy(np.int32).tolist())
    return pool, eod_tis


def run_exp2_track_guard_plateau(
    ctx: dict[str, Any], pol_pool: pd.DataFrame, pol_ctx: dict[str, Any],
    all_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exp 2: W4C_TRACK_GUARD_PLATEAU_11_13_15T inside L5.3 + L6_POL_PURE."""
    print("\n=== EXP 2: W4C_TRACK_GUARD_PLATEAU_11_13_15T ===", flush=True)
    px, dates, c300 = ctx["px"], ctx["px"]["dates"], ctx["px"]["c300_c"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    i0_o = int(np.searchsorted(dates, eng.OOS26_LO, side="left"))

    tiers = [("ALL_0T", 0.0), ("11T", 11000.0), ("12T", 12000.0), ("13T_LIVE", 13000.0),
             ("14T", 14000.0), ("15T", 15000.0), ("17T", 17000.0)]

    # Reference L5.2+T4 (no guard) to audit vetoed trades
    p_noguard, _ = _build_guard_variant(ctx, 1e12)
    _, tr_ng, _ = eng.evaluate_full_report(p_noguard, px, "TG_NO_GUARD_REF", "W4C_EXP2_L53", frictions=(80.0,), include_rerun_ex3=False)
    ew_ng = tr_ng["ew80"]

    summary_rows: list[dict[str, Any]] = []
    tr_13_comb, tr_13_l53 = {}, {}
    comb_pools: dict[str, tuple[pd.DataFrame, set[int], dict[str, pd.DataFrame]]] = {}
    mc_ref_f, mc_ref_o = None, None

    # Build 13T first for reference comparison
    p13, e13 = _build_guard_variant(ctx, 13000.0)
    _, _, mc_ref_f, mc_ref_o = _mc50_both(p13, px, pol_pool, "causal_eod_same0925", e13)

    for nm, thr_yi in tiers:
        pg, eg = _build_guard_variant(ctx, thr_yi)
        r_l53, tr_l53, _ = eng.evaluate_full_report(pg, px, f"TG_{nm}_L53", "W4C_EXP2_L53", include_rerun_ex3=False)
        r_c25, r_c35, tr_c, _ = eval_with_0935_override(pg, px, f"TG_{nm}_CMB", "W4C_EXP2_CMB", pol_pool, eg, True)
        all_rows.extend([compact_row(r_l53), compact_row(r_c25), compact_row(r_c35)])
        comb_pools[nm] = (pg, eg, tr_c)
        if nm == "13T_LIVE":
            tr_13_l53, tr_13_comb = tr_l53, tr_c

        ew_g = tr_l53["ew80"]
        g_dates = set(ew_g["entry_date"].astype(str)) if not ew_g.empty else set()
        vetoed = ew_ng[~ew_ng["entry_date"].isin(g_dates)]
        v26 = vetoed[vetoed["entry_date"] >= eng.OOS26_LO]
        mc_f, mc_o, _, _ = _mc50_both(pg, px, pol_pool, "causal_eod_same0925", eg, mc_ref_f, mc_ref_o)
        rec = {
            "tier": nm, "thr_yi": thr_yi, "nDays": r_l53["nDays"],
            "n_vetoed_vs_noguard": int(len(vetoed)),
            "vetoed_wr": round(float((vetoed["ret"] > 0).mean() * 100.0), 1) if len(vetoed) else 0.0,
            "vetoed_mean": round(float(vetoed["ret"].mean() * 100.0), 2) if len(vetoed) else 0.0,
            "vetoed_2026_n": int(len(v26)),
            "L53_DEV1S": r_l53["DEV25_1S80_mult"], "L53_O26_1S": r_l53["OOS26_1S80_mult"], "L53_FULL_EW": r_l53["FULL_EW80_mult"], "L53_FULL_1S": r_l53["FULL_1S80_mult"],
            "CMB_DEV1S_0935": r_c35["DEV25_1S80_mult"], "CMB_O26_1S_0935": r_c35["OOS26_1S80_mult"],
            "CMB_FULL_EW": r_c25["FULL_EW80_mult"], "CMB_FULL_2S": r_c25["FULL_2S80_mult"],
            "CMB_FULL_1S_0935": r_c35["FULL_1S80_mult"], "CMB_FULL_1S120_0935": r_c35["FULL_1S120_mult"],
            "CMB_FULL_1S_dEx3": r_c35["FULL_1S80_dEx3"], "CMB_MC50_Med": mc_f["MC50_Med"], "CMB_MC50_Beat13T": mc_f["Beat_Ref_Pct"],
        }
        summary_rows.append(rec)
        print(f"  [EXP2 TG_{nm:8s}] L53(EW={rec['L53_FULL_EW']:5.1f} 1S={rec['L53_FULL_1S']:5.1f}) | CMB_0935(DEV1S={rec['CMB_DEV1S_0935']:5.1f} O26={rec['CMB_O26_1S_0935']:.2f} FULL={rec['CMB_FULL_1S_0935']:5.1f} dEx3={rec['CMB_FULL_1S_dEx3']:5.1f}) | MC50={mc_f['MC50_Med']}", flush=True)

    decomps = {nm: eng.decompose_1s_delta(tr_13_comb["s1_80_full_0935"], comb_pools[nm][2]["s1_80_full_0935"]) for nm, _ in tiers}
    syn04, df_pit, mkt_ctx, mkt_map = pol_ctx["syn04"], pol_ctx["df_pit"], pol_ctx["mkt_ctx"], ctx["mkt_map"]

    def _eval_tg_j50(p: dict[str, float]) -> dict[str, float]:
        pg, eg = _build_guard_variant(ctx, p["tg_thr_yi"], 2.0)
        pf, _, _ = syn04.build_l6_pol_pure_candidates(
            eng.FULL_HI, df_pit, px, mkt_ctx, dd_thr=-abs(p["pol_dd_abs"]), up_thr=p["pol_up_thr"],
            ret20_thr=-abs(p["pol_ret20_abs"]), pos60_thr=p["pol_pos60_thr"], hold_d=max(8, int(round(p["pol_hold_d"]))),
        )
        pp = eng.prep_cands_pool(pd.DataFrame({
            "sig_date": pf["sig_date"].astype(str).to_numpy(), "code6": pf["code6"].astype(str).str.zfill(6).to_numpy(),
            "name": pf["name"].astype(str).to_numpy(), "score": pf["score"].to_numpy(np.float64) + 100.0,
            "tie": pf["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4, "hold_d": np.int16(max(8, int(round(p["pol_hold_d"])))),
            "exit_mode": "l52_trail", "branch": "L6_POL_PURE",
            "mkt_yi": pd.Series(pf["sig_date"].astype(str)).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
        }), px, eng.FULL_HI, excl_924=True)
        dr_f, tf, _ = eng.sim_1slot(pg, px, i0_f, i1_f, 80.0, pp, "causal_eod_same0925", eg)
        dr_o, to, _ = eng.sim_1slot(pg, px, i0_o, i1_f, 80.0, pp, "causal_eod_same0925", eg)
        return {
            "CMB_FULL_1S80": eng.slice_metrics_full(dates[i0_f : i1_f + 1], dr_f, c300[i0_f : i1_f + 1], tf, eng.FULL_LO, eng.FULL_HI)["mult"],
            "CMB_OOS26_1S80": eng.slice_metrics_full(dates[i0_o : i1_f + 1], dr_o, c300[i0_o : i1_f + 1], to, eng.OOS26_LO, eng.OOS26_HI)["mult"],
        }

    j50_tg = eng.run_joint50_perturbation(
        _eval_tg_j50,
        {"tg_thr_yi": 13000.0, "pol_dd_abs": 0.08, "pol_up_thr": 0.60, "pol_ret20_abs": 0.10, "pol_pos60_thr": 0.55, "pol_hold_d": 15.0},
        n_draws=50, jitter=0.10, seed=4804,
    )
    print(f"  [EXP2 J50 ±10%] {j50_tg['CMB_FULL_1S80']}", flush=True)
    return {"plateau_rows": summary_rows, "decomps_vs_13T": decomps, "joint50_cmb_10": j50_tg}


def _pol_ge20t_variant_pool(
    ctx: dict[str, Any], pen: float = 0.0, min_res: int = 2, demote_tier: bool = False,
) -> tuple[pd.DataFrame, set[int]]:
    """Apply physical >=2.0T soft score penalty / higher resonance / tier demotion to L5.3 POL (NO MSHK)."""
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52, sc53h = bun53["b52"], bun53["sc53_pol_hyb"]
    br = b52["br"]
    mkt_row = pd.Series(df["date"].astype(str).str[:10]).map(mkt_map).fillna(10000.0).to_numpy(np.float64)
    is_pol_hi = (br == "POL") & (sc53h >= 95.0) & (mkt_row >= 20000.0)

    sc_v = sc53h.copy()
    if pen > 0.0:
        sc_v = np.where(is_pol_hi, sc_v - pen, sc_v)
        sc_v = s4a._apply_npol_ge2(df, sc_v, br)
    if min_res > 2:
        m_p_hi = (br == "POL") & (sc_v >= 95.0) & (mkt_row >= 20000.0)
        if m_p_hi.any():
            dc = df.loc[m_p_hi, "date"].value_counts()
            keep_d = df["date"].isin(dc[dc >= min_res].index).to_numpy()
            sc_v = np.where(m_p_hi & (~keep_d), -1e9, sc_v)

    tr_v = b52["tr"].copy()
    if demote_tier:
        tr_v = np.where(is_pol_hi, 1, tr_v).astype(np.int32)

    cands = eng.build_l53_cands_df(df, mkt_map, sc_v, br, b52["hd"], tr_v, b52["tie"], b52["veto"], eng.FULL_HI)
    pool = eng.prep_cands_pool(cands, px, eng.FULL_HI, excl_924=True)
    v_arr = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
    m_eod = np.isfinite(sc_v) & (sc_v >= 95.0) & (~v_arr) & (df["date"].astype(str).str[:10].to_numpy() <= eng.FULL_HI)
    eod_tis = set(df.loc[m_eod, "sig_ti"].to_numpy(np.int32).tolist())
    return pool, eod_tis


def run_exp3_pol_ge20t_soft(
    ctx: dict[str, Any], l53_pool: pd.DataFrame, pol_pool: pd.DataFrame,
    base_trades: dict[str, pd.DataFrame], all_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exp 3: W4C_POL_GE20T_SOFT_PENALTY_TEST (pure turnover soft penalty / resonance, ZERO MSHK)."""
    print("\n=== EXP 3: W4C_POL_GE20T_SOFT_PENALTY_TEST ===", flush=True)
    px = ctx["px"]
    ew_b = base_trades["ew80"]
    pol_hi_trades = ew_b[(ew_b["branch"] == "POL") & (ew_b["sig_date"].isin(
        set(l53_pool.loc[(l53_pool["branch"] == "POL") & (l53_pool["mkt_yi"] >= 20000.0), "sig_date"])
    ))].copy()
    pol_hi_records = [
        {"sig_date": str(r.sig_date), "entry_date": str(r.entry_date), "code6": str(r.code6),
         "name": str(r.name), "ret_pct": round(float(r.ret) * 100.0, 2),
         "era": "OOS26" if str(r.entry_date) >= eng.OOS26_LO else "DEV25"}
        for r in pol_hi_trades.itertuples(index=False)
    ]
    l6_pol_ge20_n = int((pol_pool["mkt_yi"] >= 20000.0).sum()) if not pol_pool.empty else 0

    variants = [
        ("POL20T_PEN3", 3.0, 2, False),
        ("POL20T_PEN5", 5.0, 2, False),
        ("POL20T_PEN8", 8.0, 2, False),
        ("POL20T_PEN10", 10.0, 2, False),
        ("POL20T_PEN12", 12.0, 2, False),
        ("POL20T_RES_N3", 0.0, 3, False),
        ("POL20T_RES_N6", 0.0, 6, False),
        ("POL20T_RES_N10", 0.0, 10, False),
        ("POL20T_TIER1", 0.0, 2, True),
    ]
    exp3_rows: list[dict[str, Any]] = []
    for nm, pen, mr, dem in variants:
        pg, eg = _pol_ge20t_variant_pool(ctx, pen, mr, dem)
        r_l53, _, _ = eng.evaluate_full_report(pg, px, f"{nm}_L53", "W4C_EXP3_L53", include_rerun_ex3=False)
        r_c25, r_c35, _, _ = eval_with_0935_override(pg, px, f"{nm}_CMB", "W4C_EXP3_CMB", pol_pool, eg, True)
        all_rows.extend([compact_row(r_l53), compact_row(r_c25), compact_row(r_c35)])
        exp3_rows.append({
            "variant": nm, "nDays": r_l53["nDays"],
            "L53_DEV_EW": r_l53["DEV25_EW80_mult"], "L53_DEV_1S": r_l53["DEV25_1S80_mult"],
            "L53_O26_EW": r_l53["OOS26_EW80_mult"], "L53_O26_1S": r_l53["OOS26_1S80_mult"],
            "L53_FULL_EW": r_l53["FULL_EW80_mult"], "L53_FULL_1S": r_l53["FULL_1S80_mult"],
            "CMB_DEV_1S_0935": r_c35["DEV25_1S80_mult"], "CMB_O26_1S_0935": r_c35["OOS26_1S80_mult"],
            "CMB_FULL_1S_0935": r_c35["FULL_1S80_mult"], "CMB_FULL_dEx3": r_c35["FULL_1S80_dEx3"],
        })
        print(f"  [EXP3 {nm:15s}] n={r_l53['nDays']} | L53(DEV_EW={r_l53['DEV25_EW80_mult']} DEV_1S={r_l53['DEV25_1S80_mult']} O26_EW={r_l53['OOS26_EW80_mult']} O26_1S={r_l53['OOS26_1S80_mult']} FULL_1S={r_l53['FULL_1S80_mult']}) | CMB_0935(DEV={r_c35['DEV25_1S80_mult']} O26={r_c35['OOS26_1S80_mult']} FULL={r_c35['FULL_1S80_mult']})", flush=True)

    return {"pol_ge20t_base_trades": pol_hi_records, "l6_pol_pure_ge20t_rows": l6_pol_ge20_n, "variants": exp3_rows}


def run_exp4_dynamic_regime_falsification(
    ctx: dict[str, Any], l53_pool: pd.DataFrame, pol_pool: pd.DataFrame,
    eod_base_tis: set[int], all_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exp 4: W4C_DYNAMIC_REGIME_SWITCH_OOS_FALSIFICATION (strict <= t-1 walk-forward)."""
    print("\n=== EXP 4: W4C_DYNAMIC_REGIME_SWITCH_OOS_FALSIFICATION ===", flush=True)
    px, dates = ctx["px"], ctx["px"]["dates"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1

    # 1. Precompute strictly causal standalone branch EW daily returns & closed trades
    branches = ("POL", "SG", "PB", "US")
    br_dr: dict[str, np.ndarray] = {}
    br_tr: dict[str, pd.DataFrame] = {}
    for br_n in branches:
        sub_p = l53_pool[l53_pool["branch"] == br_n].copy()
        dr_b, tr_b, _ = eng.sim_ew(sub_p, px, i1_f, 80.0)
        br_dr[br_n] = dr_b
        br_tr[br_n] = tr_b

    nonpol_p = l53_pool[l53_pool["branch"] != "POL"].copy()
    br_dr["NONPOL"], br_tr["NONPOL"], _ = eng.sim_ew(nonpol_p, px, i1_f, 80.0)

    # Precompute causal closed trades by turnover tier x branch group
    def _to_tier(myi: float) -> str:
        return "LT13T" if myi < 13000.0 else ("13_20T" if myi < 20000.0 else "GE20T")

    l53_pool = l53_pool.copy()
    l53_pool["to_tier"] = l53_pool["mkt_yi"].map(_to_tier)
    to_tr: dict[tuple[str, str], pd.DataFrame] = {}
    for t_nm in ("LT13T", "13_20T", "GE20T"):
        for grp_nm, m_g in [("ALL", l53_pool["to_tier"] == t_nm),
                            ("POL", (l53_pool["to_tier"] == t_nm) & (l53_pool["branch"] == "POL")),
                            ("NONPOL", (l53_pool["to_tier"] == t_nm) & (l53_pool["branch"] != "POL"))]:
            _, tr_g, _ = eng.sim_ew(l53_pool[m_g].copy(), px, i1_f, 80.0)
            to_tr[(t_nm, grp_nm)] = tr_g

    # Precompute Track Guard 1.1T / 1.3T / 1.5T causal 1S daily returns & pools
    tg_pools: dict[str, pd.DataFrame] = {}
    tg_dr1: dict[str, np.ndarray] = {}
    for t_nm, t_yi in [("11T", 11000.0), ("13T", 13000.0), ("15T", 15000.0)]:
        pg, _ = _build_guard_variant(ctx, t_yi)
        tg_pools[t_nm] = pg
        dr1, _, _ = eng.sim_1slot(pg, px, i0_f, i1_f, 80.0)
        tg_dr1[t_nm] = dr1

    def _win_ret(dr_arr: np.ndarray, t: int, w: int) -> float:
        lo = max(0, t - w)
        if t <= lo:
            return 0.0
        return float(np.prod(1.0 + dr_arr[lo:t]) - 1.0)

    def _closed_stats(tdf: pd.DataFrame, t: int, w: int | None) -> tuple[int, float]:
        if tdf is None or tdf.empty:
            return 0, 0.0
        m = tdf["ex_t"] <= (t - 1)
        if w is not None:
            m = m & (tdf["ex_t"] >= (t - w))
        sub = tdf.loc[m, "ret"]
        return int(len(sub)), (float(sub.mean()) if len(sub) else 0.0)

    def _build_dyn_pool(kind: str, w: int | None) -> pd.DataFrame:
        rows_out = []
        for et, grp in l53_pool.groupby("ent_ti", sort=False):
            t = int(et)
            if kind == "PRIO_4BR":
                perf = {b: _win_ret(br_dr[b], t, w) for b in branches}
                cnts = {b: _closed_stats(br_tr[b], t, w)[0] for b in branches}
                if sum(1 for v in cnts.values() if v >= 2) >= 2:
                    ordered = sorted(branches, key=lambda b: (perf[b] if cnts[b] >= 2 else -1.0), reverse=True)
                    tmap = {b: 4 - i for i, b in enumerate(ordered)}
                    g2 = grp.copy()
                    g2["score"] = g2["branch"].map(tmap).astype(np.float64) * 1000.0 + g2["raw_score"]
                    rows_out.append(g2)
                else:
                    rows_out.append(grp)
            elif kind == "PRIO_POL_NONPOL":
                n_p, _ = _closed_stats(br_tr["POL"], t, w)
                n_np, _ = _closed_stats(br_tr["NONPOL"], t, w)
                r_p, r_np = _win_ret(br_dr["POL"], t, w), _win_ret(br_dr["NONPOL"], t, w)
                g2 = grp.copy()
                if n_p >= 2 and n_np >= 2 and r_np > r_p:
                    tr_new = np.where(g2["branch"] == "POL", 1.0, 3.0)
                    g2["score"] = tr_new * 1000.0 + g2["raw_score"]
                rows_out.append(g2)
            elif kind == "DROP_NEG_BR":
                keep_mask = np.ones(len(grp), dtype=bool)
                for idx_r, br_n in enumerate(grp["branch"]):
                    nc, mc = _closed_stats(br_tr[str(br_n)], t, w)
                    if nc >= 3 and mc < 0.0:
                        keep_mask[idx_r] = False
                if keep_mask.any():
                    rows_out.append(grp.loc[keep_mask])
            elif kind == "TO_BRANCH_GATE":
                bk = str(grp["to_tier"].iloc[0])
                keep_mask = np.ones(len(grp), dtype=bool)
                for idx_r, br_n in enumerate(grp["branch"]):
                    bg = "POL" if str(br_n) == "POL" else "NONPOL"
                    nc, mc = _closed_stats(to_tr[(bk, bg)], t, w)
                    if nc < 3 and w is not None:
                        nc, mc = _closed_stats(to_tr[(bk, bg)], t, None)
                    if nc >= 3 and mc < 0.0:
                        keep_mask[idx_r] = False
                if keep_mask.any():
                    rows_out.append(grp.loc[keep_mask])
            elif kind == "TO_BEST_BR":
                bk = str(grp["to_tier"].iloc[0])
                np_c, mp_c = _closed_stats(to_tr[(bk, "POL")], t, w)
                nn_c, mn_c = _closed_stats(to_tr[(bk, "NONPOL")], t, w)
                if np_c >= 2 and nn_c >= 2:
                    win_bg = "POL" if mp_c >= mn_c else "NONPOL"
                    g2 = grp[grp["branch"].map(lambda x: ("POL" if x == "POL" else "NONPOL") == win_bg)]
                    if not g2.empty:
                        rows_out.append(g2)
                else:
                    rows_out.append(grp)
        if not rows_out:
            return pd.DataFrame()
        df_o = pd.concat(rows_out, ignore_index=True)
        return df_o.sort_values(["ent_ti", "score", "tie", "code6"], ascending=[True, False, False, True], kind="mergesort").reset_index(drop=True)

    def _build_dyn_guard_pool(w: int) -> pd.DataFrame:
        rows_out = []
        all_ets = sorted(set(tg_pools["11T"]["ent_ti"].tolist()))
        by_t = {k: {et: g for et, g in p.groupby("ent_ti", sort=False)} for k, p in tg_pools.items()}
        for et in all_ets:
            best_k = max(("13T", "11T", "15T"), key=lambda k: _win_ret(tg_dr1[k], int(et), w))
            g = by_t[best_k].get(et)
            if g is not None and not g.empty:
                rows_out.append(g)
        return pd.concat(rows_out, ignore_index=True).sort_values(["ent_ti", "score", "tie", "code6"], ascending=[True, False, False, True], kind="mergesort").reset_index(drop=True)

    specs_4: list[tuple[str, pd.DataFrame]] = []
    for w in (60, 120, 250):
        specs_4.append((f"DYN_PRIO4BR_W{w}", _build_dyn_pool("PRIO_4BR", w)))
        specs_4.append((f"DYN_POL_VS_NONPOL_W{w}", _build_dyn_pool("PRIO_POL_NONPOL", w)))
        specs_4.append((f"DYN_DROP_NEG_BR_W{w}", _build_dyn_pool("DROP_NEG_BR", w)))
        specs_4.append((f"DYN_TO_BR_GATE_W{w}", _build_dyn_pool("TO_BRANCH_GATE", w)))
        specs_4.append((f"DYN_GUARD_W{w}", _build_dyn_guard_pool(w)))
    specs_4.append(("DYN_TO_BR_GATE_EXP", _build_dyn_pool("TO_BRANCH_GATE", None)))
    specs_4.append(("DYN_TO_BEST_BR_W250", _build_dyn_pool("TO_BEST_BR", 250)))
    specs_4.append(("DYN_TO_BEST_BR_EXP", _build_dyn_pool("TO_BEST_BR", None)))

    dyn_rows: list[dict[str, Any]] = []
    best_dyn: tuple[str, pd.DataFrame] | None = None
    best_score = -1.0
    for nm, dp in specs_4:
        r_d, _, _ = eng.evaluate_full_report(dp, px, nm, "W4C_EXP4_DYN", include_rerun_ex3=False)
        all_rows.append(compact_row(r_d))
        rec = {
            "spec": nm, "nDays": r_d["nDays"],
            "DEV_EW": r_d["DEV25_EW80_mult"], "DEV_2S": r_d["DEV25_2S80_mult"], "DEV_1S": r_d["DEV25_1S80_mult"],
            "O26_EW": r_d["OOS26_EW80_mult"], "O26_2S": r_d["OOS26_2S80_mult"], "O26_1S": r_d["OOS26_1S80_mult"],
            "FULL_EW": r_d["FULL_EW80_mult"], "FULL_2S": r_d["FULL_2S80_mult"], "FULL_1S": r_d["FULL_1S80_mult"],
            "FULL_1S_dEx3": r_d["FULL_1S80_dEx3"], "FULL_1S_mdd": r_d["FULL_1S80_mdd"],
            "beats_DEV_1S": bool(r_d["DEV25_1S80_mult"] > 104.63),
            "beats_O26_1S": bool(r_d["OOS26_1S80_mult"] > 4.52),
            "beats_BOTH_1S": bool(r_d["DEV25_1S80_mult"] > 104.63 and r_d["OOS26_1S80_mult"] > 4.52),
        }
        dyn_rows.append(rec)
        if r_d["FULL_1S80_mult"] > best_score:
            best_score = r_d["FULL_1S80_mult"]
            best_dyn = (nm, dp)
        print(f"  [EXP4 {nm:24s}] n={r_d['nDays']:3d} | DEV(EW={r_d['DEV25_EW80_mult']:5.1f} 1S={r_d['DEV25_1S80_mult']:6.2f}) | O26(EW={r_d['OOS26_EW80_mult']:.2f} 1S={r_d['OOS26_1S80_mult']:.2f}) | FULL_1S={r_d['FULL_1S80_mult']:6.2f} dEx3={r_d['FULL_1S80_dEx3']:5.1f}", flush=True)

    # Also test best dynamic pool inside L5.3 + L6_POL_PURE (using top1 sig_tis from dyn pool)
    best_cmb_row = None
    if best_dyn is not None:
        b_nm, b_dp = best_dyn
        b_eod = set(b_dp["sig_ti"].to_numpy(np.int32).tolist()) & eod_base_tis
        # Include any non-buyable eod signals? Better: use b_dp sig_tis union EOD signals whose date wasn't blocked
        _, r_b35, _, _ = eval_with_0935_override(b_dp, px, f"{b_nm}_CMB", "W4C_EXP4_CMB", pol_pool, b_eod, True)
        all_rows.append(compact_row(r_b35))
        best_cmb_row = compact_row(r_b35)
    return {"dynamic_rows": dyn_rows, "best_dyn_combined": best_cmb_row}


def main() -> None:
    t0 = time.time()
    print("[W4C] Loading unified mother panel & verifying 2024-12-31 zero drift...", flush=True)
    ctx = eng.load_unified_mother_and_px(eng.FULL_HI, verify_trunc24=True, build_avm20=False)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52, sc53h = bun53["b52"], bun53["sc53_pol_hyb"]

    l53_cands = eng.build_l53_cands_df(df, mkt_map, sc53h, b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"], eng.FULL_HI)
    l53_pool = eng.prep_cands_pool(l53_cands, px, eng.FULL_HI, excl_924=True)
    veto_arr = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
    m_eod_base = np.isfinite(sc53h) & (sc53h >= 95.0) & (~veto_arr) & (df["date"].astype(str).str[:10].to_numpy() <= eng.FULL_HI)
    eod_base_tis = set(df.loc[m_eod_base, "sig_ti"].to_numpy(np.int32).tolist())

    inst02 = _load_mod("inst02_w4c", RD067_DIR / "02_l6_inst_engine.py")
    syn04 = _load_mod("syn04_w4c", RD067_DIR / "04_l60_synthesizer.py")
    df_pit, _, mkt_ctx = inst02.load_all_pit_data(eng.FULL_HI)
    pol_full, _, _ = syn04.build_l6_pol_pure_candidates(eng.FULL_HI, df_pit, px, mkt_ctx)
    pol_tr, _, _ = syn04.build_l6_pol_pure_candidates(eng.IS_HI)
    f_s = pol_full[pol_full["sig_date"] <= eng.IS_HI].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    t_s = pol_tr.sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(f_s) == len(t_s) and float(np.max(np.abs(f_s["score"].to_numpy(np.float64) - t_s["score"].to_numpy(np.float64)))) == 0.0
    pol_pool = eng.prep_cands_pool(pd.DataFrame({
        "sig_date": pol_full["sig_date"].astype(str).to_numpy(),
        "code6": pol_full["code6"].astype(str).str.zfill(6).to_numpy(),
        "name": pol_full["name"].astype(str).to_numpy(),
        "score": pol_full["score"].to_numpy(np.float64) + 100.0,
        "tie": pol_full["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4,
        "hold_d": np.int16(15), "exit_mode": "l52_trail", "branch": "L6_POL_PURE",
        "mkt_yi": pd.Series(pol_full["sig_date"].astype(str)).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
    }), px, eng.FULL_HI, excl_924=True)
    pol_ctx = {"syn04": syn04, "df_pit": df_pit, "mkt_ctx": mkt_ctx}

    _, base_trades, _ = eng.evaluate_full_report(l53_pool, px, "L53_PARITY_REF", "REF", frictions=(80.0,), include_rerun_ex3=False)
    all_rows: list[dict[str, Any]] = []
    exp1 = run_exp1_nonpol_dd6r5(ctx, l53_pool, m_eod_base, eod_base_tis, pol_pool, pol_ctx, all_rows)
    exp2 = run_exp2_track_guard_plateau(ctx, pol_pool, pol_ctx, all_rows)
    exp3 = run_exp3_pol_ge20t_soft(ctx, l53_pool, pol_pool, base_trades, all_rows)
    exp4 = run_exp4_dynamic_regime_falsification(ctx, l53_pool, pol_pool, eod_base_tis, all_rows)

    res_df = pd.DataFrame(all_rows)
    csv_p = eng.RD068_DIR / "w4c_results.csv"
    res_df.to_csv(csv_p, index=False)

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb,
        "trunc24": ctx["trunc24"],
        "exp1_nonpol_dd6r5": exp1,
        "exp2_track_guard_plateau": exp2,
        "exp3_pol_ge20t_soft": exp3,
        "exp4_dynamic_falsification": exp4,
    }
    json_p = eng.RD068_DIR / "w4c_summary.json"
    json_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n[W4C DONE] rows={len(res_df)} elapsed={summary['elapsed_sec']}s peak_rss={rss_mb}MB -> {csv_p.name}", flush=True)


if __name__ == "__main__":
    main()

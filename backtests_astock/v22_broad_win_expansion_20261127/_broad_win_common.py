#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_broad_win_common.py — Shared Core for V22.0 Broad-Win Expansion Audit (2026-11-27):
  - Baseline SSOT: Pure_V21_P2_SJ114_E4_Pos5 (n=276, 5Y=4.1655e9, MDD=28.80%, Sh=5.813)
  - 7 D15 windows + Exact daily MTM + Ex-Top5 MTM + 60-month & 20-quarter win rates
  - Standalone & incremental trade cohort stats (IS_2123 vs OOS_2426) + Dual-Scissors
  - Multi-slot simulators:
      1) Fixed-Weight Daily-Rebalanced (matching RD053 50/50 SSOT, generalized to 60/40, 70/30, 33*3, D5)
      2) Strict Cash-Conserving Non-Rebalanced Real Ledger (cross-check without impossible mid-hold rebalance)
  - Suboptimal pool extractors (20cm 76-79 + RD051, 2to3 84-89, 1to2 285-304.7, 3to4 84-89, pry 150-164, 4to5 110-113)
  - Zero yfinance (D12), SQLite mode=ro, read-only on all production files.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import scipy.stats as stats

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock/v22_broad_win_expansion_20261127"
P1A = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p1a_3to4_4to5_mutual"
P2 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p2_rd049_falsekill_audit"
P3 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
P5 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p5_v22_collision_priority_audit"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
RD051 = f"{SIM}/backtests_astock2/rd051_self_pattern_memory_6strat_20261127"
RD052 = f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127"
WAVE1 = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"

for p in (P5, P3, P2, RD038, RD049, RD052, WAVE1):
    if p not in sys.path:
        sys.path.insert(0, p)

import _p5_engine as p5  # noqa: E402
import _v22_engine as v22  # noqa: E402
import step3_exit_scorecard_and_portfolio_sim as s3_52  # noqa: E402

D15_WINDOWS = list(v22.D15_WINDOWS)
TRD_DAYS_YEAR = 242.0
CORE_HIGH_STRATS = {"3to4", "high", "pry", "2to3"}


def sanitize_json(obj):
    return v22.sanitize_json(obj)


def base_v22_rank_fn():
    """Official Pure_V21_P2_SJ114_E4_Pos5 rank function."""
    return p5.make_engine_s2c_rank_fn({"4to5_S120": 900, "4to5_114_119": 900})


def load_zt_and_5m_lookups(codes: set[str], max_dt: str = "2026-11-16") -> tuple[dict, dict]:
    """Load daily (is_zt, ret_1d) and 5m intraday first-ZT timestamp for given tickers (strictly <= max_dt)."""
    sc_ds = ds.dataset(f"{WAVE1}/stock_day_core_features_pit.parquet", format="parquet")
    flt = ds.field("c6").isin(sorted(codes)) & (ds.field("dt") <= max_dt) & (ds.field("dt") >= "2021-10-01")
    df = sc_ds.scanner(columns=["c6", "dt", "is_zt", "ret_1d", "close", "prev_close_raw", "is_st_pit", "is_20cm"], filter=flt).to_table().to_pandas()
    zt_lu = {}
    zt_px_lu = {}
    for r in df.itertuples(index=False):
        c6 = str(r.c6).zfill(6)
        dt = str(r.dt)[:10]
        zt_lu[(c6, dt)] = (bool(r.is_zt), float(r.ret_1d) / 100.0 if pd.notna(r.ret_1d) else 0.0)
        if pd.notna(r.prev_close_raw) and float(r.prev_close_raw) > 0:
            lim = 0.20 if bool(r.is_20cm) else (0.05 if bool(r.is_st_pit) else 0.10)
            zt_px_lu[(c6, dt)] = round(float(r.prev_close_raw) * (1.0 + lim), 2)

    f5_zt_hhmm = {}
    f5_path = Path(f"{SIM}/data/all_strategies_5m_complete_pit.parquet")
    if f5_path.exists():
        f5_ds = ds.dataset(str(f5_path), format="parquet")
        f5_flt = ds.field("c6").isin(sorted(codes))
        f5 = f5_ds.scanner(columns=["c6", "date", "hhmm_int", "close"], filter=f5_flt).to_table().to_pandas()
        f5["dt"] = f5["date"].astype(str).str[:10]
        f5 = f5[f5["dt"].between("2021-11-16", max_dt)].sort_values(["c6", "dt", "hhmm_int"])
        for (c6, dt), grp in f5.groupby(["c6", "dt"], sort=False):
            c6s = str(c6).zfill(6)
            zpx = zt_px_lu.get((c6s, dt))
            if zpx is None:
                continue
            hit = grp[grp["close"] >= zpx - 0.005]
            if not hit.empty:
                f5_zt_hhmm[(c6s, dt)] = int(hit.iloc[0]["hhmm_int"])
    return zt_lu, f5_zt_hhmm


def build_rd052_zt_maps(ev6: pd.DataFrame, max_dt: str = "2026-11-16", strats_only: set[str] | None = None) -> dict[str, dict]:
    """Build causal RD052 CBL1 5m ZT exit maps at 030bps and 050bps."""
    sub = ev6[
        (ev6["hold_d"] <= max_dt)
        & ev6["cbl1_intra_hit"]
        & ev6["sellable_5m"]
        & ev6["my_zt_at_tld"]
    ].copy()
    if strats_only is not None:
        sub = sub[sub["strategy"].isin(strats_only)].copy()
    sub = sub.sort_values(["trade_uid", "hold_d"]).groupby("trade_uid", as_index=False).first()
    maps = {}
    for fm, slip in [("030", 0.0), ("050", 0.0020)]:  # extra 20bps vs 030 baseline -> total 050bps
        m = {}
        for r in sub.itertuples(index=False):
            nr = (1.0 + float(r.ret_5m_030)) * (1.0 - slip) - 1.0
            m[str(r.trade_uid)] = (str(r.hold_d)[:10], int(r.t_sell), float(nr))
        maps[fm] = m
    return maps


def apply_rd052_to_master_df(master_df: pd.DataFrame, exit_map: dict[str, tuple[str, int, float]], idx_5y: dict[str, int]) -> tuple[pd.DataFrame, int]:
    """Return a copy of master_df with causal earlier RD052 exits patched into exit_date/hhmm/net_ret/mtm_use."""
    df = master_df.copy()
    n_mod = 0
    eds = df["exit_date"].astype(str).tolist()
    ehs = df["exit_hhmm"].astype(int).tolist()
    nrs = df["net_ret"].astype(float).tolist()
    mtms = list(df["mtm_use"])
    bds = df["buy_date"].astype(str).tolist()
    sts = df["strategy"].astype(str).tolist()
    c6s = df["code"].astype(str).str.zfill(6).tolist()
    unts = df["is_untrig"].astype(bool).tolist()

    for i in range(len(df)):
        if unts[i]:
            continue
        uid = f"{sts[i]}|{bds[i]}|{c6s[i]}"
        if uid not in exit_map:
            continue
        ned, neh, nnr = exit_map[uid]
        if (ned < eds[i]) or (ned == eds[i] and neh < ehs[i]):
            mtms[i] = s3_52.rebuild_truncated_mtm(mtms[i], ned, nnr, idx_5y, bds[i])
            eds[i] = ned
            ehs[i] = int(neh)
            nrs[i] = float(nnr)
            n_mod += 1

    df["exit_date"] = eds
    df["exit_hhmm"] = ehs
    df["net_ret"] = nrs
    df["mtm_use"] = mtms
    return df, n_mod


def calc_trade_cohort_stats(df: pd.DataFrame, ret_col: str = "net_ret") -> dict:
    """Compute standalone win rate, mean, median, PLR, NAV across FULL_5Y / IS_2123 / OOS_2426 / WF_2326 / Y2025_2026 / Y2026."""
    if df is None or df.empty:
        return {w: {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "med_pct": 0.0, "plr": 0.0, "nav": 1.0, "ex5_nav": 1.0}
                for w, _, _ in D15_WINDOWS}
    out = {}
    for wn, sdt, edt in D15_WINDOWS:
        sub = df[df["buy_date"].between(sdt, edt)]
        if sub.empty:
            out[wn] = {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "med_pct": 0.0, "plr": 0.0, "nav": 1.0, "ex5_nav": 1.0}
            continue
        r = sub[ret_col].to_numpy(float)
        w, l = r[r > 0], r[r <= 0]
        wr = float((r > 0).mean() * 100.0)
        plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
        nav = float(np.prod(1.0 + r))
        sr = np.sort(r)
        ex5 = float(np.prod(1.0 + sr[:-5])) if len(r) > 5 else 1.0
        out[wn] = {
            "n": int(len(r)),
            "wr_pct": round(wr, 2),
            "mean_pct": round(float(r.mean() * 100.0), 2),
            "med_pct": round(float(np.median(r) * 100.0), 2),
            "plr": round(plr, 2),
            "nav": round(nav, 4),
            "ex5_nav": round(ex5, 4),
        }
    return out


def single_slot_dedup_df(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal standalone single-slot simulation on a candidate DataFrame."""
    if df is None or df.empty:
        return pd.DataFrame()
    srt = df.sort_values(["buy_date", "score", "buy_hhmm", "code"], ascending=[True, False, True, True], kind="mergesort")
    taken = []
    cur_ed, cur_eh = "", 0
    for r in srt.itertuples(index=False):
        bh = int(getattr(r, "buy_hhmm", 925))
        eh = int(getattr(r, "exit_hhmm", 1500))
        if str(r.exit_date) <= str(r.buy_date):
            continue
        if (not cur_ed) or (str(r.buy_date) > cur_ed) or (str(r.buy_date) == cur_ed and bh > cur_eh):
            taken.append(r._asdict())
            cur_ed, cur_eh = str(r.exit_date), eh
    return pd.DataFrame(taken)


def calc_monthly_quarterly_metrics(dr_5y: np.ndarray, cal_5y: list[str]) -> dict:
    """Compute exact calendar monthly (61 cal / 60 complete) & quarterly (21 cal / 20 complete) win rates."""
    s = pd.DataFrame({"dt": cal_5y, "mult": 1.0 + np.asarray(dr_5y, dtype=float)})
    s["ym"] = s["dt"].str[:7]
    s["yq"] = pd.to_datetime(s["dt"]).dt.to_period("Q").astype(str)
    s["yr"] = s["dt"].str[:4]

    m_ser = s.groupby("ym", sort=True)["mult"].prod() - 1.0
    m_act = m_ser[np.abs(m_ser.to_numpy(float)) > 1e-10]
    m_vals = m_ser.to_numpy(float) * 100.0
    m_60_end = m_ser.iloc[1:]  # 2021-12..2026-11 (60 months)
    m_60_beg = m_ser.iloc[:-1]  # 2021-11..2026-10 (60 months)

    q_ser = s.groupby("yq", sort=True)["mult"].prod() - 1.0
    q_act = q_ser[np.abs(q_ser.to_numpy(float)) > 1e-10]
    q_vals = q_ser.to_numpy(float) * 100.0
    q_20_end = q_ser.iloc[1:]  # 2022Q1..2026Q4 (20 quarters)
    q_20_beg = q_ser.iloc[:-1]  # 2021Q4..2026Q3 (20 quarters)

    y_ser = s.groupby("yr", sort=True)["mult"].prod() - 1.0

    def _stat_series(ser: pd.Series) -> dict:
        v = ser.to_numpy(float)
        n = len(v)
        pos = int((v > 1e-10).sum())
        neg = int((v < -1e-10).sum())
        flat = n - pos - neg
        vp = v * 100.0
        return {
            "total": int(n),
            "pos_cnt": pos,
            "neg_cnt": neg,
            "flat_cnt": flat,
            "pos_pct": round(pos / max(1, n) * 100.0, 2),
            "mean_pct": round(float(np.mean(vp)), 2) if n else 0.0,
            "med_pct": round(float(np.median(vp)), 2) if n else 0.0,
            "min_pct": round(float(np.min(vp)), 2) if n else 0.0,
            "max_pct": round(float(np.max(vp)), 2) if n else 0.0,
        }

    return {
        "m60_2112_2611": _stat_series(m_60_end),
        "m60_2111_2610": _stat_series(m_60_beg),
        "m61_all_cal": _stat_series(m_ser),
        "m_active_only": _stat_series(m_act),
        "m_is_2123": _stat_series(m_ser[m_ser.index <= "2023-12"]),
        "m_oos_2426": _stat_series(m_ser[m_ser.index >= "2024-01"]),
        "q20_22q1_26q4": _stat_series(q_20_end),
        "q20_21q4_26q3": _stat_series(q_20_beg),
        "q21_all_cal": _stat_series(q_ser),
        "q_active_only": _stat_series(q_act),
        "yearly_ret_pct": {str(k): round(float(v * 100.0), 2) for k, v in y_ser.items()},
        "monthly_sharpe": round(float(np.mean(m_vals) / np.std(m_vals, ddof=1) * math.sqrt(12.0)), 3) if np.std(m_vals, ddof=1) > 1e-12 else 0.0,
        "monthly_series_pct": {str(k): round(float(v * 100.0), 2) for k, v in m_ser.items()},
        "quarterly_series_pct": {str(k): round(float(v * 100.0), 2) for k, v in q_ser.items()},
    }


def _replay_cash_dr(
    tr_df: pd.DataFrame,
    cal_5y: list[str],
    idx_5y: dict[str, int],
    weights: list[float],
) -> np.ndarray:
    """Replay strict cash-conserving non-rebalanced daily return series given scheduled trades."""
    T = len(cal_5y)
    n_slots = len(weights)
    by_day_tr: dict[str, list] = {}
    if tr_df is not None and not tr_df.empty:
        for r in tr_df.itertuples(index=False):
            by_day_tr.setdefault(str(r.buy_date)[:10], []).append(r)

    cash = 1.0
    slot_mv = [0.0] * n_slots
    slot_row = [None] * n_slots
    slot_segs: list[dict[int, float]] = [{} for _ in range(n_slots)]

    dr_cash = np.zeros(T, dtype=float)
    prev_eq = 1.0
    for ti, dt in enumerate(cal_5y):
        events = []
        for s_i in range(n_slots):
            if slot_row[s_i] is not None and str(slot_row[s_i].exit_date)[:10] == dt:
                events.append((int(slot_row[s_i].exit_hhmm), 0, s_i, slot_row[s_i]))
        for r in by_day_tr.get(dt, []):
            events.append((int(r.buy_hhmm), 1, int(getattr(r, "slot_idx", 0)), r))
        events.sort(key=lambda x: (x[0], x[1], x[2]))

        for _, is_entry, s_i, r in events:
            if is_entry == 0:
                m_exit = slot_segs[s_i].get(ti, 1.0)
                cash += slot_mv[s_i] * m_exit
                slot_mv[s_i] = 0.0
                slot_row[s_i] = None
                slot_segs[s_i] = {}
            else:
                tot_eq_now = cash + sum(slot_mv)
                alloc = min(float(weights[s_i]) * tot_eq_now, cash)
                cash -= alloc
                slot_mv[s_i] = alloc
                slot_row[s_i] = r
                slot_segs[s_i] = {int(t_k): float(m_k) for t_k, m_k in (getattr(r, "mtm_use", None) or [])}

        for s_i in range(n_slots):
            if slot_row[s_i] is not None:
                m_eod = slot_segs[s_i].get(ti, 1.0)
                slot_mv[s_i] *= m_eod

        end_eq = cash + sum(slot_mv)
        dr_cash[ti] = (end_eq / prev_eq) - 1.0 if prev_eq > 0 else 0.0
        prev_eq = end_eq
    return dr_cash


def _calc_ex_top5_mtm_window(
    tr_df: pd.DataFrame,
    cal_5y: list[str],
    idx_5y: dict[str, int],
    sdt: str,
    edt: str,
    weights: list[float] | None,
    cash_mode: bool = False,
) -> tuple[float, float, float]:
    """
    Return (ex_top5_nav_mtm, ex_top5_nav_wt, top5_log_share_pct) for window [sdt, edt].
    Drops top-5 trades in [sdt, edt] by weighted impact (`w_slot * net_ret`), rebuilds exact daily MTM.
    """
    pos = [idx_5y[d] for d in cal_5y if sdt <= d <= edt]
    T_full = len(cal_5y)
    sub = tr_df[tr_df["buy_date"].between(sdt, edt)].copy() if not tr_df.empty else pd.DataFrame()
    if len(sub) <= 5:
        return 1.0, 1.0, 100.0

    w_list = weights if weights is not None else [1.0]
    has_slot = "slot_idx" in sub.columns
    if has_slot:
        sub["_w"] = [float(w_list[int(s)]) for s in sub["slot_idx"]]
    else:
        sub["_w"] = float(w_list[0])
    sub["_wret"] = sub["_w"] * sub["net_ret"].astype(float)

    top5_idx = set(sub.sort_values("_wret", ascending=False).head(5).index.tolist())
    rem_sub = sub.drop(index=list(top5_idx))
    ex5_wt = float(np.prod(1.0 + rem_sub["_wret"].to_numpy(float))) if not rem_sub.empty else 1.0

    if cash_mode:
        dr_ex5 = _replay_cash_dr(rem_sub, cal_5y, idx_5y, w_list)
        dr_all = _replay_cash_dr(sub, cal_5y, idx_5y, w_list)
        ex5_mtm = float(np.prod(1.0 + dr_ex5[pos]))
        full_mtm = float(np.prod(1.0 + dr_all[pos]))
    else:
        n_slots = len(w_list)
        slot_mult = [np.ones(T_full, dtype=float) for _ in range(n_slots)]
        for r in rem_sub.itertuples(index=False):
            s_i = int(getattr(r, "slot_idx", 0)) if has_slot else 0
            segs = getattr(r, "mtm_use", None)
            if segs:
                for ti, m in segs:
                    if 0 <= int(ti) < T_full:
                        slot_mult[s_i][int(ti)] *= float(m)
            else:
                bi, ei = idx_5y.get(r.buy_date), idx_5y.get(r.exit_date)
                if bi is not None and ei is not None and ei > bi:
                    span = ei - bi + 1
                    slot_mult[s_i][bi : ei + 1] *= (1.0 + float(r.net_ret)) ** (1.0 / span)

        dr_ex5 = np.zeros(T_full, dtype=float)
        for s_i in range(n_slots):
            dr_ex5 += float(w_list[s_i]) * (slot_mult[s_i] - 1.0)
        ex5_mtm = float(np.prod(1.0 + dr_ex5[pos]))

        sm_all = [np.ones(T_full, dtype=float) for _ in range(n_slots)]
        for r in sub.itertuples(index=False):
            s_i = int(getattr(r, "slot_idx", 0)) if has_slot else 0
            segs = getattr(r, "mtm_use", None)
            if segs:
                for ti, m in segs:
                    if 0 <= int(ti) < T_full:
                        sm_all[s_i][int(ti)] *= float(m)
        dr_all = np.zeros(T_full, dtype=float)
        for s_i in range(n_slots):
            dr_all += float(w_list[s_i]) * (sm_all[s_i] - 1.0)
        full_mtm = float(np.prod(1.0 + dr_all[pos]))

    log_full = math.log(max(1e-12, full_mtm))
    log_ex5 = math.log(max(1e-12, ex5_mtm))
    top5_share = ((log_full - log_ex5) / log_full * 100.0) if log_full > 1e-9 else 0.0
    return ex5_mtm, ex5_wt, round(top5_share, 2)


def evaluate_full_suite(
    name: str,
    group: str,
    sim_res: dict,
    cache: dict,
    base_sim_ref: Optional[dict] = None,
    weights: Optional[list[float]] = None,
    standalone_df: Optional[pd.DataFrame] = None,
    cash_mode: bool = False,
) -> dict:
    """
    Evaluate all 7 D15 windows (strictly MTM NAV!), ex_top5_nav (MTM & weighted),
    60-month & 20-quarter positive rates, incremental added/removed trades (IS & OOS),
    Dual-Scissors counterfactual, and paired t / 1000x permutation tests vs baseline.
    """
    cal_5y = cache["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    bench = cache["bench_5y"]
    csi_5y = bench["csi300_daily_ret"].to_numpy(float)
    ew_5y = bench["alla_ew_daily_ret"].to_numpy(float)

    tr_df = sim_res["trades_df"]
    dr_5y = sim_res["dr_5y"]
    T_full = len(cal_5y)
    w_list = weights if weights is not None else [1.0]

    windows = {}
    for wn, sdt, edt in D15_WINDOWS:
        pos = [idx_5y[d] for d in cal_5y if sdt <= d <= edt]
        dw = dr_5y[pos]
        c3 = csi_5y[pos]
        eww = ew_5y[pos]
        T_w = len(dw)
        mtm_nav = float(np.prod(1.0 + dw))
        cv = np.concatenate([[1.0], np.cumprod(1.0 + dw)])
        pk = np.maximum.accumulate(cv)
        mdd = float(np.max((pk - cv) / pk) * 100.0)
        _, dd2 = v22.calc_top2_dd(dw)
        sd = float(np.std(dw, ddof=1)) if T_w > 1 else 0.0
        sh = float(np.mean(dw) / sd * math.sqrt(TRD_DAYS_YEAR)) if sd > 1e-12 else 0.0
        cagr = (mtm_nav ** (TRD_DAYS_YEAR / T_w) - 1.0) * 100.0 if mtm_nav > 0 else -100.0
        calmar = (cagr / mdd) if mdd > 1e-6 else 0.0
        c3_pct = (float(np.prod(1.0 + c3)) - 1.0) * 100.0
        ew_pct = (float(np.prod(1.0 + eww)) - 1.0) * 100.0

        sub = tr_df[tr_df["buy_date"].between(sdt, edt)] if not tr_df.empty else pd.DataFrame()
        rets = sub["net_ret"].to_numpy(float) if not sub.empty else np.array([])
        wr = float((rets > 0).mean() * 100.0) if len(rets) else 0.0
        wp, ln = rets[rets > 0], rets[rets <= 0]
        plr = float(wp.mean() / abs(ln.mean())) if (len(wp) and len(ln) and ln.mean() < 0) else (99.0 if len(wp) else 0.0)

        ex5_mtm, ex5_wt, top5_share = _calc_ex_top5_mtm_window(tr_df, cal_5y, idx_5y, sdt, edt, weights, cash_mode=cash_mode)
        # Note: for 1-slot (weights is None or [1.0]), use single-slot trade nav==mtm nav; for multi-slot, use exact MTM nav!
        nav_use = mtm_nav
        if len(w_list) == 1 and not sub.empty:
            tr_nav_w = float(np.prod(1.0 + rets))
            # Prefer exact trade product if within floating rounding (<1e-6), else mtm_nav
            if abs(tr_nav_w - mtm_nav) / max(1.0, mtm_nav) < 1e-6:
                nav_use = tr_nav_w

        act_days = int(np.sum(np.abs(dw) > 1e-12))
        tpy = len(rets) / (T_w / TRD_DAYS_YEAR) if T_w > 0 else 0.0
        windows[wn] = {
            "n": int(len(rets)),
            "trades_per_year": round(tpy, 1),
            "wr_pct": round(wr, 2),
            "plr": round(plr, 2),
            "mean_pct": round(float(rets.mean() * 100.0), 2) if len(rets) else 0.0,
            "nav": nav_use,
            "mtm_nav": mtm_nav,
            "ex_top5_nav": ex5_mtm,
            "ex_top5_nav_wt": ex5_wt,
            "top5_log_share_pct": top5_share,
            "daily_mdd_pct": round(mdd, 2),
            "second_mdd_pct": dd2,
            "daily_sharpe": round(sh, 3),
            "daily_calmar": round(calmar, 2),
            "cagr_pct": round(cagr, 2),
            "csi300_pct": round(c3_pct, 2),
            "excess_csi300_pp": round((nav_use - 1.0) * 100.0 - c3_pct, 2),
            "excess_alla_ew_pp": round((nav_use - 1.0) * 100.0 - ew_pct, 2),
            "active_days": act_days,
            "exposure_pct": round(act_days / max(1, T_w) * 100.0, 2),
        }

    mq = calc_monthly_quarterly_metrics(dr_5y, cal_5y)

    # Paired significance vs base_sim_ref across FULL_5Y, WF_2326, IS_2123, OOS_2426
    paired = {}
    diff_audit = {}
    if base_sim_ref is not None:
        ref_dr = base_sim_ref["dr_5y"]
        for wn, sdt, edt in [("FULL_5Y", "2021-11-16", "2026-11-16"), ("IS_2123", "2021-11-16", "2023-12-31"), ("OOS_2426", "2024-01-01", "2026-11-16"), ("WF_2326", "2023-01-03", "2026-11-16")]:
            pos = [idx_5y[d] for d in cal_5y if sdt <= d <= edt]
            paired[wn] = v22.paired_perm_test(dr_5y[pos], ref_dr[pos], n_perm=1000, seed=20261127)

        # Incremental trade diff (added & removed) + Dual-Scissors (for single-slot or overall)
        tb = base_sim_ref["trades_df"]
        kb = {(str(r.buy_date)[:10], str(r.code).zfill(6), str(r.strategy)): r for r in tb.itertuples(index=False)}
        kn = {(str(r.buy_date)[:10], str(r.code).zfill(6), str(r.strategy)): r for r in tr_df.itertuples(index=False)}
        added_rows = [kn[k]._asdict() for k in sorted(set(kn) - set(kb))]
        removed_rows = [kb[k]._asdict() for k in sorted(set(kb) - set(kn))]
        add_df = pd.DataFrame(added_rows) if added_rows else pd.DataFrame()
        rem_df = pd.DataFrame(removed_rows) if removed_rows else pd.DataFrame()
        diff_audit = {
            "n_added": len(added_rows),
            "n_removed": len(removed_rows),
            "added_stats": calc_trade_cohort_stats(add_df),
            "removed_stats": calc_trade_cohort_stats(rem_df),
            "added_list": [
                {"buy_date": r["buy_date"], "exit_date": r["exit_date"], "code": r["code"], "name": r["name"], "strategy": r["strategy"], "score": round(float(r["score"]), 1), "ret_pct": round(float(r["net_ret"]) * 100.0, 2)}
                for r in added_rows[:50]
            ],
            "removed_list": [
                {"buy_date": r["buy_date"], "exit_date": r["exit_date"], "code": r["code"], "name": r["name"], "strategy": r["strategy"], "score": round(float(r["score"]), 1), "ret_pct": round(float(r["net_ret"]) * 100.0, 2)}
                for r in removed_rows[:50]
            ],
        }
        if len(w_list) == 1:
            # Exact single-slot Dual-Scissors
            ev_b_min = {"windows": {wn: {"nav": float(np.prod(1.0 + ref_dr[[idx_5y[d] for d in cal_5y if sdt <= d <= edt]])), "daily_sharpe": 0.0, "daily_mdd_pct": 0.0} for wn, sdt, edt in D15_WINDOWS}}
            ev_n_min = {"windows": {wn: {"nav": windows[wn]["nav"], "daily_sharpe": windows[wn]["daily_sharpe"], "daily_mdd_pct": windows[wn]["daily_mdd_pct"]} for wn in windows}}
            scis = v22.run_dual_scissors_and_diff(name, tr_df, tb, ev_n_min, ev_b_min)
            diff_audit["dual_scissors_5y"] = scis["cf_5y"]
            diff_audit["dual_scissors_wf"] = scis["cf_wf"]

    st_stats = {}
    if standalone_df is not None:
        st_stats = {
            "raw": calc_trade_cohort_stats(standalone_df),
            "single_slot": calc_trade_cohort_stats(single_slot_dedup_df(standalone_df)),
        }

    return {
        "name": name,
        "group": group,
        "weights": w_list,
        "mtm_diff_5y": float(sim_res.get("mtm_diff_5y", 0.0)),
        "windows": windows,
        "monthly_quarterly": mq,
        "paired_vs_base": paired,
        "diff_audit": diff_audit,
        "standalone_pool_stats": st_stats,
    }


def extract_suboptimal_pools(
    c_p2: dict,
    c_base: dict,
    rd051_feat: pd.DataFrame,
    fee_mode: str = "030",
    max_dt: str = "2026-11-16",
    df_4to5_sub: Optional[pd.DataFrame] = None,
) -> dict[str, pd.DataFrame]:
    """Extract standardized suboptimal candidate pools across 20cm / 2to3 / 1to2 / 3to4 / pry / 4to5."""
    rc, mc, _ = v22.eng._fee_cols(fee_mode, "3to4")  # net_ret_030/050, mtm_5y_030/050
    o5 = c_p2["other5_variants"]
    sc20 = c_p2["sc20_aligned"]
    cal_5y = c_p2["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}

    def _std(df_in: pd.DataFrame, st: str, tier_lbl: str, sc_series: np.ndarray | pd.Series) -> pd.DataFrame:
        if df_in.empty:
            return pd.DataFrame(columns=["buy_date","buy_hhmm","exit_date","exit_hhmm","code","name","strategy","tier","score","net_ret","mtm_use","buy_price_val","is_adj_px","is_untrig","bucket","s2c_prio"])
        d = df_in.copy()
        d["score"] = np.asarray(sc_series, dtype=float)
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["exit_date"] = d["exit_date"].astype(str).str[:10]
        d = d[(d["buy_date"] >= "2021-11-16") & (d["exit_date"] <= max_dt)].copy()
        if d.empty:
            return pd.DataFrame(columns=["buy_date","buy_hhmm","exit_date","exit_hhmm","code","name","strategy","tier","score","net_ret","mtm_use","buy_price_val","is_adj_px","is_untrig","bucket","s2c_prio"])
        d["code"] = d["code"].astype(str).str.zfill(6)
        d["buy_hhmm"] = pd.to_numeric(d["buy_hhmm"], errors="coerce").fillna(925).astype(int)
        d["exit_hhmm"] = pd.to_numeric(d["exit_hhmm"], errors="coerce").fillna(1500).astype(int)
        d["strategy"] = st
        d["tier"] = tier_lbl
        rc_s, mc_s, _ = v22.eng._fee_cols(fee_mode, st)
        d["net_ret"] = pd.to_numeric(d[rc_s], errors="coerce").astype(float)
        d["mtm_use"] = d[mc_s]
        d["buy_price_val"] = pd.to_numeric(d.get("buy_price", np.nan), errors="coerce")
        d["is_adj_px"] = False
        d["is_untrig"] = False
        d["bucket"] = tier_lbl
        d["s2c_prio"] = 950
        cols = ["buy_date","buy_hhmm","exit_date","exit_hhmm","code","name","strategy","tier","score","net_ret","mtm_use","buy_price_val","is_adj_px","is_untrig","bucket","s2c_prio"]
        return d[cols].reset_index(drop=True)

    pools = {}

    # --- 1. 20cm suboptimal pools + RD051 merge ---
    d20 = c_p2["pools_ext"]["20cm"].copy()
    f20 = rd051_feat[rd051_feat["strategy"] == "20cm"][
        ["c6", "bd", "same_scene_n", "same_scene_damian_rate", "same_scene_ret_eb_m5", "same_scene_wr_eb_m3", "knn1_k5_ret_eb_m5", "zt_next1d_ret_eb_m5"]
    ].copy()
    d20["c6"] = d20["code"].astype(str).str.zfill(6)
    d20["bd"] = d20["buy_date"].astype(str).str[:10]
    d20 = d20.merge(f20, on=["c6", "bd"], how="left")
    sc20_hyb = np.where(d20["buy_date"] < v22.eng.WF_START, d20["orig_score"].to_numpy(float), sc20["stack_c50_avg"])
    sc20_orig = d20["orig_score"].to_numpy(float)
    hyg20 = d20["can_buy_hygiene"].fillna(True).to_numpy(bool)

    m_hyb_76_79 = hyg20 & (sc20_hyb >= 76.0) & (sc20_hyb < 80.0)
    m_hyb_78_79 = hyg20 & (sc20_hyb >= 78.0) & (sc20_hyb < 80.0)
    m_orig_76_79 = hyg20 & (sc20_orig >= 76.0) & (sc20_orig < 80.0)
    m_orig_78_79 = hyg20 & (sc20_orig >= 78.0) & (sc20_orig < 80.0)

    m_dm_lt40_all = d20["same_scene_damian_rate"].fillna(0.0).to_numpy(float) < 0.40
    m_eb_gt0 = d20["same_scene_ret_eb_m5"].fillna(-1.0).to_numpy(float) > 0.0
    m_not_scum3 = ~((d20["same_scene_n"].fillna(0).to_numpy(float) >= 3.0) & (d20["same_scene_damian_rate"].fillna(0.0).to_numpy(float) >= 0.40))
    m_not_scum1 = ~((d20["same_scene_n"].fillna(0).to_numpy(float) >= 1.0) & (d20["same_scene_damian_rate"].fillna(0.0).to_numpy(float) >= 0.40))

    pools["20cm_hyb_76_79"] = _std(d20[m_hyb_76_79], "20cm", "20cm_76_79_hyb", sc20_hyb[m_hyb_76_79])
    pools["20cm_orig_76_79"] = _std(d20[m_orig_76_79], "20cm", "20cm_76_79_orig", sc20_orig[m_orig_76_79])
    pools["20cm_hyb_78_79"] = _std(d20[m_hyb_78_79], "20cm", "20cm_78_79_hyb", sc20_hyb[m_hyb_78_79])
    pools["20cm_orig_78_79"] = _std(d20[m_orig_78_79], "20cm", "20cm_78_79_orig", sc20_orig[m_orig_78_79])
    pools["20cm_hyb_76_79_dm40_eb0"] = _std(d20[m_hyb_76_79 & m_dm_lt40_all & m_eb_gt0], "20cm", "20cm_76_79_rd051", sc20_hyb[m_hyb_76_79 & m_dm_lt40_all & m_eb_gt0])
    pools["20cm_hyb_76_79_eb0"] = _std(d20[m_hyb_76_79 & m_eb_gt0], "20cm", "20cm_76_79_eb0", sc20_hyb[m_hyb_76_79 & m_eb_gt0])
    pools["20cm_hyb_76_79_noscum3"] = _std(d20[m_hyb_76_79 & m_not_scum3], "20cm", "20cm_76_79_nosc3", sc20_hyb[m_hyb_76_79 & m_not_scum3])
    pools["20cm_hyb_76_79_noscum1"] = _std(d20[m_hyb_76_79 & m_not_scum1], "20cm", "20cm_76_79_nosc1", sc20_hyb[m_hyb_76_79 & m_not_scum1])

    # --- 2. 2to3 [84, 90) and [86, 90) ---
    d23 = c_p2["pools_ext"]["2to3"].copy()
    sc23_v21 = np.where(d23["buy_date"] >= v22.eng.WF_START, o5["2to3"]["m2_pair_cold45_d15"]["score"], d23["orig_score"].to_numpy(float))
    sc23_orig = d23["orig_score"].to_numpy(float)
    hyg23 = d23["can_buy_hygiene"].fillna(True).to_numpy(bool)
    for tag, sv in [("v21", sc23_v21), ("orig", sc23_orig)]:
        m84 = hyg23 & (sv >= 84.0) & (sv < 90.0)
        m86 = hyg23 & (sv >= 86.0) & (sv < 90.0)
        pools[f"2to3_{tag}_84_89"] = _std(d23[m84], "2to3", f"2to3_{tag}_84_89", sv[m84])
        pools[f"2to3_{tag}_86_89"] = _std(d23[m86], "2to3", f"2to3_{tag}_86_89", sv[m86])

    # --- 3. 1to2 [285, 304.8) and [295, 304.8) ---
    d12 = c_p2["pools_ext"]["1to2"].copy()
    hyg12 = d12["can_buy_hygiene"].fillna(True).to_numpy(bool)
    sc12 = d12["orig_score"].to_numpy(float)
    m12_285 = hyg12 & (sc12 >= 285.0) & (sc12 < 304.8)
    m12_295 = hyg12 & (sc12 >= 295.0) & (sc12 < 304.8)
    pools["1to2_hyg_285_3047"] = _std(d12[m12_285], "1to2", "1to2_285_3047", sc12[m12_285])
    pools["1to2_hyg_295_3047"] = _std(d12[m12_295], "1to2", "1to2_295_3047", sc12[m12_295])

    # Also sim_strategy filtered 1to2 [295, 304.8)
    p12_s295, _ = v22.eng.cm.sim_strategy("1to2", d12, sc12, thr=295.0, wf_only=False)
    p12_s295_sub = p12_s295[p12_s295["orig_score"] < 304.8].copy()
    pools["1to2_sim_295_3047"] = _std(p12_s295_sub, "1to2", "1to2_sim_295_3047", p12_s295_sub["orig_score"].to_numpy(float))

    # --- 4. 3to4 [84, 90) and [86, 90) ---
    d34_p2 = c_p2["pools_ext"]["3to4"].copy()
    d34_bs = c_base["pools_ext"]["3to4"].copy()
    m4_34 = o5["3to4"]["m4_4way_bl15"]["mask"]
    for nm_src, dsrc in [("p2", d34_p2), ("base", d34_bs)]:
        hyg34 = dsrc["can_buy_hygiene"].fillna(True).to_numpy(bool) & m4_34
        sc34 = dsrc["orig_score"].to_numpy(float)
        m84 = hyg34 & (sc34 >= 84.0) & (sc34 < 90.0)
        m86 = hyg34 & (sc34 >= 86.0) & (sc34 < 90.0)
        pools[f"3to4_{nm_src}_84_89"] = _std(dsrc[m84], "3to4", f"3to4_{nm_src}_84_89", sc34[m84])
        pools[f"3to4_{nm_src}_86_89"] = _std(dsrc[m86], "3to4", f"3to4_{nm_src}_86_89", sc34[m86])

    # --- 5. pry [150, 165) and [155, 165) ---
    dp_p2 = c_p2["pools_ext"]["pry"].copy()
    dp_bs = c_base["pools_ext"]["pry"].copy()
    for nm_src, dsrc in [("p2", dp_p2), ("base", dp_bs)]:
        hygpr = dsrc["can_buy_hygiene"].fillna(True).to_numpy(bool)
        scpr = dsrc["orig_score"].to_numpy(float)
        m150 = hygpr & (scpr >= 150.0) & (scpr < 165.0)
        m155 = hygpr & (scpr >= 155.0) & (scpr < 165.0)
        pools[f"pry_{nm_src}_150_164"] = _std(dsrc[m150], "pry", f"pry_{nm_src}_150_164", scpr[m150])
        pools[f"pry_{nm_src}_155_164"] = _std(dsrc[m155], "pry", f"pry_{nm_src}_155_164", scpr[m155])

    # --- 6. 4to5 [110, 114) (negative control) ---
    if df_4to5_sub is not None and not df_4to5_sub.empty:
        ep45_sub = v22.prepare_4to5_pool(df_4to5_sub, "Pos5", fee_mode, cal_5y, "4to5_110_113")
        if not ep45_sub.empty:
            ep45_sub["bucket"] = "4to5_110_113"
            ep45_sub["s2c_prio"] = 950
            pools["4to5_sj_110_113"] = ep45_sub[
                ["buy_date","buy_hhmm","exit_date","exit_hhmm","code","name","strategy","tier","score","net_ret","mtm_use","buy_price_val","is_adj_px","is_untrig","bucket","s2c_prio"]
            ].copy()

    return pools


def run_empty_fill_pos6(
    base_master_df: pd.DataFrame,
    extra_df: pd.DataFrame,
    cal_5y: list[str],
    base_rank_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> dict:
    """
    Run single-slot causal simulation where V22 (7 strategies + UT waits + 4to5@Pos5) strictly dominates
    via rank < 950, and `extra_df` enters ONLY at Pos6 (rank = 950) on idle days.
    """
    if base_rank_fn is None:
        base_rank_fn = base_v22_rank_fn()
    if extra_df is None or extra_df.empty:
        return p5.run_priority_sim(base_master_df, base_rank_fn, cal_5y, allow_untrig=True)

    df_b = base_master_df.copy()
    df_e = extra_df.copy()
    df_e["_is_pos6"] = True
    df_b["_is_pos6"] = False
    comb = pd.concat([df_b, df_e], ignore_index=True)

    def _rk_fn(df: pd.DataFrame) -> np.ndarray:
        is_p6 = df["_is_pos6"].to_numpy(bool)
        rk_b = np.asarray(base_rank_fn(df), dtype=int)
        return np.where(is_p6, 950, rk_b)

    return p5.run_priority_sim(comb, _rk_fn, cal_5y, allow_untrig=True)


def _is_core_high_tier(row) -> bool:
    st = str(row.strategy)
    if st in CORE_HIGH_STRATS:
        return True
    if st == "4to5" and float(row.score) >= 120.0:
        return True
    return False


def run_multislot_fixed_rebal(
    master_df: pd.DataFrame,
    rank_fn: Callable[[pd.DataFrame], np.ndarray],
    cal_5y: list[str],
    weights: list[float],
    allow_untrig: bool = True,
    slot1_core_only: bool = False,
    slot0_gate: str = "none",
    zt_lu: dict | None = None,
    f5_zt_hhmm: dict | None = None,
) -> dict:
    """
    Clean N-slot Fixed-Weight Daily-Rebalanced causal simulator (generalizing RD053 clean_5050):
      - Total weights sum <= 1.0 (zero leverage).
      - Strictly enforces:
        1) `other['ed'] >= dt` (no duplicate ticker across active slots, including exit day)
        2) `sl['code'] = ""` on untriggered wait (`is_untrig`)
        3) `used_today` dedup per `(strategy, code)`
      - Optional Slot 1 gating for D5:
        * `slot1_core_only=True`: Slot 1 accepts ONLY `{3to4, high, pry, 2to3}` or `4to5>=120`
        * `slot0_gate`:
          - `"none"`: unconditional
          - `"passed_d0"`: Slot 1 enters ONLY when Slot 0 is busy from an earlier day (`slot0.bd < dt`) or Slot 0 is empty (`slot0.ed < dt`)
          - `"passed_d0_and_prof_or_zt"`: `slot0.bd < dt` AND at `dt-1` close Slot 0 was either floating profit (`cum_mult > 1.0`) OR sealed ZT
          - `"passed_d0_or_d0_zt5m"`: `slot0.bd < dt` OR (`slot0.bd == dt` AND Slot 0 sealed ZT on 5m bar strictly `< cand.buy_hhmm`)
    """
    assert sum(weights) <= 1.0 + 1e-9, f"Total weight > 1.0: {weights}"
    n_slots = len(weights)
    T = len(cal_5y)
    idx_5y = {d: i for i, d in enumerate(cal_5y)}

    df = master_df if allow_untrig else master_df[~master_df["is_untrig"]]
    ranks = np.asarray(rank_fn(df), dtype=int)
    keep = ranks < 9000
    sub = df[keep].copy()
    sub["_rk"] = ranks[keep]
    sub = sub.sort_values(
        ["buy_date", "_rk", "score", "buy_hhmm", "code"],
        ascending=[True, True, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    by_dt: dict[str, list] = {}
    cols = ["buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code", "name", "strategy", "tier", "bucket", "score", "net_ret", "mtm_use", "is_untrig", "_rk"]
    for r in sub[cols].itertuples(index=False, name="Row"):
        by_dt.setdefault(r.buy_date, []).append(r)

    # Helper to compute Slot 0 cumulative return through dt-1 using its mtm_use
    def _slot0_cum_before(r0, ti_cur: int) -> float:
        if r0 is None or not getattr(r0, "mtm_use", None):
            return 0.0
        prod = 1.0
        for ti, m in r0.mtm_use:
            if int(ti) < ti_cur:
                prod *= float(m)
        return prod - 1.0

    slots = [{"bd": "", "ed": "", "eh": 0, "code": "", "row": None, "taken": []} for _ in range(n_slots)]

    for ti, dt in enumerate(cal_5y):
        grp = by_dt.get(dt)
        if not grp:
            continue
        used_today = set()
        for s_idx in range(n_slots):
            sl = slots[s_idx]
            for r in grp:
                if (r.strategy, r.code) in used_today:
                    continue
                # Check duplicate code against all other currently occupied slots
                dup = False
                for o_idx in range(n_slots):
                    if o_idx == s_idx:
                        continue
                    oth = slots[o_idx]
                    if oth["ed"] >= dt and oth["code"] == r.code:
                        dup = True
                        break
                if dup:
                    continue

                # Slot 1 specific D5 filters (applied only to triggered candidates, or wait — should untriggered waits reserve Slot 1? Only if eligible!)
                if s_idx == 1:
                    if slot1_core_only and (not _is_core_high_tier(r)):
                        continue
                    if slot0_gate != "none":
                        s0 = slots[0]
                        s0_active = bool(s0["ed"]) and (s0["ed"] > dt or (s0["ed"] == dt and int(r.buy_hhmm) <= s0["eh"]))
                        s0_passed_d0 = s0_active and (s0["row"] is not None) and (s0["bd"] < dt)
                        if slot0_gate == "passed_d0":
                            if not s0_passed_d0:
                                continue
                        elif slot0_gate == "passed_d0_and_prof_or_zt":
                            if not s0_passed_d0:
                                continue
                            prev_dt = cal_5y[ti - 1] if ti > 0 else ""
                            cum_prev = _slot0_cum_before(s0["row"], ti)
                            was_zt = zt_lu.get((s0["code"], prev_dt), (False, 0.0))[0] if zt_lu else False
                            if not (cum_prev > 0.0 or was_zt):
                                continue
                        elif slot0_gate == "passed_d0_or_d0_zt5m":
                            ok_d0_zt = False
                            if s0_active and (s0["row"] is not None) and (s0["bd"] == dt) and int(r.buy_hhmm) > 925:
                                z_hh = f5_zt_hhmm.get((s0["code"], dt)) if f5_zt_hhmm else None
                                if z_hh is not None and z_hh < int(r.buy_hhmm):
                                    ok_d0_zt = True
                            if not (s0_passed_d0 or ok_d0_zt):
                                continue
                        elif slot0_gate == "passed_d0_and_zt_or_prof_or_d0zt":
                            # Broadest causal "floating profit ZT OR passed D0"
                            ok_d0_zt = False
                            if s0_active and (s0["row"] is not None) and (s0["bd"] == dt) and int(r.buy_hhmm) > 925:
                                z_hh = f5_zt_hhmm.get((s0["code"], dt)) if f5_zt_hhmm else None
                                if z_hh is not None and z_hh < int(r.buy_hhmm):
                                    ok_d0_zt = True
                            if not (s0_passed_d0 or ok_d0_zt):
                                continue

                if (not sl["ed"]) or (r.buy_date > sl["ed"]) or (r.buy_date == sl["ed"] and int(r.buy_hhmm) > sl["eh"]):
                    used_today.add((r.strategy, r.code))
                    if not r.is_untrig:
                        sl["taken"].append(r)
                        sl["code"] = r.code
                        sl["row"] = r
                        sl["bd"] = r.buy_date
                    else:
                        sl["code"] = ""
                        sl["row"] = None
                        sl["bd"] = ""
                    sl["ed"], sl["eh"] = r.exit_date, int(r.exit_hhmm)
                    break

    slot_mult = [np.ones(T, dtype=float) for _ in range(n_slots)]
    all_taken = []
    for s_idx in range(n_slots):
        for r in slots[s_idx]["taken"]:
            all_taken.append((s_idx, r))
            segs = r.mtm_use
            if segs:
                for ti, mult in segs:
                    if 0 <= int(ti) < T:
                        slot_mult[s_idx][int(ti)] *= float(mult)
            else:
                bi, ei = idx_5y.get(r.buy_date), idx_5y.get(r.exit_date)
                if bi is not None and ei is not None and ei > bi:
                    span = ei - bi + 1
                    slot_mult[s_idx][bi : ei + 1] *= (1.0 + float(r.net_ret)) ** (1.0 / span)

    dr_slots = [sm - 1.0 for sm in slot_mult]
    dr_5y = np.zeros(T, dtype=float)
    for s_idx in range(n_slots):
        dr_5y += float(weights[s_idx]) * dr_slots[s_idx]

    wf_off = idx_5y[v22.eng.WF_START]
    dr_wf = dr_5y[wf_off:]

    tr_df = pd.DataFrame([{
        "slot_idx": s_idx,
        "buy_date": r.buy_date, "buy_hhmm": r.buy_hhmm, "exit_date": r.exit_date, "exit_hhmm": r.exit_hhmm,
        "code": r.code, "name": r.name, "strategy": r.strategy, "tier": r.tier, "bucket": r.bucket,
        "score": r.score, "net_ret": r.net_ret, "mtm_use": r.mtm_use,
    } for s_idx, r in all_taken]).sort_values(["buy_date", "buy_hhmm", "slot_idx", "code"]).reset_index(drop=True)

    # Check per-slot MTM parity
    max_mtm_diff = 0.0
    for s_idx in range(n_slots):
        sub_s = tr_df[tr_df["slot_idx"] == s_idx]
        if not sub_s.empty:
            d_s = abs(float(np.prod(1.0 + dr_slots[s_idx])) - float(np.prod(1.0 + sub_s["net_ret"].to_numpy(float))))
            max_mtm_diff = max(max_mtm_diff, d_s)

    return {
        "trades_df": tr_df,
        "dr_5y": dr_5y,
        "dr_wf": dr_wf,
        "dr_slots": dr_slots,
        "mtm_diff_5y": max_mtm_diff,
        "waits": [],
    }


def run_multislot_cash_account(
    master_df: pd.DataFrame,
    rank_fn: Callable[[pd.DataFrame], np.ndarray],
    cal_5y: list[str],
    weights: list[float],
    allow_untrig: bool = True,
    slot1_core_only: bool = False,
    slot0_gate: str = "none",
    zt_lu: dict | None = None,
    f5_zt_hhmm: dict | None = None,
) -> dict:
    """
    Strict Cash-Conserving Non-Rebalanced Real Account Ledger:
      - Uses exact same causal trade schedule as `run_multislot_fixed_rebal` (unless we only mark-to-market cash+positions).
      - No mid-trade rebalancing of open positions!
      - When slot `s_idx` enters on day `ti`, allocates `alloc = min(weights[s_idx] * total_eq_before_entry, cash)`.
      - Tracks daily MV of each open position using its exact `mtm_use` multipliers; on `exit_date`, proceeds return to `cash` BEFORE same-day later re-entry!
    """
    base_sim = run_multislot_fixed_rebal(
        master_df, rank_fn, cal_5y, weights,
        allow_untrig=allow_untrig, slot1_core_only=slot1_core_only,
        slot0_gate=slot0_gate, zt_lu=zt_lu, f5_zt_hhmm=f5_zt_hhmm,
    )
    tr_df = base_sim["trades_df"]
    T = len(cal_5y)
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    dr_cash = _replay_cash_dr(tr_df, cal_5y, idx_5y, weights)

    wf_off = idx_5y[v22.eng.WF_START]
    return {
        "trades_df": tr_df,
        "dr_5y": dr_cash,
        "dr_wf": dr_cash[wf_off:],
        "mtm_diff_5y": 0.0,
        "waits": [],
    }

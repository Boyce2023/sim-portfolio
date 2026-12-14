#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD067 L6.0 Synthesizer: L6_POL + Unified Dual-DNA (L6_INST + L6_YOUZI + L6_POL) vs L5.2/L5.3."""
from __future__ import annotations

import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
sys.dont_write_bytecode = True

import argparse
import gc
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"
L51_DIR = SIM / "l51_factor_lab"
RD062_DIR = SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"
for _p in (str(RD067_DIR), str(L50_DIR), str(L51_DIR), str(RD062_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import l51_lab_core as core  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402
import stage2_small_reassembly_and_new_branches as s2  # noqa: E402

IS_LO = "2021-01-04"
TRUNC_CUT = "2024-12-31"
DEV_CUT = "2025-12-31"
L52_END = "2026-12-02"
FULL_END = "2026-12-11"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
WINDOWS_DEV = [("DEV25", IS_LO, DEV_CUT)]
WINDOWS_FULL = [
    ("DEV25", IS_LO, DEV_CUT),
    ("NEAR3Y", "2023-12-01", FULL_END),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("26_07", "2026-07-01", "2026-07-31"),
    ("26_0812", "2026-08-01", FULL_END),
    ("OOS26", "2026-01-01", FULL_END),
    ("FULL", IS_LO, FULL_END),
]


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_bj(c: Any) -> bool:
    s = str(c).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def build_l6_pol_pure_candidates(
    cutoff: str,
    df_pit: pd.DataFrame | None = None,
    px: dict[str, Any] | None = None,
    mkt_ctx: dict[str, Any] | None = None,
    dd_thr: float = -0.08,
    up_thr: float = 0.60,
    ret20_thr: float = -0.10,
    pos60_thr: float = 0.55,
    hold_d: int = 15,
    exit_mode: str = "l52_trail",
    scale_w: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Build Engine 3 (L6_POL_PURE): zero SW2/sub_theme/is20*10, strictly PIT <= cutoff."""
    inst02 = _load_mod("inst02", RD067_DIR / "02_l6_inst_engine.py")
    if df_pit is None or px is None or mkt_ctx is None:
        df_pit, px, mkt_ctx = inst02.load_all_pit_data(cutoff)
    T_cut = mkt_ctx["i1_cut"] + 1
    ht, is_st = px["ht"][:T_cut], px["is_st"][:T_cut]
    ac = np.where(ht & (px["ac_ff"][:T_cut] > 0), px["ac_ff"][:T_cut].astype(np.float64), np.nan)
    pac = np.where(ht & (px["pac"][:T_cut] > 0), px["pac"][:T_cut].astype(np.float64), np.nan)
    r1_m = np.where(ht & np.isfinite(ac) & np.isfinite(pac) & (pac > 0), ac / pac - 1.0, np.nan)
    vm = (~is_st) & np.isfinite(r1_m)
    mkt_up_day = np.where(np.sum(vm, axis=1) > 0, np.sum(vm & (r1_m > 0), axis=1) / np.maximum(np.sum(vm, axis=1), 1), 0.5)

    si = df_pit["sig_ti"].to_numpy(np.int32)
    mkt_up = mkt_up_day[si].astype(np.float64)
    ew_dd20 = df_pit["ew_dd20"].fillna(0).to_numpy(np.float64)
    ret1 = df_pit["ret"].fillna(0).to_numpy(np.float64)
    ret20 = df_pit["ret_20d"].fillna(0).to_numpy(np.float64)
    pos60 = df_pit["pos60"].fillna(1.0).to_numpy(np.float64)
    clv = df_pit["clv"].fillna(0.5).to_numpy(np.float64)
    tier_s = df_pit["core_tier"].fillna("NONE").astype(str).to_numpy()
    is_t4 = np.isin(tier_s, ["T4_边缘观察", "NONE"])
    any_t12 = df_pit["ml_any_t12"].fillna(0).to_numpy() == 1
    elo_sc = df_pit["wave_elo_score"].fillna(1000.0).to_numpy(np.float64)
    l2_r1 = df_pit["daily_l2_r1"].fillna(0.0).to_numpy(np.float64)

    hyg = (
        (df_pit["buyable_t1o"].to_numpy() == 1)
        & (df_pit["tox_90d"].fillna(0).to_numpy() == 0)
        & (df_pit["reg_risk_10d"].fillna(0).to_numpy() == 0)
        & (df_pit["listed_days"].fillna(0).to_numpy() >= 120)
        & (df_pit["is_zt"].fillna(0).to_numpy() == 0)
        & (df_pit["is_yizi"].fillna(0).to_numpy() == 0)
        & (df_pit["is_financial"].fillna(0).to_numpy() == 0)
        & df_pit["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy()
        & (df_pit["lhb_lasa_buy_pct"].fillna(0).to_numpy() <= 16.0)
        & (df_pit["abps"].fillna(0).to_numpy() >= 2.5)
        & (df_pit["real_turn"].fillna(99).to_numpy() <= 18.0)
    )
    m = (
        hyg
        & (ew_dd20 <= dd_thr)
        & (mkt_up >= up_thr)
        & (pos60 <= pos60_thr)
        & (ret20 <= ret20_thr)
        & (ret1 >= 0.035)
        & (clv >= 0.50)
        & (~is_t4)
    )
    cnt = pd.Series(m.astype(np.int32)).groupby(si).transform("sum").to_numpy()
    m = m & (cnt >= 2)
    sc = (
        1.0 * np.clip(-ret20 * 10.0, 0.0, 4.0)
        + 0.8 * np.clip(-ew_dd20 * 20.0, 0.0, 4.0)
        + 0.8 * scale_w * np.where(any_t12, 1.5, 0.0)
        + 0.5 * scale_w * np.clip((elo_sc - 1000.0) / 100.0, -1.0, 2.0)
        + 0.5 * scale_w * np.clip(l2_r1 * 20.0, -1.0, 2.0)
    )
    sub = df_pit.loc[m, ["date", "sig_ti", "ent_ti", "j", "code6", "name", "l1_id", "l2_id", "core_tier", "mkt_amt_t1_yi", "abps"]].copy()
    sub = sub.rename(columns={"date": "sig_date"})
    sub["ent_date"] = px["dates"][np.minimum(sub["ent_ti"].to_numpy(np.int32), T_cut - 1)]
    sub["score"] = sc[m]
    sub["engine"] = "L6_POL"
    sub["hold_d"] = int(hold_d)
    sub["exit_mode"] = str(exit_mode)
    return sub.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True), px, mkt_ctx


def build_l52_l53_and_pol_hybrid(cutoff: str = L52_END) -> dict[str, Any]:
    """Build exact L5.2, L5.3, and L6_POL_HYBRID (T4-dropped POL rerank) up to `cutoff`."""
    w04 = _load_mod("w04", RD064_DIR / "04_wave_elo_strategy_backtest.py")
    df, _ = s2.build_and_cache_step0(force=False)
    m_cut = df["date"].astype(str).str[:10].to_numpy() <= cutoff
    df = df.loc[m_cut].reset_index(drop=True)
    px = ref._get_px(cutoff)
    b52 = exp_lib.build_exact_l52_base(df, px, cutoff)
    mr = pd.read_parquet(DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date", "mkt_amt_yi"]).drop_duplicates("trade_date")
    amt_map = dict(zip(mr["trade_date"].astype(str).str[:10], mr["mkt_amt_yi"].astype(float)))
    elo_d, awh_d, _ = w04.load_pit_upstream(cutoff)
    ta_d = w04.build_track_a_features(df, elo_d, awh_d, amt_map)
    veto_d = (ta_d["mkt"] >= 13000.0) & (ta_d["miss_s"] >= 2.0)
    sc53 = exp_lib.apply_l52_variant(df, b52, veto_mask=veto_d, branch_target="NONPOL", mode="non_bumping")

    mm = pd.read_parquet(DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet", filters=[("as_of_date", "<=", cutoff)])
    mm = mm[mm["as_of_date"].astype(str).str[:10] <= cutoff].copy()
    mm1 = mm[mm["stock_ml_rank"] == 1].drop_duplicates(["as_of_date", "code6"])
    mm1["asof_ns"] = pd.to_datetime(mm1["as_of_date"]).astype("int64")
    mm1 = mm1.sort_values(["asof_ns", "code6"])
    dk = pd.DataFrame({"_i": np.arange(len(df), dtype=np.int32), "dt_ns": pd.to_datetime(df["date"]).astype("int64"), "code6": df["code6"].astype(str).str.zfill(6)}).sort_values(["dt_ns", "code6"])
    al = pd.merge_asof(dk, mm1[["asof_ns", "code6", "l1_id", "l2_id", "core_tier"]], left_on="dt_ns", right_on="asof_ns", by="code6", direction="backward").sort_values("_i").reset_index(drop=True)

    is_pol = b52["br"] == "POL"
    is_t4 = al["core_tier"].fillna("NONE").astype(str).to_numpy() == "T4_边缘观察"
    sc_pol_hyb = np.where(is_pol & (sc53 >= 95.0), np.maximum(sc53 + np.where(is_t4, -10.0, 0.0), 95.01), sc53)
    return {
        "df": df, "px": px, "b52": b52, "sc52": b52["sc_l52"], "sc53": sc53,
        "sc53_pol_hyb": sc_pol_hyb, "l1_id": al["l1_id"].fillna("NONE").astype(str).to_numpy(),
        "l2_id": al["l2_id"].fillna("NONE").astype(str).to_numpy(),
        "core_tier": al["core_tier"].fillna("NONE").astype(str).to_numpy(),
    }


def _trace_trade_causal(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int, hb: int, exit_mode: str, cb: float, cs: float,
) -> tuple[int, np.ndarray, float]:
    """Causal T+1 open execution trace for l52_trail / close_n / open_n / fast_trail."""
    px_in = float(px["ao"][ent_t, m])
    if exit_mode == "l52_trail":
        return ref._trace_trade_px(px, m, ent_t, i1_cut, hb, px_in, cb, cs)
    ht, ao, ac_ff, is_zt, is_dt, sell_o = px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["is_dt"], px["sellable_open"]
    target_ex = min(ent_t + hb - 1, i1_cut)
    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px = i1_cut, px_in
    for d in range(ent_t, i1_cut + 1):
        if pending and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        if exit_mode == "open_n" and d >= target_ex and d > ent_t and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + cb))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        can_close_sell = ht[d, m] and (not bool(is_dt[d, m]))
        if d == i1_cut or (exit_mode == "close_n" and d >= target_ex and can_close_sell):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break
        if exit_mode == "fast_trail" and not pending:
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            if not (zt_d and age < hb + 2):
                if (not zt_d and age >= 2 and pk >= 0.12 and cr < pk - 0.06) or (age >= hb):
                    pending = True
    net_r = float((ex_px * (1.0 - cs)) / (px_in * (1.0 + cb)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def _eval_2slot_mixed(
    pool_by_ent: dict[int, list[tuple[int, int, int, str]]], px: dict[str, Any],
    i0: int, i1: int, rt_bps: float,
    trace_cache: dict[tuple[int, int, int, str, float], tuple[int, np.ndarray, float]],
) -> dict[str, Any]:
    """Causal 2-slot (50%/slot) replay with per-trade DNA-matched (hold_d, exit_mode)."""
    dates, c300 = px["dates"], px["c300_c"]
    cb, cs = calc_fee_rates(rt_bps)
    Tw = i1 - i0 + 1
    slots_free, slots_code = [i0, i0], [-1, -1]
    day_slot_r = np.zeros((Tw, 2), dtype=np.float64)
    tr_recs: list[dict[str, Any]] = []
    for et in range(i0, i1):
        cands = pool_by_ent.get(et)
        free_s = [s for s in (0, 1) if et >= slots_free[s]]
        if not cands or not free_s:
            continue
        held_m = {slots_code[s] for s in (0, 1) if et < slots_free[s]}
        picked = next(((sti, mj, hb_i, exm) for sti, mj, hb_i, exm in cands if sti >= i0 and mj not in held_m), None)
        if picked is None:
            continue
        s = free_s[0]
        sti, mj, hb_i, exm = picked
        k = (mj, et, hb_i, exm, rt_bps)
        if k not in trace_cache:
            trace_cache[k] = _trace_trade_causal(px, mj, et, i1, hb_i, exm, cb, cs)
        ex_t, dr_t, net_r = trace_cache[k]
        dur = min(len(dr_t), i1 - et + 1)
        day_slot_r[et - i0 : et - i0 + dur, s] = dr_t[:dur]
        slots_free[s], slots_code[s] = ex_t + 1, mj
        tr_recs.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1)]), "ret": float(net_r)})
    p_daily = 0.5 * day_slot_r[:, 0] + 0.5 * day_slot_r[:, 1]
    hf = np.ones(Tw, dtype=np.float64)
    return ref._slice_metrics(dates[i0 : i1 + 1], p_daily, hf, c300[i0 : i1 + 1], pd.DataFrame(tr_recs), str(dates[i0]), str(dates[i1]))


def evaluate_unified_candidates_d15(
    cands_df: pd.DataFrame, px: dict[str, Any], end_date: str, label: str, group: str = "L6_ARCH",
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Unified D15 evaluator supporting mixed DNA-matched (hold_d, exit_mode) per candidate."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    Tw = i1_cut + 1
    wins = WINDOWS_DEV if end_date <= DEV_CUT else WINDOWS_FULL
    if cands_df.empty:
        return {"Spec": label, "Group": group, "nDays": 0}, pd.DataFrame(), pd.DataFrame()

    sub = cands_df[(cands_df["sig_date"] <= end_date) & (cands_df["ent_ti"] < i1_cut)].copy()
    sub = sub[~((sub["ent_date"] >= CUTOFF_924_LO) & (sub["ent_date"] <= CUTOFF_924_HI))]
    sub = sub.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).drop_duplicates(["ent_ti", "code6"], keep="first")
    if sub.empty:
        return {"Spec": label, "Group": group, "nDays": 0}, pd.DataFrame(), pd.DataFrame()

    fees = {b: calc_fee_rates(b) for b in (30.0, 80.0, 120.0)}
    tcache: dict[tuple[int, int, int, str, float], tuple[int, np.ndarray, float]] = {}
    day_r = {b: [[] for _ in range(Tw)] for b in (30.0, 80.0, 120.0)}
    tr_1s = {b: {} for b in (30.0, 80.0, 120.0)}
    pool_by_ent: dict[int, list[tuple[int, int, int, str]]] = {}
    ew_recs: list[dict[str, Any]] = []
    meta_by_et: dict[int, dict[str, Any]] = {}
    for et, grp in sub.groupby("ent_ti", sort=True):
        et_i = int(et)
        pool_by_ent[et_i] = [(int(r.sig_ti), int(r.j), int(r.hold_d), str(r.exit_mode)) for r in grp.itertuples(index=False)]
        r0 = grp.iloc[0]
        sti, m_j, hb_i, exm = int(r0["sig_ti"]), int(r0["j"]), int(r0["hold_d"]), str(r0["exit_mode"])
        meta_by_et[et_i] = {
            "sig_date": str(r0["sig_date"]), "entry_date": str(r0["ent_date"]),
            "code6": str(r0["code6"]), "name": str(r0["name"]), "engine": str(r0["engine"]),
            "hold_d": hb_i, "exit_mode": exm, "l2_id": str(r0.get("l2_id", "")), "core_tier": str(r0.get("core_tier", "")),
        }
        for b in (30.0, 80.0, 120.0):
            cb, cs = fees[b]
            k = (m_j, et_i, hb_i, exm, b)
            if k not in tcache:
                tcache[k] = _trace_trade_causal(px, m_j, et_i, i1_cut, hb_i, exm, cb, cs)
            ex_t, dr_t, net_t = tcache[k]
            tr_1s[b][et_i] = (ex_t, dr_t, net_t, sti)
            for si, rv in enumerate(dr_t):
                if et_i + si < Tw:
                    day_r[b][et_i + si].append(float(rv))
            if b == 80.0:
                ew_recs.append({**meta_by_et[et_i], "et": et_i, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_t)})
    tdf = pd.DataFrame(ew_recs)
    hf = np.array([1.0 if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p30 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[30.0]], dtype=np.float64)
    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p120 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[120.0]], dtype=np.float64)
    d_cut, c_cut = dates[:Tw], c300[:Tw]
    row: dict[str, Any] = {"Spec": label, "Group": group, "nDays": len(tdf)}

    for wn, lo, hi in wins:
        hi_c = min(hi, end_date)
        m30 = ref._slice_metrics(d_cut, p30, hf, c_cut, tdf, lo, hi_c)
        m80 = ref._slice_metrics(d_cut, p80, hf, c_cut, tdf, lo, hi_c)
        m12 = ref._slice_metrics(d_cut, p120, hf, c_cut, tdf, lo, hi_c)
        i0_w = int(np.searchsorted(d_cut, lo, side="left"))
        i1_w = int(np.searchsorted(d_cut, hi_c, side="right")) - 1
        a30 = ref._replay_single_slot(tr_1s[30.0], d_cut, c_cut, i0_w, i1_w, 0) if i0_w < i1_w else {"mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "ex300_pct": 0.0}
        a80 = ref._replay_single_slot(tr_1s[80.0], d_cut, c_cut, i0_w, i1_w, 0) if i0_w < i1_w else {"mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "ex300_pct": 0.0}
        a12 = ref._replay_single_slot(tr_1s[120.0], d_cut, c_cut, i0_w, i1_w, 0) if i0_w < i1_w else {"mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "ex300_pct": 0.0}
        s2_30 = _eval_2slot_mixed(pool_by_ent, px, i0_w, i1_w, 30.0, tcache) if i0_w < i1_w else {"mult": 1.0}
        s2_80 = _eval_2slot_mixed(pool_by_ent, px, i0_w, i1_w, 80.0, tcache) if i0_w < i1_w else {"mult": 1.0, "mdd_pct": 0.0}
        sub_t = tdf[(tdf["entry_date"] >= lo) & (tdf["entry_date"] <= hi_c)] if not tdf.empty else tdf
        r80_v = sub_t["ret"].to_numpy(np.float64) * 100.0 if len(sub_t) else np.array([], dtype=np.float64)
        row[f"{wn}_n"], row[f"{wn}_EW30"], row[f"{wn}_EW80"], row[f"{wn}_EW120"] = m80["n"], m30["mult"], m80["mult"], m12["mult"]
        row[f"{wn}_Ex300_80"], row[f"{wn}_WR80"], row[f"{wn}_MDD80"] = m80["ex300_pct"], m80["wr_pct"], m80["mdd_pct"]
        row[f"{wn}_Mean80"] = round(float(r80_v.mean()), 2) if len(r80_v) else 0.0
        row[f"{wn}_Med80"] = round(float(np.median(r80_v)), 2) if len(r80_v) else 0.0
        row[f"{wn}_2S30"], row[f"{wn}_2S80"], row[f"{wn}_2S80_MDD"] = s2_30["mult"], s2_80["mult"], s2_80.get("mdd_pct", 0.0)
        row[f"{wn}_1S30"], row[f"{wn}_1S80"], row[f"{wn}_1S120"] = a30["mult"], a80["mult"], a12["mult"]
        row[f"{wn}_1S80_Ex3"], row[f"{wn}_1S80_MDD"], row[f"{wn}_1S80_Ex300"] = a80["ex3_mult"], a80["mdd_pct"], a80["ex300_pct"]

    for k_ex in (3, 5):
        top_ets = set(tdf.sort_values("ret", ascending=False)["et"].head(k_ex).tolist()) if len(tdf) > k_ex else set()
        d_ex = [[] for _ in range(Tw)]
        for et_i, (_, dr_t, _, _) in tr_1s[80.0].items():
            if et_i not in top_ets:
                for si, rv in enumerate(dr_t):
                    if et_i + si < Tw:
                        d_ex[et_i + si].append(float(rv))
        p_ex = np.array([float(np.mean(x)) if x else 0.0 for x in d_ex], dtype=np.float64)
        row[f"EW80_Ex{k_ex}"] = ref._slice_metrics(d_cut, p_ex, hf, c_cut, pd.DataFrame(), IS_LO, end_date)["mult"]

    mc80, _ = rext.eval_mc50_perturb5_window(tr_1s[80.0], d_cut, c_cut, i0_full, i1_cut, 0.05, 50, 42, None)
    row["MC50_80_Med"], row["MC50_80_P10"] = mc80["Perturb5_Med"], mc80["Perturb5_P10"]

    s1_rows = []
    t = i0_full
    while t < i1_cut:
        tri = tr_1s[80.0].get(t)
        if tri is None or tri[3] < i0_full:
            t += 1
            continue
        s1_rows.append({**meta_by_et[t], "exit_date": str(d_cut[min(tri[0], i1_cut)]), "ret80": float(tri[2]), "spec": label})
        t = tri[0] + 1
    return row, tdf, pd.DataFrame(s1_rows)


def verify_l6_pol_trunc24(pol_full: pd.DataFrame | None = None) -> dict[str, Any]:
    """Verify exact 0.0000000000 drift for Engine 3 (L6_POL_PURE) when truncated to 2024-12-31."""
    if pol_full is None:
        pol_full, _, _ = build_l6_pol_pure_candidates(FULL_END)
    pol_tr, _, _ = build_l6_pol_pure_candidates(TRUNC_CUT)
    f = pol_full[pol_full["sig_date"] <= TRUNC_CUT].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    t = pol_tr.sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(f) == len(t), f"L6_POL trunc24 row mismatch: full={len(f)} trunc={len(t)}"
    sc_diff = float(np.max(np.abs(f["score"].to_numpy(np.float64) - t["score"].to_numpy(np.float64)))) if len(f) else 0.0
    code_diff = int((f["code6"].astype(str) != t["code6"].astype(str)).sum())
    assert sc_diff == 0.0 and code_diff == 0, f"L6_POL trunc24 drift: sc={sc_diff}, code={code_diff}"
    out = {"pass": True, "engine": "L6_POL_PURE", "rows": int(len(f)), "max_abs_diff": sc_diff}
    print(f"[L6_POL_TRUNC24_PASS] rows={len(f)} max_abs_diff={sc_diff:.10f}")
    return out


def _l5_to_cand_df(l5_ctx: dict[str, Any], sc_vec: np.ndarray, engine_name: str, cutoff: str) -> pd.DataFrame:
    """Convert an L5.2/L5.3 score vector into unified candidate DataFrame for head-to-head & hybrid routing."""
    df = l5_ctx["df"]
    px = l5_ctx["px"]
    b52 = l5_ctx["b52"]
    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    ds = df["date"].astype(str).to_numpy()
    ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    m_924 = (ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)
    m_ok = np.isfinite(sc_vec) & (sc_vec >= 95.0) & buy_ok & (ent_ti < i1_cut) & (~m_924) & (gap >= -2.0) & (gap <= 4.5) & (ds <= cutoff)
    if not m_ok.any():
        return pd.DataFrame()
    sub = pd.DataFrame({
        "sig_date": ds[m_ok],
        "ent_date": px["dates"][ent_ti[m_ok]],
        "sig_ti": df["sig_ti"].to_numpy(np.int32)[m_ok],
        "ent_ti": ent_ti[m_ok],
        "j": df["j"].to_numpy(np.int32)[m_ok],
        "code6": df["code6"].astype(str).str.zfill(6).to_numpy()[m_ok],
        "name": df["name"].astype(str).to_numpy()[m_ok],
        "l1_id": l5_ctx["l1_id"][m_ok],
        "l2_id": l5_ctx["l2_id"][m_ok],
        "core_tier": l5_ctx["core_tier"][m_ok],
        "engine": np.where(b52["br"][m_ok] == "POL", f"{engine_name}_POL", f"{engine_name}_" + b52["br"][m_ok].astype(str)),
        "hold_d": b52["hd"][m_ok].astype(np.int32),
        "exit_mode": "l52_trail",
        # Preserve POL priority (tr=3 -> +1000) and tie-breaker inside score so sort_values matches L5 referee
        "score": b52["tr"][m_ok].astype(np.float64) * 1000.0 + sc_vec[m_ok] + b52["tie"][m_ok] * 1e-4,
    })
    return sub.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)


def evaluate_dual_book_d15(
    slot1_cands: pd.DataFrame, slot2_cands: pd.DataFrame, px: dict[str, Any],
    end_date: str, label: str, group: str = "L6_DUAL_BOOK",
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Evaluate 50/50 Parallel 2-Book Portfolio (Slot1=Inst/L5.3, Slot2=Youzi/POL) with zero overlap."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    Tw = i1_cut + 1
    wins = WINDOWS_DEV if end_date <= DEV_CUT else WINDOWS_FULL

    def _run_1slot_book(cdf: pd.DataFrame, other_held_fn: Any = None) -> tuple[dict[float, dict[int, tuple[int, np.ndarray, float, int]]], pd.DataFrame]:
        sub = cdf[(cdf["sig_date"] <= end_date) & (cdf["ent_ti"] < i1_cut)].copy()
        sub = sub[~((sub["ent_date"] >= CUTOFF_924_LO) & (sub["ent_date"] <= CUTOFF_924_HI))]
        sub = sub.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).drop_duplicates(["ent_ti", "code6"], keep="first")
        by_et = {int(et): grp for et, grp in sub.groupby("ent_ti", sort=True)}
        fees = {b: calc_fee_rates(b) for b in (30.0, 80.0, 120.0)}
        tr_b: dict[float, dict[int, tuple[int, np.ndarray, float, int]]] = {b: {} for b in (30.0, 80.0, 120.0)}
        t_rows = []
        t = int(np.searchsorted(dates, IS_LO, side="left"))
        while t < i1_cut:
            grp = by_et.get(t)
            if grp is None:
                t += 1
                continue
            r0 = grp.iloc[0]
            sti, m_j, hb_i, exm = int(r0["sig_ti"]), int(r0["j"]), int(r0["hold_d"]), str(r0["exit_mode"])
            for b in (30.0, 80.0, 120.0):
                cb, cs = fees[b]
                ex_t, dr_t, net_t = _trace_trade_causal(px, m_j, t, i1_cut, hb_i, exm, cb, cs)
                tr_b[b][t] = (ex_t, dr_t, net_t, sti)
            ex80 = tr_b[80.0][t]
            t_rows.append({
                "sig_date": str(r0["sig_date"]), "entry_date": str(r0["ent_date"]),
                "exit_date": str(dates[min(ex80[0], i1_cut)]), "code6": str(r0["code6"]),
                "name": str(r0["name"]), "engine": str(r0["engine"]), "hold_d": hb_i,
                "exit_mode": exm, "ret80": float(ex80[2]), "spec": label,
            })
            t = ex80[0] + 1
        return tr_b, pd.DataFrame(t_rows)

    tr1, df1 = _run_1slot_book(slot1_cands)
    tr2, df2 = _run_1slot_book(slot2_cands)
    day_r = {b: np.zeros(Tw, dtype=np.float64) for b in (30.0, 80.0, 120.0)}
    for b in (30.0, 80.0, 120.0):
        s1_d, s2_d = np.zeros(Tw, dtype=np.float64), np.zeros(Tw, dtype=np.float64)
        for et, (_, dr, _, _) in tr1[b].items():
            dur = min(len(dr), Tw - et)
            s1_d[et : et + dur] = dr[:dur]
        for et, (_, dr, _, _) in tr2[b].items():
            dur = min(len(dr), Tw - et)
            s2_d[et : et + dur] = dr[:dur]
        day_r[b] = 0.5 * s1_d + 0.5 * s2_d

    t_all = pd.concat([df1.assign(slot=1), df2.assign(slot=2)], ignore_index=True)
    t_eval = t_all.rename(columns={"ret80": "ret"}) if not t_all.empty else t_all
    hf = np.ones(Tw, dtype=np.float64)
    d_cut, c_cut = dates[:Tw], c300[:Tw]
    row: dict[str, Any] = {"Spec": label, "Group": group, "nDays": len(t_all)}
    for wn, lo, hi in wins:
        hi_c = min(hi, end_date)
        m30 = ref._slice_metrics(d_cut, day_r[30.0], hf, c_cut, t_eval, lo, hi_c)
        m80 = ref._slice_metrics(d_cut, day_r[80.0], hf, c_cut, t_eval, lo, hi_c)
        m12 = ref._slice_metrics(d_cut, day_r[120.0], hf, c_cut, t_eval, lo, hi_c)
        row[f"{wn}_n"], row[f"{wn}_2S30"], row[f"{wn}_2S80"], row[f"{wn}_2S120"] = m80["n"], m30["mult"], m80["mult"], m12["mult"]
        row[f"{wn}_EW30"], row[f"{wn}_EW80"], row[f"{wn}_EW120"] = m30["mult"], m80["mult"], m12["mult"]
        row[f"{wn}_Ex300_80"], row[f"{wn}_WR80"], row[f"{wn}_MDD80"], row[f"{wn}_2S80_MDD"] = m80["ex300_pct"], m80["wr_pct"], m80["mdd_pct"], m80["mdd_pct"]
        sub_t = t_all[(t_all["entry_date"] >= lo) & (t_all["entry_date"] <= hi_c)] if not t_all.empty else t_all
        r80_v = sub_t["ret80"].to_numpy(np.float64) * 100.0 if len(sub_t) else np.array([], dtype=np.float64)
        row[f"{wn}_Mean80"] = round(float(r80_v.mean()), 2) if len(r80_v) else 0.0
        row[f"{wn}_Med80"] = round(float(np.median(r80_v)), 2) if len(r80_v) else 0.0
    return row, t_all, t_all


def _attach_radar(df: pd.DataFrame, rad: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    d = df.copy()
    d["regime"] = d["sig_date"].map(rad["market_style_regime"]).fillna("BALANCED")
    d["mkt_yi"] = d["sig_date"].map(rad["mkt_amt_t1_yi"]).fillna(10000.0)
    d["beta_ok"] = d["sig_date"].map(rad["beta_usable_flag"]).fillna(True).astype(bool)
    d["pol_crash"] = d["sig_date"].map(rad["pol_deep_crash_flag"]).fillna(False).astype(bool)
    return d


def build_l60_architectures(cutoff: str, include_l5: bool = True, scale_p: float = 1.0, thr_mult: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> dict[str, Any]:
    """Assemble all frozen L6.0 architectures strictly <= `cutoff`."""
    rad = pd.read_parquet(RD067_DIR / "market_style_radar_pit_5y.parquet")
    rad = rad[rad["trade_date"] <= cutoff].drop_duplicates("trade_date").set_index("trade_date")

    m_dd, m_lo, m_hi = thr_mult
    pol15, px, mkt_ctx = build_l6_pol_pure_candidates(
        cutoff, dd_thr=-0.08 * m_dd, up_thr=0.60 * m_lo, ret20_thr=-0.10 * m_hi,
        hold_d=15, exit_mode="l52_trail", scale_w=scale_p,
    )
    pol20 = pol15.assign(hold_d=20)

    inst = pd.read_parquet(RD067_DIR / "l6_inst_candidates_pit_5y.parquet")
    inst = inst[inst["sig_date"] <= cutoff].copy()
    inst["engine"], inst["hold_d"] = "L6_INST", inst["hold_days"].astype(int)

    yz_raw = pd.read_parquet(RD067_DIR / "l6_youzi_candidates_pit_5y.parquet")
    yz_raw = yz_raw[(yz_raw["date"] <= cutoff) & (yz_raw["buyable_t1o"] == 1)].rename(columns={"date": "sig_date"}).copy()
    yz_pbc = yz_raw[yz_raw["pass_yz_pb_core"]].copy()
    yz_pbc["name"], yz_pbc["engine"], yz_pbc["hold_d"], yz_pbc["exit_mode"], yz_pbc["score"] = yz_pbc["code6"], "L6_YOUZI_PBC", 5, "fast_trail", yz_pbc["score_pb"]
    yz_pbc = yz_pbc[["sig_date", "ent_date", "sig_ti", "ent_ti", "j", "code6", "name", "l1_id", "l2_id", "core_tier", "engine", "hold_d", "exit_mode", "score"]]

    yz_ons = yz_raw[yz_raw["pass_yz_onset_zsxq"]].copy()
    yz_ons["name"], yz_ons["engine"], yz_ons["hold_d"], yz_ons["exit_mode"], yz_ons["score"] = yz_ons["code6"], "L6_YOUZI_ONS", 5, "close_n", yz_ons["score_onset"]
    yz_ons = yz_ons[["sig_date", "ent_date", "sig_ti", "ent_ti", "j", "code6", "name", "l1_id", "l2_id", "core_tier", "engine", "hold_d", "exit_mode", "score"]]

    inst_r = _attach_radar(inst, rad)
    pol15_r, pol20_r = _attach_radar(pol15, rad), _attach_radar(pol20, rad)
    yz_pbc_r, yz_ons_r = _attach_radar(yz_pbc, rad), _attach_radar(yz_ons, rad)

    def _route_pure(ydf: pd.DataFrame, pdf: pd.DataFrame, sh: tuple[int, str] | None = None) -> pd.DataFrame:
        p = pdf.assign(score=2000.0 + pdf["score"])
        i = inst_r[inst_r["beta_ok"] & (~inst_r["pol_crash"]) & (inst_r["mkt_yi"] >= 13000.0 * m_lo)].copy()
        i["score"] = np.where((i["regime"] == "INST_STYLE") | (i["mkt_yi"] >= 20000.0 * m_hi), 1000.0, 500.0) + i.groupby("sig_date")["score"].rank(pct=True) * 100.0
        y = ydf[ydf["beta_ok"] & (~ydf["pol_crash"]) & (ydf["mkt_yi"] >= 13000.0 * m_lo) & (ydf["mkt_yi"] < 20000.0 * m_hi)].copy()
        y["score"] = np.where((y["regime"] == "YOUZI_STYLE") | (y["mkt_yi"] < 20000.0 * m_hi), 1000.0, 400.0) + y.groupby("sig_date")["score"].rank(pct=True) * 100.0
        if sh is not None:
            p["hold_d"], p["exit_mode"] = sh
            i["hold_d"], i["exit_mode"] = sh
            y["hold_d"], y["exit_mode"] = sh
        return pd.concat([p, i, y], ignore_index=True).sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)

    archs: dict[str, Any] = {
        "L6_INST_ONLY": ("SINGLE", inst_r, "ENGINE_1"),
        "L6_YOUZI_PBCORE": ("SINGLE", yz_pbc_r, "ENGINE_2"),
        "L6_YOUZI_ONSET": ("SINGLE", yz_ons_r, "ENGINE_2"),
        "L6_POL_PURE_H15": ("SINGLE", pol15_r, "ENGINE_3"),
        "L6_POL_PURE_H20": ("SINGLE", pol20_r, "ENGINE_3"),
        "L6_PURE_DNA_PBCORE": ("SINGLE", _route_pure(yz_pbc_r, pol15_r, None), "L6_PURE_NEW"),
        "L6_PURE_DNA_ONSET_P20": ("SINGLE", _route_pure(yz_ons_r, pol20_r, None), "L6_PURE_NEW"),
        "L6_PURE_CTRL_UNIF15": ("SINGLE", _route_pure(yz_pbc_r, pol15_r, (15, "l52_trail")), "L6_PURE_CTRL"),
        "L6_PURE_CTRL_UNIF5": ("SINGLE", _route_pure(yz_pbc_r, pol15_r, (5, "close_n")), "L6_PURE_CTRL"),
    }
    yz_1320 = yz_pbc_r[(yz_pbc_r["mkt_yi"] >= 13000.0 * m_lo) & (yz_pbc_r["mkt_yi"] < 20000.0 * m_hi) & yz_pbc_r["beta_ok"] & (~yz_pbc_r["pol_crash"])]
    if include_l5:
        l5_cut = min(cutoff, L52_END)
        l5 = build_l52_l53_and_pol_hybrid(l5_cut)
        c52 = _attach_radar(_l5_to_cand_df(l5, l5["sc52"], "L5.2", l5_cut), rad)
        c53 = _attach_radar(_l5_to_cand_df(l5, l5["sc53"], "L5.3", l5_cut), rad)
        c53h = _attach_radar(_l5_to_cand_df(l5, l5["sc53_pol_hyb"], "L5.3_POLH", l5_cut), rad)
        archs.update({
            "L5.2_BASE": ("SINGLE", c52, "BASELINE"),
            "L5.3_BASE": ("SINGLE", c53, "BASELINE"),
            "L5.3_POL_HYB": ("SINGLE", c53h, "L6_POL"),
            "L6_HYB_YZPBC_13_20T": ("SINGLE", pd.concat([c53h.assign(score=c53h["score"] + 5000), yz_1320], ignore_index=True), "L6_HYBRID"),
            "L6_HYB_POLPURE": ("SINGLE", pd.concat([c53h.assign(score=c53h["score"] + 5000), pol15_r.assign(score=3000 + pol15_r["score"])], ignore_index=True), "L6_HYBRID"),
            "L6_HYB_YZPBC_POLPURE": ("SINGLE", pd.concat([c53h.assign(score=c53h["score"] + 5000), pol15_r.assign(score=3000 + pol15_r["score"]), yz_1320], ignore_index=True), "L6_HYBRID"),
            "L6_HYB_YZPBC_H15_CTRL": ("SINGLE", pd.concat([c53h.assign(score=c53h["score"] + 5000), yz_1320.assign(hold_d=15, exit_mode="l52_trail")], ignore_index=True), "L6_HYBRID_CTRL"),
            "L6_DB_L53H_vs_YZPBC_POL": ("DUAL", (c53h, pd.concat([pol15_r.assign(score=2000 + pol15_r["score"]), yz_1320], ignore_index=True)), "L6_DUAL_BOOK"),
            "L6_DB_INST_vs_YZPBC_POL": ("DUAL", (inst_r, pd.concat([pol15_r.assign(score=2000 + pol15_r["score"]), yz_1320], ignore_index=True)), "L6_DUAL_BOOK"),
        })
    return {"archs": archs, "px": px, "rad": rad, "pol15": pol15_r, "inst": inst_r, "yz_pbc": yz_pbc_r, "yz_ons": yz_ons_r, "yz_1320": yz_1320}


def eval_joint50_l60(cutoff: str = L52_END, n_runs: int = 50) -> dict[str, dict[str, float]]:
    """50x +-10% joint threshold & weight perturbation for L6_POL_PURE, L6_PURE_NEW, and L6_HYB_YZPBC_POLPURE."""
    inst02 = _load_mod("inst02", RD067_DIR / "02_l6_inst_engine.py")
    df_pit, px, mkt_ctx = inst02.load_all_pit_data(cutoff)
    rad = pd.read_parquet(RD067_DIR / "market_style_radar_pit_5y.parquet")
    rad = rad[rad["trade_date"] <= cutoff].drop_duplicates("trade_date").set_index("trade_date")
    inst = pd.read_parquet(RD067_DIR / "l6_inst_candidates_pit_5y.parquet")
    inst = _attach_radar(inst[inst["sig_date"] <= cutoff].assign(engine="L6_INST", hold_d=inst["hold_days"].astype(int)), rad)
    yz_raw = pd.read_parquet(RD067_DIR / "l6_youzi_candidates_pit_5y.parquet")
    yz_raw = yz_raw[(yz_raw["date"] <= cutoff) & (yz_raw["buyable_t1o"] == 1) & yz_raw["pass_yz_pb_core"]].rename(columns={"date": "sig_date"}).copy()
    yz_raw["name"], yz_raw["engine"], yz_raw["hold_d"], yz_raw["exit_mode"], yz_raw["score"] = yz_raw["code6"], "L6_YOUZI_PBC", 5, "fast_trail", yz_raw["score_pb"]
    yz_r = _attach_radar(yz_raw[["sig_date", "ent_date", "sig_ti", "ent_ti", "j", "code6", "name", "l1_id", "l2_id", "core_tier", "engine", "hold_d", "exit_mode", "score"]], rad)

    l5 = build_l52_l53_and_pol_hybrid(cutoff)
    c53h = _attach_radar(_l5_to_cand_df(l5, l5["sc53_pol_hyb"], "L5.3_POLH", cutoff), rad)

    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, cutoff, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    cb80, cs80 = calc_fee_rates(80.0)
    tcache: dict[tuple[int, int, int, str, float], tuple[int, np.ndarray, float]] = {}

    def _quick_ew_1s(cdf: pd.DataFrame) -> tuple[float, float, float]:
        sub = cdf[(cdf["sig_date"] <= cutoff) & (cdf["ent_ti"] < i1_cut)]
        sub = sub[~((sub["ent_date"] >= CUTOFF_924_LO) & (sub["ent_date"] <= CUTOFF_924_HI))]
        sub = sub.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).drop_duplicates(["ent_ti"], keep="first")
        dr = [[] for _ in range(i1_cut + 1)]
        tr80 = {}
        for r in sub.itertuples(index=False):
            et, mj, hb_i, exm, sti = int(r.ent_ti), int(r.j), int(r.hold_d), str(r.exit_mode), int(r.sig_ti)
            k = (mj, et, hb_i, exm, 80.0)
            if k not in tcache:
                tcache[k] = _trace_trade_causal(px, mj, et, i1_cut, hb_i, exm, cb80, cs80)
            ex_t, dr_t, net_t = tcache[k]
            tr80[et] = (ex_t, dr_t, net_t, sti)
            for si, rv in enumerate(dr_t):
                if et + si <= i1_cut:
                    dr[et + si].append(float(rv))
        p80 = np.array([float(np.mean(x)) if x else 0.0 for x in dr], dtype=np.float64)
        hf_q = np.ones(i1_cut + 1, dtype=np.float64)
        ew_fu = ref._slice_metrics(dates[: i1_cut + 1], p80, hf_q, px["c300_c"][: i1_cut + 1], pd.DataFrame(), IS_LO, cutoff)["mult"]
        s1_fu = ref._replay_single_slot(tr80, dates[: i1_cut + 1], px["c300_c"][: i1_cut + 1], i0_full, i1_cut, 0)["mult"]
        s1_26 = ref._replay_single_slot(tr80, dates[: i1_cut + 1], px["c300_c"][: i1_cut + 1], i0_o26, i1_cut, 0)["mult"] if i0_o26 < i1_cut else 1.0
        return ew_fu, s1_fu, s1_26

    rng = np.random.default_rng(20261214)
    res_map: dict[str, list[tuple[float, float, float]]] = {"L6_POL_PURE_H15": [], "L6_PURE_DNA_PBCORE": [], "L6_HYB_YZPBC_POLPURE": []}
    for _ in range(n_runs):
        m_dd, m_up, m_r20 = rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)
        m_pos, m_lo, m_hi, sc_w = rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)
        pol_p, _, _ = build_l6_pol_pure_candidates(cutoff, df_pit, px, mkt_ctx, -0.08 * m_dd, 0.60 * m_up, -0.10 * m_r20, 0.55 * m_pos, 15, "l52_trail", sc_w)
        pol_p = _attach_radar(pol_p, rad)
        yz_s = yz_r[(yz_r["mkt_yi"] >= 13000.0 * m_lo) & (yz_r["mkt_yi"] < 20000.0 * m_hi) & yz_r["beta_ok"] & (~yz_r["pol_crash"])]
        i_s = inst[inst["beta_ok"] & (~inst["pol_crash"]) & (inst["mkt_yi"] >= 13000.0 * m_lo)].copy()
        i_s["score"] = np.where((i_s["regime"] == "INST_STYLE") | (i_s["mkt_yi"] >= 20000.0 * m_hi), 1000.0, 500.0) + i_s.groupby("sig_date")["score"].rank(pct=True) * 100.0
        y_p = yz_s.assign(score=1000.0 + yz_s.groupby("sig_date")["score"].rank(pct=True) * 100.0)
        pure_p = pd.concat([pol_p.assign(score=2000.0 + pol_p["score"]), i_s, y_p], ignore_index=True)
        hyb_p = pd.concat([c53h.assign(score=c53h["score"] + 5000.0), pol_p.assign(score=3000.0 + pol_p["score"]), yz_s], ignore_index=True)
        res_map["L6_POL_PURE_H15"].append(_quick_ew_1s(pol_p))
        res_map["L6_PURE_DNA_PBCORE"].append(_quick_ew_1s(pure_p))
        res_map["L6_HYB_YZPBC_POLPURE"].append(_quick_ew_1s(hyb_p))

    out = {}
    for k, vals in res_map.items():
        ew_a = np.array([v[0] for v in vals])
        s1_a = np.array([v[1] for v in vals])
        o26_a = np.array([v[2] for v in vals])
        out[k] = {
            "Joint50_EW80_Med": round(float(np.median(ew_a)), 2),
            "Joint50_EW80_P10": round(float(np.percentile(ew_a, 10)), 2),
            "Joint50_1S80_Med": round(float(np.median(s1_a)), 2),
            "Joint50_1S80_P10": round(float(np.percentile(s1_a, 10)), 2),
            "Joint50_OOS26_1S80_Med": round(float(np.median(o26_a)), 2),
        }
    return out


def verify_synthesizer_trunc24(full_arch: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify 2024-12-31 physical truncation zero-drift (0.0000000000) across L6_POL_PURE & L6_HYB."""
    if full_arch is None:
        full_arch = build_l60_architectures(L52_END, include_l5=True)
    tr_arch = build_l60_architectures(TRUNC_CUT, include_l5=True)
    checks: dict[str, Any] = {}
    max_diff = 0.0
    for nm in ("L6_POL_PURE_H15", "L6_PURE_DNA_PBCORE", "L6_HYB_YZPBC_POLPURE"):
        f_df = full_arch["archs"][nm][1]
        t_df = tr_arch["archs"][nm][1]
        f_sub = f_df[f_df["sig_date"] <= TRUNC_CUT].sort_values(["sig_date", "code6", "engine"]).reset_index(drop=True)
        t_sub = t_df[t_df["sig_date"] <= TRUNC_CUT].sort_values(["sig_date", "code6", "engine"]).reset_index(drop=True)
        assert len(f_sub) == len(t_sub), f"{nm} trunc24 row mismatch: {len(f_sub)} vs {len(t_sub)}"
        sc_d = float(np.max(np.abs(f_sub["score"].to_numpy(np.float64) - t_sub["score"].to_numpy(np.float64)))) if len(f_sub) else 0.0
        cd_d = int((f_sub["code6"].astype(str) != t_sub["code6"].astype(str)).sum())
        max_diff = max(max_diff, sc_d)
        assert sc_d == 0.0 and cd_d == 0, f"{nm} trunc24 drift: sc={sc_d}, cd={cd_d}"
        checks[nm] = {"rows": int(len(f_sub)), "max_abs_diff": sc_d, "code_mismatches": cd_d}
    out = {"pass": max_diff == 0.0, "cutoff": TRUNC_CUT, "max_abs_diff": max_diff, "checks": checks}
    print(f"[SYNTH_TRUNC24_PASS] max_abs_diff={max_diff:.10f} | checks={checks}")
    return out


def build_2026_trade_comparison(ew_map: dict[str, pd.DataFrame], s1_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build 2026 trade-by-trade comparison CSV (`code6`, `entry_date`, `exit_date`, `ret80_pct`, diffs vs L5.3)."""
    specs = ["L5.2_BASE", "L5.3_BASE", "L5.3_POL_HYB", "L6_POL_PURE_H15", "L6_PURE_DNA_PBCORE", "L6_HYB_YZPBC_13_20T", "L6_HYB_YZPBC_POLPURE"]
    parts = []
    for sp in specs:
        ew = ew_map.get(sp, pd.DataFrame())
        if ew.empty:
            continue
        ew26 = ew[ew["entry_date"] >= "2026-01-01"].copy()
        ew26["book_type"] = "EW_TOP1"
        ew26["spec"] = sp
        ew26["ret80_pct"] = (ew26["ret"].to_numpy(np.float64) * 100.0).round(4)
        parts.append(ew26[["spec", "book_type", "sig_date", "entry_date", "exit_date", "code6", "name", "engine", "hold_d", "exit_mode", "l2_id", "core_tier", "ret80_pct"]])
        s1 = s1_map.get(sp, pd.DataFrame())
        if not s1.empty:
            s1_26 = s1[s1["entry_date"] >= "2026-01-01"].copy()
            s1_26["book_type"] = "ACT_1S80"
            s1_26["spec"] = sp
            s1_26["ret80_pct"] = (s1_26["ret80"].to_numpy(np.float64) * 100.0).round(4)
            parts.append(s1_26[["spec", "book_type", "sig_date", "entry_date", "exit_date", "code6", "name", "engine", "hold_d", "exit_mode", "l2_id", "core_tier", "ret80_pct"]])
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not out.empty:
        l53_lu = out[(out["spec"] == "L5.3_BASE") & (out["book_type"] == "EW_TOP1")].set_index("entry_date")[["code6", "name", "engine", "ret80_pct"]].to_dict("index")
        out["l53_same_day_code6"] = [l53_lu.get(d, {}).get("code6", "CASH") for d in out["entry_date"]]
        out["l53_same_day_ret80_pct"] = [l53_lu.get(d, {}).get("ret80_pct", 0.0) for d in out["entry_date"]]
        out["delta_vs_l53_pct"] = (out["ret80_pct"] - np.where(out["book_type"] == "EW_TOP1", out["l53_same_day_ret80_pct"], 0.0)).round(4)
    return out


def run_full_synthesis(eval_end: str = L52_END) -> None:
    """Run 2024-12-31 truncation check, single blind 2026 OOS unbox across all frozen architectures, and Joint50."""
    t0 = time.perf_counter()
    full_arch = build_l60_architectures(eval_end, include_l5=True)
    trunc_res = verify_synthesizer_trunc24(full_arch)
    (RD067_DIR / "l60_synthesizer_trunc24.json").write_text(json.dumps(trunc_res, indent=2), encoding="utf-8")

    # Optional 4th sleeve: spillover if produced
    sp_p = RD067_DIR / "l6_spillover_candidates_pit_5y.parquet"
    if sp_p.exists():
        sp_df = pd.read_parquet(sp_p)
        d_col = "sig_date" if "sig_date" in sp_df.columns else "date"
        sp_df = sp_df[sp_df[d_col].astype(str) <= eval_end].copy()
        if "pass_sp_a2_l2_bg" in sp_df.columns:
            sp_df = sp_df[sp_df["pass_sp_a2_l2_bg"] == 1].copy()
        if "buyable_t1o" in sp_df.columns:
            sp_df = sp_df[sp_df["buyable_t1o"] == 1].copy()
        if d_col != "sig_date":
            sp_df = sp_df.rename(columns={d_col: "sig_date"})
        if "name" not in sp_df.columns:
            sp_df["name"] = sp_df["code6"]
        if "core_tier" not in sp_df.columns:
            sp_df["core_tier"] = sp_df.get("arch", "A2")
        sp_df["hold_d"] = 5
        sp_df["exit_mode"] = "close_n"
        sp_df["engine"] = "L6_SPILLOVER"
        sp_r = _attach_radar(sp_df, full_arch["rad"])
        c53h = full_arch["archs"]["L5.3_POL_HYB"][1]
        pol15 = full_arch["pol15"]
        yz_1320 = full_arch["yz_1320"]
        full_arch["archs"]["L6_SPILLOVER_A2"] = ("SINGLE", sp_r, "ENGINE_4")
        full_arch["archs"]["L6_HYB_PLUS_SPILL"] = (
            "SINGLE",
            pd.concat([c53h.assign(score=c53h["score"] + 5000), pol15.assign(score=3000 + pol15["score"]), yz_1320.assign(score=1000 + yz_1320["score"]), sp_r.assign(score=200 + sp_r["score"])], ignore_index=True),
            "L6_HYBRID",
        )

    px = full_arch["px"]
    rows, ew_map, s1_map = [], {}, {}
    for nm, (kind, payload, grp) in full_arch["archs"].items():
        if kind == "SINGLE":
            r, ew_df, s1_df = evaluate_unified_candidates_d15(payload, px, eval_end, nm, grp)
        else:
            r, ew_df, s1_df = evaluate_dual_book_d15(payload[0], payload[1], px, eval_end, nm, grp)
        rows.append(r)
        ew_map[nm], s1_map[nm] = ew_df, s1_df
        print(
            f"[H2H] {nm:24s} | nD={r['nDays']:3d} DEV80={r['DEV25_EW80']:5.2f}x H1={r.get('26H1_EW80',1):4.2f}x "
            f"JUL={r.get('26_07_EW80',1):4.2f}x A12={r.get('26_0812_EW80',1):4.2f}x O26={r.get('OOS26_EW80',1):4.2f}x "
            f"| FU_EW80={r.get('FULL_EW80',1):6.2f}x 2S80={r.get('FULL_2S80',1):5.2f}x 1S80={r.get('FULL_1S80', np.nan):6.2f}x "
            f"1S26={r.get('OOS26_1S80', np.nan):4.2f}x MDD={r.get('FULL_MDD80',0):6.2f}%"
        )

    j50 = eval_joint50_l60(eval_end, n_runs=50)
    print("[JOINT50_L60]", j50)
    for r in rows:
        if r["Spec"] in j50:
            r.update(j50[r["Spec"]])

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RD067_DIR / "l60_head_to_head_results.csv", index=False, encoding="utf-8-sig")
    tc_df = build_2026_trade_comparison(ew_map, s1_map)
    tc_df.to_csv(RD067_DIR / "l60_2026_trade_comparison.csv", index=False, encoding="utf-8-sig")
    print(f"[DONE] Saved l60_head_to_head_results.csv ({len(res_df)} rows) & l60_2026_trade_comparison.csv ({len(tc_df)} rows) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["pol_trunc24", "trunc24", "all"])
    args = ap.parse_args()
    if args.mode == "pol_trunc24":
        res_t = verify_l6_pol_trunc24()
        (RD067_DIR / "l6_pol_trunc24.json").write_text(json.dumps(res_t, indent=2), encoding="utf-8")
    elif args.mode == "trunc24":
        res_t = verify_synthesizer_trunc24()
        (RD067_DIR / "l60_synthesizer_trunc24.json").write_text(json.dumps(res_t, indent=2), encoding="utf-8")
    else:
        run_full_synthesis(L52_END)

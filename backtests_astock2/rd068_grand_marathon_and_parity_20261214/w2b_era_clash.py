#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w2b_era_clash.py — RD068 Wave 2B: Era x Turnover Switches, 2026-07 Forensics & Branch Collision Map."""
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
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"
L51_DIR = SIM / "l51_factor_lab"
RD062_DIR = SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD065_DIR = SIM / "backtests_astock2/rd065_l3_beta_gate_l53_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
RD068_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(RD068_DIR), str(L50_DIR), str(L51_DIR), str(RD062_DIR), str(RD064_DIR), str(RD067_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402
import stage2_small_reassembly_and_new_branches as s2  # noqa: E402
import w0_mother_panel_audit as w0m  # noqa: E402
import w1a_pol_us_lib as w1lib  # noqa: E402
import w1c_builders as bld  # noqa: E402
import w1c_eval_lib as ev  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402

IS_LO, IS_HI = "2021-01-04", "2024-12-31"
VAL_LO, VAL_HI = "2025-01-01", "2025-12-31"
DEV_LO, DEV_HI = "2021-01-04", "2025-12-31"
OOS_LO, FULL_END = "2026-01-01", "2026-12-08"
EXJUL_LO = "2026-08-01"
CUTOFF_924_LO, CUTOFF_924_HI = ref.CUTOFF_924_LO, ref.CUTOFF_924_HI

ERAS = [
    ("2021_2024", IS_LO, IS_HI),
    ("2025", VAL_LO, VAL_HI),
    ("DEV25", DEV_LO, DEV_HI),
    ("2026_OOS", OOS_LO, FULL_END),
    ("26H2_exJul", EXJUL_LO, FULL_END),
    ("FULL", IS_LO, FULL_END),
]
TO_BUCKETS = [
    ("ALL", 0.0, 1e12),
    ("LT13T", 0.0, 13000.0),
    ("13_17T", 13000.0, 17000.0),
    ("17_20T", 17000.0, 20000.0),
    ("GE20T", 20000.0, 1e12),
]
TO_PLATEAU = [
    ("GE_11T", 11000.0, 1e12),
    ("GE_13T", 13000.0, 1e12),
    ("GE_15T", 15000.0, 1e12),
    ("GE_17T", 17000.0, 1e12),
    ("GE_20T", 20000.0, 1e12),
    ("LT_11T", 0.0, 11000.0),
    ("LT_13T", 0.0, 13000.0),
    ("LT_15T", 0.0, 15000.0),
    ("LT_17T", 0.0, 17000.0),
    ("LT_20T", 0.0, 20000.0),
]


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_l6_pol_and_inst(px: dict[str, Any], mkt_map: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build L6_POL_PURE and L6_INST_ONLY_17T_NC_15L from one load_all_pit_data call."""
    inst02 = _load_mod("inst02_w2b", RD067_DIR / "02_l6_inst_engine.py")
    syn04 = _load_mod("syn04_w2b", RD067_DIR / "04_l60_synthesizer.py")
    df_pit, _, mkt_ctx = inst02.load_all_pit_data(FULL_END)
    pol_full, _, _ = syn04.build_l6_pol_pure_candidates(FULL_END, df_pit, px, mkt_ctx)
    pol_tr, _, _ = syn04.build_l6_pol_pure_candidates(IS_HI)
    f_s = pol_full[pol_full["sig_date"] <= IS_HI].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    t_s = pol_tr.sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(f_s) == len(t_s), f"L6_POL_PURE trunc24 mismatch: {len(f_s)} vs {len(t_s)}"
    p_diff = float(np.max(np.abs(f_s["score"].to_numpy(np.float64) - t_s["score"].to_numpy(np.float64)))) if len(f_s) else 0.0
    assert p_diff == 0.0, f"L6_POL_PURE trunc24 diff: {p_diff}"

    l6_pol_df = pd.DataFrame({
        "sig_date": pol_full["sig_date"].astype(str).to_numpy(),
        "code6": pol_full["code6"].astype(str).str.zfill(6).to_numpy(),
        "score": pol_full["score"].to_numpy(np.float64) + 100.0,
        "tie": pol_full["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4,
        "hold_d": np.int16(15), "exit_mode": "l52_trail", "branch": "L6_POL_PURE",
        "mkt_yi": pd.Series(pol_full["sig_date"].astype(str)).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
    })

    c = inst02.compute_inst_components(df_pit)
    core_inst = c["hyg"] & c["amt5"] & c["u_inst_only"] & c["c_t12"] & c["elo_act"] & c["conv_core"] & c["rt12"] & c["tr_ex20_3"] & c["dual_dip"]
    gap_ok = df_pit["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy(bool)
    buy_ok = (df_pit["buyable_t1o"].to_numpy() == 1) & gap_ok
    ds = df_pit["date"].astype(str).str[:10].to_numpy()
    m_i17 = core_inst & c["no_crash"] & (c["mkt"] >= 17000.0) & buy_ok & (ds <= FULL_END)
    l6_inst_df = pd.DataFrame({
        "sig_date": ds[m_i17],
        "code6": df_pit["code6"].astype(str).str.zfill(6).to_numpy()[m_i17],
        "score": c["sc_base"][m_i17],
        "tie": df_pit["abps"].fillna(0.0).to_numpy(np.float64)[m_i17] * 1e-4,
        "hold_d": np.int16(15), "exit_mode": "l52_trail", "branch": "L6_INST",
        "mkt_yi": c["mkt"][m_i17],
    })
    del df_pit, c, pol_full, pol_tr, f_s, t_s
    gc.collect()
    return l6_pol_df, l6_inst_df, {"l6_pol_trunc24_diff": p_diff}


def build_t2_v2_spec(df_all: pd.DataFrame, mkt_map: dict[str, float]) -> pd.DataFrame:
    """Build exact T2_V2_DD6R5_17T_5D matching Wave 1B."""
    mm_82 = s2.align_82track_pit(df_all, FULL_END)
    ds = df_all["date"].astype(str).str[:10].to_numpy()
    mkt_t1 = np.array([mkt_map.get(d, np.nan) for d in ds], dtype=np.float64)
    br_sig = s2.build_branch_signals(df_all, mm_82, mkt_t1)
    awh_d = pd.read_parquet(
        RD064_DIR / "anti_whitehorse_score_pit_5y.parquet",
        columns=["date", "code6", "is_financial"], filters=[("date", "<=", FULL_END)],
    ).drop_duplicates(["date", "code6"])
    awh_d["date"] = awh_d["date"].astype(str).str[:10]
    awh_d["code6"] = awh_d["code6"].astype(str).str.zfill(6)
    df_k = pd.DataFrame({"date": ds, "code6": df_all["code6"].astype(str).str.zfill(6).to_numpy()})
    is_fin = df_k.merge(awh_d, on=["date", "code6"], how="left")["is_financial"].fillna(0).to_numpy() == 1
    dd6r5 = (df_all["ew_dd20"].fillna(0.0).to_numpy(np.float64) > -0.06) | (df_all["ew_r5"].fillna(0.0).to_numpy(np.float64) >= 0.0)
    gap_ok = df_all["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy(bool)
    buy_ok = (df_all["buyable_t1o"].to_numpy(np.int8) == 1) & gap_ok
    sc0 = br_sig["sc_l2pb"]
    m = br_sig["l2pb_elig"] & (mkt_t1 >= 17000.0) & (~is_fin) & dd6r5 & buy_ok & np.isfinite(sc0) & (sc0 >= 95.0) & (ds <= FULL_END)
    return pd.DataFrame({
        "sig_date": ds[m], "code6": df_all["code6"].astype(str).str.zfill(6).to_numpy()[m],
        "score": sc0[m], "tie": np.nan_to_num(br_sig["tie"][m], nan=0.0),
        "hold_d": np.int16(5), "exit_mode": "l52_trail", "branch": "T2_V2_DD6R5",
        "mkt_yi": mkt_t1[m],
    })


def build_daily_macro_table(df_all: pd.DataFrame, px: dict[str, Any], mkt_map: dict[str, float]) -> pd.DataFrame:
    """Build per-sig_date macro/sentiment/CSI300 context table strictly PIT <= FULL_END."""
    dates, c300 = px["dates"], px["c300_c"]
    c3_r1 = np.zeros(len(dates), dtype=np.float64)
    c3_r1[1:] = c300[1:] / np.maximum(c300[:-1], 1e-9) - 1.0
    c3_map = {str(d): float(r) for d, r in zip(dates, c3_r1)}
    agg = df_all.groupby("date", sort=True).agg(
        pol_macro_shock=("pol_macro_shock", "max"),
        mkt_up_ratio=("mkt_up_ratio", "mean"),
        ew_dd20=("ew_dd20", "mean"),
        ew_r5=("ew_r5", "mean"),
        mkt_amt_ratio=("mkt_amt_ratio", "mean"),
    ).reset_index()
    agg["sig_date"] = agg["date"].astype(str).str[:10]
    agg["mkt_yi"] = agg["sig_date"].map(mkt_map).fillna(10000.0)
    agg["c3_r1"] = agg["sig_date"].map(c3_map).fillna(0.0)
    return agg.drop(columns=["date"])


def prep_cands_pool(
    cands_df: pd.DataFrame, px: dict[str, Any], end_date: str = FULL_END, excl_924: bool = True,
) -> pd.DataFrame:
    """Convert raw candidate rows to unified sorted pool mapped to l50_px indices."""
    if cands_df.empty:
        return pd.DataFrame()
    d2i, c2m, dates = px["d2i"], px["c2m"], px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    df = cands_df.copy()
    df["sig_date"] = df["sig_date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["sig_ti"] = df["sig_date"].map(d2i).fillna(-1).astype(np.int32)
    df["ent_ti"] = df["sig_ti"] + 1
    df["j"] = df["code6"].map(c2m).fillna(-1).astype(np.int32)
    m = (df["sig_ti"] >= 0) & (df["ent_ti"] < i1_cut) & (df["j"] >= 0) & (df["sig_date"] <= end_date)
    if excl_924:
        m = m & ~((df["sig_date"] >= CUTOFF_924_LO) & (df["sig_date"] <= CUTOFF_924_HI))
    df = df.loc[m].copy()
    if df.empty:
        return df
    ao, buy_o = px["ao"], px["buyable_open"]
    et_a, j_a = df["ent_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)
    df = df.loc[buy_o[et_a, j_a] & np.isfinite(ao[et_a, j_a]) & (ao[et_a, j_a] > 0)].copy()
    if df.empty:
        return df
    df["ent_date"] = [str(dates[t]) for t in df["ent_ti"].to_numpy(np.int32)]
    if excl_924:
        df = df[~((df["ent_date"] >= CUTOFF_924_LO) & (df["ent_date"] <= CUTOFF_924_HI))].copy()
    df = df.sort_values(
        ["ent_ti", "score", "tie", "code6"], ascending=[True, False, False, True], kind="mergesort",
    ).drop_duplicates(["ent_ti", "code6"], keep="first").reset_index(drop=True)
    return df


def eval_pool_across_eras(
    pool_df: pd.DataFrame, px: dict[str, Any], tcache: dict[Any, Any],
    label: str, group: str, extra: dict[str, Any] | None = None,
    bps: float = 80.0, eras: list[tuple[str, str, str]] = ERAS,
) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[int, tuple[int, np.ndarray, float, int]]]:
    """Evaluate a candidate pool across ERAS on EW, 2Slot, Act_1S at given friction bps."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, FULL_END, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    Tw = i1_cut + 1
    cb, cs = calc_fee_rates(bps)
    base_meta = {"Group": group, "Spec": label, **(extra or {})}

    if pool_df.empty:
        rows = [{**base_meta, "Era": wn, "n_trades": 0, "wr_pct": 0.0, "mean_pct": 0.0, "med_pct": 0.0,
                 "ew80_mult": 1.0, "ew80_ex300_pct": 0.0, "ew80_mdd_pct": 0.0,
                 "s2_80_mult": 1.0, "s2_80_ex300_pct": 0.0,
                 "s1_80_mult": 1.0, "s1_80_ex300_pct": 0.0, "s1_80_mdd_pct": 0.0} for wn, _, _ in eras]
        return rows, pd.DataFrame(), {}

    top1_df = pool_df.drop_duplicates("ent_ti", keep="first").reset_index(drop=True)
    pool_by_ent: dict[int, list[tuple[int, int, int, str]]] = {}
    for et, g in pool_df.groupby("ent_ti", sort=False):
        pool_by_ent[int(et)] = [(int(r.sig_ti), int(r.j), int(r.hold_d), str(r.exit_mode)) for r in g.itertuples(index=False)]
    day_r: list[list[float]] = [[] for _ in range(Tw)]
    tr_b: dict[int, tuple[int, np.ndarray, float, int]] = {}
    top1_recs: list[dict[str, Any]] = []
    for r in top1_df.itertuples(index=False):
        et, mj, hb, exm, sti = int(r.ent_ti), int(r.j), int(r.hold_d), str(r.exit_mode), int(r.sig_ti)
        ck = (mj, et, hb, exm, float(bps))
        if ck not in tcache:
            tcache[ck] = ev.trace_trade_unified(px, mj, et, i1_cut, hb, exm, cb, cs)
        ex_t, dr_t, net_r = tcache[ck]
        tr_b[et] = (ex_t, dr_t, net_r, sti)
        for si, rv in enumerate(dr_t):
            if et + si < Tw:
                day_r[et + si].append(float(rv))
        top1_recs.append({
            "et": et, "ex_t": int(ex_t), "sig_ti": sti, "j": mj,
            "sig_date": str(r.sig_date), "entry_date": str(dates[et]),
            "exit_date": str(dates[min(ex_t, i1_cut)]), "code6": str(r.code6),
            "branch": str(r.branch), "score": float(r.score), "hold_d": hb,
            "exit_mode": exm, "mkt_yi": float(r.mkt_yi), "ret": float(net_r),
        })

    p_ew = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    ew_df = pd.DataFrame(top1_recs)
    s2_dr, _, s2_df = ev._eval_k_slot_cand(px, pool_by_ent, i0_full, i1_cut, 2, bps, tcache)
    s2_full = np.zeros(Tw, dtype=np.float64)
    s2_full[i0_full : i1_cut + 1] = s2_dr

    rows: list[dict[str, Any]] = []
    for wn, lo, hi in eras:
        i0_w = int(np.searchsorted(dates, lo, side="left"))
        i1_w = int(np.searchsorted(dates, hi, side="right")) - 1
        m_ew = w1lib.slice_metrics_full(dates[:Tw], p_ew, c300[:Tw], ew_df, lo, hi, excl_924=True)
        m_2s = w1lib.slice_metrics_full(dates[:Tw], s2_full, c300[:Tw], s2_df, lo, hi, excl_924=True)
        T_w = max(i1_w - i0_w + 1, 1)
        dr1 = np.zeros(T_w, dtype=np.float64)
        tr1_recs: list[dict[str, Any]] = []
        t = i0_w
        while t < i1_w:
            if CUTOFF_924_LO <= str(dates[t]) <= CUTOFF_924_HI:
                t += 1
                continue
            tri = tr_b.get(t)
            if tri is None or tri[3] < i0_w:
                t += 1
                continue
            dur = min(len(tri[1]), i1_w - t + 1)
            dr1[t - i0_w : t - i0_w + dur] = tri[1][:dur]
            tr1_recs.append({"entry_date": str(dates[t]), "exit_date": str(dates[min(tri[0], i1_w)]), "ret": float(tri[2])})
            t = int(tri[0]) + 1
        m_1s = w1lib.slice_metrics_full(dates[i0_w : i1_w + 1], dr1, c300[i0_w : i1_w + 1], pd.DataFrame(tr1_recs), lo, hi, excl_924=True)
        rows.append({
            **base_meta, "Era": wn,
            "n_trades": m_ew["n"], "wr_pct": m_ew["wr_pct"], "mean_pct": m_ew["mean_pct"], "med_pct": m_ew["med_pct"],
            "ew80_mult": m_ew["mult"], "ew80_ex300_pct": m_ew["ex300_pct"], "ew80_mdd_pct": m_ew["mdd_pct"],
            "s2_80_mult": m_2s["mult"], "s2_80_ex300_pct": m_2s["ex300_pct"], "s2_80_n": m_2s["n"],
            "s1_80_mult": m_1s["mult"], "s1_80_ex300_pct": m_1s["ex300_pct"], "s1_80_mdd_pct": m_1s["mdd_pct"], "s1_80_n": m_1s["n"],
        })
    return rows, ew_df, tr_b


def _cands_from_bun(
    df_c: pd.DataFrame, b52: dict[str, Any], sc_vec: np.ndarray, mkt_map: dict[str, float],
    br_filter: str | None = None, px: dict[str, Any] | None = None,
) -> pd.DataFrame:
    c_df = bld.scores_to_l53_cands(df_c, px or {"dates": None}, mkt_map, sc_vec, b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"], FULL_END)
    if c_df.empty or br_filter is None:
        return c_df
    if br_filter == "NONPOL":
        return c_df[c_df["branch"] != "POL"].copy()
    return c_df[c_df["branch"] == br_filter].copy()


def run_part1_switches(
    bun53: dict[str, Any], px: dict[str, Any], mkt_map: dict[str, float],
    macro_df: pd.DataFrame, tcache: dict[Any, Any],
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Part 1: Era x Turnover 4-bucket + 5-tier plateau + Track Guard plateau + Macro/Sentiment + 2026-07."""
    df_c, b52 = bun53["df"], bun53["b52"]
    sc52, sc53h, ta_d = bun53["sc52"], bun53["sc53_pol_hyb"], bun53["ta_d"]
    is_pol, is_t4 = (b52["br"] == "POL"), bun53["is_t4"]
    rows: list[dict[str, Any]] = []

    l53_pools: dict[str, pd.DataFrame] = {}
    for nm, bf in [("L53_ALL", None), ("L53_POL", "POL"), ("L53_US", "US"), ("L53_SG", "SG"), ("L53_PB", "PB"), ("L53_NONPOL", "NONPOL")]:
        raw = _cands_from_bun(df_c, b52, sc53h, mkt_map, bf)
        pool = prep_cands_pool(raw, px, FULL_END, excl_924=True)
        if not pool.empty:
            pool = pool.merge(macro_df, on="sig_date", how="left", suffixes=("", "_m"))
            if "mkt_yi_m" in pool.columns:
                pool["mkt_yi"] = pool["mkt_yi_m"].fillna(pool["mkt_yi"])
                pool.drop(columns=["mkt_yi_m"], inplace=True)
        l53_pools[nm] = pool

    # 1A & 1B: 4 Turnover Buckets + 5-Tier Sensitivity Plateau
    for strat_nm in ("L53_ALL", "L53_POL", "L53_US", "L53_SG", "L53_PB"):
        p_base = l53_pools[strat_nm]
        for grp_tag, tiers in [("1A_ERA_TO_4TIER", TO_BUCKETS), ("1B_TO_PLATEAU", TO_PLATEAU)]:
            for t_nm, lo_y, hi_y in tiers:
                sub = p_base[(p_base["mkt_yi"] >= lo_y) & (p_base["mkt_yi"] < hi_y)] if not p_base.empty else p_base
                r_list, tdf_s, _ = eval_pool_across_eras(
                    sub, px, tcache, strat_nm, grp_tag,
                    extra={"Switch": t_nm, "Param": f"[{lo_y/1e4:.1f}T,{hi_y/1e4:.1f}T)"},
                )
                rows.extend(r_list)
                if strat_nm == "L53_ALL" and t_nm == "ALL":
                    l53_top1_df = tdf_s

    # 1C: Track Guard Threshold Plateau
    sc52_t4 = np.where(is_pol & (sc52 >= 95.0), np.maximum(sc52 + np.where(is_t4, -10.0, 0.0), 95.01), sc52)
    guard_specs: list[tuple[str, np.ndarray]] = [
        ("L52_NO_GUARD", sc52),
        ("L52_POL_T4_ONLY", sc52_t4),
        ("GUARD_MISS2_13T_NOT4", bun53["sc53"]),
    ]
    for g_nm, thr_yi in [("GUARD_MISS2_ALL", 0.0), ("GUARD_MISS2_11T", 11000.0), ("GUARD_MISS2_13T_LIVE", 13000.0), ("GUARD_MISS2_15T", 15000.0), ("GUARD_MISS2_17T", 17000.0)]:
        veto_g = (ta_d["mkt"] >= thr_yi) & (ta_d["miss_s"] >= 2.0)
        sc_g = exp_lib.apply_l52_variant(df_c, b52, veto_mask=veto_g, branch_target="NONPOL", mode="non_bumping")
        sc_g_h = np.where(is_pol & (sc_g >= 95.0), np.maximum(sc_g + np.where(is_t4, -10.0, 0.0), 95.01), sc_g)
        guard_specs.append((g_nm, sc_g_h))

    guard_veto_diag: list[dict[str, Any]] = []
    l52_t4_pool = prep_cands_pool(_cands_from_bun(df_c, b52, sc52_t4, mkt_map), px, FULL_END)
    _, l52_t4_top1, _ = eval_pool_across_eras(l52_t4_pool, px, tcache, "L52_T4_REF", "REF")
    for g_nm, sc_v in guard_specs:
        p_g = prep_cands_pool(_cands_from_bun(df_c, b52, sc_v, mkt_map), px, FULL_END)
        r_list, g_top1, _ = eval_pool_across_eras(p_g, px, tcache, g_nm, "1C_TRACK_GUARD", extra={"Switch": g_nm, "Param": g_nm})
        rows.extend(r_list)
        if not l52_t4_top1.empty:
            g_dates = set(g_top1["entry_date"].astype(str)) if not g_top1.empty else set()
            vetoed = l52_t4_top1[~l52_t4_top1["entry_date"].isin(g_dates)]
            v26 = vetoed[vetoed["entry_date"] >= OOS_LO]
            guard_veto_diag.append({
                "guard": g_nm, "n_top1": int(len(g_top1)), "n_vetoed_vs_l52t4": int(len(vetoed)),
                "vetoed_wr_pct": round(float((vetoed["ret"] > 0).mean() * 100.0), 1) if len(vetoed) else 0.0,
                "vetoed_mean_pct": round(float(vetoed["ret"].mean() * 100.0), 2) if len(vetoed) else 0.0,
                "vetoed_2026_n": int(len(v26)),
                "vetoed_2026_mean_pct": round(float(v26["ret"].mean() * 100.0), 2) if len(v26) else 0.0,
            })
    # 1D: Policy Shock, Market Breadth (mkt_up_ratio), & Market 20d Drawdown (ew_dd20)
    macro_tests: list[tuple[str, str, Any]] = [
        ("MSHK_LT08", "pol_macro_shock", lambda d: d["pol_macro_shock"] < 0.8),
        ("MSHK_08_13", "pol_macro_shock", lambda d: (d["pol_macro_shock"] >= 0.8) & (d["pol_macro_shock"] < 1.3)),
        ("MSHK_13_18", "pol_macro_shock", lambda d: (d["pol_macro_shock"] >= 1.3) & (d["pol_macro_shock"] < 1.8)),
        ("MSHK_GE18", "pol_macro_shock", lambda d: d["pol_macro_shock"] >= 1.8),
        ("SW_MSHK_LT18", "pol_macro_shock_sw", lambda d: d["pol_macro_shock"] < 1.8),
        ("SW_MSHK_LT13", "pol_macro_shock_sw", lambda d: d["pol_macro_shock"] < 1.3),
        ("MKTUP_LT25", "mkt_up_ratio", lambda d: d["mkt_up_ratio"] < 0.25),
        ("MKTUP_25_50", "mkt_up_ratio", lambda d: (d["mkt_up_ratio"] >= 0.25) & (d["mkt_up_ratio"] < 0.50)),
        ("MKTUP_50_75", "mkt_up_ratio", lambda d: (d["mkt_up_ratio"] >= 0.50) & (d["mkt_up_ratio"] < 0.75)),
        ("MKTUP_GE75", "mkt_up_ratio", lambda d: d["mkt_up_ratio"] >= 0.75),
        ("SW_MKTUP_GE25", "mkt_up_ratio_sw", lambda d: d["mkt_up_ratio"] >= 0.25),
        ("SW_MKTUP_GE30", "mkt_up_ratio_sw", lambda d: d["mkt_up_ratio"] >= 0.30),
        ("SW_MKTUP_GE50", "mkt_up_ratio_sw", lambda d: d["mkt_up_ratio"] >= 0.50),
        ("EWDD20_GT_M03", "ew_dd20", lambda d: d["ew_dd20"] > -0.03),
        ("EWDD20_M06_M03", "ew_dd20", lambda d: (d["ew_dd20"] <= -0.03) & (d["ew_dd20"] > -0.06)),
        ("EWDD20_M10_M06", "ew_dd20", lambda d: (d["ew_dd20"] <= -0.06) & (d["ew_dd20"] > -0.10)),
        ("EWDD20_LE_M10", "ew_dd20", lambda d: d["ew_dd20"] <= -0.10),
        ("SW_EWDD20_GT_M06", "ew_dd20_sw", lambda d: d["ew_dd20"] > -0.06),
        ("SW_EWDD20_GT_M08", "ew_dd20_sw", lambda d: d["ew_dd20"] > -0.08),
        ("SW_EWDD20_GT_M10", "ew_dd20_sw", lambda d: d["ew_dd20"] > -0.10),
        ("SW_DD6_OR_R5", "ew_dd20_sw", lambda d: (d["ew_dd20"] > -0.06) | (d["ew_r5"] >= 0.0)),
    ]
    for strat_nm in ("L53_ALL", "L53_POL", "L53_NONPOL"):
        p_base = l53_pools[strat_nm]
        for sw_nm, param_grp, fn in macro_tests:
            sub = p_base.loc[fn(p_base)] if not p_base.empty else p_base
            r_1d, _, _ = eval_pool_across_eras(
                sub, px, tcache, strat_nm, f"1D_{param_grp.upper()}",
                extra={"Switch": sw_nm, "Param": param_grp},
            )
            rows.extend(r_1d)

    # 1E: 2026 Monthly & 2026-07 Crash Month Forensics
    jul_diag = build_2026_july_forensics(l53_pools["L53_ALL"], px, tcache, macro_df, bun53)
    return pd.DataFrame(rows), {"guard_veto_diag": guard_veto_diag, "july_2026": jul_diag}, l53_top1_df


def build_2026_july_forensics(
    l53_pool: pd.DataFrame, px: dict[str, Any], tcache: dict[Any, Any],
    macro_df: pd.DataFrame, bun53: dict[str, Any],
) -> dict[str, Any]:
    """Forensic audit of 2026 monthly returns and 2026-07 crash month."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, FULL_END, side="right")) - 1
    i0_o26 = int(np.searchsorted(dates, OOS_LO, side="left"))
    cb80, cs80 = calc_fee_rates(80.0)

    top1_df = l53_pool.drop_duplicates("ent_ti", keep="first").reset_index(drop=True)
    pool_by_ent: dict[int, list[tuple[int, int, int, str]]] = {}
    for et, g in l53_pool.groupby("ent_ti", sort=False):
        pool_by_ent[int(et)] = [(int(r.sig_ti), int(r.j), int(r.hold_d), str(r.exit_mode)) for r in g.itertuples(index=False)]

    day_r: list[list[float]] = [[] for _ in range(i1_cut + 1)]
    tr_b: dict[int, tuple[int, np.ndarray, float, int]] = {}
    name_map = dict(zip(bun53["df"]["code6"].astype(str).str.zfill(6), bun53["df"]["name"].astype(str)))
    ms_df = pd.DataFrame({
        "sig_date": bun53["df"]["date"].astype(str).str[:10].to_numpy(),
        "code6": bun53["df"]["code6"].astype(str).str.zfill(6).to_numpy(),
        "miss_streak": bun53["ta_d"]["miss_s"],
    }).drop_duplicates(["sig_date", "code6"])
    top1_m = top1_df.merge(ms_df, on=["sig_date", "code6"], how="left")

    for r in top1_m.itertuples(index=False):
        et, mj, hb, exm, sti = int(r.ent_ti), int(r.j), int(r.hold_d), str(r.exit_mode), int(r.sig_ti)
        ck = (mj, et, hb, exm, 80.0)
        if ck not in tcache:
            tcache[ck] = ev.trace_trade_unified(px, mj, et, i1_cut, hb, exm, cb80, cs80)
        ex_t, dr_t, net_r = tcache[ck]
        tr_b[et] = (ex_t, dr_t, net_r, sti)
        for si, rv in enumerate(dr_t):
            if et + si <= i1_cut:
                day_r[et + si].append(float(rv))
    p_ew = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    s2_dr, _, s2_df = ev._eval_k_slot_cand(px, pool_by_ent, i0_o26, i1_cut, 2, 80.0, tcache)
    s2_full = np.zeros(i1_cut + 1, dtype=np.float64)
    s2_full[i0_o26 : i1_cut + 1] = s2_dr

    dr1_o26 = np.zeros(i1_cut - i0_o26 + 1, dtype=np.float64)
    s1_ets: set[int] = set()
    t = i0_o26
    while t < i1_cut:
        tri = tr_b.get(t)
        if tri is None or tri[3] < i0_o26:
            t += 1
            continue
        dur = min(len(tri[1]), i1_cut - t + 1)
        dr1_o26[t - i0_o26 : t - i0_o26 + dur] = tri[1][:dur]
        s1_ets.add(t)
        t = int(tri[0]) + 1
    s1_full = np.zeros(i1_cut + 1, dtype=np.float64)
    s1_full[i0_o26 : i1_cut + 1] = dr1_o26
    s2_ets = set(s2_df["et"].tolist()) if not s2_df.empty else set()

    months_2026 = sorted({str(d)[:7] for d in dates[i0_o26 : i1_cut + 1]})
    monthly_2026: list[dict[str, Any]] = []
    for ym in months_2026:
        idx = np.flatnonzero(np.array([str(d)[:7] == ym for d in dates[: i1_cut + 1]]))
        i0_m = max(0, int(idx[0]) - 1)
        c3_m = (float(c300[idx[-1]] / max(c300[i0_m], 1e-9)) - 1.0) * 100.0
        ew_m = (float(np.prod(1.0 + p_ew[idx])) - 1.0) * 100.0
        s2_m = (float(np.prod(1.0 + s2_full[idx])) - 1.0) * 100.0
        s1_m = (float(np.prod(1.0 + s1_full[idx])) - 1.0) * 100.0
        m_sub = macro_df[macro_df["sig_date"].str.startswith(ym)]
        monthly_2026.append({
            "month": ym, "ew80_pct": round(ew_m, 2), "s2_80_pct": round(s2_m, 2),
            "s1_80_pct": round(s1_m, 2), "csi300_pct": round(c3_m, 2),
            "mean_mkt_yi": round(float(m_sub["mkt_yi"].mean()), 0) if len(m_sub) else 0.0,
            "min_ew_dd20_pct": round(float(m_sub["ew_dd20"].min() * 100.0), 2) if len(m_sub) else 0.0,
            "max_mshk": round(float(m_sub["pol_macro_shock"].max()), 2) if len(m_sub) else 0.0,
        })

    jul_trades: list[dict[str, Any]] = []
    for r in top1_m.itertuples(index=False):
        et = int(r.ent_ti)
        ex_t, _, net_r, _ = tr_b[et]
        ed, xd = str(dates[et]), str(dates[min(ex_t, i1_cut)])
        if ("2026-06-15" <= ed <= "2026-07-31") or ("2026-07-01" <= xd <= "2026-08-10"):
            jul_trades.append({
                "sig_date": str(r.sig_date), "entry_date": ed, "exit_date": xd,
                "code6": str(r.code6), "name": name_map.get(str(r.code6), ""),
                "branch": str(r.branch), "score": round(float(r.score), 2),
                "ret80_pct": round(float(net_r * 100.0), 2),
                "mkt_yi": round(float(r.mkt_yi), 1),
                "pol_macro_shock": round(float(r.pol_macro_shock), 2),
                "mkt_up_pct": round(float(r.mkt_up_ratio * 100.0), 1),
                "ew_dd20_pct": round(float(r.ew_dd20 * 100.0), 2),
                "ew_r5_pct": round(float(r.ew_r5 * 100.0), 2),
                "miss_streak": int(round(float(r.miss_streak))) if pd.notna(r.miss_streak) else 0,
                "in_1s": et in s1_ets, "in_2s": et in s2_ets,
            })

    # Test July physical switch counterfactuals
    jul_idx = np.flatnonzero(np.array([str(d)[:7] == "2026-07" for d in dates[: i1_cut + 1]]))
    jul_sw_rows: list[dict[str, Any]] = []
    sw_defs = [
        ("BASE_L53", lambda d: np.ones(len(d), dtype=bool)),
        ("SW_NONPOL_DD6", lambda d: (d["branch"] == "POL") | (d["ew_dd20"] > -0.06)),
        ("SW_NONPOL_DD6_OR_R5", lambda d: (d["branch"] == "POL") | (d["ew_dd20"] > -0.06) | (d["ew_r5"] >= 0.0)),
        ("SW_ALL_DD6_OR_R5", lambda d: (d["ew_dd20"] > -0.06) | (d["ew_r5"] >= 0.0)),
        ("SW_NONPOL_DD4", lambda d: (d["branch"] == "POL") | (d["ew_dd20"] > -0.04)),
        ("SW_NONPOL_R5_GE0", lambda d: (d["branch"] == "POL") | (d["ew_r5"] >= 0.0)),
        ("SW_MKT_AMTR_GE090", lambda d: d["mkt_amt_ratio"] >= 0.90),
    ]
    for nm, fn in sw_defs:
        sub = l53_pool.loc[fn(l53_pool)]
        r_e, _, tr_sw = eval_pool_across_eras(sub, px, tcache, nm, "1E_JUL_SW")
        by_e = {x["Era"]: x for x in r_e}
        # Compute 2026-07 EW80 & 1S80 return under this switch
        day_sw = [[] for _ in range(i1_cut + 1)]
        for et_k, (_, dr_k, _, _) in tr_sw.items():
            for si, rv in enumerate(dr_k):
                if et_k + si <= i1_cut:
                    day_sw[et_k + si].append(float(rv))
        p_sw = np.array([float(np.mean(x)) if x else 0.0 for x in day_sw], dtype=np.float64)
        jul_ew = (float(np.prod(1.0 + p_sw[jul_idx])) - 1.0) * 100.0
        jul_sw_rows.append({
            "switch": nm, "jul26_ew80_pct": round(jul_ew, 2),
            "dev25_ew80": by_e["DEV25"]["ew80_mult"], "dev25_1s80": by_e["DEV25"]["s1_80_mult"],
            "oos26_ew80": by_e["2026_OOS"]["ew80_mult"], "oos26_1s80": by_e["2026_OOS"]["s1_80_mult"],
            "h2_exjul_ew80": by_e["26H2_exJul"]["ew80_mult"],
            "full_ew80": by_e["FULL"]["ew80_mult"], "full_1s80": by_e["FULL"]["s1_80_mult"],
        })

    return {"monthly_2026": monthly_2026, "jul_trades": jul_trades, "jul_switch_tests": jul_sw_rows}


def _top1_trade_map(pool_df: pd.DataFrame, px: dict[str, Any], tcache: dict[Any, Any], bps: float = 80.0) -> pd.DataFrame:
    """Return per-entry-date Top1 trade table with realized 80bps net_r and ex_t."""
    if pool_df.empty:
        return pd.DataFrame()
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, FULL_END, side="right")) - 1
    cb, cs = calc_fee_rates(bps)
    top1 = pool_df.drop_duplicates("ent_ti", keep="first").reset_index(drop=True)
    recs = []
    for r in top1.itertuples(index=False):
        et, mj, hb, exm, sti = int(r.ent_ti), int(r.j), int(r.hold_d), str(r.exit_mode), int(r.sig_ti)
        ck = (mj, et, hb, exm, float(bps))
        if ck not in tcache:
            tcache[ck] = ev.trace_trade_unified(px, mj, et, i1_cut, hb, exm, cb, cs)
        ex_t, dr_t, net_r = tcache[ck]
        recs.append({
            "ent_ti": et, "ex_t": int(ex_t), "sig_ti": sti, "j": mj,
            "sig_date": str(r.sig_date), "entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]),
            "code6": str(r.code6), "branch": str(r.branch), "score": float(r.score),
            "hold_d": hb, "exit_mode": exm, "mkt_yi": float(r.mkt_yi), "ret": float(net_r),
        })
    return pd.DataFrame(recs)


def _era_tag(d: str) -> str:
    return "DEV25" if d <= DEV_HI else "OOS26"


def _agg_collision_pairs(df_pairs: pd.DataFrame, group_tag: str) -> list[dict[str, Any]]:
    if df_pairs.empty:
        return []
    out: list[dict[str, Any]] = []
    for (w_br, l_br), g in df_pairs.groupby(["win_br", "lose_br"], sort=True):
        for era_nm, sub in [("FULL", g), ("DEV25", g[g["era"] == "DEV25"]), ("OOS26", g[g["era"] == "OOS26"])]:
            if sub.empty:
                continue
            dr = (sub["win_ret"] - sub["lose_ret"]).to_numpy(np.float64) * 100.0
            out.append({
                "MapType": group_tag, "Winner": w_br, "Loser_Or_Target": l_br, "Era": era_nm,
                "n_events": int(len(sub)), "n_same_code": int(sub["same_code"].sum()),
                "win_wr_pct": round(float((sub["win_ret"] > 0).mean() * 100.0), 1),
                "win_mean_pct": round(float(sub["win_ret"].mean() * 100.0), 2),
                "lose_wr_pct": round(float((sub["lose_ret"] > 0).mean() * 100.0), 1),
                "lose_mean_pct": round(float(sub["lose_ret"].mean() * 100.0), 2),
                "delta_r_mean_pp": round(float(np.mean(dr)), 2),
                "delta_r_win_pct": round(float((dr > 0).mean() * 100.0), 1),
                "extra_note": "",
            })
    return out


def _sim_l53_cond_switch(
    l53_by_et: dict[int, dict[str, Any]], px: dict[str, Any],
    i0: int, i1_cut: int, cond_fn: Any, bps: float = 80.0, hb_pb_override: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Causal 1-slot simulator for L5.3 conditional mid-hold switching at T+1 open."""
    dates, ht, ao, ac_ff, is_zt, sell_o = px["dates"], px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["sellable_open"]
    c300 = px["c300_c"]
    cb, cs = calc_fee_rates(bps)
    Tw = i1_cut - i0 + 1
    dr = np.zeros(Tw, dtype=np.float64)
    cash, pos, last_ex = 1.0, None, -999
    n_sw = 0
    trades: list[dict[str, Any]] = []
    by_sig = {et - 1: r for et, r in l53_by_et.items() if et > 0}

    for wt, t in enumerate(range(i0, i1_cut + 1)):
        ds_t = str(dates[t])
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else pos["sh"] * pos["last_ac"])
        is_924 = CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI

        if pos is not None and (pos["pending"] or pos["yield_exit"]):
            m = pos["m"]
            if ht[t, m] and sell_o[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                proc = pos["sh"] * float(ao[t, m]) * (1.0 - cs)
                trades.append({"entry_date": str(dates[pos["ent_t"]]), "exit_date": ds_t, "ret": proc / pos["cb_val"] - 1.0})
                cash = proc
                last_ex = t - 1 if pos["yield_exit"] else t
                pos = None
            elif pos["yield_exit"]:
                pos["yield_exit"] = False

        if t < i1_cut and not is_924 and pos is None and (t - last_ex >= 1) and (t in l53_by_et):
            r0 = l53_by_et[t]
            if int(r0["sig_ti"]) >= i0:
                m0, px_e = int(r0["j"]), float(ao[t, int(r0["j"])])
                if np.isfinite(px_e) and px_e > 0:
                    hb0 = hb_pb_override if (hb_pb_override and r0["branch"] == "PB") else int(r0["hold_d"])
                    pos = {"m": m0, "ent_t": t, "px_in": px_e, "cb_val": cash, "sh": (cash / (1.0 + cb)) / px_e,
                           "last_ac": px_e, "pk": 0.0, "pending": False, "yield_exit": False, "hb": hb0, "br": r0["branch"]}
                    cash = 0.0

        if pos is not None:
            m = pos["m"]
            cur_ac = float(ac_ff[t, m]) if (ht[t, m] and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            end_eq = pos["sh"] * cur_ac
            age = t - pos["ent_t"] + 1
            if t == i1_cut:
                proc = end_eq * (1.0 - cs)
                trades.append({"entry_date": str(dates[pos["ent_t"]]), "exit_date": ds_t, "ret": proc / pos["cb_val"] - 1.0})
                cash, pos, last_ex, end_eq = proc, None, t, proc
            elif not pos["pending"]:
                cr = cur_ac / pos["px_in"] - 1.0
                pos["pk"] = max(pos["pk"], cr)
                zt_d = bool(is_zt[t, m])
                if not (zt_d and age < pos["hb"] + 3):
                    win = ac_ff[max(0, t - 4) : t + 1, m]
                    fin = np.isfinite(win) & (win > 0)
                    m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                    if (not zt_d and age >= 4 and pos["pk"] >= 0.20 and cr < pos["pk"] - 0.09 and cur_ac < m5 * 0.998) or (age >= pos["hb"]):
                        pos["pending"] = True
                if (not pos["pending"]) and (t in by_sig) and (not is_924):
                    nxt = by_sig[t]
                    if int(nxt["j"]) != m and cond_fn(pos, cr, age, nxt):
                        pos["yield_exit"] = True
                        n_sw += 1
        else:
            end_eq = cash
        dr[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    tdf = pd.DataFrame(trades)
    res: dict[str, Any] = {"n_switches": n_sw}
    for wn, lo, hi in ERAS:
        res[wn] = w1lib.slice_metrics_full(dates[i0 : i1_cut + 1], dr, c300[i0 : i1_cut + 1], tdf, lo, hi, excl_924=True)["mult"]
    return res, tdf


def run_part2_collisions(
    bun53: dict[str, Any], px: dict[str, Any], mkt_map: dict[str, float],
    pools: dict[str, pd.DataFrame], tcache: dict[Any, Any],
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Part 2: Internal + Cross-Branch Same-Day Collisions & In-Hold Slot-Blocking Map."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, FULL_END, side="right")) - 1
    cb80, cs80 = calc_fee_rates(80.0)
    col_rows: list[dict[str, Any]] = []
    extra_era_rows: list[dict[str, Any]] = []

    # 2A.1 Internal L5.3 same-day collisions across POL/US/SG/PB
    l53_pool = pools["L53_ALL"]
    int_pairs = []
    br_pools_top1: dict[str, pd.DataFrame] = {}
    for br_nm in ("L53_POL", "L53_US", "L53_SG", "L53_PB"):
        br_pools_top1[br_nm] = _top1_trade_map(pools[br_nm], px, tcache, 80.0)
    l53_top1 = _top1_trade_map(l53_pool, px, tcache, 80.0)

    # Map (ent_ti, branch) -> top1 row for internal collision
    l53_by_et_br: dict[tuple[int, str], dict[str, Any]] = {}
    for br_nm, tdf in br_pools_top1.items():
        short_b = br_nm.replace("L53_", "")
        for r in tdf.to_dict("records"):
            l53_by_et_br[(int(r["ent_ti"]), short_b)] = r

    for r in l53_top1.to_dict("records"):
        et, w_br = int(r["ent_ti"]), str(r["branch"])
        for l_br in ("POL", "US", "SG", "PB"):
            if l_br == w_br:
                continue
            lr = l53_by_et_br.get((et, l_br))
            if lr is None:
                continue
            int_pairs.append({
                "ent_ti": et, "entry_date": r["entry_date"], "era": _era_tag(r["entry_date"]),
                "win_br": f"L53_{w_br}", "lose_br": f"L53_{l_br}",
                "same_code": str(r["code6"]) == str(lr["code6"]),
                "win_ret": float(r["ret"]), "lose_ret": float(lr["ret"]),
            })
    col_rows.extend(_agg_collision_pairs(pd.DataFrame(int_pairs), "2A_INTERNAL_SAME_DAY"))
    # Internal priority counterfactuals on L5.3
    df_c, b52 = bun53["df"], bun53["b52"]
    sc53h = bun53["sc53_pol_hyb"]
    prio_cfgs = [
        ("PRIO_BASE_POL_FIRST", b52["tr"]),
        ("PRIO_SCORE_ONLY", np.ones_like(b52["tr"])),
        ("PRIO_SG_GT_POL", np.where(b52["br"] == "SG", 4, b52["tr"])),
        ("PRIO_PB_GT_SG", np.where(b52["br"] == "PB", 2, b52["tr"])),
        ("PRIO_US_GT_POL", np.where(b52["br"] == "US", 4, b52["tr"])),
    ]
    for p_nm, tr_alt in prio_cfgs:
        raw_p = bld.scores_to_l53_cands(df_c, px, mkt_map, sc53h, b52["br"], b52["hd"], tr_alt, b52["tie"], b52["veto"], FULL_END)
        pool_p = prep_cands_pool(raw_p, px, FULL_END)
        r_p, _, _ = eval_pool_across_eras(pool_p, px, tcache, p_nm, "2A_PRIO_COUNTERFACTUAL")
        extra_era_rows.extend(r_p)

    # 2A.2 Cross-branch pairwise same-day collisions + AWH_13_20T swap audit
    cand_top1: dict[str, pd.DataFrame] = {**br_pools_top1, "L53_ALL": l53_top1}
    for nm in ("L6_POL_PURE", "T2_V2_DD6R5", "F4_LOW_BASE_ZT_STRICT", "L6_INST", "L6_YOUZI", "AWH_13_20T"):
        cand_top1[nm] = _top1_trade_map(pools[nm], px, tcache, 80.0)

    cross_pairs: list[dict[str, Any]] = []
    # L53_ALL vs the 5 external candidates + pairwise among the 5 external candidates
    ext_names = ["L6_POL_PURE", "T2_V2_DD6R5", "F4_LOW_BASE_ZT_STRICT", "L6_INST", "L6_YOUZI"]
    pair_list = [("L53_ALL", b) for b in ext_names] + [(a, b) for i, a in enumerate(ext_names) for b in ext_names[i + 1 :]]
    # Also L53 sub-branches vs external candidates
    pair_list += [(sb, b) for sb in ("L53_POL", "L53_SG", "L53_PB", "L53_US") for b in ext_names]
    for a_nm, b_nm in pair_list:
        da, db = cand_top1[a_nm], cand_top1[b_nm]
        if da.empty or db.empty:
            continue
        mg = da.merge(db, on="ent_ti", suffixes=("_a", "_b"))
        for r in mg.itertuples(index=False):
            cross_pairs.append({
                "win_br": a_nm, "lose_br": b_nm, "era": _era_tag(str(r.entry_date_a)),
                "same_code": str(r.code6_a) == str(r.code6_b),
                "win_ret": float(r.ret_a), "lose_ret": float(r.ret_b),
            })
    col_rows.extend(_agg_collision_pairs(pd.DataFrame(cross_pairs), "2A_CROSS_SAME_DAY"))

    # AWH_13_20T vs L53_ALL exact swap diagnostics
    mg_awh = cand_top1["AWH_13_20T"].merge(cand_top1["L53_ALL"], on="ent_ti", suffixes=("_awh", "_l53"))
    swaps = mg_awh[mg_awh["code6_awh"] != mg_awh["code6_l53"]].copy()
    awh_swap_diag: list[dict[str, Any]] = []
    if not swaps.empty:
        swaps["era"] = swaps["entry_date_l53"].map(_era_tag)
        for era_nm, sub in [("FULL", swaps), ("DEV25", swaps[swaps["era"] == "DEV25"]), ("OOS26", swaps[swaps["era"] == "OOS26"])]:
            if sub.empty:
                continue
            dr = (sub["ret_awh"] - sub["ret_l53"]).to_numpy(np.float64) * 100.0
            awh_swap_diag.append({
                "era": era_nm, "n_swaps": int(len(sub)),
                "awh_mean_pct": round(float(sub["ret_awh"].mean() * 100.0), 2),
                "l53_mean_pct": round(float(sub["ret_l53"].mean() * 100.0), 2),
                "delta_mean_pp": round(float(np.mean(dr)), 2),
                "swap_win_pct": round(float((dr > 0).mean() * 100.0), 1),
            })
    # 2B.1 In-Hold Slot-Blocking inside L5.3 Act_1S
    l53_by_et = {int(r["ent_ti"]): r for r in l53_top1.to_dict("records")}
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    ao, ac_ff, ht, sell_o = px["ao"], px["ac_ff"], px["ht"], px["sellable_open"]
    exec_ets: list[int] = []
    blocked_recs: list[dict[str, Any]] = []
    t = i0_full
    while t < i1_cut:
        if CUTOFF_924_LO <= str(dates[t]) <= CUTOFF_924_HI:
            t += 1
            continue
        cur = l53_by_et.get(t)
        if cur is None:
            t += 1
            continue
        exec_ets.append(t)
        b_ex = int(cur["ex_t"])
        b_j, b_ent, b_ret = int(cur["j"]), int(cur["ent_ti"]), float(cur["ret"])
        px_in_b = float(ao[b_ent, b_j])
        # Scan any L5.3 Top1 signals arriving while incumbent holds: b_ent < nt <= b_ex
        for nt in range(b_ent + 1, min(b_ex + 1, i1_cut)):
            if CUTOFF_924_LO <= str(dates[nt]) <= CUTOFF_924_HI:
                continue
            nxt = l53_by_et.get(nt)
            if nxt is None:
                continue
            c_prev = float(ac_ff[nt - 1, b_j]) if np.isfinite(ac_ff[nt - 1, b_j]) else px_in_b
            unreal_r = c_prev / px_in_b - 1.0
            can_sell_open = bool(ht[nt, b_j] and sell_o[nt, b_j] and np.isfinite(ao[nt, b_j]) and ao[nt, b_j] > 0)
            if can_sell_open:
                r_early = (float(ao[nt, b_j]) * (1.0 - cs80)) / (px_in_b * (1.0 + cb80)) - 1.0
                rem_r = (1.0 + b_ret) / max(1.0 + r_early, 1e-6) - 1.0
            else:
                rem_r = np.nan
            blocked_recs.append({
                "ent_ti": nt, "entry_date": str(nxt["entry_date"]), "era": _era_tag(str(nxt["entry_date"])),
                "win_br": f"HOLD_{cur['branch']}", "lose_br": f"NEW_{nxt['branch']}",
                "blocker_code": str(cur["code6"]), "blocked_code": str(nxt["code6"]),
                "blocker_age": int(nt - b_ent + 1), "blocker_unreal_pct": round(unreal_r * 100.0, 2),
                "new_score": float(nxt["score"]), "can_sell_open": can_sell_open,
                "win_ret": float(rem_r) if np.isfinite(rem_r) else float(b_ret),
                "lose_ret": float(nxt["ret"]),
                "same_code": str(cur["code6"]) == str(nxt["code6"]),
                "is_bull20": float(nxt["ret"]) >= 0.20,
            })
        t = b_ex + 1

    blk_df = pd.DataFrame(blocked_recs)
    if not blk_df.empty:
        blk_valid = blk_df[blk_df["can_sell_open"]].copy()
        for r in _agg_collision_pairs(blk_valid, "2B_L53_INHOLD_BY_BRANCH"):
            m_b = (blk_valid["win_br"] == r["Winner"]) & (blk_valid["lose_br"] == r["Loser_Or_Target"]) & blk_valid["is_bull20"]
            if r["Era"] != "FULL":
                m_b = m_b & (blk_valid["era"] == r["Era"])
            r["extra_note"] = f"bull20_n={int(m_b.sum())}"
            col_rows.append(r)
        # Aggregate overall & by unrealized PnL bucket & age bucket
        blk_valid["win_br_all"] = "HOLD_ANY"
        blk_valid["lose_br_all"] = "NEW_ANY"
        for tag_col, bins_fn in [
            ("ALL", lambda d: pd.Series(["HOLD_ANY"] * len(d), index=d.index)),
            ("UNREAL_PNL", lambda d: pd.cut(d["blocker_unreal_pct"], [-1e9, -3.0, 0.0, 8.0, 1e9], labels=["PNL<-3%", "-3%..0%", "0%..+8%", ">=+8%"]).astype(str)),
            ("HOLD_AGE", lambda d: pd.cut(d["blocker_age"], [0, 3, 7, 100], labels=["AGE_1_3d", "AGE_4_7d", "AGE_8plus"]).astype(str)),
        ]:
            tmp = blk_valid.copy()
            tmp["win_br"] = bins_fn(tmp)
            tmp["lose_br"] = "NEW_L53"
            col_rows.extend(_agg_collision_pairs(tmp, f"2B_INHOLD_{tag_col}"))


    # 2B.2 Conditional Mid-Hold Switch Simulations inside L5.3 Act_1S
    cond_specs = [
        ("COND_BASE_NO_SW", lambda pos, cr, age, nxt: False, None),
        ("COND_SGPB_TO_POL_ALL", lambda pos, cr, age, nxt: (pos["br"] in ("SG", "PB")) and (nxt["branch"] == "POL"), None),
        ("COND_SGPB_TO_POL_PNL_LE0", lambda pos, cr, age, nxt: (pos["br"] in ("SG", "PB")) and (nxt["branch"] == "POL") and (cr <= 0.0), None),
        ("COND_ANY_LOSS3_AGE3_TO_ANY", lambda pos, cr, age, nxt: (age >= 3) and (cr <= -0.03), None),
        ("COND_ANY_LOSS5_TO_POL", lambda pos, cr, age, nxt: (cr <= -0.05) and (nxt["branch"] == "POL"), None),
        ("COND_PB15_YIELD_AFTER10", lambda pos, cr, age, nxt: (pos["br"] == "PB") and (age >= 10), 15),
    ]
    cond_rows: list[dict[str, Any]] = []
    i0_o26 = int(np.searchsorted(dates, OOS_LO, side="left"))
    for nm, fn, pb_hb in cond_specs:
        r_f, _ = _sim_l53_cond_switch(l53_by_et, px, i0_full, i1_cut, fn, 80.0, pb_hb)
        r_o, _ = _sim_l53_cond_switch(l53_by_et, px, i0_o26, i1_cut, fn, 80.0, pb_hb)
        cond_rows.append({
            "Spec": nm, "n_switches": r_f["n_switches"],
            "DEV25_1S80": r_f["DEV25"], "OOS26_1S80_fresh": r_o["2026_OOS"],
            "OOS26_1S80_cont": r_f["2026_OOS"], "26H2_exJul_1S80": r_o["26H2_exJul"],
            "FULL_1S80": r_f["FULL"],
        })

    # 2B.3 External Candidates vs L5.3 Act_1S (idle coverage, NoYield vs NextDayYield)
    held_1s_ets: set[int] = set()
    t = i0_full
    while t < i1_cut:
        cur = l53_by_et.get(t)
        if cur is None:
            t += 1
            continue
        ex_t = int(cur["ex_t"])
        for dt in range(t, min(ex_t, i1_cut) + 1):
            held_1s_ets.add(dt)
        t = ex_t + 1
    l53_pool_map = {int(r["ent_ti"]): (int(r["sig_ti"]), int(r["j"]), int(r["hold_d"]), str(r["exit_mode"])) for r in l53_top1.to_dict("records")}
    cand_block_rows: list[dict[str, Any]] = []
    for c_nm in ("L6_POL_PURE", "T2_V2_DD6R5", "F4_LOW_BASE_ZT_STRICT", "L6_INST", "L6_YOUZI"):
        ct1 = cand_top1[c_nm]
        if ct1.empty:
            continue
        in_idle = ~ct1["ent_ti"].isin(held_1s_ets)
        idle_sub = ct1[in_idle]
        busy_sub = ct1[~in_idle]
        fill_map = {int(r["ent_ti"]): (int(r["sig_ti"]), int(r["j"]), int(r["hold_d"]), str(r["exit_mode"]))
                    for r in ct1.to_dict("records") if int(r["ent_ti"]) not in l53_pool_map}
        for yld in (False, True):
            dr_f, hf_f, df_f, st_f = ev._sim_1s_l53_filler(px, l53_pool_map, fill_map, i0_full, i1_cut, 80.0, yld, tcache)
            dr_o, hf_o, df_o, st_o = ev._sim_1s_l53_filler(px, l53_pool_map, fill_map, i0_o26, i1_cut, 80.0, yld, tcache)
            m_dev = w1lib.slice_metrics_full(dates[i0_full : i1_cut + 1], dr_f, c300_full := px["c300_c"][i0_full : i1_cut + 1], df_f, DEV_LO, DEV_HI, True)
            m_fu = w1lib.slice_metrics_full(dates[i0_full : i1_cut + 1], dr_f, c300_full, df_f, IS_LO, FULL_END, True)
            m_o26 = w1lib.slice_metrics_full(dates[i0_o26 : i1_cut + 1], dr_o, px["c300_c"][i0_o26 : i1_cut + 1], df_o, OOS_LO, FULL_END, True)
            m_h2 = w1lib.slice_metrics_full(dates[i0_o26 : i1_cut + 1], dr_o, px["c300_c"][i0_o26 : i1_cut + 1], df_o, EXJUL_LO, FULL_END, True)
            cand_block_rows.append({
                "Candidate": c_nm, "Yield_To_L53": yld,
                "Cand_Total_N": int(len(ct1)), "Cand_On_L53_Idle_N": int(len(idle_sub)),
                "Cand_Blocked_By_L53_N": int(len(busy_sub)),
                "Idle_Cand_Mean_Pct": round(float(idle_sub["ret"].mean() * 100.0), 2) if len(idle_sub) else 0.0,
                "Busy_Cand_Mean_Pct": round(float(busy_sub["ret"].mean() * 100.0), 2) if len(busy_sub) else 0.0,
                "Fill_Executed_N": st_f["n_fill"], "L53_Missed_N": st_f["n_l53_missed"], "Yields_Triggered": st_f["n_yields"],
                "DEV25_1S80": m_dev["mult"], "OOS26_1S80": m_o26["mult"], "26H2_exJul_1S80": m_h2["mult"], "FULL_1S80": m_fu["mult"],
            })

    top_missed = []
    if not blk_df.empty:
        top_missed = blk_df.sort_values("lose_ret", ascending=False).head(20).to_dict("records")
    return pd.DataFrame(col_rows), {
        "awh_swaps": awh_swap_diag, "cond_switch_sims": cond_rows,
        "cand_vs_l53_1s": cand_block_rows, "top_missed_bulls": top_missed,
        "l53_total_top1": int(len(l53_top1)), "l53_1s_executed": len(exec_ets), "l53_1s_blocked": int(len(blk_df)),
    }, extra_era_rows


def main() -> None:
    t0 = time.time()
    RD068_DIR.mkdir(parents=True, exist_ok=True)
    px = ref._get_px(FULL_END)
    mkt_map = bld.load_mkt_amt_map(FULL_END)
    tcache: dict[Any, Any] = {}

    print("[W2B 1/5] Loading L6_POL_PURE & L6_INST (single 7M load)...", flush=True)
    l6_pol_df, l6_inst_df, p_trunc = load_l6_pol_and_inst(px, mkt_map)
    yz_specs = bld.build_rd067_youzi_specs(FULL_END)
    l6_youzi_df = yz_specs["L6_YOUZI_PBCORE_13_20T_FT5"].copy()
    l6_youzi_df["branch"] = "L6_YOUZI"

    print("[W2B 2/5] Loading unified mother panel & verifying 2024-12-31 zero drift...", flush=True)
    df_all, _ = bld.load_mother_panel_full(FULL_END)
    for c in df_all.columns:
        assert c not in w0m.TABLE2_FORBIDDEN_7, f"Table2 leak: {c}"
        assert not any(sub in c.lower() for sub in w0m.FIN_FORBIDDEN_SUBS), f"Fin/Val leak: {c}"
    assert int(df_all["code6"].astype(str).map(w0m._is_bj).sum()) == 0, "BJ stock leak"
    bun53 = w0m.compute_l53_bundle(df_all, px, FULL_END)
    bun_tr = w0m.compute_l53_bundle(df_all, px, IS_HI)
    m24 = bun53["df"]["date"].astype(str).str[:10].to_numpy() <= IS_HI
    d53h = float(np.max(np.abs(np.where(bun53["sc53_pol_hyb"][m24] > -1e8, bun53["sc53_pol_hyb"][m24], 0.0) - np.where(bun_tr["sc53_pol_hyb"] > -1e8, bun_tr["sc53_pol_hyb"], 0.0))))
    assert d53h == 0.0 and np.array_equal(bun53["b52"]["br"][m24], bun_tr["b52"]["br"]), f"L5.3 trunc24 drift: {d53h}"
    del bun_tr
    gc.collect()

    print("[W2B 3/5] Building T2_V2_DD6R5, F4_LOW_BASE_ZT_STRICT, AWH_13_20T & macro table...", flush=True)
    macro_df = build_daily_macro_table(df_all, px, mkt_map)
    t2_v2_df = build_t2_v2_spec(df_all, mkt_map)
    f4_df = bld.build_l50_fillers_specs(df_all, px, mkt_map, FULL_END)["F4_LOW_BASE_ZT_STRICT"].copy()
    f4_df["branch"] = "F4_LOW_BASE_ZT_STRICT"
    awh_df = bld.build_rd064_awh_l53_specs(bun53, px, mkt_map, FULL_END)["RD064_AWH_RE_W8_13_20T_ALL"].copy()
    del df_all
    gc.collect()

    print("[W2B 4/5] Running Part 1: Era x Turnover, Track Guard Plateau, Macro & 2026-07 Forensics...", flush=True)
    part1_df, part1_diag, _ = run_part1_switches(bun53, px, mkt_map, macro_df, tcache)

    print("[W2B 5/5] Running Part 2: Full-Branch Collision & Slot-Squeeze Map...", flush=True)
    df_c, b52 = bun53["df"], bun53["b52"]
    sc53h = bun53["sc53_pol_hyb"]
    pools = {
        "L53_ALL": prep_cands_pool(_cands_from_bun(df_c, b52, sc53h, mkt_map, None), px, FULL_END),
        "L53_POL": prep_cands_pool(_cands_from_bun(df_c, b52, sc53h, mkt_map, "POL"), px, FULL_END),
        "L53_US": prep_cands_pool(_cands_from_bun(df_c, b52, sc53h, mkt_map, "US"), px, FULL_END),
        "L53_SG": prep_cands_pool(_cands_from_bun(df_c, b52, sc53h, mkt_map, "SG"), px, FULL_END),
        "L53_PB": prep_cands_pool(_cands_from_bun(df_c, b52, sc53h, mkt_map, "PB"), px, FULL_END),
        "L6_POL_PURE": prep_cands_pool(l6_pol_df, px, FULL_END),
        "T2_V2_DD6R5": prep_cands_pool(t2_v2_df, px, FULL_END),
        "F4_LOW_BASE_ZT_STRICT": prep_cands_pool(f4_df, px, FULL_END),
        "L6_INST": prep_cands_pool(l6_inst_df, px, FULL_END),
        "L6_YOUZI": prep_cands_pool(l6_youzi_df, px, FULL_END),
        "AWH_13_20T": prep_cands_pool(awh_df, px, FULL_END),
    }
    col_df, part2_diag, extra_era_rows = run_part2_collisions(bun53, px, mkt_map, pools, tcache)
    if extra_era_rows:
        part1_df = pd.concat([part1_df, pd.DataFrame(extra_era_rows)], ignore_index=True)

    part1_df.to_csv(RD068_DIR / "w2b_era_turnover_matrix.csv", index=False, encoding="utf-8-sig")
    col_df.to_csv(RD068_DIR / "w2b_branch_collision_map.csv", index=False, encoding="utf-8-sig")
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    summary = {
        "trunc24": {"l53_diff": d53h, **p_trunc},
        "pool_counts": {k: int(len(v.drop_duplicates("ent_ti"))) for k, v in pools.items()},
        "part1_diag": part1_diag,
        "part2_diag": part2_diag,
        "peak_rss_mb": rss_mb,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (RD068_DIR / "w2b_forensics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[W2B DONE] matrix={len(part1_df)} col={len(col_df)} rss={rss_mb}MB elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Core causal PIT pool builder, disjoint factor ranker, and dual-species portfolio simulator
for InstBeta V4 S3 Frontier Challenger (`a2_s3_frontier_challenger`).

Strict rules:
- Zero akshare, zero yfinance, SQLite ?mode=ro, close / qfq_factor, OMP_NUM_THREADS=1.
- Peak RSS strictly < 1.8 GB across both pool worker and simulation processes.
- Parity-verified (< 1e-12 nav diff) against w567a_core.simulate_s3_portfolio.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True

CHALLENGER_DIR = Path(__file__).resolve().parent
S3_DIR = CHALLENGER_DIR.parent
REFINERY_DIR = S3_DIR.parent
W1_DIR = S3_DIR / "w1_s3_base_and_gatekeeper"
W567A_DIR = S3_DIR / "w567a_entry_exit_macro_grid"
W2A_DIR = S3_DIR / "w2a_600_fundamental_chip_factors" / "_cache" / "w2a_top60_factors"
W2B_DIR = S3_DIR / "w2b_600_global_heat_macro_factors" / "_cache" / "w2b_top60_factors"
PM_CONS_PATH = REFINERY_DIR.parent / "inst_beta_v3_pm_reflection_20261127" / "top50_pm_quarterly_consensus_2016_2026.parquet"
PANEL_PATH = W1_DIR / "s3_base_panel_2016_2026_pit.parquet"

for _p in (str(W1_DIR), str(W567A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w567a_core as wc  # noqa: E402
from s3_exit_engine_v4 import (  # noqa: E402
    E6Config,
    S3PanelStore,
    _calc_leg_ret,
    _find_next_bar,
)
from s3_pit_hygiene import assert_no_forbidden_imports, assert_rss_budget  # noqa: E402

assert_no_forbidden_imports()

KS_HYGIENE_4 = {"KS_00_IS_ST_PIT", "KS_00_AUDIT_NON_STD", "KS_00_PREANN_NR_TEXT", "KS_11"}

# Strictly disjoint FULL_10Y steel factor candidate pools
GROWTH_FACTOR_COLS = [
    "a1_pre_anti_decel_health",        # A1: preannounce anti-decel / inflection health
    "a1_w8_tri_inflection_cont",       # A1: 5-pillar tri-inflection continuous
    "a7_a1a6_gm_turn_x_peg1",          # A7(A1xA6): GM QoQ turn x G1 PEG value
    "a6_g2_minus_ps_spread",           # A6: G2 order-growth minus PS spread
    "a3_pm_anti_crowd_decay",          # A3: Top50 PM early vs crowded >=12 selling
    "a3_shield_cont_crack_deduction",  # A3: Continuous quality minus crack deduction
    "a7_a1a3_pm_conv_x_ocf",           # A7(A1xA3): Top50 PM conviction x OCF
    "b1_glb_33_corr60_us_cn",          # B1: US-CN SW1 60d rolling coupling
    "b5_m67_wp_pct3y_x_bkt_rs",        # B5: Waterpool 3Y pct x 7-bucket RS
    "b5_m53_cx_bull_x_amt_sweet_x_r60",# B5: ChiNext bull x amt sweet x 250d breakout
    "b7_s69_nl10y_x_r90_lowvol",       # B7: NL 10Y bell x 90d low-vol leader
    "a4_sw3_rev_share",                # A4: SW3 niche revenue dominance
]

BALLAST_FACTOR_COLS = [
    "a4_sfcf40_all_weather_ballast",   # A4: Wave 13A all-weather supply/FCF ballast
    "a4_low_vol_fcf_ev",               # A4: Low-vol FCF/EV compounder
    "a4_div_clean_non_cyc_peak",       # A4: Clean dividend excluding margin/sales trap
    "a4_sw2_rev_share",                # A4: SW2 industry revenue dominance share
    "a6_ev_gp_order_adj",              # A6: GP/EV adjusted by contract liability inflow
    "a6_pre_imp_ep",                   # A6: G1 preannounce implied E/P yield
    "b5_m74_rd029_s2_x_bkt_rs",        # B5: rd029 4Gate dynamic weight x 7-bucket RS
    "b5_m51_amt_bell_continuous_x_trend", # B5: Continuous market amt bell x trend
    "b7_s18_bell_trn_sw2_orth",        # B7: SW2-orthogonalized turn60 sweet bell
    "b7_s70_nl10y_x_is_quad_bell",     # B7: NL 10Y + IS quad-bell fusion
    "b6_s33_lockup_trend_vs_crowd",    # B6: Net chip lockup vs high-pos blowoff risk
    "b6_s08_fh_cnt_sweet_bell",        # B6: All-fund holder sweet bell (~5-18 funds)
    "a3_nw44_wave2_cont_soft",         # A3: Continuous Wave-2 clearing x conviction
]

ALL_CURATED_FACTORS = GROWTH_FACTOR_COLS + BALLAST_FACTOR_COLS


@dataclass
class DualSpeciesPolicy:
    config_id: str
    e6_cfg: E6Config | None = None
    entry_mode: str = "OPEN_SWEET"
    sweet_lo: float = -0.02
    sweet_hi_10cm: float = 0.02
    sweet_hi_20cm: float = 0.04
    max_g_slots: int = 3
    max_b_slots: int = 2
    g_slot_alloc: float = 0.20
    b_slot_alloc: float = 0.20
    max_sw2_cap: int = 1
    max_super_cap: int = 0
    g_ks_mode: str = "HYGIENE_4"  # NONE, HYGIENE_4, FULL_PIT
    b_ks_mode: str = "HYGIENE_4"
    g_entry_weight_vec: np.ndarray | None = None
    b_entry_weight_vec: np.ndarray | None = None
    sleeve_tiebreak: str = "INTERLEAVE_G_FIRST"  # INTERLEAVE_G_FIRST, INTERLEAVE_B_FIRST, SCORE_DESC
    swap_mode: str = "NONE"
    swap_barrier_pts: float = 30.0
    swap_lock_gain: float = 0.25


def _compute_causal_pm_wave2(codes_arr: np.ndarray, dates_ev: np.ndarray, cutoff_date: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal Wave-12A S3NW_23 state per (day, stock) from pit_avail_date <= T."""
    pm = pd.read_parquet(
        PM_CONS_PATH,
        columns=["pool_type", "year", "q_num", "pit_avail_date", "stock_code", "n_top_pm_hold", "avg_nav_weight"],
    )
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["pit_s"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        pm = pm[pm["pit_s"] <= cutoff_date].copy()
    pm["c6"] = pm["stock_code"].astype(str).str.zfill(6)
    pm["q_seq"] = pm["year"].astype(np.int32) * 4 + pm["q_num"].astype(np.int32)
    pm = pm.sort_values(["c6", "pit_s", "q_seq"]).reset_index(drop=True)

    # Track sequential causal quarters per code6 using monotonic q_seq (year*4 + quarter)
    code_to_ci = {str(c): i for i, c in enumerate(codes_arr)}
    T_len = len(dates_ev)
    N_len = len(codes_arr)
    dates_s = np.array([str(d)[:10] for d in dates_ev])

    pm_pk12 = np.zeros((T_len, N_len), dtype=np.float32)
    pm_drop = np.zeros((T_len, N_len), dtype=np.float32)
    avg_wt_qoq = np.zeros((T_len, N_len), dtype=np.float32)

    for c6, g in pm.groupby("c6", sort=False):
        ci = code_to_ci.get(str(c6), -1)
        if ci < 0:
            continue
        p_dates = g["pit_s"].to_numpy()
        cnts = g["n_top_pm_hold"].fillna(0.0).to_numpy(dtype=np.float32)
        avgs = g["avg_nav_weight"].fillna(0.0).to_numpy(dtype=np.float32)
        qseqs = g["q_seq"].to_numpy(dtype=np.int32)
        # Forward-fill each filing strictly on [pit_avail_date, next_pit_avail_date)
        idx_starts = np.searchsorted(dates_s, p_dates, side="left")
        hist_cnts: list[tuple[int, float]] = []
        for k in range(len(p_dates)):
            s_di = int(idx_starts[k])
            if s_di >= T_len:
                break
            e_di = int(idx_starts[k + 1]) if (k + 1 < len(p_dates)) else T_len
            e_di = min(e_di, T_len)
            qn = int(qseqs[k])
            hist_cnts.append((qn, float(cnts[k])))
            if e_di <= s_di:
                continue
            # Peak over strictly trailing 12 quarters (q_seq >= qn - 11)
            pk = max(v for qq, v in hist_cnts if qq >= qn - 11)
            cur_c = float(cnts[k])
            drp = max(0.0, (pk - cur_c) / pk) if pk >= 1.0 else 0.0
            if k > 0 and (qn - int(qseqs[k - 1]) == 1):
                qoq = float(avgs[k] - avgs[k - 1])
            elif k > 0 and (qn - int(qseqs[k - 1]) <= 4):
                qoq = float(avgs[k])
            else:
                qoq = 0.0
            pm_pk12[s_di:e_di, ci] = pk
            pm_drop[s_di:e_di, ci] = drp
            avg_wt_qoq[s_di:e_di, ci] = np.clip(qoq, -5.0, 5.0)
    del pm
    gc.collect()
    return pm_pk12, pm_drop, avg_wt_qoq


def build_a2_pool_and_cache(cache_dir: Path, cutoff_date: str | None = None) -> dict[str, Any]:
    """Build causal S3 base pool + KS flags + extra physical cols + 20 disjoint IS steel factor ranks."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig, apr_exit_set, meta = wc.build_base_pool_and_ks(cutoff_date=cutoff_date)
    sig = sig.rename(columns={"score": "score_w567a"})
    sig["ks_hygiene_4"] = sig["ks_hard_rules"].apply(
        lambda s: any(r in KS_HYGIENE_4 for r in str(s).split(",") if r)
    )
    sig = sig.sort_values(["date", "ticker"]).reset_index(drop=True)

    # Stream extra physical attributes from base panel matching identical pool mask
    extra_cols = [
        "date", "ticker", "code6", "float_mv_yi", "dd_from_high_120d", "dist_high_250d", "vol_60d", "adj_close",
        "is_liq_2yi", "is_non_st", "is_listed_60d", "has_trade", "is_s3_trend_pool", "is_bull_align_20_60_120",
    ]
    pf = pq.ParquetFile(PANEL_PATH)
    parts: list[pd.DataFrame] = []
    # Track 500d rolling high per code6 strictly <= T across all rows
    with open(W2A_DIR / "_meta.json", "r") as f:
        m2a = json.load(f)
    dates_ev = np.array([str(x)[:10] for x in m2a["dates_ev"]])
    if cutoff_date:
        dates_ev = dates_ev[dates_ev <= cutoff_date]
    codes_arr = np.array(m2a["codes"]).astype(str)
    date_to_di = {s: i for i, s in enumerate(dates_ev)}
    code_to_ci = {c: i for i, c in enumerate(codes_arr)}

    T_len = len(dates_ev)
    N_len = len(codes_arr)
    ac_mat = np.full((T_len, N_len), np.nan, dtype=np.float32)

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=extra_cols).to_pandas()
        if cutoff_date:
            df = df[df["date"] <= cutoff_date]
        if df.empty:
            del df
            continue
        di_a = df["date"].map(date_to_di).fillna(-1).to_numpy(dtype=np.int32)
        ci_a = df["code6"].astype(str).map(code_to_ci).fillna(-1).to_numpy(dtype=np.int32)
        ok = (di_a >= 0) & (ci_a >= 0)
        if ok.any():
            ac_mat[di_a[ok], ci_a[ok]] = df["adj_close"].to_numpy(dtype=np.float32)[ok]

        m_pool = (
            df["is_liq_2yi"].astype(bool)
            & df["is_non_st"].astype(bool)
            & df["is_listed_60d"].astype(bool)
            & df["has_trade"].astype(bool)
            & df["is_s3_trend_pool"].astype(bool)
            & df["is_bull_align_20_60_120"].astype(bool)
        )
        if m_pool.any():
            parts.append(df.loc[m_pool, ["date", "ticker", "code6", "float_mv_yi", "dd_from_high_120d", "dist_high_250d", "vol_60d"]].copy())
        del df
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    ex_df = pd.concat(parts, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    del parts
    gc.collect()
    assert len(ex_df) == len(sig), f"Row mismatch: {len(ex_df)} vs {len(sig)}"
    assert (ex_df["date"].values == sig["date"].values).all() and (ex_df["ticker"].values == sig["ticker"].values).all()

    sig["code6"] = ex_df["code6"].astype(str).values
    sig["float_mv_yi"] = ex_df["float_mv_yi"].to_numpy(dtype=np.float32)
    sig["dd_from_high_120d"] = ex_df["dd_from_high_120d"].to_numpy(dtype=np.float32)
    sig["dist_high_250d"] = ex_df["dist_high_250d"].to_numpy(dtype=np.float32)
    sig["vol_60d"] = ex_df["vol_60d"].to_numpy(dtype=np.float32)
    del ex_df
    gc.collect()

    # Compute causal 2Y drawdown from 500-day backward rolling peak
    ac_s = pd.DataFrame(ac_mat)
    hi500 = ac_s.rolling(500, min_periods=60).max().to_numpy(dtype=np.float32)
    # 500d drawdown at current T (causal) & 60d minimum trough proxy for Wave2 reset
    dd2y_now_mat = np.where(hi500 > 0, np.clip(1.0 - ac_mat / np.maximum(hi500, 1e-6), 0.0, 0.99), 0.0).astype(np.float32)
    # Trailing 120d max drawdown from 500d rolling peak (captures recent reset before MA20>MA60 recovery)
    dd2y_120max_mat = pd.DataFrame(dd2y_now_mat).rolling(120, min_periods=20).max().to_numpy(dtype=np.float32)
    del ac_mat, ac_s, hi500
    gc.collect()

    sig_di = sig["date"].map(date_to_di).to_numpy(dtype=np.int32)
    sig_ci = sig["code6"].map(code_to_ci).to_numpy(dtype=np.int32)
    assert (sig_di >= 0).all() and (sig_ci >= 0).all()

    sig["dd_2y_now"] = dd2y_now_mat[sig_di, sig_ci]
    sig["dd_2y_recent"] = dd2y_120max_mat[sig_di, sig_ci]
    del dd2y_now_mat, dd2y_120max_mat
    gc.collect()

    # Causal S3NW_23 Wave-2 PM clearing state
    pm_pk12, pm_drop, avg_wt_qoq = _compute_causal_pm_wave2(codes_arr, dates_ev, cutoff_date)
    sig["pm_pk12_cnt"] = pm_pk12[sig_di, sig_ci]
    sig["pm_drop_pk"] = pm_drop[sig_di, sig_ci]
    sig["pm_avg_wt_qoq"] = avg_wt_qoq[sig_di, sig_ci]
    del pm_pk12, pm_drop, avg_wt_qoq
    gc.collect()

    # Extract 20 curated disjoint factors strictly via mmap -> date-wise pct rank (no cross-date leak)
    g_dt = sig.groupby("date", sort=False)
    for fname in ALL_CURATED_FACTORS:
        fpath = (W2A_DIR / f"{fname}.npy") if fname.startswith("a") else (W2B_DIR / f"{fname}.npy")
        arr = np.load(fpath, mmap_mode="r")
        raw = np.array(arr[sig_di, sig_ci], dtype=np.float32)
        del arr
        s_tmp = pd.Series(raw, index=sig.index)
        rk = s_tmp.groupby(sig["date"], sort=False).rank(pct=True, na_option="keep").fillna(0.5).to_numpy(dtype=np.float32)
        sig[f"rk_{fname}"] = rk
        del raw, s_tmp, rk

    # Precompute date-wise physical ranks for tilts (100% causal per-date)
    sig["rk_amt20_yi"] = g_dt["amt20_yi"].rank(pct=True, na_option="keep").fillna(0.5).to_numpy(dtype=np.float32)
    sig["rk_fmv_yi"] = g_dt["float_mv_yi"].rank(pct=True, na_option="keep").fillna(0.5).to_numpy(dtype=np.float32)
    sig["rk_dh250"] = g_dt["dist_high_250d"].rank(pct=True, na_option="keep").fillna(0.5).to_numpy(dtype=np.float32)
    s_nw23 = np.where((sig["pm_pk12_cnt"] >= 6.0) & (sig["pm_drop_pk"] >= 0.50), sig["pm_avg_wt_qoq"], np.nan)
    sig["rk_s3nw23"] = pd.Series(s_nw23, index=sig.index).groupby(sig["date"], sort=False).rank(pct=True, na_option="keep").fillna(0.5).to_numpy(dtype=np.float32)
    del g_dt, s_nw23
    gc.collect()

    # Keep lean output columns
    keep_cols = [
        "date", "ticker", "code6", "sw1_name", "sw2_name", "score_w567a",
        "ks_hard_full", "ks_hard_fund", "ks_hygiene_4",
        "amt20_yi", "float_mv_yi", "top50_pm_cnt", "is_fresh_face_pit",
        "dd_from_high_120d", "dist_high_250d", "vol_60d", "dd_2y_now", "dd_2y_recent",
        "pm_pk12_cnt", "pm_drop_pk", "pm_avg_wt_qoq",
        "rk_amt20_yi", "rk_fmv_yi", "rk_dh250", "rk_s3nw23",
    ] + [f"rk_{c}" for c in ALL_CURATED_FACTORS]

    sig = sig[keep_cols].copy()
    sig.to_parquet(cache_dir / "a2_pool_cache.parquet", index=False)
    with open(cache_dir / "a2_apr_exit_set.pkl", "wb") as f:
        pickle.dump(apr_exit_set, f)

    meta["cutoff_date"] = cutoff_date or "FULL"
    meta["n_pool_rows"] = int(len(sig))
    meta["pool_worker_peak_rss_mb"] = round(assert_rss_budget(tag="a2_pool_worker"), 1)
    (cache_dir / "a2_pool_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_by_day_from_scores(
    sig_df: pd.DataFrame,
    store: S3PanelStore,
    score_arr: np.ndarray,
    ks_mode: str = "HYGIENE_4",
    row_mask: np.ndarray | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Build compact per-day ranked candidate tuples matching w567a_core tie-breaking."""
    m = np.ones(len(sig_df), dtype=bool)
    if row_mask is not None:
        m &= row_mask
    if ks_mode == "FULL_PIT":
        m &= ~sig_df["ks_hard_full"].to_numpy(bool)
    elif ks_mode == "HYGIENE_4":
        m &= ~sig_df["ks_hygiene_4"].to_numpy(bool)
    elif ks_mode == "FUND_ONLY":
        m &= ~sig_df["ks_hard_fund"].to_numpy(bool)

    tkr_to_tid = {t: i for i, t in enumerate(store.ticker_vocab)}
    d_idx_s = sig_df.loc[m, "date"].map(store.date_to_idx)
    valid = d_idx_s.notna().to_numpy()
    d_arr = d_idx_s[valid].to_numpy(dtype=np.int32)
    t_arr = sig_df.loc[m, "ticker"].iloc[valid].map(tkr_to_tid).fillna(-1).to_numpy(dtype=np.int32)
    s_arr = np.asarray(score_arr[m], dtype=np.float64)[valid]

    ok_t = (t_arr >= 0) & np.isfinite(s_arr)
    d_arr, t_arr, s_arr = d_arr[ok_t], t_arr[ok_t], s_arr[ok_t]
    if len(d_arr) == 0:
        return {}
    order = np.lexsort((t_arr, -s_arr, d_arr))
    d_arr, t_arr, s_arr = d_arr[order], t_arr[order], s_arr[order]

    by_day: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    chg = np.flatnonzero(d_arr[1:] != d_arr[:-1]) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg, [len(d_arr)]])
    for a, b in zip(starts, ends):
        by_day[int(d_arr[a])] = (t_arr[a:b], s_arr[a:b])
    return by_day


def _check_gap(ticker: str, prev_c: float, raw_o: float, lo: float, hi10: float, hi20: float) -> bool:
    if not (prev_c > 0 and np.isfinite(raw_o)):
        return True
    gap = raw_o / prev_c - 1.0
    is20 = ticker.startswith(("30", "688")) or ticker.endswith(".BJ")
    hi = hi20 if is20 else hi10
    return lo <= gap <= hi


def simulate_dual_species_portfolio(
    store: S3PanelStore,
    g_by_day: dict[int, tuple[np.ndarray, np.ndarray]] | None,
    b_by_day: dict[int, tuple[np.ndarray, np.ndarray]] | None,
    policy: DualSpeciesPolicy,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Zero-lookahead Dual-Species S3 portfolio simulator with independent sleeve slot caps,
    asymmetric macro entry weights, unified ticker dedup, and unified SW2 <= 1 cap.
    When max_b_slots == 0 (or max_g_slots == 0), produces bit-for-bit parity with w567a_core.simulate_s3_portfolio.
    """
    cfg = policy.e6_cfg if policy.e6_cfg is not None else E6Config()
    cols = store.cols
    n_dates = store.n_dates
    max_g = max(0, int(policy.max_g_slots))
    max_b = max(0, int(policy.max_b_slots))

    d_idx_col = store.d_idx
    adj_open_c = cols["adj_open"]
    adj_close_c = cols["adj_close"]
    raw_open_c = cols["raw_open"]
    prev_close_c = cols["prev_close"]
    unbuy_c = cols["unbuyable_open"]
    unsell_c = cols["unsellable_open"]
    is_tmt_c = cols["is_tmt"]
    ma20_c = cols["ma20"]
    ma30_c = cols["ma30"]
    ma60_c = cols["ma60"]
    amt_rat_c = cols["amt_ratio_20d"]
    turn_c = cols["turn"]
    stmt_n_c = cols["stmt_notice_int"]
    pre_n_c = cols["preann_notice_int"]
    pm_av_c = cols["pm_pit_avail_int"]
    inv_sc_c = cols["inv_minus_rev_yoy"]
    gm_qoq_c = cols["gm_q_qoq"]
    pre_bad_c = cols["preann_bad_exit_flag"]
    pm_cnt_c = cols["top50_pm_cnt"]
    pm_wchg_c = cols["top50_pm_wt_chg_pp"]
    pm_nred_c = cols["top50_pm_net_reduce_cnt"]
    xq5_c = cols["xq_cnt_5d"]
    xqp_c = cols["xq_1d_p95_pit"]
    gb5_c = cols["gb_cnt_5d"]
    gbe_c = cols["gb_euph_5d"]
    irp_c = cols["indrep_30d_p95"]

    positions: list[dict[str, Any]] = []
    pending_entries: list[dict[str, Any]] = []
    all_legs: list[dict] = []
    all_diags: list[dict] = []
    parent_id_seq = 0

    def _finalize_parent(p: dict[str, Any], exit_leg: dict) -> None:
        trim_l = p["trim_leg"]
        trim_dt = trim_l["exit_date"] if trim_l is not None else ""
        trim_r = float(trim_l["ret"]) if trim_l is not None else np.nan
        p_legs = p["legs"] + [exit_leg]
        for lg in p_legs:
            lg["is_trimmed"] = int(p["trimmed"])
            lg["trim_date"] = trim_dt
            lg["trim_ret"] = trim_r
            lg["species"] = p["species"]
            all_legs.append(lg)
        sa = float(p["orig_alloc"])
        blended = sum(lg["alloc_frac"] * lg["ret"] for lg in p_legs) / sa if sa > 0 else 0.0
        all_diags.append({
            "status": "OK",
            "parent_trade_id": p["parent_trade_id"],
            "ticker": p["ticker"],
            "species": p["species"],
            "signal_date": p["signal_date"],
            "entry_date": p["entry_date"],
            "final_exit_date": exit_leg["exit_date"],
            "final_reason": exit_leg["reason"],
            "is_trimmed": int(p["trimmed"]),
            "trim_date": trim_dt,
            "trim_reason": trim_l["reason"] if trim_l else "",
            "trim_ret": trim_r,
            "blended_ret": float(blended),
            "hold_days": int(exit_leg["hold_days"]),
            "dt_defer_days": int(p["dt_defer_days"]),
            "washout_shield_days": int(p["washout_shield_days"]),
            "n_legs": len(p_legs),
        })

    def _open_position(cand: dict[str, Any], ent_row: int, ent_d_idx: int, entry_px: float, slot_alloc: float) -> dict[str, Any]:
        nonlocal parent_id_seq
        parent_id_seq += 1
        sig_row = cand["sig_row"]
        return {
            "parent_trade_id": parent_id_seq,
            "ticker": cand["ticker"],
            "sleeve": cand["sleeve"],
            "species": cand["species"],
            "s_row": cand["s_row"],
            "e_row": cand["e_row"],
            "last_row": cand["e_row"] - 1,
            "ent_row": ent_row,
            "entry_d_idx": ent_d_idx,
            "entry_date": str(store.dates_ev[ent_d_idx]),
            "entry_d_int": int(store.date_ints[ent_d_idx]),
            "signal_date": cand["signal_date"],
            "entry_px": float(entry_px),
            "orig_alloc": float(slot_alloc),
            "sw1": cand["sw1"],
            "sw2": cand["sw2"],
            "super": cand["super"],
            "score": float(cand["score"]),
            "is_tmt": bool(is_tmt_c[ent_row]),
            "entry_stmt_notice": int(stmt_n_c[sig_row]),
            "entry_pre_notice": int(pre_n_c[sig_row]),
            "entry_pm_avail": int(pm_av_c[sig_row]),
            "entry_had_inv_crack": bool(np.isfinite(inv_sc_c[sig_row]) and inv_sc_c[sig_row] > 0.20),
            "entry_had_gm_crack": bool(np.isfinite(gm_qoq_c[sig_row]) and gm_qoq_c[sig_row] < -0.02),
            "trimmed": False,
            "trim_leg": None,
            "pending_trim": False,
            "pending_trim_reason": "",
            "pending_exit_reason": "",
            "dt_defer_days": 0,
            "washout_shield_days": 0,
            "legs": [],
        }

    for di in range(n_dates):
        d_str = str(store.dates_ev[di])

        # STEP 1: Pending exits & trims at open
        still_positions: list[dict[str, Any]] = []
        for p in positions:
            row = _find_next_bar(store, p["ent_row"], p["e_row"], di)
            if row < 0 or int(d_idx_col[row]) != di:
                still_positions.append(p)
                continue
            p["cur_row"] = row
            if p["pending_exit_reason"] or p["pending_trim"]:
                if bool(unsell_c[row]):
                    p["dt_defer_days"] += 1
                else:
                    ex_px = float(adj_open_c[row])
                    if p["pending_exit_reason"]:
                        frac = 0.5 * p["orig_alloc"] if p["trimmed"] else p["orig_alloc"]
                        r_val = _calc_leg_ret(p["entry_px"], ex_px, cfg.one_way_bps)
                        leg = {
                            "config_id": policy.config_id,
                            "parent_trade_id": p["parent_trade_id"],
                            "leg_type": "REM_50" if p["trimmed"] else "FULL",
                            "signal_date": p["signal_date"],
                            "entry_date": p["entry_date"],
                            "exit_date": d_str,
                            "ticker": p["ticker"],
                            "sw1": p["sw1"],
                            "sw2": p["sw2"],
                            "reason": p["pending_exit_reason"],
                            "alloc_frac": float(frac),
                            "ret": float(r_val),
                            "hold_days": int(di - p["entry_d_idx"]),
                            "entry_px": float(p["entry_px"]),
                            "exit_px": float(ex_px),
                            "score": float(p["score"]),
                            "dt_defer_days": int(p["dt_defer_days"]),
                            "washout_shield_days": int(p["washout_shield_days"]),
                        }
                        _finalize_parent(p, leg)
                        continue
                    elif p["pending_trim"] and not p["trimmed"]:
                        r_trim = _calc_leg_ret(p["entry_px"], ex_px, cfg.one_way_bps)
                        tl = {
                            "config_id": policy.config_id,
                            "parent_trade_id": p["parent_trade_id"],
                            "leg_type": "TRIM_50",
                            "signal_date": p["signal_date"],
                            "entry_date": p["entry_date"],
                            "exit_date": d_str,
                            "ticker": p["ticker"],
                            "sw1": p["sw1"],
                            "sw2": p["sw2"],
                            "reason": p["pending_trim_reason"],
                            "alloc_frac": float(0.5 * p["orig_alloc"]),
                            "ret": float(r_trim),
                            "hold_days": int(di - p["entry_d_idx"]),
                            "entry_px": float(p["entry_px"]),
                            "exit_px": float(ex_px),
                            "score": float(p["score"]),
                            "dt_defer_days": int(p["dt_defer_days"]),
                            "washout_shield_days": int(p["washout_shield_days"]),
                        }
                        p["legs"].append(tl)
                        p["trim_leg"] = tl
                        p["trimmed"] = True
                        p["pending_trim"] = False
                        p["pending_trim_reason"] = ""
            still_positions.append(p)
        positions = still_positions

        # Execute queued EOD entries at di 09:25 open
        if pending_entries:
            meta_eod = pending_entries[0]["_meta_eod"]
            g_budget = meta_eod["g_budget"]
            b_budget = meta_eod["b_budget"]
            held_tkrs = set(meta_eod["held_tkrs_eod"])
            sw2_cnts = dict(meta_eod["sw2_cnts_eod"])
            sup_cnts = dict(meta_eod["sup_cnts_eod"])

            g_filled, b_filled = 0, 0
            for cand in pending_entries:
                slv = cand["sleeve"]
                if slv == "G" and g_filled >= g_budget:
                    continue
                if slv == "B" and b_filled >= b_budget:
                    continue
                if g_filled >= g_budget and b_filled >= b_budget:
                    break
                tkr = cand["ticker"]
                if tkr in held_tkrs:
                    continue
                sw2 = cand["sw2"]
                sup = cand["super"]
                if policy.max_sw2_cap > 0 and sw2 != "未知" and sw2_cnts.get(sw2, 0) >= policy.max_sw2_cap:
                    continue
                if policy.max_super_cap > 0 and sup_cnts.get(sup, 0) >= policy.max_super_cap:
                    continue
                ent_row = _find_next_bar(store, cand["sig_row"] + 1, cand["e_row"], di)
                if ent_row < 0 or int(d_idx_col[ent_row]) != di:
                    continue
                if bool(unbuy_c[ent_row]):
                    continue
                if policy.entry_mode == "OPEN_SWEET":
                    prev_c = float(prev_close_c[ent_row])
                    raw_o = float(raw_open_c[ent_row])
                    if not _check_gap(tkr, prev_c, raw_o, policy.sweet_lo, policy.sweet_hi_10cm, policy.sweet_hi_20cm):
                        continue

                epx = float(adj_open_c[ent_row])
                np_obj = _open_position(cand, ent_row, di, epx, cand["slot_alloc"])
                np_obj["cur_row"] = ent_row
                positions.append(np_obj)
                if slv == "G":
                    g_filled += 1
                else:
                    b_filled += 1
                held_tkrs.add(tkr)
                sw2_cnts[sw2] = sw2_cnts.get(sw2, 0) + 1
                sup_cnts[sup] = sup_cnts.get(sup, 0) + 1
            pending_entries = []

        # STEP 2: EOD Exit evaluation (E6_STAGED_V4)
        next_positions: list[dict[str, Any]] = []
        for p in positions:
            row = p.get("cur_row", -1)
            if row < 0 or int(d_idx_col[row]) != di:
                next_positions.append(p)
                continue

            if row == p["last_row"]:
                rem_frac = 0.5 * p["orig_alloc"] if p["trimmed"] else p["orig_alloc"]
                ex_px = float(adj_close_c[row])
                reason_end = "EOD_OPEN" if di >= n_dates - 2 else "DELIST_END"
                if p["pending_exit_reason"]:
                    reason_end = "DELIST_END" if di < n_dates - 2 else "EOD_OPEN"
                r_end = _calc_leg_ret(p["entry_px"], ex_px, cfg.one_way_bps)
                leg = {
                    "config_id": policy.config_id,
                    "parent_trade_id": p["parent_trade_id"],
                    "leg_type": "REM_50" if p["trimmed"] else "FULL",
                    "signal_date": p["signal_date"],
                    "entry_date": p["entry_date"],
                    "exit_date": d_str,
                    "ticker": p["ticker"],
                    "sw1": p["sw1"],
                    "sw2": p["sw2"],
                    "reason": reason_end,
                    "alloc_frac": float(rem_frac),
                    "ret": float(r_end),
                    "hold_days": int(di - p["entry_d_idx"]),
                    "entry_px": float(p["entry_px"]),
                    "exit_px": float(ex_px),
                    "score": float(p["score"]),
                    "dt_defer_days": int(p["dt_defer_days"]),
                    "washout_shield_days": int(p["washout_shield_days"]),
                }
                _finalize_parent(p, leg)
                continue

            hold_days = di - p["entry_d_idx"] + 1
            close_px = float(adj_close_c[row])
            gain_unr = close_px / p["entry_px"] - 1.0 if p["entry_px"] > 0 else 0.0
            p["last_gain_unr"] = gain_unr

            ma20 = float(ma20_c[row])
            ma30 = float(ma30_c[row])
            ma60 = float(ma60_c[row])
            amt_ratio = float(amt_rat_c[row])
            turn_v = float(turn_c[row])
            below_ma20 = np.isfinite(ma20) and (close_px < ma20)
            below_ma30 = np.isfinite(ma30) and (close_px < ma30)
            below_ma60 = np.isfinite(ma60) and (close_px < ma60)
            heavy_vol = (np.isfinite(amt_ratio) and amt_ratio >= 2.0) or (np.isfinite(turn_v) and turn_v >= 0.12)
            mod_vol = (np.isfinite(amt_ratio) and amt_ratio >= 1.5) or (np.isfinite(turn_v) and turn_v >= 0.10)

            new_reason = ""
            if cfg.enable_early_stop and gain_unr < cfg.early_stop_gain_cap and gain_unr <= -cfg.early_stop_pct:
                new_reason = "E6_EARLY_STOP_12PCT"

            if not new_reason and cfg.enable_terminal_exits:
                if cfg.enable_pm_cut:
                    pm_cnt = float(pm_cnt_c[row])
                    pm_wchg = float(pm_wchg_c[row])
                    pm_nred = float(pm_nred_c[row])
                    pm_av = int(pm_av_c[row])
                    if pm_cnt >= 11.0 and (pm_wchg < -1.0 or pm_nred >= 11.0) and pm_av > p["entry_pm_avail"]:
                        new_reason = "E6_EXIT01_PM_11PLUS_CUT"
                    elif pm_cnt >= 11.0 and pm_wchg < -1.0 and p["entry_pm_avail"] == pm_av and hold_days >= 1:
                        if pm_av >= p["entry_d_int"]:
                            new_reason = "E6_EXIT01_PM_11PLUS_CUT"

                if not new_reason and cfg.enable_fund_cracks:
                    st_not = int(stmt_n_c[row])
                    pr_not = int(pre_n_c[row])
                    inv_sc = float(inv_sc_c[row])
                    gm_qoq = float(gm_qoq_c[row])
                    pre_bad = float(pre_bad_c[row])
                    gate_gp = (gain_unr >= 0.25) or below_ma20
                    if np.isfinite(inv_sc) and inv_sc > 0.20 and gate_gp and ((st_not > p["entry_stmt_notice"]) or (not p["entry_had_inv_crack"])):
                        new_reason = "E6_EXIT02_INV_SCISSORS"
                    elif np.isfinite(pre_bad) and pre_bad > 0.5 and (pr_not > p["entry_pre_notice"]) and gate_gp:
                        new_reason = "E6_EXIT03_PREANN_DECEL"
                    elif np.isfinite(gm_qoq) and gm_qoq < -0.02 and (mod_vol or below_ma20) and gate_gp and ((st_not > p["entry_stmt_notice"]) or (not p["entry_had_gm_crack"])):
                        new_reason = "E6_EXIT04_GM_CRACK"

                if not new_reason and cfg.enable_heavy_ma30 and below_ma30 and heavy_vol:
                    new_reason = "E6_EXIT05_HV_BREAK_MA30"

            if new_reason:
                p["pending_exit_reason"] = new_reason
                p["pending_trim"] = False
            else:
                if cfg.enable_staged_trim and (not p["trimmed"]) and (not p["pending_trim"]) and (gain_unr >= cfg.trim_gain_thresh):
                    xq5 = float(xq5_c[row])
                    xqp = float(xqp_c[row])
                    gb5 = float(gb5_c[row])
                    gbe = float(gbe_c[row])
                    irp = float(irp_c[row])
                    t1 = (np.isfinite(xq5) and xq5 >= 2.0) or (cfg.enable_xq_p95_trim and np.isfinite(xqp) and xqp >= 1.0)
                    t2 = np.isfinite(gb5) and gb5 >= 3.0 and np.isfinite(gbe) and gbe >= 0.25
                    t3 = np.isfinite(irp) and irp >= 1.0 and ((not p["is_tmt"]) or (np.isfinite(turn_v) and turn_v >= 0.10) or below_ma20)
                    if t1:
                        p["pending_trim"] = True
                        p["pending_trim_reason"] = "E6_TRIM01_XQ_CROWD"
                    elif t2:
                        p["pending_trim"] = True
                        p["pending_trim_reason"] = "E6_TRIM02_GUBA_EUPH"
                    elif t3:
                        p["pending_trim"] = True
                        p["pending_trim_reason"] = "E6_TRIM03_INDREP_P95"

                if not p["pending_exit_reason"]:
                    if below_ma60 and cfg.enable_ma60_floor:
                        p["pending_exit_reason"] = "E6_TRAIL_MA60_FLOOR"
                    elif cfg.enable_washout_shield and (not below_ma60) and (not heavy_vol) and (below_ma20 or below_ma30):
                        p["washout_shield_days"] += 1
                    elif hold_days >= cfg.max_hold_days:
                        p["pending_exit_reason"] = f"E6_HORIZON_{cfg.max_hold_days}D"

            next_positions.append(p)
        positions = next_positions

        if di >= n_dates - 1:
            break

        # STEP 3: Queue new entries at EOD di -> di+1 open per independent sleeve
        w_ent_g = float(policy.g_entry_weight_vec[di + 1]) if policy.g_entry_weight_vec is not None else 1.0
        w_ent_b = float(policy.b_entry_weight_vec[di + 1]) if policy.b_entry_weight_vec is not None else 1.0

        g_active = sum(1 for p in positions if p["sleeve"] == "G")
        b_active = sum(1 for p in positions if p["sleeve"] == "B")

        g_cands = g_by_day.get(di, None) if (max_g > 0 and w_ent_g > 0.0 and g_active < max_g and g_by_day is not None) else None
        b_cands = b_by_day.get(di, None) if (max_b > 0 and w_ent_b > 0.0 and b_active < max_b and b_by_day is not None) else None
        if g_cands is None and b_cands is None:
            continue

        held_tkrs_eod = {p["ticker"] for p in positions}
        sw2_cnts_eod: dict[str, int] = {}
        sup_cnts_eod: dict[str, int] = {}
        for p in positions:
            sw2_cnts_eod[p["sw2"]] = sw2_cnts_eod.get(p["sw2"], 0) + 1
            sup_cnts_eod[p["super"]] = sup_cnts_eod.get(p["super"], 0) + 1

        meta_eod = {
            "g_budget": max(0, max_g - g_active) if (g_cands is not None) else 0,
            "b_budget": max(0, max_b - b_active) if (b_cands is not None) else 0,
            "held_tkrs_eod": held_tkrs_eod,
            "sw2_cnts_eod": sw2_cnts_eod,
            "sup_cnts_eod": sup_cnts_eod,
        }

        def _extract_sleeve(cands_tuple, sleeve_tag: str, species_name: str, slot_alloc_v: float) -> list[dict[str, Any]]:
            out_l: list[dict[str, Any]] = []
            tids_c, scs_c = cands_tuple
            rk_i = 0
            for tid_c, sc_c in zip(tids_c, scs_c):
                tkr = store.ticker_vocab[int(tid_c)]
                if tkr in held_tkrs_eod:
                    continue
                sl = store.ticker_slices.get(tkr)
                if sl is None:
                    continue
                sig_r = _find_next_bar(store, sl[0], sl[1], di)
                if sig_r < 0 or int(d_idx_col[sig_r]) != di:
                    continue
                w1 = store.sw1_at(sig_r)
                w2 = store.sw2_at(sig_r)
                out_l.append({
                    "ticker": tkr,
                    "sleeve": sleeve_tag,
                    "species": species_name,
                    "rk_i": rk_i,
                    "score": float(sc_c),
                    "sw1": w1,
                    "sw2": w2,
                    "super": wc.sw1_to_super(w1),
                    "s_row": sl[0],
                    "e_row": sl[1],
                    "sig_row": sig_r,
                    "sig_d_idx": di,
                    "signal_date": d_str,
                    "slot_alloc": float(slot_alloc_v),
                    "_meta_eod": meta_eod,
                })
                rk_i += 1
            return out_l

        q_g = _extract_sleeve(g_cands, "G", "GROWTH_NEWFACE", policy.g_slot_alloc * w_ent_g) if g_cands is not None else []
        q_b = _extract_sleeve(b_cands, "B", "BALLAST_WAVE2_FCF", policy.b_slot_alloc * w_ent_b) if b_cands is not None else []

        if q_g and not q_b:
            pending_entries = q_g
        elif q_b and not q_g:
            pending_entries = q_b
        elif policy.sleeve_tiebreak == "INTERLEAVE_B_FIRST":
            pending_entries = sorted(q_g + q_b, key=lambda x: (x["rk_i"], 0 if x["sleeve"] == "B" else 1, x["ticker"]))
        elif policy.sleeve_tiebreak == "SCORE_DESC":
            pending_entries = sorted(q_g + q_b, key=lambda x: (-x["score"], x["rk_i"], x["ticker"]))
        else:
            pending_entries = sorted(q_g + q_b, key=lambda x: (x["rk_i"], 0 if x["sleeve"] == "G" else 1, x["ticker"]))

    legs_df = pd.DataFrame(all_legs)
    if not legs_df.empty:
        legs_df = legs_df.sort_values(["parent_trade_id", "exit_date", "leg_type"], kind="mergesort").reset_index(drop=True)
    diags_df = pd.DataFrame(all_diags)
    nav_df = build_causal_daily_nav_from_legs(store, legs_df, one_way_bps=cfg.one_way_bps)
    return legs_df, diags_df, nav_df


def build_causal_daily_nav_from_legs(
    store: S3PanelStore,
    legs_df: pd.DataFrame,
    one_way_bps: float = 30.0,
) -> pd.DataFrame:
    """
    Build exact daily MTM NAV grouped causally by parent_trade_id.

    Before a parent's trim bar r_trim, TRIM_50 + REM_50 share identical combined allocation
    tot_alloc = alloc_t + alloc_r (= orig_alloc), preventing post-cutoff trim splits from
    introducing 1-ULP IEEE-754 addition drift on pre-cutoff dates.
    """
    dates = store.dates_ev
    n_t = store.n_dates
    daily_ret = np.zeros(n_t, dtype=np.float64)
    daily_gross_exp = np.zeros(n_t, dtype=np.float64)
    if legs_df.empty:
        return pd.DataFrame({"date": dates, "ret": daily_ret, "nav": np.ones(n_t), "exposure": daily_gross_exp})

    d_to_i = store.date_to_idx
    c_cost = one_way_bps / 10000.0
    adj_open_col = store.cols["adj_open"]
    adj_close_col = store.cols["adj_close"]

    sorted_legs = legs_df.sort_values(["parent_trade_id", "exit_date", "leg_type"], kind="mergesort")
    for _, grp in sorted_legs.groupby("parent_trade_id", sort=True):
        rows = list(grp.itertuples(index=False))
        if len(rows) == 1:
            row = rows[0]
            sl = store.ticker_slices.get(str(row.ticker))
            if sl is None:
                continue
            s_r, e_r = sl
            di_e = d_to_i.get(str(row.entry_date), -1)
            di_x = d_to_i.get(str(row.exit_date), -1)
            if di_e < 0 or di_x < di_e:
                continue
            r0 = _find_next_bar(store, s_r, e_r, di_e)
            r1 = _find_next_bar(store, s_r, e_r, di_x)
            if r0 < 0 or r1 < 0:
                continue
            alloc = float(row.alloc_frac)
            if alloc <= 0.0:
                continue
            px_e = float(adj_open_col[r0])
            is_eod = str(row.reason) in ("EOD_OPEN", "DELIST_END")
            if r0 == r1:
                px_end = float(adj_close_col[r1]) * (1.0 - c_cost)
                daily_ret[di_e] += alloc * (px_end / px_e - 1.0)
                daily_gross_exp[di_e] += alloc
                continue
            c0 = float(adj_close_col[r0])
            daily_ret[di_e] += alloc * (c0 / px_e - 1.0)
            daily_gross_exp[di_e] += alloc
            prev_c = c0
            for rr in range(r0 + 1, r1):
                di = int(store.d_idx[rr])
                cc = float(adj_close_col[rr])
                daily_ret[di] += alloc * (cc / prev_c - 1.0)
                daily_gross_exp[di] += alloc
                prev_c = cc
            di_end = int(store.d_idx[r1])
            ex_base = float(adj_close_col[r1]) if is_eod else float(adj_open_col[r1])
            ex_px = ex_base * (1.0 - c_cost)
            daily_ret[di_end] += alloc * (ex_px / prev_c - 1.0)
            if is_eod:
                daily_gross_exp[di_end] += alloc
        else:
            # Multi-leg parent (TRIM_50 followed by REM_50)
            r_trim_row, r_rem_row = rows[0], rows[-1]
            sl = store.ticker_slices.get(str(r_trim_row.ticker))
            if sl is None:
                continue
            s_r, e_r = sl
            di_e = d_to_i.get(str(r_trim_row.entry_date), -1)
            di_t = d_to_i.get(str(r_trim_row.exit_date), -1)
            di_r = d_to_i.get(str(r_rem_row.exit_date), -1)
            if di_e < 0 or di_t < di_e or di_r < di_t:
                continue
            r0 = _find_next_bar(store, s_r, e_r, di_e)
            rt = _find_next_bar(store, s_r, e_r, di_t)
            rr_end = _find_next_bar(store, s_r, e_r, di_r)
            if r0 < 0 or rt < 0 or rr_end < 0:
                continue
            alloc_t = float(r_trim_row.alloc_frac)
            alloc_r = float(r_rem_row.alloc_frac)
            tot_alloc = alloc_t + alloc_r
            px_e = float(adj_open_col[r0])
            is_eod_t = str(r_trim_row.reason) in ("EOD_OPEN", "DELIST_END")
            is_eod_r = str(r_rem_row.reason) in ("EOD_OPEN", "DELIST_END")

            if r0 < rt:
                c0 = float(adj_close_col[r0])
                daily_ret[di_e] += tot_alloc * (c0 / px_e - 1.0)
                daily_gross_exp[di_e] += tot_alloc
                prev_c = c0
                for rr in range(r0 + 1, rt):
                    di = int(store.d_idx[rr])
                    cc = float(adj_close_col[rr])
                    daily_ret[di] += tot_alloc * (cc / prev_c - 1.0)
                    daily_gross_exp[di] += tot_alloc
                    prev_c = cc
                di_tr = int(store.d_idx[rt])
                ex_base_t = float(adj_close_col[rt]) if is_eod_t else float(adj_open_col[rt])
                daily_ret[di_tr] += alloc_t * (ex_base_t * (1.0 - c_cost) / prev_c - 1.0)
                if is_eod_t:
                    daily_gross_exp[di_tr] += alloc_t
                if rt == rr_end:
                    ex_base_r = float(adj_close_col[rr_end]) if is_eod_r else float(adj_open_col[rr_end])
                    daily_ret[di_tr] += alloc_r * (ex_base_r * (1.0 - c_cost) / prev_c - 1.0)
                    if is_eod_r:
                        daily_gross_exp[di_tr] += alloc_r
                    continue
                ct = float(adj_close_col[rt])
                daily_ret[di_tr] += alloc_r * (ct / prev_c - 1.0)
                daily_gross_exp[di_tr] += alloc_r
                prev_c = ct
            else:
                ex_base_t = float(adj_close_col[rt]) if is_eod_t else float(adj_open_col[rt])
                daily_ret[di_e] += alloc_t * (ex_base_t * (1.0 - c_cost) / px_e - 1.0)
                daily_gross_exp[di_e] += alloc_t
                if rt == rr_end:
                    ex_base_r = float(adj_close_col[rr_end]) if is_eod_r else float(adj_open_col[rr_end])
                    daily_ret[di_e] += alloc_r * (ex_base_r * (1.0 - c_cost) / px_e - 1.0)
                    if is_eod_r:
                        daily_gross_exp[di_e] += alloc_r
                    continue
                ct = float(adj_close_col[rt])
                daily_ret[di_e] += alloc_r * (ct / px_e - 1.0)
                daily_gross_exp[di_e] += alloc_r
                prev_c = ct

            for rr in range(rt + 1, rr_end):
                di = int(store.d_idx[rr])
                cc = float(adj_close_col[rr])
                daily_ret[di] += alloc_r * (cc / prev_c - 1.0)
                daily_gross_exp[di] += alloc_r
                prev_c = cc
            di_end = int(store.d_idx[rr_end])
            ex_base_r = float(adj_close_col[rr_end]) if is_eod_r else float(adj_open_col[rr_end])
            daily_ret[di_end] += alloc_r * (ex_base_r * (1.0 - c_cost) / prev_c - 1.0)
            if is_eod_r:
                daily_gross_exp[di_end] += alloc_r

    return pd.DataFrame({
        "date": dates,
        "ret": daily_ret,
        "nav": np.cumprod(1.0 + daily_ret),
        "exposure": daily_gross_exp,
    })

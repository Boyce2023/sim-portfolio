#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Core simulation, macro/valve builder, KS evaluator, and D15/Calmar/Sell-Fly evaluator for S3 W567A."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import resource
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
W1_DIR = REFINERY_DIR / "s3_maintrend_leader/w1_s3_base_and_gatekeeper"
SHARED_AUDIT_DIR = REFINERY_DIR / "shared_audit_engine"
W567A_DIR = REFINERY_DIR / "s3_maintrend_leader/w567a_entry_exit_macro_grid"

PB_PARQ = REFINERY_DIR / "s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
W1B_PARQ = REFINERY_DIR / "s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
MACRO_V2_PARQ = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/astock2_v2_track/macro_trend_beta_valve_v2_pit.parquet"

for p_ins in (str(W1_DIR), str(SHARED_AUDIT_DIR)):
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from s3_pit_hygiene import (  # noqa: E402
    TECH_TMT_SW1,
    HARD_CYCLICAL_SW1,
    CONSUMER_PHARMA_SW1,
    assert_no_forbidden_imports,
    assert_rss_budget,
)
from s3_exit_engine_v4 import (  # noqa: E402
    E6Config,
    E6_PANEL_COLS,
    S3PanelStore,
    _calc_leg_ret,
    _find_next_bar,
    build_daily_nav_from_legs,
)
import pit_kill_switch_v4 as ks4  # noqa: E402

assert_no_forbidden_imports()

# Exact minimal columns needed for E6 + Mode C/B + S3PanelStore (keeps RSS < 1.35 GB)
SIM_PANEL_COLS = [
    "date", "ticker", "sw1_name", "sw2_name", "is_tmt",
    "has_trade", "unbuyable_open", "unsellable_open",
    "raw_open", "raw_close", "prev_close", "zt_px", "dt_px",
    "adj_open", "adj_low", "adj_close",
    "ma20", "ma30", "ma60", "amt_ratio_20d", "turn",
    "inv_minus_rev_yoy", "gm_q_qoq", "stmt_notice_int",
    "preann_bad_exit_flag", "preann_notice_int",
    "top50_pm_cnt", "top50_pm_wt_chg_pp", "top50_pm_net_reduce_cnt", "pm_pit_avail_int",
    "xq_cnt_5d", "xq_1d_p95_pit", "gb_cnt_5d", "gb_euph_5d", "indrep_30d_p95",
]

SUPER_SECTOR_MAP: dict[str, str] = {}
for _s in TECH_TMT_SW1:
    SUPER_SECTOR_MAP[_s] = "TECH_TMT"
for _s in (HARD_CYCLICAL_SW1 | {"环保", "国防军工"}):
    SUPER_SECTOR_MAP[_s] = "CYCLICAL_IND"
for _s in (CONSUMER_PHARMA_SW1 | {"汽车"}):
    SUPER_SECTOR_MAP[_s] = "CONS_PHARMA"
for _s in ("银行", "非银金融", "房地产"):
    SUPER_SECTOR_MAP[_s] = "FIN_RE"


def sw1_to_super(sw1: str) -> str:
    return SUPER_SECTOR_MAP.get(sw1, "OTHER")


def rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


@dataclass
class SimPolicy:
    config_id: str = "S3_BASE"
    e6_cfg: E6Config | None = None
    # Extra exit modes beyond E6Config
    exit_style: str = "E6"  # "E6", "E0", "PURE_MA20", "PURE_MA30", "PURE_MA60"
    exit_on_any_ma30: bool = False
    exit_on_any_ma20: bool = False
    # Entry microstructure
    entry_mode: str = "OPEN_RAW"  # "OPEN_RAW", "OPEN_SWEET", "MODE_C_ALL", "MODE_C_20CM", "MODE_B_CLOSE", "MODE_B_GENTLE"
    sweet_lo: float = -0.02
    sweet_hi_10cm: float = 0.02
    sweet_hi_20cm: float = 0.04
    mode_c_dip_y: float = 0.01
    mode_c_max_days: int = 3
    # Slots & diversification
    max_slots: int = 5
    max_sw2_cap: int = 2
    max_super_cap: int = 0
    # Anti-churning voluntary swap
    swap_mode: str = "NONE"  # "NONE", "DAILY", "WEEKLY"
    swap_barrier_pts: float = 0.0
    swap_lock_gain: float = 999.0
    # Kill-switch & calendar vetos (on signal dataframe)
    ks_mode: str = "NONE"  # "NONE", "FULL_PIT", "FUND_ONLY"
    apr_veto_col: str = ""  # "", "apr_trap_std", "apr_trap_tight", "apr_trap_loose", "may_placebo_trap"
    oct_veto_col: str = ""  # "", "oct_trap_std", "oct_trap_tight", "oct_trap_loose"
    # Macro entry weight indexed by entry_date d_idx (T_ent = di + 1)
    entry_weight_vec: np.ndarray | None = None
    # Forced portfolio-level exits evaluated at EOD d_i -> T+1 open
    valve_force_exit_mode: str = "NONE"  # "NONE", "TIER0_ALL", "TIER0_NONLOCKED_25"
    apr_force_exit_set: set[tuple[str, str]] | None = None


def build_base_pool_and_ks(
    panel_path: Path = W1_DIR / "s3_base_panel_2016_2026_pit.parquet",
    cutoff_date: str | None = None,
) -> tuple[pd.DataFrame, set[tuple[str, str]], dict]:
    """Stream base panel -> construct zero-tuning 100% sector-neutral S3 pool + attach PIT KillSwitch flags."""
    assert_no_forbidden_imports()
    need_cols = [
        "date", "ticker", "sw1_name", "sw2_name", "is_tmt",
        "is_liq_2yi", "is_non_st", "is_listed_60d", "is_s3_trend_pool", "has_trade",
        "is_bull_align_20_60_120", "dist_high_120d", "dist_high_250d",
        "neg_inv_scissors", "gm_q_qoq", "top50_pm_cnt", "is_fresh_face_pit",
        "ocf_to_ni_ttm", "dnp_q_yoy", "psTTM_pit", "peTTM_pit", "peg_pit_g3",
        "preann_bad_exit_flag", "ret_60d", "amt20_yi",
    ]
    pf = pq.ParquetFile(panel_path)
    parts: list[pd.DataFrame] = []
    apr_exit_set: set[tuple[str, str]] = set()

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=need_cols).to_pandas()
        if cutoff_date:
            df = df[df["date"] <= cutoff_date]
        if df.empty:
            del df
            continue

        # Collect April guillotine force-exit set for liquid S3-eligible holdings in 03-25..04-30
        mmdd = df["date"].str.slice(5, 10)
        m_apr = (mmdd >= "03-25") & (mmdd <= "04-30") & df["has_trade"]
        if m_apr.any():
            sub_a = df[m_apr]
            trap_a = (
                (sub_a["psTTM_pit"] >= 12.0)
                | (sub_a["peTTM_pit"] <= 0.0)
                | (sub_a["dnp_q_yoy"] < 0.0)
                | (sub_a["ocf_to_ni_ttm"] < 0.30)
                | (sub_a["preann_bad_exit_flag"] > 0.5)
            )
            if trap_a.any():
                for dt_s, tk_s in zip(sub_a.loc[trap_a, "date"], sub_a.loc[trap_a, "ticker"]):
                    apr_exit_set.add((str(dt_s), str(tk_s)))

        m_pool = (
            df["is_liq_2yi"].astype(bool)
            & df["is_non_st"].astype(bool)
            & df["is_listed_60d"].astype(bool)
            & df["has_trade"].astype(bool)
            & df["is_s3_trend_pool"].astype(bool)
            & df["is_bull_align_20_60_120"].astype(bool)
        )
        if m_pool.any():
            parts.append(df.loc[m_pool].copy())
        del df
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    sig = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()

    # Zero-tuning, 100% sector-neutral equal-weight cross-sectional percentile rank within each date
    # Pillar 1: Trend proximity (dist_high_250d + dist_high_120d)
    # Pillar 2: Wave 8 fundamental inflection (neg_inv_scissors + gm_q_qoq; missing filled neutral 0.5)
    # Pillar 3: Top50 PM fresh-face & moderate coverage (1 <= top50_pm_cnt <= 10 + is_fresh_face_pit)
    sig = sig.sort_values(["date", "ticker"]).reset_index(drop=True)
    g = sig.groupby("date", sort=False)

    r_dh250 = g["dist_high_250d"].rank(pct=True, na_option="keep").fillna(0.5)
    r_dh120 = g["dist_high_120d"].rank(pct=True, na_option="keep").fillna(0.5)
    r_trend = 0.5 * r_dh250 + 0.5 * r_dh120

    r_inv = g["neg_inv_scissors"].rank(pct=True, na_option="keep").fillna(0.5)
    r_gm = g["gm_q_qoq"].rank(pct=True, na_option="keep").fillna(0.5)
    r_fund = 0.5 * r_inv + 0.5 * r_gm

    pm_cnt = sig["top50_pm_cnt"].to_numpy(dtype=np.float32)
    ff = sig["is_fresh_face_pit"].to_numpy(dtype=np.float32)
    sig["_pm_raw"] = (((pm_cnt >= 1.0) & (pm_cnt <= 10.0)).astype(np.float32) + (ff > 0.5).astype(np.float32))
    r_pm = sig.groupby("date", sort=False)["_pm_raw"].rank(pct=True).fillna(0.5)
    r_amt = g["amt20_yi"].rank(pct=True, na_option="keep").fillna(0.5)

    sig["score"] = ((r_trend + r_fund + r_pm) / 3.0 + 1e-6 * r_amt).astype(np.float64)
    sig.drop(columns=["_pm_raw"], inplace=True)

    # Precompute Wave 9 April Guillotine & October Q3 Anchor flags (+ +/-20% & May placebo)
    mmdd = sig["date"].str.slice(5, 10)
    is_apr = (mmdd >= "03-25") & (mmdd <= "04-30")
    is_may_p = (mmdd >= "05-06") & (mmdd <= "06-10")
    is_oct = (mmdd >= "10-10") & (mmdd <= "11-10")

    ps = sig["psTTM_pit"].to_numpy(np.float64)
    pe = sig["peTTM_pit"].to_numpy(np.float64)
    dnp = sig["dnp_q_yoy"].to_numpy(np.float64)
    ocf = sig["ocf_to_ni_ttm"].to_numpy(np.float64)
    preb = sig["preann_bad_exit_flag"].to_numpy(np.float64) > 0.5
    r60 = sig["ret_60d"].to_numpy(np.float64)
    peg = sig["peg_pit_g3"].to_numpy(np.float64)

    trap_core = (ps >= 12.0) | (pe <= 0.0) | (dnp < 0.0) | (ocf < 0.30) | preb
    trap_tight = (ps >= 9.6) | (pe <= 0.0) | (dnp < 0.0) | (ocf < 0.36) | preb
    trap_loose = (ps >= 14.4) | (pe <= 0.0) | (dnp < 0.0) | (ocf < 0.24) | preb
    sig["apr_trap_std"] = is_apr & trap_core
    sig["apr_trap_tight"] = is_apr & trap_tight
    sig["apr_trap_loose"] = is_apr & trap_loose
    sig["may_placebo_trap"] = is_may_p & trap_core

    sig["oct_trap_std"] = is_oct & (r60 >= 0.25) & ((dnp >= 0.50) | (peg > 2.0))
    sig["oct_trap_tight"] = is_oct & (r60 >= 0.20) & ((dnp >= 0.40) | (peg > 1.6))
    sig["oct_trap_loose"] = is_oct & (r60 >= 0.30) & ((dnp >= 0.60) | (peg > 2.4))

    # Attach PIT KillSwitch flags in 50k batches to keep RSS < 600 MB
    eng = ks4.KillSwitchEngine(as_of_cutoff_date=cutoff_date)
    td_list = sig["date"].astype(str).tolist()
    tk_list = sig["ticker"].astype(str).tolist()
    n_sig = len(sig)
    ks_full_arr = np.zeros(n_sig, dtype=bool)
    ks_fund_arr = np.zeros(n_sig, dtype=bool)
    ks_rules_arr = np.empty(n_sig, dtype=object)
    chunk_sz = 50_000
    for s0 in range(0, n_sig, chunk_sz):
        e0 = min(n_sig, s0 + chunk_sz)
        kf = eng.evaluate_pairs(td_list[s0:e0], tk_list[s0:e0], mode="full_pit")
        ks_full_arr[s0:e0] = kf["hard_kill"].to_numpy(dtype=bool)
        ks_rules_arr[s0:e0] = kf["hard_rules"].astype(str).to_numpy(dtype=object)
        del kf
        kfd = eng.evaluate_pairs(td_list[s0:e0], tk_list[s0:e0], mode="fundamental_only")
        ks_fund_arr[s0:e0] = kfd["hard_kill"].to_numpy(dtype=bool)
        del kfd
        if (s0 // chunk_sz) % 4 == 0:
            gc.collect()
    sig["ks_hard_full"] = ks_full_arr
    sig["ks_hard_fund"] = ks_fund_arr
    sig["ks_hard_rules"] = ks_rules_arr
    eng.close()
    del eng, td_list, tk_list, ks_full_arr, ks_fund_arr, ks_rules_arr
    gc.collect()

    sig = sig.sort_values(["date", "score", "ticker"], ascending=[True, False, True]).reset_index(drop=True)
    meta = {
        "n_pool_rows": int(len(sig)),
        "n_dates": int(sig["date"].nunique()),
        "ks_hard_full_cnt": int(sig["ks_hard_full"].sum()),
        "ks_hard_full_pct": round(float(sig["ks_hard_full"].mean() * 100.0), 2),
        "ks_hard_fund_cnt": int(sig["ks_hard_fund"].sum()),
        "ks_hard_fund_pct": round(float(sig["ks_hard_fund"].mean() * 100.0), 2),
        "apr_trap_std_cnt": int(sig["apr_trap_std"].sum()),
        "oct_trap_std_cnt": int(sig["oct_trap_std"].sum()),
        "rss_after_pool_ks_mb": round(assert_rss_budget(tag="pool_ks"), 1),
    }
    return sig, apr_exit_set, meta


def compute_cooling_valve_series(
    dates_ev: np.ndarray,
    macro_df: pd.DataFrame,
    cutoff_date: str | None = None,
    p_low: float = 0.25,
    p_mid: float = 0.35,
    amt_cut: float = 0.25,
    wp3m_cut: float = -0.35,
    ovr_ttl: int = 10,
    min_hold: int = 3,
) -> np.ndarray:
    """Compute Wave 10A 3-Tier Bear-Market Cooling Valve (evaluated EOD T -> applies at T+1 open)."""
    pb = pd.read_parquet(
        PB_PARQ,
        columns=["date", "pct_above_ma60", "mkt_amt_pct250", "csi300_close", "csi300_ma60", "csi300_cc_ret", "ew_lvl", "v3_score_eod"],
    ).sort_values("date")
    w1b = pd.read_parquet(
        W1B_PARQ,
        columns=["date", "llm_is_hard_action_rescue_1d", "llm_is_strong_rescue_5d"],
    ).sort_values("date")
    if cutoff_date:
        pb = pb[pb["date"] <= cutoff_date]
        w1b = w1b[w1b["date"] <= cutoff_date]
    pb = pb[pb["date"].isin(dates_ev)].sort_values("date").reset_index(drop=True)
    w1b = w1b[w1b["date"].isin(dates_ev)].sort_values("date").reset_index(drop=True)

    # Align weekly waterpool strictly at EOD T (macro_df row t holds d_sig=t-1, so row t+1 holds EOD t)
    T = len(dates_ev)
    m_s = macro_df.set_index("date").reindex(dates_ev)
    mw_g2 = np.zeros(T, dtype=np.float64)
    mw_wp3 = np.zeros(T, dtype=np.float64)
    g2_arr = m_s["mw__gate_g2_drain_welded"].fillna(0.0).to_numpy(np.float64)
    wp_arr = m_s["mw__wp_net_waterpool_trading_mcap_3m"].fillna(0.0).to_numpy(np.float64)
    if T > 1:
        mw_g2[:-1] = g2_arr[1:]
        mw_wp3[:-1] = wp_arr[1:]
    mw_g2[-1] = g2_arr[-1]
    mw_wp3[-1] = wp_arr[-1]

    ew_ma20 = pb["ew_lvl"].rolling(20, min_periods=10).mean().to_numpy(np.float64)
    ew_ma60 = pb["ew_lvl"].rolling(60, min_periods=20).mean().to_numpy(np.float64)
    ma60_3d = pb["pct_above_ma60"].rolling(3, min_periods=1).mean().to_numpy(np.float64)
    amt_3d = pb["mkt_amt_pct250"].rolling(3, min_periods=1).mean().to_numpy(np.float64)
    csi_r5 = (pb["csi300_close"] / pb["csi300_close"].shift(5) - 1.0).to_numpy(np.float64)
    p_ab60 = pb["pct_above_ma60"].to_numpy(np.float64)
    mkt_a = pb["mkt_amt_pct250"].to_numpy(np.float64)
    c300_c = pb["csi300_close"].to_numpy(np.float64)
    c300_m60 = pb["csi300_ma60"].to_numpy(np.float64)
    c300_ret = pb["csi300_cc_ret"].to_numpy(np.float64)
    ew_l = pb["ew_lvl"].to_numpy(np.float64)
    v3 = pb["v3_score_eod"].to_numpy(np.float64)
    llm1 = w1b["llm_is_hard_action_rescue_1d"].to_numpy(np.float64)
    llm5 = w1b["llm_is_strong_rescue_5d"].to_numpy(np.float64)

    w_eod = np.ones(T, dtype=np.float64)
    cur_w = 1.0
    hold_days = 10
    ovr_rem = 0
    for t in range(T):
        t0 = (p_ab60[t] < p_low) and (amt_3d[t] < amt_cut) and ((ew_l[t] < ew_ma60[t]) or (c300_c[t] < c300_m60[t])) and ((mw_g2[t] > 0.5) or (mw_wp3[t] < wp3m_cut))
        t1 = (ma60_3d[t] < p_mid) and (ew_l[t] < ew_ma60[t]) and ((amt_3d[t] < amt_cut) or (mw_g2[t] > 0.5)) and (not t0)
        fast_ovr = (((llm1[t] >= 1) or (llm5[t] >= 1)) and ((v3[t] >= 65) or (mkt_a[t] >= 0.50) or (c300_ret[t] >= 0.02))) or ((v3[t] >= 70) and (c300_ret[t] >= 0.015))
        if fast_ovr:
            ovr_rem = ovr_ttl
        elif ovr_rem > 0:
            ovr_rem -= 1

        if cur_w < 1.0:
            recov = (p_ab60[t] >= p_mid) or ((mkt_a[t] >= 0.45) and (ew_l[t] > ew_ma20[t]))
            if recov and hold_days >= min_hold:
                nxt = 1.0
            elif t0:
                nxt = 0.0
            elif t1:
                nxt = 0.5
            else:
                nxt = cur_w
        else:
            if t0:
                nxt = 0.0
            elif t1:
                nxt = 0.5
            else:
                nxt = 1.0

        if ovr_rem > 0 and nxt < 1.0:
            up100 = (mkt_a[t] >= 0.50 and ((p_ab60[t] >= p_low) or (csi_r5[t] > 0.015))) or (p_ab60[t] >= p_mid)
            nxt = 1.0 if up100 else max(nxt, 0.5)

        if nxt != cur_w:
            cur_w = nxt
            hold_days = 1
        else:
            hold_days += 1
        w_eod[t] = cur_w

    w_t1 = np.ones(T, dtype=np.float64)
    if T > 1:
        w_t1[1:] = w_eod[:-1]
    return w_t1


def load_macro_and_benchmark(dates_ev: np.ndarray, cutoff_date: str | None = None) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """Load strictly PIT macro panel, CSI300 benchmark returns, and Cooling Valve variants aligned to dates_ev."""
    macro_cols = [
        "date",
        "gw__days_since_hard_rescue", "gw__rescue_0_20d", "gw__rescue_21_60d", "gw__rescue_10_60d", "gw__rescue_0_60d",
        "gw_w8_chinext_gt20_gt60", "gw_w8_csi300_gt20_gt60", "gw_w8_csi1000_gt20_gt60", "gw_w8_golden_window",
        "dmp_chinext_ab20", "dmp_chinext_ab60", "dmp_csi300_ab20", "dmp_csi300_ab60",
        "dmp_csi1000_ab20", "dmp_csi1000_ab60", "dmp_n_idx_ab60",
        "dmp_amt_pct_250d", "dmp_amt_pct_750d",
        "gw__amt250_sweet_30_70", "gw__amt250_sweet_30_85", "gw__amt250_warm_25_85", "gw__amt750_sweet_30_70",
        "wp10d__net_waterpool_trading_pct_mcap", "wp10d__net_waterpool_trading_pct_mcap_pct_3y",
        "mw__gate_g2_drain_welded", "mw__wp_net_waterpool_trading_mcap_3m",
        "rd029__S2_4Gate_DynExit_w", "rd029__S3a_HoldETF_PolicyEscape_w", "br__four_gate_count",
    ]
    mdf = pd.read_parquet(W1_DIR / "s3_macro_golden_panel_2016_2026_pit.parquet", columns=macro_cols)
    if cutoff_date:
        mdf = mdf[mdf["date"] <= cutoff_date]
    mdf = mdf.set_index("date").reindex(dates_ev).reset_index()

    mv2 = pd.read_parquet(MACRO_V2_PARQ, columns=["date", "csi300_open", "csi300_close"]).sort_values("date")
    if cutoff_date:
        mv2 = mv2[mv2["date"] <= cutoff_date]
    mv2 = mv2[mv2["date"].isin(dates_ev)].sort_values("date").reset_index(drop=True)
    c_o = mv2["csi300_open"].to_numpy(np.float64)
    c_c = mv2["csi300_close"].to_numpy(np.float64)
    csi_ret = np.zeros(len(dates_ev), dtype=np.float64)
    if len(c_c) == len(dates_ev) and len(c_c) > 0:
        csi_ret[0] = c_c[0] / max(c_o[0], 1e-9) - 1.0
        if len(c_c) > 1:
            csi_ret[1:] = c_c[1:] / np.maximum(c_c[:-1], 1e-9) - 1.0

    valves = {
        "std": compute_cooling_valve_series(dates_ev, mdf, cutoff_date, 0.25, 0.35, 0.25, -0.35),
        "tight": compute_cooling_valve_series(dates_ev, mdf, cutoff_date, 0.30, 0.42, 0.30, -0.28),
        "loose": compute_cooling_valve_series(dates_ev, mdf, cutoff_date, 0.20, 0.28, 0.20, -0.42),
    }
    # Placebo valve: circular shift by 317 days (zero correlation with actual crashes, exact same tier marginal frequency!)
    valves["placebo"] = np.roll(valves["std"], 317)
    return mdf, csi_ret, valves


def _build_by_day_candidates(
    sig_df: pd.DataFrame,
    store: S3PanelStore,
    ks_mode: str = "NONE",
    apr_veto_col: str = "",
    oct_veto_col: str = "",
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Filter signal dataframe and group per signal day d_idx as compact (t_id, score) arrays (<10 MB)."""
    m = np.ones(len(sig_df), dtype=bool)
    if ks_mode == "FULL_PIT":
        m &= ~sig_df["ks_hard_full"].to_numpy(bool)
    elif ks_mode == "FUND_ONLY":
        m &= ~sig_df["ks_hard_fund"].to_numpy(bool)
    if apr_veto_col:
        m &= ~sig_df[apr_veto_col].to_numpy(bool)
    if oct_veto_col:
        m &= ~sig_df[oct_veto_col].to_numpy(bool)

    tkr_to_tid = {t: i for i, t in enumerate(store.ticker_vocab)}
    d_idx_s = sig_df.loc[m, "date"].map(store.date_to_idx)
    valid = d_idx_s.notna().to_numpy()
    d_arr = d_idx_s[valid].to_numpy(dtype=np.int32)
    t_arr = sig_df.loc[m, "ticker"].iloc[valid].map(tkr_to_tid).fillna(-1).to_numpy(dtype=np.int32)
    s_arr = sig_df.loc[m, "score"].iloc[valid].to_numpy(dtype=np.float64)

    ok_t = t_arr >= 0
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


def simulate_s3_portfolio(
    store: S3PanelStore,
    by_day: dict[int, tuple[np.ndarray, np.ndarray]],
    policy: SimPolicy,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Day-by-day zero-lookahead S3 portfolio simulator supporting E6/E0/MA exits, Mode C/B, slots, caps, swaps & macro valves."""
    cfg = policy.e6_cfg if policy.e6_cfg is not None else E6Config()
    c_rt = cfg.one_way_bps / 10000.0
    cols = store.cols
    n_dates = store.n_dates
    max_slots = max(1, int(policy.max_slots))
    base_slot_alloc = 1.0 / float(max_slots)

    # Pre-bind arrays for speed
    d_idx_col = store.d_idx
    adj_open_c = cols["adj_open"]
    adj_low_c = cols["adj_low"]
    adj_close_c = cols["adj_close"]
    raw_open_c = cols["raw_open"]
    raw_close_c = cols["raw_close"]
    prev_close_c = cols["prev_close"]
    zt_px_c = cols["zt_px"]
    dt_px_c = cols["dt_px"]
    unbuy_c = cols["unbuyable_open"]
    unsell_c = cols["unsellable_open"]
    has_trd_c = cols["has_trade"]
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
    pending_entries: list[dict[str, Any]] = []  # Queued at EOD d_i-1 for d_i open/close
    mode_c_orders: list[dict[str, Any]] = []    # Active T+1..T+3 Mode C pullback limit orders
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
            all_legs.append(lg)
        sa = float(p["orig_alloc"])
        blended = sum(lg["alloc_frac"] * lg["ret"] for lg in p_legs) / sa if sa > 0 else 0.0
        all_diags.append({
            "status": "OK",
            "parent_trade_id": p["parent_trade_id"],
            "ticker": p["ticker"],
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

    def _open_position(
        cand: dict[str, Any],
        ent_row: int,
        ent_d_idx: int,
        entry_px: float,
        slot_alloc: float,
        is_close_entry: bool = False,
    ) -> dict[str, Any]:
        nonlocal parent_id_seq
        parent_id_seq += 1
        sig_row = cand["sig_row"]
        return {
            "parent_trade_id": parent_id_seq,
            "ticker": cand["ticker"],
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
            "is_close_entry": is_close_entry,
        }

    for di in range(n_dates):
        d_str = str(store.dates_ev[di])

        # ------------------------------------------------------------------
        # STEP 1: Execute pending exits/trims & new entries at day di
        # ------------------------------------------------------------------
        still_positions: list[dict[str, Any]] = []
        swapped_out_today = 0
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
                        if p["pending_exit_reason"] == "VOLUNTARY_SWAP":
                            swapped_out_today += 1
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

        # Execute pending Mode C orders (T+2, T+3 checks)
        next_mode_c: list[dict[str, Any]] = []
        for mc in mode_c_orders:
            if di > mc["expires_d_idx"]:
                continue
            r_mc = _find_next_bar(store, mc["s_row"], mc["e_row"], di)
            if r_mc < 0 or int(d_idx_col[r_mc]) != di:
                if di < mc["expires_d_idx"]:
                    next_mode_c.append(mc)
                continue
            ao = float(adj_open_c[r_mc])
            al = float(adj_low_c[r_mc])
            lim_px = mc["limit_px"]
            rc = float(raw_close_c[r_mc])
            dtp = float(dt_px_c[r_mc])
            close_dt_lock = np.isfinite(dtp) and (rc <= dtp + 0.011)
            filled_px = np.nan
            if (not bool(unbuy_c[r_mc])) and (not bool(unsell_c[r_mc])) and np.isfinite(ao) and ao <= lim_px:
                filled_px = ao
            elif (not close_dt_lock) and np.isfinite(al) and al <= lim_px and al > 0:
                filled_px = lim_px

            if np.isfinite(filled_px) and filled_px > 0:
                new_p = _open_position(mc, r_mc, di, filled_px, mc["slot_alloc"])
                new_p["cur_row"] = r_mc
                positions.append(new_p)
            elif di < mc["expires_d_idx"]:
                next_mode_c.append(mc)
        mode_c_orders = next_mode_c

        # Execute queued signal candidates from EOD di-1 at day di (09:25 open or Mode B close or Mode C T+1)
        if pending_entries:
            # Determine how many slots were free at EOD di-1 (plus any successful voluntary swap exits today!)
            # Note: s3_exit_engine_v4 only uses slots already closed <= di-1 (so slots exiting at di open DO NOT refill on di open unless swapped!)
            slot_budget = pending_entries[0]["slot_budget"] + swapped_out_today
            # Track active tickers/sw2/super at day di (excluding those already closed before/at open, EXCEPT keep consistency with s3_exit_engine_v4!)
            held_tkrs = set(pending_entries[0]["held_tkrs_eod"])
            sw2_cnts = dict(pending_entries[0]["sw2_cnts_eod"])
            sup_cnts = dict(pending_entries[0]["sup_cnts_eod"])
            w_alloc = pending_entries[0]["slot_alloc"]

            filled_today = 0
            for cand in pending_entries:
                if filled_today >= slot_budget:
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

                em = policy.entry_mode
                prev_c = float(prev_close_c[ent_row])
                raw_o = float(raw_open_c[ent_row])
                raw_c = float(raw_close_c[ent_row])
                ztp = float(zt_px_c[ent_row])
                dtp = float(dt_px_c[ent_row])

                if em == "OPEN_RAW":
                    epx = float(adj_open_c[ent_row])
                    np_obj = _open_position(cand, ent_row, di, epx, w_alloc)
                    np_obj["cur_row"] = ent_row
                    positions.append(np_obj)
                    filled_today += 1
                    held_tkrs.add(tkr)
                    sw2_cnts[sw2] = sw2_cnts.get(sw2, 0) + 1
                    sup_cnts[sup] = sup_cnts.get(sup, 0) + 1
                elif em == "OPEN_SWEET":
                    if not _check_gap(tkr, prev_c, raw_o, policy.sweet_lo, policy.sweet_hi_10cm, policy.sweet_hi_20cm):
                        continue
                    epx = float(adj_open_c[ent_row])
                    np_obj = _open_position(cand, ent_row, di, epx, w_alloc)
                    np_obj["cur_row"] = ent_row
                    positions.append(np_obj)
                    filled_today += 1
                    held_tkrs.add(tkr)
                    sw2_cnts[sw2] = sw2_cnts.get(sw2, 0) + 1
                    sup_cnts[sup] = sup_cnts.get(sup, 0) + 1
                elif em in ("MODE_C_ALL", "MODE_C_20CM"):
                    gap = (raw_o / prev_c - 1.0) if (prev_c > 0 and np.isfinite(raw_o)) else 0.0
                    is20 = tkr.startswith(("30", "688")) or tkr.endswith(".BJ")
                    hi_lim = policy.sweet_hi_20cm if is20 else policy.sweet_hi_10cm
                    if gap < policy.sweet_lo:
                        continue
                    if gap <= hi_lim:
                        epx = float(adj_open_c[ent_row])
                        np_obj = _open_position(cand, ent_row, di, epx, w_alloc)
                        np_obj["cur_row"] = ent_row
                        positions.append(np_obj)
                        filled_today += 1
                        held_tkrs.add(tkr)
                        sw2_cnts[sw2] = sw2_cnts.get(sw2, 0) + 1
                        sup_cnts[sup] = sup_cnts.get(sup, 0) + 1
                    else:
                        if em == "MODE_C_20CM" and (not is20):
                            continue
                        # High-gap -> Mode C limit pullback order at adj_close[sig_row]*(1 + dip_y)
                        sig_ac = float(adj_close_c[cand["sig_row"]])
                        lim_px = sig_ac * (1.0 + policy.mode_c_dip_y)
                        al = float(adj_low_c[ent_row])
                        close_dt_lock = np.isfinite(dtp) and (raw_c <= dtp + 0.011)
                        if (not close_dt_lock) and np.isfinite(al) and al <= lim_px and al > 0:
                            np_obj = _open_position(cand, ent_row, di, lim_px, w_alloc)
                            np_obj["cur_row"] = ent_row
                            positions.append(np_obj)
                        else:
                            mode_c_orders.append({
                                **cand,
                                "limit_px": lim_px,
                                "slot_alloc": w_alloc,
                                "expires_d_idx": cand["sig_d_idx"] + policy.mode_c_max_days,
                            })
                        filled_today += 1
                        held_tkrs.add(tkr)
                        sw2_cnts[sw2] = sw2_cnts.get(sw2, 0) + 1
                        sup_cnts[sup] = sup_cnts.get(sup, 0) + 1
                elif em in ("MODE_B_CLOSE", "MODE_B_GENTLE"):
                    close_zt_lock = np.isfinite(ztp) and (raw_c >= ztp - 0.011)
                    close_dt_lock = np.isfinite(dtp) and (raw_c <= dtp + 0.011)
                    if close_zt_lock or close_dt_lock or (not np.isfinite(raw_c)):
                        continue
                    if em == "MODE_B_GENTLE" and prev_c > 0:
                        cc_r = raw_c / prev_c - 1.0
                        if cc_r < -0.01 or cc_r > 0.07:
                            continue
                    epx = float(adj_close_c[ent_row])
                    np_obj = _open_position(cand, ent_row, di, epx, w_alloc, is_close_entry=True)
                    np_obj["cur_row"] = ent_row
                    positions.append(np_obj)
                    filled_today += 1
                    held_tkrs.add(tkr)
                    sw2_cnts[sw2] = sw2_cnts.get(sw2, 0) + 1
                    sup_cnts[sup] = sup_cnts.get(sup, 0) + 1
            pending_entries = []

        # ------------------------------------------------------------------
        # STEP 2: Close positions on their final bar (last_row == cur_row) & evaluate EOD rules
        # ------------------------------------------------------------------
        next_positions: list[dict[str, Any]] = []
        for p in positions:
            row = p.get("cur_row", -1)
            if row < 0 or int(d_idx_col[row]) != di:
                # Stock suspended today -> stay open without EOD check on stale bar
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

            # If entered at Mode B close today, wait until next bar before running EOD exit? Or evaluate today?
            # Evaluate today's EOD only if not entered at close (since close entry literally just bought at EOD!)
            if p["is_close_entry"] and di == p["entry_d_idx"]:
                next_positions.append(p)
                continue

            # Step 3: EOD Exit Rules
            hold_days = di - p["entry_d_idx"] + 1
            close_px = float(adj_close_c[row])
            gain_unr = close_px / p["entry_px"] - 1.0 if p["entry_px"] > 0 else 0.0
            p["last_gain_unr"] = gain_unr

            if policy.exit_style == "E0" or cfg.mode == "E0_FIXED_HOLD":
                if hold_days >= cfg.max_hold_days:
                    p["pending_exit_reason"] = f"E0_HOLD_{cfg.max_hold_days}D"
            elif policy.exit_style == "PURE_MA20":
                ma20 = float(ma20_c[row])
                if np.isfinite(ma20) and close_px < ma20:
                    p["pending_exit_reason"] = "PURE_MA20_EXIT"
                elif hold_days >= cfg.max_hold_days:
                    p["pending_exit_reason"] = f"HORIZON_{cfg.max_hold_days}D"
            elif policy.exit_style == "PURE_MA30":
                ma30 = float(ma30_c[row])
                if np.isfinite(ma30) and close_px < ma30:
                    p["pending_exit_reason"] = "PURE_MA30_EXIT"
                elif hold_days >= cfg.max_hold_days:
                    p["pending_exit_reason"] = f"HORIZON_{cfg.max_hold_days}D"
            elif policy.exit_style == "PURE_MA60":
                ma60 = float(ma60_c[row])
                if np.isfinite(ma60) and close_px < ma60:
                    p["pending_exit_reason"] = "PURE_MA60_EXIT"
                elif hold_days >= cfg.max_hold_days:
                    p["pending_exit_reason"] = f"HORIZON_{cfg.max_hold_days}D"
            else:
                # Exact E6_STAGED_V4 state machine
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

                if not new_reason and policy.exit_on_any_ma30 and below_ma30:
                    new_reason = "NO_SHIELD_MA30_EXIT"
                if not new_reason and policy.exit_on_any_ma20 and below_ma20:
                    new_reason = "NO_SHIELD_MA20_EXIT"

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

            # Optional forced portfolio-level exits at EOD di -> execute di+1 open
            if (not p["pending_exit_reason"]) and di + 1 < n_dates:
                if policy.apr_force_exit_set is not None and (d_str, p["ticker"]) in policy.apr_force_exit_set:
                    p["pending_exit_reason"] = "W9_APR_GUILLOTINE_EXIT"
                elif policy.valve_force_exit_mode != "NONE" and policy.entry_weight_vec is not None:
                    w_next = float(policy.entry_weight_vec[di + 1])
                    if w_next <= 0.0:
                        if policy.valve_force_exit_mode == "TIER0_ALL":
                            p["pending_exit_reason"] = "W10A_VALVE_TIER0_EXIT"
                        elif policy.valve_force_exit_mode == "TIER0_NONLOCKED_25" and gain_unr < 0.25:
                            p["pending_exit_reason"] = "W10A_VALVE_TIER0_WEAK_EXIT"

            next_positions.append(p)
        positions = next_positions

        if di >= n_dates - 1:
            break

        # ------------------------------------------------------------------
        # STEP 3: Signal selection & Anti-churning swap at EOD di -> di+1
        # ------------------------------------------------------------------
        w_ent = float(policy.entry_weight_vec[di + 1]) if policy.entry_weight_vec is not None else 1.0
        cands_raw = by_day.get(di, [])
        active_count = len(positions) + len(mode_c_orders)

        # Voluntary swap logic (only if entry weight > 0 and swap_mode enabled)
        if policy.swap_mode != "NONE" and w_ent > 0.0 and cands_raw:
            do_swap = (policy.swap_mode == "DAILY") or (policy.swap_mode == "WEEKLY" and (di % 5 == 0))
            if do_swap:
                held_tkrs_now = {p["ticker"] for p in positions} | {mc["ticker"] for mc in mode_c_orders}
                swappable = [
                    p for p in positions
                    if (not p["pending_exit_reason"]) and (p.get("last_gain_unr", 0.0) < policy.swap_lock_gain)
                ]
                if swappable:
                    swappable.sort(key=lambda x: x["score"])
                    tids_c, scs_c = cands_raw
                    top_sc = None
                    for tid_c, sc_c in zip(tids_c, scs_c):
                        if store.ticker_vocab[int(tid_c)] not in held_tkrs_now:
                            top_sc = float(sc_c)
                            break
                    if top_sc is not None and (top_sc - swappable[0]["score"] >= policy.swap_barrier_pts):
                        swappable[0]["pending_exit_reason"] = "VOLUNTARY_SWAP"

        if w_ent <= 0.0 or active_count >= max_slots or (not cands_raw):
            continue

        held_tkrs_eod = {p["ticker"] for p in positions} | {mc["ticker"] for mc in mode_c_orders}
        sw2_cnts_eod: dict[str, int] = {}
        sup_cnts_eod: dict[str, int] = {}
        for p in positions:
            sw2_cnts_eod[p["sw2"]] = sw2_cnts_eod.get(p["sw2"], 0) + 1
            sup_cnts_eod[p["super"]] = sup_cnts_eod.get(p["super"], 0) + 1
        for mc in mode_c_orders:
            sw2_cnts_eod[mc["sw2"]] = sw2_cnts_eod.get(mc["sw2"], 0) + 1
            sup_cnts_eod[mc["super"]] = sup_cnts_eod.get(mc["super"], 0) + 1

        slot_budget = max_slots - active_count
        slot_alloc = base_slot_alloc * w_ent

        q_list: list[dict[str, Any]] = []
        tids_c, scs_c = cands_raw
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
            q_list.append({
                "ticker": tkr,
                "score": float(sc_c),
                "sw1": w1,
                "sw2": w2,
                "super": sw1_to_super(w1),
                "s_row": sl[0],
                "e_row": sl[1],
                "sig_row": sig_r,
                "sig_d_idx": di,
                "signal_date": d_str,
                "slot_budget": slot_budget,
                "slot_alloc": slot_alloc,
                "held_tkrs_eod": held_tkrs_eod,
                "sw2_cnts_eod": sw2_cnts_eod,
                "sup_cnts_eod": sup_cnts_eod,
            })
        pending_entries = q_list

    legs_df = pd.DataFrame(all_legs)
    diags_df = pd.DataFrame(all_diags)
    nav_df = build_daily_nav_from_legs_custom(store, legs_df, one_way_bps=cfg.one_way_bps, has_special_entries=(policy.entry_mode in ("MODE_C_ALL", "MODE_C_20CM", "MODE_B_CLOSE", "MODE_B_GENTLE")))
    return legs_df, diags_df, nav_df


def build_daily_nav_from_legs_custom(
    store: S3PanelStore,
    legs_df: pd.DataFrame,
    one_way_bps: float = 30.0,
    has_special_entries: bool = False,
) -> pd.DataFrame:
    """Fast exact daily MTM NAV; matches s3_exit_engine_v4.build_daily_nav_from_legs 100% when using open entries."""
    if not has_special_entries:
        return build_daily_nav_from_legs(store, legs_df, one_way_bps=one_way_bps)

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

    for row in legs_df.itertuples(index=False):
        tkr = str(row.ticker)
        sl = store.ticker_slices.get(tkr)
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
        if alloc <= 0:
            continue
        px_e = float(row.entry_px)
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

    return pd.DataFrame({
        "date": dates,
        "ret": daily_ret,
        "nav": np.cumprod(1.0 + daily_ret),
        "exposure": daily_gross_exp,
    })


def _window_stats(dates: np.ndarray, rs: np.ndarray, rc: np.ndarray, exp: np.ndarray, d0: str, d1: str) -> dict:
    m = (dates >= d0) & (dates <= d1)
    if not m.any():
        return {"ret_pct": 0.0, "cagr_pct": 0.0, "excess_cagr_pct": 0.0, "excess_ret_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0, "sharpe": 0.0, "avg_exp_pct": 0.0}
    rs_w = rs[m]
    rc_w = rc[m]
    ns = np.cumprod(1.0 + rs_w)
    nc = np.cumprod(1.0 + rc_w)
    yrs = len(rs_w) / 252.0
    tot_s = (float(ns[-1]) - 1.0) * 100.0
    tot_c = (float(nc[-1]) - 1.0) * 100.0
    cagr_s = (float(ns[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if yrs > 0.25 else tot_s
    cagr_c = (float(nc[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if yrs > 0.25 else tot_c
    pk = np.maximum.accumulate(np.concatenate([[1.0], ns]))
    mdd = float(np.min(np.concatenate([[1.0], ns]) / pk - 1.0)) * 100.0
    calmar = (cagr_s / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    vol = float(np.std(rs_w, ddof=1) * np.sqrt(252.0)) if len(rs_w) > 1 else 0.0
    sharpe = float((np.mean(rs_w) * 252.0) / vol) if vol > 1e-12 else 0.0
    return {
        "ret_pct": round(tot_s, 2),
        "cagr_pct": round(cagr_s, 2),
        "csi300_ret_pct": round(tot_c, 2),
        "csi300_cagr_pct": round(cagr_c, 2),
        "excess_ret_pct": round(tot_s - tot_c, 2),
        "excess_cagr_pct": round(cagr_s - cagr_c, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 3),
        "sharpe": round(sharpe, 3),
        "avg_exp_pct": round(float(np.mean(exp[m]) * 100.0), 1),
    }


def evaluate_ledger(
    store: S3PanelStore,
    legs_df: pd.DataFrame,
    diags_df: pd.DataFrame,
    nav30_df: pd.DataFrame,
    csi_ret: np.ndarray,
    config_id: str,
    group_tag: str = "",
    has_special_entries: bool = False,
) -> dict[str, Any]:
    """Compute complete D15 / IS / OOS / 4-Bears / 30&80bps / ex_top2 / Sell-Fly evaluation row."""
    dates = store.dates_ev.astype(str)
    r30 = nav30_df["ret"].to_numpy(np.float64)
    exp = nav30_df["exposure"].to_numpy(np.float64)

    # 80bps stress
    if legs_df.empty:
        r80 = np.zeros_like(r30)
        ex2_10y_cagr = 0.0
        ex2_10y_ex = -_window_stats(dates, r30, csi_ret, exp, "2016-01-01", "2026-12-31")["csi300_cagr_pct"]
        ex2_oos_cagr = 0.0
        ex2_oos_ex = -_window_stats(dates, r30, csi_ret, exp, "2024-01-01", "2026-12-31")["csi300_cagr_pct"]
        sell_fly_60 = 0.0
        sell_fly_20 = 0.0
    else:
        sub80 = legs_df.copy()
        sub80["ret"] = (sub80["exit_px"].to_numpy(np.float64) / sub80["entry_px"].to_numpy(np.float64)) * (1.0 - 0.0080) - 1.0
        nav80_df = build_daily_nav_from_legs_custom(store, sub80, one_way_bps=80.0, has_special_entries=has_special_entries)
        r80 = nav80_df["ret"].to_numpy(np.float64)

        # ex_top2 at 30bps
        contrib = legs_df.assign(wr=legs_df["alloc_frac"] * legs_df["ret"]).groupby("ticker")["wr"].sum().sort_values(ascending=False)
        top2 = contrib.head(2).index.tolist()
        sub_ex2 = legs_df[~legs_df["ticker"].isin(top2)].copy()
        nav_ex2 = build_daily_nav_from_legs_custom(store, sub_ex2, one_way_bps=30.0, has_special_entries=has_special_entries)
        r_ex2 = nav_ex2["ret"].to_numpy(np.float64)
        w_ex2_10 = _window_stats(dates, r_ex2, csi_ret, exp, "2016-01-01", "2026-12-31")
        w_ex2_oos = _window_stats(dates, r_ex2, csi_ret, exp, "2024-01-01", "2026-12-31")
        ex2_10y_cagr = w_ex2_10["cagr_pct"]
        ex2_10y_ex = w_ex2_10["excess_cagr_pct"]
        ex2_oos_cagr = w_ex2_oos["cagr_pct"]
        ex2_oos_ex = w_ex2_oos["excess_cagr_pct"]

        # Sell-fly rates (post-exit max rally >= +30% within 20d/60d)
        ac_col = store.cols["adj_close"]
        d_to_i = store.date_to_idx
        fly60 = eval60 = fly20 = eval20 = 0
        for row in legs_df.itertuples(index=False):
            if str(row.reason) in ("EOD_OPEN", "DELIST_END", "VOLUNTARY_SWAP"):
                continue
            sl = store.ticker_slices.get(str(row.ticker))
            if sl is None:
                continue
            di_x = d_to_i.get(str(row.exit_date), -1)
            if di_x < 0:
                continue
            rx = _find_next_bar(store, sl[0], sl[1], di_x)
            if rx < 0:
                continue
            ex_px = float(row.exit_px)
            if ex_px <= 0 or not np.isfinite(ex_px):
                continue
            if rx + 20 < sl[1]:
                eval20 += 1
                if float(np.max(ac_col[rx + 1 : rx + 21]) / ex_px - 1.0) >= 0.30:
                    fly20 += 1
            if rx + 60 < sl[1]:
                eval60 += 1
                if float(np.max(ac_col[rx + 1 : rx + 61]) / ex_px - 1.0) >= 0.30:
                    fly60 += 1
        sell_fly_60 = round(fly60 / max(eval60, 1) * 100.0, 2)
        sell_fly_20 = round(fly20 / max(eval20, 1) * 100.0, 2)

    w_10y = _window_stats(dates, r30, csi_ret, exp, "2016-01-01", "2026-12-31")
    w_is = _window_stats(dates, r30, csi_ret, exp, "2016-01-01", "2023-12-31")
    w_oos24 = _window_stats(dates, r30, csi_ret, exp, "2024-01-01", "2026-12-31")
    w_oos25 = _window_stats(dates, r30, csi_ret, exp, "2025-01-01", "2026-12-31")
    w80_10y = _window_stats(dates, r80, csi_ret, exp, "2016-01-01", "2026-12-31")
    w80_is = _window_stats(dates, r80, csi_ret, exp, "2016-01-01", "2023-12-31")
    w80_oos24 = _window_stats(dates, r80, csi_ret, exp, "2024-01-01", "2026-12-31")

    b1 = _window_stats(dates, r30, csi_ret, exp, "2018-01-02", "2018-12-28")
    b2 = _window_stats(dates, r30, csi_ret, exp, "2022-01-04", "2022-12-30")
    b3 = _window_stats(dates, r30, csi_ret, exp, "2023-07-03", "2024-06-28")
    b4 = _window_stats(dates, r30, csi_ret, exp, "2026-09-01", "2026-12-31")

    n_par = int(len(diags_df)) if not diags_df.empty else 0
    wr = round(float((diags_df["blended_ret"] > 0).mean() * 100.0), 2) if n_par else 0.0
    mret = round(float(diags_df["blended_ret"].mean() * 100.0), 2) if n_par else 0.0
    hmed = float(diags_df["hold_days"].median()) if n_par else 0.0
    hmean = round(float(diags_df["hold_days"].mean()), 1) if n_par else 0.0
    trim_r = round(float(diags_df["is_trimmed"].mean() * 100.0), 2) if n_par else 0.0

    return {
        "group": group_tag,
        "config_id": config_id,
        "n_parent": n_par,
        "n_legs": int(len(legs_df)),
        "wr_pct": wr,
        "mean_ret_pct": mret,
        "hold_med": hmed,
        "hold_mean": hmean,
        "trim_pct": trim_r,
        "sell_fly_60d_pct": sell_fly_60,
        "sell_fly_20d_pct": sell_fly_20,
        # 10Y / IS / OOS24 / OOS25 (30bps)
        "is_cagr": w_is["cagr_pct"],
        "is_ex_cagr": w_is["excess_cagr_pct"],
        "is_mdd": w_is["mdd_pct"],
        "is_calmar": w_is["calmar"],
        "oos24_cagr": w_oos24["cagr_pct"],
        "oos24_ex_cagr": w_oos24["excess_cagr_pct"],
        "oos24_mdd": w_oos24["mdd_pct"],
        "oos24_calmar": w_oos24["calmar"],
        "oos25_cagr": w_oos25["cagr_pct"],
        "oos25_ex_cagr": w_oos25["excess_cagr_pct"],
        "oos25_mdd": w_oos25["mdd_pct"],
        "oos25_calmar": w_oos25["calmar"],
        "y10_cagr": w_10y["cagr_pct"],
        "y10_ex_cagr": w_10y["excess_cagr_pct"],
        "y10_mdd": w_10y["mdd_pct"],
        "y10_calmar": w_10y["calmar"],
        "y10_sharpe": w_10y["sharpe"],
        "avg_exp_pct": w_10y["avg_exp_pct"],
        # 80bps & ex_top2
        "bps80_is_cagr": w80_is["cagr_pct"],
        "bps80_oos24_cagr": w80_oos24["cagr_pct"],
        "bps80_oos24_ex": w80_oos24["excess_cagr_pct"],
        "bps80_10y_cagr": w80_10y["cagr_pct"],
        "bps80_10y_ex": w80_10y["excess_cagr_pct"],
        "ex_top2_10y_cagr": ex2_10y_cagr,
        "ex_top2_10y_ex": ex2_10y_ex,
        "ex_top2_oos24_cagr": ex2_oos_cagr,
        "ex_top2_oos24_ex": ex2_oos_ex,
        # 4 Bears
        "b18_ret": b1["ret_pct"],
        "b18_mdd": b1["mdd_pct"],
        "b22_ret": b2["ret_pct"],
        "b22_mdd": b2["mdd_pct"],
        "b23_24_ret": b3["ret_pct"],
        "b23_24_mdd": b3["mdd_pct"],
        "b26q4_ret": b4["ret_pct"],
        "b26q4_mdd": b4["mdd_pct"],
    }

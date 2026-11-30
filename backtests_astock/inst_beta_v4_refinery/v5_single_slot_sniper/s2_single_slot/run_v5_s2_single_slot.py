#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_v5_s2_single_slot.py
InstBeta V5 Strategy 2: Single-Slot 100% Full-Position Sub-Beta Mainline Sniper (`V5_S2_SINGLE_SLOT`).

Architecture & Non-Negotiable Redlines:
  1. Single-slot 100% concentration (`max_slots = 1, alloc_frac = 1.0`, Top-1 ranked candidate only).
  2. Zero tight mechanical price stop-loss (`-8%/-10%/-12%`), zero short-cycle timer loss-cut (`15/18/20d`).
  3. Zero tumors (`TMT_OVERSOLD_REV_TECH`, `ASYM_BASE_18d/20d`, `MODE_3_*` excised completely).
  4. Minimal 4 IS-locked first-principles factors (`pm_fund`, `val_scis`, `nf_anti`, `sec_sc`), locked strictly on `IS 2016-2023`.
  5. Strict isolated `--phase` execution keeping every subprocess peak RSS < 1.8 GB (`OMP_NUM_THREADS=1`, `mmap_mode="r"`).
  6. ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, close / qfq_factor.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S2_ROOT = REFINERY / "s2_subbeta_rotation"
FRONTIER_DIR = S2_ROOT / "a2_w2_frontier"
SEAL_DIR = S2_ROOT / "s2_v4_final_seal"
W1B_DIR = S2_ROOT / "a2_w1b_regime_and_defense"
STAGE4_DIR = REFINERY / "stage4_cross_strategy_synergy/s1_x_s2_factor_meeting"
AUDIT_DIR = REFINERY / "shared_audit_engine"
OUT_DIR = REFINERY / "v5_single_slot_sniper/s2_single_slot"

W1A_PARQ = S2_ROOT / "w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
W1B_REG_PARQ = W1B_DIR / "s2_4state_regime_2016_2026_pit.parquet"
SW_PIT_PARQ = REFINERY / "shared_audit_engine"
PATCH_SW_PARQ = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/patch_cache/sw_2021_pit_clean.parquet"
TODAY_FEAT_PARQ = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"
V4_PILLAR_DIR = SEAL_DIR / "_cache_pillars_v4"
V4_SEALED_TRADES = SEAL_DIR / "s2_v4_final_trades_10y.csv"
EXEC_STATS_JSON = REFINERY / "research_track/wave10_portfolio_and_execution/entry_microstructure_stats.json"

for _p in (FRONTIER_DIR, SEAL_DIR, STAGE4_DIR, AUDIT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CONFIG_ID = "V5_S2_SINGLE_SLOT"
LOCKED_SPEC = {
    "config_id": CONFIG_ID,
    "locked_exclusively_on": "IS 2016-01-04 to 2023-12-31 (cutoff_date='2023-12-31')",
    "max_slots": 1,
    "alloc_frac": 1.0,
    "weights": {"pm_fund": 1.0, "val_scis": 0.6, "nf_anti": 0.5, "sec_sc": 0.5},
    "sc_min": 0.84,
    "all_a60_max": 0.65,
    "c300_r20_min": 0.00,
    "pma_min": 0.38,
    "pma_max": 0.75,
    "amtr_max": 1.50,
    "allow_pol": True,
    "pe_min": 0.0,
    "pe_max": 90.0,
    "r5_max": 0.06,
    "r20_max": 0.18,
    "gap_min": -0.02,
    "gap_max_10cm": 0.02,
    "gap_max_20cm": 0.04,
    "climax_min": 0.18,
    "ratch_trig": 0.15,
    "ratch_keep": 0.65,
    "arm_peak": 0.18,
    "profit_ma": "MA30",
    "max_hold": 52,
    "sec_brk_pat": 28,
    "sec_brk_pma": 0.35,
    "cooldown_days": 5,
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _daily_ret_from_nav(nav: np.ndarray) -> np.ndarray:
    r = np.empty_like(nav, dtype=np.float64)
    r[0] = nav[0] - 1.0
    r[1:] = nav[1:] / np.maximum(nav[:-1], 1e-12) - 1.0
    return r


def build_sec_sc_mat(env) -> np.ndarray:
    """Strictly causal SW2/SW3 W1A institutional subsector rotation heat matrix (T, N) in float16."""
    T, N = env.T, env.N
    sec_sc = np.zeros((T, N), dtype=np.float16)
    sw2_des20 = np.nan_to_num(env.w1a_sw2["desoe_strength_20d"], nan=0.0)
    sw3_des20 = np.nan_to_num(env.w1a_sw3["desoe_strength_20d"], nan=0.0)
    sw2_pmac5 = np.nan_to_num(env.w1a_sw2["pct_above_ma20_chg5d"], nan=0.0)
    sw2_fl120 = np.nan_to_num(env.w1a_sw2["flash_share_120d"], nan=0.0)
    sw2_ovsh = np.nan_to_num(env.w1a_sw2["overnight_share"], nan=0.0)
    sw2_brfc = np.nan_to_num(env.w1a_sw2["broker_first_cov_share"], nan=0.0)
    sw2_l3 = np.nan_to_num(env.w1a_sw2["inst_lead_minus_retail_lag_3layer"], nan=0.0)
    sw2_gold = np.nan_to_num(env.w1a_sw2["early_inst_golden_flag"], nan=0.0)
    k2_len, k3_len = sw2_des20.shape[1], sw3_des20.shape[1]
    unk2, unk3 = env.sv["unk2"], env.sv["unk3"]
    for t in range(T):
        s2i = np.clip(env.sw2[t], 0, k2_len - 1)
        h2 = (env.sw2[t] >= 0) & (env.sw2[t] != unk2)
        s3i = np.clip(env.sw3[t], 0, k3_len - 1)
        h3 = (env.sw3[t] >= 0) & (env.sw3[t] != unk3)
        sec_sc[t] = (
            0.35 * np.clip(np.where(h2, sw2_des20[t, s2i], 0.0) * 3.0, -0.5, 1.5)
            + 0.20 * np.clip(np.where(h3, sw3_des20[t, s3i], 0.0) * 3.0, -0.5, 1.5)
            + 0.15 * np.clip(np.where(h2, sw2_pmac5[t, s2i], 0.0) * 4.0, -0.3, 0.8)
            + 0.25 * np.clip(np.where(h2, sw2_l3[t, s2i], 0.0), -0.5, 1.5)
            + 0.20 * np.where(h2, sw2_gold[t, s2i], 0.0)
            + 0.15 * np.clip(np.where(h2, sw2_brfc[t, s2i], 0.0) * 5.0, 0.0, 1.0)
            + 0.15 * np.clip(np.where(h2, sw2_fl120[t, s2i], 0.0) * 40.0, 0.0, 1.0)
            + 0.10 * np.clip(np.where(h2, sw2_ovsh[t, s2i], 0.0) * 2.0, 0.0, 0.8)
        ).astype(np.float16)
    return sec_sc


def simulate_v5_s2(
    env,
    sec_sc_mat: np.ndarray,
    pol_win20: np.ndarray,
    ks_cache,
    *,
    weights: dict | None = None,
    sc_min: float = 0.84,
    bps: int = 30,
    all_a60_max: float = 0.65,
    c300_r20_min: float = 0.00,
    pma_min: float = 0.38,
    pma_max: float = 0.75,
    amtr_max: float = 1.50,
    allow_pol: bool = True,
    disable_regime_valve: bool = False,
    climax_min: float = 0.18,
    ratch_trig: float | None = 0.15,
    ratch_keep: float = 0.65,
    arm_peak: float = 0.18,
    max_hold: int = 52,
    sec_brk_pat: int = 28,
    sec_brk_pma: float = 0.35,
    mech_sl: float | None = None,
    mech_asym_d: int | None = None,
    max_t: int | None = None,
    config_id: str = CONFIG_ID,
) -> dict:
    from s2_frontier_env import cost_pair
    from s2_frontier_engine import _eval_w6_and_ind

    if weights is None:
        weights = dict(LOCKED_SPEC["weights"])
    bc, sc_cost = cost_pair(bps)
    dates = env.dates
    sw2_names = env.sv["sw2"]
    sw2_pma20 = env.w1a_sw2["pct_above_ma20"]
    sw2_des20 = env.w1a_sw2["desoe_strength_20d"]
    sw2_sr20 = env.w1a_sw2["ex_top3_ew_ret_20d"]
    sw2_n2y = env.w1a_sw2["n_stocks_amt20_ge2y"]
    sw2_esc = env.w1a_sw2["ind_rep_crowding_escape_alarm"]
    sw2_p95 = env.w1a_sw2["ind_rep_crowding_p95_flag"]
    sw2_rlag = env.w1a_sw2["retail_lag_pct_rank"]

    T_lim = env.T if max_t is None else min(env.T, int(max_t))
    pos = None
    trades = []
    cooldown = {}
    nav = np.ones(T_lim, dtype=np.float64)
    port_ret = np.zeros(T_lim, dtype=np.float64)
    alloc = np.zeros(T_lim, dtype=np.float64)
    nav_cur = 1.0

    for t in range(T_lim):
        d_cur = str(dates[t])
        day_factor = 1.0

        # 1. Execute pending exit at T open (with DtDefer on limit-down/suspended)
        if t > 0 and pos is not None and pos["pending_exit"]:
            j = pos["j"]
            li = int(env.last_idx[j])
            can_sell = bool(env.sell_ok[t, j])
            if can_sell or (li >= 0 and t >= li):
                px_x = (
                    float(env.ao[t, j])
                    if (can_sell and np.isfinite(env.ao[t, j]) and env.ao[t, j] > 0)
                    else float(env.ac_ff[min(t, max(0, li)), j])
                )
                rsn = (
                    pos["exit_reason"]
                    if (can_sell and np.isfinite(env.ao[t, j]) and env.ao[t, j] > 0)
                    else "DELIST_END"
                )
                px_net = px_x * (1.0 - sc_cost)
                day_factor *= px_net / max(pos["prev_val"], 1e-12)
                trades.append({
                    "config_id": config_id,
                    "signal_date": str(dates[pos["sig_t"]]),
                    "entry_date": str(dates[pos["entry_t"]]),
                    "exit_date": d_cur,
                    "ticker": str(env.tickers[j]),
                    "c6": str(env.codes[j]),
                    "sw2_raw": pos["sw2"],
                    "state": pos["state"],
                    "hold_days": int(t - pos["entry_t"]),
                    "dt_defer_days": int(pos["dt_defer_days"]),
                    "reason": rsn,
                    "ret": float(px_net / pos["entry_px"] - 1.0),
                    "peak_ret": float(pos["peak_ret"]),
                    "score": float(pos["score"]),
                    "alloc_frac": 1.0,
                })
                cooldown[j] = t + 5
                pos = None
            else:
                pos["dt_defer_days"] += 1
                px_c = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else pos["prev_val"]
                day_factor *= px_c / max(pos["prev_val"], 1e-12)
                pos["prev_val"] = px_c
                alloc[t] = 1.0

        # Final EOD MTM on T_lim - 1
        if t == T_lim - 1:
            if pos is not None:
                j = pos["j"]
                px_c = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else pos["prev_val"]
                px_net = px_c * (1.0 - sc_cost)
                day_factor *= px_net / max(pos["prev_val"], 1e-12)
                alloc[t] = 1.0
                trades.append({
                    "config_id": config_id,
                    "signal_date": str(dates[pos["sig_t"]]),
                    "entry_date": str(dates[pos["entry_t"]]),
                    "exit_date": d_cur,
                    "ticker": str(env.tickers[j]),
                    "c6": str(env.codes[j]),
                    "sw2_raw": pos["sw2"],
                    "state": pos["state"],
                    "hold_days": int(t - pos["entry_t"] + 1),
                    "dt_defer_days": int(pos["dt_defer_days"]),
                    "reason": "EOD_OPEN",
                    "ret": float(px_net / pos["entry_px"] - 1.0),
                    "peak_ret": float(pos["peak_ret"]),
                    "score": float(pos["score"]),
                    "alloc_frac": 1.0,
                })
                pos = None
            port_ret[t] = day_factor - 1.0
            nav_cur *= day_factor
            nav[t] = nav_cur
            break

        # 2. Entry at T open using strictly <= T-1 close signals (t_sig = t - 1 < 2647)
        if t > 0 and pos is None and t - 1 < 2647:
            st = str(env.states[t])
            is_pol = bool(pol_win20[t - 1])
            if disable_regime_valve:
                ok_st = True
            elif env.all_a_ab60_t1[t] > all_a60_max:
                ok_st = False
            else:
                ok_st = False
                if st == "STATE_1_UNIPOLAR_MAINLINE":
                    ok_st = (env.csi300_r20_t1[t] >= c300_r20_min) or (allow_pol and is_pol and env.csi300_r20_t1[t] >= -0.05)
                elif st == "STATE_2_FAST_ROTATION":
                    if env.csi300_ab60_t1[t] == 1.0 and env.csi300_r20_t1[t] >= c300_r20_min:
                        ok_st = True
                    elif allow_pol and is_pol and env.csi300_r20_t1[t] >= -0.05:
                        ok_st = True

            if ok_st:
                t_sig = t - 1
                d_sig = str(dates[t_sig])
                in_apr = ("03-25" <= d_sig[5:10] <= "04-30")
                cands = np.flatnonzero(env.sig_liq[t_sig] & env.buy_ok[t])
                if len(cands) > 0:
                    cands = np.array([c for c in cands if cooldown.get(int(c), -1) <= t], dtype=np.int32)
                if len(cands) > 0:
                    ao_c, ac_p = env.ao[t, cands], env.ac_ff[t_sig, cands]
                    gap = np.where((ac_p > 0) & np.isfinite(ao_c), ao_c / ac_p - 1.0, 999.0)
                    is_20 = env.is_kcb[cands] | (env.is_cyb[cands] & (t >= env.i20_ev))
                    gap_ok = (gap >= -0.02) & (gap <= np.where(is_20, 0.04, 0.02))
                    s2i = np.clip(env.sw2[t_sig, cands], 0, sw2_n2y.shape[1] - 1)
                    has_s2 = (env.sw2[t_sig, cands] >= 0) & (env.sw2[t_sig, cands] != env.sv["unk2"])
                    pma_v = np.where(has_s2, np.nan_to_num(sw2_pma20[t_sig, s2i], nan=0.5), 0.5)
                    no_oh = (
                        (np.where(has_s2, np.nan_to_num(sw2_esc[t_sig, s2i], nan=0.0), 0.0) < 1.0)
                        & (~((np.where(has_s2, np.nan_to_num(sw2_p95[t_sig, s2i], nan=0.0), 0.0) >= 1.0) & (np.where(has_s2, np.nan_to_num(sw2_rlag[t_sig, s2i], nan=0.5), 0.5) >= 0.70)))
                        & (np.where(has_s2, np.nan_to_num(sw2_rlag[t_sig, s2i], nan=0.5), 0.5) < 0.88)
                        & (np.where(has_s2, np.nan_to_num(sw2_n2y[t_sig, s2i], nan=0.0), 0.0) >= 3)
                        & (pma_v >= pma_min)
                        & (pma_v <= pma_max)
                        & (np.where(has_s2, np.nan_to_num(sw2_sr20[t_sig, s2i], nan=0.0), 0.0) <= 0.22)
                    )
                    amtr_v = np.nan_to_num(env.w6["amt_ratio_20d"][t_sig, cands], nan=1.0) if t_sig < 2647 else np.ones(len(cands))
                    pe_v = env.pe[t_sig, cands]
                    r20_v = np.nan_to_num(env.r20[t_sig, cands], nan=0.0)
                    r5_v = np.nan_to_num(env.r5[t_sig, cands], nan=0.0)
                    cands = cands[
                        gap_ok
                        & no_oh
                        & (amtr_v <= amtr_max)
                        & (pe_v > 0.0)
                        & (pe_v < 90.0)
                        & env.ab20[t_sig, cands]
                        & (r5_v <= 0.06)
                        & (r20_v <= 0.18)
                    ]
                if len(cands) > 0:
                    sc = np.zeros(len(cands), dtype=np.float64)
                    for pnm, pw in weights.items():
                        if pw == 0:
                            continue
                        if pnm == "sec_sc":
                            sc += pw * np.asarray(sec_sc_mat[t_sig, cands], np.float64)
                        elif pnm == "d7_cat":
                            if t_sig >= env.i21_ev:
                                sc += pw * np.asarray(env.pillars[pnm][t_sig, cands], np.float64)
                        else:
                            sc += pw * np.asarray(env.pillars[pnm][t_sig, cands], np.float64)
                    m = sc >= sc_min
                    if np.any(m):
                        sj, ss = cands[m], sc[m]
                        o = np.argsort(-ss, kind="mergesort")
                        for cj, scv in zip(sj[o], ss[o]):
                            cj = int(cj)
                            c6 = str(env.codes[cj])
                            if in_apr and ks_cache.is_april_pure_story_trap(d_sig, c6):
                                continue
                            if ks_cache.is_hard_kill(d_sig, c6):
                                continue
                            ao_e = float(env.ao[t, cj])
                            if not np.isfinite(ao_e) or ao_e <= 0:
                                continue
                            epx = ao_e * (1.0 + bc)
                            sid = int(env.sw2[t_sig, cj])
                            pos = {
                                "j": cj,
                                "sig_t": t_sig,
                                "entry_t": t,
                                "entry_px": epx,
                                "prev_val": epx,
                                "peak_c": float(env.ac_ff[t, cj]) if np.isfinite(env.ac_ff[t, cj]) else ao_e,
                                "peak_ret": 0.0,
                                "dt_defer_days": 0,
                                "pending_exit": False,
                                "exit_reason": "",
                                "sw2": str(sw2_names[sid]) if 0 <= sid < len(sw2_names) else "未知",
                                "state": st,
                                "score": float(scv),
                            }
                            break

        # 3. EOD MTM for held position
        if pos is not None:
            alloc[t] = 1.0
            j = pos["j"]
            c_t = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else pos["prev_val"]
            day_factor *= c_t / max(pos["prev_val"], 1e-12)
            pos["prev_val"] = c_t
            if c_t > pos["peak_c"]:
                pos["peak_c"] = c_t
            cur_r = c_t / pos["entry_px"] - 1.0
            if cur_r > pos["peak_ret"]:
                pos["peak_ret"] = cur_r

        port_ret[t] = day_factor - 1.0
        nav_cur *= day_factor
        nav[t] = nav_cur

        # 4. EOD exit trigger check (queued for T+1 open)
        if pos is not None and not pos["pending_exit"]:
            j = pos["j"]
            li = int(env.last_idx[j])
            if li >= 0 and t >= li - 1 and li < T_lim - 1:
                pos["pending_exit"], pos["exit_reason"] = True, "DELIST_END"
                continue
            hold_d = t - pos["entry_t"] + 1
            c_t = float(env.ac_ff[t, j])
            ret_c = c_t / pos["entry_px"] - 1.0
            peak_r = pos["peak_ret"]
            trig, rsn = False, ""

            # (a) Holding-period fundamental/notice hard kill
            if ks_cache.is_hard_kill(d_cur, str(env.codes[j])):
                trig, rsn = True, "EXIT_A_KS_HOLD"
            # Optional ablation traps (NEVER active in locked V5-S2!)
            if not trig and mech_sl is not None and ret_c <= mech_sl:
                trig, rsn = True, f"MECH_SL_{int(mech_sl * 100)}"
            if not trig and mech_asym_d is not None and hold_d >= mech_asym_d and ret_c < 0:
                trig, rsn = True, f"MECH_ASYM_{mech_asym_d}d"
            # (b) High-profit euphoria / crowding climax escape
            if not trig and ret_c >= climax_min:
                hit, hr = _eval_w6_and_ind(env, t, j, ret_c, c_t, True, True)
                if hit:
                    trig, rsn = True, f"EXIT_B_{hr}"
            # (c) Post-profit ratchet & wide MA30 trend guard
            if not trig and ratch_trig is not None and peak_r >= ratch_trig and ret_c <= peak_r * ratch_keep:
                trig, rsn = True, "EXIT_C_RATCHET"
            if not trig and peak_r >= arm_peak and not env.ab30[t, j]:
                trig, rsn = True, "EXIT_C_MA30"
            # (d) Wide mainline cycle completion or subsector trend collapse
            if not trig:
                if hold_d >= max_hold:
                    trig, rsn = True, f"EXIT_D_MAX_{max_hold}d"
                elif hold_d >= sec_brk_pat:
                    sid = int(env.sw2[t, j])
                    if 0 <= sid < sw2_pma20.shape[1]:
                        sp = float(np.nan_to_num(sw2_pma20[t, sid], nan=0.5))
                        sd = float(np.nan_to_num(sw2_des20[t, sid], nan=0.0))
                        if sp < sec_brk_pma and sd < 0.0 and not env.ab30[t, j]:
                            trig, rsn = True, "EXIT_D_SEC_BRK"
            if trig:
                pos["pending_exit"], pos["exit_reason"] = True, rsn

    c300_ret = np.empty(T_lim, dtype=np.float64)
    c300_ret[0] = env.csi300_close[0] / max(env.csi300_open[0], 1e-9) - 1.0
    if T_lim > 1:
        c300_ret[1:] = env.csi300_close[1:T_lim] / np.maximum(env.csi300_close[:T_lim - 1], 1e-9) - 1.0
    nav_df = pd.DataFrame({
        "date": [str(x) for x in dates[:T_lim]],
        "port_ret": port_ret,
        "nav": nav,
        "alloc": alloc,
        "csi300_ret": c300_ret,
        "csi300_nav": np.cumprod(1.0 + c300_ret),
    })
    return {"nav": nav, "nav_df": nav_df, "trades": pd.DataFrame(trades), "alloc": alloc}


def _enrich_trades(tr: pd.DataFrame, env) -> pd.DataFrame:
    if tr.empty:
        return tr
    import v4_universal_double_audit as uda

    tr = tr.copy()
    feat_names = pd.read_parquet(TODAY_FEAT_PARQ, columns=["c6", "name"])
    feat_names["c6"] = feat_names["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
    name_map = dict(zip(feat_names["c6"], feat_names["name"]))
    tr["name"] = tr["c6"].map(lambda c: str(name_map.get(str(c).zfill(6), c)))

    tr = uda._attach_causal_sw(tr)
    tr["sw1"] = tr["_causal_sw1"]
    tr["sw2"] = np.where(tr["_causal_sw2"].isin(["未知", ""]), tr["sw2_raw"], tr["_causal_sw2"])
    tr = tr.drop(columns=["_causal_sw1", "_causal_sw2", "sw2_raw"], errors="ignore")

    cols = [
        "config_id", "signal_date", "entry_date", "exit_date", "ticker", "name",
        "sw1", "sw2", "state", "hold_days", "dt_defer_days", "reason",
        "ret", "peak_ret", "score", "alloc_frac",
    ]
    return tr[cols]


def _window_stats(sim_res: dict, d0: str, d1: str, sim_80: dict | None = None) -> dict:
    ndf = sim_res["nav_df"]
    m = (ndf["date"] >= d0) & (ndf["date"] <= d1)
    if not m.any():
        return {}
    pr = ndf.loc[m, "port_ret"].to_numpy(np.float64)
    cr = ndf.loc[m, "csi300_ret"].to_numpy(np.float64)
    al = ndf.loc[m, "alloc"].to_numpy(np.float64)
    wn = np.cumprod(1.0 + pr)
    cn = np.cumprod(1.0 + cr)
    ret = (float(wn[-1]) - 1.0) * 100.0
    csi = (float(cn[-1]) - 1.0) * 100.0
    mdd = float(np.min(np.r_[1.0, wn] / np.maximum.accumulate(np.r_[1.0, wn]) - 1.0)) * 100.0

    tr = sim_res["trades"]
    sub = tr[(tr["entry_date"] >= d0) & (tr["entry_date"] <= d1)] if not tr.empty else tr
    n = int(len(sub))
    r_arr = sub["ret"].to_numpy(np.float64) if n else np.array([])
    wr = float(np.mean(r_arr > 0) * 100.0) if n else 0.0
    wins, losses = r_arr[r_arr > 0], r_arr[r_arr <= 0]
    pl = (
        float(wins.mean()) / abs(float(losses.mean()))
        if (len(wins) > 0 and len(losses) > 0 and abs(float(losses.mean())) > 1e-9)
        else (99.0 if len(losses) == 0 and len(wins) > 0 else 0.0)
    )
    ex2 = ret
    if n > 2:
        fac = float(wn[-1])
        for ti in np.argsort(-r_arr)[:2]:
            fac /= max(0.05, 1.0 + float(r_arr[ti]))
        ex2 = (fac - 1.0) * 100.0
    elif n > 0:
        ex2 = 0.0

    yrs = max(len(pr) / 243.0, 0.25)
    cagr = (float(wn[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if wn[-1] > 0 else -100.0
    calmar = round(cagr / abs(mdd), 2) if abs(mdd) > 1e-6 else 0.0

    out = {
        "n_trades": n,
        "wr_pct": round(wr, 1),
        "ret_pct": round(ret, 1),
        "csi300_pct": round(csi, 1),
        "excess_pct": round(ret - csi, 1),
        "mdd_pct": round(mdd, 1),
        "calmar": calmar,
        "pl_ratio": round(pl, 2),
        "avg_hold_days": round(float(sub["hold_days"].mean()), 1) if n else 0.0,
        "avg_util_pct": round(float(np.mean(al) * 100.0), 1),
        "ex_top2_pct": round(ex2, 1),
    }
    if sim_80 is not None:
        s8 = _window_stats(sim_80, d0, d1, None)
        out["ret_80bps_pct"] = s8["ret_pct"]
        out["excess_80bps_pct"] = s8["excess_pct"]
    return out


def phase_sim() -> None:
    t0 = time.time()
    from step2_ablation_ladder_and_seal import load_v4_env
    from exp2_helpers import load_s1_features_on_s2
    import pit_kill_switch_v4 as ks4
    import s2_v4_seal_engine as se2

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = load_v4_env(cutoff_date=None)
    s1_feats = load_s1_features_on_s2(env, cutoff_date=None)
    pol_win20 = np.array(s1_feats["pol_win20"], copy=True)
    del s1_feats
    gc.collect()

    ks_eng = ks4.KillSwitchEngine()
    ks_cache = se2.FastKillSwitchCache(ks_eng, mode="full_pit")
    sec_sc_mat = build_sec_sc_mat(env)

    # 1. Locked V5-S2 runs (30bps & 80bps)
    res30 = simulate_v5_s2(env, sec_sc_mat, pol_win20, ks_cache, bps=30)
    res80 = simulate_v5_s2(env, sec_sc_mat, pol_win20, ks_cache, bps=80)
    tr_full = _enrich_trades(res30["trades"], env)
    tr_5y = tr_full[tr_full["entry_date"] >= "2022-01-01"].reset_index(drop=True)

    tr_full.to_csv(OUT_DIR / "v5_s2_trades_full.csv", index=False, encoding="utf-8-sig")
    tr_5y.to_csv(OUT_DIR / "v5_s2_trades_5y.csv", index=False, encoding="utf-8-sig")
    res30["nav_df"].to_parquet(OUT_DIR / "v5_s2_daily_nav.parquet", index=False)

    # 2. 2022-2026 Annual + 5Y Summary CSV
    ann_rows = []
    for yr in range(2022, 2027):
        st = _window_stats(res30, f"{yr}-01-01", f"{yr}-12-31", res80)
        ann_rows.append({"period": str(yr), **st})
    ann_rows.append({"period": "2022-2026_合计", **_window_stats(res30, "2022-01-01", "2026-12-31", res80)})
    pd.DataFrame(ann_rows).to_csv(OUT_DIR / "v5_s2_annual_5y.csv", index=False, encoding="utf-8-sig")

    # 3. Valve ablation NAVs for Audit Module (e)
    res_no_valve = simulate_v5_s2(env, sec_sc_mat, pol_win20, ks_cache, bps=30, disable_regime_valve=True)
    valve_payload = {
        "with_valve": res30["nav_df"][["date", "port_ret", "nav"]].rename(columns={"port_ret": "ret"}).to_dict(orient="records"),
        "no_valve": res_no_valve["nav_df"][["date", "port_ret", "nav"]].rename(columns={"port_ret": "ret"}).to_dict(orient="records"),
    }
    (OUT_DIR / "_v5_s2_valve_ablation_navs.json").write_text(json.dumps(valve_payload), encoding="utf-8")

    # 4. Full Summary Windows + Exit Ablation + LOO Pruning & Forward Ladder
    windows = {
        wn: _window_stats(res30, d0, d1, res80)
        for wn, d0, d1 in [
            ("Full_10Y", "2016-01-01", "2026-12-31"),
            ("IS_16_23", "2016-01-01", "2023-12-31"),
            ("OOS_24_26", "2024-01-01", "2026-12-31"),
            ("OOS_25_26", "2025-01-01", "2026-12-31"),
            ("5Y_22_26", "2022-01-01", "2026-12-31"),
        ]
    }

    t_is_end = int(np.searchsorted(env.dates, "2023-12-31", side="right"))
    exit_abl = {}
    for nm, kw in [
        ("clean_abcd_only", {}),
        ("add_mech_sl_neg10", {"mech_sl": -0.10}),
        ("add_mech_asym_18d", {"mech_asym_d": 18}),
        ("add_both_sl10_asym18d", {"mech_sl": -0.10, "mech_asym_d": 18}),
    ]:
        sr = simulate_v5_s2(env, sec_sc_mat, pol_win20, ks_cache, max_t=t_is_end, **kw)
        exit_abl[nm] = _window_stats(sr, "2016-01-01", "2023-12-31")

    # Factor Pruning & Forward Ladder (2022-2026 + Full 10Y)
    v4_7f = {"pm_fund": 1.15, "fwd_order": 1.00, "cap_ldr": 0.55, "val_scis": 0.40, "nf_anti": 0.30, "d7_cat": 0.65, "sec_sc": 0.45}
    ladder_specs = [("V4_7F_1slot_detox", v4_7f, 1.15)]
    for drop in ("d7_cat", "fwd_order", "cap_ldr", "nf_anti", "val_scis", "pm_fund"):
        wd = {k: v for k, v in v4_7f.items() if k != drop}
        ladder_specs.append((f"V4_7F_LOO_drop_{drop}", wd, round(1.15 * sum(wd.values()) / sum(v4_7f.values()), 2)))
    ladder_specs += [
        ("Forward_1F_pm_fund", {"pm_fund": 1.0}, 0.25),
        ("Forward_2F_pm_sec", {"pm_fund": 1.0, "sec_sc": 0.5}, 0.55),
        ("Forward_3F_pm_val_sec", {"pm_fund": 1.0, "val_scis": 0.6, "sec_sc": 0.5}, 0.70),
        ("V5_S2_4F_minimal", dict(LOCKED_SPEC["weights"]), 0.84),
    ]
    ladder_rows = []
    for lnm, lw, lsm in ladder_specs:
        sr = simulate_v5_s2(env, sec_sc_mat, pol_win20, ks_cache, weights=lw, sc_min=lsm)
        r10 = _window_stats(sr, "2016-01-01", "2026-12-31")
        r5 = _window_stats(sr, "2022-01-01", "2026-12-31")
        yr_map = {str(y): _window_stats(sr, f"{y}-01-01", f"{y}-12-31") for y in range(2022, 2027)}
        ladder_rows.append({"model": lnm, "sc_min": lsm, "full_10y": r10, "sum_5y": r5, "years": yr_map})

    # Industry distribution stats (check non-TMT share)
    tmt_sw1 = {"电子", "计算机", "通信", "传媒"}
    non_tmt_10y = round(float((~tr_full["sw1"].isin(tmt_sw1)).mean() * 100.0), 1)
    non_tmt_5y = round(float((~tr_5y["sw1"].isin(tmt_sw1)).mean() * 100.0), 1)
    sw1_5y_cnts = {str(k): int(v) for k, v in tr_5y["sw1"].value_counts().items()}

    # Original V4 S2 baseline stats for comparison
    v4_df = pd.read_csv(V4_SEALED_TRADES)
    v4_5y = {}
    for y in range(2022, 2027):
        sub = v4_df[v4_df["entry_date"].astype(str).str.startswith(str(y))]
        v4_5y[str(y)] = {
            "n_trades": int(len(sub)),
            "wr_pct": round(float((sub["ret"] > 0).mean() * 100.0), 1) if len(sub) else 0.0,
        }
    v4_sub5 = v4_df[v4_df["entry_date"].astype(str) >= "2022-01-01"]
    v4_5y["2022-2026"] = {
        "n_trades": int(len(v4_sub5)),
        "wr_pct": round(float((v4_sub5["ret"] > 0).mean() * 100.0), 1) if len(v4_sub5) else 0.0,
    }

    summary = {
        "spec": LOCKED_SPEC,
        "windows": windows,
        "annual_5y": ann_rows,
        "exit_ablation_is": exit_abl,
        "factor_ladder_and_loo": ladder_rows,
        "v4_sealed_5y_trades": v4_5y,
        "industry_neutrality": {
            "non_tmt_10y_pct": non_tmt_10y,
            "non_tmt_5y_pct": non_tmt_5y,
            "sw1_5y_counts": sw1_5y_cnts,
            "unique_sw1_10y": int(tr_full["sw1"].nunique()),
            "unique_sw1_5y": int(tr_5y["sw1"].nunique()),
        },
        "sim_peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "_v5_s2_sim_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Sim Done] 10Y={windows['Full_10Y']['ret_pct']}% OOS2426={windows['OOS_24_26']['ret_pct']}% 5Y={windows['5Y_22_26']['ret_pct']}% RSS={summary['sim_peak_rss_mb']} MB", flush=True)


def phase_trunc_pillars() -> None:
    from s2_v4_seal_engine import build_v4_pillar_cache
    from step2_ablation_ladder_and_seal import load_v4_env
    from exp2_helpers import load_s1_features_on_s2

    tmp_p = OUT_DIR / "_tmp_pillars_20241231"
    tmp_s1 = OUT_DIR / "_tmp_s1_20241231"
    shutil.rmtree(tmp_p, ignore_errors=True)
    shutil.rmtree(tmp_s1, ignore_errors=True)
    build_v4_pillar_cache(tmp_p, cutoff_date="2024-12-31")
    gc.collect()
    env24 = load_v4_env(cutoff_date="2024-12-31", pillar_dir=tmp_p)
    load_s1_features_on_s2(env24, cutoff_date="2024-12-31", cache_dir=tmp_s1)


def phase_trunc() -> None:
    t0 = time.time()
    from s2_v4_seal_engine import V4_LINEAR_PILLARS, V4_SYNERGY_TRIPLES, FastKillSwitchCache, ks4
    from step2_ablation_ladder_and_seal import load_v4_env
    from exp2_helpers import load_s1_features_on_s2

    subprocess.run([sys.executable, __file__, "--phase", "trunc_pillars"], check=True)
    tmp_p = OUT_DIR / "_tmp_pillars_20241231"
    tmp_s1 = OUT_DIR / "_tmp_s1_20241231"
    meta24 = json.loads((tmp_p / "_meta.json").read_text(encoding="utf-8"))
    T_tr = int(meta24["T_ev"])

    max_p_diff = 0.0
    for p_name in list(V4_LINEAR_PILLARS.keys()) + list(V4_SYNERGY_TRIPLES.keys()):
        a_full = np.load(V4_PILLAR_DIR / f"{p_name}.npy", mmap_mode="r")[:T_tr]
        a_24 = np.load(tmp_p / f"{p_name}.npy", mmap_mode="r")
        d = float(np.max(np.abs(a_full.astype(np.float32) - a_24.astype(np.float32))))
        max_p_diff = max(max_p_diff, d)
        del a_full, a_24

    env24 = load_v4_env(cutoff_date="2024-12-31", pillar_dir=tmp_p)
    s1_24 = load_s1_features_on_s2(env24, cutoff_date="2024-12-31", cache_dir=tmp_s1)
    pol_24 = np.array(s1_24["pol_win20"], copy=True)
    del s1_24
    gc.collect()

    ks_eng24 = ks4.KillSwitchEngine(as_of_cutoff_date="2024-12-31")
    ks24 = FastKillSwitchCache(ks_eng24, mode="full_pit")
    sec_24 = build_sec_sc_mat(env24)
    res24 = simulate_v5_s2(env24, sec_24, pol_24, ks24, bps=30)

    df_full = pd.read_csv(OUT_DIR / "v5_s2_trades_full.csv")
    tr_full_sub = df_full[df_full["entry_date"] < "2024-12-31"].sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    tr_24_sub = res24["trades"][res24["trades"]["entry_date"] < "2024-12-31"].sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    tr_full_cl = tr_full_sub[tr_full_sub["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    tr_24_cl = tr_24_sub[tr_24_sub["reason"] != "EOD_OPEN"].reset_index(drop=True)

    assert len(tr_full_sub) == len(tr_24_sub), f"Trade count mismatch: {len(tr_full_sub)} vs {len(tr_24_sub)}"
    assert len(tr_full_cl) == len(tr_24_cl), f"Closed count mismatch: {len(tr_full_cl)} vs {len(tr_24_cl)}"
    mismatches = int((tr_full_sub["signal_date"] != tr_24_sub["signal_date"]).sum() + (tr_full_sub["entry_date"] != tr_24_sub["entry_date"]).sum() + (tr_full_sub["ticker"] != tr_24_sub["ticker"]).sum())
    sc_diff = float(np.max(np.abs(tr_full_sub["score"].to_numpy(np.float64) - tr_24_sub["score"].to_numpy(np.float64))))
    ret_diff = float(np.max(np.abs(tr_full_cl["ret"].to_numpy(np.float64) - tr_24_cl["ret"].to_numpy(np.float64)))) if len(tr_full_cl) else 0.0

    nav_full_parq = pd.read_parquet(OUT_DIR / "v5_s2_daily_nav.parquet")
    nav_full_pre = nav_full_parq[nav_full_parq["date"] < "2024-12-31"]["nav"].to_numpy(np.float64)
    nav_24_pre = res24["nav"][:-1]
    assert len(nav_full_pre) == len(nav_24_pre), f"NAV len mismatch: {len(nav_full_pre)} vs {len(nav_24_pre)}"
    nav_diff = float(np.max(np.abs(nav_full_pre - nav_24_pre)))

    del env24, ks_eng24, ks24, sec_24, res24
    gc.collect()
    shutil.rmtree(tmp_p, ignore_errors=True)
    shutil.rmtree(tmp_s1, ignore_errors=True)

    max_abs_diff = max(max_p_diff, sc_diff, ret_diff, nav_diff)
    assert max_abs_diff == 0.0 and mismatches == 0, f"TRUNC FAILED: diff={max_abs_diff}, mismatches={mismatches}"

    proof = {
        "cutoff_date": "2024-12-31",
        "trunc_T_ev": T_tr,
        "pillar_max_abs_diff": max_p_diff,
        "score_max_abs_diff": sc_diff,
        "closed_ret_max_abs_diff": ret_diff,
        "nav_pre1231_max_abs_diff": nav_diff,
        "max_abs_nav_diff": nav_diff,
        "trunc_max_abs_diff": max_abs_diff,
        "max_abs_diff": max_abs_diff,
        "trades_2016_2024_strict_before_1231": int(len(tr_24_sub)),
        "closed_trades_2016_2024": int(len(tr_24_cl)),
        "trade_mismatches": mismatches,
        "status": "PASS",
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "trunc_20241231_proof_v5_s2.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(f"[Trunc Proof PASS] T_tr={T_tr} max_abs_diff={max_abs_diff} mismatches={mismatches} RSS={proof['peak_rss_mb']} MB", flush=True)


def phase_wf_plateau() -> None:
    t0 = time.time()
    from step2_ablation_ladder_and_seal import load_v4_env
    from exp2_helpers import load_s1_features_on_s2
    import pit_kill_switch_v4 as ks4
    import s2_v4_seal_engine as se2

    env = load_v4_env(cutoff_date=None)
    s1_feats = load_s1_features_on_s2(env, cutoff_date=None)
    pol_win20 = np.array(s1_feats["pol_win20"], copy=True)
    del s1_feats
    gc.collect()

    ks_eng = ks4.KillSwitchEngine()
    ks_cache = se2.FastKillSwitchCache(ks_eng, mode="full_pit")
    sec_sc_mat = build_sec_sc_mat(env)

    # 1. Active 16-Point +/-20% Parameter Plateau Grid
    plat_specs = [
        ("sc_min_m20", {"sc_min": round(0.84 * 0.80, 4)}),
        ("sc_min_m10", {"sc_min": round(0.84 * 0.90, 4)}),
        ("sc_min_p10", {"sc_min": round(0.84 * 1.10, 4)}),
        ("sc_min_p20", {"sc_min": round(0.84 * 1.20, 4)}),
        ("max_hold_m20_42", {"max_hold": 42}),
        ("max_hold_m10_47", {"max_hold": 47}),
        ("max_hold_p10_57", {"max_hold": 57}),
        ("max_hold_p20_62", {"max_hold": 62}),
        ("ratch_trig_m20_012", {"ratch_trig": 0.12}),
        ("ratch_trig_p20_018", {"ratch_trig": 0.18}),
        ("ratch_keep_m20_052", {"ratch_keep": 0.52}),
        ("ratch_keep_p20_078", {"ratch_keep": 0.78}),
        ("all_a60_max_m10_060", {"all_a60_max": 0.60}),
        ("all_a60_max_p10_070", {"all_a60_max": 0.70}),
        ("pma_max_070", {"pma_max": 0.70}),
        ("pma_max_080", {"pma_max": 0.80}),
    ]
    plat_rows = []
    for pname, pkw in plat_specs:
        sr = simulate_v5_s2(env, sec_sc_mat, pol_win20, ks_cache, **pkw)
        f = _window_stats(sr, "2016-01-01", "2026-12-31")
        o = _window_stats(sr, "2024-01-01", "2026-12-31")
        ok = bool((f["ret_pct"] > 0.0) and (f["wr_pct"] >= 55.0) and (f["ex_top2_pct"] > 0.0) and (o["excess_pct"] > 0.0))
        plat_rows.append({
            "param_name": pname,
            "ret_pct": f["ret_pct"],
            "wr_pct": f["wr_pct"],
            "mdd_pct": f["mdd_pct"],
            "ex2_pct": f["ex_top2_pct"],
            "oos_ret_pct": o["ret_pct"],
            "oos_excess": o["excess_pct"],
            "pass": ok,
        })
    df_plat = pd.DataFrame(plat_rows)
    df_plat.to_csv(OUT_DIR / "_v5_s2_plateau_grid.csv", index=False)
    print(f"[Plateau Done] pass={int(df_plat['pass'].sum())}/{len(df_plat)} min_ret={df_plat['ret_pct'].min():.1f}% med_ret={df_plat['ret_pct'].median():.1f}%", flush=True)

    # 2. Strictly Causal 2020->2026 Rolling Walk-Forward
    dates_str = np.array([str(x) for x in env.dates])
    mu_grid = [0.85, 0.92, 1.00, 1.08, 1.15]
    wf_years = list(range(2020, 2027))
    wf_cache = {"years": wf_years, "mu_grid": mu_grid, "fit_records": {}, "eval_records": {}}
    for yr in wf_years:
        t_tr_end = int(np.searchsorted(dates_str, f"{yr - 1}-12-31", side="right"))
        best_mu, best_obj, best_info = 1.00, -1e9, {}
        for mu in mu_grid:
            sr = simulate_v5_s2(env, sec_sc_mat, pol_win20, ks_cache, sc_min=round(0.84 * mu, 4), max_t=t_tr_end)
            nd = sr["nav_df"]
            pr = nd["port_ret"].to_numpy(np.float64)
            nv = nd["nav"].to_numpy(np.float64)
            pk = np.maximum.accumulate(np.r_[1.0, nv])
            mdd = abs(float(np.min(np.r_[1.0, nv] / pk - 1.0))) * 100.0
            yrs_n = max(len(pr) / 243.0, 0.5)
            cagr = (float(nv[-1]) ** (1.0 / yrs_n) - 1.0) * 100.0 if nv[-1] > 0 else -100.0
            cal = round(cagr / max(mdd, 1.0), 3)
            sh = round(float(np.mean(pr)) / max(float(np.std(pr)), 1e-9) * np.sqrt(243.0), 3)
            n_tr = int(len(sr["trades"]))
            obj = (cal + 0.5 * sh) if n_tr >= 10 else -99.0
            if obj > best_obj:
                best_obj, best_mu = obj, mu
                best_info = {"mu_star": mu, "train_calmar": cal, "train_sharpe": sh, "train_n_trades": n_tr}
        wf_cache["fit_records"][str(yr - 1)] = best_info

        t_y0 = int(np.searchsorted(dates_str, f"{yr}-01-01", side="left"))
        t_y1 = int(np.searchsorted(dates_str, f"{yr}-12-31", side="right"))
        sy = simulate_v5_s2(env, sec_sc_mat, pol_win20, ks_cache, sc_min=round(0.84 * best_mu, 4), max_t=t_y1)
        nd_y = sy["nav_df"].iloc[t_y0:t_y1]
        tr_y = sy["trades"]
        if not tr_y.empty:
            tr_y = tr_y[(tr_y["entry_date"] >= f"{yr}-01-01") & (tr_y["entry_date"] <= f"{yr}-12-31")]
        n_y = int(len(tr_y))
        wr_y = round(float((tr_y["ret"] > 0).mean() * 100.0), 1) if n_y > 0 else None
        wf_cache["eval_records"][str(yr)] = {
            "daily_ret": [round(float(x), 8) for x in nd_y["port_ret"].to_numpy(np.float64)],
            "csi300_ret": [round(float(x), 8) for x in nd_y["csi300_ret"].to_numpy(np.float64)],
            "n_trades": n_y,
            "wr_pct": wr_y,
        }
    wf_cache["peak_rss_mb"] = rss_mb()
    wf_cache["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "_v5_s2_wf_cache.json").write_text(json.dumps(wf_cache), encoding="utf-8")
    print(f"[WF+Plateau Done] RSS={wf_cache['peak_rss_mb']} MB elapsed={wf_cache['elapsed_sec']}s", flush=True)


def phase_audit() -> None:
    t0 = time.time()
    import v4_universal_double_audit as uda

    wf_cache = json.loads((OUT_DIR / "_v5_s2_wf_cache.json").read_text(encoding="utf-8"))
    trunc = json.loads((OUT_DIR / "trunc_20241231_proof_v5_s2.json").read_text(encoding="utf-8"))
    sim_sum = json.loads((OUT_DIR / "_v5_s2_sim_summary.json").read_text(encoding="utf-8"))
    nav_df = pd.read_parquet(OUT_DIR / "v5_s2_daily_nav.parquet")
    valve_navs = json.loads((OUT_DIR / "_v5_s2_valve_ablation_navs.json").read_text(encoding="utf-8"))

    def _wf_fit(train_end_year: int, ctx: dict) -> dict:
        return dict(wf_cache["fit_records"][str(train_end_year)])

    def _wf_eval(yr: int, params: dict, ctx: dict) -> dict:
        rec = wf_cache["eval_records"][str(yr)]
        assert abs(params["mu_star"] - wf_cache["fit_records"][str(yr - 1)]["mu_star"]) < 1e-9
        return dict(rec)

    uda_res = uda.run_double_audit(
        trades_df=OUT_DIR / "v5_s2_trades_full.csv",
        config_id=CONFIG_ID,
        daily_nav_df=nav_df,
        param_grid_df=OUT_DIR / "_v5_s2_plateau_grid.csv",
        valve_ablation_navs=valve_navs,
        wf_spec={"years": wf_cache["years"], "fit_fn": _wf_fit, "eval_fn": _wf_eval},
        trunc_proof_json=trunc,
        base_bps=30,
        strategy_scope="S2",
        run_kill_switch_check=True,
        out_json=OUT_DIR / "_v5_s2_universal_audit_raw.json",
        out_md=OUT_DIR / "_v5_s2_universal_audit_raw.md",
    )

    peak_all = max(rss_mb(), float(sim_sum.get("sim_peak_rss_mb", 0.0)), float(trunc.get("peak_rss_mb", 0.0)), float(wf_cache.get("peak_rss_mb", 0.0)))
    verdict = {
        "schema_version": "v5_s2_audit_verdict_v1",
        "config_id": CONFIG_ID,
        "overall_verdict": uda_res["overall_verdict"],
        "block_reasons": uda_res["block_reasons"],
        "warn_reasons": uda_res["warn_reasons"],
        "modules_status": {k: v.get("status") for k, v in uda_res["modules"].items()},
        "universal_double_audit": uda_res,
        "truncation_20241231_proof": trunc,
        "peak_rss_mb_max_across_phases": peak_all,
        "peak_rss_under_1800mb": bool(peak_all < 1800.0),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "v5_s2_audit_verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Audit Complete] OVERALL={verdict['overall_verdict']} | Blocks={verdict['block_reasons']} | Warns={verdict['warn_reasons']} | MaxRSS={peak_all} MB", flush=True)
    assert verdict["overall_verdict"] != "BLOCK", f"Audit BLOCKED: {verdict['block_reasons']}"
    assert peak_all < 1800.0, f"Peak RSS exceeded 1.8GB: {peak_all} MB"


def phase_monday() -> None:
    t0 = time.time()
    from step4_monday_battle_card import evaluate_monday_20261130_regime, _sf
    import pit_kill_switch_v4 as ks4

    reg_info = evaluate_monday_20261130_regime()
    reg_df = pd.read_parquet(W1B_REG_PARQ).sort_values("date").reset_index(drop=True)
    p_last = reg_df.iloc[-1]
    reg_info["csi300_r20_pct"] = round(_sf(p_last["csi300_r20_eod"]) * 100.0, 2)
    reg_info["v2_m1_dual_lock"] = int(_sf(p_last.get("v2_m1_dual_lock_t1", 0.0)))

    # Evaluate standby pool under V5-S2 exact 4-factor formula & ignition redlines
    feat = pd.read_parquet(TODAY_FEAT_PARQ).copy()
    feat["c6"] = feat["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
    w1a_cols = [
        "trade_date", "layer", "ind_name", "desoe_strength_20d", "ex_top3_ew_ret_20d",
        "pct_above_ma20", "pct_above_ma20_chg5d", "n_stocks_amt20_ge2y", "flash_share_120d",
        "overnight_share", "broker_first_cov_share", "inst_lead_minus_retail_lag_3layer",
        "early_inst_golden_flag", "retail_lag_pct_rank", "ind_rep_crowding_p95_flag",
        "ind_rep_crowding_escape_alarm",
    ]
    w1a = pd.read_parquet(W1A_PARQ, columns=w1a_cols)
    max_w1a_d = str(w1a["trade_date"].max())
    sw2_df = w1a[(w1a["trade_date"] == max_w1a_d) & (w1a["layer"] == "SW2")].set_index("ind_name").to_dict("index")
    sw3_df = w1a[(w1a["trade_date"] == max_w1a_d) & (w1a["layer"] == "SW3")].set_index("ind_name").to_dict("index")
    del w1a

    pmeta = json.loads((V4_PILLAR_DIR / "_meta.json").read_text(encoding="utf-8"))
    raw_codes = [str(x) for x in np.load(ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/codes.npy")]
    c6_to_col = {str(c): idx for idx, c in enumerate(raw_codes)}
    t_last_p = min(int(pmeta["T_ev"]) - 2, 2646)
    p_vecs = {nm: np.load(V4_PILLAR_DIR / f"{nm}.npy", mmap_mode="r")[t_last_p].astype(np.float64) for nm in ("pm_fund", "val_scis", "nf_anti")}

    pe_col = "pe_use" if "pe_use" in feat.columns else "pe_ttm"
    pool = feat[
        (feat["is_st"].fillna(0).astype(int) == 0)
        & (feat["is_st_live"].fillna(0).astype(int) == 0)
        & (feat["is_tradable"].fillna(0).astype(int) == 1)
        & (~feat["name"].astype(str).str.contains(r"-U|-W|ST", regex=True))
        & (feat["is_zt_t0"].fillna(0).astype(int) == 0)
        & (feat["list_days_t0"].fillna(0) >= 60)
        & (feat["close"].fillna(0) >= 1.5)
        & (feat["float_mv_yi"].fillna(0) >= 30.0)
        & (feat["amt20_pre_yi"].fillna(0) >= 2.0)
    ].copy().reset_index(drop=True)

    def _cap_w(a20: float) -> float:
        if a20 >= 20.0: return 151.3
        if a20 >= 10.0: return 46.4
        if a20 >= 5.0: return 20.6
        return 7.2

    def _cap_w_med5(a20: float) -> float:
        if a20 >= 20.0: return 99.9
        if a20 >= 10.0: return 49.5
        if a20 >= 5.0: return 23.9
        return 5.1

    rows = []
    for r in pool.itertuples(index=False):
        c6 = str(r.c6)
        j = c6_to_col.get(c6, -1)
        if j < 0:
            continue
        pe_v = _sf(getattr(r, pe_col, np.nan), np.nan)
        r5 = _sf(getattr(r, "ret_5d_pre", 0.0), 0.0)
        r20 = _sf(getattr(r, "ret_20d_pre", 0.0), 0.0)
        cma20 = _sf(getattr(r, "c_ma20_t0", -1.0), -1.0)
        a20 = _sf(getattr(r, "amt20_pre_yi", 0.0), 0.0)
        amtr = _sf(getattr(r, "vol_spike_t0", np.nan), np.nan)
        if not np.isfinite(amtr):
            amtr = _sf(getattr(r, "amount_yi", a20), a20) / max(a20, 1e-6)
        if not np.isfinite(pe_v) or pe_v <= 0 or pe_v >= 90.0 or cma20 <= 0 or r5 > 0.06 or r20 > 0.18 or amtr > 1.50:
            continue
        sw2_n = str(getattr(r, "sw2", "") or "")
        sw3_n = str(getattr(r, "sw3", "") or "")
        hw = sw2_df.get(sw2_n, {})
        hw3 = sw3_df.get(sw3_n, {})
        n2y = _sf(hw.get("n_stocks_amt20_ge2y"), 0.0)
        pma20 = _sf(hw.get("pct_above_ma20"), 0.0)
        sr20 = _sf(hw.get("ex_top3_ew_ret_20d"), 0.0)
        esc = _sf(hw.get("ind_rep_crowding_escape_alarm"), 0.0)
        p95 = _sf(hw.get("ind_rep_crowding_p95_flag"), 0.0)
        rlag = _sf(hw.get("retail_lag_pct_rank"), 0.5)
        if esc >= 1.0 or (p95 >= 1.0 and rlag >= 0.70) or rlag >= 0.88 or n2y < 3 or sr20 > 0.22:
            continue
        if not (0.38 <= pma20 <= 0.75):
            continue
        sec_sc = (
            0.35 * float(np.clip(_sf(hw.get("desoe_strength_20d")) * 3.0, -0.5, 1.5))
            + 0.20 * float(np.clip(_sf(hw3.get("desoe_strength_20d")) * 3.0, -0.5, 1.5))
            + 0.15 * float(np.clip(_sf(hw.get("pct_above_ma20_chg5d")) * 4.0, -0.3, 0.8))
            + 0.25 * float(np.clip(_sf(hw.get("inst_lead_minus_retail_lag_3layer")), -0.5, 1.5))
            + 0.20 * _sf(hw.get("early_inst_golden_flag"))
            + 0.15 * float(np.clip(_sf(hw.get("broker_first_cov_share")) * 5.0, 0.0, 1.0))
            + 0.15 * float(np.clip(_sf(hw.get("flash_share_120d")) * 40.0, 0.0, 1.0))
            + 0.10 * float(np.clip(_sf(hw.get("overnight_share")) * 2.0, 0.0, 0.8))
        )
        v5_sc = 1.0 * p_vecs["pm_fund"][j] + 0.6 * p_vecs["val_scis"][j] + 0.5 * p_vecs["nf_anti"][j] + 0.5 * sec_sc
        px = _sf(getattr(r, "close", 0.0))
        is20 = int(getattr(r, "is_20cm", 0) or 0) == 1
        rows.append({
            "c6": c6, "name": str(getattr(r, "name", c6)),
            "sw1": str(getattr(r, "sw1", "")), "sw2": sw2_n, "board": "20cm" if is20 else "10cm",
            "close_1127": round(px, 2), "ret_1127_pct": round(_sf(getattr(r, "ret_t0", 0.0)) * 100.0, 2),
            "amt20_yi": round(a20, 2), "amtr_20d": round(amtr, 2), "pe_pit": round(pe_v, 1),
            "sw2_pma20": round(pma20, 2), "v5_score": round(float(v5_sc), 3),
            "meets_sc84": bool(v5_sc >= 0.84),
            "au0925_cap_wan": _cap_w(a20),
            "au0925_med5_wan": _cap_w_med5(a20),
            "sweet_gap": "负2%至+4%" if is20 else "负2%至+2%",
            "sweet_lo": round(px * 0.98, 2), "sweet_hi": round(px * (1.04 if is20 else 1.02), 2),
        })

    del p_vecs
    gc.collect()
    cdf = pd.DataFrame(rows)
    if not cdf.empty:
        cdf = cdf.sort_values("v5_score", ascending=False).head(25).reset_index(drop=True)
        ks_live = ks4.evaluate_live_candidates("2026-11-30 09:25:00", cdf["c6"].tolist(), mode="full_pit")
        ks_live = ks_live[["code", "hard_kill", "hard_rules", "soft_warn", "soft_rules"]].rename(columns={"code": "c6"})
        cdf = cdf.merge(ks_live, on="c6", how="left")
        cdf["ks_verdict"] = np.where(cdf["hard_kill"].fillna(False), "HARD_KILL", np.where(cdf["soft_warn"].fillna(False), "SOFT_WARN", "CLEAN"))
        cdf.to_csv(OUT_DIR / "_monday_20261130_v5_s2_candidates.csv", index=False, encoding="utf-8-sig")

    snap = {
        "regime": reg_info,
        "v5_s2_live_verdict": "HOLD_100PCT_CASH_NO_ENTRY" if reg_info["regime_1130"] in ("STATE_4_BEAR_FREEZE_CASH", "STATE_3_TECH_EARLY_BREAK_DEFENSE") else "ACTIVE_SCAN",
        "standby_total_passed_pre_ks": int(len(rows)),
        "standby_meets_sc84_cnt": int(sum(1 for r in rows if r["meets_sc84"])) if rows else 0,
        "standby_clean_top5": cdf[~cdf["hard_kill"].fillna(False)].head(5).to_dict("records") if not cdf.empty else [],
        "standby_ks_vetoed": cdf[cdf["hard_kill"].fillna(False)].to_dict("records") if not cdf.empty else [],
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "_v5_s2_monday_snapshot.json").write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Monday Done] regime={reg_info['regime_1130']} all_a_ab60={reg_info['all_a_ab60_pct']}% standby_sc84={snap['standby_meets_sc84_cnt']} RSS={snap['peak_rss_mb']} MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "sim", "trunc_pillars", "trunc", "wf_plateau", "audit", "monday"])
    args = ap.parse_args()
    if args.phase == "sim":
        phase_sim()
    elif args.phase == "trunc_pillars":
        phase_trunc_pillars()
    elif args.phase == "trunc":
        phase_trunc()
    elif args.phase == "wf_plateau":
        phase_wf_plateau()
    elif args.phase == "audit":
        phase_audit()
    elif args.phase == "monday":
        phase_monday()
    else:
        for ph in ("sim", "trunc", "wf_plateau", "audit", "monday"):
            subprocess.run([sys.executable, __file__, "--phase", ph], check=True)


if __name__ == "__main__":
    main()

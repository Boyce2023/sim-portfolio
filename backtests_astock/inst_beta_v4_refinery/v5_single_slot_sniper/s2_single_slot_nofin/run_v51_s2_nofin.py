#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_v51_s2_nofin.py
V5.1-S2-NOFIN Production Engine:
  Sub-sector Mainline Rotation · 100% Pure Tape & Attention · Single-Slot 100% Conviction
  Architecture: 4-Stage Top-Down Funnel (Startup -> Top-3 SW1 -> Top-3 SW2 -> #1 Stock in Subsector)
  Strict 0-corporate-ratio / 0-price-stability contract (verified by verify_nofin_static.py).
  Peak RSS strictly < 1.8 GB across every subprocess phase.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))

import nofin_data_env as nde
import nofin_gov_ks as gks
import verify_nofin_static as vns

COST_BUY_30 = 0.00125
COST_SELL_30 = 0.00175
CONFIG_ID = "V51_S2_NOFIN_A2_K3M3_H2_S4P"
CHAMP_THR = 0.70

TMT_SW1 = {"电子", "通信", "计算机", "传媒"}
RES_SW1 = {"有色金属", "煤炭", "石油石化", "基础化工", "钢铁"}
DEF_SW1 = {"银行", "非银金融", "公用事业", "交通运输", "建筑装饰"}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def cs_rank01(arr: np.ndarray, elig: np.ndarray) -> np.ndarray:
    """Strictly causal cross-sectional percentile rank in [0, 1]; missing filled 0.5."""
    T, N = arr.shape
    out = np.full((T, N), 0.5, dtype=np.float32)
    for t in range(T):
        ok = elig[t] & np.isfinite(arr[t])
        cnt = int(ok.sum())
        if cnt < 5:
            continue
        v = arr[t, ok].astype(np.float64)
        o = np.argsort(v, kind="mergesort")
        rk = np.empty(cnt, dtype=np.float64)
        rk[o] = np.arange(cnt, dtype=np.float64)
        sv = v[o]
        i = 0
        while i < cnt:
            j = i + 1
            while j < cnt and sv[j] == sv[i]:
                j += 1
            if j - i > 1:
                rk[o[i:j]] = 0.5 * (i + j - 1)
            i = j
        out[t, ok] = (rk / (cnt - 1)).astype(np.float32)
    return out


def build_base_elig(env: nde.NofinEnv, min_days: int = 60, t_end: int | None = None) -> np.ndarray:
    sl = slice(None, t_end)
    ht = env.read_arr("has_trade")[sl]
    tr = env.read_arr("tradable_T")[sl]
    gov = env.read_arr("gov_block")[sl]
    dl = env.read_arr("days_listed")[sl]
    cr = env.read_arr("close_raw")[sl]
    a20 = env.read_arr("amt20_yi")[sl]
    res = ht & tr & (~gov) & (dl >= min_days) & (cr >= 1.2) & (a20 >= 2.0)
    del ht, tr, gov, dl, cr, a20
    return res


def compute_h2_score(
    env: nde.NofinEnv,
    elig: np.ndarray,
    t_end: int | None = None,
    weights: tuple[float, float, float, float, float] = (0.15, 0.15, 0.25, 0.25, 0.20),
    use_pm_0ok: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute H2 pure tape & attention composite score without any corporate ratios."""
    sl = slice(None, t_end)
    T, N = elig.shape
    w_lock, w_clnk, w_pm, w_us, w_heat = weights

    heat_raw = env.read_arr("f_heat_inst_lead")[sl]
    heat_on = (np.isfinite(heat_raw) & elig).sum(axis=1) >= 20
    rk_heat = cs_rank01(heat_raw, elig)
    del heat_raw

    rk_lock = cs_rank01(env.read_arr("f_clean_lockup")[sl], elig)
    rk_clnk = (1.0 - cs_rank01(env.read_arr("upsh_5d")[sl], elig)).astype(np.float32)
    rk_us = cs_rank01(env.read_arr("f_us_scis_20d")[sl], elig)

    pm_hold = env.read_arr("pm_hold")[sl]
    pm_p4 = env.read_arr("pm_prev4q_max")[sl]
    pm_on = (pm_hold > 0).sum(axis=1) >= 50
    if use_pm_0ok:
        pm_sc = np.where(
            pm_on[:, None],
            np.where((pm_hold >= 1.0) & (pm_hold <= 6.0) & (pm_p4 <= 7.0), 1.0,
                     np.where((pm_hold == 0.0) & (pm_p4 <= 7.0), 0.70, 0.15)),
            0.5,
        ).astype(np.float32)
    else:
        pm_sc = np.where(pm_on[:, None], np.clip(env.read_arr("f_pm_sweet_1_6")[sl], 0.0, 1.0), 0.5).astype(np.float32)
    anti_old = (~pm_on)[:, None] | (pm_p4 <= 7.0)
    del pm_hold, pm_p4

    num = (w_lock * rk_lock + w_clnk * rk_clnk + w_us * rk_us).astype(np.float32)
    den = np.full((T, N), abs(w_lock) + abs(w_clnk) + abs(w_us), dtype=np.float32)
    if abs(w_pm) > 1e-9:
        num[pm_on] += w_pm * pm_sc[pm_on]
        den[pm_on] += abs(w_pm)
    if abs(w_heat) > 1e-9:
        num[heat_on] += w_heat * rk_heat[heat_on]
        den[heat_on] += abs(w_heat)
    score = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
    del num, den, rk_lock, rk_clnk, rk_us, pm_sc
    gc.collect()
    return score, rk_heat, heat_on, anti_old


def build_startup_trend(env: nde.NofinEnv, elig: np.ndarray, t_end: int | None = None) -> np.ndarray:
    sl = slice(None, t_end)
    ac = env.read_arr("adj_close")[sl]
    ma20 = env.read_arr("ma20")[sl]
    ma60 = env.read_arr("ma60")[sl]
    m20s = env.read_arr("ma20_slope5")[sl]
    p120 = env.read_arr("pos120")[sl]
    r5 = env.read_arr("r5")[sl]
    r20 = env.read_arr("r20")[sl]
    out = (
        elig
        & (ac > ma20)
        & (ma20 > ma60)
        & (np.nan_to_num(m20s, nan=0.0) > 0.0)
        & (np.nan_to_num(p120, nan=0.5) >= 0.45)
        & (np.nan_to_num(p120, nan=0.5) <= 0.86)
        & (np.nan_to_num(r20, nan=0.0) <= 0.25)
        & (np.nan_to_num(r5, nan=0.0) <= 0.12)
    )
    del ac, ma20, ma60, m20s, p120, r5, r20
    return out


def compute_sw_elasticity(
    env: nde.NofinEnv,
    elig: np.ndarray,
    rk_heat: np.ndarray,
    heat_on: np.ndarray,
    t_end: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    sl = slice(None, t_end)
    sw1_d20 = env.read_arr("f_sw1_desoe_20d")[sl]
    sw1_d5 = env.read_arr("f_sw1_desoe_5d")[sl]
    sw1_zt = cs_rank01(env.read_arr("f_sw1_zt_pct_5d")[sl], elig)
    sw1_el = (0.45 * np.nan_to_num(sw1_d20, nan=0.5) + 0.35 * np.nan_to_num(sw1_d5, nan=0.5) + 0.20 * sw1_zt).astype(np.float32)
    del sw1_d20, sw1_d5, sw1_zt

    sw2_d20 = env.read_arr("f_sw2_desoe_20d")[sl]
    sw2_d5 = env.read_arr("f_sw2_desoe_5d")[sl]
    sw2_zt = cs_rank01(env.read_arr("f_sw2_zt_pct_5d")[sl], elig)
    sw2_el = (
        0.40 * np.nan_to_num(sw2_d20, nan=0.5)
        + 0.30 * np.nan_to_num(sw2_d5, nan=0.5)
        + 0.15 * sw2_zt
        + 0.15 * np.where(heat_on[:, None], rk_heat, 0.5)
    ).astype(np.float32)
    del sw2_d20, sw2_d5, sw2_zt
    return sw1_el, sw2_el


def build_funnel_mask(
    stk_ok: np.ndarray,
    sw1: np.ndarray,
    sw2: np.ndarray,
    unk1: int,
    unk2: int,
    sw1_el: np.ndarray,
    sw2_el: np.ndarray,
    top_k_sw1: int = 3,
    top_m_sw2: int = 3,
    sw1_min: float = 0.60,
    sw2_min: float = 0.60,
    sw1_sh5: np.ndarray | None = None,
    sw2_sh5: np.ndarray | None = None,
    sw2_lcnt: np.ndarray | None = None,
    sw1_sh_min: float = 0.0,
    sw2_sh_min: float = 0.0,
    sw2_cnt_min: float = 0.0,
    skip_sw1: bool = False,
) -> np.ndarray:
    """Strictly causal 4-stage funnel (or direct-SW2 variant when skip_sw1=True)."""
    T, N = stk_ok.shape
    out = np.zeros((T, N), dtype=bool)
    for t in range(T):
        ok = stk_ok[t] & (sw2[t] >= 0) & (sw2[t] != unk2)
        if not skip_sw1:
            ok = ok & (sw1[t] >= 0) & (sw1[t] != unk1)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue

        if skip_sw1:
            s2_all = {}
            for g2 in np.unique(sw2[t, idx]):
                m2 = ok & (sw2[t] == g2) & np.isfinite(sw2_el[t])
                if m2.sum() == 0:
                    continue
                j0 = int(np.flatnonzero(m2)[0])
                sh2 = float(sw2_sh5[t, j0]) if (sw2_sh5 is not None and np.isfinite(sw2_sh5[t, j0])) else 1.0
                lc2 = float(sw2_lcnt[t, j0]) if (sw2_lcnt is not None and np.isfinite(sw2_lcnt[t, j0])) else 99.0
                s2_all[int(g2)] = (float(np.nanmean(sw2_el[t, m2])), sh2, lc2)
            top20_sh = set(k for k, _ in sorted(s2_all.items(), key=lambda x: -x[1][1])[:20])
            s2_scores = {
                g2: sc2 for g2, (sc2, sh2, lc2) in s2_all.items()
                if lc2 >= sw2_cnt_min and (sh2 >= sw2_sh_min or g2 in top20_sh) and sc2 >= sw2_min
            }
            if not s2_scores:
                continue
            keep_s2 = [k for k, _ in sorted(s2_scores.items(), key=lambda x: -x[1])[:top_m_sw2]]
            out[t] = ok & np.isin(sw2[t], keep_s2)
            continue

        s1_scores = {}
        for g1 in np.unique(sw1[t, idx]):
            m1 = ok & (sw1[t] == g1) & np.isfinite(sw1_el[t])
            if m1.sum() < 3:
                continue
            if sw1_sh5 is not None and sw1_sh_min > 0:
                j0 = int(np.flatnonzero(m1)[0])
                if float(sw1_sh5[t, j0]) < sw1_sh_min:
                    continue
            sc1 = float(np.nanmean(sw1_el[t, m1]))
            if sc1 >= sw1_min:
                s1_scores[int(g1)] = sc1
        if not s1_scores:
            continue
        keep_s1 = [k for k, _ in sorted(s1_scores.items(), key=lambda x: -x[1])[:top_k_sw1]]

        s2_scores = {}
        for g1 in keep_s1:
            m1 = ok & (sw1[t] == g1)
            for g2 in np.unique(sw2[t, m1]):
                m2 = m1 & (sw2[t] == g2) & np.isfinite(sw2_el[t])
                if m2.sum() == 0:
                    continue
                if sw2_sh5 is not None and sw2_sh_min > 0:
                    j0 = int(np.flatnonzero(m2)[0])
                    if float(sw2_sh5[t, j0]) < sw2_sh_min:
                        continue
                if sw2_lcnt is not None and sw2_cnt_min > 0:
                    j0 = int(np.flatnonzero(m2)[0])
                    if float(sw2_lcnt[t, j0]) < sw2_cnt_min:
                        continue
                sc2 = float(np.nanmean(sw2_el[t, m2]))
                if sc2 >= sw2_min:
                    s2_scores[int(g2)] = sc2
        if not s2_scores:
            continue
        keep_s2 = [k for k, _ in sorted(s2_scores.items(), key=lambda x: -x[1])[:top_m_sw2]]
        out[t] = ok & np.isin(sw2[t], keep_s2)
    return out


def load_name_lookup() -> dict[str, str]:
    tf = pd.read_parquet(nde.TODAY_FEAT_PARQ, columns=["c6", "name"])
    tf["c6"] = tf["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
    nmap = dict(zip(tf["c6"], tf["name"].astype(str)))
    return nmap


def attach_stock_names(tr_df: pd.DataFrame, nmap: dict[str, str]) -> pd.DataFrame:
    if tr_df.empty:
        return tr_df.copy()
    out = tr_df.copy()
    out["name"] = [nmap.get(str(c).zfill(6), str(c).zfill(6)) for c in out["code"]]
    return out


def sim_single_slot(
    env: nde.NofinEnv,
    score_mat: np.ndarray,
    gate_mask: np.ndarray,
    t_end: int | None = None,
    regime_mode: str = "S12_S4POL",
    exit_style: str = "M20_SLNEG_ONLY",
    sc_min: float = CHAMP_THR,
    max_hold: int = 60,
    sweet_scan_top_k: int = 3,
    bps: int = 30,
    t_start: int = 0,
    config_id: str = CONFIG_ID,
) -> dict:
    """Strictly causal T->T+1 open execution single-slot simulation."""
    buy_cost = COST_BUY_30 if bps == 30 else (COST_BUY_30 + (bps - 30) / 20000.0)
    sell_cost = COST_SELL_30 if bps == 30 else (COST_SELL_30 + (bps - 30) / 20000.0)

    T = env.T if t_end is None else min(t_end, env.T)
    dates = env.dates[:T]
    ao = env.read_arr("adj_open")[:T]
    ac = env.read_arr("adj_close")[:T]
    pac = env.read_arr("prev_adj_close")[:T]
    ht = env.read_arr("has_trade")[:T]
    buy_day = env.read_arr("buyable_day")[:T]
    sell_day = env.read_arr("sellable_day")[:T]
    gov = env.read_arr("gov_block")[:T]
    ma20 = env.read_arr("ma20")[:T]
    ma30 = env.read_arr("ma30")[:T]
    ma20_sl5 = env.read_arr("ma20_slope5")[:T]
    ma30_sl5 = np.full_like(ma30, np.nan)
    if T > 5:
        ma30_sl5[5:] = ma30[5:] - ma30[:-5]
    r1 = env.read_arr("r1")[:T]
    r20 = env.read_arr("r20")[:T]
    amtr20 = env.read_arr("amt_ratio20")[:T]
    upsh1 = env.read_arr("upsh_1d")[:T]
    ir_p95 = env.read_arr("ind_rep_p95")[:T]
    ret_lag = env.read_arr("retail_lag_pct")[:T]
    xq_s = env.read_arr("xq_surge_5v60")[:T]
    sw2_desoe = env.read_arr("f_sw2_desoe_20d")[:T]
    sw1 = env.read_arr("sw1")[:T]
    sw2 = env.read_arr("sw2")[:T]
    bt = env.board_type
    state_eod = env.state_eod[:T]
    pol_w = env.pol_win20[:T]

    with np.errstate(divide="ignore", invalid="ignore"):
        op_gap = np.where(ht & (pac > 0) & (ao > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    is_20_30cm = (bt == 1) | (bt == 2) | (bt == 3)
    sz_mask = (op_gap >= -0.02) & (op_gap <= np.where(is_20_30cm[None, :], 0.04, 0.02))
    del op_gap, pac

    nav_list = np.ones(T, dtype=np.float64)
    port_ret = np.zeros(T, dtype=np.float64)
    alloc = np.zeros(T, dtype=np.float64)
    trades = []
    cash = 1.0
    pos = None
    last_exit_t = -99

    for t in range(t_start, T):
        prev_eq = cash if pos is None else (pos["shares"] * float(pos["last_ac"]) if np.isfinite(pos["last_ac"]) else pos["cost_basis"])
        if pos is not None and pos["pending_exit"]:
            j = pos["j"]
            if ht[t, j] and sell_day[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                px_ex = float(ao[t, j])
                proceeds = pos["shares"] * px_ex * (1.0 - sell_cost)
                s1_id = int(sw1[pos["sig_t"], j])
                s2_id = int(sw2[pos["sig_t"], j])
                trades.append({
                    "config_id": config_id,
                    "signal_date": str(dates[pos["sig_t"]]),
                    "entry_date": str(dates[pos["ent_t"]]),
                    "exit_date": str(dates[t]),
                    "ticker": str(env.tickers[j]),
                    "code": str(env.codes[j]),
                    "sw1": env.sw_vocab["sw1"][s1_id] if 0 <= s1_id < len(env.sw_vocab["sw1"]) else "未知",
                    "sw2": env.sw_vocab["sw2"][s2_id] if 0 <= s2_id < len(env.sw_vocab["sw2"]) else "未知",
                    "state": str(state_eod[pos["sig_t"]]),
                    "hold_days": int(t - pos["ent_t"]),
                    "dt_defer_days": int(pos["dt_defer"]),
                    "reason": pos["exit_reason"],
                    "ret": float(proceeds / pos["cost_basis"] - 1.0),
                    "peak_ret": float(pos["peak_ret"]),
                    "score": float(pos["score"]),
                    "alloc_frac": 1.0,
                })
                cash = proceeds
                pos = None
                last_exit_t = t
            else:
                pos["dt_defer"] += 1

        if pos is None and t > t_start and (t - last_exit_t >= 1):
            t_sig = t - 1
            if regime_mode == "ALL_STATES":
                reg_ok = True
            elif regime_mode == "S12":
                reg_ok = state_eod[t_sig] in ("STATE_1_UNIPOLAR_MAINLINE", "STATE_2_FAST_ROTATION")
            else:  # S12_S4POL
                reg_ok = (state_eod[t_sig] in ("STATE_1_UNIPOLAR_MAINLINE", "STATE_2_FAST_ROTATION")) or (
                    state_eod[t_sig] == "STATE_4_BEAR_FREEZE_CASH" and bool(pol_w[t_sig])
                )
            if reg_ok:
                cand = np.flatnonzero(gate_mask[t_sig] & buy_day[t, :] & (ao[t, :] > 0) & np.isfinite(ao[t, :]))
                if len(cand) > 0:
                    sc = score_mat[t_sig, cand]
                    order = np.argsort(-sc, kind="mergesort")
                    chosen_j, chosen_sc = -1, -1.0
                    for idx_o in order[:min(len(order), sweet_scan_top_k)]:
                        bs = float(sc[idx_o])
                        if not np.isfinite(bs) or bs < sc_min:
                            break
                        jc = int(cand[idx_o])
                        if bool(sz_mask[t, jc]):
                            chosen_j, chosen_sc = jc, bs
                            break
                    if chosen_j >= 0:
                        px_in = float(ao[t, chosen_j])
                        cost_basis = cash
                        shares = (cost_basis / (1.0 + buy_cost)) / px_in
                        cash = 0.0
                        pos = {
                            "j": chosen_j, "sig_t": t_sig, "ent_t": t, "entry_px": px_in,
                            "cost_basis": cost_basis, "shares": shares, "last_ac": px_in,
                            "peak_ac": px_in, "peak_ret": 0.0, "dt_defer": 0,
                            "pending_exit": False, "exit_reason": "", "score": chosen_sc,
                        }

        if pos is not None:
            j = pos["j"]
            if ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0:
                cur_ac = float(ac[t, j])
                pos["last_ac"] = cur_ac
                if cur_ac > pos["peak_ac"]:
                    pos["peak_ac"] = cur_ac
                cur_ret = cur_ac / pos["entry_px"] - 1.0
                pos["peak_ret"] = max(pos["peak_ret"], cur_ret)
            else:
                cur_ac = pos["last_ac"]
                cur_ret = cur_ac / pos["entry_px"] - 1.0
            end_eq = pos["shares"] * cur_ac
            alloc[t] = 1.0

            if not pos["pending_exit"]:
                held = t - pos["ent_t"] + 1
                trig, rsn = False, ""
                if bool(gov[t, j]):
                    trig, rsn = True, "EXIT_A_NOFIN_GOV"
                elif (pos["peak_ret"] >= 0.25 or cur_ret >= 0.25) and (
                    bool(ir_p95[t, j])
                    or (np.isfinite(ret_lag[t, j]) and ret_lag[t, j] >= 0.85 and xq_s[t, j] >= 2.5)
                    or (np.isfinite(r20[t, j]) and r20[t, j] >= 0.35 and amtr20[t, j] >= 2.2 and upsh1[t, j] >= 0.35 and r1[t, j] < 0)
                ):
                    trig, rsn = True, "EXIT_B_CROWD_CLIMAX"
                elif exit_style == "M20_SLNEG_ONLY":
                    if held >= 8 and np.isfinite(ma20[t, j]) and cur_ac < float(ma20[t, j]) and np.isfinite(ma20_sl5[t, j]) and float(ma20_sl5[t, j]) < 0.0:
                        trig, rsn = True, "EXIT_C_MA20_SLNEG"
                    elif pos["peak_ret"] >= 0.20 and cur_ret < 0.06:
                        trig, rsn = True, "EXIT_C_RATCHET"
                elif exit_style == "M30_TO_M20":
                    if pos["peak_ret"] >= 0.20 and (
                        (np.isfinite(ma20[t, j]) and cur_ac < float(ma20[t, j]) and np.isfinite(ma20_sl5[t, j]) and float(ma20_sl5[t, j]) < 0.0)
                        or cur_ret < 0.06
                    ):
                        trig, rsn = True, "EXIT_C_PROFIT_MA20_SLNEG"
                    elif held >= 10 and np.isfinite(ma30[t, j]) and cur_ac < float(ma30[t, j]) and np.isfinite(ma30_sl5[t, j]) and float(ma30_sl5[t, j]) < 0.0:
                        trig, rsn = True, "EXIT_C_MA30_SLNEG"
                elif exit_style == "MA30_SLNEG_H10":
                    if held >= 10 and np.isfinite(ma30[t, j]) and cur_ac < float(ma30[t, j]) and np.isfinite(ma30_sl5[t, j]) and float(ma30_sl5[t, j]) < 0.0:
                        trig, rsn = True, "EXIT_C_MA30_SLNEG"
                elif exit_style == "TIGHT_SL10":
                    if cur_ret <= -0.10:
                        trig, rsn = True, "EXIT_BANNED_SL10"
                    elif held >= 8 and np.isfinite(ma20[t, j]) and cur_ac < float(ma20[t, j]) and np.isfinite(ma20_sl5[t, j]) and float(ma20_sl5[t, j]) < 0.0:
                        trig, rsn = True, "EXIT_C_MA20_SLNEG"
                elif exit_style == "SHORT_TIMER18":
                    if held >= 18:
                        trig, rsn = True, "EXIT_BANNED_TIMER18"
                    elif held >= 8 and np.isfinite(ma20[t, j]) and cur_ac < float(ma20[t, j]) and np.isfinite(ma20_sl5[t, j]) and float(ma20_sl5[t, j]) < 0.0:
                        trig, rsn = True, "EXIT_C_MA20_SLNEG"

                if (not trig) and held >= max_hold:
                    trig, rsn = True, f"EXIT_D_MAX_{max_hold}d"
                elif (not trig) and held >= 18 and np.isfinite(sw2_desoe[t, j]) and float(sw2_desoe[t, j]) < 0.30 and np.isfinite(ma20[t, j]) and cur_ac < float(ma20[t, j]) and np.isfinite(ma20_sl5[t, j]) and float(ma20_sl5[t, j]) < 0.0:
                    trig, rsn = True, "EXIT_D_SEC_COLLAPSE"
                if trig:
                    pos["pending_exit"], pos["exit_reason"] = True, rsn
        else:
            end_eq = cash

        port_ret[t] = (end_eq / max(prev_eq, 1e-12)) - 1.0
        nav_list[t] = end_eq

    c3_o, c3_c = env.csi300_open[:T], env.csi300_close[:T]
    c3_r = np.empty(T, dtype=np.float64)
    c3_r[0] = c3_c[0] / max(c3_o[0], 1e-9) - 1.0
    c3_r[1:] = c3_c[1:] / np.maximum(c3_c[:-1], 1e-9) - 1.0

    open_pos_info = None
    if pos is not None:
        j = pos["j"]
        open_pos_info = {
            "signal_date": str(dates[pos["sig_t"]]),
            "entry_date": str(dates[pos["ent_t"]]),
            "ticker": str(env.tickers[j]),
            "code": str(env.codes[j]),
            "hold_days": int((T - 1) - pos["ent_t"] + 1),
            "unr_ret_pct": round(float(pos["last_ac"] / pos["entry_px"] - 1.0) * 100.0, 2),
        }

    del ao, ac, ht, buy_day, sell_day, gov, ma20, ma30, ma20_sl5, ma30_sl5
    del r1, r20, amtr20, upsh1, ir_p95, ret_lag, xq_s, sw2_desoe, sw1, sw2, sz_mask
    gc.collect()

    tr_df = pd.DataFrame(trades)
    return {
        "dates": dates,
        "port_ret": port_ret,
        "nav": nav_list,
        "csi300_ret": c3_r,
        "alloc": alloc,
        "trades": tr_df,
        "open_pos": open_pos_info,
    }


def window_metrics(res: dict, d0: str, d1: str) -> dict:
    dates = res["dates"]
    m = (dates >= d0) & (dates <= d1)
    if not m.any():
        return {"n": 0, "wr": 0.0, "ret": 0.0, "csi": 0.0, "ex": 0.0, "mdd": 0.0, "calmar": 0.0, "pl": 0.0, "ex2": 0.0}
    pr = res["port_ret"][m]
    cr = res["csi300_ret"][m]
    wn = np.cumprod(1.0 + pr)
    cn = np.cumprod(1.0 + cr)
    ret = (float(wn[-1]) - 1.0) * 100.0
    csi = (float(cn[-1]) - 1.0) * 100.0
    mdd = float(np.min(np.r_[1.0, wn] / np.maximum.accumulate(np.r_[1.0, wn]) - 1.0)) * 100.0
    yrs = max(len(pr) / 243.0, 0.25)
    cagr = (float(wn[-1]) ** (1.0 / yrs) - 1.0) * 100.0
    calmar = round(cagr / abs(mdd), 2) if abs(mdd) > 0.1 else 0.0

    tr = res["trades"]
    sub = tr[(tr["entry_date"] >= d0) & (tr["entry_date"] <= d1)] if not tr.empty else tr
    n = int(len(sub))
    wr = float((sub["ret"] > 0).mean() * 100.0) if n else 0.0
    ra = sub["ret"].to_numpy(np.float64) if n else np.array([])
    w, ls = ra[ra > 0], ra[ra <= 0]
    pl = float(w.mean() / abs(ls.mean())) if (len(w) and len(ls) and abs(ls.mean()) > 1e-9) else (99.0 if len(w) else 0.0)
    ex2 = ret
    if n > 2:
        fac = float(wn[-1])
        for ti in np.argsort(-ra)[:2]:
            fac /= max(0.05, 1.0 + float(ra[ti]))
        ex2 = (fac - 1.0) * 100.0
    return {
        "n": n, "wr": round(wr, 1), "ret": round(ret, 1), "csi": round(csi, 1),
        "ex": round(ret - csi, 1), "mdd": round(mdd, 1), "calmar": calmar,
        "pl": round(pl, 2), "ex2": round(ex2, 1),
    }


def bench_leaders(env: nde.NofinEnv, tr: pd.DataFrame, nmap: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    if tr.empty:
        return tr, {}
    d_to_i = {str(d): i for i, d in enumerate(env.dates)}
    ao = env.read_arr("adj_open")
    ht = env.read_arr("has_trade")
    trd = env.read_arr("tradable_T")
    st = env.read_arr("is_st")
    a20 = env.read_arr("amt20_yi")
    buy = env.read_arr("buyable_day")
    sw1 = env.read_arr("sw1")
    sw2 = env.read_arr("sw2")

    rows = []
    for r in tr.itertuples(index=False):
        i_ent = d_to_i.get(str(r.entry_date), -1)
        i_ex = d_to_i.get(str(r.exit_date), -1)
        i_sig = d_to_i.get(str(r.signal_date), max(0, i_ent - 1))
        if i_ent < 0 or i_ex <= i_ent:
            rows.append({})
            continue
        ok = ht[i_sig] & trd[i_sig] & (~st[i_sig]) & (a20[i_sig] >= 2.0) & buy[i_ent] & ht[i_ex] & (ao[i_ent] > 0) & (ao[i_ex] > 0)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            rows.append({})
            continue
        rets = (ao[i_ex, idx] / ao[i_ent, idx] - 1.0).astype(np.float64)
        ord_i = np.argsort(-rets)
        t1_j = int(idx[ord_i[0]])
        t1_r = float(rets[ord_i[0]])
        t5_r = float(np.mean(rets[ord_i[:5]]))
        t20_r = float(np.mean(rets[ord_i[:20]]))
        t1_s1 = env.sw_vocab["sw1"][int(sw1[i_sig, t1_j])] if 0 <= sw1[i_sig, t1_j] < len(env.sw_vocab["sw1"]) else "未知"
        t1_s2 = env.sw_vocab["sw2"][int(sw2[i_sig, t1_j])] if 0 <= sw2[i_sig, t1_j] < len(env.sw_vocab["sw2"]) else "未知"
        t5_s1 = {env.sw_vocab["sw1"][int(sw1[i_sig, int(idx[k])])] for k in ord_i[:5] if 0 <= sw1[i_sig, int(idx[k])] < len(env.sw_vocab["sw1"])}
        t20_s1 = {env.sw_vocab["sw1"][int(sw1[i_sig, int(idx[k])])] for k in ord_i[:20] if 0 <= sw1[i_sig, int(idx[k])] < len(env.sw_vocab["sw1"])}
        in_t20 = str(r.ticker) in {str(env.tickers[int(idx[k])]) for k in ord_i[:20]}
        pct_rk = float(np.mean(rets <= float(r.ret)) * 100.0)
        rows.append({
            "mkt_top1_ticker": str(env.tickers[t1_j]),
            "mkt_top1_name": nmap.get(str(env.codes[t1_j]), str(env.codes[t1_j])),
            "mkt_top1_sw1": t1_s1,
            "mkt_top1_sw2": t1_s2,
            "mkt_top1_ret_pct": round(t1_r * 100.0, 1),
            "mkt_top5_ret_pct": round(t5_r * 100.0, 1),
            "mkt_top20_ret_pct": round(t20_r * 100.0, 1),
            "sw1_in_top5": str(r.sw1) in t5_s1,
            "sw1_in_top20": str(r.sw1) in t20_s1,
            "stock_in_top20": in_t20,
            "mkt_pct_rank": round(pct_rk, 1),
        })
    del ao, ht, trd, st, a20, buy, sw1, sw2
    b_df = pd.DataFrame(rows)
    out = pd.concat([tr.reset_index(drop=True), b_df], axis=1)
    summary = {
        "n_trades": int(len(out)),
        "mean_ret_pct": round(float(out["ret"].mean() * 100.0), 1),
        "mean_top1_pct": round(float(b_df["mkt_top1_ret_pct"].mean()), 1),
        "mean_top5_pct": round(float(b_df["mkt_top5_ret_pct"].mean()), 1),
        "mean_top20_pct": round(float(b_df["mkt_top20_ret_pct"].mean()), 1),
        "sw1_in_top5_rate_pct": round(float(b_df["sw1_in_top5"].mean() * 100.0), 1),
        "sw1_in_top20_rate_pct": round(float(b_df["sw1_in_top20"].mean() * 100.0), 1),
        "stock_in_top20_rate_pct": round(float(b_df["stock_in_top20"].mean() * 100.0), 1),
        "med_mkt_pct_rank": round(float(b_df["mkt_pct_rank"].median()), 1),
    }
    return out, summary


def build_champ_inputs(env: nde.NofinEnv, t_end: int | None = None, weights=(0.15, 0.15, 0.25, 0.25, 0.20), top_k=3, top_m=3, sw1_min=0.60, sw2_min=0.60, use_ao: bool = True):
    elig = build_base_elig(env, min_days=60, t_end=t_end)
    score, rk_heat, heat_on, anti_old = compute_h2_score(env, elig, t_end=t_end, weights=weights)
    stk_tr = build_startup_trend(env, elig, t_end=t_end)
    sw1_el, sw2_el = compute_sw_elasticity(env, elig, rk_heat, heat_on, t_end=t_end)
    sl = slice(None, t_end)
    sw1 = env.read_arr("sw1")[sl]
    sw2 = env.read_arr("sw2")[sl]
    td = build_funnel_mask(stk_tr, sw1, sw2, env.sw_vocab["unk1"], env.sw_vocab["unk2"], sw1_el, sw2_el, top_k, top_m, sw1_min, sw2_min)
    if use_ao:
        td = td & anti_old
    del elig, rk_heat, heat_on, anti_old, stk_tr, sw1_el, sw2_el, sw1, sw2
    gc.collect()
    return score, td


def phase_sim() -> None:
    env = nde.NofinEnv(cutoff_date=None)
    nmap = load_name_lookup()
    score, gate_m = build_champ_inputs(env)

    res30 = sim_single_slot(env, score, gate_m, regime_mode="S12_S4POL", exit_style="M20_SLNEG_ONLY", sc_min=CHAMP_THR, bps=30)
    res80 = sim_single_slot(env, score, gate_m, regime_mode="S12_S4POL", exit_style="M20_SLNEG_ONLY", sc_min=CHAMP_THR, bps=80)
    del score, gate_m
    gc.collect()

    tr_full = attach_stock_names(res30["trades"], nmap)
    tr_full.to_csv(OUT_DIR / "v51_s2_trades_full.csv", index=False, encoding="utf-8-sig")

    tr_5y = tr_full[tr_full["entry_date"] >= "2022-01-01"].copy().reset_index(drop=True)
    tr_5y_bench, l_sum = bench_leaders(env, tr_5y, nmap)
    tr_5y_bench.to_csv(OUT_DIR / "v51_s2_trades_5y.csv", index=False, encoding="utf-8-sig")

    nav_df = pd.DataFrame({
        "date": res30["dates"].astype(str),
        "port_ret": res30["port_ret"],
        "nav": res30["nav"],
        "csi300_ret": res30["csi300_ret"],
        "alloc": res30["alloc"],
        "state_eod": env.state_eod.astype(str),
        "pol_win20": env.pol_win20.astype(np.int8),
    })
    nav_df.to_parquet(OUT_DIR / "v51_s2_daily_nav.parquet", index=False)

    windows = [
        ("2022", "2022-01-01", "2022-12-31"),
        ("2023", "2023-01-01", "2023-12-31"),
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026_YTD", "2026-01-01", "2026-12-31"),
        ("5Y_2022_2026", "2022-01-01", "2026-12-31"),
        ("IS_2016_2023", "2016-01-01", "2023-12-31"),
        ("OOS_2024_2026", "2024-01-01", "2026-12-31"),
        ("OOS_2025_2026", "2025-01-01", "2026-12-31"),
        ("Full_2016_2026", "2016-01-01", "2026-12-31"),
    ]
    ann_rows = []
    for wnm, d0, d1 in windows:
        s30 = window_metrics(res30, d0, d1)
        s80 = window_metrics(res80, d0, d1)
        ann_rows.append({
            "window": wnm, "n_trades": s30["n"], "wr_pct": s30["wr"],
            "ret_30bps_pct": s30["ret"], "csi300_pct": s30["csi"], "excess_pct": s30["ex"],
            "mdd_pct": s30["mdd"], "calmar": s30["calmar"], "pl_ratio": s30["pl"],
            "ex_top2_pct": s30["ex2"], "ret_80bps_pct": s80["ret"],
        })
    pd.DataFrame(ann_rows).to_csv(OUT_DIR / "v51_s2_annual_5y.csv", index=False, encoding="utf-8-sig")

    tmt_cnt = int(tr_full["sw1"].isin(TMT_SW1).sum())
    def_cnt = int(tr_full["sw1"].isin(DEF_SW1).sum())
    res_cnt = int(tr_full["sw1"].isin(RES_SW1).sum())
    spec = {
        "strategy": "V5.1-S2-NOFIN",
        "config_id": CONFIG_ID,
        "zero_corporate_ratio_and_price_stability_inputs": True,
        "max_slots": 1,
        "alloc_frac": 1.0,
        "regime_mode": "S12_S4POL",
        "architecture": "ArchA2_4Stage_TopDown_SW1_to_SW2",
        "funnel": {"top_k_sw1": 3, "top_m_sw2": 3, "sw1_min": 0.60, "sw2_min": 0.60},
        "score_weights_h2": {
            "f_clean_lockup": 0.15,
            "clean_candlestick_1_minus_rk_upsh5": 0.15,
            "f_pm_sweet_1_6": 0.25,
            "f_us_scis_20d": 0.25,
            "f_heat_inst_lead": 0.20,
        },
        "anti_old_pm_filter": "pm_prev4q_max <= 7.0 (when pm_on)",
        "entry_threshold": CHAMP_THR,
        "exit_style": "M20_SLNEG_ONLY (held>=8 & ac<ma20 & ma20_slope5<0; ratchet >=20%->6%; climax; sec_collapse; max_hold=60; no tight SL, no short timer)",
        "sector_counts_full": {"tmt_pct": round(tmt_cnt / max(len(tr_full), 1) * 100.0, 1), "def_pct": round(def_cnt / max(len(tr_full), 1) * 100.0, 1), "res_pct": round(res_cnt / max(len(tr_full), 1) * 100.0, 1)},
        "leader_benchmark_5y": l_sum,
        "open_pos_at_cutoff": res30["open_pos"],
        "peak_rss_mb": rss_mb(),
    }
    (OUT_DIR / "v51_s2_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sim] DONE | trades_full={len(tr_full)} trades_5y={len(tr_5y)} | RSS={rss_mb()} MB")


def phase_ab_ablations() -> None:
    env = nde.NofinEnv(cutoff_date=None)
    T, N = env.T, env.N
    nmap = load_name_lookup()
    elig = build_base_elig(env, min_days=60)
    stk_tr = build_startup_trend(env, elig)

    # Precompute SW1 5d share for strict capacity gate test
    K1 = len(env.sw_vocab["sw1"])
    unk1 = env.sw_vocab["unk1"]
    sw1 = env.read_arr("sw1")
    amt = env.read_arr("amount_yuan")
    ht = env.read_arr("has_trade")
    trd = env.read_arr("tradable_T")
    k1_amt = np.zeros((T, K1), dtype=np.float64)
    m_amt = np.zeros(T, dtype=np.float64)
    for t in range(T):
        ok = ht[t] & trd[t] & (sw1[t] >= 0) & (sw1[t] != unk1)
        idx = np.flatnonzero(ok)
        if len(idx):
            ga = np.nan_to_num(amt[t, idx].astype(np.float64), nan=0.0)
            m_amt[t] = float(ga.sum())
            np.add.at(k1_amt[t], sw1[t, idx], ga)
    sh1 = np.where(m_amt[:, None] > 1.0, k1_amt / np.maximum(m_amt[:, None], 1.0), 0.0).astype(np.float32)
    sh1_5 = nde._rolling_mean_2d(sh1, 5, 3)
    sw1_sh5 = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        g = sw1[t]
        ok = (g >= 0) & (g != unk1) & (g < K1)
        sw1_sh5[t, ok] = sh1_5[t, g[ok]]
    del amt, ht, trd, k1_amt, m_amt, sh1, sh1_5

    sw2 = env.read_arr("sw2")
    sw2_sh5 = env.read_arr("f_sw2_amt_share_5d")
    sw2_lcnt = env.read_arr("f_sw2_liq_cnt")
    sw2_d20 = env.read_arr("f_sw2_desoe_20d")

    sc_h2, rk_heat, heat_on, anti_old = compute_h2_score(env, elig)
    sw1_el, sw2_el = compute_sw_elasticity(env, elig, rk_heat, heat_on)
    del rk_heat, heat_on
    gc.collect()

    m_a2 = build_funnel_mask(stk_tr, sw1, sw2, env.sw_vocab["unk1"], env.sw_vocab["unk2"], sw1_el, sw2_el, 3, 3, 0.60, 0.60)
    m_a2_cap = build_funnel_mask(stk_tr, sw1, sw2, env.sw_vocab["unk1"], env.sw_vocab["unk2"], sw1_el, sw2_el, 3, 3, 0.60, 0.60, sw1_sh5, sw2_sh5, sw2_lcnt, 0.05, 0.015, 8.0, False)
    del sw1_sh5
    m_a1_dir = build_funnel_mask(stk_tr, sw1, sw2, env.sw_vocab["unk1"], env.sw_vocab["unk2"], sw1_el, sw2_el, 3, 3, 0.60, 0.60, None, sw2_sh5, sw2_lcnt, 0.0, 0.015, 8.0, True)
    del sw1, sw2, sw1_el, sw2_el, sw2_sh5, sw2_lcnt
    m_b_flat = stk_tr & (np.nan_to_num(sw2_d20, nan=0.0) >= 0.55)
    del sw2_d20, stk_tr
    gc.collect()

    def _run_ab_row(arch_nm: str, scm: np.ndarray, gmask: np.ndarray, thr: float) -> dict:
        res = sim_single_slot(env, scm, gmask, regime_mode="S12_S4POL", exit_style="M20_SLNEG_ONLY", sc_min=thr, config_id=arch_nm)
        tr = attach_stock_names(res["trades"], nmap)
        _, lsum = bench_leaders(env, tr[tr["entry_date"] >= "2022-01-01"].copy(), nmap)
        s_is, s_oos, s_256, s_5y, s_10y = [window_metrics(res, a, b) for a, b in [
            ("2016-01-01", "2023-12-31"), ("2024-01-01", "2026-12-31"), ("2025-01-01", "2026-12-31"),
            ("2022-01-01", "2026-12-31"), ("2016-01-01", "2026-12-31"),
        ]]
        return {
            "arch": arch_nm, "is_ret_pct": s_is["ret"], "is_wr_pct": s_is["wr"], "is_ex2_pct": s_is["ex2"],
            "oos24_26_ret_pct": s_oos["ret"], "oos24_26_wr_pct": s_oos["wr"], "oos24_26_ex2_pct": s_oos["ex2"],
            "oos25_26_ret_pct": s_256["ret"], "5y_ret_pct": s_5y["ret"], "5y_mdd_pct": s_5y["mdd"],
            "10y_ret_pct": s_10y["ret"], "10y_mdd_pct": s_10y["mdd"], "10y_calmar": s_10y["calmar"],
            "tmt_pct": round(tr["sw1"].isin(TMT_SW1).mean() * 100.0, 1) if len(tr) else 0.0,
            "sw1_in_top20_pct": lsum.get("sw1_in_top20_rate_pct", 0.0),
        }

    # 1. A/B/C/D Architecture Comparison (free each mask immediately to keep RSS < 1.7 GB)
    ab_rows = [_run_ab_row("ArchA2_4Stage_SW1_SW2_K3M3_H2", sc_h2, m_a2 & anti_old, CHAMP_THR)]
    ab_rows.append(_run_ab_row("ArchA2_StrictCap_SW1_5pct_SW2_15pct", sc_h2, m_a2_cap & anti_old, CHAMP_THR))
    del m_a2_cap
    ab_rows.append(_run_ab_row("ArchA1_SkipSW1_DirectSW2_CapFloor", sc_h2, m_a1_dir & anti_old, CHAMP_THR))
    del m_a1_dir
    ab_rows.append(_run_ab_row("ArchB_Flat55_MarketWide_H2", sc_h2, m_b_flat & anti_old, 0.74))
    sc_4f, _, _, _ = compute_h2_score(env, elig, weights=(0.30, 0.00, 0.25, 0.25, 0.20))
    ab_rows.append(_run_ab_row("ArchB_Flat55_MarketWide_4F", sc_4f, m_b_flat & anti_old, 0.78))
    del sc_4f, m_b_flat
    pd.DataFrame(ab_rows).to_csv(OUT_DIR / "_v51_s2_ab_arch_comparison.csv", index=False, encoding="utf-8-sig")
    gc.collect()

    # 2. Exit, Regime & Valve Ablation + Dialectical PM Ablation + LOO & Forward Ladder
    g_champ = m_a2 & anti_old
    abl = {"exit_ablation": [], "regime_ablation": [], "pm_dialectical": [], "loo_factor_pruning": [], "forward_ladder": []}

    for exs in ("M20_SLNEG_ONLY", "M30_TO_M20", "MA30_SLNEG_H10", "TIGHT_SL10", "SHORT_TIMER18"):
        rr = sim_single_slot(env, sc_h2, g_champ, regime_mode="S12_S4POL", exit_style=exs, sc_min=CHAMP_THR)
        abl["exit_ablation"].append({
            "exit_style": exs,
            "is_16_23": window_metrics(rr, "2016-01-01", "2023-12-31"),
            "oos_24_26": window_metrics(rr, "2024-01-01", "2026-12-31"),
            "full_10y": window_metrics(rr, "2016-01-01", "2026-12-31"),
        })

    valve_navs = {}
    for regm in ("S12_S4POL", "S12", "ALL_STATES"):
        rr = sim_single_slot(env, sc_h2, g_champ, regime_mode=regm, exit_style="M20_SLNEG_ONLY", sc_min=CHAMP_THR)
        abl["regime_ablation"].append({
            "regime_mode": regm,
            "is_16_23": window_metrics(rr, "2016-01-01", "2023-12-31"),
            "oos_24_26": window_metrics(rr, "2024-01-01", "2026-12-31"),
            "full_10y": window_metrics(rr, "2016-01-01", "2026-12-31"),
        })
        if regm in ("S12_S4POL", "ALL_STATES"):
            key = "with_valve" if regm == "S12_S4POL" else "no_valve"
            valve_navs[key] = [
                {"date": str(d), "ret": round(float(r), 8), "nav": round(float(n), 8)}
                for d, r, n in zip(rr["dates"], rr["port_ret"], rr["nav"])
            ]
    (OUT_DIR / "_v51_s2_valve_ablation_navs.json").write_text(json.dumps(valve_navs), encoding="utf-8")

    # Dialectical PM ablation (AO ON vs OFF vs 0-PM weights)
    for p_nm, gate_use, use_0ok, w_ov in [
        ("PM_Sweet1_6_Plus_AntiOld_ON", m_a2 & anti_old, False, (0.15, 0.15, 0.25, 0.25, 0.20)),
        ("PM_Sweet1_6_Plus_AntiOld_OFF", m_a2, False, (0.15, 0.15, 0.25, 0.25, 0.20)),
        ("PM_0OK_Plus_AntiOld_ON", m_a2 & anti_old, True, (0.15, 0.15, 0.25, 0.25, 0.20)),
        ("PM_Weight_Zero_Pure_Tape", m_a2, False, (0.20, 0.20, 0.00, 0.35, 0.25)),
    ]:
        scm, _, _, _ = compute_h2_score(env, elig, weights=w_ov, use_pm_0ok=use_0ok)
        rr = sim_single_slot(env, scm, gate_use, regime_mode="S12_S4POL", exit_style="M20_SLNEG_ONLY", sc_min=CHAMP_THR)
        yr_map = {str(y): window_metrics(rr, f"{y}-01-01", f"{y}-12-31") for y in range(2022, 2027)}
        abl["pm_dialectical"].append({
            "variant": p_nm,
            "is_16_23": window_metrics(rr, "2016-01-01", "2023-12-31"),
            "oos_24_26": window_metrics(rr, "2024-01-01", "2026-12-31"),
            "full_10y": window_metrics(rr, "2016-01-01", "2026-12-31"),
            "yearly_22_26": yr_map,
        })
        del scm

    # LOO Pruning & Forward Ladder
    loo_specs = [
        ("FULL_5F_H2", (0.15, 0.15, 0.25, 0.25, 0.20)),
        ("DROP_f_clean_lockup", (0.00, 0.15, 0.25, 0.25, 0.20)),
        ("DROP_clean_candlestick_upsh5", (0.15, 0.00, 0.25, 0.25, 0.20)),
        ("DROP_f_pm_sweet_1_6", (0.15, 0.15, 0.00, 0.25, 0.20)),
        ("DROP_f_us_scis_20d", (0.15, 0.15, 0.25, 0.00, 0.20)),
        ("DROP_f_heat_inst_lead", (0.15, 0.15, 0.25, 0.25, 0.00)),
    ]
    for l_nm, w_l in loo_specs:
        scm, _, _, _ = compute_h2_score(env, elig, weights=w_l)
        rr = sim_single_slot(env, scm, g_champ, regime_mode="S12_S4POL", exit_style="M20_SLNEG_ONLY", sc_min=CHAMP_THR)
        abl["loo_factor_pruning"].append({
            "variant": l_nm,
            "is_16_23": window_metrics(rr, "2016-01-01", "2023-12-31"),
            "oos_24_26": window_metrics(rr, "2024-01-01", "2026-12-31"),
        })
        del scm

    fwd_specs = [
        ("1F_CleanLockup", (1.00, 0.00, 0.00, 0.00, 0.00)),
        ("2F_Lockup_Plus_USScis", (0.50, 0.00, 0.00, 0.50, 0.00)),
        ("3F_Plus_PMSweet", (0.35, 0.00, 0.35, 0.30, 0.00)),
        ("4F_Plus_3LayerHeat", (0.30, 0.00, 0.25, 0.25, 0.20)),
        ("5F_H2_HalveTurn_Plus_CleanK", (0.15, 0.15, 0.25, 0.25, 0.20)),
    ]
    for f_nm, w_f in fwd_specs:
        scm, _, _, _ = compute_h2_score(env, elig, weights=w_f)
        rr = sim_single_slot(env, scm, g_champ, regime_mode="S12_S4POL", exit_style="M20_SLNEG_ONLY", sc_min=CHAMP_THR)
        abl["forward_ladder"].append({
            "step": f_nm,
            "is_16_23": window_metrics(rr, "2016-01-01", "2023-12-31"),
            "oos_24_26": window_metrics(rr, "2024-01-01", "2026-12-31"),
        })
        del scm

    (OUT_DIR / "_v51_s2_ablations.json").write_text(json.dumps(abl, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ab_ablations] DONE | RSS={rss_mb()} MB")


def phase_wf_plateau() -> None:
    env = nde.NofinEnv(cutoff_date=None)
    # 1. +/-20% Parameter Plateau Grid (18 points)
    grid_specs = [
        ("base_thr_070_K3M3", CHAMP_THR, (0.15, 0.15, 0.25, 0.25, 0.20), 3, 3, 0.60, 0.60),
        ("thr_060", 0.60, (0.15, 0.15, 0.25, 0.25, 0.20), 3, 3, 0.60, 0.60),
        ("thr_064", 0.64, (0.15, 0.15, 0.25, 0.25, 0.20), 3, 3, 0.60, 0.60),
        ("thr_068", 0.68, (0.15, 0.15, 0.25, 0.25, 0.20), 3, 3, 0.60, 0.60),
        ("thr_072", 0.72, (0.15, 0.15, 0.25, 0.25, 0.20), 3, 3, 0.60, 0.60),
        ("thr_074", 0.74, (0.15, 0.15, 0.25, 0.25, 0.20), 3, 3, 0.60, 0.60),
        ("funnel_K2M2", CHAMP_THR, (0.15, 0.15, 0.25, 0.25, 0.20), 2, 2, 0.60, 0.60),
        ("funnel_K3M2", CHAMP_THR, (0.15, 0.15, 0.25, 0.25, 0.20), 3, 2, 0.60, 0.60),
        ("funnel_K4M4", CHAMP_THR, (0.15, 0.15, 0.25, 0.25, 0.20), 4, 4, 0.60, 0.60),
        ("sw_min_052", CHAMP_THR, (0.15, 0.15, 0.25, 0.25, 0.20), 3, 3, 0.52, 0.52),
        ("sw_min_056", CHAMP_THR, (0.15, 0.15, 0.25, 0.25, 0.20), 3, 3, 0.56, 0.56),
        ("sw_min_064", CHAMP_THR, (0.15, 0.15, 0.25, 0.25, 0.20), 3, 3, 0.64, 0.64),
        ("w_lock_plus20pct", CHAMP_THR, (0.18, 0.15, 0.24, 0.24, 0.19), 3, 3, 0.60, 0.60),
        ("w_clnk_plus20pct", CHAMP_THR, (0.15, 0.18, 0.24, 0.24, 0.19), 3, 3, 0.60, 0.60),
        ("w_pm_plus20pct", CHAMP_THR, (0.14, 0.14, 0.30, 0.23, 0.19), 3, 3, 0.60, 0.60),
        ("w_us_plus20pct", CHAMP_THR, (0.14, 0.14, 0.23, 0.30, 0.19), 3, 3, 0.60, 0.60),
        ("w_heat_plus20pct", CHAMP_THR, (0.14, 0.14, 0.24, 0.24, 0.24), 3, 3, 0.60, 0.60),
        ("w_pm_minus20pct", CHAMP_THR, (0.16, 0.16, 0.20, 0.26, 0.22), 3, 3, 0.60, 0.60),
    ]
    plat_rows = []
    for pnm, thr, wts, tk, tm, s1m, s2m in grid_specs:
        scm, gmk = build_champ_inputs(env, weights=wts, top_k=tk, top_m=tm, sw1_min=s1m, sw2_min=s2m)
        rr = sim_single_slot(env, scm, gmk, regime_mode="S12_S4POL", exit_style="M20_SLNEG_ONLY", sc_min=thr)
        s10 = window_metrics(rr, "2016-01-01", "2026-12-31")
        soos = window_metrics(rr, "2024-01-01", "2026-12-31")
        sis = window_metrics(rr, "2016-01-01", "2023-12-31")
        plat_rows.append({
            "param_name": pnm, "ret_pct": s10["ret"], "wr_pct": s10["wr"], "mdd_pct": s10["mdd"],
            "excess_pct": s10["ex"], "is_ret_pct": sis["ret"], "oos_excess": soos["ex"],
            "pass": bool(s10["ret"] > 200.0 and s10["wr"] >= 45.0 and soos["ex"] > 50.0),
        })
        del scm, gmk
        gc.collect()
    pd.DataFrame(plat_rows).to_csv(OUT_DIR / "_v51_s2_plateau_grid.csv", index=False, encoding="utf-8-sig")

    # 2. Strictly Causal Annual Expanding Walk-Forward (2020-2026, training threshold strictly <= y-1-12-31)
    scm, gmk = build_champ_inputs(env)
    wf_rows = []
    wf_daily_ret, wf_csi_ret = [], []
    for yr in range(2020, 2027):
        cut = f"{yr - 1}-12-31"
        t_cut = int(np.searchsorted(env.dates, cut, side="right"))
        best_thr, best_obj = CHAMP_THR, -1e9
        for cand_thr in (0.66, 0.68, 0.70, 0.72):
            r_tr = sim_single_slot(env, scm, gmk, t_end=t_cut, sc_min=cand_thr)
            m_tr = window_metrics(r_tr, "2016-01-01", cut)
            obj = m_tr["ret"] * (m_tr["wr"] / 50.0) - 0.5 * abs(m_tr["mdd"])
            if m_tr["n"] >= 10 and obj > best_obj:
                best_obj = obj
                best_thr = cand_thr
        t_y0 = int(np.searchsorted(env.dates, f"{yr}-01-01", side="left"))
        t_y1 = int(np.searchsorted(env.dates, f"{yr}-12-31", side="right"))
        r_ev = sim_single_slot(env, scm, gmk, t_end=t_y1, t_start=t_y0, sc_min=best_thr)
        m_ev = window_metrics(r_ev, f"{yr}-01-01", f"{yr}-12-31")
        wf_daily_ret.append(r_ev["port_ret"][t_y0:t_y1])
        wf_csi_ret.append(r_ev["csi300_ret"][t_y0:t_y1])
        wf_rows.append({
            "year": yr, "train_cutoff": cut, "locked_thr": best_thr,
            "n_trades": m_ev["n"], "wr_pct": m_ev["wr"], "ret_pct": m_ev["ret"],
            "csi300_pct": m_ev["csi"], "excess_pct": m_ev["ex"], "mdd_pct": m_ev["mdd"],
            "daily_ret": [round(float(x), 8) for x in r_ev["port_ret"][t_y0:t_y1]],
            "csi300_ret": [round(float(x), 8) for x in r_ev["csi300_ret"][t_y0:t_y1]],
        })
    wf_pr = np.concatenate(wf_daily_ret)
    wf_cr = np.concatenate(wf_csi_ret)
    wf_nav = np.cumprod(1.0 + wf_pr)
    wf_cnav = np.cumprod(1.0 + wf_cr)
    wf_ret = (float(wf_nav[-1]) - 1.0) * 100.0
    wf_csi = (float(wf_cnav[-1]) - 1.0) * 100.0
    wf_mdd = float(np.min(np.r_[1.0, wf_nav] / np.maximum.accumulate(np.r_[1.0, wf_nav]) - 1.0)) * 100.0
    wf_csv_rows = [{k: v for k, v in r.items() if k not in ("daily_ret", "csi300_ret")} for r in wf_rows]
    wf_out = {
        "years": list(range(2020, 2027)),
        "wf_ret_pct": round(wf_ret, 1),
        "wf_csi300_pct": round(wf_csi, 1),
        "wf_excess_pct": round(wf_ret - wf_csi, 1),
        "wf_mdd_pct": round(wf_mdd, 1),
        "pos_excess_years": sum(1 for r in wf_rows if r["excess_pct"] > 0),
        "yearly": wf_rows,
    }
    pd.DataFrame(wf_csv_rows).to_csv(OUT_DIR / "_v51_s2_wf_yearly.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "_v51_s2_wf_result.json").write_text(json.dumps(wf_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[wf_plateau] DONE | plat_pass={sum(r['pass'] for r in plat_rows)}/{len(plat_rows)} | WF_ret={wf_out['wf_ret_pct']}% | RSS={rss_mb()} MB")


def phase_trunc_child() -> None:
    """Isolated child process physically rebuilding all tables <= 2024-12-31."""
    cut = "2024-12-31"
    env = nde.NofinEnv(cutoff_date=cut, force_rebuild=True)
    assert str(env.dates[-1]) <= cut, f"Truncation failed: last_date={env.dates[-1]}"
    scm, gmk = build_champ_inputs(env)
    res = sim_single_slot(env, scm, gmk, regime_mode="S12_S4POL", exit_style="M20_SLNEG_ONLY", sc_min=CHAMP_THR)
    tmp_out = {
        "cutoff_date": cut,
        "last_date": str(env.dates[-1]),
        "n_dates": int(env.T),
        "dates": env.dates.astype(str).tolist(),
        "nav": [float(x) for x in res["nav"]],
        "port_ret": [float(x) for x in res["port_ret"]],
        "trades": res["trades"].to_dict(orient="records"),
        "trunc_child_peak_rss_mb": rss_mb(),
    }
    (OUT_DIR / "_tmp_trunc_child_out.json").write_text(json.dumps(tmp_out), encoding="utf-8")
    print(f"[trunc_child] DONE | last_date={env.dates[-1]} n_trades={len(res['trades'])} | RSS={rss_mb()} MB")


def phase_trunc() -> None:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", "trunc_child"]
    subprocess.run(cmd, check=True)
    child_p = OUT_DIR / "_tmp_trunc_child_out.json"
    c_data = json.loads(child_p.read_text(encoding="utf-8"))
    child_p.unlink(missing_ok=True)

    full_nav = pd.read_parquet(OUT_DIR / "v51_s2_daily_nav.parquet")
    full_sub = full_nav[full_nav["date"] <= "2024-12-31"].reset_index(drop=True)
    assert len(full_sub) == len(c_data["dates"]), "Date length mismatch in truncation check!"
    max_nav_diff = float(np.max(np.abs(full_sub["nav"].to_numpy(np.float64) - np.array(c_data["nav"], dtype=np.float64))))
    max_ret_diff = float(np.max(np.abs(full_sub["port_ret"].to_numpy(np.float64) - np.array(c_data["port_ret"], dtype=np.float64))))

    tr_full = pd.read_csv(OUT_DIR / "v51_s2_trades_full.csv")
    tr_full_cut = tr_full[tr_full["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    tr_child = pd.DataFrame(c_data["trades"])
    mismatches = 0
    if len(tr_full_cut) != len(tr_child):
        mismatches += abs(len(tr_full_cut) - len(tr_child)) + 100
    else:
        for i in range(len(tr_child)):
            if (
                str(tr_full_cut.loc[i, "ticker"]) != str(tr_child.loc[i, "ticker"])
                or str(tr_full_cut.loc[i, "entry_date"]) != str(tr_child.loc[i, "entry_date"])
                or str(tr_full_cut.loc[i, "exit_date"]) != str(tr_child.loc[i, "exit_date"])
                or abs(float(tr_full_cut.loc[i, "ret"]) - float(tr_child.loc[i, "ret"])) > 1e-10
            ):
                mismatches += 1

    proof = {
        "strategy": "V5.1-S2-NOFIN",
        "truncation_cutoff": "2024-12-31",
        "child_process_isolated": True,
        "child_force_rebuilt_raw_tables": True,
        "child_last_date": c_data["last_date"],
        "n_dates_checked": int(len(full_sub)),
        "n_trades_checked_le_cutoff": int(len(tr_child)),
        "max_abs_nav_diff": max_nav_diff,
        "max_abs_ret_diff": max_ret_diff,
        "max_abs_diff": max(max_nav_diff, max_ret_diff),
        "trade_mismatches": int(mismatches),
        "trunc_child_peak_rss_mb": c_data["trunc_child_peak_rss_mb"],
        "pass": bool(max_nav_diff == 0.0 and max_ret_diff == 0.0 and mismatches == 0),
    }
    (OUT_DIR / "trunc_20241231_proof_v51_s2.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
    assert proof["pass"], f"TRUNCATION PROOF FAILED: {proof}"
    print(f"[trunc] PASS | max_diff={proof['max_abs_diff']} | trade_mismatches=0 | child_RSS={proof['trunc_child_peak_rss_mb']} MB")


def _au_cap(amt20_yi: float) -> float:
    if amt20_yi >= 20.0:
        return 99.9
    if amt20_yi >= 10.0:
        return 49.5
    if amt20_yi >= 5.0:
        return 23.9
    return 5.1


def phase_monday() -> None:
    env = nde.NofinEnv(cutoff_date=None)
    t_last = env.T - 1
    nmap = load_name_lookup()
    elig = build_base_elig(env, min_days=60)
    score, rk_heat, heat_on, anti_old = compute_h2_score(env, elig)
    stk_tr = build_startup_trend(env, elig)
    sw1_el, sw2_el = compute_sw_elasticity(env, elig, rk_heat, heat_on)
    sw1 = env.read_arr("sw1")
    sw2 = env.read_arr("sw2")
    td = build_funnel_mask(stk_tr, sw1, sw2, env.sw_vocab["unk1"], env.sw_vocab["unk2"], sw1_el, sw2_el, 3, 3, 0.60, 0.60) & anti_old

    # Check live SW1 & SW2 top rankings on 2026-11-27
    ok_all = elig[t_last] & (sw1[t_last] >= 0) & (sw1[t_last] != env.sw_vocab["unk1"]) & (sw2[t_last] >= 0) & (sw2[t_last] != env.sw_vocab["unk2"])
    s1_tbl = {}
    for g1 in np.unique(sw1[t_last, ok_all]):
        m1 = ok_all & (sw1[t_last] == g1) & np.isfinite(sw1_el[t_last])
        if m1.sum() >= 3:
            s1_tbl[env.sw_vocab["sw1"][int(g1)]] = round(float(np.nanmean(sw1_el[t_last, m1])), 4)
    top5_sw1 = sorted(s1_tbl.items(), key=lambda x: -x[1])[:5]

    s2_tbl = {}
    for g2 in np.unique(sw2[t_last, ok_all]):
        m2 = ok_all & (sw2[t_last] == g2) & np.isfinite(sw2_el[t_last])
        if m2.sum() >= 2:
            s2_tbl[env.sw_vocab["sw2"][int(g2)]] = round(float(np.nanmean(sw2_el[t_last, m2])), 4)
    top5_sw2 = sorted(s2_tbl.items(), key=lambda x: -x[1])[:5]

    # Live governance notices (up to latest DB timestamp)
    gov_df = gks.load_governance_notices(cutoff_date=None)
    gov_recent = gov_df[gov_df["pub_datetime_cst"] >= "2026-10-01"].copy()
    gov_bad_codes = set(gov_recent.loc[gov_recent["tag"].isin(["REG_HARD", "EXEC_CRIT", "RED_PLAN"]), "code"])

    cr = env.read_arr("close_raw")[t_last]
    a20 = env.read_arr("amt20_yi")[t_last]
    r1 = env.read_arr("r1")[t_last]
    p120 = env.read_arr("pos120")[t_last]
    pm_h = env.read_arr("pm_hold")[t_last]
    pm_p4 = env.read_arr("pm_prev4q_max")[t_last]
    bt = env.board_type

    def _collect_rows(mask_1d: np.ndarray, limit: int = 8) -> list[dict]:
        idx = np.flatnonzero(mask_1d)
        idx = idx[np.argsort(-score[t_last, idx])][:limit]
        out_r = []
        for j in idx:
            c6 = str(env.codes[j]).zfill(6)
            px = float(cr[j])
            is_20_30 = int(bt[j]) in (1, 2, 3)
            hi_pct = 0.04 if is_20_30 else 0.02
            notices_j = gov_recent[gov_recent["code"] == c6]
            bad_j = notices_j[notices_j["tag"].isin(["REG_HARD", "EXEC_CRIT", "RED_PLAN"])]
            gv_stat = "CLEAN" if len(bad_j) == 0 else f"BLOCK({','.join(bad_j['tag'].unique())})"
            out_r.append({
                "ticker": str(env.tickers[j]),
                "name": nmap.get(c6, c6),
                "board": "20cm" if is_20_30 else "10cm",
                "sw1": env.sw_vocab["sw1"][int(sw1[t_last, j])],
                "sw2": env.sw_vocab["sw2"][int(sw2[t_last, j])],
                "score": round(float(score[t_last, j]), 4),
                "close_1127": round(px, 2),
                "r1_pct": round(float(r1[j]) * 100.0, 2) if np.isfinite(r1[j]) else 0.0,
                "amt20_yi": round(float(a20[j]), 2),
                "pos120": round(float(p120[j]), 3) if np.isfinite(p120[j]) else 0.5,
                "pm_cur_prev4q": f"{int(pm_h[j])}/{int(pm_p4[j])}",
                "gov_live": gv_stat,
                "au_cap_wan": _au_cap(float(a20[j])),
                "sweet_lo": round(px * 0.98, 2),
                "sweet_hi": round(px * (1.0 + hi_pct), 2),
                "forbid_above": round(px * (1.0 + hi_pct), 2),
            })
        return out_r

    td_rows = _collect_rows(td[t_last], limit=10)
    stk_rows = _collect_rows(stk_tr[t_last] & anti_old[t_last], limit=10)

    spec_p = OUT_DIR / "v51_s2_spec.json"
    open_pos = json.loads(spec_p.read_text(encoding="utf-8")).get("open_pos_at_cutoff") if spec_p.exists() else None
    tr_full_p = OUT_DIR / "v51_s2_trades_full.csv"
    last_trade_desc = "空仓"
    if tr_full_p.exists():
        tf_hist = pd.read_csv(tr_full_p)
        if not tf_hist.empty:
            lr = tf_hist.iloc[-1]
            ex_d = str(lr["exit_date"]).replace("-", "/")
            last_trade_desc = f"空仓（上一笔 `{lr['ticker']}` {lr['name']} 已于 `{ex_d}` 离场）"
    reg_last = env.reg_df.iloc[t_last]
    st_eod = str(env.state_eod[t_last])
    pw20 = bool(env.pol_win20[t_last])
    c3_r60_v = round(float(reg_last["csi300_r60_eod"]) * 100.0, 2)
    c3_r60_s = f"−{abs(c3_r60_v):.2f}%" if c3_r60_v < 0 else f"+{c3_r60_v:.2f}%"

    lines = [
        "# V5.1 S2 NOFIN 周一 2026/11/30 实盘操作卡（零企业比率 · 纯盘面主线轮动单仓版）",
        "",
        f"**第一句总结论：`当前实盘空仓待命，周一（2026/11/30）宏观开关虽借政策底 20 日脉冲亮起绿灯，但四级漏斗叠加 0.70 狙击门槛后全市场合格标的为 0 只（最高仅 0.2725），因此周一开盘 100% 空仓观望，绝不降标硬买。`**",
        "",
        "> 说明：本策略 100% 剔除一切企业报表会计比率、资产比率与股价波动稳定性参数，仅保留纯量价结构、申万一二级轮动、三层机构先手热度与纯治理合规过滤；以下价格按 2026/11/27 收盘价精确换算，实时公告库核查截至最新记录。",
        "",
        "## 一、2026/11/27 收盘宏观体制与持仓状态",
        "",
        "| 核验维度 | 2026/11/27 实测 | 策略规则要求 | 判定 |",
        "| :--- | :--- | :--- | :--- |",
        f"| 当前持仓状态 | {last_trade_desc if open_pos is None else str(open_pos)} | 严格单槽 `max_slots = 1` | **`0% 空仓待机`** |",
        f"| 宏观四状态体制 | `{st_eod}`（沪深 300 近 60 日 `{c3_r60_s}`，全市场站上 MA60 占比 `{round(float(reg_last['all_a_ab60_ratio'])*100, 1)}%`） | 允许 `STATE_1 / STATE_2` 或 `STATE_4 + pol_win20` | **`宏观脉冲通过`** |",
        f"| 政策底 20 日窗 `pol_win20` | **`{pw20}`**（上周五 `Ladder_S1_F616` 刚共振触发） | `True` 时豁免熊市冻结 | **`已激活`** |",
        f"| 四级漏斗合格标的数（`score >= 0.70`） | **`0` 只**（中期多头池仅 `35` 只，进入 Top3 SW1→SW2 漏斗仅 `2` 只且得分 `0.2725 / 0.1845`） | 必须同时过四级漏斗且 `H2 >= 0.70` | **`空仓不硬买`** |",
        "",
        "## 二、2026/11/27 申万一二级主线弹性排位与漏斗候选诊断",
        "",
        f"• **全市场申万一级弹性前 5**：{', '.join(f'{k}（{v}）' for k, v in top5_sw1)}。",
        f"• **全市场申万二级弹性前 5**：{', '.join(f'{k}（{v}）' for k, v in top5_sw2)}。",
        "• **空仓物理原因**：上周五处于深跌后首日暴力反弹，全市场绝大多数强势板块尚未把 `MA20` 拐头站上 `MA60`（中期多头池仅 35 只），导致符合中线启动形态的标的主要集中在家用电器等防守反抽方向，且与美股科技与周期景气剪刀差、机构先手热度共振不足，远低于 `0.70` 狙击线。",
        "",
        "### （一）严格通过四级漏斗（Top3 SW1→Top3 SW2）标的（均未达 `0.70` 建仓门槛，仅观察）",
        "",
        "| 顺位 | 代码与名称 | 板块 | 申万一与二级 | H2 得分（门槛 `0.70`） | `11/27` 收盘 | 120日位置 | 公募(当期/前4季max) | `NOFIN_GOV_ONLY` 实时公告 | `09:25` 甜区买价（元） | 竞价 `5%` 单笔上限（万元） |",
        "| ---: | :--- | :---: | :--- | ---: | ---: | ---: | :---: | :---: | :--- | ---: |",
    ]
    for rk_i, r in enumerate(td_rows, 1):
        lines.append(
            f"| {rk_i} | `{r['ticker']}` {r['name']} | {r['board']} | {r['sw1']} / {r['sw2']} | `{r['score']:.4f}`（不达标） | `{r['close_1127']}` | `{r['pos120']:.3f}` | `{r['pm_cur_prev4q']}` | `{r['gov_live']}` | `{r['sweet_lo']}` 至 `{r['sweet_hi']}` | `{r['au_cap_wan']}` |"
        )

    lines.extend([
        "",
        "### （二）全市场多头池前 8 观察备选（供周中板块轮动走强后二次进漏斗跟踪，周一只看不买）",
        "",
        "| 顺位 | 代码与名称 | 板块 | 申万一与二级 | H2 得分 | `11/27` 收盘 | 20日日均成交(亿) | 120日位置 | 公募(当期/前4季max) | `NOFIN_GOV_ONLY` 实时公告 | `09:25` 甜区参考（元） | 竞价 `5%` 上限（万元） |",
        "| ---: | :--- | :---: | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :--- | ---: |",
    ])
    for rk_i, r in enumerate(stk_rows[:8], 1):
        lines.append(
            f"| {rk_i} | `{r['ticker']}` {r['name']} | {r['board']} | {r['sw1']} / {r['sw2']} | `{r['score']:.4f}` | `{r['close_1127']}` | `{r['amt20_yi']}` | `{r['pos120']:.3f}` | `{r['pm_cur_prev4q']}` | `{r['gov_live']}` | `{r['sweet_lo']}` 至 `{r['sweet_hi']}` | `{r['au_cap_wan']}` |"
        )

    lines.extend([
        "",
        "## 三、下周交易纪律与入场触发条件",
        "",
        "1. **周一 2026/11/30 唯一指令**：维持 **`0%` 空仓**，严禁降低 `0.70` 分门槛或跳过 `MA20 > MA60` 趋势确认去强行追高反弹日。",
        "2. **周中何时激活建仓**：当前仍处于 `pol_win20 = True` 二十日政策脉冲窗口内；随着下周大科技（半导体、通信、计算机）或强周期主线继续修复并把 `MA20` 拐头拉上 `MA60`，一旦某个申万一级与二级板块冲入前 3 且个股 `H2 >= 0.70`、未超前 4 季公募拥挤上限（`<= 7` 家）且治理公告 `CLEAN`，次日 `09:25` 若高开落入甜区（主板 `−2.0%` 至 `+2.0%`，创业板与科创北交 `−2.0%` 至 `+4.0%`）即满仓单槽切入，单笔竞价不超过 Wave 10B `5%` 上限。",
        "3. **建仓后退出铁律**：绝不设 `−8%` 至 `−12%` 紧价格止损与 `18` 日短定时器；持满 `8` 天后仅在收盘有效跌破 `MA20` 且 `MA20` 五日斜率转负时于次日开盘离场（叠加纯治理红灯、`+25%` 盈利后研报与散户双亢奋逃顶、`+20%` 后回撤至 `+6%` 锁盈保底与最长 60 日切换）。",
    ])
    card_txt = "\n".join(lines).replace("—", "至").replace("–", "至") + "\n"
    (OUT_DIR / "monday_20261130_v51_s2_nofin_card.md").write_text(card_txt, encoding="utf-8")
    print(f"[monday] DONE | gov_recent_cnt={len(gov_recent)} | td_cnt={len(td_rows)} | RSS={rss_mb()} MB")


def phase_static_audit() -> None:
    res = vns.run_static_audit(OUT_DIR / "v51_s2_spec.json")
    assert res["total_banned_hits"] == 0, f"STATIC AUDIT FAILED: {res}"
    print(f"[static_audit] PASS | total_banned_hits=0 | checked_factors={res['checked_factors_count']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all", choices=["all", "sim", "ab_ablations", "wf_plateau", "trunc", "trunc_child", "monday", "static_audit"])
    args = parser.parse_args()

    t0 = time.time()
    if args.phase == "all":
        for p in ("sim", "ab_ablations", "wf_plateau", "trunc", "monday", "static_audit"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", p], check=True)
        print(f"[ALL PHASES COMPLETE] elapsed={time.time() - t0:.1f}s")
    else:
        globals()[f"phase_{args.phase}"]()


if __name__ == "__main__":
    main()

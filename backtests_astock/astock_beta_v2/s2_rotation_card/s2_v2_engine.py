#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_v2_engine.py
Locked V22.0 Transparent Discrete Scorecard (Base 60 + 12 Discrete Rules, Threshold >= 93),
4-Stage Capacity Funnel (Zero Market-Cap Cap, Zero BSE 30cm), Dual Scenarios (A & B),
Step-1 Open Gap Red Line (Top-3 Deferral), and Exclusive Exit Tree for Strategy 2.
Streamed mmap rule evaluation keeps Peak RSS well below 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

BASE_SCORE = 60
ENTRY_THRESHOLD = 93
K1_TOP = 3
K2_TOP = 3
DEFER_TOP_N = 3
MIN_HOLD_DAYS = 5
MAX_HOLD_DAYS = 60
CLIMAX_PEAK_RET = 0.30
BEAR_GATE_NAME = "g1c"
FORCE_BEAR_EXIT = True

RULE_ORDER = [
    "R1_cycle", "R2_brk_vol", "R3_ignite", "R4_broker",
    "R5_fund", "R6_sw2_cap_turn", "R7_inst_theme", "R8_scen_tag",
    "R9_xq_gb", "R10_lhb_climax", "R11_sec_heat", "R12_pm_crowd",
]


def cost_pair(rt_bps: int) -> tuple[float, float]:
    if rt_bps == 30:
        return 0.00125, 0.00175
    if rt_bps == 80:
        return 0.00375, 0.00425
    half = rt_bps / 20000.0
    return half - 0.00025, half + 0.00025


@contextmanager
def _stream_npy(env: dict, filename: str, is_extra: bool = False):
    p = (env["extra_cdir"] if is_extra else env["base_cdir"]) / filename
    m = np.load(p, mmap_mode="r")
    try:
        yield m if is_extra else m[env["i0"]:env["i_end"]]
    finally:
        if isinstance(m, np.memmap) and getattr(m, "mode", "r") != "r":
            try:
                m.flush()
            except Exception:
                pass
        del m


def compute_scenarios(env: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compute mutually exclusive Scenario A / B masks with streamed mmap reads."""
    T, N = env["T"], env["N"]
    K2, unk2 = env["K2"], env["unk2"]
    ac, ma20, ma60 = env["ac"], env["ma20"], env["ma60"]
    p180, dd60, dd120 = env["pos180"], env["dd60"], env["dd120"]

    sA_f = np.zeros((T, N), dtype=bool)
    sB_f = np.zeros((T, N), dtype=bool)
    with _stream_npy(env, "f_intra_sw2_r60.npy") as in_r60, \
         _stream_npy(env, "f_intra_sw2_r3.npy") as in_r3, \
         _stream_npy(env, "f_sw2_dd60.npy") as sw2_dd60, \
         _stream_npy(env, "f_fh_sweet_qoq.npy") as fh_sq, \
         _stream_npy(env, "f_pm_newface_anti_old.npy") as pm_nf, \
         _stream_npy(env, "br_fc_30d.npy", is_extra=True) as br_fc, \
         _stream_npy(env, "pm_prev4q_max.npy") as pm_p4, \
         _stream_npy(env, "fh_cnt.npy") as fhc:
        for t in range(T):
            g2t = env["sw2"][t]
            ok2 = (g2t >= 0) & (g2t < K2) & (g2t != unk2)
            if not ok2.any():
                continue
            secA = np.zeros(N, dtype=bool); secA[ok2] = env["k2_scenA"][t, g2t[ok2]]
            secB = np.zeros(N, dtype=bool); secB[ok2] = env["k2_scenB"][t, g2t[ok2]]
            a_cand = (
                (ac[t] > ma20[t])
                & np.isfinite(p180[t]) & (p180[t] >= 0.48) & (p180[t] <= 0.90)
                & (secA | (in_r60[t] >= 0.70) | (sw2_dd60[t] <= -0.04))
            )
            b_inst = (
                (fh_sq[t] >= 0.60)
                | (pm_nf[t] >= 1.0)
                | (br_fc[t] >= 1)
                | (env["h_lead"][t] >= 0.25)
            )
            b_cand = (
                (~a_cand)
                & (ma20[t] < ma60[t])
                & ((dd60[t] <= -0.20) | (dd120[t] <= -0.30))
                & (pm_p4[t] <= 2) & (fhc[t] <= 60)
                & (secB | (in_r3[t] >= 0.65))
                & b_inst
            )
            sA_f[t] = a_cand
            sB_f[t] = b_cand
    gc.collect()
    return sA_f, sB_f


def compute_single_rule(env: dict, rk: str, sA_f: np.ndarray, sB_f: np.ndarray) -> np.ndarray:
    """Compute a single discrete int8 rule matrix on demand and close any temporary mmaps immediately."""
    T, N = env["T"], env["N"]
    a = np.zeros((T, N), dtype=np.int8)
    ac, ma20, p180, r1 = env["ac"], env["ma20"], env["pos180"], env["r1"]

    if rk == "R1_cycle":
        a[(ac > ma20) & (p180 >= 0.45) & (p180 < 0.55)] = 4
        a[(ac > ma20) & (p180 >= 0.55) & (p180 <= 0.88)] = 8
        a[p180 > 0.92] = -6
        a[sB_f] = 9
    elif rk == "R2_brk_vol":
        with _stream_npy(env, "brk180_raw.npy", is_extra=True) as b180, _stream_npy(env, "amt20v60.npy") as a2060:
            a[b180 >= 0.86] = 3
            a[b180 >= 0.92] = 6
            a[a2060 >= 1.55] += 4
    elif rk == "R3_ignite":
        outp = r1 - env["sw2_r1"]
        amtr = env["amtr20"]
        a[(r1 >= 0.02) & (outp >= 0.01) & (amtr >= 1.1)] = 3
        a[(r1 >= 0.04) & (outp >= 0.015) & (amtr >= 1.2)] = 6
        a[env["is_20cm"][None, :] & (r1 >= 0.06) & (amtr >= 1.3)] = 10
    elif rk == "R4_broker":
        with _stream_npy(env, "br_fc_30d.npy", is_extra=True) as bfc, _stream_npy(env, "f_br_cov_accel.npy") as bacc:
            a[np.isfinite(bacc) & (bacc >= 1.5)] = 4
            a[bfc >= 1] = 8
            a[bfc >= 2] = 12
    elif rk == "R5_fund":
        with _stream_npy(env, "f_fh_sweet_qoq.npy") as fhsq, _stream_npy(env, "f_pm_newface_anti_old.npy") as pmnf:
            a[fhsq >= 0.50] = 2
            a[fhsq >= 0.78] = 6
            a[fhsq >= 0.95] = 10
            a[pmnf >= 1.0] += 4
    elif rk == "R6_sw2_cap_turn":
        with _stream_npy(env, "f_sw2_liq_cnt.npy") as lcnt, _stream_npy(env, "f_sw2_dd60.npy") as s2dd:
            a[lcnt >= 132] = 4
            a[lcnt >= 185] = 8
            a[(s2dd <= -0.05) & (env["sw2_d5"] >= 0.65)] += 5
    elif rk == "R7_inst_theme":
        hl = env["h_lead"]
        fin_h = np.isfinite(hl)
        a[fin_h & (hl < 0.0)] = -4
        a[fin_h & (hl < -0.50)] = -8
        a[fin_h & (hl >= 0.30)] = 5
        a[fin_h & (hl >= 0.90)] = 8
        with _stream_npy(env, "f_kpl_concept_pulse.npy") as kpl, \
             _stream_npy(env, "rk_wave_tier_w25.npy", is_extra=True) as rkw, \
             _stream_npy(env, "rk_20cm_elastic.npy", is_extra=True) as rk20:
            a[kpl >= 1.0] += 5
            mw = rkw >= 0.90
            a[(~mw) & (rk20 >= 0.90)] += 4
            a[mw] += 5
    elif rk == "R8_scen_tag":
        a[sA_f] = 6
        a[sB_f] = 8
    elif rk == "R9_xq_gb":
        with _stream_npy(env, "rk_xq_surge.npy", is_extra=True) as xq, _stream_npy(env, "rk_gb_euph.npy", is_extra=True) as gb:
            a[np.isfinite(xq) & (xq >= 0.4900)] = -6
            a[(np.isfinite(xq) & (xq >= 0.4929)) | (env["xq_5v60"] > 0.0)] = -14
            d_gb = np.zeros((T, N), dtype=np.int8)
            d_gb[np.isfinite(gb) & (gb >= 0.789)] = -5
            d_gb[np.isfinite(gb) & (gb >= 0.869)] = -10
            a[:] += d_gb
    elif rk == "R10_lhb_climax":
        with _stream_npy(env, "rk_lhb_lhasa_20d.npy", is_extra=True) as lh:
            a[np.isfinite(lh) & (lh >= 0.468)] = -5
            a[np.isfinite(lh) & (lh >= 0.882)] = -10
            a[(p180 >= 0.70) & (env["amtr20"] >= 2.2) & (env["upsh1"] >= 0.35) & (r1 < 0)] += -14
    elif rk == "R11_sec_heat":
        stk = env["sw2_streak"]
        a[stk >= 1] = -6
        a[stk >= 3] = -12
        a[env["sw2_sh5"] >= 0.052] += -5
        a[env["sw2_zt5"] >= 0.035] += -4
        with _stream_npy(env, "f_heat_mainline_z120.npy") as hm:
            d_hm = np.zeros((T, N), dtype=np.int8)
            d_hm[hm >= 2.5] = -4
            d_hm[hm >= 3.5] = -8
            a[:] += d_hm
    elif rk == "R12_pm_crowd":
        with _stream_npy(env, "pm_prev4q_max.npy") as pmp4, _stream_npy(env, "fh_cnt.npy") as fhc:
            a[(pmp4 >= 2) | (fhc >= 150)] = -4
            a[(pmp4 >= 3) | (fhc >= 265)] = -10
    gc.collect()
    return a


def compute_scorecard(env: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sc (T, N) int16 by streaming one rule at a time so Peak RSS stays low."""
    sA_f, sB_f = compute_scenarios(env)
    sc = np.full((env["T"], env["N"]), BASE_SCORE, dtype=np.int16)
    for rk in RULE_ORDER:
        arr = compute_single_rule(env, rk, sA_f, sB_f)
        sc[:] += arr
        del arr
    gc.collect()
    return sc, sA_f, sB_f


def point_breakdowns(env: dict, pairs: list[tuple[int, int]], sA_f: np.ndarray, sB_f: np.ndarray) -> list[dict[str, int]]:
    """Compute exact per-rule discrete breakdowns ONLY at specified (t, j) points."""
    out = [{} for _ in pairs]
    for rk in RULE_ORDER:
        arr = compute_single_rule(env, rk, sA_f, sB_f)
        for idx, (ts, j) in enumerate(pairs):
            out[idx][rk] = int(arr[ts, j])
        del arr
    return out


def build_funnel(
    env: dict,
    k1: int = K1_TOP,
    k2: int = K2_TOP,
    use_rot_gate: bool = True,
    bj_only: bool = False,
) -> tuple[np.ndarray, list[int], list[int]]:
    T, N = env["T"], env["N"]
    K1, K2, unk1, unk2 = env["K1"], env["K2"], env["unk1"], env["unk2"]
    ac, ma20, ma60 = env["ac"], env["ma20"], env["ma60"]
    p180, dd60, dd120, r1, r3 = env["pos180"], env["dd60"], env["dd120"], env["r1"], env["r3"]

    cand_a = (ac > ma20) & np.isfinite(p180) & (p180 >= 0.45) & (p180 <= 0.90)
    cand_b = (ma20 < ma60) & ((dd60 <= -0.20) | (dd120 <= -0.30)) & ((r1 >= 0.03) | (r3 >= 0.04)) & (env["amtr20"] >= 1.2) & (p180 < 0.65)
    base_elig = (env["ht"] & (~env["gov"]) & env["is_bj"][None, :] & (env["cr"] >= 1.2) & (env["a20"] >= 0.05)) if bj_only else env["elig"]
    cand = base_elig & (cand_a | cand_b)

    sw1_m, sw2_m = env["sw1"], env["sw2"]
    funnel = np.zeros((T, N), dtype=bool)
    last_top1: list[int] = []
    last_top2: list[int] = []
    for t in range(T):
        if bj_only:
            funnel[t] = cand[t]
            continue
        ok = cand[t] & (env["sw1_sh5"][t] >= 0.05) & (env["sw2_sh5"][t] >= 0.015) & (env["sw2_lcnt"][t] >= 8.0)
        if use_rot_gate and not env["mkt_rot"][t]:
            g2t = sw2_m[t]
            ok2 = (g2t >= 0) & (g2t < K2) & (g2t != unk2)
            rm = np.zeros(N, dtype=bool)
            rm[ok2] = env["k2_rot_base"][t, g2t[ok2]]
            ok &= rm
        if not ok.any():
            continue
        g1t = sw1_m[t]
        s1_sc = {
            int(g1): float(np.nanmean(env["sw1_el"][t, ok & (g1t == g1)]))
            for g1 in np.unique(g1t[ok])
            if 0 <= g1 < K1 and g1 != unk1 and (ok & (g1t == g1)).sum() >= 2
        }
        top1 = [k for k, _ in sorted(s1_sc.items(), key=lambda x: -x[1])[:k1]]
        if not top1:
            continue
        ms1 = ok & np.isin(g1t, top1)
        g2t = sw2_m[t]
        s2_sc = {
            int(g2): float(np.nanmean(env["sw2_el"][t, ms1 & (g2t == g2)])) - 0.10 * min(float(env["k_streak"][t, g2]), 5.0)
            for g2 in np.unique(g2t[ms1])
            if 0 <= g2 < K2 and g2 != unk2
        }
        top2 = [k for k, _ in sorted(s2_sc.items(), key=lambda x: -x[1])[:k2]]
        if top2:
            funnel[t] = ms1 & np.isin(g2t, top2)
        if t == T - 1:
            last_top1, last_top2 = top1, top2
    return funnel, last_top1, last_top2


def simulate_s2(
    env: dict,
    sc: np.ndarray,
    sA_f: np.ndarray,
    sB_f: np.ndarray,
    funnel: np.ndarray,
    pit_names: dict[str, list[tuple[str, str, str]]],
    lookup_fn,
    d_lo: str = "2021-01-04",
    d_hi: str | None = None,
    rt_bps: int = 30,
    thr: int = ENTRY_THRESHOLD,
    bear_gate_name: str = BEAR_GATE_NAME,
    force_bear_exit: bool = FORCE_BEAR_EXIT,
    gap_mode: str = "step1",
    use_rot_gate: bool = True,
    min_h: int = MIN_HOLD_DAYS,
    max_h: int = MAX_HOLD_DAYS,
) -> dict:
    dates = env["dates"]
    T = env["T"]
    i_lo = max(0, int(np.searchsorted(dates, d_lo, side="left")))
    i_hi = min(T - 1, (int(np.searchsorted(dates, d_hi, side="right")) - 1) if d_hi is not None else (T - 1))

    bear_gate = env[bear_gate_name]
    env_allow = bear_gate & (env["rebound_ok"] if use_rot_gate else True)
    ao, ac, pac, ht = env["ao"], env["ac"], env["pac"], env["ht"]
    ma20, ma60, ma20_sl5 = env["ma20"], env["ma60"], env["ma20_sl5"]
    buy_d, sell_d, gov = env["buy_d"], env["sell_d"], env["gov"]
    r1, r20 = env["r1"], env["r20"]
    tie = (env["sw2_el"] + 0.1 * np.clip(np.nan_to_num(env["h_lead"], nan=0.0), -1, 2)).astype(np.float32)

    cost_buy, cost_sell = cost_pair(rt_bps)
    cash, pos, last_exit = 1.0, None, -99
    pret = np.zeros(T, dtype=np.float64)
    trades: list[dict] = []
    diag = {
        "n_active_days": 0, "passing_counts": [], "gap_skips": 0,
        "defer_rank2_or_3": 0, "all3_gap_blocks": 0, "open_pos_eod": None,
    }

    def _rec_trade(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str) -> None:
        ts, j = p["sig_t"], p["j"]
        sig_ds = str(dates[ts])
        c6 = str(env["codes"][j])
        nm = lookup_fn(c6, sig_ds, pit_names, str(env["tickers"][j]))
        sA_v, sB_v = bool(p["sA"]), bool(p["sB"])
        scen_lbl = "A_趋势重启" if sA_v else ("B_深洗反攻" if sB_v else "中性过渡")
        c3_e = float(env["c3o"][p["ent_t"]])
        c3_x = float(env["c3c"][ex_t]) if rsn == "HOLDING_OPEN_EOD" else float(env["c3o"][ex_t])
        trades.append({
            "sig_t": int(ts), "j": int(j),
            "ticker": str(env["tickers"][j]), "code": c6, "name": nm,
            "sw1": env["sw1_names"][int(env["sw1"][ts, j])],
            "sw2": env["sw2_names"][int(env["sw2"][ts, j])],
            "signal_date": sig_ds, "entry_date": str(dates[p["ent_t"]]), "exit_date": str(dates[ex_t]),
            "year": int(sig_ds[:4]), "hold_days": int(ex_t - p["ent_t"]),
            "pick_rank": int(p["rank"]), "open_gap_pct": float(p["gap"]),
            "score": int(p["sc"]), "scenario": scen_lbl,
            "scenA_hit": sA_v, "scenB_hit": sB_v, "below_ma60_at_entry": bool(p["bm60"]),
            "exit_reason": rsn, "entry_adj_px": float(p["px_in"]), "exit_adj_px": float(ex_px),
            "ret": float(proc / p["cb"] - 1.0), "ret_pct": round((proc / p["cb"] - 1.0) * 100.0, 2),
            "csi300_ret_pct": round((c3_x / max(c3_e, 1e-8) - 1.0) * 100.0, 2),
        })

    for t in range(max(1, i_lo + 1), i_hi + 1):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if pos is not None and pos["pending"]:
            j = pos["j"]
            if ht[t, j] and sell_d[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                ex_px = float(ao[t, j])
                proc = pos["sh"] * ex_px * (1.0 - cost_sell)
                _rec_trade(pos, t, ex_px, proc, pos["reason"])
                cash = proc; pos = None; last_exit = t

        if pos is None and (t - last_exit >= 1):
            ts = t - 1
            if bool(env_allow[ts]):
                diag["n_active_days"] += 1
                c_idx = np.flatnonzero(funnel[ts] & buy_d[t] & np.isfinite(ao[t]) & (ao[t] > 0))
                if len(c_idx) > 0:
                    sv, tv = sc[ts, c_idx], tie[ts, c_idx]
                    n_pass = int((sv >= thr).sum())
                    if n_pass > 0:
                        diag["passing_counts"].append(n_pass)
                    ord_i = np.lexsort((-tv, -sv))
                    tried, skipped_gap = 0, 0
                    for rk_i, ii in enumerate(ord_i[:min(len(ord_i), DEFER_TOP_N)], start=1):
                        if int(sv[ii]) < thr:
                            break
                        tried += 1
                        jc = int(c_idx[ii])
                        if ht[t, jc] and pac[t, jc] > 0:
                            gap = float(ao[t, jc] / pac[t, jc] - 1.0)
                            if gap_mode == "step1":
                                r20v = float(r20[ts, jc]) if np.isfinite(r20[ts, jc]) else 0.0
                                if gap > 0.08 or (r20v > 0.0 and gap > 0.05):
                                    diag["gap_skips"] += 1; skipped_gap += 1; continue
                            elif gap_mode == "band5":
                                if not (-0.03 <= gap <= 0.05):
                                    diag["gap_skips"] += 1; skipped_gap += 1; continue
                            elif gap_mode == "loose8":
                                if gap > 0.08:
                                    diag["gap_skips"] += 1; skipped_gap += 1; continue
                            px = float(ao[t, jc]); cb = cash; sh = (cb / (1.0 + cost_buy)) / px; cash = 0.0
                            if rk_i >= 2:
                                diag["defer_rank2_or_3"] += 1
                            ent_b = bool(np.isfinite(ma20[ts, jc]) and ac[ts, jc] < ma20[ts, jc])
                            bm60 = bool(np.isfinite(ma60[ts, jc]) and ma20[ts, jc] < ma60[ts, jc])
                            pos = {
                                "j": jc, "sig_t": ts, "ent_t": t, "px_in": px, "cb": cb, "sh": sh,
                                "last_ac": px, "peak_ret": 0.0, "pending": False, "reason": "",
                                "recl": not ent_b, "sc": int(sv[ii]), "sA": bool(sA_f[ts, jc]),
                                "sB": bool(sB_f[ts, jc]), "bm60": bm60, "gap": round(gap * 100.0, 2), "rank": rk_i,
                            }
                            break
                    if pos is None and tried > 0 and skipped_gap == tried:
                        diag["all3_gap_blocks"] += 1

        if pos is not None:
            j = pos["j"]
            cur_ac = float(ac[t, j]) if (ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            pos["peak_ret"] = max(pos["peak_ret"], cur_ac / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if np.isfinite(ma20[t, j]) and cur_ac >= float(ma20[t, j]):
                pos["recl"] = True
            if not pos["pending"]:
                held = t - pos["ent_t"] + 1
                trig, rsn = False, ""
                if bool(gov[t, j]):
                    trig, rsn = True, "EXIT_GOV_VETO"
                elif force_bear_exit and (not bool(bear_gate[t])):
                    trig, rsn = True, "EXIT_BEAR_GATE_OFF"
                elif pos["peak_ret"] >= CLIMAX_PEAK_RET:
                    rl_v, xq_v = float(env["ret_lag"][t, j]), float(env["xq_5v60"][t, j])
                    r20_v, ar_v, up1_v, r1_v = float(r20[t, j]), float(env["amtr20"][t, j]), float(env["upsh1"][t, j]), float(r1[t, j])
                    if (np.isfinite(rl_v) and rl_v >= 0.85 and xq_v >= 2.5) or (np.isfinite(r20_v) and r20_v >= 0.35 and ar_v >= 2.2 and up1_v >= 0.35 and r1_v < 0):
                        trig, rsn = True, "EXIT_CLIMAX_CROWD"
                if not trig:
                    m20_v, m20s_v = float(ma20[t, j]), float(ma20_sl5[t, j])
                    if held >= min_h and pos["recl"] and np.isfinite(m20_v) and cur_ac < m20_v and np.isfinite(m20s_v) and m20s_v < 0.0:
                        trig, rsn = True, "EXIT_MA20_SLOPE_NEG"
                    elif (not pos["recl"]) and held >= 15 and np.isfinite(m20_v) and cur_ac < m20_v:
                        trig, rsn = True, "EXIT_SCENB_NO_RECLAIM"
                    elif held >= max_h:
                        trig, rsn = True, f"EXIT_MAX_{max_h}D"
                if trig:
                    pos["pending"] = True; pos["reason"] = rsn
        else:
            end_eq = cash
        pret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        j = pos["j"]; ex_px = pos["last_ac"]
        proc = pos["sh"] * ex_px * (1.0 - cost_sell)
        diag["open_pos_eod"] = {
            "ticker": str(env["tickers"][j]), "entry_date": str(dates[pos["ent_t"]]),
            "eod_date": str(dates[i_hi]), "hold_days": int(i_hi - pos["ent_t"]),
            "floating_ret_pct": round((ex_px / pos["px_in"] - 1.0) * 100.0, 2),
            "pending_exit": bool(pos["pending"]), "pending_reason": pos["reason"],
        }
        _rec_trade(pos, i_hi, ex_px, proc, "HOLDING_OPEN_EOD")

    return {"trades": pd.DataFrame(trades), "daily_ret": pret, "diag": diag}

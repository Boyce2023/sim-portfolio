#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_v21_engine.py
Strategy 2 (Sub-Sector Rotation) V2.1 Transparent Discrete Scorecard Engine.
Locked strictly on 2021-2024:
  - Bear Gate (G1C + rebound_ok) is strictly entry_only (force_bear_exit=False).
  - Causal *_t1 3-layer institutional lead & SW2 streak (never gated by flash_avail_flag).
  - Scenario B requires non-negative sw2_inst_lead3_t1 and balanced weights (R1=5, R8=4).
  - Zero KPL brand-new concept chase bonus (removed from R7_inst_theme).
  - Threshold >= 95 (center of 94..96 plateau), post-profit breakeven guard (peak >= +17% -> +0.5%).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

V21_DIR = Path(__file__).resolve().parent
V2_CARD_DIR = V21_DIR.parent / "s2_rotation_card"
if str(V2_CARD_DIR) not in sys.path:
    sys.path.insert(0, str(V2_CARD_DIR))

import s2_v2_engine as s2e  # noqa: E402

BASE_SCORE = 60
ENTRY_THRESHOLD = 95
K1_TOP = 3
K2_TOP = 3
DEFER_TOP_N = 3
MIN_HOLD_DAYS = 5
MAX_HOLD_DAYS = 60
CLIMAX_PEAK_RET = 0.30
BREAKEVEN_PEAK_RET = 0.17
BREAKEVEN_BUF_RET = 0.005
BEAR_GATE_NAME = "g1c"
FORCE_BEAR_EXIT = False

RULE_ORDER = s2e.RULE_ORDER


def compute_scenarios_v21(env: dict, require_sb_inst_floor: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Compute mutually exclusive Scenario A / B masks with optional sw2_inst_lead3_t1 >= 0 floor on B."""
    sA_f, sB_f = s2e.compute_scenarios(env)
    if require_sb_inst_floor:
        inst3 = env["sw2_inst_lead3_t1"]
        sB_f = sB_f & np.isfinite(inst3) & (inst3 >= 0.0)
    return sA_f, sB_f


def compute_single_rule_v21(
    env: dict,
    rk: str,
    sA_f: np.ndarray,
    sB_f: np.ndarray,
    no_kpl_bonus: bool = True,
    balanced_sb: bool = True,
) -> np.ndarray:
    """Compute a single int8 discrete rule matrix using strictly causal *_t1 signals."""
    T, N = env["T"], env["N"]
    if rk == "R1_cycle":
        a = np.zeros((T, N), dtype=np.int8)
        ac, ma20, p180 = env["ac"], env["ma20"], env["pos180"]
        a[(ac > ma20) & (p180 >= 0.45) & (p180 < 0.55)] = 4
        a[(ac > ma20) & (p180 >= 0.55) & (p180 <= 0.88)] = 8
        a[p180 > 0.92] = -6
        a[sB_f] = 5 if balanced_sb else 9
        return a
    if rk == "R8_scen_tag":
        a = np.zeros((T, N), dtype=np.int8)
        a[sA_f] = 6
        a[sB_f] = 4 if balanced_sb else 8
        return a
    if rk == "R7_inst_theme":
        a = np.zeros((T, N), dtype=np.int8)
        hl = env["h_lead"]
        fin_h = np.isfinite(hl)
        a[fin_h & (hl < 0.0)] = -4
        a[fin_h & (hl < -0.50)] = -8
        a[fin_h & (hl >= 0.30)] = 5
        a[fin_h & (hl >= 0.90)] = 8
        with s2e._stream_npy(env, "rk_wave_tier_w25.npy", is_extra=True) as rkw, \
             s2e._stream_npy(env, "rk_20cm_elastic.npy", is_extra=True) as rk20:
            if not no_kpl_bonus:
                with s2e._stream_npy(env, "f_kpl_concept_pulse.npy") as kpl:
                    a[kpl >= 1.0] += 5
            mw = rkw >= 0.90
            a[(~mw) & (rk20 >= 0.90)] += 4
            a[mw] += 5
        return a
    return s2e.compute_single_rule(env, rk, sA_f, sB_f)


def compute_scorecard_v21(
    env: dict,
    require_sb_inst_floor: bool = True,
    no_kpl_bonus: bool = True,
    balanced_sb: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream int8 rules into int16 total scorecard (Peak RSS < 1.8 GB)."""
    sA_f, sB_f = compute_scenarios_v21(env, require_sb_inst_floor=require_sb_inst_floor)
    sc = np.full((env["T"], env["N"]), BASE_SCORE, dtype=np.int16)
    for rk in RULE_ORDER:
        arr = compute_single_rule_v21(env, rk, sA_f, sB_f, no_kpl_bonus=no_kpl_bonus, balanced_sb=balanced_sb)
        sc[:] += arr
        del arr
    gc.collect()
    return sc, sA_f, sB_f


def point_breakdowns_v21(
    env: dict,
    pairs: list[tuple[int, int]],
    sA_f: np.ndarray,
    sB_f: np.ndarray,
    no_kpl_bonus: bool = True,
    balanced_sb: bool = True,
) -> list[dict[str, int]]:
    out = [{} for _ in pairs]
    for rk in RULE_ORDER:
        arr = compute_single_rule_v21(env, rk, sA_f, sB_f, no_kpl_bonus=no_kpl_bonus, balanced_sb=balanced_sb)
        for idx, (ts, j) in enumerate(pairs):
            out[idx][rk] = int(arr[ts, j])
        del arr
    return out


def compute_mfe_columns(env: dict, trades_df: pd.DataFrame) -> pd.DataFrame:
    """Compute pure buy-point MFE (max intraday adj_high / entry_open - 1, %) and volume surge."""
    if trades_df.empty:
        df = trades_df.copy()
        for col in ("mfe_h_20", "mfe_h_40", "mfe_h_60", "vol_x_40", "vol_x_60"):
            df[col] = pd.Series(dtype=float)
        return df

    dates, T = env["dates"], env["T"]
    ht, ac, ah, amt_y, a20 = env["ht"], env["ac"], env["ah"], env["amt_y"], env["a20"]
    m20, m40, m60, vx40, vx60 = [], [], [], [], []
    for row in trades_df.itertuples(index=False):
        ts, j = int(row.sig_t), int(row.j)
        ent_t = int(np.searchsorted(dates, str(row.entry_date), side="left"))
        px_in = float(row.entry_adj_px)
        pre_amt = float(a20[ts, j]) * 1e8

        def _win(k_days: int) -> tuple[float, float]:
            hi_t = min(T, ent_t + k_days)
            h_seg = np.where(ht[ent_t:hi_t, j] & np.isfinite(ah[ent_t:hi_t, j]), ah[ent_t:hi_t, j], ac[ent_t:hi_t, j])
            a_seg = amt_y[ent_t:hi_t, j]
            pk = (float(np.nanmax(h_seg)) / px_in - 1.0) * 100.0 if np.isfinite(h_seg).any() else np.nan
            vx = (float(np.nanmax(a_seg)) / max(pre_amt, 1.0)) if np.isfinite(a_seg).any() else np.nan
            return round(pk, 2), round(vx, 2)

        p20, _ = _win(20)
        p40, v40 = _win(40)
        p60, v60 = _win(60)
        m20.append(p20); m40.append(p40); m60.append(p60)
        vx40.append(v40); vx60.append(v60)

    df = trades_df.copy()
    df["mfe_h_20"] = m20
    df["mfe_h_40"] = m40
    df["mfe_h_60"] = m60
    df["vol_x_40"] = vx40
    df["vol_x_60"] = vx60
    return df


def summarize_mfe(df: pd.DataFrame) -> dict:
    """Summarize pure buy-point MFE & volume-surge metrics over a trade slice."""
    if df.empty or "mfe_h_40" not in df.columns:
        return {
            "n_trades": 0, "mfe40_ge40_pct": None, "mfe60_ge40_pct": None,
            "mfe60_ge40_vol2x_pct": None, "mfe40_ge20_pct": None,
            "flop20_lt5_pct": None, "med_mfe40_pct": None, "med_mfe60_pct": None,
        }
    return {
        "n_trades": int(len(df)),
        "mfe40_ge40_pct": round(float((df["mfe_h_40"] >= 40.0).mean() * 100.0), 2),
        "mfe60_ge40_pct": round(float((df["mfe_h_60"] >= 40.0).mean() * 100.0), 2),
        "mfe60_ge40_vol2x_pct": round(float(((df["mfe_h_60"] >= 40.0) & (df["vol_x_60"] >= 2.0)).mean() * 100.0), 2),
        "mfe40_ge20_pct": round(float((df["mfe_h_40"] >= 20.0).mean() * 100.0), 2),
        "flop20_lt5_pct": round(float((df["mfe_h_20"] < 5.0).mean() * 100.0), 2),
        "med_mfe40_pct": round(float(df["mfe_h_40"].median()), 2),
        "med_mfe60_pct": round(float(df["mfe_h_60"].median()), 2),
    }


def simulate_s2_v21(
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
    be_peak_ret: float | None = BREAKEVEN_PEAK_RET,
    be_buf_ret: float = BREAKEVEN_BUF_RET,
    use_rot_gate: bool = True,
    min_h: int = MIN_HOLD_DAYS,
    max_h: int = MAX_HOLD_DAYS,
) -> dict:
    """Single-slot causal simulator with optional post-profit breakeven guard (no initial stop-loss)."""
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

    cost_buy, cost_sell = s2e.cost_pair(rt_bps)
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
        i3_v = float(env["sw2_inst_lead3_t1"][ts, j])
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
            "sw2_inst_lead3_t1": round(i3_v, 3) if np.isfinite(i3_v) else None,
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
                            r20v = float(r20[ts, jc]) if np.isfinite(r20[ts, jc]) else 0.0
                            if gap > 0.08 or (r20v > 0.0 and gap > 0.05):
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
            cur_ret = cur_ac / pos["px_in"] - 1.0
            pos["peak_ret"] = max(pos["peak_ret"], cur_ret)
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
                elif be_peak_ret is not None and pos["peak_ret"] >= be_peak_ret and cur_ret <= be_buf_ret:
                    trig, rsn = True, "EXIT_PROFIT_BREAKEVEN"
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

    tr_df = compute_mfe_columns(env, pd.DataFrame(trades))
    return {"trades": tr_df, "daily_ret": pret, "diag": diag}

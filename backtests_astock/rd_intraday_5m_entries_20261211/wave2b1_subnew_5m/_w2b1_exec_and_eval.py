#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b1_exec_and_eval.py — Strict zero-lookahead 5m fill engine, exit settlement & D15 metrics."""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True


def compute_5m_causal_state(b: dict[str, Any]) -> dict[str, Any]:
    """Precompute strict bars[0..t] causal arrays for a single 48-bar day."""
    vol = b["vol"]
    amt = b["amt"]
    hi = b["high"]
    lo = b["low"]
    op = b["open"]
    cl = b["close"]
    hhmm = b["hhmm"]

    cum_vol = np.cumsum(vol)
    cum_amt = np.cumsum(amt)
    cum_vwap = np.where(cum_vol > 0, cum_amt / np.maximum(cum_vol, 1e-12), cl)
    day_high = np.maximum.accumulate(hi)
    day_low = np.minimum.accumulate(lo)

    prev4_vol = np.zeros(48, dtype=np.float64)
    for t in range(1, 48):
        prev4_vol[t] = float(np.mean(vol[max(0, t - 4) : t]))

    return {
        "hhmm": hhmm, "open": op, "high": hi, "low": lo, "close": cl,
        "vol": vol, "amt": amt,
        "cum_vwap": cum_vwap, "day_high": day_high, "day_low": day_low,
        "prev4_vol": prev4_vol,
        "day_open": float(op[0]),
        "first30_high": float(np.max(hi[:5])),   # 09:35..09:55 (bars 0..4), safe from 10:00 (idx>=5)
        "first55_high": float(np.max(hi[:11])),  # 09:35..10:25 (bars 0..10), safe from 10:30 (idx>=11)
        "am_high": float(np.max(hi[:24])),       # 09:35..11:30 (bars 0..23), safe from 13:05 (idx>=24)
    }


def scan_first_signal(
    st: dict[str, Any],
    pre_close: float,
    zt_px: float,
    is_limited: bool,
    cond_fn: Callable[[dict[str, Any], int, float], bool],
) -> dict[str, Any]:
    """
    Evaluate cond_fn strictly at close of bar t (0..46) with vol[t] > 0.
    Fill at bar[t+1].open. Returns status: FILLED / MISSED_ZT / MISSED_HALT / NO_SIGNAL.
    """
    vol = st["vol"]
    op = st["open"]
    lo = st["low"]
    cl = st["close"]
    hhmm = st["hhmm"]

    for t in range(47):
        if vol[t] <= 0.0:
            continue
        if not cond_fn(st, t, pre_close):
            continue
        # Signal triggered at close of bar t -> execute at bar[t+1].open
        if is_limited:
            if not np.isfinite(zt_px) or zt_px <= 0.0:
                return {"status": "MISSED_HALT", "sig_t": t, "sig_hhmm": int(hhmm[t])}
            if vol[t + 1] <= 0.0:
                return {"status": "MISSED_HALT", "sig_t": t, "sig_hhmm": int(hhmm[t])}
            # Sealed limit-up at next bar open or sealed across bar[t+1] after sealing bar[t]
            if op[t + 1] >= zt_px - 0.005 or (cl[t] >= zt_px - 0.005 and lo[t + 1] >= zt_px - 0.005):
                return {"status": "MISSED_ZT", "sig_t": t, "sig_hhmm": int(hhmm[t])}
            return {
                "status": "FILLED", "sig_t": t, "sig_hhmm": int(hhmm[t]),
                "fill_t": t + 1, "buy_hhmm": int(hhmm[t + 1]),
                "fill_px": float(op[t + 1]), "halted_at_fill": False,
            }
        else:
            # No-limit A1 days: check temporary circuit-breaker halt at bar[t+1]
            if vol[t + 1] > 0.0:
                return {
                    "status": "FILLED", "sig_t": t, "sig_hhmm": int(hhmm[t]),
                    "fill_t": t + 1, "buy_hhmm": int(hhmm[t + 1]),
                    "fill_px": float(op[t + 1]), "halted_at_fill": False,
                }
            k_res = -1
            for k in range(t + 2, 48):
                if vol[k] > 0.0:
                    k_res = k
                    break
            if k_res < 0:
                return {"status": "MISSED_HALT", "sig_t": t, "sig_hhmm": int(hhmm[t])}
            return {
                "status": "FILLED", "sig_t": t, "sig_hhmm": int(hhmm[t]),
                "fill_t": k_res, "buy_hhmm": int(hhmm[k_res]),
                "fill_px": float(op[k_res]), "halted_at_fill": True,
            }
    return {"status": "NO_SIGNAL"}


def _sell_open_defer(dc: dict[str, Any], k_start: int) -> tuple[int, int, float]:
    n = len(dc["dates"])
    for k in range(max(0, k_start), n):
        if dc["amt_yi"][k] <= 0.0 or dc["open"][k] <= 0.0:
            continue
        if dc["listed_days"][k] >= 6 and np.isfinite(dc["dt_px"][k]):
            if dc["open"][k] <= dc["dt_px"][k] + 0.005:
                if not bool(dc["is_dt"][k]):
                    return k, 1500, float(dc["ac"][k])
                if k < n - 1:
                    continue
                return k, 1500, float(dc["ac"][k])
        return k, 925, float(dc["ao"][k])
    return n - 1, 1500, float(dc["ac"][n - 1])


def _sell_close_defer(dc: dict[str, Any], k_start: int) -> tuple[int, int, float]:
    n = len(dc["dates"])
    for k in range(max(0, k_start), n):
        if dc["amt_yi"][k] <= 0.0 or dc["close"][k] <= 0.0:
            continue
        if dc["listed_days"][k] >= 6 and bool(dc["is_dt"][k]) and k < n - 1:
            return _sell_open_defer(dc, k + 1)
        return k, 1500, float(dc["ac"][k])
    return n - 1, 1500, float(dc["ac"][n - 1])


def settle_trade_exits(
    dc: dict[str, Any],
    buy_date: str,
    fill_px: float,
    exit_modes: list[str],
) -> dict[str, dict[str, Any]]:
    """Settle gross return and exact exit_date/exit_hhmm using qfq_factor & limit-down carry-forward."""
    b0 = dc["d2i"].get(buy_date, -1)
    n = len(dc["dates"])
    if b0 < 0 or not (np.isfinite(fill_px) and fill_px > 0.0):
        return {}
    qfq0 = float(dc["qfq"][b0])
    if not (np.isfinite(qfq0) and qfq0 > 0.0):
        return {}
    buy_adj = float(fill_px) / qfq0
    out: dict[str, dict[str, Any]] = {}

    if "T0C" in exit_modes:
        ex_adj = float(dc["ac"][b0])
        out["T0C"] = {
            "exit_date": dc["dates"][b0], "exit_hhmm": 1500,
            "gross_ret": ex_adj / buy_adj - 1.0, "b0": b0, "ex_i": b0,
        }

    if b0 + 1 >= n:
        return out

    # Find first active day >= b0 + 1 for N1 open check
    k1 = b0 + 1
    while k1 < n - 1 and dc["amt_yi"][k1] <= 0.0:
        k1 += 1
    n1_gap = float(dc["open_ret"][k1]) if np.isfinite(dc["open_ret"][k1]) else 0.0

    for em in exit_modes:
        if em == "T0C":
            continue
        if em == "N1O":
            ex_i, ex_hh, ex_adj = _sell_open_defer(dc, b0 + 1)
        elif em == "N1C":
            ex_i, ex_hh, ex_adj = _sell_close_defer(dc, b0 + 1)
        elif em == "N1Cut_Else_N2C":
            if n1_gap < -0.01:
                ex_i, ex_hh, ex_adj = _sell_open_defer(dc, k1)
            else:
                ex_i, ex_hh, ex_adj = _sell_close_defer(dc, min(b0 + 2, n - 1))
        elif em == "N1Cut_Else_T3MA5":
            if n1_gap < -0.01:
                ex_i, ex_hh, ex_adj = _sell_open_defer(dc, k1)
            else:
                tgt_k = min(b0 + 3, n - 1)
                chosen_k = tgt_k
                for k in range(b0 + 1, tgt_k + 1):
                    if dc["amt_yi"][k] <= 0.0:
                        continue
                    if dc["listed_days"][k] >= 6 and bool(dc["is_zt"][k]) and k < tgt_k:
                        continue
                    ma_ref = float(dc["ma5"][k]) if np.isfinite(dc["ma5"][k]) else float(dc["ma5_exp"][k])
                    if k == tgt_k or (np.isfinite(ma_ref) and float(dc["ac"][k]) < ma_ref and not (dc["listed_days"][k] >= 6 and bool(dc["is_zt"][k]))):
                        chosen_k = k
                        break
                ex_i, ex_hh, ex_adj = _sell_close_defer(dc, chosen_k)
        elif em == "ZT_Ride_Else_N1Cut":
            if dc["listed_days"][b0] >= 6 and bool(dc["is_zt"][b0]):
                tgt_k = min(b0 + 10, n - 1)
                chosen_k = tgt_k
                for k in range(b0 + 1, tgt_k + 1):
                    if dc["amt_yi"][k] <= 0.0:
                        continue
                    if dc["listed_days"][k] >= 6 and bool(dc["is_zt"][k]) and k < tgt_k:
                        continue
                    chosen_k = k
                    break
                ex_i, ex_hh, ex_adj = _sell_close_defer(dc, chosen_k)
            else:
                if n1_gap < -0.01:
                    ex_i, ex_hh, ex_adj = _sell_open_defer(dc, k1)
                else:
                    ex_i, ex_hh, ex_adj = _sell_close_defer(dc, k1)
        else:
            raise ValueError(f"Unknown exit mode: {em}")

        out[em] = {
            "exit_date": dc["dates"][ex_i], "exit_hhmm": ex_hh,
            "gross_ret": ex_adj / buy_adj - 1.0, "b0": b0, "ex_i": ex_i,
        }
    return out


def _pick_1slot_trades(df: pd.DataFrame, cal: list[str]) -> pd.DataFrame:
    """Strict 1-slot FIFO by earliest buy_hhmm, then higher t1_amt (no code6 tiebreak)."""
    if df.empty:
        return df.copy()
    cal_set = set(cal)
    sub = df[df["buy_date"].isin(cal_set) & df["exit_date"].isin(cal_set)].copy()
    if sub.empty:
        return sub
    if "tie_amt" not in sub.columns:
        sub["tie_amt"] = 0.0
    sub = sub.sort_values(
        ["buy_date", "buy_hhmm", "tie_amt", "fill_px"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    picked = []
    cur_ed, cur_eh = "", 0
    for r in sub.to_dict("records"):
        bd = str(r["buy_date"])
        bh = int(r["buy_hhmm"])
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
            picked.append(r)
            cur_ed = str(r["exit_date"])
            cur_eh = int(r["exit_hhmm"])
    return pd.DataFrame(picked)


def _build_1slot_daily_rets(
    picked: pd.DataFrame, cal: list[str], daily_idx: dict[str, dict[str, Any]], fee_bps: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build exact daily MTM portfolio return array for picked 1-slot trades."""
    n_cal = len(cal)
    f_day = np.ones(n_cal, dtype=np.float64)
    if picked.empty:
        return f_day - 1.0, picked
    d2i_cal = {d: i for i, d in enumerate(cal)}
    fee_mult = 1.0 - fee_bps / 10000.0
    p_df = picked.copy()
    p_df["net_ret"] = (1.0 + p_df["gross_ret"].to_numpy(np.float64)) * fee_mult - 1.0

    for r in p_df.itertuples(index=False):
        i0 = d2i_cal[str(r.buy_date)]
        i1 = d2i_cal[str(r.exit_date)]
        net_mult = 1.0 + float(r.net_ret)
        if i0 == i1:
            f_day[i0] *= net_mult
            continue
        dc = daily_idx[str(r.code6)]
        b0 = dc["d2i"][str(r.buy_date)]
        buy_adj = float(r.fill_px) / float(dc["qfq"][b0])
        ac0 = float(dc["ac"][b0])
        m0 = ac0 / buy_adj if buy_adj > 0 else 1.0
        f_day[i0] *= m0
        cum = m0
        prev_ac = ac0
        for idx in range(i0 + 1, i1):
            dt_s = cal[idx]
            di = dc["d2i"].get(dt_s, -1)
            cur_ac = float(dc["ac"][di]) if di >= 0 and dc["ac"][di] > 0 else prev_ac
            step_m = cur_ac / prev_ac if prev_ac > 0 else 1.0
            f_day[idx] *= step_m
            cum *= step_m
            prev_ac = cur_ac
        f_day[i1] *= (net_mult / max(cum, 1e-12))
    return f_day - 1.0, p_df


def eval_epoch_d15(
    cands: pd.DataFrame,
    cal_full: list[str],
    hs300_map: dict[str, float],
    daily_idx: dict[str, dict[str, Any]],
    lo: str,
    hi: str,
) -> dict[str, Any]:
    """Compute full D15 metrics (DEW + dropTop5Days + 1-slot NAV/MDD/HS300 + 80/120/150bps + stripTop1/3)."""
    cal_ep = [d for d in cal_full if lo <= d <= hi]
    if not cal_ep:
        return {"s1_n": 0, "s1_nav80x": 1.0}

    # Benchmark HS300 multiplier over exact epoch trading days
    hs_keys = sorted(hs300_map.keys())
    prev_hs = {hs_keys[i]: hs_keys[i - 1] for i in range(1, len(hs_keys))}
    c300_arr = np.zeros(len(cal_ep), dtype=np.float64)
    for i, d in enumerate(cal_ep):
        pd_s = prev_hs.get(d, "")
        if pd_s in hs300_map and d in hs300_map and hs300_map[pd_s] > 0:
            c300_arr[i] = hs300_map[d] / hs300_map[pd_s] - 1.0
    c300_x = float(np.prod(1.0 + c300_arr))

    sub = cands[(cands["buy_date"] >= lo) & (cands["buy_date"] <= hi)].copy() if not cands.empty else pd.DataFrame()
    if sub.empty:
        return {
            "dew_n": 0, "dew_days": 0, "dew80_mean%": 0.0, "dew80_wr%": 0.0,
            "dew_drop5_mean%": 0.0, "dew_drop5_wr%": 0.0,
            "s1_n": 0, "s1_wr%": 0.0, "s1_avg80%": 0.0, "s1_plr": 0.0, "s1_bl7%": 0.0,
            "s1_nav80x": 1.0, "s1_mdd80%": 0.0, "s1_calmar": 0.0,
            "c300_x": round(c300_x, 4), "s1_geo_ex300_x": round(1.0 / max(c300_x, 1e-9), 2),
            "s1_arith_ex300_pp": round((1.0 - c300_x) * 100.0, 1),
            "s1_nav120x": 1.0, "s1_avg120%": 0.0, "s1_nav150x": 1.0, "s1_avg150%": 0.0,
            "stripTop1_ipo_80x": 1.0, "stripTop3_ipo_80x": 1.0,
            "stripTop1_tr_80x": 1.0, "stripTop3_tr_80x": 1.0, "top1_ipo": "",
        }

    # 1) DEW across all filled candidates in [lo, hi]
    g_raw = sub["gross_ret"].to_numpy(np.float64)
    sub["_nr80"] = (1.0 + g_raw) * (1.0 - 0.0080) - 1.0
    sub["_nr120"] = (1.0 + g_raw) * (1.0 - 0.0120) - 1.0
    sub["_nr150"] = (1.0 + g_raw) * (1.0 - 0.0150) - 1.0
    day_grp = sub.groupby("buy_date").agg(cnt=("_nr80", "count"), m80=("_nr80", "mean"), m120=("_nr120", "mean"), m150=("_nr150", "mean")).reset_index()
    dew80_mean = float(day_grp["m80"].mean() * 100.0)
    dew80_wr = float((day_grp["m80"] > 0).mean() * 100.0)
    if len(day_grp) > 5:
        d_sorted = day_grp.sort_values(["cnt", "buy_date"], ascending=[False, True], kind="mergesort").iloc[5:]
        drop5_mean = float(d_sorted["m80"].mean() * 100.0)
        drop5_wr = float((d_sorted["m80"] > 0).mean() * 100.0)
    else:
        drop5_mean, drop5_wr = np.nan, np.nan

    # 2) 1-slot FIFO simulation
    picked = _pick_1slot_trades(sub, cal_ep)
    if picked.empty:
        return {
            "dew_n": int(len(sub)), "dew_days": int(len(day_grp)),
            "dew80_mean%": round(dew80_mean, 2), "dew80_wr%": round(dew80_wr, 1),
            "dew_drop5_mean%": round(drop5_mean, 2) if np.isfinite(drop5_mean) else np.nan,
            "dew_drop5_wr%": round(drop5_wr, 1) if np.isfinite(drop5_wr) else np.nan,
            "s1_n": 0, "s1_wr%": 0.0, "s1_avg80%": 0.0, "s1_plr": 0.0, "s1_bl7%": 0.0,
            "s1_nav80x": 1.0, "s1_mdd80%": 0.0, "s1_calmar": 0.0,
            "c300_x": round(c300_x, 4), "s1_geo_ex300_x": round(1.0 / max(c300_x, 1e-9), 2),
            "s1_arith_ex300_pp": round((1.0 - c300_x) * 100.0, 1),
            "s1_nav120x": 1.0, "s1_avg120%": 0.0, "s1_nav150x": 1.0, "s1_avg150%": 0.0,
            "stripTop1_ipo_80x": 1.0, "stripTop3_ipo_80x": 1.0,
            "stripTop1_tr_80x": 1.0, "stripTop3_tr_80x": 1.0, "top1_ipo": "",
        }

    dr80, p80 = _build_1slot_daily_rets(picked, cal_ep, daily_idx, 80.0)
    nav_curve = np.cumprod(1.0 + dr80)
    nav80_x = float(nav_curve[-1])
    nav_tr = float(np.prod(1.0 + p80["net_ret"].to_numpy(np.float64)))
    assert abs(nav80_x - nav_tr) < 1e-4, f"MTM tie-out mismatch: {nav80_x} vs {nav_tr}"

    pk_arr = np.maximum.accumulate(np.concatenate([[1.0], nav_curve]))[1:]
    mdd80 = float(np.min(nav_curve / pk_arr - 1.0) * 100.0)
    yrs = max(len(cal_ep) / 242.0, 0.1)
    cagr = (nav80_x ** (1.0 / yrs) - 1.0) * 100.0 if nav80_x > 0 else -100.0
    calmar = cagr / max(abs(mdd80), 1.0)

    r80 = p80["net_ret"].to_numpy(np.float64)
    w_a, l_a = r80[r80 > 0], r80[r80 <= 0]
    plr = float(w_a.mean() / abs(l_a.mean())) if len(w_a) and len(l_a) and abs(l_a.mean()) > 1e-12 else (99.0 if len(w_a) else 0.0)

    # Stress 120bps and 150bps on same picked trades
    r120 = (1.0 + p80["gross_ret"].to_numpy(np.float64)) * (1.0 - 0.0120) - 1.0
    r150 = (1.0 + p80["gross_ret"].to_numpy(np.float64)) * (1.0 - 0.0150) - 1.0
    nav120_x = float(np.prod(1.0 + r120))
    nav150_x = float(np.prod(1.0 + r150))

    # StripTop1 / StripTop3 (both trade-level and IPO code6 concentration)
    sr_tr = np.sort(r80)
    st1_tr = float(np.prod(1.0 + sr_tr[:-1])) if len(sr_tr) > 1 else 1.0
    st3_tr = float(np.prod(1.0 + sr_tr[:-3])) if len(sr_tr) > 3 else 1.0

    p80["_log1p"] = np.log1p(np.clip(r80, -0.99, 10.0))
    ipo_contrib = p80.groupby("code6")["net_ret"].apply(lambda s: float(np.prod(1.0 + s) - 1.0)).sort_values(ascending=False)
    top1_c = ipo_contrib.index[0] if len(ipo_contrib) >= 1 else ""
    top1_v = float(ipo_contrib.iloc[0]) if len(ipo_contrib) >= 1 else 0.0
    top3_c = set(ipo_contrib.index[:3])
    st1_ipo = float(np.prod(1.0 + p80.loc[p80["code6"] != top1_c, "net_ret"].to_numpy(np.float64))) if len(ipo_contrib) > 1 else 1.0
    st3_ipo = float(np.prod(1.0 + p80.loc[~p80["code6"].isin(top3_c), "net_ret"].to_numpy(np.float64))) if len(ipo_contrib) > 3 else 1.0

    return {
        "dew_n": int(len(sub)), "dew_days": int(len(day_grp)),
        "dew80_mean%": round(dew80_mean, 2), "dew80_wr%": round(dew80_wr, 1),
        "dew_drop5_mean%": round(drop5_mean, 2) if np.isfinite(drop5_mean) else np.nan,
        "dew_drop5_wr%": round(drop5_wr, 1) if np.isfinite(drop5_wr) else np.nan,
        "dew120_mean%": round(float(day_grp["m120"].mean() * 100.0), 2),
        "dew150_mean%": round(float(day_grp["m150"].mean() * 100.0), 2),
        "s1_n": int(len(r80)), "s1_wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "s1_avg80%": round(float(r80.mean() * 100.0), 2),
        "s1_plr": round(plr, 2), "s1_bl7%": round(float((r80 < -0.07).mean() * 100.0), 1),
        "s1_nav80x": round(nav80_x, 2), "s1_mdd80%": round(mdd80, 2), "s1_calmar": round(calmar, 2),
        "c300_x": round(c300_x, 4),
        "s1_geo_ex300_x": round(nav80_x / max(c300_x, 1e-9), 2),
        "s1_arith_ex300_pp": round((nav80_x - c300_x) * 100.0, 1),
        "s1_nav120x": round(nav120_x, 2), "s1_avg120%": round(float(r120.mean() * 100.0), 2),
        "s1_nav150x": round(nav150_x, 2), "s1_avg150%": round(float(r150.mean() * 100.0), 2),
        "stripTop1_ipo_80x": round(st1_ipo, 2), "stripTop3_ipo_80x": round(st3_ipo, 2),
        "stripTop1_tr_80x": round(st1_tr, 2), "stripTop3_tr_80x": round(st3_tr, 2),
        "top1_ipo": f"{top1_c}({top1_v*100:+.1f}%)" if top1_c else "",
    }


def run_rule_suite(
    pool_df: pd.DataFrame,
    daily_idx: dict[str, dict[str, Any]],
    bars_map: dict[tuple[str, str], dict[str, Any]],
    cal: list[str],
    hs300: dict[str, float],
    rule_specs: list[tuple[str, Callable[[dict[str, Any], int, float], bool]]],
    exit_modes: list[str],
    is_limited: bool,
    epochs: list[tuple[str, str, str]],
    pool_tag: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run causal 5m scan + paired exit settlement + full D15 across epochs."""
    # Precompute causal state once per stock-day in pool
    states: dict[tuple[str, str], dict[str, Any]] = {}
    for r in pool_df.itertuples(index=False):
        k = (str(r.date), str(r.code6))
        if k in bars_map:
            states[k] = compute_5m_causal_state(bars_map[k])

    summary_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    total_pool = int(len(pool_df))
    has5m_pool = int(pool_df["has_5m"].sum()) if "has_5m" in pool_df.columns else len(states)

    for rule_name, cond_fn in rule_specs:
        n_sig, n_filled, n_miss_zt, n_miss_halt, n_halt_fill = 0, 0, 0, 0, 0
        by_exit: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for r in pool_df.itertuples(index=False):
            dt_s, c6_s = str(r.date), str(r.code6)
            st = states.get((dt_s, c6_s))
            if st is None:
                continue
            dc = daily_idx.get(c6_s)
            if dc is None or dt_s not in dc["d2i"]:
                continue
            b0 = dc["d2i"][dt_s]
            pre_c = float(dc["pre_close"][b0]) if np.isfinite(dc["pre_close"][b0]) else float(st["day_open"])
            zt_px = float(dc["zt_px"][b0]) if np.isfinite(dc["zt_px"][b0]) else np.nan
            res = scan_first_signal(st, pre_c, zt_px, is_limited=is_limited, cond_fn=cond_fn)
            stt = res["status"]
            if stt == "NO_SIGNAL":
                continue
            n_sig += 1
            if stt == "MISSED_ZT":
                n_miss_zt += 1
                continue
            if stt == "MISSED_HALT":
                n_miss_halt += 1
                continue
            n_filled += 1
            if res["halted_at_fill"]:
                n_halt_fill += 1

            settled = settle_trade_exits(dc, dt_s, float(res["fill_px"]), exit_modes)
            tie_a = float(r.t1_amt) if (hasattr(r, "t1_amt") and np.isfinite(r.t1_amt)) else float(r.amt_yi)
            for em, s_res in settled.items():
                rec = {
                    "pool": pool_tag, "rule": rule_name, "exit": em,
                    "buy_date": dt_s, "sig_hhmm": int(res["sig_hhmm"]), "buy_hhmm": int(res["buy_hhmm"]),
                    "exit_date": str(s_res["exit_date"]), "exit_hhmm": int(s_res["exit_hhmm"]),
                    "code6": c6_s, "name": str(r.name), "mkt": str(r.mkt),
                    "listed_days": int(r.listed_days), "fill_px": float(res["fill_px"]),
                    "gross_ret": float(s_res["gross_ret"]), "tie_amt": tie_a,
                    "halted_at_fill": bool(res["halted_at_fill"]),
                }
                by_exit[em].append(rec)
                trade_rows.append(rec)

        miss_rate = ((n_miss_zt + n_miss_halt) / n_sig * 100.0) if n_sig > 0 else 0.0
        halt_fill_rate = (n_halt_fill / n_filled * 100.0) if n_filled > 0 else 0.0
        for em in exit_modes:
            cdf = pd.DataFrame(by_exit[em])
            for ep_name, lo, hi in epochs:
                met = eval_epoch_d15(cdf, cal, hs300, daily_idx, lo, hi)
                summary_rows.append({
                    "pool": pool_tag, "rule": rule_name, "exit": em, "epoch": ep_name,
                    "pool_total": total_pool, "pool_5m": has5m_pool,
                    "sig_n": n_sig, "filled_n": n_filled,
                    "miss_zt_n": n_miss_zt, "miss_halt_n": n_miss_halt,
                    "miss_rate%": round(miss_rate, 1),
                    "halt_fill_n": n_halt_fill, "halt_fill_rate%": round(halt_fill_rate, 1),
                    **met,
                })
    return pd.DataFrame(summary_rows), pd.DataFrame(trade_rows)

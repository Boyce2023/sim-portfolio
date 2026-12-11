#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_tr_eval.py — Multi-period exits (T+1..T+5, MA5, MA10, Asym) & multi-window cash MTM evaluator."""
from __future__ import annotations

import sys
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ALL_EXIT_RULES = [
    "X1_T1Open", "X2_T1_1030", "X3_T1Close", "X4_T2Close", "X5_T3Close", "X6_T5Close",
    "X7_MA5_TrendHold", "X8_MA10_TrendHold",
    "X9_Asym_T1Cut_T3", "X10_Asym_T1Cut_T5", "X11_Asym_T1Cut_MA5", "X12_Asym_T1Cut_MA10",
]

TRANSIENT_WINDOWS = [
    ("W_07", "2026-07-01", "2026-12-10"),
    ("W_09", "2026-09-01", "2026-12-10"),
    ("W_10", "2026-10-01", "2026-12-10"),
    ("W_11", "2026-11-01", "2026-12-10"),
    ("L2M", "2026-10-10", "2026-12-10"),
    ("L1M", "2026-11-10", "2026-12-10"),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("Y25", "2025-01-01", "2025-12-31"),
]

MONTH_WINDOWS = [
    ("2026-07", "2026-07-01", "2026-07-31"),
    ("2026-08", "2026-08-01", "2026-08-31"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-10", "2026-10-01", "2026-10-31"),
    ("2026-11", "2026-11-01", "2026-11-30"),
    ("2026-12", "2026-12-01", "2026-12-10"),
]


def _dt_px(pc: float, mkt: str) -> float:
    mult = 0.80 if mkt == "20cm" else 0.90
    return float(np.floor(pc * mult * 100.0 + 0.5 + 1e-9) / 100.0)


def _is_dt_locked_day(stk_c: dict[str, Any], j: int) -> bool:
    dp = _dt_px(float(stk_c["pre_close"][j]), str(stk_c["mkt"]))
    return (float(stk_c["open"][j]) <= dp + 0.005) and (float(stk_c["high"][j]) <= dp + 0.005)


def _resolve_dt_carry(stk_c: dict[str, Any], k: int, want_open: bool) -> tuple[int, int, float, bool]:
    n = len(stk_c["dates"])
    k = min(k, n - 1)
    if want_open:
        j = k
        while j < n - 1 and _is_dt_locked_day(stk_c, j):
            j += 1
        return j, 925, float(stk_c["open"][j]), (j > k)
    if (not bool(stk_c["is_dt"][k])) and (not _is_dt_locked_day(stk_c, k)):
        return k, 1500, float(stk_c["close"][k]), False
    j = min(k + 1, n - 1)
    while j < n - 1 and _is_dt_locked_day(stk_c, j):
        j += 1
    hh = 925 if j > k else 1500
    px = float(stk_c["open"][j]) if j > k else float(stk_c["close"][j])
    return j, hh, px, True


def sim_all_exits(
    stk_c: dict[str, Any],
    c6: str,
    buy_date: str,
    buy_px: float,
    bars_5m: dict[tuple[str, str], np.ndarray] | None = None,
    exit_subset: tuple[str, ...] | None = None,
) -> dict[str, dict[str, Any]] | None:
    i0 = stk_c["d2i"].get(buy_date)
    n = len(stk_c["dates"])
    if i0 is None or i0 + 1 >= n or buy_px <= 0.0:
        return None
    dts, am, ac, iz = stk_c["dates"], stk_c["adj_mult"], stk_c["adj_close"], stk_c["is_zt"]
    ma5, ma10 = stk_c["ma5_adj"], stk_c["ma10_adj"]
    mkt = str(stk_c["mkt"])
    buy_adj = float(buy_px) * float(am[i0])
    c0_adj = float(ac[i0])

    def _ma_ride(ma_arr: np.ndarray, max_hold: int) -> tuple[int, int, float, bool]:
        max_k = min(i0 + max_hold, n - 1)
        chosen = max_k
        for k in range(i0 + 1, max_k + 1):
            if k < max_k and bool(iz[k]):
                continue
            if k == max_k or (np.isfinite(ma_arr[k]) and float(ac[k]) < float(ma_arr[k]) and not bool(iz[k])):
                chosen = k
                break
        return _resolve_dt_carry(stk_c, chosen, want_open=False)

    x1 = _resolve_dt_carry(stk_c, i0 + 1, want_open=True)
    x3 = _resolve_dt_carry(stk_c, i0 + 1, want_open=False)
    x4 = _resolve_dt_carry(stk_c, min(i0 + 2, n - 1), want_open=False)
    x5 = _resolve_dt_carry(stk_c, min(i0 + 3, n - 1), want_open=False)
    x6 = _resolve_dt_carry(stk_c, min(i0 + 5, n - 1), want_open=False)
    x7 = _ma_ride(ma5, 15)
    x8 = _ma_ride(ma10, 20)

    x2 = x3
    x2_5m = False
    if bars_5m is not None and not _is_dt_locked_day(stk_c, i0 + 1):
        arr_t1 = bars_5m.get((c6, str(dts[i0 + 1])))
        if arr_t1 is not None and len(arr_t1) == 48 and int(arr_t1[11, 0]) == 1030 and int(arr_t1[12, 0]) == 1035 and arr_t1[12, 5] > 0.0:
            dp_t1 = _dt_px(float(stk_c["pre_close"][i0 + 1]), mkt)
            if not ((arr_t1[11, 4] <= dp_t1 + 0.005) and (arr_t1[12, 1] <= dp_t1 + 0.005)):
                x2 = (i0 + 1, 1030, float(arr_t1[12, 1]), False)
                x2_5m = True

    t1_op_adj = float(stk_c["open"][i0 + 1]) * float(am[i0 + 1])
    t1_ret = (float(ac[i0 + 1]) / c0_adj - 1.0) if c0_adj > 0 else 0.0
    from_ent = (float(ac[i0 + 1]) / buy_adj - 1.0) if buy_adj > 0 else 0.0
    if _is_dt_locked_day(stk_c, i0 + 1) or (c0_adj > 0 and t1_op_adj / c0_adj - 1.0 < -0.02):
        x9, x10 = x1, x1
    elif t1_ret < 0.0:
        x9, x10 = x3, x3
    else:
        x9, x10 = x5, x6
    cut_ma = (t1_ret < -0.03) or (from_ent < -0.04)
    x11 = x3 if cut_ma else x7
    x12 = x3 if cut_ma else x8

    specs = {
        "X1_T1Open": x1, "X2_T1_1030": x2, "X3_T1Close": x3,
        "X4_T2Close": x4, "X5_T3Close": x5, "X6_T5Close": x6,
        "X7_MA5_TrendHold": x7, "X8_MA10_TrendHold": x8,
        "X9_Asym_T1Cut_T3": x9, "X10_Asym_T1Cut_T5": x10,
        "X11_Asym_T1Cut_MA5": x11, "X12_Asym_T1Cut_MA10": x12,
    }
    if exit_subset is not None:
        specs = {k: specs[k] for k in exit_subset if k in specs}

    out: dict[str, dict[str, Any]] = {}
    for xn, (ed_i, ex_hh, ex_px, dt_car) in specs.items():
        ex_adj = ex_px * float(am[ed_i])
        r080 = (ex_adj / buy_adj) * (1.0 - 0.0080) - 1.0
        r120 = (ex_adj / buy_adj) * (1.0 - 0.0120) - 1.0
        out[xn] = {
            "exit_date": str(dts[ed_i]), "exit_hhmm": int(ex_hh), "dt_carry": bool(dt_car),
            "t0_zt": bool(iz[i0]), "hold_days": int(ed_i - i0),
            "used_5m_exit": bool(x2_5m if xn == "X2_T1_1030" else False),
            "net_ret_080": float(r080), "net_ret_120": float(r120),
        }
    return out


def build_trade_mtm_map(stk_c: dict[str, Any], buy_date: str, buy_px: float, exit_date: str, net_ret: float) -> dict[str, float]:
    if buy_date == exit_date:
        return {buy_date: 1.0 + net_ret}
    d2i = stk_c["d2i"]
    i0, ed_i = d2i[buy_date], d2i[exit_date]
    dts, ac, am = stk_c["dates"], stk_c["adj_close"], stk_c["adj_mult"]
    buy_adj = float(buy_px) * float(am[i0])
    c0_adj = float(ac[i0])
    out = {str(dts[i0]): float(c0_adj / buy_adj)}
    prev_a = c0_adj
    for k in range(i0 + 1, ed_i):
        ck_a = float(ac[k])
        out[str(dts[k])] = float(ck_a / prev_a)
        prev_a = ck_a
    out[str(dts[ed_i])] = (1.0 + net_ret) / max(prev_a / buy_adj, 1e-12)
    return out


def sim_fast_kslot(
    by_dt: dict[str, list[dict[str, Any]]],
    cal_sp: list[str],
    hs_x: float,
    stk: dict[str, dict[str, Any]],
    max_slots: int,
    blk_set: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    T = len(cal_sp)
    if T == 0:
        return {"slot_n": 0, "slot_80x": 1.0, "slot_120x": 1.0, "mdd80%": 0.0, "net_ex300_x": round(1.0 - hs_x, 4), "taken": []}
    cash80, cash120 = 1.0, 1.0
    open80: list[dict[str, Any]] = []
    open120: list[dict[str, Any]] = []
    taken: list[dict[str, Any]] = []
    nav80, nav120 = np.ones(T, dtype=np.float64), np.ones(T, dtype=np.float64)

    for idx, dt in enumerate(cal_sp):
        cands_dt = by_dt.get(dt)
        if cands_dt:
            c925 = [c for c in cands_dt if c["buy_hhmm"] <= 925]
            cam1 = [c for c in cands_dt if 925 < c["buy_hhmm"] <= 1030]
            cpm = [c for c in cands_dt if c["buy_hhmm"] > 1030]
        else:
            c925, cam1, cpm = (), (), ()
        sold_today: set[str] = set()

        def _enter(cl: Any) -> None:
            nonlocal cash80, cash120
            for ch in cl:
                if len(open80) >= max_slots:
                    break
                c6 = ch["c6"]
                if blk_set and (dt, c6) in blk_set:
                    continue
                if c6 in sold_today or any(p["c6"] == c6 for p in open80):
                    continue
                rem = max_slots - len(open80)
                a80 = cash80 / rem if rem > 1 else cash80
                a120 = cash120 / rem if rem > 1 else cash120
                cash80 -= a80; cash120 -= a120
                m80 = ch.get("_m80")
                if m80 is None:
                    sc_c = stk[c6]
                    m80 = build_trade_mtm_map(sc_c, dt, ch["buy_px"], ch["exit_date"], ch["net_ret_080"])
                    m120 = build_trade_mtm_map(sc_c, dt, ch["buy_px"], ch["exit_date"], ch["net_ret_120"])
                    ch["_m80"], ch["_m120"] = m80, m120
                else:
                    m120 = ch["_m120"]
                open80.append({"c6": c6, "ed": ch["exit_date"], "eh": ch["exit_hhmm"], "val": a80, "m": m80})
                open120.append({"c6": c6, "ed": ch["exit_date"], "eh": ch["exit_hhmm"], "val": a120, "m": m120})
                taken.append(ch)

        def _exit_before_hh(hh_cut: int) -> None:
            nonlocal cash80, cash120, open80, open120
            if not open80:
                return
            s80_l, s120_l = [], []
            for p80, p120 in zip(open80, open120):
                if p80["ed"] == dt and p80["eh"] <= hh_cut:
                    cash80 += p80["val"] * p80["m"].get(dt, 1.0)
                    cash120 += p120["val"] * p120["m"].get(dt, 1.0)
                    sold_today.add(p80["c6"])
                else:
                    s80_l.append(p80); s120_l.append(p120)
            open80, open120 = s80_l, s120_l

        if c925:
            _enter(c925)
        _exit_before_hh(925)
        if cam1:
            _enter(cam1)
        _exit_before_hh(1030)
        if cpm:
            _enter(cpm)
        if open80:
            n80_l, n120_l = [], []
            for p80, p120 in zip(open80, open120):
                v80 = p80["val"] * p80["m"].get(dt, 1.0)
                v120 = p120["val"] * p120["m"].get(dt, 1.0)
                if p80["ed"] == dt:
                    cash80 += v80; cash120 += v120
                else:
                    p80["val"] = v80; p120["val"] = v120
                    n80_l.append(p80); n120_l.append(p120)
            open80, open120 = n80_l, n120_l
        nav80[idx] = cash80 + sum(p["val"] for p in open80)
        nav120[idx] = cash120 + sum(p["val"] for p in open120)

    peak = np.maximum.accumulate(np.concatenate(([1.0], nav80)))[1:]
    mdd80 = float(np.min(nav80 / peak - 1.0) * 100.0)
    s80, s120 = float(nav80[-1]), float(nav120[-1])
    return {
        "slot_n": len(taken), "slot_80x": round(s80, 4), "slot_120x": round(s120, 4),
        "mdd80%": round(mdd80, 2), "net_ex300_x": round(s80 - hs_x, 4), "taken": taken,
    }


def strip_top_k(
    by_dt: dict[str, list[dict[str, Any]]],
    taken: list[dict[str, Any]],
    cal_sp: list[str],
    hs_x: float,
    stk: dict[str, dict[str, Any]],
    max_slots: int,
    k: int,
) -> float:
    if len(taken) <= k:
        return 1.0
    tops = sorted(taken, key=lambda x: float(x["net_ret_080"]), reverse=True)[:k]
    blk = {(str(t["buy_date"]), str(t["c6"])) for t in tops}
    return sim_fast_kslot(by_dt, cal_sp, hs_x, stk, max_slots, blk_set=blk)["slot_80x"]


def eval_window(
    sub_df: pd.DataFrame,
    by_dt: dict[str, list[dict[str, Any]]],
    miss_dts: list[str],
    cal_sp: list[str],
    hs_x: float,
    stk: dict[str, dict[str, Any]],
    lo: str,
    hi: str,
    compute_strips: bool = True,
) -> dict[str, Any]:
    miss_n = sum(1 for d in miss_dts if lo <= d <= hi)
    ep = sub_df[(sub_df["buy_date"] >= lo) & (sub_df["buy_date"] <= hi)] if not sub_df.empty else sub_df
    n = len(ep)
    if n == 0:
        return {
            "n": 0, "miss_zt": int(miss_n), "miss_zt%": round(100.0 if miss_n > 0 else 0.0, 2),
            "wr%": np.nan, "avg80%": np.nan, "avg120%": np.nan, "plr": np.nan, "bl7%": np.nan,
            "dew_80x": 1.0, "s1_n": 0, "s1_80x": 1.0, "s1_120x": 1.0, "s1_mdd80%": 0.0,
            "s1_net_ex300_x": round(1.0 - hs_x, 4), "s1_st1": 1.0, "s1_st3": 1.0,
            "s2_n": 0, "s2_80x": 1.0, "s2_120x": 1.0, "hs300_x": round(hs_x, 4),
        }
    r80 = ep["net_ret_080"].to_numpy(float)
    r120 = ep["net_ret_120"].to_numpy(float)
    wins, losses = r80[r80 > 0], r80[r80 <= 0]
    plr = float(wins.mean() / abs(losses.mean())) if (len(wins) > 0 and len(losses) > 0 and losses.mean() < 0) else (99.9 if len(wins) > 0 else 0.0)
    grp = ep.groupby("buy_date", sort=True)["net_ret_080"].mean()
    dew80 = float(np.prod(1.0 + grp.to_numpy(float)))
    s1 = sim_fast_kslot(by_dt, cal_sp, hs_x, stk, 1)
    s2 = sim_fast_kslot(by_dt, cal_sp, hs_x, stk, 2)
    st1 = strip_top_k(by_dt, s1["taken"], cal_sp, hs_x, stk, 1, 1) if (compute_strips and s1["slot_n"] > 1) else np.nan
    st3 = strip_top_k(by_dt, s1["taken"], cal_sp, hs_x, stk, 1, 3) if (compute_strips and s1["slot_n"] > 3) else np.nan
    return {
        "n": int(n), "miss_zt": int(miss_n), "miss_zt%": round(miss_n / max(1, n + miss_n) * 100.0, 2),
        "wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r80.mean() * 100.0), 2),
        "avg120%": round(float(r120.mean() * 100.0), 2),
        "plr": round(plr, 2), "bl7%": round(float((r80 < -0.07).mean() * 100.0), 1),
        "dew_80x": round(dew80, 4),
        "s1_n": s1["slot_n"], "s1_80x": s1["slot_80x"], "s1_120x": s1["slot_120x"], "s1_mdd80%": s1["mdd80%"],
        "s1_net_ex300_x": s1["net_ex300_x"], "s1_st1": st1, "s1_st3": st3,
        "s2_n": s2["slot_n"], "s2_80x": s2["slot_80x"], "s2_120x": s2["slot_120x"],
        "hs300_x": round(hs_x, 4),
    }

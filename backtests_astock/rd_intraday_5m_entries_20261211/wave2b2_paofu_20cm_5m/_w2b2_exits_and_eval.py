#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b2_exits_and_eval.py — 5 paired exit engines, 1/2-slot cash MTM & D15 evaluator."""
from __future__ import annotations

import sys
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

EXIT_RULES = ["X1_T1Close", "X2_T1Open", "X3_T3Close", "X4_MA5_TrendHold", "X5_Asym_T1Cut_MA5Ride"]
SPLITS_A = [("21_23_IS", "2021-01-01", "2023-12-31"), ("24_25_VAL", "2024-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-10")]
SPLITS_B = [("21_24", "2021-01-01", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-10")]


def _dt_px(pc: float) -> float:
    return float(np.floor(pc * 0.80 * 100.0 + 0.5 + 1e-9) / 100.0)


def _is_dt_locked_day(stk: dict[str, Any], j: int) -> bool:
    dp = _dt_px(float(stk["pre_close"][j]))
    return (float(stk["open"][j]) <= dp + 0.005) and (float(stk["high"][j]) <= dp + 0.005)


def _resolve_dt_carry(stk: dict[str, Any], k: int, want_open: bool) -> tuple[int, int, float, bool]:
    n = len(stk["dates"])
    k = min(k, n - 1)
    if want_open:
        j = k
        while j < n - 1 and _is_dt_locked_day(stk, j):
            j += 1
        return j, 925, float(stk["open"][j]), (j > k)
    if (not bool(stk["is_dt"][k])) and (not _is_dt_locked_day(stk, k)):
        return k, 1500, float(stk["close"][k]), False
    j = min(k + 1, n - 1)
    while j < n - 1 and _is_dt_locked_day(stk, j):
        j += 1
    hh = 925 if j > k else 1500
    px = float(stk["open"][j]) if j > k else float(stk["close"][j])
    return j, hh, px, True


def sim_5_exits(stk: dict[str, Any], buy_date: str, buy_px: float) -> dict[str, dict[str, Any]] | None:
    """Simulate X1..X5 strictly >= T+1 using corporate-action adj_mult & limit-down carry."""
    i0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if i0 is None or i0 + 1 >= n or buy_px <= 0.0:
        return None
    dts, cl, am, ac, ma5, iz = stk["dates"], stk["close"], stk["adj_mult"], stk["adj_close"], stk["ma5_adj"], stk["is_zt"]
    buy_adj = float(buy_px) * float(am[i0])
    c0_adj = float(ac[i0])

    def _ma5_ride(start_k: int) -> tuple[int, int, float, bool]:
        max_k = min(i0 + 10, n - 1)
        chosen = max_k
        for k in range(start_k, max_k + 1):
            if k < max_k and bool(iz[k]):
                continue
            if k == max_k or (np.isfinite(ma5[k]) and float(ac[k]) < float(ma5[k]) and not bool(iz[k])):
                chosen = k
                break
        return _resolve_dt_carry(stk, chosen, want_open=False)

    ex_specs: dict[str, tuple[int, int, float, bool]] = {
        "X1_T1Close": _resolve_dt_carry(stk, i0 + 1, want_open=False),
        "X2_T1Open": _resolve_dt_carry(stk, i0 + 1, want_open=True),
        "X3_T3Close": _resolve_dt_carry(stk, min(i0 + 3, n - 1), want_open=False),
        "X4_MA5_TrendHold": _ma5_ride(i0 + 1),
    }
    t1_ret = (float(ac[i0 + 1]) / c0_adj - 1.0) if c0_adj > 0 else 0.0
    from_ent = (float(ac[i0 + 1]) / buy_adj - 1.0) if buy_adj > 0 else 0.0
    if t1_ret < -0.03 or from_ent < -0.04:
        ex_specs["X5_Asym_T1Cut_MA5Ride"] = _resolve_dt_carry(stk, i0 + 1, want_open=False)
    else:
        ex_specs["X5_Asym_T1Cut_MA5Ride"] = ex_specs["X4_MA5_TrendHold"]

    out: dict[str, dict[str, Any]] = {}
    for xname, (ed_i, ex_hh, ex_px, dt_car) in ex_specs.items():
        ex_adj = ex_px * float(am[ed_i])
        r080 = (ex_adj / buy_adj) * (1.0 - 0.0080) - 1.0
        r120 = (ex_adj / buy_adj) * (1.0 - 0.0120) - 1.0
        t0_c_to_ex80 = (ex_adj / c0_adj) * (1.0 - 0.0080) - 1.0 if c0_adj > 0 else 0.0
        segs80 = [[str(dts[i0]), float(c0_adj / buy_adj)]]
        segs120 = [[str(dts[i0]), float(c0_adj / buy_adj)]]
        prev_a = c0_adj
        for k in range(i0 + 1, ed_i):
            ck_a = float(ac[k])
            m = float(ck_a / prev_a)
            segs80.append([str(dts[k]), m]); segs120.append([str(dts[k]), m])
            prev_a = ck_a
        last_m = float(ex_adj / prev_a)
        segs80.append([str(dts[ed_i]), last_m * (1.0 - 0.0080)])
        segs120.append([str(dts[ed_i]), last_m * (1.0 - 0.0120)])
        out[xname] = {
            "exit_date": str(dts[ed_i]), "exit_hhmm": int(ex_hh), "dt_carry": bool(dt_car),
            "t0_zt": bool(iz[i0]), "hold_days": int(ed_i - i0),
            "net_ret_080": float(r080), "net_ret_120": float(r120),
            "t0_c_to_ex80": float(t0_c_to_ex80), "mtm_080": segs80, "mtm_120": segs120,
        }
    return out


def build_trade_mtm_map(stk_c: dict[str, Any], buy_date: str, buy_px: float, exit_date: str, net_ret: float) -> dict[str, float]:
    """Compute exact daily MTM multiplier dict {date: mult} from buy_date to exit_date."""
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


def _sim_kslot_slice(
    df_t: pd.DataFrame, cal_slice: list[str], hs300_map: dict[str, float],
    stk: dict[str, dict[str, Any]] | None = None, max_slots: int = 1,
) -> dict[str, Any]:
    T = len(cal_slice)
    hs_x = float(np.prod([1.0 + float(hs300_map.get(d, 0.0)) for d in cal_slice])) if T else 1.0
    if T == 0 or df_t.empty:
        return {"slot_n": 0, "slot_80x": 1.0, "slot_120x": 1.0, "mdd80%": 0.0, "hs300_x": round(hs_x, 4), "net_ex300_x": round(1.0 - hs_x, 4), "taken": []}
    lo_d, hi_d = cal_slice[0], cal_slice[-1]
    sub = df_t[(df_t["buy_date"] >= lo_d) & (df_t["buy_date"] <= hi_d)]
    if sub.empty:
        return {"slot_n": 0, "slot_80x": 1.0, "slot_120x": 1.0, "mdd80%": 0.0, "hs300_x": round(hs_x, 4), "net_ex300_x": round(1.0 - hs_x, 4), "taken": []}

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sub.to_dict("records"):
        by_dt[str(r["buy_date"])].append(r)
    for dt in by_dt:
        by_dt[dt].sort(key=lambda x: (int(x["buy_hhmm"]), -float(x.get("score", 0.0)), str(x["code6"])))

    cash80, cash120 = 1.0, 1.0
    open80: list[dict[str, Any]] = []
    open120: list[dict[str, Any]] = []
    taken: list[dict[str, Any]] = []
    nav80 = np.ones(T, dtype=np.float64)
    nav120 = np.ones(T, dtype=np.float64)

    for idx, dt in enumerate(cal_slice):
        cands_dt = by_dt.get(dt, ())
        cands_925 = [c for c in cands_dt if int(c["buy_hhmm"]) <= 925]
        cands_post = [c for c in cands_dt if int(c["buy_hhmm"]) > 925]

        def _enter(ch_list: list[dict[str, Any]]) -> None:
            nonlocal cash80, cash120
            for ch in ch_list:
                if len(open80) >= max_slots:
                    break
                c6 = str(ch["code6"])
                if any(p["c6"] == c6 for p in open80):
                    continue
                rem = max_slots - len(open80)
                alloc80 = cash80 / rem if rem > 1 else cash80
                alloc120 = cash120 / rem if rem > 1 else cash120
                cash80 -= alloc80; cash120 -= alloc120
                if "mtm_080" in ch:
                    m80 = {str(ds): float(mv) for ds, mv in ch["mtm_080"]}
                    m120 = {str(ds): float(mv) for ds, mv in ch["mtm_120"]}
                else:
                    assert stk is not None, "stk required when mtm_080 absent"
                    sc_c = stk[c6]
                    m80 = build_trade_mtm_map(sc_c, str(ch["buy_date"]), float(ch["buy_px"]), str(ch["exit_date"]), float(ch["net_ret_080"]))
                    m120 = build_trade_mtm_map(sc_c, str(ch["buy_date"]), float(ch["buy_px"]), str(ch["exit_date"]), float(ch["net_ret_120"]))
                open80.append({"c6": c6, "ed": str(ch["exit_date"]), "eh": int(ch["exit_hhmm"]), "val": alloc80, "m": m80})
                open120.append({"c6": c6, "ed": str(ch["exit_date"]), "eh": int(ch["exit_hhmm"]), "val": alloc120, "m": m120})
                taken.append(ch)

        _enter(cands_925)
        still80, still120 = [], []
        for p80, p120 in zip(open80, open120):
            if p80["ed"] == dt and p80["eh"] <= 925:
                cash80 += p80["val"] * p80["m"].get(dt, 1.0)
                cash120 += p120["val"] * p120["m"].get(dt, 1.0)
            else:
                still80.append(p80); still120.append(p120)
        open80, open120 = still80, still120
        _enter(cands_post)

        # 3) Close-of-day MTM & exit positions scheduled for today's close (or end of slice)
        nxt80, nxt120 = [], []
        for p80, p120 in zip(open80, open120):
            v80 = p80["val"] * p80["m"].get(dt, 1.0)
            v120 = p120["val"] * p120["m"].get(dt, 1.0)
            if p80["ed"] == dt:
                cash80 += v80; cash120 += v120
            else:
                p80["val"] = v80; p120["val"] = v120
                nxt80.append(p80); nxt120.append(p120)
        open80, open120 = nxt80, nxt120
        nav80[idx] = cash80 + sum(p["val"] for p in open80)
        nav120[idx] = cash120 + sum(p["val"] for p in open120)

    peak = np.maximum.accumulate(np.concatenate(([1.0], nav80)))[1:]
    mdd80 = float(np.min(nav80 / peak - 1.0) * 100.0)
    s80, s120 = float(nav80[-1]), float(nav120[-1])
    return {
        "slot_n": len(taken), "slot_80x": round(s80, 4), "slot_120x": round(s120, 4),
        "mdd80%": round(mdd80, 2), "hs300_x": round(hs_x, 4),
        "net_ex300_x": round(s80 - hs_x, 4), "geo_ex300_x": round(s80 / hs_x if hs_x > 0 else s80, 4),
        "taken": taken,
    }


def _strip_top_k(sub: pd.DataFrame, taken: list[dict[str, Any]], cal_sp: list[str], hs300_map: dict[str, float], stk: dict[str, dict[str, Any]] | None, max_slots: int, k: int) -> float:
    if len(taken) <= k:
        return 1.0
    tops = sorted(taken, key=lambda x: float(x["net_ret_080"]), reverse=True)[:k]
    blk = {(str(t["buy_date"]), str(t["code6"])) for t in tops}
    keys = list(zip(sub["buy_date"].astype(str), sub["code6"].astype(str)))
    keep = [key not in blk for key in keys]
    return _sim_kslot_slice(sub.loc[keep], cal_sp, hs300_map, stk=stk, max_slots=max_slots)["slot_80x"]


def calc_d15_split_metrics(
    df_fills: pd.DataFrame,
    miss_cnt_by_dt: dict[str, int],
    cal_all: list[str],
    hs300_map: dict[str, float],
    lo: str,
    hi: str,
    stk: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    cal_sp = [d for d in cal_all if lo <= d <= hi]
    miss_n = sum(v for d, v in miss_cnt_by_dt.items() if lo <= d <= hi)
    hs_x = round(float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in cal_sp])) if cal_sp else 1.0, 4)
    sub = df_fills[(df_fills["buy_date"] >= lo) & (df_fills["buy_date"] <= hi)] if not df_fills.empty else pd.DataFrame()
    n = len(sub)
    if n == 0:
        return {
            "n": 0, "miss_zt": int(miss_n), "miss_zt%": round(100.0 if miss_n > 0 else 0.0, 2),
            "wr%": np.nan, "avg80%": np.nan, "avg120%": np.nan, "plr": np.nan, "bl7%": np.nan,
            "paired_d80_pp": np.nan, "paired_beat%": np.nan, "t0_zt%": np.nan,
            "dew_days": 0, "dew_mean80%": np.nan, "dew_80x": 1.0, "dew_120x": 1.0, "dew_noTop5C_80x": 1.0,
            "s1_n": 0, "s1_80x": 1.0, "s1_120x": 1.0, "s1_mdd80%": 0.0, "s1_net_ex300_x": round(1.0 - hs_x, 4),
            "s1_stripTop1_80x": 1.0, "s1_stripTop3_80x": 1.0,
            "s2_n": 0, "s2_80x": 1.0, "s2_120x": 1.0, "s2_mdd80%": 0.0, "s2_net_ex300_x": round(1.0 - hs_x, 4),
            "s2_stripTop1_80x": 1.0, "s2_stripTop3_80x": 1.0, "hs300_x": hs_x,
        }
    r80 = sub["net_ret_080"].to_numpy(float)
    r120 = sub["net_ret_120"].to_numpy(float)
    wins, losses = r80[r80 > 0], r80[r80 <= 0]
    plr = float(wins.mean() / abs(losses.mean())) if (len(wins) > 0 and len(losses) > 0 and losses.mean() < 0) else (99.9 if len(wins) > 0 else 0.0)
    grp = sub.groupby("buy_date", sort=True).agg(cnt=("code6", "count"), r80=("net_ret_080", "mean"), r120=("net_ret_120", "mean")).reset_index()
    dew80 = float(np.prod(1.0 + grp["r80"].to_numpy(float)))
    dew120 = float(np.prod(1.0 + grp["r120"].to_numpy(float)))
    grp_nt5 = grp.sort_values(["cnt", "r80"], ascending=[False, False]).iloc[5:] if len(grp) > 5 else grp.iloc[0:0]
    dew_nt5 = float(np.prod(1.0 + grp_nt5["r80"].to_numpy(float))) if not grp_nt5.empty else 1.0

    s1 = _sim_kslot_slice(sub, cal_sp, hs300_map, stk=stk, max_slots=1)
    s2 = _sim_kslot_slice(sub, cal_sp, hs300_map, stk=stk, max_slots=2)
    s1_st1 = _strip_top_k(sub, s1["taken"], cal_sp, hs300_map, stk, 1, 1)
    s1_st3 = _strip_top_k(sub, s1["taken"], cal_sp, hs300_map, stk, 1, 3)
    s2_st1 = _strip_top_k(sub, s2["taken"], cal_sp, hs300_map, stk, 2, 1)
    s2_st3 = _strip_top_k(sub, s2["taken"], cal_sp, hs300_map, stk, 2, 3)

    p_diff = sub["paired_d80"].dropna().to_numpy(float) if "paired_d80" in sub.columns else np.array([])
    return {
        "n": int(n), "miss_zt": int(miss_n), "miss_zt%": round(miss_n / max(1, n + miss_n) * 100.0, 2),
        "wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r80.mean() * 100.0), 2), "avg120%": round(float(r120.mean() * 100.0), 2),
        "plr": round(plr, 2), "bl7%": round(float((r80 < -0.07).mean() * 100.0), 1),
        "paired_d80_pp": round(float(p_diff.mean() * 100.0), 2) if len(p_diff) else np.nan,
        "paired_beat%": round(float((p_diff > 0).mean() * 100.0), 1) if len(p_diff) else np.nan,
        "t0_zt%": round(float(sub["t0_zt"].mean() * 100.0), 2),
        "dew_days": int(len(grp)), "dew_mean80%": round(float(grp["r80"].mean() * 100.0), 2),
        "dew_80x": round(dew80, 4), "dew_120x": round(dew120, 4), "dew_noTop5C_80x": round(dew_nt5, 4),
        "s1_n": s1["slot_n"], "s1_80x": s1["slot_80x"], "s1_120x": s1["slot_120x"], "s1_mdd80%": s1["mdd80%"],
        "s1_net_ex300_x": s1["net_ex300_x"], "s1_stripTop1_80x": s1_st1, "s1_stripTop3_80x": s1_st3,
        "s2_n": s2["slot_n"], "s2_80x": s2["slot_80x"], "s2_120x": s2["slot_120x"], "s2_mdd80%": s2["mdd80%"],
        "s2_net_ex300_x": s2["net_ex300_x"], "s2_stripTop1_80x": s2_st1, "s2_stripTop3_80x": s2_st3,
        "hs300_x": hs_x,
    }

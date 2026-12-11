#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_subnew_eval.py — Causal exit simulator (exact DT deferral) & D15 4-check evaluator."""
from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True


def _chain_ret_mtm(
    dc: dict[str, Any], b0: int, ex_i: int, ex_hhmm: int, fee: float
) -> tuple[float, list[tuple[str, float]]]:
    """Compound open-entry return from b0 to (ex_i, ex_hhmm) with exact daily MTM."""
    dts = dc["dates"]
    if ex_i == b0:
        m0 = (1.0 + float(dc["intra"][b0])) * (1.0 - fee)
        return float(m0 - 1.0), [(dts[b0], float(m0))]

    pairs: list[tuple[str, float]] = [(dts[b0], 1.0 + float(dc["intra"][b0]))]
    prod = 1.0 + float(dc["intra"][b0])
    for tk in range(b0 + 1, ex_i):
        mk = 1.0 + float(dc["ret"][tk])
        pairs.append((dts[tk], mk))
        prod *= mk
    last_raw = (1.0 + float(dc["open_ret"][ex_i])) if ex_hhmm == 925 else (1.0 + float(dc["ret"][ex_i]))
    last_m = last_raw * (1.0 - fee)
    pairs.append((dts[ex_i], last_m))
    prod *= last_m
    return float(prod - 1.0), pairs


def _defer_open_sell(dc: dict[str, Any], k: int) -> tuple[int, int]:
    """Try selling at open on day k; if open-locked DT, try close if unlocked else next day."""
    n = len(dc["dates"])
    kd = min(max(0, k), n - 1)
    while kd < n - 1:
        if not bool(dc["is_open_dt"][kd]):
            return kd, 925
        if not bool(dc["is_dt"][kd]):
            return kd, 1500
        kd += 1
    return kd, 1500


def _finish_close(dc: dict[str, Any], k: int) -> tuple[int, int]:
    """Sell at close on day k; if DT at close, carry forward to next sellable open."""
    n = len(dc["dates"])
    k = min(max(0, k), n - 1)
    if bool(dc["is_dt"][k]) and k + 1 < n:
        return _defer_open_sell(dc, k + 1)
    return k, 1500


def sim_trade_exits(
    dc: dict[str, Any], bd: str, fee: float = 0.0080, modes: tuple[str, ...] | None = None
) -> dict[str, dict[str, Any]]:
    """Simulate all requested exit modes for one entry (bd at 09:25 open)."""
    b0 = dc["d2i"][bd]
    n = len(dc["dates"])
    dts = dc["dates"]
    if modes is None:
        modes = ("T0C", "N1O", "N1C", "N2C", "N3C", "N1_cut_N2C", "N1_cut_N3C", "N1_cut_MA5")

    out: dict[str, dict[str, Any]] = {}
    if "T0C" in modes:
        r0, p0 = _chain_ret_mtm(dc, b0, b0, 1500, fee)
        out["T0C"] = {"net_ret": r0, "exit_date": dts[b0], "exit_hhmm": 1500, "mtm": p0}

    if b0 + 1 >= n:
        return out

    def _rec(mode: str, ex_i: int, ex_hh: int) -> None:
        nr, pairs = _chain_ret_mtm(dc, b0, ex_i, ex_hh, fee)
        out[mode] = {"net_ret": nr, "exit_date": dts[ex_i], "exit_hhmm": ex_hh, "mtm": pairs}

    if "N1O" in modes:
        _rec("N1O", *_defer_open_sell(dc, b0 + 1))
    if "N1C" in modes:
        _rec("N1C", *_finish_close(dc, b0 + 1))
    if "N2C" in modes:
        _rec("N2C", *_finish_close(dc, min(b0 + 2, n - 1)))
    if "N3C" in modes:
        _rec("N3C", *_finish_close(dc, min(b0 + 3, n - 1)))

    n1_weak = float(dc["open_ret"][b0 + 1]) < -0.01
    if "N1_cut_N2C" in modes:
        ex = _defer_open_sell(dc, b0 + 1) if n1_weak else _finish_close(dc, min(b0 + 2, n - 1))
        _rec("N1_cut_N2C", *ex)
    if "N1_cut_N3C" in modes:
        ex = _defer_open_sell(dc, b0 + 1) if n1_weak else _finish_close(dc, min(b0 + 3, n - 1))
        _rec("N1_cut_N3C", *ex)
    if "N1_cut_MA5" in modes:
        if n1_weak:
            ex = _defer_open_sell(dc, b0 + 1)
        else:
            ex = _finish_close(dc, min(b0 + 10, n - 1))
            for k in range(b0 + 2, min(n, b0 + 11)):
                if bool(dc["is_yizi_dt"][k]) and k + 1 < n:
                    ex = _defer_open_sell(dc, k + 1)
                    break
                if bool(dc["is_zt"][k]):
                    continue
                dm5 = float(dc["dist_ma5"][k])
                if np.isfinite(dm5) and dm5 < 0.0:
                    ex = _finish_close(dc, k)
                    break
        _rec("N1_cut_MA5", *ex)
    return out


def _nav_stats(dr: np.ndarray, c3: np.ndarray) -> dict[str, Any]:
    if len(dr) == 0:
        return {"nav": 1.0, "c300": 1.0, "geo_ex_x": 1.0, "arith_ex_pp": 0.0, "mdd%": 0.0, "calmar": 0.0, "sharpe": 0.0}
    nav_arr = np.cumprod(1.0 + dr)
    nav_x = float(nav_arr[-1])
    c3_x = float(np.prod(1.0 + c3))
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav_arr]))[1:]
    mdd = float(np.min(nav_arr / pk - 1.0) * 100.0)
    yrs = max(len(dr) / 242.0, 0.1)
    cagr = (nav_x ** (1.0 / yrs) - 1.0) * 100.0 if nav_x > 0 else -100.0
    calmar = cagr / max(abs(mdd), 1.0)
    sd = float(np.std(dr, ddof=1)) if len(dr) > 1 else 0.0
    sharpe = (float(np.mean(dr)) / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0
    return {
        "nav": round(nav_x, 4), "c300": round(c3_x, 4),
        "geo_ex_x": round(nav_x / max(c3_x, 1e-9), 4),
        "arith_ex_pp": round((nav_x - c3_x) * 100.0, 2),
        "mdd%": round(mdd, 2), "calmar": round(calmar, 2), "sharpe": round(sharpe, 2),
    }


def _trade_vec_stats(rets: np.ndarray) -> dict[str, Any]:
    n = int(len(rets))
    if n == 0:
        return {"n": 0, "wr%": None, "avg%": None, "med%": None, "plr": None, "bl7%": None}
    w, l = rets[rets > 0], rets[rets <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
    return {
        "n": n, "wr%": round(float((rets > 0).mean() * 100.0), 1),
        "avg%": round(float(rets.mean() * 100.0), 2),
        "med%": round(float(np.median(rets) * 100.0), 2),
        "plr": round(plr, 2),
        "bl7%": round(float((rets < -0.07).mean() * 100.0), 1),
    }


def eval_d15_trades(
    trades_df: pd.DataFrame,
    cal: list[str],
    hs300_map: dict[str, float],
    epochs: list[tuple[str, str, str]],
    rank_col: str = "tie_rank",
    ascending: bool = False,
) -> dict[str, Any]:
    """Compute strict D15 4-checks: Daily-EW, 1-Slot sequential, stripTop1/Top3/Top5Days, HS300 net excess."""
    cal_arr = np.array(cal, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal)}
    T = len(cal)
    c300 = np.array([hs300_map.get(d, 0.0) for d in cal], dtype=np.float64)

    if trades_df.empty:
        return {ep: {"ew": {}, "slot": {}, "stripTop1_slot_nav": 1.0, "strip5d_ew_nav": 1.0} for ep, _, _ in epochs}

    # 1. Daily EW array (equal-weight mean on buy_date)
    ew_day = trades_df.groupby("buy_date", sort=True)["net_ret"].mean()
    dr_ew = np.zeros(T, dtype=np.float64)
    for dt_s, val in ew_day.items():
        if dt_s in d2i:
            dr_ew[d2i[dt_s]] = float(val)

    # Top-5 crowded days stripped Daily EW
    day_cnt = trades_df["buy_date"].value_counts()
    top5_days = set(day_cnt.head(5).index)
    ew_s5 = trades_df[~trades_df["buy_date"].isin(top5_days)].groupby("buy_date", sort=True)["net_ret"].mean()
    dr_ew_s5 = np.zeros(T, dtype=np.float64)
    for dt_s, val in ew_s5.items():
        if dt_s in d2i:
            dr_ew_s5[d2i[dt_s]] = float(val)

    # 2. Pure 1-Slot sequential compounding
    srt = trades_df.sort_values(["buy_date", rank_col, "code6"], ascending=[True, ascending, True], kind="mergesort")
    taken: list[dict[str, Any]] = []
    cur_ed, cur_eh = "", 0
    for rec in srt.to_dict("records"):
        bd = str(rec["buy_date"])
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and 925 > cur_eh):
            taken.append(rec)
            cur_ed = str(rec["exit_date"])
            cur_eh = int(rec["exit_hhmm"])
    slot_df = pd.DataFrame(taken)

    def _slot_dr(sdf: pd.DataFrame) -> np.ndarray:
        mult = np.ones(T, dtype=np.float64)
        for rec in sdf.itertuples(index=False):
            for ds, m in rec.mtm:
                if ds in d2i:
                    mult[d2i[ds]] *= float(m)
        return mult - 1.0

    dr_slot = _slot_dr(slot_df)

    # stripTop1 on slot & stripTop3_IPOs on EW
    out: dict[str, Any] = {}
    for ep_name, lo, hi in epochs:
        mw = (cal_arr >= lo) & (cal_arr <= hi)
        c3_ep = c300[mw]
        sub_all = trades_df[(trades_df["buy_date"] >= lo) & (trades_df["buy_date"] <= hi)]
        sub_ew = ew_day[(ew_day.index >= lo) & (ew_day.index <= hi)]
        sub_slot = slot_df[(slot_df["buy_date"] >= lo) & (slot_df["buy_date"] <= hi)] if not slot_df.empty else slot_df

        ew_stats = {**_trade_vec_stats(sub_all["net_ret"].to_numpy(float)), **_nav_stats(dr_ew[mw], c3_ep),
                    "n_days": int(len(sub_ew)), "day_avg%": round(float(sub_ew.mean() * 100.0), 2) if len(sub_ew) else None,
                    "day_wr%": round(float((sub_ew > 0).mean() * 100.0), 1) if len(sub_ew) else None}
        slot_stats = {**_trade_vec_stats(sub_slot["net_ret"].to_numpy(float) if not sub_slot.empty else np.array([])),
                      **_nav_stats(dr_slot[mw], c3_ep)}

        # stripTop1 (slot) and stripTop3 (all signals) and stripTop5_days (ew)
        st1_nav = slot_stats["nav"]
        if not sub_slot.empty:
            idx_max = sub_slot["net_ret"].idxmax()
            if sub_slot.loc[idx_max, "net_ret"] > 0:
                dr_st1 = _slot_dr(slot_df.drop(index=idx_max))
                st1_nav = _nav_stats(dr_st1[mw], c3_ep)["nav"]

        ew_st3_day_avg = ew_stats["day_avg%"]
        if not sub_all.empty:
            top3_codes = sub_all.groupby("code6")["net_ret"].sum().nlargest(3).index
            sub_st3 = sub_all[~sub_all["code6"].isin(top3_codes)]
            ew_st3_day_avg = round(float(sub_st3.groupby("buy_date")["net_ret"].mean().mean() * 100.0), 2) if not sub_st3.empty else None

        s5_stats = _nav_stats(dr_ew_s5[mw], c3_ep)
        s5_ew = ew_s5[(ew_s5.index >= lo) & (ew_s5.index <= hi)]
        out[ep_name] = {
            "ew": ew_stats, "slot": slot_stats,
            "stripTop1_slot_nav": st1_nav,
            "stripTop3_code_day_avg%": ew_st3_day_avg,
            "strip5d_ew_nav": s5_stats["nav"],
            "strip5d_day_avg%": round(float(s5_ew.mean() * 100.0), 2) if len(s5_ew) else None,
        }
    return out

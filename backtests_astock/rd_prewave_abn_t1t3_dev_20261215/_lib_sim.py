#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_sim.py — Strictly causal daily/5m exit simulator & D15 evaluator for 独立卡异动."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _lib_prewave as lp  # noqa: E402


def build_stk_dict(cand_ohlc: pd.DataFrame, cal: list[str]) -> dict[str, dict[str, Any]]:
    d2i_cal = {d: i for i, d in enumerate(cal)}
    out: dict[str, dict[str, Any]] = {}
    for c6, g in cand_ohlc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        op = g["open"].to_numpy(np.float64)
        hi = g["high"].to_numpy(np.float64)
        lo = g["low"].to_numpy(np.float64)
        cl = g["close"].to_numpy(np.float64)
        ac = g["adj_close"].to_numpy(np.float64)
        qf = np.where(ac > 0, cl / ac, 1.0)
        ao = np.where(cl > 0, ac * (op / np.maximum(cl, 1e-9)), np.nan)
        ahi = np.where(cl > 0, ac * (hi / np.maximum(cl, 1e-9)), np.nan)
        alo = np.where(cl > 0, ac * (lo / np.maximum(cl, 1e-9)), np.nan)
        out[str(c6)] = {
            "dts": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "mi": np.array([d2i_cal[d] for d in dts], dtype=np.int32),
            "op": op, "hi": hi, "lo": lo, "cl": cl,
            "pc": g["pre_close"].to_numpy(np.float64),
            "ac": ac, "ao": ao, "ahi": ahi, "alo": alo, "qf": qf,
            "is_st": g["is_st"].fillna(False).to_numpy(bool),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "op_r": g["open_ret"].fillna(0.0).to_numpy(np.float64),
            "ret": g["ret"].fillna(0.0).to_numpy(np.float64),
            "f10": g["f10_idx"].to_numpy(np.int32),
            "f30": g["f30_idx"].to_numpy(np.int32),
            "sp10": g["sp10"].to_numpy(np.float64),
            "sp30": g["sp30"].to_numpy(np.float64),
        }
    return out


def _defer_open(stk: dict[str, Any], sk: int) -> tuple[int, float, int, str]:
    n = len(stk["dts"])
    k = min(sk, n - 1)
    while k < n - 1:
        halt = (stk["op"][k] <= 0.0) or (stk["cl"][k] <= 0.0) or (not np.isfinite(stk["ao"][k]))
        dt_px = lp.dt_px_half_up(float(stk["pc"][k]), "SH10", bool(stk["is_st"][k]))
        locked_dt = (bool(stk["is_yz"][k]) and bool(stk["is_dt"][k])) or (np.isfinite(dt_px) and stk["op"][k] <= dt_px + 1e-6 and stk["hi"][k] <= dt_px + 1e-6)
        if (not halt) and (not locked_dt):
            return k, float(stk["ao"][k]), 925, ("DT_Defer_Open" if k > sk else "Open")
        k += 1
    return k, float(stk["ac"][k]), 1500, "Defer_Last"


def _defer_close(stk: dict[str, Any], sk: int) -> tuple[int, float, int, str]:
    n = len(stk["dts"])
    k = min(sk, n - 1)
    halt = (stk["op"][k] <= 0.0) or (stk["cl"][k] <= 0.0) or (not np.isfinite(stk["ac"][k]))
    if (not halt) and (not bool(stk["is_dt"][k])):
        return k, float(stk["ac"][k]), 1500, "Close"
    if k >= n - 1:
        return k, float(stk["ac"][k]), 1500, "Close_Last"
    kd, px, hh, _ = _defer_open(stk, k + 1)
    return kd, px, hh, "DT_Defer_Open"


def sim_trade_daily(
    stk: dict[str, Any], bi: int, entry_close: bool, imap_arr: np.ndarray, cfg: dict[str, Any],
) -> dict[str, Any]:
    """Simulate strict-PIT T+1-compliant daily exit from entry index bi (09:25 or 14:55/15:00)."""
    n = len(stk["dts"])
    if bi + 1 >= n:
        return {"ok": False}
    buy_adj = float(stk["ac"][bi] if entry_close else stk["ao"][bi])
    if not (np.isfinite(buy_adj) and buy_adj > 0.0):
        return {"ok": False}

    hold_cap = int(cfg.get("hold_cap", 2))
    zt_ride = bool(cfg.get("zt_ride", True))
    max_zt_hold = int(cfg.get("max_zt_hold", 8))
    abn_dev = cfg.get("abn_dev", None)       # None or 0.93 / 0.95 / 0.97
    weak_open_cut = cfg.get("weak_open_cut", None)  # e.g. -0.03 on D+1 (bi+1)
    d1_open_sell = bool(cfg.get("d1_open_sell", False))

    ex_k = ex_px = ex_hh = rsn = None
    if d1_open_sell:
        if zt_ride and bool(stk["is_zt"][bi]) and (not entry_close):
            pass
        else:
            ex_k, ex_px, ex_hh, rsn = _defer_open(stk, bi + 1)
            rsn = f"D1Open_{rsn}"

    if ex_k is None:
        in_zt = bool(stk["is_zt"][bi]) and (not entry_close)
        k = bi + 1
        while k < n:
            halt = (stk["op"][k] <= 0.0) or (stk["cl"][k] <= 0.0)
            if halt:
                if (k - bi) >= hold_cap or k >= n - 1:
                    ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
                    break
                k += 1
                continue
            dt_px = lp.dt_px_half_up(float(stk["pc"][k]), "SH10", bool(stk["is_st"][k]))
            zt_px = lp.zt_px_half_up(float(stk["pc"][k]), "SH10", bool(stk["is_st"][k]))
            dt_adj = dt_px / max(float(stk["qf"][k]), 1e-9)
            zt_adj = zt_px / max(float(stk["qf"][k]), 1e-9)
            locked_dt = (bool(stk["is_yz"][k]) and bool(stk["is_dt"][k])) or (stk["op"][k] <= dt_px + 1e-6 and stk["hi"][k] <= dt_px + 1e-6)

            if abn_dev is not None and (not locked_dt):
                lim_adj = lp.abn_limit_adj(stk["ac"], stk["mi"], imap_arr, k - 1, int(stk["f10"][k - 1]), int(stk["f30"][k - 1]), float(abn_dev))
                if stk["ao"][k] >= lim_adj and stk["ao"][k] > dt_adj + 1e-6:
                    ex_k, ex_px, ex_hh, rsn = k, float(stk["ao"][k]), 925, f"ABN{int(round(abn_dev*100))}_Open"
                    break
                if stk["ahi"][k] >= lim_adj and lim_adj <= zt_adj + 1e-6 and lim_adj > dt_adj + 1e-6:
                    ex_k, ex_px, ex_hh, rsn = k, float(max(stk["ao"][k], lim_adj)), 1400, f"ABN{int(round(abn_dev*100))}_Intra"
                    break

            if weak_open_cut is not None and k == bi + 1 and (not locked_dt) and stk["op_r"][k] <= float(weak_open_cut):
                ex_k, ex_px, ex_hh, rsn = k, float(stk["ao"][k]), 925, "WeakOpenCut"
                break

            if zt_ride and bool(stk["is_zt"][k]) and (k - bi) < max_zt_hold and k < n - 1:
                in_zt = True
                k += 1
                continue

            if in_zt and (not bool(stk["is_zt"][k])):
                ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
                rsn = f"ZTBreak_{rsn}"
                break

            if (k - bi) >= hold_cap or k >= n - 1:
                ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
                rsn = f"Hold{hold_cap}_{rsn}"
                break
            k += 1
        if ex_k is None:
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, n - 1)

    gross = float(ex_px / buy_adj - 1.0)
    net80 = (1.0 + gross) * (1.0 - 0.0080) - 1.0
    net120 = (1.0 + gross) * (1.0 - 0.0120) - 1.0
    segs: list[list[Any]] = []
    prev_p = buy_adj
    start_tk = bi if (not entry_close) else (bi + 1)
    if entry_close:
        segs.append([stk["dts"][bi], 1.0])
    for tk in range(start_tk, ex_k + 1):
        if tk < ex_k:
            c_p = float(stk["ac"][tk]) if (np.isfinite(stk["ac"][tk]) and stk["ac"][tk] > 0.0) else prev_p
            segs.append([stk["dts"][tk], float(c_p / prev_p)])
            prev_p = c_p
        else:
            segs.append([stk["dts"][tk], float((ex_px * (1.0 - 0.0080)) / prev_p)])
    return {
        "ok": True, "buy_date": stk["dts"][bi], "buy_hhmm": 1455 if entry_close else 925,
        "exit_date": stk["dts"][ex_k], "exit_hhmm": int(ex_hh), "exit_reason": str(rsn),
        "hold_days": int(ex_k - bi), "gross_ret": gross,
        "net_ret_080": float(net80), "net_ret_120": float(net120),
        "mtm_pairs_json": json.dumps(segs),
    }


def eval_d15(
    df: pd.DataFrame, cal: list[str], c3_px: dict[str, float], c3_ret: dict[str, float],
    d2prev: dict[str, str], lo: str, hi: str, n_slots: int = 1, fee_bps: int = 80,
    rank_col: str = "t_amt_yi",
) -> dict[str, Any]:
    cal_w = [d for d in cal if lo <= d <= hi]
    c3x = float(np.prod([1.0 + c3_ret.get(d, 0.0) for d in cal_w])) if cal_w else 1.0
    if df.empty or not cal_w:
        return {"n_raw": 0, "days": 0, "wr%": 0.0, "avg%": 0.0, "med%": 0.0, "dew%": 0.0, "dew_ex300_pp": 0.0,
                "plr": 0.0, "bl7%": 0.0, "n_slot": 0, "slot_wr%": 0.0, "slot_avg%": 0.0, "slot_plr": 0.0,
                "nav": 1.0, "ex1_nav": 1.0, "ex3_nav": 1.0, "mdd%": 0.0, "c300x": round(c3x, 4), "ex300_pp": round((1.0 - c3x) * 100.0, 2)}

    rc = "net_ret_080" if fee_bps == 80 else "net_ret_120"
    sub = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)].copy()
    if sub.empty:
        return eval_d15(sub, cal, c3_px, c3_ret, d2prev, lo, hi, n_slots, fee_bps, rank_col)

    r_raw = sub[rc].to_numpy(float) * 100.0
    g_day = sub.groupby("buy_date")[rc].mean() * 100.0
    sb = sub["sig_date"].map(c3_px).to_numpy(float)
    eb = sub["exit_date"].map(c3_px).to_numpy(float)
    sub["c3_hold_pct"] = np.where((sb > 0) & np.isfinite(sb) & np.isfinite(eb), (eb / sb - 1.0) * 100.0, 0.0)
    dew_ex300 = float((g_day - sub.groupby("buy_date")["c3_hold_pct"].mean()).mean())

    w, l = r_raw[r_raw > 0], r_raw[r_raw <= 0]
    plr_raw = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)

    # n-slot FIFO simulation with daily MTM
    sub_s = sub.sort_values(["buy_date", rank_col, "code6"], ascending=[True, False, True], kind="mergesort")
    slots = [{"ed": "", "eh": 0} for _ in range(n_slots)]
    taken = []
    for row in sub_s.to_dict("records"):
        bd, bh = str(row["buy_date"])[:10], int(row["buy_hhmm"])
        for sl_i, sl in enumerate(slots):
            if (not sl["ed"]) or (bd > sl["ed"]) or (bd == sl["ed"] and bh > sl["eh"]):
                sl["ed"], sl["eh"] = str(row["exit_date"])[:10], int(row["exit_hhmm"])
                row["slot_id"] = sl_i
                taken.append(row)
                break
    tdf = pd.DataFrame(taken)
    rs = tdf[rc].to_numpy(float) * 100.0 if not tdf.empty else np.zeros(0)
    sw, sl_a = rs[rs > 0], rs[rs <= 0]
    splr = float(sw.mean() / abs(sl_a.mean())) if len(sw) and len(sl_a) and sl_a.mean() < 0 else (99.0 if len(sw) else 0.0)

    def _curve_nav_mdd(rows_df: pd.DataFrame) -> tuple[float, float]:
        if rows_df.empty:
            return 1.0, 0.0
        d2i = {d: i for i, d in enumerate(cal_w)}
        sm = np.ones((n_slots, len(cal_w)), dtype=np.float64)
        f_rt = float(fee_bps) / 10000.0
        for row in rows_df.itertuples(index=False):
            sl_i = int(getattr(row, "slot_id", 0))
            r_adj = (1.0 + float(row.gross_ret)) * (1.0 - f_rt) - 1.0
            segs = json.loads(row.mtm_pairs_json)
            pr = float(np.prod([float(m) for _, m in segs]))
            sc = (1.0 + r_adj) / max(pr, 1e-12)
            for idx_s, (ds, m) in enumerate(segs):
                ti = d2i.get(str(ds)[:10])
                if ti is not None:
                    mult = float(m) * (sc if idx_s == len(segs) - 1 else 1.0)
                    sm[sl_i, ti] *= mult
        dr = np.mean(sm - 1.0, axis=0)
        eq = np.cumprod(1.0 + dr)
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        return float(eq[-1]), float(np.min(eq / pk - 1.0) * 100.0)

    nav, mdd = _curve_nav_mdd(tdf)
    if len(tdf) > 1:
        idx_desc = np.argsort(-tdf[rc].to_numpy(float))
        ex1_nav, _ = _curve_nav_mdd(tdf.drop(tdf.index[idx_desc[:1]]))
        ex3_nav, _ = _curve_nav_mdd(tdf.drop(tdf.index[idx_desc[:3]])) if len(tdf) > 3 else (1.0, 0.0)
    else:
        ex1_nav, ex3_nav = 1.0, 1.0
    return {
        "n_raw": int(len(sub)), "days": int(len(g_day)), "wr%": round(float((r_raw > 0).mean() * 100.0), 1),
        "avg%": round(float(r_raw.mean()), 2), "med%": round(float(np.median(r_raw)), 2),
        "dew%": round(float(g_day.mean()), 2), "dew_ex300_pp": round(dew_ex300, 2),
        "plr": round(plr_raw, 2), "bl7%": round(float((r_raw <= -7.0).mean() * 100.0), 1),
        "n_slot": int(len(tdf)), "slot_wr%": round(float((rs > 0).mean() * 100.0), 1) if len(rs) else 0.0,
        "slot_avg%": round(float(rs.mean()), 2) if len(rs) else 0.0, "slot_plr": round(splr, 2),
        "nav": round(nav, 4), "ex1_nav": round(ex1_nav, 4), "ex3_nav": round(ex3_nav, 4), "mdd%": round(mdd, 2),
        "c300x": round(c3x, 4), "ex300_pp": round((nav - c3x) * 100.0, 2),
    }

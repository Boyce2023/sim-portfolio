#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_sim_eval_lib.py — Causal multi-horizon 20cm simulator, D15 dual-accounting, CSCV PBO & cliff audit."""
from __future__ import annotations

import itertools
import json
import math
import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

EPOCHS = [
    ("FULL", "2021-01-01", "2026-12-03"),
    ("IS", "2021-01-01", "2023-12-31"),
    ("VAL", "2024-01-01", "2024-12-31"),
    ("IS_VAL", "2021-01-01", "2024-12-31"),
    ("VAULT", "2025-01-01", "2026-12-03"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("Y2026", "2026-01-01", "2026-12-03"),
]


def build_daily_index_20cm(df20: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Index per-stock daily OHLC, adjf, ma5_adj, is_zt, is_dt_exact, is_yizi_dt."""
    out: dict[str, dict[str, Any]] = {}
    cols = ["dt", "c6", "open", "high", "low", "close", "adjf", "adj_open", "adj_c", "ma5_adj", "is_zt", "is_dt_exact", "is_yizi_dt"]
    sub = df20[cols].sort_values(["c6", "dt"], kind="mergesort")
    for c6, g in sub.groupby("c6", sort=False):
        dts = g["dt"].tolist()
        out[c6] = {
            "dates": dts,
            "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(np.float64),
            "high": g["high"].to_numpy(np.float64),
            "low": g["low"].to_numpy(np.float64),
            "close": g["close"].to_numpy(np.float64),
            "adjf": g["adjf"].to_numpy(np.float64),
            "ao": g["adj_open"].to_numpy(np.float64),
            "ac": g["adj_c"].to_numpy(np.float64),
            "ma5": g["ma5_adj"].to_numpy(np.float64),
            "is_zt": g["is_zt"].to_numpy(bool),
            "is_dt_exact": g["is_dt_exact"].to_numpy(bool),
            "is_yizi_dt": g["is_yizi_dt"].to_numpy(bool),
        }
    return out


def _defer_yizi_dt(dc: dict[str, Any], k: int) -> int:
    n = len(dc["dates"])
    k = min(max(0, k), n - 1)
    while k < n - 1 and bool(dc["is_yizi_dt"][k]):
        k += 1
    return k


def _calc_ret_mtm(dc: dict[str, Any], b0: int, buy_adj: float, ex_i: int, ex_raw: float, fee: float, entry_close: bool) -> tuple[float, list[list]]:
    ex_adj = float(ex_raw) * float(dc["adjf"][ex_i])
    net_ret = (ex_adj / buy_adj) * (1.0 - fee) - 1.0
    pairs: list[list] = []
    prev_adj = buy_adj
    start_tk = b0 + 1 if entry_close else b0
    for tk in range(start_tk, ex_i + 1):
        dt_s = dc["dates"][tk]
        if tk < ex_i:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((ex_adj * (1.0 - fee)) / prev_adj)])
    return float(net_ret), pairs


def _finish_exit(dc: dict[str, Any], k: int, b0: int, buy_adj: float, fee: float, entry_close: bool) -> tuple[str, int, float, list[list]]:
    n = len(dc["dates"])
    if bool(dc["is_yizi_dt"][k]) and k + 1 < n:
        kd = _defer_yizi_dt(dc, k)
        px = float(dc["open"][kd])
        nr, pairs = _calc_ret_mtm(dc, b0, buy_adj, kd, px, fee, entry_close)
        return dc["dates"][kd], 925, nr, pairs
    if bool(dc["is_dt_exact"][k]) and k + 1 < n:
        kd = _defer_yizi_dt(dc, k + 1)
        px = float(dc["open"][kd]) if kd > k else float(dc["close"][kd])
        hh = 925 if kd > k else 1500
        nr, pairs = _calc_ret_mtm(dc, b0, buy_adj, kd, px, fee, entry_close)
        return dc["dates"][kd], hh, nr, pairs
    nr, pairs = _calc_ret_mtm(dc, b0, buy_adj, k, float(dc["close"][k]), fee, entry_close)
    return dc["dates"][k], 1500, nr, pairs


def sim_20cm_exit(
    dc: dict[str, Any],
    bd: str,
    mode: str = "t1_close",
    fee: float = 0.0030,
    entry_type: str = "open",
    max_hold: int = 10,
) -> dict[str, Any]:
    """
    Causal exit simulator with exact is_dt_exact / is_yizi_dt deferral:
      - mode='t1_close': sell at D2 (b0+1) close
      - mode='simple2': if D1 ZT (open entry) or T+1 ZT, ride ZT chain else D2 close
      - mode='t3_close': sell at b0+3 close
      - mode='t5_close': sell at b0+5 close
      - mode='ma5_trail': from b0+1..b0+max_hold, hold while is_zt or adj_c >= ma5; else close exit
      - mode='peak20_dd9_ma5': from b0+1..b0+max_hold, ride ZT; exit at close if adj_c < ma5 OR (peak >= +20% and dd_from_peak >= 9%)
    """
    b0 = dc["d2i"][bd]
    n = len(dc["dates"])
    entry_close = (entry_type == "close")
    buy_adj = float(dc["ac"][b0]) if entry_close else float(dc["ao"][b0])
    if b0 + 1 >= n:
        ed, eh, nr, pairs = _finish_exit(dc, b0, b0, buy_adj, fee, entry_close)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}

    if mode in ("t1_close", "t3_close", "t5_close"):
        off = {"t1_close": 1, "t3_close": 3, "t5_close": 5}[mode]
        k = min(b0 + off, n - 1)
        ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee, entry_close)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}

    if mode == "simple2":
        if (not entry_close) and bool(dc["is_zt"][b0]):
            k = b0 + 1
            while k < n and (k - b0) <= max_hold:
                if bool(dc["is_yizi_dt"][k]) and k + 1 < n:
                    ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee, entry_close)
                    return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
                if bool(dc["is_zt"][k]):
                    k += 1
                    continue
                ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee, entry_close)
                return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
            ed, eh, nr, pairs = _finish_exit(dc, min(n - 1, b0 + max_hold), b0, buy_adj, fee, entry_close)
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
        k1 = min(b0 + 1, n - 1)
        ed, eh, nr, pairs = _finish_exit(dc, k1, b0, buy_adj, fee, entry_close)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}

    # Swing trend exits: ma5_trail / peak20_dd9_ma5 / t5_zt_trail
    peak_adj = float(dc["ac"][b0]) if entry_close else max(float(dc["ao"][b0]), float(dc["ac"][b0]))
    for k in range(b0 + 1, min(n, b0 + max_hold + 1)):
        if bool(dc["is_yizi_dt"][k]) and k + 1 < n:
            ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee, entry_close)
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
        ac_k = float(dc["ac"][k])
        if ac_k > peak_adj:
            peak_adj = ac_k
        if bool(dc["is_zt"][k]):
            continue
        ma5_k = float(dc["ma5"][k])
        below_ma5 = np.isfinite(ma5_k) and (ac_k < ma5_k)
        peak_ret = peak_adj / buy_adj - 1.0
        dd_from_pk = 1.0 - ac_k / peak_adj if peak_adj > 0 else 0.0
        if mode == "ma5_trail" and below_ma5:
            ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee, entry_close)
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
        if mode == "peak20_dd9_ma5" and (below_ma5 or (peak_ret >= 0.20 and dd_from_pk >= 0.09)):
            ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee, entry_close)
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
    ed, eh, nr, pairs = _finish_exit(dc, min(n - 1, b0 + max_hold), b0, buy_adj, fee, entry_close)
    return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}


def select_single_slot(df: pd.DataFrame, sort_col: str, ascending: bool = False, buy_hhmm: int = 925) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    srt = df.sort_values(["dt", sort_col, "c6"], ascending=[True, ascending, True], kind="mergesort")
    taken = []
    cur_ed, cur_eh = "", 0
    for r in srt.to_dict("records"):
        bd = str(r["dt"])[:10]
        bh = int(r.get("buy_hhmm", buy_hhmm))
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
            taken.append(r)
            cur_ed = str(r["exit_date"])[:10]
            cur_eh = int(r["exit_hhmm"])
    return pd.DataFrame(taken)


def _nav_stats(ds: np.ndarray, c3: np.ndarray) -> dict[str, Any]:
    if len(ds) == 0:
        return {"nav": 1.0, "csi_nav": 1.0, "excess_pp": 0.0, "mdd_pct": 0.0, "sharpe": 0.0}
    nav = float(np.prod(1.0 + ds))
    csi_nav = float(np.prod(1.0 + c3))
    cv = np.cumprod(1.0 + ds)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0)
    sd = float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.0
    sharpe = float(np.mean(ds) / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0
    return {
        "nav": round(nav, 4), "csi_nav": round(csi_nav, 4),
        "excess_pp": round((nav - csi_nav) * 100.0, 2),
        "mdd_pct": round(mdd, 2), "sharpe": round(sharpe, 2),
    }


def _vec_stats(rets: np.ndarray) -> dict[str, Any]:
    n = int(len(rets))
    if n == 0:
        return {"n": 0, "wr_pct": None, "mean_pct": None, "med_pct": None, "plr": None, "ex3_pct": None, "ex1_pct": None}
    wr = float((rets > 0).mean() * 100.0)
    mn = float(rets.mean() * 100.0)
    md = float(np.median(rets) * 100.0)
    w, l = rets[rets > 0], rets[rets <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
    sr = np.sort(rets)
    ex3 = sr[:-3] if n > 5 else (sr[:-1] if n > 2 else sr)
    ex1 = sr[:-1] if n > 2 else sr
    return {
        "n": n, "wr_pct": round(wr, 2), "mean_pct": round(mn, 2), "med_pct": round(md, 2),
        "plr": round(plr, 2),
        "ex1_pct": round(float(ex1.mean() * 100.0), 2) if len(ex1) else None,
        "ex3_pct": round(float(ex3.mean() * 100.0), 2) if len(ex3) else None,
    }


def _build_slot_dr(slot_df: pd.DataFrame, cal_dates: list[str], mtm_col: str, ret_col: str) -> np.ndarray:
    d2i = {d: i for i, d in enumerate(cal_dates)}
    day_mult = np.ones(len(cal_dates), dtype=np.float64)
    if not slot_df.empty:
        for r in slot_df.itertuples(index=False):
            pairs = getattr(r, mtm_col, None)
            if isinstance(pairs, str):
                pairs = json.loads(pairs)
            if pairs:
                for dt_s, m in pairs:
                    ti = d2i.get(str(dt_s)[:10])
                    if ti is not None:
                        day_mult[ti] *= float(m)
            else:
                ei = d2i.get(str(getattr(r, "exit_date"))[:10])
                if ei is not None:
                    day_mult[ei] *= (1.0 + float(getattr(r, ret_col)))
    return day_mult - 1.0


def eval_dual_epochs(
    pool_df: pd.DataFrame,
    slot_df: pd.DataFrame,
    raw_day_mean: pd.Series,
    cal_dates: list[str],
    c300_ret: np.ndarray,
    ret_col: str = "ret_030",
    mtm_col: str = "mtm_030",
) -> dict[str, Any]:
    """D15 evaluator: slot & daily_ew, ex3, CSI300 excess, and same-day matched raw 20cm selection_alpha."""
    cal_arr = np.array(cal_dates, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal_dates)}
    dr_slot = _build_slot_dr(slot_df, cal_dates, mtm_col, ret_col)

    ew_by_day = pool_df.groupby("dt", sort=True)[ret_col].mean() if not pool_df.empty else pd.Series(dtype=float)
    dr_ew = np.zeros(len(cal_dates), dtype=np.float64)
    for dt_s, val in ew_by_day.items():
        ti = d2i.get(str(dt_s)[:10])
        if ti is not None:
            dr_ew[ti] = float(val)

    out = {"slot": {}, "daily_ew": {}, "pool_row": {}}
    for ep_name, lo, hi in EPOCHS:
        mw = (cal_arr >= lo) & (cal_arr <= hi)
        if not mw.any():
            continue
        c3_ep = c300_ret[mw]

        # 1. Slot
        s_sub = slot_df[(slot_df["dt"] >= lo) & (slot_df["dt"] <= hi)] if not slot_df.empty else slot_df
        s_rets = s_sub[ret_col].dropna().to_numpy(float) if not s_sub.empty else np.array([])
        ns_slot = _nav_stats(dr_slot[mw], c3_ep)
        ts_slot = _vec_stats(s_rets)
        s_dts = s_sub["dt"].tolist() if not s_sub.empty else []
        s_raw_m = float(raw_day_mean.reindex(s_dts).dropna().mean() * 100.0) if s_dts else None
        sel_slot = round(ts_slot["mean_pct"] - s_raw_m, 2) if (ts_slot["mean_pct"] is not None and s_raw_m is not None) else None

        # 2. Daily EW (active buy-days equal weight)
        ew_sub = ew_by_day[(ew_by_day.index >= lo) & (ew_by_day.index <= hi)] if not ew_by_day.empty else ew_by_day
        ew_rets = ew_sub.dropna().to_numpy(float)
        ns_ew = _nav_stats(dr_ew[mw], c3_ep)
        ts_ew = _vec_stats(ew_rets)
        matched_raw = raw_day_mean.reindex(ew_sub.index).dropna()
        matched_raw_m = float(matched_raw.mean() * 100.0) if len(matched_raw) else None
        all_raw_sub = raw_day_mean[(raw_day_mean.index >= lo) & (raw_day_mean.index <= hi)]
        all_raw_m = float(all_raw_sub.mean() * 100.0) if len(all_raw_sub) else None
        sel_ew = round(ts_ew["mean_pct"] - matched_raw_m, 2) if (ts_ew["mean_pct"] is not None and matched_raw_m is not None) else None

        out["slot"][ep_name] = {
            **ts_slot, **ns_slot,
            "matched_raw_pct": round(s_raw_m, 2) if s_raw_m is not None else None,
            "sel_alpha_pp": sel_slot,
        }
        out["daily_ew"][ep_name] = {
            **ts_ew, **ns_ew,
            "n_signals": int(len(pool_df[(pool_df["dt"] >= lo) & (pool_df["dt"] <= hi)])) if not pool_df.empty else 0,
            "matched_raw_pct": round(matched_raw_m, 2) if matched_raw_m is not None else None,
            "all_raw_pct": round(all_raw_m, 2) if all_raw_m is not None else None,
            "sel_alpha_pp": sel_ew,
        }
    return out


def compute_cscv_pbo_is(
    df_is: pd.DataFrame,
    cal_is: list[str],
    candidate_masks: list[tuple[str, np.ndarray]],
    ret_col: str = "ret_030",
    n_groups: int = 8,
) -> dict[str, Any]:
    """Purged & 5d-embargoed CSCV PBO strictly inside <=2024-12-31."""
    d2i = {d: i for i, d in enumerate(cal_is)}
    b_idx = np.array([d2i.get(str(d)[:10], 0) for d in df_is["dt"]], dtype=int)
    e_idx = np.array([d2i.get(str(d)[:10], b_idx[k] + 2) for k, d in enumerate(df_is["exit_date"])], dtype=int)
    e_idx = np.maximum(e_idx, b_idx + 1)
    rt = df_is[ret_col].to_numpy(float)

    uniq_b = np.sort(np.unique(b_idx))
    groups = np.array_split(uniq_b, n_groups)
    g_bounds = [(int(g[0]), int(g[-1])) for g in groups if len(g) > 0]
    ng = len(g_bounds)

    def _sharpe(r_arr: np.ndarray) -> float:
        if len(r_arr) < 5:
            return -999.0
        sd = float(np.std(r_arr, ddof=1))
        return float(np.mean(r_arr) / sd * math.sqrt(len(r_arr))) if sd > 1e-9 else 0.0

    ranks = []
    for test_gs in itertools.combinations(range(ng), ng // 2):
        val_m = np.zeros(len(df_is), dtype=bool)
        excl_m = np.zeros(len(df_is), dtype=bool)
        for gi in test_gs:
            lo, hi = g_bounds[gi]
            val_m |= (b_idx >= lo) & (b_idx <= hi)
            excl_m |= ((b_idx <= hi) & (e_idx >= lo)) | ((b_idx > hi) & (b_idx <= hi + 5))
        trn_m = ~excl_m
        if trn_m.sum() < 15 or val_m.sum() < 15:
            continue
        is_sh = [_sharpe(rt[trn_m & m]) for _, m in candidate_masks]
        oos_sh = [_sharpe(rt[val_m & m]) for _, m in candidate_masks]
        best_is = int(np.argmax(is_sh))
        order_oos = np.argsort(oos_sh)[::-1].tolist()
        rk_frac = order_oos.index(best_is) / max(1, len(candidate_masks) - 1)
        ranks.append(rk_frac)
    pbo = float(np.mean(np.array(ranks) > 0.5)) if ranks else 1.0
    return {"n_splits": len(ranks), "n_configs": len(candidate_masks), "pbo": round(pbo, 4)}


def fast_stock_6horizons_030(dc: dict[str, Any], b0_indices: list[int], fee: float = 0.0030) -> dict[str, np.ndarray]:
    """Fast per-stock return vector across all 6 exit modes (zero MTM dicts) for raw benchmark."""
    n = len(dc["dates"])
    ao, ac, op, cl, adjf = dc["ao"], dc["ac"], dc["open"], dc["close"], dc["adjf"]
    ma5, izt, idt, iyd = dc["ma5"], dc["is_zt"], dc["is_dt_exact"], dc["is_yizi_dt"]
    m_len = len(b0_indices)
    out = {hm: np.empty(m_len, dtype=np.float64) for hm in ("t1_close", "simple2", "t3_close", "t5_close", "ma5_trail", "peak20_dd9_ma5")}

    def _sell_ret(b0: int, k: int, buy_a: float) -> float:
        if bool(iyd[k]) and k + 1 < n:
            kd = k
            while kd < n - 1 and bool(iyd[kd]):
                kd += 1
            return (float(op[kd]) * float(adjf[kd]) / buy_a) * (1.0 - fee) - 1.0
        if bool(idt[k]) and k + 1 < n:
            kd = k + 1
            while kd < n - 1 and bool(iyd[kd]):
                kd += 1
            px = float(op[kd]) if kd > k else float(cl[kd])
            return (px * float(adjf[kd]) / buy_a) * (1.0 - fee) - 1.0
        return (float(ac[k]) / buy_a) * (1.0 - fee) - 1.0

    for j, b0 in enumerate(b0_indices):
        buy_a = float(ao[b0])
        if b0 + 1 >= n:
            r0 = _sell_ret(b0, b0, buy_a)
            for hm in out:
                out[hm][j] = r0
            continue
        k1 = min(b0 + 1, n - 1)
        r_t1 = _sell_ret(b0, k1, buy_a)
        out["t1_close"][j] = r_t1
        out["t3_close"][j] = _sell_ret(b0, min(b0 + 3, n - 1), buy_a)
        out["t5_close"][j] = _sell_ret(b0, min(b0 + 5, n - 1), buy_a)
        if bool(izt[b0]):
            k = b0 + 1
            while k < n - 1 and (k - b0) < 10 and bool(izt[k]) and not bool(iyd[k]):
                k += 1
            out["simple2"][j] = _sell_ret(b0, k, buy_a)
        else:
            out["simple2"][j] = r_t1
        pk = max(buy_a, float(ac[b0]))
        ex_m5 = ex_pk = min(n - 1, b0 + 10)
        got_m5 = got_pk = False
        for k in range(b0 + 1, min(n, b0 + 11)):
            if bool(iyd[k]) and k + 1 < n:
                if not got_m5: ex_m5 = k; got_m5 = True
                if not got_pk: ex_pk = k; got_pk = True
                break
            ak = float(ac[k])
            if ak > pk: pk = ak
            if bool(izt[k]):
                continue
            m5k = float(ma5[k])
            bm5 = np.isfinite(m5k) and (ak < m5k)
            if (not got_m5) and bm5:
                ex_m5 = k; got_m5 = True
            if (not got_pk) and (bm5 or (pk / buy_a - 1.0 >= 0.20 and 1.0 - ak / pk >= 0.09)):
                ex_pk = k; got_pk = True
            if got_m5 and got_pk:
                break
        out["ma5_trail"][j] = _sell_ret(b0, ex_m5, buy_a)
        out["peak20_dd9_ma5"][j] = _sell_ret(b0, ex_pk, buy_a)
    return out

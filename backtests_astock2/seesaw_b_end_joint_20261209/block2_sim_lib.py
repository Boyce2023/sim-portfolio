"""Block 2 portfolio & event-study metrics engine (Daily-EW, Single-Slot, D15 slicing, Trunc)."""
from __future__ import annotations

from typing import Any, Callable
import numpy as np
import pandas as pd


def compute_d15_curve(
    dates: np.ndarray, pret: np.ndarray, held: np.ndarray, c300: np.ndarray,
    trades: pd.DataFrame, lo: str, hi: str,
) -> dict[str, Any]:
    m = (dates >= lo) & (dates <= hi) & (~((dates >= "2024-09-24") & (dates <= "2024-10-10")))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return {"mult": 1.0, "mdd": 0.0, "cal": 0.0, "n": 0, "wr": 0.0, "pnlr": 0.0, "ex300": 0.0, "ex3_tr": 1.0, "util": 0.0}
    dr = pret[idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    yrs = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / yrs) - 1.0) * 100.0 if mult > 0 else -100.0
    cal = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)

    i0 = max(0, int(idx[0]) - 1)
    cm = float(c300[idx[-1]] / max(c300[i0], 1e-9)) if len(c300) else 1.0
    ex300 = ((mult - 1.0) - (cm - 1.0)) * 100.0

    if not trades.empty:
        ed = trades["entry_date"].astype(str)
        mt = (ed >= lo) & (ed <= hi) & (~((ed >= "2024-09-24") & (ed <= "2024-10-10")))
        sub = trades.loc[mt]
    else:
        sub = trades
    n = int(len(sub))
    if n > 0:
        r = sub["ret"].to_numpy(np.float64)
        wr = float((r > 0).mean() * 100.0)
        pos, neg = r[r > 0], r[r < 0]
        pnlr = float(np.mean(pos) / abs(np.mean(neg))) if (len(pos) and len(neg)) else (9.99 if len(pos) else 0.0)
        sr = np.sort(1.0 + r)
        ex3_tr = float(np.prod(sr[:-3])) if n > 3 else 1.0
    else:
        wr, pnlr, ex3_tr = 0.0, 0.0, 1.0
    return {
        "mult": round(mult, 3), "ex3_tr": round(ex3_tr, 3),
        "mdd": round(mdd, 2), "cal": round(cal, 2), "n": n,
        "wr": round(wr, 1), "pnlr": round(pnlr, 2), "ex300": round(ex300, 1),
        "util": round(float(np.mean(held[idx]) * 100.0), 1),
    }


def eval_signal_asset_portfolio(
    dates: np.ndarray, c300: np.ndarray, sig_mask: np.ndarray,
    ev_fn: Callable[[int, int, float], tuple[float, np.ndarray, int, bool] | None],
    hold_days: int, end_ti: int, rt_bps: float,
) -> dict[str, Any]:
    """Run BOTH Daily-EW (with ex3 Daily-EW) AND Single-Slot Rotation (cooldown=1)."""
    T = end_ti + 1
    dates_w = dates[:T]
    c300_w = c300[:T]

    # 1. All triggered events (excluding 924 window for clean D15 eval)
    ev_records = []
    day_rets_all: list[list[tuple[int, float]]] = [[] for _ in range(T)]
    for t in range(T - 1):
        if not sig_mask[t]:
            continue
        if "2024-09-24" <= str(dates_w[t]) <= "2024-10-10" or "2024-09-24" <= str(dates_w[t + 1]) <= "2024-10-10":
            continue
        res = ev_fn(t, hold_days, rt_bps)
        if res is None:
            continue
        ret_tot, d_ret, ex_ti, open_eod = res
        idx_ev = len(ev_records)
        ev_records.append({
            "ev_id": idx_ev, "sig_ti": t, "ent_ti": t + 1, "ex_ti": ex_ti,
            "signal_date": str(dates_w[t]), "entry_date": str(dates_w[t + 1]),
            "exit_date": str(dates_w[ex_ti]), "ret": ret_tot, "ret_pct": round(ret_tot * 100.0, 2),
            "open_eod": bool(open_eod), "d_ret": d_ret,
        })
        for off, rv in enumerate(d_ret):
            day_rets_all[t + 1 + off].append((idx_ev, float(rv)))

    tr_all = pd.DataFrame([{k: v for k, v in r.items() if k != "d_ret"} for r in ev_records])
    pret_ew = np.array([float(np.mean([v for _, v in lst])) if lst else 0.0 for lst in day_rets_all], dtype=np.float64)
    held_ew = np.array([1.0 if lst else 0.0 for lst in day_rets_all], dtype=np.float64)

    # Daily-EW ex3: drop top 3 trades per period? Compute global top3 dropped for FULL/DEV/3Y/OOS
    def _ew_ex3(lo: str, hi: str) -> float:
        if tr_all.empty:
            return 1.0
        ed = tr_all["entry_date"].astype(str)
        sub = tr_all[(ed >= lo) & (ed <= hi)]
        if len(sub) <= 3:
            return 1.0
        drop_ids = set(sub.nlargest(3, "ret")["ev_id"].tolist())
        m = (dates_w >= lo) & (dates_w <= hi) & (~((dates_w >= "2024-09-24") & (dates_w <= "2024-10-10")))
        idx = np.flatnonzero(m)
        dr = np.array([
            float(np.mean([v for eid, v in day_rets_all[d] if eid not in drop_ids]))
            if any(eid not in drop_ids for eid, _ in day_rets_all[d]) else 0.0
            for d in idx
        ], dtype=np.float64)
        return round(float(np.prod(1.0 + dr)), 3)

    # 2. Single-Slot Rotation (cooldown=1 matching L4.7)
    pret_ss = np.zeros(T, dtype=np.float64)
    held_ss = np.zeros(T, dtype=np.float64)
    ss_trades = []
    ev_by_sig = {r["sig_ti"]: r for r in ev_records}
    t = 0
    last_exit = -999
    while t < T - 1:
        if (t + 1 - last_exit >= 1) and (t in ev_by_sig):
            r = ev_by_sig[t]
            d_ret = r["d_ret"]
            ent_ti, ex_ti = r["ent_ti"], r["ex_ti"]
            for off, rv in enumerate(d_ret):
                pret_ss[ent_ti + off] = float(rv)
                held_ss[ent_ti + off] = 1.0
            ss_trades.append({k: v for k, v in r.items() if k != "d_ret"})
            last_exit = ex_ti
            t = ex_ti
            continue
        t += 1
    tr_ss = pd.DataFrame(ss_trades)

    return {
        "pret_ew": pret_ew, "held_ew": held_ew, "tr_all": tr_all, "ew_ex3_fn": _ew_ex3,
        "pret_ss": pret_ss, "held_ss": held_ss, "tr_ss": tr_ss,
        "dates": dates_w, "c300": c300_w,
    }

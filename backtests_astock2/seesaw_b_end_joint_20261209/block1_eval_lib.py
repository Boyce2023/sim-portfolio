"""Block 1 evaluation helpers: Single-Slot D15 slicing + Unconfounded Daily-EW Top1 & Paired-Top1."""
from __future__ import annotations

from typing import Any, Callable
import numpy as np
import pandas as pd

import pol_t2_common as p2c
from l43_sim_engine import _eval_exit_l43


def eval_daily_ew_top1(
    ctx: dict[str, Any], qd: dict[int, list[dict[str, Any]]],
    start_date: str, end_date: str, rt_bps: float = 30.0, thr: float = 95.0,
    veto_fn: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Unconfounded Daily Equal-Weight Top1 portfolio & signal-level trades."""
    b = ctx["b"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = p2c.calc_fee_rates(rt_bps)

    day_rets: list[list[float]] = [[] for _ in range(T_w)]
    trades: list[dict[str, Any]] = []
    top1_by_sig_date: dict[str, dict[str, Any]] = {}

    for t in range(i0, i1):
        if "2024-09-24" <= str(dates[t]) <= "2024-10-10":
            continue
        pick = None
        for cand in qd.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < float(thr):
                continue
            if "2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10":
                continue
            if cand["gap_pct"] > 4.5 or cand["gap_pct"] < -2.0:
                continue
            if veto_fn is not None and veto_fn(cand):
                pick = None
            else:
                pick = cand
            break
        if pick is None:
            continue

        m = int(pick["m"])
        px_in = float(pick["p_in"])
        pos = {"m": m, "ent_t": t, "px_in": px_in, "last_ac": px_in, "peak_close": 0.0, "b2_ext": False, "H_base": int(pick["hold_days"])}
        pending, rsn, ex_t, ex_px = False, "", i1, px_in
        prev_eq = 1.0
        for d in range(t, i1 + 1):
            wt = d - i0
            if pending and px["ht"][d, m] and px["sellable_open"][d, m] and np.isfinite(px["ao"][d, m]) and px["ao"][d, m] > 0:
                ex_px = float(px["ao"][d, m])
                end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
                day_rets[wt].append(end_eq / prev_eq - 1.0)
                ex_t = d
                break
            ht_d = bool(px["ht"][d, m])
            cur_ac = float(px["ac_ff"][d, m]) if (ht_d and np.isfinite(px["ac_ff"][d, m]) and px["ac_ff"][d, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            end_eq = cur_ac / (px_in * (1.0 + c_buy))
            day_rets[wt].append(end_eq / prev_eq - 1.0)
            prev_eq = end_eq
            if d == i1:
                ex_px = cur_ac
                end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
                day_rets[wt][-1] = (1.0 + day_rets[wt][-1]) * (end_fin / prev_eq) - 1.0
                rsn = rsn or "HOLDING_OPEN_EOD"
                ex_t = i1
                break
            if not pending:
                trig, rsn_t = _eval_exit_l43(pos, d, px, ma5, ctx43, max_sc, p2c.E0_EXIT)
                if trig:
                    pending, rsn = True, rsn_t
        net_r = float((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0)
        rec = {
            "strat": pick["branch"], "code": str(pick["code"]), "name": pick["name"],
            "signal_date": str(dates[pick["sig_t"]]), "entry_date": str(dates[t]),
            "exit_date": str(dates[ex_t]), "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "score": float(pick["score"]), "exit_reason": rsn,
        }
        trades.append(rec)
        top1_by_sig_date[rec["signal_date"]] = rec

    pret = np.array([float(np.mean(r)) if r else 0.0 for r in day_rets], dtype=np.float64)
    held = np.array([1.0 if r else 0.0 for r in day_rets], dtype=np.float64)
    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held,
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1],
        "top1_map": top1_by_sig_date,
    }


def extract_period_row(res30: dict, res120: dict, lo: str, hi: str, prefix: str) -> dict[str, Any]:
    m30 = p2c.slice_d15_metrics(res30, lo, hi, True)
    m120 = p2c.slice_d15_metrics(res120, lo, hi, True)
    return {
        f"{prefix}_30x": round(m30["mult"], 2),
        f"{prefix}_120x": round(m120["mult"], 2),
        f"{prefix}_ex3x": round(m30["ex3_mult"], 2),
        f"{prefix}_mdd": round(m30["mdd_pct"], 2),
        f"{prefix}_cal": round(m30["calmar"], 2),
        f"{prefix}_n": int(m30["n"]),
        f"{prefix}_wr": round(m30["wr_pct"], 1),
        f"{prefix}_pnlr": round(m30["pnl_ratio"], 2),
        f"{prefix}_ex300": round(m30["csi300_excess_pct"], 1),
    }


def paired_top1_summary(base_map: dict[str, dict], new_map: dict[str, dict], lo: str, hi: str) -> dict[str, Any]:
    diffs = []
    for sd in sorted(set(base_map) | set(new_map)):
        if not (lo <= sd <= hi) or ("2024-09-24" <= sd <= "2024-10-10"):
            continue
        rb = base_map[sd]["ret"] if sd in base_map else 0.0
        rn = new_map[sd]["ret"] if sd in new_map else 0.0
        cb = base_map[sd]["code"] if sd in base_map else "CASH"
        cn = new_map[sd]["code"] if sd in new_map else "CASH"
        if cb != cn or abs(rb - rn) > 1e-6:
            diffs.append((sd, rn - rb))
    n_chg = len(diffs)
    if n_chg == 0:
        return {"n_chg": 0, "better": 0, "worse": 0, "d_mean_pp": 0.0, "d_ex1_pp": 0.0}
    arr = np.array([x[1] for x in diffs], dtype=np.float64)
    ex1 = float(np.mean(np.sort(arr)[:-1])) if n_chg > 1 else 0.0
    return {
        "n_chg": n_chg,
        "better": int((arr > 0).sum()),
        "worse": int((arr < 0).sum()),
        "d_mean_pp": round(float(np.mean(arr) * 100.0), 2),
        "d_ex1_pp": round(ex1 * 100.0, 2),
    }

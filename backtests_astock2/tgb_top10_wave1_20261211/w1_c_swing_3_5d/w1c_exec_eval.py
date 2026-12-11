#!/opt/homebrew/bin/python3.13
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from typing import Any
import numpy as np
import pandas as pd

CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"


def calc_fee_rates(rt_bps: float = 30.0) -> tuple[float, float]:
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def trace_swing_trade(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int,
    exit_mode: str, cut_thr: float = -0.01, c_buy: float = 0.00125, c_sell: float = 0.00175,
) -> tuple[int, np.ndarray, float, str]:
    """Causal daily MTM return trace for D1/D2/D3/D5 or ASYM_D3/ASYM_D5 exits with limit-down deferral."""
    ht, ao, ac_ff, pac = px["ht"], px["ao"], px["ac_ff"], px["pac"]
    is_dt, sell_o = px["is_dt"], px["sellable_open"]
    px_in = float(ao[ent_t, m])
    base_hold = {"D1": 1, "D2": 2, "D3": 3, "D5": 5, "ASYM_D3": 3, "ASYM_D5": 5}[exit_mode]
    tgt_t = min(ent_t + base_hold, i1_cut)
    use_asym = exit_mode.startswith("ASYM_")

    last_ac, prev_eq = px_in, 1.0
    d_list: list[float] = []
    defer_open = False
    ex_t, ex_px, reason = i1_cut, px_in, "EOD"

    for d in range(ent_t, i1_cut + 1):
        if defer_open and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t, reason = d, "DEFER_OPEN"
            break
        if use_asym and (d == ent_t + 1) and ht[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0 and np.isfinite(pac[d, m]) and pac[d, m] > 0:
            n1_op = float(ao[d, m]) / float(pac[d, m]) - 1.0
            if n1_op < cut_thr:
                if sell_o[d, m]:
                    ex_px = float(ao[d, m])
                    end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
                    d_list.append(end_eq / prev_eq - 1.0)
                    ex_t, reason = d, "ASYM_N1_CUT"
                    break
                defer_open = True

        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + c_buy))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq

        if d == i1_cut:
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t, reason = i1_cut, "END_CUT"
            break
        if defer_open:
            continue
        if d >= tgt_t:
            if ht[d, m] and (not is_dt[d, m]) and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0:
                ex_px = cur_ac
                end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
                d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
                ex_t, reason = d, ("TGT_CLOSE" if d == tgt_t else "DEFER_CLOSE")
                break
            defer_open = True

    net_r = float((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r, reason


def build_pool_by_ent(
    df: pd.DataFrame, mask: np.ndarray, score_vec: np.ndarray, tie_vec: np.ndarray,
    i1_cut: int, thr: float = -1e8,
) -> dict[int, list[int]]:
    """Group buyable signal rows by entry date index ent_ti, sorted descending by score then tie (NO code6 tie-break priority)."""
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = sig_ti + 1
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    sc = np.asarray(score_vec, dtype=np.float64)
    tie = np.nan_to_num(np.asarray(tie_vec, dtype=np.float64), nan=0.0)
    m = np.asarray(mask, dtype=bool) & buy_ok & (ent_ti < i1_cut) & np.isfinite(sc) & (sc >= thr)
    idxs = np.flatnonzero(m)
    if not len(idxs):
        return {}
    c6 = df["code6"].astype(str).to_numpy()
    order = np.lexsort((c6[idxs], -tie[idxs], -sc[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]
    et_s = ent_ti[idxs_s]
    splits = np.flatnonzero(np.diff(et_s)) + 1
    starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [len(idxs_s)]])
    return {int(et_s[s]): idxs_s[s:e].tolist() for s, e in zip(starts, ends)}


def slice_metrics(
    dates: np.ndarray, daily_ret: np.ndarray, held: np.ndarray, c300: np.ndarray,
    trades_df: pd.DataFrame, lo: str, hi: str, excl_924: bool = True,
) -> dict[str, Any]:
    m = (dates >= lo) & (dates <= hi)
    if excl_924:
        m &= ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if not len(idx):
        return {"mult": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0, "wr_pct": 0.0,
                "pnl_ratio": 0.0, "mean_ret_pct": 0.0, "ex300_pct": 0.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "n": 0, "in_mkt_pct": 0.0}
    dr = daily_ret[idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    years = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / years) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)
    in_mkt = float(held[idx].mean() * 100.0)

    if not trades_df.empty:
        ed = trades_df["entry_date"].astype(str)
        sub = trades_df[(ed >= lo) & (ed <= hi)]
        if excl_924:
            sub = sub[~((sub["entry_date"].astype(str) >= CUTOFF_924_LO) & (sub["entry_date"].astype(str) <= CUTOFF_924_HI))]
    else:
        sub = trades_df
    n = int(len(sub))
    if n > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float((rets > 0).mean() * 100.0)
        mean_r = float(rets.mean() * 100.0)
        pos_r, neg_r = rets[rets > 0], rets[rets < 0]
        pnl_r = float(np.mean(pos_r) / abs(np.mean(neg_r))) if (len(pos_r) and len(neg_r)) else (9.99 if len(pos_r) else 0.0)
        ex3 = float(np.prod(np.sort(1.0 + rets)[:-3])) if n > 3 else 1.0
        ex5 = float(np.prod(np.sort(1.0 + rets)[:-5])) if n > 5 else 1.0
    else:
        wr, mean_r, pnl_r, ex3, ex5 = 0.0, 0.0, 0.0, 1.0, 1.0
    i0_c = max(0, int(idx[0]) - 1)
    cm = float(c300[idx[-1]] / max(c300[i0_c], 1e-9)) if len(c300) else 1.0
    ex300 = ((mult - 1.0) - (cm - 1.0)) * 100.0
    return {
        "mult": round(mult, 4), "cagr_pct": round(cagr, 2), "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2), "wr_pct": round(wr, 1), "pnl_ratio": round(pnl_r, 2),
        "mean_ret_pct": round(mean_r, 3), "ex300_pct": round(ex300, 1),
        "ex3_mult": round(ex3, 4), "ex5_mult": round(ex5, 4), "n": n, "in_mkt_pct": round(in_mkt, 1),
    }


def eval_ew_pool(
    px: dict[str, Any], df: pd.DataFrame, pool: dict[int, list[int]],
    exit_mode: str, cut_thr: float, rt_bps: float, i1_cut: int,
    max_per_day: int = 1, excl_924: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Daily equal-weight return series (over top-K picks on each active signal day) and trade list."""
    dates = px["dates"][: i1_cut + 1]
    T_w = len(dates)
    c_buy, c_sell = calc_fee_rates(rt_bps)
    jj = df["j"].to_numpy(np.int32)
    day_r: list[list[float]] = [[] for _ in range(T_w)]
    trades: list[dict[str, Any]] = []

    for et in sorted(pool):
        ds_e = str(dates[et])
        if excl_924 and (CUTOFF_924_LO <= ds_e <= CUTOFF_924_HI):
            continue
        for rid in pool[et][:max_per_day]:
            m = int(jj[rid])
            ex_t, dr, net_r, rsn = trace_swing_trade(px, m, et, i1_cut, exit_mode, cut_thr, c_buy, c_sell)
            for s_i, rv in enumerate(dr):
                if et + s_i < T_w:
                    day_r[et + s_i].append(float(rv))
            trades.append({
                "rid": int(rid), "sig_date": str(df["date"].iat[rid]),
                "entry_date": ds_e, "exit_date": str(dates[min(ex_t, i1_cut)]),
                "days": int(ex_t - et), "code6": str(df["code6"].iat[rid]),
                "name": str(df["name"].iat[rid]), "ret": float(net_r), "reason": rsn,
            })

    p_dr = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    hf = np.array([1.0 if x else 0.0 for x in day_r], dtype=np.float64)
    return p_dr, hf, pd.DataFrame(trades)


def eval_k_slot_swing(
    px: dict[str, Any], df: pd.DataFrame, pool: dict[int, list[int]],
    exit_mode: str, cut_thr: float, rt_bps: float, K: int,
    i0: int, i1_cut: int, excl_924: bool = True, p_drop: float = 0.0, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Causal K-slot rolling compounding portfolio (1/K capital per slot; cash earns 0%)."""
    dates = px["dates"][: i1_cut + 1]
    c_buy, c_sell = calc_fee_rates(rt_bps)
    jj = df["j"].to_numpy(np.int32)
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    rng = np.random.default_rng(seed) if p_drop > 0.0 else None

    T_w = i1_cut - i0 + 1
    slot_dr = np.zeros((K, T_w), dtype=np.float64)
    slot_act = np.zeros((K, T_w), dtype=bool)
    busy = [-1] * K
    held_j = [-1] * K
    trades: list[dict[str, Any]] = []

    for t in range(i0, i1_cut):
        ds_t = str(dates[t])
        if excl_924 and (CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI):
            continue
        free_slots = [k for k in range(K) if t > busy[k]]
        if not free_slots or t not in pool:
            continue
        if rng is not None and rng.random() < p_drop:
            continue
        hj = {held_j[k] for k in range(K) if busy[k] >= t and held_j[k] >= 0}
        chosen_r = next((int(rid) for rid in pool[t] if int(sig_ti[rid]) >= i0 and int(jj[rid]) not in hj), -1)
        if chosen_r < 0:
            continue
        m = int(jj[chosen_r])
        ex_t, dr, net_r, rsn = trace_swing_trade(px, m, t, i1_cut, exit_mode, cut_thr, c_buy, c_sell)
        k0 = free_slots[0]
        dur = min(len(dr), i1_cut - t + 1)
        slot_dr[k0, t - i0 : t - i0 + dur] = dr[:dur]
        slot_act[k0, t - i0 : t - i0 + dur] = True
        busy[k0] = int(ex_t)
        held_j[k0] = m
        trades.append({
            "slot": k0 + 1, "rid": chosen_r, "sig_date": str(df["date"].iat[chosen_r]),
            "entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]),
            "days": int(ex_t - t), "code6": str(df["code6"].iat[chosen_r]),
            "name": str(df["name"].iat[chosen_r]), "ret": float(net_r), "reason": rsn,
        })

    port_dr = np.mean(slot_dr, axis=0)
    port_hf = np.any(slot_act, axis=0).astype(np.float64)
    return port_dr, port_hf, pd.DataFrame(trades)

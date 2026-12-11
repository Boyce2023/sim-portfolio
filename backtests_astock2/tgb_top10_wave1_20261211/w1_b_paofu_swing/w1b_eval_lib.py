#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from typing import Any
import numpy as np
import pandas as pd

from w1b_exec_lib import CUTOFF_924_HI, CUTOFF_924_LO, calc_fee_rates, trace_swing_trade


def slice_metrics(
    dates: np.ndarray, daily_ret: np.ndarray, held: np.ndarray, c300: np.ndarray,
    trades_df: pd.DataFrame, lo: str, hi: str, excl_924: bool = True,
) -> dict[str, Any]:
    """Compute D15 metrics over [lo, hi], optionally excluding 2024-09-24..2024-10-10."""
    m = (dates >= lo) & (dates <= hi)
    if excl_924:
        m = m & (~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI)))
    idx = np.flatnonzero(m)
    if not len(idx):
        return {
            "mult": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0,
            "wr_pct": 0.0, "pnl_ratio": 0.0, "mean_ret_pct": 0.0,
            "c300_pct": 0.0, "ex300_pct": 0.0, "ex3_mult": 1.0, "ex5_mult": 1.0,
            "n": 0, "in_mkt_pct": 0.0,
        }
    dr = daily_ret[idx]
    hf = held[idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    years = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / years) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)

    if not trades_df.empty:
        ed = trades_df["entry_date"].astype(str)
        mt = (ed >= lo) & (ed <= hi)
        if excl_924:
            mt = mt & (~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI)))
        sub = trades_df[mt]
    else:
        sub = trades_df
    n = int(len(sub))
    if n > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float((rets > 0).mean() * 100.0)
        mean_r = float(np.mean(rets) * 100.0)
        pos_r, neg_r = rets[rets > 0], rets[rets < 0]
        pnl_r = float(np.mean(pos_r) / abs(np.mean(neg_r))) if (len(pos_r) and len(neg_r)) else (9.99 if len(pos_r) else 0.0)
        s1p = np.sort(1.0 + rets)
        ex3 = float(np.prod(s1p[:-3])) if n > 3 else 1.0
        ex5 = float(np.prod(s1p[:-5])) if n > 5 else 1.0
    else:
        wr, mean_r, pnl_r, ex3, ex5 = 0.0, 0.0, 0.0, 1.0, 1.0

    i0_c = max(0, int(idx[0]) - 1)
    cm = float(c300[idx[-1]] / max(c300[i0_c], 1e-9)) if len(c300) else 1.0
    c300_pct = (cm - 1.0) * 100.0
    ex300 = ((mult - 1.0) - (cm - 1.0)) * 100.0
    return {
        "mult": round(mult, 4), "cagr_pct": round(cagr, 2), "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2), "wr_pct": round(wr, 1), "pnl_ratio": round(pnl_r, 2),
        "mean_ret_pct": round(mean_r, 3), "c300_pct": round(c300_pct, 1),
        "ex300_pct": round(ex300, 1), "ex3_mult": round(ex3, 4), "ex5_mult": round(ex5, 4),
        "n": n, "in_mkt_pct": round(float((hf > 0).mean() * 100.0), 1),
    }


def build_pool_by_ent(
    df: pd.DataFrame, mask: np.ndarray, score: np.ndarray, tie: np.ndarray, i1_cut: int,
) -> dict[int, list[int]]:
    """Build ordered candidate row indices per entry day ent_ti = sig_ti + 1 (zero code6 tie-break)."""
    ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    m = mask & buy_ok & (ent_ti >= 1) & (ent_ti < i1_cut) & np.isfinite(score) & np.isfinite(tie)
    idxs = np.flatnonzero(m)
    if not len(idxs):
        return {}
    order = np.lexsort((-tie[idxs], -score[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]
    et_s = ent_ti[idxs_s]
    splits = np.flatnonzero(np.diff(et_s)) + 1
    starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [len(idxs_s)]])
    return {int(et_s[s]): idxs_s[s:e].tolist() for s, e in zip(starts, ends)}


def eval_ew_pool(
    px: dict[str, Any], df: pd.DataFrame, pool_by_ent: dict[int, list[int]],
    exit_mode: str, cut_thr: float, rt_bps: float, i1_cut: int,
    max_per_day: int = 999, excl_924: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Evaluate daily equal-weight portfolio across passing picks per entry day."""
    dates = px["dates"][: i1_cut + 1]
    T_w = len(dates)
    c_b, c_s = calc_fee_rates(rt_bps)
    jj = df["j"].to_numpy(np.int32)
    day_r: list[list[float]] = [[] for _ in range(T_w)]
    trades: list[dict[str, Any]] = []

    for et, rids in sorted(pool_by_ent.items()):
        ds_e = str(dates[et])
        if excl_924 and CUTOFF_924_LO <= ds_e <= CUTOFF_924_HI:
            continue
        chosen = rids[:max_per_day]
        cohort_d: list[np.ndarray] = []
        cohort_rets: list[float] = []
        max_len = 0
        for r in chosen:
            m = int(jj[r])
            ex_t, d_rets, net_r, rsn = trace_swing_trade(px, m, et, i1_cut, exit_mode, cut_thr, c_b, c_s)
            cohort_d.append(d_rets)
            cohort_rets.append(net_r)
            max_len = max(max_len, len(d_rets))
            trades.append({
                "entry_date": ds_e, "exit_date": str(dates[min(ex_t, i1_cut)]),
                "code6": str(df["code6"].iat[r]), "name": str(df["name"].iat[r]),
                "ret": float(net_r), "days": int(ex_t - et), "reason": rsn,
            })
        # Equal weight within entry day cohort, then equal weight across active entry days
        for s_i in range(max_len):
            if et + s_i >= T_w:
                break
            vals = [dr[s_i] for dr in cohort_d if s_i < len(dr)]
            if vals:
                day_r[et + s_i].append(float(np.mean(vals)))

    p_dr = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    hf = np.array([1.0 if x else 0.0 for x in day_r], dtype=np.float64)
    return p_dr, hf, pd.DataFrame(trades)


def eval_k_slot_swing(
    px: dict[str, Any], df: pd.DataFrame, pool_by_ent: dict[int, list[int]],
    exit_mode: str, cut_thr: float, rt_bps: float, K: int, i0: int, i1_cut: int,
    excl_924: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Causal K-slot rolling portfolio (1/K capital per slot; cash earns 0%)."""
    dates = px["dates"][: i1_cut + 1]
    c_b, c_s = calc_fee_rates(rt_bps)
    jj = df["j"].to_numpy(np.int32)
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    T_w = i1_cut - i0 + 1
    slot_dr = np.zeros((K, T_w), dtype=np.float64)
    slot_act = np.zeros((K, T_w), dtype=bool)
    busy = [-1] * K
    held_j = [-1] * K
    trades: list[dict[str, Any]] = []

    for t in range(i0, i1_cut):
        ds_t = str(dates[t])
        if excl_924 and CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI:
            continue
        free_s = [k for k in range(K) if t > busy[k]]
        if not free_s or t not in pool_by_ent:
            continue
        hj = {held_j[k] for k in range(K) if busy[k] >= t and held_j[k] >= 0}
        chosen_r = next((rid for rid in pool_by_ent[t] if int(sig_ti[rid]) >= i0 and int(jj[rid]) not in hj), -1)
        if chosen_r < 0:
            continue
        m = int(jj[chosen_r])
        ex_t, d_rets, net_r, rsn = trace_swing_trade(px, m, t, i1_cut, exit_mode, cut_thr, c_b, c_s)
        k0 = free_s[0]
        dur = min(len(d_rets), i1_cut - t + 1)
        slot_dr[k0, t - i0 : t - i0 + dur] = d_rets[:dur]
        slot_act[k0, t - i0 : t - i0 + dur] = True
        busy[k0], held_j[k0] = int(ex_t), m
        trades.append({
            "slot": k0 + 1, "entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]),
            "code6": str(df["code6"].iat[chosen_r]), "name": str(df["name"].iat[chosen_r]),
            "ret": float(net_r), "days": int(ex_t - t), "reason": rsn,
            "ent_t": int(t), "ex_t": int(ex_t), "m": m,
        })

    return np.mean(slot_dr, axis=0), np.any(slot_act, axis=0).astype(np.float64), pd.DataFrame(trades)


def eval_l51_fill_and_yield(
    px: dict[str, Any], df_w1b: pd.DataFrame, pool_w1b: dict[int, list[int]],
    l51_traces_by_ent: dict[int, tuple[int, np.ndarray, float, int, int, str, str]],
    exit_mode: str, cut_thr: float, rt_bps: float, i0: int, i1_cut: int,
    yield_at_0925: bool = True, excl_924: bool = True,
) -> dict[str, Any]:
    """
    Simulate 1-slot L5.1 baseline vs L5.1 + W1_B Empty-Day Fill (with optional unconditional 09:25 yield).
    l51_traces_by_ent[ent_t] = (ex_t, d_rets, net_r, sig_ti, m, code6, name)
    """
    dates = px["dates"]
    c_b, c_s = calc_fee_rates(rt_bps)
    ht, ao, ac_ff, pac, is_dt, sell_o = px["ht"], px["ao"], px["ac_ff"], px["pac"], px["is_dt"], px["sellable_open"]
    jj_arr = df_w1b["j"].to_numpy(np.int32)
    sig_arr = df_w1b["sig_ti"].to_numpy(np.int32)

    # 1. Pure L5.1 1-Slot baseline
    T_w = i1_cut - i0 + 1
    l51_dr = np.zeros(T_w, dtype=np.float64)
    l51_hf = np.zeros(T_w, dtype=np.float64)
    l51_taken: list[int] = []
    t = i0
    while t < i1_cut:
        tr = l51_traces_by_ent.get(t)
        if tr is None or tr[3] < i0:
            t += 1
            continue
        ex_t, d_rets, net_r, sig_t, m_l, c6_l, nm_l = tr
        dur = min(len(d_rets), i1_cut - t + 1)
        l51_dr[t - i0 : t - i0 + dur] = d_rets[:dur]
        l51_hf[t - i0 : t - i0 + dur] = 1.0
        l51_taken.append(t)
        t = ex_t + 1

    # 2. Combined L5.1 + W1_B Fill (causal day-by-day single slot)
    comb_dr = np.zeros(T_w, dtype=np.float64)
    comb_hf = np.zeros(T_w, dtype=np.float64)
    base_hold = {"D1": 1, "D2": 2, "D3": 3, "D5": 5, "ASYM_D3": 3, "ASYM_D5": 5}[exit_mode]
    use_asym = exit_mode.startswith("ASYM_")

    # State for active L51 or W1B position
    owner = "CASH"
    l51_busy_until = -1
    w1b_pos: dict[str, Any] | None = None
    last_exit_t = -1
    l51_comb_entries: list[int] = []
    w1b_trades: list[dict[str, Any]] = []
    n_yields = 0

    for cur_t in range(i0, i1_cut + 1):
        ds_t = str(dates[cur_t])
        is_924 = excl_924 and (CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI)

        # Release finished L5.1 at end of day later, check active L5.1 first
        if owner == "L51":
            if cur_t <= l51_busy_until:
                continue
            owner = "CASH"

        # If holding W1_B (entered at cur_t > ent_t), check morning yield to L5.1 or W1_B exit
        if owner == "W1B" and w1b_pos is not None:
            m = w1b_pos["m"]
            px_in = w1b_pos["px_in"]
            prev_eq = w1b_pos["prev_eq"]
            # Check unconditional next-day 09:25 yield to L5.1
            l51_sig = l51_traces_by_ent.get(cur_t) if (cur_t < i1_cut and not is_924) else None
            if yield_at_0925 and l51_sig is not None and l51_sig[3] >= i0:
                if ht[cur_t, m] and sell_o[cur_t, m] and np.isfinite(ao[cur_t, m]) and ao[cur_t, m] > 0:
                    ex_px = float(ao[cur_t, m])
                    end_eq = (ex_px * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                    r_exit_day = end_eq / prev_eq - 1.0
                    net_w = end_eq - 1.0
                    w1b_trades.append({
                        "entry_date": str(dates[w1b_pos["ent_t"]]), "exit_date": ds_t,
                        "code6": w1b_pos["code6"], "ret": float(net_w), "reason": "YIELD_L51_0925",
                    })
                    n_yields += 1
                    w1b_pos = None
                    # Immediately enter L5.1 at cur_t 09:25 open; combine morning yield return & L5.1 day-0 return
                    ex_t, d_rets, net_r, sig_t, m_l, c6_l, nm_l = l51_sig
                    dur = min(len(d_rets), i1_cut - cur_t + 1)
                    comb_dr[cur_t - i0] = (1.0 + r_exit_day) * (1.0 + d_rets[0]) - 1.0
                    if dur > 1:
                        comb_dr[cur_t - i0 + 1 : cur_t - i0 + dur] = d_rets[1:dur]
                    comb_hf[cur_t - i0 : cur_t - i0 + dur] = 1.0
                    l51_busy_until = ex_t
                    owner = "L51"
                    l51_comb_entries.append(cur_t)
                    continue

            # Otherwise continue W1_B trade lifecycle on cur_t
            exited = False
            if w1b_pos["defer_open"] and ht[cur_t, m] and sell_o[cur_t, m] and np.isfinite(ao[cur_t, m]) and ao[cur_t, m] > 0:
                ex_px = float(ao[cur_t, m])
                end_eq = (ex_px * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                comb_dr[cur_t - i0] = end_eq / prev_eq - 1.0
                comb_hf[cur_t - i0] = 1.0
                w1b_trades.append({"entry_date": str(dates[w1b_pos["ent_t"]]), "exit_date": ds_t, "code6": w1b_pos["code6"], "ret": float(end_eq - 1.0), "reason": "DEFER_OPEN"})
                exited = True
            elif use_asym and (cur_t == w1b_pos["ent_t"] + 1) and ht[cur_t, m] and np.isfinite(ao[cur_t, m]) and np.isfinite(pac[cur_t, m]) and pac[cur_t, m] > 0:
                if (float(ao[cur_t, m]) / float(pac[cur_t, m]) - 1.0) < cut_thr:
                    if sell_o[cur_t, m] and ao[cur_t, m] > 0:
                        ex_px = float(ao[cur_t, m])
                        end_eq = (ex_px * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                        comb_dr[cur_t - i0] = end_eq / prev_eq - 1.0
                        comb_hf[cur_t - i0] = 1.0
                        w1b_trades.append({"entry_date": str(dates[w1b_pos["ent_t"]]), "exit_date": ds_t, "code6": w1b_pos["code6"], "ret": float(end_eq - 1.0), "reason": "ASYM_N1_CUT"})
                        exited = True
                    else:
                        w1b_pos["defer_open"] = True

            if exited:
                w1b_pos = None
                owner = "CASH"
                last_exit_t = cur_t
                continue

            cur_ac = float(ac_ff[cur_t, m]) if (ht[cur_t, m] and np.isfinite(ac_ff[cur_t, m]) and ac_ff[cur_t, m] > 0) else w1b_pos["last_ac"]
            w1b_pos["last_ac"] = cur_ac
            end_eq = cur_ac / (px_in * (1.0 + c_b))
            day_r_c = end_eq / prev_eq - 1.0
            w1b_pos["prev_eq"] = end_eq
            comb_hf[cur_t - i0] = 1.0
            if cur_t == i1_cut:
                end_fin = (cur_ac * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                comb_dr[cur_t - i0] = (1.0 + day_r_c) * (end_fin / end_eq) - 1.0
                w1b_trades.append({"entry_date": str(dates[w1b_pos["ent_t"]]), "exit_date": ds_t, "code6": w1b_pos["code6"], "ret": float(end_fin - 1.0), "reason": "END_CUT"})
                w1b_pos, owner, last_exit_t = None, "CASH", cur_t
            elif (not w1b_pos["defer_open"]) and (cur_t >= w1b_pos["tgt_t"]):
                if ht[cur_t, m] and (not is_dt[cur_t, m]) and np.isfinite(ac_ff[cur_t, m]) and ac_ff[cur_t, m] > 0:
                    end_fin = (cur_ac * (1.0 - c_s)) / (px_in * (1.0 + c_b))
                    comb_dr[cur_t - i0] = (1.0 + day_r_c) * (end_fin / end_eq) - 1.0
                    w1b_trades.append({"entry_date": str(dates[w1b_pos["ent_t"]]), "exit_date": ds_t, "code6": w1b_pos["code6"], "ret": float(end_fin - 1.0), "reason": "TGT_CLOSE"})
                    w1b_pos, owner, last_exit_t = None, "CASH", cur_t
                else:
                    comb_dr[cur_t - i0] = day_r_c
                    w1b_pos["defer_open"] = True
            else:
                comb_dr[cur_t - i0] = day_r_c
            continue

        # Currently CASH on cur_t morning: check L5.1 first (strictly priority, > last_exit_t)
        if cur_t >= i1_cut or is_924 or cur_t <= last_exit_t:
            continue
        l51_sig = l51_traces_by_ent.get(cur_t)
        if l51_sig is not None and l51_sig[3] >= i0:
            ex_t, d_rets, net_r, sig_t, m_l, c6_l, nm_l = l51_sig
            dur = min(len(d_rets), i1_cut - cur_t + 1)
            comb_dr[cur_t - i0 : cur_t - i0 + dur] = d_rets[:dur]
            comb_hf[cur_t - i0 : cur_t - i0 + dur] = 1.0
            l51_busy_until = ex_t
            owner = "L51"
            l51_comb_entries.append(cur_t)
            continue

        # Otherwise try W1_B filler at cur_t 09:25 open
        cands = pool_w1b.get(cur_t, [])
        ch = next((rid for rid in cands if int(sig_arr[rid]) >= i0), -1)
        if ch >= 0:
            m = int(jj_arr[ch])
            px_in = float(ao[cur_t, m])
            cur_ac = float(ac_ff[cur_t, m]) if (ht[cur_t, m] and np.isfinite(ac_ff[cur_t, m]) and ac_ff[cur_t, m] > 0) else px_in
            end_eq = cur_ac / (px_in * (1.0 + c_b))
            comb_dr[cur_t - i0] = end_eq - 1.0
            comb_hf[cur_t - i0] = 1.0
            w1b_pos = {
                "m": m, "ent_t": cur_t, "tgt_t": min(cur_t + base_hold, i1_cut),
                "px_in": px_in, "last_ac": cur_ac, "prev_eq": end_eq,
                "defer_open": False, "code6": str(df_w1b["code6"].iat[ch]),
            }
            owner = "W1B"

    n_disp = len(set(l51_taken) - set(l51_comb_entries))
    return {
        "l51_dr": l51_dr, "l51_hf": l51_hf,
        "comb_dr": comb_dr, "comb_hf": comb_hf,
        "l51_taken_n": len(l51_taken), "l51_comb_n": len(l51_comb_entries),
        "n_l51_displaced": n_disp, "n_yields": n_yields,
        "w1b_fill_trades": pd.DataFrame(w1b_trades),
    }

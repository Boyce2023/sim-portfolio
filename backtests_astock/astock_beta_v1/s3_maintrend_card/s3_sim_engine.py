#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Simulation, environment gate, discrete scorecard evaluation, and benchmark module for S3 MainTrend Card."""
from __future__ import annotations

import numpy as np
import pandas as pd


def cost_pair(rt_bps: float) -> tuple[float, float]:
    bi = int(round(rt_bps))
    if bi == 30:
        return 0.00125, 0.00175
    if bi == 80:
        return 0.00375, 0.00425
    return (rt_bps - 5.0) / 20000.0, (rt_bps + 5.0) / 20000.0


def calc_trade_ret(entry_px: float, exit_px: float, rt_bps: float = 30.0) -> float:
    if entry_px <= 0 or not np.isfinite(entry_px) or not np.isfinite(exit_px):
        return 0.0
    bc, sc = cost_pair(rt_bps)
    return float((exit_px * (1.0 - sc)) / (entry_px * (1.0 + bc)) - 1.0)


def compute_environment_gate(
    b: dict,
    require_sw1: bool = True,
    sw1_share_min: float = 0.05,
    sw2_share_min: float = 0.015,
    sw2_nliq_min: int = 8,
    min_streak_top1: int = 5,
    lookback_win: int = 10,
    min_days_in_win: int = 6,
    require_r60_top1: bool = True,
    r60_top_k: int = 2,
    min_sw2_r20: float = 0.03,
    min_sw2_pab20: float = 0.55,
    min_all_ab60: float = 0.35,
    min_all_ab20: float = 0.35,
    require_idx_ma60: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute causal Mainline Dominance + Non-Bear Breadth environment gate."""
    dates = b["dates"]
    T = len(dates)
    K1 = len(b["sw1_list"])
    K2 = len(b["sw2_list"])
    parent_sw1 = b["sw2_parent_sw1"]

    sw1_amt_sh = b["sw1_amt_sh"]
    sw2_amt_sh = b["sw2_amt_sh"]
    sw2_n_liq = b["sw2_n_liq"]
    sw2_r20 = b["sw2_r20"]
    sw2_r60 = b["sw2_r60"]
    sw2_pab20 = b["sw2_pab20"]
    all_ab20 = b["all_ab20"]
    all_ab60 = b["all_ab60"]

    c3_c = b["bench_df"]["csi300_close"].to_numpy(np.float64)
    c3_ma60 = pd.Series(c3_c).rolling(60, min_periods=40).mean().to_numpy()
    cx_c = b["bench_df"]["chinext_close"].to_numpy(np.float64)
    cx_ma60 = pd.Series(cx_c).rolling(60, min_periods=40).mean().to_numpy()

    top1_r20_k2 = np.full(T, -1, dtype=np.int16)
    top1_r60_k2 = np.full(T, -1, dtype=np.int16)
    rk60_of_top1_r20 = np.full(T, 999, dtype=np.int16)
    lead_gap_r20 = np.zeros(T, dtype=np.float32)

    for t in range(T):
        sw1_ok = sw1_amt_sh[t] >= sw1_share_min
        cap_ok = (sw2_amt_sh[t] >= sw2_share_min) & (sw2_n_liq[t] >= sw2_nliq_min) & np.isfinite(sw2_r20[t]) & np.isfinite(sw2_r60[t])
        if require_sw1:
            for k2 in np.flatnonzero(cap_ok):
                p1 = parent_sw1.get(int(k2), -1)
                if p1 < 0 or not sw1_ok[p1]:
                    cap_ok[k2] = False
        ks = np.flatnonzero(cap_ok)
        if len(ks) == 0:
            continue
        ord20 = ks[np.argsort(-sw2_r20[t, ks], kind="mergesort")]
        ord60 = ks[np.argsort(-sw2_r60[t, ks], kind="mergesort")]
        k_best20 = int(ord20[0])
        top1_r20_k2[t] = k_best20
        top1_r60_k2[t] = int(ord60[0])
        pos60 = np.flatnonzero(ord60 == k_best20)
        rk60_of_top1_r20[t] = int(pos60[0]) + 1 if len(pos60) else 999
        if len(ord20) >= 2:
            lead_gap_r20[t] = float(sw2_r20[t, ord20[0]] - sw2_r20[t, ord20[1]])

    # Streak & persistence of top1_r20_k2
    streak = np.zeros(T, dtype=np.int32)
    win_cnt = np.zeros(T, dtype=np.int32)
    for t in range(T):
        k = int(top1_r20_k2[t])
        if k < 0:
            continue
        streak[t] = (streak[t - 1] + 1) if (t > 0 and top1_r20_k2[t - 1] == k) else 1
        lo = max(0, t - lookback_win + 1)
        win_cnt[t] = int(np.sum(top1_r20_k2[lo : t + 1] == k))

    gate_open = np.zeros(T, dtype=bool)
    target_sw2 = np.full(T, -1, dtype=np.int16)
    for t in range(60, T):
        k = int(top1_r20_k2[t])
        if k < 0:
            continue
        if all_ab60[t] < min_all_ab60 or all_ab20[t] < min_all_ab20:
            continue
        if require_idx_ma60 and not ((c3_c[t] > c3_ma60[t]) or (cx_c[t] > cx_ma60[t])):
            continue
        if require_r60_top1:
            if rk60_of_top1_r20[t] > 1:
                continue
        else:
            if rk60_of_top1_r20[t] > r60_top_k:
                continue
        if streak[t] < min_streak_top1 and win_cnt[t] < min_days_in_win:
            continue
        if not np.isfinite(sw2_r20[t, k]) or sw2_r20[t, k] < min_sw2_r20:
            continue
        if not np.isfinite(sw2_pab20[t, k]) or sw2_pab20[t, k] < min_sw2_pab20:
            continue
        gate_open[t] = True
        target_sw2[t] = k

    diag = {
        "top1_r20_k2": top1_r20_k2,
        "top1_r60_k2": top1_r60_k2,
        "rk60_of_top1_r20": rk60_of_top1_r20,
        "streak": streak,
        "win_cnt": win_cnt,
        "lead_gap_r20": lead_gap_r20,
    }
    return gate_open, target_sw2, diag


def simulate_scorecard(
    b: dict,
    gate_open: np.ndarray,
    target_sw2: np.ndarray,
    score_mat: np.ndarray,
    min_score: int | float,
    start_date: str,
    end_date: str,
    rt_bps: float = 30.0,
    cooldown_days: int = 2,
    use_climax_exit: bool = True,
    climax_gain_min: float = 0.40,
    climax_retail_min: float = 0.85,
    climax_xq_ratio: float = 2.5,
    climax_xq5_min: int = 5,
    climax_xq60_min: int = 12,
    climax_require_stall: bool = False,
    compute_benchmarks: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run strictly causal single-slot 100% backtest with EX3 + optional Climax Circuit Breaker."""
    dates = b["dates"]
    tickers = b["tickers"]
    T, N = b["ac"].shape
    ao, ac, ht = b["ao"], b["ac"], b["ht"]
    ma20, ma20_sl = b["ma20"], b["ma20_slope_5d"]
    unbuy, unsell = b["unbuyable_open"], b["unsellable_open"]
    elig_sig = b["elig_sig"]
    sw2_id = b["sw2_id"]
    sw1_id = b["sw1_id"]
    sw1_list, sw2_list = b["sw1_list"], b["sw2_list"]
    sw2_rlag = b["sw2_retail_lag"]
    xq5, xq60, xq_surge = b["xq5"], b["xq60"], b["xq_surge"]
    amt20_yi = b["amt20_yi"]
    name_map = b["name_map"]

    i_start = int(np.searchsorted(dates, start_date, side="left"))
    i_end = int(np.searchsorted(dates, end_date, side="right")) - 1
    if i_end < i_start:
        return pd.DataFrame(), pd.DataFrame(), {"n_trades": 0}

    bc, sc = cost_pair(rt_bps)
    pos = None
    pending_entry = None
    last_exit_t = -10_000
    trades: list[dict] = []
    tid = 0

    for t in range(i_start, i_end + 1):
        d_str = str(dates[t])
        is_last = (t == i_end)

        # 1. Execute pending exit at day t open
        if pos is not None and ht[t, pos["j"]]:
            j = pos["j"]
            if pos["pending_exit"]:
                if bool(unsell[t, j]):
                    pos["dt_defer"] += 1
                else:
                    ex_px = float(ao[t, j])
                    r_val = calc_trade_ret(pos["entry_px"], ex_px, rt_bps)
                    trades.append({
                        "trade_id": pos["trade_id"],
                        "signal_date": pos["signal_date"],
                        "entry_date": pos["entry_date"],
                        "exit_date": d_str,
                        "entry_t": pos["entry_t"],
                        "exit_t": t,
                        "ticker": pos["ticker"],
                        "name": pos["name"],
                        "sw1": pos["sw1"],
                        "sw2": pos["sw2"],
                        "score": pos["score"],
                        "entry_px": round(pos["entry_px"], 4),
                        "exit_px": round(ex_px, 4),
                        "ret": float(r_val),
                        "hold_days": int(t - pos["entry_t"]),
                        "peak_gain": round(pos["peak_gain"], 4),
                        "min_gain": round(pos["min_gain"], 4),
                        "exit_reason": pos["pending_exit"],
                        "dt_defer": pos["dt_defer"],
                    })
                    pos = None
                    last_exit_t = t

        # 2. Execute pending entry at day t open
        if pos is None and pending_entry is not None:
            j = pending_entry["j"]
            if ht[t, j] and not bool(unbuy[t, j]):
                epx = float(ao[t, j])
                if np.isfinite(epx) and epx > 0:
                    tid += 1
                    s1i = int(sw1_id[t, j])
                    s2i = int(sw2_id[t, j])
                    tk = str(tickers[j])
                    pos = {
                        "trade_id": tid,
                        "j": j,
                        "ticker": tk,
                        "name": name_map.get(tk[:6], tk[:6]),
                        "sw1": sw1_list[s1i] if 0 <= s1i < len(sw1_list) else "UNK",
                        "sw2": sw2_list[s2i] if 0 <= s2i < len(sw2_list) else "UNK",
                        "signal_date": pending_entry["signal_date"],
                        "entry_date": d_str,
                        "entry_t": t,
                        "entry_px": epx,
                        "score": pending_entry["score"],
                        "peak_gain": 0.0,
                        "min_gain": 0.0,
                        "pending_exit": "",
                        "dt_defer": 0,
                    }
            pending_entry = None

        # 3. EOD check for open position
        if pos is not None and not is_last:
            j = pos["j"]
            if ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0:
                ct = float(ac[t, j])
                cur_g = ct / pos["entry_px"] - 1.0
                pos["peak_gain"] = max(pos["peak_gain"], cur_g)
                pos["min_gain"] = min(pos["min_gain"], cur_g)

                if not pos["pending_exit"]:
                    rsn = ""
                    m20_v = float(ma20[t, j])
                    sl_v = float(ma20_sl[t, j])
                    if np.isfinite(m20_v) and np.isfinite(sl_v) and ct < m20_v and sl_v < 0.0:
                        rsn = "EX3_MA20_SLOPENEG"
                    elif use_climax_exit and cur_g >= climax_gain_min:
                        s2i = int(sw2_id[t, j])
                        rlag = float(sw2_rlag[t, s2i]) if (0 <= s2i < sw2_rlag.shape[1] and np.isfinite(sw2_rlag[t, s2i])) else 0.0
                        xqs = float(xq_surge[t, j]) if np.isfinite(xq_surge[t, j]) else 0.0
                        x5 = float(xq5[t, j])
                        x60 = float(xq60[t, j])
                        if (rlag >= climax_retail_min) and (xqs >= climax_xq_ratio) and (x5 >= climax_xq5_min) and (x60 >= climax_xq60_min):
                            if not climax_require_stall or (t > 0 and np.isfinite(ac[t - 1, j]) and ct < float(ac[t - 1, j])):
                                rsn = "CLIMAX_CIRCUIT"
                    if rsn:
                        pos["pending_exit"] = rsn

        # 4. EOD scan if flat
        if pos is None and pending_entry is None and not is_last and (t - last_exit_t) >= cooldown_days:
            if bool(gate_open[t]):
                k2_tgt = int(target_sw2[t])
                m_t = elig_sig[t] & (sw2_id[t] == k2_tgt) & np.isfinite(score_mat[t]) & (score_mat[t] >= min_score)
                js = np.flatnonzero(m_t)
                if len(js) > 0:
                    best_j = max(
                        js.tolist(),
                        key=lambda jj: (
                            round(float(score_mat[t, jj]), 6),
                            round(float(b["r20"][t, jj]) if np.isfinite(b["r20"][t, jj]) else -9.0, 6),
                            round(float(amt20_yi[t, jj]) if np.isfinite(amt20_yi[t, jj]) else 0.0, 4),
                            -int(jj),
                        ),
                    )
                    pending_entry = {
                        "j": int(best_j),
                        "signal_date": d_str,
                        "score": float(score_mat[t, best_j]),
                    }

    # Mark EOD open trade at i_end
    if pos is not None:
        j = pos["j"]
        last_t = i_end
        while last_t > pos["entry_t"] and not (ht[last_t, j] and np.isfinite(ac[last_t, j])):
            last_t -= 1
        ex_px = float(ac[last_t, j])
        r_val = calc_trade_ret(pos["entry_px"], ex_px, rt_bps)
        trades.append({
            "trade_id": pos["trade_id"],
            "signal_date": pos["signal_date"],
            "entry_date": pos["entry_date"],
            "exit_date": str(dates[last_t]),
            "entry_t": pos["entry_t"],
            "exit_t": last_t,
            "ticker": pos["ticker"],
            "name": pos["name"],
            "sw1": pos["sw1"],
            "sw2": pos["sw2"],
            "score": pos["score"],
            "entry_px": round(pos["entry_px"], 4),
            "exit_px": round(ex_px, 4),
            "ret": float(r_val),
            "hold_days": int(last_t - pos["entry_t"]),
            "peak_gain": round(pos["peak_gain"], 4),
            "min_gain": round(pos["min_gain"], 4),
            "exit_reason": "EOD_OPEN",
            "dt_defer": pos["dt_defer"],
        })

    tr_df = pd.DataFrame(trades)
    if compute_benchmarks and not tr_df.empty:
        tr_df = attach_trade_benchmarks(b, tr_df, rt_bps=rt_bps)

    nav_df = build_daily_nav(b, tr_df, i_start, i_end, rt_bps=rt_bps)
    summary = summarize_trades_and_nav(tr_df, nav_df)
    return tr_df, nav_df, summary


def attach_trade_benchmarks(b: dict, tr_df: pd.DataFrame, rt_bps: float = 30.0) -> pd.DataFrame:
    """Attach True Dragon flag (top 5% of contemporaneous buyable pool) & Top1/5/20 gap benchmarks."""
    ao, ac, ht = b["ao"], b["ac"], b["ht"]
    amt20_yi, is_st, dlst, unbuy = b["amt20_yi"], b["is_st"], b["days_listed"], b["unbuyable_open"]
    tickers, name_map = b["tickers"], b["name_map"]
    bc, sc = cost_pair(rt_bps)

    out = tr_df.copy()
    t1_tk, t1_nm, t1_r, t5_med, t20_med, rks, nel, pcts, dragons = [], [], [], [], [], [], [], [], []
    for r in out.itertuples(index=False):
        ie, ix = int(r.entry_t), int(r.exit_t)
        if ie < 1 or ix <= ie:
            t1_tk.append(""); t1_nm.append(""); t1_r.append(np.nan); t5_med.append(np.nan); t20_med.append(np.nan)
            rks.append(np.nan); nel.append(0); pcts.append(np.nan); dragons.append(False)
            continue
        x_arr = ac[ix] if r.exit_reason == "EOD_OPEN" else ao[ix]
        pool = (
            ht[ie] & ht[ix]
            & np.isfinite(ao[ie]) & (ao[ie] > 0)
            & np.isfinite(x_arr) & (x_arr > 0)
            & (~is_st[ie]) & (dlst[ie] >= 120)
            & np.isfinite(amt20_yi[ie - 1]) & (amt20_yi[ie - 1] >= 2.0)
            & (~unbuy[ie])
        )
        js = np.flatnonzero(pool)
        if len(js) == 0:
            t1_tk.append(""); t1_nm.append(""); t1_r.append(np.nan); t5_med.append(np.nan); t20_med.append(np.nan)
            rks.append(np.nan); nel.append(0); pcts.append(np.nan); dragons.append(False)
            continue
        net_pool = (x_arr[js].astype(np.float64) * (1.0 - sc)) / (ao[ie, js].astype(np.float64) * (1.0 + bc)) - 1.0
        ord_i = np.argsort(-net_pool, kind="mergesort")
        s_ret = net_pool[ord_i]
        s_js = js[ord_i]
        top1_code = str(tickers[s_js[0]])
        t1_tk.append(top1_code)
        t1_nm.append(name_map.get(top1_code[:6], top1_code[:6]))
        t1_r.append(round(float(s_ret[0] * 100.0), 2))
        t5_med.append(round(float(np.median(s_ret[:5]) * 100.0), 2))
        t20_med.append(round(float(np.median(s_ret[:20]) * 100.0), 2))
        n_el = int(len(s_js))
        hit = np.flatnonzero(tickers[s_js] == str(r.ticker))
        rk = int(hit[0]) + 1 if len(hit) else int((s_ret > float(r.ret)).sum()) + 1
        pct = round(rk / max(n_el, 1) * 100.0, 2)
        rks.append(rk)
        nel.append(n_el)
        pcts.append(pct)
        dragons.append(bool(pct <= 5.0))

    out["our_ret_pct"] = (out["ret"] * 100.0).round(2)
    out["is_true_dragon"] = dragons
    out["our_top_pct"] = pcts
    out["our_mkt_rank"] = rks
    out["mkt_eligible_n"] = nel
    out["mkt_top1_ticker"] = t1_tk
    out["mkt_top1_name"] = t1_nm
    out["mkt_top1_ret_pct"] = t1_r
    out["mkt_top5_med_ret_pct"] = t5_med
    out["mkt_top20_med_ret_pct"] = t20_med
    out["gap_vs_top1_pp"] = (out["mkt_top1_ret_pct"] - out["our_ret_pct"]).round(2)
    out["gap_vs_top5_med_pp"] = (out["mkt_top5_med_ret_pct"] - out["our_ret_pct"]).round(2)
    out["gap_vs_top20_med_pp"] = (out["mkt_top20_med_ret_pct"] - out["our_ret_pct"]).round(2)
    return out


def build_daily_nav(b: dict, tr_df: pd.DataFrame, i_start: int, i_end: int, rt_bps: float = 30.0) -> pd.DataFrame:
    dates_sub = b["dates"][i_start : i_end + 1]
    n_d = len(dates_sub)
    ao, ac = b["ao"], b["ac"]
    tk_to_j = {str(t): j for j, t in enumerate(b["tickers"])}
    bc, sc = cost_pair(rt_bps)

    bdf = b["bench_df"].iloc[i_start : i_end + 1].reset_index(drop=True)
    c3_o = bdf["csi300_open"].to_numpy(np.float64)
    c3_c = bdf["csi300_close"].to_numpy(np.float64)
    c3_ret = np.zeros(n_d, dtype=np.float64)
    c3_ret[0] = c3_c[0] / max(c3_o[0], 1e-9) - 1.0
    if n_d > 1:
        c3_ret[1:] = c3_c[1:] / np.maximum(c3_c[:-1], 1e-9) - 1.0

    port_ret = np.zeros(n_d, dtype=np.float64)
    alloc_vec = np.zeros(n_d, dtype=np.float64)
    if not tr_df.empty:
        for tr in tr_df.itertuples(index=False):
            j = tk_to_j.get(str(tr.ticker))
            ie = int(tr.entry_t) - i_start
            ix = int(tr.exit_t) - i_start
            if j is None or ie < 0 or ix >= n_d:
                continue
            is_open_eod = (str(tr.exit_reason) == "EOD_OPEN")
            prev_val = float(ao[i_start + ie, j]) * (1.0 + bc)
            if prev_val <= 0 or not np.isfinite(prev_val):
                continue
            for di in range(ie, ix + 1):
                abs_t = i_start + di
                if di == ix and not is_open_eod:
                    px_now = float(ao[abs_t, j]) * (1.0 - sc)
                    if np.isfinite(px_now) and px_now > 0:
                        port_ret[di] += px_now / prev_val - 1.0
                        alloc_vec[di] = 1.0
                    break
                px_c = float(ac[abs_t, j])
                if np.isfinite(px_c) and px_c > 0:
                    if di == ix and is_open_eod:
                        px_c *= (1.0 - sc)
                    port_ret[di] += px_c / prev_val - 1.0
                    alloc_vec[di] = 1.0
                    prev_val = float(ac[abs_t, j])
                else:
                    alloc_vec[di] = 1.0

    return pd.DataFrame({
        "date": dates_sub,
        "port_ret": port_ret,
        "nav": np.cumprod(1.0 + port_ret),
        "alloc": alloc_vec,
        "csi300_ret": c3_ret,
        "csi300_nav": np.cumprod(1.0 + c3_ret),
    })


def summarize_trades_and_nav(tr_df: pd.DataFrame, nav_df: pd.DataFrame) -> dict:
    if nav_df.empty:
        return {"n_trades": 0}
    pr = nav_df["port_ret"].to_numpy(np.float64)
    cr = nav_df["csi300_ret"].to_numpy(np.float64)
    nav_w = np.cumprod(1.0 + pr)
    c_nav_w = np.cumprod(1.0 + cr)
    ret_pct = (float(nav_w[-1]) - 1.0) * 100.0
    c_pct = (float(c_nav_w[-1]) - 1.0) * 100.0
    pk = np.maximum.accumulate(np.concatenate(([1.0], nav_w)))
    mdd = float(np.min(np.concatenate(([1.0], nav_w)) / np.maximum(pk, 1e-12) - 1.0)) * 100.0
    yrs = max(len(pr) / 243.0, 0.15)
    cagr = (float(nav_w[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if nav_w[-1] > 0 else -100.0
    calmar = round(cagr / abs(mdd), 2) if abs(mdd) > 1e-6 else 0.0

    nt = int(len(tr_df))
    if nt == 0:
        return {
            "n_trades": 0, "win_rate_pct": None, "payoff_ratio": None,
            "dragon_hit_pct": None, "ret_pct": round(ret_pct, 2), "cagr_pct": round(cagr, 2),
            "csi300_pct": round(c_pct, 2), "excess_pct": round(ret_pct - c_pct, 2),
            "mdd_pct": round(mdd, 2), "calmar": calmar, "exposure_pct": 0.0,
        }
    ra = tr_df["ret"].to_numpy(np.float64)
    wins, losses = ra[ra > 0], ra[ra <= 0]
    wr = round(float(np.mean(ra > 0) * 100.0), 1)
    payoff = round(float(np.mean(wins) / abs(np.mean(losses))), 2) if (len(wins) and len(losses) and abs(np.mean(losses)) > 1e-9) else (99.0 if len(wins) else 0.0)
    out = {
        "n_trades": nt,
        "win_rate_pct": wr,
        "payoff_ratio": payoff,
        "mean_ret_pct": round(float(np.mean(ra) * 100.0), 2),
        "median_ret_pct": round(float(np.median(ra) * 100.0), 2),
        "ret_pct": round(ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "csi300_pct": round(c_pct, 2),
        "excess_pct": round(ret_pct - c_pct, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": calmar,
        "exposure_pct": round(float(nav_df["alloc"].mean() * 100.0), 1),
    }
    if "is_true_dragon" in tr_df.columns:
        out["dragon_hit_pct"] = round(float(tr_df["is_true_dragon"].mean() * 100.0), 1)
        out["n_dragons"] = int(tr_df["is_true_dragon"].sum())
        out["med_gap_top1_pp"] = round(float(tr_df["gap_vs_top1_pp"].median()), 2)
        out["med_gap_top5_pp"] = round(float(tr_df["gap_vs_top5_med_pp"].median()), 2)
        out["med_gap_top20_pp"] = round(float(tr_df["gap_vs_top20_med_pp"].median()), 2)
        out["mean_gap_top1_pp"] = round(float(tr_df["gap_vs_top1_pp"].mean()), 2)
        out["mean_gap_top5_pp"] = round(float(tr_df["gap_vs_top5_med_pp"].mean()), 2)
        out["mean_gap_top20_pp"] = round(float(tr_df["gap_vs_top20_med_pp"].mean()), 2)
    return out

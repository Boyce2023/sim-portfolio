#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
backtest_engine.py
Strict zero-lookahead D15 daily-MTM portfolio & trade-ledger simulator for Wave 3A.
Supports:
- 1-slot full rotation (primary) & 3-slot equal-weight (control)
- T+1 A-share rule + limit-down/suspension exit deferral + unbuyable T open exclusion
- 6 institutional exit mechanisms:
  1) Fixed Hold (10d / 20d / 40d / 60d)
  2) Trend MA Break (MA10_1d / MA20_1d / MA20_2d / MA30_1d)
  3) Trailing Stop (Trail_10pct / Trail_12pct / Trail_15pct / ATR_3x)
  4) Climax Distribution Exit + MA20 fallback (Climax_MA20)
  5) Hysteresis Strong-Weak Swap + Trend/Trail safety (Hyst_Swap_15, Hyst_Swap_20)
  6) Beta Regime-Off Defense (Regime_Defense: tightens to MA10 or cash on is_beta_on==0)
- Transaction costs: base 15bps one-way (30bps RT) + 25bps one-way (50bps RT) stress test
- Double-scissors extreme trade trimming + CSI300 / CSI1000 / ChiNext net excess across IS/OOS/5Y/15-20/2026.
"""
from __future__ import annotations
import os, gc
import numpy as np
import pandas as pd

from wave3_common import W2B_MMAP, CACHE_DIR

BSE_LAUNCH = "2021-11-15"
CHINEXT_20CM_DATE = "2020-08-24"


def ensure_exec_cache(meta: dict) -> None:
    """Build strict 09:30 open-only buyable_open.npy, sellable_open.npy & adj_c_ff.npy in _cache/ (v2)."""
    out_flag = f"{CACHE_DIR}/exec_v2.flag"
    out_sell = f"{CACHE_DIR}/sellable_open.npy"
    out_buy = f"{CACHE_DIR}/buyable_open.npy"
    out_acff = f"{CACHE_DIR}/adj_c_ff.npy"
    out_dt = f"{CACHE_DIR}/last_trade_idx.npy"
    if all(os.path.exists(p) for p in (out_flag, out_sell, out_buy, out_acff, out_dt)):
        return

    i0 = meta["i0_2b"]
    T_e, N = meta["T_e"], meta["N"]
    dates = meta["dates_ev"]
    tickers = meta["tickers_2b"]

    ht = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[i0:]
    ac = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:]
    ac_ff = pd.DataFrame(np.where(ht, ac, np.nan)).ffill().values.astype(np.float32)
    np.save(out_acff, ac_ff)

    last_idx = np.full(N, -1, dtype=np.int32)
    for j in range(N):
        nz = np.flatnonzero(ht[:, j])
        if len(nz) > 0:
            last_idx[j] = int(nz[-1])
    np.save(out_dt, last_idx)

    # Exact daily limit-up/limit-down prices: Mainboard ST remains 5% through 2026-11-27!
    is_st = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0:]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    qf = np.load(f"{W2B_MMAP}/raw/qfq_factor.npy", mmap_mode="r")[i0:]
    prev_ac = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])
    del ac_ff, ac

    lim = np.full((T_e, N), 0.10, dtype=np.float32)
    i20 = int(np.searchsorted(dates, CHINEXT_20CM_DATE))
    lim[:, np.array([t.startswith(("688", "689")) for t in tickers])] = 0.20
    if i20 < T_e:
        lim[i20:, np.array([t.startswith(("300", "301")) for t in tickers])] = 0.20
    lim[:, bt == 2] = 0.30
    # Mainboard (bt == 0) ST is 5% across ALL 2015-2026
    lim = np.where((bt[None, :] == 0) & is_st, np.float32(0.05), lim)

    prev_ref = prev_ac * qf
    dt_px = np.round(prev_ref * (1.0 - lim), 2)
    zt_px = np.round(prev_ref * (1.0 + lim), 2)
    del prev_ac, prev_ref, lim, is_st, qf
    gc.collect()

    # Strictly 09:30 open-only checks (ZERO intraday high/low lookahead!)
    op = np.load(f"{W2B_MMAP}/raw/open_raw.npy", mmap_mode="r")[i0:]
    buy_T1 = np.load(f"{W2B_MMAP}/raw/buyable_T1.npy", mmap_mode="r")[i0:]
    yz_dn_open = (op <= dt_px + 0.01)
    yz_up_open = (op >= zt_px - 0.01)
    sellable = ht & (op > 0) & (~yz_dn_open)
    # buyable_open[t-1, j] means at day t open (t >= 1), stock is tradable & not limit-up at 09:30 open
    buy_open_t = ht & (op > 0) & (~yz_up_open)
    buyable_open = buy_T1.copy()
    buyable_open[:-1] = buy_T1[:-1] & buy_open_t[1:]
    np.save(out_sell, sellable)
    np.save(out_buy, buyable_open)
    open(out_flag, "w").write("v2_open_only_st5")
    del op, dt_px, zt_px, yz_dn_open, yz_up_open, sellable, buy_T1, buy_open_t, buyable_open, ht
    gc.collect()


class MarketArrays:
    """Lightweight mmap container for fast simulation."""

    def __init__(self, meta: dict):
        ensure_exec_cache(meta)
        i0 = meta["i0_2b"]
        self.meta = meta
        self.T_e = meta["T_e"]
        self.N = meta["N"]
        self.dates = meta["dates_ev"]
        self.reg_df = meta["reg_df"]

        self.adj_open = np.load(f"{W2B_MMAP}/raw/adj_open.npy", mmap_mode="r")[i0:]
        self.adj_close = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:]
        self.adj_high = np.load(f"{W2B_MMAP}/raw/adj_high.npy", mmap_mode="r")[i0:]
        self.adj_low = np.load(f"{W2B_MMAP}/raw/adj_low.npy", mmap_mode="r")[i0:]
        self.adj_c_ff = np.load(f"{CACHE_DIR}/adj_c_ff.npy", mmap_mode="r")
        self.has_trade = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[i0:]
        self.buyable_T1 = np.load(f"{CACHE_DIR}/buyable_open.npy", mmap_mode="r")
        self.sellable_open = np.load(f"{CACHE_DIR}/sellable_open.npy", mmap_mode="r")
        self.last_trade_idx = np.load(f"{CACHE_DIR}/last_trade_idx.npy")

        self.amount = np.load(f"{W2B_MMAP}/raw/amount.npy", mmap_mode="r")[i0:]
        self.amt20 = np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0:]
        self.ret_1d = np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0:]
        self.board_type = np.load(f"{W2B_MMAP}/raw/board_type.npy")

        self.ma10 = np.load(f"{CACHE_DIR}/ma_10.npy", mmap_mode="r")
        self.ma20 = np.load(f"{CACHE_DIR}/ma_20.npy", mmap_mode="r")
        self.ma30 = np.load(f"{CACHE_DIR}/ma_30.npy", mmap_mode="r")
        self.atr20 = np.load(f"{CACHE_DIR}/atr_20.npy", mmap_mode="r")

        self.is_beta_on = (self.reg_df["is_beta_on"].fillna(0).to_numpy() == 1)
        bm = np.load(f"{CACHE_DIR}/benchmarks.npz")
        self.bm = {k: bm[k] for k in bm.files}


def simulate_portfolio(
    mkt: MarketArrays,
    top_candidates_by_day: list[tuple[np.ndarray, np.ndarray]],  # len T_e: (sorted_cols, sorted_scores)
    score_lookup_mat: np.ndarray | None,  # (T_e, N) float32 or None if not using swap
    active_regime_t: np.ndarray,  # bool (T_e,) whether strategy opens new positions at t+1 open
    n_slots: int = 1,
    exit_mode: str = "MA20_1d",
    gap_lo: float = -0.25,
    gap_hi: float = 0.25,
    one_way_cost: float = 0.0015,
    min_score_entry: float = 0.0,
    buy_cost: float | None = None,
    sell_cost: float | None = None,
) -> dict:
    """
    Exact daily-MTM A-share T+1 portfolio backtest.
    Supports asymmetric buy_cost / sell_cost (e.g. sell_cost includes 5bps stamp duty).
    """
    b_cost = one_way_cost if buy_cost is None else float(buy_cost)
    s_cost = one_way_cost if sell_cost is None else float(sell_cost)
    T_e = mkt.T_e
    nav_daily = np.ones(T_e, dtype=np.float64)
    active_days = np.zeros(T_e, dtype=np.int32)
    cash = 1.0
    positions: list[dict] = []
    trades: list[dict] = []
    cooldown_until: dict[int, int] = {}
    beta_off_streak = 0

    adj_o = mkt.adj_open
    adj_c_ff = mkt.adj_c_ff
    adj_h = mkt.adj_high
    adj_l = mkt.adj_low
    has_tr = mkt.has_trade
    buy_T1 = mkt.buyable_T1
    sell_op = mkt.sellable_open
    last_idx = mkt.last_trade_idx
    bt = mkt.board_type

    ma_map = {"MA10": mkt.ma10, "MA20": mkt.ma20, "MA30": mkt.ma30}

    for t in range(T_e):
        # 1) Morning open of day t (09:30): execute pending sells first, then open new buys from day t-1 signal
        if t > 0:
            still_held = []
            for pos in positions:
                j = pos["j"]
                if pos["pending_exit"]:
                    can_sell = bool(sell_op[t, j])
                    is_delist_end = (t >= last_idx[j])
                    if can_sell or is_delist_end:
                        raw_sell_px = float(adj_o[t, j]) if can_sell and np.isfinite(adj_o[t, j]) and adj_o[t, j] > 0 else float(adj_c_ff[min(t, max(0, last_idx[j])), j])
                        net_sell_px = raw_sell_px * (1.0 - s_cost)
                        proceeds = pos["shares"] * net_sell_px
                        cash += proceeds
                        ret = net_sell_px / pos["entry_px"] - 1.0
                        trades.append({
                            "j": j,
                            "entry_t": pos["entry_t"],
                            "exit_t": t,
                            "hold_days": t - pos["entry_t"],
                            "ret": float(ret),
                            "reason": pos["exit_reason"],
                        })
                        # Enforce 1-day same-morning ban (3-day ban after stop/climax) so we never churn same stock at same open
                        cd = 1 if pos["exit_reason"].startswith(("Fixed_", "SWAP_")) else 3
                        cooldown_until[j] = t + cd
                    else:
                        still_held.append(pos)
                else:
                    still_held.append(pos)
            positions = still_held

            # Open new positions from t-1 close signal if strategy active & slots open
            slots_free = n_slots - len(positions)
            if slots_free > 0 and active_regime_t[t - 1]:
                cand_cols, cand_scores = top_candidates_by_day[t - 1]
                if len(cand_cols) > 0:
                    held_js = {p["j"] for p in positions}
                    # Compute current total equity at t open (using t open for still-held if available else prev close)
                    eq_open = cash
                    for p in positions:
                        pj = p["j"]
                        px_ref = float(adj_o[t, pj]) if (has_tr[t, pj] and np.isfinite(adj_o[t, pj]) and adj_o[t, pj] > 0) else float(adj_c_ff[t - 1, pj])
                        eq_open += p["shares"] * px_ref

                    chosen = []
                    for cj, csc in zip(cand_cols, cand_scores):
                        if csc < min_score_entry:
                            break
                        cj = int(cj)
                        if cj in held_js or cooldown_until.get(cj, -1) > t:
                            continue
                        if not buy_T1[t - 1, cj]:
                            continue
                        op_px = float(adj_o[t, cj])
                        prev_c = float(adj_c_ff[t - 1, cj])
                        if not (np.isfinite(op_px) and op_px > 0 and np.isfinite(prev_c) and prev_c > 0):
                            continue
                        gap = op_px / prev_c - 1.0
                        eff_lo = max(gap_lo, -0.03) if (bt[cj] != 2 and gap_lo < -0.03 and gap_hi <= 0.08) else gap_lo
                        if gap < eff_lo or gap > gap_hi:
                            continue
                        chosen.append((cj, op_px))
                        held_js.add(cj)
                        if len(chosen) >= slots_free:
                            break

                    if chosen:
                        slot_target = eq_open / float(n_slots)
                        for idx_c, (cj, op_px) in enumerate(chosen):
                            rem = len(chosen) - idx_c
                            alloc = min(cash / float(rem), slot_target if n_slots > 1 else cash)
                            if alloc <= 1e-6:
                                continue
                            entry_px = op_px * (1.0 + b_cost)
                            shares = alloc / entry_px
                            cash -= alloc
                            atr_e = float(mkt.atr20[t - 1, cj]) if np.isfinite(mkt.atr20[t - 1, cj]) else 0.03
                            positions.append({
                                "j": cj,
                                "shares": shares,
                                "entry_t": t,
                                "entry_px": entry_px,
                                "peak_c": float(adj_c_ff[t, cj]) if np.isfinite(adj_c_ff[t, cj]) else op_px,
                                "below_ma_streak": 0,
                                "pending_exit": False,
                                "exit_reason": "",
                                "entry_atr": max(0.015, atr_e),
                            })

        # 2) Close of day t: Mark-to-market NAV & evaluate Exit rules for t+1 open
        eq_close = cash
        for p in positions:
            j = p["j"]
            c_t = float(adj_c_ff[t, j])
            if not np.isfinite(c_t) or c_t <= 0:
                c_t = p["entry_px"]
            eq_close += p["shares"] * c_t
            if c_t > p["peak_c"]:
                p["peak_c"] = c_t

        nav_daily[t] = eq_close
        active_days[t] = len(positions)

        if t == T_e - 1:
            break

        beta_off_streak = 0 if mkt.is_beta_on[t] else (beta_off_streak + 1)

        # Evaluate exits at close of day t (strictly t >= entry_t, respecting A-share T+1!)
        # If Hysteresis Swap mode, pre-check best eligible replacement at t close
        best_new_j, best_new_sc = -1, -1e9
        if exit_mode.startswith("Hyst_Swap_") and active_regime_t[t]:
            cand_cols, cand_scores = top_candidates_by_day[t]
            held_set = {p["j"] for p in positions}
            for cj, csc in zip(cand_cols, cand_scores):
                cj = int(cj)
                if cj not in held_set and buy_T1[t, cj]:
                    best_new_j, best_new_sc = cj, float(csc)
                    break

        for p in positions:
            if p["pending_exit"]:
                continue
            j = p["j"]
            hold_d = t - p["entry_t"] + 1  # trading days held including entry_t
            c_t = float(adj_c_ff[t, j])

            trig = False
            reason = ""

            if t >= last_idx[j]:
                trig, reason = True, "DELIST_END"
            elif exit_mode.startswith("Fixed_"):
                H = int(exit_mode.split("_")[1].replace("d", ""))
                if hold_d >= H:
                    trig, reason = True, exit_mode
            elif exit_mode in ("MA10_1d", "MA20_1d", "MA30_1d"):
                mk = exit_mode.split("_")[0]
                mv = float(ma_map[mk][t, j])
                if np.isfinite(mv) and c_t < mv:
                    trig, reason = True, exit_mode
            elif exit_mode == "MA20_2d":
                mv = float(mkt.ma20[t, j])
                if np.isfinite(mv) and c_t < mv:
                    p["below_ma_streak"] += 1
                else:
                    p["below_ma_streak"] = 0
                if p["below_ma_streak"] >= 2:
                    trig, reason = True, "MA20_2d"
            elif exit_mode in ("Trail_8pct", "Trail_10pct", "Trail_12pct", "Trail_15pct"):
                thr = float(exit_mode.split("_")[1].replace("pct", "")) / 100.0
                if c_t <= p["peak_c"] * (1.0 - thr):
                    trig, reason = True, exit_mode
            elif exit_mode == "ATR_3x":
                if c_t <= p["peak_c"] * (1.0 - 3.0 * p["entry_atr"]):
                    trig, reason = True, "ATR_3x"
            elif exit_mode == "Climax_MA20":
                a20 = float(mkt.amt20[t, j])
                amt_t = float(mkt.amount[t, j])
                r_t = float(mkt.ret_1d[t, j]) if np.isfinite(mkt.ret_1d[t, j]) else 0.0
                hi_t, lo_t, op_t = float(adj_h[t, j]), float(adj_l[t, j]), float(adj_o[t, j])
                rng_t = max(hi_t - lo_t, 1e-4)
                up_shad = (hi_t - max(op_t, c_t)) / rng_t
                if np.isfinite(a20) and a20 > 0 and amt_t >= 2.2 * a20 and (r_t < 0 or up_shad >= 0.45):
                    trig, reason = True, "CLIMAX"
                else:
                    mv = float(mkt.ma20[t, j])
                    if np.isfinite(mv) and c_t < mv:
                        trig, reason = True, "MA20_FALLBACK"
            elif exit_mode.startswith("Hyst_Swap_"):
                gap_req = float(exit_mode.split("_")[2])
                mv20 = float(mkt.ma20[t, j])
                mv10 = float(mkt.ma10[t, j])
                # Safety floor: MA20 2d break or 12% trail stop always protects capital
                if c_t <= p["peak_c"] * 0.88:
                    trig, reason = True, "TRAIL_12"
                elif np.isfinite(mv20) and c_t < mv20 and hold_d >= 3:
                    p["below_ma_streak"] += 1
                    if p["below_ma_streak"] >= 2:
                        trig, reason = True, "MA20_STOP"
                else:
                    p["below_ma_streak"] = 0

                # Real Hysteresis Swap: NEVER dump a winner still riding above MA10!
                # Only swap after >= 7 days if stock weakens below MA10 AND new leader is materially stronger
                if (not trig) and hold_d >= 7 and best_new_j >= 0 and np.isfinite(mv10) and c_t < mv10 and score_lookup_mat is not None:
                    raw_s = float(score_lookup_mat[t, j])
                    if raw_s > 0:
                        if best_new_sc - raw_s >= gap_req:
                            trig, reason = True, f"SWAP_{int(gap_req)}"
                    elif best_new_sc >= 65.0:
                        trig, reason = True, f"SWAP_{int(gap_req)}"
            elif exit_mode == "Regime_Defense":
                # Tighten to MA10 ONLY after 3 consecutive beta-OFF days (prevents 1-day blip whipsaw!)
                mv20 = float(mkt.ma20[t, j])
                mv10 = float(mkt.ma10[t, j])
                if beta_off_streak >= 3:
                    if (np.isfinite(mv10) and c_t < mv10) or (c_t <= p["peak_c"] * 0.90):
                        trig, reason = True, "BETA_OFF_MA10"
                else:
                    if c_t <= p["peak_c"] * 0.86:
                        trig, reason = True, "TRAIL_14"
                    elif np.isfinite(mv20) and c_t < mv20 and hold_d >= 3:
                        p["below_ma_streak"] += 1
                        if p["below_ma_streak"] >= 2:
                            trig, reason = True, "MA20_2d"
                    else:
                        p["below_ma_streak"] = 0

            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = reason

    # Close any open positions at final day close for ledger completeness
    for p in positions:
        j = p["j"]
        c_end = float(adj_c_ff[T_e - 1, j])
        net_px = c_end * (1.0 - s_cost)
        trades.append({
            "j": j,
            "entry_t": p["entry_t"],
            "exit_t": T_e - 1,
            "hold_days": (T_e - 1) - p["entry_t"] + 1,
            "ret": float(net_px / p["entry_px"] - 1.0),
            "reason": "EOD_OPEN",
        })

    return {"nav": nav_daily, "active_days": active_days, "trades": pd.DataFrame(trades)}


def compute_era_metrics(sim_res: dict, mkt: MarketArrays, era_start: str, era_end: str, n_slots: int = 1) -> dict:
    """Compute exact D15 metrics + benchmark excess + double-scissors extreme trim for any era."""
    dates = mkt.dates
    mask = (dates >= era_start) & (dates <= era_end)
    idx = np.flatnonzero(mask)
    if len(idx) < 10:
        return {}
    i0, i1 = int(idx[0]), int(idx[-1])
    nav = sim_res["nav"]
    base_nav = nav[i0 - 1] if i0 > 0 else 1.0
    sub_nav = nav[i0 : i1 + 1] / max(base_nav, 1e-12)
    tot_ret = float(sub_nav[-1] - 1.0)
    n_days = len(sub_nav)
    yrs = n_days / 242.0
    cagr = float((max(sub_nav[-1], 1e-6)) ** (1.0 / yrs) - 1.0) if yrs > 0 else np.nan

    d_rets = np.empty(n_days, dtype=np.float64)
    d_rets[0] = nav[i0] / max(base_nav, 1e-12) - 1.0
    d_rets[1:] = nav[i0 + 1 : i1 + 1] / np.maximum(nav[i0:i1], 1e-12) - 1.0
    sd = float(np.std(d_rets, ddof=1))
    sharpe = float(np.mean(d_rets) / sd * np.sqrt(242.0)) if sd > 1e-9 else 0.0

    peak = np.maximum.accumulate(np.concatenate(([1.0], sub_nav)))
    dd = np.concatenate(([1.0], sub_nav)) / np.maximum(peak, 1e-12) - 1.0
    mdd = float(np.min(dd))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else np.nan
    exp_pct = float((sim_res["active_days"][i0 : i1 + 1] > 0).mean() * 100.0)

    # Benchmarks over EXACT same calendar window [i0-1 .. i1]
    bm_out = {}
    for bk in ("csi300", "csi1000", "chinext"):
        cl = mkt.bm[f"{bk}_close"]
        b_base = cl[i0 - 1] if i0 > 0 else mkt.bm[f"{bk}_open"][i0]
        b_tot = float(cl[i1] / max(b_base, 1e-9) - 1.0)
        b_cagr = float((1.0 + b_tot) ** (1.0 / yrs) - 1.0) if (1.0 + b_tot) > 0 and yrs > 0 else np.nan
        bm_out[f"ex_{bk}_tot_pct"] = round((tot_ret - b_tot) * 100.0, 2)
        bm_out[f"ex_{bk}_cagr_pct"] = round((cagr - b_cagr) * 100.0, 2)

    # Trade stats & double-scissors extreme trade trimming
    tr = sim_res["trades"]
    if not tr.empty:
        tr_e = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)].copy()
    else:
        tr_e = pd.DataFrame()

    if len(tr_e) > 0:
        r_arr = tr_e["ret"].to_numpy(dtype=np.float64)
        wins = r_arr[r_arr > 0]
        losses = r_arr[r_arr <= 0]
        win_pct = float((r_arr > 0).mean() * 100.0)
        payoff = float(wins.mean() / abs(losses.mean())) if len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-9 else np.nan
        avg_hold = float(tr_e["hold_days"].mean())
        # Double-scissors extreme trade trimming:
        # 1) Drop Top 2 highest trades; 2) Drop Top 5% & Bottom 5% (two-sided 5% winsorized/trimmed mean!)
        r_sorted = np.sort(r_arr)
        r_ex_top2 = r_sorted[:-2] if len(r_sorted) > 4 else r_sorted[:-1]
        ex_top2_comp = float(np.prod(1.0 + r_ex_top2 / float(n_slots)) - 1.0) if len(r_ex_top2) > 0 else 0.0
        k_trim = max(1, int(np.floor(len(r_sorted) * 0.05)))
        r_scissor = r_sorted[k_trim:-k_trim] if len(r_sorted) > 2 * k_trim + 2 else r_sorted
        scissor_mean = float(np.mean(r_scissor) * 100.0)
        scissor_win = float((r_scissor > 0).mean() * 100.0)
    else:
        win_pct, payoff, avg_hold, ex_top2_comp, scissor_mean, scissor_win = 0.0, np.nan, 0.0, 0.0, 0.0, 0.0

    res = {
        "tot_ret_pct": round(tot_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2) if np.isfinite(calmar) else None,
        "exposure_pct": round(exp_pct, 1),
        "n_trades": int(len(tr_e)),
        "win_pct": round(win_pct, 1),
        "payoff": round(payoff, 2) if np.isfinite(payoff) else None,
        "avg_hold_d": round(avg_hold, 1),
        "ex_top2_trade_comp_pct": round(ex_top2_comp * 100.0, 2),
        "dbl_scissor_5pct_mean_pct": round(scissor_mean, 2),
        "dbl_scissor_5pct_win_pct": round(scissor_win, 1),
    }
    res.update(bm_out)
    return res

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
ib6_v2_engine.py
Clean, strictly causal PIT scoring, f5_bj_amt_share overheat Escape Radar,
and exact Open-to-Open daily-MTM portfolio simulator for 30cm BSE (IB6_V2).
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def compute_bj30_scores(feat: pd.DataFrame, min_amt20: float = 0.5) -> pd.DataFrame:
    """
    Strictly causal cross-sectional IB6_V2 & V1_IB6 baseline scores at day `dt` close
    (used on next trading day `t+1` 09:30 open).
    """
    d = feat.copy()
    elig = (
        (d["amt20_yi"] >= float(min_amt20))
        & (d["list_days"] >= 20)
        & (d["is_st_pit"] == 0)
        & (d["reg_tox_120d"] == 0)
        & (~((d["rev_yoy_pit"] < -30.0) & (d["np_yoy_pit"] < -50.0)))
        & (~(d["np_yoy_pit"] < -80.0))
        & (d["ret_20d"].fillna(0.0) < 0.80)
        & (d["ret_5d"].fillna(0.0) < 0.45)
        & (d["zt_cnt_5d"].fillna(0) < 2)
    )
    d["elig"] = elig
    pool = d[elig].copy()
    g = pool.groupby("dt")
    cnt = g["c6"].transform("count")

    def _pct(col: str, fill_val: float, asc: bool = True) -> pd.Series:
        r = g[col].rank(pct=True, ascending=asc, na_option="keep")
        return r.fillna(fill_val)

    r_us = _pct("f6_us_lag_20d", 0.35, True)
    r_th = _pct("f5_stk_to_a_theme_lag_20d", 0.35, True)
    r_sh = _pct("f5_bj_amt_share", 0.50, False)   # lower crowding share = better (-0.18 IC)
    r_bp = _pct("bp_pit", 0.40, True)
    r_np = _pct("np_yoy_pit", 0.45, True)
    r_rv = _pct("rev_yoy_pit", 0.45, True)
    ocf_ok = np.where(pool["ocf_ni_pit"] > 0.5, 1.0, np.where(pool["ocf_ni_pit"] > 0.0, 0.5, 0.0))
    r_fund = 0.5 * r_np + 0.3 * r_rv + 0.2 * ocf_ok
    r_ach = _pct("ret_20d", 0.50, False)          # anti-chase (-0.13 IC)

    pen = 4.0 * pool["reduce_60d"].to_numpy(float) + 2.0 * pool["unlock_20d"].to_numpy(float) + 4.0 * pool["resign_45d"].to_numpy(float)
    sc = 100.0 * (0.30 * r_us + 0.22 * r_th + 0.18 * r_sh + 0.14 * r_bp + 0.08 * r_fund + 0.08 * r_ach) - pen
    pool["ib6_v2_score"] = np.where(cnt >= 3, sc, np.nan)

    # V1 IB6 baseline score (16*amt20 + 9*fmv + 10*r20 positive rank)
    v1_sc = 16.0 * _pct("amt20_yi", 0.5, True) + 9.0 * _pct("mcap_yi", 0.5, True) + 10.0 * _pct("ret_20d", 0.5, True)
    pool["ib6_v1_score"] = np.where(cnt >= 3, v1_sc, np.nan)

    d["ib6_v2_score"] = np.nan
    d["ib6_v1_score"] = np.nan
    d.loc[pool.index, "ib6_v2_score"] = pool["ib6_v2_score"]
    d.loc[pool.index, "ib6_v1_score"] = pool["ib6_v1_score"]
    return d


def compute_bj30_switches(valve_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 30cm switches + f5_bj_amt_share overheat Escape Radar."""
    v = valve_df[valve_df["date"] >= "2021-11-15"].copy().sort_values("date").reset_index(drop=True)
    n = len(v)
    sh_pct = v["bj30_mkt_share_pct250"].fillna(0.5).to_numpy(float)
    sh_abs = v["bj30_mkt_amt_share"].fillna(0.0).to_numpy(float)
    r20 = v["bj30_ew_ret_20d"].fillna(0.0).to_numpy(float)
    r1 = v["bj30_ew_ret_1d"].fillna(0.0).to_numpy(float)
    idx = v["bj30_ew_index"].fillna(1.0).to_numpy(float)
    ma5 = v["bj30_ew_ma5"].fillna(1.0).to_numpy(float)
    ma10 = v["bj30_ew_ma10"].fillna(1.0).to_numpy(float)
    ma20 = v["bj30_ew_ma20"].fillna(1.0).to_numpy(float)
    tot_amt = v["bj30_tot_amt_yi"].fillna(0.0).to_numpy(float)

    overheat = ((sh_pct >= 0.92) | (sh_abs >= 0.023)) & (r20 >= 0.15)
    stall_or_brk = (idx < ma5) | ((sh_abs >= 0.028) & (r1 < 0.0)) | (idx < ma10)
    esc_trig = overheat & stall_or_brk

    escape_lock = np.zeros(n, dtype=bool)
    cool = 0
    for t in range(n):
        if esc_trig[t]:
            cool = 8
        elif cool > 0:
            cool -= 1
        elif escape_lock[t - 1] if t > 0 else False:
            # Stay locked until overheat cools (<0.85) or trend breaks MA20 and reclaims cleanly
            if sh_pct[t] >= 0.90 and r20[t] >= 0.15:
                cool = 3
        escape_lock[t] = (cool > 0)

    bj_ma10_ok = idx > ma10
    liq_25 = tot_amt >= 25.0
    m2_on = v["v2_m2_binary_full"].fillna(0.0).to_numpy(float) > 0
    m6_on = v["v2_m6_c1k_dual"].fillna(0.0).to_numpy(float) > 0
    fus_on = v["v2_fusion_p1_a2"].fillna(0.0).to_numpy(float) > 0
    p1e_on = v["p1_valve_e"].fillna(0.0).to_numpy(float) > 0

    v["bj_escape_trig"] = esc_trig.astype(np.int8)
    v["bj_escape_lock"] = escape_lock.astype(np.int8)
    v["sw_a2_broad_esc"] = (m2_on & liq_25 & (~escape_lock)).astype(np.int8)
    v["sw_a2_ma10_esc"] = (m2_on & bj_ma10_ok & liq_25 & (~escape_lock)).astype(np.int8)
    v["sw_a2_no_esc"] = (m2_on & bj_ma10_ok & liq_25).astype(np.int8)
    v["sw_fus_ma10_esc"] = (fus_on & bj_ma10_ok & liq_25 & (~escape_lock)).astype(np.int8)
    v["sw_fus_broad_esc"] = (fus_on & liq_25 & (~escape_lock)).astype(np.int8)
    v["sw_m6_ma10_esc"] = (m6_on & bj_ma10_ok & liq_25 & (~escape_lock)).astype(np.int8)
    v["sw_p1_e"] = p1e_on.astype(np.int8)
    return v


def simulate_bj30_portfolio(
    dates: list[str],
    sw_by_dt: dict[str, int],
    esc_by_dt: dict[str, int],
    cand_by_dt: dict[str, list[tuple[str, float]]],
    exec_map: dict[tuple[str, str], tuple],
    max_slots: int = 2,
    exit_mode: str = "MA10_1d",
    cost_1way: float = 0.0040,
    min_score: float = 0.0,
    force_exit_on_off: bool = True,
    force_exit_on_esc: bool = True,
    end_date: str = "2026-11-26",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Exact daily Open-to-Open T+1 MTM simulator (zero lookahead).
    Signal on day `t-1` close drives action on day `t` open.
    exec_map[(dt, c6)] = (adj_open, adj_close, ma5, ma10, ma20, has_trade, can_buy_open, can_sell_open)
    """
    sim_dates = [d for d in dates if "2021-11-15" <= d <= end_date]
    cash = 1.0
    pos: dict[str, dict] = {}
    trades = []
    daily_rows = []
    dt_defer_days = 0
    zt_skip_cnt = 0

    for t in range(1, len(sim_dates)):
        sig_dt = sim_dates[t - 1]
        dt = sim_dates[t]
        sw_sig = sw_by_dt.get(sig_dt, 0)
        esc_sig = esc_by_dt.get(sig_dt, 0)

        # 1) Mark-to-market equity at day t OPEN
        eq_open = cash
        for c6, p in pos.items():
            row = exec_map.get((dt, c6))
            px_op = row[0] if (row is not None and row[5] == 1 and row[0] > 0) else p["last_px"]
            p["cur_op"] = px_op
            eq_open += p["shares"] * px_op

        # 2) Execute pending sells (decided by t-1 close signal or risk rules)
        to_close = []
        for c6, p in pos.items():
            should_sell = p["pending_sell"]
            if force_exit_on_off and sw_sig == 0:
                should_sell = True
            if force_exit_on_esc and esc_sig == 1:
                should_sell = True
            if not should_sell:
                continue
            row = exec_map.get((dt, c6))
            can_sell = (row is not None) and (row[5] == 1) and (row[7] == 1) and (row[0] > 0)
            if not can_sell:
                dt_defer_days += 1
                p["pending_sell"] = True
                p["defer_cnt"] += 1
                continue
            sell_px = row[0]
            gross = p["shares"] * sell_px
            cash += gross * (1.0 - cost_1way)
            net_ret = (sell_px * (1.0 - cost_1way)) / (p["entry_px"] * (1.0 + cost_1way)) - 1.0
            trades.append({
                "c6": c6, "entry_dt": p["entry_dt"], "exit_dt": dt,
                "entry_px": round(p["entry_px"], 4), "exit_px": round(sell_px, 4),
                "hold_days": p["hold_days"], "net_ret": net_ret,
                "exit_reason": p["sell_reason"] if p["sell_reason"] else ("ESC_EXIT" if esc_sig else "SW_OFF"),
                "defer_cnt": p["defer_cnt"], "score_at_entry": p["score"],
            })
            to_close.append(c6)
        for c6 in to_close:
            del pos[c6]

        # 3) Execute new buys at day t open if switch ON and open slots available
        if sw_sig == 1 and len(pos) < max_slots:
            cands = cand_by_dt.get(sig_dt, [])
            target_alloc = eq_open / max_slots
            for c6, sc in cands:
                if len(pos) >= max_slots:
                    break
                if sc < min_score or c6 in pos:
                    continue
                row = exec_map.get((dt, c6))
                can_buy = (row is not None) and (row[5] == 1) and (row[6] == 1) and (row[0] > 0)
                if not can_buy:
                    zt_skip_cnt += 1
                    continue
                alloc = min(target_alloc, cash * 0.999999)
                if alloc < 1e-4:
                    break
                buy_px = row[0]
                shares = alloc / (buy_px * (1.0 + cost_1way))
                cash -= alloc
                pos[c6] = {
                    "c6": c6, "entry_dt": dt, "entry_px": buy_px, "cur_op": buy_px,
                    "last_px": buy_px, "shares": shares, "hold_days": 0, "max_cl": buy_px,
                    "pending_sell": False, "sell_reason": "", "defer_cnt": 0, "score": sc,
                }

        # 4) Advance close-of-day state for held positions (used for t+1 exit!)
        eq_close = cash
        for c6, p in pos.items():
            p["hold_days"] += 1
            row = exec_map.get((dt, c6))
            if row is not None and row[5] == 1 and row[1] > 0:
                cl, ma5, ma10, ma20 = row[1], row[2], row[3], row[4]
                p["last_px"] = cl
                p["max_cl"] = max(p["max_cl"], cl)
                if not p["pending_sell"]:
                    rsn = ""
                    if exit_mode == "Fixed_5d" and p["hold_days"] >= 5:
                        rsn = "FIXED_5D"
                    elif exit_mode == "Fixed_10d" and p["hold_days"] >= 10:
                        rsn = "FIXED_10D"
                    elif exit_mode == "Fixed_20d" and p["hold_days"] >= 20:
                        rsn = "FIXED_20D"
                    elif exit_mode == "MA5_1d" and p["hold_days"] >= 2 and np.isfinite(ma5) and cl < ma5:
                        rsn = "MA5_BRK"
                    elif exit_mode == "MA10_1d" and p["hold_days"] >= 2 and np.isfinite(ma10) and cl < ma10:
                        rsn = "MA10_BRK"
                    elif exit_mode == "MA20_1d" and p["hold_days"] >= 2 and np.isfinite(ma20) and cl < ma20:
                        rsn = "MA20_BRK"
                    elif exit_mode == "Trail_15pct" and p["hold_days"] >= 2 and cl <= p["max_cl"] * 0.85:
                        rsn = "TRAIL_15"
                    elif exit_mode == "Trail_20pct" and p["hold_days"] >= 2 and cl <= p["max_cl"] * 0.80:
                        rsn = "TRAIL_20"
                    if rsn:
                        p["pending_sell"] = True
                        p["sell_reason"] = rsn
            eq_close += p["shares"] * p["last_px"]

        daily_rows.append({"date": dt, "nav_open": eq_open, "nav_close": eq_close, "n_pos": len(pos), "sw": sw_sig})

    d_df = pd.DataFrame(daily_rows)
    d_df["dt_defer_days"] = dt_defer_days
    d_df["zt_skip_cnt"] = zt_skip_cnt
    return d_df, pd.DataFrame(trades)

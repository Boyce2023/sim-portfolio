#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Track 3: D15 Portfolio Backtest Engine (Daily Equal-Weight & 1-Slot Rotation,
0.30%/1.00%/1.20% round-trip slippage, OOS ex-924, and V23.0 empty-day marginal gain).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
V23_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"


def _trade_segs(row, exit_mode: str, ctx: dict) -> tuple[int, int, int, float, list[list[float]]]:
    """Return (buy_idx, exit_idx, exit_hhmm, gross_ret, daily_segs[[idx, mult], ...])."""
    t = int(row.t)
    j = int(row.j)
    t1 = t + 1
    if exit_mode == "dyn":
        return t1, int(row.ex_dyn), int(row.ex_hhmm_dyn), float(row.ret_dyn), json.loads(row.segs_dyn_json)
    col_ex = {"h1": "ex_h1", "h2": "ex_h2", "h3": "ex_h3"}[exit_mode]
    col_ret = {"h1": "ret_h1", "h2": "ret_h2", "h3": "ret_h3"}[exit_mode]
    ex_i = int(getattr(row, col_ex))
    g_ret = float(getattr(row, col_ret))
    ao, ac = ctx["ao"], ctx["ac"]
    buy_px = float(row.buy_px)
    segs: list[list[float]] = []
    prev_c = buy_px
    for d in range(t1, ex_i + 1):
        c_d = float(ac[d, j]) if (ctx["vol"][d, j] > 0 and np.isfinite(ac[d, j])) else prev_c
        segs.append([int(d), c_d / prev_c])
        prev_c = c_d
    return t1, ex_i, 1500, g_ret, segs


def _compute_nav_metrics(dr: np.ndarray, csi_dr: np.ndarray, mask: np.ndarray) -> dict:
    """Compute D15 NAV, CAGR, MDD, Sharpe, Calmar, and Net Excess vs CSI 300 on boolean calendar mask."""
    r = dr[mask]
    c = csi_dr[mask]
    if len(r) == 0:
        return {"days": 0, "nav": 1.0, "ret_pct": 0.0, "csi300_pct": 0.0, "ex300_pp": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0}
    nav_arr = np.cumprod(1.0 + r)
    csi_arr = np.cumprod(1.0 + c)
    nav = float(nav_arr[-1])
    csi_nav = float(csi_arr[-1])
    peak = np.maximum.accumulate(np.insert(nav_arr, 0, 1.0))[1:]
    dd = nav_arr / peak - 1.0
    mdd = float(-np.min(dd)) if len(dd) > 0 else 0.0
    ann_fac = 252.0 / max(len(r), 1)
    cagr = nav ** ann_fac - 1.0 if nav > 0 else -1.0
    std = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sharpe = float((np.mean(r) * 252.0) / (std * np.sqrt(252.0))) if std > 1e-12 else 0.0
    calmar = float(cagr / mdd) if mdd > 1e-6 else (99.0 if cagr > 0 else 0.0)
    return {
        "days": int(len(r)),
        "nav": round(nav, 4),
        "ret_pct": round((nav - 1.0) * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "csi300_pct": round((csi_nav - 1.0) * 100.0, 2),
        "ex300_pp": round(((nav - 1.0) - (csi_nav - 1.0)) * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "calmar": round(calmar, 3),
    }


def _trade_stats(trades: list[dict], fee_rt: float) -> dict:
    if not trades:
        return {"n": 0, "wr_pct": 0.0, "plr": 0.0, "gross_mean_pct": 0.0, "net_mean_pct": 0.0, "ex_top3_nav": 1.0}
    g = np.array([t["gross_ret"] for t in trades], dtype=np.float64)
    net = (1.0 + g) * (1.0 - fee_rt) - 1.0
    wins = net[net > 0]
    losses = net[net <= 0]
    wr = float(len(wins) / len(net))
    avg_w = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_l = float(np.abs(np.mean(losses))) if len(losses) > 0 else 1e-9
    plr = float(avg_w / max(avg_l, 1e-9)) if len(losses) > 0 else 99.0
    idx_sorted = np.argsort(net)
    keep = idx_sorted[:-3] if len(net) > 3 else np.array([], dtype=int)
    ex3_nav = float(np.prod(1.0 + net[keep])) if len(keep) > 0 else 1.0
    return {
        "n": int(len(net)),
        "wr_pct": round(wr * 100.0, 2),
        "plr": round(plr, 2),
        "gross_mean_pct": round(float(np.mean(g)) * 100.0, 3),
        "net_mean_pct": round(float(np.mean(net)) * 100.0, 3),
        "ex_top3_nav": round(ex3_nav, 4),
    }


def evaluate_model_portfolio(
    df_oos: pd.DataFrame,
    score_col: str,
    cal_df: pd.DataFrame,
    ctx: dict,
    exit_mode: str = "dyn",
    top_k_ew: int = 3,
    min_score: float | None = None,
    fee_list: tuple[float, ...] = (0.003, 0.010, 0.012),
) -> dict:
    """Evaluate Daily Equal-Weight (Top K) and 1-Slot Rotation (Top 1) across D15 windows & fees."""
    dates = cal_df["date"].to_numpy()
    csi_dr = cal_df["csi300_cc_ret"].to_numpy(np.float64)
    T = len(dates)

    # Filter OOS calendar window (>= 2024-01-01 and <= 2026-12-02)
    is_oos = dates >= "2024-01-01"
    # Exclude 924 extreme melt-up window (2024-09-24 .. 2024-10-15)
    is_924 = (dates >= "2024-09-24") & (dates <= "2024-10-15")
    windows = {
        "OOS_24_26": is_oos & (dates <= "2026-12-02"),
        "OOS_ex924": is_oos & (~is_924) & (dates <= "2026-12-02"),
        "Y2024": (dates >= "2024-01-01") & (dates <= "2024-12-31"),
        "Y2025": (dates >= "2025-01-01") & (dates <= "2025-12-31"),
        "Y2026": (dates >= "2026-01-01") & (dates <= "2026-12-02"),
    }

    sub = df_oos if min_score is None else df_oos[df_oos[score_col] >= min_score]
    if sub.empty:
        return {"empty": True}

    # Sort deterministically by (t asc, score desc, amt_rank_pct desc, j asc)
    sub = sub.sort_values(["t", score_col, "amt_rank_pct", "j"], ascending=[True, False, False, True])

    # Build Top-K picks per day for Daily EW, and Top-1 non-overlapping for 1-Slot Rotation
    ew_picks = []
    rot_picks = []
    next_free_sig_t = -1
    for t_val, grp in sub.groupby("t", sort=True):
        rows = list(grp.itertuples(index=False))
        for r in rows[:top_k_ew]:
            b_i, ex_i, ex_h, g_r, segs = _trade_segs(r, exit_mode, ctx)
            ew_picks.append({"sig_t": int(t_val), "date": str(r.date), "buy_i": b_i, "ex_i": ex_i, "ex_h": ex_h, "gross_ret": g_r, "segs": segs, "ticker": str(r.ticker)})
        if int(t_val) >= next_free_sig_t:
            r0 = rows[0]
            b_i, ex_i, ex_h, g_r, segs = _trade_segs(r0, exit_mode, ctx)
            rot_picks.append({"sig_t": int(t_val), "date": str(r0.date), "buy_i": b_i, "ex_i": ex_i, "ex_h": ex_h, "gross_ret": g_r, "segs": segs, "ticker": str(r0.ticker)})
            next_free_sig_t = ex_i  # next signal at ex_i enters at ex_i + 1 open

    out: dict = {"n_ew_trades": len(ew_picks), "n_rot_trades": len(rot_picks)}

    for fee in fee_list:
        fk = f"bps_{int(round(fee * 10000))}"
        half = fee / 2.0
        # 1. Daily EW MTM: equal-weight across all active EW trades on each day d
        day_mults: list[list[float]] = [[] for _ in range(T)]
        for tr in ew_picks:
            segs = tr["segs"]
            for idx_s, (d_i, mult) in enumerate(segs):
                m_adj = mult
                if idx_s == 0:
                    m_adj *= (1.0 - half)
                if idx_s == len(segs) - 1:
                    m_adj *= (1.0 - half)
                if 0 <= d_i < T:
                    day_mults[d_i].append(m_adj - 1.0)
        dr_ew = np.array([float(np.mean(ms)) if ms else 0.0 for ms in day_mults], dtype=np.float64)

        # 2. 1-Slot Rotation MTM
        dr_rot = np.zeros(T, dtype=np.float64)
        for tr in rot_picks:
            segs = tr["segs"]
            for idx_s, (d_i, mult) in enumerate(segs):
                m_adj = mult
                if idx_s == 0:
                    m_adj *= (1.0 - half)
                if idx_s == len(segs) - 1:
                    m_adj *= (1.0 - half)
                if 0 <= d_i < T:
                    dr_rot[d_i] = m_adj - 1.0

        res_fee: dict = {"ew": {}, "rot": {}}
        for wname, wmask in windows.items():
            # Trade filter matching window
            if wname == "OOS_24_26":
                t_ok = lambda tr: tr["date"] >= "2024-01-01"
            elif wname == "OOS_ex924":
                t_ok = lambda tr: (tr["date"] >= "2024-01-01") and not ("2024-09-20" <= tr["date"] <= "2024-10-15")
            elif wname == "Y2024":
                t_ok = lambda tr: "2024-01-01" <= tr["date"] <= "2024-12-31"
            elif wname == "Y2025":
                t_ok = lambda tr: "2025-01-01" <= tr["date"] <= "2025-12-31"
            else:
                t_ok = lambda tr: "2026-01-01" <= tr["date"] <= "2026-11-30"

            ew_sub = [tr for tr in ew_picks if t_ok(tr)]
            rot_sub = [tr for tr in rot_picks if t_ok(tr)]
            res_fee["ew"][wname] = {**_compute_nav_metrics(dr_ew, csi_dr, wmask), **_trade_stats(ew_sub, fee)}
            res_fee["rot"][wname] = {**_compute_nav_metrics(dr_rot, csi_dr, wmask), **_trade_stats(rot_sub, fee)}
        out[fk] = res_fee
    return out


def evaluate_v23_empty_slot_marginal(
    df_oos: pd.DataFrame,
    score_col: str,
    cal_df: pd.DataFrame,
    ctx: dict,
    exit_mode: str = "dyn",
    min_score: float | None = None,
) -> dict:
    """Measure marginal gain of filling V23.0 strict C-tier empty days (OOS 2024-01-01 .. 2026-11-16)
    with unconditional 09:30 yield whenever V23.0 triggers a trade."""
    if not V23_CACHE.exists():
        return {"available": False}
    cal_v23 = pd.read_parquet(V23_CACHE / "cal_benchmarks.parquet")
    v23_tr = pd.read_parquet(V23_CACHE / "v23_trades.parquet")
    dr_v23 = np.load(V23_CACHE / "dr_v23.npy").astype(np.float64)
    meta = json.loads((V23_CACHE / "meta.json").read_text())

    v_dates = cal_v23["date"].astype(str).str[:10].tolist()
    Tv = len(v_dates)
    vd2i = {d: i for i, d in enumerate(v_dates)}
    occ = np.zeros(Tv, dtype=bool)
    for r in v23_tr.itertuples(index=False):
        for idx, _ in json.loads(r.segs_json):
            occ[int(idx)] = True
    intra = set(meta["intra_pot_dates"])
    waits = set(meta["v23_waits_dates"])
    st_busy = np.array([occ[i] or (d in intra) or (d in waits) for i, d in enumerate(v_dates)], dtype=bool)

    dates = cal_df["date"].tolist()
    d2cal = {d: i for i, d in enumerate(dates)}
    ao, ac, hi, dt_px, vol = ctx["ao"], ctx["ac"], ctx["hi"], ctx["dt_px"], ctx["vol"]

    sub = df_oos if min_score is None else df_oos[df_oos[score_col] >= min_score]
    sub = sub.sort_values(["t", score_col, "amt_rank_pct", "j"], ascending=[True, False, False, True])
    top1_by_buydate = {}
    for _, grp in sub.groupby("t", sort=True):
        r0 = next(grp.itertuples(index=False))
        bd = str(r0.buy_date)
        if bd in vd2i:
            top1_by_buydate[bd] = r0

    results = {}
    for cond_name, hot_only in [("ALL_EMPTY_C", False), ("HOT_20CM_OR_VOL_EMPTY_C", True)]:
        for fee in (0.003, 0.012):
            half = fee / 2.0
            dr_add = np.zeros(Tv, dtype=np.float64)
            trades_log = []
            busy_until = -1
            missed_v23 = 0
            for vi, bd in enumerate(v_dates):
                if bd < "2024-01-01" or vi <= busy_until or st_busy[vi]:
                    continue
                r0 = top1_by_buydate.get(bd)
                if r0 is None:
                    continue
                if hot_only and not (float(r0.mkt_20cm_zt_cnt) >= 12 or float(r0.mkt_amt_ratio20) >= 1.10):
                    continue
                # Simulate Track 3 trade starting at vi (buy_date), yielding at 09:30 on first st_busy[d] > vi
                _, ex_cal, _, _, segs = _trade_segs(r0, exit_mode, ctx)
                j = int(r0.j)
                buy_px = float(r0.buy_px)
                prev_c = buy_px
                actual_segs: list[tuple[int, float]] = []
                for idx_s, (cal_i, mult) in enumerate(segs):
                    ds = dates[cal_i]
                    v_idx = vd2i.get(ds, -1)
                    if v_idx < 0:
                        break
                    if idx_s > 0 and st_busy[v_idx]:
                        # Unconditional 09:30 yield to V23.0
                        can_sell_op = (vol[cal_i, j] > 0) and np.isfinite(ao[cal_i, j]) and (
                            not np.isfinite(dt_px[cal_i, j]) or hi[cal_i, j] > dt_px[cal_i, j] + 0.005
                        )
                        if can_sell_op:
                            actual_segs.append((v_idx, float(ao[cal_i, j]) / prev_c))
                            break
                        else:
                            missed_v23 += 1
                    actual_segs.append((v_idx, mult))
                    prev_c *= mult
                if not actual_segs:
                    continue
                net_mult = (1.0 - fee)
                for idx_a, (v_idx, mult) in enumerate(actual_segs):
                    m_adj = mult
                    if idx_a == 0:
                        m_adj *= (1.0 - half)
                    if idx_a == len(actual_segs) - 1:
                        m_adj *= (1.0 - half)
                    dr_add[v_idx] = m_adj - 1.0
                    net_mult *= mult
                busy_until = actual_segs[-1][0]
                trades_log.append(net_mult - 1.0)

            oos_m = np.array([d >= "2024-01-01" for d in v_dates], dtype=bool)
            oos_25 = np.array([d >= "2025-01-01" for d in v_dates], dtype=bool)
            comb = np.where(st_busy, dr_v23, dr_add)
            base_24 = float(np.prod(1.0 + dr_v23[oos_m]))
            comb_24 = float(np.prod(1.0 + comb[oos_m]))
            base_25 = float(np.prod(1.0 + dr_v23[oos_25]))
            comb_25 = float(np.prod(1.0 + comb[oos_25]))
            results[f"{cond_name}_bps{int(round(fee*10000))}"] = {
                "n_trades": len(trades_log),
                "missed_v23": missed_v23,
                "wr_pct": round(float(np.mean(np.array(trades_log) > 0) * 100.0), 2) if trades_log else 0.0,
                "net_mean_pct": round(float(np.mean(trades_log) * 100.0), 3) if trades_log else 0.0,
                "oos24_26_mult": round(comb_24 / max(base_24, 1e-9), 4),
                "oos25_26_mult": round(comb_25 / max(base_25, 1e-9), 4),
            }
    return results

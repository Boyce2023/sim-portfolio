#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Vectorized exit simulator, D15 multi-window evaluator, and PIT factor scanner for Track 2."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy import stats


WINDOWS = [
    ("FULL_5Y", "2021-01-01", "2026-11-30", False),
    ("IS_21_23", "2021-01-01", "2023-12-31", False),
    ("OOS_24_26", "2024-01-01", "2026-11-30", False),
    ("OOS_ex924", "2024-01-01", "2026-11-30", True),
    ("Y25_26", "2025-01-01", "2026-11-30", False),
    ("LAST_3Y", "2023-12-01", "2026-11-30", False),
]
EX924_START = "2024-09-24"
EX924_END = "2024-11-15"


def simulate_exits(
    env: dict[str, Any],
    t0_arr: np.ndarray,
    j_arr: np.ndarray,
    mode: str = "H2_CLOSE",
) -> pd.DataFrame:
    """Simulate strict T+1 open entry and T+2+ exit with limit-down deferral."""
    T = env["T"]
    dates = env["dates"]
    tickers = env["tickers"]
    ao = env["adj_open"]
    ah = env["adj_high"]
    ac = env["adj_close"]
    r1 = env["r1"]
    op_ret = env["op_ret"]
    clv = env["clv"]
    ma5 = env["ma5"]
    ht = env["has_trade"]
    zt = env["zt_exact"]
    one_dt = env["one_dt"]
    sc = env["sellable_close"]
    csi = env["csi300"]

    rows = []
    for k_idx in range(len(t0_arr)):
        t0 = int(t0_arr[k_idx])
        j = int(j_arr[k_idx])
        t1 = t0 + 1
        if t1 >= T - 1:
            continue
        p_in = float(ao[t1, j])
        if not (p_in > 0 and np.isfinite(p_in)):
            continue

        t_exit = -1
        p_out = np.nan
        exit_reason = mode
        is_mtm_tail = False

        if mode in ("H1_CLOSE", "H2_CLOSE", "H3_CLOSE", "H5_CLOSE"):
            h = int(mode[1])
            t_tgt = t1 + h
            if t_tgt >= T:
                t_tgt = T - 1
                is_mtm_tail = True
            for roll in range(16):
                tk = t_tgt + roll
                if tk >= T:
                    tk = T - 1
                    is_mtm_tail = True
                    if sc[tk, j]:
                        t_exit = tk
                        p_out = float(ac[tk, j])
                    break
                if sc[tk, j]:
                    t_exit = tk
                    p_out = float(ac[tk, j])
                    if roll > 0:
                        exit_reason = f"{mode}_DT_DEFER_{roll}"
                    break
        elif mode == "MA5_EXIT":
            t_tgt = min(T - 1, t1 + 10)
            for tk in range(t1 + 1, min(T, t1 + 11)):
                if sc[tk, j] and np.isfinite(ma5[tk, j]) and float(ac[tk, j]) < float(ma5[tk, j]):
                    t_tgt = tk
                    break
            if t_tgt == T - 1 and t1 + 10 >= T:
                is_mtm_tail = True
            for roll in range(16):
                tk = min(T - 1, t_tgt + roll)
                if sc[tk, j]:
                    t_exit = tk
                    p_out = float(ac[tk, j])
                    break
                if tk == T - 1:
                    break
        elif mode == "DYNAMIC_TREE":
            # Fast cut on T+2 open if T+1 closed weak & T+2 opens weak
            c_t1 = float(ac[t1, j])
            o_t1 = float(ao[t1, j])
            d1_weak = (c_t1 < o_t1 * 0.995) and (c_t1 < p_in * 0.99)
            t2 = t1 + 1
            if t2 < T and d1_weak and ht[t2, j] and (not one_dt[t2, j]):
                g_t2 = float(ao[t2, j]) / max(c_t1, 1e-6) - 1.0
                if g_t2 < -0.005:
                    t_exit = t2
                    p_out = float(ao[t2, j])
                    exit_reason = "DYN_FAST_CUT_OPEN"
            if t_exit < 0:
                peak_c = max(p_in, c_t1)
                immune_used = False
                for tk in range(t1 + 1, min(T, t1 + 13)):
                    if not ht[tk, j]:
                        continue
                    c_tk = float(ac[tk, j])
                    o_tk = float(ao[tk, j])
                    peak_c = max(peak_c, c_tk)
                    if not sc[tk, j]:
                        continue
                    if bool(zt[tk, j]):
                        continue
                    if (float(r1[tk, j]) >= 0.03) and (c_tk > o_tk) and (float(clv[tk, j]) >= 0.65):
                        continue
                    below_ma5 = np.isfinite(ma5[tk, j]) and (c_tk < float(ma5[tk, j]))
                    trail_hit = (peak_c >= p_in * 1.05) and (c_tk <= peak_c * 0.94)
                    max_day = (tk == min(T - 1, t1 + 12))
                    if below_ma5 or trail_hit or max_day:
                        if (not immune_used) and (c_tk > o_tk) and (float(r1[tk, j]) >= 0.0) and (not max_day):
                            immune_used = True
                            continue
                        t_exit = tk
                        p_out = c_tk
                        exit_reason = "DYN_TRAIL" if trail_hit else ("DYN_MA5" if below_ma5 else "DYN_MAXD")
                        if tk == T - 1 and t1 + 12 >= T:
                            is_mtm_tail = True
                        break
                if t_exit < 0:
                    # Fallback if still suspended/limit-down
                    for roll in range(min(T - 1, t1 + 12), T):
                        if sc[roll, j]:
                            t_exit = roll
                            p_out = float(ac[roll, j])
                            exit_reason = "DYN_DEFER"
                            break
        else:
            raise ValueError(f"Unknown exit mode: {mode}")

        if t_exit < 0 or not (p_out > 0 and np.isfinite(p_out)):
            continue

        gross_ret = p_out / p_in - 1.0
        # Intraday MFE from T+1..t_exit (for trap diagnostic only!)
        mfe_hi = float(np.nanmax(ah[t1 : t_exit + 1, j]))
        mfe_ret = (mfe_hi / p_in - 1.0) if np.isfinite(mfe_hi) else np.nan
        csi_ret = float(csi[t_exit] / csi[t0] - 1.0)
        rows.append((
            k_idx, t0, t1, t_exit, str(dates[t0]), str(dates[t1]), str(dates[t_exit]),
            str(tickers[j]), gross_ret, mfe_ret, csi_ret, exit_reason, is_mtm_tail
        ))

    if not rows:
        return pd.DataFrame(columns=[
            "sig_idx", "t0", "t1", "t_exit", "sig_date", "buy_date", "exit_date",
            "ticker", "gross_ret", "mfe_ret", "csi_ret", "exit_reason", "is_mtm_tail"
        ])
    return pd.DataFrame(rows, columns=[
        "sig_idx", "t0", "t1", "t_exit", "sig_date", "buy_date", "exit_date",
        "ticker", "gross_ret", "mfe_ret", "csi_ret", "exit_reason", "is_mtm_tail"
    ])


def _csi_period_ret(env: dict[str, Any], start_dt: str, end_dt: str, ex924: bool) -> float:
    dates = env["dates"]
    csi = env["csi300"]
    m = (dates >= start_dt) & (dates <= end_dt)
    idxs = np.flatnonzero(m)
    if len(idxs) < 2:
        return 0.0
    if not ex924:
        i0 = max(0, idxs[0] - 1)
        return float((csi[idxs[-1]] / csi[i0] - 1.0) * 100.0)
    # Compound daily CSI300 returns excluding 2024-09-24..2024-11-15
    nav = 1.0
    for idx in idxs:
        dt = str(dates[idx])
        if EX924_START <= dt <= EX924_END:
            continue
        if idx > 0:
            nav *= float(csi[idx] / csi[idx - 1])
    return float((nav - 1.0) * 100.0)


def _calc_trade_stats(r: np.ndarray, csi_r: np.ndarray) -> dict[str, Any]:
    n = len(r)
    if n == 0:
        return {"n": 0, "wr": 0.0, "plr": 0.0, "mean": 0.0, "med": 0.0, "nav": 1.0, "ex3_nav": 1.0, "mdd": 0.0, "trade_excess_mean": 0.0}
    wins = r[r > 0]
    losses = r[r <= 0]
    wr = float((r > 0).mean() * 100.0)
    if len(wins) and len(losses) and abs(losses.mean()) > 1e-9:
        plr = float(wins.mean() / abs(losses.mean()))
    elif len(wins):
        plr = 9.99
    else:
        plr = 0.0
    nav_arr = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.insert(nav_arr, 0, 1.0))[1:]
    mdd = float(np.min(nav_arr / peak - 1.0) * 100.0)
    r_ex3 = np.sort(r)[:-3] if n > 5 else r
    ex3_nav = float(np.prod(1.0 + r_ex3))
    ex_mean = float(np.mean(r - csi_r) * 100.0)
    return {
        "n": int(n),
        "wr": round(wr, 2),
        "plr": round(plr, 2),
        "mean": round(float(r.mean() * 100.0), 2),
        "med": round(float(np.median(r) * 100.0), 2),
        "nav": round(float(nav_arr[-1]), 3),
        "ex3_nav": round(ex3_nav, 3),
        "mdd": round(mdd, 2),
        "trade_excess_mean": round(ex_mean, 2),
    }


def eval_d15_full(
    env: dict[str, Any],
    df: pd.DataFrame,
    rank_col: str = "rank_score",
    cost_bps_list: tuple[int, ...] = (30, 50, 100, 120),
) -> dict[str, Any]:
    """Full D15 evaluation: EW by date + 1-slot sequential rotation across 6 periods & 4 slippage tiers."""
    out: dict[str, Any] = {}
    if df.empty:
        return {"empty": True, "raw_n": 0}

    # Global strict sequential 1-slot on FULL 5Y? Compute per window cleanly so IS/OOS/ex924 are isolated!
    for wname, s_dt, e_dt, ex924 in WINDOWS:
        m = (df["buy_date"] >= s_dt) & (df["buy_date"] <= e_dt)
        if ex924:
            m = m & (~((df["buy_date"] >= EX924_START) & (df["buy_date"] <= EX924_END)))
        sub = df[m].copy()
        csi_p_ret = _csi_period_ret(env, s_dt, e_dt, ex924)

        if sub.empty:
            out[wname] = {"raw_n": 0, "ew_days": 0, "csi300_ret": round(csi_p_ret, 2)}
            continue

        # 1. Date equal-weight gross & MFE
        sub["ex_gross"] = sub["gross_ret"] - sub["csi_ret"]
        day_grp = sub.groupby("buy_date", sort=True)
        ew_gross = day_grp["gross_ret"].mean().to_numpy(float)
        ew_csi = day_grp["csi_ret"].mean().to_numpy(float)
        ew_mfe = day_grp["mfe_ret"].mean().to_numpy(float)

        # 2. Strict 1-slot sequential rotation (buy_date > cur_exit_date)
        sub_s = sub.sort_values(["buy_date", rank_col, "ticker"], ascending=[True, False, True])
        picked_idx = []
        cur_exit = ""
        for bdt, grp in sub_s.groupby("buy_date", sort=True):
            if cur_exit and str(bdt) <= cur_exit:
                continue
            row0 = grp.iloc[0]
            picked_idx.append(row0.name)
            cur_exit = str(row0["exit_date"])
        slot_df = sub.loc[picked_idx].copy()

        w_res: dict[str, Any] = {
            "raw_n": int(len(sub)),
            "ew_days": int(len(ew_gross)),
            "gross_mean_raw": round(float(sub["gross_ret"].mean() * 100.0), 2),
            "gross_mean_ew": round(float(ew_gross.mean() * 100.0), 2),
            "mfe_mean_ew": round(float(np.nanmean(ew_mfe) * 100.0), 2),
            "csi300_ret": round(csi_p_ret, 2),
            "costs": {},
        }

        for bps in cost_bps_list:
            c_frac = bps / 10000.0
            net_raw = (1.0 + sub["gross_ret"].to_numpy(float)) * (1.0 - c_frac) - 1.0
            sub["_tmp_net"] = net_raw
            ew_net = sub.groupby("buy_date", sort=True)["_tmp_net"].mean().to_numpy(float)
            ew_wins = ew_net[ew_net > 0]
            ew_losses = ew_net[ew_net <= 0]
            ew_plr = float(ew_wins.mean() / abs(ew_losses.mean())) if (len(ew_wins) and len(ew_losses) and abs(ew_losses.mean()) > 1e-9) else (9.99 if len(ew_wins) else 0.0)

            slot_net = (1.0 + slot_df["gross_ret"].to_numpy(float)) * (1.0 - c_frac) - 1.0
            slot_csi = slot_df["csi_ret"].to_numpy(float)
            st = _calc_trade_stats(slot_net, slot_csi)
            st["slot_excess_total"] = round((st["nav"] - 1.0) * 100.0 - csi_p_ret, 2)

            w_res["costs"][f"{bps}bps"] = {
                "ew_net_mean": round(float(ew_net.mean() * 100.0), 2),
                "ew_wr": round(float((ew_net > 0).mean() * 100.0), 2),
                "ew_plr": round(ew_plr, 2),
                "ew_excess_mean": round(float((ew_net - ew_csi).mean() * 100.0), 2),
                "raw_wr": round(float((net_raw > 0).mean() * 100.0), 2),
                "slot": st,
            }
        out[wname] = w_res
    return out


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.clip(np.minimum.accumulate(q[::-1])[::-1], 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def scan_factors_pit(df: pd.DataFrame, factor_cols: list[str], ret_col: str = "net_030") -> pd.DataFrame:
    """Scan Spearman IC & IS-calibrated top-vs-bottom spread across IS, OOS, OOS_ex924, and Y25_26."""
    m_is = (df["buy_date"] >= "2021-01-01") & (df["buy_date"] <= "2023-12-31")
    m_oos = (df["buy_date"] >= "2024-01-01") & (df["buy_date"] <= "2026-11-30")
    m_ex = m_oos & (~((df["buy_date"] >= EX924_START) & (df["buy_date"] <= EX924_END)))
    m_25 = (df["buy_date"] >= "2025-01-01") & (df["buy_date"] <= "2026-11-30")

    rows = []
    for col in factor_cols:
        if col not in df.columns:
            continue
        x = pd.to_numeric(df[col], errors="coerce")
        y = pd.to_numeric(df[ret_col], errors="coerce")
        ok = x.notna() & y.notna()
        if ok.sum() < 40 or x[ok].nunique() < 2:
            continue
        ic_all, p_all = stats.spearmanr(x[ok], y[ok])

        def _ic(mask):
            sub_ok = ok & mask
            if sub_ok.sum() < 20 or x[sub_ok].nunique() < 2:
                return np.nan
            return float(stats.spearmanr(x[sub_ok], y[sub_ok])[0])

        ic_is = _ic(m_is)
        ic_oos = _ic(m_oos)
        ic_ex = _ic(m_ex)
        ic_25 = _ic(m_25)

        # Top vs Bottom half spread using IS median (strictly zero OOS leakage!)
        ok_is = ok & m_is
        med_is = float(x[ok_is].median()) if ok_is.sum() >= 20 else np.nan
        sp_is = sp_ex = sp_25 = np.nan
        if np.isfinite(med_is):
            is_hi = y[ok_is & (x > med_is)]
            is_lo = y[ok_is & (x <= med_is)]
            if len(is_hi) >= 10 and len(is_lo) >= 10:
                sp_is = float((is_hi.mean() - is_lo.mean()) * 100.0)
            ok_ex = ok & m_ex
            ex_hi = y[ok_ex & (x > med_is)]
            ex_lo = y[ok_ex & (x <= med_is)]
            if len(ex_hi) >= 10 and len(ex_lo) >= 10:
                sp_ex = float((ex_hi.mean() - ex_lo.mean()) * 100.0)
            ok_25 = ok & m_25
            y25_hi = y[ok_25 & (x > med_is)]
            y25_lo = y[ok_25 & (x <= med_is)]
            if len(y25_hi) >= 10 and len(y25_lo) >= 10:
                sp_25 = float((y25_hi.mean() - y25_lo.mean()) * 100.0)

        rows.append({
            "factor": col,
            "n_valid": int(ok.sum()),
            "ic_all": round(float(ic_all), 4),
            "p_all": float(p_all),
            "ic_is": round(ic_is, 4) if np.isfinite(ic_is) else np.nan,
            "ic_oos": round(ic_oos, 4) if np.isfinite(ic_oos) else np.nan,
            "ic_ex924": round(ic_ex, 4) if np.isfinite(ic_ex) else np.nan,
            "ic_25_26": round(ic_25, 4) if np.isfinite(ic_25) else np.nan,
            "sp_is_pct": round(sp_is, 2) if np.isfinite(sp_is) else np.nan,
            "sp_ex924_pct": round(sp_ex, 2) if np.isfinite(sp_ex) else np.nan,
            "sp_25_26_pct": round(sp_25, 2) if np.isfinite(sp_25) else np.nan,
        })
    res = pd.DataFrame(rows)
    if not res.empty:
        res["q_fdr"] = bh_fdr(res["p_all"].to_numpy(float))
        res = res.sort_values("q_fdr", ascending=True).reset_index(drop=True)
    return res

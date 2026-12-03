#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v2_eval.py
Evaluation library for Engine 3 V2:
- D15 Four Mandatory Checks across 8Y periods (20cm/10cm) and 30cm BSE window (2021-11-15..2026-09-08)
- Multi-benchmark excess returns: CSI300, CSI1000, and BJ Equal-Weight Index
- Friction stress matrix (30 / 50 / 80 / 100 / 120 / 150 bps)
- Strict IS(2021-2023) 30+ factor discovery + coverage drift audit
- V23.0 exact overlap & 0-squeeze-out empty-slot incremental backtest (supporting both EOD 14:55 and OPEN 09:25 entries)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

EX924_LO = "2024-09-24"
EX924_HI = "2024-11-15"

PERIODS_8Y = [
    ("ALL_8Y", "2018-04-03", "2026-12-01", False),
    ("PRE_18_20", "2018-04-03", "2020-12-31", False),
    ("IS_21_23", "2021-01-01", "2023-12-31", False),
    ("OOS_ALL", "2024-01-01", "2026-12-01", False),
    ("OOS_ex924", "2024-01-01", "2026-12-01", True),
    ("Y25_26", "2025-01-01", "2026-12-01", False),
    ("Y2026", "2026-01-01", "2026-12-01", False),
]

PERIODS_30CM = [
    ("ALL_30CM", "2021-11-15", "2026-09-08", False),
    ("IS_21_23", "2021-11-15", "2023-12-31", False),
    ("OOS_ALL", "2024-01-01", "2026-09-08", False),
    ("OOS_ex924", "2024-01-01", "2026-09-08", True),
    ("Y25_26", "2025-01-01", "2026-09-08", False),
    ("Y2026", "2026-01-01", "2026-09-08", False),
]

PERIODS_IR = [
    ("ALL_5Y", "2021-01-04", "2026-12-01", False),
    ("IS_21_23", "2021-01-04", "2023-12-31", False),
    ("OOS_ALL", "2024-01-01", "2026-12-01", False),
    ("OOS_ex924", "2024-01-01", "2026-12-01", True),
    ("Y25_26", "2025-01-01", "2026-12-01", False),
    ("Y2026", "2026-01-01", "2026-12-01", False),
]


def _calc_mdd(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    r = np.clip(rets, -0.99, 10.0)
    cv = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    return float(np.max((pk - cv) / pk) * 100.0)


def _plr(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    w = rets > 0
    aw = float(rets[w].mean()) if w.any() else 0.0
    al = float(-rets[~w].mean()) if (~w).any() else 0.0
    if al > 1e-9:
        return round(aw / al, 2)
    return 99.0 if aw > 0 else 0.0


def _idx_period_mult(dates: np.ndarray, idx_c: np.ndarray, lo: str, hi: str, ex924: bool) -> float:
    d_ret = np.zeros(len(dates), dtype=np.float64)
    d_ret[1:] = idx_c[1:] / np.maximum(idx_c[:-1], 1e-9) - 1.0
    pm = (dates >= lo) & (dates <= hi)
    if ex924:
        pm &= ~((dates >= EX924_LO) & (dates <= EX924_HI))
    if not pm.any():
        return 1.0
    return float(np.prod(1.0 + d_ret[pm]))


def eval_d15_series(
    df: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rk_col: str = "rk",
    bps_list: tuple[int, ...] = (30, 50, 80, 100, 120, 150),
    top_k: int = 1,
    periods: list[tuple[str, str, str, bool]] = PERIODS_8Y,
) -> dict[str, Any]:
    """
    Evaluate D15 metrics (Date Equal-Weight and 1-Slot Sequential Rotation) across periods & friction tiers.
    Requires columns: buy_ti, buy_date, code, j, `ret_col`, `ex_col`.
    """
    dates = d["dates"]
    csi300_c = d["csi300_c"]
    csi1000_c = d["csi1000_c"]
    bj_ew_idx = d["bj_ew_idx"]

    if df.empty:
        return {"empty": True}

    work = df[np.isfinite(df[ret_col]) & (df[ex_col] > df["buy_ti"])].copy()
    if work.empty:
        return {"empty": True}

    if rk_col not in work.columns:
        work[rk_col] = -work["cand_amt_wan"].fillna(5000.0) * 1e-5

    out: dict[str, Any] = {
        "n_raw": int(len(work)),
        "med_amt_wan": round(float(work["cand_amt_wan"].median()), 1) if "cand_amt_wan" in work else 0.0,
        "p25_amt_wan": round(float(work["cand_amt_wan"].quantile(0.25)), 1) if "cand_amt_wan" in work else 0.0,
        "med_fmv_yi": round(float(work["float_mv_yi"].median()), 1) if "float_mv_yi" in work else 0.0,
    }

    for bps in bps_list:
        cost = bps / 10000.0
        bkey = f"{bps}bps"
        out[bkey] = {}
        for pn, lo, hi, ex924 in periods:
            csi300_m = _idx_period_mult(dates, csi300_c, lo, hi, ex924)
            csi1000_m = _idx_period_mult(dates, csi1000_c, lo, hi, ex924)
            bj_m = _idx_period_mult(dates, bj_ew_idx, lo, hi, ex924)

            sub = work[(work["buy_date"] >= lo) & (work["buy_date"] <= hi)].copy()
            if ex924:
                sub = sub[~((sub["buy_date"] >= EX924_LO) & (sub["buy_date"] <= EX924_HI))]
            if sub.empty:
                out[bkey][pn] = {
                    "n_cand": 0, "ew_days": 0, "s1_n": 0,
                    "csi300_pct": round((csi300_m - 1.0) * 100.0, 2),
                    "bj_ew_pct": round((bj_m - 1.0) * 100.0, 2),
                }
                continue

            sub["net"] = (1.0 + sub[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0
            sub = sub.sort_values(["buy_ti", rk_col], ascending=[True, False])
            sub_k = sub.groupby("buy_ti", sort=True).head(top_k).copy()

            # 1) Date Equal-Weight
            ew_g = sub_k.groupby("buy_ti", sort=True)[ret_col].mean().to_numpy(float)
            ew_n = sub_k.groupby("buy_ti", sort=True)["net"].mean().to_numpy(float)
            ew_mult = float(np.prod(1.0 + ew_n))
            ew_ex3 = float(np.prod(1.0 + np.sort(ew_n)[:-3])) if len(ew_n) > 3 else 1.0

            # 2) 1-Slot Sequential Rotation (next buy_ti >= exit_ti + 1 for EOD/next-day clean non-overlap)
            # Note: if exited at EOD/close of ex_i, next EOD buy can occur at buy_ti >= ex_i (or >= ex_i+1 for open).
            # To stay strictly conservative (no same-day capital recycle across trades), enforce buy_ti >= ex_i + 1!
            s1_g, s1_n, s1_hold = [], [], []
            free_ti = -1
            for bti, grp in sub_k.groupby("buy_ti", sort=True):
                if int(bti) >= free_ti:
                    r0 = grp.iloc[0]
                    s1_g.append(float(r0[ret_col]))
                    s1_n.append(float(r0["net"]))
                    ex_i = int(r0[ex_col])
                    s1_hold.append(ex_i - int(bti))
                    free_ti = ex_i + 1
            s1_ga = np.asarray(s1_g, dtype=float)
            s1_na = np.asarray(s1_n, dtype=float)
            s1_mult = float(np.prod(1.0 + s1_na)) if len(s1_na) else 1.0
            s1_ex3 = float(np.prod(1.0 + np.sort(s1_na)[:-3])) if len(s1_na) > 3 else 1.0

            out[bkey][pn] = {
                "n_cand": int(len(sub)),
                "ew_days": int(len(ew_n)),
                "ew_gross_mean_pct": round(float(ew_g.mean()) * 100.0, 2),
                "ew_net_mean_pct": round(float(ew_n.mean()) * 100.0, 2),
                "ew_wr_pct": round(float((ew_n > 0).mean()) * 100.0, 1),
                "ew_plr": _plr(ew_n),
                "ew_mult": round(ew_mult, 4),
                "ew_ex3_mult": round(ew_ex3, 4),
                "ew_mdd_pct": round(_calc_mdd(ew_n), 2),
                "ew_excess_csi300_pp": round((ew_mult - csi300_m) * 100.0, 2),
                "ew_excess_bj_pp": round((ew_mult - bj_m) * 100.0, 2),
                "s1_n": int(len(s1_na)),
                "s1_gross_mean_pct": round(float(s1_ga.mean()) * 100.0, 2) if len(s1_ga) else 0.0,
                "s1_net_mean_pct": round(float(s1_na.mean()) * 100.0, 2) if len(s1_na) else 0.0,
                "s1_med_pct": round(float(np.median(s1_na)) * 100.0, 2) if len(s1_na) else 0.0,
                "s1_wr_pct": round(float((s1_na > 0).mean()) * 100.0, 1) if len(s1_na) else 0.0,
                "s1_plr": _plr(s1_na),
                "s1_mult": round(s1_mult, 4),
                "s1_ex3_mult": round(s1_ex3, 4),
                "s1_mdd_pct": round(_calc_mdd(s1_na), 2),
                "s1_avg_hold": round(float(np.mean(s1_hold)), 2) if s1_hold else 0.0,
                "s1_excess_csi300_pp": round((s1_mult - csi300_m) * 100.0, 2),
                "s1_excess_csi1000_pp": round((s1_mult - csi1000_m) * 100.0, 2),
                "s1_excess_bj_pp": round((s1_mult - bj_m) * 100.0, 2),
                "csi300_pct": round((csi300_m - 1.0) * 100.0, 2),
                "bj_ew_pct": round((bj_m - 1.0) * 100.0, 2),
            }
    return out


def discover_is_factors(
    df: pd.DataFrame,
    factor_specs: list[tuple[str, str, Any]],
    ret_col: str,
    is_lo: str = "2021-01-01",
    is_hi: str = "2023-12-31",
    oos_lo: str = "2024-01-01",
    oos_hi: str = "2026-12-01",
) -> list[dict[str, Any]]:
    """
    Scan 30+ structural indicators STRICTLY inside IS(2021-2023) with t-stat and win-rate spread,
    while only auditing OOS coverage drift (and reporting blind OOS directional check without fitting!).
    """
    from scipy import stats

    work = df[np.isfinite(df[ret_col])].copy()
    is_df = work[(work["buy_date"] >= is_lo) & (work["buy_date"] <= is_hi)]
    oos_df = work[(work["buy_date"] >= oos_lo) & (work["buy_date"] <= oos_hi) & (~((work["buy_date"] >= EX924_LO) & (work["buy_date"] <= EX924_HI)))]

    rows = []
    for fname, desc, fn in factor_specs:
        try:
            m_is = np.asarray(fn(is_df), dtype=bool)
            m_oos = np.asarray(fn(oos_df), dtype=bool)
        except Exception:
            continue
        n_t, n_f = int(m_is.sum()), int((~m_is).sum())
        cov_is = round(float(m_is.mean() * 100.0), 1) if len(m_is) else 0.0
        cov_oos = round(float(m_oos.mean() * 100.0), 1) if len(m_oos) else 0.0
        if n_t < 8 or n_f < 8:
            rows.append({
                "factor": fname, "desc": desc, "n_is_true": n_t, "n_is_false": n_f,
                "cov_is_pct": cov_is, "cov_oos_pct": cov_oos,
                "is_spread_pp": None, "t_stat": None,
            })
            continue
        r_t = is_df[ret_col].to_numpy(float)[m_is]
        r_f = is_df[ret_col].to_numpy(float)[~m_is]
        sp_is = float((r_t.mean() - r_f.mean()) * 100.0)
        t_val, p_val = stats.ttest_ind(r_t, r_f, equal_var=False)

        # Blind directional audit on OOS_ex924
        sp_oos = None
        if int(m_oos.sum()) >= 5 and int((~m_oos).sum()) >= 5:
            ro_t = oos_df[ret_col].to_numpy(float)[m_oos]
            ro_f = oos_df[ret_col].to_numpy(float)[~m_oos]
            sp_oos = round(float((ro_t.mean() - ro_f.mean()) * 100.0), 2)

        rows.append({
            "factor": fname,
            "desc": desc,
            "n_is_true": n_t,
            "n_is_false": n_f,
            "cov_is_pct": cov_is,
            "cov_oos_pct": cov_oos,
            "is_true_mean_pct": round(float(r_t.mean() * 100.0), 2),
            "is_false_mean_pct": round(float(r_f.mean() * 100.0), 2),
            "is_true_wr_pct": round(float((r_t > 0).mean() * 100.0), 1),
            "is_false_wr_pct": round(float((r_f > 0).mean() * 100.0), 1),
            "is_spread_pp": round(sp_is, 2),
            "t_stat": round(float(t_val), 2),
            "p_val": round(float(p_val), 4),
            "oos_blind_spread_pp": sp_oos,
        })
    rows.sort(key=lambda x: -abs(x["t_stat"]) if x["t_stat"] is not None else 999)
    return rows


def audit_v23_integration(
    df_picks: pd.DataFrame,
    d: dict[str, Any],
    v23_tr: pd.DataFrame,
    dr_v23: np.ndarray,
    bench_df: pd.DataFrame,
    meta_v23: dict[str, Any],
    ret_col: str,
    ex_col: str,
    buy_mode: str = "EOD",
    rk_col: str = "rk",
    bps_list: tuple[int, ...] = (50, 80, 100, 120),
    allow_roll_0925: bool = False,
    max_date: str | None = None,
) -> dict[str, Any]:
    """
    Zero-squeeze-out incremental test on top of V23.0 (282 trades, 2021-11-16..2026-11-16).
    Supports both EOD (14:55, marked at adj_close) and OPEN (09:25, marked at adj_open).
    If max_date is set (e.g. '2026-09-08' for 30cm BJ), evaluates V23 window up to max_date explicitly.
    """
    cal5_full = bench_df["date"].astype(str).str[:10].tolist()
    if max_date:
        valid_len = sum(1 for dt in cal5_full if dt <= max_date)
    else:
        valid_len = len(cal5_full)
    cal5 = cal5_full[:valid_len]
    dr_v23_sub = dr_v23[:valid_len].copy()
    d2i5 = {dt: i for i, dt in enumerate(cal5)}
    cal_arr = np.array(cal5, dtype="<U10")

    intra_set = set(meta_v23.get("intra_pot_dates", []))
    waits_set = set(meta_v23.get("v23_waits_dates", []))

    sub5 = df_picks[(df_picks["buy_date"] >= cal5[0]) & (df_picks["buy_date"] <= cal5[-1])].copy()
    sub5 = sub5[np.isfinite(sub5[ret_col]) & (sub5[ex_col] > sub5["buy_ti"])].copy()
    if rk_col not in sub5.columns:
        sub5[rk_col] = -sub5["cand_amt_wan"].fillna(5000.0) * 1e-5
    top1_5 = sub5.sort_values(["buy_ti", rk_col], ascending=[True, False]).groupby("buy_ti", sort=True).head(1).copy()

    v23_pairs = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): str(r.strategy) for r in v23_tr.itertuples(index=False)}
    top1_exact_hits = [
        {"buy_date": str(r.buy_date), "code": str(r.code), "v23_strategy": v23_pairs[(str(r.buy_date)[:10], str(r.code).zfill(6))]}
        for r in top1_5.itertuples(index=False)
        if (str(r.buy_date)[:10], str(r.code).zfill(6)) in v23_pairs
    ]

    v23_recs = v23_tr.to_dict("records")
    v23_day_status: dict[str, str] = {}
    v23_buys_by_dt: dict[str, list[dict]] = {}
    for tr in v23_recs:
        v23_buys_by_dt.setdefault(str(tr["buy_date"])[:10], []).append(tr)

    for i5, dt in enumerate(cal5):
        hold_cross = any(tr["bi"] < i5 and (tr["ei"] > i5 or (tr["ei"] == i5 and tr["exit_hhmm"] > 925)) for tr in v23_recs)
        roll_925 = any(tr["bi"] < i5 and tr["ei"] == i5 and tr["exit_hhmm"] <= 925 for tr in v23_recs)
        has_buy = (dt in v23_buys_by_dt) or (dt in waits_set) or (dt in intra_set)
        if hold_cross:
            v23_day_status[dt] = "C_HOLDING"
        elif has_buy:
            v23_day_status[dt] = "B_NEW_OR_WAIT"
        elif roll_925:
            v23_day_status[dt] = "A_ROLL_0925"
        else:
            v23_day_status[dt] = "A_PURE_CASH"

    dates = d["dates"]
    ht, ao, ac, oraw, dt_px = d["has_trade"], d["adj_open"], d["adj_close"], d["open_raw"], d["dt_px"]
    is_ldt = d["is_locked_dt"]
    top1_by_dt = {str(r.buy_date)[:10]: r for r in top1_5.itertuples(index=False)}
    allowed_st = {"A_PURE_CASH", "A_ROLL_0925"} if allow_roll_0925 else {"A_PURE_CASH"}
    status_counts = pd.Series([v23_day_status.get(str(r.buy_date)[:10], "OUT") for r in top1_5.itertuples(index=False)]).value_counts().to_dict() if len(top1_5) else {}

    res_by_bps = {}
    for bps in bps_list:
        c_buy = max(0.0, bps / 20000.0 - 0.00025)
        c_sell = bps / 20000.0 + 0.00025
        dr_comb = dr_v23_sub.copy()
        inserted = []
        n_preempted = 0
        n_ld_block = 0
        free_i5 = -1

        for i5, dt in enumerate(cal5):
            if i5 < free_i5:
                continue
            if v23_day_status.get(dt) not in allowed_st:
                continue
            r = top1_by_dt.get(dt)
            if r is None:
                continue
            bi_nf = int(r.buy_ti)
            ei_nf = int(getattr(r, ex_col))
            jj = int(r.j)
            p_in = float(ac[bi_nf, jj] if buy_mode == "EOD" else ao[bi_nf, jj])
            if not (p_in > 0 and np.isfinite(p_in)):
                continue
            if str(dates[ei_nf]) not in d2i5:
                continue

            actual_ei_nf = ei_nf
            preempted = False
            ld_blocked = False
            px_ex_override = None

            for tc in range(bi_nf + 1, ei_nf + 1):
                dt_c = str(dates[tc])
                if dt_c not in d2i5:
                    break
                if v23_day_status.get(dt_c) == "B_NEW_OR_WAIT" or (dt_c in v23_buys_by_dt):
                    sellable_o = bool(ht[tc, jj] and np.isfinite(ao[tc, jj]) and np.isfinite(dt_px[tc, jj]) and (oraw[tc, jj] > dt_px[tc, jj] + 0.005))
                    if sellable_o:
                        actual_ei_nf = tc
                        px_ex_override = float(ao[tc, jj])
                        preempted = True
                        break
                    else:
                        if dt_c in v23_buys_by_dt:
                            ld_blocked = True
                            break
                        if ht[tc, jj] and (not is_ldt[tc, jj]) and np.isfinite(ac[tc, jj]):
                            actual_ei_nf = tc
                            px_ex_override = float(ac[tc, jj])
                            preempted = True
                            break

            if ld_blocked:
                n_ld_block += 1
                continue

            end_i5 = d2i5[str(dates[actual_ei_nf])]
            sh = (1.0 / (1.0 + c_buy)) / p_in
            prev_eq = 1.0
            segs = []
            start_mtm = bi_nf + 1 if buy_mode == "EOD" else bi_nf
            for tc in range(start_mtm, actual_ei_nf + 1):
                ci = d2i5[str(dates[tc])]
                if tc < actual_ei_nf:
                    px_c = float(ac[tc, jj]) if (ht[tc, jj] and np.isfinite(ac[tc, jj])) else (prev_eq / sh)
                    eq_c = sh * px_c
                else:
                    if px_ex_override is not None:
                        px_ex = px_ex_override
                    else:
                        g_orig = float(getattr(r, ret_col))
                        px_ex = p_in * (1.0 + g_orig)
                    eq_c = sh * px_ex * (1.0 - c_sell)
                segs.append((ci, eq_c / prev_eq))
                prev_eq = eq_c

            for ci, mlt in segs:
                dr_comb[ci] = (1.0 + dr_comb[ci]) * mlt - 1.0

            net_r = prev_eq - 1.0
            if preempted:
                n_preempted += 1
            free_i5 = end_i5 + 1
            inserted.append({
                "buy_date": dt, "exit_date": str(dates[actual_ei_nf]), "code": str(r.code),
                "net_ret_pct": round(net_r * 100.0, 2), "preempted": preempted,
            })

        wins = {}
        for wn, lo, hi, ex924 in [
            ("FULL", cal5[0], cal5[-1], False),
            ("IS_21_23", cal5[0], "2023-12-31", False),
            ("OOS_ALL", "2024-01-01", cal5[-1], False),
            ("OOS_ex924", "2024-01-01", cal5[-1], True),
            ("Y25_26", "2025-01-01", cal5[-1], False),
        ]:
            m = (cal_arr >= lo) & (cal_arr <= hi)
            if ex924:
                m &= ~((cal_arr >= EX924_LO) & (cal_arr <= EX924_HI))
            ds, db = dr_comb[m], dr_v23_sub[m]
            nav_c, nav_b = float(np.prod(1.0 + ds)), float(np.prod(1.0 + db))
            mdd_c, mdd_b = _calc_mdd(ds), _calc_mdd(db)
            ins_w = [x["net_ret_pct"] / 100.0 for x in inserted if lo <= x["buy_date"] <= hi and (not ex924 or not (EX924_LO <= x["buy_date"] <= EX924_HI))]
            ins_a = np.asarray(ins_w, dtype=float)
            ex3_mult = (nav_c / nav_b) / float(np.prod(1.0 + np.maximum(np.sort(ins_a)[-min(3, len(ins_a)):], 0.0))) if len(ins_a) else 1.0
            wins[wn] = {
                "n_ins": int(len(ins_a)),
                "ins_wr_pct": round(float((ins_a > 0).mean() * 100.0), 1) if len(ins_a) else 0.0,
                "ins_mean_pct": round(float(ins_a.mean() * 100.0), 2) if len(ins_a) else 0.0,
                "mult_vs_v23": round(nav_c / max(1e-12, nav_b), 4),
                "ex3_mult_vs_v23": round(ex3_mult, 4),
                "mdd_pct": round(mdd_c, 2),
                "base_mdd_pct": round(mdd_b, 2),
                "delta_mdd_pp": round(mdd_c - mdd_b, 2),
            }
        res_by_bps[f"{bps}bps"] = {
            "n_inserted": len(inserted),
            "n_preempted": n_preempted,
            "n_ld_blocked": n_ld_block,
            "windows": wins,
            "trades_sample": inserted[:15],
        }

    return {
        "eval_window": f"{cal5[0]}..{cal5[-1]}",
        "n_cand_5y": int(len(sub5)),
        "n_top1_5y": int(len(top1_5)),
        "exact_hits_top1": len(top1_exact_hits),
        "v23_status_dist_top1": status_counts,
        "by_bps": res_by_bps,
    }

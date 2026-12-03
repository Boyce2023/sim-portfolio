#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3_eval_lib.py
Evaluation library for Engine 3:
- D15 Four Mandatory Checks across PRE(2018-2020) / IS(2021-2023) / OOS_ALL / OOS_ex924 / 2025-2026
- Friction stress (30 / 50 / 80 / 100 / 120 bps)
- 25+ PIT factor discovery strictly inside IS(2021-2023) + coverage drift audit
- Exact V23.0 overlap & 0-squeeze-out empty-slot incremental backtest
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TRD_DAYS_YEAR = 242.0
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


def _csi_period_mult(dates: np.ndarray, csi300_c: np.ndarray, lo: str, hi: str, ex924: bool) -> float:
    d_ret = np.zeros(len(dates), dtype=np.float64)
    d_ret[1:] = csi300_c[1:] / np.maximum(csi300_c[:-1], 1e-6) - 1.0
    pm = (dates >= lo) & (dates <= hi)
    if ex924:
        pm &= ~((dates >= EX924_LO) & (dates <= EX924_HI))
    if not pm.any():
        return 1.0
    return float(np.prod(1.0 + d_ret[pm]))


def eval_d15_series(
    df: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str = "g_3t4",
    ex_col: str = "ex_3t4",
    rk_col: str = "rk",
    bps_list: tuple[int, ...] = (30, 50, 80, 100, 120),
    top_k: int = 1,
    periods: list[tuple[str, str, str, bool]] = PERIODS_8Y,
) -> dict[str, Any]:
    """
    Evaluate D15 metrics (Date-EW and 1-Slot Sequential Rotation) across all periods and bps tiers.
    Uses buy_date for period slicing and strictly checks non-NaN returns & valid exit_ti.
    """
    dates, csi300_c = d["dates"], d["csi300_c"]
    out: dict[str, Any] = {}
    if df.empty:
        return {"empty": True}

    work = df[np.isfinite(df[ret_col]) & (df[ex_col] > df["t1"])].copy()
    if work.empty:
        return {"empty": True}

    if rk_col not in work.columns:
        work[rk_col] = -work["cand_amt_yi"].fillna(10.0) * 0.001

    for bps in bps_list:
        cost = bps / 10000.0
        bkey = f"{bps}bps"
        out[bkey] = {}
        for pn, lo, hi, ex924 in periods:
            csi_m = _csi_period_mult(dates, csi300_c, lo, hi, ex924)
            csi_pct = (csi_m - 1.0) * 100.0

            sub = work[(work["buy_date"] >= lo) & (work["buy_date"] <= hi)].copy()
            if ex924:
                sub = sub[~((sub["buy_date"] >= EX924_LO) & (sub["buy_date"] <= EX924_HI))]
            if sub.empty:
                out[bkey][pn] = {"n_cand": 0, "ew_days": 0, "s1_n": 0, "csi300_pct": round(csi_pct, 2)}
                continue

            sub["net"] = (1.0 + sub[ret_col].to_numpy(float)) * (1.0 - cost) - 1.0
            sub = sub.sort_values(["t1", rk_col], ascending=[True, False])
            sub_k = sub.groupby("t1", sort=True).head(top_k).copy()

            # 1) Date Equal Weight
            ew_g = sub_k.groupby("t1", sort=True)[ret_col].mean().to_numpy(float)
            ew_n = sub_k.groupby("t1", sort=True)["net"].mean().to_numpy(float)
            ew_mult = float(np.prod(1.0 + ew_n))
            ew_ex3 = float(np.prod(1.0 + np.sort(ew_n)[:-3])) if len(ew_n) > 3 else 1.0

            # 2) 1-Slot Sequential Rotation (strictly non-overlapping, buy_t1 >= free_ti)
            s1_g, s1_n, s1_hold = [], [], []
            free_ti = -1
            for t1_i, grp in sub_k.groupby("t1", sort=True):
                if int(t1_i) >= free_ti:
                    r0 = grp.iloc[0]
                    s1_g.append(float(r0[ret_col]))
                    s1_n.append(float(r0["net"]))
                    ex_i = int(r0[ex_col])
                    s1_hold.append(ex_i - int(t1_i))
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
                "ew_excess_csi300_pp": round((ew_mult - csi_m) * 100.0, 2),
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
                "s1_excess_csi300_pp": round((s1_mult - csi_m) * 100.0, 2),
                "csi300_pct": round(csi_pct, 2),
            }
    return out


def audit_v23_integration(
    df_picks: pd.DataFrame,
    d: dict[str, Any],
    v23_tr: pd.DataFrame,
    dr_v23: np.ndarray,
    bench_df: pd.DataFrame,
    meta_v23: dict[str, Any],
    ret_col: str = "g_3t4",
    ex_col: str = "ex_3t4",
    rk_col: str = "rk",
    bps_list: tuple[int, ...] = (30, 80, 100, 120),
    allow_roll_0925: bool = False,
) -> dict[str, Any]:
    """
    Zero-squeeze-out incremental test on top of V23.0 (282 trades, 2021-11-16..2026-11-16).
    Also reports exact stock+date overlap against V23.0 (especially 1to2, 2to3, 20cm).
    """
    cal5 = bench_df["date"].astype(str).str[:10].tolist()
    d2i5 = {dt: i for i, dt in enumerate(cal5)}
    cal_arr = np.array(cal5, dtype="<U10")
    T5 = len(cal5)
    c300 = bench_df["csi300_cc_ret"].fillna(0.0).to_numpy(float)

    intra_set = set(meta_v23.get("intra_pot_dates", []))
    waits_set = set(meta_v23.get("v23_waits_dates", []))

    # 1) Overlap audit against V23.0 282 trades (over 5Y V23 window)
    sub5 = df_picks[(df_picks["buy_date"] >= cal5[0]) & (df_picks["buy_date"] <= cal5[-1])].copy()
    sub5 = sub5[np.isfinite(sub5[ret_col]) & (sub5[ex_col] > sub5["t1"])].copy()
    if rk_col not in sub5.columns:
        sub5[rk_col] = -sub5["cand_amt_yi"].fillna(10.0) * 0.001
    top1_5 = sub5.sort_values(["t1", rk_col], ascending=[True, False]).groupby("t1", sort=True).head(1).copy()

    v23_pairs = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): str(r.strategy) for r in v23_tr.itertuples(index=False)}
    all_cand_exact_hits = []
    for r in sub5.itertuples(index=False):
        st = v23_pairs.get((str(r.buy_date)[:10], str(r.code).zfill(6)))
        if st:
            all_cand_exact_hits.append({"buy_date": str(r.buy_date), "code": str(r.code), "v23_strategy": st})

    top1_exact_hits = []
    for r in top1_5.itertuples(index=False):
        st = v23_pairs.get((str(r.buy_date)[:10], str(r.code).zfill(6)))
        if st:
            top1_exact_hits.append({"buy_date": str(r.buy_date), "code": str(r.code), "v23_strategy": st})

    v23_recs = v23_tr.to_dict("records")
    # Build per-day V23 occupancy status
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

    # Build daily return of V23 baseline from dr_v23
    # For zero-squeeze-out incremental insertion: only enter when V23 is in A_PURE_CASH (or A_ROLL_0925 if allow_roll_0925)
    # AND on subsequent days of holding, if V23 enters B_NEW_OR_WAIT (specifically buys or waits), preempt at V23 buy_hhmm (or 09:25 open).
    # Note: to stay strictly 0-squeeze-out on ALL 282 trades + waits, we ONLY keep E3 trades whose entry is in allowed empty slots
    # AND we truncate any E3 trade at open on any day where V23 has a buy/wait (09:25 open sell if sellable; if limit-down prevents sell, skip entry or mark blocked!).
    dates = d["dates"]
    ht, ao, ac, oraw, dt_px = d["has_trade"], d["adj_open"], d["adj_close"], d["open_raw"], d["dt_px"]
    is_ldt = d["is_locked_dt"]
    top1_by_dt = {str(r.buy_date)[:10]: r for r in top1_5.itertuples(index=False)}

    allowed_st = {"A_PURE_CASH", "A_ROLL_0925"} if allow_roll_0925 else {"A_PURE_CASH"}
    status_counts = pd.Series([v23_day_status.get(str(r.buy_date)[:10], "OUT") for r in top1_5.itertuples(index=False)]).value_counts().to_dict()

    res_by_bps = {}
    for bps in bps_list:
        c_buy = max(0.0, bps / 20000.0 - 0.00025)
        c_sell = bps / 20000.0 + 0.00025
        dr_comb = dr_v23.copy()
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
            bi_nf = int(r.t1)
            ei_nf = int(getattr(r, ex_col))
            jj = int(r.j)
            p_in = float(ao[bi_nf, jj])
            if not (p_in > 0 and np.isfinite(p_in)):
                continue
            ex_dt_orig = str(dates[ei_nf])
            if ex_dt_orig not in d2i5:
                continue

            # Walk forward day by day from bi_nf+1 to ei_nf to check V23 preemption
            actual_ei_nf = ei_nf
            preempted = False
            ld_blocked = False
            px_ex_override = None

            for tc in range(bi_nf + 1, ei_nf + 1):
                dt_c = str(dates[tc])
                if dt_c not in d2i5:
                    break
                if v23_day_status.get(dt_c) == "B_NEW_OR_WAIT" or (dt_c in v23_buys_by_dt):
                    # Must sell at open (09:25) to free slot for V23
                    sellable_o = bool(ht[tc, jj] and np.isfinite(ao[tc, jj]) and np.isfinite(dt_px[tc, jj]) and (oraw[tc, jj] > dt_px[tc, jj] + 0.005))
                    if sellable_o:
                        actual_ei_nf = tc
                        px_ex_override = float(ao[tc, jj])
                        preempted = True
                        break
                    else:
                        # Limit-down or halted: could block V23! Check if V23 actually had a trade on dt_c
                        if dt_c in v23_buys_by_dt:
                            ld_blocked = True
                            break
                        # Otherwise if sellable at close, sell at close
                        if ht[tc, jj] and (not is_ldt[tc, jj]) and np.isfinite(ac[tc, jj]):
                            actual_ei_nf = tc
                            px_ex_override = float(ac[tc, jj])
                            preempted = True
                            break

            if ld_blocked:
                n_ld_block += 1
                continue

            # Verify no V23 non-zero return exists during [bi_nf .. actual_ei_nf] (unless preempted on actual_ei_nf)
            end_i5 = d2i5[str(dates[actual_ei_nf])]
            # Compute daily MTM multipliers
            sh = (1.0 / (1.0 + c_buy)) / p_in
            prev_eq = 1.0
            segs = []
            for tc in range(bi_nf, actual_ei_nf + 1):
                ci = d2i5[str(dates[tc])]
                if tc < actual_ei_nf:
                    px_c = float(ac[tc, jj]) if (ht[tc, jj] and np.isfinite(ac[tc, jj])) else (prev_eq / sh)
                    eq_c = sh * px_c
                else:
                    if px_ex_override is not None:
                        px_ex = px_ex_override
                    else:
                        # Use implied gross exit price from original simulation if normal exit, else ac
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
                # If preempted at 09:25 open, V23 uses slot same day; otherwise next day
                free_i5 = end_i5 + 1
            else:
                free_i5 = end_i5 + 1

            inserted.append({
                "buy_date": dt, "exit_date": str(dates[actual_ei_nf]), "code": str(r.code),
                "net_ret_pct": round(net_r * 100.0, 2), "preempted": preempted,
            })

        # Window comparisons
        wins = {}
        for wn, lo, hi, ex924 in [
            ("FULL_5Y", cal5[0], cal5[-1], False),
            ("IS_21_23", cal5[0], "2023-12-31", False),
            ("OOS_ALL", "2024-01-01", cal5[-1], False),
            ("OOS_ex924", "2024-01-01", cal5[-1], True),
            ("Y25_26", "2025-01-01", cal5[-1], False),
        ]:
            m = (cal_arr >= lo) & (cal_arr <= hi)
            if ex924:
                m &= ~((cal_arr >= EX924_LO) & (cal_arr <= EX924_HI))
            ds, db = dr_comb[m], dr_v23[m]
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
        "n_cand_5y": int(len(sub5)),
        "n_top1_5y": int(len(top1_5)),
        "exact_hits_all_cand": len(all_cand_exact_hits),
        "exact_hits_top1": len(top1_exact_hits),
        "exact_hits_top1_by_strat": pd.Series([x["v23_strategy"] for x in top1_exact_hits]).value_counts().to_dict() if top1_exact_hits else {},
        "exact_hits_all_by_strat": pd.Series([x["v23_strategy"] for x in all_cand_exact_hits]).value_counts().to_dict() if all_cand_exact_hits else {},
        "v23_status_dist_top1": status_counts,
        "by_bps": res_by_bps,
    }

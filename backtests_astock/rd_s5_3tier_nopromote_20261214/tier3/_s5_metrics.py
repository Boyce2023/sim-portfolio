#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s5_metrics.py — 8-window + 4-bucket regime evaluators, marginal universality & 3-tier switch."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from _s5_common import (
    REGIME_BUCKETS, calc_120bps_daily_nav, compute_universal_trade_stats,
    eg5, fe, stitch_y3,
)


def get_8_windows(hi_l: str) -> list[tuple[str, str, str, str]]:
    return [
        ("P1a_21_24Q3", "M2", "2021-11-16", "2024-09-23"),
        ("P1b_24Q4_924", "M2", "2024-09-24", "2024-12-31"),
        ("Y3_24_26", "Y3", "2024-01-01", hi_l),
        ("P2_2025", "M3", "2025-02-13", "2025-12-31"),
        ("P3_2026_OOS", "M3", "2026-01-01", hi_l),
        ("P4_26H2", "M3", "2026-07-01", hi_l),
        ("M2_Hist9S", "M2", "2021-11-16", "2024-12-31"),
        ("M3_Live2Y", "M3", "2025-02-13", hi_l),
    ]


def eval_window_ext(
    r_res: dict[str, Any], lo: str, hi: str,
    mkt_amt_t: dict[str, float], prev_all: dict[str, str],
    tdf_for_120: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Extended window metrics including DEW, exTop1_DEW, median, PLR, MDD, 80x/120x, HS300, by_sid."""
    base_m = eg5.eval_window_metrics(r_res, lo, hi, mkt_amt_t, prev_all)
    if tdf_for_120 is not None:
        r_tmp = {**r_res, "tdf": tdf_for_120}
        nav120, mdd120 = calc_120bps_daily_nav(r_tmp, lo, hi)
        c300 = float(base_m["c300_x"])
        base_m["nav_120x"] = nav120
        base_m["mdd_120%"] = mdd120
        base_m["geo_ex300_120x"] = round(nav120 / c300, 2) if c300 > 0 else np.nan
    tdf = r_res["tdf"]
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)].copy() if not tdf.empty else pd.DataFrame()
    u = compute_universal_trade_stats(sub)
    base_m["exTop1_dew%"] = u["exTop1_dew%"]
    base_m["median%"] = u["median%"]
    return base_m


def eval_all_8_windows(state: dict[str, Any], r2: dict[str, Any], r3: dict[str, Any]) -> dict[str, dict[str, Any]]:
    base = state["ctx"]["base"]
    mkt_amt_t, prev_all = base["raw_pit"]["mkt_amt_t"], base["prev_all"]
    ry3 = stitch_y3(r2, r3)
    tdf_all_120 = pd.concat([r2["tdf"], r3["tdf"]], ignore_index=True)
    out: dict[str, dict[str, Any]] = {}
    for lbl, ep, lo, hi in get_8_windows(state["hi_l"]):
        if ep == "M2":
            out[lbl] = eval_window_ext(r2, lo, hi, mkt_amt_t, prev_all)
        elif ep == "Y3":
            out[lbl] = eval_window_ext(ry3, lo, hi, mkt_amt_t, prev_all, tdf_for_120=tdf_all_120)
        else:
            out[lbl] = eval_window_ext(r3, lo, hi, mkt_amt_t, prev_all)
    return out


def eval_regime_4buckets(
    r2: dict[str, Any], r3: dict[str, Any],
    mkt_amt_t: dict[str, float], prev_all: dict[str, str], scope: str = "5Y",
) -> dict[str, dict[str, Any]]:
    """Compute 4-tier T-1 turnover bucket stats (<1.3T, [1.3,1.7), [1.7,2.0), >=2.0T) on 5Y / Y3 / M3."""
    if scope == "M3":
        cal = np.asarray(r3["cal"], dtype="<U10")
        dr, c3 = np.asarray(r3["dr"], float), np.asarray(r3["c300"], float)
        tdf = r3["tdf"].copy()
    elif scope == "Y3":
        ry3 = stitch_y3(r2, r3)
        cal, dr, c3, tdf = ry3["cal"], ry3["dr"], ry3["c300"], ry3["tdf"].copy()
    else:
        cal = np.concatenate([np.asarray(r2["cal"], dtype="<U10"), np.asarray(r3["cal"], dtype="<U10")])
        dr = np.concatenate([np.asarray(r2["dr"], float), np.asarray(r3["dr"], float)])
        c3 = np.concatenate([np.asarray(r2["c300"], float), np.asarray(r3["c300"], float)])
        tdf = pd.concat([r2["tdf"], r3["tdf"]], ignore_index=True)

    c_amts = np.array([mkt_amt_t.get(prev_all.get(str(d), ""), np.nan) for d in cal], dtype=float)
    if not tdf.empty:
        tdf["amt_t1_T"] = [mkt_amt_t.get(prev_all.get(str(d)[:10], ""), np.nan) for d in tdf["buy_date"]]
        tdf["ret_120"] = (1.0 + tdf["net_ret"].to_numpy(float)) / 0.992 * 0.988 - 1.0
    else:
        tdf["amt_t1_T"] = []
        tdf["ret_120"] = []
    d2i = {str(d): i for i, d in enumerate(cal)}

    out: dict[str, dict[str, Any]] = {}
    for bname, lo_t, hi_t in REGIME_BUCKETS:
        mc = np.isfinite(c_amts) & (c_amts >= lo_t) & (c_amts < hi_t)
        cal_dr80 = float(np.prod(1.0 + dr[mc])) if mc.any() else 1.0
        cal_c300 = float(np.prod(1.0 + c3[mc])) if mc.any() else 1.0
        sub = tdf[np.isfinite(tdf["amt_t1_T"]) & (tdf["amt_t1_T"] >= lo_t) & (tdf["amt_t1_T"] < hi_t)].copy()
        u = compute_universal_trade_stats(sub)
        if not sub.empty:
            r80 = sub["net_ret"].to_numpy(float)
            r120 = sub["ret_120"].to_numpy(float)
            nav80 = float(np.prod(1.0 + r80))
            nav120 = float(np.prod(1.0 + r120))
            cv80 = np.cumprod(1.0 + r80)
            pk80 = np.maximum.accumulate(np.concatenate([[1.0], cv80]))[1:]
            mdd80 = float(np.min(cv80 / pk80 - 1.0) * 100.0)
            cv120 = np.cumprod(1.0 + r120)
            pk120 = np.maximum.accumulate(np.concatenate([[1.0], cv120]))[1:]
            mdd120 = float(np.min(cv120 / pk120 - 1.0) * 100.0)
            # Matched holding-window HS300 return per trade
            c3_tr = []
            for bd, ed in zip(sub["buy_date"].astype(str).str[:10], sub["exit_date"].astype(str).str[:10]):
                i0, i1 = d2i.get(bd), d2i.get(ed)
                if i0 is not None and i1 is not None and i1 >= i0:
                    c3_tr.append(float(np.prod(1.0 + c3[i0 : i1 + 1])))
            tr_c300 = float(np.prod(c3_tr)) if c3_tr else 1.0
            by_sid = {}
            for sid, sg in sub.groupby("sid"):
                sr = sg["net_ret"].to_numpy(float)
                sw, sl = sr[sr > 0], sr[sr <= 0]
                splr = float(sw.mean() / abs(sl.mean())) if len(sw) and len(sl) and abs(sl.mean()) > 1e-12 else (99.9 if len(sw) else 0.0)
                by_sid[str(sid)] = {
                    "n": int(len(sr)), "wr%": round(float((sr > 0).mean() * 100.0), 1),
                    "avg%": round(float(sr.mean() * 100.0), 2), "med%": round(float(np.median(sr) * 100.0), 2),
                    "plr": round(splr, 2), "nav80x": round(float(np.prod(1.0 + sr)), 3),
                    "bl7%": round(float((sr < -0.07).mean() * 100.0), 1),
                }
        else:
            nav80, nav120, mdd80, mdd120, tr_c300, by_sid = 1.0, 1.0, 0.0, 0.0, 1.0, {}

        out[bname] = {
            **u,
            "cal_tdays": int(mc.sum()),
            "nav_80x": round(nav80, 2),
            "nav_120x": round(nav120, 2),
            "mdd_80%": round(mdd80, 2),
            "mdd_120%": round(mdd120, 2),
            "trade_c300_x": round(tr_c300, 4),
            "trade_ex300_80x": round(nav80 / max(tr_c300, 1e-9), 2),
            "trade_ex300_120x": round(nav120 / max(tr_c300, 1e-9), 2),
            "cal_dr80_x": round(cal_dr80, 2),
            "cal_c300_x": round(cal_c300, 4),
            "cal_ex300_80x": round(cal_dr80 / max(cal_c300, 1e-9), 2),
            "by_sid": by_sid,
        }
    return out


def eval_marginal_universality(
    base_tdf: pd.DataFrame, var_tdf: pd.DataFrame, lo: str, hi: str,
) -> dict[str, Any]:
    """Compute exact drop_n/mean/wr/loss_ratio (neg & <base_median) and add_n/mean on [lo, hi]."""
    def _to_map(df: pd.DataFrame) -> dict[tuple[str, str, str], float]:
        if df is None or df.empty:
            return {}
        sub = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)]
        return {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): float(r.net_ret) for r in sub.itertuples(index=False)}

    bm, vm = _to_map(base_tdf), _to_map(var_tdf)
    b_med = float(np.median(list(bm.values()))) if bm else 0.0
    drops = np.array([bm[k] for k in sorted(set(bm) - set(vm))], dtype=float)
    adds = np.array([vm[k] for k in sorted(set(vm) - set(bm))], dtype=float)
    dn, an = int(len(drops)), int(len(adds))
    d_neg = int((drops <= 0.0).sum()) if dn else 0
    d_subm = int((drops < b_med).sum()) if dn else 0
    return {
        "drop_n": dn,
        "drop_mean%": round(float(drops.mean() * 100.0), 2) if dn else 0.0,
        "drop_wr%": round(float((drops > 0).mean() * 100.0), 1) if dn else 0.0,
        "drop_neg_cnt": d_neg,
        "drop_loss_ratio": f"{d_neg}/{dn}" if dn else "0/0",
        "drop_loss_pct": round(100.0 * d_neg / dn, 1) if dn else 0.0,
        "drop_submed_cnt": d_subm,
        "drop_submed_ratio": f"{d_subm}/{dn}" if dn else "0/0",
        "add_n": an,
        "add_mean%": round(float(adds.mean() * 100.0), 2) if an else 0.0,
        "add_wr%": round(float((adds > 0).mean() * 100.0), 1) if an else 0.0,
    }


def apply_3tier_switch(
    delta: np.ndarray, keep_mask: np.ndarray | None,
    dts_buy: np.ndarray, amt_t1_T: np.ndarray, track: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply single threshold (1.2T..2.1T), ALL_TIME, ERA_2025P, or 3-tier progressive switch."""
    d = np.asarray(delta, dtype=float)
    km = None if keep_mask is None else np.asarray(keep_mask, dtype=bool)
    if track == "ALL_TIME":
        return d, km
    if track == "ERA_2025P":
        act = np.asarray(dts_buy, dtype="<U10") >= "2025-01-01"
        return np.where(act, d, 0.0), (None if km is None else np.where(act, km, True))
    if track.startswith("AMT_") and track.endswith("T"):
        # e.g. AMT_13T -> 1.3, AMT_17T -> 1.7, AMT_20T -> 2.0
        thr_t = float(track[4:-1]) / 10.0
        act = np.isfinite(amt_t1_T) & (amt_t1_T >= thr_t)
        return np.where(act, d, 0.0), (None if km is None else np.where(act, km, True))
    if track in ("T3_PROG_05_10_15", "T3_PROG_05_10_10", "T3_PROG_00_10_15", "T3_PROG_05_10_VETO"):
        b1 = np.isfinite(amt_t1_T) & (amt_t1_T >= 1.3) & (amt_t1_T < 1.7)
        b2 = np.isfinite(amt_t1_T) & (amt_t1_T >= 1.7) & (amt_t1_T < 2.0)
        b3 = np.isfinite(amt_t1_T) & (amt_t1_T >= 2.0)
        w1 = 0.0 if track == "T3_PROG_00_10_15" else 0.5
        w2 = 1.0
        w3 = 1.0 if track == "T3_PROG_05_10_10" else 1.5
        wt = np.where(b3, w3, np.where(b2, w2, np.where(b1, w1, 0.0)))
        d_out = d * wt
        if km is None:
            if track == "T3_PROG_05_10_VETO":
                # Promote hard veto when >=2.0T on any negative penalty hit (d < 0)
                km_out = np.where(b3 & (d < 0), False, True)
            else:
                km_out = None
        else:
            act_km = (b2 | b3) if track == "T3_PROG_00_10_15" else (b1 | b2 | b3)
            km_out = np.where(act_km, km, True)
            if track == "T3_PROG_05_10_VETO":
                # Keep soft penalty in [1.3, 1.7), full veto in >=1.7T
                km_out = np.where(b2 | b3, km, True)
        return d_out, km_out
    raise ValueError(f"Unknown 3-tier switch track: {track}")

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_pb_eval.py — Causal exit simulation, D15 metrics, M3 empty-day overlap & raw benchmarks."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from _pb_data import ERAS, M3_LEDGER


def sim_trade_exits(d: dict[str, Any], i: int) -> dict[str, Any] | None:
    """Simulate D2, D3, ZTRide from T0 open (index i) with exact is_dt sell deferral."""
    n = len(d["dts"])
    if i <= 0 or i >= n - 1:
        return None
    op_lim = 0.195 if d["is_20"] else 0.095
    if d["is_st"][i - 1] or d["is_st"][i] or d["ldays"][i - 1] <= 20:
        return None
    if d["op"][i] <= 0 or d["cl"][i] <= 0 or d["amt"][i] <= 0 or d["ao"][i] <= 0:
        return None
    if (d["is_yz"][i] and d["is_zt"][i]) or d["op_r"][i] >= op_lim:
        return None
    if d["is_yz"][i] and d["is_dt"][i]:
        return None

    ao = float(d["ao"][i])
    ac, is_zt, is_yz, is_dt, dts = d["ac"], d["is_zt"], d["is_yz"], d["is_dt"], d["dts"]

    def _run_horizon(base_ep: int) -> tuple[str, int, float, float, bool]:
        ep = min(base_ep, n - 1)
        deferred = False
        if bool(is_dt[ep]) and ep < n - 1:
            deferred = True
            kd = ep + 1
            while kd < n - 1 and (bool(is_yz[kd]) and bool(is_dt[kd])):
                kd += 1
            ep = kd
            e_adj = float(d["ao"][ep]) if d["ao"][ep] > 0 else float(ac[ep])
            e_hh = 925
        else:
            e_adj = float(ac[ep])
            e_hh = 1500
        gross = e_adj / ao
        r80 = gross * (1.0 - 0.0080) - 1.0
        r30 = gross * (1.0 - 0.0030) - 1.0
        return dts[ep], e_hh, float(r80), float(r30), deferred

    # D2: T+1 close; D3: T+2 close; ZTRide: hold while T0.. continues ZT
    ep_zt = i + 1
    if bool(is_zt[i]):
        while ep_zt < n - 1 and bool(is_zt[ep_zt]):
            ep_zt += 1

    ed2, eh2, r80_2, r30_2, def2 = _run_horizon(i + 1)
    ed3, eh3, r80_3, r30_3, def3 = _run_horizon(i + 2)
    edz, ehz, r80_z, r30_z, defz = _run_horizon(ep_zt)
    if not (np.isfinite(r80_2) and np.isfinite(r80_3) and np.isfinite(r80_z)):
        return None
    return {
        "buy_date": dts[i], "code6": d["c6"], "name": d["name"], "is_20": int(d["is_20"]),
        "open_ret": float(d["op_r"][i]), "t_is_zt": int(bool(is_zt[i])),
        "t1_amt_yi": float(d["amt"][i - 1]), "t1_ret": float(d["ret"][i - 1]),
        "ed_d2": ed2, "eh_d2": eh2, "r80_d2": r80_2, "r30_d2": r30_2, "def_d2": int(def2),
        "ed_d3": ed3, "eh_d3": eh3, "r80_d3": r80_3, "r30_d3": r30_3, "def_d3": int(def3),
        "ed_zt": edz, "eh_zt": ehz, "r80_zt": r80_z, "r30_zt": r30_z, "def_zt": int(defz),
    }


def _c300_mult(c3_px: dict[str, float], d2prev: dict[str, str], cal_era: list[str]) -> float:
    if not cal_era:
        return 1.0
    p0 = d2prev.get(cal_era[0], cal_era[0])
    p1 = cal_era[-1]
    if p0 in c3_px and p1 in c3_px and c3_px[p0] > 0:
        return float(c3_px[p1] / c3_px[p0])
    return 1.0


def eval_d15_horizon(
    df: pd.DataFrame,
    horizon: str,
    cal_all: list[str],
    c3_px: dict[str, float],
    d2prev: dict[str, str],
    rank_col: str = "t1_amt_yi",
    extra_filter: pd.Series | None = None,
) -> list[dict[str, Any]]:
    """Compute D15 metrics across all 4 eras for a given horizon (d2 / d3 / zt)."""
    ed_c, eh_c = f"ed_{horizon}", f"eh_{horizon}"
    r8_c, r3_c = f"r80_{horizon}", f"r30_{horizon}"
    sub0 = df[extra_filter] if extra_filter is not None else df
    rows = []
    for era, lo, hi in ERAS:
        cal_era = [d for d in cal_all if lo <= d <= hi]
        c3x = _c300_mult(c3_px, d2prev, cal_era)
        sub = sub0[(sub0["buy_date"] >= lo) & (sub0["buy_date"] <= hi)]
        if sub.empty:
            rows.append({
                "era": era, "horizon": horizon, "n_raw": 0, "days": 0,
                "wr%": 0.0, "raw_avg%": 0.0, "dew_avg%": 0.0, "dew_wr%": 0.0,
                "plr": 0.0, "bl7%": 0.0, "n_slot": 0, "slot_wr%": 0.0,
                "slot_avg%": 0.0, "nav80x": 1.0, "nav30x": 1.0, "ex3_80x": 1.0,
                "mdd80%": 0.0, "c300x": round(c3x, 4), "geo_ex300_x": round(1.0 / c3x, 3),
                "arith_ex300_pp": round((1.0 - c3x) * 100.0, 2),
            })
            continue
        r8 = sub[r8_c].to_numpy(float)
        g_day = sub.groupby("buy_date")[r8_c].mean() * 100.0
        w, l = r8[r8 > 0], r8[r8 <= 0]
        plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) else (99.0 if len(w) else 0.0)

        # Single-slot: pick highest rank_col per buy_date; wait until exit completes
        top1 = sub.sort_values(["buy_date", rank_col], ascending=[True, False]).drop_duplicates("buy_date", keep="first")
        taken, cur_ed, cur_eh = [], "", 0
        for row in top1.itertuples(index=False):
            bd = row.buy_date
            if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and cur_eh <= 925):
                taken.append((getattr(row, r8_c), getattr(row, r3_c)))
                cur_ed, cur_eh = str(getattr(row, ed_c))[:10], int(getattr(row, eh_c))
        rs8 = np.array([x[0] for x in taken], dtype=float)
        rs3 = np.array([x[1] for x in taken], dtype=float)
        eq8 = np.cumprod(1.0 + rs8)
        pk8 = np.maximum.accumulate(np.concatenate([[1.0], eq8]))[1:]
        mdd = float(np.min(eq8 / pk8 - 1.0) * 100.0) if len(eq8) else 0.0
        nav8 = float(eq8[-1]) if len(eq8) else 1.0
        nav3 = float(np.prod(1.0 + rs3)) if len(rs3) else 1.0
        ex3 = float(nav8 / max(float(np.prod(1.0 + np.sort(rs8)[-3:])), 1e-9)) if len(rs8) > 3 else 1.0

        rows.append({
            "era": era, "horizon": horizon, "n_raw": int(len(sub)), "days": int(len(g_day)),
            "wr%": round(float((r8 > 0).mean() * 100.0), 1),
            "raw_avg%": round(float(r8.mean() * 100.0), 2),
            "dew_avg%": round(float(g_day.mean()), 2),
            "dew_wr%": round(float((g_day > 0).mean() * 100.0), 1),
            "plr": round(plr, 2),
            "bl7%": round(float((r8 <= -0.07).mean() * 100.0), 1),
            "n_slot": int(len(rs8)),
            "slot_wr%": round(float((rs8 > 0).mean() * 100.0), 1),
            "slot_avg%": round(float(rs8.mean() * 100.0), 2),
            "nav80x": round(nav8, 2),
            "nav30x": round(nav3, 2),
            "ex3_80x": round(ex3, 2),
            "mdd80%": round(mdd, 2),
            "c300x": round(c3x, 4),
            "geo_ex300_x": round(nav8 / max(c3x, 1e-9), 2),
            "arith_ex300_pp": round((nav8 - c3x) * 100.0, 1),
        })
    return rows


def load_m3_empty_days(cal_all: list[str]) -> tuple[set[str], set[str]]:
    """Return M3 empty days on 2025-02-13..2026-12-03 (idle_day & open_idle_0925)."""
    cal_m3 = [d for d in cal_all if "2025-02-13" <= d <= "2026-12-03"]
    d2i = {d: idx for idx, d in enumerate(cal_m3)}
    s44 = pd.read_csv(M3_LEDGER)
    m3 = s44[s44["model"] == "M3_FINAL_S44_CLEAN_Tier0SZ"]
    busy = np.zeros(len(cal_m3), dtype=bool)
    busy_0925 = np.zeros(len(cal_m3), dtype=bool)
    for r in m3.itertuples(index=False):
        i0, i1 = d2i[str(r.buy_date)[:10]], d2i[str(r.exit_date)[:10]]
        end = i1 if int(r.exit_hhmm) > 925 else max(i0, i1 - 1)
        busy[i0 : end + 1] = True
        s0 = i0 if int(r.buy_hhmm) <= 925 else i0 + 1
        if s0 <= end:
            busy_0925[s0 : end + 1] = True
    empty_main = {cal_m3[idx] for idx in range(len(cal_m3)) if not busy[idx]}
    empty_0925 = {cal_m3[idx] for idx in range(len(cal_m3)) if not busy_0925[idx]}
    return empty_main, empty_0925


def eval_m3_overlap(
    df: pd.DataFrame, horizon: str, empty_main: set[str], empty_0925: set[str], rank_col: str = "t1_amt_yi",
) -> dict[str, Any]:
    """Evaluate how many signals fall on S4.4 M3 empty days & their standalone performance."""
    sub_live = df[(df["buy_date"] >= "2025-02-13") & (df["buy_date"] <= "2026-12-03")]
    sub_emp = sub_live[sub_live["buy_date"].isin(empty_main)]
    sub_0925 = sub_live[sub_live["buy_date"].isin(empty_0925)]
    r8_c, r3_c = f"r80_{horizon}", f"r30_{horizon}"
    ed_c, eh_c = f"ed_{horizon}", f"eh_{horizon}"

    def _stats(s: pd.DataFrame, prefix: str) -> dict[str, Any]:
        if s.empty:
            return {f"{prefix}_n": 0, f"{prefix}_days": 0, f"{prefix}_wr%": 0.0, f"{prefix}_dew%": 0.0, f"{prefix}_nav80x": 1.0, f"{prefix}_bl7%": 0.0}
        r8 = s[r8_c].to_numpy(float)
        gd = s.groupby("buy_date")[r8_c].mean() * 100.0
        top1 = s.sort_values(["buy_date", rank_col], ascending=[True, False]).drop_duplicates("buy_date", keep="first")
        taken, cur_ed, cur_eh = [], "", 0
        for row in top1.itertuples(index=False):
            if (not cur_ed) or (row.buy_date > cur_ed) or (row.buy_date == cur_ed and cur_eh <= 925):
                taken.append(getattr(row, r8_c))
                cur_ed, cur_eh = str(getattr(row, ed_c))[:10], int(getattr(row, eh_c))
        rs = np.array(taken, dtype=float)
        return {
            f"{prefix}_n": int(len(s)), f"{prefix}_days": int(len(gd)),
            f"{prefix}_wr%": round(float((r8 > 0).mean() * 100.0), 1),
            f"{prefix}_dew%": round(float(gd.mean()), 2),
            f"{prefix}_nav80x": round(float(np.prod(1.0 + rs)), 2) if len(rs) else 1.0,
            f"{prefix}_bl7%": round(float((r8 <= -0.07).mean() * 100.0), 1),
        }

    out = {"live_n": int(len(sub_live)), "live_days": int(sub_live["buy_date"].nunique())}
    out.update(_stats(sub_emp, "m3emp"))
    out.update(_stats(sub_0925, "m3e0925"))
    return out

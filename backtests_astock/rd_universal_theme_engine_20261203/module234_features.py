#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
module234_features.py — Compute strictly PIT Module 2 (Fine vs Coarse Mainline Resonance),
Module 3 (4-Stage Theme Lifecycle), and Module 4 (US Overnight Cross-Market Feedback)
features across all strategy pools (2021-01..2026-11).
"""
from __future__ import annotations

import bisect
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from pit_data_loader import (
    load_all_strategy_pools, load_cb_pit_map, load_daily_zt_ledger, load_us_returns,
)
from theme_config import CACHE_DIR, map_themes_to_us_sectors


def build_daily_counters(daily: dict[str, dict[str, dict[str, Any]]], trd_dates: list[str]):
    fine_zt, fine_ge3, fine_maxb = [], [], []
    coarse_zt, coarse_ge3 = [], []
    for d in trd_dates:
        fz, fg, fm = Counter(), Counter(), Counter()
        cz, cg = Counter(), Counter()
        for info in daily[d].values():
            b = info["board"]
            for f in info["fine"]:
                fz[f] += 1
                if b >= 3:
                    fg[f] += 1
                if b > fm[f]:
                    fm[f] = b
            for c in info["coarse"]:
                cz[c] += 1
                if b >= 3:
                    cg[c] += 1
        fine_zt.append(fz); fine_ge3.append(fg); fine_maxb.append(fm)
        coarse_zt.append(cz); coarse_ge3.append(cg)
    return fine_zt, fine_ge3, fine_maxb, coarse_zt, coarse_ge3


def resolve_stock_themes(c6: str, bd: str, bi: int, d2i: dict[str, int], stock_hist, cb_map) -> tuple[list[str], list[str], str]:
    """Strictly PIT (< bd) fine & coarse tags for stock c6."""
    hist = stock_hist.get(c6, [])
    # Binary search / linear filter strictly < bd
    prior = [x for x in hist if x[0] < bd]
    if prior:
        recent = [x for x in prior if d2i[x[0]] >= bi - 20]
        if recent:
            use = recent[-3:]
            src = "ZT_yest" if prior[-1][0] == d2i_prev(bi, prior[-1][0], d2i) else "KPL_20d"
        else:
            use = prior[-2:]
            src = "KPL_old"
        fine = list(dict.fromkeys(t for x in use for t in x[1]))
        coarse = list(dict.fromkeys(t for x in use for t in x[2]))
        if fine:
            return fine, coarse, src
    cb_prior = [tg for dt, tg in cb_map.get(c6, []) if dt < bd]
    if cb_prior:
        return list(dict.fromkeys(cb_prior[-5:])), [], "CB_PIT"
    return [], [], "NONE"


def d2i_prev(bi: int, dt: str, d2i: dict[str, int]) -> str:
    return dt if d2i.get(dt, -999) == bi - 1 else ""


def classify_stage(f: str, bi: int, fine_zt, fine_ge3, fine_maxb) -> tuple[str, int, int]:
    yest_zt = fine_zt[bi - 1][f]
    recent3_max = max((fine_zt[k][f] for k in range(max(0, bi - 3), bi)), default=0)
    if recent3_max < 2 or yest_zt == 0:
        return "Orphan_OneDay_Niche", 0, 999
    k = bi - 1
    while k >= 0:
        if fine_zt[k][f] >= 2:
            k -= 1
        elif k - 1 >= 0 and fine_zt[k - 1][f] >= 2 and k < bi - 1:
            k -= 1
        else:
            break
    wave_start = k + 1
    wave_len = bi - wave_start
    act_10d = sum(1 for t in range(max(0, bi - 10), bi) if fine_zt[t][f] >= 2)
    max_b_5d = max((fine_maxb[t][f] for t in range(max(0, bi - 5), bi)), default=0)
    prev_act = None
    for t in range(wave_start - 1, max(-1, wave_start - 180), -1):
        if fine_zt[t][f] >= 3 or fine_ge3[t][f] >= 1:
            prev_act = t
            break
    dormant_gap = (wave_start - 1 - prev_act) if prev_act is not None else 999
    if wave_len <= 3 and 15 <= dormant_gap <= 59:
        return "Dormant_Restart_15_59d", wave_len, dormant_gap
    if (wave_len >= 4 and max_b_5d >= 3) or (act_10d >= 5 and max_b_5d >= 3) or (yest_zt >= 6 and max_b_5d >= 4):
        return "Climax_Accel", wave_len, dormant_gap
    if wave_len <= 3:
        return "Early_Launch_D1_D3", wave_len, dormant_gap
    return "Climax_Accel", wave_len, dormant_gap


def compute_all_m234() -> pd.DataFrame:
    daily, stock_hist, trd_dates = load_daily_zt_ledger()
    cb_map = load_cb_pit_map()
    us_dates, us_sec_daily = load_us_returns()
    pools, _ = load_all_strategy_pools()

    d2i = {d: i for i, d in enumerate(trd_dates)}
    fine_zt, fine_ge3, fine_maxb, coarse_zt, coarse_ge3 = build_daily_counters(daily, trd_dates)

    # Precompute daily active fine & coarse true mainlines (< T)
    fine_ml_by_bi: list[set[str]] = [set()]
    fine_ml2_by_bi: list[set[str]] = [set()]
    coarse_ml_by_bi: list[set[str]] = [set()]
    for bi in range(1, len(trd_dates)):
        lo = max(0, bi - 5)
        fml = {f for f, cnt in fine_zt[bi - 1].items() if cnt >= 1 and any(fine_ge3[t][f] >= 1 for t in range(lo, bi))}
        fml2 = {f for f in fml if fine_zt[bi - 1][f] >= 2}
        cml = {c for c, cnt in coarse_zt[bi - 1].items() if cnt >= 1 and any(coarse_ge3[t][c] >= 1 for t in range(lo, bi))}
        fine_ml_by_bi.append(fml)
        fine_ml2_by_bi.append(fml2)
        coarse_ml_by_bi.append(cml)

    rows = []
    for pool_name, df in pools.items():
        for r in df.itertuples(index=False):
            bd = str(r.buy_date)[:10]
            bi = d2i.get(bd)
            if bi is None or bi < 1:
                continue
            codes = str(r.code6).split("|")
            all_fine, all_coarse, srcs = [], [], []
            for c6 in codes:
                fn, co, src = resolve_stock_themes(c6.zfill(6), bd, bi, d2i, stock_hist, cb_map)
                all_fine.extend(fn)
                all_coarse.extend(co)
                srcs.append(src)
            fine = list(dict.fromkeys(all_fine))
            coarse = list(dict.fromkeys(all_coarse))
            src_top = srcs[0] if srcs else "NONE"

            # Module 2: Fine vs Coarse True Mainline Resonance
            fml = fine_ml_by_bi[bi]
            fml2 = fine_ml2_by_bi[bi]
            cml = coarse_ml_by_bi[bi]
            f_hits = [f for f in fine if f in fml]
            f_hits2 = [f for f in fine if f in fml2]
            c_hits = [c for c in coarse if c in cml]
            fine_jaccard = len(f_hits) / max(len(set(fine) | fml), 1) if fine else 0.0
            best_maxb = max((max((fine_maxb[t][f] for t in range(max(0, bi - 5), bi)), default=0) for f in f_hits), default=0)
            best_yest_zt = max((fine_zt[bi - 1][f] for f in f_hits), default=0)
            max_yest_zt_any = max((fine_zt[bi - 1][f] for f in fine), default=0)

            # Module 3: 4-Stage Lifecycle (based on candidate's strongest active fine theme yesterday)
            if fine:
                best_f = max(fine, key=lambda f: (fine_zt[bi - 1][f], sum(fine_zt[t][f] for t in range(max(0, bi - 5), bi))))
                stage, wave_len, dormant_gap = classify_stage(best_f, bi, fine_zt, fine_ge3, fine_maxb)
            else:
                best_f, stage, wave_len, dormant_gap = "", "Orphan_OneDay_Niche", 0, 999

            # Module 4: US Overnight Cross-Market Sector Feedback (strictly us_date < buy_date)
            us_secs = map_themes_to_us_sectors(fine, coarse)
            idx_us = bisect.bisect_left(us_dates, bd) - 1
            us_ret = np.nan
            us_3d_ret = np.nan
            us_dt = ""
            if idx_us >= 0 and us_secs:
                us_dt = us_dates[idx_us]
                # Check freshness (<= 4 calendar days so Mon<-Fri=3d, post-holiday<=4d; avoid stale multi-week)
                gap_days = (pd.Timestamp(bd) - pd.Timestamp(us_dt)).days
                if gap_days <= 4:
                    rets_1d = [us_sec_daily[s][us_dt] for s in us_secs[:1] if us_dt in us_sec_daily[s]]
                    if rets_1d:
                        us_ret = float(np.mean(rets_1d))
                    if idx_us >= 2:
                        dts3 = us_dates[idx_us - 2 : idx_us + 1]
                        r3 = []
                        for s in us_secs[:1]:
                            vals = [us_sec_daily[s].get(d) for d in dts3]
                            if all(v is not None for v in vals):
                                r3.append(float(np.prod([1.0 + v for v in vals]) - 1.0))
                        if r3:
                            us_3d_ret = float(np.mean(r3))

            rows.append({
                "pool": pool_name,
                "strategy": str(getattr(r, "strategy", pool_name)),
                "buy_date": bd,
                "exit_date": str(getattr(r, "exit_date", bd))[:10],
                "code6": str(r.code6),
                "name": str(getattr(r, "name", "")),
                "score": float(getattr(r, "score", getattr(r, "he_r2_score", 0.0))),
                "net_ret": float(r.net_ret),
                "open_pct": float(getattr(r, "open_pct", np.nan)),
                "t0_date": str(getattr(r, "t0_date", ""))[:10],
                "d1_date": str(getattr(r, "d1_date", ""))[:10],
                "d1_yang": int(getattr(r, "d1_yang", -1)),
                "prev_streak": int(getattr(r, "prev_streak", -1)),
                "fine_themes": "|".join(fine),
                "coarse_plates": "|".join(coarse),
                "theme_src": src_top,
                "n_fine_ml_all": len(fml),
                "fine_ml_match": int(len(f_hits) > 0),
                "fine_ml2_match": int(len(f_hits2) > 0),
                "fine_ml_overlap": len(f_hits),
                "fine_ml_jaccard": round(fine_jaccard, 5),
                "coarse_ml_match": int(len(c_hits) > 0),
                "coarse_only_pseudo": int((len(c_hits) > 0) and (len(f_hits) == 0)),
                "best_ml_maxb5d": best_maxb,
                "best_ml_yest_zt": best_yest_zt,
                "max_yest_zt_any": max_yest_zt_any,
                "primary_fine": best_f,
                "lifecycle_stage": stage,
                "wave_len": wave_len,
                "dormant_gap": dormant_gap,
                "us_sector": us_secs[0] if us_secs else "",
                "us_date": us_dt,
                "us_overnight_ret": us_ret,
                "us_3d_ret": us_3d_ret,
            })

    out = pd.DataFrame(rows)
    out.to_parquet(CACHE_DIR / "trades_m234_features.parquet", index=False)
    print(f"Saved {len(out)} rows to {CACHE_DIR / 'trades_m234_features.parquet'}")
    return out


if __name__ == "__main__":
    compute_all_m234()

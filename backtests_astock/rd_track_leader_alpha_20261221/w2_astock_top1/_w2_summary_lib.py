#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_summary_lib.py — Unified D15, 3-tier, 24m consistency, and rotation summarizer."""
from __future__ import annotations

import statistics
from typing import Any
import numpy as np
import pandas as pd

from _w2_eval_engine import apply_cost_pct, simulate_rotation


def _calc_dew_stats(vals: list[float], ex_trk: list[float], ex_hs: list[float], peaks: list[float] | None = None) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "wr": np.nan, "pl": np.nan, "mean": np.nan, "med": np.nan, "peak_d": np.nan,
                "ex_trk": np.nan, "ex_trk_med": np.nan, "ex_hs": np.nan, "t_lt5": np.nan, "t_5_10": np.nan, "t_ge10": np.nan}
    arr = np.array(vals, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    pl = float(np.mean(wins) / abs(np.mean(losses))) if (len(wins) and len(losses)) else (99.0 if len(wins) else 0.0)
    return {
        "n": int(len(arr)),
        "wr": round(float(np.mean(arr > 0) * 100.0), 1),
        "pl": round(pl, 2),
        "mean": round(float(np.mean(arr)), 2),
        "med": round(float(np.median(arr)), 2),
        "peak_d": round(float(np.mean(peaks)), 1) if peaks else np.nan,
        "ex_trk": round(float(np.mean(ex_trk)), 2) if ex_trk else np.nan,
        "ex_trk_med": round(float(np.median(ex_trk)), 2) if ex_trk else np.nan,
        "ex_hs": round(float(np.mean(ex_hs)), 2) if ex_hs else np.nan,
        "t_lt5": round(float(np.mean(arr < 5.0) * 100.0), 1),
        "t_5_10": round(float(np.mean((arr >= 5.0) & (arr < 10.0)) * 100.0), 1),
        "t_ge10": round(float(np.mean(arr >= 10.0) * 100.0), 1),
    }


def summarize_strategy(
    name: str,
    recs: list[dict[str, Any]],
    yr_sig_counts: dict[str, int],
    horizons: tuple[str, ...] = ("max15", "d3", "d5", "d10", "d15", "live"),
) -> list[dict[str, Any]]:
    """Produce full D15 summary rows across horizons, 0/120bps, and 2Y/2025/2026."""
    df = pd.DataFrame(recs)
    if df.empty:
        return []
    rows = []
    for yr_tag, sub in [("2Y", df), ("2025", df[df["ym"].str.startswith("2025")]), ("2026", df[df["ym"].str.startswith("2026")])]:
        for hz in horizons:
            rc, tc, hc = f"{hz}_r0", f"trk_{hz}_r0", f"{hz}_hs300"
            if rc not in sub.columns:
                continue
            valid = sub[np.isfinite(sub[rc].to_numpy(float))].copy()
            # DEW: average per trade_date when Top3 mode has multiple sectors per day
            day_df = valid.groupby("trade_date", as_index=False).agg(
                r0=(rc, "mean"), trk_r0=(tc, "mean"), hs=(hc, "mean"),
                ym=("ym", "first"), pk=("peak_d15", "mean") if hz == "max15" else (rc, "count")
            )
            for bps in (0.0, 120.0):
                r_net = [apply_cost_pct(x, bps) for x in day_df["r0"].tolist()]
                trk_net = [apply_cost_pct(x, bps) for x in day_df["trk_r0"].tolist()]
                ex_t = [a - b for a, b in zip(r_net, trk_net)]
                ex_h = [a - b for a, b in zip(r_net, day_df["hs"].tolist()) if np.isfinite(b)]
                pks = day_df["pk"].tolist() if hz == "max15" else None
                st = _calc_dew_stats(r_net, ex_t, ex_h, pks)
                # 24m consistency (months beating track)
                day_df["_rn"] = r_net
                day_df["_tn"] = trk_net
                ym_g = day_df.groupby("ym").agg(rm=("_rn", "mean"), tm=("_tn", "mean"))
                m_tot = int(len(ym_g))
                m_beat = int((ym_g["rm"] > ym_g["tm"]).sum()) if m_tot else 0
                rot1 = rot2 = {"nav": np.nan, "mdd": np.nan, "ex_hs300_pp": np.nan, "n": 0}
                if hz in ("live", "d5", "d10") and yr_tag == "2Y":
                    # Build daily-level records for rotation
                    d_recs = valid.groupby("trade_date", as_index=False).agg(
                        ti_sig=("ti_sig", "first"), r0=(rc, "mean"),
                        exit_ti=("live_exit_ti" if hz == "live" else f"{hz}_exit_ti", "max"),
                        hs300_p0=("hs300_p0", "first"), hs300_p_end=("hs300_p_end", "first"),
                    ).to_dict("records")
                    rot1 = simulate_rotation(d_recs, "r0", "exit_ti", bps, slots=1)
                    rot2 = simulate_rotation(d_recs, "r0", "exit_ti", bps, slots=2)
                n_denom = yr_sig_counts.get(yr_tag, len(day_df))
                rows.append({
                    "strategy": name, "year": yr_tag, "horizon": hz, "bps": int(bps),
                    "n_days": st["n"], "cov_pct": round(st["n"] / max(1, n_denom) * 100.0, 1),
                    **st, "m_beat": m_beat, "m_tot": m_tot,
                    "rot1_n": rot1["n"], "rot1_nav": rot1["nav"], "rot1_mdd": rot1["mdd"], "rot1_ex_hs": rot1["ex_hs300_pp"],
                    "rot2_n": rot2["n"], "rot2_nav": rot2["nav"], "rot2_mdd": rot2["mdd"], "rot2_ex_hs": rot2["ex_hs300_pp"],
                })
    return rows

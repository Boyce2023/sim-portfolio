#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_part1_9strat_collision.py — Part 1: 9-strategy pairwise collision matrix & priority swap test."""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parent.parent
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (CUR, YF_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402

STRATS_9 = [
    "s_high", "s_3to4", "s_2to3", "s_1to2", "s_4to5",
    "s_fangong", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen",
]
STRATS_6_LEG = ["s_high", "s_3to4", "s_2to3", "s_1to2", "s_4to5", "s_fangong"]
SID_NAMES = {
    "s_high": "高标首阴", "s_3to4": "三进四", "s_2to3": "二进三", "s_1to2": "一进二",
    "s_4to5": "四进五", "s_fangong": "反攻",
    "s_20cm_l4_v11": "20cm深水", "s_20cm_l2_inst": "20cm早盘真公募", "s_20cm_l1_lowopen": "20cm早盘低开",
}
T1_S_SET = {"3to4_S(>=102)", "high_S(>=96)"}


def _pick_daily_top1(df: pd.DataFrame) -> pd.DataFrame:
    """Pick top-1 candidate per (sid, buy_date) matching exact S4 intra-strategy ranking."""
    d = df.copy()
    is_s = d["tier"].astype(str).isin(T1_S_SET)
    bh = d["buy_hhmm"].astype(int)
    d["_phase"] = np.where((bh == 925) | is_s, 0, 1)
    d["_neg_sc"] = -d["score"].astype(float)
    d["_neg_tie"] = -d["tie_amt_bps"].fillna(0.0).astype(float)
    d = d.sort_values(
        ["sid", "buy_date", "_phase", "_neg_sc", "buy_hhmm", "_neg_tie", "code6"],
        kind="mergesort",
    )
    return d.groupby(["sid", "buy_date"], as_index=False).first()


def _ex3_pct(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    if len(arr) <= 3:
        return round(float(np.mean(arr) * 100.0), 2)
    return round(float(np.mean(np.sort(arr)[:-3]) * 100.0), 2)


def compute_pairwise_table(
    top1_df: pd.DataFrame,
    sids: list[str],
    windows: list[tuple[str, str, str]],
    mode_tag: str,
) -> list[dict[str, Any]]:
    """Compute pairwise collision stats across windows for given daily top1 table."""
    by_sid = {s: top1_df[top1_df["sid"] == s].set_index("buy_date") for s in sids}
    rows: list[dict[str, Any]] = []
    for a, b in itertools.combinations(sids, 2):
        da, db = by_sid[a], by_sid[b]
        common_all = sorted(set(da.index) & set(db.index))
        for wname, lo, hi in windows:
            dts = [d for d in common_all if lo <= d <= hi]
            n_col = len(dts)
            if n_col == 0:
                continue
            ra = da.loc[dts, "net_ret"].to_numpy(float)
            rb = db.loc[dts, "net_ret"].to_numpy(float)
            # Note: if A == B tie on 0.0 (both untriggered), count strict wins + 0.5*ties or strict >
            a_beats = int(np.sum(ra > rb))
            ties = int(np.sum(np.isclose(ra, rb, atol=1e-9)))
            a_win_vs_b = round((a_beats + 0.5 * ties) / n_col * 100.0, 1)
            rows.append({
                "mode": mode_tag, "window": wname,
                "strat_a": a, "name_a": SID_NAMES[a],
                "strat_b": b, "name_b": SID_NAMES[b],
                "n_collision_days": n_col,
                "a_mean_30bps_pct": round(float(np.mean(ra) * 100.0), 2),
                "b_mean_30bps_pct": round(float(np.mean(rb) * 100.0), 2),
                "a_minus_b_pp": round(float((np.mean(ra) - np.mean(rb)) * 100.0), 2),
                "a_win_rate_vs_b_pct": a_win_vs_b,
                "a_wr_pct": round(float(np.mean(ra > 0) * 100.0), 1),
                "b_wr_pct": round(float(np.mean(rb > 0) * 100.0), 1),
                "a_ex3_pct": _ex3_pct(ra),
                "b_ex3_pct": _ex3_pct(rb),
            })
    return rows


def compute_per_strat_metrics(df30: pd.DataFrame, df80: pd.DataFrame) -> dict[str, Any]:
    """Standalone per-strategy metrics for DEV_2025, OOS_2026, FULL_2526, and 5Y (legacy 6)."""
    t30 = _pick_daily_top1(df30)
    t80 = _pick_daily_top1(df80)
    out: dict[str, Any] = {}
    for sid in STRATS_9:
        s30 = t30[t30["sid"] == sid]
        s80 = t80[t80["sid"] == sid]
        item: dict[str, Any] = {"name": SID_NAMES[sid]}
        wins = [("dev_2025", "2025-02-13", "2025-12-31"), ("oos_2026", "2026-01-01", "2026-12-03"), ("full_2526", "2025-02-13", "2026-12-03")]
        if sid in STRATS_6_LEG:
            wins.append(("5y_legacy", "2021-11-16", "2026-12-03"))
        for wkey, lo, hi in wins:
            w30 = s30[(s30["buy_date"] >= lo) & (s30["buy_date"] <= hi)]
            w80 = s80[(s80["buy_date"] >= lo) & (s80["buy_date"] <= hi)]
            arr30 = w30["net_ret"].to_numpy(float)
            arr80 = w80["net_ret"].to_numpy(float)
            st30 = yml.vec_stats(arr30)
            st80 = yml.vec_stats(arr80)
            trig30 = w30[~w30["is_untrig"]]["net_ret"].to_numpy(float) if not w30.empty else np.array([])
            item[wkey] = {
                **st30,
                "n_triggered": int(len(trig30)),
                "mean_triggered_pct": round(float(np.mean(trig30) * 100.0), 2) if len(trig30) else 0.0,
                "mean_80_pct": st80["mean_pct"],
                "ex3_80_pct": st80["ex3_pct"],
            }
        out[sid] = item
    return out

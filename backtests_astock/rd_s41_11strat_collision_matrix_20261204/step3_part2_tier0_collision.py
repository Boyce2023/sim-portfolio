#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_part2_tier0_collision.py — Part 2: Tier-0 Dual Core Collision Matrix & Portfolio Sim (2026-07-01..2026-12-04)."""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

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
import step2_part1_9strat_collision as s2p1  # noqa: E402

LO_P2 = "2026-07-01"
HI_P2_T0 = "2026-12-04"
HI_P2_S4 = "2026-12-03"


def _pick_t0_top1(df: pd.DataFrame, sort_cols: list[str], asc: list[bool]) -> pd.DataFrame:
    if df.empty:
        return df
    return df.sort_values(sort_cols, ascending=asc, kind="mergesort").groupby("buy_date", as_index=False).first()


def _calc_sub_stats(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "med_pct": 0.0, "ex3_pct": 0.0}
    arr = df["net_ret"].to_numpy(float)
    return yml.vec_stats(arr)


def audit_5b_yizi_deferral(df_5b: pd.DataFrame) -> dict[str, Any]:
    """Bonus forensic check: 纯5板/换手5板 vs 连续一字>=3天顺延到6板+ (2026-07-01..2026-12-04)."""
    d5 = df_5b[df_5b["buy_date"] >= LO_P2].copy()
    d5["cat"] = np.select(
        [
            (~d5["is_deferred_6plus"]) & (d5["yizi_max_run_5b"] < 3),
            (~d5["is_deferred_6plus"]) & (d5["yizi_max_run_5b"] >= 3),
            (d5["is_deferred_6plus"]) & (d5["yizi_max_run_5b"] >= 3),
            (d5["is_deferred_6plus"]) & (d5["yizi_max_run_5b"] < 3),
        ],
        [
            "1_纯5板_换手5板(yizi<3,streak=5)",
            "2_一字>=3天_正常5板买(yizi>=3,streak=5)",
            "3_一字>=3天_顺延6板+买(yizi>=3,streak>=6)",
            "4_换手5板_顺延6板+买(yizi<3,streak>=6)",
        ],
        default="other",
    )
    out = {}
    for scope_nm, sub in [("all_42", d5), ("sz_avoid_sw", d5[d5["actionable_sz_avoid_sw"]]), ("all10_avoid_sw", d5[d5["actionable_all10_avoid_sw"]])]:
        cats = {}
        for c_nm in sorted(sub["cat"].unique()):
            cs = sub[sub["cat"] == c_nm]
            cats[c_nm] = {
                **_calc_sub_stats(cs),
                "cases": [
                    {
                        "buy_date": r.buy_date, "code6": r.code6, "name": r.name, "mkt": r.mkt,
                        "sig_streak": int(r.sig_streak), "yizi_max_run_5b": int(r.yizi_max_run_5b),
                        "reg": int(r.reg_any_flag), "sw": bool(r.mkt_switch_on),
                        "ret_pct": round(float(r.net_ret) * 100.0, 2), "exit_reason": r.exit_reason,
                    }
                    for r in cs.itertuples(index=False)
                ],
            }
        # Also binary split: yizi>=3 & deferred 6+ vs normal turnover 5B
        out[scope_nm] = cats
    return out


def head_to_head_5b_vs_d20(df_5b: pd.DataFrame, df_d20: pd.DataFrame) -> dict[str, Any]:
    """Exact same-day and holding-overlap audit between 独立五板 and 独立20cm (2026-07-01..2026-12-04)."""
    d5_all = df_5b[df_5b["buy_date"] >= LO_P2].copy()
    d20_all = df_d20[df_d20["buy_date"] >= LO_P2].copy()

    def _pair_audit(s5: pd.DataFrame, s20: pd.DataFrame, tag: str) -> dict[str, Any]:
        t5 = _pick_t0_top1(s5, ["buy_date", "sig_streak", "amt_yi_sig", "code6"], [True, False, False, True])
        t20 = _pick_t0_top1(s20, ["buy_date", "rank_score", "amt_yi", "code6"], [True, False, False, True])
        common = sorted(set(t5["buy_date"]) & set(t20["buy_date"]))
        m5 = t5.set_index("buy_date")
        m20 = t20.set_index("buy_date")
        same_cases = []
        for dt in common:
            r5, r20 = m5.loc[dt], m20.loc[dt]
            same_cases.append({
                "date": dt,
                "5b_code": r5["code6"], "5b_name": r5["name"], "5b_mkt": r5["mkt"],
                "5b_ret_pct": round(float(r5["net_ret"]) * 100.0, 2), "5b_exit": r5["exit_date"],
                "d20_code": r20["code6"], "d20_name": r20["name"],
                "d20_ret_pct": round(float(r20["net_ret"]) * 100.0, 2), "d20_exit": r20["exit_date"],
                "winner": "独立五板" if float(r5["net_ret"]) > float(r20["net_ret"]) else "独立20cm",
                "diff_5b_minus_d20_pp": round((float(r5["net_ret"]) - float(r20["net_ret"])) * 100.0, 2),
            })
        # Cross-day holding-overlap: 5B held when d20 signals, or d20 held when 5B signals
        overlap_5b_blocks_d20 = []
        for r5 in t5.itertuples(index=False):
            for r20 in t20.itertuples(index=False):
                if r5.buy_date < r20.buy_date < r5.exit_date or (r20.buy_date == r5.exit_date and r5.exit_hhmm > 925):
                    overlap_5b_blocks_d20.append({
                        "held_5b": f"{r5.buy_date}..{r5.exit_date} {r5.code6}{r5.name}({r5.net_ret*100:+.2f}%)",
                        "blocked_d20": f"{r20.buy_date} {r20.code6}{r20.name}({r20.net_ret*100:+.2f}%)",
                        "5b_ret_pct": round(r5.net_ret * 100.0, 2),
                        "d20_ret_pct": round(r20.net_ret * 100.0, 2),
                    })
        overlap_d20_blocks_5b = []
        for r20 in t20.itertuples(index=False):
            for r5 in t5.itertuples(index=False):
                if r20.buy_date < r5.buy_date < r20.exit_date or (r5.buy_date == r20.exit_date and r20.exit_hhmm > 925):
                    overlap_d20_blocks_5b.append({
                        "held_d20": f"{r20.buy_date}..{r20.exit_date} {r20.code6}{r20.name}({r20.net_ret*100:+.2f}%)",
                        "blocked_5b": f"{r5.buy_date} {r5.code6}{r5.name}({r5.net_ret*100:+.2f}%)",
                        "d20_ret_pct": round(r20.net_ret * 100.0, 2),
                        "5b_ret_pct": round(r5.net_ret * 100.0, 2),
                    })
        return {
            "tag": tag, "n_5b_days": len(t5), "n_d20_days": len(t20),
            "n_same_day": len(same_cases), "same_day_cases": same_cases,
            "n_5b_blocks_d20": len(overlap_5b_blocks_d20), "overlap_5b_blocks_d20": overlap_5b_blocks_d20,
            "n_d20_blocks_5b": len(overlap_d20_blocks_5b), "overlap_d20_blocks_5b": overlap_d20_blocks_5b,
        }

    return {
        "live_sz_vs_l6b": _pair_audit(d5_all[d5_all["actionable_sz_avoid_sw"]], d20_all[d20_all["l6b_switch_on"]], "SZ_avoid_sw vs L6b_ON"),
        "live_all10_vs_l6b": _pair_audit(d5_all[d5_all["actionable_all10_avoid_sw"]], d20_all[d20_all["l6b_switch_on"]], "All10_avoid_sw vs L6b_ON"),
        "raw_nosw": _pair_audit(d5_all, d20_all, "Raw_5B vs Raw_L5"),
    }


def tier0_vs_9perm_collisions(
    t0_df: pd.DataFrame,
    t0_name: str,
    t0_sort: tuple[list[str], list[bool]],
    df30_9: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Same-day collision between one Tier-0 core and each of the 9 permanent strategies (2026-07-01..2026-12-03)."""
    t0_top = _pick_t0_top1(t0_df[t0_df["buy_date"].between(LO_P2, HI_P2_S4)], t0_sort[0], t0_sort[1]).set_index("buy_date")
    top1_9 = s2p1._pick_daily_top1(df30_9[df30_9["buy_date"].between(LO_P2, HI_P2_S4)])
    rows = []
    for sid in s2p1.STRATS_9:
        s9 = top1_9[top1_9["sid"] == sid].set_index("buy_date")
        common = sorted(set(t0_top.index) & set(s9.index))
        if not common:
            continue
        r0 = t0_top.loc[common, "net_ret"].to_numpy(float)
        r9 = s9.loc[common, "net_ret"].to_numpy(float)
        cases = [
            f"{dt}:{t0_top.loc[dt,'name']}({t0_top.loc[dt,'net_ret']*100:+.1f}%) vs {s9.loc[dt,'name']}({s9.loc[dt,'net_ret']*100:+.1f}%)"
            for dt in common
        ]
        rows.append({
            "tier0": t0_name, "strat_9": sid, "name_9": s2p1.SID_NAMES[sid],
            "n_collision_days": len(common),
            "t0_mean_pct": round(float(np.mean(r0) * 100.0), 2),
            "s9_mean_pct": round(float(np.mean(r9) * 100.0), 2),
            "t0_minus_s9_pp": round(float((np.mean(r0) - np.mean(r9)) * 100.0), 2),
            "t0_win_rate_pct": round(float((np.sum(r0 > r9) + 0.5 * np.sum(np.isclose(r0, r9))) / len(common) * 100.0), 1),
            "cases": " | ".join(cases),
        })
    return rows

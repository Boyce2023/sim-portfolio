#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v2_report_utils.py — Shared helpers for Wave 1B-V2 10-round co-evolution tracks.
Enforces strict R1-R9 IS+VAL-only evaluation (VAULT locked until R10) and D15 formatting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

V2_DIR = Path(__file__).resolve().parent
ROOT_V34 = V2_DIR.parent
sys.path.insert(0, str(ROOT_V34))
sys.path.insert(0, str(V2_DIR))

import v3_coev_factor_bridge as br  # noqa: E402
import v2_intact_bridge as v2  # noqa: E402

assert "yfinance" not in sys.modules


def safe_arr(df: pd.DataFrame, col: str, dv: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), dv, dtype=np.float64)
    return np.nan_to_num(pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64), nan=dv)


def load_v2_baselines() -> dict[str, Any]:
    p = V2_DIR / "_cache" / "v2_ref_baselines.json"
    return json.loads(p.read_text(encoding="utf-8"))


def eval_pre_vault_round(
    scored_iv: pd.DataFrame,
    sim_hub: dict[str, Any],
    score_col: str,
    thr: float,
    hold_days: int,
    tie_col: str | None = None,
    s1_cooldown: int = 0,
    s1_upgrade: bool = False,
    check_val: bool = False,
    extra_filter: np.ndarray | None = None,
    prefilter_buyable_before_top3: bool = False,
) -> dict[str, Any]:
    """Run strictly IS (plus optional VAL checkpoint R3/R6/R9) WITHOUT touching VAULT."""
    kw = dict(
        score_col=score_col, thr=thr, hold_days=hold_days, tie_col=tie_col,
        s1_cooldown=s1_cooldown, s1_upgrade=s1_upgrade, extra_filter=extra_filter,
        prefilter_buyable_before_top3=prefilter_buyable_before_top3,
    )
    _, s_is = v2.simulate_v2_single_slot(scored_iv, sim_hub, rt_bps=30.0, mode="B",
                                         start_date=v2.IS_START, end_date=v2.IS_END, max_exit_date=v2.IS_END, **kw)
    yrs = {}
    for yr in ("2021", "2022", "2023"):
        _, ys = v2.simulate_v2_single_slot(scored_iv, sim_hub, rt_bps=30.0, mode="B",
                                           start_date=f"{yr}-01-01", end_date=f"{yr}-12-31", max_exit_date=v2.IS_END, **kw)
        yrs[yr] = {"mult": ys["mult"], "n": ys["n_trades"], "wr": ys["win_rate_pct"]}

    m_is = (scored_iv["date"] >= v2.IS_START) & (scored_iv["date"] <= v2.IS_END) & (scored_iv["macro_gate"] == 1)
    if extra_filter is not None:
        m_is &= extra_filter
    mono_is = br.compute_bin_monotonicity(scored_iv, score_col, m_is)

    out: dict[str, Any] = {"IS": s_is, "IS_years": yrs, "IS_spearman": mono_is["spearman_r"], "IS_bins": mono_is["bins"]}
    if check_val:
        _, vr = v2.simulate_v2_single_slot(scored_iv, sim_hub, rt_bps=30.0, mode="B",
                                           start_date=v2.VAL_START, end_date=v2.VAL_END, max_exit_date=v2.VAL_END, exclude_924=False, **kw)
        _, vx = v2.simulate_v2_single_slot(scored_iv, sim_hub, rt_bps=30.0, mode="B",
                                           start_date=v2.VAL_START, end_date=v2.VAL_END, max_exit_date=v2.VAL_END, exclude_924=True, **kw)
        out["VAL_RAW"] = vr
        out["VAL_EX924"] = vx
    return out


def eval_plateau(
    scored_full: pd.DataFrame,
    sim_hub: dict[str, Any],
    score_col: str,
    thrs: list[float],
    hold_days: int,
    tie_col: str | None = None,
    s1_cooldown: int = 0,
    s1_upgrade: bool = False,
    extra_filter: np.ndarray | None = None,
    prefilter_buyable_before_top3: bool = False,
) -> dict[str, Any]:
    res = {}
    for pt in thrs:
        ep = v2.eval_v2_d15_suite(
            scored_full, sim_hub, score_col, float(pt), hold_days,
            tie_col=tie_col, s1_cooldown=s1_cooldown, s1_upgrade=s1_upgrade,
            open_vault=True, extra_filter=extra_filter,
            prefilter_buyable_before_top3=prefilter_buyable_before_top3,
        )
        ep.pop("trades_full", None)
        k = f"{pt:.1f}" if (pt % 1.0) != 0 else str(int(pt))
        res[k] = {
            "IS_mult": ep["IS"]["mult"], "IS_n": ep["IS"]["n_trades"],
            "VAL_EX924_mult": ep["VAL_EX924"]["mult"], "VAL_EX924_n": ep["VAL_EX924"]["n_trades"],
            "VAULT_mult": ep["VAULT"]["mult"], "VAULT_n": ep["VAULT"]["n_trades"],
            "FULL_mult": ep["FULL_30BPS"]["mult"], "FULL_mdd": ep["FULL_30BPS"]["mdd_pct"],
            "FULL_ex3": ep["FULL_30BPS"]["ex3_mult"], "FULL_120b": ep["FULL_120BPS"]["mult"],
        }
    return res


def fmt_d15_row(name: str, ev: dict[str, Any]) -> str:
    f = ev["FULL_30BPS"]
    return (
        f"| {name} | {f['n_trades']} / {f['win_rate_pct']:.1f}% | "
        f"{f['mean_ret_pct']:+.2f}% / {f['med_ret_pct']:+.2f}% | "
        f"{ev['IS']['mult']:.3f}x ({ev['IS']['n_trades']}t) | "
        f"{ev['VAL_EX924']['mult']:.3f}x ({ev['VAL_EX924']['n_trades']}t) | "
        f"{ev['VAULT']['mult']:.3f}x ({ev['VAULT']['n_trades']}t) | "
        f"{f['mult']:.3f}x ({ev['FULL_MODE_A']['mult']:.2f}x) | "
        f"{f['mdd_pct']:.2f}% | {f['port_bps_per_day']:.2f} | {f['avg_hold_days']:.1f}d | "
        f"{ev['FULL_120BPS']['mult']:.3f}x | {f['ex3_mult']:.3f}x | {f['excess_csi300_pct']:+.1f}% |"
    )


D15_HDR = (
    "| 方案 | 笔数/胜率 | 均赚/中位 | IS | VAL(ex924) | VAULT | FULL 30bps(ModeA) | MDD | 日均bps | 均持 | 120bps | ex3 | CSI300超额 |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
)

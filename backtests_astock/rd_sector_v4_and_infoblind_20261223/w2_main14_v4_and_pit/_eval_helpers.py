#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_eval_helpers.py — Shared D15 stats, BH-FDR, and exact S6.2 5Y single-slot simulator helpers."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
NM_DIR = SIM / "backtests_astock/rd_nearmiss_astock2_multiwindow_20261222"
W6_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w6_s62_joint_qa"
SCRIPTS_DIR = SIM / "scripts"
for _p in (NM_DIR, W6_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s62_ssot_lib as lib  # noqa: E402
from _s62_ssot_lib import p3  # noqa: E402
from load_s62_backtest_ssot import load_s62_ssot  # noqa: E402

WINDOWS = [
    ("Dev1_21_24", "2021-01-01", "2024-12-31"),
    ("Dev2_25", "2025-01-01", "2025-12-31"),
    ("OOS_26", "2026-01-01", "2026-12-31"),
    ("ALL", "2021-01-01", "2026-12-31"),
]

STRAT_GROUP_MAP = {
    "1to2": "10cm_低位连板", "2to3": "10cm_低位连板",
    "3to4": "10cm_中高位连板", "4to5": "10cm_中高位连板", "high": "10cm_中高位连板",
    "s_5ban": "10cm_独立妖板", "s_duli_kayidong": "10cm_独立妖板", "Duli4b": "10cm_独立妖板",
    "Abn_1s": "10cm_控异动与反攻", "jiushi": "10cm_控异动与反攻",
    "20cm_l4_v11": "20cm_三路", "20cm_l2_inst": "20cm_三路", "20cm_l1_lowopen": "20cm_三路",
    "s_a2_tech_top2_yield": "Tier2_让路",
}


def hs300_trade_excess(df: pd.DataFrame, hs300_map: dict[str, float]) -> np.ndarray:
    """Compute per-trade HS300 return over exact [buy_date, exit_date] (fallback 0 if missing)."""
    dates_s = sorted(hs300_map.keys())
    import bisect
    out = np.zeros(len(df), dtype=float)
    for i, (bd, ed) in enumerate(zip(df["buy_date"].astype(str).str[:10], df["exit_date"].astype(str).str[:10])):
        pb = bisect.bisect_left(dates_s, bd)
        pe = bisect.bisect_left(dates_s, ed)
        # Use previous close strictly before buy_date vs exit_date close for approximate holding period HS300
        if pb > 0 and pe < len(dates_s):
            v0, v1 = hs300_map[dates_s[pb - 1]], hs300_map[dates_s[pe]]
            if v0 > 0:
                out[i] = v1 / v0 - 1.0
    return out


def d15_stats(df: pd.DataFrame, ret_col: str = "net_ret", hs_col: str = "hs300_tr_ret") -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "n_days": 0, "wr%": np.nan, "mean%": np.nan, "med%": np.nan, "ew_day%": np.nan, "ex_hs_mean%": np.nan, "ex_hs_ew%": np.nan}
    r = pd.to_numeric(df[ret_col], errors="coerce").to_numpy(float)
    ok = np.isfinite(r)
    d = df.loc[ok]
    r = r[ok]
    if len(r) == 0:
        return {"n": 0, "n_days": 0, "wr%": np.nan, "mean%": np.nan, "med%": np.nan, "ew_day%": np.nan, "ex_hs_mean%": np.nan, "ex_hs_ew%": np.nan}
    ex = r - (d[hs_col].to_numpy(float) if hs_col in d.columns else 0.0)
    tmp = pd.DataFrame({"dt": d["buy_date"].astype(str).str[:10].values, "r": r, "ex": ex})
    dg = tmp.groupby("dt")[["r", "ex"]].mean()
    return {
        "n": int(len(r)),
        "n_days": int(len(dg)),
        "wr%": round(float((r > 0).mean() * 100), 1),
        "mean%": round(float(r.mean() * 100), 2),
        "med%": round(float(np.median(r) * 100), 2),
        "ew_day%": round(float(dg["r"].mean() * 100), 2),
        "ex_hs_mean%": round(float(ex.mean() * 100), 2),
        "ex_hs_ew%": round(float(dg["ex"].mean() * 100), 2),
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.array([1.0 if (p is None or np.isnan(p)) else float(p) for p in pvals])
    n = len(arr)
    if n == 0:
        return []
    order = np.argsort(arr)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank_i in range(n - 1, -1, -1):
        idx = order[rank_i]
        val = min(prev, arr[idx] * n / (rank_i + 1))
        q[idx] = val
        prev = val
    return [round(float(x), 4) for x in q]


def welch_p(x: np.ndarray, y: np.ndarray) -> float:
    from scipy import stats
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) < 5 or len(y) < 5:
        return np.nan
    _, p = stats.ttest_ind(x, y, equal_var=False)
    return float(p)


def build_s62_ctx(pkg: dict) -> dict[str, Any]:
    all_codes = set()
    for k in ("v2_s62", "v3_s62", "t2_m3_s62"):
        df = pkg[k]
        if df.empty:
            continue
        all_codes |= set(df["code6"].astype(str).str.zfill(6))
        if "legs_json" in df.columns:
            for lj in df["legs_json"].dropna():
                for lg in json.loads(lj):
                    all_codes.add(str(lg["code6"]).zfill(6))
    return {
        "prev_all": pkg["prev_all"],
        "mkt_amt_t": pkg["mkt_amt_t"],
        "ice_3d_max": pkg["ice_3d_max"],
        "hs300_map": pkg["hs300_map"],
        "zdjk_fn": p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records()),
        "stk_map": p3.load_universal_stk_map(all_codes, min_date="2021-01-01"),
        "rk": lib.make_s62_rank_fn(use_cprot=True),
    }


def _calmar(nav: float, n_days: int, mdd_pct: float) -> float:
    if n_days <= 0 or nav <= 0 or mdd_pct >= -1e-6:
        return np.nan
    cagr = (nav ** (242.0 / n_days) - 1.0) * 100.0
    return round(float(cagr / abs(mdd_pct)), 2)


def run_s62_5y(
    v2_df: pd.DataFrame,
    v3_df: pd.DataFrame,
    t2_m3_df: pd.DataFrame,
    pkg: dict,
    ctx: dict,
    fee_bps: float = 120.0,
    t2_m2_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    hi_dt = pkg["hi_dt"]
    t2_m2 = t2_m2_df if t2_m2_df is not None else pkg["t2_m2_s62"]
    r2 = p3.run_s6_forward_mirror(
        v2_df, t2_m2, ctx["stk_map"], ctx["rk"], pkg["cal_m2"], ctx["prev_all"],
        ctx["hs300_map"], fee_bps, 30.0, "plan_A", zdjk_fn=ctx["zdjk_fn"],
        apply_u1_zdjk=True, mkt_amt_map=ctx["mkt_amt_t"],
    )
    r3 = p3.run_s6_forward_mirror(
        v3_df, t2_m3_df, ctx["stk_map"], ctx["rk"], pkg["cal_m3"], ctx["prev_all"],
        ctx["hs300_map"], fee_bps, 30.0, "plan_A", zdjk_fn=ctx["zdjk_fn"],
        apply_u1_zdjk=True, mkt_amt_map=ctx["mkt_amt_t"],
    )
    p_m2 = p3._compute_perf(r2["cal"], r2["dr"], r2["c300"], "2021-11-16", "2024-12-31")
    p_25 = p3._compute_perf(r3["cal"], r3["dr"], r3["c300"], "2025-02-13", "2025-12-31")
    p_26 = p3._compute_perf(r3["cal"], r3["dr"], r3["c300"], "2026-01-01", hi_dt)
    p_m3 = p3._compute_perf(r3["cal"], r3["dr"], r3["c300"], "2025-02-13", hi_dt)
    t2_df = r2["tdf"]
    t3_df = r3["tdf"]
    r_m2 = t2_df["net_ret"].to_numpy(float) if not t2_df.empty else np.array([])
    r_25 = t3_df[t3_df["buy_date"] < "2026-01-01"]["net_ret"].to_numpy(float) if not t3_df.empty else np.array([])
    r_26 = t3_df[t3_df["buy_date"] >= "2026-01-01"]["net_ret"].to_numpy(float) if not t3_df.empty else np.array([])
    r_all = np.concatenate([r_m2, r_25, r_26])
    nav_5y = float(p_m2["nav"] * p_m3["nav"])
    mdd_5y = float(min(p_m2["mdd%"], p_m3["mdd%"]))
    n_cal_2 = len(r2["cal"])
    n_cal_3 = len(r3["cal"])
    n_cal_25 = sum(1 for d in r3["cal"] if d <= "2025-12-31")
    n_cal_26 = n_cal_3 - n_cal_25
    # 5Y HS300 return
    hs_m2 = p_m2["nav"] * 100.0 - 100.0 - p_m2["ex300_pp"]
    hs_m3 = p_m3["nav"] * 100.0 - 100.0 - p_m3["ex300_pp"]
    hs_5y = ((1.0 + hs_m2 / 100.0) * (1.0 + hs_m3 / 100.0) - 1.0) * 100.0
    ex_5y_pp = (nav_5y - 1.0) * 100.0 - hs_5y
    # Top-2 trimmed M3
    r_m3 = np.concatenate([r_25, r_26])
    trim2_m3 = float(p_m3["nav"] / np.prod(1.0 + np.sort(r_m3)[-2:])) if len(r_m3) > 2 else p_m3["nav"]
    return {
        "n_M2": len(r_m2), "wr_M2%": round(float((r_m2 > 0).mean() * 100), 1) if len(r_m2) else 0.0,
        "nav_M2": round(float(p_m2["nav"]), 1), "mdd_M2%": round(float(p_m2["mdd%"]), 2),
        "calmar_M2": _calmar(p_m2["nav"], n_cal_2, p_m2["mdd%"]), "ex300_M2_pp": round(float(p_m2["ex300_pp"]), 1),
        "n_25": len(r_25), "wr_25%": round(float((r_25 > 0).mean() * 100), 1) if len(r_25) else 0.0,
        "nav_25": round(float(p_25["nav"]), 2), "mdd_25%": round(float(p_25["mdd%"]), 2),
        "calmar_25": _calmar(p_25["nav"], n_cal_25, p_25["mdd%"]), "ex300_25_pp": round(float(p_25["ex300_pp"]), 1),
        "n_26": len(r_26), "wr_26%": round(float((r_26 > 0).mean() * 100), 1) if len(r_26) else 0.0,
        "nav_26": round(float(p_26["nav"]), 2), "mdd_26%": round(float(p_26["mdd%"]), 2),
        "calmar_26": _calmar(p_26["nav"], n_cal_26, p_26["mdd%"]), "ex300_26_pp": round(float(p_26["ex300_pp"]), 1),
        "n_M3": len(r_m3), "nav_M3": round(float(p_m3["nav"]), 1), "trim2_M3": round(float(trim2_m3), 1),
        "mdd_M3%": round(float(p_m3["mdd%"]), 2), "ex300_M3_pp": round(float(p_m3["ex300_pp"]), 1),
        "n_5Y": len(r_all), "wr_5Y%": round(float((r_all > 0).mean() * 100), 1) if len(r_all) else 0.0,
        "nav_5Y_bn": round(nav_5y / 1e9, 3), "mdd_5Y%": round(mdd_5y, 2),
        "ex300_5Y_pp": round(float(ex_5y_pp), 1),
    }


def load_all_ssot_trades(pkg: dict) -> pd.DataFrame:
    dfs = []
    for src in ("v2_s62", "v3_s62", "t2_m3_s62"):
        d = pkg[src].copy()
        d["pool_src"] = src
        d["code6"] = d["code6"].astype(str).str.zfill(6)
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["sig_date"] = d["sig_date"].astype(str).str[:10]
        d["exit_date"] = d["exit_date"].astype(str).str[:10]
        p_prev = d["buy_date"].map(lambda x: str(pkg["prev_all"].get(x, x))[:10])
        d["pit_date"] = np.where(d["sig_date"] < d["buy_date"], d["sig_date"], p_prev)
        d["win"] = np.where(d["buy_date"] <= "2024-12-31", "Dev1_21_24", np.where(d["buy_date"] <= "2025-12-31", "Dev2_25", "OOS_26"))
        d["strat_grp"] = d["strategy"].map(STRAT_GROUP_MAP).fillna("OTHER")
        dfs.append(d[["pool_src", "buy_date", "sig_date", "pit_date", "exit_date", "win", "code6", "name", "strategy", "strat_grp", "sid", "tier", "score", "net_ret", "is_untrig", "buy_hhmm"]])
    out = pd.concat(dfs, ignore_index=True)
    out["hs300_tr_ret"] = hs300_trade_excess(out, pkg["hs300_map"])
    # NOTE: net_ret in v2_s62/v3_s62/t2_m3_s62 is 80bps; compute 120bps approximation (exact delta -40bps) for standalone table
    out["net_ret_120"] = (1.0 + out["net_ret"].astype(float)) * (0.988 / 0.992) - 1.0
    return out

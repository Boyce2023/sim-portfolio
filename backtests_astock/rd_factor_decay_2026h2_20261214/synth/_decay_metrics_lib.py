#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_decay_metrics_lib.py — D15 single-slot MTM, Dim A unbiased & Dim B LOO/EqN metrics."""
from __future__ import annotations

import json
import sys
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

WINDOWS = [
    ("P1_Old", "2021-01-04", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_1Y", "2025-12-14", "2026-12-03"),
    ("Y2026_OOS", "2026-01-01", "2026-12-03"),
    ("P4_Recent", "2026-07-01", "2026-12-03"),
    ("P4_AugSens", "2026-08-01", "2026-12-03"),
]


def select_single_slot_trades(cands: pd.DataFrame) -> pd.DataFrame:
    """FIFO single-slot selector (strictly non-overlapping, score desc + tie_amt_bps desc)."""
    if cands.empty:
        return cands.iloc[0:0].copy()
    d = cands.sort_values(
        ["buy_date", "score", "tie_amt_bps", "code6"],
        ascending=[True, False, False, True],
        kind="mergesort",
    )
    picked = []
    busy_until = ""
    for bd, g in d.groupby("buy_date", sort=True):
        if busy_until and bd <= busy_until:
            continue
        r = g.iloc[0]
        picked.append(r)
        busy_until = str(r["exit_date"])[:10]
    return pd.DataFrame(picked).reset_index(drop=True) if picked else cands.iloc[0:0].copy()


def _csi300_mult(hs300_map: dict[str, float], cal: list[str], lo: str, hi: str) -> float:
    dts = [d for d in cal if lo <= d <= hi and d in hs300_map]
    if len(dts) < 2:
        return 1.0
    p0 = float(hs300_map[dts[0]])
    p1 = float(hs300_map[dts[-1]])
    return (p1 / p0) if p0 > 0 else 1.0


def eval_single_slot_window(
    cands: pd.DataFrame,
    cal: list[str],
    hs300_map: dict[str, float],
    lo: str,
    hi: str,
    bigloss_thr: float = -0.07,
) -> dict[str, Any]:
    """D15-compliant single-slot 80bps MTM + DEW + stripTop1 + CSI300 excess evaluation."""
    sub = cands[(cands["buy_date"] >= lo) & (cands["buy_date"] <= hi)].copy()
    c300_x = _csi300_mult(hs300_map, cal, lo, hi)
    if sub.empty:
        return {
            "n": 0, "nav80x": 1.0, "c300_x": round(c300_x, 4), "geo_ex300_x": round(1.0 / c300_x, 4),
            "ex300_pp": round((1.0 - c300_x) * 100.0, 2), "wr%": 0.0, "avg%": 0.0, "plr": 0.0,
            "mdd%": 0.0, "bigloss%": 0.0, "stripTop1_x": 1.0, "ex3_x": 1.0,
            "dew_days": 0, "dew_avg%": 0.0, "dew_wr%": 0.0, "picked_keys": [],
        }
    pk = select_single_slot_trades(sub)
    rets = pk["net_ret"].to_numpy(float)
    nav = float(np.prod(1.0 + rets))
    # Build daily MTM nav curve for exact MDD (mtm_pairs_json stores daily multipliers 1+r)
    day_m: dict[str, float] = {}
    for r in pk.itertuples(index=False):
        mp = getattr(r, "mtm_pairs_json", None)
        if mp and isinstance(mp, str) and mp.startswith("["):
            for d_s, mult_v in json.loads(mp):
                ds = str(d_s)[:10]
                day_m[ds] = day_m.get(ds, 1.0) * float(mult_v)
        else:
            ed = str(r.exit_date)[:10]
            day_m[ed] = day_m.get(ed, 1.0) * (1.0 + float(r.net_ret))
    dts = [d for d in cal if lo <= d <= hi]
    eq = 1.0
    peak = 1.0
    mdd = 0.0
    for d in dts:
        if d in day_m:
            eq *= day_m[d]
        if eq > peak:
            peak = eq
        dd = eq / peak - 1.0
        if dd < mdd:
            mdd = dd
    pos = rets[rets > 0]
    neg = rets[rets < 0]
    plr = (float(pos.mean()) / abs(float(neg.mean()))) if (len(pos) > 0 and len(neg) > 0) else (99.0 if len(pos) > 0 else 0.0)
    s_rets = np.sort(rets)
    st1 = float(np.prod(1.0 + s_rets[:-1])) if len(s_rets) > 1 else 1.0
    ex3 = float(np.prod(1.0 + s_rets[:-3])) if len(s_rets) > 3 else 1.0
    g_dew = sub.groupby("buy_date")["net_ret"].mean()
    keys = [(str(r.buy_date)[:10], str(r.code6).zfill(6), float(r.net_ret)) for r in pk.itertuples(index=False)]
    return {
        "n": int(len(rets)), "nav80x": round(nav, 4), "c300_x": round(c300_x, 4),
        "geo_ex300_x": round(nav / c300_x, 4), "ex300_pp": round((nav - c300_x) * 100.0, 2),
        "wr%": round(float((rets > 0).mean() * 100.0), 1), "avg%": round(float(rets.mean() * 100.0), 2),
        "plr": round(plr, 2), "mdd%": round(mdd * 100.0, 2),
        "bigloss%": round(float((rets <= bigloss_thr).mean() * 100.0), 1),
        "stripTop1_x": round(st1, 4), "ex3_x": round(ex3, 4),
        "dew_days": int(len(g_dew)), "dew_avg%": round(float(g_dew.mean() * 100.0), 2),
        "dew_wr%": round(float((g_dew > 0).mean() * 100.0), 1), "picked_keys": keys,
    }


def _dew_group(df_sub: pd.DataFrame) -> tuple[int, int, float, float, float]:
    """Return (n_rows, n_days, dew_avg_pct, wr_pct, stripTop1_dew_avg_pct)."""
    if df_sub.empty:
        return 0, 0, np.nan, np.nan, np.nan
    g = df_sub.groupby("buy_date")["net_ret"].mean()
    arr = g.to_numpy(float)
    st1 = float(np.sort(arr)[:-1].mean() * 100.0) if len(arr) > 1 else np.nan
    return int(len(df_sub)), int(len(arr)), float(arr.mean() * 100.0), float((arr > 0).mean() * 100.0), st1


def _welch_t(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se = np.sqrt(va / len(a) + vb / len(b))
    return float((np.mean(a) - np.mean(b)) / se) if se > 1e-12 else 0.0


def eval_dim_a_factor(
    df: pd.DataFrame,
    good_mask: np.ndarray,
    bad_mask: np.ndarray,
    val_vec: np.ndarray | None = None,
    windows: list[tuple[str, str, str]] = WINDOWS,
) -> dict[str, dict[str, Any]]:
    """Unbiased mother-pool single-factor spread: good_mask minus bad_mask (positive = works)."""
    out: dict[str, dict[str, Any]] = {}
    bd = df["buy_date"].astype(str).to_numpy()
    for wname, lo, hi in windows:
        wm = (bd >= lo) & (bd <= hi)
        dg = df.loc[wm & good_mask]
        db = df.loc[wm & bad_mask]
        ng, dng, ag, wg, stg = _dew_group(dg)
        nb, dnb, ab, wb, stb = _dew_group(db)
        sp = (ag - ab) if (np.isfinite(ag) and np.isfinite(ab)) else np.nan
        wsp = (wg - wb) if (np.isfinite(wg) and np.isfinite(wb)) else np.nan
        stsp = (stg - stb) if (np.isfinite(stg) and np.isfinite(stb)) else np.nan
        ga = dg.groupby("buy_date")["net_ret"].mean().to_numpy(float) if not dg.empty else np.array([])
        gb = db.groupby("buy_date")["net_ret"].mean().to_numpy(float) if not db.empty else np.array([])
        t_val = _welch_t(ga, gb)
        rho = np.nan
        if val_vec is not None:
            sub_m = wm & (good_mask | bad_mask)
            if int(sub_m.sum()) >= 5:
                v_s = pd.Series(val_vec[sub_m])
                r_s = pd.Series(df.loc[sub_m, "net_ret"].to_numpy(float))
                if v_s.nunique() > 1:
                    rho = float(v_s.corr(r_s, method="spearman"))
        out[wname] = {
            "n_good": ng, "n_bad": nb, "days_good": dng, "days_bad": dnb,
            "dew_good%": round(ag, 2) if np.isfinite(ag) else None,
            "dew_bad%": round(ab, 2) if np.isfinite(ab) else None,
            "dew_spread_pp": round(sp, 2) if np.isfinite(sp) else None,
            "wr_spread_pp": round(wsp, 1) if np.isfinite(wsp) else None,
            "t_stat": round(t_val, 2) if np.isfinite(t_val) else None,
            "stripTop1_spread_pp": round(stsp, 2) if np.isfinite(stsp) else None,
            "spearman_rho": round(rho, 3) if np.isfinite(rho) else None,
        }
    return out


def _diff_trade_stats(base_keys: list[tuple[str, str, float]], loo_keys: list[tuple[str, str, float]]) -> dict[str, Any]:
    bm = {(d, c): r for d, c, r in base_keys}
    lm = {(d, c): r for d, c, r in loo_keys}
    dropped = [bm[k] for k in bm if k not in lm]
    added = [lm[k] for k in lm if k not in bm]
    return {
        "drop_n": len(dropped),
        "drop_avg%": round(float(np.mean(dropped) * 100.0), 2) if dropped else None,
        "add_n": len(added),
        "add_avg%": round(float(np.mean(added) * 100.0), 2) if added else None,
        "diff_total_n": len(dropped) + len(added),
    }


def _find_eq_n_cands(df: pd.DataFrame, km_non_sc: np.ndarray, sc_loo: np.ndarray, lo: str, hi: str, target_n: int) -> pd.DataFrame:
    """Find threshold on sc_loo within [lo, hi] whose candidate count best matches target_n (anti-threshold-shift)."""
    if target_n <= 0:
        return df.iloc[0:0].copy()
    bd = df["buy_date"].astype(str).to_numpy()
    elig = km_non_sc & (bd >= lo) & (bd <= hi)
    sub = df.loc[elig].copy()
    if sub.empty:
        return sub
    sub["score"] = sc_loo[elig]
    # Keep top-target_n rows by score (with exact tie inclusion to stay deterministic)
    if len(sub) <= target_n:
        return sub
    # Deterministic exact top-target_n by (score desc, tie_amt_bps desc, code6 asc) avoiding tie inflation
    return sub.sort_values(
        ["score", "tie_amt_bps", "code6"], ascending=[False, False, True], kind="mergesort"
    ).iloc[:target_n].copy()


def eval_dim_b_loo(
    df: pd.DataFrame,
    base_metrics: dict[str, dict[str, Any]],
    base_cand_counts: dict[str, int],
    km_loo: np.ndarray,
    sc_loo: np.ndarray,
    km_non_sc: np.ndarray | None,
    cal: list[str],
    hs300_map: dict[str, float],
    is_gate: bool = False,
    windows: list[tuple[str, str, str]] = WINDOWS,
) -> dict[str, dict[str, Any]]:
    """LOO ablation (positive contrib = factor HELPS; negative = factor DRAGS) + Equal-N check."""
    sub_loo = df.loc[km_loo].copy()
    sub_loo["score"] = sc_loo[km_loo]
    out: dict[str, dict[str, Any]] = {}
    for wname, lo, hi in windows:
        bm = base_metrics[wname]
        lm = eval_single_slot_window(sub_loo, cal, hs300_map, lo, hi)
        nav_c = ((bm["nav80x"] / lm["nav80x"] - 1.0) * 100.0) if lm["nav80x"] > 1e-9 else 0.0
        st1_c = ((bm["stripTop1_x"] / lm["stripTop1_x"] - 1.0) * 100.0) if lm["stripTop1_x"] > 1e-9 else 0.0
        ds = _diff_trade_stats(bm["picked_keys"], lm["picked_keys"])
        rec: dict[str, Any] = {
            "loo_n": lm["n"], "loo_nav80x": lm["nav80x"], "loo_wr%": lm["wr%"],
            "loo_dew%": lm["dew_avg%"], "loo_bigloss%": lm["bigloss%"],
            "contrib_nav_pct": round(nav_c, 2),
            "contrib_st1_nav_pct": round(st1_c, 2),
            "contrib_dew_pp": round(bm["dew_avg%"] - lm["dew_avg%"], 2),
            "contrib_wr_pp": round(bm["wr%"] - lm["wr%"], 1),
            "contrib_bigloss_pp": round(lm["bigloss%"] - bm["bigloss%"], 1),
            **ds,
        }
        if (not is_gate) and (km_non_sc is not None):
            eq_df = _find_eq_n_cands(df, km_non_sc, sc_loo, lo, hi, base_cand_counts[wname])
            em = eval_single_slot_window(eq_df, cal, hs300_map, lo, hi)
            eq_nc = ((bm["nav80x"] / em["nav80x"] - 1.0) * 100.0) if em["nav80x"] > 1e-9 else 0.0
            eq_st1 = ((bm["stripTop1_x"] / em["stripTop1_x"] - 1.0) * 100.0) if em["stripTop1_x"] > 1e-9 else 0.0
            rec["eqN_n"] = em["n"]
            rec["eqN_contrib_nav_pct"] = round(eq_nc, 2)
            rec["eqN_contrib_st1_pct"] = round(eq_st1, 2)
            rec["eqN_contrib_dew_pp"] = round(bm["dew_avg%"] - em["dew_avg%"], 2)
        out[wname] = rec
    return out


def classify_factor_verdict(dim_a: dict[str, Any], dim_b: dict[str, Any], is_gate: bool = False) -> str:
    """4-level strict verdict matching 10cm auditor criteria."""
    a1y, arec = dim_a["P3_1Y"], dim_a["P4_Recent"]
    b1y, brec = dim_b["P3_1Y"], dim_b["P4_Recent"]
    b_old, b_25 = dim_b["P1_Old"], dim_b["P2_2025"]
    diff_all = sum(dim_b[w]["diff_total_n"] for w in ("P1_Old", "P2_2025", "P3_1Y"))
    a_sp_all = [abs(dim_a[w]["dew_spread_pp"]) for w in ("P1_Old", "P2_2025", "P3_1Y") if dim_a[w]["dew_spread_pp"] is not None]
    # 1. Dead factor: negligible impact across all windows
    if diff_all <= 2 and (not a_sp_all or max(a_sp_all) < 0.8):
        return "[长期零贡献死因子]"
    # Effective LOO contrib signal (prefer Equal-N for scoring factors when available to kill threshold-shift illusion)
    c1y_b = b1y.get("eqN_contrib_nav_pct", b1y["contrib_nav_pct"]) if (not is_gate) else b1y["contrib_nav_pct"]
    crec_b = brec.get("eqN_contrib_nav_pct", brec["contrib_nav_pct"]) if (not is_gate) else brec["contrib_nav_pct"]
    st1_1y_b = b1y.get("eqN_contrib_st1_pct", b1y["contrib_st1_nav_pct"]) if (not is_gate) else b1y["contrib_st1_nav_pct"]
    st1_rec_b = brec.get("eqN_contrib_st1_pct", brec["contrib_st1_nav_pct"]) if (not is_gate) else brec["contrib_st1_nav_pct"]
    a1y_sp, arec_sp = a1y["dew_spread_pp"], arec["dew_spread_pp"]
    a1y_st, arec_st = a1y["stripTop1_spread_pp"], arec["stripTop1_spread_pp"]
    # 2. True Structural Decay: P3_1Y & P4_Recent BOTH negative, N>=10 (in Dim A minority group or LOO diff), survives stripTop1
    n_eff_1y = min(a1y["n_good"], a1y["n_bad"])
    dim_a_decay = (a1y_sp is not None and arec_sp is not None and a1y_sp < -0.5 and arec_sp < -0.5
                   and a1y_st is not None and arec_st is not None and a1y_st < 0 and arec_st < 0 and n_eff_1y >= 10)
    dim_b_decay = (b1y["diff_total_n"] >= 10 and c1y_b < -2.0 and crec_b < -1.0 and st1_1y_b < 0 and st1_rec_b < 0)
    dim_b_raw_decay = (b1y["diff_total_n"] >= 10 and b1y["contrib_nav_pct"] < -2.0 and brec["contrib_nav_pct"] < -1.0
                       and b1y["contrib_st1_nav_pct"] < 0 and brec["contrib_st1_nav_pct"] < 0)
    if (dim_a_decay and (c1y_b <= 0 or b1y["contrib_nav_pct"] <= 0)) or (dim_b_decay and (a1y_sp is None or a1y_sp <= 0.5)) or (dim_b_raw_decay and dim_a_decay):
        return "[近期真拖累/结构衰减]"
    # 3. Core Backbone: positive long-term AND positive recent (P3_1Y & P4_Recent) surviving stripTop1
    long_pos = (
        (b_old["contrib_nav_pct"] > 0 or b_25["contrib_nav_pct"] > 0)
        or ((dim_a["P1_Old"]["dew_spread_pp"] or 0) > 0.5 and (dim_a["P2_2025"]["dew_spread_pp"] or 0) > 0.5)
    )
    rec_pos_b = (b1y["contrib_nav_pct"] > 0 and brec["contrib_nav_pct"] >= 0 and b1y["contrib_st1_nav_pct"] >= 0)
    rec_pos_a = (a1y_sp is not None and arec_sp is not None and a1y_sp > 0.3 and arec_sp > 0.3 and (a1y_st or 0) > 0)
    if long_pos and (rec_pos_b or rec_pos_a) and (c1y_b >= -1.0) and (a1y_sp is None or a1y_sp >= -0.5):
        return "[核心铁脊梁]"
    return "[样本过小/噪声波动]"

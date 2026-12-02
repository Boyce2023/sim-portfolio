#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared data loaders, rounding, and stat helpers for QMT 1Y microstructure audit."""
import math
import sys
import numpy as np
import pandas as pd

SIM = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{SIM}/backtests_astock/qmt_1y_microstructure_audit_20261202"
sys.path.insert(0, f"{SIM}/backtests_astock/open_miss_pullback_audit_20261202")
import run_audit as ra

W_START = "2025-12-04"
W_END = "2026-11-20"
CANON_0925_IDS = {
    "1a_1to2_0925_v20", "2a_2to3_slot", "3a_3to4_0925_slot", "4_slot_4to5",
    "5a_pry_slot", "6a_20cm_S82", "7a_high_0925", "8a_fangong_tape17",
}
POOL_0925_IDS = {
    "1c_1to2_0925_pool", "2b_2to3_pool", "3b_3to4_0925_pool", "4_raw_4to5",
    "5b_pry_pool", "6b_20cm_A76", "7a_high_0925", "8b_fangong_union22",
}


def round2(x: float) -> float:
    return math.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0


def calc_cage_cap(px: float, zt_px: float = np.nan) -> float:
    cap = round2(max(px * 1.02, px + 0.10))
    if np.isfinite(zt_px) and zt_px > 0:
        cap = min(cap, zt_px)
    return cap


def pre_bury_px(op: float, zt_px: float = np.nan, max_chase_pct: float = 1.5) -> float:
    gold = round2(max(op * 1.015, op + 0.06))
    max_ok = round2(op * (1.0 + max_chase_pct / 100.0))
    px = min(gold, max_ok)
    if np.isfinite(zt_px) and zt_px > 0:
        px = min(px, zt_px)
    return max(0.01, px)


def is_ins_a_reject(pre_px: float, ask1: float) -> bool:
    """True when continuous auction ask1 drops enough to trip +2%/+0.10 buy cage."""
    if not (np.isfinite(ask1) and ask1 > 0 and np.isfinite(pre_px)):
        return False
    return pre_px > round2(max(ask1 * 1.02, ask1 + 0.10)) + 1e-9


def calc_stats(arr: np.ndarray, total_denom: int = None) -> dict:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    n = int(len(a))
    if n == 0:
        return {
            "n": 0, "fill_pct": 0.0 if total_denom else None,
            "wr_pct": None, "mean_pct": None, "med_pct": None,
            "big_loss_pct": None, "opp_mean_pct": 0.0 if total_denom else None,
        }
    res = {
        "n": n,
        "wr_pct": round(float((a > 0).mean() * 100.0), 2),
        "mean_pct": round(float(a.mean() * 100.0), 2),
        "med_pct": round(float(np.median(a) * 100.0), 2),
        "big_loss_pct": round(float((a <= -0.07).mean() * 100.0), 2),
    }
    if total_denom and total_denom > 0:
        res["fill_pct"] = round(n / total_denom * 100.0, 2)
        res["opp_mean_pct"] = round(float(a.sum() / total_denom * 100.0), 2)
    return res


def dist_stats(arr: np.ndarray, scale: float = 1.0, dec: int = 2) -> dict:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)] * scale
    if len(a) == 0:
        return {"n": 0}
    return {
        "n": int(len(a)),
        "min": round(float(np.min(a)), dec),
        "p5": round(float(np.percentile(a, 5)), dec),
        "p10": round(float(np.percentile(a, 10)), dec),
        "p25": round(float(np.percentile(a, 25)), dec),
        "med": round(float(np.median(a)), dec),
        "mean": round(float(np.mean(a)), dec),
        "p75": round(float(np.percentile(a, 75)), dec),
        "p90": round(float(np.percentile(a, 90)), dec),
        "max": round(float(np.max(a)), dec),
    }


def load_context() -> dict:
    m1 = pd.read_parquet(f"{SIM}/data/qmt_1y_1m_bars_202512_202611.parquet")
    tk = pd.read_parquet(f"{SIM}/data/qmt_1y_open15m_ticks_202611.parquet")
    pairs = set(zip(m1["c6"], m1["dt"]))
    dmap = ra.load_daily_lookup(pairs)
    for k, v in dmap.items():
        c6 = k[0]
        lim = 0.20 if c6.startswith(("300", "301", "688", "689")) else 0.10
        v["dt_px"] = round2(v["pre_c"] * (1.0 - lim)) if np.isfinite(v["pre_c"]) else np.nan

    m1_map = {}
    for (c6, dt), grp in m1.groupby(["c6", "dt"], sort=False):
        g = grp.sort_values("hhmm")
        m1_map[(c6, dt)] = {
            "hhmm": g["hhmm"].to_numpy(int),
            "open": g["open"].to_numpy(float),
            "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float),
            "close": g["close"].to_numpy(float),
            "vol": g["volume"].to_numpy(float),
            "amt": g["amount"].to_numpy(float),
            "by_hhmm": {int(r.hhmm): r for r in g.itertuples(index=False)},
        }

    tk_map = {}
    for (c6, dt), grp in tk.groupby(["c6", "dt"], sort=False):
        tk_map[(c6, dt)] = grp.sort_values("hhmmss_ms").reset_index(drop=True)

    raw_ds = ra.load_all_datasets()
    ds_1y = []
    for d in raw_ds:
        df = d["df"].copy()
        df["buy_date"] = df["buy_date"].astype(str).str[:10]
        ec = "exit_date" if "exit_date" in df.columns else ("exit_date_h5" if "exit_date_h5" in df.columns else None)
        df["ex_dt"] = df[ec].astype(str).str[:10] if ec else ""
        df["ex_hhmm"] = df["exit_hhmm"].astype(str) if "exit_hhmm" in df.columns else ""
        sub = df[(df["buy_date"] >= W_START) & (df["buy_date"] <= W_END)].copy()
        ds_1y.append({
            "id": d["id"], "order": d["order"], "name": d["name"],
            "is_0925_direct": d["is_0925_direct"], "fee_bps": d["fee_bps"],
            "df_all": df, "df": sub,
        })

    return {"m1": m1, "tk": tk, "dmap": dmap, "m1_map": m1_map, "tk_map": tk_map, "ds_1y": ds_1y}

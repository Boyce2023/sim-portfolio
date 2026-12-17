#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_metrics.py — Single-leg 80/120bps MTM, Top-2 Win Trim, Equal-N & Dim-A evaluators."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from _w8_common import WINDOWS_4, apply_l4_s5_e02, ret80_to_120, welch_p


def select_single_slot(cands: pd.DataFrame, is_l2: bool = False) -> pd.DataFrame:
    if cands.empty:
        return cands.iloc[0:0].copy()
    d = cands.copy()
    d["_rk_sc"] = d["score"].astype(float) + (d["l2_tiebreak_bonus"].fillna(0.0).astype(float) if is_l2 else 0.0)
    d = d.sort_values(["buy_date", "_rk_sc", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort")
    picked, busy_until = [], ""
    for bd, g in d.groupby("buy_date", sort=True):
        if busy_until and bd <= busy_until:
            continue
        r = g.iloc[0]
        picked.append(r)
        busy_until = str(r["exit_date"])[:10]
    return pd.DataFrame(picked).reset_index(drop=True) if picked else cands.iloc[0:0].copy()


def _mtm_curve(pk: pd.DataFrame, cal: list[str], lo: str, hi: str, fee_bps: float) -> tuple[float, float]:
    day_m: dict[str, float] = {}
    scale = (1.0 - fee_bps / 10000.0) / 0.992
    for r in pk.itertuples(index=False):
        mp = getattr(r, "mtm_pairs_json", None)
        if mp and isinstance(mp, str) and mp.startswith("["):
            pairs = json.loads(mp)
            for idx_p, (d_s, mv) in enumerate(pairs):
                ds = str(d_s)[:10]
                m_use = float(mv) * (scale if idx_p == len(pairs) - 1 else 1.0)
                day_m[ds] = day_m.get(ds, 1.0) * m_use
        else:
            ed = str(r.exit_date)[:10]
            nr = float(r.net_ret) if fee_bps == 80.0 else float(ret80_to_120(r.net_ret))
            day_m[ed] = day_m.get(ed, 1.0) * (1.0 + nr)
    dts = [d for d in cal if lo <= d <= hi]
    eq, pk_eq, mdd = 1.0, 1.0, 0.0
    for d in dts:
        if d in day_m:
            eq *= day_m[d]
        if eq > pk_eq:
            pk_eq = eq
        dd = eq / pk_eq - 1.0
        if dd < mdd:
            mdd = dd
    return float(eq), float(mdd * 100.0)


def eval_single_slot_window(cands: pd.DataFrame, cal: list[str], c3_ret_map: dict[str, float], lo: str, hi: str, is_l2: bool = False) -> dict[str, Any]:
    sub = cands[(cands["buy_date"] >= lo) & (cands["buy_date"] <= hi)].copy()
    dts_w = [d for d in cal if lo <= d <= hi]
    c3x = float(np.prod([1.0 + float(c3_ret_map.get(d, 0.0)) for d in dts_w])) if dts_w else 1.0
    if sub.empty:
        return {
            "n": 0, "wr80%": 0.0, "wr120%": 0.0, "avg80%": 0.0, "avg120%": 0.0,
            "nav80x": 1.0, "nav120x": 1.0, "exTop2_80x": 1.0, "exTop2_120x": 1.0,
            "mdd80%": 0.0, "mdd120%": 0.0, "calmar120": 0.0, "c300x": round(c3x, 4),
            "ex300_120pp": round((1.0 - c3x) * 100.0, 2), "dew120%": 0.0, "picked_keys": [],
        }
    pk = select_single_slot(sub, is_l2=is_l2)
    r80 = pk["net_ret"].to_numpy(float)
    r120 = ret80_to_120(r80)
    nav80, mdd80 = _mtm_curve(pk, cal, lo, hi, 80.0)
    nav120, mdd120 = _mtm_curve(pk, cal, lo, hi, 120.0)
    s80, s120 = np.sort(r80), np.sort(r120)
    ex2_80 = float(np.prod(1.0 + s80[:-2])) if len(s80) > 2 else 1.0
    ex2_120 = float(np.prod(1.0 + s120[:-2])) if len(s120) > 2 else 1.0
    yrs = max(len(dts_w) / 242.0, 0.1)
    cal120 = ((nav120 ** (1.0 / yrs) - 1.0) * 100.0) / abs(mdd120) if (mdd120 < -1e-6 and nav120 > 0) else 0.0
    sub_120 = ret80_to_120(sub["net_ret"].to_numpy(float))
    dew_120 = pd.Series(sub_120).groupby(sub["buy_date"].to_numpy()).mean()
    keys = [(str(r.buy_date)[:10], str(r.code6).zfill(6), float(r.net_ret)) for r in pk.itertuples(index=False)]
    return {
        "n": int(len(r80)), "wr80%": round(float((r80 > 0).mean() * 100.0), 1),
        "wr120%": round(float((r120 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r80.mean() * 100.0), 2), "avg120%": round(float(r120.mean() * 100.0), 2),
        "nav80x": round(nav80, 4), "nav120x": round(nav120, 4),
        "exTop2_80x": round(ex2_80, 4), "exTop2_120x": round(ex2_120, 4),
        "mdd80%": round(mdd80, 2), "mdd120%": round(mdd120, 2), "calmar120": round(cal120, 2),
        "c300x": round(c3x, 4), "ex300_120pp": round((nav120 - c3x) * 100.0, 2),
        "dew120%": round(float(dew_120.mean() * 100.0), 2), "picked_keys": keys,
    }


def eval_dim_a(df: pd.DataFrame, good_m: np.ndarray, bad_m: np.ndarray) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    bd = df["buy_date"].astype(str).to_numpy()
    for wn, lo, hi in WINDOWS_4:
        wm = (bd >= lo) & (bd <= hi)
        dg, db = df.loc[wm & good_m], df.loc[wm & bad_m]
        ga = dg.groupby("buy_date")["net_ret"].mean().to_numpy(float) if not dg.empty else np.array([])
        gb = db.groupby("buy_date")["net_ret"].mean().to_numpy(float) if not db.empty else np.array([])
        sp = float((np.mean(ga) - np.mean(gb)) * 100.0) if (len(ga) and len(gb)) else np.nan
        st2_g = float(np.mean(np.sort(ga)[:-2]) * 100.0) if len(ga) > 2 else (float(np.mean(ga) * 100.0) if len(ga) else np.nan)
        st2_b = float(np.mean(np.sort(gb)[:-2]) * 100.0) if len(gb) > 2 else (float(np.mean(gb) * 100.0) if len(gb) else np.nan)
        sp_t2 = (st2_g - st2_b) if (np.isfinite(st2_g) and np.isfinite(st2_b)) else np.nan
        out[wn] = {
            "ng": int(len(dg)), "nb": int(len(db)),
            "sp_pp": round(sp, 2) if np.isfinite(sp) else None,
            "sp_exTop2_pp": round(sp_t2, 2) if np.isfinite(sp_t2) else None,
            "pval": round(welch_p(ga, gb), 4),
        }
    return out


def _diff_keys(b_keys: list, l_keys: list) -> dict[str, Any]:
    bm = {(d, c): r for d, c, r in b_keys}
    lm = {(d, c): r for d, c, r in l_keys}
    dr = [bm[k] for k in bm if k not in lm]
    ad = [lm[k] for k in lm if k not in bm]
    return {
        "drop_n": len(dr),
        "drop_avg80%": round(float(np.mean(dr) * 100.0), 2) if dr else None,
        "add_n": len(ad),
        "add_avg80%": round(float(np.mean(ad) * 100.0), 2) if ad else None,
        "diff_n": len(dr) + len(ad),
    }


def _find_eq_n(df: pd.DataFrame, km_ns: np.ndarray, sc_loo: np.ndarray, lo: str, hi: str, target_n: int, is_l2: bool = False) -> pd.DataFrame:
    if target_n <= 0:
        return df.iloc[0:0].copy()
    bd = df["buy_date"].astype(str).to_numpy()
    el = km_ns & (bd >= lo) & (bd <= hi)
    sub = df.loc[el].copy()
    if sub.empty:
        return sub
    sub["score"] = sc_loo[el]
    if len(sub) <= target_n:
        return sub
    sub["_rk"] = sub["score"] + (sub["l2_tiebreak_bonus"].fillna(0.0) if is_l2 else 0.0)
    return sub.sort_values(["_rk", "tie_amt_bps", "code6"], ascending=[False, False, True], kind="mergesort").iloc[:target_n].drop(columns=["_rk"]).copy()


def eval_dim_b_loo(
    df: pd.DataFrame, base_m: dict[str, dict], base_cnt: dict[str, int],
    km_loo: np.ndarray, sc_loo: np.ndarray, km_ns: np.ndarray | None,
    cal: list[str], c3_ret: dict[str, float], is_gate: bool = False, is_l2: bool = False,
    is_l4_e02: bool = False, apply_e02: bool = True,
) -> dict[str, dict[str, Any]]:
    sub_l = df.loc[km_loo].copy()
    sub_l["score"] = sc_loo[km_loo]
    if is_l4_e02:
        sub_l = apply_l4_s5_e02(sub_l, apply_e02=apply_e02)
    out: dict[str, dict[str, Any]] = {}
    for wn, lo, hi in WINDOWS_4:
        bm = base_m[wn]
        lm = eval_single_slot_window(sub_l, cal, c3_ret, lo, hi, is_l2=is_l2)
        ds = _diff_keys(bm["picked_keys"], lm["picked_keys"])
        # Note: delta_on_drop = LOO minus BASE (positive means DROPPING factor HELPS!)
        rec = {
            "base_n": bm["n"], "loo_n": lm["n"],
            "base_nav80x": bm["nav80x"], "loo_nav80x": lm["nav80x"],
            "base_nav120x": bm["nav120x"], "loo_nav120x": lm["nav120x"],
            "d_nav80_pct": round((lm["nav80x"] / max(bm["nav80x"], 1e-9) - 1.0) * 100.0, 2),
            "d_nav120_pct": round((lm["nav120x"] / max(bm["nav120x"], 1e-9) - 1.0) * 100.0, 2),
            "d_exTop2_120_pct": round((lm["exTop2_120x"] / max(bm["exTop2_120x"], 1e-9) - 1.0) * 100.0, 2),
            "base_mdd120%": bm["mdd120%"], "loo_mdd120%": lm["mdd120%"],
            "d_mdd120_pp": round(lm["mdd120%"] - bm["mdd120%"], 2),
            "d_ex300_120pp": round(lm["ex300_120pp"] - bm["ex300_120pp"], 2),
            "d_dew120_pp": round(lm["dew120%"] - bm["dew120%"], 2),
            "loo_wr120%": lm["wr120%"], "d_wr120_pp": round(lm["wr120%"] - bm["wr120%"], 1),
            **ds,
        }
        if (not is_gate) and (km_ns is not None):
            eq_df = _find_eq_n(df, km_ns, sc_loo, lo, hi, base_cnt[wn], is_l2=is_l2)
            if is_l4_e02:
                eq_df = apply_l4_s5_e02(eq_df, apply_e02=apply_e02)
            em = eval_single_slot_window(eq_df, cal, c3_ret, lo, hi, is_l2=is_l2)
            rec["eqN_d_nav120_pct"] = round((em["nav120x"] / max(bm["nav120x"], 1e-9) - 1.0) * 100.0, 2)
            rec["eqN_d_exTop2_120_pct"] = round((em["exTop2_120x"] / max(bm["exTop2_120x"], 1e-9) - 1.0) * 100.0, 2)
            rec["eqN_d_dew120_pp"] = round(em["dew120%"] - bm["dew120%"], 2)
        out[wn] = rec
    return out

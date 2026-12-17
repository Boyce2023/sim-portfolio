#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_s61_sim.py — Helper for S6.1 single-slot ablation with astock2 resonance & F_Joint."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from _w2_common import RD_PREV, SIM, STRAT_SCALE, W4_DIR, add_derived_res_cols, tag_stock_resonance

for _p in (RD_PREV, W4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3_portfolio_ablation as p3  # noqa: E402


def apply_fjoint_to_s61_df(d: pd.DataFrame, fmap: dict[tuple[str, str, str], dict[str, Any]]) -> pd.DataFrame:
    """Apply exact F_Joint_1to2QS_3to4_L1Pen4 rules onto an S6.1 pool DataFrame."""
    out = d.copy()
    out["buy_date"] = out["buy_date"].astype(str).str[:10]
    out["code6"] = out["code6"].astype(str).str.zfill(6)
    cols = ("dd20_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d")
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
        miss = out[c].isna()
        if miss.any():
            out.loc[miss, c] = [
                fmap.get((str(r.sid), r.buy_date, r.code6), {}).get(c, np.nan)
                for r in out.loc[miss].itertuples(index=False)
            ]

    def _adj(df_in: pd.DataFrame, sid: str, mask: pd.Series, delta: float, thr: float, s_thr: float | None = None, s_tier: str = "", a_tier: str = "") -> pd.DataFrame:
        res = df_in.copy()
        hit = (res["sid"] == sid) & mask.fillna(False)
        if not hit.any():
            return res
        res.loc[hit, "score"] = res.loc[hit, "score"].astype(float) + delta
        res = res[~(hit & (res["score"].astype(float) < thr))].copy().reset_index(drop=True)
        if s_thr is not None and s_tier and a_tier:
            dem = (res["sid"] == sid) & (res["score"].astype(float) < s_thr) & (res["tier"] == s_tier)
            res.loc[dem, "tier"] = a_tier
        return res

    m1 = (out["dd20_hl"] < -0.35) | ((out["dd20_hl"] < -0.25) & (out["runup_20d_hl"] >= 0.25) & (out["overhead_amt_ratio_20d"] >= 0.85))
    out = _adj(out, "s_1to2", m1, -45.0, 304.8, 340.0, "1to2_S(>=340)", "1to2_A(304.8-339.9)")
    m3 = out["dd20_hl"].between(-0.25, -0.10, inclusive="both") & (out["pos20_cc"] <= 0.50)
    out = _adj(out, "s_3to4", m3, -15.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")
    out = _adj(out, "s_20cm_l1_lowopen", out["days_since_peak_60d"] > 20, -4.0, 70.0)
    return out


def tag_s61_df(df: pd.DataFrame, prev_all: dict[str, str], daily_sig: dict, l3_info: dict, code_to_l3: dict) -> pd.DataFrame:
    """Attach strict PIT astock2 resonance columns onto S6.1 pool DataFrame (s_duli_4b uses T-1)."""
    out = df.copy()
    rows = []
    for r in out.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        sd_raw = getattr(r, "sig_date", "")
        sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_all.get(bd, "")
        if str(r.sid) == "s_duli_4b" or sd >= bd:
            sd = prev_all.get(bd, "")
        if str(r.sid) == "s_fangong" and getattr(r, "legs_json", None):
            legs = json.loads(r.legs_json) if isinstance(r.legs_json, str) else r.legs_json
            ltags = [tag_stock_resonance(str(lg["code6"]).zfill(6), sd, daily_sig, l3_info, code_to_l3) for lg in legs]
            agg = {
                "in_l3": any(t["in_l3"] for t in ltags),
                "is_table_a_stock": any(t["is_table_a_stock"] for t in ltags),
                "ai_rank": min(t["ai_rank"] for t in ltags),
            }
            for k in ltags[0]:
                if k not in agg and isinstance(ltags[0][k], bool):
                    agg[k] = any(bool(t[k]) for t in ltags)
            rows.append(agg)
        else:
            t = tag_stock_resonance(str(r.code6).zfill(6), sd, daily_sig, l3_info, code_to_l3)
            rows.append({k: v for k, v in t.items() if isinstance(v, (bool, int))})
    tdf = pd.DataFrame(rows)
    for c in tdf.columns:
        out[c] = tdf[c].values
    return add_derived_res_cols(out)


def make_w2_rank_fn(mode: str = "base", res_col: str = "ai_top2_no_r2r1") -> Callable[[dict[str, Any], str, Any], tuple]:
    """Build S6.1 rank_fn supporting Mechanism B (score_only) & Mechanism C (within/cross tier)."""
    def _fn(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sid = str(r["sid"])
        bh = int(r["buy_hhmm"])
        sc = float(r["score"])
        tier = str(r.get("tier", sid))
        tie_last = -float(r.get("tie_amt_bps", 0.0) or 0.0)
        p_val = float(p3.S45_PRIO[sid])
        is_w = 1 if bool(r.get("is_wide", False)) else 0
        grp = 0.0 if p_val < 10.0 else p_val
        if sid in p3.RANGLU_SIDS:
            base_mid = float(p3.S45_SUB[sid])
            phase = 0
        elif sid in ("s_4to5", "s_fangong"):
            base_mid = p_val
            phase = 0
        else:
            base_mid = p_val
            phase = 0 if (bh == 925 or tier in p3.T1_S_TIERS) else 1
        res_flag = 1 if bool(r.get(res_col, False)) else 0
        if mode == "within_tier":
            return (is_w, grp, -res_flag, phase, base_mid, -sc, bh, tie_last)
        if mode == "within_tier_same_phase":
            return (is_w, grp, phase, -res_flag, base_mid, -sc, bh, tie_last)
        if mode == "cross_tier":
            return (is_w, -res_flag, grp, phase, base_mid, -sc, bh, tie_last)
        if mode == "cross_tier_same_phase":
            return (is_w, phase, -res_flag, grp, base_mid, -sc, bh, tie_last)
        return (is_w, grp, phase, base_mid, -sc, bh, tie_last)
    return _fn


def inject_promoted_into_s61(
    base_df: pd.DataFrame,
    pool_2y: pd.DataFrame,
    bonus_fn: Callable[[pd.DataFrame], np.ndarray],
    score_col: str = "score",
    min_dt: str = "2025-02-13",
    max_dt: str = "2026-12-03",
) -> pd.DataFrame:
    """Apply bonus to base_df & inject newly promoted near-threshold rows from pool_2y."""
    out = base_df.copy()
    out["buy_date"] = out["buy_date"].astype(str).str[:10]
    out["code6"] = out["code6"].astype(str).str.zfill(6)
    # Apply bonus to existing S6.1 rows (for Mech B / score rerank)
    out["score"] = out["score"].astype(float) + bonus_fn(out)

    # Identify newly promoted candidates from pool_2y
    sub = pool_2y[(pool_2y["buy_date"] >= min_dt) & (pool_2y["buy_date"] <= max_dt)].copy()
    b_vec = bonus_fn(sub)
    sc_base = sub[score_col].to_numpy(float)
    thr = sub["thr"].to_numpy(float)
    new_sc = sc_base + b_vec
    promo_m = (sc_base < thr) & (new_sc >= thr)
    if not promo_m.any():
        return out

    exist_keys = set(zip(out["buy_date"], out["sid"].astype(str), out["code6"]))
    add_rows = []
    for r, nsc in zip(sub.loc[promo_m].to_dict("records"), new_sc[promo_m]):
        key = (str(r["buy_date"])[:10], str(r["sid"]), str(r["code6"]).zfill(6))
        if key in exist_keys:
            continue
        exist_keys.add(key)
        rec = {k: np.nan for k in out.columns}
        rec.update({
            "buy_date": key[0], "sig_date": str(r["sig_date"])[:10], "exit_date": str(r["exit_date"])[:10],
            "buy_hhmm": int(r["buy_hhmm"]), "exit_hhmm": int(r["exit_hhmm"]),
            "code6": key[2], "name": str(r["name"]), "sid": key[1], "strategy": key[1],
            "tier": str(r["tier"]), "score": float(nsc), "net_ret": float(r["net_ret_080"]),
            "mtm_pairs_json": str(r["mtm_pairs_json"]), "is_untrig": bool(r["is_untrig"]),
            "tie_amt_bps": float(r["tie_amt_bps"]), "is_wide": bool(r["is_wide"]),
            "legs_json": None, "prio": float(p3.S45_PRIO.get(key[1], 10.0)),
        })
        for col in ("in_l3", "is_table_a_stock", "ai_rank", "ai_r1", "ai_top2", "ai_top3", "ai_avoid",
                    "R2_to_R1", "consec_r1_2d", "consec_top2_2d", "d1_first_top2",
                    "ai_r1_no_r2r1", "ai_top2_no_r2r1", "ai_top3_no_r2r1",
                    "ai_top2_tech", "ai_r1_no_r2r1_tech", "ai_top2_no_r2r1_tech",
                    "dd20_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"):
            if col in r and col in out.columns:
                rec[col] = r[col]
        add_rows.append(rec)
    if add_rows:
        out = pd.concat([out, pd.DataFrame(add_rows)], ignore_index=True)
    return out

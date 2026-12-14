#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l53_track_guard.py: Strictly-PIT L5.3 (L53_POL_HYB) guards for v3_long_term_strategy."""
from __future__ import annotations

from bisect import bisect_right
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ELO_PQ = DATA_DIR / "mainline_master/stock_wave_elo_pit_5y.parquet"
ELO_FALLBACK_PQ = Path(__file__).resolve().parents[2] / "backtests_astock2/rd064_wave_leader_engine_20261214/stock_wave_elo_pit_5y.parquet"
ML_PIT_PQ = DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet"
ML_LIVE_PQ = DATA_DIR / "mainline_master/all_a_mainline_live_master.parquet"
MKT_REF_PQ = DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet"


def build_l53_ctx(as_of: str, use_live_master_from: str = "2026-12-14") -> dict[str, Any]:
    """Load compact strictly-PIT Wave-Elo, mainline core_tier, and market-turnover tables."""
    cut = str(as_of)[:10]
    elo_p = ELO_PQ if ELO_PQ.exists() else ELO_FALLBACK_PQ
    elo = pd.read_parquet(elo_p, columns=["as_of_date", "code6", "miss_streak", "wave_elo_score", "lead_cnt", "defected_flag"])
    elo["d"] = elo["as_of_date"].astype(str).str[:10]
    elo = elo[elo["d"] <= cut].sort_values(["code6", "d"])
    elo_map: dict[str, tuple[list[str], list[int], list[float], list[int], list[bool]]] = {}
    for c6, g in elo.groupby(elo["code6"].astype(str).str.zfill(6), sort=False):
        elo_map[str(c6)] = (
            g["d"].tolist(), g["miss_streak"].fillna(0).astype(int).tolist(),
            g["wave_elo_score"].fillna(1000.0).astype(float).tolist(),
            g["lead_cnt"].fillna(0).astype(int).tolist(), g["defected_flag"].fillna(False).astype(bool).tolist(),
        )
    ml = pd.read_parquet(ML_PIT_PQ, columns=["as_of_date", "code6", "stock_ml_rank", "core_tier", "l1_id", "l2_id"])
    ml["d"] = ml["as_of_date"].astype(str).str[:10]
    ml = ml[(ml["stock_ml_rank"] == 1) & (ml["d"] <= cut)].drop_duplicates(["d", "code6"]).sort_values(["code6", "d"])
    ml_map: dict[str, tuple[list[str], list[str], list[str], list[str]]] = {}
    for c6, g in ml.groupby(ml["code6"].astype(str).str.zfill(6), sort=False):
        ml_map[str(c6)] = (
            g["d"].tolist(), g["core_tier"].fillna("NONE").astype(str).tolist(),
            g["l1_id"].fillna("NONE").astype(str).tolist(), g["l2_id"].fillna("NONE").astype(str).tolist(),
        )
    live_map: dict[str, tuple[str, str, str]] = {}
    if use_live_master_from and ML_LIVE_PQ.exists():
        lm = pd.read_parquet(ML_LIVE_PQ, columns=["code6", "primary_core_tier", "primary_l1_id", "primary_l2_id"])
        for r in lm.itertuples(index=False):
            live_map[str(r.code6).zfill(6)] = (str(r.primary_core_tier or "NONE"), str(r.primary_l1_id or "NONE"), str(r.primary_l2_id or "NONE"))
    amt_map: dict[str, float] = {}
    if MKT_REF_PQ.exists():
        mr = pd.read_parquet(MKT_REF_PQ, columns=["trade_date", "mkt_amt_yi"]).drop_duplicates("trade_date")
        amt_map = {str(d)[:10]: float(v) for d, v in zip(mr["trade_date"], mr["mkt_amt_yi"]) if pd.notna(v)}
    return {
        "elo_map": elo_map, "ml_map": ml_map, "live_map": live_map, "amt_map": amt_map,
        "use_live_master_from": str(use_live_master_from or ""),
        "elo_max_date": str(elo["d"].max()) if len(elo) else "", "ml_max_date": str(ml["d"].max()) if len(ml) else "",
    }


def _lookup_elo(ctx: dict[str, Any], c6: str, target_date: str) -> tuple[int, float, int, bool]:
    rec = ctx["elo_map"].get(c6)
    if not rec:
        return (0, 1000.0, 0, False)
    i = bisect_right(rec[0], target_date) - 1
    return (0, 1000.0, 0, False) if i < 0 else (rec[1][i], rec[2][i], rec[3][i], rec[4][i])


def _lookup_ml(ctx: dict[str, Any], c6: str, target_date: str) -> tuple[str, str, str]:
    um = ctx.get("use_live_master_from") or ""
    if um and target_date >= um and c6 in ctx["live_map"]:
        return ctx["live_map"][c6]
    rec = ctx["ml_map"].get(c6)
    if not rec:
        return ("NONE", "NONE", "NONE")
    i = bisect_right(rec[0], target_date) - 1
    return ("NONE", "NONE", "NONE") if i < 0 else (rec[1][i], rec[2][i], rec[3][i])


def apply_l53_guards(
    active_cands: list[dict[str, Any]], target_date: str, env: dict[str, Any], t: int,
    spec: dict[str, Any], l53_ctx: dict[str, Any], thr: float = 95.0,
) -> dict[str, Any]:
    """Apply L5.3 (L53_POL_HYB): (1) >=1.3T non-POL Top-1 miss>=2 non-bumping cash; (2) POL T4 -10pt (floor 95.01)."""
    d = str(target_date)[:10]
    mkt_yi = l53_ctx["amt_map"].get(d)
    mkt_src = "mainline_reflexivity_pit"
    if mkt_yi is None or not np.isfinite(mkt_yi):
        mkt_yi = float(np.where(env["ht"][t], env["amt_yi"][t], 0.0).sum(dtype=np.float64))
        mkt_src = "env_amt_yi_live"
    elo_max_d = str(l53_ctx.get("elo_max_date", ""))
    cal_arr = [str(x)[:10] for x in env.get("cal", [])]
    if elo_max_d and cal_arr:
        elo_pos = bisect_right(cal_arr, elo_max_d) - 1
        elo_lag_td = max(0, int(t) - int(elo_pos)) if elo_pos >= 0 else 999
    else:
        elo_lag_td = 999
    elo_stale_thr = int(spec.get("l53_elo_amber_lag_td", 3))
    elo_amber = bool(elo_lag_td > elo_stale_thr)
    elo_health = "AMBER_STALE" if elo_amber else "OK"
    meta: dict[str, Any] = {
        "as_of": d, "model_id": str(spec.get("model_id", "L53_POL_HYB")),
        "mkt_amt_yi": round(float(mkt_yi), 2), "mkt_amt_src": mkt_src,
        "elo_max_date": elo_max_d, "elo_lag_td": int(elo_lag_td),
        "elo_health": elo_health, "elo_amber_stale": elo_amber,
        "ml_max_date": l53_ctx.get("ml_max_date", ""),
        "nonpol_miss2_veto": False, "nonpol_miss2_blocked": None, "pol_t4_penalized": [],
    }
    if not active_cands:
        return meta
    active_cands.sort(key=lambda x: (-int(bool(x.get("passed"))), -int(x["non_dead"]), -float(x["score"]), -float(x["tie_ortho"]), str(x["code"])))
    for idx, r in enumerate(active_cands):
        if not (r.get("passed") or idx < 15):
            continue
        c6 = str(r["code"]).zfill(6)
        ms, esc, lc, df_f = _lookup_elo(l53_ctx, c6, d)
        ct, l1i, l2i = _lookup_ml(l53_ctx, c6, d)
        r.update({"wave_elo_miss_streak": ms, "wave_elo_score": round(esc, 2), "wave_elo_lead_cnt": lc, "wave_elo_defected": df_f, "mainline_core_tier": ct, "mainline_l1_id": l1i, "mainline_l2_id": l2i})
    passed = [r for r in active_cands if r.get("passed")]
    if not passed:
        return meta
    top1 = passed[0]
    if bool(spec.get("l53_nonpol_miss2_veto_enabled", True)) and str(top1.get("branch", "")) != "POL":
        if float(mkt_yi) >= float(spec.get("l53_mkt_amt_ge", 13000.0)) and int(top1.get("wave_elo_miss_streak", 0)) >= int(spec.get("l53_miss_ge", 2)):
            meta["nonpol_miss2_veto"] = True
            meta["nonpol_miss2_blocked"] = {
                "code": top1["code"], "name": top1["name"], "branch": top1["branch"],
                "score_before_gate": round(float(top1["score"]), 4), "miss_streak": int(top1["wave_elo_miss_streak"]),
                "mkt_amt_yi": round(float(mkt_yi), 2), "mainline_l2_id": top1.get("mainline_l2_id", "NONE"),
            }
            for r in passed:
                r["score_before_l53_veto"] = round(float(r["score"]), 4)
                r["passed"] = False
                r["l53_vetoed"] = True
            return meta
    if bool(spec.get("l53_pol_t4_penalty_enabled", True)):
        pen = float(spec.get("l53_pol_t4_penalty_pts", 10.0))
        flr = float(spec.get("l53_pol_t4_floor", 95.01))
        for r in passed:
            if str(r.get("branch", "")) == "POL" and str(r.get("mainline_core_tier", "")) == "T4_边缘观察":
                old_sc = float(r["score"])
                new_sc = round(max(old_sc - pen, flr), 4)
                r["score_before_l53_pol_t4"] = round(old_sc, 4)
                r["score"] = new_sc
                r["excess"] = round(new_sc - thr, 4)
                r["l53_pol_t4_penalized"] = True
                meta["pol_t4_penalized"].append({"code": r["code"], "name": r["name"], "old_score": round(old_sc, 4), "new_score": new_sc, "l2_id": r.get("mainline_l2_id", "NONE")})
        if meta["pol_t4_penalized"]:
            active_cands.sort(key=lambda x: (-int(bool(x.get("passed"))), -int(x["non_dead"]), -float(x["score"]), -float(x["tie_ortho"]), str(x["code"])))
    return meta

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_nm_s62_sim.py — Exact S6.2 portfolio runner & standalone shadow-slot simulator."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SCRIPTS = SIM / "scripts"
W2_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system"
for _p in (SCRIPTS, W2_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s62_ssot_lib as lib  # noqa: E402
from _s62_ssot_lib import load_base_ctx, p3  # noqa: E402
from _w2_common import STRAT_SCALE  # noqa: E402
from load_s62_backtest_ssot import load_s62_ssot  # noqa: E402


def build_t2_from_mask(
    tpool: pd.DataFrame,
    mask: pd.Series,
    v3_s62: pd.DataFrame,
    prev_all: dict,
    mkt_amt_t: dict,
    ice_3d_max: dict,
    lo: str,
    hi: str,
    strat_tag: str = "s_a2_tech_top2_yield",
) -> pd.DataFrame:
    """Build Tier2 CashFill candidate df from tight_8pct near-miss mask."""
    sub = tpool[(tpool["buy_date"] >= lo) & (tpool["buy_date"] <= hi)].copy()
    scales = sub["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float) / 100.0
    sc0 = sub["score_fjoint"].to_numpy(float)
    thr = sub["thr"].to_numpy(float)
    untrig = sub["is_untrig"].fillna(False).to_numpy(bool)
    m = mask.reindex(sub.index).fillna(False).to_numpy(bool) & (sc0 < thr) & (sc0 + 8.0 * scales >= thr) & (~untrig) & np.isfinite(sub["net_ret_080"].to_numpy(float))
    if not m.any():
        return pd.DataFrame()
    exist = set(zip(v3_s62["buy_date"].astype(str).str[:10], v3_s62["code6"].astype(str).str.zfill(6)))
    cand = sub.loc[m].copy()
    cand["score"] = (sc0 + 8.0 * scales)[m]
    cand["gross_ret"] = (1.0 + cand["net_ret_080"].astype(float)) / 0.992 - 1.0
    cand = cand[~cand.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in exist, axis=1)]
    if cand.empty:
        return pd.DataFrame()
    return p3.prepare_tier2_candidates(cand, strat_tag, prev_all, mkt_amt_t, ice_3d_max, min_amt_t=0.0, sub_prio=2.0)


def inject_t1_from_mask(v3_s62: pd.DataFrame, tpool: pd.DataFrame, mask: pd.Series, lo: str, hi: str) -> pd.DataFrame:
    """Promote tight_8pct near-miss mask directly into Tier1 v3_s62."""
    out = v3_s62.copy()
    sub = tpool[(tpool["buy_date"] >= lo) & (tpool["buy_date"] <= hi)].copy()
    scales = sub["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float) / 100.0
    sc0, thr = sub["score_fjoint"].to_numpy(float), sub["thr"].to_numpy(float)
    untrig = sub["is_untrig"].fillna(False).to_numpy(bool)
    m = mask.reindex(sub.index).fillna(False).to_numpy(bool) & (sc0 < thr) & (sc0 + 8.0 * scales >= thr) & (~untrig) & np.isfinite(sub["net_ret_080"].to_numpy(float))
    if not m.any():
        return out
    exist = set(zip(out["buy_date"].astype(str).str[:10], out["sid"].astype(str), out["code6"].astype(str).str.zfill(6)))
    adds = []
    for r, nsc in zip(sub.loc[m].to_dict("records"), (sc0 + 8.0 * scales)[m]):
        k = (str(r["buy_date"])[:10], str(r["sid"]), str(r["code6"]).zfill(6))
        if k in exist:
            continue
        exist.add(k)
        rec = {c: np.nan for c in out.columns}
        rec.update({
            "buy_date": k[0], "sig_date": str(r["sig_date"])[:10], "t0_date": str(r["sig_date"])[:10],
            "exit_date": str(r["exit_date"])[:10], "buy_hhmm": int(r["buy_hhmm"]), "exit_hhmm": int(r["exit_hhmm"]),
            "code6": k[2], "name": str(r["name"]), "sid": k[1], "strategy": k[1], "tier": str(r["tier"]),
            "score": float(nsc), "net_ret": float(r["net_ret_080"]), "mtm_pairs_json": str(r["mtm_pairs_json"]),
            "is_untrig": False, "tie_amt_bps": float(r.get("tie_amt_bps", 0.0) or 0.0), "is_wide": bool(r.get("is_wide", False)),
            "prio": float(p3.S45_PRIO.get(k[1], 10.0)), "ai_top2": bool(r.get("ai_top2", False)),
        })
        adds.append(rec)
    return pd.concat([out, pd.DataFrame(adds)], ignore_index=True) if adds else out


def run_shadow_1slot(cand_df: pd.DataFrame, cal: list[str], hs300_map: dict[str, float]) -> dict[str, Any]:
    """Run dedicated independent 1-slot side book on promoted near-miss candidates (never clogs S6.2)."""
    if cand_df.empty:
        return {"n": 0, "wr120": 0.0, "nav80": 1.0, "nav120": 1.0, "nav25": 1.0, "nav26": 1.0, "mdd120": 0.0, "trim2_nav120": 1.0}
    c = cand_df.sort_values(["buy_date", "score"], ascending=[True, False]).copy()
    taken = []
    busy_until = ""
    for r in c.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        if bd < busy_until:
            continue
        taken.append(r)
        busy_until = str(r.exit_date)[:10]
    if not taken:
        return {"n": 0, "wr120": 0.0, "nav80": 1.0, "nav120": 1.0, "nav25": 1.0, "nav26": 1.0, "mdd120": 0.0, "trim2_nav120": 1.0}
    tdf = pd.DataFrame([t._asdict() for t in taken])
    r80 = tdf["net_ret_080"].to_numpy(float)
    r120 = tdf["net_ret_120"].to_numpy(float)
    eq = np.cumprod(1.0 + r120)
    pk = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    r25 = r120[tdf["buy_date"] < "2026-01-01"]
    r26 = r120[tdf["buy_date"] >= "2026-01-01"]
    trim2 = float(np.prod(1.0 + np.sort(r120)[:-2])) if len(r120) > 2 else float(eq[-1])
    return {
        "n": len(tdf), "wr120": round(float((r120 > 0).mean() * 100), 1),
        "nav80": round(float(np.prod(1.0 + r80)), 2), "nav120": round(float(eq[-1]), 2),
        "nav25": round(float(np.prod(1.0 + r25)), 2) if len(r25) else 1.0,
        "nav26": round(float(np.prod(1.0 + r26)), 2) if len(r26) else 1.0,
        "mdd120": round(mdd, 2), "trim2_nav120": round(trim2, 2),
    }

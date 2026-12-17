#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_case_audit_and_perturb.py — Verify >=12 real cases against rd076, SFC, and 5m bars + build score table."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _w2_common import CACHE_DIR, OUT_DIR, RD076_CACHE, SFC_PQ, SIM, STRAT_SCALE, THR_MAP  # noqa: E402

BAR5M_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"


def _load_rd076_map() -> dict[str, list[str]]:
    out = {}
    for src in (
        SIM / "backtests_astock2/rd074_dual_table_allnews_20261215/rd074_validation_cache.jsonl",
        SIM / "backtests_astock2/rd075_consecutive_top2_2y_20261215/rd075_validation_cache.jsonl",
        RD076_CACHE,
    ):
        if not src.exists():
            continue
        for ln in src.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            dt = str(r.get("trade_date") or "")[:10]
            if r.get("parsed"):
                out[dt] = r["parsed"]["bullish_tracks"]
    return out


def main() -> None:
    pack = pickle.load(open(CACHE_DIR / "w2_scored_pools_2y.pkl", "rb"))
    pool = pack["pool"]
    rd076 = _load_rd076_map()

    # Select representative cases across Mech A (promoted), Mech B (rerank), Mech C (collision)
    scales = pool["sid"].map(STRAT_SCALE).to_numpy(float) / 100.0
    bonus8 = np.where(pool["ai_top2_tech"].fillna(False), 8.0 * scales, 0.0)
    promo_tech = pool[(pool["margin"] < 0) & (pool["margin"] + bonus8 >= 0)].copy()

    # Pick up to 8 Mech A promoted cases (both IS_2025 & OOS_2026, winners & losers, incl blocked cases)
    cases: list[dict[str, Any]] = []
    for r in promo_tech.sort_values(["sig_date", "sid"]).to_dict("records"):
        cases.append({"case_type": "MechA_Promo_Top2Tech_p8", **r})

    # Add 2 Mech A non-tech loser/winner examples (e.g. 603505 金石资源 -17.2%, 300164 通源石油 etc.)
    bonus8_all = np.where(pool["ai_top2"].fillna(False), 8.0 * scales, 0.0)
    promo_nt = pool[(pool["margin"] < 0) & (pool["margin"] + bonus8_all >= 0) & (~pool["ai_top2_tech"].fillna(False))]
    for r in promo_nt.head(3).to_dict("records"):
        cases.append({"case_type": "MechA_Promo_NonTech_p8", **r})

    # Add 4 Mech C collision cases (000818 vs 000785 on 2025-02-13; 301357 vs 300584 on 2025-08-05; 003040 vs 000017 on 2026-08-27)
    c_targets = [
        ("MechC_Swap_In", "2025-02-13", "000818"), ("MechC_Swap_Out", "2025-02-13", "000785"),
        ("MechC_Swap_In", "2025-08-05", "301357"), ("MechC_Swap_Out", "2025-08-05", "300584"),
        ("MechC_Unprot_In", "2026-08-27", "003040"), ("MechC_Unprot_Out", "2026-08-27", "000017"),
    ]
    for ctype, bd, c6 in c_targets:
        m = (pool["buy_date"] == bd) & (pool["code6"] == c6)
        if m.any():
            cases.append({"case_type": ctype, **pool.loc[m].iloc[0].to_dict()})

    # Ensure s_5ban / missing S6.1 rows for collision cases are pulled from portfolio_pools_enriched before loading SFC/5m
    pools_s61 = pickle.load(open(SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217/portfolio_pools_enriched.pkl", "rb"))["v3_plus_a"]
    for ctype, bd, c6 in c_targets:
        if not any(x["buy_date"] == bd and x["code6"] == c6 for x in cases):
            m = (pools_s61["buy_date"].astype(str).str[:10] == bd) & (pools_s61["code6"].astype(str).str.zfill(6) == c6)
            if m.any():
                r = pools_s61.loc[m].iloc[0].to_dict()
                cases.append({
                    "case_type": ctype, "sid": r["sid"], "buy_date": bd, "sig_date": str(r.get("sig_date", ""))[:10],
                    "exit_date": str(r["exit_date"])[:10], "buy_hhmm": int(r["buy_hhmm"]), "exit_hhmm": int(r["exit_hhmm"]),
                    "code6": c6, "name": str(r["name"]), "score": float(r["score"]), "thr": np.nan, "margin": np.nan,
                    "net_ret_080": float(r["net_ret"]), "ai_rank": np.nan, "is_table_a_stock": np.nan, "matched_l3_ids": "",
                })

    # Load SFC & 5m bars for all case codes
    c_codes = sorted({str(c["code6"]).zfill(6) for c in cases})
    sfc = pq.read_table(
        SFC_PQ, columns=["date", "code6", "close", "open", "high", "low", "pre_close", "open_ret", "is_yizi", "qfq_factor", "adj_close"],
        filters=[("code6", "in", c_codes), ("date", ">=", "2025-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}

    b5m = pq.read_table(
        BAR5M_PQ, columns=["c6", "date", "hhmm_int", "open", "close"],
        filters=[("c6", "in", c_codes), ("date", ">=", "2025-01-01")],
    ).to_pandas()
    b5m["date"] = b5m["date"].astype(str).str[:10]
    b5m["c6"] = b5m["c6"].astype(str).str.zfill(6)
    b5_lu = {(r.date, r.c6, int(r.hhmm_int)): float(r.close) for r in b5m.itertuples(index=False)}
    # Also map latest bar of exit date if exact exit_hhmm missing
    b5_day_last = b5m.sort_values(["date", "c6", "hhmm_int"]).groupby(["date", "c6"])["close"].last().to_dict()

    # Verify cases against SFC & 5m bars
    audit_rows = []
    for c in cases:
        bd, sd, ed, c6 = str(c["buy_date"])[:10], str(c["sig_date"])[:10], str(c["exit_date"])[:10], str(c["code6"]).zfill(6)
        bh, eh = int(c["buy_hhmm"]), int(c["exit_hhmm"])
        sb, se = sfc_lu.get((bd, c6)), sfc_lu.get((ed, c6))
        op_ret = round(float(sb.open_ret) * 100.0, 2) if sb else np.nan
        yizi_bd = bool(sb.is_yizi) if sb else False
        buyable = bool(sb is not None and not yizi_bd and float(sb.open_ret) < (0.195 if str(c6).startswith(("30", "68")) else 0.095))
        # Check 5m price ratio (adj by qfq_factor ratio between bd and ed)
        px_b = float(sb.open) if (sb and bh <= 930) else b5_lu.get((bd, c6, bh), float(sb.open) if sb else np.nan)
        px_e = b5_lu.get((ed, c6, eh), b5_day_last.get((ed, c6), float(se.close) if se else np.nan))
        if sb and se and px_b and px_e and sb.qfq_factor > 0 and se.qfq_factor > 0:
            gross_5m = (px_e / float(se.qfq_factor)) / (px_b / float(sb.qfq_factor)) - 1.0
            net80_5m = round(((1.0 + gross_5m) * 0.992 - 1.0) * 100.0, 2)
        else:
            net80_5m = np.nan
        rd_tracks = rd076.get(sd, [])
        audit_rows.append({
            "case_type": c["case_type"], "sid": c["sid"], "sig_date": sd, "buy_date": bd, "exit_date": ed,
            "code6": c6, "name": c["name"], "score": round(float(c["score"]), 2),
            "thr": c.get("thr", np.nan), "margin": round(float(c["margin"]), 2) if pd.notna(c.get("margin")) else np.nan,
            "ai_rank": c.get("ai_rank", np.nan), "rd076_top3": "|".join(rd_tracks),
            "matched_l3": c.get("matched_l3_ids", ""), "is_tech_a": c.get("is_table_a_stock", np.nan),
            "buy_hhmm": bh, "exit_hhmm": eh, "open_ret%": op_ret, "t1_buyable": buyable,
            "pool_net80%": round(float(c["net_ret_080"]) * 100.0, 2), "verify_5m_net80%": net80_5m,
        })
    df_aud = pd.DataFrame(audit_rows)
    df_aud.to_csv(OUT_DIR / "w2_case_spotcheck.csv", index=False)
    print(f"=== SPOTCHECK ({len(df_aud)} cases) ===")
    print(df_aud[["case_type", "sid", "buy_date", "code6", "name", "score", "margin", "ai_rank", "open_ret%", "t1_buyable", "pool_net80%", "verify_5m_net80%"]].to_string(index=False))

    # Build explicit Strategy Score Table (all 8 strategies + S6.1 summary)
    tbl_rows = []
    for sid, sc_scale in STRAT_SCALE.items():
        tbl_rows.append({
            "strategy_id": sid, "score_scale": sc_scale, "base_threshold": THR_MAP[sid],
            "equiv_plus5pct": round(5.0 * sc_scale / 100.0, 2),
            "equiv_plus8pct": round(8.0 * sc_scale / 100.0, 2),
            "mech_a_promo_verdict": "仅作独立子策略/多槽参考(ai_top2_tech+8%)" if sid in ("s_20cm_l2_inst", "s_2to3", "s_20cm_l4_v11") else "禁止提拔进S6.1",
            "s61_prod_verdict": "S6.1保持原门槛不变；仅在栏②保留CProt撞车优先生效与否待拍板",
        })
    pd.DataFrame(tbl_rows).to_csv(OUT_DIR / "w2_strategy_score_table.csv", index=False)


if __name__ == "__main__":
    main()

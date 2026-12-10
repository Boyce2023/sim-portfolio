#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Build per-KOL individual evidence dossier for Stage-1 30-KOL DNA distillation."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUTCOMES_CSV = SIM / "backtests_astock/taoguba_kol_v1_accuracy_audit_20261210/tgb_kol_v1_pit_outcomes.csv"
VIEWS_PQ = SIM / "data/tgb_kol_structured_views.parquet"
MKT_PQ = SIM / "data/tgb_kol_market_theme_views.parquet"
FRAG_PQ = SIM / "data/tgb_kol_atomic_fragments.parquet"


def load_all_sources():
    oc = pd.read_csv(OUTCOMES_CSV)
    oc["code6"] = oc["code6"].astype(str).str.zfill(6)
    vw = pd.read_parquet(VIEWS_PQ)
    mk = pd.read_parquet(MKT_PQ)
    fr = pd.read_parquet(FRAG_PQ)
    return oc, vw, mk, fr


def build_kol_dossier(kol: str, uid: str, tier: str, oc: pd.DataFrame, vw: pd.DataFrame, mk: pd.DataFrame, fr: pd.DataFrame) -> str:
    k_oc = oc[oc["kol"] == kol].copy()
    k_vw = vw[vw["kol"] == kol].copy()
    k_mk = mk[mk["kol"] == kol].copy().sort_values("pub_dt", ascending=False)
    k_fr = fr[fr["kol"] == kol].copy().sort_values("pub_dt", ascending=False)
    lines = [f"=== KOL: {kol} (uid={uid}, tier={tier}) ==="]
    dmin = str(k_mk["pub_dt"].min())[:10] if len(k_mk) else (str(k_fr["pub_dt"].min())[:10] if len(k_fr) else "NA")
    dmax = str(k_mk["pub_dt"].max())[:10] if len(k_mk) else (str(k_fr["pub_dt"].max())[:10] if len(k_fr) else "NA")
    lines.append(f"Coverage: posts={k_mk['pid'].nunique() if len(k_mk) else 0}, frags={len(k_fr)}, views={len(k_vw)}, pit_outcomes={len(k_oc)}, range={dmin}..{dmax}")
    if len(k_oc):
        lines.append("\n[1. PIT Outcome Breakdown by Stance]")
        for st, g in k_oc.groupby("stance"):
            b = g[g["buyable"] == True] if "buyable" in g.columns else g
            wr = (b["r_t1%"] > 0).mean() * 100 if len(b) else 0.0
            lines.append(f"  stance={st}: n={len(g)} (buyable={len(b)}), mean_d0={g['d0_ret%'].mean():.2f}%, mean_r_t1={b['r_t1%'].mean() if len(b) else 0:.2f}%, win_t1={wr:.1f}%, mean_r_t3={b['r_t3%'].mean() if len(b) else 0:.2f}%")
        # Merge evidence quotes from vw by (target_buy_date, code6, stance)
        qmap = {}
        for r in k_vw.itertuples(index=False):
            qmap[(str(r.target_buy_date)[:10], str(r.code6).zfill(6), str(r.stance))] = f"{r.trigger_condition}/{r.trigger_polarity} | {str(r.evidence_quote)[:110]}"
        bull = k_oc[k_oc["stance"].isin(["bullish_buy", "conditional_watch"]) & (k_oc["buyable"] == True)]
        wins = bull[bull["r_t1%"] >= 5.0].sort_values("r_t1%", ascending=False).head(12)
        lines.append(f"\n[2. Top Big Winners (buyable r_t1>=+5%, total={len(bull[bull['r_t1%']>=5.0])})]")
        for r in wins.itertuples(index=False):
            q = qmap.get((str(r.buy_date)[:10], str(r.code6).zfill(6), str(r.stance)), "")
            lines.append(f"  {r.buy_date} {r.stock_name}({r.code6}) {r.stance} op={r._11:+.1f}% d0={r._14:+.1f}% t1={r._17:+.1f}% t3={r._18:+.1f}% | {q}")
        loss = bull[bull["r_t1%"] <= -5.0].sort_values("r_t1%", ascending=True).head(10)
        lines.append(f"\n[3. Top Big Losers (buyable r_t1<=-5%, total={len(bull[bull['r_t1%']<=-5.0])})]")
        for r in loss.itertuples(index=False):
            q = qmap.get((str(r.buy_date)[:10], str(r.code6).zfill(6), str(r.stance)), "")
            lines.append(f"  {r.buy_date} {r.stock_name}({r.code6}) {r.stance} op={r._11:+.1f}% d0={r._14:+.1f}% t1={r._17:+.1f}% | {q}")
        bear = k_oc[k_oc["stance"].isin(["bearish_avoid", "sold_exit"])]
        avoid_hit = bear[bear["d0_ret%"] <= -4.0].sort_values("d0_ret%", ascending=True).head(12)
        lines.append(f"\n[4. Accurate Bearish/Avoid/Sold Calls (d0_ret<=-4%, total={len(bear[bear['d0_ret%']<=-4.0])}/{len(bear)})]")
        for r in avoid_hit.itertuples(index=False):
            q = qmap.get((str(r.buy_date)[:10], str(r.code6).zfill(6), str(r.stance)), "")
            lines.append(f"  {r.buy_date} {r.stock_name}({r.code6}) {r.stance} d0={r._14:+.1f}% t1={r._17:+.1f}% | {q}")
    if len(k_mk):
        lines.append("\n[5. Market & Theme Regime Calls (Recent 14)]")
        for r in k_mk[k_mk["market_evidence"].astype(str).str.len() > 6].head(14).itertuples(index=False):
            tv = str(r.theme_views_json)[:120]
            lines.append(f"  {str(r.pub_dt)[:16]} [{r.regime_call} vol={r.vol_condition_raw}] {str(r.market_evidence)[:110]} | themes={tv}")
    if len(k_fr):
        lines.append("\n[6. Representative Raw Post & Author Comment Excerpts]")
        cmts = k_fr[k_fr["source_type"] == "author_comment"].head(8)
        mains = k_fr[k_fr["source_type"] == "main_text"].head(6)
        for r in pd.concat([mains, cmts]).itertuples(index=False):
            lines.append(f"  [{r.source_type} {str(r.pub_dt)[:16]}] {str(r.raw_text)[:320]}")
    return "\n".join(lines)[:15000]

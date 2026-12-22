#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Registry-driven router for all modular per-sector Top-3 stock pickers (designed for 20-30 sectors)."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"

THIS_DIR = Path(__file__).resolve().parent
REGISTRY_JSON = THIS_DIR / "sector_pickers/registry.json"


def load_active_plugins() -> list[dict[str, Any]]:
    if not REGISTRY_JSON.exists():
        return []
    reg = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))
    return [p for p in reg.get("plugins", []) if p.get("status") == "ACTIVE"]


def match_plugin_for_l1(l1_name: str, plugins: list[dict[str, Any]]) -> dict[str, Any] | None:
    for p in plugins:
        if any(kw in l1_name for kw in p.get("match_l1_keywords", [])):
            return p
    return None


def collect_required_codes(top3_segs: list[str]) -> list[str]:
    """Return stock codes needed for live 09:25 auction gap fetch for all Top-3 tracks (plugin or fallback)."""
    if not top3_segs:
        return []
    from sector_pickers.common_pit_data import load_l3_pools_index
    seg_to_codes, _ = load_l3_pools_index()
    codes: set[str] = set()
    for seg in top3_segs[:3]:
        codes.update(seg_to_codes.get(seg, []))
    return sorted(codes)


def _generic_fallback_top3(seg_name: str, codes: list[str], trade_date: str, slot: str, live_gaps: dict[str, tuple[str, float]] | None) -> dict[str, Any]:
    """Zero-PE liquidity-filtered fallback Top-3 for sectors without a dedicated plugin yet."""
    if not codes:
        return {"picks": [], "lines": [], "tier": "通用兜底"}
    from sector_pickers.common_pit_data import load_pool_pit_snapshot
    df = load_pool_pit_snapshot(codes, trade_date)
    if df is None or df.empty:
        return {"picks": [], "lines": [], "tier": "通用兜底"}
    df = df[(~df["is_st"]) & (df["fmcap_yi"] >= 20.0) & (df["amt20_yi"] >= 1.0)].copy()
    if len(df) < 3:
        df = load_pool_pit_snapshot(codes, trade_date)
        df = df[(~df["is_st"]) & (df["fmcap_yi"] >= 12.0) & (df["amt20_yi"] >= 0.5)].copy()
    if df.empty:
        return {"picks": [], "lines": [], "tier": "通用兜底"}
    if live_gaps:
        df["open_gap"] = df["code"].map(lambda c: live_gaps[c][1] if c in live_gaps else None)
        df = df[df["open_gap"].isna() | (df["open_gap"] < 9.5)]
        df = df.sort_values(by=["open_gap", "vr5"], ascending=[False, False], na_position="last")
    else:
        df = df.sort_values(by=["vr5", "amt20_yi"], ascending=[False, False], na_position="last")
    picks, lines = [], []
    for _, r in df.head(3).iterrows():
        gp = float(r["open_gap"]) if ("open_gap" in r and r["open_gap"] == r["open_gap"]) else None
        picks.append({
            "code": str(r["code"]), "name": str(r["name"]), "open_gap": round(gp, 2) if gp is not None else None,
            "fmcap_yi": round(float(r["fmcap_yi"]), 1), "tags": f"流值{r['fmcap_yi']:.0f}亿·量比{r['vr5']:.1f}x",
        })
        gp_s = f"{gp:+.2f}%" if gp is not None else "待开"
        lines.append(f"  {r['name']}({r['code']}) {gp_s} 流值{r['fmcap_yi']:.0f}亿")
    return {"picks": picks, "lines": lines, "tier": "通用兜底"}


def build_sector_stock_hint(
    top3_segs: list[str],
    trade_date: str,
    slot: str,
    live_gaps: dict[str, tuple[str, float]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Return (feishu_block, structured_picks) for Top-3 tracks; uses ACTIVE plugin if built, else liquidity fallback."""
    plugins = load_active_plugins()
    if not top3_segs:
        return "", []
    from sector_pickers.common_pit_data import load_l3_pools_index
    seg_to_codes, seg_to_l1 = load_l3_pools_index()

    blocks: list[str] = []
    structured: list[dict[str, Any]] = []
    seen_lifelines: list[tuple[str, str]] = []
    stage_lbl = "09:26 叠竞价定稿 Top3" if slot == "auction" else "盘前预选 Top3（明早 09:26 叠竞价定稿）"

    for rank_i, seg in enumerate(top3_segs[:3], 1):
        l1 = seg_to_l1.get(seg, "")
        plg = match_plugin_for_l1(l1, plugins)
        codes = seg_to_codes.get(seg, [])
        if plg is not None:
            mod = importlib.import_module(f"sector_pickers.{plg['module']}")
            res = mod.pick_top_k(
                seg_name=seg, codes=codes, trade_date=trade_date,
                slot=slot, top_k=int(plg.get("top_k", 3)), live_gaps=live_gaps,
            )
            sid, lf, is_fb = plg["sector_id"], plg.get("washout_lifeline", ""), False
            dn = plg["display_name"]
        else:
            res = _generic_fallback_top3(seg, codes, trade_date, slot, live_gaps)
            sid, lf, is_fb, dn = "fallback", "", True, ""
        if not res.get("picks"):
            continue
        tier_s = f" [{res['tier']}]" if res.get("tier") else ""
        blocks.append(f"• 第{rank_i}名赛道「{seg}」{tier_s}（{stage_lbl}）：\n" + "\n".join(res["lines"]))
        structured.append({
            "track_rank": rank_i, "sector_id": sid, "l1": l1, "is_fallback": is_fb,
            "seg": seg, "tier": res.get("tier", ""), "slot": slot, "lifeline": lf, "picks": res["picks"],
        })
        if lf and (dn, lf) not in seen_lifelines:
            seen_lifelines.append((dn, lf))

    if not blocks:
        return "", []

    header = "【分赛道专属个股提示（进前三板块触发，零老L/零财务估值）】"
    footer_lines = [f"• {dn}持仓底线：{lf}" for dn, lf in seen_lifelines]
    msg = header + "\n" + "\n".join(blocks) + ("\n" + "\n".join(footer_lines) if footer_lines else "")
    return msg, structured

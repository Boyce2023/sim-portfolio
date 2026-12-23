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


def build_sector_stock_hint(
    top3_segs: list[str],
    trade_date: str,
    slot: str,
    live_gaps: dict[str, tuple[str, float]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Return (feishu_block, structured_picks) ONLY for tracks backed by a 2Y-verified ACTIVE plugin (zero unverified fallback)."""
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
            # Un-modeled sector: NEVER emit unverified open-chasing fallback picks (2026-12-23 lesson).
            continue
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

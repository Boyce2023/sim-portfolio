#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""mainline_news_helper.py — Read-only mainline theme & news catalyst integration for L5.0 live pipeline.

Loads `latest_news_catalyst.json` with graceful fallback if missing/stale.
Zero yfinance. Zero financial valuation params. Zero state mutation.
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

TZ_CST = ZoneInfo("Asia/Shanghai")
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DEFAULT_NEWS_PATH = ROOT / "sim-portfolio/backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json"
_WS_RX = re.compile(r"\s+")


def _trim_txt(text: Any, max_len: int = 68) -> str:
    s = _WS_RX.sub(" ", str(text or "")).strip()
    s = s.replace("——", " ").replace("—", " ").replace("--", " ")
    if len(s) <= max_len:
        return s
    return s[: max_len - 3].rstrip() + "..."


def load_news_catalyst_raw(news_path: Path | str | None = None) -> tuple[dict[str, Any] | None, str]:
    p = Path(news_path) if news_path else DEFAULT_NEWS_PATH
    if not p.exists():
        return None, "MISSING_FALLBACK"
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(obj, dict) or not obj.get("date"):
            return None, "INVALID_FALLBACK"
        return obj, "OK"
    except Exception:
        return None, "READ_ERROR_FALLBACK"


def _compute_staleness(news_date: str, as_of_date: str | None) -> tuple[str, int]:
    ref_d = as_of_date or datetime.now(TZ_CST).strftime("%Y-%m-%d")
    try:
        lag = int((datetime.strptime(ref_d[:10], "%Y-%m-%d").date() - datetime.strptime(news_date[:10], "%Y-%m-%d").date()).days)
    except Exception:
        return "UNKNOWN", 999
    if lag > 5:
        return "STALE", lag
    return "OK", lag


def _build_news_index(raw: dict[str, Any]) -> dict[str, Any]:
    main_themes = raw.get("mainline_themes") or []
    bull_sectors = raw.get("bullish_sectors") or []
    linked = raw.get("core_linked_stocks") or []
    events = raw.get("catalyst_events") or []
    risks = raw.get("risk_alerts") or []

    theme_by_code: dict[str, list[str]] = {}
    for mt in main_themes:
        tname = str(mt.get("theme_name") or "").strip()
        if not tname:
            continue
        for cs in mt.get("core_stocks") or []:
            c6 = str(cs.get("code6") or "").zfill(6)
            if c6 and tname not in theme_by_code.setdefault(c6, []):
                theme_by_code[c6].append(tname)

    linked_by_code: dict[str, dict[str, Any]] = {}
    for lk in linked:
        c6 = str(lk.get("code6") or "").zfill(6)
        if not c6:
            continue
        linked_by_code[c6] = lk
        th = str(lk.get("theme") or "").strip()
        if th and th not in theme_by_code.setdefault(c6, []):
            theme_by_code[c6].append(th)

    for ev in events:
        ths = [str(x).strip() for x in (ev.get("themes") or []) if str(x).strip()]
        for tk in ev.get("tickers") or []:
            c6 = str(tk).zfill(6)
            for th in ths:
                if th not in theme_by_code.setdefault(c6, []):
                    theme_by_code[c6].append(th)

    risk_by_code: dict[str, str] = {}
    for rk in risks:
        c6 = str(rk.get("code6") or "").zfill(6)
        if c6:
            risk_by_code[c6] = _trim_txt(rk.get("reason") or "新闻避雷提醒", 72)

    all_main_names = [str(m.get("theme_name") or "").strip() for m in main_themes if m.get("theme_name")]
    all_bull_names = [str(b.get("sector") or "").strip() for b in bull_sectors if b.get("sector")]
    return {
        "theme_by_code": theme_by_code,
        "linked_by_code": linked_by_code,
        "risk_by_code": risk_by_code,
        "main_names": all_main_names,
        "bull_names": all_bull_names,
    }


def attach_mainline_themes_to_picks(
    rows: list[dict[str, Any]], raw: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Attach matched mainline themes and news risk alerts onto candidate dicts (zero score mutation)."""
    if not rows:
        return []
    if not raw:
        for r in rows:
            r.setdefault("matched_mainline_themes", [])
            r.setdefault("news_catalyst_tags", [])
            r.setdefault("news_risk_alert", None)
        return []

    idx = _build_news_index(raw)
    risk_hits: list[dict[str, Any]] = []
    for r in rows:
        c6 = str(r.get("code") or r.get("code6") or "").split(".")[0].zfill(6)
        themes = list(idx["theme_by_code"].get(c6) or [])
        lk = idx["linked_by_code"].get(c6) or {}
        if not themes:
            z_nm = str(r.get("zsxq_primary_name") or "").strip()
            sw2 = str(r.get("sw2") or "").strip()
            for cand_nm in idx["main_names"] + idx["bull_names"]:
                if (z_nm and (z_nm in cand_nm or cand_nm in z_nm)) or (sw2 and sw2 != "未知" and (sw2 in cand_nm or cand_nm in sw2)):
                    if cand_nm not in themes:
                        themes.append(cand_nm)
        r["matched_mainline_themes"] = themes[:3]
        r["news_catalyst_tags"] = list(lk.get("catalyst_tags") or [])[:4]
        rk_msg = idx["risk_by_code"].get(c6)
        if not rk_msg and lk.get("risk_alert"):
            rk_msg = "核心关联个股存在避雷风险标记"
        r["news_risk_alert"] = rk_msg
        if rk_msg:
            risk_hits.append({"code6": c6, "name": str(r.get("name") or c6), "rank": r.get("rank"), "reason": rk_msg})
    return risk_hits


def build_mainline_news_brief(
    as_of_date: str | None = None,
    pending_top3: list[dict[str, Any]] | None = None,
    hold_positions: list[dict[str, Any]] | None = None,
    news_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build concise mainline_news_brief JSON block from latest_news_catalyst.json."""
    raw, load_st = load_news_catalyst_raw(news_path)
    if raw is None:
        return {
            "status": load_st,
            "available": False,
            "news_date": "",
            "generated_at": "",
            "lag_days": None,
            "market": {},
            "top3_themes": [],
            "top3_catalysts": [],
            "policy_anchor": "",
            "top_risk_alerts": [],
            "total_risk_alerts": 0,
            "pending_pick_risk_hits": [],
            "summary_text": "【主线新闻催化】暂缺或读取失败，已降级跳过。",
        }

    news_date = str(raw.get("date") or "")[:10]
    st, lag = _compute_staleness(news_date, as_of_date)
    mrs = raw.get("market_regime_and_sentiment") or {}
    sent = mrs.get("short_term_sentiment") or {}
    smeta = mrs.get("scan_meta") or {}
    mac = mrs.get("macro_consensus") or {}

    market = {
        "total_amt_yi": smeta.get("total_amt_yi"),
        "zt_count": sent.get("market_zt_count", smeta.get("total_zt")),
        "dt_count": sent.get("market_dt_count", smeta.get("total_dt")),
        "prev_zt_avg_pct": sent.get("prev_zt_avg_pct"),
        "temperature_label": str(sent.get("temperature_label") or ""),
        "macro_summary": _trim_txt(mac.get("summary") or mac.get("regime") or "", 90),
    }

    top3_themes = [
        {
            "rank": int(m.get("rank") or i),
            "theme_id": str(m.get("theme_id") or ""),
            "theme_name": str(m.get("theme_name") or ""),
            "avg_pct": m.get("avg_pct"),
            "zt_count": int(m.get("zt_count") or 0),
            "status_tag": str(m.get("status_tag") or ""),
            "amt_share_pct": m.get("amt_share_pct"),
        }
        for i, m in enumerate((raw.get("mainline_themes") or [])[:3], 1)
    ]

    events = raw.get("catalyst_events") or []
    cat_pool = [e for e in events if str(e.get("source") or "") not in ("macro", "policy")] or [
        e for e in events if str(e.get("source") or "") != "macro"
    ]
    top3_catalysts = [
        {
            "source": str(e.get("source") or ""),
            "event_type": str(e.get("event_type") or ""),
            "timestamp": str(e.get("timestamp") or ""),
            "title_snippet": _trim_txt(e.get("title_snippet") or "", 64),
            "themes": list(e.get("themes") or [])[:2],
        }
        for e in cat_pool[:3]
    ]

    pol_evs = [e for e in events if str(e.get("source") or "") == "policy"]
    policy_anchor = _trim_txt(pol_evs[0].get("title_snippet") or "", 72) if pol_evs else ""

    risks_all = raw.get("risk_alerts") or []
    top_risks = [
        {"code6": str(r.get("code6") or "").zfill(6), "name": str(r.get("name") or ""), "reason": _trim_txt(r.get("reason") or "", 60)}
        for r in risks_all[:5]
    ]

    watch_rows = list(pending_top3 or []) + list(hold_positions or [])
    pick_risk_hits = attach_mainline_themes_to_picks(watch_rows, raw)

    brief = {
        "status": st,
        "available": True,
        "news_date": news_date,
        "generated_at": str(raw.get("generated_at") or ""),
        "lag_days": lag,
        "market": market,
        "top3_themes": top3_themes,
        "top3_catalysts": top3_catalysts,
        "policy_anchor": policy_anchor,
        "top_risk_alerts": top_risks,
        "total_risk_alerts": len(risks_all),
        "pending_pick_risk_hits": pick_risk_hits,
    }
    brief["summary_text"] = format_mainline_news_text(brief)
    return brief


def format_mainline_news_text(brief: dict[str, Any], compact: bool = False) -> str:
    if not brief or not brief.get("available"):
        st = (brief or {}).get("status", "MISSING")
        return f"【主线新闻催化】未就绪({st})，已降级跳过。"

    nd = str(brief.get("news_date") or "")
    st_tag = " [滞后]" if brief.get("status") == "STALE" else ""
    mkt = brief.get("market") or {}
    amt_v = mkt.get("total_amt_yi")
    amt_s = f"{float(amt_v):.0f}亿" if amt_v is not None else "待补"
    zt_n = mkt.get("zt_count", "?")
    dt_n = mkt.get("dt_count", "?")
    pavg = mkt.get("prev_zt_avg_pct")
    p_s = f"昨涨停{float(pavg):+.2f}%" if pavg is not None else ""
    temp_s = mkt.get("temperature_label") or ""
    mkt_seg = f"成交{amt_s}/涨跌停{zt_n}:{dt_n}" + (f"/{p_s}" if p_s else "") + (f"/{temp_s}" if temp_s else "")

    th_segs = [
        f"{t['theme_name']}({int(t.get('zt_count') or 0)}板/{float(t.get('avg_pct') or 0.0):+.2f}%)"
        for t in (brief.get("top3_themes") or [])[:3]
    ]
    th_s = "、".join(th_segs) if th_segs else "暂无明确主线"

    segs = [f"【市场主线({nd}{st_tag})】{mkt_seg} | 主线前3: {th_s}。"]
    if not compact:
        cats = brief.get("top3_catalysts") or []
        if cats:
            c_s = " | ".join(f"{i}.{c['title_snippet']}" for i, c in enumerate(cats[:3], 1))
            segs.append(f"【催化前3】{c_s}。")
        pol = str(brief.get("policy_anchor") or "").strip()
        if pol:
            segs.append(f"【政策锚】{pol}。")

    hits = brief.get("pending_pick_risk_hits") or []
    if hits:
        h_s = "、".join(f"{h['code6']}{h['name']}({h['reason']})" for h in hits[:3])
        segs.append(f"【警告:候选/持仓命中新闻避雷】{h_s}。")
    elif not compact:
        rk_top = brief.get("top_risk_alerts") or []
        if rk_top:
            rk_s = "、".join(f"{r['code6']}{r['name']}({r['reason'][:26]})" for r in rk_top[:3])
            segs.append(f"【全市场避雷({int(brief.get('total_risk_alerts') or len(rk_top))}只)】{rk_s}。")
    return " ".join(segs)

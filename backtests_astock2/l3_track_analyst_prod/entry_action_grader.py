#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Clear 3-category buy classifier (直接买 / 等盘中回落买 / 缓2至3天再买) + 09:26 live auction grader."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DIP_QUEUE_JSON = Path(__file__).resolve().parent / "dip_watch_queue.json"
HOLD_QUEUE_JSON = Path(__file__).resolve().parent / "hold_watch_queue.json"


def classify_action(
    radar: dict[str, Any],
    t1_gap: float | None = None,
    og_t1_gap: float | None = None,
    mkt_t1_gap: float | None = None,
) -> dict[str, Any]:
    """C1 binary decision verified on 24 months (390d): rel_vr < 3.0x and (no pre_alert or 0.3 <= t1_ex < 2.0)."""
    w_sharp = bool(radar.get("w_sharp"))
    bw_hit = bool(radar.get("bw_hit"))
    rel_vr = float(radar.get("rel_vr") or 0.0)
    rel_vr_climax = bool(radar.get("rel_vr_climax") or (rel_vr >= 3.0))
    pre_alert = w_sharp or bw_hit
    og1 = str(radar.get("og1") or "消费")
    notes = list(radar.get("reasons") or [])

    if t1_gap is None:
        if rel_vr_climax:
            return {"stage": "pre", "score": 40, "category": "预判·先等", "hint": f"前日相对大盘放量{rel_vr:.2f}倍过高", "reasons": notes}
        if w_sharp:
            return {"stage": "pre", "score": 40, "category": "预判·先等", "hint": "互斥对手盘已启动，明早09:25看能否跑赢大盘+0.3%至+2.0%", "reasons": notes}
        if bw_hit:
            return {"stage": "pre", "score": 70, "category": "预判·盯竞价", "hint": f"{og1}标志股先动，明早09:25需跑赢大盘+0.3%至+2.0%才买", "reasons": notes}
        return {"stage": "pre", "score": 90, "category": "预判·能买", "hint": "对手盘安静，明早09:25无异常即可买", "reasons": notes}

    mkt_gap = float(mkt_t1_gap or 0.0)
    og_gap = float(og_t1_gap or 0.0)
    t1_ex = float(t1_gap) - mkt_gap
    og_ex = og_gap - mkt_gap

    if rel_vr_climax:
        cat, score, hint = "先等", 40, f"前日相对大盘放量{rel_vr:.2f}倍过高，不追高潮"
    elif pre_alert:
        if t1_ex < 0.3:
            notes.append(f"开盘相对大盘偏弱(超大盘{t1_ex:+.2f}%)")
            cat, score, hint = "先等", 40, "未达跑赢大盘+0.3%门槛"
        elif t1_ex >= 2.0:
            notes.append(f"开盘相对大盘过热(超大盘{t1_ex:+.2f}%)")
            cat, score, hint = "先等", 40, "高开超大盘达+2.0%上限"
        else:
            notes.append(f"竞价健康跑赢大盘(超大盘{t1_ex:+.2f}%)")
            cat, score, hint = "能买", 90, "竞价强于大盘，可按节奏买"
    else:
        cat, score, hint = "能买", 90, "盘前对手盘安静且未爆天量，可按节奏买"

    return {
        "stage": "auction", "score": score, "category": cat, "hint": hint,
        "t1_gap": round(float(t1_gap), 2), "mkt_t1_gap": round(mkt_gap, 2),
        "t1_ex_gap": round(t1_ex, 2), "og_t1_gap": round(og_gap, 2),
        "og_ex_gap": round(og_ex, 2), "rel_vr": round(rel_vr, 2), "reasons": notes,
    }


def fetch_live_auction_gaps(codes: list[str]) -> dict[str, tuple[str, float]]:
    """Zero-PE Tencent live open gap fetcher for 09:26 auction grading."""
    def _sym(c: str) -> str:
        c = str(c)[:6]
        if c.startswith(("6", "9")): return "sh" + c
        if c.startswith(("4", "8", "92")): return "bj" + c
        return "sz" + c
    out: dict[str, tuple[str, float]] = {}
    syms = [_sym(c) for c in sorted(set(codes))]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for i in range(0, len(syms), 100):
        url = "http://qt.gtimg.cn/q=" + ",".join(syms[i:i + 100])
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        txt = opener.open(req, timeout=8).read().decode("gbk", errors="ignore")
        for line in txt.splitlines():
            if '="' not in line: continue
            p = line.split('="', 1)[1].rstrip('";').split("~")
            if len(p) < 6: continue
            try:
                prev_c, op = float(p[4]), float(p[5])
                if prev_c > 0 and op > 0:
                    out[p[2]] = (p[1], (op / prev_c - 1.0) * 100.0)
            except Exception:
                continue
    return out


def update_and_check_dip_queue(
    mats: dict[str, Any], cur_trade_date: str, new_defer_item: dict[str, Any] | None = None, write_disk: bool = True
) -> list[str]:
    """433-day OOS winner: re-enter next open after dip + first green stabilization day (>+0.3%) within 3 days; else abandon."""
    q: list[dict[str, Any]] = json.loads(DIP_QUEUE_JSON.read_text(encoding="utf-8")) if DIP_QUEUE_JSON.exists() else []
    if new_defer_item:
        q = [x for x in q if not (x["signal_date"] == new_defer_item["signal_date"] and x["nm1"] == new_defer_item["nm1"])]
        q.append(new_defer_item)
    dates = mats["dates"]
    cur_dt = pd.Timestamp(cur_trade_date)
    cur_i = int(dates.searchsorted(cur_dt))
    ready_msgs, keep = [], []
    for item in q:
        s_dt = pd.Timestamp(item["signal_date"])
        if s_dt not in dates: continue
        si = int(dates.get_loc(s_dt))
        elapsed = cur_i - si
        if elapsed <= 0:
            keep.append(item); continue
        if elapsed > 3:
            continue
        nm = item["nm1"]
        if nm in mats["l3_r"].columns and si + 1 <= cur_i:
            rs = (mats["l3_r"][nm].iloc[si + 1:min(cur_i + 1, len(dates))] * 100.0).tolist()
            saw_red = any(x < 0.0 for x in rs[:-1])
            cur_r = rs[-1] if rs else 0.0
            cum = float(((1.0 + mats["l3_r"][nm].iloc[si + 1:min(cur_i + 1, len(dates))]).prod() - 1.0) * 100.0)
            if saw_red and cur_r > 0.3:
                ready_msgs.append(f"{item['signal_date'][5:].replace('-','/')} 缓买「{nm}」已先跌后收阳({cur_r:+.1f}%/累计{cum:+.1f}%)，明早可接回")
            elif elapsed >= 3:
                # 3 trading days without dip+stabilization -> auto-abandon (do not catch falling knife)
                continue
            else:
                keep.append(item)
    if write_disk:
        DIP_QUEUE_JSON.write_text(json.dumps(keep[-10:], ensure_ascii=False, indent=2), encoding="utf-8")
    return ready_msgs


def update_and_check_hold_watch(
    mats: dict[str, Any], cur_trade_date: str, new_buy_item: dict[str, Any] | None = None, write_disk: bool = True
) -> list[str]:
    """Track recently bought #1 tracks (<=15d) and emit actionable sell alerts: (1) profit>=4%+opp>=1% sell half; (2) 2d below MA5 clear."""
    q: list[dict[str, Any]] = json.loads(HOLD_QUEUE_JSON.read_text(encoding="utf-8")) if HOLD_QUEUE_JSON.exists() else []
    if new_buy_item:
        q = [x for x in q if x["nm1"] != new_buy_item["nm1"]]
        q.append(new_buy_item)
    dates = mats["dates"]
    cur_dt = pd.Timestamp(cur_trade_date)
    if cur_dt not in dates:
        return []
    ci = int(dates.get_loc(cur_dt))
    alerts, keep = [], []
    for item in q[-5:]:
        e_dt = pd.Timestamp(item["entry_date"])
        if e_dt not in dates:
            if item["entry_date"] > cur_trade_date:
                keep.append(item)
            continue
        ei = int(dates.get_loc(e_dt))
        held = ci - ei + 1
        if held < 2 or held > 15:
            if held < 2: keep.append(item)
            continue
        nm, og1 = item["nm1"], item.get("og1") or "消费"
        if nm not in mats["l3_r"].columns: continue
        nav = (1.0 + mats["l3_r"][nm].iloc[ei:ci + 1]).cumprod().values
        cum_pct = float((nav[-1] - 1.0) * 100.0)
        og_ex = float(mats["grp_ex"][og1].iloc[ci] * 100.0) if og1 in mats["grp_ex"].columns else 0.0
        below2 = (len(nav) >= 6) and (nav[-1] < nav[-5:].mean()) and (nav[-2] < nav[-6:-1].mean())
        if held >= 15:
            alerts.append(f"清仓到期：「{nm}」已满15天(累计{cum_pct:+.1f}%)，按周期收官")
        elif below2:
            alerts.append(f"清仓信号：「{nm}」连破5日线2天(累计{cum_pct:+.1f}%)，建议清仓")
        else:
            if (not item.get("half_sold")) and cum_pct >= 4.0 and og_ex >= 1.0:
                alerts.append(f"先卖一半：「{nm}」已涨{cum_pct:+.1f}%，今日对手盘{og1}超全A +{og_ex:.1f}%")
                item = {**item, "half_sold": True}
            keep.append(item)
    if write_disk:
        HOLD_QUEUE_JSON.write_text(json.dumps(keep[-4:], ensure_ascii=False, indent=2), encoding="utf-8")
    return alerts


def _fmt_pct(val: float, pos_prefix: str = "+", neg_prefix: str = "低开") -> str:
    return f"{pos_prefix}{val:.2f}%" if val >= 0 else f"{neg_prefix}{abs(val):.2f}%"


def format_auction_feishu_msg(
    today_str: str, state: dict[str, Any], radar: dict[str, Any], grade: dict[str, Any], dip_ready: list[str]
) -> str:
    """Always emit clean 09:25 card; tag 【能买】 only when C1 passes, leave blank otherwise (zero 先等)."""
    is_buy = grade.get("category") == "能买"
    bulls = list(state.get("bullish_names") or [])
    og1 = radar.get("og1") or "消费"
    mkt_gap = float(grade.get("mkt_t1_gap", 0.0))
    t1_ex = float(grade.get("t1_ex_gap", grade["t1_gap"] - mkt_gap))
    rel_vr = float(grade.get("rel_vr", radar.get("rel_vr") or 0.0))
    lines = [f"【09:25 赛道竞价（{today_str.replace('-', '/')}）】"]
    for idx, nm in enumerate(bulls[:3], 1):
        tag = " 【能买】" if (idx == 1 and is_buy) else ""
        lines.append(f"{idx}. {nm}{tag}")
    t1_s = _fmt_pct(float(grade["t1_gap"]), "+", "低开")
    ex_s = _fmt_pct(t1_ex, "超大盘+", "弱大盘")
    mk_s = _fmt_pct(mkt_gap, "+", "低开")
    og_s = _fmt_pct(float(grade["og_t1_gap"]), "+", "低开")
    vr_s = f" | 昨相对放量{rel_vr:.2f}倍" if rel_vr > 0 else ""
    lines.append(f"竞价读数：首推{t1_s}（{ex_s}） | 全市场{mk_s} | {og1}{og_s}{vr_s}")
    if dip_ready:
        lines.append("【企稳可接】" + "；".join(dip_ready[:2]))
    return "\n".join(lines)

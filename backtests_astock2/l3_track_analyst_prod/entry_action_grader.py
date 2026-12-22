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


def load_t0_pool_stats(codes: list[str], trade_date: str) -> dict[str, Any]:
    """Single fast DuckDB query on a_daily for T0 pool stats: t0_std, lu_codes, track_r20_prev."""
    empty = {"t0_std": 0.0, "lu_codes": [], "t0_lu_cnt": 0, "track_r20_prev": 0.0}
    if not codes or not trade_date:
        return empty
    try:
        import duckdb
        pq = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cn_hk_price_db/a_daily.parquet")
        c_in = ",".join(f"'{str(c)[:6]}'" for c in codes)
        con = duckdb.connect(":memory:")
        df = con.execute(f"""
            SELECT substr(ticker,1,6) AS c, strftime(date,'%Y-%m-%d') AS dt,
                   close/NULLIF(qfq_factor,0) AS ac
            FROM read_parquet('{pq}')
            WHERE substr(ticker,1,6) IN ({c_in})
              AND date <= DATE '{trade_date}' AND date >= DATE '{trade_date}' - INTERVAL 45 DAY
            ORDER BY c, dt
        """).df()
        t0_rets, lu_codes, r20s = [], [], []
        for c, g in df.groupby("c"):
            g = g.sort_values("dt")
            if g["dt"].iloc[-1] != trade_date or len(g) < 2:
                continue
            r1 = (float(g["ac"].iloc[-1]) / float(g["ac"].iloc[-2]) - 1.0) * 100.0
            t0_rets.append(r1)
            th = 19.5 if str(c).startswith(("30", "68")) else (29.5 if str(c).startswith(("8", "4", "92")) else 9.5)
            if r1 >= th:
                lu_codes.append(str(c))
            if len(g) >= 21 and float(g["ac"].iloc[-21]) > 0:
                r20s.append((float(g["ac"].iloc[-1]) / float(g["ac"].iloc[-21]) - 1.0) * 100.0)
        return {
            "t0_std": round(float(np.std(t0_rets, ddof=0)), 2) if t0_rets else 0.0,
            "lu_codes": lu_codes,
            "t0_lu_cnt": len(lu_codes),
            "track_r20_prev": round(float(np.mean(r20s)), 2) if r20s else 0.0,
        }
    except Exception:
        return empty


def fetch_live_auction_mcaps(codes: list[str]) -> dict[str, float]:
    """Zero-PE Tencent live float market cap (yi RMB, field 44) for mcap_minus_eq calculation."""
    if not codes:
        return {}
    def _sym(c: str) -> str:
        c = str(c)[:6]
        return ("sh" if c.startswith(("6", "9")) else ("bj" if c.startswith(("4", "8", "92")) else "sz")) + c
    out: dict[str, float] = {}
    syms = [_sym(c) for c in sorted(set(codes))]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for i in range(0, len(syms), 100):
        try:
            req = urllib.request.Request("http://qt.gtimg.cn/q=" + ",".join(syms[i:i + 100]), headers={"User-Agent": "Mozilla/5.0"})
            txt = opener.open(req, timeout=8).read().decode("gbk", errors="ignore")
            for line in txt.splitlines():
                if '="' not in line: continue
                p = line.split('="', 1)[1].rstrip('";').split("~")
                if len(p) > 44 and p[44]:
                    out[p[2]] = float(p[44])
        except Exception:
            continue
    return out


def compute_auction_structure(
    g1_vals: list[float],
    t0_lu_cnt: int | None = None,
    t0_stats: dict[str, Any] | None = None,
    code_gaps: dict[str, float] | None = None,
    code_mcaps: dict[str, float] | None = None,
) -> dict[str, Any]:
    """RD082 G8-V2 6-pillar scorecard + Eq5 zero-weight tracker (S>=2.5 / A 0.5..2.0 / B<0.5)."""
    if not g1_vals:
        return {"std_gap": 0.0, "top1_pos_share": 0.0, "bowley": 0.0, "top1_lead": 0.0, "mcap_minus_eq": 0.0,
                "t0_std": 0.0, "t0_lu_cnt": t0_lu_cnt or 0, "lu_med_gap": None, "track_r20_prev": 0.0,
                "strong_struct": True, "v2_score": 2.5, "eq5_score": 2}
    arr = np.array(sorted(g1_vals, reverse=True), dtype=float)
    mu, sd = float(arr.mean()), float(arr.std(ddof=0))
    q75, q50, q25 = np.percentile(arr, [75, 50, 25])
    iqr = float(q75 - q25)
    bowley = float((q75 + q25 - 2.0 * q50) / iqr) if iqr > 1e-6 else 0.0
    pos = np.maximum(arr, 0.0)
    pos_sum = float(pos.sum())
    top1_sh = float(pos[0] / pos_sum) if pos_sum > 0.2 else 0.0
    top1_lead = float(arr[0] - arr[1]) if len(arr) >= 2 else 0.0
    strong = bool((sd >= 2.0) or (top1_sh >= 0.45))

    mcap_minus_eq = 0.0
    if code_gaps and code_mcaps:
        pairs = [(code_gaps[c], max(code_mcaps.get(c, 0.0), 0.0)) for c in code_gaps if code_mcaps.get(c, 0.0) > 0]
        if pairs:
            tot_mc = sum(m for _, m in pairs)
            if tot_mc > 0:
                mcap_gap = sum(g * m for g, m in pairs) / tot_mc
                mcap_minus_eq = float(mcap_gap - mu)

    ts = t0_stats or {}
    t0_std = float(ts.get("t0_std", 0.0))
    lu_codes = list(ts.get("lu_codes") or [])
    lu_cnt = int(ts["t0_lu_cnt"]) if "t0_lu_cnt" in ts else (int(t0_lu_cnt) if t0_lu_cnt is not None else 0)
    r20 = float(ts.get("track_r20_prev", 0.0))
    lu_gaps = [code_gaps[c] for c in lu_codes if code_gaps and c in code_gaps]
    lu_med = round(float(np.median(lu_gaps)), 2) if lu_gaps else None

    # G8-V2 6-pillar scorecard (2Y verified: S>=2.5 n=122 D5=+5.28% win=77% DD=-2.61%)
    climax_dead = (lu_cnt >= 4) and ((lu_med if lu_med is not None else 0.0) < 2.0)
    climax_soft = (lu_cnt >= 4) and ((lu_med if lu_med is not None else 0.0) >= 2.0)
    p1 = 2.0 if strong else -1.0
    p2 = 2.0 if bowley >= 0.25 else (0.5 if bowley > -0.15 else -1.5)
    p3 = 1.5 if mcap_minus_eq <= -0.30 else (-1.0 if abs(mcap_minus_eq) < 0.15 else 0.0)
    p4 = 1.0 if t0_std >= 3.5 else 0.0
    p5 = -2.5 if climax_dead else (-0.5 if climax_soft else (0.5 if lu_cnt in (1, 2) else 0.0))
    p6 = 1.0 if r20 <= 5.0 else (-1.0 if r20 >= 18.0 else 0.0)
    v2_score = round(p1 + p2 + p3 + p4 + p5 + p6, 1)

    # Zero-weight Eq5 tracker (for parallel live OOS verification without R20)
    eq5 = (
        (1 if strong else -1)
        + (1 if bowley >= 0.20 else (-1 if bowley <= -0.15 else 0))
        + (1 if mcap_minus_eq <= -0.25 else (-1 if abs(mcap_minus_eq) < 0.15 else 0))
        + (1 if t0_std >= 3.5 else (-1 if t0_std < 2.2 else 0))
        + (-1 if climax_dead else (1 if lu_cnt in (1, 2) else 0))
    )
    return {
        "std_gap": round(sd, 2), "top1_pos_share": round(top1_sh, 3), "bowley": round(bowley, 3),
        "top1_lead": round(top1_lead, 2), "mcap_minus_eq": round(mcap_minus_eq, 2),
        "t0_std": round(t0_std, 2), "t0_lu_cnt": lu_cnt, "lu_med_gap": lu_med,
        "track_r20_prev": round(r20, 2), "strong_struct": strong,
        "v2_score": v2_score, "eq5_score": int(eq5),
        "v2_parts": {"p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5, "p6": p6},
    }


def classify_action(
    radar: dict[str, Any],
    t1_gap: float | None = None,
    og_t1_gap: float | None = None,
    mkt_t1_gap: float | None = None,
    structure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """C1 + RD082 Scheme-1 (A7): rel_vr<3.0x, pre_alert t1_ex in [0.3,2.0), plus strong_struct (std>=2.0% or top1_pos_share>=45%)."""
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

    buy_tier = ""
    if cat == "能买" and structure is not None:
        v2 = float(structure.get("v2_score", 0.0))
        if v2 >= 2.5:
            buy_tier, score, hint = "S", 95, f"S档(V2={v2:+.1f}分)，强结构高胜率优先"
        elif v2 >= 0.5:
            buy_tier, score, hint = "A", 80, f"A档(V2={v2:+.1f}分)，中等赔率按节奏参与"
        else:
            buy_tier, score, hint = "B", 65, f"B档(V2={v2:+.1f}分)，弱结构仅作轻仓或连榜观察"

    out = {
        "stage": "auction", "score": score, "category": cat, "buy_tier": buy_tier, "hint": hint,
        "t1_gap": round(float(t1_gap), 2), "mkt_t1_gap": round(mkt_gap, 2),
        "t1_ex_gap": round(t1_ex, 2), "og_t1_gap": round(og_gap, 2),
        "og_ex_gap": round(og_ex, 2), "rel_vr": round(rel_vr, 2), "reasons": notes,
    }
    if structure is not None:
        out.update(structure)
    return out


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
    today_str: str,
    state: dict[str, Any],
    radar: dict[str, Any],
    grade: dict[str, Any],
    dip_ready: list[str],
    sector_picks: list[dict[str, Any]] | None = None,
    resonance_map: dict[int, float] | None = None,
) -> str:
    """Ultra-compact Feishu 09:25 card: no table headers, 1 track line + 3 stock lines tightly packed."""
    is_buy = grade.get("category") == "能买"
    bulls = list(state.get("bullish_names") or [])
    mkt_gap = float(grade.get("mkt_t1_gap", 0.0))
    t1_ex = float(grade.get("t1_ex_gap", grade["t1_gap"] - mkt_gap))
    tier = str(grade.get("buy_tier") or "")
    v2 = grade.get("v2_score")
    picks_by_rk = {int(p.get("track_rank", 0)): p for p in (sector_picks or [])}
    res_map = resonance_map or {}
    t1_s = _fmt_pct(float(grade["t1_gap"]), "+", "低开")
    ex_s = _fmt_pct(t1_ex, "超大盘+", "弱大盘")
    circ = ("①", "②", "③")

    lines = [f"09:25 定稿 {today_str[5:].replace('-', '/')}"]
    for idx, nm in enumerate(bulls[:3], 1):
        sp = picks_by_rk.get(idx)
        lf = (sp.get("lifeline", "") if sp else "").split("（")[0]
        parts = [f"{idx}. {nm}"]
        if idx == 1:
            if is_buy:
                parts.append(f"{tier}档({float(v2):+.1f})" if v2 is not None else "能买")
            parts.append(f"{t1_s}({ex_s})")
        elif idx in res_map:
            parts.append(f"共振({res_map[idx]:+.1f})")
        if lf:
            parts.append(lf)
        if not (sp and sp.get("picks")):
            lines.append(" · ".join(parts) + "（暂无插件）")
            continue
        lines.append(" · ".join(parts))
        for k, pk in enumerate(sp["picks"][:3]):
            gp = pk.get("open_gap")
            gp_s = f"{gp:+.2f}%" if gp is not None else "待开"
            tag_short = "·".join(str(pk.get("tags", "")).split("·")[:2])
            lines.append(f"  {circ[k]} {pk.get('name','')} {pk.get('code','')} {gp_s}" + (f"  {tag_short}" if tag_short else ""))
    if dip_ready:
        lines.append("企稳可接：" + "；".join(dip_ready[:2]))
    return "\n".join(lines)


def format_interleaved_auction_chat_md(
    today_str: str,
    state: dict[str, Any],
    radar: dict[str, Any],
    grade: dict[str, Any],
    sector_picks: list[dict[str, Any]] | None = None,
    resonance_map: dict[int, float] | None = None,
    table_30d_md: str = "",
    track_gaps: dict[int, float] | None = None,
) -> str:
    """Compact GFM tables with track summary as the header row (zero redundant column-label row) + 30-day table."""
    is_buy = grade.get("category") == "能买"
    bulls = list(state.get("bullish_names") or [])
    nm1 = bulls[0] if bulls else ""
    tier = str(grade.get("buy_tier") or "")
    v2 = grade.get("v2_score")
    t1_ex = float(grade.get("t1_ex_gap", 0.0))
    t1_s = _fmt_pct(float(grade["t1_gap"]), "+", "低开")
    if is_buy:
        t_lbl = f"{tier}档({float(v2):+.1f})" if (tier and v2 is not None) else (f"{tier}档" if tier else "达标")
        head = f"`{today_str[5:].replace('-','/')} 定稿：{nm1} {t_lbl}，竞价 {t1_s}（超大盘 {t1_ex:+.2f}%）。`"
    else:
        head = f"`{today_str[5:].replace('-','/')} 定稿：{nm1} 未达标（超大盘 {t1_ex:+.2f}%），今天先看。`"
    picks_by_rk = {int(p.get("track_rank", 0)): p for p in (sector_picks or [])}
    res_map = resonance_map or {}
    tgaps = track_gaps or {}
    out = [head, ""]
    for idx, nm in enumerate(bulls[:3], 1):
        sp = picks_by_rk.get(idx)
        is_fb = bool(sp.get("is_fallback")) if sp else True
        lf = (sp.get("lifeline", "") if sp else "").split("（")[0]
        parts = [f"### {idx}. {nm}"]
        if idx == 1:
            if is_buy:
                t_tag = f"{tier}档({float(v2):+.1f})" if (tier and v2 is not None) else f"{tier}档"
                parts.append(f"**`{t_tag}`**")
            parts.append(f"{t1_s}(超{t1_ex:+.2f}%)")
        else:
            if idx in res_map:
                parts.append(f"**`共振({res_map[idx]:+.1f})`**")
            if idx in tgaps:
                parts.append(_fmt_pct(float(tgaps[idx]), "+", "低开"))
        if lf:
            parts.append(lf)
        elif is_fb:
            parts.append("兜底·待建插件")
        out.append(" · ".join(parts))
        out.append("")
        rows = ["<table><tbody>"]
        if sp and sp.get("picks"):
            for pk in sp["picks"][:3]:
                gp = pk.get("open_gap")
                gp_s = f"{gp:+.2f}%" if gp is not None else "待开"
                tag_short = "·".join(str(pk.get("tags", "")).split("·")[:2])
                rows.append(f"<tr><td>{pk.get('name','')}</td><td>{pk.get('code','')}</td><td>{gp_s}</td><td>{tag_short}</td></tr>")
        else:
            rows.append("<tr><td colspan=\"4\">池内无合标票</td></tr>")
        rows.append("</tbody></table>")
        out.append("\n".join(rows))
        out.append("")

    if "std_gap" in grade:
        sd, sh, bw = float(grade["std_gap"]), float(grade["top1_pos_share"]) * 100.0, float(grade["bowley"])
        mc, r20 = float(grade.get("mcap_minus_eq", 0.0)), float(grade.get("track_r20_prev", 0.0))
        lu, lum, eq5 = grade.get("t0_lu_cnt"), grade.get("lu_med_gap"), grade.get("eq5_score")
        lu_s = f"昨涨停 {lu} 只" + (f"(溢价 {lum:+.1f}%)" if lum is not None else "") if lu is not None else ""
        out.append(f"6 柱：标准差 {sd:.2f}% | 龙头占比 {sh:.0f}% | Bowley {bw:+.2f} | 市值差 {mc:+.2f}% | {lu_s} | 20 日 {r20:+.1f}% | 等权5柱 {int(eq5):+d}")
        out.append("")
    if table_30d_md:
        out.append("### 过去 30 个交易日记录")
        out.append("")
        out.append(table_30d_md)
    return "\n".join(out)

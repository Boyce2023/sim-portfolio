#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Rolling 15-trading-day history ledger & pure T+1 open realized tracker for 221-L3 track analyst."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LEDGER_JSONL = THIS_DIR / "daily_picks_ledger.jsonl"
LATEST_15D_MD = THIS_DIR / "latest_15d_table.md"
RD074_SUMMARY = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd074_dual_table_allnews_20261215/rd074_dual_table_summary.json")


def load_ledger() -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if LEDGER_JSONL.exists():
        for ln in LEDGER_JSONL.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if obj.get("trade_date"):
                    rows[str(obj["trade_date"])] = obj
            except Exception:
                continue
    return rows


def save_ledger(rows: dict[str, dict[str, Any]]) -> None:
    LEDGER_JSONL.parent.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER_JSONL.with_suffix(".jsonl.tmp")
    lines = [json.dumps(rows[d], ensure_ascii=False) for d in sorted(rows.keys())]
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, LEDGER_JSONL)


def upsert_ledger_entry(trade_date: str, bullish_ids: list[str], avoid_ids: list[str], l3_map: dict[str, dict[str, Any]], slot: str, ran_at: str) -> dict[str, dict[str, Any]]:
    rows = load_ledger()
    rows[trade_date] = {
        "trade_date": trade_date,
        "slot": slot,
        "ran_at": ran_at,
        "bullish": [{"id": lid, "l3": l3_map[lid]["l3"], "l1": l3_map[lid]["l1"]} for lid in bullish_ids if lid in l3_map],
        "avoid": [{"id": lid, "l3": l3_map[lid]["l3"], "l1": l3_map[lid]["l1"]} for lid in avoid_ids if lid in l3_map],
    }
    save_ledger(rows)
    return rows


def seed_ledger_from_rd074(l3_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    rows = load_ledger()
    if RD074_SUMMARY.exists():
        s74 = json.loads(RD074_SUMMARY.read_text(encoding="utf-8"))
        for r in s74.get("daily_1m_21_rows", []):
            dt = str(r.get("trade_date") or "")
            if not dt or dt in rows:
                continue
            b_ids = [str(x.get("tid") or x.get("id")) for x in r.get("bullish", [])]
            a_ids = [str(x.get("tid") or x.get("id")) for x in r.get("avoid", [])]
            rows[dt] = {
                "trade_date": dt, "slot": "rd074_seed", "ran_at": "seed",
                "bullish": [{"id": lid, "l3": l3_map[lid]["l3"], "l1": l3_map[lid]["l1"]} for lid in b_ids if lid in l3_map],
                "avoid": [{"id": lid, "l3": l3_map[lid]["l3"], "l1": l3_map[lid]["l1"]} for lid in a_ids if lid in l3_map],
            }
    st_p = THIS_DIR / "latest_l3_track_state.json"
    if st_p.exists():
        st = json.loads(st_p.read_text(encoding="utf-8"))
        dt = str(st.get("trade_date") or "")
        if dt:
            rows[dt] = {
                "trade_date": dt, "slot": str(st.get("slot") or "morning"), "ran_at": str(st.get("ran_at") or ""),
                "bullish": [{"id": lid, "l3": l3_map[lid]["l3"], "l1": l3_map[lid]["l1"]} for lid in st.get("bullish_tracks", []) if lid in l3_map],
                "avoid": [{"id": lid, "l3": l3_map[lid]["l3"], "l1": l3_map[lid]["l1"]} for lid in st.get("avoid_tracks", []) if lid in l3_map],
            }
    save_ledger(rows)
    return rows


def _eval_open_max(store: Any, ti: int, k: int, cap_h: int = 15) -> tuple[float | None, float | None, int]:
    avail = len(store.cal) - 1 - ti
    if avail <= 0:
        return None, None, 0
    h_max = min(cap_h, avail)
    js = store.pool_js[k]
    em = store.eval_mats
    b_js = js[em["buyable"][ti + 1, js]]
    v_js = js[em["valid"][ti + 1, js]]
    gap = round(float(np.mean(em["open_ret"][ti + 1, v_js])) * 100.0, 2) if len(v_js) > 0 else 0.0
    if len(b_js) == 0:
        return 0.0, gap, avail
    nav = np.empty((h_max, len(b_js)), dtype=np.float64)
    nav[0, :] = 1.0 + em["intra_ret"][ti + 1, b_js].astype(np.float64)
    for h in range(1, h_max):
        rs = em["ret"][ti + 1 + h, b_js].astype(np.float64)
        rs = np.where(np.isfinite(rs), rs, 0.0)
        nav[h, :] = nav[h - 1, :] * (1.0 + rs)
    cum = (nav.mean(axis=1) - 1.0) * 100.0
    return round(float(np.max(cum)), 2), gap, avail


def _fmt_ret(v: float | None) -> str:
    if v is None:
        return "待开盘"
    return f"+{v:.2f}%" if v >= 0 else f"负{abs(v):.2f}%"


def _continuity_tag(cur_l3: str, cur_rk: int, idx: int, ordered_rows: list[dict[str, Any]]) -> str:
    if idx == 0:
        return "首现"
    prev_t2 = {x["l3"]: rk for rk, x in enumerate(ordered_rows[idx - 1].get("bullish", [])[:2], 1)}
    if cur_l3 not in prev_t2:
        return "首现"
    streak = 2
    j = idx - 2
    while j >= 0 and cur_l3 in {x["l3"] for x in ordered_rows[j].get("bullish", [])[:2]}:
        streak += 1
        j -= 1
    if streak >= 3:
        return f"连{streak}天"
    prk = prev_t2[cur_l3]
    if prk == 2 and cur_rk == 1:
        return "连2·2升1"
    if prk == 1 and cur_rk == 1:
        return "连2·连第1"
    if prk == 1 and cur_rk == 2:
        return "连2·1落2"
    return "连2·连第2"


def build_15d_table_blocks(store: Any, as_of_date: str, n_days: int = 15) -> tuple[str, str]:
    """Return (feishu_compact_text, markdown_table_text) for past n_days up to as_of_date."""
    rows = load_ledger()
    if not rows:
        rows = seed_ledger_from_rd074(store.l3_map)
    all_dts = [d for d in sorted(rows.keys()) if d <= as_of_date]
    ctx_dts = all_dts[-(n_days + 5):]
    ctx_rows = [rows[d] for d in ctx_dts]
    show_start = max(0, len(ctx_rows) - n_days)
    l3_name_to_k = {pl["l3"]: k for k, pl in enumerate(store.pools)}
    l3_to_k = {pl["id"]: k for k, pl in enumerate(store.pools)}
    legacy_l3_alias = {"丝杠与执行器": "丝杠"}

    md_lines = [
        f"### 过去 {min(n_days, len(ctx_rows))} 个交易日赛道跟踪（截至 {as_of_date.replace('-', '/')} 收盘，纯次日开盘买进后 15 日内最高）",
        "",
        "| 日期 | 已走天 | 第 1 名（状态 / 最高涨幅 / 跳空） | 第 2 名（最高涨幅） | 第 3 名（最高涨幅） |",
        "|---|---:|---|---|---|",
    ]
    fs_lines = [f"【过去 {min(n_days, len(ctx_rows))} 个交易日明细（纯次日开盘买后 15 日内最高）】"]
    for i in range(show_start, len(ctx_rows)):
        r = ctx_rows[i]
        dt = r["trade_date"]
        dt_s = dt[5:].replace("-", "/")
        ti = store.d2i.get(dt)
        bull = r.get("bullish", [])
        avail_s = "待验"
        cells = []
        fs_parts = []
        for rk, b in enumerate(bull[:3], 1):
            lid = b["id"]
            nm = b["l3"]
            tag = _continuity_tag(nm, rk, i, ctx_rows) if rk <= 2 else ""
            pool_k = l3_name_to_k.get(nm)
            if pool_k is None and nm in legacy_l3_alias:
                pool_k = l3_name_to_k.get(legacy_l3_alias[nm])
            if pool_k is None:
                pool_k = l3_to_k.get(lid)
            if ti is not None and pool_k is not None:
                mx, gp, av = _eval_open_max(store, ti, pool_k, cap_h=15)
                if rk == 1:
                    avail_s = f"{min(av, 15)}天" if av > 0 else "待开盘"
                ret_s = _fmt_ret(mx)
                gp_s = ("高开" if gp >= 0 else "低开") + f"{abs(gp):.2f}%" if gp is not None else "待开"
            else:
                ret_s, gp_s = "待开盘", "待开"
            if rk == 1:
                cells.append(f"{nm}（{tag} / {ret_s} / {gp_s}）")
                fs_parts.append(f"①{nm}[{tag}]({ret_s})")
            elif rk == 2:
                cells.append(f"{nm}（{tag} / {ret_s}）")
                fs_parts.append(f"②{nm}[{tag}]({ret_s})")
            else:
                cells.append(f"{nm}（{ret_s}）")
                fs_parts.append(f"③{nm}({ret_s})")
        while len(cells) < 3:
            cells.append("无")
        md_lines.append(f"| {dt_s} | {avail_s} | {cells[0]} | {cells[1]} | {cells[2]} |")
        fs_lines.append(f"{dt_s}({avail_s})：{' | '.join(fs_parts)}")
    md_text = "\n".join(md_lines)
    LATEST_15D_MD.write_text(md_text + "\n", encoding="utf-8")
    return "\n".join(fs_lines), md_text

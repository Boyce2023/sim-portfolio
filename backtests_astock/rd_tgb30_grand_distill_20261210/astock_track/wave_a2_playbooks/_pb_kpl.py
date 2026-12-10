#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_pb_kpl.py — Strictly causal KPL theme membership, >=4B leaders, and twin-peak lookup."""
from __future__ import annotations

import json
from collections import defaultdict, deque
from typing import Any

from _pb_data import IGNORE_PLATES, KPL_JSONL, PAREN_RE


def _extract_clean_tags(plate_raw: str, s_row: list[Any]) -> set[str]:
    """Extract clean theme tags for a KPL stock row on a single day."""
    tags: set[str] = set()
    pn = str(plate_raw or "").strip()
    has_comma = ("," in pn) or ("，" in pn)
    if pn and not has_comma and pn not in IGNORE_PLATES:
        m = PAREN_RE.match(pn)
        base = m.group(1).strip() if m else pn
        if base not in IGNORE_PLATES:
            tags.add(base)
    r_sh = str(s_row[2]).strip() if len(s_row) > 2 else ""
    r_lg = str(s_row[3]).strip() if len(s_row) > 3 else ""
    if r_lg and r_lg != "无":
        for part in r_lg.split("+"):
            p = part.strip()
            if not p or p in IGNORE_PLATES:
                continue
            m = PAREN_RE.match(p)
            base = m.group(1).strip() if m else p
            if base and base not in IGNORE_PLATES:
                tags.add(base)
    if not tags and r_sh and r_sh not in IGNORE_PLATES:
        m = PAREN_RE.match(r_sh)
        base = m.group(1).strip() if m else r_sh
        if base and base not in IGNORE_PLATES:
            tags.add(base)
    return tags


def load_kpl_causal(cal_sfc: list[str]) -> dict[str, Any]:
    """Parse KPL jsonl strictly causally from 2018-04-03 through max(cal_sfc)."""
    max_dt = cal_sfc[-1]
    daily_records: list[tuple[str, dict[str, set[str]], dict[str, set[str]]]] = []
    with KPL_JSONL.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            d = str(obj.get("date", ""))[:10]
            if d > max_dt:
                continue
            th_to_c: dict[str, set[str]] = defaultdict(set)
            c_to_th: dict[str, set[str]] = defaultdict(set)
            for pl in obj.get("plates", []):
                pn = str(pl.get("plate", "")).strip()
                if pn in IGNORE_PLATES:
                    continue
                for s in pl.get("stocks", []):
                    c6 = str(s[0]).strip()[:6].zfill(6)
                    tags = _extract_clean_tags(pn, s)
                    for t in tags:
                        th_to_c[t].add(c6)
                        c_to_th[c6].add(t)
            daily_records.append((d, th_to_c, c_to_th))
    daily_records.sort(key=lambda x: x[0])
    return {"daily_records": daily_records}


def build_p03_p04_signals(
    kpl_data: dict[str, Any],
    packed: dict[str, dict[str, Any]],
    cal_sfc: list[str],
) -> dict[str, Any]:
    """Build strictly causal T-1 candidate sets for P03 (W=20, 60, all) and P04 twin pairs."""
    sfc_set = set(cal_sfc)
    prev_map = {cal_sfc[i]: cal_sfc[i - 1] for i in range(1, len(cal_sfc))}
    # Build quick T-1 state lookup by date -> {c6: (is_zt, streak, is_st, ldays, is_20)}
    by_dt_stk: dict[str, dict[str, tuple[bool, int, bool, int, bool]]] = defaultdict(dict)
    for c6, d in packed.items():
        dts, zt, stk, st, ld, is20 = d["dts"], d["is_zt"], d["stk"], d["is_st"], d["ldays"], bool(d["is_20"])
        for j, dt in enumerate(dts):
            if zt[j] and (not st[j]) and ld[j] > 20 and stk[j] >= 2:
                by_dt_stk[dt][c6] = (True, int(stk[j]), False, int(ld[j]), is20)

    # Maintain rolling theme membership counts strictly up to T-1
    win20: deque[dict[str, set[str]]] = deque()
    win60: deque[dict[str, set[str]]] = deque()
    cnt20: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    cnt60: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    all_hist: dict[str, set[str]] = defaultdict(set)

    # Map sig_date -> data for P03 and P04
    p03_by_sig: dict[str, dict[str, set[str]]] = {}  # sig_dt -> {'w20': set, 'w60': set, 'all': set}
    p04_by_sig: dict[str, list[tuple[str, int, list[str]]]] = defaultdict(list)  # sig_dt -> [(theme, stk, [c6,...])]

    for d, th_to_c, _ in kpl_data["daily_records"]:
        # Update rolling membership with today's KPL record (causal as of EOD d)
        win20.append(th_to_c)
        win60.append(th_to_c)
        for th, cs in th_to_c.items():
            for c6 in cs:
                cnt20[th][c6] += 1
                cnt60[th][c6] += 1
                all_hist[th].add(c6)
        if len(win20) > 20:
            old20 = win20.popleft()
            for th, cs in old20.items():
                for c6 in cs:
                    cnt20[th][c6] -= 1
                    if cnt20[th][c6] <= 0:
                        del cnt20[th][c6]
        if len(win60) > 60:
            old60 = win60.popleft()
            for th, cs in old60.items():
                for c6 in cs:
                    cnt60[th][c6] -= 1
                    if cnt60[th][c6] <= 0:
                        del cnt60[th][c6]

        if d not in sfc_set or d < "2021-01-25" or d > "2026-12-03":
            continue

        stk_map = by_dt_stk.get(d, {})
        # Find themes with >=4B leader on EOD d
        lead4_themes: dict[str, set[str]] = defaultdict(set)
        for th, cs in th_to_c.items():
            for c6 in cs:
                info = stk_map.get(c6)
                if info is not None and info[1] >= 4:
                    lead4_themes[th].add(c6)
        if lead4_themes:
            s20, s60, sall = set(), set(), set()
            for th, leaders in lead4_themes.items():
                s20.update(k for k in cnt20.get(th, {}) if k not in leaders)
                s60.update(k for k in cnt60.get(th, {}) if k not in leaders)
                sall.update(k for k in all_hist.get(th, set()) if k not in leaders)
            p03_by_sig[d] = {"w20": s20, "w60": s60, "all": sall}

        # Find twin groups on EOD d: same theme & same streak >= 2
        for th, cs in th_to_c.items():
            by_k: dict[int, list[str]] = defaultdict(list)
            for c6 in cs:
                info = stk_map.get(c6)
                if info is not None:
                    by_k[info[1]].append(c6)
            for k, peers in by_k.items():
                if len(peers) >= 2:
                    p04_by_sig[d].append((th, k, sorted(set(peers))))

    return {"prev_map": prev_map, "p03_by_sig": p03_by_sig, "p04_by_sig": p04_by_sig}

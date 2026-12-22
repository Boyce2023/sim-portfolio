#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared A-share-style native Feishu Docx builders (1600px 5-col tables, cell bold, folded H2/bullets, Dual Guard)."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

US_OPS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(US_OPS_DIR)))
sys.path.insert(0, os.path.join(REPO_ROOT, "news-dashboard"))
sys.path.insert(0, os.path.join(US_OPS_DIR, "us_taxonomy"))
import feishu_wiki as fw  # type: ignore
from step4_feishu_publish_books import FULL_NAME_OVERRIDES, clean_full_name, count_blue_blocks  # type: ignore

R = fw._run
SSOT_PATH = os.path.join(REPO_ROOT, "sim-portfolio/data/us_research_verdicts_ssot.json")
TAX_MASTER_PATH = os.path.join(REPO_ROOT, "sim-portfolio/data/us_mainline_master/us_l3_core_pools_latest.json")
PROTECTED_TRACK_OBJS = {
    "Hlqrdo6pLosKsixOb2TcN7unnue", "OQHudYRh0oh35Lxj91mcAVETnPf", "TNykdcwbGoQP9RxyK3VcH1HlnSg",
    "C0JhdQcKoosHIuxlY36cPjCan1f", "V8h9dfJTsoxTg1x3ncNcYIzJnFe", "R7WZdvFdnoLC00xGzGHcwLBinoc",
    "TtPJd2QwroQQ19xGs5NcS1UAnCe", "PvbedYGtaocjySx7K2oc7FYrngf",
}
SSOT_CN = {
    "HOLD_CORE": "核心持有", "BUY_CANDIDATE": "可买候选", "HOLD_POST_1209_10Q_SCENARIO_A2_NO_CHASE": "持有不追高",
    "WATCH": "重点观察", "NO_BUY_VALUATION": "估值偏贵不买", "FAIL_40_BEAR_GATE": "破四成安全门",
    "NO_BUY_BUSINESS_MODEL": "商业模式不买", "FALSIFIED": "逻辑证伪", "NO_BUY_EXIT_40PCT_BREACHED": "破安全门退出",
}
PLAIN_REPL = {
    "生态": "体系", "引擎": "工具", "底座": "基础", "底盘": "基础", "闭环": "打通", "抓手": "切入点",
    "赋能": "助力", "排雷": "防伪", "铁律": "硬规则", "铁证": "实证", "落盘": "写入", "冒烟": "测试",
    "SSOT": "深研", "D8": "估值口径", "D15": "回测口径", "—": "，", "——": "，", "–": "至", "!": "。", "！": "。", "→": "转",
}
BOLD_RE = re.compile(r"(T1|T2|T3|T4|核心持有|可买候选|持有不追高|逻辑证伪|破四成安全门|商业模式不买|未持仓首选|优先深研第[12]名|真一供|深研证伪|蹭概念警戒|GATE OFF|铁通)")


def clean(s: Any) -> str:
    if s is None:
        return ""
    t = str(s)
    for k, v in PLAIN_REPL.items():
        if k in t:
            t = t.replace(k, v)
    t = re.sub(r"(?<![A-Za-z0-9])-(\d+(?:\.\d+)?%?)", r"负\1", t)
    t = re.sub(r"(?<=[\u4e00-\u9fff0-9])\s*-\s*(?=[\u4e00-\u9fff0-9])", "至", t)
    return t.replace("$", "").strip()


def fmt_mc(b: float | None) -> str:
    if b is None:
        return "待补"
    x = float(b)
    return f"{x / 1000:.2f}T" if x >= 1000 else (f"{x:.0f}B" if x >= 100 else f"{x:.1f}B")


def fmt_num(v: Any, dec: int = 1, sfx: str = "") -> str:
    if v is None:
        return "无"
    x = float(v)
    return f"负{abs(x):.{dec}f}{sfx}" if x < 0 else f"{x:.{dec}f}{sfx}"


def fmt_pct(v: Any, ratio: bool = False) -> str:
    if v is None:
        return "无"
    x = float(v) * 100.0 if ratio else float(v)
    return f"负{abs(x):.1f}%" if x < 0 else f"{x:.1f}%"


def load_live_ssot_and_tax() -> tuple[dict[str, dict], dict[str, dict]]:
    ss_raw = (json.load(open(SSOT_PATH, encoding="utf-8"))).get("tickers") or {}
    ss_map = {}
    for k, v in ss_raw.items():
        sym = k.replace("_", ".") if any(k.endswith(s) for s in ("_KS","_T","_HK","_AS","_PA","_DE","_SW","_L")) else k
        if sym == "SMIC": sym = "0981.HK"
        ss_map[sym] = v
    tax = json.load(open(TAX_MASTER_PATH, encoding="utf-8")).get("stocks") or {}
    return ss_map, tax


def full_disp(tk: str, tax: dict[str, dict], raw_name: str = "") -> str:
    if tk in FULL_NAME_OVERRIDES:
        return f"{FULL_NAME_OVERRIDES[tk]}({tk})"
    s = tax.get(tk) or {"name": raw_name or tk}
    return f"{clean_full_name(tk, s)}({tk})"


def fmt_ssot(ss: dict | None) -> str:
    if not ss:
        return "未建深研模型"
    tier = ss.get("f9_tier") or ""
    vd = SSOT_CN.get(str(ss.get("verdict") or ""), str(ss.get("verdict") or ""))
    bear = ss.get("bear_downside_pct")
    return f"{tier} {vd}(熊市{fmt_pct(bear)})" if bear is not None else f"{tier} {vd}".strip()


def rich_runs(text: str) -> list[dict]:
    txt = clean(text)
    if not txt:
        return [R("")]
    runs = []
    for p in BOLD_RE.split(txt):
        if not p:
            continue
        if BOLD_RE.fullmatch(p):
            col = 1 if any(k in p for k in ("T4", "证伪", "破四成", "商业模式不买", "GATE OFF")) else (2 if "警戒" in p else None)
            runs.append(R(p, bold=True, color=col))
        else:
            runs.append(R(p))
    return runs or [R(txt)]


def append_table_1600(doc_id: str, headers: list[str], rows: list[list[list[list[dict]]]], widths: list[int], parent_bullet: str | None = None, folded: bool = True, uid: str = "t") -> bool:
    """Append native 1600px table (optionally nested inside a folded bullet)."""
    assert sum(widths) == 1600 and len(headers) == len(widths), f"Table must sum to 1600px: {widths}"
    cnt = [0]
    def nid() -> str:
        cnt[0] += 1
        return f"{uid}_{cnt[0]}"

    all_rows = [[[[R(clean(h), bold=True)]] for h in headers]] + rows
    tid = nid()
    cell_ids, nodes = [], []
    for r_cells in all_rows:
        for c_paras in r_cells:
            cid, pids = nid(), []
            for pr in c_paras:
                pid = nid()
                pids.append(pid)
                nodes.append({"block_id": pid, "block_type": 2, "text": {"elements": pr, "style": {}}})
            cell_ids.append(cid)
            nodes.append({"block_id": cid, "block_type": 32, "table_cell": {}, "children": pids})

    tbl_blk = {"block_id": tid, "block_type": 31, "table": {"property": {"row_size": len(all_rows), "column_size": len(headers), "header_row": True, "column_width": widths}}, "children": cell_ids}
    if parent_bullet:
        bid = nid()
        desc = [{"block_id": bid, "block_type": 12, "bullet": {"elements": [R(clean(parent_bullet), bold=True)], "style": {"folded": folded}}, "children": [tid]}, tbl_blk] + nodes
        top_ids = [bid]
    else:
        desc = [tbl_blk] + nodes
        top_ids = [tid]

    res = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{doc_id}/descendant", {"children_id": top_ids, "index": -1, "descendants": desc})
    time.sleep(0.22)
    return res.get("code") == 0


def append_h2(doc_id: str, title: str, folded: bool = False) -> str | None:
    r = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {
        "children": [{"block_type": 4, "heading2": {"elements": [R(clean(title))], "style": {"folded": folded}}}],
        "index": -1,
    })
    time.sleep(0.15)
    kids = (r.get("data") or {}).get("children") or []
    return kids[0]["block_id"] if kids else None


def enforce_folded(doc_id: str, block_ids: list[str]) -> None:
    for bid in block_ids:
        fw.api(f"/docx/v1/documents/{doc_id}/blocks/{bid}", {"update_text_style": {"style": {"folded": True}, "fields": [3]}}, method="PATCH")
        time.sleep(0.1)


def append_texts(doc_id: str, blocks: list[dict]) -> None:
    if blocks:
        fw.append_blocks(doc_id, blocks)
        time.sleep(0.15)

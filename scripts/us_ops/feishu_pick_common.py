#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared formatting helpers and data loader for pick Feishu strategy docs."""
from __future__ import annotations

import html
import json
import os
import re
from typing import Any

BANNED_WORDS = [
    "星辰大海", "皇冠明珠", "飞轮", "底座", "赋能", "闭环", "引擎", "跃迁",
    "重塑", "颠覆", "范式", "生态", "矩阵", "全景", "硬核", "标尺", "试金石",
    "胜负手", "王牌", "钩子", "年金", "天花板", "破局", "抓手", "撬动",
    "罕见", "极其", "绝不", "完美", "铁证", "铁律", "暗礁", "命门", "底牌",
    "法典", "死限", "拆穿", "十战十胜", "干干净净", "圣经", "贵族", "宪法",
    "D8", "D15", "SSOT", "本模型驾驶舱", "子模型", "落盘", "冒烟", "排雷",
    "底盘", "承重墙", "活口", "暗病", "挤牙膏", "端上桌", "宛如", "堪称",
]

SSOT_CN = {
    "HOLD_CORE": "核心持有",
    "BUY_CANDIDATE": "可买候选",
    "HOLD_POST_1209_10Q_SCENARIO_A2_NO_CHASE": "持有不追高",
    "WATCH": "重点观察",
    "NO_BUY_VALUATION": "估值偏贵不买",
    "FAIL_40_BEAR_GATE": "破四成安全门",
    "NO_BUY_BUSINESS_MODEL": "商业模式不买",
    "FALSIFIED": "逻辑证伪",
    "NO_BUY_EXIT_40PCT_BREACHED": "破安全门退出",
}

def clean_txt(s: Any) -> str:
    if s is None:
        return ""
    txt = str(s)
    txt = txt.replace("——", "，").replace("—", "，").replace("–", "至").replace("→", "转")
    txt = re.sub(r"(?<![A-Za-z0-9])-(\d+(?:\.\d+)?%?)", r"负\1", txt)
    txt = re.sub(r"([A-Za-z])-([A-Za-z])", r"\1 \2", txt)
    txt = re.sub(r"(\d)-(\d)", r"\1至\2", txt)
    txt = txt.replace("-", " ").replace("！", "。").replace("!", "。")
    txt = txt.replace("$", "")
    return txt.strip()

def esc(s: Any) -> str:
    return html.escape(clean_txt(s))

def fmt_mcap(b: float | None) -> str:
    if b is None:
        return "无数据"
    if b >= 1000:
        return f"{b/1000:.2f}万亿美元"
    return f"{int(round(b * 10))}亿美元"

def fmt_pct(v: float | None, is_ratio: bool = False) -> str:
    if v is None:
        return "无"
    x = v * 100.0 if is_ratio else v
    return f"负{abs(x):.1f}%" if x < 0 else f"{x:.1f}%"

def fmt_num(v: float | None, dec: int = 1, suffix: str = "") -> str:
    if v is None:
        return "无"
    if v < 0:
        return f"负{abs(v):.{dec}f}{suffix}"
    return f"{v:.{dec}f}{suffix}"

def fmt_ssot(ss: dict | None) -> str:
    if not ss:
        return "未建深研模型"
    tier = ss.get("f9_tier") or ""
    vd = SSOT_CN.get(str(ss.get("verdict") or ""), str(ss.get("verdict") or ""))
    bear = ss.get("bear_downside_pct")
    if bear is not None:
        return f"{tier} {vd}(熊市{fmt_pct(bear)})"
    return f"{tier} {vd}".strip()

def make_table(headers: list[str], rows: list[list[Any]]) -> str:
    assert len(headers) <= 5, f"Feishu table max 5 cols, got {len(headers)}"
    ths = "".join(f"<th>{esc(h)}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{esc(c)}</td>" for c in r[:5])
        trs.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"

def wrap_html(title: str, body_parts: list[str]) -> str:
    body = "\n".join(body_parts)
    doc = f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><title>{esc(title)}</title></head><body><h1>{esc(title)}</h1>{body}</body></html>"
    vis = re.sub(r"<[^>]+>", "", doc)
    hits = [w for w in BANNED_WORDS if w in vis]
    if hits:
        raise ValueError(f"Banned words in {title}: {hits}")
    return doc

def load_all_inputs() -> tuple[dict, dict, dict]:
    with open("/tmp/pick_master_20261221.json", encoding="utf-8") as f:
        master = json.load(f)
    with open("/tmp/pick_yf_spotlight_20261221.json", encoding="utf-8") as f:
        yf_spot = json.load(f)
    with open("/tmp/pick_feishu_target_map_20261221.json", encoding="utf-8") as f:
        tmap = json.load(f)
    return master, yf_spot, tmap

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s5_report_fmt.py — Read-only markdown formatters & compliance guard for s5_tier3_summary.md."""
from __future__ import annotations

import re
from typing import Any


def fm(v: Any, d: int = 2, suffix: str = "") -> str:
    if v is None or v == "":
        return "无"
    x = float(v)
    if abs(x) >= 1_000_000:
        return f"{x/1_000_000:.2f}Mx" if suffix == "x" else f"{x:,.{d}f}{suffix}"
    if abs(x) >= 10_000 and suffix == "x":
        return f"{x:,.1f}x"
    return f"{x:.{d}f}{suffix}"


def fp(v: Any, d: int = 2) -> str:
    if v is None or v == "":
        return "无"
    x = float(v)
    sgn = "+" if x > 0 else ""
    return f"{sgn}{x:.{d}f}%"


def md_table(headers: list[str], rows: list[list[str]], align_r: set[int] | None = None) -> str:
    align_r = align_r or set()
    sep = [("---:" if i in align_r else "---") for i in range(len(headers))]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def check_summary_compliance(text: str) -> list[str]:
    """Check zh-delivery & anti-metaphor rules outside table divider lines."""
    issues: list[str] = []
    for kw in ("—", "–", "——"):
        if kw in text:
            issues.append(f"forbidden dash: {kw}")
    for ln_no, ln in enumerate(text.splitlines(), 1):
        if re.match(r"^\|\s*[:\-]+\s*(\|\s*[:\-]+\s*)+\|$", ln.strip()):
            continue
        # Disallow bullet '-', hyphenated words/dates like 2025-12-19 or No-Promote
        if re.match(r"^\s*-\s+", ln):
            issues.append(f"L{ln_no} bullet hyphen: {ln[:40]}")
        for m in re.finditer(r"(?<![|\s\d])-(?!\d)", ln):
            issues.append(f"L{ln_no} prose hyphen at {m.start()}: {ln[max(0,m.start()-8):m.end()+8]}")
        for m in re.finditer(r"\d-\d", ln):
            issues.append(f"L{ln_no} digit-hyphen: {ln[max(0,m.start()-6):m.end()+6]}")
    banned = [
        "落盘", "落袋", "冒烟", "全链路", "闭环", "排雷", "暗雷", "体检", "病历本",
        "体温计", "手术刀", "照妖镜", "保险丝", "核按钮", "接飞刀", "墓碑", "压舱石",
        "抓手", "赋能", "底座", "底盘", "承重墙", "本席", "全席", "活口", "暗病",
        "一锅端", "物理隔离", "代码级", "宛如", "堪称", "交叉核对", "核对结果",
        "本次", "这次", "新发现", "迁自", "搬来", "原样保留", "脚本", "重跑",
        "收尾", "审计发现", "漏剔", "待改", "待核", "改前", "交付门", "重算", "研究线",
    ]
    for w in banned:
        if w in text:
            issues.append(f"banned word: {w}")
    return issues

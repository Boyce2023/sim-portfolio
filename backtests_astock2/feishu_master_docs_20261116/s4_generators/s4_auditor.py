# -*- coding: utf-8 -*-
"""S4.0 strict auditor extending v23_auditor with statistical jargon & stale version bans."""
import re
from v23_generators.v23_common import BASE, api
from v23_generators.v23_auditor import (
    audit_payload_v23,
    check_text_v23,
    verify_online_v23,
)

STAT_JARGON_RE = re.compile(
    r"\b(?:DOF|PBO|Spearman|CSCV|MC_p|CUSUM|SPRT|BSS|AUC|DSR|HLZ|LOWO|LOYO|VWAP|Sharpe|MDD|PLR|MTM|VAULT|VAL)\b"
)
MC_SPACE_P_RE = re.compile(r"\bMC\s+p\b")
STALE_S4_WORDS = ["V23.0", "八策略", "八大策略", "第8策略", "第 8 策略", "前七", "前 7"]


def check_text_s4(txt: str, loc: str) -> None:
    check_text_v23(txt, loc)
    m_stat = STAT_JARGON_RE.search(txt) or MC_SPACE_P_RE.search(txt)
    if m_stat:
        raise ValueError(f"[{loc}] 禁用统计缩写 '{m_stat.group(0)}': {txt}")
    for w in STALE_S4_WORDS:
        if w in txt:
            raise ValueError(f"[{loc}] 发现过期版本或策略数量词 '{w}': {txt}")


def audit_payload_s4(data: dict) -> list[tuple[int, int, str]]:
    longs = audit_payload_v23(data, allow_placeholder=False)
    name = data["title"]
    check_text_s4(name, f"{name}-标题")
    for idx, b in enumerate(data["blocks"]):
        els = b.get("text", b.get("bullet", b.get("ordered", {}))).get("elements", [])
        for e in els:
            check_text_s4(e["text_run"]["content"], f"{name}-块{idx+1}")
    for t_title, t_rows in data["tables"]:
        check_text_s4(t_title, f"{name}-表标题")
        for ri, row in enumerate(t_rows):
            for ci, cell in enumerate(row):
                ct = "".join(t for t, _ in cell)
                check_text_s4(ct, f"{name}-{t_title}-R{ri}C{ci}")
    return longs


def verify_online_s4(doc_id: str, doc_name: str, expected_tables: int, expected_imgs: int = 0) -> dict:
    vr = verify_online_v23(doc_id, doc_name, expected_tables, expected_imgs, allow_placeholder=False)
    raw = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/raw_content", method="GET").get("data", {}).get("content", "")
    check_text_s4(raw, f"线上S4复核-{doc_name}")
    return vr

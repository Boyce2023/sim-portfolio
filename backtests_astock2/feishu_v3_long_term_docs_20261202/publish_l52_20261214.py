#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Strict validator and idempotent Feishu Wiki publisher for L5.2 long_hub and 2026-12-14 child pages."""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
import time
from pathlib import Path

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

import v3_doc_builder as vb  # noqa: E402
from gen_l52_docs_20261214 import (  # noqa: E402
    build_long_hub_l52_doc,
    build_sub1_82tracks_wave_elo_doc,
    build_sub2_rd062_064_l53_doc,
)

LONG_ROOT_NODE = "JLvjwVIGCiwjk3kAaSFc70imnre"
LONG_ROOT_OBJ = "O4XsdNflwoNdqXxlSLEcbBuOn0e"

EXTRA_BANNED = [
    "颗粒度", "落盘", "冒烟", "排雷", "体检", "病历本", "体温计", "墓碑", "核按钮",
    "接飞刀", "底座", "底盘", "承重墙", "全链路", "闭环", "抓手", "赋能", "本席", "全席",
    "活口", "暗病", "挤牙膏", "端上桌", "放电影", "物理隔离", "代码级", "宛如", "堪称",
    "死穴", "病根", "门禁", "市盈率", "市净率", "估值", "目标价", "毛利率",
]
FIN_RE = re.compile(r"\b(?:PE|PS|PEG|ROE|ROIC|EPS|FCF|EBITDA)\b")
NOT_X_BUT_Y_RE = re.compile(r"不是[^，。]{1,20}而是")
BASE_BANNED = [w for w in vb.BANNED_WORDS_V31 if w != "Elo"]


def check_text_20261214(txt: str, loc: str) -> None:
    if not txt.strip():
        return
    for pc in vb.BANNED_PUNC_V31:
        if pc in txt:
            raise ValueError(f"[{loc}] 违规标点 '{pc}': {txt}")
    stripped_neg = re.sub(r"(?<![A-Za-z0-9])-\d+(?:\.\d+)?", "", txt)
    if "-" in stripped_neg:
        raise ValueError(f"[{loc}] 非负号连字符 '-': {txt}")
    m_old = vb.OLD_PCT_WORDING_RE.search(txt)
    if m_old:
        raise ValueError(f"[{loc}] 旧版百分比 '{m_old.group(0)}': {txt}")
    if "be" + "ta" in txt.lower():
        raise ValueError(f"[{loc}] 禁词 Beta: {txt}")
    for w in BASE_BANNED + EXTRA_BANNED:
        if re.fullmatch(r"[A-Za-z0-9_]+", w):
            if re.search(rf"\b{re.escape(w)}\b", txt):
                raise ValueError(f"[{loc}] 禁词 '{w}': {txt}")
        elif w in txt:
            raise ValueError(f"[{loc}] 禁词 '{w}': {txt}")
    if FIN_RE.search(txt):
        raise ValueError(f"[{loc}] 财务估值词: {txt}")
    if NOT_X_BUT_Y_RE.search(txt):
        raise ValueError(f"[{loc}] 二分句式不是X而是Y: {txt}")
    if vb.XF_RE.search(txt) or re.search(r"\bIS\b", txt):
        raise ValueError(f"[{loc}] 代码缩写或IS: {txt}")
    for eng, req in vb.GLOSSARY_PAIRS:
        tmp = txt.replace(req, "")
        if re.search(rf"\b{eng}\b", tmp):
            raise ValueError(f"[{loc}] '{eng}' 未配 '{req}': {txt}")
    if any(ch in vb.TRAD_CHARS for ch in txt) or vb.EMOJI_RE.search(txt):
        raise ValueError(f"[{loc}] 繁体或Emoji: {txt}")


def audit_doc_20261214(data: dict) -> None:
    name, blocks, tables = data["title"], data["blocks"], data.get("tables") or []
    check_text_20261214(name, f"{name}-标题")
    if data.get("doc_id") in vb.PROTECTED_DOCS:
        raise RuntimeError(f"受保护文档阻断: {name}")
    blank_streak = max_streak = 0
    for blk in blocks:
        if blk["block_type"] == 2:
            t = "".join(e["text_run"]["content"] for e in blk["text"]["elements"]).strip()
            blank_streak = blank_streak + 1 if t == "" else 0
            max_streak = max(max_streak, blank_streak)
        else:
            blank_streak = 0
    if max_streak < 3:
        raise ValueError(f"[{name}] 缺少末尾3空行")

    y_total, sec_cnt, lens, total_chars = 0, 1, [], 0
    for idx, blk in enumerate(blocks):
        bt = blk["block_type"]
        if bt in range(3, 12) or bt == 19:
            raise ValueError(f"[{name}] 禁 Heading/Callout: {bt}")
        els = blk.get("text", blk.get("bullet", blk.get("ordered", {}))).get("elements", [])
        if not els:
            continue
        if len(els) == 1 and els[0]["text_run"].get("text_element_style", {}).get("underline"):
            sec_cnt += 1
        y_cnt, full_txt = 0, ""
        for e in els:
            tr = e["text_run"]
            c, st = tr["content"], tr.get("text_element_style", {})
            if st.get("bold") and not st.get("underline") and c.rstrip().endswith(("：", ":")):
                raise ValueError(f"[{name}-块{idx+1}] 禁止粗体冒号起手: {c}")
            if st.get("background_color") == 3:
                y_cnt += 1
                y_total += 1
            full_txt += c
        check_text_20261214(full_txt, f"{name}-块{idx+1}")
        total_chars += len(full_txt)
        if y_cnt > 1:
            raise ValueError(f"[{name}-块{idx+1}] 单段多处黄底")
        for sent in re.split(r"[。；]", full_txt):
            s = sent.strip()
            if s:
                lens.append(len(s))
                if len(s) > 40:
                    raise ValueError(f"[{name}-块{idx+1}] 超40字({len(s)}): {s}")

    if y_total != sec_cnt:
        raise ValueError(f"[{name}] 黄底高亮数({y_total})应等于段组数({sec_cnt})")
    for tt, rows in tables:
        check_text_20261214(tt, f"{name}-表标题")
        total_chars += len(tt)
        if max(len(r) for r in rows) >= 5:
            raise ValueError(f"[{name}] 表列数超4: {tt}")
        for ri, row in enumerate(rows):
            for ci, cell in enumerate(row):
                ct = "".join(t for t, _ in cell)
                total_chars += len(ct)
                check_text_20261214(ct, f"{name}-{tt}-R{ri}C{ci}")
                if len(ct) > 32:
                    raise ValueError(f"[{name}] 单元格超32字({len(ct)}): {ct}")
    if total_chars < int(data.get("min_chars", 700)):
        raise ValueError(f"[{name}] 字数不足: {total_chars}")
    print(f"[Audit PASS] {name} | 块={len(blocks)} | 表={len(tables)} | 字={total_chars} | 最长句={max(lens)}字 | 黄底={y_total}")


def verify_online_20261214(doc_id: str, doc_name: str, expected_tables: int, min_chars: int = 700) -> dict:
    vb._ensure_feishu()
    items = vb.api(f"{vb.BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children?page_size=500", method="GET")["data"].get("items") or []
    if any(b.get("block_type") in range(3, 12) or b.get("block_type") == 19 for b in items):
        raise ValueError(f"[{doc_name}] 违规 Heading/Callout")
    if any(b.get("block_type") in (27, 31) for b in items[:6]):
        raise ValueError(f"[{doc_name}] 前6块含表或图")
    empties = [
        i for i, b in enumerate(items)
        if b.get("block_type") == 2 and "".join(e.get("text_run", {}).get("content", "") for e in b.get("text", {}).get("elements", [])).strip() == ""
    ]
    if not any(empties[i + 1] == empties[i] + 1 and empties[i + 2] == empties[i] + 2 for i in range(len(empties) - 2)):
        raise ValueError(f"[{doc_name}] 缺少连续3空行")
    tbls = [b for b in items if b.get("block_type") == 31]
    if len(tbls) < expected_tables:
        raise ValueError(f"[{doc_name}] 表格数不符: {len(tbls)}/{expected_tables}")
    raw = vb.get_doc_raw_content(doc_id)
    if len(raw) < min_chars:
        raise ValueError(f"[{doc_name}] 回读过短: {len(raw)} < {min_chars}")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    body = "\n".join(lines[1:]) if len(lines) > 1 else raw
    check_text_20261214(body, f"在线回读-{doc_name}")
    return {"doc_name": doc_name, "doc_id": doc_id, "blocks_count": len(items), "tables_count": len(tbls), "images_count": 0, "raw_chars": len(raw)}


def update_manifests(published: list[dict], now_slash: str, now_dash: str) -> None:
    v3_m = json.loads(vb.MANIFEST_PATH.read_text(encoding="utf-8")) if vb.MANIFEST_PATH.exists() else {"space_id": vb.SPACE_ID, "nodes": {}, "results": []}
    for r in published:
        mkey = "root_index" if r["key"] == "long_hub" else r["key"]
        v3_m.setdefault("nodes", {})[mkey] = {
            "title": r["doc_name"], "node_token": r["node_token"], "obj_token": r["doc_id"],
            "parent_node_token": None if mkey == "root_index" else LONG_ROOT_NODE,
            "url": r["wiki_url"], "updated_at": now_slash,
        }
    by_k = {x.get("key"): x for x in (v3_m.get("results") or []) if isinstance(x, dict) and x.get("key")}
    for r in published:
        rk = "root_index" if r["key"] == "long_hub" else r["key"]
        rec = dict(r)
        rec["key"] = rk
        rec["parent_key"] = None if rk == "root_index" else "root_index"
        by_k[rk] = rec
    v3_m["results"] = list(by_k.values())
    v3_m["last_published_at"] = now_slash
    vb.MANIFEST_PATH.write_text(json.dumps(v3_m, ensure_ascii=False, indent=2), encoding="utf-8")

    sm = json.loads(vb.SHORT_MANIFEST_PATH.read_text(encoding="utf-8"))
    for r in published:
        if r["key"] == "long_hub":
            sm.setdefault("nodes", {})["long_hub"] = {
                "title": r["doc_name"], "node_token": r["node_token"], "obj_token": r["doc_id"],
                "url": r["wiki_url"], "updated_at": now_dash,
            }
        else:
            sm.setdefault("nodes", {})[r["key"]] = {
                "title": r["doc_name"], "node_token": r["node_token"], "obj_token": r["doc_id"],
                "parent_node_token": LONG_ROOT_NODE, "url": r["wiki_url"], "updated_at": now_dash,
            }
    vb.SHORT_MANIFEST_PATH.write_text(json.dumps(sm, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    docs = [build_long_hub_l52_doc(), build_sub1_82tracks_wave_elo_doc(), build_sub2_rd062_064_l53_doc()]
    for d in docs:
        audit_doc_20261214(d)
    if args.dry_run:
        print(f"[Dry-Run PASS] 全部 {len(docs)} 篇文档校验通过！")
        return

    v3_m = json.loads(vb.MANIFEST_PATH.read_text(encoding="utf-8")) if vb.MANIFEST_PATH.exists() else {}
    published = []
    with open(vb.LOCK_PATH, "w", encoding="utf-8") as lfd:
        fcntl.flock(lfd, fcntl.LOCK_EX)
        try:
            for d in docs:
                key, title = d["key"], d["title"]
                if key == "long_hub":
                    doc_id, node_tok = LONG_ROOT_OBJ, LONG_ROOT_NODE
                else:
                    leg = (v3_m.get("nodes") or {}).get(key, {}).get("node_token")
                    doc_id, node_tok = vb.resolve_or_reuse_child_node(LONG_ROOT_NODE, title, legacy_node_token=leg)
                if doc_id in vb.PROTECTED_DOCS:
                    raise RuntimeError(f"受保护文档阻断: {title} ({doc_id})")
                _, fail = vb.write_document_payload(doc_id, d["blocks"], d.get("tables") or [], None)
                if fail > 0:
                    raise RuntimeError(f"[{title}] 写入失败 {fail} 块")
                time.sleep(1.0)
                v = verify_online_20261214(doc_id, title, len(d.get("tables") or []), min_chars=int(d.get("min_chars", 700)))
                v.update({"key": key, "node_token": node_tok, "wiki_url": f"https://my.feishu.cn/wiki/{node_tok}"})
                published.append(v)
            update_manifests(published, time.strftime("%Y/%m/%d %H:%M:%S"), time.strftime("%Y-%m-%d %H:%M:%S"))
        finally:
            fcntl.flock(lfd, fcntl.LOCK_UN)

    for r in published:
        print(f"PUBLISHED | {r['key']} | {r['doc_name']} | {r['wiki_url']} | chars={r['raw_chars']} | tbl={r['tables_count']}")


if __name__ == "__main__":
    main()

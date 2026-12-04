#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Dry-run validator and idempotent Feishu Wiki publisher for L-series manuals & L4/L4.1 reports."""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from gen_l_series_manuals import build_atomic_rebuild_manual_doc, build_playbook_l_series_v30_doc
from gen_l_series_reports import build_valid_7_l4_unified_doc, build_valid_8_l41_noign_doc
from v3_doc_builder import (
    LOCK_PATH,
    MANIFEST_PATH,
    PROTECTED_DOCS,
    SPACE_ID,
    audit_doc_strict_v31,
    resolve_or_reuse_child_node,
    verify_document_online,
    write_document_payload,
)

LONG_ROOT_NODE = "JLvjwVIGCiwjk3kAaSFc70imnre"
VALID_HUB_NODE = "RiujwHEazivQIkk7xllcJM1Znvc"
PARENT_KEY_MAP = {LONG_ROOT_NODE: "root_index", VALID_HUB_NODE: "valid_hub"}
LEGACY_TITLES = {
    "playbook_v31": (
        "A股长线策略新策略研发总开发书（V3.2 实战定版）",
        "A股长线策略新策略研发总开发书（V3.1 实战定版）",
        "A股长线策略开发手册（L 系列 V3.0）",
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Publish L-series manuals and L4/L4.1 reports to Feishu Wiki.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    specs = [
        ("atomic_rebuild_manual", LONG_ROOT_NODE, build_atomic_rebuild_manual_doc),
        ("playbook_v31", LONG_ROOT_NODE, build_playbook_l_series_v30_doc),
        ("valid_7_l4_unified_20261204", VALID_HUB_NODE, build_valid_7_l4_unified_doc),
        ("valid_8_l41_noign_20261204", VALID_HUB_NODE, build_valid_8_l41_noign_doc),
    ]
    docs, err = {}, False
    for key, ptok, fn in specs:
        d = fn()
        docs[key] = (ptok, d)
        try:
            longs = audit_doc_strict_v31(d)
            if longs:
                err = True
        except Exception as exc:
            print(f"[Audit ERR] {key}: {exc}")
            err = True
    if err:
        raise ValueError("存在超40字长句或格式/违禁词错误，拒绝发布！")
    if args.dry_run:
        print(f"\n[Dry-Run PASS] 全部 {len(docs)} 篇文档严格校验通过！")
        return

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {"space_id": SPACE_ID, "nodes": {}, "results": []}
    now_ts = time.strftime("%Y/%m/%d %H:%M:%S")
    published = []
    with open(LOCK_PATH, "w", encoding="utf-8") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            for key, ptok, _ in specs:
                _, d = docs[key]
                title = d["title"]
                leg_tok = (manifest.get("nodes") or {}).get(key, {}).get("node_token")
                if key == "playbook_v31" and not leg_tok:
                    leg_tok = "HyJXwFDp7iUibQkNeW8cWoyznaf"
                doc_id, node_tok = resolve_or_reuse_child_node(ptok, title, legacy_node_token=leg_tok, legacy_titles=LEGACY_TITLES.get(key, ()))
                if doc_id in PROTECTED_DOCS:
                    raise RuntimeError(f"受保护文档阻断: {title} ({doc_id})")
                _, fail = write_document_payload(doc_id, d["blocks"], d.get("tables") or [], d.get("img_path"))
                if fail > 0:
                    raise RuntimeError(f"[{title}] 写入失败 {fail} 块")
                time.sleep(1.0)
                v = verify_document_online(doc_id, title, len(d.get("tables") or []), bool(d.get("img_path")), allow_shell=bool(d.get("allow_shell", False)), min_chars=min(400, int(d.get("min_chars", 600)) - 100))
                wiki_url = f"https://my.feishu.cn/wiki/{node_tok}"
                v.update({"node_token": node_tok, "wiki_url": wiki_url, "key": key, "parent_key": PARENT_KEY_MAP[ptok]})
                published.append(v)
                manifest.setdefault("nodes", {})[key] = {"title": title, "node_token": node_tok, "obj_token": doc_id, "parent_node_token": ptok, "url": wiki_url, "updated_at": now_ts}
            by_key = {r.get("key"): r for r in (manifest.get("results") or []) if isinstance(r, dict) and r.get("key")}
            for r in published:
                by_key[r["key"]] = r
            manifest["results"] = list(by_key.values())
            manifest["last_published_at"] = now_ts
            MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)

    print("\n=== L-SERIES FEISHU WIKI PUBLISH DONE ===")
    for r in published:
        print(f"[{r['key']}] {r['doc_name']} | node={r['node_token']} | {r['wiki_url']} | doc_id={r['doc_id']} | chars={r['raw_chars']}")


if __name__ == "__main__":
    main()

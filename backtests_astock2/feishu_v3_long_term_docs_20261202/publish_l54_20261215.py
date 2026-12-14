#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Idempotent Feishu Wiki publisher for L5.4 live long_hub and L5.4 live manual + RD068 verdict child page."""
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

import v3_doc_builder as vb  # noqa: E402
from gen_l54_docs_20261215 import (  # noqa: E402
    build_long_hub_l54_doc,
    build_sub4_l54_rd068_doc,
)
from publish_l52_20261214 import (  # noqa: E402
    LONG_ROOT_NODE,
    LONG_ROOT_OBJ,
    audit_doc_20261214,
    update_manifests,
    verify_online_20261214,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sub4 = build_sub4_l54_rd068_doc()
    hub_preview = build_long_hub_l54_doc("https://my.feishu.cn/wiki/PREVIEW_TOKEN")
    for d in (sub4, hub_preview):
        audit_doc_20261214(d)
    if args.dry_run:
        print("[Dry-Run PASS] L5.4 主枢纽与 L5.4 实盘手册子页全部校验通过！")
        return

    v3_m = json.loads(vb.MANIFEST_PATH.read_text(encoding="utf-8")) if vb.MANIFEST_PATH.exists() else {}
    published = []
    with open(vb.LOCK_PATH, "w", encoding="utf-8") as lfd:
        fcntl.flock(lfd, fcntl.LOCK_EX)
        try:
            leg = (v3_m.get("nodes") or {}).get(sub4["key"], {}).get("node_token")
            sub4_doc_id, sub4_node_tok = vb.resolve_or_reuse_child_node(LONG_ROOT_NODE, sub4["title"], legacy_node_token=leg)
            if sub4_doc_id in vb.PROTECTED_DOCS:
                raise RuntimeError(f"受保护文档阻断: {sub4['title']} ({sub4_doc_id})")
            _, fail = vb.write_document_payload(sub4_doc_id, sub4["blocks"], sub4.get("tables") or [], None)
            if fail > 0:
                raise RuntimeError(f"[{sub4['title']}] 写入失败 {fail} 块")
            time.sleep(1.0)
            v_sub4 = verify_online_20261214(
                sub4_doc_id, sub4["title"], len(sub4.get("tables") or []), min_chars=int(sub4.get("min_chars", 700))
            )
            sub4_url = f"https://my.feishu.cn/wiki/{sub4_node_tok}"
            v_sub4.update({"key": sub4["key"], "node_token": sub4_node_tok, "wiki_url": sub4_url})

            hub = build_long_hub_l54_doc(sub4_url)
            audit_doc_20261214(hub)
            if LONG_ROOT_OBJ in vb.PROTECTED_DOCS:
                raise RuntimeError(f"受保护文档阻断: {hub['title']} ({LONG_ROOT_OBJ})")
            _, fail_hub = vb.write_document_payload(LONG_ROOT_OBJ, hub["blocks"], hub.get("tables") or [], None)
            if fail_hub > 0:
                raise RuntimeError(f"[{hub['title']}] 写入失败 {fail_hub} 块")
            time.sleep(1.0)
            v_hub = verify_online_20261214(
                LONG_ROOT_OBJ, hub["title"], len(hub.get("tables") or []), min_chars=int(hub.get("min_chars", 700))
            )
            v_hub.update(
                {"key": hub["key"], "node_token": LONG_ROOT_NODE, "wiki_url": f"https://my.feishu.cn/wiki/{LONG_ROOT_NODE}"}
            )

            published = [v_hub, v_sub4]
            update_manifests(published, time.strftime("%Y/%m/%d %H:%M:%S"), time.strftime("%Y-%m-%d %H:%M:%S"))
        finally:
            fcntl.flock(lfd, fcntl.LOCK_UN)

    for r in published:
        print(
            f"PUBLISHED | {r['key']} | {r['doc_name']} | {r['wiki_url']} | "
            f"blocks={r['blocks_count']} | tbl={r['tables_count']} | chars={r['raw_chars']}"
        )


if __name__ == "__main__":
    main()

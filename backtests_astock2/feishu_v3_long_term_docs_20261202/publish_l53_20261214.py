#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Idempotent Feishu Wiki publisher for L5.3 live long_hub and 2026/12/14 RD065-067 verdict page."""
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
from gen_l53_docs_20261214 import (  # noqa: E402
    build_long_hub_l53_doc,
    build_sub3_l53_l60_rd065_067_doc,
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

    sub3 = build_sub3_l53_l60_rd065_067_doc()
    hub_preview = build_long_hub_l53_doc("https://my.feishu.cn/wiki/PREVIEW_TOKEN")
    for d in (sub3, hub_preview):
        audit_doc_20261214(d)
    if args.dry_run:
        print("[Dry-Run PASS] L5.3 主枢纽与 RD065-067 终审子页全部校验通过！")
        return

    v3_m = json.loads(vb.MANIFEST_PATH.read_text(encoding="utf-8")) if vb.MANIFEST_PATH.exists() else {}
    published = []
    with open(vb.LOCK_PATH, "w", encoding="utf-8") as lfd:
        fcntl.flock(lfd, fcntl.LOCK_EX)
        try:
            leg = (v3_m.get("nodes") or {}).get(sub3["key"], {}).get("node_token")
            sub3_doc_id, sub3_node_tok = vb.resolve_or_reuse_child_node(LONG_ROOT_NODE, sub3["title"], legacy_node_token=leg)
            if sub3_doc_id in vb.PROTECTED_DOCS:
                raise RuntimeError(f"受保护文档阻断: {sub3['title']} ({sub3_doc_id})")
            _, fail = vb.write_document_payload(sub3_doc_id, sub3["blocks"], sub3.get("tables") or [], None)
            if fail > 0:
                raise RuntimeError(f"[{sub3['title']}] 写入失败 {fail} 块")
            time.sleep(1.0)
            v_sub3 = verify_online_20261214(sub3_doc_id, sub3["title"], len(sub3.get("tables") or []), min_chars=int(sub3.get("min_chars", 700)))
            sub3_url = f"https://my.feishu.cn/wiki/{sub3_node_tok}"
            v_sub3.update({"key": sub3["key"], "node_token": sub3_node_tok, "wiki_url": sub3_url})

            hub = build_long_hub_l53_doc(sub3_url)
            audit_doc_20261214(hub)
            if LONG_ROOT_OBJ in vb.PROTECTED_DOCS:
                raise RuntimeError(f"受保护文档阻断: {hub['title']} ({LONG_ROOT_OBJ})")
            _, fail_hub = vb.write_document_payload(LONG_ROOT_OBJ, hub["blocks"], hub.get("tables") or [], None)
            if fail_hub > 0:
                raise RuntimeError(f"[{hub['title']}] 写入失败 {fail_hub} 块")
            time.sleep(1.0)
            v_hub = verify_online_20261214(LONG_ROOT_OBJ, hub["title"], len(hub.get("tables") or []), min_chars=int(hub.get("min_chars", 700)))
            v_hub.update({"key": hub["key"], "node_token": LONG_ROOT_NODE, "wiki_url": f"https://my.feishu.cn/wiki/{LONG_ROOT_NODE}"})

            published = [v_hub, v_sub3]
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

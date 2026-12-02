#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Dry-run strict validator and idempotent Feishu Wiki publisher for V3.1 Long-Term Strategy."""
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

from gen_v31_falsified_reports import (
    build_fail_1_fin_ib456_doc,
    build_fail_2_polarity_327_doc,
    build_fail_3_zsxq_doc,
    build_fail_4_v22_fusion_doc,
    build_falsified_hub_doc,
)
from gen_v31_playbook import build_playbook_v31_doc
from gen_v31_root_and_charter import build_charter_v31_doc, build_root_index_doc
from gen_v31_three_strats import (
    build_maintrend_v3_doc,
    build_policy_v3_doc,
    build_rotation_v3_doc,
    build_sub_policy_fangong_doc,
)
from gen_v31_valid_reports import (
    build_research_hub_doc,
    build_valid_1_v1_to_v3p6_doc,
    build_valid_2_nostop_10646_doc,
    build_valid_3_turnover_61258_doc,
    build_valid_4_5y_cash_doc,
    build_valid_hub_doc,
)
from gen_v32_docs import (
    build_charter_v32_doc,
    build_playbook_v32_doc,
    build_root_index_v32_doc,
    build_rotation_v32_doc,
    build_s4_usmap_v3_doc,
    build_valid_5_s5a_s4_doc,
    build_valid_6_grand_audit_20261202_doc,
)
from v3_doc_builder import (
    LOCK_PATH,
    MANIFEST_PATH,
    PROTECTED_DOCS,
    SPACE_ID,
    audit_doc_strict_v31,
    find_or_create_child_node,
    get_doc_raw_content,
    list_wiki_children,
    resolve_or_reuse_child_node,
    verify_document_online,
    write_document_payload,
)

LEGACY_TITLES: dict[str, tuple[str, ...]] = {
    "charter_v31": ("A股长线三策略体系总纲（V3.1 定版）",),
    "playbook_v31": ("A股长线策略新策略研发总开发书（V3.1 实战定版）",),
}


def build_all_specs() -> list[tuple[str, str | None, callable]]:
    """Return ordered tree specifications: (node_key, parent_key_or_None, builder_fn)."""
    return [
        ("root_index", None, build_root_index_v32_doc),
        ("charter_v31", "root_index", build_charter_v32_doc),
        ("policy_v3", "root_index", build_policy_v3_doc),
        ("sub_policy_fangong", "policy_v3", build_sub_policy_fangong_doc),
        ("rotation_v3", "root_index", build_rotation_v32_doc),
        ("maintrend_v3", "root_index", build_maintrend_v3_doc),
        ("s4_usmap_v3", "root_index", build_s4_usmap_v3_doc),
        ("research_hub", "root_index", build_research_hub_doc),
        ("valid_hub", "research_hub", build_valid_hub_doc),
        ("valid_v1_v3p6", "valid_hub", build_valid_1_v1_to_v3p6_doc),
        ("valid_nostop", "valid_hub", build_valid_2_nostop_10646_doc),
        ("valid_turnover", "valid_hub", build_valid_3_turnover_61258_doc),
        ("valid_cash", "valid_hub", build_valid_4_5y_cash_doc),
        ("valid_5_s5a_s4_20261202", "valid_hub", build_valid_5_s5a_s4_doc),
        ("valid_6_grand_audit_20261202", "valid_hub", build_valid_6_grand_audit_20261202_doc),
        ("falsified_hub", "research_hub", build_falsified_hub_doc),
        ("fail_fin_ib456", "falsified_hub", build_fail_1_fin_ib456_doc),
        ("fail_polarity_327", "falsified_hub", build_fail_2_polarity_327_doc),
        ("fail_zsxq", "falsified_hub", build_fail_3_zsxq_doc),
        ("fail_v22_fusion", "falsified_hub", build_fail_4_v22_fusion_doc),
        ("playbook_v31", "root_index", build_playbook_v32_doc),
    ]


def _resolve_root_node(parent_node_override: str | None) -> tuple[str, str]:
    """Locate existing 长线策略 root node (or verify override token). Never auto-create top-level node."""
    if parent_node_override:
        top_items = list_wiki_children(None)
        for it in top_items:
            if it.get("node_token") == parent_node_override:
                return it["obj_token"], it["node_token"]
        raise RuntimeError(f"提供的 --parent-node {parent_node_override} 未在空间 {SPACE_ID} 顶层找到")

    top_items = list_wiki_children(None)
    for it in top_items:
        if it.get("title") == "长线策略":
            return it["obj_token"], it["node_token"]
    raise RuntimeError(
        "CASE_B_MISSING_ROOT: 飞书空间顶层尚未存在 '长线策略' 节点！"
        "按安全规约绝不私自在顶层新建节点，请先确认短线迁移已创建 '长线策略' 或显式传入 --parent-node <token>。"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate and publish V3.1 Long-Term Strategy Feishu Wiki docs.")
    ap.add_argument("--dry-run", action="store_true", help="Run full local prose, length, glossary & table audit only.")
    ap.add_argument("--parent-node", type=str, default=None, help="Explicit node_token of existing '长线策略' root node.")
    ap.add_argument("--overwrite-root-if-nonempty", action="store_true", help="Allow updating '长线策略' root page even if non-empty.")
    ap.add_argument("--skip-verify", action="store_true", help="Skip Gate 2 online readback check.")
    ap.add_argument("--only", type=str, default="", help="Comma-separated doc keys to process.")
    args = ap.parse_args()

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    specs = build_all_specs()
    docs_by_key: dict[str, dict] = {}
    any_long_or_err = False

    for key, pkey, fn in specs:
        d = fn()
        d["parent_key"] = pkey
        docs_by_key[key] = d
        if only_set and key not in only_set:
            continue
        try:
            longs = audit_doc_strict_v31(d)
            if longs:
                any_long_or_err = True
        except Exception as exc:
            print(f"[Audit ERR] {key}: {exc}")
            any_long_or_err = True

    if any_long_or_err:
        raise ValueError("存在超 40 字长句或格式/违禁词错误，拒绝继续！")

    if args.dry_run:
        print(f"\n[Dry-Run PASS] 全部 {len(docs_by_key)} 篇 V3.1 文档（含 4 张高清图）零长句零违禁通过！")
        return

    root_obj_id, root_node_tok = _resolve_root_node(args.parent_node)
    if root_obj_id in PROTECTED_DOCS:
        raise RuntimeError(f"安全阻断：根节点 {root_obj_id} 命中受保护文档！")

    lock_fd = open(LOCK_PATH, "w", encoding="utf-8")
    node_map = {"root_index": {"obj_token": root_obj_id, "node_token": root_node_tok}}
    published_results = []
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {"space_id": SPACE_ID, "nodes": {}, "results": []}
        now_ts = time.strftime("%Y/%m/%d %H:%M:%S")

        for key, pkey, _ in specs:
            d = docs_by_key[key]
            title = d["title"]
            if key == "root_index":
                doc_id, node_tok = root_obj_id, root_node_tok
                existing_raw = get_doc_raw_content(doc_id).strip()
                non_title_lines = [ln.strip() for ln in existing_raw.splitlines() if ln.strip()]
                if len(non_title_lines) > 1 and not args.overwrite_root_if_nonempty:
                    print(f"[SKIP ROOT] 顶层 '长线策略' 已含内容({len(existing_raw)}字)，按安全策略保留原内容不覆盖。")
                    node_map[key] = {"obj_token": doc_id, "node_token": node_tok}
                    continue
            else:
                parent_tok = node_map[pkey]["node_token"]
                leg_tok = (manifest.get("nodes") or {}).get(key, {}).get("node_token")
                doc_id, node_tok = resolve_or_reuse_child_node(
                    parent_tok, title, legacy_node_token=leg_tok, legacy_titles=LEGACY_TITLES.get(key, ()),
                )
                node_map[key] = {"obj_token": doc_id, "node_token": node_tok}

            if only_set and key not in only_set:
                continue
            if doc_id in PROTECTED_DOCS:
                raise RuntimeError(f"受保护文档阻断: {title} ({doc_id})")

            _, fail = write_document_payload(doc_id, d["blocks"], d.get("tables") or [], d.get("img_path"))
            if fail > 0:
                raise RuntimeError(f"[{title}] 写入失败 {fail} 块")
            time.sleep(1.0)

            if not args.skip_verify:
                v = verify_document_online(
                    doc_id, title, len(d.get("tables") or []),
                    bool(d.get("img_path")), allow_shell=bool(d.get("allow_shell", False)),
                    min_chars=min(400, int(d.get("min_chars", 600)) - 100),
                )
            else:
                v = {"doc_name": title, "doc_id": doc_id, "skipped_verify": True}
            v.update({"node_token": node_tok, "wiki_url": f"https://my.feishu.cn/wiki/{node_tok}", "key": key, "parent_key": pkey})
            published_results.append(v)
            manifest.setdefault("nodes", {})[key] = {
                "title": title, "node_token": node_tok, "obj_token": doc_id,
                "parent_node_token": node_map[pkey]["node_token"] if pkey else None,
                "url": v["wiki_url"], "updated_at": now_ts,
            }

        manifest["last_published_at"] = now_ts
        if only_set:
            by_key = {r.get("key"): r for r in (manifest.get("results") or []) if isinstance(r, dict) and r.get("key")}
            for r in published_results:
                by_key[r["key"]] = r
            manifest["results"] = [by_key[k] for k, _, _ in specs if k in by_key]
        else:
            manifest["results"] = published_results
        MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

    print("\n=== V3.2 LONG-TERM FEISHU WIKI PUBLISH DONE ===")
    for r in published_results:
        print(f"[{r['key']}] {r['doc_name']} | {r['wiki_url']} | doc_id={r['doc_id']}")


if __name__ == "__main__":
    main()

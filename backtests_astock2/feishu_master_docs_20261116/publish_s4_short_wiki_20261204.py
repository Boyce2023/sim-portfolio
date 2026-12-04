#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""A股短线策略 S4.0 封盘版飞书知识库全量同步与在线回读验真主控程序"""
import argparse, fcntl, json, os, sys, time

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

from v23_generators.v23_common import (
    LOCK_PATH, MANIFEST_PATH, get_node_info, ls_children,
    snapshot_protected_hashes, update_wiki_title, write_doc_full,
)
from s4_generators.s4_auditor import audit_payload_s4, verify_online_s4
from s4_generators.gen_s4_hub import build_short_hub_s4
from s4_generators.gen_s4_charter import build_charter_s4
from s4_generators.gen_s4_3to4 import build_3to4_s4
from s4_generators.gen_s4_2to3 import build_2to3_s4
from s4_generators.gen_s4_20cm import build_20cm_s4
from s4_generators.gen_s4_dual_core import build_dual_core_s4
from s4_generators.gen_s4_pry import build_pry_s4
from s4_generators.gen_s4_playbook import build_playbook_s4
from s4_generators.gen_s4_1to2 import build_1to2_s4
from s4_generators.gen_s4_4to5 import build_4to5_s4
from s4_generators.gen_s4_high import build_high_s4
from s4_generators.gen_s4_fangong import build_fangong_s4

SHORT_HUB_NODE = "OPWdwLP8tiASR0kiw3RcHJ6enYd"
LONG_HUB_NODE = "JLvjwVIGCiwjk3kAaSFc70imnre"
KEEP_AT_ROOT = "EGWiwQ5eginyC4kendhcyy0enaf"
POLICY_NODE = "YSDKwKuQciRq0ekDVw9c5LnRnDe"
VALID_HUB_NODE = "OPKUwAqCDibLfRkRE87cd2aCnVc"

SPECS = [
    ("short_hub", build_short_hub_s4),
    ("charter", build_charter_s4),
    ("3to4", build_3to4_s4),
    ("2to3", build_2to3_s4),
    ("20cm", build_20cm_s4),
    ("five_board", build_dual_core_s4),
    ("pry", build_pry_s4),
    ("playbook_short", build_playbook_s4),
    ("1to2", build_1to2_s4),
    ("4to5", build_4to5_s4),
    ("high", build_high_s4),
    ("fangong", build_fangong_s4),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    payloads, long_cnt, err_cnt = [], 0, 0
    for key, fn in SPECS:
        if only and key not in only:
            continue
        p = fn()
        p["key"] = key
        try:
            long_cnt += len(audit_payload_s4(p))
        except Exception as e:
            print(f"[AUDIT ERROR] {key}: {e}")
            err_cnt += 1
        payloads.append(p)
    if err_cnt > 0 or long_cnt > 0:
        raise ValueError(f"预检未通过: errors={err_cnt}, >40字长句={long_cnt}")
    if args.dry_run:
        print(f"\n[DRY-RUN S4.0 PASS] 全部 {len(payloads)} 篇文档 0 违禁 0 统计黑话 0 长句通过！")
        return

    with open(LOCK_PATH, "w") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            snap_before = snapshot_protected_hashes()
            long_info_before = get_node_info(LONG_HUB_NODE)
            mf = json.load(open(MANIFEST_PATH, "r", encoding="utf-8")) if os.path.exists(MANIFEST_PATH) else {"nodes": {}}
            now_ts, results = time.strftime("%Y-%m-%d %H:%M:%S"), []
            for p in payloads:
                k, did, ntk = p["key"], p["doc_id"], p["node_token"]
                if k != "short_hub":
                    assert get_node_info(ntk).get("parent_node_token") == SHORT_HUB_NODE, f"越界节点 {k}"
                update_wiki_title(ntk, p["title"])
                _, fail = write_doc_full(did, p["blocks"], p["tables"], p.get("img_paths"))
                if fail > 0:
                    raise RuntimeError(f"写入失败 [{p['title']}]: fail={fail}")
                time.sleep(0.8)
                vr = verify_online_s4(did, p["title"], len(p["tables"]), len(p.get("img_paths") or []))
                live_title = get_node_info(ntk).get("title")
                if live_title != p["title"]:
                    raise RuntimeError(f"标题未生效 [{k}]: live={live_title!r} != {p['title']!r}")
                url = f"https://my.feishu.cn/wiki/{ntk}"
                vr.update({"node_token": ntk, "url": url, "key": k, "live_title": live_title})
                results.append(vr)
                mf.setdefault("nodes", {})[k] = {"title": p["title"], "node_token": ntk, "obj_token": did, "url": url, "updated_at": now_ts}
                if k == "20cm" and "20cm_deepopen" in mf.get("nodes", {}):
                    mf["nodes"]["20cm_deepopen"].update({"title": p["title"], "updated_at": now_ts})

            snap_after = snapshot_protected_hashes()
            diffs = [d for d in snap_before if snap_before[d] != snap_after.get(d)]
            if diffs:
                raise RuntimeError(f"CRITICAL: 受保护文档发生变动: {diffs}")
            if get_node_info(LONG_HUB_NODE).get("title") != long_info_before.get("title"):
                raise RuntimeError("CRITICAL: 长线策略节点发生变动!")
            if get_node_info(KEEP_AT_ROOT).get("parent_node_token") or get_node_info(POLICY_NODE).get("parent_node_token") != VALID_HUB_NODE:
                raise RuntimeError("CRITICAL: 根节点或政策节点位置偏移!")
            print(f"[PROTECTED GUARD PASS] {len(snap_before)} 份受保护文档 0 变动，长线策略/简单的讨论/政策原封未动！")

            mf["s4_published_at"], mf["s4_results"] = now_ts, results
            with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
                json.dump(mf, f, ensure_ascii=False, indent=2)
            print("\n=== SHORT_HUB CHILDREN ===")
            for it in ls_children(SHORT_HUB_NODE):
                print(f"  [{it['node_token']}] {it['title']}")
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
A股短线八策略 V23.0 飞书 Wiki 目录重组、全量发布与自动化回读验真主控程序
Usage:
  python3.13 publish_v23_short_wiki_20261202.py --dry-run
  python3.13 publish_v23_short_wiki_20261202.py
"""
import argparse
import fcntl
import json
import os
import sys
import time

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

from v23_generators.v23_common import (
    LOCK_PATH,
    MANIFEST_PATH,
    SPACE_ID,
    find_or_create_node,
    get_node_info,
    ls_children,
    move_wiki_node,
    snapshot_protected_hashes,
    update_wiki_title,
    write_doc_full,
)
from v23_generators.v23_auditor import audit_payload_v23, verify_online_v23
from v23_generators.gen_v23_hubs import build_short_hub
from v23_generators.gen_v23_charter import build_charter_v23
from v23_generators.gen_v23_1to2 import build_1to2_v23
from v23_generators.gen_v23_2to3 import build_2to3_v23
from v23_generators.gen_v23_3to4 import build_3to4_v23
from v23_generators.gen_v23_4to5 import build_4to5_v23
from v23_generators.gen_v23_5b import build_5b_v23
from v23_generators.gen_v23_pry import build_pry_v23
from v23_generators.gen_v23_20cm import build_20cm_v23
from v23_generators.gen_v23_high import build_high_v23
from v23_generators.gen_v23_fangong import build_fangong_v23
from v23_generators.gen_v23_playbook import build_playbook_v23
from v23_generators.gen_v23_bt_rd049 import build_bt_rd049
from v23_generators.gen_v23_bt_v22conv import build_bt_v22conv
from v23_generators.gen_v23_bt_fg1 import build_bt_fg1
from v23_generators.gen_v23_bt_fg2 import build_bt_fg2
from v23_generators.gen_v23_bt_crossv3 import build_bt_crossv3

SHORT_HUB_NODE = "OPWdwLP8tiASR0kiw3RcHJ6enYd"
SHORT_HUB_DOC = "LBkQddaS1oR8Gwxv6Q3cTlLUncd"
LONG_HUB_NODE = "JLvjwVIGCiwjk3kAaSFc70imnre"   # 由 astock2 维护，只读校验不动正文
LONG_HUB_DOC = "O4XsdNflwoNdqXxlSLEcbBuOn0e"
KEEP_AT_ROOT = "EGWiwQ5eginyC4kendhcyy0enaf"  # 简单的讨论
POLICY_NODE = "YSDKwKuQciRq0ekDVw9c5LnRnDe"   # 政策 (under 有效回测)
VALID_HUB_NODE = "OPKUwAqCDibLfRkRE87cd2aCnVc"
INVALID_HUB_NODE = "QiDewdTkJiquokkbbo6cWr3Fn6f"

# 现有短线主干节点（移入「短线策略」，绝不修改 Claude/Argon 正文及任何受保护子孙）
NODES_MOVE_TO_SHORT = [
    ("RTBowi9HCiIrrNkKmagcAvrwnlf", "总纲"),
    ("TRE2wRsLbimSFhkl7sPc9XZHnBj", "一进二"),
    ("WrlywVBEOicuVfk15yEcsmfenUg", "二进三"),
    ("NkWqwz0gcicZh0kTxeWciaXmnyg", "三进四"),
    ("PYIMwgtOVi2R8pk4VCOcPHiInDb", "四进五"),
    ("JaIYwoOdCi2Evyk0wiRc6aKJnmf", "五板"),
    ("OZWdwif0ui7DpWksrwGc3lNRnIh", "超跌"),
    ("Bm0AwmIg5if5vekhQmacamjdnIc", "20cm"),
    ("KGZww0jBYifjsFk1V8JcOuPrnpe", "高标"),
]
NODE_ARGON_MOVE = ("Jxarwc3wliQZCakXO1xccPmrnCc", "Claude/Argon 因子挖掘、回测")


def print_wiki_tree(parent_tok=None, depth=0, max_depth=2):
    for it in ls_children(parent_tok):
        indent = "  " * depth
        print(f"{indent}[{it['node_token']}] ({it['obj_type']}/{it['obj_token']}) {it['title']}")
        if it.get("has_child") and depth < max_depth:
            print_wiki_tree(it["node_token"], depth + 1, max_depth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()

    specs = [
        ("short_hub", "l0_short", build_short_hub),
        ("charter", "existing", build_charter_v23),
        ("1to2", "existing", build_1to2_v23),
        ("2to3", "existing", build_2to3_v23),
        ("3to4", "existing", build_3to4_v23),
        ("4to5", "existing", build_4to5_v23),
        ("five_board", "existing", build_5b_v23),
        ("pry", "existing", build_pry_v23),
        ("20cm", "existing", build_20cm_v23),
        ("high", "existing", build_high_v23),
        ("fangong", "new_under_short", build_fangong_v23),
        ("playbook_short", "new_under_short", build_playbook_v23),
        ("bt_20261126_rd049_ortho", "child_fixed", build_bt_rd049),
        ("bt_20261127_v22_convergence", "child_fixed", build_bt_v22conv),
        ("bt_20261201_fangong_redteam", "child_under_fangong", build_bt_fg1),
        ("bt_20261201_policy_kline_fangong", "child_under_fangong", build_bt_fg2),
        ("bt_20261201_cross_v3_falsified", "child_fixed", build_bt_crossv3),
    ]
    only = set(args.only.split(",")) if args.only else None
    payloads, long_cnt, err_cnt = [], 0, 0
    for key, kind, fn in specs:
        if only and key not in only:
            continue
        p = fn()
        p["key"], p["kind"] = key, kind
        try:
            longs = audit_payload_v23(p, allow_placeholder=(kind == "l0_long"))
            long_cnt += len(longs)
        except Exception as e:
            print(f"[AUDIT ERROR] {key}: {e}")
            err_cnt += 1
        payloads.append(p)
    if err_cnt > 0 or long_cnt > 0:
        raise ValueError(f"预检未通过: errors={err_cnt}, >40字长句={long_cnt}")
    if args.dry_run:
        print(f"\n[DRY-RUN V23 PASS] 全部 {len(payloads)} 篇文档 0 违禁 0 长句通过！")
        return

    with open(LOCK_PATH, "w") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            snap_before = snapshot_protected_hashes()
            short_doc, short_node = SHORT_HUB_DOC, SHORT_HUB_NODE
            for nt, lbl in NODES_MOVE_TO_SHORT:
                if move_wiki_node(nt, short_node):
                    print(f"[MOVED] {lbl} [{nt}] -> 短线策略 [{short_node}]")
            update_wiki_title("RTBowi9HCiIrrNkKmagcAvrwnlf", "A股短线八策略体系总纲（V23.0 定版）")

            mf = json.load(open(MANIFEST_PATH, "r", encoding="utf-8")) if os.path.exists(MANIFEST_PATH) else {"nodes": {}}
            now_ts, results, fangong_node = time.strftime("%Y-%m-%d %H:%M:%S"), [], None
            mf.setdefault("nodes", {})["long_hub"] = {
                "title": "长线策略", "node_token": LONG_HUB_NODE, "obj_token": LONG_HUB_DOC,
                "url": f"https://my.feishu.cn/wiki/{LONG_HUB_NODE}", "updated_at": now_ts,
            }
            for p in payloads:
                k, kind = p["key"], p["kind"]
                if kind == "l0_short":
                    did, ntk = short_doc, short_node
                elif kind == "new_under_short":
                    did, ntk = find_or_create_node(short_node, p["title"])
                    if k == "fangong":
                        fangong_node = ntk
                elif kind == "child_under_fangong":
                    if not fangong_node:
                        _, fangong_node = find_or_create_node(short_node, "反攻")
                    did, ntk = find_or_create_node(fangong_node, p["title"])
                elif kind == "child_fixed":
                    did, ntk = find_or_create_node(p["parent_node_token"], p["title"])
                else:
                    did, ntk = p["doc_id"], p["node_token"]

                _, fail = write_doc_full(did, p["blocks"], p["tables"], p.get("img_paths"))
                if fail > 0:
                    raise RuntimeError(f"写入失败 [{p['title']}]: fail={fail}")
                time.sleep(0.8)
                vr = verify_online_v23(did, p["title"], len(p["tables"]), len(p.get("img_paths") or []), allow_placeholder=(kind == "l0_long"))
                vr.update({"node_token": ntk, "url": f"https://my.feishu.cn/wiki/{ntk}", "key": k})
                results.append(vr)
                mf.setdefault("nodes", {})[k] = {"title": p["title"], "node_token": ntk, "obj_token": did, "url": vr["url"], "updated_at": now_ts}

            if move_wiki_node(NODE_ARGON_MOVE[0], short_node):
                print(f"[MOVED] {NODE_ARGON_MOVE[1]} [{NODE_ARGON_MOVE[0]}] -> 短线策略 [{short_node}]")
            snap_after = snapshot_protected_hashes()
            diffs = [d for d in snap_before if snap_before[d] != snap_after.get(d)]
            if diffs:
                raise RuntimeError(f"CRITICAL: 受保护文档发生变动: {diffs}")
            if get_node_info(KEEP_AT_ROOT).get("parent_node_token"):
                raise RuntimeError("CRITICAL: 简单的讨论 离开了根节点!")
            if get_node_info(POLICY_NODE).get("parent_node_token") != VALID_HUB_NODE:
                raise RuntimeError("CRITICAL: 政策 节点位置发生偏移!")
            print(f"[PROTECTED GUARD PASS] {len(snap_before)} 份受保护文档 0 变动，简单的讨论/政策原地留存！")

            mf["v23_published_at"], mf["v23_results"] = now_ts, results
            with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
                json.dump(mf, f, ensure_ascii=False, indent=2)
            print("\n=== FINAL WIKI TREE (L0 -> L3) ===")
            print_wiki_tree(None, 0, 3)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)


if __name__ == "__main__":
    main()

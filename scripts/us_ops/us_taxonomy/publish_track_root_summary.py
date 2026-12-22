#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publish US & Global 赛道分类 Root Summary Doc (Hlqrdo6pLosKsixOb2TcN7unnue) in exact A-share CfcodpCdOok5pKxTBMmc8q1hnGb style."""
from __future__ import annotations

import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
US_OPS_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(US_OPS_DIR)))
sys.path.insert(0, os.path.join(REPO_ROOT, "news-dashboard"))
sys.path.insert(0, SCRIPT_DIR)
import feishu_wiki as fw  # type: ignore
from step4_feishu_publish_books import clean, count_blue_blocks, name_with_code  # type: ignore

R = fw._run
ROOT_DOC_ID = "Hlqrdo6pLosKsixOb2TcN7unnue"
MASTER_JSON = os.path.join(REPO_ROOT, "sim-portfolio/data/us_mainline_master/us_l3_core_pools_latest.json")
REG_JSON = os.path.join(REPO_ROOT, "sim-portfolio/data/us_mainline_master/us_feishu_books_registry.json")
WIDTHS = [210, 560, 130]  # Clean 900px 3-col executive directory matching A-share CfcodpCdOok5pKxTBMmc8q1hnGb


def build_table(doc_id: str, rows: list[list[list[dict]]], uid: str) -> bool:
    all_rows = [[[R("一级赛道", bold=True)], [R("包含细池与代表标的（全名加括号代码）", bold=True)], [R("细池与股数", bold=True)]]] + rows
    cnt = [0]
    def nid() -> str:
        cnt[0] += 1
        return f"{uid}_{cnt[0]}"
    tid = nid()
    cids, nodes = [], []
    for r_cells in all_rows:
        for cels in r_cells:
            cid, pid = nid(), nid()
            cids.append(cid)
            nodes.append({"block_id": cid, "block_type": 32, "table_cell": {}, "children": [pid]})
            nodes.append({"block_id": pid, "block_type": 2, "text": {"elements": cels, "style": {}}})
    desc = [{"block_id": tid, "block_type": 31, "table": {"property": {"row_size": len(all_rows), "column_size": 3, "header_row": True, "column_width": WIDTHS}}, "children": cids}] + nodes
    res = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{doc_id}/descendant", {"children_id": [tid], "index": -1, "descendants": desc})
    time.sleep(0.22)
    return res.get("code") == 0


def main() -> None:
    blue, cmts = count_blue_blocks(ROOT_DOC_ID)
    assert blue == 0 and cmts == 0, f"Dual Guard stop: 赛道分类 root has blue={blue}, cmts={cmts}"
    m = json.load(open(MASTER_JSON, encoding="utf-8"))
    reg = json.load(open(REG_JSON, encoding="utf-8"))["books"]
    pools, stocks = m["pools"], m["stocks"]

    assert fw.clear_doc(ROOT_DOC_ID), "clear_doc failed on 赛道分类 root"
    s = m["summary"]
    n_sm = s["promoted_1b_5b_count"] + s["promoted_03b_1b_count"]
    fw.append_blocks(ROOT_DOC_ID, [
        fw.text(R(f"美股与全球 {s['books_count']} 大阵营 26 一级赛道 {s['active_pools_count']} 细分池总目录（截至 2026年12月21日）", bold=True, bg=3)),
        fw.text(R(clean(f"不对称精拆 V2.2：前沿高变化赛道下探 0.3B 至 5B 精选纯正小股（{n_sm} 只），传统成熟行业仅留 25B 以上全球巨头对照（475 只传统中盘退回本地雷达），并纳入欧英瑞日韩台港新澳 {s['global_core_nodes_count']} 家跨市场龙头（统一现汇折算美元）；全库 {s['core_layer_count']} 只核心股已接入 SEC XBRL 季报、96 家深研主库与 LOO 相关性校验，各子目录内嵌 1600px 五列深研宽表且默认全部收纳。"), color=7)),
    ])
    time.sleep(0.2)

    tbl_ok = 0
    for bk in sorted(m["books"], key=lambda x: x["priority"]):
        bk_id = bk["book_id"]
        bk_pools = [p for p in pools.values() if p["book_id"] == bk_id and p["count"] > 0]
        by_l1: dict[str, list[dict]] = {}
        for p in bk_pools:
            by_l1.setdefault(p["l1_name"], []).append(p)
        tot_tks = sum(p["count"] for p in bk_pools)
        held = [name_with_code(t, stocks[t]) for p in bk_pools for t in (p.get("held_tickers") or [])]
        held_s = f"，持仓：{'、'.join(held)}" if held else ""
        nt = reg[bk_id]["node_token"]
        link_url = f"https://my.feishu.cn/wiki/{nt}"

        fw.append_blocks(ROOT_DOC_ID, [
            fw.h3(clean(bk["title"])),
            fw.text(
                R("进入子目录细表："),
                R(clean(bk["title"]), bold=True, color=5, link=link_url),
                R(clean(f"  （{len(by_l1)} 个一级赛道，{len(bk_pools)} 个细分池，{tot_tks} 只核心股{held_s}）"), color=7),
            ),
        ])
        time.sleep(0.15)

        t_rows = []
        for l1_name, plist in by_l1.items():
            l1_tks = [t for p in plist for t in p["tickers"]]
            pnames = " / ".join(clean(p["pool_name"]).replace("(25B+)", "").strip() for p in plist)
            t1_cands = [t for t in l1_tks if stocks[t].get("supply_role_tag") == "真一供"] or l1_tks
            reps = sorted(t1_cands, key=lambda t: (0 if stocks[t].get("is_held") else 1, -float(stocks[t].get("mcap_b") or 0)))[:4]
            rep_s = "、".join(name_with_code(t, stocks[t]) for t in reps)
            t_rows.append([
                [R(clean(l1_name), bold=True)],
                [R(f"{pnames}"), R(f"｜代表：{rep_s}", color=7)],
                [R(f"{len(plist)} 池 / {len(l1_tks)} 股")],
            ])
        if build_table(ROOT_DOC_ID, t_rows, f"tr_{bk_id}"):
            tbl_ok += 1

    print(f"[OK] 赛道分类总目录 ({ROOT_DOC_ID}) | tables={tbl_ok}/7")


if __name__ == "__main__":
    main()

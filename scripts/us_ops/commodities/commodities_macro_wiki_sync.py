#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将十大宗品种（黄金/石油/碳酸锂/铜/生猪/煤炭/稀土/钨/锡/钼）拆篇并发同步到飞书 Macro Research「全球大宗商品」。"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

MANIFEST_PATH = Path("/Users/huaichuaibeimeng/claude-projects/output/macro_commodities_nodes.json")


def _audit_doc(api, base: str, doc_id: str) -> dict:
    items, pt = [], None
    while True:
        u = f"{base}/open-apis/docx/v1/documents/{doc_id}/blocks?page_size=500"
        if pt:
            u += f"&page_token={pt}"
        ra = api(u, None, "GET")
        dt = ra.get("data", {})
        items.extend(dt.get("items", []))
        if not dt.get("has_more"):
            break
        pt = dt.get("page_token")
    imgs = sum(1 for it in items if it.get("block_type") == 27 and it.get("image", {}).get("token"))
    tbls = sum(1 for it in items if it.get("block_type") == 31)
    bad = {"-": 0, "—": 0, "–": 0, "——": 0, "！": 0, "!": 0, "→": 0, "$": 0}
    for it in items:
        for k in ("text", "heading1", "heading2", "heading3", "bullet", "ordered"):
            if k in it:
                for e in it[k].get("elements", []):
                    c = e.get("text_run", {}).get("content", "")
                    for ch in bad:
                        bad[ch] += c.count(ch)
    return {"doc_id": doc_id, "blocks": len(items), "valid_images": imgs, "tables": tbls, "bad_counts": bad}


def _write_one_doc(doc_id: str, ops: list, helpers: dict) -> dict:
    api = helpers.get("api_retry", helpers["api"])
    base = helpers["BASE"]
    clear_doc_safe = helpers["clear_doc_safe"]
    insert_png_safe = helpers["insert_png_safe"]
    make_table_item = helpers["make_table_item"]
    split_big_tables = helpers["split_big_tables"]
    Desc = helpers["Desc"]

    clear_doc_safe(doc_id)
    fail = 0
    for kind, data in ops:
        if kind == "blocks":
            for i in range(0, len(data), 30):
                r = api(
                    f"{base}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children",
                    {"children": data[i:i + 30], "index": -1},
                    "POST",
                )
                if r.get("code") != 0:
                    fail += 1
                time.sleep(0.25)
        elif kind == "table":
            headers, rows = data
            for sub_t in split_big_tables([make_table_item(headers, rows)]):
                d = Desc()
                root = d.add(sub_t)
                rt = api(
                    f"{base}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/descendant",
                    {"children_id": [root], "descendants": d.d},
                    "POST",
                )
                if rt.get("code") != 0:
                    fail += 1
                time.sleep(0.32)
        elif kind == "image":
            if not insert_png_safe(doc_id, data):
                fail += 1
    audit = _audit_doc(api, base, doc_id)
    audit["fail"] = fail
    return audit


def publish_to_macro_research_split(payload: dict, helpers: dict) -> dict:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    mf = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    clean_zh = helpers["clean_zh"]
    parse_marked_runs = helpers["parse_marked_runs"]

    h2 = lambda txt: {"block_type": 4, "heading2": {"elements": [{"text_run": {"content": clean_zh(txt)}}]}}
    p = lambda txt: {"block_type": 2, "text": {"elements": parse_marked_runs(txt)}}
    bul = lambda lbl, txt, hl=False: {
        "block_type": 12,
        "bullet": {
            "elements": [
                {"text_run": {"content": clean_zh(lbl), "text_element_style": {"bold": True}}},
                {"text_run": {"content": clean_zh(txt), "text_element_style": {"background_color": 3, "bold": True} if hl else {}}},
            ]
        },
    }

    now_str = payload["now_str"]
    children = mf["children"]

    def build_child_ops(sec: dict):
        ops = [
            ("blocks", [
                p(f"**定位**：隶属 Macro Research 全球大宗商品每日跟踪（最近刷新：{now_str}，每日早盘前与下午收盘后各自动更新一次）。"),
                h2(sec["title"]),
                p(sec["intro"]),
            ]),
            ("table", (sec["headers"], sec["rows"])),
        ]
        for img in sec["images"]:
            ops.append(("image", img))
        return ops

    child_results = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {}
        for key, sec in payload["sections"].items():
            doc_id = children[key]["obj_token"]
            futs[key] = ex.submit(_write_one_doc, doc_id, build_child_ops(sec), helpers)
        for key, fut in futs.items():
            child_results[key] = fut.result()

    dir_rows = [
        ["十大宗跟踪（黄金、石油、碳酸锂、铜、生猪、煤炭、稀土、钨、锡、钼）", "各含十年至三十天四图与核心供需物理指标", "每日早晚自动刷新", "实时跟踪"],
        ["全市场极值扫描与物理反转", "极端高低位大宗商品物理反转触发条件筛选", "二号席挂载", "极值扫描"],
        ["三圈层十年回测与伪相关证伪", "核心龙头、受益中下游与边缘映射股十年实证", "二号席挂载", "三圈回测"],
        ["六大商品股期领先滞后实证", "股期谁领先与左右侧胜率盈亏比对照", "二号席挂载", "股期联动"],
        ["反转后一至二年产业链推演", "趋势反转后利润再分配与二阶产业链机会", "二号席挂载", "产业推演"],
    ]
    child_links_lines = [p("**大宗商品分篇直达（每日自动刷新）**：")] + [
        bul(f"{children[k]['title']}：", children[k]["url"], hl=False)
        for k in ("gold", "oil", "li", "cu", "hog", "coal", "rare_earth", "tungsten", "tin", "molybdenum")
        if k in children
    ]

    overview_ops = [
        ("blocks", [
            p(f"**知识库导航**：汇集全球大宗商品每日实时跟踪与十年股期实证研究（实证专题由 astock2 维护）。最近刷新：{now_str}。"),
            h2("今日十品种一句话总判读"),
            *[bul(lbl, txt, hl=hl) for lbl, txt, hl in payload["bullets"]],
        ]),
        ("table", (payload["overview_headers"], payload["overview_rows"])),
        ("blocks", [h2("大宗商品分篇目录")] + child_links_lines),
        ("table", (["专题名称", "涵盖内容", "更新机制", "类型"], dir_rows)),
    ]
    ov_audit = _write_one_doc(mf["parent_doc_id"], overview_ops, helpers)

    total_fail = ov_audit["fail"] + sum(r["fail"] for r in child_results.values())
    total_imgs = sum(r["valid_images"] for r in child_results.values())
    bad_sum = {}
    for doc_a in [ov_audit, *child_results.values()]:
        for k, v in doc_a["bad_counts"].items():
            bad_sum[k] = bad_sum.get(k, 0) + v

    return {
        "parent_url": mf["parent_url"],
        "overview": ov_audit,
        "children": child_results,
        "total_fail": total_fail,
        "total_valid_images": total_imgs,
        "bad_counts": bad_sum,
    }

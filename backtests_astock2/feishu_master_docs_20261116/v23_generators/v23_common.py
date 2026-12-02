# -*- coding: utf-8 -*-
"""Shared Feishu Wiki API, block builders, and PROTECTED_DOCS guards for V23.0."""
import hashlib
import json
import os
import subprocess
import sys
import time

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_DIR = os.path.dirname(CUR_DIR)
if MASTER_DIR not in sys.path:
    sys.path.insert(0, MASTER_DIR)

FEISHU_TOOLS_PATH = "/Users/huaichuaibeimeng/claude-projects/股票研究 Equity Research/_tools/html2feishu.py"
exec(open(FEISHU_TOOLS_PATH, "r", encoding="utf-8").read(), globals())

BASE = "https://open.feishu.cn"
SPACE_ID = "7700231295393107208"
LOCK_PATH = "/tmp/.feishu_wiki_pub_global.lock"
MANIFEST_PATH = f"{MASTER_DIR}/feishu_master_manifest.json"

# 29 份官方 PROTECTED_DOCS（与 publish_and_verify_master_docs.py L32-62 逐行对齐）
PROTECTED_DOCS = {
    "HexPdpU4uowtfZx1IIscgIKrnce", "WGtbd6n5Po4llQxEKoVceMsWndb", "FusBd37rhot4vbxw2HZcrs1hnjx",
    "IPDcdObeqoY7ypxIT9Vc8Bmnn0d", "PJ2Edkp8poveKlxbVOpcH0A1nke", "LK5Cdjahbogn1bxkXwacBkStnkg",
    "Vnlwdeupzo7KUOxfQPOcuKfHnag", "OJMgdavSnoZdwkxhSoicT04Xn2g", "SalkdaqlJo9vixxAvUGcTaZfnCe",
    "OrnZdI6KPoIIdtxCj8NccOlhnEV", "UL6Qd9qV8olJjixmS1ecHhR9nXg", "WkmQdSoSRoiv6TxdBPcciNTdnRG",
    "R0NFdoCKLodgslxGGECctMTdnDe", "GAHUdK37focrPHxD8pXcUZnxnyb", "E9xtd6bkuoyZabxqTaOcyzsFnJR",
    "GrPvddjcqoDeM5xzWeDcdGDcnUf", "F23Odptc5oJD0nxer2pcDMhqnrh", "LoTYdHbgyoRkfexT788cKFVUn9c",
    "OPfAdR96jobIR4xQsgHcB7emn8g", "O9cEdZjazo8digxQBDLchguQn8f", "Uca7dbOZEorBvlxSVZqcoOhLnWf",
    "XXScdrVmToxmy2xCEuxc8FgUnDg", "RTiqd555Soj78vx3GOdcqEO9nze", "AzTtdMOUmoaaM1xuQNocOk7ZnFh",
    "PmkidTDrUovoNwxto4dcOCEznof", "OHZddqHc8oFftfxKipYcYSienng", "SKdrd9v8joVvHQxRwQucwcfUneh",
    "ESy0dajsjotlVcxWJU4cxcwcnxh", "DL6ndA93eoqDADxXsFYcKfDanEf",
}

IMMUTABLE_DOCS = set(PROTECTED_DOCS) | {
    "IRxgdlpOUoqfV4xVYYGczGurnyD",  # 有效回测与可用规律 hub (only add children)
    "ZTaudjSqtoaj71xTPSLciMcdnLb",  # 证伪回测与避坑墓碑 hub (only add children)
    "O4XsdNflwoNdqXxlSLEcbBuOn0e",  # 长线策略 L0 hub (owned by astock2, NEVER touch)
}


def clear_doc_all(doc_id: str):
    assert_not_protected(doc_id, "clear_doc_all")
    for _ in range(40):
        r = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children?page_size=500", method="GET")
        if r.get("code") != 0:
            break
        items = (r.get("data") or {}).get("items") or []
        if not items:
            return True
        api(
            f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children/batch_delete",
            {"start_index": 0, "end_index": min(len(items), 150)},
            "DELETE",
        )
        time.sleep(0.3)
    return False


def insert_image_block(doc_id: str, png_path: str) -> bool:
    if not os.path.exists(png_path):
        print(f"  [!] 图片不存在: {png_path}")
        return False
    r1 = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {"children": [{"block_type": 27, "image": {}}], "index": -1}, "POST")
    if r1.get("code") != 0:
        return False
    blk_id = r1["data"]["children"][0]["block_id"]
    time.sleep(0.2)
    out = subprocess.check_output([
        "curl", "-sS", "-X", "POST", f"{BASE}/open-apis/drive/v1/medias/upload_all",
        "-H", f"Authorization: Bearer {_shared_tok()}", "-F", f"file_name={os.path.basename(png_path)}",
        "-F", "parent_type=docx_image", "-F", f"parent_node={blk_id}", "-F", f"size={os.path.getsize(png_path)}",
        "-F", f"file=@{png_path};type=image/png",
    ], timeout=120).decode("utf-8")
    r2 = json.loads(out)
    if r2.get("code") != 0:
        return False
    time.sleep(0.2)
    r3 = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{blk_id}", {"replace_image": {"token": r2["data"]["file_token"]}}, "PATCH")
    return r3.get("code") == 0

R = lambda content, bold=False, underline=False, text_color=None, background_color=None: {
    "text_run": {
        "content": content,
        "text_element_style": {
            **({"bold": True} if bold else {}),
            **({"underline": True} if underline else {}),
            **({"text_color": text_color} if text_color is not None else {}),
            **({"background_color": background_color} if background_color is not None else {}),
        },
    }
}
P = lambda runs: {"block_type": 2, "text": {"elements": runs, "style": {"align": 1, "folded": False}}}
O = lambda runs, seq="auto": {"block_type": 13, "ordered": {"elements": runs, "style": {"align": 1, "folded": False, "sequence": seq}}}
B = lambda runs: {"block_type": 12, "bullet": {"elements": runs, "style": {"align": 1, "folded": False}}}
BL = lambda: P([R("")])
H = lambda title: P([R(title, bold=True, underline=True), R("：")])
C = lambda txt, bold=False: [(txt, {"bold": True} if bold else {})]


def assert_not_protected(doc_id: str, label: str = ""):
    if doc_id in IMMUTABLE_DOCS:
        raise RuntimeError(f"FATAL PROTECTION BLOCK: cannot modify {doc_id} ({label})")


def ls_children(parent_node_token: str | None) -> list[dict]:
    items, page_tok = [], ""
    while True:
        q = f"{BASE}/open-apis/wiki/v2/spaces/{SPACE_ID}/nodes?page_size=50"
        if parent_node_token:
            q += f"&parent_node_token={parent_node_token}"
        if page_tok:
            q += f"&page_token={page_tok}"
        r = api(q, method="GET")
        if r.get("code") != 0:
            raise RuntimeError(f"ls_children({parent_node_token}) failed: {r}")
        d = r.get("data") or {}
        items.extend(d.get("items") or [])
        if not d.get("has_more"):
            break
        page_tok = d.get("page_token") or ""
    return items


def find_or_create_node(parent_node_token: str | None, title: str) -> tuple[str, str]:
    for it in ls_children(parent_node_token):
        if it.get("title") == title:
            return it["obj_token"], it["node_token"]
    body = {"obj_type": "docx", "node_type": "origin", "title": title}
    if parent_node_token:
        body["parent_node_token"] = parent_node_token
    rc = api(f"{BASE}/open-apis/wiki/v2/spaces/{SPACE_ID}/nodes", body, "POST")
    if rc.get("code") != 0:
        raise RuntimeError(f"create_node({parent_node_token}, {title}) failed: {rc}")
    nd = rc["data"]["node"]
    time.sleep(0.5)
    return nd["obj_token"], nd["node_token"]


def get_node_info(node_token: str) -> dict:
    r = api(f"{BASE}/open-apis/wiki/v2/spaces/get_node?token={node_token}", method="GET")
    if r.get("code") != 0:
        raise RuntimeError(f"get_node({node_token}) failed: {r}")
    return r["data"]["node"]


def move_wiki_node(node_token: str, target_parent_token: str):
    cur = get_node_info(node_token)
    if cur.get("parent_node_token") == target_parent_token:
        return False
    r = api(
        f"{BASE}/open-apis/wiki/v2/spaces/{SPACE_ID}/nodes/{node_token}/move",
        {"target_parent_token": target_parent_token, "target_space_id": SPACE_ID},
        "POST",
    )
    if r.get("code") != 0:
        raise RuntimeError(f"move_wiki_node({node_token} -> {target_parent_token}) failed: {r}")
    time.sleep(0.3)
    return True


def update_wiki_title(node_token: str, title: str):
    cur = get_node_info(node_token)
    if cur.get("title") == title:
        return False
    assert_not_protected(cur.get("obj_token", ""), f"rename {node_token}")
    r = api(
        f"{BASE}/open-apis/wiki/v2/spaces/{SPACE_ID}/nodes/{node_token}/update_title",
        {"title": title},
        "POST",
    )
    if r.get("code") != 0:
        raise RuntimeError(f"update_wiki_title({node_token}, {title}) failed: {r}")
    time.sleep(0.3)
    return True


def write_doc_full(doc_id: str, blocks: list, tables: list, img_paths: list[str] | str | None = None):
    assert_not_protected(doc_id, "write_doc_full")
    clear_doc_all(doc_id)
    done, fail = 0, 0
    for i in range(0, len(blocks), 40):
        ch = blocks[i : i + 40]
        r = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {"children": ch, "index": -1}, "POST")
        if r.get("code") == 0:
            done += len(ch)
        else:
            for b in ch:
                r2 = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {"children": [b], "index": -1}, "POST")
                if r2.get("code") == 0:
                    done += 1
                else:
                    fail += 1
                    print("  [!] block write err:", r2)
        time.sleep(0.25)

    imgs = [img_paths] if isinstance(img_paths, str) else list(img_paths or [])
    for p in imgs:
        if not p or not os.path.exists(p):
            raise FileNotFoundError(f"图片不存在: {p}")
        if insert_image_block(doc_id, p):
            done += 1
        else:
            fail += 1
            print(f"  [!] image insert err: {p}")
        time.sleep(0.3)

    for t_title, t_rows in tables:
        rt = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {"children": [P([R(t_title, bold=True)])], "index": -1}, "POST")
        done += 1 if rt.get("code") == 0 else 0
        if rt.get("code") != 0:
            fail += 1
        d = Desc()
        root = d.add({"t": "table", "rows": t_rows})
        rd = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/descendant", {"children_id": [root], "descendants": d.d})
        if rd.get("code") == 0:
            done += 1
        else:
            fail += 1
            print("  [!] table write err:", t_title, rd)
        time.sleep(0.3)
    return done, fail


def snapshot_protected_hashes() -> dict[str, str]:
    out = {}
    for did in sorted(IMMUTABLE_DOCS):
        r = api(f"{BASE}/open-apis/docx/v1/documents/{did}/raw_content", method="GET")
        txt = (r.get("data") or {}).get("content", "")
        out[did] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    return out


def fetch_all_doc_blocks(doc_id: str) -> list[dict]:
    items, page_tok = [], ""
    while True:
        q = f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children?page_size=500"
        if page_tok:
            q += f"&page_token={page_tok}"
        r = api(q, method="GET")
        if r.get("code") != 0:
            raise RuntimeError(f"fetch blocks({doc_id}) failed: {r}")
        d = r.get("data") or {}
        items.extend(d.get("items") or [])
        if not d.get("has_more"):
            break
        page_tok = d.get("page_token") or ""
    return items

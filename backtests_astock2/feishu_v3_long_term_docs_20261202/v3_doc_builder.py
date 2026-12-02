#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Feishu native block builder, strict prose/table auditor, and Wiki helper for V3.1 Long-Term Strategy."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
SIM_DIR = OUT_DIR.parent.parent
FEISHU_TOOLS_PATH = "/Users/huaichuaibeimeng/claude-projects/股票研究 Equity Research/_tools/html2feishu.py"
SHORT_MANIFEST_PATH = SIM_DIR / "backtests_astock2" / "feishu_master_docs_20261116" / "feishu_master_manifest.json"
MANIFEST_PATH = OUT_DIR / "feishu_v3_long_term_manifest.json"

BASE = "https://open.feishu.cn"
SPACE_ID = "7700231295393107208"
LOCK_PATH = "/tmp/.feishu_wiki_pub_global.lock"

# Lazy-load Feishu API helpers from html2feishu.py only when calling Feishu
_FEISHU_MOD_LOADED = False


def _ensure_feishu():
    global _FEISHU_MOD_LOADED
    if not _FEISHU_MOD_LOADED:
        exec(open(FEISHU_TOOLS_PATH, "r", encoding="utf-8").read(), globals())
        _FEISHU_MOD_LOADED = True


# Short-term protected doc IDs (hard lock: never touch or delete)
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
if SHORT_MANIFEST_PATH.exists():
    try:
        _sm = json.loads(SHORT_MANIFEST_PATH.read_text(encoding="utf-8"))
        for _k_sm, _rec in (_sm.get("nodes") or {}).items():
            if _k_sm == "long_hub":
                continue
            if isinstance(_rec, dict) and _rec.get("obj_token"):
                PROTECTED_DOCS.add(_rec["obj_token"])
        for _r in _sm.get("results") or []:
            if _r.get("key") == "long_hub":
                continue
            if isinstance(_r, dict) and _r.get("doc_id") and _r.get("doc_id") != "O4XsdNflwoNdqXxlSLEcbBuOn0e":
                PROTECTED_DOCS.add(_r["doc_id"])
    except Exception:
        pass

BANNED_PUNC_V31 = ["—", "——", "–", "！", "!", "→", "**", "~", ";", "；"]
OLD_PCT_WORDING_RE = re.compile(r"(?:赚|亏|涨|跌|正|负)(?:超|破|至|幅)?\s*\d+(?:\.\d+)?%")
XF_RE = re.compile(r"\bXF\d+[a-zA-Z0-9_]*")
TRAD_CHARS = set("體門檻實盤證偽邏輯順優擴虧損筆數據檢驗過濾開漲買賣勝級線點倉單銀頭嚴條發這個對時間長")
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")

BANNED_WORDS_V31 = list(set([
    "星辰大海", "皇冠明珠", "飞轮", "赋能", "闭环", "跃迁", "重塑", "颠覆", "范式", "矩阵", "全景", "硬核",
    "标尺", "试金石", "胜负手", "王牌", "天花板", "抓手", "撬动", "铁证", "铁律", "命门", "法典", "宪法",
    "D8", "D15", "SSOT", "绞肉机", "法医", "五板策略", "s_prior", "s_quant", "dd20", "dd60", "pos20", "obc",
    "pos20_d0", "xq_cnt_2d", "xq_pre_d2", "fb_dom295", "rk_theme", "true_buy_rk", "touch65", "cut_weak",
    "pm1345", "sealed_3b", "sealed_2b", "plate_sz", "weakcut0", "domCond", "M1_day3", "零未来函数", "w2_reb",
    "U01", "U02", "T10", "T14", "T20", "E08", "E12", "E13", "P1_1", "P4_4",
    "交叉核对后", "核对结果", "本次", "这次", "新发现", "迁自", "搬来", "原样保留", "脚本", "重跑",
    "重建时", "收尾", "审计发现", "漏剔", "待改", "待核", "改前", "交付门", "重算", "研究线", "本项目复核", "脚本名",
    "OPERATEDEPT_CODE", "brk_r10", "dev_10d", "dev_30d", "tight_headroom", "rk_prio", "blended_sr",
    "CLV", "Elo", "s_3to4", "s_2to3", "s_pry", "c>o", "ret10", "std90", "strict96", "strict102",
    "DecD_4d", "Opt_V21", "Path2_Only", "U_pts", "Z_pts", "dyn_tp", "mkt_open_zt",
    "prev_n_dt", "n_dt", "abn_calc", "gb_cnt", "sd_mates", "wide75", "P165", "P150", "P140", "P000", "B1_X10",
    "Track 1", "Track 2", "RD2d", "千万封顶", "百万封顶", "百万起", "千万单利", "cap10m",
    "s_1to2", "s_high", "s_20cm_deepopen", "s_4to5", "s_fund", "fb20_cln", "inst_dt",
    "P3_S2C_STierReserveOnly", "R_sen20_lt40",
    # Long-term strategy specific banned internal identifiers / old naming
    "A股 Beta", "A股Beta", "A 股 Beta", "Gamma", "v2_upgrade", "v3_part6", "s1_v21", "s2_rot1", "s3_c",
    "sell_d", "ac_ff", "astock_beta", "inst_beta",
]))

# Rule 0: 11 bilingual terms required whenever the English term appears
GLOSSARY_PAIRS = [
    ("OOS", "OOS（样本外）"),
    ("PIT", "PIT（点时点）"),
    ("Calmar", "Calmar（卡尔玛）"),
    ("ablation", "ablation（消融）"),
    ("daemon", "daemon（守护进程）"),
    ("metadata", "metadata（元数据）"),
    ("telemetry", "telemetry（遥测）"),
    ("guardrail", "guardrail（护栏）"),
    ("handle", "handle（句柄）"),
    ("endpoint", "endpoint（端点）"),
    ("idempotent", "idempotent（幂等）"),
]


def make_text_run(content: str, bold: bool = False, underline: bool = False, text_color=None, background_color=None) -> dict:
    st = {}
    if bold:
        st["bold"] = True
    if underline:
        st["underline"] = True
    if text_color is not None:
        st["text_color"] = text_color
    if background_color is not None:
        st["background_color"] = background_color
    return {"text_run": {"content": content, "text_element_style": st}}


def rp(txt: str) -> dict:
    return make_text_run(txt)


def rb(txt: str) -> dict:
    return make_text_run(txt, bold=True)


def ry(txt: str, bold: bool = True) -> dict:
    return make_text_run(txt, bold=bold, background_color=3)


def rred(txt: str) -> dict:
    return make_text_run(txt, bold=True, text_color=1)


def h_sec(title: str) -> dict:
    return make_para_block([make_text_run(title, bold=True, underline=True)])


def make_para_block(runs: list[dict]) -> dict:
    return {"block_type": 2, "text": {"elements": runs, "style": {"align": 1, "folded": False}}}


def make_ordered_block(runs: list[dict], seq: str = "auto") -> dict:
    return {"block_type": 13, "ordered": {"elements": runs, "style": {"align": 1, "folded": False, "sequence": seq}}}


def make_bullet_block(runs: list[dict]) -> dict:
    return {"block_type": 12, "bullet": {"elements": runs, "style": {"align": 1, "folded": False}}}


def make_blank_line() -> dict:
    return make_para_block([make_text_run("")])


def make_shell_code_block(cmd_text: str) -> dict:
    return {"block_type": 14, "code": {"elements": [make_text_run(cmd_text)], "style": {"language": 60, "wrap": True}}}


def p(*runs) -> dict:
    return make_para_block(list(runs))


def b(*runs) -> dict:
    return make_bullet_block(list(runs))


def o(seq, *runs) -> dict:
    return make_ordered_block(list(runs), seq=str(seq))


def tbl_row(*cells: str, bold: bool = False, red_idx: set[int] | None = None) -> list:
    out = []
    for idx, c in enumerate(cells):
        st = {"bold": True} if bold else {}
        if red_idx and idx in red_idx:
            st = {"bold": True, "text_color": 1}
        out.append([(str(c), st)])
    return out


def check_text_v31(txt: str, loc: str, allow_shell_cmds: bool = False) -> None:
    cleaned = txt
    if allow_shell_cmds:
        lines = []
        for ln in cleaned.splitlines():
            s = ln.strip()
            if s.startswith(("cd ~/claude-projects &&", "/opt/homebrew/bin/python3.13 ")):
                continue
            lines.append(ln)
        cleaned = "\n".join(lines)
    if not cleaned.strip():
        return

    for pc in BANNED_PUNC_V31:
        if pc in cleaned:
            raise ValueError(f"[{loc}] 发现违规标点 '{pc}': {cleaned}")
    stripped_neg = re.sub(r"(?<![A-Za-z0-9])-\d+(?:\.\d+)?", "", cleaned)
    if "-" in stripped_neg:
        raise ValueError(f"[{loc}] 发现非数字负号连字符 '-': {cleaned}")
    m_old = OLD_PCT_WORDING_RE.search(cleaned)
    if m_old:
        raise ValueError(f"[{loc}] 违规使用旧版百分比措辞 '{m_old.group(0)}'（须写为 +X% 或 -X%）: {cleaned}")
    lowered = cleaned.lower()
    if "be" + "ta" in lowered:
        raise ValueError(f"[{loc}] 禁止出现旧代号 Beta/beta: {cleaned}")
    for w in BANNED_WORDS_V31:
        if w in cleaned:
            raise ValueError(f"[{loc}] 发现禁用词或代码变量 '{w}': {cleaned}")
    m_xf = XF_RE.search(cleaned)
    if m_xf:
        raise ValueError(f"[{loc}] 发现代码因子编号 '{m_xf.group(0)}': {cleaned}")
    if re.search(r"\bIS\b", cleaned):
        raise ValueError(f"[{loc}] 发现英文简称 IS（请改写为样本内）: {cleaned}")
    for eng, required in GLOSSARY_PAIRS:
        tmp = cleaned.replace(required, "")
        if re.search(rf"\b{eng}\b", tmp):
            raise ValueError(f"[{loc}] '{eng}' 未配中文标注 '{required}': {cleaned}")
    found_trad = [ch for ch in cleaned if ch in TRAD_CHARS]
    if found_trad:
        raise ValueError(f"[{loc}] 发现繁体字 {found_trad}: {cleaned}")
    if EMOJI_RE.search(cleaned):
        raise ValueError(f"[{loc}] 发现 Emoji: {cleaned}")


def audit_doc_strict_v31(data: dict) -> list:
    name = data["title"]
    blocks = data["blocks"]
    tables = data.get("tables") or []
    img_path = data.get("img_path")
    allow_shell = bool(data.get("allow_shell", False))
    min_chars = int(data.get("min_chars", 650))

    if data.get("doc_id") in PROTECTED_DOCS:
        raise RuntimeError(f"[{name}] 命中受保护文档 {data['doc_id']}")
    if img_path and not os.path.exists(img_path):
        raise FileNotFoundError(f"[{name}] 缺失图片: {img_path}")

    blank_streak = max_streak = 0
    for blk in blocks:
        if blk["block_type"] == 2:
            t = "".join(e["text_run"]["content"] for e in blk["text"]["elements"]).strip()
            blank_streak = blank_streak + 1 if t == "" else 0
            max_streak = max(max_streak, blank_streak)
        else:
            blank_streak = 0
    if max_streak < 3:
        raise ValueError(f"[{name}] 缺少末尾连续 3 个空行")

    has_yellow, longs, lens, total_chars = False, [], [], 0
    for idx, blk in enumerate(blocks):
        bt = blk["block_type"]
        if bt in range(3, 12) or bt == 19:
            raise ValueError(f"[{name}] 禁止 Heading 或 Callout 块: type={bt}")
        if bt == 14:
            for e in blk["code"]["elements"]:
                c = e["text_run"]["content"]
                total_chars += len(c)
                check_text_v31(c, f"{name}-代码块{idx+1}", allow_shell_cmds=True)
            continue
        els = blk.get("text", blk.get("bullet", blk.get("ordered", {}))).get("elements", [])
        if not els:
            continue
        y_cnt = 0
        full_txt = ""
        for e in els:
            tr = e["text_run"]
            c = tr["content"]
            if tr.get("text_element_style", {}).get("background_color") == 3:
                has_yellow = True
                y_cnt += 1
            full_txt += c
            check_text_v31(c, f"{name}-块{idx+1}", allow_shell_cmds=allow_shell)
        total_chars += len(full_txt)
        if y_cnt > 1:
            raise ValueError(f"[{name}-块{idx+1}] 单段超过 1 句黄底高亮 ({y_cnt})")
        for sent in re.split(r"[。；]", full_txt):
            s = sent.strip()
            if s:
                lens.append(len(s))
                if len(s) > 40:
                    longs.append((idx + 1, len(s), s))

    if not has_yellow:
        raise ValueError(f"[{name}] 缺少黄色底高亮")
    for t_title, t_rows in tables:
        check_text_v31(t_title, f"{name}-表标题")
        total_chars += len(t_title)
        if max(len(r) for r in t_rows) >= 5:
            raise ValueError(f"[{name}] 表格列数必须 <= 4: {t_title}")
        for ri, row in enumerate(t_rows):
            for ci, cell in enumerate(row):
                ct = "".join(t for t, _ in cell)
                total_chars += len(ct)
                check_text_v31(ct, f"{name}-{t_title}-R{ri}C{ci}")
                if len(ct) > 32:
                    raise ValueError(f"[{name}] 单元格超32字({len(ct)}): {ct}")
    if total_chars < min_chars:
        raise ValueError(f"[{name}] 总字数不足 ({total_chars} < {min_chars})")
    max_s = max(lens) if lens else 0
    print(f"[Audit PASS] 【{name}】块={len(blocks)}, 表={len(tables)}, 字={total_chars}, 句={len(lens)}, 最大={max_s}字, 超40={len(longs)}")
    for bi, sl, st in longs:
        print(f"   [长句 块{bi} ({sl}字)]: {st}")
    return longs


def list_wiki_children(parent_node_token: str | None = None) -> list[dict]:
    _ensure_feishu()
    out, tok = [], ""
    while True:
        q = f"{BASE}/open-apis/wiki/v2/spaces/{SPACE_ID}/nodes?page_size=50"
        if parent_node_token:
            q += f"&parent_node_token={parent_node_token}"
        if tok:
            q += f"&page_token={tok}"
        r = api(q, method="GET")  # noqa: F821
        if r.get("code") != 0:
            raise RuntimeError(f"查询 Wiki 节点失败: {r}")
        out.extend(r.get("data", {}).get("items") or [])
        if not r.get("data", {}).get("has_more"):
            break
        tok = r["data"].get("page_token", "")
    return out


def rename_wiki_node_title(node_token: str, new_title: str) -> None:
    _ensure_feishu()
    r = api(  # noqa: F821
        f"{BASE}/open-apis/wiki/v2/spaces/{SPACE_ID}/nodes/{node_token}/update_title",
        {"title": new_title},
        "POST",
    )
    if r.get("code") != 0:
        raise RuntimeError(f"更新节点标题失败 [{node_token} -> {new_title}]: {r}")
    time.sleep(0.35)


def resolve_or_reuse_child_node(
    parent_node_token: str, title: str, legacy_node_token: str | None = None, legacy_titles: tuple[str, ...] = ()
) -> tuple[str, str]:
    _ensure_feishu()
    kids = list_wiki_children(parent_node_token)
    for it in kids:
        if it.get("title") == title:
            return it["obj_token"], it["node_token"]
    for it in kids:
        if (legacy_node_token and it.get("node_token") == legacy_node_token) or (it.get("title") in legacy_titles):
            rename_wiki_node_title(it["node_token"], title)
            return it["obj_token"], it["node_token"]
    return find_or_create_child_node(parent_node_token, title)


def find_or_create_child_node(parent_node_token: str, title: str) -> tuple[str, str]:
    _ensure_feishu()
    for it in list_wiki_children(parent_node_token):
        if it.get("title") == title:
            return it["obj_token"], it["node_token"]
    rc = api(  # noqa: F821
        f"{BASE}/open-apis/wiki/v2/spaces/{SPACE_ID}/nodes",
        {"obj_type": "docx", "node_type": "origin", "parent_node_token": parent_node_token, "title": title},
        "POST",
    )
    if rc.get("code") != 0:
        raise RuntimeError(f"创建子节点失败 [{title}]: {rc}")
    nd = rc["data"]["node"]
    time.sleep(0.5)
    return nd["obj_token"], nd["node_token"]


def get_doc_raw_content(doc_id: str) -> str:
    _ensure_feishu()
    r = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/raw_content", method="GET")  # noqa: F821
    if r.get("code") != 0:
        raise RuntimeError(f"读取 raw_content 失败 ({doc_id}): {r}")
    return r.get("data", {}).get("content", "")


def clear_doc_all(doc_id: str) -> bool:
    _ensure_feishu()
    if doc_id in PROTECTED_DOCS:
        raise RuntimeError(f"FATAL SAFETY BLOCK: ATTEMPTED TO CLEAR PROTECTED DOC {doc_id}")
    for _ in range(40):
        r = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children?page_size=500", method="GET")  # noqa: F821
        if r.get("code") != 0:
            break
        items = r.get("data", {}).get("items") or []
        if not items:
            return True
        api(  # noqa: F821
            f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children/batch_delete",
            {"start_index": 0, "end_index": min(len(items), 150)},
            "DELETE",
        )
        time.sleep(0.3)
    return False


def insert_image_block(doc_id: str, png_path: str) -> bool:
    _ensure_feishu()
    if not os.path.exists(png_path):
        raise FileNotFoundError(f"图片文件不存在: {png_path}")
    r1 = api(  # noqa: F821
        f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children",
        {"children": [{"block_type": 27, "image": {}}], "index": -1},
        "POST",
    )
    if r1.get("code") != 0:
        raise RuntimeError(f"创建 image block 失败: {r1}")
    blk_id = r1["data"]["children"][0]["block_id"]
    time.sleep(0.2)
    tok_s = _shared_tok()  # noqa: F821
    out = subprocess.check_output(
        [
            "curl", "-sS", "-X", "POST", f"{BASE}/open-apis/drive/v1/medias/upload_all",
            "-H", f"Authorization: Bearer {tok_s}",
            "-F", f"file_name={os.path.basename(png_path)}",
            "-F", "parent_type=docx_image",
            "-F", f"parent_node={blk_id}",
            "-F", f"size={os.path.getsize(png_path)}",
            "-F", f"file=@{png_path};type=image/png",
        ],
        timeout=120,
    ).decode("utf-8")
    r2 = json.loads(out)
    if r2.get("code") != 0:
        raise RuntimeError(f"上传 image media 失败: {r2}")
    time.sleep(0.2)
    r3 = api(  # noqa: F821
        f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{blk_id}",
        {"replace_image": {"token": r2["data"]["file_token"]}},
        "PATCH",
    )
    if r3.get("code") != 0:
        raise RuntimeError(f"replace_image 失败: {r3}")
    return True


def write_document_payload(doc_id: str, blocks: list, tables: list, img_path: str | None = None) -> tuple[int, int]:
    _ensure_feishu()
    if doc_id in PROTECTED_DOCS:
        raise RuntimeError(f"FATAL SAFETY BLOCK: WRITE ATTEMPT ON {doc_id}")
    clear_doc_all(doc_id)
    done, fail = 0, 0
    for i in range(0, len(blocks), 40):
        ch = blocks[i : i + 40]
        r = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {"children": ch, "index": -1}, "POST")  # noqa: F821
        if r.get("code") == 0:
            done += len(ch)
        else:
            for blk in ch:
                r2 = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {"children": [blk], "index": -1}, "POST")  # noqa: F821
                if r2.get("code") == 0:
                    done += 1
                else:
                    fail += 1
                    print(f"  [!] 写入单块失败: {r2}")
        time.sleep(0.25)

    for idx_t, (t_title, t_rows) in enumerate(tables):
        t_title_block = make_para_block([make_text_run(t_title, bold=True)])
        r_t = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {"children": [t_title_block], "index": -1}, "POST")  # noqa: F821
        if r_t.get("code") == 0:
            done += 1
        else:
            fail += 1
        d = Desc()  # noqa: F821
        root = d.add({"t": "table", "rows": t_rows})
        r_tb = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/descendant", {"children_id": [root], "descendants": d.d}, "POST")  # noqa: F821
        if r_tb.get("code") == 0:
            done += 1
        else:
            fail += 1
            print(f"  [!] 表格写入失败 ({t_title}): {r_tb}")
        if idx_t == 0 and img_path:
            insert_image_block(doc_id, img_path)
            done += 1
        time.sleep(0.25)

    if not tables and img_path:
        insert_image_block(doc_id, img_path)
        done += 1
    return done, fail


def verify_document_online(doc_id: str, doc_name: str, expected_tables: int, has_img: bool, allow_shell: bool = False, min_chars: int = 600) -> dict:
    _ensure_feishu()
    items = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children?page_size=500", method="GET")["data"].get("items") or []  # noqa: F821
    if [blk for blk in items if blk.get("block_type") in range(3, 12)] or [blk for blk in items if blk.get("block_type") == 19]:
        raise ValueError(f"[{doc_name}] 违规 Heading 或 Callout 块")
    if any(blk.get("block_type") in (27, 31) for blk in items[:6]):
        raise ValueError(f"[{doc_name}] 前 6 块中违规出现表格或图片")
    empties = [
        i for i, blk in enumerate(items)
        if blk.get("block_type") == 2 and "".join(e.get("text_run", {}).get("content", "") for e in blk.get("text", {}).get("elements", [])).strip() == ""
    ]
    if not any(empties[i + 1] == empties[i] + 1 and empties[i + 2] == empties[i] + 2 for i in range(len(empties) - 2)):
        raise ValueError(f"[{doc_name}] 未检测到连续 3 个空文本块")
    tbls = [blk for blk in items if blk.get("block_type") == 31]
    imgs = [blk for blk in items if blk.get("block_type") == 27]
    if len(tbls) < expected_tables or (has_img and len(imgs) < 1):
        raise ValueError(f"[{doc_name}] 表格/图片不符: tbl={len(tbls)}/{expected_tables}, img={len(imgs)}")
    raw = get_doc_raw_content(doc_id)
    if len(raw) < min_chars:
        raise ValueError(f"[{doc_name}] 回读内容过短: {len(raw)} < {min_chars}")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    body = "\n".join(lines[1:]) if len(lines) > 1 else raw
    check_text_v31(body, f"在线回读-{doc_name}", allow_shell_cmds=allow_shell)
    return {
        "doc_name": doc_name, "doc_id": doc_id, "blocks_count": len(items),
        "tables_count": len(tbls), "images_count": len(imgs), "raw_chars": len(raw),
    }

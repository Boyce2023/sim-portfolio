# -*- coding: utf-8 -*-
"""Strict V23.0 local and online Feishu readback validator."""
import os
import re
from v23_generators.v23_common import BASE, api, fetch_all_doc_blocks, IMMUTABLE_DOCS

BANNED_PUNC_V23 = ["**", "—", "–", "——", "~", "→", ";", "；", "!", "！"]
TRAD_CHARS_V23 = set(
    "體門檻實盤證偽邏輯順優擴虧損筆數據檢驗過濾開漲買賣勝級線點倉單銀頭嚴條發這個對時間長"
    "傳統紀錄統計雙負際確離顯範結構網圖註釋寫讀組應備權數設調選擇篩"
)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
OLD_PCT_WORDING_RE = re.compile(r"(?:赚|亏|涨|跌|正|负)(?:超|破|至|幅)?\s*\d+(?:\.\d+)?%")
XF_RE = re.compile(r"\bXF\d+[a-zA-Z0-9_]*")

BANNED_WORDS_V23 = sorted({
    "千万封顶", "百万封顶", "百万起", "千万单利", "cap10m",
    "s_1to2", "s_high", "s_20cm_deepopen", "s_4to5", "s_fund", "s_fangong",
    "s_3to4", "s_2to3", "s_pry", "s_prior", "s_quant",
    "fb20_cln", "inst_dt", "P3_S2C_STierReserveOnly", "R_sen20_lt40",
    "dd20_pre", "dd60_pre", "dd20", "dd60", "pos20", "obc", "CLV", "Elo",
    "bias_ma5", "r1_tminus1", "upper_shadow_t0", "stack_c50_avg",
    "m4_4way_bl15", "m2_pair_cold45_d15", "m1_causal_cold_drop40_t0",
    "E4_DtDefer", "is_dt_exact", "pos750", "zt10", "af03", "T0_TAPE", "Trig_Pol11",
    "Dual-Scissors", "Preempt_V22", "EmptyFill_Last", "Base_Tape17", "Base_Union22",
    "Real_Dual_50_50", "H5_CLOSE", "MA5_CLOSE", "TRAIL6", "TOX_STRICT_RE", "OPERATEDEPT_CODE",
    "策略文档", "铁律", "闭环", "范式", "跃迁", "重塑", "颠覆", "矩阵", "全景", "硬核",
    "标尺", "试金石", "胜负手", "王牌", "天花板", "抓手", "撬动", "铁证", "命门", "法典", "宪法",
    "星辰大海", "皇冠明珠", "飞轮", "赋能", "D8", "D15", "SSOT", "绞肉机", "法医", "五板策略", "脚本",
    "交叉核对后", "核对结果", "本次", "这次", "新发现", "迁自", "搬来", "原样保留", "重跑", "重算",
})

# 11 English terms that MUST carry Chinese parenthetical explanation
GLOSSARY_11 = [
    ("PIT", "PIT（点时点）"),
    ("OOS", "OOS（样本外）"),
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


def check_text_v23(txt: str, loc: str):
    for p in BANNED_PUNC_V23:
        if p in txt:
            raise ValueError(f"[{loc}] 违规标点 '{p}': {txt}")
    # Strip valid numeric minus signs (e.g. -18.49%, -3.0) and verify zero stray '-' hyphens
    stripped_neg = re.sub(r"(?<![A-Za-z0-9])-\d+(?:\.\d+)?", "", txt)
    if "-" in stripped_neg:
        raise ValueError(f"[{loc}] 发现违规连字符 '-': {txt}")
    m_old = OLD_PCT_WORDING_RE.search(txt)
    if m_old:
        raise ValueError(f"[{loc}] 旧版百分比措辞 '{m_old.group(0)}': {txt}")
    for w in BANNED_WORDS_V23:
        if w in txt:
            raise ValueError(f"[{loc}] 禁用词或代码变量 '{w}': {txt}")
    m_xf = XF_RE.search(txt)
    if m_xf:
        raise ValueError(f"[{loc}] 代码因子编号 '{m_xf.group(0)}': {txt}")
    if re.search(r"\bIS\b", txt):
        raise ValueError(f"[{loc}] 英文简称 IS 请改写为样本内: {txt}")
    for eng, required in GLOSSARY_11:
        tmp = txt.replace(required, "")
        if re.search(rf"\b{re.escape(eng)}\b", tmp):
            raise ValueError(f"[{loc}] '{eng}' 未附中文标注 '{required}': {txt}")
    trad = [ch for ch in txt if ch in TRAD_CHARS_V23]
    if trad:
        raise ValueError(f"[{loc}] 发现繁体字 {trad}: {txt}")
    if EMOJI_RE.search(txt):
        raise ValueError(f"[{loc}] 发现 Emoji: {txt}")


def audit_payload_v23(data: dict, allow_placeholder: bool = False) -> list[tuple[int, int, str]]:
    name, blocks, tables = data["title"], data["blocks"], data["tables"]
    check_text_v23(name, f"{name}-文档标题")
    if data.get("doc_id") in IMMUTABLE_DOCS:
        raise RuntimeError(f"[{name}] 命中受保护文档 {data.get('doc_id')}")
    imgs = data.get("img_paths") or ([data["img_path"]] if data.get("img_path") else [])
    for p in imgs:
        if p and not os.path.exists(p):
            raise FileNotFoundError(f"[{name}] 缺失图表文件: {p}")

    if allow_placeholder:
        for idx, b in enumerate(blocks):
            els = b.get("text", {}).get("elements", [])
            for e in els:
                check_text_v23(e["text_run"]["content"], f"{name}-块{idx+1}")
        print(f"[Audit V23 PASS Placeholder] 【{name}】块={len(blocks)}")
        return []

    blank_streak = max_streak = 0
    for b in blocks:
        if b["block_type"] == 2:
            t = "".join(e["text_run"]["content"] for e in b["text"]["elements"]).strip()
            blank_streak = blank_streak + 1 if t == "" else 0
            max_streak = max(max_streak, blank_streak)
        else:
            blank_streak = 0
    if max_streak < 3:
        raise ValueError(f"[{name}] 缺少末尾连续 3 个空行")

    has_yellow, longs, total_chars = False, [], 0
    for idx, b in enumerate(blocks):
        bt = b["block_type"]
        if bt in range(3, 12) or bt == 19:
            raise ValueError(f"[{name}] 禁止 Heading 或 Callout 块: type={bt}")
        els = b.get("text", b.get("bullet", b.get("ordered", {}))).get("elements", [])
        y_cnt, full_txt = 0, ""
        for e in els:
            tr = e["text_run"]
            c = tr["content"]
            if tr.get("text_element_style", {}).get("background_color") == 3:
                has_yellow = True
                y_cnt += 1
            full_txt += c
            check_text_v23(c, f"{name}-块{idx+1}")
        total_chars += len(full_txt)
        if y_cnt > 1:
            raise ValueError(f"[{name}-块{idx+1}] 单段超过 1 句黄底高亮 ({y_cnt})")
        for sent in re.split(r"[。；]", full_txt):
            s = sent.strip()
            if s and len(s) > 40:
                longs.append((idx + 1, len(s), s))

    if not has_yellow:
        raise ValueError(f"[{name}] 缺少黄色底高亮")
    for t_title, t_rows in tables:
        check_text_v23(t_title, f"{name}-表标题")
        total_chars += len(t_title)
        max_cols = max(len(r) for r in t_rows)
        if max_cols > 5:
            raise ValueError(f"[{name}] 表格列数超 5 列 ({max_cols}): {t_title}")
        for ri, row in enumerate(t_rows):
            for ci, cell in enumerate(row):
                ct = "".join(t for t, _ in cell)
                total_chars += len(ct)
                check_text_v23(ct, f"{name}-{t_title}-R{ri}C{ci}")
                if len(ct) > 36:
                    raise ValueError(f"[{name}] 单元格超36字({len(ct)}): {ct}")

    if total_chars < 600:
        raise ValueError(f"[{name}] 总字数不足 ({total_chars} < 600)")
    print(f"[Audit V23 PASS] 【{name}】块={len(blocks)}, 表={len(tables)}, 字={total_chars}, 超40字={len(longs)}")
    for bi, sl, st in longs:
        print(f"   [长句 块{bi} ({sl}字)]: {st}")
    return longs


def verify_online_v23(doc_id: str, doc_name: str, expected_tables: int, expected_imgs: int = 0, allow_placeholder: bool = False) -> dict:
    items = fetch_all_doc_blocks(doc_id)
    if any(b.get("block_type") in range(3, 12) or b.get("block_type") == 19 for b in items):
        raise ValueError(f"[线上-{doc_name}] 违规 Heading 或 Callout 块")
    raw = api(f"{BASE}/open-apis/docx/v1/documents/{doc_id}/raw_content", method="GET").get("data", {}).get("content", "")
    check_text_v23(raw, f"线上回读-{doc_name}")

    tbls = [b for b in items if b.get("block_type") == 31]
    imgs = [b for b in items if b.get("block_type") == 27]
    for tb in tbls:
        cs = (tb.get("table") or {}).get("property", {}).get("column_size", 0)
        if cs > 5:
            raise ValueError(f"[线上-{doc_name}] 线上表格列数超 5 列 ({cs})")
    for bi, blk in enumerate(items):
        els = blk.get("text", blk.get("bullet", blk.get("ordered", {}))).get("elements", [])
        yc = sum(1 for e in els if (e.get("text_run") or {}).get("text_element_style", {}).get("background_color") == 3)
        if yc > 1:
            raise ValueError(f"[线上-{doc_name}] 线上块 {bi+1} 超 1 句黄底高亮 ({yc})")
    if allow_placeholder:
        if len(raw.strip()) < 10:
            raise ValueError(f"[线上-{doc_name}] 占位说明过短")
        print(f"  [+] [{doc_name}] 线上占位核验通过: 块={len(items)}, 字符={len(raw)}")
        return {"doc_name": doc_name, "doc_id": doc_id, "blocks_count": len(items), "tables_count": len(tbls), "images_count": len(imgs), "raw_chars": len(raw)}

    if any(b.get("block_type") in (27, 31) for b in items[:6]):
        raise ValueError(f"[线上-{doc_name}] 前 6 块中违规出现表格或图片")
    empties = [i for i, b in enumerate(items) if b.get("block_type") == 2 and "".join(e.get("text_run", {}).get("content", "") for e in b.get("text", {}).get("elements", [])).strip() == ""]
    if not any(empties[i+1] == empties[i]+1 and empties[i+2] == empties[i]+2 for i in range(len(empties)-2)):
        raise ValueError(f"[线上-{doc_name}] 未检测到连续 3 个空文本块")
    if len(tbls) < expected_tables or len(imgs) < expected_imgs:
        raise ValueError(f"[线上-{doc_name}] 表格/图片不符: tbl={len(tbls)}/{expected_tables}, img={len(imgs)}/{expected_imgs}")
    if len(raw) < 600:
        raise ValueError(f"[线上-{doc_name}] 回读内容过短: {len(raw)}")
    print(f"  [+] [{doc_name}] 线上回读通过: 块={len(items)}, 表={len(tbls)}, 图={len(imgs)}, 字符={len(raw)}")
    return {"doc_name": doc_name, "doc_id": doc_id, "blocks_count": len(items), "tables_count": len(tbls), "images_count": len(imgs), "raw_chars": len(raw)}

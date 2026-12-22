#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 4 (Research-Grade 1600px 5-Col Native Layout v2.3): Full Name(CODE), ALL L1/L3 folded=True, cell bold preserved, zero Top-5, zero returns."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
US_OPS_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(US_OPS_DIR)))
sys.path.insert(0, os.path.join(REPO_ROOT, "news-dashboard"))
import feishu_wiki as fw  # type: ignore

R = fw._run
OUT_DIR = os.path.join(REPO_ROOT, "sim-portfolio/data/us_mainline_master")
MASTER_JSON = os.path.join(OUT_DIR, "us_l3_core_pools_latest.json")
WIKI_MAP_JSON = os.path.join(OUT_DIR, "us_feishu_books_registry.json")

SPACE_ID = "7681220535547743183"
TRACK_ROOT_NODE = "G22mwLW8wi0TfnkfolEcLvZ9nXb"
PROTECTED_STRATEGY_NODE = "DgCZwPvZxiU5n1kQgldcLfFunHe"
COL_WIDTHS = [180, 200, 440, 400, 380]  # Exact 1600px 5-col spec from research A-share Robotics/Consumer!

FULL_NAME_OVERRIDES = {
    "NVDA": "Nvidia", "AMD": "AMD", "AVGO": "Broadcom", "TSM": "TSMC", "ASML": "ASML",
    "MSFT": "Microsoft", "GOOG": "Alphabet", "AMZN": "Amazon", "META": "Meta Platforms",
    "AAPL": "Apple", "TSLA": "Tesla", "NFLX": "Netflix", "LLY": "Eli Lilly", "NVO": "Novo Nordisk",
    "SPCX": "SpaceX", "KSPI": "Kaspi.kz", "NGG": "National Grid", "IRM": "Iron Mountain",
    "BAM": "Brookfield Asset Mgmt", "BN": "Brookfield Corp", "LLYVK": "Liberty Live",
    "FWONK": "Formula One", "MFG": "Mizuho Financial", "SMFG": "Sumitomo Mitsui",
    "MUFG": "Mitsubishi UFJ", "BABA": "Alibaba", "PDD": "PDD Holdings", "JD": "JD.com",
    "TCOM": "Trip.com", "NTES": "NetEase", "BIDU": "Baidu", "BILI": "Bilibili", "HTHT": "H World",
    "BEKE": "KE Holdings", "FUTU": "Futu", "YMM": "Full Truck Alliance", "BZ": "Kanzhun",
    "EDU": "New Oriental", "TAL": "TAL Education", "TME": "Tencent Music", "VIPS": "Vipshop",
    "YUM": "Yum Brands", "HSAI": "Hesai", "ONC": "BeOne Medicines", "LEGN": "Legend Biotech", "ATAT": "Atour",
    "000660.KS": "SK Hynix", "005930.KS": "Samsung Electronics", "6146.T": "Disco",
    "6857.T": "Advantest", "8035.T": "Tokyo Electron", "7735.T": "SCREEN",
    "6920.T": "Lasertec", "4062.T": "Ibiden", "4186.T": "Tokyo Ohka Kogyo",
    "4063.T": "Shin-Etsu Chemical", "2802.T": "Ajinomoto", "7741.T": "HOYA",
    "285A.T": "Kioxia", "6981.T": "Murata", "7011.T": "Mitsubishi Heavy",
    "5803.T": "Fujikura", "6501.T": "Hitachi", "6861.T": "Keyence", "6954.T": "Fanuc",
    "6324.T": "Harmonic Drive", "6273.T": "SMC", "4568.T": "Daiichi Sankyo",
    "4519.T": "Chugai Pharma", "7733.T": "Olympus", "4543.T": "Terumo",
    "7974.T": "Nintendo", "9983.T": "Fast Retailing", "2317.TW": "Hon Hai 鸿海",
    "2382.TW": "Quanta 广达", "6669.TW": "Wiwynn 纬颖", "2345.TW": "Accton 智邦",
    "2454.TW": "MediaTek 联发科", "2308.TW": "Delta 台达电", "3017.TW": "AVC 奇鋐",
    "2383.TW": "EMC 台光电", "267260.KS": "HD Hyundai Electric",
    "012450.KS": "Hanwha Aerospace", "373220.KS": "LG Energy Solution",
    "0981.HK": "SMIC 中芯国际", "1810.HK": "Xiaomi 小米", "3750.HK": "CATL 宁德时代",
    "1211.HK": "BYD 比亚迪", "2359.HK": "WuXi AppTec 药明康德", "2269.HK": "WuXi Bio 药明生物",
    "1548.HK": "GenScript 金斯瑞", "9926.HK": "Akeso 康方生物", "1801.HK": "Innovent 信达生物",
    "0700.HK": "Tencent 腾讯", "2899.HK": "Zijin Mining 紫金矿业", "3690.HK": "Meituan 美团",
    "9992.HK": "Pop Mart 泡泡玛特", "6181.HK": "Laopu Gold 老铺黄金", "0388.HK": "HKEX 港交所",
    "RO.SW": "Roche", "LONN.SW": "Lonza", "ABBN.SW": "ABB", "CFR.SW": "Richemont",
    "NESN.SW": "Nestle", "MC.PA": "LVMH", "RMS.PA": "Hermes", "OR.PA": "L'Oreal",
    "SU.PA": "Schneider Electric", "LR.PA": "Legrand", "SAF.PA": "Safran", "AIR.PA": "Airbus",
    "DIM.PA": "Sartorius Stedim", "EL.PA": "EssilorLuxottica", "DSY.PA": "Dassault Systemes",
    "AI.PA": "Air Liquide", "ENR.DE": "Siemens Energy", "SIE.DE": "Siemens",
    "IFX.DE": "Infineon", "RHM.DE": "Rheinmetall", "SHL.DE": "Siemens Healthineers",
    "ADS.DE": "Adidas", "MUV2.DE": "Munich Re", "ALV.DE": "Allianz", "ASM.AS": "ASM International",
    "BESI.AS": "BE Semiconductor", "ADYEN.AS": "Adyen", "RR.L": "Rolls-Royce",
    "BA.L": "BAE Systems", "GLEN.L": "Glencore", "ANTO.L": "Antofagasta", "LSEG.L": "LSEG",
    "PRY.MI": "Prysmian", "ITX.MC": "Inditex", "ATCO-A.ST": "Atlas Copco", "LYC.AX": "Lynas Rare Earths",
    "D05.SI": "DBS Group",
}

STRIP_PATTERNS = [
    r"\s*\([^)]*(?:Delaware|New|Japan|NEW|REIT|FPO|ADR)[^)]*\).*$",
    r"\s+New York Registry Shares.*$",
    r"\s+American Depositor(?:y|ies|y)? Share(?:s)?.*$",
    r"\s+American Depositary (?:Shares|Receipts).*$",
    r"\s+Spon(?:o)?s(?:o)?red ADR.*$", r"\s+Unsponsored.*$",
    r"\s+Class\s+[A-Z]\s+(?:Common|Ordinary|Limited Voting|Subordinate Voting|Multiple Voting|Voting|Non-Voting).*$",
    r"\s+Series\s+[A-Z]\b.*$", r"\s+Common\s+Stock.*$", r"\s+Common\s+Shares.*$",
    r"\s+Ordinary\s+Share(?:s)?.*$", r"\s+Registered\s+Shares.*$",
    r"\s+Depositary\s+Shares.*$", r"\s+Voting\s+Shares.*$",
    r"\s+ADS$", r"\s+ADR$", r"\s+REIT$", r"\s+FPO.*$", r"\s+ORD\s+\d+P.*$", r"\s+Class\s+[A-Z]$",
    r",?\s+(?:Inc|Incorporated|Corp|Corporation|Ltd|Limited|PLC|N\.V|S\.A|AG|SE|AB|ASA|Co|Company|Holdings?|Group|Partners|LP|L\.P|LLC|NV|SA)\.?\b$",
]

PLAIN_REPL = {
    "生态": "体系", "引擎": "工具", "底座": "基础", "底盘": "基础", "闭环": "打通", "抓手": "切入点",
    "赋能": "助力", "排雷": "防伪", "铁律": "硬规则", "铁证": "实证", "落盘": "写入", "冒烟": "测试",
    "SSOT": "深研", "D8": "估值口径", "D15": "回测口径", "—": "，", "——": "，", "!": "。", "！": "。", "→": "至",
}
BOLD_TOKEN_RE = re.compile(r"(真一供|深研证伪|蹭概念警戒|二供对照|深研\s*T[1-4]|定级\s*T[1-4]|客户：|真营收：|风险：|验证：|财报：|定位：)")


def clean(s: str) -> str:
    t = str(s or "").strip()
    for k, v in PLAIN_REPL.items():
        if k in t:
            t = t.replace(k, v)
    t = re.sub(r"(?<=[\u4e00-\u9fff0-9])\s*-\s*(?=[\u4e00-\u9fff0-9])", "至", t)
    return t.replace("$", "").strip()


def clean_full_name(tk: str, s: dict) -> str:
    if tk in FULL_NAME_OVERRIDES:
        return FULL_NAME_OVERRIDES[tk]
    nm = re.sub(r"\s+", " ", str(s.get("name") or tk)).strip()
    nm = re.sub(r"^Joint Stock Company\s+", "", nm, flags=re.IGNORECASE)
    for _ in range(5):
        prev = nm
        for pat in STRIP_PATTERNS:
            nm = re.sub(pat, "", nm, flags=re.IGNORECASE).strip(" ,.-")
        if nm == prev:
            break
    if nm.isupper() and len(nm) > 5:
        nm = nm.title()
    return nm or tk


def name_with_code(tk: str, s: dict) -> str:
    return f"{clean_full_name(tk, s)}({tk})"


def fmt_mc(v: Any) -> str:
    if v is None:
        return "待补"
    x = float(v)
    return f"{x / 1000:.2f}T" if x >= 1000 else (f"{x:.0f}B" if x >= 100 else f"{x:.1f}B")


def rich_runs(text: str) -> list[dict]:
    """Preserve selective bold runs inside wide cells for rapid executive scanning."""
    txt = clean(text)
    if not txt:
        return [R("")]
    parts = BOLD_TOKEN_RE.split(txt)
    runs: list[dict] = []
    for p in parts:
        if not p:
            continue
        if BOLD_TOKEN_RE.fullmatch(p):
            col = 1 if ("证伪" in p or "T4" in p) else (2 if "警戒" in p else None)
            runs.append(R(p, bold=True, color=col))
        else:
            runs.append(R(p))
    return runs or [R(txt)]


def count_blue_blocks(doc_id: str) -> tuple[int, int]:
    blue, cmts, pt = 0, 0, None
    while True:
        u = f"/docx/v1/documents/{doc_id}/blocks?page_size=500" + (f"&page_token={pt}" if pt else "")
        d = (fw.api(u, method="GET") or {}).get("data") or {}
        for b in d.get("items") or []:
            ek = next((k for k in ("text", "heading1", "heading2", "heading3", "bullet") if k in b), None)
            if not ek:
                continue
            for e in b[ek].get("elements") or []:
                st = (e.get("text_run") or {}).get("text_element_style") or {}
                if st.get("text_color") in (4, 5) or st.get("underline"):
                    blue += 1
                if st.get("comment_ids"):
                    cmts += len(st["comment_ids"])
        if not d.get("has_more"):
            break
        pt = d.get("page_token")
    return blue, cmts


def make_pool_descendant(p: dict, stocks: dict, uid_prefix: str) -> tuple[list[str], list[dict]]:
    """Collapsible bullet (folded=True) -> (gray AI verdict + 1600px 5-col research-grade table with cell bold)."""
    cnt = [0]
    def nid() -> str:
        cnt[0] += 1
        return f"{uid_prefix}_{cnt[0]}"

    tks = p["tickers"]
    hdr_tks = "、".join(name_with_code(t, stocks[t]) for t in tks)
    pname = clean(p["pool_name"]).replace("(25B+)", "").strip()
    if p.get("pool_tier") == "MATURE_25B":
        pname += "(25B+)"

    bid = nid()
    kids: list[str] = []
    desc: list[dict] = []

    verdict = clean(p.get("pool_verdict_cn") or "")
    if verdict:
        vid = nid()
        kids.append(vid)
        desc.append({"block_id": vid, "block_type": 2, "text": {"elements": [R(f"AI初判：{verdict}", color=7)]}})

    # Row specs: each cell is a list of paragraphs (each paragraph is a list of text_run elements)
    rows_paras: list[list[list[list[dict]]]] = [[
        [[R("标的与市值", bold=True)]],
        [[R("赛道卡位与瓶颈", bold=True)]],
        [[R("主业结构、核心产品与客户壁垒", bold=True)]],
        [[R("盈利质量、关键风险与验证节点", bold=True)]],
        [[R("经营阶段、财报体量与买方定位", bold=True)]],
    ]]
    for idx, tk in enumerate(tks, 1):
        s = stocks[tk]
        r5 = s.get("rich_5col") or {}
        # Col 1 (180px): Line 1 = Bold Full Name(CODE) + badge; Line 2 = USD mcap (gray)
        c1_l1 = [R(f"{idx}. {name_with_code(tk, s)}", bold=True)]
        if s.get("is_held"):
            c1_l1.append(R(" [持]", bold=True, color=1))
        elif s.get("tier_tag") in ("PROMOTED_1B_5B", "PROMOTED_03B_1B"):
            c1_l1.append(R(" [小]", color=7))
        c1_l2 = [R(f"市值 {fmt_mc(s.get('mcap_b'))}", color=7)]

        c2_txt = r5.get("col2_pos") or f"{s.get('supply_role_tag', '二供对照')} · {s.get('role_reason_cn') or s.get('bottleneck_or_moat_cn') or ''}"
        c3_txt = r5.get("col3_biz") or f"{s.get('what_it_does_cn') or ''}｜{s.get('bottleneck_or_moat_cn') or ''}"
        c4_txt = r5.get("col4_qual") or f"{s.get('key_watch_or_trap_cn') or ''}｜财报{s.get('next_earnings_date') or '待定'}"
        c5_txt = r5.get("col5_fin") or f"PE {s.get('pe_ttm') or '无'}｜V4 {s.get('v4_score') or '无'}｜深研{s.get('research_ssot_tier') or '待覆盖'}"

        rows_paras.append([
            [c1_l1, c1_l2],
            [rich_runs(c2_txt)],
            [rich_runs(c3_txt)],
            [rich_runs(c4_txt)],
            [rich_runs(c5_txt)],
        ])

    tid = nid()
    kids.append(tid)
    cell_ids: list[str] = []
    tbl_nodes: list[dict] = []
    for row_cells in rows_paras:
        for cell_paras in row_cells:
            cid = nid()
            p_ids = []
            for p_runs in cell_paras:
                pid_blk = nid()
                p_ids.append(pid_blk)
                tbl_nodes.append({"block_id": pid_blk, "block_type": 2, "text": {"elements": p_runs, "style": {}}})
            cell_ids.append(cid)
            tbl_nodes.append({"block_id": cid, "block_type": 32, "table_cell": {}, "children": p_ids})

    desc.insert(0, {
        "block_id": bid, "block_type": 12,
        "bullet": {"elements": [R(f"{pname}：", bold=True), R(hdr_tks)], "style": {"folded": True}},
        "children": kids,
    })
    desc.append({
        "block_id": tid, "block_type": 31,
        "table": {"property": {"row_size": len(rows_paras), "column_size": 5, "header_row": True, "column_width": COL_WIDTHS}},
        "children": cell_ids,
    })
    desc.extend(tbl_nodes)
    return [bid], desc


def publish_book(bk: dict, doc_id: str, pools: dict, stocks: dict) -> dict:
    bk_id = bk["book_id"]
    bk_pools = [p for p in pools.values() if p["book_id"] == bk_id and p["count"] > 0]
    by_l1: dict[str, list[dict]] = {}
    for p in bk_pools:
        by_l1.setdefault(p["l1_name"], []).append(p)

    total_tks = sum(p["count"] for p in bk_pools)
    n_t1 = sum(1 for p in bk_pools for t in p["tickers"] if stocks[t].get("supply_role_tag") == "真一供")
    n_sm = sum(len(p.get("promoted_1b_5b") or []) + len(p.get("promoted_03b_1b") or []) for p in bk_pools)
    n_gl = sum(len(p.get("global_nodes") or []) for p in bk_pools)
    held_all = [name_with_code(t, stocks[t]) for p in bk_pools for t in (p.get("held_tickers") or [])]

    assert fw.clear_doc(doc_id), f"clear_doc failed {doc_id}"
    held_s = f"｜持仓：{'、'.join(held_all)}" if held_all else ""
    top_line = f"口径截至 2026年12月21日｜V2.2 全球不对称精拆（1600px 五列深研宽表）：覆盖 {len(by_l1)} 个一级赛道、{len(bk_pools)} 个细池、{total_tks} 只核心股（真一供 {n_t1} / 前沿小股 {n_sm} / 跨市场龙头 {n_gl}）｜非美市值按现汇折算美元，基准 ETF {bk['bench_etf']}{held_s}｜所有目录默认收纳，点击展开对应赛道与细池"
    fw.append_blocks(doc_id, [fw.text(R(clean(top_line), color=7))])

    pools_ok = 0
    h2_ids: list[str] = []
    for l1_idx, (l1_name, plist) in enumerate(by_l1.items(), 1):
        hr = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {
            "children": [{"block_type": 4, "heading2": {"elements": [R(clean(l1_name))], "style": {"folded": True}}}],
            "index": -1,
        })
        if hr.get("code") == 0:
            items = (hr.get("data") or {}).get("children") or []
            if items:
                h2_ids.append(items[0]["block_id"])
        time.sleep(0.18)

        for p_idx, p in enumerate(plist, 1):
            c_ids, desc = make_pool_descendant(p, stocks, f"b{l1_idx}p{p_idx}")
            res = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{doc_id}/descendant", {"children_id": c_ids, "index": -1, "descendants": desc})
            if res.get("code") == 0:
                pools_ok += 1
            else:
                print(f"  [ERR] pool {p['pool_id']}: {res.get('code')} {str(res.get('msg'))[:120]}")
            time.sleep(0.22)

    for hid in h2_ids:
        fw.api(f"/docx/v1/documents/{doc_id}/blocks/{hid}", {"update_text_style": {"style": {"folded": True}, "fields": [3]}}, method="PATCH")
        time.sleep(0.1)

    return {"pools_expected": len(bk_pools), "pools_ok": pools_ok, "stocks": total_tks, "l1_folded": len(h2_ids)}


def main() -> None:
    with open(MASTER_JSON, encoding="utf-8") as f:
        master = json.load(f)
    r = fw.api(f"/wiki/v2/spaces/{SPACE_ID}/nodes?page_size=50&parent_node_token={TRACK_ROOT_NODE}", method="GET")
    assert r.get("code") == 0, f"list track children failed: {r}"
    existing = {x["title"]: x for x in (r.get("data") or {}).get("items") or []}

    only_books = set()
    if "--books" in sys.argv:
        only_books = {x.strip().upper() for x in sys.argv[sys.argv.index("--books") + 1].split(",") if x.strip()}
    registry: dict = json.load(open(WIKI_MAP_JSON, encoding="utf-8")) if os.path.exists(WIKI_MAP_JSON) else {"space_id": SPACE_ID, "root_node_token": TRACK_ROOT_NODE, "books": {}}
    registry["updated_at"] = "2026-12-21"
    registry["layout_version"] = "research_1600px_5col_folded_fullname_v23"
    books_reg: dict = registry.setdefault("books", {})

    for bk in sorted(master["books"], key=lambda x: x["priority"]):
        if only_books and bk["book_id"] not in only_books:
            continue
        title = bk["title"]
        nd = existing[title]
        nt, obj = nd["node_token"], nd["obj_token"]
        assert nt != PROTECTED_STRATEGY_NODE, "SAFETY STOP: touched 选股总览!"
        blue, cmts = count_blue_blocks(obj)
        if blue > 0 or cmts > 0:
            print(f"[DUAL_GUARD_SKIP] {title} has blue={blue}, cmts={cmts}; refusing overwrite!")
            continue
        t0 = time.time()
        st = publish_book(bk, obj, master["pools"], master["stocks"])
        ok = st["pools_ok"] == st["pools_expected"]
        print(f"[{'OK' if ok else 'PARTIAL'}] {title} ({nt}/{obj}) | pools={st['pools_ok']}/{st['pools_expected']} | l1_folded={st['l1_folded']} | stocks={st['stocks']} | {time.time()-t0:.1f}s")
        books_reg[bk["book_id"]] = {"title": title, "node_token": nt, "obj_token": obj, "ok": ok, **st}

    with open(WIKI_MAP_JSON, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)
    print(f"Saved {WIKI_MAP_JSON}")


if __name__ == "__main__":
    main()

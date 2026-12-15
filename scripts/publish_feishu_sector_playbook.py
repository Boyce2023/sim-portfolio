#!/opt/homebrew/bin/python3.13
"""将全A股32行业约180细分「20日阶段波段核心前5」原位刷入飞书改名后的7个子目录与总览主页。"""
import json, sys, time
sys.path.insert(0, "news-dashboard")
import feishu_wiki as fw

ROOT_NODE = "JBSAwjY8TilohFkJs8Ucv9SsnRd"
ROOT_DOC = "CfcodpCdOok5pKxTBMmc8q1hnGb"
IN_JSON = "sim-portfolio/data/sector_playbook_v3_rd064.json"
R = fw._run

def rank_runs(ra, r3, r1):
    out = []
    for idx, rk in enumerate((ra, r3, r1)):
        if idx > 0: out.append(R(" / ", color=7))
        out.append(R(str(rk), bold=(rk <= 2)))
    return out

def build_folded_seg_desc(seg_name, stocks):
    summary = "、".join(x["disp"] for x in stocks)
    desc, cnt = [], [0]
    def nid():
        cnt[0] += 1; return f"s{cnt[0]}"
    b_id, t_id = nid(), nid()
    cell_ids = []
    desc.append({
        "block_id": b_id, "block_type": 12,
        "bullet": {"elements": [R(f"{seg_name}：", bold=True), R(summary)], "style": {"folded": True}},
        "children": [t_id],
    })
    desc.append({
        "block_id": t_id, "block_type": 31,
        "table": {"property": {"row_size": 1 + len(stocks), "column_size": 4,
                               "header_row": True, "column_width": [155, 75, 165, 255]}},
        "children": cell_ids,
    })
    for h in ("核心标的（公式降序）", "市值", "历次 / 近3波 / 最新1波", "核心定位与状态"):
        cid, pid = nid(), nid()
        cell_ids.append(cid)
        desc.append({"block_id": cid, "block_type": 32, "table_cell": {}, "children": [pid]})
        desc.append({"block_id": pid, "block_type": 2, "text": {"elements": [R(h, bold=True)], "style": {}}})
    for i_s, x in enumerate(stocks, 1):
        cells = [
            [R(f"{i_s}. {x['disp']}", bold=(i_s <= 3))],
            [R(f"{x['mcap']}亿")],
            rank_runs(x["rk_all"], x["rk_3"], x["rk_1"]),
            [R(x.get("note", ""))],
        ]
        for els in cells:
            cid, pid = nid(), nid()
            cell_ids.append(cid)
            desc.append({"block_id": cid, "block_type": 32, "table_cell": {}, "children": [pid]})
            desc.append({"block_id": pid, "block_type": 2, "text": {"elements": els, "style": {}}})
    return b_id, desc

def append_folded_gray(doc_id, head, body_lines):
    cids = [f"gc{i}" for i in range(len(body_lines))]
    desc = [{
        "block_id": "gb0", "block_type": 12,
        "bullet": {"elements": [R(head, color=7)], "style": {"folded": True}},
        "children": cids,
    }]
    for cid, line in zip(cids, body_lines):
        desc.append({"block_id": cid, "block_type": 2, "text": {"elements": [R(line, color=7)], "style": {}}})
    res = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{doc_id}/descendant",
                 {"children_id": ["gb0"], "index": -1, "descendants": desc})
    if res.get("code") != 0:
        raise RuntimeError(f"folded gray failed on {doc_id}: {res}")
    time.sleep(0.15)

def write_group_doc(g, as_of):
    doc_id = g["obj_token"]
    if not fw.clear_doc(doc_id):
        raise RuntimeError(f"clear_doc failed: {g['group_name']} {doc_id}")
    fw.append_blocks(doc_id, [
        fw.text(R(f"口径截至 {as_of}｜融合本地 10 大库（知识星球催化纯度与深度、开盘啦正宗度、同花顺精确概念、主营营收占比、申万三级、券商研报、互动易、龙虎榜机构、淘股吧观点与行情波段），按 35% WaveElo + 35% 10源共识 + 30% 3日快启动防透支排序，连续2波掉队踢出前5。点行前小三角展开市值、三波排名与核心业务锚。", color=7))
    ])
    for ind in g["industries"]:
        t5 = ind["top5"]
        t5_names = "、".join(f"{i+1}. {x['disp']}({x['mcap']}亿)" for i, x in enumerate(t5))
        ld = ind.get("latest_dragons") or []
        ld_lbl = ind.get("latest_wave_label") or "最新波"
        ld_names = "、".join(f"{x['disp']}({x['w1']:+.0f}%)" for x in ld[:3])
        wh = ind.get("whitehorse2") or []
        wh_head = ("大白马容量：" + "、".join(f"{x['disp']}({x['mcap']}亿)" for x in wh)) if wh else "近3波区间与最新波参考"
        w3s = "，".join(ind["rec3_waves"])
        body_lines = [f"近3波（零重合）：{w3s}"]
        if ld_names:
            body_lines.append(f"最新一波（{ld_lbl}）涨幅前3参考：{ld_names}")
        fw.append_blocks(doc_id, [
            fw.h2(ind["l1"]),
            fw.text(
                R("公式核心龙头前 5："),
                R(t5_names, bold=True, bg=3),
            ),
        ])
        append_folded_gray(doc_id, wh_head, body_lines)
        for seg in ind["segments"]:
            b_id, desc = build_folded_seg_desc(seg["seg_name"], seg["stocks"])
            res = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{doc_id}/descendant",
                         {"children_id": [b_id], "index": -1, "descendants": desc})
            if res.get("code") != 0:
                raise RuntimeError(f"descendant failed on {ind['l1']}/{seg['seg_name']}: {res}")
            time.sleep(0.18)

def write_root_index(data):
    if not fw.clear_doc(ROOT_DOC):
        raise RuntimeError("clear_doc failed on root")
    tot_segs = sum(len(i["segments"]) for g in data["groups"] for i in g["industries"])
    fw.append_blocks(ROOT_DOC, [
        fw.text(R(f"全A股 32 行业 {tot_segs} 细分 10 源核心前 5 总目录（截至 {data['as_of']}）", bold=True, bg=3)),
        fw.text(R("融合知识星球、开盘啦、同花顺、主营营收、申万、券商研报、互动易、龙虎榜、淘股吧与 RD064 波段（35% WaveElo + 35% 10源共识 + 30% 3日快启动防透支，连续2波掉队硬淘汰）；35 至 320 亿中腰活龙排前 5，300 亿以上大白马各子页另附容量前 2。点左侧 7 个子目录进各细分折叠表。", color=7)),
    ])
    for g in data["groups"]:
        gname = g["group_name"]
        gurl = f"https://my.feishu.cn/wiki/{g['node_token']}"
        n_segs = sum(len(i["segments"]) for i in g["industries"])
        fw.append_blocks(ROOT_DOC, [
            fw.h3(gname),
            fw.text(R("进入子目录细表："), R(gname, bold=True, link=gurl, color=5),
                    R(f"  （{len(g['industries'])} 个行业，{n_segs} 个细分环节）", color=7)),
        ])
        desc, cnt, cell_ids = [], [0], []
        def nid():
            cnt[0] += 1; return f"r{cnt[0]}"
        t_id = nid()
        inds = g["industries"]
        desc.append({
            "block_id": t_id, "block_type": 31,
            "table": {"property": {"row_size": 1 + len(inds), "column_size": 3,
                                   "header_row": True, "column_width": [185, 360, 125]}},
            "children": cell_ids,
        })
        for h in ("大行业", "阶段波段核心前 5（去连续2波掉队）", "细分数"):
            cid, pid = nid(), nid()
            cell_ids.append(cid)
            desc.append({"block_id": cid, "block_type": 32, "table_cell": {}, "children": [pid]})
            desc.append({"block_id": pid, "block_type": 2, "text": {"elements": [R(h, bold=True)], "style": {}}})
        for ind in inds:
            t5_s = "、".join(f"{x['disp']}({x['mcap']}亿)" for x in ind["top5"])
            cells = [
                [R(ind["l1"], bold=True)],
                [R(t5_s)],
                [R(f"{len(ind['segments'])} 类")],
            ]
            for els in cells:
                cid, pid = nid(), nid()
                cell_ids.append(cid)
                desc.append({"block_id": cid, "block_type": 32, "table_cell": {}, "children": [pid]})
                desc.append({"block_id": pid, "block_type": 2, "text": {"elements": els, "style": {}}})
        res = fw.api(f"/docx/v1/documents/{ROOT_DOC}/blocks/{ROOT_DOC}/descendant",
                     {"children_id": [t_id], "index": -1, "descendants": desc})
        if res.get("code") != 0:
            raise RuntimeError(f"root table failed on {gname}: {res}")
        time.sleep(0.22)

def main():
    if "--i-have-read-and-merged-buwen-feishu-edits" not in sys.argv:
        print(
            "[BLOCKED] Buwen 自 2026-12-15 起手动编辑并微调了飞书「赛道分类」7个子页与总目录。"
            "严禁直接覆盖！必须先通过飞书 API 读取并保留/合并 Buwen 的手改内容与格式，再显式传入 "
            "--i-have-read-and-merged-buwen-feishu-edits 才允许写入。",
            file=sys.stderr,
        )
        sys.exit(2)
    data = json.load(open(IN_JSON))
    for g in data["groups"]:
        print(f"[WRITE] {g['group_name']} ({g['node_token']}) -> {len(g['industries'])} L1, {sum(len(i['segments']) for i in g['industries'])} segs")
        write_group_doc(g, data["as_of"])
    print("[WRITE] ROOT INDEX ->", ROOT_NODE)
    write_root_index(data)
    print("ALL 7 RENAMED DOCS + ROOT INDEX UPDATED CLEANLY!")

if __name__ == "__main__":
    main()

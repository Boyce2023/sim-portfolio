#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Publish L4.6.1 Unified Final Strategy Manual to Feishu Wiki (in-place update)."""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
import time
from pathlib import Path

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

import v3_doc_builder  # noqa: E402
from v3_doc_builder import (  # noqa: E402
    LOCK_PATH,
    MANIFEST_PATH,
    PROTECTED_DOCS,
    SPACE_ID,
    _ensure_feishu,
    audit_doc_strict_v31,
    b,
    h_sec,
    make_blank_line,
    o,
    p,
    rb,
    rp,
    rred,
    ry,
    resolve_or_reuse_child_node,
    tbl_row,
    verify_document_online,
    write_document_payload,
)

LONG_ROOT_NODE = "JLvjwVIGCiwjk3kAaSFc70imnre"
LEGACY_NODE_TOKEN = "YJKvwE9wSiPSVmkfJd8cNTIpnmc"
LEGACY_TITLES = ("L4.6 正式策略手册与 20 题共进化终版报告",)
DOC_KEY = "l46_strategy_manual_20261204"
DOC_TITLE = "L4.6.1 统一最终版长线策略说明书"

PROMPT_EXTRA_BANNED = (
    "PF7b", "PF7", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6",
    "W2C", "W4A", "W4B1", "W5B", "W5C",
    "POL", "SG", "ROT", "pm1_cnt", "pm1", "VAULT", "MC50", "MC100",
    "T10_Lean4_Spread", "T10", "dd20", "dd60", "d1_oc", "A1c",
    "落盘", "冒烟", "排雷", "体检", "病历本", "体温计", "墓碑", "核按钮",
    "接飞刀", "底座", "底盘", "承重墙", "全链路", "闭环", "抓手", "赋能",
    "本席", "全席", "活口", "暗病", "挤牙膏", "端上桌", "放电影",
    "物理隔离", "代码级", "宛如", "堪称", "死穴", "病根", "门禁",
)


def build_l461_manual_doc() -> dict:
    blocks = [
        p(
            ry("L4.6.1 是 L4.6 小版本定型，全期收益升至 719.29 倍。"),
            rp("锁定 5 个有效核心模块，淘汰今晚验证失败的 87 套改法。"),
            rp("120 bps 后收益 337.68 倍，去前 3 笔仍有 183.05 倍。"),
            rp("近一年半 OOS（样本外）收益从 4.48 倍升至 6.06 倍。"),
            rp("跑赢沪深 300 指数 +502.3%，120 bps 后达 5.06 倍。"),
            rp("最大回撤 26.31%，Calmar（卡尔玛）从 7.23 升至 7.81。"),
        ),
        p(
            rb("一句话定位："),
            rp("底层纯机械量价卡死买点，100% 满仓单票，零财务零估值零低波。"),
            rp("外层只留 3 项只读参考提示，绝不修改核心打分与买卖规则。"),
            rp("50 次随机扰动有 66% 跑赢原 L4.6，OOS（样本外）占 64%。"),
        ),
        h_sec("一、新增第 5 个核心模块：区分政策托底与政策反攻："),
        p(
            ry("弱政策托底日只留主动前 50 基金持仓标的，真反攻日全部放行。"),
        ),
        o(
            "1",
            rb("弱政策托底日判定（四项条件同时满足）。"),
            rp("近 5 日无高级别政策事件，大盘日涨低于 +1.5%。"),
            rp("同时全市场涨家比不足 80%，且近 20 日均价回撤未达 12%。"),
        ),
        o(
            "auto",
            rb("弱托底日与真反攻日处理规则："),
            rp("弱托底日剔除无主动前 50 基金持仓的政策分支标的。"),
            rp("有主动前 50 基金经理持仓的政策标的在弱托底日依然保留。"),
            rp("触发高级别政策事件或大盘反攻点火时，真反攻日全部放行。"),
        ),
        o(
            "auto",
            rb("典型实盘精准换股案例。"),
            rp("2026 年 10 月 20 日弱托底日剔除 64 只无主动基金票。"),
            rp("国盾量子与云天励飞被剔除后，第 1 名切为 300953 震裕科技。"),
            rp("震裕科技当笔实盘收益 +35.12%，大幅改善 10 月弱市净值。"),
            rp("2023 年 10 月中文在线 +121.12% 完好保留。"),
            rp("2026 年 11 月 11 日芯碁微装 +28.97% 保留。"),
            rp("11 月 27 日强反攻日同样完好保留。"),
        ),
        h_sec("二、保留的 4 个核心模块与基础执行规则："),
        p(
            ry("保留前 4 个经留一 ablation（消融）验证的核心模块与买卖防线。"),
        ),
        b(
            rp("1. 60 日二波跟风扣分：前浪大涨后回撤且排名靠后扣分，踢掉古鳌科技。"),
            rp("2. 细分题材强弱分差：结合本地 5,848 只题材库拉分，换入罗博特科。"),
            rp("3. 美股反攻海外链：Nvidia 或芯片指数深跌反抽时补位 134 只海外链。"),
            rp("4. 主升协同瞬时托底：3 路共振且行业大涨时托底，救回胜宏科技。"),
            rp("支线持有天数：政策 15 日、美股 20 日、主升 10 日。"),
            rp("回踩支线持有 10 日，温和轮动持有 8 日。"),
            rp("次日 09:25 涨幅 -2.0% 至 +4.5% 买第 1 名，三防线卖出不变。"),
        ),
        h_sec("三、淘汰今晚验证失败的 87 套改法与历史 5 项避坑："),
        p(
            ry("稳健性永远优先于名义收益，今晚 87 套改法实测全部失败淘汰。"),
        ),
        o(
            "1",
            rb("50 套早卖与分歧状态机淘汰："),
            rp("单日分歧砍仓后近八成样本在次日拉回走主升。"),
            rp("动态拉长持有期又拖慢单槽换手复利，全部跑输原版。"),
        ),
        o(
            "auto",
            rb("10 套默认次日延迟买淘汰："),
            rp("等 1 天再买会丢掉近半数首日收阳主升行情。"),
            rp("全期复利大幅塌陷，因此坚持次日 09:25 开盘直接买入。"),
        ),
        o(
            "auto",
            rb("12 套温和轮动删减或缩短淘汰。"),
            rp("缩期或滞涨砍仓打断慢爬，维持 8 日持有与 95 分门槛。"),
        ),
        o(
            "auto",
            rb("15 套政策单重排与 5 项历史避坑淘汰。"),
            rp("否决回现金卡槽，重罚错换差票，一刀切误杀中文在线。"),
            rred("减持松绑在 OOS（样本外）跌至 1.88 倍，90 日减持过滤绝不松绑。"),
            rp("总公募含被动基金、小盘零研报、消费游资与电力补丁均永久淘汰。"),
        ),
        h_sec("四、外层 3 项只读参考提示与日常依赖文件："),
        p(
            ry("外层 3 项只读提示不改动核心分数，新增 2 个政策表交由 astock3 日更。"),
        ),
        b(
            rp("1. 宏观状态叠加提示：人工拍板层读共享宏观认知与 49 只撞词黑名单。"),
            rp("2. 银行防守切换提示：弱市参考站上 20 日均线的中国银行，不进主策略。"),
            rp("3. 次日低吸参考提示：空仓时昨日第 1 名首日跌幅达 4% 可参考。"),
            rp("470 个第 1 名中首日大跌占 40 次。"),
            rp("这 40 次次日开盘买胜率 62.5%、均值 +8.46%。"),
            rp("其中政策分支共 10 次，次日开盘买胜率 60.0%、均值 +10.22%。"),
            rp("日常依赖新增政策事件主表与市场宽度日表，交由 astock3 每日更新。"),
            rp("单账户防打架不变，按 PIT（点时点）运行与 2024 年底截断零误差。"),
        ),
        make_blank_line(),
        make_blank_line(),
        make_blank_line(),
    ]

    t1 = [
        tbl_row("核心绩效指标", "基准 L4.5", "原版 L4.6", "终版 L4.6.1", bold=True),
        tbl_row("全期 5 年收益(去924)", "235.20倍", "531.34倍", "719.29倍"),
        tbl_row("双边 120 bps 后收益", "111.92倍", "249.44倍", "337.68倍"),
        tbl_row("去掉前 3 笔大牛股", "60.81倍", "135.22倍", "183.05倍"),
        tbl_row("近一年半 OOS（样本外）", "2.91倍", "4.48倍", "6.06倍(+502.3%)"),
        tbl_row("OOS（样本外）120bps", "2.46倍", "3.74倍", "5.06倍"),
        tbl_row("最大回撤", "-29.22%", "-26.31%", "-26.31%"),
        tbl_row("Calmar（卡尔玛）比率", "5.23", "7.23", "7.81"),
        tbl_row("50次扰动胜原版占比", "基准", "基准", "全期66%/样本外64%"),
    ]

    t2 = [
        tbl_row("5大核心模块", "作用范围", "人话触发规则", "关键实证价值", bold=True),
        tbl_row("1.60日二波扣分", "非政策过线候选", "前浪大涨回撤且20日排名靠后", "踢掉古鳌科技-21.82%"),
        tbl_row("2.细分题材分差", "非政策95分池", "主题与5848库20日排名拉分+-10", "换入罗博特科+17.13%"),
        tbl_row("3.美股反攻海外链", "常规空仓日补位", "美股深跌反抽叠134海外链起爆", "捕入深南电路+17.65%"),
        tbl_row("4.主升协同托底", "主升88至95分", "3路共振且行业20日达+12%托底", "救回胜宏科技+23.49%"),
        tbl_row("5.托底与反攻区分", "政策底部反转", "弱托底日只留主动前50基金票", "切入震裕科技+35.12%"),
    ]

    t3 = [
        tbl_row("今晚淘汰87套改法", "数量", "失败核心原因", "最终裁决", bold=True, red_idx={3}),
        tbl_row("早卖与分歧状态机", "50套", "近八成次日拉回主升且拖慢周转", "全部淘汰"),
        tbl_row("默认次日延迟买", "10套", "丢掉近半数首日收阳主升行情", "坚持次日09:25直买"),
        tbl_row("温和轮动删减缩短", "12套", "打断慢爬节奏并追进高潮尾段", "维持8日与95分不变"),
        tbl_row("其他政策单重排", "15套", "否决卡槽或误杀中文在线", "仅留托底反攻区分"),
    ]

    t4 = [
        tbl_row("外层提示与衔接", "触发条件", "人话参考数据", "边界红线", bold=True),
        tbl_row("1.宏观状态叠加", "人工拍板层", "读共享宏观认知与49只黑名单", "不改底层机械分"),
        tbl_row("2.银行防守开关", "消费居前且弱市", "参考站上20日线中国银行", "不默认进主策略"),
        tbl_row("3.昨日首日大跌低吸", "空仓且跌幅达4%", "40次胜率62.5%均值+8.46%", "政策10次胜率60%"),
        tbl_row("新增2个政策依赖", "每日更新", "政策事件主表与市场宽度日表", "交由astock3日更"),
    ]

    return {
        "key": DOC_KEY,
        "title": DOC_TITLE,
        "blocks": blocks,
        "tables": [
            ("附录一：L4.6.1 统一最终版与历史基准核心绩效对比表", t1),
            ("附录二：L4.6.1 五大核心模块人话规则表", t2),
            ("附录三：今晚验证失败淘汰的 87 套改法汇总表", t3),
            ("附录四：外层 3 项只读参考提示与新增日常依赖表", t4),
        ],
        "img_path": None,
        "allow_shell": False,
        "min_chars": 1200,
    }


def check_extra_prompt_rules(d: dict) -> None:
    texts = [d["title"]]
    for blk in d["blocks"]:
        for k in ("text", "bullet", "ordered"):
            if k in blk:
                texts.append("".join(e["text_run"]["content"] for e in blk[k]["elements"]))
    for tt, rows in d["tables"]:
        texts.append(tt)
        for r in rows:
            for c in r:
                texts.append("".join(t for t, _ in c))
    joined = "\n".join(texts)
    for w in PROMPT_EXTRA_BANNED:
        if w in ("US", "PB", "IS"):
            if re.search(rf"\b{re.escape(w)}\b", joined):
                raise ValueError(f"命中额外禁词 '{w}'")
        elif w in joined:
            raise ValueError(f"命中额外禁词 '{w}'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    d = build_l461_manual_doc()
    longs = audit_doc_strict_v31(d)
    check_extra_prompt_rules(d)
    if longs:
        raise ValueError(f"存在超40字长句: {longs}")
    if args.dry_run:
        print("[Dry-Run PASS] L4.6.1 飞书文档全部校验通过！")
        return

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {"space_id": SPACE_ID, "nodes": {}, "results": []}
    now_ts = time.strftime("%Y/%m/%d %H:%M:%S")
    with open(LOCK_PATH, "w", encoding="utf-8") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            doc_id, node_tok = resolve_or_reuse_child_node(
                LONG_ROOT_NODE,
                DOC_TITLE,
                legacy_node_token=LEGACY_NODE_TOKEN,
                legacy_titles=LEGACY_TITLES,
            )
            if doc_id in PROTECTED_DOCS:
                raise RuntimeError(f"受保护文档阻断: {DOC_TITLE} ({doc_id})")
            done, fail = write_document_payload(doc_id, d["blocks"], d["tables"], None)
            if fail > 0:
                raise RuntimeError(f"写入失败 {fail} 块")
            time.sleep(1.0)
            v = verify_document_online(doc_id, DOC_TITLE, len(d["tables"]), False, allow_shell=False, min_chars=1100)
            _ensure_feishu()
            items = v3_doc_builder.api(f"https://open.feishu.cn/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children?page_size=500", method="GET")["data"].get("items") or []
            y_cnt = 0
            max_cols = 0
            for blk in items:
                for k in ("text", "bullet", "ordered"):
                    if k in blk:
                        for el in blk[k].get("elements", []):
                            if el.get("text_run", {}).get("text_element_style", {}).get("background_color") == 3:
                                y_cnt += 1
                if blk.get("block_type") == 31:
                    cs = (blk.get("table") or {}).get("property", {}).get("column_size", 0)
                    max_cols = max(max_cols, cs)
            wiki_url = f"https://my.feishu.cn/wiki/{node_tok}"
            v.update({"node_token": node_tok, "wiki_url": wiki_url, "key": DOC_KEY, "parent_key": "root_index"})
            manifest.setdefault("nodes", {})[DOC_KEY] = {
                "title": DOC_TITLE, "node_token": node_tok, "obj_token": doc_id,
                "parent_node_token": LONG_ROOT_NODE, "url": wiki_url, "updated_at": now_ts,
            }
            by_key = {r.get("key"): r for r in (manifest.get("results") or []) if isinstance(r, dict) and r.get("key")}
            by_key[DOC_KEY] = v
            manifest["results"] = list(by_key.values())
            manifest["last_published_at"] = now_ts
            MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)

    print(f"PUBLISH_OK | title={DOC_TITLE} | url={wiki_url} | doc_id={doc_id} | node_token={node_tok} | blocks={v['blocks_count']} | tables={v['tables_count']} | max_cols={max_cols} | yellow_highlights={y_cnt} | chars={v['raw_chars']}")


if __name__ == "__main__":
    main()

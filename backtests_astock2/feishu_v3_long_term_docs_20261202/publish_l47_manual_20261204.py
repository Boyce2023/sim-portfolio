#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Publish L4.7 Full-Position Final Strategy Manual to Feishu Wiki (in-place update)."""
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
LEGACY_TITLES = (
    "L4.6.1 统一最终版长线策略说明书",
    "L4.6 正式策略手册与 20 题共进化终版报告",
)
DOC_KEY = "l47_strategy_manual_20261204"
DOC_TITLE = "L4.7 全仓终版长线策略说明书"

PROMPT_EXTRA_BANNED = (
    "PF7b", "PF7", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6",
    "W2C", "W4A", "W4B1", "W5B", "W5C",
    "POL", "SG", "ROT", "pm1_cnt", "pm1", "VAULT", "MC50", "MC100",
    "T10_Lean4_Spread", "T10", "dd20", "dd60", "d1_oc", "A1c", "zsxq_90",
    "Slim4", "ConsROT", "T2_BigDrop_Catchup", "BUY_T2_CATCHUP", "risk_alert_5d",
    "落盘", "冒烟", "排雷", "体检", "病历本", "体温计", "墓碑", "核按钮",
    "接飞刀", "底座", "底盘", "承重墙", "全链路", "闭环", "抓手", "赋能",
    "本席", "全席", "活口", "暗病", "挤牙膏", "端上桌", "放电影",
    "物理隔离", "代码级", "宛如", "堪称", "死穴", "病根", "门禁",
)


def build_l47_manual_doc() -> dict:
    blocks = [
        p(
            ry("L4.7 为全仓终版策略，近 5 年复利 720.72 倍。"),
            rp("双边 120 bps 后 350.76 倍，去前 3 笔 183.42 倍。"),
            rp("近 4 年 300.84 倍，近 3 年 29.66 倍。"),
            rp("近 3 年超沪深 300 指数 +2847.1%。"),
            rp("近一年半 OOS（样本外）7.14 倍，120 bps 后 6.07 倍。"),
            rp("样本外超沪深 300 指数 +610.5%。"),
            rp("最大回撤 24.78%，Calmar（卡尔玛）8.30，胜率 77.8%。"),
        ),
        p(
            rb("一句话定位："),
            rp("在 L4.6.1 五大模块上正式新增 4 项最终升级。"),
            rp("100% 满仓单票轮动，全套通过 2024 年底截断零误差。"),
            rp("零财务零估值零低波，外层只保留宏观与银行防守提示。"),
        ),
        h_sec("一、L4.7 新增的 4 项最终升级："),
        p(
            ry("4 项升级聚焦减法清理、消费避坑、星球排坑与大盘带砸补买。"),
        ),
        o(
            "1",
            rb("底层清理 4 个零作用冗余旧项。"),
            rp("经 51 项留一 ablation（消融）验证后彻底裁撤。"),
            rp("删去多分支重复加分、平分微调与两条无效负尾扣分。"),
            rp("全周期交易明细与 50 次扰动零偏差，规则更精简。"),
        ),
        o(
            "auto",
            rb("温和轮动狭义消费排第 1 名直接整天空仓。"),
            rp("狭义消费含食品饮料、商贸零售、社会服务与美护纺织家电。"),
            rp("温和轮动第 1 名属上述消费时整天空仓，不顺延第 2 名。"),
            rp("政策底部反转等分支不受影响，最大回撤降至 24.78%。"),
        ),
        o(
            "auto",
            rb("知识星球反向排坑（带断更自动放行保护）。"),
            rp("仅自 2025/02/13 起按 PIT（点时点）作用于非政策单。"),
            rp("近 5 日有知识星球风险提示的标的直接避坑。"),
            rp("近 90 日提及次数达 140 档极度拥挤的标的直接避险。"),
            rp("日常两表由 astock3 更新，断更或超期自动放行不阻塞。"),
        ),
        o(
            "auto",
            rb("杰普特式空仓大盘普跌带砸灵活补买："),
            rp("仅当空仓、冷静期已过且当日无正常新信号时触发。"),
            rp("昨日第 1 名非弱托底剔除票，且今日开收跌幅超 4.0%。"),
            rp("同时全市场涨家比低于 30%，次日 09:25 自动补买。"),
            rp("甜区放宽至 -5.0% 至 +4.5%，平高开胜率 78.6%。"),
            rp("历史同类 18 次胜率 88.9%、均赚 +12.02%。"),
        ),
        h_sec("二、保留的 L4.6.1 五大核心模块与基础规则："),
        p(
            ry("L4.6.1 五大核心模块经全周期检验全部保留，协同运行。"),
        ),
        b(
            rp("1. 60 日二波跟风扣分：前浪大涨后回撤且排名靠后扣分。"),
            rp("2. 细分题材强弱分差：结合 5,848 只题材库线性拉分。"),
            rp("3. 美股反攻海外链：美股深跌反抽叠 134 只海外链起爆。"),
            rp("4. 主升协同瞬时托底：3 路共振且行业 20 日强涨托底。"),
            rp("5. 区分政策托底与反攻：弱托底日只留主动前 50 基金票。"),
            rp("五条支线持有：政策 15 日、美股 20 日、主升 10 日。"),
            rp("回踩支线持有 10 日，温和轮动持有 8 日（踢除死水股）。"),
            rp("常规次日 09:25 在 -2.0% 至 +4.5% 买第 1 名。"),
            rp("卖出维持涨停顺延、20% 后回撤 9% 破 5 日线与到期平仓。"),
        ),
        h_sec("三、淘汰改法、诚实边界与外层参考提示："),
        p(
            ry("盘中 5 分钟暂不纳入，知识星球避险自带断更自动放行保护。"),
        ),
        b(
            rp("87 套历史验证失败改法与 5 项避坑清单永久不回填。"),
            rred("减持松绑在 OOS（样本外）大幅滑坡，90 日减持过滤不松绑。"),
            rp("盘中 5 分钟库仅覆盖长线 85 笔持仓日的 9.68%。"),
            rp("覆盖远低于 70% 门槛，已导出 868 行缺失清单备查。"),
            rp("已覆盖子集显示盘中早卖锁盈大亏，明确不采用早卖。"),
            rp("外层只留宏观状态叠加与银行防守切换两项只读参考提示。"),
            rp("原空仓低吸提示已正式升级并纳入 L4.7 单仓自动补买队列。"),
            rp("新增知识星球两表交由 astock3 日更，断更自动放行。"),
        ),
        make_blank_line(),
        make_blank_line(),
        make_blank_line(),
    ]

    t1 = [
        tbl_row("核心绩效指标", "L4.6(4模块)", "L4.6.1(5模块)", "终版 L4.7", bold=True),
        tbl_row("全期 5 年收益(去924)", "531.34倍", "719.29倍", "720.72倍"),
        tbl_row("双边 120 bps 后收益", "249.44倍", "337.68倍", "350.76倍"),
        tbl_row("去掉前 3 笔大牛股", "135.22倍", "183.05倍", "183.42倍"),
        tbl_row("近 4 年收益", "无单列", "254.97倍", "300.84倍"),
        tbl_row("近 3 年收益", "无单列", "24.16倍", "29.66倍"),
        tbl_row("近 3 年超沪深 300", "无单列", "+2296.7%", "+2847.1%"),
        tbl_row("近一年半 OOS（样本外）", "4.48倍", "6.06倍", "7.14倍"),
        tbl_row("样本外 120bps 后", "3.74倍", "5.06倍", "6.07倍"),
        tbl_row("样本外超沪深 300", "无单列", "+502.3%", "+610.5%"),
        tbl_row("最大回撤", "-26.31%", "-26.31%", "-24.78%"),
        tbl_row("Calmar（卡尔玛）", "7.23", "7.81", "8.30"),
        tbl_row("胜率(笔数)", "基准", "72.9%(85笔)", "77.8%(81笔)"),
    ]

    t2 = [
        tbl_row("L4.7 4项新增升级", "触发与适用范围", "人话执行动作", "核心实证收益", bold=True),
        tbl_row("1.清理4项零作用旧项", "全策略底层打分", "删4条从未触发或被覆盖旧规则", "收益与50次扰动零偏差"),
        tbl_row("2.狭义消费第1名空仓", "温和轮动第1名", "消费6业排第1直接空仓不顺延", "回撤由26.31%降至24.78%"),
        tbl_row("3.知识星球反向排坑", "2025/02/13后非政策", "5日风险提示+90日140档避险", "样本外由6.06倍升7.14倍"),
        tbl_row("4.大盘普跌带砸补买", "空仓且无正常信号", "昨第1名开收跌幅超4%且涨比<30%", "18次胜率88.9%均赚+12%"),
    ]

    t3 = [
        tbl_row("L4.6.1 5大保留模块", "作用范围", "人话触发规则", "关键实证价值", bold=True),
        tbl_row("1.60日二波扣分", "非政策过线候选", "前浪大涨回撤且20日排名靠后", "踢掉古鳌科技-21.82%"),
        tbl_row("2.细分题材分差", "非政策95分池", "主题与5848库20日排名拉分+-10", "换入罗博特科+17.13%"),
        tbl_row("3.美股反攻海外链", "常规空仓日补位", "美股深跌反抽叠134海外链起爆", "捕入深南电路+17.65%"),
        tbl_row("4.主升协同托底", "主升88至95分", "3路共振且行业20日达+12%托底", "救回胜宏科技+23.49%"),
        tbl_row("5.托底与反攻区分", "政策底部反转", "弱托底日只留主动前50基金票", "切入震裕科技+35.12%"),
    ]

    t4 = [
        tbl_row("边界提示与日常依赖", "当前状态", "核验事实或操作", "边界与保护", bold=True),
        tbl_row("盘中5分钟买卖点", "暂不纳入", "本地库仅覆盖9.68%持仓日", "已导868行缺失清单"),
        tbl_row("盘中早卖锁盈测试", "明确否定", "已覆盖子集早卖均大亏", "坚持三防线卖出"),
        tbl_row("外层2项只读提示", "只读参考", "宏观状态叠加与银行防守开关", "不改写底层机械分"),
        tbl_row("知识星球日更两表", "astock3维护", "风险提示表与90日结构事件表", "断更自动放行不阻塞"),
    ]

    return {
        "key": DOC_KEY,
        "title": DOC_TITLE,
        "blocks": blocks,
        "tables": [
            ("附录一：L4.7 全仓终版与历史基准核心绩效对比表", t1),
            ("附录二：L4.7 新增 4 项最终升级人话规则表", t2),
            ("附录三：保留的 L4.6.1 五大核心模块人话规则表", t3),
            ("附录四：诚实边界、外层提示与日常依赖表", t4),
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

    d = build_l47_manual_doc()
    longs = audit_doc_strict_v31(d)
    check_extra_prompt_rules(d)
    if longs:
        raise ValueError(f"存在超40字长句: {longs}")
    if args.dry_run:
        print("[Dry-Run PASS] L4.7 飞书文档全部校验通过！")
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

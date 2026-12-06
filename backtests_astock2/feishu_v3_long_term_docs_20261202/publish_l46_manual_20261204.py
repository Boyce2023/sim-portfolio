#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Publish L4.6 Official Strategy Manual & 20-Quiz Co-Evolution Final Report to Feishu Wiki."""
from __future__ import annotations

import argparse
import fcntl
import json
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
DOC_KEY = "l46_strategy_manual_20261204"
DOC_TITLE = "L4.6 正式策略手册与 20 题共进化终版报告"

PROMPT_EXTRA_BANNED = (
    "POL", "SG", "ROT", "dd20", "dd60", "MC100", "W2C", "W4A", "W4B1", "W5B", "W5C", "VAULT",
    "落盘", "冒烟", "排雷", "体检", "病历本", "体温计", "墓碑", "核按钮", "接飞刀", "底座",
    "底盘", "承重墙", "全链路", "闭环", "抓手", "赋能", "本席", "全席", "活口", "暗病",
    "挤牙膏", "端上桌", "放电影", "物理隔离", "代码级", "宛如", "堪称", "死穴", "病根", "门禁",
)


def build_l46_manual_doc() -> dict:
    blocks = [
        p(
            ry("L4.6 定版 4 件套，全期从 235.20x 升至 531.34x。"),
            rp("含 924 行情达 803.98x，120 bps 仍达 249.44x。"),
            rp("最大回撤缩至 -26.31%，Calmar（卡尔玛）升至 7.23。"),
            rp("OOS（样本外）升至 4.48x，超沪深 300 达 +344.0%。"),
            rp("百次微扰 98.0% 赢 L4.5，最差回撤 -41.63% 最小。"),
        ),
        p(
            rb("一句话定位："),
            rp("底层纯机械量价卡死买点，上层独立叠加 Buwen 实时宏观方向。"),
            rp("永远 100% 满仓单票，零财务、零估值、零低波、零北交所。"),
            rp("两层互不污染调参，实盘做到 1 加 1 大于 2。"),
            rp("现役生产目录保持原样，待授权后再执行切换。"),
        ),
        h_sec("一、为什么做减法选 4 件套，而不是 6 件套或 5 件套："),
        p(
            ry("稳健性永远优先于名义收益，微扰变好或盲测无增量一律删除。"),
        ),
        o(
            "1",
            rb("坚决删掉主动机构拥挤调分（6 件套降为 5 件套）。"),
            rp("叠在题材分差上会在样本内发生被动拥挤误杀。"),
            rp("2023 年 4 月把中微公司 +3.61% 错换成东芯股份 -14.94%。"),
            rp("单笔多亏损 18.55 个百分点，且盲测完全零增量（同为 4.48x）。"),
            rp("删掉后全期从 516.98x 升至 624.69x，微扰胜率升至 93.0%。"),
        ),
        o(
            "auto",
            rb("进一步删掉词根、低换手与行业补丁（精简为 4 件套）。"),
            rp("5 件套在验证期 3.99x 与盲测期 4.48x 与 4 件套完全同单。"),
            rp("额外名义收益仅来自 2022 至 2023 年间 3 笔换股。"),
            rp("这 6 个补丁会让微扰最差回撤恶化至 -47.04%。"),
            rp("4 个模块经留一 ablation（消融）证明缺一不可，参数高原平坦。"),
        ),
        h_sec("二、L4.6 四大核心模块与基础执行规则："),
        p(
            ry("保留五条底层支线、09:25 甜区买点与三防线卖出规则不变。"),
        ),
        b(
            rp("五条底层支线：政策反转 15 日、美股映射 20 日、主升突破 10 日。"),
            rp("外加缩量回踩 10 日、温和轮动 8 日（自动踢除低弹性死水股）。"),
            rp("09:25 开盘涨幅落入 -2.0% 至 +4.5% 买第 1 名，零代码抽奖。"),
            rp("卖出三防线：涨停顺延、峰 +20% 回撤 9% 破 5 日线、到期平仓。"),
        ),
        h_sec("三、明确淘汰的 5 项避坑清单（绝不回填）："),
        p(
            ry("以下 5 项看似合理，经盲测与百次微扰均证实有害或无效。"),
        ),
        b(
            rred("1. 减持松绑在 OOS（样本外）盲测从 2.91x 暴跌至 1.88x。"),
            rp("放行减持误买君实生物与芯源微，90 日减持硬过滤绝不松绑。"),
            rp("2. 总公募家数含被动 ETF，曾误把生益电子错换成同花顺。"),
            rp("3. 小市值零研报过滤在样本内误杀山推股份，微扰中位摔至 58.34x。"),
            rp("4. 消费游资扣分在 6 年实盘换股为 0 笔，改动占比 0% 无效。"),
            rp("5. 低波传统大电力补丁与盲测同单，却放大微扰回撤至 -47.04%。"),
        ),
        h_sec("四、7 项独立对抗核查、10 题重演与 2026 年诚实解剖："),
        p(
            ry("7 项对抗核查全过：截断误差 0.0，10 题重演平均每题净胜 +3.98pp。"),
        ),
        o(
            "1",
            rb("盲测、截断、原始复算与源码合规全绿。"),
            rp("盲测 20 笔胜率 65.0%、盈亏比 4.07，12 锚点中位 3.99x。"),
            rp("2024 年 12 月 31 日物理截断复测，12 套方案零误差。"),
            rp("前 5 大盈利单比对未复权原始日线，价差小于 0.00003 且零涨停。"),
            rp("扫描 38 份源码：零 yfinance、零未来列、零季报混算。"),
        ),
        o(
            "auto",
            rb("10 题原日重演与 2026 年弱点诚实交代。"),
            rp("第 1 题胜宏科技 +23.49% 换炬芯科技，赢 +30.00pp。"),
            rp("第 3 题罗博特科 +17.13% 换寒锐钴业，赢 +9.79pp。"),
            rp("2026 年 4 月捕入深南电路，单月从 +8.40% 升至 +27.54%。"),
            rred("弱点诚实留白：1 月、2 月与 10 月震荡回撤未解，8 月减持空仓。"),
        ),
        h_sec("五、5,848 只题材库、单账户三档防打架与银行防守开关："),
        p(
            ry("研发永久分开，唯一实盘账户按三档防打架衔接，银行开关按需手动开。"),
        ),
        b(
            rp("题材库由 81 只重点修正票与 46 只活认知合成 5,848 只底表。"),
            rp("其中海外链 134 只、国内链 167 只，上层叠加 Buwen 实时宏观方向。"),
            rp("出票日 09:25 卖长线，09:25:01 到账接 09:30 短线。"),
            rp("短线空仓日长线接管，双池分立仅用平仓溢流钱袋子（增厚 3.30x）。"),
            rp("银行开关虽升盲测至 4.56x，但样本内降为 25.69x。"),
            rp("百次微扰胜率从 98.0% 降至 72.0%，故不进主策略仅留作可选开关。"),
        ),
        make_blank_line(),
        make_blank_line(),
        make_blank_line(),
    ]

    t1 = [
        tbl_row("对比方案", "全期(120bps)", "回撤/Calmar（卡尔玛）", "盲测/微扰胜L4.5", bold=True),
        tbl_row("现役基准 L4.5", "235.20x(111.9x)", "-29.22% / 5.23", "2.91x / 基准"),
        tbl_row("6 件套对照版", "516.98x(242.7x)", "-26.31% / 7.18", "4.48x / 87.0%"),
        tbl_row("5 件套高收益版", "624.69x(293.3x)", "-26.31% / 7.54", "4.48x / 93.0%"),
        tbl_row("L4.6 精简 4 件套", "531.34x(249.4x)", "-26.31% / 7.23", "4.48x / 98.0%"),
        tbl_row("拿掉二波扣分", "498.16x(233.9x)", "-26.31% / 7.11", "4.48x(微扰回撤-51.6%)"),
        tbl_row("拿掉题材分差", "486.93x(228.6x)", "-26.31% / 7.07", "4.10x(微扰回撤-48.5%)"),
        tbl_row("拿掉美股反攻", "421.82x(200.7x)", "-29.22% / 6.13", "3.80x / 91.0%"),
        tbl_row("拿掉协同托底", "402.26x(188.8x)", "-26.31% / 6.72", "3.74x / 92.0%"),
    ]

    t2 = [
        tbl_row("核心模块", "作用范围", "人话触发规则", "关键实证价值", bold=True),
        tbl_row("1.60日二波扣分", "非政策过线候选", "前浪大涨后回撤且20日排名靠后", "踢掉古鳌科技-21.82%"),
        tbl_row("2.细分题材分差", "非政策95分池", "主题与5848库20日排名拉分+-10", "换入罗博特科净胜+9.79pp"),
        tbl_row("3.美股反攻海外链", "常规空仓日补位", "美股回撤12%暴涨叠134海外链起爆", "捕入深南电路回撤缩至-26.3%"),
        tbl_row("4.主升协同托底", "主升88至95分", "3路共振且行业20日达+12%托底", "救回胜宏科技+23.49%"),
    ]

    t3 = [
        tbl_row("淘汰避坑项", "原先假设", "实测证伪结果", "永久裁决", bold=True, red_idx={3}),
        tbl_row("1.减持松绑", "主动重仓减持放行", "盲测跌至1.88x回撤-41.1%", "90日减持不松绑"),
        tbl_row("2.总公募含ETF", "总家数代表机构重仓", "误换同花顺且拥挤误杀中微", "删去靠题材分差"),
        tbl_row("3.小盘零研报过滤", "百亿下无研报易踩雷", "误杀山推股份微扰摔至58x", "淘汰不砍小黑马"),
        tbl_row("4.消费游资扣分", "低公募涨停消费扣分", "6年换股0笔改动占比0%", "淘汰无效规则"),
        tbl_row("5.大电力行业补丁", "手工罚扣传统大电力", "盲测同单却放大微扰回撤", "不打行业补丁"),
    ]

    t4 = [
        tbl_row("2026重点月份", "L4.5 / L4.6", "沪深300", "实盘明细与弱点诊断", bold=True),
        tbl_row("2026年1至2月", "-11.7% / -11.7%", "+1.74%", "弱点仍在：星图-11.5%回撤"),
        tbl_row("2026年4月", "+8.40% / +27.54%", "+8.03%", "美股反攻捕入深南电路+17.6%"),
        tbl_row("2026年5至6月", "+57.2% / +57.2%", "+3.57%", "帝尔激光+29.7%与杰华特+16.7%"),
        tbl_row("2026年7至8月", "+5.58% / +5.58%", "-7.12%", "星图抗跌但8月减持空仓"),
        tbl_row("2026年9至10月", "-8.98% / -8.98%", "-13.83%", "中国核电持平，10月大跌回撤"),
        tbl_row("2026年11至12月", "+43.2% / +43.2%", "+2.27%", "芯碁微装大涨+29.0%领跑"),
    ]

    t5 = [
        tbl_row("衔接档位", "触发场景", "资金与执行顺序", "严禁越界红线", bold=True),
        tbl_row("1.短线出票让路", "S4.1出确定买单", "09:25卖长线09:25:01接09:30", "禁前日尾盘盲卖"),
        tbl_row("2.短线空仓接管", "09:25短线全空仓", "长线按-2%至+4.5%买第1名", "禁长短线同日分仓"),
        tbl_row("3.独立双池溢流", "双账户独立运行", "短线触顶现金进长线钱袋子", "禁日频零成本再平衡"),
        tbl_row("可选：银行开关", "消费第1且极弱市", "手动切中国银行(盲测4.56x)", "样本内降故不默认开"),
    ]

    return {
        "key": DOC_KEY,
        "title": DOC_TITLE,
        "blocks": blocks,
        "tables": [
            ("附录一：L4.6 精简 4 件套与留一 ablation（消融）总对照表", t1),
            ("附录二：L4.6 四大核心模块人话规则表", t2),
            ("附录三：明确淘汰的 5 项避坑清单", t3),
            ("附录四：2026 年逐月实测与现存弱点汇总表", t4),
            ("附录五：单账户与短线 S4.1 三档防打架衔接及可选开关表", t5),
        ],
        "img_path": None,
        "allow_shell": False,
        "min_chars": 1300,
    }


def check_extra_prompt_rules(d: dict) -> None:
    texts = []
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
        if w in joined:
            raise ValueError(f"命中额外禁词 '{w}'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    d = build_l46_manual_doc()
    longs = audit_doc_strict_v31(d)
    check_extra_prompt_rules(d)
    if longs:
        raise ValueError(f"存在超40字长句: {longs}")
    if args.dry_run:
        print("[Dry-Run PASS] L4.6 飞书文档全部校验通过！")
        return

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {"space_id": SPACE_ID, "nodes": {}, "results": []}
    now_ts = time.strftime("%Y/%m/%d %H:%M:%S")
    with open(LOCK_PATH, "w", encoding="utf-8") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            doc_id, node_tok = resolve_or_reuse_child_node(LONG_ROOT_NODE, DOC_TITLE)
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

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD092 P3: V4 大道至简 Packet Builder & Prompt (ZERO lasa/rz/ir10/magic thresholds; adds PIT Sustained Mainlines)."""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
OUT = Path(__file__).resolve().parent
PANEL_PQ = RD088 / "rd088_217track_2y_panel.parquet"
PKT_V2_JSON = RD086 / "_cache_rd086_packets_v2.json"
CACHE_V4 = OUT / "_cache_rd092_packets_v4.json"

STALE_FLASH_RE = re.compile(r"(?:美元定存|美联储观察|降息25个基点的概率|加息25个基点的概率|联邦基金利率目标区间)")

PROMPT_V4 = """你是一位顶级的 A 股买方策略总监，专职在次日开盘前（09:10）判断未来 5 至 15 个交易日最具持续赚钱效应的极细行业赛道（217 条核心 L3 细池；你只判断赛道，绝对不谈个股名称、个股代码或个股买卖点，严禁谈 PE/PB/市盈率/低估值/利润兜底）。

【大道至简 · 三条核心选赛道铁律】
1. 默认留在「当前持续主线」里做轮动：A 股同一阶段真正能反复走出赚钱效应的大主线只有 2 至 4 条（由近 20 日资金驻扎、涨停赚钱效应和研究共识自然形成，绝不是零涨停无弹性的死水板块），资金主要在这几条持续主线的不同细分环节之间轮动。请优先从数据包【二、当前全市场持续主线锚】标出的 `[主线]` 细池中，结合大盘当前环境（进攻期选主线领涨子环节，震荡期选主线内接力轮动子环节，弱势期选持续主线内抗跌承接或有新催化的子环节）选出未来 5 至 15 天最具赚钱弹性的赛道。
2. 只有出现「真正从 0 到 1 的全新重大事件」才允许跳出持续主线：常规老故事重复（例如大模型常规小版本更新、常规周度涨价口号、老题材反复炒冷饭）不算新主线；只有全新技术/产品突破、首次出台的重磅政策或地缘突变、或全市场第一次出现的新产业逻辑，且盘面已有真金白银和足够容量响应时，才果断选 `[线外]` 新赛道排第 1。严禁因为某个边缘微型小池（如成交占比极小、不在持续主线内）单日突然放量脉冲，就轻易丢掉大主线去买一日游冷门。
3. 防追单日极端一致高潮，不盲赌无资金超跌：哪怕在持续主线内部，如果某细池前一日已经全员暴涨、相对大盘极端爆量或涨停扎堆一致高潮，次日往往先兑现，优先选同主线里刚接力起势、位置更健康、或隔夜刚出新催化的细池；也不要只因为「跌多了」去选没有资金承接的弱势池。
4. 回避池 `avoid_tracks`：只回避逻辑证伪、持续缩量阴跌无承接、或明显高位爆量一致透支的细池。

【输出与格式要求】
- 用直白大白话写 120 至 240 字买方盘前判断（说清当前主线是什么、今天留在主线轮动还是出现了真正的全新大事）。
- 最后单独附一个标准 JSON 代码块（ID 精确复制数据包里的 `L3_XXX` 编号）：
```json
{
  "core_contradiction": "一句话点破当前主线与隔夜最核心变化",
  "bullish_tracks": ["L3_TOP1", "L3_TOP2", "L3_TOP3"],
  "avoid_tracks": ["L3_AVOID1", "L3_AVOID2"],
  "next_day_anchor": "一句话开盘最关键观察锚"
}
```
约束：`bullish_tracks` 选 2 至 3 条（Top 1 放首位）；`avoid_tracks` 选 2 至 3 条；严禁出现个股名称、个股代码或任何估值词。"""


def build_v4_packets() -> dict[str, dict]:
    pkts_v2 = json.loads(PKT_V2_JSON.read_text(encoding="utf-8"))
    panel = pd.read_parquet(PANEL_PQ)
    by_dt_l3, ml_block_by_dt, us_by_dt, top_l1_by_dt = {}, {}, {}, {}

    # Strictly PIT 20-day sustained mainline definition: capital share + limit-up money effect + ZSXQ consensus!
    l1d = panel.groupby(["tdt", "l1"], as_index=False).agg(
        sh=("amt_sh", "sum"), lu=("lu_cnt", "sum"), zq=("zq_3d", "sum"),
        r20=("r20", "mean"), r60=("r60", "mean"), r5=("r5", "mean"),
    ).sort_values(["l1", "tdt"]).reset_index(drop=True)
    gg = l1d.groupby("l1", sort=False)
    l1d["sh20"] = gg["sh"].transform(lambda s: s.rolling(20, min_periods=1).mean())
    l1d["lu20"] = gg["lu"].transform(lambda s: s.rolling(20, min_periods=1).sum())
    l1d["zq20"] = gg["zq"].transform(lambda s: s.rolling(20, min_periods=1).sum())
    for col in ("sh20", "lu20", "zq20"):
        l1d[f"rk_{col}"] = l1d.groupby("tdt")[col].rank(pct=True)
    l1d["ml_sc"] = (l1d["rk_sh20"] + l1d["rk_lu20"] + l1d["rk_zq20"]) / 3.0
    l1_by_dt = {str(d): g.sort_values("ml_sc", ascending=False).reset_index(drop=True) for d, g in l1d.groupby("tdt", sort=False)}

    for dt, grp in panel.groupby("tdt", sort=False):
        dts = str(dt)
        l1g = l1_by_dt[dts]
        top6_l1 = set(l1g.head(6)["l1"].tolist())
        top_l1_by_dt[dts] = top6_l1

        ml_lines = ["", "【二、当前全市场持续主线锚（严格PIT：按近20日资金驻扎+近20日涨停赚钱效应+近20日星球共识排前6大主线L1）】"]
        for rk_i, lr in l1g.head(6).iterrows():
            sub_l3 = grp[grp["l1"] == lr.l1].sort_values(["amt_sh", "lu_cnt", "r5"], ascending=False).head(3)
            subs = "、".join(f"{r.l3}({r.lid},5日{r.r5:+.0f}%,20日{r.r20:+.0f}%,放量{r.rel_vr:.1f}x)" for r in sub_l3.itertuples())
            ml_lines.append(
                f"  {rk_i+1}. {lr.l1} | 20日占比{lr.sh20:.1f}% / 20日涨停{int(lr.lu20)}只 / 60日{lr.r60:+.0f}% / 20日{lr.r20:+.0f}% | 核心子池: {subs}"
            )
        ml_block_by_dt[dts] = ml_lines

        by_dt_l3[dts] = {
            r.lid: (
                f"{r.lid}|{'[主线]' if r.l1 in top6_l1 else '[线外]'}|{r.l1}::{r.l3}|{int(r.n)}|"
                f"{r.t0_mean:+.1f}%|{r.r5:+.1f}%|{r.r20:+.0f}%|{r.r60:+.0f}%|"
                f"{r.amt_sh:.2f}%({r.rel_vr:.2f}x)|{int(r.lu_cnt)}({r.zt_pct:.0f}%)|{r.us_r5:+.1f}%"
            )
            for r in grp.itertuples(index=False)
        }
        us_segs = []
        for lbl, l1_nm in (
            ("AI光模块", "海外AI算力与光模块"), ("半导体", "半导体设备材料与先进封装"),
            ("电网核电", "储能与电网出海"), ("机器人", "人形机器人与具身智能"),
            ("创新药", "创新药与CXO"), ("贵金属", "黄金与白银贵金属"), ("铜铝", "铜铝工业金属"), ("油气", "煤炭油气与能源开采"),
        ):
            sub = grp[grp["l1"] == l1_nm]
            if not sub.empty:
                us_segs.append(f"{lbl}(1日{sub['us_r1'].iloc[0]:+.1f}%/5日{sub['us_r5'].iloc[0]:+.1f}%)")
        us_by_dt[dts] = " | ".join(us_segs)

    pkts = {}
    for dt, pkt in pkts_v2.items():
        lmap = by_dt_l3.get(dt, {})
        lines = pkt["packet_text"].splitlines()
        p1, p3, shown_ids = [], [], []
        sec = 1; in_ov = False; kept = 0
        for ln in lines:
            if ln.startswith("【二A、") or ln.startswith("【二B、"):
                sec = 2; continue
            if ln.startswith("【三、"):
                sec = 3; p3.append(""); p3.append("【四、完整隔夜至今晨重磅催化（用于识别真正从0到1的全新大事 vs 老故事重复）】"); continue
            if sec == 1:
                p1.append(ln)
                if ln.startswith("- 风格资金结构：") and us_by_dt.get(dt):
                    p1.append(f"- 隔夜美股映射（严格截至次日05:00收盘）：{us_by_dt[dt]}")
            elif sec == 2:
                if ln.startswith("L3_") and "|" in ln:
                    lid = ln.split("|", 1)[0].strip()
                    if lid in lmap and lid not in shown_ids:
                        shown_ids.append(lid)
            else:
                if ln.startswith("- 隔夜至今晨重磅快讯"):
                    in_ov, kept = True, 0; p3.append(ln); continue
                if in_ov:
                    if ln.startswith("- "):
                        in_ov = False; p3.append(ln)
                    elif not STALE_FLASH_RE.search(ln) and kept < 6:
                        p3.append(ln); kept += 1
                    continue
                p3.append(ln)
        # Ensure top-6 mainline L1 active sub-tracks are ALWAYS included in candidate table!
        ml_rows = [lmap[lid] for lid in shown_ids if "[主线]" in lmap[lid]]
        out_rows = [lmap[lid] for lid in shown_ids if "[线外]" in lmap[lid]]
        p_tbl = [
            "", f"【三、候选细池精简硬数据（彻底去噪，仅留7列：持续主线 {len(ml_rows)} 条 + 线外异动 {len(out_rows)} 条）】",
            "ID|归属|L1::L3|家数|日涨|5日|20日|60日|全A占比(相对大盘放量)|涨停(占比)|美股5日",
        ] + ml_rows + out_rows
        full_txt = "\n".join(p1 + ml_block_by_dt.get(dt, []) + p_tbl + p3)
        pkts[dt] = {"trade_date": dt, "packet_text": full_txt, "byte_len": len(full_txt.encode("utf-8"))}
    CACHE_V4.write_text(json.dumps(pkts, ensure_ascii=False), encoding="utf-8")
    print(f"Built {len(pkts)} V4 packets -> {CACHE_V4.name} (avg bytes={int(np.mean([x['byte_len'] for x in pkts.values()]))})")
    return pkts


if __name__ == "__main__":
    build_v4_packets()

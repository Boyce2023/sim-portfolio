#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_ai_analyst_2y_v2_replay.py — RD070 V2 近 2 年纯 AI 赛道分析师纠偏盲测引擎

严格遵守四条最高铁律：
1. 严格只做近 2 年（2025-01-01 至 2026-12-14），严禁触碰任何 2021-2024 数据。
2. 只选赛道，彻底不管个股（不输出个股打分、不输出个股买卖点）。
3. 绝对禁止线性加权打分公式；全由 AI 阅读无诱导标签的纯客观事实包自由判断。
4. Buwen 第四条红线：不允许重点考虑超跌/止损/止盈/追高（只能极次要简单考虑），
   严禁把没涨过的滞涨冷门放前排，严禁只因涨多了就把真主升强主线扔进回避池。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import concurrent.futures
import gc
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from build_pit_market_packet_v2 import PitMarketDataStoreV2  # noqa: E402
from run_ai_analyst_2y_replay import (  # noqa: E402
    CLAUDE_HEADLESS,
    DATE_MAX,
    DATE_MIN,
    SUB_NAME_MAP,
    evaluate_all,
    get_replay_schedule,
    parse_analyst_response,
)

PACKETS_CACHE_JSON = THIS_DIR / "_cache_packets_2y_v2.json"
REPLAY_CACHE_JSONL = THIS_DIR / "ai_analyst_replay_v2_cache.jsonl"
REPORT_MD = THIS_DIR / "rd070_ai_analyst_2y_v2_report.md"
SUMMARY_JSON = THIS_DIR / "rd070_ai_analyst_2y_v2_summary.json"
V1_SUMMARY_JSON = THIS_DIR / "rd070_ai_analyst_2y_summary.json"

ANALYST_SYSTEM_PROMPT = """你是一位顶级的 A 股买方策略分析师，专职研判未来 7 至 15 个交易日最具主升浪爆发力的行业赛道（只判断赛道，绝对不谈个股买卖点、不编造数据、不说空话套话）。

【核心研判原则与最高红线（必须严格遵守）】
你的核心任务是站在「前视镜」判断未来 7 至 15 天谁最可能继续走出强主升浪、上涨弹性最大：
1. **绝对禁止以「超跌/低位/滞涨/没涨过」为主要理由去选冷门弱势板块！** 没涨过往往是因为缺乏真实产业催化或大资金根本不认可，严禁把没涨过的滞涨冷门排在看多前排去赌弱势补涨。
2. **绝对禁止仅仅因为「近 5 天或 10 天涨多了（所谓追高）」就把正在主升加速、大资金持续涌入、催化不断发酵的强主线放进回避池！** 真正的主升强主线往往在持续换手和分歧中继续加速。
3. **关于超跌、追高、止盈、止损的态度**：这些因素在你的研判中**只能作为极次要背景简单提一句**，绝不能主导排序或回避决策。
4. **真正的核心判断抓手（未来 7 至 15 天谁能走强主升）**：
   - **(a) 催化够不够硬、有没有持续发酵空间**：重点看真实产业景气变化、重大政策会议、知识星球涨价缺货/大订单/纪要数量与热度异动（z60）、以及美股同产业链强映射；判断是「一日游脉冲」还是「能持续发酵半个月的主线大催化」。
   - **(b) 大资金真金白银有没有在买**：重点看成交占比够不够大（容量足以承载大资金）、份额连续流入、龙虎榜机构净买、核心大票净涨跌、以及换手涨停广度强弱。
5. **什么才算真该回避（只回避真硬伤，绝不因「涨多了」乱回避主升强主线）**：
   - 仅回避明确硬伤方向：① 高标缩量一字强顶且叠加减值/立案/监管函/减持毒丸雷；② 龙虎榜机构大举净卖出且成交占比明显萎缩；③ 纯轻仓小盘（成交占比极小、无机构净买、无硬催化）的虚火跟风，或全无催化与资金流出的纯弱势方向。

【写作与输出要求】
- 每天市场矛盾不同，严禁套用固定格式、四步模板或机械八股文！直接抓住当天最核心的一两条真实矛盾，自由、犀利、简短写 150 至 320 字买方盘后笔记即可。
- 必须在回复最后单独附上一个标准 JSON 代码块（仅此一个 JSON 块，ID 精确复制数据包里的 `SUB_*` 编号）：
```json
{
  "core_contradiction": "一句话点破当前盘面最核心矛盾",
  "bullish_tracks": ["SUB_TOP1_ID", "SUB_TOP2_ID"],
  "avoid_tracks": ["SUB_AVOID1_ID", "SUB_AVOID2_ID"],
  "next_day_anchor": "一句话次日开盘最关键观察锚"
}
```
约束：
1. `bullish_tracks` 从数据包第二部分的 `SUB_*` 列表中选 **1 至 3 个**未来 7 至 15 日最具强主升（>=5% 甚至 >=10%）潜力的赛道，按看好程度从高到低排序（Top 1 放第一位）。大资金仍在进攻且催化未证伪的强主线，大胆排进 Top 1。
2. `avoid_tracks` 选 **2 至 3 个**确实存在退潮/踩雷/机构撤离或轻仓虚火硬伤的 `SUB_*` 赛道（严禁把机构在买、份额在升、催化仍在的主升强主线仅因涨多了放入回避池）。
3. 严禁出现任何个股代码或荐股语句。"""

_WRITE_LOCK = threading.Lock()


FORBIDDEN_PACKET_TOKENS = ("滞涨升份额", "分歧吸金", "高位分歧", "失血", "fwd_", "score_")
RE_DATE_LEAK = re.compile(r"(?:202[4-9]|2[56](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|\d{1,2}月\d{1,2}日|星期[一二三四五六日天])")


def audit_v2_packets(packets: dict[str, dict[str, Any]]) -> None:
    """Assert all 48 packets have 0 subjective tags, 0 fwd_/score_, 0 date/weekday leaks, 60 themes."""
    for dt, pkt in packets.items():
        txt = pkt["packet_text"]
        for tok in FORBIDDEN_PACKET_TOKENS:
            assert tok not in txt, f"V2 packet leak on {dt}: found forbidden token {tok}"
        m = RE_DATE_LEAK.findall(txt)
        assert not m, f"V2 packet date leak on {dt}: {m}"
        assert pkt.get("n_themes_shown") == 60, f"Expected 60 themes on {dt}, got {pkt.get('n_themes_shown')}"


def build_or_load_packets_v2(target_dates: list[tuple[str, str, str]], rebuild: bool = False) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if PACKETS_CACHE_JSON.exists() and not rebuild:
        try:
            cached = json.loads(PACKETS_CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    need = [(dt, sid, kind) for dt, sid, kind in target_dates if dt not in cached]
    if need:
        print(f"[Packets V2] Building {len(need)} clean packets in single RAM pass...", flush=True)
        store = PitMarketDataStoreV2()
        for dt, sid, kind in need:
            pkt = store.build_packet(dt, section_id=sid, anonymize=True)
            pkt["kind"] = kind
            cached[dt] = pkt
        del store
        gc.collect()
        audit_v2_packets(cached)
        tmp = PACKETS_CACHE_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, PACKETS_CACHE_JSON)
        print(f"[Packets V2] Audited & cached {len(cached)} clean packets to {PACKETS_CACHE_JSON.name}", flush=True)
    else:
        audit_v2_packets(cached)
    return cached


def load_replay_cache_v2() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not REPLAY_CACHE_JSONL.exists():
        return out
    for ln in REPLAY_CACHE_JSONL.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
            dt = str(rec.get("trade_date") or "")
            if dt and rec.get("parsed"):
                out[dt] = rec
        except Exception:
            pass
    return out


def append_replay_cache_v2(rec: dict[str, Any]) -> None:
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with _WRITE_LOCK:
        with open(REPLAY_CACHE_JSONL, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def call_ai_analyst_v2(packet_text: str, timeout_sec: int = 180) -> tuple[dict[str, Any] | None, str, float]:
    full_prompt = f"{ANALYST_SYSTEM_PROMPT}\n\n以下是今日客观市场事实数据包：\n\n{packet_text}"
    t0 = time.time()
    last_err = ""
    for attempt in range(3):
        try:
            proc = subprocess.run(
                [CLAUDE_HEADLESS, "--effort", "high", "--timeout", str(timeout_sec), "-p", full_prompt],
                capture_output=True, text=True, timeout=timeout_sec + 15,
            )
            elapsed = round(time.time() - t0, 2)
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = parse_analyst_response(proc.stdout)
                if parsed is not None:
                    return parsed, proc.stdout.strip(), elapsed
                last_err = f"parse_failed: {proc.stdout.strip()[:240]}"
            else:
                last_err = f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[:240]}"
        except Exception as e:
            last_err = f"exc: {e}"
        time.sleep(2.0 * (attempt + 1))
    return None, last_err, round(time.time() - t0, 2)


def run_analyst_batch_v2(packets: dict[str, dict[str, Any]], dates_to_run: list[str], workers: int = 3) -> dict[str, dict[str, Any]]:
    cache = load_replay_cache_v2()
    pending = [dt for dt in dates_to_run if dt not in cache]
    print(f"[AI Replay V2] Total={len(dates_to_run)}, Cached={len(dates_to_run)-len(pending)}, Pending={len(pending)}, Workers={workers}", flush=True)
    if not pending:
        return cache

    def _worker(dt: str) -> dict[str, Any] | None:
        pkt = packets[dt]
        parsed, raw_out, elapsed = call_ai_analyst_v2(pkt["packet_text"])
        if parsed is None:
            print(f"[FAIL] {dt} ({pkt['section_id']}) elapsed={elapsed}s err={raw_out[:120]}", flush=True)
            return None
        rec = {
            "trade_date": dt,
            "section_id": pkt["section_id"],
            "kind": pkt.get("kind", "replay"),
            "byte_len": pkt["byte_len"],
            "elapsed_sec": elapsed,
            "parsed": parsed,
            "raw_output": raw_out,
        }
        append_replay_cache_v2(rec)
        b_names = [f"{SUB_NAME_MAP.get(t, t)}({t})" for t in parsed["bullish_tracks"]]
        print(f"[OK] {dt} ({pkt['section_id']}) {elapsed}s -> Top1-3: {', '.join(b_names)}", flush=True)
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 3)) as ex:
        futs = {ex.submit(_worker, dt): dt for dt in pending}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None:
                cache[res["trade_date"]] = res
    return cache


def write_outputs_v2(eval_res: dict[str, Any], live_records: dict[str, dict[str, Any]]) -> None:
    v1_sum = json.loads(V1_SUMMARY_JSON.read_text(encoding="utf-8")) if V1_SUMMARY_JSON.exists() else {}
    v1_ws = v1_sum.get("window_stats", {})
    v1_aug_map = {r["trade_date"]: r for r in v1_sum.get("aug_nov_2026_details", [])}
    ws = eval_res["window_stats"]
    aug_rows = [r for r in eval_res["per_date_rows"] if "2026-08-01" <= r["trade_date"] <= "2026-11-30"]

    v2_vs_v1 = {}
    for wname in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        h2 = ws[wname]["horizons"]["15d"]
        h1 = v1_ws.get(wname, {}).get("horizons", {}).get("15d", {})
        v2_vs_v1[wname] = {
            "v2_top1_mean": h2["ai_top1"]["mean"],
            "v1_top1_mean": h1.get("ai_top1", {}).get("mean"),
            "v2_top1_ge5": h2["ai_top1"]["ge5_pct"],
            "v1_top1_ge5": h1.get("ai_top1", {}).get("ge5_pct"),
            "v2_top3_best_mean": h2["ai_top3_best"]["mean"],
            "v1_top3_best_mean": h1.get("ai_top3_best", {}).get("mean"),
            "v2_top3_best_ge5": h2["ai_top3_best"]["ge5_pct"],
            "v1_top3_best_ge5": h1.get("ai_top3_best", {}).get("ge5_pct"),
            "v2_avoid_mean": h2["ai_avoid_mean"],
            "v1_avoid_mean": h1.get("ai_avoid_mean"),
        }

    summary = {
        "project": "RD070_V2",
        "window_policy": "STRICT_2Y_2025_2026_ONLY",
        "date_range": [DATE_MIN, DATE_MAX],
        "n_replay_sections": len(eval_res["per_date_rows"]),
        "window_stats": ws,
        "v2_vs_v1_15d": v2_vs_v1,
        "aug_nov_2026_details": aug_rows,
        "live_reports": {dt: live_records[dt]["parsed"] for dt in ("2026-12-11", "2026-12-14") if dt in live_records},
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


    lines = [
        "# RD070 V2 纠偏盲测回放与实盘报告（2025-01-01 至 2026-12-14）",
        "",
        "## 一、V2 纠偏核心改动（严格落实第四条红线）",
        "1. **洗净事实数据包**：彻底删除 `滞涨升份额`、`分歧吸金`、`高位分歧`、`失血` 与 `[避雷风险]` 误标等全部诱导词，删掉切片列并取消预设过滤，展示全量 60 个 `SUB_THEME` 纯客观数字表。",
        "2. **重写自由研判提示词**：明确禁止以「超跌/低位/滞涨/没涨过」选冷门弱势板块，禁止只因近 5 至 10 日涨多就把主升强主线扔进回避池；超跌/止损/止盈/追高仅作极次要背景，核心聚焦产业/星球催化发酵空间与大资金真实进攻。",
        "",
        "## 二、V2 vs V1 硬验收总对比（后 15 个交易日实际最大涨幅）",
        "| 时间窗 | 截面数 | V2 Top1均值 (vs V1) | V2 Top1超5%率 (vs V1) | V2 Top1-3最优均值 (vs V1) | V2 Top1-3超5%率 (vs V1) | V2 回避均值 (vs V1) | T4 Top1 | 随机60均值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for wname in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        c = v2_vs_v1[wname]
        h2 = ws[wname]["horizons"]["15d"]
        n = ws[wname]["n_sections"]
        lines.append(
            f"| {wname} | {n} | **{c['v2_top1_mean']:.2f}%** ({c['v1_top1_mean']:.2f}%) | "
            f"**{c['v2_top1_ge5']:.1f}%** ({c['v1_top1_ge5']:.1f}%) | "
            f"**{c['v2_top3_best_mean']:.2f}%** ({c['v1_top3_best_mean']:.2f}%) | "
            f"**{c['v2_top3_best_ge5']:.1f}%** ({c['v1_top3_best_ge5']:.1f}%) | "
            f"**{c['v2_avoid_mean']:.2f}%** ({c['v1_avoid_mean']:.2f}%) | "
            f"{h2['t4_top1']['mean']:.2f}% | {h2['rand60']['mean']:.2f}% |"
        )

    lines.extend([
        "",
        "### V2 全指标分窗明细（7日 / 10日 / 15日）",
        "| 时间窗 | 周期 | V2 Top1均值 | V2 Top1中位数 | V2 Top1-3最优均值(>=5%率) | V2 Top1-3等权 | V2 回避均值 | T4 Top1 | 随机60均值 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for wname in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        for H in (7, 10, 15):
            h = ws[wname]["horizons"][f"{H}d"]
            lines.append(
                f"| {wname} | {H}日 | {h['ai_top1']['mean']:.2f}% | {h['ai_top1']['median']:.2f}% | "
                f"{h['ai_top3_best']['mean']:.2f}% ({h['ai_top3_best']['ge5_pct']:.1f}%) | "
                f"{h['ai_top3_mean']['mean']:.2f}% | {h['ai_avoid_mean']:.2f}% | {h['t4_top1']['mean']:.2f}% | {h['rand60']['mean']:.2f}% |"
            )

    lines.extend(["", "## 三、2026年8至11月逐截面 V2 vs V1 直接对照", ""])
    for r in aug_rows:
        r1 = v1_aug_map.get(r["trade_date"], {})
        b_pairs = [
            f"{nm}({tid}): 7d={r['ai_top3_rets_7d'][i]*100:+.2f}%, 10d={r['ai_top3_rets_10d'][i]*100:+.2f}%, 15d={r['ai_top3_rets_15d'][i]*100:+.2f}%"
            for i, (tid, nm) in enumerate(zip(r["ai_bull_ids"], r["ai_bull_names"]))
        ]
        v1_t1 = f"{r1.get('ai_top1_15d', 0)*100:+.2f}%({r1.get('ai_bull_names', ['?'])[0]})" if r1 else "NA"
        v1_av = f"{r1.get('ai_avoid_mean_15d', 0)*100:+.2f}%" if r1 else "NA"
        lines.extend([
            f"### {r['trade_date']}（盲测编号 {r['section_id']}）",
            f"- **核心矛盾**：{r['core_contradiction']}",
            f"- **V2 看多赛道及后7/10/15日**：" + "；".join(b_pairs),
            f"- **Top 1 对照**：V2 **{r['ai_top1_15d']*100:+.2f}%** vs V1 {v1_t1} | V2 Top1-3最优 **{r['ai_top3_best_15d']*100:+.2f}%** | T4 Top1 {r['t4_top1_15d']*100:+.2f}% | 随机 {r['rand60_mean_15d']*100:+.2f}%",
            f"- **回避赛道对照**：V2 {', '.join(r['ai_avoid_names'])}（后15日均值 **{r['ai_avoid_mean_15d']*100:+.2f}%** vs V1 {v1_av}）",
            f"- **V2 分析师笔记**：{r['essay']}",
            "",
        ])

    lines.extend(["## 四、V2 最新实时盲测报告（2026-12-11 & 2026-12-14）", ""])
    for dt_lbl in ("2026-12-11", "2026-12-14"):
        rec = live_records.get(dt_lbl)
        if not rec:
            continue
        p = rec["parsed"]
        bull_s = "、".join(f"{SUB_NAME_MAP.get(t, t)}({t})" for t in p["bullish_tracks"])
        av_s = "、".join(f"{SUB_NAME_MAP.get(t, t)}({t})" for t in p["avoid_tracks"])
        lines.extend([
            f"### {dt_lbl} V2 收盘盲态实盘报告（编号 {rec['section_id']}）",
            f"- **核心矛盾**：{p['core_contradiction']}",
            f"- **核心看多赛道**：{bull_s}",
            f"- **明确回避赛道**：{av_s}",
            f"- **次日观察锚**：{p['next_day_anchor']}",
            "",
            p["essay"],
            "",
        ])

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="RD070 V2 2Y AI Track Analyst Replay")
    parser.add_argument("--test-samples", action="store_true", help="Test 2026-08-06, 2026-09-17, 2026-12-14")
    parser.add_argument("--run-all", action="store_true", help="Run full 46-section 2Y blind replay + 2 live dates")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate cached V2 jsonl and regenerate report/summary")
    parser.add_argument("--rebuild-packets", action="store_true", help="Force rebuild V2 packet cache")
    parser.add_argument("--workers", type=int, default=3, help="Max concurrent claude-headless workers (<=3)")
    args = parser.parse_args()

    replay_dates, live_dates = get_replay_schedule()
    target_tuples = [(dt, f"#{i+1:02d}", "replay") for i, dt in enumerate(replay_dates)] + [
        ("2026-12-11", "#LIVE_1211", "live"),
        ("2026-12-14", "#LIVE_1214", "live"),
    ]
    packets = build_or_load_packets_v2(target_tuples, rebuild=args.rebuild_packets)

    if args.test_samples:
        test_dts = ["2026-08-06", "2026-09-17", "2026-12-14"]
        res = run_analyst_batch_v2(packets, test_dts, workers=min(args.workers, 3))
        for dt in test_dts:
            r = res[dt]
            p = r["parsed"]
            print(f"\n=== {dt} ({r['section_id']}, {r['elapsed_sec']}s) ===")
            print("核心矛盾:", p["core_contradiction"])
            print("看多:", [(t, SUB_NAME_MAP.get(t, t)) for t in p["bullish_tracks"]])
            print("回避:", [(t, SUB_NAME_MAP.get(t, t)) for t in p["avoid_tracks"]])
            print("笔记:", p["essay"])
        return

    if args.eval_only:
        cache = load_replay_cache_v2()
        eval_res = evaluate_all(replay_dates, cache)
        write_outputs_v2(eval_res, cache)
        print("=== V2 EVAL DONE ===", flush=True)
        return

    if args.run_all:
        all_dts = replay_dates + live_dates
        cache = run_analyst_batch_v2(packets, all_dts, workers=min(args.workers, 3))
        eval_res = evaluate_all(replay_dates, cache)
        write_outputs_v2(eval_res, cache)
        print("=== V2 ALL DONE ===", flush=True)
        print(json.dumps(eval_res["window_stats"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

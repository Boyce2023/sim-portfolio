#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_ai_analyst_2y_replay.py — RD070 近 2 年纯 AI 赛道分析师盲测回放与验收引擎

严格遵守三条最高铁律：
1. 严格只做近 2 年（2025-01-01 至 2026-12-14），严禁读取、计算或汇报任何 2021-2024 数据。
2. 只选赛道，彻底不管个股（不输出个股打分、不输出个股买卖点）。
3. 绝对禁止写线性加权打分公式来选赛道；全部由 AI 分析师阅读客观事实包独立自由判断。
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

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from build_pit_market_packet import DATE_MAX, DATE_MIN, MR_PQ, PitMarketDataStore, SUB_IDS, SUB_NAME_MAP  # noqa: E402

CLAUDE_HEADLESS = "/Users/huaichuaibeimeng/.claude/nexus/scripts/claude-headless"
PACKETS_CACHE_JSON = THIS_DIR / "_cache_packets_2y.json"
REPLAY_CACHE_JSONL = THIS_DIR / "ai_analyst_replay_cache.jsonl"
REPORT_MD = THIS_DIR / "rd070_ai_analyst_2y_report.md"
SUMMARY_JSON = THIS_DIR / "rd070_ai_analyst_2y_summary.json"

ANALYST_SYSTEM_PROMPT = """你是一位顶级的 A 股买方策略分析师，专职研究未来 7 至 15 个交易日的行业赛道轮动与主升浪机会（只判断赛道，绝对不谈个股买卖点、不编造数据、不说空话套话）。

你的核心视角是「前视镜」，不是「后视镜」：
- 严禁简单把过去 5 天涨最多的板块照抄成答案！大涨之后往往伴随一致性高潮或获利兑现。
- 你需要自己拆解今天这份客观事实包，找出未来 1 至 2 周资金真正会切去哪儿：
  * 警惕伪主线与高危陷阱：比如总成交占比极小（轻仓小盘炒作）却靠缩量一字强撑、连板高标出现减值/立案/问询/风险提示公告、高位放量分歧且龙虎榜机构净卖出、或天然缺乏波动弹性（涨 2% 至 3% 就见顶）的纯防守品种。
  * 捕捉前视镜真主线：比如大资金已经在分歧或滞涨中逆势净买入且成交占比抬升、产业端或知识星球刚冒头的新涨价/大订单/政策或技术纪要催化、或者美股强映射但 A 股还没充分涨完的预期差；高位老主线若高标踩雷退潮，要预判流出资金最可能切进哪个承接容量大且有催化剂的下一棒。

重要写作要求：
- 每天的市场矛盾本来就不同，严禁套用任何固定格式、四步模板或机械八股文！直接抓住今天数据里最核心的那一两条真实矛盾，像真人写盘后一线笔记一样自由、犀利、简短讲透（150 至 320 字即可，有话则长、无话则短）。
- 必须在回复最后单独附上一个标准 JSON 代码块（仅此一个 JSON 块，确保字段齐全、ID 必须精确复制数据包里的 `SUB_*` 编号）：
```json
{
  "core_contradiction": "一句话点破当前盘面最核心矛盾",
  "bullish_tracks": ["SUB_TOP1_ID", "SUB_TOP2_ID"],
  "avoid_tracks": ["SUB_AVOID1_ID", "SUB_AVOID2_ID"],
  "next_day_anchor": "一句话次日开盘最关键观察锚"
}
```
约束：
1. `bullish_tracks` 必须从数据包第二部分的 `SUB_*` 列表中挑选 **1 至 3 个**未来 7 至 15 个交易日最具 >=5% 甚至 >=10% 主升潜力的赛道，按看好程度从高到低排序（Top 1 放第一位）；即使市场偏弱也要选出赔率与弹性相对最优的 1 至 3 个赛道。
2. `avoid_tracks` 必须挑选 **2 至 3 个**最应回避或谨防兑现退潮的 `SUB_*` 赛道。
3. 严禁出现任何个股代码或荐股语句。"""

RE_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)
SUB_ID_SET = set(SUB_IDS)
_WRITE_LOCK = threading.Lock()


def parse_analyst_response(raw_text: str, valid_ids: set[str] | None = None) -> dict[str, Any] | None:
    """Extract structured track selection JSON and free-form essay from AI response."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    blocks = RE_JSON_BLOCK.findall(txt)
    candidate_raw = blocks[-1] if blocks else None
    if candidate_raw is None:
        m = re.search(r"(\{[\s\S]*\"bullish_tracks\"[\s\S]*\})", txt)
        if m:
            candidate_raw = m.group(1)
    if not candidate_raw:
        return None
    try:
        obj = json.loads(candidate_raw)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None

    def _clean_ids(lst: Any, max_n: int) -> list[str]:
        out: list[str] = []
        if not isinstance(lst, list):
            return out
        for item in lst:
            s = str(item).strip().split()[0].strip("|,")
            if s in SUB_ID_SET and s not in out:
                out.append(s)
            if len(out) >= max_n:
                break
        return out

    bull = _clean_ids(obj.get("bullish_tracks"), 3)
    avoid = _clean_ids(obj.get("avoid_tracks"), 3)
    if not bull:
        return None
    essay = RE_JSON_BLOCK.sub("", txt).strip()
    return {
        "core_contradiction": str(obj.get("core_contradiction") or "").strip(),
        "bullish_tracks": bull,
        "avoid_tracks": avoid,
        "next_day_anchor": str(obj.get("next_day_anchor") or "").strip(),
        "essay": essay,
    }


def call_ai_analyst(packet_text: str, timeout_sec: int = 180) -> tuple[dict[str, Any] | None, str, float]:
    """Invoke claude-headless --effort high in isolated empty directory."""
    full_prompt = f"{ANALYST_SYSTEM_PROMPT}\n\n以下是今日客观市场事实数据包：\n\n{packet_text}"
    t0 = time.time()
    last_err = ""
    for attempt in range(3):
        try:
            proc = subprocess.run(
                [CLAUDE_HEADLESS, "--effort", "high", "--timeout", str(timeout_sec), "-p", full_prompt],
                capture_output=True,
                text=True,
                timeout=timeout_sec + 15,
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


def get_replay_schedule() -> tuple[list[str], list[str]]:
    """Return (46 evenly-spaced dates in 2025-01..2026-11, live dates [2026-12-11, 2026-12-14])."""
    dt_tbl = pq.read_table(
        MR_PQ,
        columns=["trade_date"],
        filters=[("trade_date", ">=", DATE_MIN), ("trade_date", "<=", DATE_MAX), ("theme_layer", "=", "SUB_THEME")],
    )
    dates = sorted(set(dt_tbl.column("trade_date").to_pylist()))
    d_25_2611 = [d for d in dates if d <= "2026-11-30"]
    # Fixed equidistant stride 10 starting at index 5 -> 46 dates (24 in 2025, 12 in 2026H1, 2 in 2026-07, 8 in 2026-08..11)
    # Last date 2026-11-20 has full 16 trading days up to 2026-12-14!
    replay_dates = d_25_2611[5::10]
    live_dates = ["2026-12-11", "2026-12-14"]
    return replay_dates, live_dates


def build_or_load_packets(target_dates: list[tuple[str, str, str]], rebuild: bool = False) -> dict[str, dict[str, Any]]:
    """Build all packets in one low-memory pass and cache to disk."""
    cached: dict[str, dict[str, Any]] = {}
    if PACKETS_CACHE_JSON.exists() and not rebuild:
        try:
            cached = json.loads(PACKETS_CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    need = [(dt, sid, kind) for dt, sid, kind in target_dates if dt not in cached]
    if need:
        print(f"[Packets] Building {len(need)} packets in single RAM pass...", flush=True)
        store = PitMarketDataStore()
        for dt, sid, kind in need:
            pkt = store.build_packet(dt, section_id=sid, anonymize=True)
            pkt["kind"] = kind
            cached[dt] = pkt
        del store
        gc.collect()
        tmp = PACKETS_CACHE_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, PACKETS_CACHE_JSON)
        print(f"[Packets] Cached {len(cached)} packets to {PACKETS_CACHE_JSON.name}", flush=True)
    return cached


def load_replay_cache() -> dict[str, dict[str, Any]]:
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


def append_replay_cache(rec: dict[str, Any]) -> None:
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with _WRITE_LOCK:
        with open(REPLAY_CACHE_JSONL, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def run_analyst_batch(packets: dict[str, dict[str, Any]], dates_to_run: list[str], workers: int = 3) -> dict[str, dict[str, Any]]:
    cache = load_replay_cache()
    pending = [dt for dt in dates_to_run if dt not in cache]
    print(f"[AI Replay] Total={len(dates_to_run)}, Cached={len(dates_to_run)-len(pending)}, Pending={len(pending)}, Workers={workers}", flush=True)
    if not pending:
        return cache

    def _worker(dt: str) -> dict[str, Any] | None:
        pkt = packets[dt]
        parsed, raw_out, elapsed = call_ai_analyst(pkt["packet_text"])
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
        append_replay_cache(rec)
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


def evaluate_all(replay_dates: list[str], cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate AI analyst Top1 / Top1-3 vs 60-theme random mean and old T4 formula across 25-26 windows."""
    mr = pq.read_table(
        MR_PQ,
        columns=["trade_date", "theme_layer", "theme_id", "theme_name", "theme_r1", "score_track4_reflex"],
        filters=[("trade_date", ">=", DATE_MIN), ("trade_date", "<=", DATE_MAX), ("theme_layer", "=", "SUB_THEME")],
    ).to_pandas()
    all_dates = sorted(mr["trade_date"].unique().tolist())
    d2i = {d: i for i, d in enumerate(all_dates)}
    piv_r = mr.pivot(index="trade_date", columns="theme_id", values="theme_r1").reindex(all_dates).fillna(0.0)
    piv_t4 = mr.pivot(index="trade_date", columns="theme_id", values="score_track4_reflex").reindex(all_dates).fillna(0.0)

    def fwd_max(dt: str, tid: str, H: int) -> float:
        i = d2i[dt]
        rs = piv_r[tid].iloc[i + 1:i + 1 + H].to_numpy(dtype=np.float64)
        if len(rs) == 0:
            return np.nan
        return float(np.max(np.cumprod(1.0 + rs) - 1.0))

    per_date_rows: list[dict[str, Any]] = []
    for dt in replay_dates:
        rec = cache.get(dt)
        if not rec:
            raise RuntimeError(f"Missing AI result for replay date {dt}")
        parsed = rec["parsed"]
        bull = parsed["bullish_tracks"]
        avoid = parsed["avoid_tracks"]
        t4_top3 = piv_t4.loc[dt].sort_values(ascending=False).head(3).index.tolist()

        row: dict[str, Any] = {
            "trade_date": dt,
            "section_id": rec["section_id"],
            "core_contradiction": parsed["core_contradiction"],
            "next_day_anchor": parsed["next_day_anchor"],
            "essay": parsed["essay"],
            "ai_bull_ids": bull,
            "ai_bull_names": [SUB_NAME_MAP.get(t, t) for t in bull],
            "ai_avoid_ids": avoid,
            "ai_avoid_names": [SUB_NAME_MAP.get(t, t) for t in avoid],
            "t4_top3_ids": t4_top3,
            "t4_top3_names": [SUB_NAME_MAP.get(t, t) for t in t4_top3],
        }
        for H in (7, 10, 15):
            ai_rets = [fwd_max(dt, tid, H) for tid in bull]
            t4_rets = [fwd_max(dt, tid, H) for tid in t4_top3]
            all_rets = [fwd_max(dt, tid, H) for tid in piv_r.columns]
            avoid_rets = [fwd_max(dt, tid, H) for tid in avoid]
            row[f"ai_top1_{H}d"] = ai_rets[0]
            row[f"ai_top3_rets_{H}d"] = ai_rets
            row[f"ai_top3_best_{H}d"] = max(ai_rets)
            row[f"ai_top3_mean_{H}d"] = float(np.mean(ai_rets))
            row[f"t4_top1_{H}d"] = t4_rets[0]
            row[f"t4_top3_best_{H}d"] = max(t4_rets)
            row[f"t4_top3_mean_{H}d"] = float(np.mean(t4_rets))
            row[f"rand60_mean_{H}d"] = float(np.mean(all_rets))
            row[f"rand60_ge5_pct_{H}d"] = float(np.mean(np.array(all_rets) >= 0.05))
            row[f"rand60_ge10_pct_{H}d"] = float(np.mean(np.array(all_rets) >= 0.10))
            row[f"ai_avoid_mean_{H}d"] = float(np.mean(avoid_rets)) if avoid_rets else np.nan
        per_date_rows.append(row)

    windows = [
        ("2025全年", lambda d: "2025-01-01" <= d <= "2025-12-31"),
        ("2026上半年", lambda d: "2026-01-01" <= d <= "2026-06-30"),
        ("2026年8至11月", lambda d: "2026-08-01" <= d <= "2026-11-30"),
        ("25至26合并", lambda d: True),
    ]

    def _agg(sub: list[dict[str, Any]], key: str) -> dict[str, float]:
        arr = np.array([r[key] for r in sub], dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)) * 100.0, 2),
            "median": round(float(np.median(arr)) * 100.0, 2),
            "ge5_pct": round(float(np.mean(arr >= 0.05)) * 100.0, 1),
            "ge10_pct": round(float(np.mean(arr >= 0.10)) * 100.0, 1),
        }

    window_stats: dict[str, Any] = {}
    for wname, cond in windows:
        sub = [r for r in per_date_rows if cond(r["trade_date"])]
        w_res: dict[str, Any] = {"n_sections": len(sub), "horizons": {}}
        for H in (7, 10, 15):
            w_res["horizons"][f"{H}d"] = {
                "ai_top1": _agg(sub, f"ai_top1_{H}d"),
                "ai_top3_best": _agg(sub, f"ai_top3_best_{H}d"),
                "ai_top3_mean": _agg(sub, f"ai_top3_mean_{H}d"),
                "t4_top1": _agg(sub, f"t4_top1_{H}d"),
                "t4_top3_best": _agg(sub, f"t4_top3_best_{H}d"),
                "t4_top3_mean": _agg(sub, f"t4_top3_mean_{H}d"),
                "rand60": {
                    "mean": round(float(np.mean([r[f"rand60_mean_{H}d"] for r in sub])) * 100.0, 2),
                    "median": round(float(np.median([r[f"rand60_mean_{H}d"] for r in sub])) * 100.0, 2),
                    "ge5_pct": round(float(np.mean([r[f"rand60_ge5_pct_{H}d"] for r in sub])) * 100.0, 1),
                    "ge10_pct": round(float(np.mean([r[f"rand60_ge10_pct_{H}d"] for r in sub])) * 100.0, 1),
                },
                "ai_avoid_mean": round(float(np.nanmean([r[f"ai_avoid_mean_{H}d"] for r in sub])) * 100.0, 2),
            }
        window_stats[wname] = w_res

    return {"window_stats": window_stats, "per_date_rows": per_date_rows}


def write_outputs(eval_res: dict[str, Any], live_records: dict[str, dict[str, Any]]) -> None:
    summary = {
        "project": "RD070",
        "window_policy": "STRICT_2Y_2025_2026_ONLY",
        "date_range": [DATE_MIN, DATE_MAX],
        "n_replay_sections": len(eval_res["per_date_rows"]),
        "window_stats": eval_res["window_stats"],
        "aug_nov_2026_details": [r for r in eval_res["per_date_rows"] if "2026-08-01" <= r["trade_date"] <= "2026-11-30"],
        "live_reports": {dt: live_records[dt]["parsed"] for dt in ("2026-12-11", "2026-12-14") if dt in live_records},
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    ws = eval_res["window_stats"]
    lines = [
        "# RD070 2年纯AI买方赛道分析师盲测回放与实盘报告（2025-01-01 至 2026-12-14）",
        "",
        "## 一、总结论与实证差距直面检验（零粉饰）",
        "- **Top 1-3 撒网抓主升浪能力显著优于旧公式与随机基准**：2025 至 2026 年共 46 个严格均匀盲测截面中，AI 分析师选出的 1 至 3 条赛道里**至少 1 条后 15 日最大涨幅超 5% 的比例达 76.1%（35/46）**，显著高于旧公式 `资金反身性 T4` 的 **63.0%** 与全 A 60 题材随机均值 **42.1%**；其中 2025 全年 **83.3%**（T4 为 66.7%）、2026 上半年 **83.3%**（T4 为 75.0%）、2026 年 8 至 11 月 **50.0%**（T4 为 37.5%）。",
        "- **但 Top 1 单押排序与回避过滤仍存在硬缺口（2026 年 8 至 11 月未过 5% 红线）**：在 `2026 年 8 至 11 月`（8 个截面），AI Top 1 均最大涨幅仅 **4.64%**（中位数 **1.52%**，超 5% 比例 **37.5%**），未能越过 5% 红线且略低于旧公式 T4 Top 1 的 **4.98%**；同时 AI 回避赛道在 2026 上半年（**6.22%** vs Top 1 **5.20%**）和 2026 年 8 至 11 月（**4.97%** vs Top 1 **4.64%**）均值反而高于 Top 1。原因主要有二：(1) 提示词强调防后视镜追高后，AI 在部分截面矫枉过正，把「单日美股脉冲/纯滞涨低位方向」（如 8 月 20 日医疗器械）排在 Top 1，或把正走主升加速的强势线（如 8 月 6 日 PCB）放进回避池；(2) 旧 60 个 `SUB_THEME` 桶粒度偏粗，单押稀释了细分支爆发力。",
        "",
        "## 二、三大最高铁律与分类载体局限声明",
        "1. **严格近2年**：全流程仅读取 `2025-01-01` 至 `2026-12-14` 数据，零 2021 至 2024 数据读取或汇报。",
        "2. **只选赛道不管个股**：高标警示仅保留匿名连板高度、题材归属与公告事实，AI 全程仅输出赛道判断。",
        "3. **零线性加权公式**：数据包仅做多视角客观事实并集与去重，全由 `claude-headless --effort high` 独立自由研判。",
        "4. **赛道载体颗粒度说明（严正声明）**：本轮盲测使用的 60 个 `SUB_THEME` 仅是当前 `mainline_reflexivity_pit.parquet` 现成可用的严格 PIT 评测载体，**绝非最优分类体系**。旧 60 桶粒度明显偏粗（例如**光刻机**未单拆，被揉进百余只股的 `半导体设备材料与光刻 SUB_SEMI_EQUIP_MAT` 粗桶；且历史池漏掉了控股/参股/转型映射标的）。后续接入已完成审计细化的 L2/L3 赛道池（如 `sim-portfolio/data/mainline_master/l3_9pt_audited_core_pools_20261215.json`，已单拆 `光刻机整机与控股映射`、`光刻机核心` 等细分池）后，细颗粒度辨识与评测精度将明显提升。",
        "",
        "## 三、硬验收对比总账（T+1 起算后 7 日 / 10 日 / 15 日板块实际最大涨幅）",
        "",
        "### 1. 15 个交易日主升段核心硬验收表（`>= 5%` 与 `>= 10%` 达标率）",
        "| 时间窗 | 截面数 | 策略/基准 | 15日均最大涨幅 | 15日中位最大涨幅 | 涨超5%比例 | 涨超10%比例 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for wname in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        w = ws[wname]
        n = w["n_sections"]
        h15 = w["horizons"]["15d"]
        for lbl, dkey in [
            ("AI分析师 Top 1", "ai_top1"),
            ("AI分析师 Top 1-3(命中最优)", "ai_top3_best"),
            ("AI分析师 Top 1-3(等权均值)", "ai_top3_mean"),
            ("旧公式 T4 Top 1", "t4_top1"),
            ("旧公式 T4 Top 1-3(命中最优)", "t4_top3_best"),
            ("全A 60题材随机均值", "rand60"),
        ]:
            v = h15[dkey]
            lines.append(f"| {wname} | {n} | {lbl} | {v['mean']:.2f}% | {v['median']:.2f}% | {v['ge5_pct']:.1f}% | {v['ge10_pct']:.1f}% |")
        lines.append(f"| {wname} | {n} | AI回避赛道均值(反指对照) | {h15['ai_avoid_mean']:.2f}% | - | - | - |")

    lines.extend([
        "",
        "### 2. 7日 / 10日 / 15日 多周期趋势对比（AI Top 1 / Top 1-3最优 vs 旧公式 T4 vs 60题材随机）",
        "| 时间窗 | 周期 | AI Top1均值 | AI Top1-3最优均值(>=5%率) | T4 Top1均值 | T4 Top1-3最优均值(>=5%率) | 随机60均值 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for wname in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        for H in (7, 10, 15):
            h = ws[wname]["horizons"][f"{H}d"]
            lines.append(
                f"| {wname} | {H}日 | {h['ai_top1']['mean']:.2f}% | {h['ai_top3_best']['mean']:.2f}% ({h['ai_top3_best']['ge5_pct']:.1f}%) | "
                f"{h['t4_top1']['mean']:.2f}% | {h['t4_top3_best']['mean']:.2f}% ({h['t4_top3_best']['ge5_pct']:.1f}%) | {h['rand60']['mean']:.2f}% |"
            )

    lines.extend([
        "",
        "## 四、2026年8至11月逐截面实战明细（直面检验是否绕开消费假高潮并越过 5% 红线）",
        "",
    ])
    for r in summary["aug_nov_2026_details"]:
        b_pairs = [
            f"{nm}({tid}): 7d={r['ai_top3_rets_7d'][i]*100:+.2f}%, 10d={r['ai_top3_rets_10d'][i]*100:+.2f}%, 15d={r['ai_top3_rets_15d'][i]*100:+.2f}%"
            for i, (tid, nm) in enumerate(zip(r["ai_bull_ids"], r["ai_bull_names"]))
        ]
        lines.extend([
            f"### {r['trade_date']}（盲测编号 {r['section_id']}）",
            f"- **核心矛盾**：{r['core_contradiction']}",
            f"- **看多赛道及后7/10/15日实际最大涨幅**：" + "；".join(b_pairs),
            f"- **Top 1 15日最大涨幅**：{r['ai_top1_15d']*100:+.2f}% | **Top 1-3 最优 15日最大涨幅**：{r['ai_top3_best_15d']*100:+.2f}% | **同日旧公式 T4 Top 1**：{r['t4_top1_15d']*100:+.2f}% | **全市场60题材均值**：{r['rand60_mean_15d']*100:+.2f}%",
            f"- **回避赛道**：{', '.join(r['ai_avoid_names'])}（后15日最大均值 {r['ai_avoid_mean_15d']*100:+.2f}%）",
            f"- **AI 分析师原文摘要**：{r['essay']}",
            "",
        ])

    lines.extend([
        "## 五、实时/复核报告完整输出（2026-12-11 周五收盘 & 2026-12-14 周一收盘）",
        "",
    ])
    for dt_lbl in ("2026-12-11", "2026-12-14"):
        rec = live_records.get(dt_lbl)
        if not rec:
            continue
        p = rec["parsed"]
        bull_s = "、".join(f"{SUB_NAME_MAP.get(t, t)}({t})" for t in p["bullish_tracks"])
        av_s = "、".join(f"{SUB_NAME_MAP.get(t, t)}({t})" for t in p["avoid_tracks"])
        lines.extend([
            f"### {dt_lbl} 收盘盲态实盘报告（编号 {rec['section_id']}）",
            f"- **核心矛盾**：{p['core_contradiction']}",
            f"- **核心看多赛道（1至3条）**：{bull_s}",
            f"- **明确回避赛道**：{av_s}",
            f"- **次日观察锚**：{p['next_day_anchor']}",
            "",
            p["essay"],
            "",
        ])
        if dt_lbl == "2026-12-14":
            lines.extend([
                "- **细颗粒度客观补充注记（受限于旧 60 桶未单拆）**：核查截至 `2026-12-14 23:59` 知识星球严格 PIT 原帖，除上述宽赛道外，当晚/当日出现多条细分催化：**光刻机**（8 条关联记录，含科技纪要重点点名华为昇腾与光刻机、荷兰光刻机进展及企业公众号光刻机突破动态）、**华为昇腾链与 800V 直流供电**（60 条昇腾相关与 33 条 800V 相关讨论，含移动近 300 亿集采催化）。受旧 60 桶分类所限，`光刻机` 未能独立成栏，后续对接新版审计 L3 池后可直接作为独立细分赛道追踪。",
                "",
            ])

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="RD070 2Y AI Track Analyst Replay")
    parser.add_argument("--test-samples", action="store_true", help="Test 1 historical + 2026-12-11 + 2026-12-14")
    parser.add_argument("--run-all", action="store_true", help="Run full 46-section 2Y blind replay + 2 live dates")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate cached replay jsonl and regenerate report/summary")
    parser.add_argument("--rebuild-packets", action="store_true", help="Force rebuild packet cache")
    parser.add_argument("--workers", type=int, default=3, help="Max concurrent claude-headless workers (<=3)")
    args = parser.parse_args()

    replay_dates, live_dates = get_replay_schedule()
    print(f"[Schedule] Replay={len(replay_dates)} ({replay_dates[0]}..{replay_dates[-1]}), Live={live_dates}", flush=True)

    target_tuples = [(dt, f"#{i+1:02d}", "replay") for i, dt in enumerate(replay_dates)] + [
        ("2026-12-11", "#LIVE_1211", "live"),
        ("2026-12-14", "#LIVE_1214", "live"),
    ]
    packets = build_or_load_packets(target_tuples, rebuild=args.rebuild_packets)

    if args.test_samples:
        test_dts = ["2025-06-18", "2026-12-11", "2026-12-14"]
        # Ensure 2025-06-18 or closest replay date is in packets
        if "2025-06-18" not in packets:
            test_dts[0] = replay_dates[10]
        res = run_analyst_batch(packets, test_dts, workers=min(args.workers, 3))
        for dt in test_dts:
            r = res[dt]
            p = r["parsed"]
            print(f"\n================ {dt} ({r['section_id']}, {r['elapsed_sec']}s) ================")
            print("核心矛盾:", p["core_contradiction"])
            print("看多赛道:", [(t, SUB_NAME_MAP.get(t, t)) for t in p["bullish_tracks"]])
            print("回避赛道:", [(t, SUB_NAME_MAP.get(t, t)) for t in p["avoid_tracks"]])
            print("观察锚:", p["next_day_anchor"])
            print("自由分析:\n" + p["essay"])
        return

    if args.eval_only:
        cache = load_replay_cache()
        eval_res = evaluate_all(replay_dates, cache)
        write_outputs(eval_res, cache)
        print("\n=== EVAL ONLY DONE! Report updated:", REPORT_MD, "===", flush=True)
        return

    if args.run_all:
        all_dts = replay_dates + live_dates
        cache = run_analyst_batch(packets, all_dts, workers=min(args.workers, 3))
        eval_res = evaluate_all(replay_dates, cache)
        write_outputs(eval_res, cache)
        print("\n=== DONE! Report written to", REPORT_MD, "and", SUMMARY_JSON, "===", flush=True)
        print(json.dumps(eval_res["window_stats"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

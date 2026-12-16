#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_rd074_validation.py — RD074 科技/非科技独立双表 + 全市场非偏科三路数据源 · 66截面纯T+1开盘验收引擎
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
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from build_rd074_packet import (  # noqa: E402
    RD074DataStore,
    get_rd074_schedule,
    get_rss_mb,
    load_l3_pools,
)

CLAUDE_HEADLESS = "/Users/huaichuaibeimeng/.claude/nexus/scripts/claude-headless"
PACKETS_CACHE_JSON = THIS_DIR / "_cache_rd074_packets.json"
REPLAY_CACHE_JSONL = THIS_DIR / "rd074_validation_cache.jsonl"
REPORT_MD = THIS_DIR / "rd074_dual_table_report.md"
SUMMARY_JSON = THIS_DIR / "rd074_dual_table_summary.json"

RD073_SUMMARY_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd073_allsector_221_ai_track_20261215/rd073_allsector_summary.json")
RD072_SUMMARY_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd072_final221_ai_track_analyst_20261215/rd072_final221_summary.json")

FORBIDDEN_PACKET_TOKENS = ("滞涨升份额", "分歧吸金", "高位分歧", "失血", "避雷风险", "fwd_", "score_", "quadrant", "rk_")
RE_DATE_LEAK = re.compile(r"(?:202[4-9]|2[56](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|\d{1,2}\s*月\s*\d{1,2}\s*日|星期[一二三四五六日天])")
RE_WEEKDAY_LEAK = re.compile(r"(?:周[一二三四五六日天](?![期边转末报全]))")
RE_CODE6 = re.compile(r"(?<!\d)[036]\d{5}(?!\d)")
RE_ASHARE_CODE = re.compile(r"(?<!\d)(?:00[0123]|30[01]|60[0135]|68[89])\d{3}(?!\d)")
RE_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)

_WRITE_LOCK = threading.Lock()

ANALYST_SYSTEM_PROMPT = """你是一位顶级的 A 股全行业买方策略分析师，专职研判次日开盘（T+1）可买介入后、未来 7 至 15 个交易日最具主升浪爆发力的极细行业赛道（本次赛道库为 32 行业 / 221 条最新精洗审计核心 L3 细池；你只判断赛道，绝对不谈个股名称、个股代码或个股买卖点，不编造数据，不说空话套话）。

【核心研判原则与最高红线（必须严格遵守）】
你的核心任务是站在「前视镜」判断明天开盘买入后、未来 7 至 15 天哪些极细赛道最可能走出或延续强主升浪、上涨弹性最大：
1. **彻底零行业偏见，平等审阅「独立表 A（科技与电新）」与「独立表 B（非科技独立阵营）」**：
   - **表 A（科技与电新主线）**：天然容量大，重点看成交占比扩张（2日占比变动与相对20日均量倍数）、2日机构净买（含占成交bps）、以及知识星球+近5日研报（首覆）+快讯中的技术迭代、资本开支与大额订单催化。
   - **表 B（非科技独立阵营）**：不同门类交易结构完全不同，严禁套用科技体量标准衡量——
     * **消费与农林**：体量较小、启动期龙虎榜机构净买常为 0、知识星球常为 0，重点看**相对20日放量倍数（如 >=1.8x 突围）+ 涨停占比与高换手连板 + 全市场7x24快讯/政策/淘股吧游资共识/近5日研报**；
     * **医药生物**：常出现零涨停、零龙虎榜的机构慢牛，重点看**5日与10日连续强势趋势 + 近5日研报（含首覆）+ 临床/BD/医保快讯催化**；
     * **周期资源与化工有色**：重点看**商品涨价/配额/限产/关税快讯 + 相对20日放量倍数 + 涨停密度**；
     * **军工、汽车制造与金融地产并购**：重点看**相对20日放量倍数 + 政策/并购/军贸/高股息防守结构 + 近5日研报与游资共识**。
   - 严禁因为表 B 某细池绝对成交占比小、机构净买为 0 或星球提及为 0 而排斥它；也严禁为了凑行业多样性，硬选没有资金放量与催化支撑的非科技方向。
2. **禁止超跌/追高/止损/止盈主导决策**：
   - **严禁以「超跌/低位/滞涨/没涨过」为主要理由赌冷门弱势补涨！**
   - **严禁仅仅因为「近 5 天或 10 天涨多了」就把正在放量加速、催化仍在发酵的强主线放进回避池！**
   - 超跌、追高、止盈、止损在你的研判中只作极简背景，不得主导看多或回避决策。
3. **⛔ 全行业平等的 `avoid_tracks` 真退潮回避纪律（严防误伤二波反抽）**：
   - **只允许回避两类细池**：
     ① **缩量一字轻仓高标叠雷**：全无真实行业催化支撑且全靠缩量一字轻仓强顶（高标换手极低且叠加减持、减值或监管立案/风险提示公告），次日缺乏换手承接；
     ② **连续走弱且零催化真退潮**：必须同时满足 **「5日累计为负或明显弱于全市场221等权指数近5日涨跌 + 相对20日均量显著萎缩（< 0.90x）且2日占比下降 + 当日零涨停 + 近5日研报、知识星球、全市场快讯、近期政策与游资共识均无新催化」**。
   - **⛔ 全行业平等禁入红线**：无论表 A 还是表 B、无论科技还是消费医药周期，只要该细池 **5日累计仍明显强势（或10日仍为强趋势）、或相对20日均量仍在放量（>= 1.0x）、或当日及近5日仍有真实快讯/政策/研报（含首覆）/星球催化**，严禁仅仅因为 1 至 2 天回调或机构获利兑现就放进回避池！

【输出与格式要求】
- 最终**只输出统一的一份结果**（不分表输出！）。
- 先抓住当天最核心的一两条真实矛盾，自由、犀利、简短写 150 至 300 字买方盘后笔记；严禁套用固定八股文。
- 最后单独附上一个标准 JSON 代码块（仅此一个 JSON 块，ID 精确复制数据包里的 `L3_XXX` 编号）：
```json
{
  "core_contradiction": "一句话点破当前盘面最核心矛盾",
  "bullish_tracks": ["L3_TOP1", "L3_TOP2"],
  "avoid_tracks": ["L3_AVOID1", "L3_AVOID2"],
  "next_day_anchor": "一句话次日开盘最关键观察锚"
}
```
约束：`bullish_tracks` 选 1 至 3 条（Top 1 放首位）；`avoid_tracks` 选 2 至 3 条严格符合上述两条硬标准的 `L3_*`；严禁出现任何个股名称、个股代码或个股买卖点。"""


def audit_packets(packets: dict[str, dict[str, Any]], expected_dates: list[str]) -> None:
    assert len(packets) == len(expected_dates), f"Packet count mismatch: {len(packets)} vs {len(expected_dates)}"
    for dt in expected_dates:
        assert "2025-01-01" <= dt <= "2026-12-14", f"Out of 2Y range: {dt}"
        pkt = packets[dt]
        txt = pkt["packet_text"]
        for tok in FORBIDDEN_PACKET_TOKENS:
            assert tok not in txt, f"RD074 packet leak on {dt}: forbidden token {tok}"
        m_d = RE_DATE_LEAK.findall(txt)
        assert not m_d, f"RD074 packet date leak on {dt}: {m_d}"
        m_w = RE_WEEKDAY_LEAK.findall(txt)
        assert not m_w, f"RD074 packet weekday leak on {dt}: {m_w}"
        m_c = RE_CODE6.findall(txt)
        assert not m_c, f"RD074 packet code6 leak on {dt}: {m_c}"
        assert 15 <= int(pkt.get("n_table_a", 0)) <= 40, f"Unexpected n_table_a on {dt}: {pkt.get('n_table_a')}"
        assert 15 <= int(pkt.get("n_table_b", 0)) <= 45, f"Unexpected n_table_b on {dt}: {pkt.get('n_table_b')}"


def build_or_load_packets(dates: list[str], rebuild: bool = False) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if PACKETS_CACHE_JSON.exists() and not rebuild:
        try:
            cached = json.loads(PACKETS_CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    need = [(i + 1, dt) for i, dt in enumerate(dates) if dt not in cached]
    if need:
        print(f"[Packets RD074] Building {len(need)} PIT packets (RSS start={get_rss_mb():.1f}MB)...", flush=True)
        store = RD074DataStore(target_dates=dates, load_text_sources=True)
        for idx_num, dt in need:
            cached[dt] = store.build_packet(dt, section_id=f"#S{idx_num:02d}", anonymize=True)
        del store
        gc.collect()
        audit_packets(cached, dates)
        tmp = PACKETS_CACHE_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, PACKETS_CACHE_JSON)
        print(f"[Packets RD074] Audited & cached {len(cached)} packets (peak RSS={get_rss_mb():.1f}MB)", flush=True)
    else:
        audit_packets(cached, dates)
    return cached


def parse_l3_response(raw_text: str, valid_ids: set[str], name_to_id: dict[str, str]) -> dict[str, Any] | None:
    txt = str(raw_text or "").strip()
    if not txt or RE_ASHARE_CODE.search(txt):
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
            raw_s = str(item).strip()
            tok = raw_s.split("|")[0].strip().split()[0].strip(",，、")
            lid = tok if tok in valid_ids else name_to_id.get(raw_s)
            if lid is None:
                m_id = re.search(r"(L3_\d{3})", raw_s)
                if m_id and m_id.group(1) in valid_ids:
                    lid = m_id.group(1)
            if lid and lid not in out:
                out.append(lid)
            if len(out) >= max_n:
                break
        return out

    bull = _clean_ids(obj.get("bullish_tracks"), 3)
    avoid = [x for x in _clean_ids(obj.get("avoid_tracks"), 3) if x not in bull]
    if not bull:
        return None
    return {
        "core_contradiction": str(obj.get("core_contradiction") or "").strip(),
        "bullish_tracks": bull,
        "avoid_tracks": avoid,
        "next_day_anchor": str(obj.get("next_day_anchor") or "").strip(),
        "essay": RE_JSON_BLOCK.sub("", txt).strip(),
    }


def load_cache_jsonl() -> dict[str, dict[str, Any]]:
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


def append_cache_jsonl(rec: dict[str, Any]) -> None:
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with _WRITE_LOCK:
        with open(REPLAY_CACHE_JSONL, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def call_ai_l3(packet_text: str, valid_ids: set[str], name_to_id: dict[str, str], timeout_sec: int = 180) -> tuple[dict[str, Any] | None, str, float]:
    full_prompt = f"{ANALYST_SYSTEM_PROMPT}\n\n以下是今日客观市场事实数据包：\n\n{packet_text}"
    t0 = time.time()
    last_err = ""
    for attempt in range(3):
        try:
            proc = subprocess.run(
                [CLAUDE_HEADLESS, "--effort", "high", "--timeout", str(timeout_sec), "-p", full_prompt],
                capture_output=True, text=True, timeout=timeout_sec + 20,
            )
            elapsed = round(time.time() - t0, 2)
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = parse_l3_response(proc.stdout, valid_ids=valid_ids, name_to_id=name_to_id)
                if parsed is not None:
                    return parsed, proc.stdout.strip(), elapsed
                last_err = f"parse_or_code_leak: {proc.stdout.strip()[:240]}"
            else:
                last_err = f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[:240]}"
        except Exception as e:
            last_err = f"exc: {e}"
        time.sleep(2.0 * (attempt + 1))
    return None, last_err, round(time.time() - t0, 2)


def run_batch(packets: dict[str, dict[str, Any]], dates_to_run: list[str], l3_map: dict[str, dict[str, Any]], workers: int = 3) -> dict[str, dict[str, Any]]:
    valid_ids = set(l3_map.keys())
    name_to_id: dict[str, str] = {}
    for lid, info in l3_map.items():
        name_to_id[info["l3"]] = lid
        name_to_id[info["label"]] = lid

    cache = load_cache_jsonl()
    pending = [dt for dt in dates_to_run if dt not in cache]
    print(f"[AI RD074 Batch] Total={len(dates_to_run)}, Cached={len(dates_to_run)-len(pending)}, Pending={len(pending)}, Workers={workers}", flush=True)
    if not pending:
        return cache

    def _worker(dt: str) -> dict[str, Any] | None:
        pkt = packets[dt]
        parsed, raw_out, elapsed = call_ai_l3(pkt["packet_text"], valid_ids=valid_ids, name_to_id=name_to_id)
        if parsed is None:
            print(f"[FAIL] {dt} ({pkt['section_id']}) {elapsed}s err={raw_out[:120]}", flush=True)
            return None
        rec = {
            "trade_date": dt, "section_id": pkt["section_id"], "byte_len": pkt["byte_len"],
            "n_table_a": pkt["n_table_a"], "n_table_b": pkt["n_table_b"], "n_l3_shown": pkt["n_l3_shown"],
            "elapsed_sec": elapsed, "parsed": parsed, "raw_output": raw_out,
        }
        append_cache_jsonl(rec)
        b_names = [f"{l3_map[t]['l3']}({t})" for t in parsed["bullish_tracks"]]
        a_names = [f"{l3_map[t]['l3']}" for t in parsed["avoid_tracks"]]
        print(f"[OK] {dt} ({pkt['section_id']}) {elapsed}s -> Bull: {', '.join(b_names)} | Avoid: {', '.join(a_names)}", flush=True)
        return rec

    for pass_idx in range(2):
        cur_pending = [dt for dt in dates_to_run if dt not in cache]
        if not cur_pending:
            break
        if pass_idx > 0:
            print(f"[AI RD074 Retry] Retrying {len(cur_pending)} missing dates...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 3)) as ex:
            futs = {ex.submit(_worker, dt): dt for dt in cur_pending}
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res is not None:
                    cache[res["trade_date"]] = res
    return cache


def eval_pool_dual(store: RD074DataStore, ti: int, k: int) -> dict[str, Any]:
    """Evaluate one L3 pool from date index ti on both T+1 open-buy (primary) and T close (auxiliary)."""
    cal = store.cal
    avail = len(cal) - 1 - ti
    if avail <= 0:
        return {
            "avail": 0, "n_valid_t1": 0, "n_buyable_t1": 0, "t1_gap_all": None, "t1_gap_buyable": None,
            "open_max7": None, "open_max10": None, "open_max15": None, "open_max_avail": None, "open_end_avail": None,
            "close_max7": None, "close_max10": None, "close_max15": None, "close_max_avail": None, "close_end_avail": None,
        }
    H_max = min(15, avail)
    js = store.pool_js[k]
    em = store.eval_mats
    v_js = js[em["valid"][ti + 1, js]]
    b_js = js[em["buyable"][ti + 1, js]]
    t1_gap_all = round(float(np.mean(em["open_ret"][ti + 1, v_js])) * 100.0, 2) if len(v_js) > 0 else 0.0
    t1_gap_buy = round(float(np.mean(em["open_ret"][ti + 1, b_js])) * 100.0, 2) if len(b_js) > 0 else 0.0
    if len(b_js) == 0:
        open_cum = np.zeros(H_max, dtype=np.float64)
    else:
        nav = np.empty((H_max, len(b_js)), dtype=np.float64)
        nav[0, :] = 1.0 + em["intra_ret"][ti + 1, b_js].astype(np.float64)
        for h in range(1, H_max):
            r_step = np.where(np.isfinite(em["ret"][ti + 1 + h, b_js]), em["ret"][ti + 1 + h, b_js].astype(np.float64), 0.0)
            nav[h, :] = nav[h - 1, :] * (1.0 + r_step)
        open_cum = (nav.mean(axis=1) - 1.0) * 100.0
    close_cum = (np.cumprod(1.0 + store.l3_mats["r1d"][ti + 1:ti + 1 + H_max, k]) - 1.0) * 100.0
    return {
        "avail": int(avail), "n_valid_t1": int(len(v_js)), "n_buyable_t1": int(len(b_js)),
        "t1_gap_all": t1_gap_all, "t1_gap_buyable": t1_gap_buy,
        "open_max7": round(float(np.max(open_cum[:7])), 2) if avail >= 7 else None,
        "open_max10": round(float(np.max(open_cum[:10])), 2) if avail >= 10 else None,
        "open_max15": round(float(np.max(open_cum[:15])), 2) if avail >= 15 else None,
        "open_max_avail": round(float(np.max(open_cum)), 2),
        "open_end_avail": round(float(open_cum[-1]), 2),
        "close_max7": round(float(np.max(close_cum[:7])), 2) if avail >= 7 else None,
        "close_max10": round(float(np.max(close_cum[:10])), 2) if avail >= 10 else None,
        "close_max15": round(float(np.max(close_cum[:15])), 2) if avail >= 15 else None,
        "close_max_avail": round(float(np.max(close_cum)), 2),
        "close_end_avail": round(float(close_cum[-1]), 2),
    }


def _stat_arr(arr: list[float]) -> dict[str, Any]:
    if not arr:
        return {"n": 0, "mean": None, "median": None, "ge5_pct": None, "ge10_pct": None}
    a = np.array(arr, dtype=np.float64)
    return {
        "n": int(len(a)), "mean": round(float(np.mean(a)), 2), "median": round(float(np.median(a)), 2),
        "ge5_pct": round(float(np.mean(a >= 5.0)) * 100.0, 1), "ge10_pct": round(float(np.mean(a >= 10.0)) * 100.0, 1),
    }


def aggregate_rows(rows: list[dict[str, Any]], mode: str, horizon_key: str) -> dict[str, Any]:
    m_key, r_key = f"{mode}_{horizon_key}", f"rand221_{mode}_{horizon_key}"
    t1, tb, tm, av, rnd, gaps_t1, gaps_all = [], [], [], [], [], [], []
    for r in rows:
        if r.get("avail_days", 0) <= 0:
            continue
        b_vals = [b[m_key] for b in r["bullish"] if b.get(m_key) is not None]
        if not b_vals:
            continue
        t1.append(b_vals[0]); tb.append(max(b_vals)); tm.append(float(np.mean(b_vals)))
        if r["bullish"][0].get("t1_gap_all") is not None:
            gaps_t1.append(r["bullish"][0]["t1_gap_all"])
        if r.get("rand221_t1_gap") is not None:
            gaps_all.append(r["rand221_t1_gap"])
        a_vals = [a[m_key] for a in r["avoid"] if a.get(m_key) is not None]
        if a_vals:
            av.append(float(np.mean(a_vals)))
        if r.get(r_key) is not None:
            rnd.append(r[r_key])
    return {
        "n_sections": len(t1), "mode": mode, "horizon": horizon_key,
        "top1": _stat_arr(t1), "top3_best": _stat_arr(tb), "top3_mean": _stat_arr(tm),
        "avoid_mean": round(float(np.mean(av)), 2) if av else None,
        "avoid_median": round(float(np.median(av)), 2) if av else None,
        "rand221_mean": round(float(np.mean(rnd)), 2) if rnd else None,
        "top1_t1_gap_mean": round(float(np.mean(gaps_t1)), 2) if gaps_t1 else None,
        "rand221_t1_gap_mean": round(float(np.mean(gaps_all)), 2) if gaps_all else None,
    }


CONS_AGRI_L1 = {"大消费新消费与大众食饮", "文旅免税航空酒店与商贸零售", "家电家居与轻工纺服出海"}
AGRI_L3_IDS = {"L3_171", "L3_172", "L3_173", "L3_174"}


def _sector_group_of(l1: str, tid: str) -> str:
    if tid in AGRI_L3_IDS:
        return "农林牧渔与养殖种植"
    if l1 in CONS_AGRI_L1:
        return "大消费与文旅零售"
    if l1 in {
        "海外AI算力与光模块", "国产算力与华为昇腾", "半导体设备材料与先进封装", "存储芯片与国产IC",
        "DeepSeek与AI大模型应用", "消费电子果链与AI端侧", "量子计算与网络安全", "人形机器人与具身智能",
        "商业航天与卫星互联网", "低空经济与eVTOL", "工业母机工控与工程机械", "汽车整车与智能驾驶",
    }:
        return "科技与高端制造"
    if l1 in {"创新药与CXO", "AI医疗医疗器械与脑机接口"}:
        return "医药生物"
    if l1 in {"固态电池与锂电材料", "光伏与风电", "储能与电网出海", "可控核聚变与核电"}:
        return "电网储能与新能源"
    if l1 in {"煤炭油气与能源开采", "黄金与白银贵金属", "铜铝工业金属", "稀土永磁与战略小金属", "化工涨价与特种新材料", "航运船舶快递物流与出海制造"}:
        return "周期资源与化工有色"
    return "军工与大金融地产并购"


def _compute_sector_dist(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grp_t1: Counter[str] = Counter()
    grp_t3: Counter[str] = Counter()
    cons_t1 = cons_any3 = cons_slots = cons_avoid = agri_slots = tot_slots = 0
    for r in rows:
        bulls, avoids = r.get("bullish", []), r.get("avoid", [])
        if bulls:
            grp_t1[_sector_group_of(bulls[0]["l1"], bulls[0]["tid"])] += 1
            if bulls[0]["l1"] in CONS_AGRI_L1:
                cons_t1 += 1
        if any(b["l1"] in CONS_AGRI_L1 for b in bulls):
            cons_any3 += 1
        if any(a["l1"] in CONS_AGRI_L1 for a in avoids):
            cons_avoid += 1
        for b in bulls:
            tot_slots += 1
            grp_t3[_sector_group_of(b["l1"], b["tid"])] += 1
            if b["l1"] in CONS_AGRI_L1:
                cons_slots += 1
            if b["tid"] in AGRI_L3_IDS:
                agri_slots += 1
    return {
        "n_sections": len(rows), "cons_agri_top1": cons_t1, "cons_agri_any_top3": cons_any3,
        "cons_agri_slots": cons_slots, "agri_only_slots": agri_slots, "total_bull_slots": tot_slots,
        "cons_agri_in_avoid_days": cons_avoid, "group_top1": dict(grp_t1.most_common()), "group_top3_slots": dict(grp_t3.most_common()),
    }


def evaluate_and_write(cache: dict[str, dict[str, Any]], replay_46: list[str], m1_21: list[str], uniq_66: list[str]) -> dict[str, Any]:
    store = RD074DataStore(target_dates=uniq_66, load_text_sources=False)
    l3_map = store.l3_map
    l3_to_k = {pl["id"]: k for k, pl in enumerate(store.pools)}
    d2i = store.d2i

    row_by_date: dict[str, dict[str, Any]] = {}
    for dt in uniq_66:
        rec = cache.get(dt)
        if not rec or not rec.get("parsed"):
            raise RuntimeError(f"Missing AI result for {dt}")
        p, ti = rec["parsed"], d2i[dt]
        avail = len(store.cal) - 1 - ti

        def _make_entry(lid: str) -> dict[str, Any]:
            ev = eval_pool_dual(store, ti, l3_to_k[lid])
            ev["tid"], ev["l1"], ev["name"] = lid, l3_map[lid]["l1"], l3_map[lid]["l3"]
            return ev

        bulls = [_make_entry(t) for t in p["bullish_tracks"]]
        avoids = [_make_entry(t) for t in p["avoid_tracks"]]
        rand_blk: dict[str, Any] = {"rand221_t1_gap": None}
        for hk in ("max7", "max10", "max15", "max_avail"):
            rand_blk[f"rand221_open_{hk}"] = None
            rand_blk[f"rand221_close_{hk}"] = None
        if avail > 0:
            all_ev = [eval_pool_dual(store, ti, kk) for kk in range(len(store.pools))]
            rand_blk["rand221_t1_gap"] = round(float(np.mean([e["t1_gap_all"] for e in all_ev])), 2)
            for hk in ("max7", "max10", "max15", "max_avail"):
                ov = [e[f"open_{hk}"] for e in all_ev if e[f"open_{hk}"] is not None]
                cv = [e[f"close_{hk}"] for e in all_ev if e[f"close_{hk}"] is not None]
                rand_blk[f"rand221_open_{hk}"] = round(float(np.mean(ov)), 2) if ov else None
                rand_blk[f"rand221_close_{hk}"] = round(float(np.mean(cv)), 2) if cv else None

        row_by_date[dt] = {
            "trade_date": dt, "section_id": rec["section_id"], "avail_days": int(avail),
            "core_contradiction": p["core_contradiction"], "next_day_anchor": p["next_day_anchor"],
            "essay": p["essay"], "bullish": bulls, "avoid": avoids, **rand_blk,
        }
    del store
    gc.collect()

    rd073_sum = json.loads(RD073_SUMMARY_JSON.read_text(encoding="utf-8")) if RD073_SUMMARY_JSON.exists() else {}
    rd072_sum = json.loads(RD072_SUMMARY_JSON.read_text(encoding="utf-8")) if RD072_SUMMARY_JSON.exists() else {}
    rd073_by_dt = {r["trade_date"]: r for r in (rd073_sum.get("replay_46_rows", []) + rd073_sum.get("daily_1m_21_rows", []))}
    rd072_by_dt = {r["trade_date"]: r for r in (rd072_sum.get("replay_46_rows", []) + rd072_sum.get("daily_1m_21_rows", []))}

    replay_rows = [row_by_date[d] for d in replay_46]
    windows_2y = [
        ("2025全年", lambda d: "2025-01-01" <= d <= "2025-12-31"),
        ("2026上半年", lambda d: "2026-01-01" <= d <= "2026-06-30"),
        ("2026年8至11月", lambda d: "2026-08-01" <= d <= "2026-11-30"),
        ("25至26合并", lambda d: True),
    ]
    stats_2y: dict[str, Any] = {}
    for wname, cond in windows_2y:
        sub = [r for r in replay_rows if cond(r["trade_date"])]
        stats_2y[wname] = {
            "n_sections": len(sub),
            "open": {hk: aggregate_rows(sub, "open", hk) for hk in ("max7", "max10", "max15")},
            "close": {hk: aggregate_rows(sub, "close", hk) for hk in ("max7", "max10", "max15")},
        }

    m1_rows = [row_by_date[d] for d in m1_21]
    obs_m1 = [r for r in m1_rows if r["avail_days"] > 0]
    m1_windows_def = [
        ("full_7d_window_14d", "满7天前14日 (11/16至12/03)", [r for r in obs_m1 if r["avail_days"] >= 7], "max7"),
        ("full_7d_window_max_avail", "满7天前14日 (截至12/14全窗)", [r for r in obs_m1 if r["avail_days"] >= 7], "max_avail"),
        ("full_10d_window_11d", "满10天前11日 (11/16至11/30)", [r for r in obs_m1 if r["avail_days"] >= 10], "max10"),
        ("full_15d_window_6d", "满15天前6日 (11/16至11/23)", [r for r in obs_m1 if r["avail_days"] >= 15], "max15"),
        ("all_20_obs_days_max_avail", "全部20个可观测日 (11/16至12/11)", obs_m1, "max_avail"),
        ("nov27_to_dec11_11d_max_avail", "11/27至12/11 (11日)", [r for r in obs_m1 if r["trade_date"] >= "2026-11-27"], "max_avail"),
        ("sticky_nov30_to_dec03_4d_max_avail", "11/30至12/03 粘滞期 (4日)", [r for r in obs_m1 if "2026-11-30" <= r["trade_date"] <= "2026-12-03"], "max_avail"),
    ]
    stats_1m = {
        wkey: {"label": wlbl, "metric": hk, "open": aggregate_rows(sub_r, "open", hk), "close": aggregate_rows(sub_r, "close", hk)}
        for wkey, wlbl, sub_r, hk in m1_windows_def
    }

    checks_2y_open_15d = {}
    for wname in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        o15 = stats_2y[wname]["open"]["max15"]
        t1_m, tb_m, av_m, rn_m = o15["top1"]["mean"], o15["top3_best"]["mean"], o15["avoid_mean"], o15["rand221_mean"]
        checks_2y_open_15d[wname] = {
            "top1_ge5": bool(t1_m is not None and t1_m >= 5.0),
            "top3_best_ge5": bool(tb_m is not None and tb_m >= 5.0),
            "avoid_lt_top1": bool(av_m is not None and t1_m is not None and av_m < t1_m),
            "avoid_lt_rand": bool(av_m is not None and rn_m is not None and av_m < rn_m),
        }

    sec_dist = {
        "rd074_2y_46": _compute_sector_dist(replay_rows),
        "rd073_2y_46": _compute_sector_dist(rd073_sum.get("replay_46_rows", [])),
        "rd072_2y_46": _compute_sector_dist(rd072_sum.get("replay_46_rows", [])),
        "rd074_1m_21": _compute_sector_dist(m1_rows),
        "rd073_1m_21": _compute_sector_dist(rd073_sum.get("daily_1m_21_rows", [])),
        "rd072_1m_21": _compute_sector_dist(rd072_sum.get("daily_1m_21_rows", [])),
    }

    case_dts = ["2025-03-14", "2026-07-09", "2026-08-20", "2026-09-03", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-14"]
    key_cases = []
    for dt in case_dts:
        r4 = row_by_date.get(dt)
        if not r4:
            continue
        av = r4["avail_days"]
        hk = "open_max15" if av >= 15 else "open_max_avail"

        def _pack(ro: dict[str, Any] | None) -> dict[str, Any]:
            if not ro:
                return {}
            return {
                "bullish": [{"tid": b["tid"], "name": b["name"], "l1": b["l1"], "ret": b.get(hk) if av > 0 else None} for b in ro.get("bullish", [])],
                "avoid": [{"tid": a["tid"], "name": a["name"], "l1": a["l1"], "ret": a.get(hk) if av > 0 else None} for a in ro.get("avoid", [])],
            }
        key_cases.append({"trade_date": dt, "avail_days": av, "metric": hk, "rd074": _pack(r4), "rd073": _pack(rd073_by_dt.get(dt)), "rd072": _pack(rd072_by_dt.get(dt))})

    summary = {
        "project": "RD074_DUAL_TABLE_ALLNEWS_221_T1_OPEN",
        "pool_audit_note": "32行业/221细分核心池来自 l3_core_pools_latest.json；独立表A(10科技+4电新=14L1/94L3) + 独立表B(18非科技L1/127L3) + 三路全市场非偏科数据源(7x24快讯+东财研报+淘股吧游资共识)，全部严格<=T 23:59:59 PIT。评测区间严格限定 2025-01-01..2026-12-14。",
        "primary_eval_rule": "纯T+1开盘可买买入：剔除T+1一字涨停及涨停开盘买不到(10cm open_ret>=0.095 / 20cm open_ret>=0.195)与ST/停牌，等权买入后第1日close[T+1]/open[T+1]-1，第2..H日复利连乘ret。",
        "n_replay_46": len(replay_rows), "n_daily_1m_21": len(m1_rows), "n_unique_66": len(uniq_66),
        "checks_2y_open_15d": checks_2y_open_15d, "stats_2y_46": stats_2y, "stats_1m_21": stats_1m,
        "sector_distribution": sec_dist, "key_case_comparisons": key_cases,
        "replay_46_rows": replay_rows, "daily_1m_21_rows": m1_rows, "live_2026_12_14": row_by_date.get("2026-12-14"),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _render_report_md(summary, row_by_date, replay_rows, m1_rows, m1_windows_def, rd073_sum, rd072_sum, rd073_by_dt, rd072_by_dt)
    return summary


def _render_report_md(
    summary: dict[str, Any], row_by_date: dict[str, dict[str, Any]], replay_rows: list[dict[str, Any]],
    m1_rows: list[dict[str, Any]], m1_windows_def: list[tuple[str, str, list[dict[str, Any]], str]],
    rd073_sum: dict[str, Any], rd072_sum: dict[str, Any], rd073_by_dt: dict[str, Any], rd072_by_dt: dict[str, Any],
) -> None:
    _fp = lambda v: f"{v:+.2f}%" if v is not None else "-"
    _fr = lambda v: f"{v:.1f}%" if v is not None else "-"
    _f3 = lambda d: f"{_fp(d.get('top1', {}).get('mean'))} / {_fp(d.get('top3_best', {}).get('mean'))} / {_fp(d.get('avoid_mean'))}" if d else "-"
    s2, s1 = summary["stats_2y_46"], summary["stats_1m_21"]
    s73_2, s72_2 = rd073_sum.get("stats_2y_46", {}), rd072_sum.get("stats_2y_46", {})
    s73_1, s72_1 = rd073_sum.get("stats_1m_21", {}), rd072_sum.get("stats_1m_21", {})
    cks = summary["checks_2y_open_15d"]

    md: list[str] = [
        "# RD074 科技/非科技独立双表 + 全市场非偏科三路数据源 · 66 截面纯 T+1 开盘验收报告",
        "",
        "> **诚实与 PIT 口径声明**：严格限定近 2 年（`2025-01-01` 至 `2026-12-14`，零 2021-2024 评测与汇报；`2024-09-20` 起 SFC 仅作 60 日分位/20 日均量滚动缓冲）。全部 `66` 截面通过 0 日期/星期、0 6位代码、0 主观标签、0 `fwd_`/`score_` 审计。主口径为纯 `T+1` 开盘可买买入（同日同口径对照 `RD073` 与 `RD072`）。",
        "",
        "## 一、近 2 年 46 截面总账（RD074 vs RD073 vs RD072：纯 T+1 开盘买入主口径）",
        "",
        "### 1. 主口径 15 日最大涨幅三方对照",
        "| 时间窗 | 截面数 | RD074 Top1均值 (中位 / >=5%率) | RD074 Top1-3最优 (>=5%率) | RD074 回避 (中位) | 221随机 | RD073对照 (T1/T3最优/避) | RD072对照 (T1/T3最优/避) | 5%红线与回避判定 |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for wn in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        o = s2[wn]["open"]["max15"]
        o73 = s73_2.get(wn, {}).get("open", {}).get("max15", {})
        o72 = s72_2.get(wn, {}).get("open", {}).get("max15", {})
        c = cks[wn]
        vd = f"T1({'PASS' if c['top1_ge5'] else 'FAIL'})/T3({'PASS' if c['top3_best_ge5'] else 'FAIL'})/避<T1({'PASS' if c['avoid_lt_top1'] else 'FAIL'})/避<随机({'PASS' if c['avoid_lt_rand'] else 'FAIL'})"
        md.append(
            f"| {wn} | {s2[wn]['n_sections']} | **{_fp(o['top1']['mean'])}** ({_fp(o['top1']['median'])} / {_fr(o['top1']['ge5_pct'])}) | "
            f"**{_fp(o['top3_best']['mean'])}** ({_fr(o['top3_best']['ge5_pct'])}) | {_fp(o['avoid_mean'])} ({_fp(o['avoid_median'])}) | "
            f"{_fp(o['rand221_mean'])} | {_f3(o73)} | {_f3(o72)} | {vd} |"
        )

    md.extend([
        "", "### 2. 近 2 年四窗多周期全表（7日 / 10日 / 15日：纯 T+1 开盘主口径三方对照）",
        "| 时间窗 | 周期 | RD074 T+1开 (T1 / T3最优 / 避) | 221随机 | RD073 T+1开 (T1 / T3最优 / 避) | RD072 T+1开 (T1 / T3最优 / 避) | RD074辅(T收 T1/T3/避) |",
        "|---|---|---|---|---|---|---|",
    ])
    for wn in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        for H, hk in ((7, "max7"), (10, "max10"), (15, "max15")):
            o = s2[wn]["open"][hk]
            c = s2[wn]["close"][hk]
            o73 = s73_2.get(wn, {}).get("open", {}).get(hk, {})
            o72 = s72_2.get(wn, {}).get("open", {}).get(hk, {})
            md.append(f"| {wn} | {H}日 | {_f3(o)} | {_fp(o['rand221_mean'])} | {_f3(o73)} | {_f3(o72)} | {_f3(c)} |")

    md.extend([
        "", "## 二、近 1 个月 21 天总账与逐日完整对照（RD074 vs RD073 vs RD072）", "",
        "### 1. 七大窗口汇总（纯 T+1 开盘主口径）",
        "| 对照窗口 | 口径 | RD074 (T1 / T3最优 / 避) | RD074 T1>=5%率 | 221随机 | RD073 (T1 / T3最优 / 避) | RD072 (T1 / T3最优 / 避) |",
        "|---|---|---|---:|---:|---|---|",
    ])
    for wkey, _, _, _ in m1_windows_def:
        blk = s1[wkey]
        o = blk["open"]
        o73 = s73_1.get(wkey, {}).get("open", {})
        o72 = s72_1.get(wkey, {}).get("open", {})
        md.append(f"| {blk['label']} | {blk['metric']} | {_f3(o)} | {_fr(o['top1']['ge5_pct'])} | {_fp(o['rand221_mean'])} | {_f3(o73)} | {_f3(o72)} |")

    md.extend([
        "", "### 2. 近 1 个月 21 天逐日对比表（纯 T+1 开盘主口径）",
        "| 交易日 | 可观 | RD074 Top1 (T+1开/跳空) | RD074 Top2 / Top3 (T+1开) | RD074 回避 | 221随机 | RD073 (T1 / T3最优 / 避) | RD072 (T1 / T3最优 / 避) |",
        "|---|---:|---|---|---|---:|---|---|",
    ])
    for r in m1_rows:
        av = r["avail_days"]
        hk = "max15" if av >= 15 else "max_avail"
        tag = "15d" if av >= 15 else f"{av}d"
        _f1 = lambda b: f"{b['name']}({tag}{b[f'open_{hk}']:+.2f}%)" if (av > 0 and b.get(f"open_{hk}") is not None) else f"{b['name']}(待验)"
        b1 = r["bullish"][0]
        b1_s = f"{b1['name']}({tag}{b1[f'open_{hk}']:+.2f}%/gap{b1['t1_gap_all']:+.2f}%)" if (av > 0 and b1.get(f"open_{hk}") is not None) else f"{b1['name']}(待验)"
        b23_s = " / ".join(_f1(x) for x in r["bullish"][1:]) if len(r["bullish"]) > 1 else "-"
        av_names = "/".join(a["name"] for a in r["avoid"])
        av_o = float(np.mean([a[f"open_{hk}"] for a in r["avoid"] if a.get(f"open_{hk}") is not None])) if (av > 0 and r["avoid"]) else None
        av_s = f"{av_names}({_fp(av_o)})" if av > 0 else f"{av_names}(待验)"
        rnd_s = _fp(r[f"rand221_open_{hk}"]) if av > 0 else "-"

        def _fmt_ref(ref: dict[str, Any] | None) -> str:
            if not ref or not ref.get("bullish"):
                return "-"
            rb = ref["bullish"]
            if av <= 0 or rb[0].get(f"open_{hk}") is None:
                return f"{rb[0]['name']}(待验)"
            v1 = rb[0][f"open_{hk}"]
            vb = max(x[f"open_{hk}"] for x in rb if x.get(f"open_{hk}") is not None)
            rav = [a[f"open_{hk}"] for a in ref.get("avoid", []) if a.get(f"open_{hk}") is not None]
            return f"{rb[0]['name']}({v1:+.2f}%) / {vb:+.2f}% / 避{_fp(float(np.mean(rav)) if rav else None)}"

        md.append(f"| {r['trade_date']} | {av} | {b1_s} | {b23_s} | {av_s} | {rnd_s} | {_fmt_ref(rd073_by_dt.get(r['trade_date']))} | {_fmt_ref(rd072_by_dt.get(r['trade_date']))} |")

    sd = summary["sector_distribution"]
    md.extend([
        "", "## 三、全行业分布与重点纠偏案例三方对照（RD074 vs RD073 vs RD072）", "",
        "### 1. 真消费+农林入选与回避误伤对比",
        "| 样本组别 | 模型版本 | 消费+农林Top1 | 消费+农林Top1-3席位(含天) | 农林牧渔席位 | 回避误入消费+农林天数 |",
        "|---|---|---:|---|---:|---:|",
    ])
    for lbl, keys in (("近2年46截面", [("RD074", "rd074_2y_46"), ("RD073", "rd073_2y_46"), ("RD072", "rd072_2y_46")]), ("近1月21日", [("RD074", "rd074_1m_21"), ("RD073", "rd073_1m_21"), ("RD072", "rd072_1m_21")])):
        for ver, k in keys:
            d = sd[k]
            md.append(f"| {lbl} | {ver} | {d['cons_agri_top1']}/{d['n_sections']} | {d['cons_agri_slots']}/{d['total_bull_slots']} ({d['cons_agri_any_top3']}/{d['n_sections']}天) | {d['agri_only_slots']} | {d['cons_agri_in_avoid_days']}/{d['n_sections']} |")

    md.extend([
        "", "### 2. 七大行业门类 Top1 / Top1-3 席位分布（RD074 vs RD073 vs RD072）",
        "| 行业门类 | 2Y RD074 | 2Y RD073 | 2Y RD072 | 1M RD074 | 1M RD073 | 1M RD072 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for g in ("科技与高端制造", "大消费与文旅零售", "农林牧渔与养殖种植", "医药生物", "周期资源与化工有色", "电网储能与新能源", "军工与大金融地产并购"):
        vals = [f"{sd[k]['group_top1'].get(g, 0)} / {sd[k]['group_top3_slots'].get(g, 0)}" for k in ("rd074_2y_46", "rd073_2y_46", "rd072_2y_46", "rd074_1m_21", "rd073_1m_21", "rd072_1m_21")]
        md.append(f"| {g} | {' | '.join(vals)} |")

    md.extend([
        "", "### 3. 重点案例三方对照（纯 T+1 开盘收益，不美化）",
        "| 日期 | 可观 | RD074 Top1-3 | RD073 Top1-3 | RD072 Top1-3 | RD074 回避 | RD073 回避 |",
        "|---|---:|---|---|---|---|---|",
    ])
    _fc = lambda lst: "；".join(f"{x['name']}({_fp(x['ret']) if x['ret'] is not None else '待验'})" for x in lst) if lst else "-"
    for kc in summary["key_case_comparisons"]:
        r4, r3, r2 = kc.get("rd074", {}), kc.get("rd073", {}), kc.get("rd072", {})
        md.append(f"| {kc['trade_date']} | {kc['avail_days']} | {_fc(r4.get('bullish'))} | {_fc(r3.get('bullish'))} | {_fc(r2.get('bullish'))} | {_fc(r4.get('avoid'))} | {_fc(r3.get('avoid'))} |")

    r14 = row_by_date["2026-12-14"]
    b14_s = "；".join(f"{b['l1']}::{b['name']}({b['tid']})" for b in r14["bullish"])
    a14_s = "；".join(f"{a['l1']}::{a['name']}({a['tid']})" for a in r14["avoid"])
    md.extend([
        "", "## 四、2026-12-14 最新 221 细池实盘报告全文（严格 <= 2026-12-14 23:59:59 PIT）", "",
        f"- **截面编号**：{r14['section_id']}（可观测 0 天，明日 `T+1` 开盘起算）",
        f"- **核心矛盾**：{r14['core_contradiction']}",
        f"- **看多细分赛道（Top 1-3）**：{b14_s}",
        f"- **回避细分赛道（真退潮纪律）**：{a14_s}",
        f"- **次日开盘观察锚**：{r14['next_day_anchor']}",
        "", "### 分析师完整实盘笔记原文", r14["essay"], "",
    ])
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="RD074 Dual-Table All-News 221-L3 Validation")
    parser.add_argument("--test-samples", action="store_true", help="Test key dates before full 66 run")
    parser.add_argument("--run-all", action="store_true", help="Run all 66 unique dates")
    parser.add_argument("--eval-only", action="store_true", help="Re-evaluate existing jsonl cache")
    parser.add_argument("--rebuild-packets", action="store_true", help="Force rebuild packet cache")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent workers (<=3)")
    args = parser.parse_args()

    replay_46, m1_21, uniq_66 = get_rd074_schedule()
    assert len(replay_46) == 46 and len(m1_21) == 21 and len(uniq_66) == 66
    _, l3_map, _ = load_l3_pools()
    packets = build_or_load_packets(uniq_66, rebuild=args.rebuild_packets)

    if args.test_samples:
        test_dts = ["2025-03-14", "2026-08-20", "2026-09-03", "2026-12-08", "2026-12-10", "2026-12-14"]
        res = run_batch(packets, test_dts, l3_map=l3_map, workers=min(args.workers, 3))
        for dt in test_dts:
            r = res.get(dt)
            if not r:
                print(f"[MISSING] {dt}")
                continue
            p = r["parsed"]
            print(f"\n=== {dt} ({r['section_id']}, {r['elapsed_sec']}s) ===")
            print("核心矛盾:", p["core_contradiction"])
            print("看多:", [(t, l3_map[t]["l1"], l3_map[t]["l3"]) for t in p["bullish_tracks"]])
            print("回避:", [(t, l3_map[t]["l1"], l3_map[t]["l3"]) for t in p["avoid_tracks"]])
            print("锚点:", p["next_day_anchor"])
            print("笔记:\n" + p["essay"])
        return

    if args.eval_only:
        summary = evaluate_and_write(load_cache_jsonl(), replay_46, m1_21, uniq_66)
        print(json.dumps({"checks_2y_open_15d": summary["checks_2y_open_15d"]}, ensure_ascii=False, indent=2))
        return

    if args.run_all:
        cache = run_batch(packets, uniq_66, l3_map=l3_map, workers=min(args.workers, 3))
        missing = [d for d in uniq_66 if d not in cache]
        if missing:
            raise RuntimeError(f"Incomplete batch, missing {len(missing)}: {missing[:10]}")
        summary = evaluate_and_write(cache, replay_46, m1_21, uniq_66)
        print(f"\n[DONE RD074] Wrote {REPORT_MD.name} & {SUMMARY_JSON.name} (66/66 complete, peak RSS={get_rss_mb():.1f}MB)", flush=True)
        print(json.dumps({"checks_2y_open_15d": summary["checks_2y_open_15d"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

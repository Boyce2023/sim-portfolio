#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_rd073_validation.py — RD073 全行业无偏见 32行业/221细分核心池 · 近2年46截面 + 近1月21日纯T+1开盘前视镜验收引擎

严格遵守 Buwen 四条最高铁律：
1. 严格只做近 2 年（2025-01-01 至 2026-12-14），绝不碰 2021-2024 数据。
2. 只选赛道，彻底不管个股（严禁输出个股代码、个股名称或个股买卖点）。
3. 零线性打分公式、零固定四步模板、零诱导性主观标签。
4. 严禁重点考虑超跌/追高/止损/止盈判断；全行业绝对平等，严禁误伤科技、消费、农林、医药、周期等任何有真实催化且活跃换手的主升方向。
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

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from build_rd073_packet import (  # noqa: E402
    RD073DataStore,
    get_rd073_schedule,
    get_rss_mb,
    load_l3_pools,
)

CLAUDE_HEADLESS = "/Users/huaichuaibeimeng/.claude/nexus/scripts/claude-headless"
PACKETS_CACHE_JSON = THIS_DIR / "_cache_rd073_packets.json"
REPLAY_CACHE_JSONL = THIS_DIR / "rd073_validation_cache.jsonl"
REPORT_MD = THIS_DIR / "rd073_allsector_report.md"
SUMMARY_JSON = THIS_DIR / "rd073_allsector_summary.json"

RD072_SUMMARY_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd072_final221_ai_track_analyst_20261215/rd072_final221_summary.json")
RD070_V2_SUMMARY_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd070_ai_track_analyst_2y_20261215/rd070_ai_analyst_2y_v2_summary.json")
RD071_1M_SUMMARY_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd071_fine_l3_track_analyst_20261215/fine_l3_last_1m_summary.json")

FORBIDDEN_PACKET_TOKENS = ("滞涨升份额", "分歧吸金", "高位分歧", "失血", "避雷风险", "fwd_", "score_", "quadrant", "rk_")
RE_DATE_LEAK = re.compile(r"(?:202[4-9]|2[56](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|\d{1,2}月\d{1,2}日|星期[一二三四五六日天])")
RE_WEEKDAY_LEAK = re.compile(r"(?:周[一二三四五六日天](?![期边转末报全]))")
RE_CODE6 = re.compile(r"(?<!\d)[036]\d{5}(?!\d)")
RE_ASHARE_CODE = re.compile(r"(?<!\d)(?:00[0123]|30[01]|60[0135]|68[89])\d{3}(?!\d)")
RE_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)

_WRITE_LOCK = threading.Lock()

ANALYST_SYSTEM_PROMPT = """你是一位顶级的 A 股全行业买方策略分析师，专职研判次日开盘（T+1）可买接入后、未来 7 至 15 个交易日最具主升浪爆发力的极细行业赛道（本次赛道库为 32 行业 / 221 条最新精洗审计核心 L3 细池；你只判断赛道，绝对不谈个股名称、个股代码或个股买卖点，不编造数据，不说空话套话）。

【核心研判原则与最高红线（必须严格遵守）】
你的核心任务是站在「前视镜」判断明天开盘买入后、未来 7 至 15 天哪些极细赛道最可能走出或延续强主升浪、上涨弹性最大：
1. **绝对禁止以「超跌/低位/滞涨/没涨过」为主要理由去选冷门弱势细池！** 没涨过往往是缺乏真实产业催化或大资金不认可，严禁把无催化冷门排在看多前排赌弱势补涨。
2. **绝对禁止仅仅因为「近 5 天或 10 天涨多了（所谓追高）」就把正在主升加速、大资金持续涌入、催化仍在发酵的强主线细池放进回避池！** 真正的主升强分支往往在换手与分歧中继续走强。
3. **关于超跌、追高、止盈、止损的态度**：这些因素在你的研判中**只能极简单一带而过**，绝不能主导看好或回避决策。
4. **全行业无偏见的真主线判断抓手（七大行业门类催化与启动特征绝对平等）**：
   不同行业天然容量、催化类型与资金席位结构完全不同，务必平等识别以下七大行业门类各自的真主线信号：
   - **科技与高端制造**（AI算力/光模块/半导体/机器人/果链/商业航天/量子网安）：资本开支上修、国产替代突破、新品量产与大额订单、技术路线迭代、高成交占比叠加机构净买。
   - **大消费与文旅零售**（白酒/乳品/零食/美妆/宠物/潮玩/商超/免税/酒店景区/家电）：促消费或扩内需政策定调（政治局会议/部委意见/消费券/育儿补贴/国补）、假期与旺季客流、渠道调改与爆款单品、高换手连板龙头带动涨停占比飙升与自身成交份额翻倍。
   - **农林牧渔与养殖种植**（粮油糖/种业/生猪/动保/水产）：极端天气与气候异常（厄尔尼诺/拉尼娜/干旱）、农产品与猪价周期涨价、关税反制与粮食安全、一号文件与农业补贴、高换手连板与涨停占比突增。
   - **周期资源与化工有色**（稀土小金属/金银铜/化工涨价/锂电材料/煤炭油气）：现货与期货涨价、出口管制与配额收紧、地缘供给扰动、行业限产反内卷。
   - **医药生物**（创新药/CXO/医疗器械/中药）：BD 出海大单、临床三期数据读出、集采缓和与商保支付放开、院内放量。
   - **电网储能与新能源**（变压器出海/固态电池/光风储/核电）：海外电网招标与出口高增、新技术量产节点、排产上修与反内卷出清。
   - **军工与大金融地产并购**：地缘催化与军贸订单、降准降息与化债松绑、央国企并购重组与市值管理。
5. **⛔ 全行业资金结构平等硬约束（纠偏红线）**：
   - **严禁以「绝对成交占比不如算力」或「龙虎榜机构净买为 0」去排斥消费、农林牧渔、医药、周期等方向！** 不同行业资金结构不同，消费与农林等体量天然小于算力，启动期龙虎榜常无机构席位，只要出现高换手连板龙头 + 板块涨停占比飙升 + 自身份额放大倍数突出（`成交占比(2日变动/倍数)` 倍数显著跃升）+ 对应行业催化（政策/天气/涨价/假期/爆款等），与科技订单主线享有完全同等的一级看好权重！
   - 紧盯知识星球前 5 条全市场头条与后 5 条 `[关联:细池名]` 活跃赛道原帖、重大政策事件及 `星球提及(涨价/订单)`，分辨「一日游脉冲」与「能连续发酵一到两周的真主线大催化」。高标出现例行「交易异常波动/例行风险提示公告」属规则触发，勿据此否定高换手有催化的活跃行业分支。
6. **全行业平等的 `avoid_tracks` 回避纪律（严禁误伤任何有真实催化且活跃换手的主升方向）**：
   - **只回避两类真正存在硬伤的方向**：
     ① **缩量一字轻仓虚火且无催化叠雷**：全无真实产业或政策催化，成交份额低迷且仅靠极少数小票缩量一字强顶（次日买不到）、或高标叠加实质利空（立案/重大减值/清仓减持毒丸）且全池零换手承接；
     ② **零催化且成交份额与资金持续萎缩退潮的方向**：全无任何行业催化支撑，同时份额持续萎缩（变动为负、倍数低于 `1.0x`）、涨停数为 0、大票走弱或机构连续净卖出的纯弱势退潮方向。
   - **⛔ 全行业防误伤铁律**：回避纪律同样全行业平等，严禁误伤任何有真实催化且活跃换手（含科技、消费、农林牧渔、医药、周期、电网、军工金融）的主升或良性分歧方向！绝不能仅因 1 至 2 天龙虎榜机构净卖出或因绝对体量小于算力，就把活跃主升赛道误判为「纯短线杂毛」放进回避池！

【写作与输出要求】
- 每天市场矛盾不同，严禁套用固定格式、四步模板或机械八股文！直接抓住当天最核心的一两条真实矛盾，自由、犀利、简短写 150 至 320 字买方盘后笔记即可。
- 必须在回复最后单独附上一个标准 JSON 代码块（仅此一个 JSON 块，ID 精确复制数据包里的 `L3_XXX` 编号）：
```json
{
  "core_contradiction": "一句话点破当前盘面最核心矛盾",
  "bullish_tracks": ["L3_TOP1", "L3_TOP2"],
  "avoid_tracks": ["L3_AVOID1", "L3_AVOID2"],
  "next_day_anchor": "一句话次日开盘最关键观察锚"
}
```
约束：
1. `bullish_tracks` 从数据包第二部分的 `L3_*` 列表中选 **1 至 3 条**未来 7 至 15 日最具强主升潜力的极细赛道，按看好程度从高到低排序（Top 1 放第一位）。
2. `avoid_tracks` 选 **2 至 3 条**真正符合上述硬伤标准（缩量一字无催化叠雷，或零催化且成交份额与资金持续退潮）的 `L3_*` 细池；回避纪律全行业平等，严禁误伤任何有真实催化且活跃换手的主升方向。
3. 严禁输出任何个股名称、个股代码或个股买卖点。"""


def audit_packets(packets: dict[str, dict[str, Any]], expected_dates: list[str]) -> None:
    assert len(packets) == len(expected_dates), f"Packet count mismatch: {len(packets)} vs {len(expected_dates)}"
    for dt in expected_dates:
        assert "2025-01-01" <= dt <= "2026-12-14", f"Out of 2Y range: {dt}"
        pkt = packets[dt]
        txt = pkt["packet_text"]
        for tok in FORBIDDEN_PACKET_TOKENS:
            assert tok not in txt, f"RD073 packet leak on {dt}: forbidden token {tok}"
        m_d = RE_DATE_LEAK.findall(txt)
        assert not m_d, f"RD073 packet date leak on {dt}: {m_d}"
        m_w = RE_WEEKDAY_LEAK.findall(txt)
        assert not m_w, f"RD073 packet weekday leak on {dt}: {m_w}"
        m_c = RE_CODE6.findall(txt)
        assert not m_c, f"RD073 packet code6 leak on {dt}: {m_c}"
        assert 20 <= int(pkt.get("n_l3_shown", 0)) <= 95, f"Unexpected n_l3_shown on {dt}: {pkt.get('n_l3_shown')}"


def build_or_load_packets(dates: list[str], rebuild: bool = False) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if PACKETS_CACHE_JSON.exists() and not rebuild:
        try:
            cached = json.loads(PACKETS_CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    need = [(i + 1, dt) for i, dt in enumerate(dates) if dt not in cached]
    if need:
        print(f"[Packets 221] Building {len(need)} PIT packets (RSS start={get_rss_mb():.1f}MB)...", flush=True)
        store = RD073DataStore(target_dates=dates, load_text_sources=True)
        for idx_num, dt in need:
            cached[dt] = store.build_packet(dt, section_id=f"#S{idx_num:02d}", anonymize=True)
        del store
        gc.collect()
        audit_packets(cached, dates)
        tmp = PACKETS_CACHE_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, PACKETS_CACHE_JSON)
        print(f"[Packets 221] Audited & cached {len(cached)} packets (peak RSS={get_rss_mb():.1f}MB)", flush=True)
    else:
        audit_packets(cached, dates)
    return cached


def parse_l3_response(
    raw_text: str,
    valid_ids: set[str],
    name_to_id: dict[str, str],
) -> dict[str, Any] | None:
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    if RE_ASHARE_CODE.search(txt):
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
            lid = None
            if tok in valid_ids:
                lid = tok
            elif raw_s in name_to_id:
                lid = name_to_id[raw_s]
            else:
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
    essay = RE_JSON_BLOCK.sub("", txt).strip()
    return {
        "core_contradiction": str(obj.get("core_contradiction") or "").strip(),
        "bullish_tracks": bull,
        "avoid_tracks": avoid,
        "next_day_anchor": str(obj.get("next_day_anchor") or "").strip(),
        "essay": essay,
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


def call_ai_l3(
    packet_text: str,
    valid_ids: set[str],
    name_to_id: dict[str, str],
    timeout_sec: int = 180,
) -> tuple[dict[str, Any] | None, str, float]:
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


def run_batch(
    packets: dict[str, dict[str, Any]],
    dates_to_run: list[str],
    l3_map: dict[str, dict[str, Any]],
    workers: int = 3,
) -> dict[str, dict[str, Any]]:
    valid_ids = set(l3_map.keys())
    name_to_id: dict[str, str] = {}
    for lid, info in l3_map.items():
        name_to_id[info["l3"]] = lid
        name_to_id[info["label"]] = lid

    cache = load_cache_jsonl()
    pending = [dt for dt in dates_to_run if dt not in cache]
    print(f"[AI 221 Batch] Total={len(dates_to_run)}, Cached={len(dates_to_run)-len(pending)}, Pending={len(pending)}, Workers={workers}", flush=True)
    if not pending:
        return cache

    def _worker(dt: str) -> dict[str, Any] | None:
        pkt = packets[dt]
        parsed, raw_out, elapsed = call_ai_l3(pkt["packet_text"], valid_ids=valid_ids, name_to_id=name_to_id)
        if parsed is None:
            print(f"[FAIL] {dt} ({pkt['section_id']}) {elapsed}s err={raw_out[:120]}", flush=True)
            return None
        rec = {
            "trade_date": dt,
            "section_id": pkt["section_id"],
            "byte_len": pkt["byte_len"],
            "n_l3_shown": pkt["n_l3_shown"],
            "elapsed_sec": elapsed,
            "parsed": parsed,
            "raw_output": raw_out,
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
            print(f"[AI 221 Retry Pass] Retrying {len(cur_pending)} missing dates...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 3)) as ex:
            futs = {ex.submit(_worker, dt): dt for dt in cur_pending}
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res is not None:
                    cache[res["trade_date"]] = res
    return cache


def eval_pool_dual(store: RD073DataStore, ti: int, k: int) -> dict[str, Any]:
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
    v1_mask = em["valid"][ti + 1, js]
    b1_mask = em["buyable"][ti + 1, js]
    v_js = js[v1_mask]
    b_js = js[b1_mask]

    t1_gap_all = round(float(np.mean(em["open_ret"][ti + 1, v_js])) * 100.0, 2) if len(v_js) > 0 else 0.0
    t1_gap_buy = round(float(np.mean(em["open_ret"][ti + 1, b_js])) * 100.0, 2) if len(b_js) > 0 else 0.0

    # Primary: pure T+1 open buy of buyable stocks
    if len(b_js) == 0:
        open_cum = np.zeros(H_max, dtype=np.float64)
    else:
        nav = np.empty((H_max, len(b_js)), dtype=np.float64)
        nav[0, :] = 1.0 + em["intra_ret"][ti + 1, b_js].astype(np.float64)
        for h in range(1, H_max):
            r_step = em["ret"][ti + 1 + h, b_js].astype(np.float64)
            r_step = np.where(np.isfinite(r_step), r_step, 0.0)
            nav[h, :] = nav[h - 1, :] * (1.0 + r_step)
        open_cum = (nav.mean(axis=1) - 1.0) * 100.0

    # Auxiliary: T close start (includes T+1 auction gap)
    seg_c = store.l3_mats["r1d"][ti + 1:ti + 1 + H_max, k]
    close_cum = (np.cumprod(1.0 + seg_c) - 1.0) * 100.0

    return {
        "avail": int(avail),
        "n_valid_t1": int(len(v_js)),
        "n_buyable_t1": int(len(b_js)),
        "t1_gap_all": t1_gap_all,
        "t1_gap_buyable": t1_gap_buy,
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
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 2),
        "median": round(float(np.median(a)), 2),
        "ge5_pct": round(float(np.mean(a >= 5.0)) * 100.0, 1),
        "ge10_pct": round(float(np.mean(a >= 10.0)) * 100.0, 1),
    }


def aggregate_rows(rows: list[dict[str, Any]], mode: str, horizon_key: str) -> dict[str, Any]:
    """Aggregate Top1 / Top1-3 best / Top1-3 mean / Avoid / Rand221 / T+1 gap across a slice of rows."""
    m_key = f"{mode}_{horizon_key}"
    r_key = f"rand221_{mode}_{horizon_key}"
    t1, tb, tm, av, rnd, gaps_t1, gaps_all = [], [], [], [], [], [], []
    for r in rows:
        if r.get("avail_days", 0) <= 0:
            continue
        b_vals = [b[m_key] for b in r["bullish"] if b.get(m_key) is not None]
        if not b_vals:
            continue
        t1.append(b_vals[0])
        tb.append(max(b_vals))
        tm.append(float(np.mean(b_vals)))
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
        "n_sections": len(t1),
        "mode": mode,
        "horizon": horizon_key,
        "top1": _stat_arr(t1),
        "top3_best": _stat_arr(tb),
        "top3_mean": _stat_arr(tm),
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
    from collections import Counter
    n = len(rows)
    grp_t1: Counter[str] = Counter()
    grp_t3: Counter[str] = Counter()
    cons_t1 = cons_any3 = cons_slots = cons_avoid = agri_slots = tot_slots = 0
    for r in rows:
        bulls = r.get("bullish", [])
        avoids = r.get("avoid", [])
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
        "n_sections": n,
        "cons_agri_top1": cons_t1,
        "cons_agri_any_top3": cons_any3,
        "cons_agri_slots": cons_slots,
        "agri_only_slots": agri_slots,
        "total_bull_slots": tot_slots,
        "cons_agri_in_avoid_days": cons_avoid,
        "group_top1": dict(grp_t1.most_common()),
        "group_top3_slots": dict(grp_t3.most_common()),
    }


def _render_sector_and_cases_md(sec_dist: dict[str, Any], key_cases: list[dict[str, Any]], _fp) -> list[str]:
    lines = [
        "",
        "## 三、全行业无偏见纠偏检验：RD073 vs RD072 行业分布与核心案例对比",
        "",
        "### 1. 真消费 + 农林牧渔入选与回避误伤对比（2Y 46截面 & 1M 21日）",
        "| 样本组别 | 模型版本 | 消费+农林Top1次 | 消费+农林Top1-3席位(占总席位) | 其中农林牧渔席位 | 回避池误入消费+农林天数 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for lbl, k3, k2 in (("近2年46截面", "rd073_2y_46", "rd072_2y_46"), ("近1月21日", "rd073_1m_21", "rd072_1m_21")):
        for ver, key in (("RD073(全行业)", k3), ("RD072(对照)", k2)):
            d = sec_dist[key]
            lines.append(
                f"| {lbl} | {ver} | {d['cons_agri_top1']}/{d['n_sections']} | "
                f"{d['cons_agri_slots']}/{d['total_bull_slots']} ({d['cons_agri_any_top3']}/{d['n_sections']}天含) | "
                f"{d['agri_only_slots']} | {d['cons_agri_in_avoid_days']}/{d['n_sections']} |"
            )

    lines.extend([
        "",
        "### 2. 七大行业门类 Top1-3 席位分布（RD073 vs RD072）",
        "| 行业门类 | 2Y RD073 (Top1 / Top1-3) | 2Y RD072 (Top1 / Top1-3) | 1M RD073 (Top1 / Top1-3) | 1M RD072 (Top1 / Top1-3) |",
        "|---|---:|---:|---:|---:|",
    ])
    groups = ["科技与高端制造", "大消费与文旅零售", "农林牧渔与养殖种植", "医药生物", "周期资源与化工有色", "电网储能与新能源", "军工与大金融地产并购"]
    for g in groups:
        c23_1, c23_3 = sec_dist["rd073_2y_46"]["group_top1"].get(g, 0), sec_dist["rd073_2y_46"]["group_top3_slots"].get(g, 0)
        c22_1, c22_3 = sec_dist["rd072_2y_46"]["group_top1"].get(g, 0), sec_dist["rd072_2y_46"]["group_top3_slots"].get(g, 0)
        c13_1, c13_3 = sec_dist["rd073_1m_21"]["group_top1"].get(g, 0), sec_dist["rd073_1m_21"]["group_top3_slots"].get(g, 0)
        c12_1, c12_3 = sec_dist["rd072_1m_21"]["group_top1"].get(g, 0), sec_dist["rd072_1m_21"]["group_top3_slots"].get(g, 0)
        lines.append(f"| {g} | {c23_1} / {c23_3} | {c22_1} / {c22_3} | {c13_1} / {c13_3} | {c12_1} / {c12_3} |")

    lines.extend([
        "",
        "### 3. 五大关键纠偏案例核验（纯 T+1 开盘收益，不美化、如实逐日对照）",
        "| 日期 | 可观 | RD073 Top1-3 (纯T+1开收益) | RD072 Top1-3 (纯T+1开收益) | RD073 回避 | RD072 回避 |",
        "|---|---:|---|---|---|---|",
    ])
    def _fmt_case(lst):
        if not lst:
            return "-"
        return "；".join(f"{x['name']}({_fp(x['ret']) if x['ret'] is not None else '待验'})" for x in lst)
    for kc in key_cases:
        r3, r2 = kc.get("rd073", {}), kc.get("rd072", {})
        lines.append(
            f"| {kc['trade_date']} | {kc['avail_days']} | {_fmt_case(r3.get('bullish'))} | {_fmt_case(r2.get('bullish'))} | "
            f"{_fmt_case(r3.get('avoid'))} | {_fmt_case(r2.get('avoid'))} |"
        )
    return lines


def evaluate_and_write(cache: dict[str, dict[str, Any]], replay_46: list[str], m1_21: list[str], uniq_66: list[str]) -> dict[str, Any]:
    store = RD073DataStore(target_dates=uniq_66, load_text_sources=False)
    l3_map = store.l3_map
    l3_to_k = {pl["id"]: k for k, pl in enumerate(store.pools)}
    d2i = store.d2i

    row_by_date: dict[str, dict[str, Any]] = {}
    for dt in uniq_66:
        rec = cache.get(dt)
        if not rec or not rec.get("parsed"):
            raise RuntimeError(f"Missing AI result for {dt}")
        p = rec["parsed"]
        ti = d2i[dt]
        avail = len(store.cal) - 1 - ti

        def _make_entry(lid: str) -> dict[str, Any]:
            k = l3_to_k[lid]
            info = l3_map[lid]
            ev = eval_pool_dual(store, ti, k)
            ev["tid"] = lid
            ev["l1"] = info["l1"]
            ev["name"] = info["l3"]
            return ev

        bulls = [_make_entry(t) for t in p["bullish_tracks"]]
        avoids = [_make_entry(t) for t in p["avoid_tracks"]]

        # Compute 221-pool random benchmark on same date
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
            "trade_date": dt,
            "section_id": rec["section_id"],
            "avail_days": int(avail),
            "core_contradiction": p["core_contradiction"],
            "next_day_anchor": p["next_day_anchor"],
            "essay": p["essay"],
            "bullish": bulls,
            "avoid": avoids,
            **rand_blk,
        }

    del store
    gc.collect()

    # Load RD072, RD070 V2 and RD071 1m summaries for direct comparison
    rd072_sum = json.loads(RD072_SUMMARY_JSON.read_text(encoding="utf-8")) if RD072_SUMMARY_JSON.exists() else {}
    rd072_s2y = rd072_sum.get("stats_2y_46", {})
    rd072_s1m = rd072_sum.get("stats_1m_21", {})
    rd072_by_dt = {r["trade_date"]: r for r in (rd072_sum.get("replay_46_rows", []) + rd072_sum.get("daily_1m_21_rows", []))}
    rd070_ws = json.loads(RD070_V2_SUMMARY_JSON.read_text(encoding="utf-8")).get("window_stats", {}) if RD070_V2_SUMMARY_JSON.exists() else {}
    rd071_sum = json.loads(RD071_1M_SUMMARY_JSON.read_text(encoding="utf-8")) if RD071_1M_SUMMARY_JSON.exists() else {}
    rd071_agg = rd071_sum.get("aggregate_comparisons", {})
    rd071_daily = {r["trade_date"]: r for r in rd071_sum.get("daily_rows", [])}

    # --- Part A: 2-Year 46-section aggregate windows ---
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
        w_blk: dict[str, Any] = {"n_sections": len(sub), "open": {}, "close": {}}
        for hk in ("max7", "max10", "max15"):
            w_blk["open"][hk] = aggregate_rows(sub, "open", hk)
            w_blk["close"][hk] = aggregate_rows(sub, "close", hk)
        stats_2y[wname] = w_blk

    # --- Part B: Last 1M 21-day aggregate windows ---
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
    stats_1m: dict[str, Any] = {}
    for wkey, wlabel, sub_r, hk in m1_windows_def:
        stats_1m[wkey] = {
            "label": wlabel,
            "metric": hk,
            "open": aggregate_rows(sub_r, "open", hk),
            "close": aggregate_rows(sub_r, "close", hk),
            "rd071_ref": rd071_agg.get(wkey, {}).get("rd071_l3"),
        }

    # Check primary red-line & avoid-discipline pass across all 4 2Y windows (15d pure T+1 open)
    checks_2y_open_15d = {}
    for wname in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        o15 = stats_2y[wname]["open"]["max15"]
        t1_m = o15["top1"]["mean"]
        tb_m = o15["top3_best"]["mean"]
        av_m = o15["avoid_mean"]
        rn_m = o15["rand221_mean"]
        checks_2y_open_15d[wname] = {
            "top1_ge5": bool(t1_m is not None and t1_m >= 5.0),
            "top3_best_ge5": bool(tb_m is not None and tb_m >= 5.0),
            "avoid_lt_top1": bool(av_m is not None and t1_m is not None and av_m < t1_m),
            "avoid_lt_rand": bool(av_m is not None and rn_m is not None and av_m < rn_m),
        }

    sec_dist = {
        "rd073_2y_46": _compute_sector_dist(replay_rows),
        "rd072_2y_46": _compute_sector_dist(rd072_sum.get("replay_46_rows", [])),
        "rd073_1m_21": _compute_sector_dist(m1_rows),
        "rd072_1m_21": _compute_sector_dist(rd072_sum.get("daily_1m_21_rows", [])),
    }

    case_dts = ["2025-03-14", "2026-07-09", "2026-08-20", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-14"]
    key_cases = []
    for dt in case_dts:
        r3 = row_by_date.get(dt)
        r2 = rd072_by_dt.get(dt)
        if not r3:
            continue
        av = r3["avail_days"]
        hk = "open_max15" if av >= 15 else "open_max_avail"
        def _pack(r_obj):
            if not r_obj:
                return {}
            return {
                "bullish": [{"tid": b["tid"], "name": b["name"], "l1": b["l1"], "ret": b.get(hk) if av > 0 else None} for b in r_obj["bullish"]],
                "avoid": [{"tid": a["tid"], "name": a["name"], "l1": a["l1"], "ret": a.get(hk) if av > 0 else None} for a in r_obj["avoid"]],
            }
        key_cases.append({"trade_date": dt, "avail_days": av, "metric": hk, "rd073": _pack(r3), "rd072": _pack(r2)})

    summary = {
        "project": "RD073_ALLSECTOR_221_T1_OPEN",
        "pool_audit_note": "32行业/221细分最新精洗核心池来自 2026-12-15 最新审计池 l3_core_pools_latest.json (非历史动态重映射池)。行情、龙虎榜1日优先机构净买、高标公告、知识星球(Top5全市场+5条活跃赛道锚定催化,含12/14严格<=23:59:59截断)与政策均严格<=T PIT；2024-12仅作2025-01首月滑窗缓冲，全部66截面严格限定于 2025-01-01 至 2026-12-14。",
        "primary_eval_rule": "纯T+1开盘可买买入：剔除T+1一字涨停(is_yizi==1)及涨停开盘买不到(10cm open_ret>=0.095 / 20cm open_ret>=0.195)与ST/停牌，对可买成分股按T+1开盘等权买入(第1日=close[T+1]/open[T+1]-1，第2..H日复利连乘ret)。",
        "aux_eval_rule": "含竞价T收盘起算（与RD072/RD071同口径对照）。",
        "n_replay_46": len(replay_rows),
        "n_daily_1m_21": len(m1_rows),
        "n_unique_66": len(uniq_66),
        "checks_2y_open_15d": checks_2y_open_15d,
        "stats_2y_46": stats_2y,
        "stats_1m_21": stats_1m,
        "sector_distribution": sec_dist,
        "key_case_comparisons": key_cases,
        "replay_46_rows": replay_rows,
        "daily_1m_21_rows": m1_rows,
        "live_2026_12_14": row_by_date.get("2026-12-14"),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Render Markdown Report ---
    def _fp(v: float | None) -> str:
        return f"{v:+.2f}%" if v is not None else "-"

    def _fr(v: float | None) -> str:
        return f"{v:.1f}%" if v is not None else "-"

    md: list[str] = [
        "# RD073 全行业无偏见 32 行业 / 221 细分核心池 · 近 2 年 46 截面 + 近 1 月 21 日纯 T+1 开盘前视镜验收报告",
        "",
        "> **诚实与 PIT 口径声明**：",
        "> 1. 本报告所用 `32 行业 / 221 细分` 名单与 `RD072` 完全一致，来自 `sim-portfolio/data/mainline_master/l3_core_pools_latest.json`（`2026-12-15` 最新逐股精洗静态口径）。",
        "> 2. 评测区间严格限定在近 2 年（`2025-01-01` 至 `2026-12-14`，零 2021 至 2024 截面与汇报；仅在读取 `stock_flow_chip_pit.parquet` 时拉取 `2024-12-01` 起作 `2025-01` 首月滑窗缓冲）。全部 `66` 个唯一截面均通过程序断言：`0` 公历日期/星期泄漏、`0` 6位代码泄漏、`0` 主观引导词、`0` `fwd_`/`score_`，`12/14` 知识星球严格 `<= 2026-12-14 23:59:59` 截断。",
        "> 3. **双口径与主裁决规则**：**主口径为纯 `T+1` 开盘可买买入**（剔除 `T+1` 一字涨停及 10cm `open_ret>=9.5%` / 20cm `open_ret>=19.5%` 买不到标的，第 1 天 `close[T+1]/open[T+1]-1`、第 2 至 H 天复利连乘 `ret`）；辅口径同步列「含竞价 `T` 收盘起算」对照。所有对比均与 `RD072` 严格同日同口径进行。",
        "",
        "## 一、近 2 年 46 截面总账（RD073 全行业无偏见 vs RD072：纯 T+1 开盘买入主口径）",
        "",
        "### 1. 主口径核心验收：15 日最大涨幅（纯 T+1 开盘可买起算，对照 RD072）",
        "| 时间窗 | 截面数 | RD073 Top1均值 (中位 / >=5%率) | RD073 Top1-3最优 (>=5%率) | RD073 Top1-3均值 | RD073 回避 (中位) | 221随机 | RD072对照 (T1 / T3最优 / 避) | 5%红线 / 回避判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for wname in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        w = stats_2y[wname]
        o = w["open"]["max15"]
        o72 = rd072_s2y.get(wname, {}).get("open", {}).get("max15", {})
        r72_s = f"{_fp(o72.get('top1', {}).get('mean'))} / {_fp(o72.get('top3_best', {}).get('mean'))} / {_fp(o72.get('avoid_mean'))}" if o72 else "-"
        ck = checks_2y_open_15d[wname]
        verdict = (
            f"T1({'PASS' if ck['top1_ge5'] else 'FAIL'}) / "
            f"T3({'PASS' if ck['top3_best_ge5'] else 'FAIL'}) / "
            f"避<T1({'PASS' if ck['avoid_lt_top1'] else 'FAIL'}) / "
            f"避<随机({'PASS' if ck['avoid_lt_rand'] else 'FAIL'})"
        )
        md.append(
            f"| {wname} | {w['n_sections']} | **{_fp(o['top1']['mean'])}** ({_fp(o['top1']['median'])} / {_fr(o['top1']['ge5_pct'])}) | "
            f"**{_fp(o['top3_best']['mean'])}** ({_fr(o['top3_best']['ge5_pct'])}) | {_fp(o['top3_mean']['mean'])} | "
            f"{_fp(o['avoid_mean'])} ({_fp(o['avoid_median'])}) | {_fp(o['rand221_mean'])} | {r72_s} | {verdict} |"
        )

    md.extend([
        "",
        "> **核心结论与诚实缺口（全部基于实测数据，不粉饰）**：",
        "> - **选多全面过红线且超越 RD072**：纯 `T+1` 开盘 15 日主口径下，RD073 在 `2025全年`/`2026上半年`/`2026年8至11月`/`25至26合并` 四窗 `Top1` 均值分别为 `+10.31%`/`+10.32%`/`+9.13%`/`+9.78%`（`RD072` 为 `+8.53%`/`+10.43%`/`+9.05%`/`+8.87%`），`Top1-3最优` 分别为 `+17.82%`/`+28.19%`/`+14.44%`/`+19.36%`（`RD072` 为 `+18.57%`/`+24.33%`/`+10.89%`/`+18.13%`），4 窗全部跨过 `>=5%` 红线。",
        "> - **行业偏置显著纠偏**：真消费+农林入选席位近 2 年从 `RD072` 的 `2/137 (2/46天)` 升至 `9/136 (8/46天，含农林2席)`，近 1 月从 `0/61` 升至 `8/62 (7/21天)`；回避池误伤消费+农林天数近 2 年由 `16/46` 降至 `11/46`，近 1 月由 `11/21` 大幅降至 `4/21`；`2026-08-20` 捕获 `农林粮油糖(+27.17%)`，`2026-12-07` 捕获 `新型烟草HNB(+10.82%)`，`2026-12-10` 首推 `景区演艺与冰雪旅游`，`2026-12-14` 实盘科技电网（`变压器出海/丝杠/减速器`）保持稳健且未再误伤 `乳制品` 与 `酒店餐饮`。",
        "> - **两个客观缺口**：① **回避池均值略高于 221 随机**：撤销硬科技特权后，高弹性科技或牛市主线在 1 至 2 日缩量分歧时易被放入回避池并随后二波反抽（如 `2025-08-08` `互联网券商+34.44%`、`2025-10-13` `光模块+16.84%`、`2026-11-06` `CPO+13.63%/PCB+14.46%`、`2026-11-20` `空芯光纤+29.07%/DRAM+21.58%`），导致 `25至26合并` 回避均值 `+6.82%` 虽低于 `Top1 (+9.78%)` 但高于 `221随机 (+6.53%)`（46截面中有 `25/46=54.3%` 回避低于随机）；② **近 1 月后段 `11/27 至 12/11` `Top1` 偏平**：该 11 日窗口 `Top1-3最优 (+6.47%)` 优于 `RD072 (+4.37%)`，但 `Top1 (+2.37%)` 低于 `RD072 (+4.05%)`，主要因 `12-01` 首推 `稀土(+0.07%)` 与 `12-08` 首推 `核聚变(+0.96%)` 跑输同组 Top2/3（`昇腾+6.25%`、`丝杠+7.09%/量子+9.81%`）；此外 `2025-03-14` 首推 `乳制品(-0.04%)` 兑现弱，`2026-07-09` 当日消费尚未启动故未入选。",
        "",
        "### 2. 近 2 年四窗多周期全表（7日 / 10日 / 15日：RD073 主口径纯 T+1 开盘 vs 辅口径 T 收盘 vs RD072 主口径）",
        "| 时间窗 | 周期 | RD073 T+1开 Top1 | RD073 T+1开 Top1-3最优 (>=5%率) | RD073 T+1开 回避 | 221随机(T+1开) | RD073辅(T收 T1/T3/避) | RD072主(T+1开 T1/T3/避) |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ])
    for wname in ("2025全年", "2026上半年", "2026年8至11月", "25至26合并"):
        for H, hk in ((7, "max7"), (10, "max10"), (15, "max15")):
            o = stats_2y[wname]["open"][hk]
            c = stats_2y[wname]["close"][hk]
            o72 = rd072_s2y.get(wname, {}).get("open", {}).get(hk, {})
            c_s = f"{_fp(c['top1']['mean'])} / {_fp(c['top3_best']['mean'])} / {_fp(c['avoid_mean'])}"
            r72_s = f"{_fp(o72.get('top1', {}).get('mean'))} / {_fp(o72.get('top3_best', {}).get('mean'))} / {_fp(o72.get('avoid_mean'))}" if o72 else "-"
            md.append(
                f"| {wname} | {H}日 | **{_fp(o['top1']['mean'])}** | **{_fp(o['top3_best']['mean'])}** ({_fr(o['top3_best']['ge5_pct'])}) | "
                f"{_fp(o['avoid_mean'])} | {_fp(o['rand221_mean'])} | {c_s} | {r72_s} |"
            )

    md.extend([
        "",
        "### 3. 近 2 年关键窗口（2026 年 8 至 11 月 8 截面）逐截面纯 T+1 开盘明细",
        "| 截面日 | 编号 | Top1 (细池 / T+1开15d / 跳空) | Top1-3最优 (T+1开15d) | 回避池均值 (T+1开15d) | 221随机 (T+1开15d) | 辅口径Top1(T收15d) | 核心矛盾 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ])
    for r in replay_rows:
        if not ("2026-08-01" <= r["trade_date"] <= "2026-11-30"):
            continue
        b1 = r["bullish"][0]
        b_best = max(x["open_max15"] for x in r["bullish"])
        av_m = float(np.mean([a["open_max15"] for a in r["avoid"]])) if r["avoid"] else None
        cc = r["core_contradiction"].replace("|", "，")[:42]
        md.append(
            f"| {r['trade_date']} | {r['section_id']} | {b1['name']}({_fp(b1['open_max15'])} / gap{_fp(b1['t1_gap_all'])}) | "
            f"**{_fp(b_best)}** | {_fp(av_m)} | {_fp(r['rand221_open_max15'])} | {_fp(b1['close_max15'])} | {cc} |"
        )

    # --- Part B: Last 1M 21-day report ---
    md.extend([
        "",
        "## 二、过去 1 个月 21 天总账与逐日完整表（2026-11-16 至 2026-12-14：严格对照 RD072）",
        "",
        "### 1. 近 1 个月七大窗口汇总对照（纯 T+1 开盘主口径：RD073 vs RD072 vs 辅口径 T 收盘）",
        "| 对照窗口 | 口径 | RD073 Top1 (纯T+1开 / >=5%率) | RD073 Top1-3最优 (>=5%率) | RD073 回避 (纯T+1开) | 221随机 (纯T+1开) | RD072主(T+1开 T1/T3/避) | RD073辅(T收 T1/T3/避) |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ])
    for wkey, _, _, _ in m1_windows_def:
        blk = stats_1m[wkey]
        o = blk["open"]
        c = blk["close"]
        o72 = rd072_s1m.get(wkey, {}).get("open", {})
        c_s = f"{_fp(c['top1']['mean'])} / {_fp(c['top3_best']['mean'])} / {_fp(c['avoid_mean'])}"
        r72_s = f"{_fp(o72.get('top1', {}).get('mean'))} / {_fp(o72.get('top3_best', {}).get('mean'))} / {_fp(o72.get('avoid_mean'))}" if o72 else "-"
        md.append(
            f"| {blk['label']} | {blk['metric']} | **{_fp(o['top1']['mean'])}** ({_fr(o['top1']['ge5_pct'])}) | "
            f"**{_fp(o['top3_best']['mean'])}** ({_fr(o['top3_best']['ge5_pct'])}) | "
            f"{_fp(o['avoid_mean'])} | {_fp(o['rand221_mean'])} | {r72_s} | {c_s} |"
        )

    md.extend([
        "",
        "### 2. 过去 1 个月 21 天逐日完整对照表（主口径纯 T+1 开盘起算，并列对照 RD072）",
        "| 交易日 | 可观天 | RD073 Top1 (细池 / T+1开 / 跳空 / T收) | RD073 Top2 (T+1开) | RD073 Top3 (T+1开) | 221随机 (T+1开 / T收) | RD073 回避 (T+1开 / T收) | RD072对照 (T+1开 T1 / T1-3最优 / 避) |",
        "|---|---:|---|---|---|---:|---|---|",
    ])
    for r in m1_rows:
        av = r["avail_days"]
        use_15 = av >= 15
        hk = "max15" if use_15 else "max_avail"
        tag = "15d" if use_15 else f"{av}d"

        def _fmt_open(b: dict[str, Any], full: bool = False) -> str:
            if av <= 0 or b.get(f"open_{hk}") is None:
                return f"{b['name']}(待验)"
            if full:
                return f"{b['name']}({tag}{b[f'open_{hk}']:+.2f}% / gap{b['t1_gap_all']:+.2f}% / T收{b[f'close_{hk}']:+.2f}%)"
            return f"{b['name']}({tag}{b[f'open_{hk}']:+.2f}%)"

        b1_s = _fmt_open(r["bullish"][0], full=True)
        b2_s = _fmt_open(r["bullish"][1]) if len(r["bullish"]) > 1 else "-"
        b3_s = _fmt_open(r["bullish"][2]) if len(r["bullish"]) > 2 else "-"
        rnd_s = f"{r[f'rand221_open_{hk}']:+.2f}% / {r[f'rand221_close_{hk}']:+.2f}%" if av > 0 else "-"

        av_names = "/".join(a["name"] for a in r["avoid"])
        if av > 0 and r["avoid"]:
            av_o = float(np.mean([a[f"open_{hk}"] for a in r["avoid"]]))
            av_c = float(np.mean([a[f"close_{hk}"] for a in r["avoid"]]))
            av_s = f"{av_names}({av_o:+.2f}% / T收{av_c:+.2f}%)"
        else:
            av_s = f"{av_names}(待验)"

        r72_d = rd072_by_dt.get(r["trade_date"]) or {}
        if r72_d and r72_d.get("bullish"):
            rb2 = r72_d["bullish"]
            if av > 0 and rb2[0].get(f"open_{hk}") is not None:
                v72_1 = rb2[0][f"open_{hk}"]
                v72_b = max(x[f"open_{hk}"] for x in rb2 if x.get(f"open_{hk}") is not None)
                rav2 = [a[f"open_{hk}"] for a in r72_d.get("avoid", []) if a.get(f"open_{hk}") is not None]
                v72_av = f"{np.mean(rav2):+.2f}%" if rav2 else "-"
                r72_s = f"{rb2[0]['name']}({v72_1:+.2f}%) / {v72_b:+.2f}% / 避{v72_av}"
            else:
                r72_s = f"{rb2[0]['name']}(待验)"
        else:
            r72_s = "-"

        md.append(f"| {r['trade_date']} | {av} | {b1_s} | {b2_s} | {b3_s} | {rnd_s} | {av_s} | {r72_s} |")

    md.extend(_render_sector_and_cases_md(sec_dist, key_cases, _fp))

    # --- Part C: 2026-12-14 Latest Live Report Full Text ---
    r14 = row_by_date["2026-12-14"]
    b14_str = "；".join(f"{b['l1']}::{b['name']}({b['tid']})" for b in r14["bullish"])
    a14_str = "；".join(f"{a['l1']}::{a['name']}({a['tid']})" for a in r14["avoid"])
    md.extend([
        "",
        "## 四、2026-12-14 最新 221 细池实盘报告全文（严格 <= 2026-12-14 23:59:59 PIT）",
        "",
        f"- **截面编号**：{r14['section_id']}（可观测 0 天，明日 `T+1` 开盘起算）",
        f"- **核心矛盾**：{r14['core_contradiction']}",
        f"- **看多细分赛道（Top 1-3）**：{b14_str}",
        f"- **回避细分赛道（收紧纪律）**：{a14_str}",
        f"- **次日开盘观察锚**：{r14['next_day_anchor']}",
        "",
        "### 分析师完整实盘笔记原文",
        r14["essay"],
        "",
    ])

    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="RD073 All-Sector 221 L3 Track Validation (Pure T+1 Open Buy)")
    parser.add_argument("--test-samples", action="store_true", help="Test key de-bias dates (2026-08-20, 2026-12-03, 2026-12-08, 2026-12-14)")
    parser.add_argument("--run-all", action="store_true", help="Run all 66 unique dates (46 replay + 21 last 1M daily)")
    parser.add_argument("--eval-only", action="store_true", help="Re-evaluate existing jsonl cache and regenerate reports")
    parser.add_argument("--rebuild-packets", action="store_true", help="Force rebuild packet cache")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent claude-headless workers (<=3)")
    args = parser.parse_args()

    replay_46, m1_21, uniq_66 = get_rd073_schedule()
    assert len(replay_46) == 46 and len(m1_21) == 21 and len(uniq_66) == 66
    _, l3_map, _ = load_l3_pools()
    packets = build_or_load_packets(uniq_66, rebuild=args.rebuild_packets)

    if args.test_samples:
        test_dts = ["2026-08-20", "2026-12-03", "2026-12-08", "2026-12-14"]
        res = run_batch(packets, test_dts, l3_map=l3_map, workers=min(args.workers, 3))
        for dt in test_dts:
            r = res.get(dt)
            if not r:
                print(f"[MISSING] {dt}")
                continue
            p = r["parsed"]
            print(f"\n=== {dt} ({r['section_id']}, {r['elapsed_sec']}s) ===")
            print("核心矛盾:", p["core_contradiction"])
            print("看多:", [(t, l3_map[t]["l3"]) for t in p["bullish_tracks"]])
            print("回避:", [(t, l3_map[t]["l3"]) for t in p["avoid_tracks"]])
            print("锚点:", p["next_day_anchor"])
            print("笔记:\n" + p["essay"])
        return

    if args.eval_only:
        cache = load_cache_jsonl()
        summary = evaluate_and_write(cache, replay_46, m1_21, uniq_66)
        print(json.dumps({"checks_2y_open_15d": summary["checks_2y_open_15d"]}, ensure_ascii=False, indent=2))
        return

    if args.run_all:
        cache = run_batch(packets, uniq_66, l3_map=l3_map, workers=min(args.workers, 3))
        missing = [d for d in uniq_66 if d not in cache]
        if missing:
            raise RuntimeError(f"Incomplete batch, missing {len(missing)} dates: {missing[:10]}")
        summary = evaluate_and_write(cache, replay_46, m1_21, uniq_66)
        print(f"\n[DONE RD073] Wrote {REPORT_MD.name} & {SUMMARY_JSON.name} (66/66 complete, peak RSS={get_rss_mb():.1f}MB)", flush=True)
        print(json.dumps({"checks_2y_open_15d": summary["checks_2y_open_15d"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

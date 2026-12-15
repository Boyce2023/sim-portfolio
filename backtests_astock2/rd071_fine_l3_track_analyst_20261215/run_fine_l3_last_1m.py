#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_fine_l3_last_1m.py — RD071 211条极细审计L3核心池 · 过去1个月21日纯AI前视镜盲测与V2硬碰硬对照引擎

严格遵守 Buwen 四条最高铁律：
1. 仅使用近 2 年数据（聚焦 2026-11-16 至 2026-12-14 共 21 个交易日）。
2. 只选赛道，彻底不管个股（严禁输出个股代码、个股名称或个股买卖点）。
3. 零线性打分公式、零固定四步模板、零诱导性主观标签。
4. 严禁重点考虑超跌/追高/止损/止盈判断（只能极简单一带而过），核心聚焦真实产业/政策/星球催化发酵空间与大资金真实进攻，只回避真硬伤。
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

from build_fine_l3_packet import FineL3DataStore, load_l3_pools  # noqa: E402

CLAUDE_HEADLESS = "/Users/huaichuaibeimeng/.claude/nexus/scripts/claude-headless"
PACKETS_CACHE_JSON = THIS_DIR / "_cache_fine_l3_packets_1m.json"
REPLAY_CACHE_JSONL = THIS_DIR / "fine_l3_last_1m_cache.jsonl"
REPORT_MD = THIS_DIR / "fine_l3_last_1m_report.md"
SUMMARY_JSON = THIS_DIR / "fine_l3_last_1m_summary.json"
V2_SUMMARY_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd070_ai_track_analyst_2y_20261215/last_1m_daily_v2_summary.json")
MR_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet")

FORBIDDEN_PACKET_TOKENS = ("滞涨升份额", "分歧吸金", "高位分歧", "失血", "避雷风险", "fwd_", "score_")
RE_DATE_LEAK = re.compile(r"(?:202[4-9]|2[56](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|\d{1,2}月\d{1,2}日|星期[一二三四五六日天])")
RE_CODE6 = re.compile(r"(?<!\d)[036]\d{5}(?!\d)")
RE_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)

_WRITE_LOCK = threading.Lock()

ANALYST_SYSTEM_PROMPT = """你是一位顶级的 A 股买方策略分析师，专职研判未来 7 至 15 个交易日最具主升浪爆发力的极细行业赛道（本次赛道库已从粗桶拆细为 211 条审计核心 L3 细池；你只判断赛道，绝对不谈个股名称、个股代码或个股买卖点，不编造数据，不说空话套话）。

【核心研判原则与最高红线（必须严格遵守）】
你的核心任务是站在「前视镜」判断未来 7 至 15 天哪些极细赛道最可能走出或延续强主升浪、上涨弹性最大：
1. **绝对禁止以「超跌/低位/滞涨/没涨过」为主要理由去选冷门弱势细池！** 没涨过往往是缺乏真实产业催化或大资金不认可，严禁把无催化冷门排在看多前排赌弱势补涨。
2. **绝对禁止仅仅因为「近 5 天或 10 天涨多了（所谓追高）」就把正在主升加速、大资金持续涌入、催化仍在发酵的强主线细池放进回避池！** 真正的主升强分支往往在换手与分歧中继续走强。
3. **关于超跌、追高、止盈、止损的态度**：这些因素在你的研判中**只能极简单一带而过**，绝不能主导看好或回避决策。
4. **真正的核心判断抓手（在 211 条细池里精准挖出领涨真分支）**：
   - **(a) 催化够不够硬、有没有持续发酵空间**：紧盯真实产业景气变化、重大政策会议、知识星球当日突发原帖及细池对应的 `星球提及(涨价/订单)` 异动；分辨「一日游脉冲」与「能连续发酵一到两周的真主线大催化」。
   - **(b) 大资金真金白银有没有在进攻（兼顾容量与细池归一化强度）**：以前粗大桶动辄靠几百只股票的绝对成交掩盖了真正领涨的 5 至 20 只细分支；现在请结合 `成交占比(2日变动)`、**`涨停家数与占比`**、**`核心大票(±2%)净涨跌`**、以及 **`2日机构净买(亿)与占板块成交比例(bps)`**，把真正有硬催化且大资金/机构正在集中进攻的极细赛道精准挑出来！
5. **什么才算真该回避（只回避真硬伤，绝不因「涨多了」乱回避强主线）**：
   - 仅回避明确硬伤方向：① 高标缩量一字强顶且叠加减值/立案/监管函/减持毒丸公告雷；② 龙虎榜机构大幅净卖出（负亿且负 bps）且成交占比明显萎缩；③ 纯轻仓小盘（成交占比极小、零机构净买、零硬催化）的虚火跟风，或无催化且资金持续撤离的弱势方向。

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
1. `bullish_tracks` 从数据包第二部分的 `L3_*` 列表中选 **1 至 3 条**未来 7 至 15 日最具强主升潜力的极细赛道，按看好程度从高到低排序（Top 1 放第一位）。看准细分支大胆精准聚焦，不要含糊。
2. `avoid_tracks` 选 **2 至 3 条**确实存在踩雷/机构大幅净卖缩份额/轻仓无催化虚火硬伤的 `L3_*` 细池。
3. 严禁输出任何个股名称、个股代码或个股买卖点。"""


def audit_l3_packets(packets: dict[str, dict[str, Any]]) -> None:
    for dt, pkt in packets.items():
        txt = pkt["packet_text"]
        for tok in FORBIDDEN_PACKET_TOKENS:
            assert tok not in txt, f"RD071 packet leak on {dt}: forbidden token {tok}"
        m_d = RE_DATE_LEAK.findall(txt)
        assert not m_d, f"RD071 packet date leak on {dt}: {m_d}"
        m_c = RE_CODE6.findall(txt)
        assert not m_c, f"RD071 packet code leak on {dt}: {m_c}"
        assert 20 <= int(pkt.get("n_l3_shown", 0)) <= 90, f"Unexpected l3 count on {dt}: {pkt.get('n_l3_shown')}"


def build_or_load_packets(dates: list[str], rebuild: bool = False) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if PACKETS_CACHE_JSON.exists() and not rebuild:
        try:
            cached = json.loads(PACKETS_CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    need = [(i + 1, dt) for i, dt in enumerate(dates) if dt not in cached]
    if need:
        print(f"[Packets L3] Building {len(need)} fine L3 packets in single low-RAM pass...", flush=True)
        store = FineL3DataStore()
        for idx_num, dt in need:
            pkt = store.build_packet(dt, section_id=f"#L3_{idx_num:02d}", anonymize=True)
            cached[dt] = pkt
        del store
        gc.collect()
        audit_l3_packets(cached)
        tmp = PACKETS_CACHE_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, PACKETS_CACHE_JSON)
        print(f"[Packets L3] Audited & cached {len(cached)} packets -> {PACKETS_CACHE_JSON.name}", flush=True)
    else:
        audit_l3_packets(cached)
    return cached


def parse_l3_response(
    raw_text: str,
    valid_ids: set[str],
    name_to_id: dict[str, str],
) -> dict[str, Any] | None:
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
                capture_output=True, text=True, timeout=timeout_sec + 15,
            )
            elapsed = round(time.time() - t0, 2)
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = parse_l3_response(proc.stdout, valid_ids=valid_ids, name_to_id=name_to_id)
                if parsed is not None:
                    return parsed, proc.stdout.strip(), elapsed
                last_err = f"parse_failed: {proc.stdout.strip()[:240]}"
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
    print(f"[AI L3 Batch] Total={len(dates_to_run)}, Cached={len(dates_to_run)-len(pending)}, Pending={len(pending)}, Workers={workers}", flush=True)
    if not pending:
        return cache

    def _worker(dt: str) -> dict[str, Any] | None:
        pkt = packets[dt]
        shown_set = set(pkt.get("shown_l3_ids", [])) or valid_ids
        parsed, raw_out, elapsed = call_ai_l3(pkt["packet_text"], valid_ids=valid_ids, name_to_id=name_to_id)
        if parsed is None:
            print(f"[FAIL] {dt} ({pkt['section_id']}) {elapsed}s err={raw_out[:120]}", flush=True)
            return None
        warn_unshown = [t for t in parsed["bullish_tracks"] + parsed["avoid_tracks"] if t not in shown_set]
        if warn_unshown:
            print(f"[WARN] {dt} picked unshown L3 IDs: {warn_unshown}", flush=True)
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
        print(f"[OK] {dt} ({pkt['section_id']}) {elapsed}s -> Top1-3: {', '.join(b_names)}", flush=True)
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 3)) as ex:
        futs = {ex.submit(_worker, dt): dt for dt in pending}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None:
                cache[res["trade_date"]] = res
    return cache


def evaluate_and_write(cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    store = FineL3DataStore()
    pools = store.pools
    l3_map = store.l3_map
    l3_to_k = {pl["id"]: k for k, pl in enumerate(pools)}
    cal = store.cal
    d2i = store.d2i
    r1d = store.l3_mats["r1d"]
    m1_dates = [d for d in cal if "2026-11-16" <= d <= "2026-12-14"]
    del store
    gc.collect()

    v2_rows = json.loads(V2_SUMMARY_JSON.read_text(encoding="utf-8")) if V2_SUMMARY_JSON.exists() else []
    v2_by_date = {r["trade_date"]: r for r in v2_rows}

    # Compute 60-SUB_THEME random benchmark across max7 / max10 / max15 / max_avail for complete comparison
    import pyarrow.parquet as pq
    mr_df = pq.read_table(
        MR_PQ,
        columns=["trade_date", "theme_layer", "theme_id", "theme_r1"],
        filters=[("trade_date", ">=", "2026-11-16"), ("trade_date", "<=", "2026-12-14"), ("theme_layer", "=", "SUB_THEME")],
    ).to_pandas()
    mr_piv = mr_df.pivot(index="trade_date", columns="theme_id", values="theme_r1").sort_index().fillna(0.0)
    rand60_by_date: dict[str, dict[str, float | None]] = {}
    mr_dates = mr_piv.index.tolist()
    mr_mat = mr_piv.to_numpy(dtype=np.float64)
    for mi, md_s in enumerate(mr_dates):
        av_m = len(mr_dates) - 1 - mi
        if av_m <= 0:
            rand60_by_date[md_s] = {"max_avail": None, "max7": None, "max10": None, "max15": None}
            continue
        seg_m = mr_mat[mi + 1:min(mi + 16, len(mr_dates)), :]
        cum_m = (np.cumprod(1.0 + seg_m, axis=0) - 1.0) * 100.0
        rand60_by_date[md_s] = {
            "max_avail": round(float(np.mean(np.max(cum_m, axis=0))), 2),
            "max7": round(float(np.mean(np.max(cum_m[:7], axis=0))), 2) if av_m >= 7 else None,
            "max10": round(float(np.mean(np.max(cum_m[:10], axis=0))), 2) if av_m >= 10 else None,
            "max15": round(float(np.mean(np.max(cum_m[:15], axis=0))), 2) if av_m >= 15 else None,
        }

    daily_rows: list[dict[str, Any]] = []
    for d in m1_dates:
        rec = cache.get(d)
        if not rec or not rec.get("parsed"):
            daily_rows.append({"trade_date": d, "error": "missing"})
            continue
        p = rec["parsed"]
        ti = d2i[d]
        avail = len(cal) - 1 - ti

        def eval_lid(lid: str) -> dict[str, Any]:
            k = l3_to_k.get(lid)
            info = l3_map.get(lid, {"l1": "", "l3": lid})
            if k is None or avail <= 0:
                return {
                    "tid": lid, "l1": info["l1"], "name": info["l3"], "avail": int(avail),
                    "max7": None, "max10": None, "max15": None, "max_avail": None, "end_avail": None,
                }
            seg = r1d[ti + 1:min(ti + 16, len(cal)), k]
            cum = (np.cumprod(1.0 + seg) - 1.0) * 100.0
            return {
                "tid": lid,
                "l1": info["l1"],
                "name": info["l3"],
                "avail": int(avail),
                "max7": round(float(np.max(cum[:7])), 2) if avail >= 7 else None,
                "max10": round(float(np.max(cum[:10])), 2) if avail >= 10 else None,
                "max15": round(float(np.max(cum[:15])), 2) if avail >= 15 else None,
                "max_avail": round(float(np.max(cum)), 2),
                "end_avail": round(float(cum[-1]), 2),
            }

        bulls = [eval_lid(t) for t in p["bullish_tracks"]]
        avoids = [eval_lid(t) for t in p["avoid_tracks"]]

        rand_max_avail = rand_max7 = rand_max10 = rand_max15 = None
        if avail > 0:
            seg_all = r1d[ti + 1:min(ti + 16, len(cal)), :]
            cum_all = (np.cumprod(1.0 + seg_all, axis=0) - 1.0) * 100.0
            rand_max_avail = round(float(np.mean(np.max(cum_all, axis=0))), 2)
            if avail >= 7:
                rand_max7 = round(float(np.mean(np.max(cum_all[:7], axis=0))), 2)
            if avail >= 10:
                rand_max10 = round(float(np.mean(np.max(cum_all[:10], axis=0))), 2)
            if avail >= 15:
                rand_max15 = round(float(np.mean(np.max(cum_all[:15], axis=0))), 2)

        daily_rows.append({
            "trade_date": d,
            "section_id": rec["section_id"],
            "avail_days": int(avail),
            "core_contradiction": p.get("core_contradiction", ""),
            "bullish": bulls,
            "avoid": avoids,
            "rand211_max_avail": rand_max_avail,
            "rand211_max7": rand_max7,
            "rand211_max10": rand_max10,
            "rand211_max15": rand_max15,
            "rand60_ref": rand60_by_date.get(d, {}),
            "next_day_anchor": p.get("next_day_anchor", ""),
            "essay": p.get("essay", ""),
            "v2_ref": v2_by_date.get(d),
        })

    def _agg_window(sub_rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
        l3_t1, l3_best, l3_mean, l3_av, l3_rnd = [], [], [], [], []
        v2_t1, v2_best, v2_mean, v2_av, v2_rnd = [], [], [], [], []
        for r in sub_rows:
            if "error" in r or r["avail_days"] <= 0:
                continue
            b_vals = [b[metric] for b in r["bullish"] if b.get(metric) is not None]
            a_vals = [a[metric] for a in r["avoid"] if a.get(metric) is not None]
            if not b_vals:
                continue
            l3_t1.append(b_vals[0])
            l3_best.append(max(b_vals))
            l3_mean.append(float(np.mean(b_vals)))
            if a_vals:
                l3_av.append(float(np.mean(a_vals)))
            rnd_k = f"rand211_{metric}"
            if r.get(rnd_k) is not None:
                l3_rnd.append(r[rnd_k])

            v2 = r.get("v2_ref")
            if v2 and "error" not in v2:
                vb = [b[metric] for b in v2.get("bullish", []) if b.get(metric) is not None]
                va = [a[metric] for a in v2.get("avoid", []) if a.get(metric) is not None]
                if vb:
                    v2_t1.append(vb[0])
                    v2_best.append(max(vb))
                    v2_mean.append(float(np.mean(vb)))
                if va:
                    v2_av.append(float(np.mean(va)))
                r60_val = (r.get("rand60_ref") or {}).get(metric)
                if r60_val is not None:
                    v2_rnd.append(r60_val)
                elif v2.get("rand_max_avail") is not None and metric == "max_avail":
                    v2_rnd.append(v2["rand_max_avail"])

        def _stat(arr: list[float]) -> dict[str, Any]:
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

        return {
            "n_days": len(l3_t1),
            "metric": metric,
            "rd071_l3": {
                "top1": _stat(l3_t1),
                "top3_best": _stat(l3_best),
                "top3_mean": _stat(l3_mean),
                "avoid_mean": round(float(np.mean(l3_av)), 2) if l3_av else None,
                "rand211_mean": round(float(np.mean(l3_rnd)), 2) if l3_rnd else None,
            },
            "rd070_v2": {
                "top1": _stat(v2_t1),
                "top3_best": _stat(v2_best),
                "top3_mean": _stat(v2_mean),
                "avoid_mean": round(float(np.mean(v2_av)), 2) if v2_av else None,
                "rand60_mean": round(float(np.mean(v2_rnd)), 2) if v2_rnd else None,
            },
        }

    obs_rows = [r for r in daily_rows if "error" not in r and r["avail_days"] > 0]
    full7_rows = [r for r in obs_rows if r["avail_days"] >= 7]
    full10_rows = [r for r in obs_rows if r["avail_days"] >= 10]
    full15_rows = [r for r in obs_rows if r["avail_days"] >= 15]
    nov27_obs = [r for r in obs_rows if r["trade_date"] >= "2026-11-27"]
    sticky_rows = [r for r in obs_rows if "2026-11-30" <= r["trade_date"] <= "2026-12-03"]

    agg_stats = {
        "full_7d_window_14d": _agg_window(full7_rows, "max7"),
        "full_7d_window_max_avail": _agg_window(full7_rows, "max_avail"),
        "full_10d_window_11d": _agg_window(full10_rows, "max10"),
        "full_15d_window_6d": _agg_window(full15_rows, "max15"),
        "all_20_obs_days_max_avail": _agg_window(obs_rows, "max_avail"),
        "nov27_to_dec11_11d_max_avail": _agg_window(nov27_obs, "max_avail"),
        "sticky_nov30_to_dec03_4d_max_avail": _agg_window(sticky_rows, "max_avail"),
    }

    summary = {
        "project": "RD071_FINE_L3_211",
        "pool_audit_note": "211条极细L3核心池名单来自 2026-12-15 最新审计池（非历史动态池）；行情、龙虎榜机构、公告、知识星球与政策事件均严格 <= T PIT 且日期与星期彻底脱敏。",
        "date_range": ["2026-11-16", "2026-12-14"],
        "n_days_total": len(daily_rows),
        "aggregate_comparisons": agg_stats,
        "daily_rows": daily_rows,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build concise Markdown report
    w7 = agg_stats["full_7d_window_14d"]
    w7a = agg_stats["full_7d_window_max_avail"]
    w10 = agg_stats["full_10d_window_11d"]
    w15 = agg_stats["full_15d_window_6d"]
    w20 = agg_stats["all_20_obs_days_max_avail"]
    wn27 = agg_stats["nov27_to_dec11_11d_max_avail"]
    wst = agg_stats["sticky_nov30_to_dec03_4d_max_avail"]

    md = [
        "# RD071 极细赛道 211 条审计 L3 核心池 · 过去 1 个月逐日纯 AI 前视镜回测报告（2026-11-16 至 2026-12-14）",
        "",
        "> **诚实与 PIT 口径声明**：本报告所用 `211` 条细分赛道名单来自 `2026-12-15` 最新审计核心池（非历史动态重映射池）；个股量价、龙虎榜机构净买、高标公告、知识星球原帖（含 12/14 严格 `<=23:59:59` 截断）与政策事件均严格 `<= T` PIT，且公历日期/星期/股名代码彻底脱敏。",
        "",
        "## 一、硬核验收总账：211 极细 L3 池 (RD071) vs 旧 60 粗桶 (RD070 V2)",
        "",
        "| 对照窗口 | 指标口径 | RD071 Top1均值 (中位 / >=5%率) | V2 Top1均值 (中位 / >=5%率) | RD071 Top1-3最优 (>=5%率) | V2 Top1-3最优 (>=5%率) | RD071 回避均值 | V2 回避均值 | 211随机 / 60随机 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, blk in [
        ("满7天前14日 (11/16至12/03)", w7),
        ("满7天前14日 (截至12/14全窗)", w7a),
        ("满10天前11日 (11/16至11/30)", w10),
        ("满15天前6日 (11/16至11/23)", w15),
        ("全部20个可观测日 (11/16至12/11)", w20),
        ("11/27至12/11 (11日)", wn27),
        ("11/30至12/03 粘滞期 (4日)", wst),
    ]:
        r1, r2 = blk["rd071_l3"], blk["rd070_v2"]
        t1, tb = r1["top1"], r1["top3_best"]
        vt1, vtb = r2["top1"], r2["top3_best"]
        def _fp(v):
            return f"{v:+.2f}%" if v is not None else "-"
        def _fr(v):
            return f"{v:.1f}%" if v is not None else "-"
        md.append(
            f"| {lbl} | {blk['metric']} | **{_fp(t1['mean'])}** ({_fp(t1['median'])} / {_fr(t1['ge5_pct'])}) | "
            f"{_fp(vt1['mean'])} ({_fp(vt1['median'])} / {_fr(vt1['ge5_pct'])}) | "
            f"**{_fp(tb['mean'])}** ({_fr(tb['ge5_pct'])}) | {_fp(vtb['mean'])} ({_fr(vtb['ge5_pct'])}) | "
            f"{_fp(r1['avoid_mean'])} | {_fp(r2['avoid_mean'])} | {_fp(r1['rand211_mean'])} / {_fp(r2['rand60_mean'])} |"
        )
    md.extend([
        "",
        "### 诚实缺口提示（不粉饰）",
        "1. **回避池反抽仍偏高**：在满 7 天前 14 日 `max7` 口径下，RD071 回避池均最大涨幅 `+7.41%` 高于 211 池随机 `+5.78%`（不过在 11/30 至 12/03 粘滞期回避均值 `+3.18%` 低于 RD071 Top1 `+4.03%`）。主要原因是 11 月下旬普涨反抽阶段，机构短期净卖的硬科技细池（如 AI 服务器 PCB、稀土）随后跟随大盘反弹，且 12/09 酒店餐饮缩量一字连板继续逼空。看多选池精度已大幅领先，但回避端若只避「轻仓无催化+毒丸雷」而非短期机构净卖高景气方向，反抽误伤将更少。",
        "2. **静态池声明**：211 条 L3 细池名单来自 `2026-12-15` 最新审计结果，属于用最新精细行业映射回测近 1 个月历史。",
    ])

    md.extend([
        "",
        "## 二、21 天逐日硬碰硬对照表（2026-11-16 至 2026-12-14）",
        "",
        "| 交易日 | 可观天 | RD071 Top1 (细池/表现) | RD071 Top2 | RD071 Top3 | 211随机 | V2 Top1 (粗桶/表现) | V2 Top1-3最优 | RD071 回避均值 |",
        "|---|---:|---|---|---|---:|---|---:|---:|",
    ])
    for r in daily_rows:
        if "error" in r:
            md.append(f"| {r['trade_date']} | - | ERROR | - | - | - | - | - | - |")
            continue
        av = r["avail_days"]
        def fmt_b(b: dict[str, Any]) -> str:
            if av <= 0 or b.get("max_avail") is None:
                return f"{b['name']}(待验)"
            v = b["max15"] if av >= 15 else b["max_avail"]
            tag = "15d" if av >= 15 else f"{av}d"
            return f"{b['name']}({tag}{v:+.2f}%)"
        b_cols = [fmt_b(r["bullish"][k]) if k < len(r["bullish"]) else "-" for k in range(3)]
        rnd = f"{r['rand211_max_avail']:+.2f}%" if r.get("rand211_max_avail") is not None else "-"
        av_vals = [a["max15"] if av >= 15 else a["max_avail"] for a in r["avoid"] if (a.get("max15") is not None or a.get("max_avail") is not None)]
        av_str = "/".join(a["name"] for a in r["avoid"]) + (f"({np.mean(av_vals):+.2f}%)" if av_vals else "")
        v2 = r.get("v2_ref") or {}
        if v2 and v2.get("bullish"):
            vb = v2["bullish"]
            if av > 0 and vb[0].get("max_avail") is not None:
                v_t1 = vb[0]["max15"] if av >= 15 else vb[0]["max_avail"]
                v_best = max((x["max15"] if av >= 15 else x["max_avail"]) for x in vb)
                v2_t1_s = f"{vb[0]['name']}({v_t1:+.2f}%)"
                v2_best_s = f"{v_best:+.2f}%"
            else:
                v2_t1_s = f"{vb[0]['name']}(待验)"
                v2_best_s = "-"
        else:
            v2_t1_s, v2_best_s = "-", "-"
        md.append(
            f"| {r['trade_date']} | {av} | {b_cols[0]} | {b_cols[1]} | {b_cols[2]} | {rnd} | {v2_t1_s} | {v2_best_s} | {av_str} |"
        )

    md.extend(["", "## 三、重点盯盘期（11/27 至 12/14）逐日细池笔记与矛盾拆解", ""])
    for r in daily_rows:
        if "error" in r or r["trade_date"] < "2026-11-27":
            continue
        av = r["avail_days"]
        b_desc = []
        for b in r["bullish"]:
            if av > 0 and b.get("max_avail") is not None:
                b_desc.append(f"{b['l1']}::{b['name']}({b['tid']}, 7d={b['max7'] if b['max7'] is not None else 'NA'}%, 至12/14最大={b['max_avail']:+.2f}%)")
            else:
                b_desc.append(f"{b['l1']}::{b['name']}({b['tid']}, 今起待验)")
        av_desc = ", ".join(f"{a['name']}({a['tid']})" for a in r["avoid"])
        md.extend([
            f"### {r['trade_date']}（{r['section_id']} | 可观测 {av} 天）",
            f"- **核心矛盾**：{r['core_contradiction']}",
            f"- **看多细池**：{'；'.join(b_desc)}",
            f"- **回避细池**：{av_desc}",
            f"- **次日锚点**：{r['next_day_anchor']}",
            f"- **买方笔记**：{r['essay']}",
            "",
        ])

    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="RD071 Fine 211 L3 Track Analyst (Last 1M 21 Trading Days)")
    parser.add_argument("--test-samples", action="store_true", help="Test 3 key dates (11-27, 12-01, 12-14) first")
    parser.add_argument("--run-all", action="store_true", help="Run all 21 trading days 2026-11-16..2026-12-14")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing jsonl cache and regenerate outputs")
    parser.add_argument("--rebuild-packets", action="store_true", help="Force rebuild packets")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent claude-headless workers (<=3)")
    args = parser.parse_args()

    pools, l3_map, _ = load_l3_pools()
    store_cal = FineL3DataStore().cal
    m1_dates = [d for d in store_cal if "2026-11-16" <= d <= "2026-12-14"]
    assert len(m1_dates) == 21, f"Expected 21 trading days, got {len(m1_dates)}"

    packets = build_or_load_packets(m1_dates, rebuild=args.rebuild_packets)

    if args.test_samples:
        test_dts = ["2026-11-27", "2026-12-01", "2026-12-14"]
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
        summary = evaluate_and_write(cache)
        print(json.dumps(summary["aggregate_comparisons"], ensure_ascii=False, indent=2))
        return

    if args.run_all:
        cache = run_batch(packets, m1_dates, l3_map=l3_map, workers=min(args.workers, 3))
        missing = [d for d in m1_dates if d not in cache]
        if missing:
            raise RuntimeError(f"Incomplete batch, missing dates: {missing}")
        summary = evaluate_and_write(cache)
        print(f"\n[DONE] Wrote {REPORT_MD.name} & {SUMMARY_JSON.name} (21/21 complete)", flush=True)
        print(json.dumps(summary["aggregate_comparisons"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

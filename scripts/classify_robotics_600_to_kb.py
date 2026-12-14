#!/opt/homebrew/bin/python3.13
"""Stage 2: Classify full robotics concept universe into A/B/C/D orthodoxy & fine sub-links via Gemini 4 Hydrogen."""
from __future__ import annotations
import json, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from google import genai
from google.genai import types

REPO = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = REPO / "sim-portfolio/data"
EV_PATH = DATA / "robotics_600_evidence_20261213.json"
CACHE_PATH = DATA / "robotics_600_classified_cache.json"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "sim-portfolio/scripts"))
from infra.google_ai.client_util import ensure_proxy, load_gemini_api_key
import stock_subsector_kb_ops as kb_ops

PROMPT_HEAD = """你是买方股票研究员，严格按以下真实证据（东财F10主营构成、核心题材、互动易、知识星球主线标签、近5月涨跌成交）为每只A股做「机器人正统度与细分子板块」精准定性。严禁编造证据里没有的客户或订单！

正统度4档（orthodoxy_tier，严格按Buwen标准）：
- A_正统机器人：市场交易它主要就是炒机器人，包括大白马核心（宇树/三花/拓普/绿的/北特/五洲/恒立/奥比/柯力等）和真切入且市场真按机器人炒的小票（如海天瑞声、光洋、宁波东力、金沃、新坐标、福莱新材、安培龙、凡拓数创、华翔603112、华新精科等）。
- B_半正统跨界：确实入了行（有机器人子公司/送样/合资/明确部件），但市场常跟汽零、果链、国改、工控或消费电子混着炒（如富奥股份、福立旺、科森科技、兆丰股份、爱柯迪、大业股份）。
- C_别的主线大票：市场炒它绝对不是炒机器人，自己有更大的主线（如中际旭创炒光模块CPO、比亚迪/宁德时代炒车与电池、寒武纪/海光/中芯炒算力芯片、工业富联炒AI服务器）。
- D_纯蹭概念：主业跟机器人风马牛不相及、市场也不按机器人炒的纯蹭股（如九阳股份本质做豆浆机小家电）。

sub_link_l2 只能从以下标准细分选一个：
丝杠本体 | 丝杠毛坯与设备 | 谐波减速器 | 行星与RV减速器 | 减速器轴承与齿轮 | 无框与空心杯电机 | 电机铁芯与驱控 | 灵巧手与腱绳 | 电子皮肤与力传感 | 3D视觉与IMU | 轻量化PEEK与压铸壳体 | 整机本体与总装代工 | 3D仿真与训练数据 | 工业机器人与系统集成 | 无实质机器人业务

输出严格为JSON数组，每项含字段：
code6, orthodoxy_tier, real_market_narrative(15至30字大白话说清市场真炒它啥), sub_link_l2, exact_part_work(20至50字大白话具体干啥，无证据写"公开资料未披露具体机器人部件"), revenue_stage(批量放量/小批量交付/送样验证/零收入或未披露)。只输出JSON数组，不要任何Markdown或解释。

待分类标的证据：
"""

def classify_batch(client: genai.Client, batch: list[dict], idx: int) -> list[dict]:
    slim = [{
        "code6": r["code6"], "name": r["name"], "sw2": r["sw2"], "mcap_yi": r["mcap_yi"],
        "boards": r["em_boards"], "zsxq_main": f"{r['zsxq_primary']}({int(r['zsxq_share']*100)}%,n={r['zsxq_cnt']})" if r["zsxq_primary"] else "",
        "px": f"5m={r['px']['ret_5m']}%,1m={r['px']['ret_1m']}%,dec={r['px']['ret_dec']}%,amt1m={r['px']['avg_amt_1m']}亿,zt5m={r['px']['zt_5m']}",
        "rev": r["f10_rev"][:3], "concept": r["f10_rob_concepts"][:2], "ir": r["ir_qa"][:1],
    } for r in batch]
    payload = PROMPT_HEAD + json.dumps(slim, ensure_ascii=False)
    for attempt in range(4):
        try:
            resp = client.models.generate_content(
                model="gemini-4-hydrogen", contents=payload,
                config=types.GenerateContentConfig(temperature=0.1, response_mime_type="application/json"),
            )
            txt = (resp.text or "").strip()
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
            arr = json.loads(txt)
            if isinstance(arr, list):
                return arr
        except Exception as e:
            wait = 3 * (attempt + 1)
            print(f"  [batch {idx} retry {attempt+1}] {type(e).__name__}: {str(e)[:90]} -> sleep {wait}s", flush=True)
            time.sleep(wait)
    return []

def main() -> None:
    ev = json.loads(EV_PATH.read_text(encoding="utf-8"))["rows"]
    # Priority sort: active & humanoid/executor/reducer/ZSXQ first
    def _prio(r):
        core_b = any(b in ("人形机器人", "机器人执行器", "减速器", "重点对照") for b in r["em_boards"])
        return (0 if (core_b or r["zsxq_primary"] == "人形机器人与减速器") else 1, 0 if r["is_active"] else 1, -r["px"]["avg_amt_1m"])
    ev.sort(key=_prio)
    cache: dict[str, dict] = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    todo = [r for r in ev if r["code6"] not in cache]
    print(f"[Classify] total={len(ev)} cached={len(cache)} todo={len(todo)}", flush=True)

    ensure_proxy()
    client = genai.Client(api_key=load_gemini_api_key())
    bsz = 25
    batches = [todo[i : i + bsz] for i in range(0, len(todo), bsz)]
    done_n = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(classify_batch, client, b, i): i for i, b in enumerate(batches)}
        for f in as_completed(futs):
            arr = f.result()
            for item in arr:
                c6 = str(item.get("code6", ""))[:6].zfill(6)
                if c6.isdigit():
                    cache[c6] = item
            done_n += 1
            if done_n % 5 == 0 or done_n == len(batches):
                CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"  progress: {done_n}/{len(batches)} batches | total_classified={len(cache)}", flush=True)

    # Atomic single-pass bulk merge into stock_subsector_kb.json (protect existing 41 deep-verified notes!)
    import fcntl
    with open(kb_ops.LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        kb = kb_ops.load_kb()
        existing_deep = {k for k, v in kb["stocks"].items() if v.get("revenue_note") or v.get("customers")}
        ev_lu = {r["code6"]: r for r in ev}
        counts: dict[str, int] = {}
        now_s = kb_ops._now_str()
        for c6, item in cache.items():
            r = ev_lu.get(c6, {})
            tier = str(item.get("orthodoxy_tier", "D_纯蹭概念"))
            counts[tier] = counts.get(tier, 0) + 1
            prev = kb["stocks"].get(c6, {})
            rec = {
                **prev,
                "code6": c6, "name": r.get("name", prev.get("name", c6)), "theme_l1": "人形机器人",
                "orthodoxy_tier": tier,
                "real_market_narrative": str(item.get("real_market_narrative", "")),
                "sub_link_l2": prev.get("sub_link_l2") if c6 in existing_deep else str(item.get("sub_link_l2", "")),
                "sub_link_std": str(item.get("sub_link_l2", "")),
                "sw2": r.get("sw2", ""), "mcap_yi": r.get("mcap_yi", 0.0),
                "px_5m": r.get("px", {}).get("ret_5m", 0.0),
                "px_1m": r.get("px", {}).get("ret_1m", 0.0),
                "px_dec": r.get("px", {}).get("ret_dec", 0.0),
                "avg_amt_1m": r.get("px", {}).get("avg_amt_1m", 0.0),
                "is_active": bool(r.get("is_active", False)),
                "zsxq_primary": r.get("zsxq_primary", ""),
                "em_boards": r.get("em_boards", []),
                "updated_at": now_s,
            }
            if c6 not in existing_deep:
                rec["exact_part_work"] = str(item.get("exact_part_work", ""))
                rec["revenue_stage"] = str(item.get("revenue_stage", "零收入或未披露"))
                rec["main_business"] = " | ".join(r.get("f10_rev", [])[:2])
            kb["stocks"][c6] = rec
        kb_ops._atomic_save(kb)
        fcntl.flock(lf, fcntl.LOCK_UN)
    print(f"[MERGED TO KB] total_stocks={len(kb['stocks'])} | deep_protected={len(existing_deep)} | tier_dist={counts}", flush=True)

if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
"""Taoguba KOL live text parser: tier-aware section extraction, V3 cleaner, +-200 char raw_snippet."""
import datetime as dt, re
from pathlib import Path
import pandas as pd

STOP_NAMES = {"新希望", "大智慧", "同花顺", "东方财富", "中国人寿", "中国平安", "中字头", "机器人", "好想你", "实达集团"}
TAIL_CUT_RE = re.compile(r"(感谢.*?@|本次统计：共|【金龙军团】|万分感谢金粉|感谢本周帮忙|老规矩\s*需要各位兄弟们|@[^\s@]{1,15}@[^\s@]{1,15}@)")
TEACH_TITLE_RE = re.compile(r"(从小白到游资|悟道|保命手册|战法|第\d+课|进阶篇|基础篇|月度总结|冰点结束总结|学盘眼)")
FWD_HDR_RE = re.compile(r"(明日观察|明日重点观察|明日计划|早盘操作计划|明日预案|明日思路|明日看点|重点关注|核心标的|机会看|方向看|备选|早盘思路)")
PANG_PLAN_RE = re.compile(r"(明日重点观察|明日观察|明日计划|明日操作计划|早盘操作计划|明日思路|明日关注)")
PANG_STOP_RE = re.compile(r"(早盘计划回顾|体系说明|锚定表现|月度总结|历史回顾|学贴|直播回放|授人以鱼)")
EXCLUDE_RE = re.compile(
    r"(卖出|卖了|止盈|止损|清仓|减仓|出局|走了|撤退|兑现|获利了结|已经出|全出|不格局|按掉|跑了|先走|取关|"
    r"别买|别追|别碰|不要买|不要碰|回避|避开|放弃|淘汰|不看|不建议|不参与|被ST|要被ST|退市|减持|立案|核按钮|坑人|"
    r"太弱|不够强|不及预期|差点意思|拉跨|补跌|杂毛|炮灰|套人|见顶|派发|出货|跌停|按死|砸盘|炸板被砸|"
    r"承压调整|都在调整|全线调整|整体走弱|分歧走弱|买错了|挨套|上一个周期|上个周期|上一轮|"
    r"已经达成|达成.{0,8}板|完成.{0,8}板|赚了|斩获|错过|踏空|卖飞|遗憾|历史|昨天卖|上周卖|反面教材|加速失败)"
)
BULL_RE = re.compile(
    r"(明日观察|明日重点观察|明天看|明日看|重点关注|重点看|关注|观察池|低吸|D\s*吸|打板|接力|反包|博弈|看好|主攻|"
    r"加仓|进场|建仓|上车|持有|持股|锁仓|拿先手|格局|继续看|看修复|看晋级|看回流|机会|标的|补涨|节点|首选|核心|预案|早盘|思路|备选)"
)
SOLD_BLOCK_RE = re.compile(r"(操作回顾|清仓止盈|清仓止损|已清仓|已经清仓|全部清仓|清仓离场|止盈离场|止损离场)")
BLOCK_SPLIT_RE = re.compile(r"(?=(?:(?:\d+|一|二|三|四|五|六|七|八|九|十)[\.、]\s*|后市研判|明日策略|明日观察|明日重点观察|明日计划|明日预案|早盘思路))")


def build_matcher() -> tuple[re.Pattern, dict[str, str], dict[str, str]]:
    tm = pd.read_parquet("sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "name"])
    nmap, c2n = {}, {}
    for c6, nm in zip(tm["code6"], tm["name"]):
        raw_nm = str(nm).strip()
        s = re.sub(r"^(\*?ST|S\*ST|N|C|U|W|XD|XR|DR)+", "", raw_nm).replace(" ", "")
        c = str(c6).strip().zfill(6)
        c2n[c] = raw_nm
        if len(s) >= 3 and s not in STOP_NAMES and not c.startswith(("4", "8", "9")):
            nmap[s] = c
    names = sorted(nmap.keys(), key=len, reverse=True)
    return re.compile("|".join(re.escape(x) for x in names)), nmap, c2n


def next_buy_date(pub_dt: str) -> str:
    d = dt.date.fromisoformat(pub_dt[:10])
    hm = pub_dt[11:16] if len(pub_dt) >= 16 else "18:00"
    if hm < "09:20" and d.weekday() < 5:
        return d.isoformat()
    d += dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d.isoformat()


def _extract_pang_segment(body: str) -> tuple[str, bool]:
    """For 风一样的胖刺猬: strictly isolate forward plan/observation section, drop recap/teaching."""
    m = PANG_PLAN_RE.search(body)
    if not m:
        return "", False
    seg = body[m.start():]
    stop = PANG_STOP_RE.search(seg, 12)
    if stop:
        seg = seg[:stop.start()]
    return seg.strip(), bool(seg.strip())


def parse_post_signals(post: dict, pat: re.Pattern, nmap: dict[str, str], c2n: dict[str, str]) -> list[dict]:
    uid, kol, tier = str(post["uid"]), post["kol"], post["tier"]
    title, btxt, pub_dt = post["title"], post.get("btxt", ""), post["pub_dt"]
    m_cut = TAIL_CUT_RE.search(btxt)
    body = btxt[:m_cut.start()].strip() if m_cut else btxt.strip()
    if len(body) < 40:
        return []
    is_teach = bool(TEACH_TITLE_RE.search(title))
    hm = pub_dt[11:16] if len(pub_dt) >= 16 else "18:00"
    is_pre = hm < "09:20"
    if uid == "11520081":  # 风一样的胖刺猬: strict plan-only extraction
        if is_teach:
            return []
        seg, has_plan = _extract_pang_segment(body)
        if not has_plan:
            return []
        work_txt, post_type, is_plan = seg, ("premarket" if is_pre else "tomorrow_plan"), True
    elif uid == "1752875" and is_teach:  # 偶特慢慢: skip pure teaching/brag courses
        return []
    elif uid == "7826561" and "明日观察" in body:  # 玫瑰抓龙头: prioritize explicit 明日观察 list
        idx = body.rfind("明日观察")
        work_txt, post_type, is_plan = body[idx:], "tomorrow_plan", True
    else:
        work_txt = body
        is_plan = bool(FWD_HDR_RE.search(title) or FWD_HDR_RE.search(body[int(len(body)*0.3):]))
        post_type = "teaching_or_recap" if is_teach else ("premarket" if is_pre else ("tomorrow_plan" if is_plan else "daily_recap"))

    ocr_txt = str(post.get("ocr_text") or "").strip()
    cm_parts = []
    for c in (post.get("author_comments") or []):
        ct = str(c.get("text") or "").strip()
        co = str(c.get("ocr_text") or "").strip()
        if ct or co:
            cm_parts.append(f"【楼主跟帖 {c.get('pub_dt','')}】{ct} {co}".strip())
    extra_fwd = "\n".join([x for x in ([f"【主帖附图OCR】{ocr_txt}"] if ocr_txt else []) + cm_parts if x])
    sold_codes: set[str] = set()
    kept_blocks: list[str] = []
    for blk in BLOCK_SPLIT_RE.split(work_txt):
        if SOLD_BLOCK_RE.search(blk):
            for nm in pat.findall(blk):
                sold_codes.add(nmap[nm])
            continue
        kept_blocks.append(blk)
    clean_work = "".join(kept_blocks)
    if extra_fwd:
        clean_work = f"{clean_work}\n{extra_fwd}"
    if len(set(pat.findall(clean_work))) > 30:
        return []
    sents = re.split(r"[。！？!\n；;]", clean_work)
    fwd_start = 0 if is_plan and uid in ("11520081", "7826561") else int(len(sents) * 0.55)
    for i, s in enumerate(sents):
        if (i >= len(sents) * 0.30 and FWD_HDR_RE.search(s)) or "【楼主跟帖" in s:
            fwd_start = min(fwd_start, i) if "【楼主跟帖" in s else i
    picks = {}
    for i, s in enumerate(sents):
        hits = pat.findall(s)
        if not hits:
            continue
        prev_s = sents[i - 1] if i > 0 else ""
        is_excl = bool(EXCLUDE_RE.search(s)) or bool(SOLD_BLOCK_RE.search(s)) or (bool(EXCLUDE_RE.search(prev_s)) and not BULL_RE.search(s) and len(s) < 45)
        is_bull = bool(BULL_RE.search(s)) or (i >= fwd_start) or (bool(BULL_RE.search(prev_s)) and len(s) < 90)
        if is_excl or not is_bull:
            continue
        in_strict_fwd = (i >= fwd_start) and (bool(FWD_HDR_RE.search(s)) or "【楼主跟帖" in s)
        for nm in hits:
            c6 = nmap[nm]
            if c6 in sold_codes and not in_strict_fwd:
                continue
            if c6 not in picks:
                s_pos = clean_work.find(s[:30]) if len(s) >= 8 else -1
                pos = clean_work.find(nm, max(0, s_pos)) if s_pos >= 0 else clean_work.find(nm)
                snip = clean_work[max(0, pos - 200):pos + 200].replace("\n", " ").strip() if pos >= 0 else s[:400]
                picks[c6] = {"cnt": 0, "snip": snip}
            picks[c6]["cnt"] += 1
    buy_d = next_buy_date(pub_dt)
    top = sorted(picks.items(), key=lambda kv: -kv[1]["cnt"])[:5]
    return [{
        "buy_d": buy_d, "pub_dt": pub_dt, "kol": kol, "uid": uid, "pid": str(post["pid"]),
        "title": title[:80], "c6": c6, "stock_name": c2n.get(c6, c6), "tier": tier,
        "post_type": post_type, "is_tomorrow_plan": bool(is_plan), "raw_snippet": info["snip"],
    } for c6, info in top]

#!/opt/homebrew/bin/python3.13
"""V3 Cleaned Forward-Call Parser: strips sell/stop/warning/ST/past-brag false positives & caches full OP text."""
import concurrent.futures as cf, json, re, time, urllib.request
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup

OUT_DIR = Path("sim-portfolio/backtests_astock/taoguba_kol_backtest_20261209")
POSTS_IN = OUT_DIR / "tgb_kol_posts_202608_12.json"
CACHE_FP = OUT_DIR / "tgb_kol_fulltext_cache.json"
OUT_V3 = OUT_DIR / "tgb_kol_posts_clean_v3.json"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

STOP_NAMES = {"新希望", "大智慧", "同花顺", "东方财富", "中国人寿", "中国平安", "中字头", "机器人", "好想你", "实达集团"}
FWD_HDR_RE = re.compile(r"(明日|明天|次日|周[一二三四五]|下周|计划|策略|预案|重点关注|核心标的|机会看|方向看|看点|盯盘|备选|关注标的|核心关注|明日观察|早盘思路)")
# Hard-exclude negative / exit / warning / past-brag contexts in the local sentence around the ticker
EXCLUDE_RE = re.compile(
    r"(卖出|卖了|止盈|止损|清仓|减仓|出局|走了|撤退|兑现|落袋|获利了结|已经出|全出|不格局|按掉|跑了|先走|取关|"
    r"别买|别追|别碰|不要买|不要碰|回避|避开|放弃|淘汰|不看|不建议|不参与|被ST|要被ST|退市|减持|立案|核按钮|坑人|"
    r"太弱|不够强|不及预期|差点意思|拉跨|补跌|杂毛|炮灰|套人|见顶|派发|出货|跌停|按死|砸盘|炸板被砸|"
    r"已经达成|达成.{0,8}板|完成.{0,8}板|赚了|斩获|错过|踏空|卖飞|遗憾|历史|昨天卖|上周卖|反面教材)"
)
BULL_RE = re.compile(
    r"(明日观察|明天看|明日看|重点关注|重点看|关注|观察池|低吸|打板|接力|反包|博弈|看好|主攻|加仓|进场|建仓|上车|"
    r"持有|持股|锁仓|拿先手|格局|继续看|看修复|看晋级|看回流|机会|标的|补涨|节点|首选|核心|预案|早盘|思路|备选|重仓)"
)


def build_matcher():
    tm = pd.read_parquet("sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "name"])
    nmap = {}
    for c6, nm in zip(tm["code6"], tm["name"]):
        s = re.sub(r"^(\*?ST|S\*ST|N|C|U|W|XD|XR|DR)+", "", str(nm).strip()).replace(" ", "")
        c = str(c6).strip().zfill(6)
        if len(s) >= 3 and s not in STOP_NAMES and not c.startswith(("4", "8", "9")):
            nmap[s] = c
    names = sorted(nmap.keys(), key=len, reverse=True)
    return re.compile("|".join(re.escape(x) for x in names)), nmap


def fetch_all_fulltext(posts: list[dict]) -> list[dict]:
    if CACHE_FP.exists():
        return json.loads(CACHE_FP.read_text(encoding="utf-8"))
    hdrs = {"User-Agent": UA, "Referer": "https://www.tgb.cn/"}
    def grab(p):
        raw = ""
        for att in range(3):
            try:
                raw = urllib.request.urlopen(urllib.request.Request(f"https://www.tgb.cn/a/{p['pid']}", headers=hdrs), timeout=10).read().decode("utf-8", "ignore")
                break
            except Exception:
                time.sleep(0.35 * (att + 1))
        m_dt = re.search(r"(202\d-\d{2}-\d{2}\s+\d{2}:\d{2})", raw)
        sp = BeautifulSoup(raw, "html.parser")
        body = sp.find(id="first")
        btxt = re.sub(r"\s+", " ", body.get_text(" ", strip=True)) if body else ""
        return {**p, "pub_dt": m_dt.group(1) if m_dt else f"{p['pub_date']} 18:00", "btxt": btxt}
    res = []
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        for i, r in enumerate(ex.map(grab, posts), 1):
            res.append(r)
            if i % 250 == 0:
                print(f"  cached {i}/{len(posts)}", flush=True)
    CACHE_FP.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


def extract_clean_calls(item: dict, pat: re.Pattern, nmap: dict[str, str]) -> dict:
    btxt = item["btxt"]
    # Split into sentence-like chunks so sentiment stays strictly local to each stock mention
    sents = re.split(r"[。！？!\n；;]", btxt)
    n_s = max(1, len(sents))
    bull_fwd, bull_all, dropped = {}, {}, 0
    # Find start index of forward-looking section (last header in back 65%)
    fwd_start = int(n_s * 0.55)
    for idx, s in enumerate(sents):
        if idx >= n_s * 0.30 and FWD_HDR_RE.search(s):
            fwd_start = idx
    for idx, s in enumerate(sents):
        hits = pat.findall(s)
        if not hits:
            continue
        is_excl = bool(EXCLUDE_RE.search(s))
        is_bull = bool(BULL_RE.search(s)) or (idx >= fwd_start)
        # Check neighbor previous sentence for header context (e.g. "明日观察：" followed by stock list)
        prev_s = sents[idx - 1] if idx > 0 else ""
        if BULL_RE.search(prev_s) and len(s) < 90:
            is_bull = True
        if EXCLUDE_RE.search(prev_s) and not BULL_RE.search(s) and len(s) < 45:
            is_excl = True
        for nm in hits:
            c6 = nmap[nm]
            if is_excl:
                dropped += 1
                continue
            bull_all[c6] = bull_all.get(c6, 0) + 1
            if is_bull:
                bull_fwd[c6] = bull_fwd.get(c6, 0) + 1
    top_fwd = sorted(bull_fwd, key=lambda c: -bull_fwd[c])[:5]
    top_all = sorted(bull_all, key=lambda c: -bull_all[c])[:5]
    return {
        "uid": item["uid"], "kol": item["kol"], "pid": item["pid"], "title": item["title"][:60],
        "pub_date": item["pub_date"], "pub_dt": item["pub_dt"], "body_len": len(btxt),
        "n_raw": len(set(pat.findall(btxt))), "dropped_neg": dropped,
        "clean_fwd_codes": top_fwd, "clean_all_codes": top_all,
    }


if __name__ == "__main__":
    pat, nmap = build_matcher()
    raw_posts = json.loads(POSTS_IN.read_text(encoding="utf-8"))
    cached = fetch_all_fulltext(raw_posts)
    cleaned = [extract_clean_calls(it, pat, nmap) for it in cached]
    OUT_V3.write_text(json.dumps(cleaned, ensure_ascii=False), encoding="utf-8")
    tot_drop = sum(x["dropped_neg"] for x in cleaned)
    hit_fwd = sum(1 for x in cleaned if x["clean_fwd_codes"])
    print(f"V3 CLEANED {len(cleaned)} posts | fwd_hit={hit_fwd} | dropped_neg_mentions={tot_drop}", flush=True)

#!/opt/homebrew/bin/python3.13
"""Re-parse 1,073 Taoguba KOL posts using official 5,848 A-share name dictionary (OP body #first only, zero comment leakage)."""
import concurrent.futures as cf, json, re, time, urllib.request
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup

OUT_DIR = Path("sim-portfolio/backtests_astock/taoguba_kol_backtest_20261209")
POSTS_IN = OUT_DIR / "tgb_kol_posts_202608_12.json"
POSTS_OUT = OUT_DIR / "tgb_kol_posts_parsed_v2.json"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

# Common non-stock phrases that collide with 3-4 char A-share names
STOP_NAMES = {"新希望", "大智慧", "同花顺", "东方财富", "中国人寿", "中国平安", "中字头", "机器人", "好想你", "实达集团"}
FWD_HDR_RE = re.compile(r"(明日|明天|次日|周[一二三四五]|下周|计划|策略|预案|重点关注|核心标的|机会看|方向看|看点|盯盘|备选|关注标的|核心关注)")


def build_name_matcher() -> tuple[re.Pattern, dict[str, str]]:
    tm = pd.read_parquet("sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "name"])
    nmap = {}
    for c6, nm in zip(tm["code6"], tm["name"]):
        s = re.sub(r"^(\*?ST|S\*ST|N|C|U|W|XD|XR|DR)+", "", str(nm).strip()).replace(" ", "")
        c = str(c6).strip().zfill(6)
        if len(s) >= 3 and s not in STOP_NAMES and not c.startswith(("4", "8", "9")):
            nmap[s] = c
    # Sort longest first so longer names match before substrings
    names = sorted(nmap.keys(), key=len, reverse=True)
    pat = re.compile("|".join(re.escape(x) for x in names))
    return pat, nmap


def http_get(url: str) -> str:
    hdrs = {"User-Agent": UA, "Referer": "https://www.tgb.cn/"}
    for att in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=10).read().decode("utf-8", "ignore")
        except Exception:
            time.sleep(0.4 * (att + 1))
    return ""


def parse_one(p: dict, pat: re.Pattern, nmap: dict[str, str]) -> dict:
    raw = http_get(f"https://www.tgb.cn/a/{p['pid']}")
    m_dt = re.search(r"(202\d-\d{2}-\d{2}\s+\d{2}:\d{2})", raw)
    sp = BeautifulSoup(raw, "html.parser")
    body = sp.find(id="first")
    btxt = re.sub(r"\s+", " ", body.get_text(" ", strip=True)) if body else ""
    # Extract all exact stock names in OP main post (#first ONLY!)
    hits = pat.findall(btxt)
    counts, order = {}, []
    for nm in hits:
        c6 = nmap[nm]
        if c6 not in counts:
            order.append(c6)
        counts[c6] = counts.get(c6, 0) + 1
    # Title mentions
    title_codes = list(dict.fromkeys(nmap[nm] for nm in pat.findall(p.get("title", ""))))
    # Forward-looking section: slice from last forward-plan header in back 65% of post, else last 40%
    fwd_txt = btxt[int(len(btxt) * 0.60):]
    hdr_pos = [m.start() for m in FWD_HDR_RE.finditer(btxt) if m.start() >= len(btxt) * 0.35]
    if hdr_pos:
        fwd_txt = btxt[hdr_pos[-1]:]
    fwd_hits = pat.findall(fwd_txt)
    fwd_cnt, fwd_ord = {}, []
    for nm in fwd_hits:
        c6 = nmap[nm]
        if c6 not in fwd_cnt:
            fwd_ord.append(c6)
        fwd_cnt[c6] = fwd_cnt.get(c6, 0) + 1
    top_body = sorted(counts.keys(), key=lambda c: (-counts[c], order.index(c)))
    top_fwd = sorted(fwd_cnt.keys(), key=lambda c: (-fwd_cnt[c], fwd_ord.index(c)))
    return {
        "uid": p["uid"], "kol": p["kol"], "pid": p["pid"], "title": p["title"][:60],
        "pub_date": p["pub_date"], "pub_dt": m_dt.group(1) if m_dt else f"{p['pub_date']} 18:00",
        "body_len": len(btxt), "n_codes": len(order),
        "title_codes": title_codes[:5],
        "fwd_codes": top_fwd[:5],
        "top_body_codes": top_body[:5],
        "all_codes": order[:15],
    }


if __name__ == "__main__":
    pat, nmap = build_name_matcher()
    posts = json.loads(POSTS_IN.read_text(encoding="utf-8"))
    print(f"DICT={len(nmap)} names | REPARSING {len(posts)} POSTS...", flush=True)
    out = []
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(parse_one, p, pat, nmap) for p in posts]
        for i, f in enumerate(cf.as_completed(futs), 1):
            out.append(f.result())
            if i % 200 == 0:
                print(f"  done {i}/{len(posts)}", flush=True)
    POSTS_OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    hit_posts = sum(1 for x in out if x["n_codes"] > 0)
    print(f"SAVED {len(out)} posts ({hit_posts} with >=1 stock) -> {POSTS_OUT}", flush=True)

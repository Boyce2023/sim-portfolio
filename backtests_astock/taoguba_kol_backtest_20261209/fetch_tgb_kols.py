#!/opt/homebrew/bin/python3.13
"""Fetch top active Taoguba KOLs' 2026 historical daily posts & mentioned tickers (zero yfinance, bg CDP cookie only)."""
import concurrent.futures as cf, json, re, time, urllib.request
from pathlib import Path
from bs4 import BeautifulSoup

OUT_DIR = Path("sim-portfolio/backtests_astock/taoguba_kol_backtest_20261209")
OUT_DIR.mkdir(parents=True, exist_ok=True)
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def get_tgb_cookie() -> str:
    def cdp(path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:3456{path}", data=(body.encode() if isinstance(body, str) else body))
        if body is not None:
            req.add_header("Content-Type", "text/plain; charset=utf-8")
        return urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore")
    tid = json.loads(cdp("/new?url=https://www.tgb.cn/blog/15689711"))["targetId"]
    try:
        for _ in range(5):
            time.sleep(2.0)
            try:
                ck = json.loads(cdp(f"/eval?target={tid}", "document.cookie"))["value"]
                if ck and len(ck) > 100:
                    return ck
            except Exception:
                pass
        raise RuntimeError("Failed to read tgb cookie")
    finally:
        try:
            cdp(f"/close?target={tid}")
        except Exception:
            pass


def http_get(url: str, cookie: str = "") -> str:
    hdrs = {"User-Agent": UA, "Referer": "https://www.tgb.cn/"}
    if cookie:
        hdrs["Cookie"] = cookie
    for att in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=10).read().decode("utf-8", "ignore")
        except Exception:
            time.sleep(0.5 * (att + 1))
    return ""


def discover_kols(cookie: str) -> list[tuple[str, str]]:
    kols = {}
    for u in ["https://www.tgb.cn/jinghua/", "https://www.tgb.cn/dianzan/", "https://www.tgb.cn/bbs/1/1", "https://www.tgb.cn/bbs/1/2", "https://www.tgb.cn/bbs/1/3"]:
        raw = http_get(u, cookie)
        for uid, name in re.findall(r'href=["\'](?:/|https?://www\.tgb\.cn/)?blog/(\d+)["\'][^>]*>([^<]{1,20})<', raw):
            nm = name.strip()
            if nm and uid != "15689711":
                kols.setdefault(uid, [nm, 0])[1] += 1
    # Seed well-known daily callers we already observed
    seeds = {"8919260": "南山游龙", "11056656": "米开朗基瑞", "15145153": "杭城小七哥", "7732319": "牧成雪",
             "5894557": "延边刺客", "13186975": "主升龙头空空龙", "15034510": "板神看盘", "7105646": "朱雀路作手",
             "14910611": "千帆一渡", "7826561": "玫瑰抓龙头", "8423616": "短狙作手", "13641858": "赵大野",
             "13304361": "七板吃饭", "13899761": "冰点破局人ViTa", "11255090": "搞钱老兵", "1749914": "灯心人"}
    for u, nm in seeds.items():
        kols.setdefault(u, [nm, 2])[1] += 3
    ranked = sorted(kols.items(), key=lambda x: -x[1][1])[:36]
    return [(u, v[0]) for u, v in ranked]


def fetch_kol_posts(uid: str, name: str, cookie: str, min_date: str = "2026-08-01", max_posts: int = 45) -> list[dict]:
    raw = http_get(f"https://www.tgb.cn/user/blog/moreTopic?userID={uid}", cookie)
    sp = BeautifulSoup(raw, "html.parser")
    posts = []
    for a in sp.find_all("a", href=re.compile(r"/a/[A-Za-z0-9]+")):
        tr = a.find_parent("tr")
        if not tr: continue
        t = a.get_text(strip=True)
        tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        dt = next((x for x in reversed(tds) if re.match(r"202\d-\d{2}-\d{2}", x)), "")
        if dt and dt >= min_date and dt <= "2026-12-07":
            pid = re.search(r"/a/([A-Za-z0-9]+)", a["href"]).group(1)
            posts.append({"uid": uid, "kol": name, "pid": pid, "title": t, "pub_date": dt[:10]})
    return posts[:max_posts]


def parse_post_detail(post: dict, cookie: str) -> dict:
    raw = http_get(f"https://www.tgb.cn/a/{post['pid']}", cookie)
    m_dt = re.search(r"(202\d-\d{2}-\d{2}\s+\d{2}:\d{2})", raw)
    sp = BeautifulSoup(raw, "html.parser")
    body = sp.find(id="first")
    bstr = str(body) if body else ""
    btxt = re.sub(r"\s+", " ", body.get_text(" ", strip=True)) if body else ""
    # Extract exact linked A-share codes in body (preserving frequency & order)
    raw_codes = re.findall(r"/quotes/((?:sh|sz)\d{6})", bstr, re.I)
    counts = {}
    order = []
    for c in raw_codes:
        c6 = c[2:]
        if c6 not in counts:
            order.append(c6)
        counts[c6] = counts.get(c6, 0) + 1
    # Also detect explicitly tagged 看好股票 or title-mentioned codes via name map later
    kanhao = re.findall(r"看好股票[^<]{0,20}<a[^>]+/quotes/((?:sh|sz)\d{6})", raw, re.I)
    # Extract tickers mentioned in 明日/次日/计划/预案/关注/核心/机会/标的 tail section (last 45% of post)
    tail_html = bstr[int(len(bstr) * 0.50):]
    tail_codes = list(dict.fromkeys([c[2:] for c in re.findall(r"/quotes/((?:sh|sz)\d{6})", tail_html, re.I)]))
    post.update({
        "pub_dt": m_dt.group(1) if m_dt else f"{post['pub_date']} 18:00",
        "body_len": len(btxt),
        "n_codes": len(order),
        "codes_order": order[:20],
        "codes_counts": {k: counts[k] for k in order[:20]},
        "kanhao_codes": [c[2:] for c in kanhao],
        "tail_codes": tail_codes[:12],
        "title_snip": post["title"][:60],
    })
    return post


def fetch_all_kol_lists_via_cdp(kols: list[tuple[str, str]], min_date: str = "2026-08-01", max_posts: int = 45) -> list[dict]:
    """Use one bg CDP tab same-origin fetch() so Chrome automatically sends HttpOnly cookies."""
    def cdp(path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:3456{path}", data=(body.encode() if isinstance(body, str) else body))
        if body is not None:
            req.add_header("Content-Type", "text/plain; charset=utf-8")
        return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
    tid = json.loads(cdp("/new?url=https://www.tgb.cn/blog/15689711"))["targetId"]
    all_posts = []
    try:
        time.sleep(3.0)
        for uid, name in kols:
            js = f"""(async () => {{
                const r = await fetch('/user/blog/moreTopic?userID={uid}', {{credentials: 'include'}});
                return await r.text();
            }})()"""
            raw = json.loads(cdp(f"/eval?target={tid}", js)).get("value", "")
            sp = BeautifulSoup(raw, "html.parser")
            posts = []
            for a in sp.find_all("a", href=re.compile(r"/a/[A-Za-z0-9]+")):
                tr = a.find_parent("tr")
                if not tr: continue
                t = a.get_text(strip=True)
                tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                dt = next((x for x in reversed(tds) if re.match(r"202\d-\d{2}-\d{2}", x)), "")
                if dt and min_date <= dt <= "2026-12-07":
                    pid = re.search(r"/a/([A-Za-z0-9]+)", a["href"]).group(1)
                    posts.append({"uid": uid, "kol": name, "pid": pid, "title": t, "pub_date": dt[:10]})
            if len(posts) >= 12:
                all_posts.extend(posts[:max_posts])
                print(f"  KOL {name} ({uid}): {len(posts[:max_posts])} posts ({posts[min(len(posts),max_posts)-1]['pub_date']}..{posts[0]['pub_date']})", flush=True)
            time.sleep(0.25)
    finally:
        try: cdp(f"/close?target={tid}")
        except Exception: pass
    return all_posts


if __name__ == "__main__":
    kols = discover_kols("")
    print(f"DISCOVERED {len(kols)} KOLS", flush=True)
    all_posts = fetch_all_kol_lists_via_cdp(kols, min_date="2026-08-01", max_posts=42)
    print(f"TOTAL POSTS TO FETCH DETAIL: {len(all_posts)}", flush=True)
    done = []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(parse_post_detail, p, "") for p in all_posts]
        for i, f in enumerate(cf.as_completed(futs), 1):
            done.append(f.result())
            if i % 150 == 0:
                print(f"  parsed {i}/{len(all_posts)}", flush=True)
    out = OUT_DIR / "tgb_kol_posts_202608_12.json"
    out.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {len(done)} posts -> {out}", flush=True)

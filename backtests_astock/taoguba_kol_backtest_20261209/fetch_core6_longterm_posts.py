#!/opt/homebrew/bin/python3.13
"""Fetch FULL untruncated OP #first texts for Core 6 all-history posts via logged-in bg CDP batches (<=25s/tab)."""
import json, re, time, urllib.request
from pathlib import Path

OUT_DIR = Path("sim-portfolio/backtests_astock/taoguba_kol_backtest_20261209")
POSTS_FP = OUT_DIR / "tgb_core6_longterm_posts.json"
FULL_FP = OUT_DIR / "tgb_core6_longterm_fulltext.json"


def cdp(path: str, body: str | None = None) -> str:
    req = urllib.request.Request(f"http://127.0.0.1:3456{path}", data=(body.encode() if isinstance(body, str) else body))
    if body is not None:
        req.add_header("Content-Type", "text/plain; charset=utf-8")
    return urllib.request.urlopen(req, timeout=45).read().decode("utf-8", "ignore")


def fetch_batch_cdp(batch: list[dict]) -> list[dict]:
    tid = json.loads(cdp("/new?url=https://www.tgb.cn/blog/7826561"))["targetId"]
    try:
        time.sleep(1.5)
        pids_js = json.dumps([p["pid"] for p in batch])
        js = f"""(async () => {{
          const pids = {pids_js};
          const out = new Array(pids.length);
          let idx = 0;
          async function worker() {{
            while (idx < pids.length) {{
              const i = idx++;
              const pid = pids[i];
              let btxt = '', pub_dt = '';
              for (let att = 0; att < 2; att++) {{
                try {{
                  const h = await fetch('/a/' + pid, {{credentials:'include'}}).then(r => r.text());
                  const m = h.match(/20[12][0-9]-[0-9]{{2}}-[0-9]{{2}}\\s+[0-9]{{2}}:[0-9]{{2}}/);
                  if (m) pub_dt = m[0];
                  const doc = new DOMParser().parseFromString(h, 'text/html');
                  const el = doc.querySelector('#first') || doc.querySelector('.p_coten');
                  btxt = el ? el.innerText.replace(/\\s+/g, ' ').trim() : '';
                  if (btxt.length > 0) break;
                }} catch (e) {{}}
              }}
              out[i] = {{pid, pub_dt, btxt}};
            }}
          }}
          await Promise.all(Array.from({{length: 10}}, () => worker()));
          return JSON.stringify(out);
        }})()"""
        rows = json.loads(json.loads(cdp(f"/eval?target={tid}", js))["value"])
        rmap = {r["pid"]: r for r in rows}
        merged = []
        for p in batch:
            r = rmap.get(p["pid"], {})
            merged.append({**p, "pub_dt": r.get("pub_dt") or f"{p['pub_date']} 18:00", "btxt": r.get("btxt", "")})
        return merged
    finally:
        try:
            cdp(f"/close?target={tid}")
        except Exception:
            pass


def main() -> int:
    posts = json.loads(POSTS_FP.read_text(encoding="utf-8"))
    cached = {}
    for fp in [OUT_DIR / "tgb_kol_fulltext_cache.json", FULL_FP]:
        if fp.exists():
            for x in json.loads(fp.read_text(encoding="utf-8")):
                if x.get("pid") and len(x.get("btxt", "")) > 260:
                    cached[x["pid"]] = x
    todo = [p for p in posts if p["pid"] not in cached]
    print(f"Core6 posts={len(posts)} | valid_full_cached(>260c)={len(posts)-len(todo)} | cdp_to_fetch={len(todo)}", flush=True)
    bsz = 120
    for i in range(0, len(todo), bsz):
        chunk = todo[i:i + bsz]
        got = fetch_batch_cdp(chunk)
        for r in got:
            cached[r["pid"]] = r
        ok = sum(1 for r in got if len(r["btxt"]) > 260)
        print(f"  batch {i//bsz + 1}/{(len(todo)+bsz-1)//bsz}: got {len(got)} (full>260c={ok})", flush=True)
    full = [cached[p["pid"]] for p in posts if p["pid"] in cached]
    FULL_FP.write_text(json.dumps(full, ensure_ascii=False), encoding="utf-8")
    by_k = {}
    for x in full:
        by_k.setdefault(x["kol"], []).append(len(x["btxt"]))
    for k, lens in by_k.items():
        lens.sort()
        print(f"  {k}: n={len(lens)} med_len={lens[len(lens)//2]} gt260={sum(v>260 for v in lens)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

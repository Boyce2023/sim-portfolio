#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Stage-2 Neon Escalation for hard Taoguba posts (unmatched aliases, heavy OCR, stance conflicts)."""
from __future__ import annotations

import argparse, datetime as dt, hashlib, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tgb_alias_llm_resolver as rsv, backfill_tgb_v1_views as bf  # noqa: E402

NEON_VER = "v1.0_neon"


def build_wide_pit_ladder(as_of_date: str) -> str:
    base = rsv.build_pit_ladder_text(as_of_date)
    df = pq.read_table(
        rsv.SFC_PQ,
        columns=["date", "code6", "name", "streak", "is_zt", "ret", "turn_pct", "amt_yi"],
        filters=[("date", "==", as_of_date)],
    ).to_pandas()
    if df.empty:
        return base
    if rsv._THEME_DF is None or "name" not in rsv._THEME_DF.columns:
        rsv._name_to_c6_map()
    df = df.merge(rsv._THEME_DF[["code6", "primary_theme", "sw2", "sw3"]], on="code6", how="left")
    extra_amt = df[df["streak"] == 0].sort_values("amt_yi", ascending=False).head(35)
    extra_dn = df[df["ret"] <= -0.07].sort_values("amt_yi", ascending=False).head(25)
    sub = pd.concat([extra_amt, extra_dn], ignore_index=True).drop_duplicates("code6")
    lines = [base, "\n【扩展大成交/大跌热门股补充截面】"]
    for r in sub.itertuples(index=False):
        rt = float(r.ret) * 100 if pd.notna(r.ret) else 0.0
        tp = float(r.turn_pct) if pd.notna(r.turn_pct) else 0.0
        am = float(r.amt_yi) if pd.notna(r.amt_yi) else 0.0
        s2 = str(r.sw2) if pd.notna(r.sw2) else ""
        s3 = str(r.sw3) if pd.notna(r.sw3) else ""
        pt = str(r.primary_theme) if pd.notna(r.primary_theme) else ""
        lines.append(f"{r.code6}|{r.name}|ret={rt:+.1f}%|{tp:.1f}%|{am:.1f}亿|{s2}/{s3}|{pt}")
    return "\n".join(lines)


def escalate_one_neon(post: dict, now_str: str, timeout_sec: int = 90) -> bool:
    frags = rsv.build_atomic_fragments(post, now_str)
    if not frags:
        return False
    comb_sha = hashlib.sha1("|".join(f"{f['fragment_id']}:{f['content_sha1']}" for f in frags).encode()).hexdigest()[:16]
    cache = rsv._load_llm_cache()
    if f"{post['pid']}|{comb_sha}|{NEON_VER}" in cache:
        return False
    ldr_dt = rsv.prev_close_date(max(f["pub_dt"] for f in frags))
    prompt = rsv._build_prompt(post, frags, build_wide_pit_ladder(ldr_dt), ldr_dt)
    env = dict(os.environ, CLAUDE_HEADLESS_FORCE_OPUS="1")
    r = subprocess.run([str(rsv.HEADLESS_BIN), "--effort", "medium", "-t", str(timeout_sec)],
                       input=prompt, capture_output=True, text=True, env=env, timeout=timeout_sec + 15)
    m = re.search(r"\{[\s\S]*\}", (r.stdout or "").strip())
    if not m:
        return False
    parsed = json.loads(m.group(0))
    # Write under BOTH NEON_VER and PROMPT_VER so downstream upsert picks Neon result cleanly
    for ver in (NEON_VER, rsv.PROMPT_VER):
        rec = {"pid": str(post["pid"]), "content_sha1": comb_sha, "prompt_version": ver, "model_id": "gemini-4-neon-medium",
               "as_of_ladder_date": ldr_dt, "extracted_at": now_str, "result": parsed}
        with rsv.CACHE_JSONL.open("a", encoding="utf-8") as cf:
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-06-01")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-posts", type=int, default=120)
    args = ap.parse_args()
    t0 = time.time()
    sv = pd.read_parquet(rsv.VIEWS_PQ) if rsv.VIEWS_PQ.exists() else pd.DataFrame()
    mt = pd.read_parquet(rsv.MKT_PQ) if rsv.MKT_PQ.exists() else pd.DataFrame()
    hard_pids: set[str] = set()
    if not sv.empty:
        hard_pids.update(sv.loc[sv["code6"] == "unmatched", "pid"].astype(str).tolist())
    if not mt.empty and "unresolved_aliases_json" in mt.columns:
        hard_pids.update(mt.loc[mt["unresolved_aliases_json"].astype(str).str.len() > 4, "pid"].astype(str).tolist())
    all_p = {p["pid"]: p for p in bf.load_posts("all", args.since)}
    now_s = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cache = rsv._load_llm_cache()
    cand = []
    for pid in hard_pids:
        p = all_p.get(pid)
        if not p:
            continue
        frags = rsv.build_atomic_fragments(p, now_s)
        if not frags:
            continue
        comb_sha = hashlib.sha1("|".join(f"{f['fragment_id']}:{f['content_sha1']}" for f in frags).encode()).hexdigest()[:16]
        if f"{pid}|{comb_sha}|{NEON_VER}" not in cache:
            cand.append(p)
    cand.sort(key=lambda x: (0 if str(x.get("uid", "")) in bf.CORE7_UIDS else 1, x.get("pub_dt", "")), reverse=False)
    cand.sort(key=lambda x: x.get("pub_dt", ""), reverse=True)
    cand.sort(key=lambda x: 0 if str(x.get("uid", "")) in bf.CORE7_UIDS else 1)
    targets = cand[:args.max_posts]
    print(f"[NEON_ESCALATE] hard_pids={len(hard_pids)} unescalated={len(cand)} matched_targets={len(targets)} workers={args.workers}", flush=True)
    updated = []
    with ThreadPoolExecutor(max_workers=max(1, min(4, args.workers))) as ex:
        fmap = {ex.submit(escalate_one_neon, p, now_s): p for p in targets}
        for fut in as_completed(fmap):
            if fut.result():
                updated.append(fmap[fut])
    if updated:
        st = rsv.upsert_v1_tables(updated, now_str=now_s, force=False)
        print(f"[NEON_ESCALATE DONE] upgraded={len(updated)} stats={st} ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"[NEON_ESCALATE DONE] upgraded=0 ({time.time()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

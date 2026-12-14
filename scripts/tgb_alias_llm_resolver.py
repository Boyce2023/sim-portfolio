#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Taoguba V1 backtestable structured views extractor (Hydrogen Medium + strict PIT ladder)."""
from __future__ import annotations

import datetime as dt, hashlib, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
import pandas as pd, pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"

SIM = Path(__file__).resolve().parent.parent
DATA_DIR = SIM / "data"
SFC_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
THEME_PQ = DATA_DIR / "local_stock_theme_master.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
HEADLESS_BIN = Path.home() / ".claude/nexus/scripts/claude-headless"
CACHE_JSONL = DATA_DIR / "tgb_kol_structured_views_cache.jsonl"
FRAG_PQ = DATA_DIR / "tgb_kol_atomic_fragments.parquet"
VIEWS_PQ = DATA_DIR / "tgb_kol_structured_views.parquet"
MKT_PQ = DATA_DIR / "tgb_kol_market_theme_views.parquet"
PROMPT_VER = "v1.0"
MODEL_ID = "gemini-4-hydrogen-medium"
_LADDER_MEMO: dict[str, str] = {}
_CAL_CACHE: list[str] = []
_THEME_DF: pd.DataFrame | None = None


def _get_cal() -> list[str]:
    global _CAL_CACHE
    if not _CAL_CACHE:
        s = pd.read_parquet(SFC_PQ, columns=["date"])["date"].astype(str).str[:10]
        _CAL_CACHE = sorted(s.unique().tolist())
    return _CAL_CACHE


def prev_close_date(pub_dt: str) -> str:
    cal = _get_cal()
    d = str(pub_dt)[:10]
    hm = str(pub_dt)[11:16] if len(str(pub_dt)) >= 16 else "18:00"
    if d in cal and hm >= "15:00":
        return d
    prev = [x for x in cal if x < d]
    return prev[-1] if prev else cal[-1]


def classify_session_and_target(pub_dt: str) -> tuple[str, str, bool]:
    d = dt.date.fromisoformat(str(pub_dt)[:10])
    hm = str(pub_dt)[11:16] if len(str(pub_dt)) >= 16 else "18:00"
    if hm < "09:15":
        bucket = "premarket"
    elif hm < "09:25":
        bucket = "auction"
    elif hm < "15:00":
        bucket = "intraday"
    else:
        bucket = "postclose"
    if hm <= "09:24" and d.weekday() < 5:
        tgt = d.isoformat()
        tradable = True
    else:
        nxt = d + dt.timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += dt.timedelta(days=1)
        tgt = nxt.isoformat()
        tradable = (bucket == "postclose")
    return bucket, tgt, tradable


def build_pit_ladder_text(as_of_date: str) -> str:
    if as_of_date in _LADDER_MEMO:
        return _LADDER_MEMO[as_of_date]
    global _THEME_DF
    if _THEME_DF is None:
        _THEME_DF = pd.read_parquet(THEME_PQ, columns=["code6", "name", "primary_theme", "sw2", "sw3"])
    df = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "name", "streak", "is_zt", "is_yizi", "reopen_cnt", "turn_pct", "amt_yi", "ret"],
        filters=[("date", "==", as_of_date)],
    ).to_pandas()
    if df.empty:
        return "(无该日行情数据)"
    df = df.merge(_THEME_DF[["code6", "primary_theme", "sw2", "sw3"]], on="code6", how="left")
    kpl_map: dict[str, str] = {}
    if KPL_JSONL.exists():
        with KPL_JSONL.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if f'"{as_of_date}"' not in ln:
                    continue
                try:
                    obj = json.loads(ln)
                    if str(obj.get("date", ""))[:10] == as_of_date:
                        for pl in obj.get("plates") or []:
                            pn = str(pl.get("name") or "")
                            for st in pl.get("stocks") or []:
                                c6 = str(st.get("code") or st.get("c6") or "").zfill(6)
                                if c6 and pn and c6 not in kpl_map:
                                    kpl_map[c6] = pn
                except Exception:
                    pass
    df["kpl"] = df["code6"].map(kpl_map).fillna("")
    hi = df[df["streak"] >= 2].sort_values(["streak", "amt_yi"], ascending=[False, False])
    zt1 = df[(df["streak"] == 1) & (df["is_zt"] == 1)].sort_values("amt_yi", ascending=False).head(30)
    zhaban = df[(df["is_zt"] == 0) & (df["reopen_cnt"] >= 1) & (df["amt_yi"] >= 8.0)].sort_values("amt_yi", ascending=False).head(20)
    sub = _safe_concat([hi, zt1, zhaban]).drop_duplicates("code6")
    lines = [f"日期={as_of_date} | 格式: code6|名称|连板|一字|开板次|换手%|额亿|SW2/SW3|题材"]
    for r in sub.itertuples(index=False):
        th = (str(r.kpl) if pd.notna(r.kpl) and str(r.kpl) else "") or (str(r.primary_theme) if pd.notna(r.primary_theme) else "")
        stk = int(r.streak) if pd.notna(r.streak) else 0
        yz = "Y" if (pd.notna(r.is_yizi) and bool(r.is_yizi)) else "N"
        op = int(r.reopen_cnt) if pd.notna(r.reopen_cnt) else 0
        tp = float(r.turn_pct) if pd.notna(r.turn_pct) else 0.0
        am = float(r.amt_yi) if pd.notna(r.amt_yi) else 0.0
        s2 = str(r.sw2) if pd.notna(r.sw2) else ""
        s3 = str(r.sw3) if pd.notna(r.sw3) else ""
        lines.append(f"{r.code6}|{r.name}|{stk}B|{yz}|op{op}|{tp:.1f}%|{am:.1f}亿|{s2}/{s3}|{th}")
    txt = "\n".join(lines)
    _LADDER_MEMO[as_of_date] = txt
    return txt


def build_atomic_fragments(post: dict, now_str: str) -> list[dict[str, Any]]:
    pid, uid, kol, tier = str(post["pid"]), str(post["uid"]), post["kol"], post["tier"]
    pub_dt = str(post.get("pub_dt") or "")
    out: list[dict[str, Any]] = []
    def _add(fid: str, stype: str, pdt: str, txt: str) -> None:
        t = str(txt or "").strip()
        if not t:
            return
        bkt, tgt, trad = classify_session_and_target(pdt)
        out.append({
            "fragment_id": fid, "pid": pid, "uid": uid, "kol": kol, "tier": tier,
            "source_type": stype, "pub_dt": pdt, "session_bucket": bkt,
            "target_trade_date": tgt, "tradable_at_open": trad, "raw_text": t,
            "content_sha1": hashlib.sha1(t.encode("utf-8")).hexdigest()[:16],
            "first_seen_at": now_str, "fetched_at": now_str,
        })
    _add(f"{pid}:main", "main_text", pub_dt, f"{post.get('title','')}\n{post.get('btxt','')}")
    if post.get("ocr_text"):
        _add(f"{pid}:img:all", "main_img_ocr", pub_dt, post["ocr_text"])
    for cm in (post.get("author_comments") or []):
        rid, cpdt = str(cm.get("rid") or ""), str(cm.get("pub_dt") or pub_dt)
        _add(f"{pid}:cm:{rid}", "author_comment", cpdt, cm.get("text", ""))
        if cm.get("ocr_text"):
            _add(f"{pid}:cm_img:{rid}", "comment_img_ocr", cpdt, cm["ocr_text"])
    return out


def _load_llm_cache() -> dict[str, dict[str, Any]]:
    mp: dict[str, dict[str, Any]] = {}
    if CACHE_JSONL.exists():
        for ln in CACHE_JSONL.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
                mp[f"{o['pid']}|{o['content_sha1']}|{o.get('prompt_version','')}"] = o
            except Exception:
                pass
    return mp


def _build_prompt(post: dict, frags: list[dict], ladder_txt: str, ladder_dt: str) -> str:
    main_p = [f"【{f['source_type']} | pub_dt={f['pub_dt']} | id={f['fragment_id']}】\n{f['raw_text'][:4500]}" for f in frags if f["source_type"] == "main_text"]
    ocr_p = [f"【{f['source_type']} | pub_dt={f['pub_dt']} | id={f['fragment_id']}】\n{f['raw_text'][:3000]}" for f in frags if f["source_type"] == "main_img_ocr"]
    cm_frags = [f for f in frags if f["source_type"] in ("author_comment", "comment_img_ocr")]
    cm_p = [f"[{f['pub_dt']} | {f['fragment_id']}] {f['raw_text'][:600]}" for f in cm_frags]
    cm_block = ("【楼主全部跟帖与评论图OCR(含短句，按时间排列；纯客套如发财/谢谢直接忽略，凡涉及大盘/板块/个股/风险/仓位的短句必抽)】\n" + "\n".join(cm_p))[:5500] if cm_p else ""
    body_all = "\n\n".join([x for x in main_p + ocr_p + ([cm_block] if cm_block else []) if x])
    return f"""你是A股游资复盘结构化抽取器。严禁输出任何解释文字，只输出单个严格合法JSON对象。
【当日PIT梯队快照(仅截至 {ladder_dt} 收盘)】
{ladder_txt}

【作者帖子与楼主跟帖(每段带精确时间)】
作者: {post['kol']} (uid={post['uid']}, pid={post['pid']})
{body_all}

【任务】抽取可量化回测的三类观点，宁缺毋滥，外号无法100%确认对应标的时 code6 填 "unmatched" 并记录到 unresolved_aliases，绝不瞎猜。
规则：
1. 凡是仅夸奖昨日盘面/回顾已发生的表现但明确未表态明天要买（如「昨日换手有态度，明天如何谁都不知道」），必须设 is_hindsight_recap=true 且 stance="neutral_anchor"，严禁标 bullish_buy。
2. 凡是「操作回顾/清仓止盈/清仓止损/已清仓」必须标 stance="sold_exit"；明确看空/预测大负反馈/见顶/避开标 stance="bearish_avoid"。
3. 若评论区楼主跟帖在晚些时候更新/取消/清仓了主帖标的，必须保留该评论精确 pub_dt 并设 delta_type="cancel"|"take_profit"|"add"|"confirm"。
4. 返回精确JSON结构：
{{
  "stock_views": [
    {{
      "code6": "6位代码或unmatched", "stock_name": "规范名", "fragment_id": "来源片段id", "pub_dt": "YYYY-MM-DD HH:MM",
      "match_source": "exact|ocr|comment|alias_llm", "alias_phrase": "原文外号或空串", "match_reason": "匹配依据",
      "stance": "bullish_buy|conditional_watch|neutral_anchor|bearish_avoid|sold_exit",
      "is_hindsight_recap": false, "conviction": "core|probe|watch", "delta_type": "initial|add|confirm|cancel|take_profit",
      "trigger_condition": "strong_to_strong|weak_to_strong|dip_support|none",
      "trigger_polarity": "open_up_strong|open_flat_red|open_deep_dip|intraday_breakout|volume_expand|any",
      "price_level_num": null, "evidence_quote": "<=80字原文证据"
    }}
  ],
  "market_view": {{"regime_call": "ice_defense|diverge_fade|chop|repair_attack|none", "vol_condition_raw": "", "vol_threshold_t": null, "pub_dt": "{post.get('pub_dt','')}", "evidence_quote": ""}},
  "theme_views": [{{"theme_name": "", "theme_stance": "attack_mainline|defense_transition|accel_fade", "pub_dt": "", "evidence_quote": ""}}],
  "unresolved_aliases": [{{"alias_phrase": "", "hinted_board": "", "hinted_theme": "", "reason": ""}}]
}}"""


def extract_structured_views_llm(post: dict, now_str: str, timeout_sec: int = 55, force: bool = False) -> tuple[dict[str, Any], list[dict]]:
    frags = build_atomic_fragments(post, now_str)
    if not frags:
        return {"stock_views": [], "market_view": {}, "theme_views": [], "unresolved_aliases": []}, []
    comb_sha = hashlib.sha1("|".join(f"{f['fragment_id']}:{f['content_sha1']}" for f in frags).encode()).hexdigest()[:16]
    cache_key = f"{post['pid']}|{comb_sha}|{PROMPT_VER}"
    cache = _load_llm_cache()
    if not force and cache_key in cache:
        return cache[cache_key]["result"], frags
    max_pdt = max(f["pub_dt"] for f in frags)
    ladder_dt = prev_close_date(max_pdt)
    prompt = _build_prompt(post, frags, build_pit_ladder_text(ladder_dt), ladder_dt)
    try:
        r = subprocess.run([str(HEADLESS_BIN), "--model", "hydrogen", "--effort", "medium", "-t", str(timeout_sec)],
                           input=prompt, capture_output=True, text=True, timeout=timeout_sec + 10)
        raw = (r.stdout or "").strip()
        m = re.search(r"\{[\s\S]*\}", raw)
        parsed = json.loads(m.group(0)) if m else {"stock_views": [], "market_view": {}, "theme_views": [], "unresolved_aliases": []}
        rec = {"pid": str(post["pid"]), "content_sha1": comb_sha, "prompt_version": PROMPT_VER, "model_id": MODEL_ID,
               "as_of_ladder_date": ladder_dt, "extracted_at": now_str, "result": parsed}
        with CACHE_JSONL.open("a", encoding="utf-8") as cf:
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return parsed, frags
    except Exception as exc:
        sys.stderr.write(f"[WARN tgb_alias_llm] pid={post['pid']} err={exc}\n")
        return {"stock_views": [], "market_view": {}, "theme_views": [], "unresolved_aliases": []}, frags


def _safe_concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [f for f in frames if f is not None and not f.empty]
    if not non_empty:
        return frames[0].iloc[0:0].copy() if frames else pd.DataFrame()
    if len(non_empty) == 1:
        return non_empty[0].copy()
    cols = list(non_empty[0].columns)
    trimmed = [f[[c for c in cols if c in f.columns and not f[c].isna().all()]] for f in non_empty]
    res = pd.concat(trimmed, ignore_index=True)
    for c in cols:
        if c not in res.columns:
            res[c] = None
    return res[cols]


def _atomic_upsert(pq_path: Path, new_df: pd.DataFrame, key_cols: list[str], keep_first_col: str | None = None, replace_by_pid: bool = False) -> pd.DataFrame:
    if pq_path.exists() and not new_df.empty:
        old = pd.read_parquet(pq_path)
        for c in new_df.columns:
            if c not in old.columns:
                old[c] = None
        old = old[new_df.columns]
        if replace_by_pid and "pid" in old.columns and "pid" in new_df.columns:
            old = old[~old["pid"].astype(str).isin(set(new_df["pid"].astype(str)))]
        if keep_first_col and keep_first_col in old.columns and not old.empty:
            first_map = old.set_index(key_cols)[keep_first_col].to_dict()
            new_df = new_df.copy()
            new_df[keep_first_col] = [first_map.get(k if len(key_cols) > 1 else k[0], v) for k, v in zip(new_df[key_cols].itertuples(index=False, name=None), new_df[keep_first_col])]
        if old.empty:
            merged = new_df.drop_duplicates(subset=key_cols, keep="last").copy()
        else:
            merged = _safe_concat([old, new_df]).drop_duplicates(subset=key_cols, keep="last")
    elif pq_path.exists():
        merged = pd.read_parquet(pq_path)
    else:
        merged = new_df
    tmp = pq_path.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp, index=False)
    os.replace(tmp, pq_path)
    return merged


def _name_to_c6_map() -> dict[str, str]:
    global _THEME_DF
    if _THEME_DF is None:
        _THEME_DF = pd.read_parquet(THEME_PQ, columns=["code6", "name", "primary_theme", "sw2", "sw3"])
    elif "name" not in _THEME_DF.columns:
        _THEME_DF = pd.read_parquet(THEME_PQ, columns=["code6", "name", "primary_theme", "sw2", "sw3"])
    mp: dict[str, str] = {}
    for c6, nm in zip(_THEME_DF["code6"], _THEME_DF["name"]):
        raw = str(nm or "").strip().replace(" ", "")
        c = str(c6).strip().zfill(6)
        if raw:
            mp[raw] = c
            clean = re.sub(r"^(\*?ST|S\*ST|N|C|U|W|XD|XR|DR)+", "", raw)
            if clean:
                mp.setdefault(clean, c)
    return mp


def upsert_v1_tables(posts: list[dict], now_str: str | None = None, force: bool = False, workers: int = 4) -> dict[str, int]:
    now_s = now_str or dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _get_cal(); n2c = _name_to_c6_map()
    if len(posts) > 1 and workers > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(posts))) as ex:
            futs = [ex.submit(extract_structured_views_llm, p, now_s, 55, force) for p in posts]
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception:
                    pass
    cm_pre = _load_llm_cache()
    frag_rows, sv_rows, mt_rows = [], [], []
    for p in posts:
        res, frags = extract_structured_views_llm(p, now_s, force=False)
        frag_rows.extend(frags)
        pid, uid, kol, tier = str(p["pid"]), str(p["uid"]), p["kol"], p["tier"]
        comb_sha = hashlib.sha1("|".join(f"{f['fragment_id']}:{f['content_sha1']}" for f in frags).encode()).hexdigest()[:16] if frags else ""
        rec_mid = cm_pre.get(f"{pid}|{comb_sha}|{PROMPT_VER}", {}).get("model_id", MODEL_ID)
        max_pdt = max((f["pub_dt"] for f in frags), default=str(p.get("pub_dt", "")))
        ldr_dt = prev_close_date(max_pdt) if max_pdt else ""
        for v in (res.get("stock_views") or []):
            vpdt = str(v.get("pub_dt") or p.get("pub_dt") or "")
            bkt, tgt, trad = classify_session_and_target(vpdt) if len(vpdt) >= 10 else ("postclose", "", False)
            c6_raw = str(v.get("code6") or "unmatched").strip()
            sname = str(v.get("stock_name") or "").strip().replace(" ", "")
            c6 = c6_raw.zfill(6) if c6_raw.isdigit() else n2c.get(sname, "unmatched")
            sv_rows.append({
                "pid": pid, "fragment_id": str(v.get("fragment_id") or f"{pid}:main"), "uid": uid, "kol": kol, "tier": tier,
                "pub_dt": vpdt, "session_bucket": bkt, "target_buy_date": tgt, "tradable_at_open": bool(trad),
                "as_of_ladder_date": ldr_dt, "model_id": rec_mid, "prompt_version": PROMPT_VER,
                "code6": c6, "stock_name": str(v.get("stock_name") or ""), "match_source": str(v.get("match_source") or "exact"),
                "alias_phrase": str(v.get("alias_phrase") or ""), "match_reason": str(v.get("match_reason") or "")[:200],
                "stance": str(v.get("stance") or "conditional_watch"), "is_hindsight_recap": bool(v.get("is_hindsight_recap", False)),
                "conviction": str(v.get("conviction") or "watch"), "delta_type": str(v.get("delta_type") or "initial"),
                "trigger_condition": str(v.get("trigger_condition") or "none"), "trigger_polarity": str(v.get("trigger_polarity") or "any"),
                "price_level_num": float(v["price_level_num"]) if v.get("price_level_num") not in (None, "") else None,
                "evidence_quote": str(v.get("evidence_quote") or "")[:160], "extracted_at": now_s,
            })
        mv = res.get("market_view") or {}
        mpdt = str(mv.get("pub_dt") or p.get("pub_dt") or "")
        _, mtgt, mtrad = classify_session_and_target(mpdt) if len(mpdt) >= 10 else ("postclose", "", False)
        mt_rows.append({
            "pid": pid, "uid": uid, "kol": kol, "tier": tier, "pub_dt": mpdt, "target_buy_date": mtgt,
            "tradable_at_open": bool(mtrad), "as_of_ladder_date": ldr_dt, "model_id": rec_mid, "prompt_version": PROMPT_VER,
            "regime_call": str(mv.get("regime_call") or "none"), "vol_condition_raw": str(mv.get("vol_condition_raw") or ""),
            "vol_threshold_t": float(mv["vol_threshold_t"]) if mv.get("vol_threshold_t") not in (None, "") else None,
            "market_evidence": str(mv.get("evidence_quote") or "")[:160],
            "theme_views_json": json.dumps(res.get("theme_views") or [], ensure_ascii=False),
            "unresolved_aliases_json": json.dumps(res.get("unresolved_aliases") or [], ensure_ascii=False),
            "extracted_at": now_s,
        })
    f_df = _atomic_upsert(FRAG_PQ, pd.DataFrame(frag_rows), ["fragment_id"], keep_first_col="first_seen_at") if frag_rows else pd.DataFrame()
    s_df = _atomic_upsert(VIEWS_PQ, pd.DataFrame(sv_rows), ["pid", "fragment_id", "code6", "stance", "delta_type"], replace_by_pid=True) if sv_rows else pd.DataFrame()
    m_df = _atomic_upsert(MKT_PQ, pd.DataFrame(mt_rows), ["pid"], replace_by_pid=True) if mt_rows else pd.DataFrame()
    return {"fragments": len(f_df), "stock_views": len(s_df), "market_theme_views": len(m_df)}


def resolve_post_llm(post: dict, c2n: dict[str, str]) -> list[dict]:
    now_s = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n2c = _name_to_c6_map()
    res, _ = extract_structured_views_llm(post, now_s)
    out: list[dict] = []
    for v in (res.get("stock_views") or []):
        c6_raw = str(v.get("code6") or "unmatched").strip()
        sname = str(v.get("stock_name") or "").strip().replace(" ", "")
        c6 = c6_raw.zfill(6) if c6_raw.isdigit() else n2c.get(sname, "unmatched")
        st = str(v.get("stance") or "")
        is_hind = bool(v.get("is_hindsight_recap", False))
        if st in ("sold_exit", "bearish_avoid") or is_hind or st == "neutral_anchor":
            intent = "sold_review"
        elif st in ("bullish_buy", "conditional_watch"):
            intent = "tomorrow_plan"
        else:
            intent = "holding"
        out.append({"c6": c6, "stock_name": c2n.get(c6, str(v.get("stock_name") or c6)), "intent": intent,
                    "match_source": str(v.get("match_source") or "alias_llm"), "alias_phrase": str(v.get("alias_phrase") or ""),
                    "match_reason": f"[{st}/{v.get('trigger_condition','none')}] {v.get('match_reason','')} | {v.get('evidence_quote','')}"})
    return out

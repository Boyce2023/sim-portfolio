#!/opt/homebrew/bin/python3.13
"""Pillar 1 (Fund / Mainop / IR QA / ZSXQ / Debunk) 5-year strict PIT builder.

Outputs (atomic zstd parquet):
  - evidence_pillar1_pit.parquet
  - debunk_flags_pit.parquet
Zero yfinance, zero financial/valuation filters, strict avail_date <= as_of_date,
supports --truncate-date YYYY-MM-DD and --out-dir for 0.0-drift PIT auditing.
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
DATA_DIR = PROJECT_ROOT / "sim-portfolio" / "data"
TAXONOMY_PATH = BASE_DIR / "mainline_taxonomy_v1.json"
CONCEPT_BIZ_PATH = DATA_DIR / "a_concept_business_pit.parquet"
IR_QA_DB_PATH = PROJECT_ROOT / "sim-portfolio" / "backtests_astock2" / "data_5y" / "cninfo_ir_qa_5y_pit.db"
ZSXQ_PATH = DATA_DIR / "zsxq_unified_ssot_pit.parquet"
NOTICES_DB_PATH = DATA_DIR / "cninfo_notices_5y_pit.db"
A_DAILY_PATH = DATA_DIR / "cn_hk_price_db" / "a_daily.parquet"
A_DELISTED_PATH = DATA_DIR / "cn_hk_price_db" / "a_delisted_daily.parquet"

LN2 = math.log(2.0)
ASCII_KW_RE = re.compile(r"^[A-Za-z0-9\-\+\./\s]+$")
SENT_SPLIT_RE = re.compile(r"[。！？!\?\n；;]+")
GENERIC_MAINOP_EXACT = {
    "其他", "其它", "其他业务", "其它业务", "其他(补充)", "其它(补充)",
    "其他产品", "其他产品类", "其他收入", "分部间抵销", "内部抵销",
    "抵销", "抵消", "合并抵销", "合计", "小计", "主营业务", "补充",
}
ZSXQ_DIGEST_HEAD_RE = re.compile(
    r"(每日复盘|今日复盘|复盘纪要|早报|晚报|盘前|午评|收评|避雷|公告汇总|涨停复盘|龙虎榜|大盘|研报汇总|纪要汇总|脱水研报|今日热点)"
)
DEBUNK_PRE_RE = re.compile(
    r"(不涉及|无相关|没有相关|未涉足|未开展|暂无相关|没有合作|无合作|无业务往来|不属于|"
    r"不生产|未生产|未形成|尚未形成|暂未形成|未产生|尚未产生|暂未供货|尚未供货|未供货|"
    r"尚未量产|暂未量产|占比极小|无重大影响|未向.{0,10}供货|并未供货)"
)
BOILERPLATE_RE = re.compile(
    r"(不涉及未公开|不涉及应披露|不涉及商业秘密|不涉及保密|不涉及敏感|不涉及投资建议|"
    r"不涉及研究观点|不涉及关联交易|不涉及同业竞争|不涉及员工持股|不涉及股权激励|"
    r"不涉及募集资金|不涉及利润分配|不涉及控股股东|不涉及重组|不涉及重大|澄清剂|澄清池|澄清液|不实施)"
)
DEBUNK_L2_RE = re.compile(
    r"((?:目前|暂|并|尚)?(?:不涉及|未涉足|无相关|没有相关|未开展|暂无|没有).{0,12}(?:相关)?(?:业务|产品|研发|生产|布局|合作|供货|项目|应用|领域)|"
    r"(?:无|没有|暂未建立|尚未建立).{0,6}(?:业务往来|合作关系|供货关系|直接合作)|"
    r"(?:不属于|并非|不生产|未生产|不提供).{0,10}(?:产业链|供应商|产品|业务)|"
    r"(?:未向|并未向).{0,12}(?:供货|提供|销售))"
)
DEBUNK_L1_RE = re.compile(
    r"((?:未形成|尚未形成|暂未形成|未产生|尚未产生|暂未产生).{0,8}(?:收入|营收|销售|业绩|订单)|"
    r"(?:暂未|尚未|还未).{0,6}(?:供货|量产|出货|实现销售|实现收入|产生收入|批量供货)|"
    r"(?:收入占比极小|营收占比极小|占比极小|对.{0,6}业绩无重大影响))"
)
QUESTION_HINT_RE = re.compile(r"^\s*(?:Q\d+|问\s*[:：]|问题\d+|请问|投资者问)")
ANSWER_SPLIT_RE = re.compile(r"(?:答\s*[:：]|A\s*[:：]|回复\s*[:：])")


def date_to_ord(s: str) -> int:
    return dt.date.fromisoformat(s[:10]).toordinal()


def ord_to_date(o: int) -> str:
    return dt.date.fromordinal(o).isoformat()


def is_valid_a_code6(code: str) -> bool:
    if not code or len(code) != 6 or not code.isdigit():
        return False
    if code[0] in ("4", "8") or code.startswith("92"):
        return False
    return code[:2] in ("00", "30", "60", "68")


def clean_stock_name(name: str) -> str:
    if not name:
        return ""
    s = str(name).strip().replace(" ", "")
    s = re.sub(r"^(?:S\*ST|SST|\*ST|ST|XD|XR|DR|N|C)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"(?:退|A)$", "", s)
    return s if len(s) >= 2 else ""


def build_trie_regex(words: Sequence[str]) -> str:
    trie: dict = {}
    for w in sorted(set(words), key=len, reverse=True):
        if not w:
            continue
        node = trie
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = True

    def _emit(node: dict) -> str:
        if len(node) == 1 and "" in node:
            return ""
        alts: List[str] = []
        chars: List[str] = []
        has_end = "" in node
        for k, v in node.items():
            if k == "":
                continue
            sub = _emit(v)
            if sub == "":
                chars.append(re.escape(k))
            else:
                alts.append(re.escape(k) + sub)
        if chars:
            alts.append(chars[0] if len(chars) == 1 else "[" + "".join(chars) + "]")
        res = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
        if has_end:
            res = f"(?:{res})?" if (not res.startswith("(?:") and len(res) > 1) else f"{res}?"
        return res

    return _emit(trie)


class TaxonomyMatcher:
    """Single-pass trie + boundary ASCII + RAW regex matcher aligned with schema_spec v1.1."""

    def __init__(self, taxonomy_path: Path) -> None:
        with open(taxonomy_path, "r", encoding="utf-8") as f:
            tax = json.load(f)
        self.l1_ids: List[str] = []
        self.l1_names: List[str] = []
        self.l2_ids: List[str] = []
        self.l2_names: List[str] = []
        self.l2_to_l1: List[int] = []
        self.l1_default_l2: List[int] = []
        self.l1_subsectors: List[List[int]] = []

        # kw_lower -> list of (l1_idx, l2_idx_or_-1, kind: 0=strict, 1=ctx, 2=exclude)
        self.zh_targets: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
        self.en_targets: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
        self.raw_rules: List[Tuple[re.Pattern, int, int, int]] = []
        self._has_exclude_kw: Set[str] = set()
        self._load_taxonomy(tax)

    def _load_taxonomy(self, tax: dict) -> None:
        for m in tax["mainlines"]:
            l1_idx = len(self.l1_ids)
            self.l1_ids.append(m["l1_id"])
            self.l1_names.append(m["l1_name"])
            self._register_obj(m, l1_idx, -1)
            subs: List[int] = []
            for s in m["subsectors"]:
                l2_idx = len(self.l2_ids)
                self.l2_ids.append(s["l2_id"])
                self.l2_names.append(s["l2_name"])
                self.l2_to_l1.append(l1_idx)
                subs.append(l2_idx)
                self._register_obj(s, l1_idx, l2_idx)
            self.l1_subsectors.append(subs)
            self.l1_default_l2.append(subs[0])

        self._propagate_substrings(self.zh_targets, is_ascii=False)
        self._propagate_substrings(self.en_targets, is_ascii=True)
        self.zh_pat = re.compile(build_trie_regex(list(self.zh_targets.keys())))
        self.en_pat = re.compile(
            r"(?<![A-Za-z0-9])" + build_trie_regex(list(self.en_targets.keys())) + r"(?![A-Za-z0-9])"
        )
        self.has_ascii_re = re.compile(r"[a-z0-9]")

    def _register_obj(self, obj: dict, l1_idx: int, l2_idx: int) -> None:
        for kind, fld in ((0, "strict_keywords"), (1, "context_keywords"), (2, "exclude_keywords")):
            for raw_kw in obj.get(fld, []):
                kw = raw_kw.strip()
                if not kw:
                    continue
                if kw.startswith("RAW:"):
                    pat = re.compile(kw[4:], flags=re.IGNORECASE)
                    self.raw_rules.append((pat, l1_idx, l2_idx, kind))
                    continue
                kw_l = kw.lower()
                if kind == 2:
                    self._has_exclude_kw.add(kw_l)
                target_map = self.en_targets if ASCII_KW_RE.match(kw) else self.zh_targets
                tup = (l1_idx, l2_idx, kind)
                if tup not in target_map[kw_l]:
                    target_map[kw_l].append(tup)

    @staticmethod
    def _propagate_substrings(tmap: Dict[str, List[Tuple[int, int, int]]], is_ascii: bool) -> None:
        keys = sorted(tmap.keys(), key=len)
        for i, w_long in enumerate(keys):
            excl_l1 = {t[0] for t in tmap[w_long] if t[2] == 2}
            excl_l2 = {t[1] for t in tmap[w_long] if t[2] == 2 and t[1] >= 0}
            existing = set(tmap[w_long])
            for j in range(i):
                w_short = keys[j]
                if len(w_short) >= len(w_long) or w_short not in w_long:
                    continue
                if is_ascii:
                    if not re.search(rf"(?<![a-z0-9]){re.escape(w_short)}(?![a-z0-9])", w_long):
                        continue
                for l1_i, l2_i, kind in tmap[w_short]:
                    if kind == 2:
                        continue
                    if l1_i in excl_l1 or (l2_i >= 0 and l2_i in excl_l2):
                        continue
                    if (l1_i, l2_i, kind) not in existing:
                        tmap[w_long].append((l1_i, l2_i, kind))
                        existing.add((l1_i, l2_i, kind))

    def _scan_raw_tokens(self, text_l: str) -> Tuple[List[str], List[str], List[Tuple[int, int, int]]]:
        zh_hits = self.zh_pat.findall(text_l)
        en_hits = self.en_pat.findall(text_l) if self.has_ascii_re.search(text_l) else []
        raw_hits: List[Tuple[int, int, int]] = []
        for pat, l1_i, l2_i, kind in self.raw_rules:
            cnt = len(pat.findall(text_l))
            if cnt:
                for _ in range(cnt):
                    raw_hits.append((l1_i, l2_i, kind))
        return zh_hits, en_hits, raw_hits

    def _accumulate_segment(
        self,
        zh_hits: List[str],
        en_hits: List[str],
        raw_hits: List[Tuple[int, int, int]],
        l1_strict: Dict[int, float],
        l1_ctx: Dict[int, float],
        l2_strict: Dict[int, float],
        l2_ctx: Dict[int, float],
        has_excl: bool,
    ) -> None:
        seg_l1_s: Dict[int, float] = defaultdict(float)
        seg_l1_c: Dict[int, float] = defaultdict(float)
        seg_l1_e: Dict[int, float] = defaultdict(float)
        seg_l2_s: Dict[int, float] = defaultdict(float)
        seg_l2_c: Dict[int, float] = defaultdict(float)
        seg_l2_e: Dict[int, float] = defaultdict(float)

        def _apply_targets(targets: List[Tuple[int, int, int]]) -> None:
            # Per matched token: deduplicate L1 credit (strict > ctx) so L1+L2 overlap counts once.
            tok_l1_best: Dict[int, int] = {}
            tok_l1_exc: Set[int] = set()
            for l1_i, l2_i, kind in targets:
                if kind == 2:
                    tok_l1_exc.add(l1_i)
                    if l2_i >= 0:
                        seg_l2_e[l2_i] += 1.0
                else:
                    prev = tok_l1_best.get(l1_i)
                    if prev is None or kind < prev:
                        tok_l1_best[l1_i] = kind
                    if l2_i >= 0:
                        if kind == 0:
                            seg_l2_s[l2_i] += 1.0
                        else:
                            seg_l2_c[l2_i] += 0.35
            for l1_i in tok_l1_exc:
                seg_l1_e[l1_i] += 1.0
            for l1_i, best_k in tok_l1_best.items():
                if best_k == 0:
                    seg_l1_s[l1_i] += 1.0
                else:
                    seg_l1_c[l1_i] += 0.35

        for w in zh_hits:
            _apply_targets(self.zh_targets[w])
        for w in en_hits:
            _apply_targets(self.en_targets[w])
        for l1_i, l2_i, kind in raw_hits:
            _apply_targets([(l1_i, l2_i, kind)])

        if has_excl:
            for l1_i, ecnt in seg_l1_e.items():
                seg_l1_c.pop(l1_i, None)
                if l1_i in seg_l1_s:
                    rem = seg_l1_s[l1_i] - ecnt
                    if rem > 0.0:
                        seg_l1_s[l1_i] = rem
                    else:
                        del seg_l1_s[l1_i]
            for l2_i, ecnt in seg_l2_e.items():
                seg_l2_c.pop(l2_i, None)
                if l2_i in seg_l2_s:
                    rem = seg_l2_s[l2_i] - ecnt
                    if rem > 0.0:
                        seg_l2_s[l2_i] = rem
                    else:
                        del seg_l2_s[l2_i]
            # If parent L1 was fully vetoed in this segment, drop its child L2s in this segment.
            for l2_i in list(seg_l2_s.keys()):
                p_l1 = self.l2_to_l1[l2_i]
                if p_l1 in seg_l1_e and p_l1 not in seg_l1_s:
                    del seg_l2_s[l2_i]
            for l2_i in list(seg_l2_c.keys()):
                p_l1 = self.l2_to_l1[l2_i]
                if p_l1 in seg_l1_e and p_l1 not in seg_l1_s:
                    del seg_l2_c[l2_i]

        for k, v in seg_l1_s.items():
            l1_strict[k] += v
        for k, v in seg_l1_c.items():
            l1_ctx[k] += v
        for k, v in seg_l2_s.items():
            l2_strict[k] += v
        for k, v in seg_l2_c.items():
            l2_ctx[k] += v

    def match_text(
        self, text: str, skip_l1: Optional[Set[int]] = None
    ) -> Tuple[Dict[int, float], Dict[int, float], Set[int]]:
        if not text:
            return {}, {}, set()
        text_l = text.lower()
        zh_hits, en_hits, raw_hits = self._scan_raw_tokens(text_l)
        if not zh_hits and not en_hits and not raw_hits:
            return {}, {}, set()

        has_excl = any(w in self._has_exclude_kw for w in zh_hits) or any(
            w in self._has_exclude_kw for w in en_hits
        )
        l1_s: Dict[int, float] = defaultdict(float)
        l1_c: Dict[int, float] = defaultdict(float)
        l2_s: Dict[int, float] = defaultdict(float)
        l2_c: Dict[int, float] = defaultdict(float)

        if not has_excl:
            self._accumulate_segment(zh_hits, en_hits, raw_hits, l1_s, l1_c, l2_s, l2_c, False)
        else:
            for sent in SENT_SPLIT_RE.split(text_l):
                if len(sent) < 2:
                    continue
                sz, se, sr = self._scan_raw_tokens(sent)
                if sz or se or sr:
                    self._accumulate_segment(sz, se, sr, l1_s, l1_c, l2_s, l2_c, True)

        l1_scores: Dict[int, float] = {}
        l1_strict_set: Set[int] = set()
        for l1_i in set(l1_s.keys()) | set(l1_c.keys()):
            if skip_l1 and l1_i in skip_l1:
                continue
            sv = l1_s.get(l1_i, 0.0)
            cv = l1_c.get(l1_i, 0.0)
            if sv > 0.0:
                l1_strict_set.add(l1_i)
                l1_scores[l1_i] = sv + cv
            elif cv > 0.0:
                l1_scores[l1_i] = 0.5 * cv  # schema_spec 1.6: halve context without strict

        l2_scores: Dict[int, float] = {}
        for l2_i in set(l2_s.keys()) | set(l2_c.keys()):
            p_l1 = self.l2_to_l1[l2_i]
            if skip_l1 and p_l1 in skip_l1:
                continue
            sv = l2_s.get(l2_i, 0.0)
            cv = l2_c.get(l2_i, 0.0)
            if sv > 0.0:
                l2_scores[l2_i] = sv + cv
            elif cv > 0.0:
                l2_scores[l2_i] = cv if p_l1 in l1_strict_set else 0.5 * cv
        return l1_scores, l2_scores, l1_strict_set


def detect_debunks_in_text(
    text: str, matcher: TaxonomyMatcher, is_qa_doc: bool = True
) -> Tuple[List[Tuple[int, int, str]], Set[int]]:
    """Return ([(l1_idx, level, snippet)], denied_l2_l1_set) from a single doc/snippet."""
    if not text or not DEBUNK_PRE_RE.search(text):
        return [], set()

    debunks: List[Tuple[int, int, str]] = []
    denied_l1_set: Set[int] = set()
    sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if len(s.strip()) >= 4]
    prev_sent = ""
    for sent in sents:
        if not DEBUNK_PRE_RE.search(sent):
            prev_sent = sent
            continue
        cleaned = BOILERPLATE_RE.sub("", sent)
        if not cleaned or not DEBUNK_PRE_RE.search(cleaned):
            prev_sent = sent
            continue

        # In Q&A docs, extract the Answer clause if a sentence combines Q and A, skip pure Questions.
        eval_clause = cleaned
        qa_context = prev_sent
        if is_qa_doc:
            ans_parts = ANSWER_SPLIT_RE.split(cleaned)
            if len(ans_parts) >= 2:
                qa_context = ans_parts[0]
                eval_clause = ans_parts[-1]
            elif QUESTION_HINT_RE.match(cleaned) or cleaned.endswith(("?", "？", "吗", "么")):
                prev_sent = sent
                continue

        level = 0
        if DEBUNK_L2_RE.search(eval_clause):
            level = 2
        elif DEBUNK_L1_RE.search(eval_clause):
            level = 1
        if level == 0:
            prev_sent = sent
            continue

        # Resolve which L1 is being denied: prefer L1 mentioned in eval_clause, else immediately preceding Q.
        l1_s, _, l1_strict = matcher.match_text(eval_clause)
        cand_l1 = [k for k in l1_s if k in l1_strict]
        if not cand_l1 and is_qa_doc and qa_context:
            q_l1, _, q_strict = matcher.match_text(qa_context[-140:])
            q_cands = [k for k in q_l1 if k in q_strict]
            if 1 <= len(q_cands) <= 2:
                cand_l1 = q_cands
        if 1 <= len(cand_l1) <= 2:
            snip = re.sub(r"\s+", " ", sent)[:120]
            for l1_i in cand_l1:
                debunks.append((l1_i, level, snip))
                if level == 2:
                    denied_l1_set.add(l1_i)
        prev_sent = sent
    return debunks, denied_l1_set


def load_calendar_and_universe(
    truncate_date: Optional[str],
) -> Tuple[List[str], List[int], Dict[str, Tuple[int, np.ndarray]]]:
    """Build 72 monthly as_of_dates and strict-PIT per-stock sorted trade_ord arrays."""
    d1 = pd.read_parquet(A_DAILY_PATH, columns=["ticker", "date"])
    d2 = pd.read_parquet(A_DELISTED_PATH, columns=["ticker", "date"])
    d1_str = pd.to_datetime(d1["date"]).dt.strftime("%Y-%m-%d")
    dts = sorted(d1_str.unique())
    by_m = {d[:7]: d for d in dts if d >= "2021-01-01"}
    as_of_dates = [by_m[m] for m in sorted(by_m)]
    if truncate_date:
        as_of_dates = [d for d in as_of_dates if d <= truncate_date]
    as_of_ords = [date_to_ord(d) for d in as_of_dates]

    # Combine active + delisted, exclude .BJ, strict truncate <= truncate_date
    d1["date_s"] = d1_str
    d2["date_s"] = pd.to_datetime(d2["date"]).dt.strftime("%Y-%m-%d")
    df = pd.concat([d1[["ticker", "date_s"]], d2[["ticker", "date_s"]]], ignore_index=True)
    if truncate_date:
        df = df[df["date_s"] <= truncate_date]
    df = df[~df["ticker"].str.endswith(".BJ")]
    df["code6"] = df["ticker"].str.split(".").str[0]
    df = df[df["code6"].map(is_valid_a_code6)]

    # Map unique date strings to ordinals fast
    u_dates = df["date_s"].unique()
    dmap = {s: date_to_ord(s) for s in u_dates}
    df["ord"] = df["date_s"].map(dmap).astype(np.int32)

    stock_dates: Dict[str, Tuple[int, np.ndarray]] = {}
    for code6, grp in df.groupby("code6", sort=False)["ord"]:
        arr = np.unique(grp.to_numpy(dtype=np.int32))
        if len(arr) > 0:
            stock_dates[code6] = (int(arr[0]), arr)
    return as_of_dates, as_of_ords, stock_dates


def extract_concept_business(
    matcher: TaxonomyMatcher,
    valid_codes: Set[str],
    truncate_date: Optional[str],
) -> Tuple[
    Dict[str, List[Tuple[int, str, int, int, float]]],
    Dict[str, List[Tuple[int, int, int, float]]],
    Dict[str, Dict[str, int]],
]:
    """Extract MAINOP_PRODUCT_PIT and IR_REPORT_CONCEPT_MENTION_PIT (zero financial cols)."""
    df = pd.read_parquet(
        CONCEPT_BIZ_PATH,
        columns=["record_type", "pit_avail_date", "report_date", "code", "name", "item_name"],
    )
    df = df[df["record_type"].isin(["MAINOP_PRODUCT_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"])]
    if truncate_date:
        df = df[df["pit_avail_date"] <= truncate_date]
    df = df[df["code"].isin(valid_codes)]

    # Collect strictly-PIT stock names (earliest avail_ord per (code6, clean_name))
    name_first_ord: Dict[str, Dict[str, int]] = defaultdict(dict)
    ord_cache: Dict[str, int] = {}
    for code, nm, dt_s in zip(df["code"], df["name"], df["pit_avail_date"]):
        if not dt_s or len(dt_s) < 10:
            continue
        o = ord_cache.get(dt_s)
        if o is None:
            o = date_to_ord(dt_s)
            ord_cache[dt_s] = o
        cn = clean_stock_name(nm)
        if cn:
            prev = name_first_ord[code].get(cn)
            if prev is None or o < prev:
                name_first_ord[code][cn] = o

    # Cache taxonomy match on unique item_name strings (pure function of string, zero cross-time leakage)
    item_match_cache: Dict[str, List[Tuple[int, int, float]]] = {}
    for raw_item in df["item_name"].dropna().unique():
        item = str(raw_item).strip()
        if not item or item in GENERIC_MAINOP_EXACT or len(item) < 2:
            continue
        l1_s, l2_s, _ = matcher.match_text(item)
        if not l1_s:
            continue
        entries: List[Tuple[int, int, float]] = []
        l1_covered: Set[int] = set()
        for l2_i, sc in l2_s.items():
            p_l1 = matcher.l2_to_l1[l2_i]
            entries.append((p_l1, l2_i, min(2.0, sc)))
            l1_covered.add(p_l1)
        for l1_i, sc in l1_s.items():
            if l1_i not in l1_covered:
                entries.append((l1_i, -1, min(2.0, sc)))
        if entries:
            item_match_cache[item] = entries

    mainop_by_code: Dict[str, List[Tuple[int, str, int, int, float]]] = defaultdict(list)
    ir_concept_by_code: Dict[str, List[Tuple[int, int, int, float]]] = defaultdict(list)

    for rt, dt_s, rpt_s, code, raw_item in zip(
        df["record_type"], df["pit_avail_date"], df["report_date"], df["code"], df["item_name"]
    ):
        if not dt_s or raw_item is None:
            continue
        hits = item_match_cache.get(str(raw_item).strip())
        if not hits:
            continue
        o = ord_cache[dt_s]
        if rt == "MAINOP_PRODUCT_PIT":
            rpt = str(rpt_s)[:10] if rpt_s else dt_s[:10]
            for l1_i, l2_i, w in hits:
                mainop_by_code[code].append((o, rpt, l1_i, l2_i, w))
        else:
            for l1_i, l2_i, w in hits:
                # IR_REPORT_CONCEPT_MENTION_PIT is concept-tag level -> 0.70 base weight
                ir_concept_by_code[code].append((o, l1_i, l2_i, min(1.0, 0.70 * w)))

    return mainop_by_code, ir_concept_by_code, name_first_ord


_WORKER_MATCHER: Optional[TaxonomyMatcher] = None
_WORKER_NAME_MAP: Optional[Dict[str, List[Tuple[int, str]]]] = None


def _init_worker(tax_path_str: str, name_map: Optional[Dict[str, List[Tuple[int, str]]]]) -> None:
    global _WORKER_MATCHER, _WORKER_NAME_MAP
    _WORKER_MATCHER = TaxonomyMatcher(Path(tax_path_str))
    _WORKER_NAME_MAP = name_map


def _process_ir_qa_chunk(
    rows: List[Tuple[str, str, str]],
) -> Tuple[List[Tuple[str, int, int, int, float]], List[Tuple[str, int, int, int, str]]]:
    assert _WORKER_MATCHER is not None
    matcher = _WORKER_MATCHER
    ev_out: List[Tuple[str, int, int, int, float]] = []
    db_out: List[Tuple[str, int, int, int, str]] = []
    ord_cache: Dict[str, int] = {}

    for code6, dt_s, txt in rows:
        if not txt:
            continue
        o = ord_cache.get(dt_s)
        if o is None:
            o = date_to_ord(dt_s)
            ord_cache[dt_s] = o
        debunks, denied_l1 = detect_debunks_in_text(txt, matcher, is_qa_doc=True)
        for l1_i, lvl, snip in debunks:
            db_out.append((code6, o, l1_i, lvl, snip))

        # Cap extremely huge transcripts at 18,000 chars so one 100-page PDF doesn't stall
        l1_s, l2_s, l1_strict = matcher.match_text(txt[:18000], skip_l1=denied_l1 if denied_l1 else None)
        if not l1_s:
            continue
        tot_l1 = sum(l1_s.values())
        if tot_l1 <= 0.0:
            continue

        l2_by_l1: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        for l2_i, sc in l2_s.items():
            l2_by_l1[matcher.l2_to_l1[l2_i]].append((l2_i, sc))

        for l1_i, raw_sc in l1_s.items():
            # Require strict hit OR >= 2 context weight; single weak context gets small 0.25 weight
            if l1_i in l1_strict:
                base_str = min(2.5, 0.8 + 0.6 * math.log1p(raw_sc))
            elif raw_sc >= 0.65:
                base_str = min(1.2, 0.4 + 0.4 * math.log1p(raw_sc))
            else:
                base_str = 0.22
            purity = 0.50 + 0.50 * (raw_sc / tot_l1)
            doc_w = base_str * purity
            subs = l2_by_l1.get(l1_i)
            if subs:
                sub_tot = sum(v for _, v in subs)
                for l2_i, sc in subs:
                    ev_out.append((code6, o, l1_i, l2_i, doc_w * (sc / sub_tot)))
            else:
                ev_out.append((code6, o, l1_i, -1, doc_w))
    return ev_out, db_out


def extract_ir_qa_db(
    matcher: TaxonomyMatcher,
    valid_codes: Set[str],
    truncate_date: Optional[str],
    name_first_ord: Dict[str, Dict[str, int]],
    workers: int,
    tax_path: Path = TAXONOMY_PATH,
) -> Tuple[
    Dict[str, List[Tuple[int, int, int, float]]],
    Dict[str, List[Tuple[int, int, int, str]]],
]:
    conn = sqlite3.connect(f"file:{IR_QA_DB_PATH}?mode=ro", uri=True)
    cur = conn.cursor()
    sql = "SELECT sec_code, sec_name, trade_date_avail, full_text FROM ir_qa WHERE text_len > 0 AND trade_date_avail IS NOT NULL"
    params: Tuple = ()
    if truncate_date:
        sql += " AND trade_date_avail <= ?"
        params = (truncate_date,)

    chunks: List[List[Tuple[str, str, str]]] = []
    buf: List[Tuple[str, str, str]] = []
    ord_cache: Dict[str, int] = {}
    for code, sec_name, dt_s, txt in cur.execute(sql, params):
        if code not in valid_codes or not dt_s or len(dt_s) < 10:
            continue
        o = ord_cache.get(dt_s)
        if o is None:
            o = date_to_ord(dt_s)
            ord_cache[dt_s] = o
        cn = clean_stock_name(sec_name)
        if cn:
            prev = name_first_ord[code].get(cn)
            if prev is None or o < prev:
                name_first_ord[code][cn] = o
        buf.append((code, dt_s[:10], txt))
        if len(buf) >= 1200:
            chunks.append(buf)
            buf = []
    if buf:
        chunks.append(buf)
    conn.close()

    ir_by_code: Dict[str, List[Tuple[int, int, int, float]]] = defaultdict(list)
    db_by_code: Dict[str, List[Tuple[int, int, int, str]]] = defaultdict(list)
    if not chunks:
        return ir_by_code, db_by_code

    if workers <= 1:
        global _WORKER_MATCHER
        _WORKER_MATCHER = matcher
        results = [_process_ir_qa_chunk(c) for c in chunks]
    else:
        with mp.Pool(processes=workers, initializer=_init_worker, initargs=(str(tax_path), None)) as pool:
            results = pool.map(_process_ir_qa_chunk, chunks)
    for ev_list, db_list in results:
        for code6, o, l1_i, l2_i, w in ev_list:
            ir_by_code[code6].append((o, l1_i, l2_i, w))
        for code6, o, l1_i, lvl, snip in db_list:
            db_by_code[code6].append((o, l1_i, lvl, snip))
    return ir_by_code, db_by_code


def extract_notices_debunks(
    matcher: TaxonomyMatcher,
    valid_codes: Set[str],
    truncate_date: Optional[str],
    name_first_ord: Dict[str, Dict[str, int]],
    db_by_code: Dict[str, List[Tuple[int, int, int, str]]],
) -> None:
    """Extract clarification / rumor-denial notices from cninfo_notices_5y_pit.db (?mode=ro)."""
    conn = sqlite3.connect(f"file:{NOTICES_DB_PATH}?mode=ro", uri=True)
    cur = conn.cursor()
    # First enrich PIT stock names from distinct (sec_code, sec_name) with earliest trade_date_avail
    sql_nm = (
        "SELECT sec_code, sec_name, MIN(trade_date_avail) FROM notices "
        "WHERE trade_date_avail IS NOT NULL "
    )
    p_nm: Tuple = ()
    if truncate_date:
        sql_nm += "AND trade_date_avail <= ? "
        p_nm = (truncate_date,)
    sql_nm += "GROUP BY sec_code, sec_name"
    ord_cache: Dict[str, int] = {}
    for code, sec_name, dt_s in cur.execute(sql_nm, p_nm):
        if code not in valid_codes or not dt_s or len(dt_s) < 10:
            continue
        o = ord_cache.get(dt_s)
        if o is None:
            o = date_to_ord(dt_s)
            ord_cache[dt_s] = o
        cn = clean_stock_name(sec_name)
        if cn:
            prev = name_first_ord[code].get(cn)
            if prev is None or o < prev:
                name_first_ord[code][cn] = o

    # Extract explicit clarification / rumor-denial notices (exclude routine 3-day 20% abnormal vol!)
    sql_db = (
        "SELECT sec_code, trade_date_avail, ann_type, title FROM notices "
        "WHERE trade_date_avail IS NOT NULL AND ("
        "  ann_type LIKE '%澄清%' OR title LIKE '%澄清%' OR title LIKE '%媒体报道%' "
        "  OR title LIKE '%市场传闻%' OR title LIKE '%市场传言%' OR title LIKE '%辟谣%'"
        ")"
    )
    p_db: Tuple = ()
    if truncate_date:
        sql_db += " AND trade_date_avail <= ?"
        p_db = (truncate_date,)

    for code, dt_s, ann_type, title in cur.execute(sql_db, p_db):
        if code not in valid_codes or not dt_s or not title:
            continue
        if any(bad in title for bad in ("澄清剂", "澄清池", "澄清液", "不实施")):
            continue
        o = ord_cache.get(dt_s)
        if o is None:
            o = date_to_ord(dt_s)
            ord_cache[dt_s] = o
        l1_s, _, l1_strict = matcher.match_text(title)
        snip = re.sub(r"\s+", " ", f"[{ann_type or '澄清'}] {title}")[:120]
        matched = [k for k in l1_s if k in l1_strict]
        if matched:
            for l1_i in matched[:2]:
                db_by_code[code].append((o, l1_i, 2, snip))
        else:
            db_by_code[code].append((o, -1, 2, snip))  # -1 => "ALL"
    conn.close()


def _extract_local_window(text: str, code6: str, pit_names: List[str]) -> Tuple[str, str]:
    """Return (positive_window, strict_debunk_window) scoped strictly to this stock's own lines."""
    needles = [code6] + [n for n in pit_names if n]
    lines = text.splitlines()
    pos_parts: List[str] = []
    db_parts: List[str] = []
    n_lines = len(lines)
    for i, line in enumerate(lines):
        if not line:
            continue
        hit_pos = -1
        hit_len = 0
        for nd in needles:
            idx = line.find(nd)
            if idx >= 0:
                hit_pos = idx
                hit_len = len(nd)
                break
        if hit_pos < 0:
            continue
        stripped = line.strip()
        if len(stripped) <= 24 and i + 1 < n_lines:
            nxt = lines[i + 1].strip()
            blk = f"{stripped} {nxt}"[:240]
            pos_parts.append(blk)
            db_parts.append(blk)
        else:
            s = max(0, hit_pos - 50)
            e = min(len(line), hit_pos + hit_len + 170)
            seg = line[s:e]
            pos_parts.append(seg)
            # For debunks on a long multi-stock line, scope even tighter to same sentence/clause
            ds = max(0, hit_pos - 25)
            de = min(len(line), hit_pos + hit_len + 110)
            db_parts.append(line[ds:de])
        if len(pos_parts) >= 12:
            break
    return "\n".join(pos_parts)[:3000], "\n".join(db_parts)[:1500]


def _process_zsxq_chunk(
    rows: List[Tuple[int, int, str, List[str], str]],
) -> Tuple[List[Tuple[str, int, int, int, int, float]], List[Tuple[str, int, int, int, str]]]:
    assert _WORKER_MATCHER is not None and _WORKER_NAME_MAP is not None
    matcher = _WORKER_MATCHER
    name_map = _WORKER_NAME_MAP
    ev_out: List[Tuple[str, int, int, int, int, float]] = []
    db_out: List[Tuple[str, int, int, int, str]] = []

    for pid, o, cat, tickers, txt in rows:
        if not txt or not tickers:
            continue
        n_tk = len(tickers)
        is_risk_cat = cat in ("避雷风险", "risk_alert")
        cat_w = 0.0 if is_risk_cat else (1.15 if cat in ("个股调研", "订单催化", "涨价缺货") else (1.0 if cat == "研报纪要" else 0.85))

        if n_tk <= 2:
            focus_w = 1.0 if n_tk == 1 else 0.80
            sub_txt = txt[:5000]
            if n_tk == 1:
                debunks, denied_l1 = detect_debunks_in_text(sub_txt, matcher, is_qa_doc=False)
                for l1_i, lvl, snip in debunks:
                    db_out.append((tickers[0], o, l1_i, lvl, snip))
            else:
                denied_l1 = set()
                for c6 in tickers:
                    pit_names = [nm for fo, nm in name_map.get(c6, ()) if fo <= o]
                    _, db_loc = _extract_local_window(sub_txt, c6, pit_names)
                    if db_loc:
                        debunks, d_l1 = detect_debunks_in_text(db_loc, matcher, is_qa_doc=False)
                        for l1_i, lvl, snip in debunks:
                            db_out.append((c6, o, l1_i, lvl, snip))
                        denied_l1 |= d_l1
            if cat_w <= 0.0:
                continue
            l1_s, l2_s, l1_strict = matcher.match_text(sub_txt, skip_l1=denied_l1 if denied_l1 else None)
            if not l1_s:
                continue
            tot_l1 = sum(l1_s.values())
            l2_by_l1: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
            for l2_i, sc in l2_s.items():
                l2_by_l1[matcher.l2_to_l1[l2_i]].append((l2_i, sc))
            for l1_i, raw_sc in l1_s.items():
                base_str = min(2.0, 0.75 + 0.55 * math.log1p(raw_sc)) if l1_i in l1_strict else (0.45 if raw_sc >= 0.65 else 0.18)
                w = base_str * focus_w * cat_w * (0.55 + 0.45 * (raw_sc / tot_l1))
                subs = l2_by_l1.get(l1_i)
                for c6 in tickers:
                    if subs:
                        st = sum(v for _, v in subs)
                        for l2_i, sc in subs:
                            ev_out.append((c6, o, pid, l1_i, l2_i, w * (sc / st)))
                    else:
                        ev_out.append((c6, o, pid, l1_i, -1, w))
        else:
            focus_w = min(0.70, 1.8 / math.sqrt(n_tk))
            head = txt[:180]
            head_l1: Dict[int, float] = {}
            head_l2_by_l1: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
            if cat_w > 0.0 and n_tk <= 20 and not ZSXQ_DIGEST_HEAD_RE.search(head):
                hl1, hl2, hstrict = matcher.match_text(head)
                strict_h = {k: v for k, v in hl1.items() if k in hstrict}
                if 1 <= len(strict_h) <= 2:
                    head_l1 = strict_h
                    for l2_i, sc in hl2.items():
                        p_l1 = matcher.l2_to_l1[l2_i]
                        if p_l1 in head_l1:
                            head_l2_by_l1[p_l1].append((l2_i, sc))

            for c6 in tickers:
                pit_names = [nm for fo, nm in name_map.get(c6, ()) if fo <= o]
                loc, db_loc = _extract_local_window(txt, c6, pit_names)
                denied_l1: Set[int] = set()
                if db_loc:
                    debunks, denied_l1 = detect_debunks_in_text(db_loc, matcher, is_qa_doc=False)
                    for l1_i, lvl, snip in debunks:
                        db_out.append((c6, o, l1_i, lvl, snip))
                if cat_w <= 0.0:
                    continue
                comb_l1: Dict[int, float] = defaultdict(float)
                comb_l2: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
                if loc:
                    ll1, ll2, lstrict = matcher.match_text(loc, skip_l1=denied_l1 if denied_l1 else None)
                    tot_loc = sum(ll1.values())
                    if tot_loc > 0.0:
                        loc_l2_by_l1: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
                        for l2_i, sc in ll2.items():
                            loc_l2_by_l1[matcher.l2_to_l1[l2_i]].append((l2_i, sc))
                        for l1_i, raw_sc in ll1.items():
                            base = min(1.8, 0.70 + 0.50 * math.log1p(raw_sc)) if l1_i in lstrict else (0.35 if raw_sc >= 0.65 else 0.14)
                            w = base * focus_w * cat_w * (0.55 + 0.45 * (raw_sc / tot_loc))
                            comb_l1[l1_i] += w
                            subs = loc_l2_by_l1.get(l1_i)
                            if subs:
                                st = sum(v for _, v in subs)
                                for l2_i, sc in subs:
                                    comb_l2[l1_i][l2_i] += w * (sc / st)
                for l1_i in head_l1:
                    if l1_i in denied_l1:
                        continue
                    hw = 0.40 * focus_w * cat_w
                    comb_l1[l1_i] += hw
                    subs = head_l2_by_l1.get(l1_i)
                    if subs:
                        st = sum(v for _, v in subs)
                        for l2_i, sc in subs:
                            comb_l2[l1_i][l2_i] += hw * (sc / st)
                for l1_i, w_tot in comb_l1.items():
                    if comb_l2[l1_i]:
                        for l2_i, lw in comb_l2[l1_i].items():
                            ev_out.append((c6, o, pid, l1_i, l2_i, lw))
                    else:
                        ev_out.append((c6, o, pid, l1_i, -1, w_tot))
    return ev_out, db_out


def extract_zsxq_events(
    matcher: TaxonomyMatcher,
    valid_codes: Set[str],
    truncate_date: Optional[str],
    name_first_ord: Dict[str, Dict[str, int]],
    db_by_code: Dict[str, List[Tuple[int, int, int, str]]],
    workers: int,
    tax_path: Path = TAXONOMY_PATH,
) -> Tuple[Dict[str, List[Tuple[int, int, int, int, float]]], int]:
    """Extract 2025-02..2026-12 ZSXQ buyer/research events strictly <= truncate_date."""
    df = pd.read_parquet(
        ZSXQ_PATH,
        columns=[
            "date", "is_empty_or_ad", "is_recap", "category",
            "pit_listed_tickers", "n_pit_tickers", "full_clean_text",
        ],
    )
    mask = (~df["is_empty_or_ad"].fillna(False)) & (~df["is_recap"].fillna(False)) & (df["n_pit_tickers"].fillna(0) > 0)
    if truncate_date:
        mask = mask & (df["date"] <= truncate_date)
    df = df.loc[mask]
    if len(df) == 0:
        return defaultdict(list), 0

    # Prepare PIT name_map: code6 -> list of (first_seen_ord, clean_name) sorted by length desc
    pit_name_map: Dict[str, List[Tuple[int, str]]] = {}
    for c6, nmap in name_first_ord.items():
        pit_name_map[c6] = sorted(((fo, nm) for nm, fo in nmap.items()), key=lambda x: (-len(x[1]), x[0], x[1]))

    # Same-day dedup strictly within the same date (zero cross-day lookahead!)
    ord_cache: Dict[str, int] = {}
    seen_same_day: Set[Tuple[int, str, str]] = set()
    chunks: List[List[Tuple[int, int, str, List[str], str]]] = []
    buf: List[Tuple[int, int, str, List[str], str]] = []
    post_rows_kept = 0

    for dt_s, cat, tk_str, txt in zip(
        df["date"], df["category"], df["pit_listed_tickers"], df["full_clean_text"]
    ):
        if not dt_s or not tk_str or not txt:
            continue
        dt10 = str(dt_s)[:10]
        o = ord_cache.get(dt10)
        if o is None:
            o = date_to_ord(dt10)
            ord_cache[dt10] = o
        raw_tks = [t.strip() for t in str(tk_str).split(",") if t.strip() in valid_codes]
        if not raw_tks:
            continue
        # Deduplicate per (date, code6, head64) strictly within same day
        head64 = str(txt)[:64]
        dedup_tks: List[str] = []
        for c6 in dict.fromkeys(raw_tks):
            key = (o, c6, head64)
            if key not in seen_same_day:
                seen_same_day.add(key)
                dedup_tks.append(c6)
        if not dedup_tks:
            continue
        post_rows_kept += 1
        buf.append((post_rows_kept, o, str(cat or ""), dedup_tks, str(txt)))
        if len(buf) >= 2500:
            chunks.append(buf)
            buf = []
    if buf:
        chunks.append(buf)

    zsxq_by_code: Dict[str, List[Tuple[int, int, int, int, float]]] = defaultdict(list)
    if not chunks:
        return zsxq_by_code, 0

    if workers <= 1:
        global _WORKER_MATCHER, _WORKER_NAME_MAP
        _WORKER_MATCHER = matcher
        _WORKER_NAME_MAP = pit_name_map
        results = [_process_zsxq_chunk(c) for c in chunks]
    else:
        with mp.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(str(tax_path), pit_name_map),
        ) as pool:
            results = pool.map(_process_zsxq_chunk, chunks)

    for ev_list, db_list in results:
        for code6, o, pid, l1_i, l2_i, w in ev_list:
            zsxq_by_code[code6].append((o, pid, l1_i, l2_i, w))
        for code6, o, l1_i, lvl, snip in db_list:
            db_by_code[code6].append((o, l1_i, lvl, snip))
    return zsxq_by_code, post_rows_kept


def _noisy_or_score(m_sc: float, ir_sc: float, z_sc: float) -> float:
    p_m = (m_sc / 100.0) * 0.72
    p_i = (ir_sc / 100.0) * 0.78
    p_z = (z_sc / 100.0) * 0.88
    return 100.0 * (1.0 - (1.0 - p_m) * (1.0 - p_i) * (1.0 - p_z))


def score_stock_slices(
    code6: str,
    trade_first: int,
    trade_ords: np.ndarray,
    as_of_dates: List[str],
    as_of_ords: List[int],
    matcher: TaxonomyMatcher,
    mainop_ev: List[Tuple[int, str, int, int, float]],
    ir_ev: List[Tuple[int, int, int, float, int]],
    zsxq_ev: List[Tuple[int, int, int, int, float]],
    debunk_ev: List[Tuple[int, int, int, str]],
    ev_rows_out: List[tuple],
    db_rows_out: List[tuple],
) -> None:
    """Score one stock across all active monthly as_of_dates strictly using events <= T."""
    mainop_ev.sort()
    ir_ev.sort()
    zsxq_ev.sort()
    debunk_ev.sort()

    m_ords = [x[0] for x in mainop_ev]
    ir_ords = [x[0] for x in ir_ev]
    z_ords = [x[0] for x in zsxq_ev]
    d_ords = [x[0] for x in debunk_ev]

    for as_of_str, T in zip(as_of_dates, as_of_ords):
        if trade_first > T:
            continue
        pos = int(np.searchsorted(trade_ords, T, side="right")) - 1
        if pos < 0 or (T - int(trade_ords[pos])) > 240:
            continue

        # 1. MAINOP in [T - 730, T]
        m_hi = bisect.bisect_right(m_ords, T)
        m_lo = bisect.bisect_left(m_ords, T - 730, 0, m_hi)
        m_l1_rpt: Dict[Tuple[int, str], Tuple[int, float]] = {}
        m_l2_rpt: Dict[Tuple[int, int, str], Tuple[int, float]] = {}
        m_l1_newest: Dict[int, int] = {}
        m_l2_newest: Dict[int, int] = {}
        m_90_l1: Dict[int, float] = defaultdict(float)
        m_prior_l1: Dict[int, float] = defaultdict(float)
        for idx in range(m_lo, m_hi):
            o, rpt, l1_i, l2_i, w = mainop_ev[idx]
            age = T - o
            prev = m_l1_rpt.get((l1_i, rpt))
            m_l1_rpt[(l1_i, rpt)] = (o, min(2.5, (prev[1] if prev else 0.0) + w))
            if o > m_l1_newest.get(l1_i, -1):
                m_l1_newest[l1_i] = o
            if age <= 90:
                m_90_l1[l1_i] += w
            elif age <= 365:
                m_prior_l1[l1_i] += w
            if l2_i >= 0:
                p2 = m_l2_rpt.get((l1_i, l2_i, rpt))
                m_l2_rpt[(l1_i, l2_i, rpt)] = (o, min(2.5, (p2[1] if p2 else 0.0) + w))
                if o > m_l2_newest.get(l2_i, -1):
                    m_l2_newest[l2_i] = o

        mainop_l1_sc: Dict[int, float] = {}
        m_l1_acc: Dict[int, float] = defaultdict(float)
        for (l1_i, _), (o, w) in m_l1_rpt.items():
            m_l1_acc[l1_i] += w * math.exp(-LN2 * (T - o) / 365.0)
        for l1_i, raw in m_l1_acc.items():
            mult = 1.25 if (T - m_l1_newest[l1_i]) <= 270 else 0.75
            mainop_l1_sc[l1_i] = 100.0 * (1.0 - math.exp(-(raw * mult) / 2.2))

        mainop_l2_sc: Dict[int, float] = {}
        m_l2_acc: Dict[int, float] = defaultdict(float)
        for (_, l2_i, _), (o, w) in m_l2_rpt.items():
            m_l2_acc[l2_i] += w * math.exp(-LN2 * (T - o) / 365.0)
        for l2_i, raw in m_l2_acc.items():
            mult = 1.25 if (T - m_l2_newest[l2_i]) <= 270 else 0.75
            mainop_l2_sc[l2_i] = 100.0 * (1.0 - math.exp(-(raw * mult) / 2.2))

        # 2. IR QA + IR_CONCEPT in [T - 365, T] (dedup same-day across sources by taking max)
        ir_hi = bisect.bisect_right(ir_ords, T)
        ir_lo = bisect.bisect_left(ir_ords, T - 365, 0, ir_hi)
        ir_l1_day_src: Dict[Tuple[int, int, int], float] = defaultdict(float)
        ir_l2_day_src: Dict[Tuple[int, int, int], float] = defaultdict(float)
        for idx in range(ir_lo, ir_hi):
            o, l1_i, l2_i, w, src_f = ir_ev[idx]
            ir_l1_day_src[(o, l1_i, src_f)] += w
            if l2_i >= 0:
                ir_l2_day_src[(o, l2_i, src_f)] += w

        ir_l1_day: Dict[Tuple[int, int], float] = {}
        for (o, l1_i, _), w in ir_l1_day_src.items():
            prev = ir_l1_day.get((o, l1_i), 0.0)
            if w > prev:
                ir_l1_day[(o, l1_i)] = w
        ir_l2_day: Dict[Tuple[int, int], float] = {}
        for (o, l2_i, _), w in ir_l2_day_src.items():
            prev = ir_l2_day.get((o, l2_i), 0.0)
            if w > prev:
                ir_l2_day[(o, l2_i)] = w

        ir_l1_90_cnt: Dict[int, int] = defaultdict(int)
        ir_l1_180_cnt: Dict[int, int] = defaultdict(int)
        ir_l1_90_w: Dict[int, float] = defaultdict(float)
        ir_l1_prior_w: Dict[int, float] = defaultdict(float)
        ir_l1_dec: Dict[int, float] = defaultdict(float)
        for (o, l1_i), w in ir_l1_day.items():
            age = T - o
            dec = w * math.exp(-LN2 * age / 90.0)
            ir_l1_dec[l1_i] += dec
            if age <= 90:
                ir_l1_90_w[l1_i] += w
                if w >= 0.30:
                    ir_l1_90_cnt[l1_i] += 1
            else:
                ir_l1_prior_w[l1_i] += w
            if age <= 180 and w >= 0.30:
                ir_l1_180_cnt[l1_i] += 1

        ir_l1_sc: Dict[int, float] = {}
        for l1_i, dec in ir_l1_dec.items():
            eff = dec * (1.0 + 0.25 * (ir_l1_90_w[l1_i] / (dec + 0.5)))
            ir_l1_sc[l1_i] = 100.0 * (1.0 - math.exp(-eff / 3.2))

        ir_l2_90_cnt: Dict[int, int] = defaultdict(int)
        ir_l2_180_cnt: Dict[int, int] = defaultdict(int)
        ir_l2_90_w: Dict[int, float] = defaultdict(float)
        ir_l2_dec: Dict[int, float] = defaultdict(float)
        for (o, l2_i), w in ir_l2_day.items():
            age = T - o
            ir_l2_dec[l2_i] += w * math.exp(-LN2 * age / 90.0)
            if age <= 90:
                ir_l2_90_w[l2_i] += w
                if w >= 0.20:
                    ir_l2_90_cnt[l2_i] += 1
            if age <= 180 and w >= 0.20:
                ir_l2_180_cnt[l2_i] += 1
        ir_l2_sc: Dict[int, float] = {}
        for l2_i, dec in ir_l2_dec.items():
            eff = dec * (1.0 + 0.25 * (ir_l2_90_w[l2_i] / (dec + 0.5)))
            ir_l2_sc[l2_i] = 100.0 * (1.0 - math.exp(-eff / 3.2))

        # 3. ZSXQ in [T - 270, T] (strictly 0 before 2025-02-13)
        z_hi = bisect.bisect_right(z_ords, T)
        z_lo = bisect.bisect_left(z_ords, T - 270, 0, z_hi)
        z_l1_post: Dict[Tuple[int, int, int], float] = defaultdict(float)
        z_l2_post: Dict[Tuple[int, int, int], float] = defaultdict(float)
        for idx in range(z_lo, z_hi):
            o, pid, l1_i, l2_i, w = zsxq_ev[idx]
            z_l1_post[(o, pid, l1_i)] += w
            if l2_i >= 0:
                z_l2_post[(o, pid, l2_i)] += w

        z_l1_90_cnt: Dict[int, int] = defaultdict(int)
        z_l1_180_cnt: Dict[int, int] = defaultdict(int)
        z_l1_90_w: Dict[int, float] = defaultdict(float)
        z_l1_prior_w: Dict[int, float] = defaultdict(float)
        z_l1_dec: Dict[int, float] = defaultdict(float)
        for (o, _, l1_i), w in z_l1_post.items():
            age = T - o
            z_l1_dec[l1_i] += w * math.exp(-LN2 * age / 45.0)
            if age <= 90:
                z_l1_90_w[l1_i] += w
                if w >= 0.25:
                    z_l1_90_cnt[l1_i] += 1
            else:
                z_l1_prior_w[l1_i] += w
            if age <= 180 and w >= 0.25:
                z_l1_180_cnt[l1_i] += 1

        z_tot_dec = sum(z_l1_dec.values())
        z_l1_share: Dict[int, float] = {}
        z_l1_sc: Dict[int, float] = {}
        if z_tot_dec > 0.0:
            for l1_i, dec in z_l1_dec.items():
                sh = dec / z_tot_dec
                z_l1_share[l1_i] = sh
                vol = 100.0 * (1.0 - math.exp(-math.log1p(dec) / 1.75))
                sc = vol * (0.35 + 0.65 * sh)
                if sh < 0.12:
                    sc *= (sh / 0.12) ** 1.35
                z_l1_sc[l1_i] = sc

        z_l2_90_cnt: Dict[int, int] = defaultdict(int)
        z_l2_180_cnt: Dict[int, int] = defaultdict(int)
        z_l2_dec: Dict[int, float] = defaultdict(float)
        for (o, _, l2_i), w in z_l2_post.items():
            age = T - o
            z_l2_dec[l2_i] += w * math.exp(-LN2 * age / 45.0)
            if age <= 90 and w >= 0.20:
                z_l2_90_cnt[l2_i] += 1
            if age <= 180 and w >= 0.20:
                z_l2_180_cnt[l2_i] += 1
        z_l2_sc: Dict[int, float] = {}
        if z_tot_dec > 0.0:
            for l2_i, dec in z_l2_dec.items():
                p_l1 = matcher.l2_to_l1[l2_i]
                sh = z_l1_share.get(p_l1, 0.0)
                vol = 100.0 * (1.0 - math.exp(-math.log1p(dec) / 1.75))
                sc = vol * (0.35 + 0.65 * sh)
                if sh < 0.12:
                    sc *= (sh / 0.12) ** 1.35
                z_l2_sc[l2_i] = sc

        # 4. Fuse L1 scores, shift_90d, fund_share, Top-5 L1 & Top-1..2 L2
        cand_l1 = set(mainop_l1_sc) | set(ir_l1_sc) | set(z_l1_sc)
        if cand_l1:
            rec90 = {k: ir_l1_90_w[k] + 1.5 * z_l1_90_w[k] + 0.5 * m_90_l1[k] for k in cand_l1}
            pri1y = {k: ir_l1_prior_w[k] + 1.5 * z_l1_prior_w[k] + 0.5 * m_prior_l1[k] for k in cand_l1}
            tot90 = sum(rec90.values())
            tot1y = sum(pri1y.values())

            l1_fused: Dict[int, float] = {}
            l1_shift: Dict[int, float] = {}
            for l1_i in cand_l1:
                m_sc = mainop_l1_sc.get(l1_i, 0.0)
                i_sc = ir_l1_sc.get(l1_i, 0.0)
                z_sc = z_l1_sc.get(l1_i, 0.0)
                raw_f = _noisy_or_score(m_sc, i_sc, z_sc)
                sh90 = (rec90[l1_i] / tot90) if tot90 > 0.0 else 0.0
                sh1y = (pri1y[l1_i] / tot1y) if tot1y > 0.0 else 0.0
                shift = (sh90 - sh1y) if tot90 > 0.0 else 0.0
                if shift > 0.25 and (ir_l1_90_cnt[l1_i] + z_l1_90_cnt[l1_i]) >= 2:
                    raw_f = min(100.0, raw_f + min(8.0, 10.0 * shift))
                if raw_f >= 5.0:
                    l1_fused[l1_i] = raw_f
                    l1_shift[l1_i] = shift

            if l1_fused:
                tot_f = sum(l1_fused.values())
                top_l1s = sorted(l1_fused.keys(), key=lambda k: (-l1_fused[k], matcher.l1_ids[k]))[:5]
                for l1_i in top_l1s:
                    f_sc = l1_fused[l1_i]
                    f_sh = f_sc / tot_f
                    f_shift = l1_shift[l1_i]
                    subs = matcher.l1_subsectors[l1_i]
                    l2_cands: List[Tuple[float, int]] = []
                    for l2_i in subs:
                        sc2 = _noisy_or_score(mainop_l2_sc.get(l2_i, 0.0), ir_l2_sc.get(l2_i, 0.0), z_l2_sc.get(l2_i, 0.0))
                        if sc2 > 0.0:
                            l2_cands.append((sc2, l2_i))
                    l2_cands.sort(key=lambda x: (-x[0], matcher.l2_ids[x[1]]))
                    best_l2 = l2_cands[0][1] if l2_cands else matcher.l1_default_l2[l1_i]
                    ev_rows_out.append((
                        as_of_str, code6, matcher.l1_ids[l1_i], matcher.l1_names[l1_i],
                        matcher.l2_ids[best_l2], matcher.l2_names[best_l2],
                        mainop_l1_sc.get(l1_i, 0.0), ir_l1_90_cnt[l1_i], ir_l1_180_cnt[l1_i],
                        ir_l1_sc.get(l1_i, 0.0), z_l1_90_cnt[l1_i], z_l1_180_cnt[l1_i],
                        z_l1_share.get(l1_i, 0.0), z_l1_sc.get(l1_i, 0.0), f_sh, f_shift, f_sc,
                    ))
                    if len(l2_cands) >= 2 and l2_cands[1][0] >= 15.0 and l2_cands[1][0] >= 0.45 * l2_cands[0][0]:
                        sec_sc, sec_l2 = l2_cands[1]
                        sec_f = min(0.95 * f_sc, sec_sc)
                        ev_rows_out.append((
                            as_of_str, code6, matcher.l1_ids[l1_i], matcher.l1_names[l1_i],
                            matcher.l2_ids[sec_l2], matcher.l2_names[sec_l2],
                            mainop_l2_sc.get(sec_l2, 0.0), ir_l2_90_cnt[sec_l2], ir_l2_180_cnt[sec_l2],
                            ir_l2_sc.get(sec_l2, 0.0), z_l2_90_cnt[sec_l2], z_l2_180_cnt[sec_l2],
                            z_l1_share.get(l1_i, 0.0), z_l2_sc.get(sec_l2, 0.0), f_sh, f_shift, sec_f,
                        ))

        # 5. Active debunk flags in [T - 365, T]
        d_hi = bisect.bisect_right(d_ords, T)
        d_lo = bisect.bisect_left(d_ords, T - 365, 0, d_hi)
        if d_hi > d_lo:
            # Per l1_i (-1 == "ALL"): pick strongest active debunk (penalty desc, date desc)
            best_db: Dict[int, Tuple[float, int, int, str]] = {}
            for idx in range(d_lo, d_hi):
                o, l1_i, lvl, snip = debunk_ev[idx]
                age = T - o
                if l1_i == -1 and age > 120:
                    continue
                decay = 1.0 if age <= 90 else (0.65 if age <= 180 else 0.35)
                base_p = (12.0 if l1_i == -1 else 32.0) if lvl == 2 else 10.0
                pen = base_p * decay
                # Attenuate stale debunk by 0.5x if strong NEW positive evidence arrived strictly AFTER o
                if l1_i >= 0 and age > 7:
                    pos_after = 0
                    for j in range(bisect.bisect_right(z_ords, o), z_hi):
                        if zsxq_ev[j][2] == l1_i and zsxq_ev[j][4] >= 0.35:
                            pos_after += 1
                    for j in range(bisect.bisect_right(m_ords, o), m_hi):
                        if mainop_ev[j][2] == l1_i:
                            pos_after += 2
                    if pos_after >= 3:
                        pen *= 0.5
                pen = min(40.0, max(0.0, pen))
                prev = best_db.get(l1_i)
                if prev is None or (pen, o, lvl, snip) > (prev[0], prev[2], prev[1], prev[3]):
                    best_db[l1_i] = (pen, lvl, o, snip)
            for l1_i in sorted(best_db.keys()):
                pen, lvl, o, snip = best_db[l1_i]
                if pen < 1.0:
                    continue
                l1_str = "ALL" if l1_i < 0 else matcher.l1_ids[l1_i]
                db_rows_out.append((as_of_str, code6, l1_str, lvl, pen, ord_to_date(o), snip[:120]))


EVIDENCE_SCHEMA = pa.schema([
    ("as_of_date", pa.string()),
    ("code6", pa.string()),
    ("l1_id", pa.string()),
    ("l1_name", pa.string()),
    ("l2_id", pa.string()),
    ("l2_name", pa.string()),
    ("mainop_hit_score", pa.float32()),
    ("ir_qa_90d_hits", pa.int32()),
    ("ir_qa_180d_hits", pa.int32()),
    ("ir_qa_decay_score", pa.float32()),
    ("zsxq_90d_hits", pa.int32()),
    ("zsxq_180d_hits", pa.int32()),
    ("zsxq_share", pa.float32()),
    ("zsxq_score", pa.float32()),
    ("fund_share", pa.float32()),
    ("fund_shift_90d", pa.float32()),
    ("fund_score", pa.float32()),
])

DEBUNK_SCHEMA = pa.schema([
    ("as_of_date", pa.string()),
    ("code6", pa.string()),
    ("l1_id", pa.string()),
    ("debunk_level", pa.int8()),
    ("debunk_penalty", pa.float32()),
    ("latest_notice_date", pa.string()),
    ("debunk_snippet", pa.string()),
])


def _rows_to_table(rows: List[tuple], schema: pa.Schema) -> pa.Table:
    if not rows:
        return pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)
    cols = list(zip(*rows))
    arrays = []
    for col_data, field in zip(cols, schema):
        if pa.types.is_floating(field.type):
            arrays.append(pa.array(np.asarray(col_data, dtype=np.float32), type=field.type))
        elif field.type == pa.int8():
            arrays.append(pa.array(np.asarray(col_data, dtype=np.int8), type=field.type))
        elif field.type == pa.int32():
            arrays.append(pa.array(np.asarray(col_data, dtype=np.int32), type=field.type))
        else:
            arrays.append(pa.array(col_data, type=field.type))
    return pa.Table.from_arrays(arrays, schema=schema)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Pillar 1 5y strict PIT evidence & debunk flags.")
    parser.add_argument("--truncate-date", type=str, default=None, help="Hard PIT truncation YYYY-MM-DD")
    parser.add_argument("--out-dir", type=str, default=str(BASE_DIR), help="Output directory")
    parser.add_argument("--taxonomy", type=str, default=str(TAXONOMY_PATH), help="Taxonomy JSON path")
    parser.add_argument("--workers", type=int, default=4, help="Multiprocessing workers")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tax_path = Path(args.taxonomy)
    trunc = args.truncate_date

    print(f"[pillar1] start truncate_date={trunc} out_dir={out_dir} taxonomy={tax_path.name} workers={args.workers}", flush=True)
    matcher = TaxonomyMatcher(tax_path)
    print(f"[pillar1] taxonomy loaded: L1={len(matcher.l1_ids)} L2={len(matcher.l2_ids)} ({time.time()-t0:.2f}s)", flush=True)

    as_of_dates, as_of_ords, stock_dates = load_calendar_and_universe(trunc)
    valid_codes = set(stock_dates.keys())
    print(f"[pillar1] calendar={len(as_of_dates)} ({as_of_dates[0]}..{as_of_dates[-1]}), universe={len(valid_codes)} ({time.time()-t0:.2f}s)", flush=True)

    mainop_by_code, ir_concept_by_code, name_first_ord = extract_concept_business(matcher, valid_codes, trunc)
    print(f"[pillar1] concept_biz done: mainop_codes={len(mainop_by_code)} ir_concept_codes={len(ir_concept_by_code)} ({time.time()-t0:.2f}s)", flush=True)

    ir_qa_by_code, db_by_code = extract_ir_qa_db(matcher, valid_codes, trunc, name_first_ord, args.workers, tax_path)
    print(f"[pillar1] ir_qa done: codes={len(ir_qa_by_code)} debunk_codes={len(db_by_code)} ({time.time()-t0:.2f}s)", flush=True)

    extract_notices_debunks(matcher, valid_codes, trunc, name_first_ord, db_by_code)
    print(f"[pillar1] notices done: debunk_codes={len(db_by_code)} ({time.time()-t0:.2f}s)", flush=True)

    zsxq_by_code, n_zsxq_posts = extract_zsxq_events(matcher, valid_codes, trunc, name_first_ord, db_by_code, args.workers, tax_path)
    print(f"[pillar1] zsxq done: posts={n_zsxq_posts} codes={len(zsxq_by_code)} ({time.time()-t0:.2f}s)", flush=True)

    # Stream per-stock scoring to atomic zstd parquet files (peak RAM < 400MB)
    ev_path = out_dir / "evidence_pillar1_pit.parquet"
    db_path = out_dir / "debunk_flags_pit.parquet"
    ev_tmp = out_dir / ".evidence_pillar1_pit.parquet.tmp"
    db_tmp = out_dir / ".debunk_flags_pit.parquet.tmp"

    ev_writer = pq.ParquetWriter(ev_tmp, EVIDENCE_SCHEMA, compression="zstd")
    db_writer = pq.ParquetWriter(db_tmp, DEBUNK_SCHEMA, compression="zstd")
    ev_buf: List[tuple] = []
    db_buf: List[tuple] = []
    ev_total = 0
    db_total = 0
    codes_with_ev = 0
    codes_with_db = 0

    for code6 in sorted(valid_codes):
        trade_first, trade_ords = stock_dates[code6]
        m_ev = mainop_by_code.pop(code6, [])
        ir_list: List[Tuple[int, int, int, float, int]] = []
        for o, l1_i, l2_i, w in ir_qa_by_code.pop(code6, []):
            ir_list.append((o, l1_i, l2_i, w, 0))
        for o, l1_i, l2_i, w in ir_concept_by_code.pop(code6, []):
            ir_list.append((o, l1_i, l2_i, w, 1))
        z_ev = zsxq_by_code.pop(code6, [])
        d_ev = db_by_code.pop(code6, [])
        if not m_ev and not ir_list and not z_ev and not d_ev:
            continue

        prev_ev = len(ev_buf)
        prev_db = len(db_buf)
        score_stock_slices(
            code6, trade_first, trade_ords, as_of_dates, as_of_ords, matcher,
            m_ev, ir_list, z_ev, d_ev, ev_buf, db_buf,
        )
        if len(ev_buf) > prev_ev:
            codes_with_ev += 1
        if len(db_buf) > prev_db:
            codes_with_db += 1

        if len(ev_buf) >= 120000:
            ev_writer.write_table(_rows_to_table(ev_buf, EVIDENCE_SCHEMA))
            ev_total += len(ev_buf)
            ev_buf.clear()
        if len(db_buf) >= 50000:
            db_writer.write_table(_rows_to_table(db_buf, DEBUNK_SCHEMA))
            db_total += len(db_buf)
            db_buf.clear()

    if ev_buf or ev_total == 0:
        ev_writer.write_table(_rows_to_table(ev_buf, EVIDENCE_SCHEMA))
        ev_total += len(ev_buf)
    if db_buf or db_total == 0:
        db_writer.write_table(_rows_to_table(db_buf, DEBUNK_SCHEMA))
        db_total += len(db_buf)
    ev_writer.close()
    db_writer.close()
    os.replace(ev_tmp, ev_path)
    os.replace(db_tmp, db_path)
    print(
        f"[pillar1] DONE in {time.time()-t0:.2f}s | evidence={ev_total:,} rows ({codes_with_ev} codes) | "
        f"debunk={db_total:,} rows ({codes_with_db} codes)",
        flush=True,
    )


if __name__ == "__main__":
    main()

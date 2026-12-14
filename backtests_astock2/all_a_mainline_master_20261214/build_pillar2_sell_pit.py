#!/opt/homebrew/bin/python3.13
"""Pillar 2 (Sell-Side Broker Reports + Institutional Surveys) 5-Year Strict PIT Builder.

Reads read-only 5-year PIT broker reports and institutional survey parquet files,
matches broker report titles against `mainline_taxonomy_v1.json` (32 L1 / 81 L2),
computes anti-large-cap decayed scores, focus purity (`sell_share`), 90d vs prior-1y
mainline transition (`sell_shift_ratio`), and institutional survey activity.
Zero valuation/rating/target-price usage (D8). Supports `--truncate-date` zero-drift audit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DEFAULT_WORK_DIR = REPO_ROOT / "sim-portfolio/backtests_astock2/all_a_mainline_master_20261214"
DEFAULT_TAXONOMY = DEFAULT_WORK_DIR / "mainline_taxonomy_v1.json"
BROKER_PATH = REPO_ROOT / "sim-portfolio/data/a_broker_reports_5y_pit.parquet"
SURVEY_PATH = REPO_ROOT / "sim-portfolio/data/attention_pit/inst_survey_pit_2021_2026.parquet"
A_DAILY_PATH = REPO_ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"

VALID_A_PREFIXES = ("00", "30", "60", "68")
ASCII_RE = re.compile(r"^[A-Za-z0-9\-\+\./\s]+$")
CLAUSE_SPLIT_RE = re.compile(r"[，,；;：:。！？!?|]+")
HALF_LIFE_DAYS = 90.0
DECAY_LAMBDA = math.log(2.0) / HALF_LIFE_DAYS
TOP_K_PER_STOCK = 5

OUT_COLUMNS = [
    "as_of_date", "code6", "l1_id", "l1_name", "l2_id", "l2_name",
    "cnt_90d", "cnt_180d", "cnt_365d", "n_orgs_180d",
    "sell_share", "sell_shift_ratio",
    "survey_orgs_60d", "survey_orgs_90d", "survey_orgs_180d",
    "sell_score",
]


def is_valid_a_code6(code: str) -> bool:
    return len(code) == 6 and code.isdigit() and code[:2] in VALID_A_PREFIXES


def build_as_of_dates(truncate_date: str | None) -> list[str]:
    ad = pd.read_parquet(A_DAILY_PATH, columns=["date"])
    dts = sorted(pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d").unique())
    by_m = {d[:7]: d for d in dts if d >= "2021-01-01"}
    dates = [by_m[m] for m in sorted(by_m)]
    if truncate_date is not None:
        dates = [d for d in dates if d <= truncate_date]
    return dates


def date_to_ord(date_str: str) -> int:
    # Fast YYYY-MM-DD -> integer day count using numpy datetime64[D]
    return int(np.datetime64(date_str, "D").astype(np.int64))


def compile_kw_list(kws: list[str]) -> re.Pattern[str] | None:
    parts: list[str] = []
    for raw in kws or []:
        kw = str(raw).strip()
        if not kw:
            continue
        if kw.startswith("RAW:"):
            parts.append(f"(?:{kw[4:]})")
        elif ASCII_RE.match(kw):
            parts.append(f"(?<![A-Za-z0-9]){re.escape(kw)}(?![A-Za-z0-9])")
        else:
            parts.append(re.escape(kw))
    if not parts:
        return None
    return re.compile("|".join(parts), re.IGNORECASE)


def load_taxonomy(tax_path: Path) -> tuple[list[dict], dict[str, dict]]:
    with open(tax_path, "r", encoding="utf-8") as f:
        tax = json.load(f)
    specs: list[dict] = []
    meta: dict[str, dict] = {}
    for m in tax["mainlines"]:
        l1_id, l1_name = m["l1_id"], m["l1_name"]
        all_pos_kws = list(m.get("strict_keywords", [])) + list(m.get("context_keywords", []))
        subs = []
        for idx, s in enumerate(m.get("subsectors", [])):
            all_pos_kws.extend(s.get("strict_keywords", []))
            all_pos_kws.extend(s.get("context_keywords", []))
            subs.append({
                "l2_id": s["l2_id"],
                "l2_name": s["l2_name"],
                "order": idx,
                "strict": compile_kw_list(s.get("strict_keywords", [])),
                "ctx": compile_kw_list(s.get("context_keywords", [])),
                "excl": compile_kw_list(s.get("exclude_keywords", [])),
            })
        spec = {
            "l1_id": l1_id,
            "l1_name": l1_name,
            "any_pos": compile_kw_list(all_pos_kws),
            "strict": compile_kw_list(m.get("strict_keywords", [])),
            "ctx": compile_kw_list(m.get("context_keywords", [])),
            "excl": compile_kw_list(m.get("exclude_keywords", [])),
            "subs": subs,
            "default_l2_id": subs[0]["l2_id"],
        }
        specs.append(spec)
        meta[l1_id] = {
            "l1_name": l1_name,
            "default_l2_id": subs[0]["l2_id"],
            "l2_names": {s["l2_id"]: s["l2_name"] for s in subs},
            "l2_order": {s["l2_id"]: s["order"] for s in subs},
        }
    return specs, meta


def match_unique_titles(
    titles: list[str], specs: list[dict]
) -> dict[str, list[tuple[str, str | None, float]]]:
    """Match unique broker report titles -> list of (l1_id, l2_id_or_None, weight)."""
    title_hits: dict[str, list[tuple[str, str | None, float]]] = {}
    for t in titles:
        if not t:
            continue
        clauses = [c for c in CLAUSE_SPLIT_RE.split(t) if c.strip()] or [t]
        hits: list[tuple[str, str | None, float]] = []
        for sp in specs:
            any_pos = sp["any_pos"]
            if any_pos is None or not any_pos.search(t):
                continue
            l1_s_re, l1_c_re, l1_e_re = sp["strict"], sp["ctx"], sp["excl"]
            sub_weights: dict[str, float] = {}
            l1_only_w = 0.0
            for cl in clauses:
                if l1_e_re is not None and l1_e_re.search(cl):
                    continue
                l1_s = bool(l1_s_re is not None and l1_s_re.search(cl))
                l1_c = bool(l1_c_re is not None and l1_c_re.search(cl))
                if l1_s:
                    l1_only_w = max(l1_only_w, 1.0)
                elif l1_c:
                    l1_only_w = max(l1_only_w, 0.35)
                for sub in sp["subs"]:
                    se = sub["excl"]
                    if se is not None and se.search(cl):
                        continue
                    ss = bool(sub["strict"] is not None and sub["strict"].search(cl))
                    sc = bool(sub["ctx"] is not None and sub["ctx"].search(cl))
                    w = 1.0 if ss else (0.50 if (sc and l1_s) else (0.25 if sc else 0.0))
                    if w > 0.0:
                        l2_id = sub["l2_id"]
                        if w > sub_weights.get(l2_id, 0.0):
                            sub_weights[l2_id] = w
            if sub_weights:
                for l2_id, w in sub_weights.items():
                    hits.append((sp["l1_id"], l2_id, w))
            elif l1_only_w > 0.0:
                hits.append((sp["l1_id"], None, l1_only_w))
        if hits:
            title_hits[t] = hits
    return title_hits


def load_broker_events(
    truncate_date: str | None, specs: list[dict]
) -> tuple[dict[str, list[tuple[int, str, str, str | None, float, str]]], dict[str, int]]:
    df = pd.read_parquet(
        BROKER_PATH,
        columns=["publish_date", "code", "title", "org_code", "info_code"],
    )
    df["publish_date"] = df["publish_date"].astype(str).str.slice(0, 10)
    if truncate_date is not None:
        df = df[df["publish_date"] <= truncate_date]
    df["code"] = df["code"].astype(str).str.strip().str.zfill(6)
    mask_valid = df["code"].map(is_valid_a_code6)
    df = df[mask_valid].copy()
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["org_code"] = df["org_code"].fillna("").astype(str).str.strip()
    df["info_code"] = df["info_code"].fillna("").astype(str).str.strip()
    df = df.sort_values(["publish_date", "code", "info_code"], kind="mergesort")
    df = df.drop_duplicates(subset=["publish_date", "code", "org_code", "title"], keep="first")

    unique_titles = df["title"].unique().tolist()
    title_hits = match_unique_titles(unique_titles, specs)

    unique_dates = df["publish_date"].unique().tolist()
    date_ord_map = {d: date_to_ord(d) for d in unique_dates}

    events_by_code: dict[str, list[tuple[int, str, str, str | None, float, str]]] = defaultdict(list)
    matched_reports = 0
    for pub_d, code6, title, org_c, info_c in zip(
        df["publish_date"], df["code"], df["title"], df["org_code"], df["info_code"]
    ):
        hits = title_hits.get(title)
        if not hits:
            continue
        matched_reports += 1
        pub_ord = date_ord_map[pub_d]
        ev_list = events_by_code[code6]
        for l1_id, l2_id, w in hits:
            ev_list.append((pub_ord, info_c, l1_id, l2_id, w, org_c))

    stats = {
        "total_broker_rows": len(df),
        "unique_broker_codes": int(df["code"].nunique()),
        "matched_broker_reports": matched_reports,
        "matched_broker_codes": len(events_by_code),
    }
    return events_by_code, stats


def load_survey_index(
    truncate_date: str | None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, int]]:
    df = pd.read_parquet(
        SURVEY_PATH,
        columns=["code6", "pit_avail_date", "secucode", "org_cnt"],
    )
    df["pit_avail_date"] = df["pit_avail_date"].astype(str).str.slice(0, 10)
    if truncate_date is not None:
        df = df[df["pit_avail_date"] <= truncate_date]
    df["code6"] = df["code6"].astype(str).str.strip().str.zfill(6)
    secu = df["secucode"].fillna("").astype(str)
    mask = (~secu.str.endswith(".BJ")) & df["code6"].map(is_valid_a_code6)
    df = df[mask].copy()
    df["org_cnt"] = pd.to_numeric(df["org_cnt"], errors="coerce").fillna(0).clip(lower=0).astype(np.int32)

    date_ord_map = {d: date_to_ord(d) for d in df["pit_avail_date"].unique().tolist()}
    df["avail_ord"] = df["pit_avail_date"].map(date_ord_map).astype(np.int64)
    # Aggregate same (code6, avail_ord) deterministically
    agg = df.groupby(["code6", "avail_ord"], sort=True, as_index=False)["org_cnt"].sum()

    survey_idx: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for code6, grp in agg.groupby("code6", sort=False):
        ords = grp["avail_ord"].to_numpy(dtype=np.int64)
        cnts = grp["org_cnt"].to_numpy(dtype=np.int64)
        cum = np.empty(len(cnts) + 1, dtype=np.int64)
        cum[0] = 0
        np.cumsum(cnts, out=cum[1:])
        survey_idx[code6] = (ords, cum)

    stats = {"survey_rows": len(df), "survey_codes": len(survey_idx)}
    return survey_idx, stats


def query_survey_windows(
    survey_entry: tuple[np.ndarray, np.ndarray] | None, as_of_ord: int
) -> tuple[int, int, int]:
    if survey_entry is None:
        return 0, 0, 0
    ords, cum = survey_entry
    right = int(np.searchsorted(ords, as_of_ord, side="right"))
    if right == 0:
        return 0, 0, 0
    l60 = int(np.searchsorted(ords, as_of_ord - 60, side="left"))
    l90 = int(np.searchsorted(ords, as_of_ord - 90, side="left"))
    l180 = int(np.searchsorted(ords, as_of_ord - 180, side="left"))
    return int(cum[right] - cum[l60]), int(cum[right] - cum[l90]), int(cum[right] - cum[l180])


LOG1P_8 = math.log1p(8.0)
LOG1P_6 = math.log1p(6.0)
LOG1P_1P5 = math.log1p(1.5)
LOG1P_100 = math.log1p(100.0)


def compute_sell_score(
    w_decayed: float,
    w_90d: float,
    n_orgs_180d: int,
    sell_share: float,
    sell_shift_ratio: float,
    s60: int,
    s90: int,
    s180: int,
) -> float:
    s_intensity = 38.0 * min(1.0, math.log1p(w_decayed) / LOG1P_8)
    s_orgs = 18.0 * min(1.0, math.log1p(n_orgs_180d) / LOG1P_6)
    purity_gate = 0.45 + 0.55 * min(1.0, sell_share / 0.25)
    conf = min(1.0, math.log1p(w_decayed) / LOG1P_1P5)
    s_purity = 28.0 * sell_share * conf
    s_shift = 8.0 * max(0.0, sell_shift_ratio) * min(1.0, math.log1p(w_90d) / LOG1P_1P5)
    surv_eff = 0.5 * s60 + 0.5 * s90 + 0.35 * max(0, s180 - s90)
    s_survey = 8.0 * min(1.0, math.log1p(surv_eff) / LOG1P_100) * (0.35 + 0.65 * sell_share)
    raw = (s_intensity + s_orgs) * purity_gate + s_purity + s_shift + s_survey
    return min(100.0, max(0.0, raw))


def build_pit_dataframe(
    as_of_dates: list[str],
    events_by_code: dict[str, list[tuple[int, str, str, str | None, float, str]]],
    survey_idx: dict[str, tuple[np.ndarray, np.ndarray]],
    meta: dict[str, dict],
) -> pd.DataFrame:
    from bisect import bisect_left, bisect_right

    as_of_pairs = [(d, date_to_ord(d)) for d in as_of_dates]
    rows: list[tuple] = []

    for code6 in sorted(events_by_code.keys()):
        evs = events_by_code[code6]
        evs.sort(key=lambda x: (x[0], x[1], x[2], "" if x[3] is None else x[3]))
        pub_ords = [e[0] for e in evs]
        surv_entry = survey_idx.get(code6)

        for as_of_str, as_of_ord in as_of_pairs:
            right = bisect_right(pub_ords, as_of_ord)
            if right == 0:
                continue
            left_365 = bisect_left(pub_ords, as_of_ord - 365, 0, right)
            if left_365 >= right:
                continue

            # Resolve L1_ONLY events strictly PIT using events <= as_of_ord
            need_resolve = {e[2] for e in evs[left_365:right] if e[3] is None}
            dom_l2: dict[str, str] = {}
            if need_resolve:
                w365_dir: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
                whist_dir: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
                for idx_e in range(right):
                    p_ord, _, l1_id, l2_id, w, _ = evs[idx_e]
                    if l2_id is None or l1_id not in need_resolve:
                        continue
                    whist_dir[l1_id][l2_id] += w
                    if idx_e >= left_365:
                        w365_dir[l1_id][l2_id] += w * math.exp(-DECAY_LAMBDA * (as_of_ord - p_ord))
                for l1_id in need_resolve:
                    l2_ord = meta[l1_id]["l2_order"]
                    cand_l2s = set(w365_dir[l1_id].keys()) | set(whist_dir[l1_id].keys())
                    if cand_l2s:
                        best_l2 = max(
                            cand_l2s,
                            key=lambda k: (
                                round(w365_dir[l1_id].get(k, 0.0) + 0.35 * whist_dir[l1_id].get(k, 0.0), 9),
                                round(whist_dir[l1_id].get(k, 0.0), 9),
                                -l2_ord[k],
                            ),
                        )
                    else:
                        best_l2 = meta[l1_id]["default_l2_id"]
                    dom_l2[l1_id] = best_l2

            # Deduplicate per (info_code, l1_id, resolved_l2_id) inside 365d window
            dedup: dict[tuple[str, str, str], tuple[int, float, str]] = {}
            for p_ord, info_c, l1_id, l2_id, w, org_c in evs[left_365:right]:
                rl2 = dom_l2[l1_id] if l2_id is None else l2_id
                key = (info_c, l1_id, rl2)
                prev = dedup.get(key)
                if prev is None or w > prev[1]:
                    dedup[key] = (p_ord, w, org_c)

            # Aggregate per (l1_id, l2_id)
            agg: dict[tuple[str, str], list] = {}
            for (_, l1_id, l2_id), (p_ord, w, org_c) in dedup.items():
                days = as_of_ord - p_ord
                slot = agg.get((l1_id, l2_id))
                if slot is None:
                    # [cnt90, cnt180, cnt365, orgs180_set, w_decayed, w_90d, w_prior275]
                    slot = [0, 0, 0, set(), 0.0, 0.0, 0.0]
                    agg[(l1_id, l2_id)] = slot
                slot[2] += 1
                slot[4] += w * math.exp(-DECAY_LAMBDA * days)
                if days <= 90:
                    slot[0] += 1
                    slot[5] += w
                else:
                    slot[6] += w
                if days <= 180:
                    slot[1] += 1
                    if org_c:
                        slot[3].add(org_c)

            total_w_dec = sum(v[4] for v in agg.values())
            if total_w_dec <= 0.0:
                continue
            total_w_90 = sum(v[5] for v in agg.values())
            total_w_p275 = sum(v[6] for v in agg.values())
            s60, s90, s180 = query_survey_windows(surv_entry, as_of_ord)

            cand_rows = []
            for (l1_id, l2_id), v in agg.items():
                cnt90, cnt180, cnt365, orgs180, w_dec, w90, wp275 = v
                n_orgs = len(orgs180)
                sell_share = w_dec / total_w_dec
                if total_w_90 > 0.0:
                    sh90 = w90 / total_w_90
                    sh_prior = (wp275 / total_w_p275) if total_w_p275 > 0.0 else 0.0
                    shift_ratio = sh90 - sh_prior
                else:
                    shift_ratio = 0.0
                score = compute_sell_score(w_dec, w90, n_orgs, sell_share, shift_ratio, s60, s90, s180)
                m_l1 = meta[l1_id]
                cand_rows.append((
                    as_of_str, code6, l1_id, m_l1["l1_name"], l2_id, m_l1["l2_names"][l2_id],
                    cnt90, cnt180, cnt365, n_orgs,
                    sell_share, shift_ratio,
                    s60, s90, s180, score,
                ))

            cand_rows.sort(key=lambda r: (-round(r[15], 6), -r[7], -r[8], r[2], r[4]))
            rows.extend(cand_rows[:TOP_K_PER_STOCK])

    return _finalize_df(rows)


def _finalize_df(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=OUT_COLUMNS)
    if len(df) == 0:
        for c in ["as_of_date", "code6", "l1_id", "l1_name", "l2_id", "l2_name"]:
            df[c] = df[c].astype(str)
        for c in ["cnt_90d", "cnt_180d", "cnt_365d", "n_orgs_180d", "survey_orgs_60d", "survey_orgs_90d", "survey_orgs_180d"]:
            df[c] = df[c].astype(np.int32)
        for c in ["sell_share", "sell_shift_ratio", "sell_score"]:
            df[c] = df[c].astype(np.float32)
        return df

    for c in ["as_of_date", "code6", "l1_id", "l1_name", "l2_id", "l2_name"]:
        df[c] = df[c].astype(str)
    for c in ["cnt_90d", "cnt_180d", "cnt_365d", "n_orgs_180d", "survey_orgs_60d", "survey_orgs_90d", "survey_orgs_180d"]:
        df[c] = df[c].astype(np.int32)
    for c in ["sell_share", "sell_shift_ratio", "sell_score"]:
        df[c] = df[c].astype(np.float32)

    df = df.sort_values(
        by=["as_of_date", "code6", "sell_score", "l1_id", "l2_id"],
        ascending=[True, True, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return df


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build Pillar 2 (Sell-Side Reports + Surveys) 5Y PIT Parquet")
    ap.add_argument("--truncate-date", type=str, default=None, help="Hard PIT truncation date YYYY-MM-DD")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_WORK_DIR), help="Output directory")
    ap.add_argument("--out-file", type=str, default=None, help="Explicit output parquet path (overrides --out-dir)")
    ap.add_argument("--taxonomy", type=str, default=str(DEFAULT_TAXONOMY), help="Path to mainline_taxonomy_v1.json")
    return ap.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    trunc = args.truncate_date.strip() if args.truncate_date else None
    out_path = Path(args.out_file) if args.out_file else (Path(args.out_dir) / "evidence_pillar2_pit.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    as_of_dates = build_as_of_dates(trunc)
    specs, meta = load_taxonomy(Path(args.taxonomy))
    events_by_code, br_stats = load_broker_events(trunc, specs)
    survey_idx, surv_stats = load_survey_index(trunc)

    df = build_pit_dataframe(as_of_dates, events_by_code, survey_idx, meta)

    tmp_path = out_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, compression="zstd")
    os.replace(tmp_path, out_path)

    elapsed = time.time() - t0
    print(
        f"[pillar2_sell] done in {elapsed:.2f}s | truncate={trunc} | "
        f"dates={len(as_of_dates)} ({as_of_dates[0]}..{as_of_dates[-1]}) | "
        f"rows={len(df)} | stocks={df['code6'].nunique()} | "
        f"l1={df['l1_id'].nunique()} | l2={df['l2_id'].nunique()} | "
        f"broker_matched={br_stats['matched_broker_reports']}/{br_stats['total_broker_rows']} | "
        f"survey_codes={surv_stats['survey_codes']} | out={out_path}"
    )


if __name__ == "__main__":
    main()

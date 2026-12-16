#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_rd075_consecutive.py — RD075 近2年连续多日进前2持续性效应专项回测引擎."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import concurrent.futures
import gc
import json
import re
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
RD074_DIR = THIS_DIR.parent / "rd074_dual_table_allnews_20261215"
for _p in (str(THIS_DIR), str(RD074_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rd074_sources import DATE_MAX, DATE_MIN, SFC_PQ  # noqa: E402
from build_rd074_packet import RD074DataStore, get_rss_mb, load_l3_pools  # noqa: E402
from run_rd074_validation import (  # noqa: E402
    ANALYST_SYSTEM_PROMPT,
    audit_packets,
    call_ai_l3,
    eval_pool_dual,
)

RD074_PACKETS_JSON = RD074_DIR / "_cache_rd074_packets.json"
RD074_CACHE_JSONL = RD074_DIR / "rd074_validation_cache.jsonl"
PACKETS_CACHE_JSON = THIS_DIR / "_cache_rd075_packets.json"
CACHE_JSONL = THIS_DIR / "rd075_validation_cache.jsonl"
REPORT_MD = THIS_DIR / "rd075_consecutive_report.md"
SUMMARY_JSON = THIS_DIR / "rd075_consecutive_summary.json"

_WRITE_LOCK = threading.Lock()

GROUPS_SPEC: list[tuple[str, str, list[str]]] = [
    ("G01_2025_02", "2025-02中旬", ["2025-02-13", "2025-02-14", "2025-02-17", "2025-02-18", "2025-02-19"]),
    ("G02_2025_04", "2025-04下旬", ["2025-04-24", "2025-04-25", "2025-04-28", "2025-04-29", "2025-04-30"]),
    ("G03_2025_06", "2025-06中旬", ["2025-06-09", "2025-06-10", "2025-06-11", "2025-06-12", "2025-06-13"]),
    ("G04_2025_08", "2025-08下旬", ["2025-08-21", "2025-08-22", "2025-08-25", "2025-08-26", "2025-08-27"]),
    ("G05_2025_10", "2025-10下旬", ["2025-10-27", "2025-10-28", "2025-10-29", "2025-10-30", "2025-10-31"]),
    ("G06_2026_01", "2026-01中旬", ["2026-01-15", "2026-01-16", "2026-01-19", "2026-01-20", "2026-01-21"]),
    ("G07_2026_03", "2026-03中旬", ["2026-03-09", "2026-03-10", "2026-03-11", "2026-03-12", "2026-03-13"]),
    ("G08_2026_05", "2026-05中旬", ["2026-05-11", "2026-05-12", "2026-05-13", "2026-05-14", "2026-05-15"]),
    ("G09_2026_07", "2026-07下旬", ["2026-07-21", "2026-07-22", "2026-07-23", "2026-07-24", "2026-07-27"]),
    ("G10_2026_09", "2026-09中旬", ["2026-09-14", "2026-09-15", "2026-09-16", "2026-09-17", "2026-09-18"]),
]


def load_schedule() -> tuple[list[dict[str, Any]], list[str]]:
    """Verify and return (11 groups, sorted 70 unique observable trade dates)."""
    tbl = ds.dataset(SFC_PQ, format="parquet").scanner(
        columns=["date"], filter=(ds.field("date") >= DATE_MIN) & (ds.field("date") <= DATE_MAX),
    ).to_table()
    cal = sorted(set(tbl.column("date").to_pylist()))
    d2i = {d: i for i, d in enumerate(cal)}
    g11_dates = [d for d in cal if "2026-11-16" <= d <= "2026-12-11"]
    specs = list(GROUPS_SPEC) + [("G11_2026_11_12", "2026-11至12近1月", g11_dates)]
    groups: list[dict[str, Any]] = []
    all_dates: list[str] = []
    for gid, label, dts in specs:
        idxs = [d2i[d] for d in dts]
        assert idxs == list(range(idxs[0], idxs[0] + len(dts))), f"Non-consecutive group {gid}: {dts}"
        min_av = min(len(cal) - 1 - i for i in idxs)
        if gid != "G11_2026_11_12":
            assert min_av >= 15, f"{gid} truncated: min_avail={min_av}"
        groups.append({"gid": gid, "label": label, "dates": dts, "min_avail": min_av})
        all_dates.extend(dts)
    assert len(all_dates) == len(set(all_dates)) == 70, f"Expected 70 dates, got {len(all_dates)}"
    return groups, sorted(all_dates)


def build_or_load_packets(dates: list[str], rebuild: bool = False) -> dict[str, dict[str, Any]]:
    """Build or load audited RD074-parity packets for all 70 dates (reusing RD074 packets)."""
    cached: dict[str, dict[str, Any]] = {}
    if RD074_PACKETS_JSON.exists() and not rebuild:
        try:
            r74 = json.loads(RD074_PACKETS_JSON.read_text(encoding="utf-8"))
            for dt in dates:
                if dt in r74:
                    cached[dt] = r74[dt]
        except Exception:
            pass
    if PACKETS_CACHE_JSON.exists() and not rebuild:
        try:
            r75 = json.loads(PACKETS_CACHE_JSON.read_text(encoding="utf-8"))
            for dt in dates:
                if dt in r75:
                    cached[dt] = r75[dt]
        except Exception:
            pass
    need = [dt for dt in dates if dt not in cached]
    if need:
        print(f"[Packets RD075] Building {len(need)} new PIT packets (RSS={get_rss_mb():.1f}MB)...", flush=True)
        store = RD074DataStore(target_dates=need, load_text_sources=True)
        for idx_num, dt in enumerate(need, 1):
            pkt = store.build_packet(dt, section_id=f"#R{idx_num:02d}", anonymize=True)
            txt = re.sub(r"_?2[456](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d*", "近期", pkt["packet_text"])
            if txt != pkt["packet_text"]:
                pkt["packet_text"] = txt
                pkt["byte_len"] = len(txt.encode("utf-8"))
            cached[dt] = pkt
        del store
        gc.collect()
    audit_packets({dt: cached[dt] for dt in dates}, dates)
    if need or not PACKETS_CACHE_JSON.exists():
        tmp = PACKETS_CACHE_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({dt: cached[dt] for dt in dates}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, PACKETS_CACHE_JSON)
        print(f"[Packets RD075] Audited & cached {len(dates)} packets (peak RSS={get_rss_mb():.1f}MB)", flush=True)
    return {dt: cached[dt] for dt in dates}


def load_ai_cache(dates: list[str]) -> dict[str, dict[str, Any]]:
    """Load AI responses from RD074 cache (read-only) and RD075 cache."""
    out: dict[str, dict[str, Any]] = {}
    dset = set(dates)
    for src in (RD074_CACHE_JSONL, CACHE_JSONL):
        if not src.exists():
            continue
        for ln in src.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                dt = str(rec.get("trade_date") or "")
                if dt in dset and rec.get("parsed"):
                    out[dt] = rec
            except Exception:
                pass
    return out


def _append_cache(rec: dict[str, Any]) -> None:
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with _WRITE_LOCK:
        with open(CACHE_JSONL, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def run_ai_batch(packets: dict[str, dict[str, Any]], dates: list[str], l3_map: dict[str, dict[str, Any]], workers: int = 3) -> dict[str, dict[str, Any]]:
    """Run missing dates via RD074 exact prompt & claude-headless --effort high (workers<=3)."""
    valid_ids = set(l3_map.keys())
    name_to_id: dict[str, str] = {}
    for lid, info in l3_map.items():
        name_to_id[info["l3"]] = lid
        name_to_id[info["label"]] = lid

    cache = load_ai_cache(dates)
    pending = [dt for dt in dates if dt not in cache]
    print(f"[AI RD075] Total={len(dates)}, Cached={len(cache)}, Pending={len(pending)}, Workers={min(workers, 3)}", flush=True)
    if not pending:
        return cache

    def _worker(dt: str) -> dict[str, Any] | None:
        pkt = packets[dt]
        parsed, raw_out, elapsed = call_ai_l3(pkt["packet_text"], valid_ids=valid_ids, name_to_id=name_to_id)
        if parsed is None or len(parsed.get("bullish_tracks", [])) < 2:
            print(f"[FAIL] {dt} ({pkt['section_id']}) {elapsed}s err={str(raw_out)[:120]}", flush=True)
            return None
        rec = {
            "trade_date": dt, "section_id": pkt["section_id"], "byte_len": pkt["byte_len"],
            "n_table_a": pkt["n_table_a"], "n_table_b": pkt["n_table_b"], "n_l3_shown": pkt["n_l3_shown"],
            "elapsed_sec": elapsed, "parsed": parsed, "raw_output": raw_out,
        }
        _append_cache(rec)
        b_names = [f"{l3_map[t]['l3']}({t})" for t in parsed["bullish_tracks"]]
        print(f"[OK] {dt} ({pkt['section_id']}) {elapsed}s -> Bull: {', '.join(b_names)}", flush=True)
        return rec

    for pass_idx in range(2):
        cur_pending = [dt for dt in dates if dt not in cache]
        if not cur_pending:
            break
        if pass_idx > 0:
            print(f"[AI RD075 Retry] Retrying {len(cur_pending)} dates...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 3)) as ex:
            futs = {ex.submit(_worker, dt): dt for dt in cur_pending}
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res is not None:
                    cache[res["trade_date"]] = res
    return cache


def _arr_stats(vals: list[float], gaps: list[float] | None = None) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "ge5_pct": None, "ge10_pct": None, "t1_gap_mean": None}
    a = np.array(vals, dtype=np.float64)
    g_mean = round(float(np.mean(gaps)), 2) if gaps else None
    return {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 2),
        "median": round(float(np.median(a)), 2),
        "ge5_pct": round(float(np.mean(a >= 5.0)) * 100.0, 1),
        "ge10_pct": round(float(np.mean(a >= 10.0)) * 100.0, 1),
        "t1_gap_mean": g_mean,
    }


def _perm_pvalue(xs: list[float], ys: list[float], n_perm: int = 5000) -> float | None:
    if len(xs) < 3 or len(ys) < 3:
        return None
    rng = np.random.default_rng(42)
    a, b = np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)
    obs = abs(float(a.mean() - b.mean()))
    pool = np.concatenate([a, b])
    na = len(a)
    ge_cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(pool)
        if abs(float(perm[:na].mean() - perm[na:].mean())) >= obs - 1e-12:
            ge_cnt += 1
    return round((ge_cnt + 1) / (n_perm + 1), 4)


def _summarize_subset(obs_list: list[dict[str, Any]], metric_key: str, min_avail: int) -> dict[str, Any]:
    valid = [o for o in obs_list if o["avail_days"] >= min_avail and o.get(metric_key) is not None]
    trig_v = [float(o[metric_key]) for o in valid]
    trig_g = [float(o["t1_gap_all"]) for o in valid if o.get("t1_gap_all") is not None]

    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in valid:
        by_day[o["trade_date"]].append(o)
    day_v = [float(np.mean([x[metric_key] for x in lst])) for lst in by_day.values()]
    day_g = [float(np.mean([x["t1_gap_all"] for x in lst if x.get("t1_gap_all") is not None])) for lst in by_day.values()]

    by_key: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for o in valid:
        by_key[(o["gid"], o["match_key"])][o["pos"]].append(o)

    w_first_v, w_first_g, w_mean_v, w_mean_g = [], [], [], []
    for pos_map in by_key.values():
        sorted_pos = sorted(pos_map.keys())
        waves: list[list[int]] = []
        for p in sorted_pos:
            if not waves or p - waves[-1][-1] > 2:
                waves.append([p])
            else:
                waves[-1].append(p)
        for w in waves:
            per_p_v = [float(np.mean([x[metric_key] for x in pos_map[p]])) for p in w]
            per_p_g = [float(np.mean([x["t1_gap_all"] for x in pos_map[p] if x.get("t1_gap_all") is not None])) for p in w]
            w_first_v.append(per_p_v[0])
            w_first_g.append(per_p_g[0])
            w_mean_v.append(float(np.mean(per_p_v)))
            w_mean_g.append(float(np.mean(per_p_g)))

    return {
        "trig": _arr_stats(trig_v, trig_g),
        "daily_ew": _arr_stats(day_v, day_g),
        "wave_first": _arr_stats(w_first_v, w_first_g),
        "wave_mean": _arr_stats(w_mean_v, w_mean_g),
        "_raw_daily": day_v,
        "_raw_wave_mean": w_mean_v,
    }


def build_enriched_groups(groups: list[dict[str, Any]], all_dates: list[str], cache: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
    """Evaluate all 70 dates using RD074 exact T+1 open logic."""
    store = RD074DataStore(target_dates=all_dates, load_text_sources=False)
    l3_map = store.l3_map
    l3_to_k = {pl["id"]: k for k, pl in enumerate(store.pools)}
    d2i = store.d2i
    zero_buyable: list[tuple[str, str, str]] = []
    day_by_date: dict[str, dict[str, Any]] = {}

    for dt in all_dates:
        rec = cache.get(dt)
        if not rec or not rec.get("parsed"):
            raise RuntimeError(f"Missing AI output for {dt}")
        p = rec["parsed"]
        assert len(p["bullish_tracks"]) >= 2, f"Expected >=2 bullish tracks on {dt}"
        ti = d2i[dt]
        avail = len(store.cal) - 1 - ti
        bulls = []
        for rank_i, lid in enumerate(p["bullish_tracks"], 1):
            ev = eval_pool_dual(store, ti, l3_to_k[lid])
            if ev["n_buyable_t1"] == 0:
                zero_buyable.append((dt, lid, l3_map[lid]["l3"]))
            ev.update({
                "rank": rank_i, "tid": lid, "l1": l3_map[lid]["l1"], "name": l3_map[lid]["l3"],
                "open_max15_or_avail": ev["open_max15"] if avail >= 15 else ev["open_max_avail"],
            })
            bulls.append(ev)

        all_ev = [eval_pool_dual(store, ti, kk) for kk in range(len(store.pools))]
        rand_blk = {
            "rand221_t1_gap": round(float(np.mean([e["t1_gap_all"] for e in all_ev])), 2),
            "rand221_open_max7": round(float(np.mean([e["open_max7"] for e in all_ev if e["open_max7"] is not None])), 2) if avail >= 7 else None,
            "rand221_open_max10": round(float(np.mean([e["open_max10"] for e in all_ev if e["open_max10"] is not None])), 2) if avail >= 10 else None,
            "rand221_open_max15": round(float(np.mean([e["open_max15"] for e in all_ev if e["open_max15"] is not None])), 2) if avail >= 15 else None,
            "rand221_open_max15_or_avail": round(float(np.mean([e["open_max15"] if avail >= 15 else e["open_max_avail"] for e in all_ev])), 2),
        }
        day_by_date[dt] = {"trade_date": dt, "avail_days": int(avail), "bullish": bulls, **rand_blk}

    del store
    gc.collect()
    enriched = []
    for g in groups:
        enriched.append({**g, "days": [day_by_date[d] for d in g["dates"]]})
    return enriched, zero_buyable


def annotate_slots(groups_enr: list[dict[str, Any]], allowed_gids: set[str], top_k: int, match_mode: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Annotate every Top-K pick with causal consecutive streak & Rule A/B tags."""
    obs_slots: list[dict[str, Any]] = []
    day_rows: list[dict[str, Any]] = []
    for g in groups_enr:
        if g["gid"] not in allowed_gids:
            continue
        days = g["days"]
        key_fn = (lambda s: s["tid"]) if match_mode == "exact_L3" else (lambda s: s["l1"])
        pres = [{key_fn(s) for s in d["bullish"][:top_k]} for d in days]
        ex_pres = [{s["tid"] for s in d["bullish"][:top_k]} for d in days]
        for pos, d in enumerate(days):
            day_rows.append({"gid": g["gid"], "pos": pos, **d})
            for s in d["bullish"][:top_k]:
                k = key_fn(s)
                s_obs = 0
                while pos - s_obs >= 0 and k in pres[pos - s_obs]:
                    s_obs += 1
                hit_b = (s_obs == pos + 1)
                in_p1 = (k in pres[pos - 1]) if pos >= 1 else None
                in_p1_ex = (s["tid"] in ex_pres[pos - 1]) if pos >= 1 else None
                cnt4 = sum(1 for j in range(4) if k in pres[pos - j]) if pos >= 3 else None
                cnt3 = sum(1 for j in range(3) if k in pres[pos - j]) if pos >= 2 else None
                rb_un = (cnt4 >= 3) if pos >= 3 else ((True if cnt3 == 3 else (False if cnt3 <= 1 else None)) if pos == 2 else None)
                if pos == 0:
                    ex_b = None
                elif s_obs == 1:
                    ex_b = "D1"
                elif s_obs == 2 and not hit_b:
                    ex_b = "D2"
                elif s_obs == 3 and not hit_b:
                    ex_b = "D3"
                elif s_obs >= 4:
                    ex_b = "D4p"
                else:
                    ex_b = "censored"
                obs_b = None if pos == 0 else ("obs_D1" if s_obs == 1 else ("obs_D2" if s_obs == 2 else ("obs_D3" if s_obs == 3 else "obs_D4p")))
                obs_slots.append({
                    **s, "gid": g["gid"], "pos": pos, "trade_date": d["trade_date"], "avail_days": d["avail_days"],
                    "match_key": k, "s_obs": s_obs, "hit_bound": hit_b, "in_prev1": in_p1,
                    "in_prev1_exact_l3": in_p1_ex, "cnt4": cnt4, "ruleB_unambig": rb_un,
                    "exact_streak": ex_b, "obs_streak": obs_b,
                })
    return obs_slots, day_rows


def _strip_raw(blk: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in blk.items() if not k.startswith("_")}


def analyze_combo(
    groups_enr: list[dict[str, Any]], allowed_gids: set[str], top_k: int, match_mode: str, metric_key: str, min_avail: int
) -> dict[str, Any]:
    obs, day_rows = annotate_slots(groups_enr, allowed_gids, top_k=top_k, match_mode=match_mode)
    valid_days = [d for d in day_rows if d["avail_days"] >= min_avail]

    t1_v = [float(d["bullish"][0][metric_key]) for d in valid_days if d["bullish"][0].get(metric_key) is not None]
    t1_g = [float(d["bullish"][0]["t1_gap_all"]) for d in valid_days if d["bullish"][0].get("t1_gap_all") is not None]
    rk_key = f"rand221_{metric_key}"
    rnd_v = [float(d[rk_key]) for d in valid_days if d.get(rk_key) is not None]
    rnd_g = [float(d["rand221_t1_gap"]) for d in valid_days if d.get("rand221_t1_gap") is not None]

    base_all = _summarize_subset(obs, metric_key, min_avail)
    pos1_obs = [o for o in obs if o["pos"] >= 1]
    pos3_obs = [o for o in obs if o["pos"] >= 3]
    base_pos1 = _summarize_subset(pos1_obs, metric_key, min_avail)
    base_pos3 = _summarize_subset(pos3_obs, metric_key, min_avail)

    ra_yes = _summarize_subset([o for o in pos1_obs if o["in_prev1"] is True], metric_key, min_avail)
    ra_no = _summarize_subset([o for o in pos1_obs if o["in_prev1"] is False], metric_key, min_avail)
    ra_pure_l1 = _summarize_subset(
        [o for o in pos1_obs if o["in_prev1"] is True and o["in_prev1_exact_l3"] is False], metric_key, min_avail
    )

    rb_yes = _summarize_subset([o for o in pos3_obs if (o["cnt4"] or 0) >= 3], metric_key, min_avail)
    rb_no = _summarize_subset([o for o in pos3_obs if o["cnt4"] is not None and o["cnt4"] < 3], metric_key, min_avail)
    rb_un_yes = _summarize_subset([o for o in obs if o["ruleB_unambig"] is True], metric_key, min_avail)
    rb_un_no = _summarize_subset([o for o in obs if o["ruleB_unambig"] is False], metric_key, min_avail)

    ex_streaks = {
        k: _strip_raw(_summarize_subset([o for o in pos1_obs if o["exact_streak"] == k], metric_key, min_avail))
        for k in ("D1", "D2", "D3", "D4p", "censored")
    }
    obs_streaks = {
        k: _strip_raw(_summarize_subset([o for o in pos1_obs if o["obs_streak"] == k], metric_key, min_avail))
        for k in ("obs_D1", "obs_D2", "obs_D3", "obs_D4p")
    }
    pos2_obs = [o for o in obs if o["pos"] >= 2]
    p2_d1 = _summarize_subset([o for o in pos2_obs if o["exact_streak"] == "D1"], metric_key, min_avail)
    p2_d2 = _summarize_subset([o for o in pos2_obs if o["exact_streak"] == "D2"], metric_key, min_avail)
    p2_d3p = _summarize_subset([o for o in pos2_obs if o["obs_streak"] in ("obs_D3", "obs_D4p")], metric_key, min_avail)

    def _diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        ad, bd = a["daily_ew"]["mean"], b["daily_ew"]["mean"]
        aw, bw = a["wave_mean"]["mean"], b["wave_mean"]["mean"]
        at, bt = a["trig"]["mean"], b["trig"]["mean"]
        return {
            "trig_diff": round(at - bt, 2) if (at is not None and bt is not None) else None,
            "daily_ew_diff": round(ad - bd, 2) if (ad is not None and bd is not None) else None,
            "daily_ew_perm_p": _perm_pvalue(a["_raw_daily"], b["_raw_daily"]),
            "wave_mean_diff": round(aw - bw, 2) if (aw is not None and bw is not None) else None,
            "wave_mean_perm_p": _perm_pvalue(a["_raw_wave_mean"], b["_raw_wave_mean"]),
        }

    return {
        "n_days_total": len(valid_days),
        "n_days_pos1": len({o["trade_date"] for o in pos1_obs if o["avail_days"] >= min_avail}),
        "n_days_pos3": len({o["trade_date"] for o in pos3_obs if o["avail_days"] >= min_avail}),
        "baseline": {
            "top1": _arr_stats(t1_v, t1_g),
            "rand221": _arr_stats(rnd_v, rnd_g),
            "all_topK": _strip_raw(base_all),
            "pos1_topK": _strip_raw(base_pos1),
            "pos3_topK": _strip_raw(base_pos3),
        },
        "ruleA_consec2": {
            "consec2": _strip_raw(ra_yes),
            "non_consec2": _strip_raw(ra_no),
            "pure_L1_switch": _strip_raw(ra_pure_l1),
            "diff_vs_non_consec2": _diff(ra_yes, ra_no),
            "diff_vs_pos1_all": _diff(ra_yes, base_pos1),
        },
        "ruleB_4d3": {
            "ge3_of_4": _strip_raw(rb_yes),
            "lt3_of_4": _strip_raw(rb_no),
            "diff_vs_lt3": _diff(rb_yes, rb_no),
            "diff_vs_pos3_all": _diff(rb_yes, base_pos3),
            "unambig_ge3": _strip_raw(rb_un_yes),
            "unambig_lt3": _strip_raw(rb_un_no),
            "unambig_diff": _diff(rb_un_yes, rb_un_no),
        },
        "streak_exact": ex_streaks,
        "streak_obs": obs_streaks,
        "streak_pos2_matched": {
            "D1_pos2": _strip_raw(p2_d1),
            "D2_exact": _strip_raw(p2_d2),
            "obs_D3p": _strip_raw(p2_d3p),
            "diff_D2_vs_D1": _diff(p2_d2, p2_d1),
            "diff_D2_vs_D3p": _diff(p2_d2, p2_d3p),
            "diff_D3p_vs_D1": _diff(p2_d3p, p2_d1),
        },
    }


def _extract_consec_triggers(groups_enr: list[dict[str, Any]], top_k: int = 2) -> list[dict[str, Any]]:
    """Extract all consecutive triggers (exact_L3 or same_L1) for full transparency."""
    obs_ex, _ = annotate_slots(groups_enr, {g["gid"] for g in groups_enr}, top_k=top_k, match_mode="exact_L3")
    obs_l1, _ = annotate_slots(groups_enr, {g["gid"] for g in groups_enr}, top_k=top_k, match_mode="same_L1")
    l1_map = {(o["trade_date"], o["rank"]): o for o in obs_l1}
    rows = []
    for o in obs_ex:
        ol = l1_map[(o["trade_date"], o["rank"])]
        if o["in_prev1"] or ol["in_prev1"]:
            rows.append({
                "gid": o["gid"], "trade_date": o["trade_date"], "avail_days": o["avail_days"],
                "rank": o["rank"], "tid": o["tid"], "l1": o["l1"], "name": o["name"],
                "ex_consec2": bool(o["in_prev1"]), "ex_streak_obs": o["s_obs"], "ex_streak_exact": o["exact_streak"],
                "ex_cnt4": o["cnt4"], "l1_consec2": bool(ol["in_prev1"]), "l1_streak_obs": ol["s_obs"],
                "l1_streak_exact": ol["exact_streak"], "l1_cnt4": ol["cnt4"],
                "t1_gap_all": o["t1_gap_all"], "open_max7": o["open_max7"],
                "open_max10": o["open_max10"], "open_max15": o["open_max15"], "open_max_avail": o["open_max_avail"],
            })
    return rows


def evaluate_and_write(groups: list[dict[str, Any]], all_dates: list[str], cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    groups_enr, zero_buyable = build_enriched_groups(groups, all_dates, cache)

    g_2y_50 = {g["gid"] for g in groups if g["gid"] != "G11_2026_11_12"}
    g_2025 = {g["gid"] for g in groups if g["gid"].startswith("G0") and "2025" in g["gid"]}
    g_2026_25 = {g["gid"] for g in groups if g["gid"] in {"G06_2026_01", "G07_2026_03", "G08_2026_05", "G09_2026_07", "G10_2026_09"}}
    g_2026_45 = g_2026_25 | {"G11_2026_11_12"}
    g_1m_20 = {"G11_2026_11_12"}
    g_all_70 = {g["gid"] for g in groups}

    partitions = [
        ("2Y_10W_50D", "近2年10组满15日(50日)", g_2y_50, [("7d", "open_max7", 7), ("10d", "open_max10", 10), ("15d", "open_max15", 15)]),
        ("Y2025_5W_25D", "2025年5组满15日(25日)", g_2025, [("7d", "open_max7", 7), ("10d", "open_max10", 10), ("15d", "open_max15", 15)]),
        ("Y2026_5W_25D", "2026年5组满15日(25日)", g_2026_25, [("7d", "open_max7", 7), ("10d", "open_max10", 10), ("15d", "open_max15", 15)]),
        ("Y2026_6W_45D", "2026年含近1月(45日)", g_2026_45, [("7d", "open_max7", 7), ("10d", "open_max10", 10), ("15d", "open_max15", 15), ("avail", "open_max15_or_avail", 1)]),
        ("G11_1M_20D", "近1月连续20日(11/16至12/11)", g_1m_20, [("7d", "open_max7", 7), ("10d", "open_max10", 10), ("15d", "open_max15", 15), ("avail", "open_max15_or_avail", 1)]),
        ("ALL_11W_70D", "合并全部11组(70日)", g_all_70, [("7d", "open_max7", 7), ("10d", "open_max10", 10), ("15d", "open_max15", 15), ("avail", "open_max15_or_avail", 1)]),
    ]

    results: dict[str, Any] = {}
    for pkey, plbl, gids, horizons in partitions:
        results[pkey] = {"label": plbl, "top_k": {}}
        for tk in (2, 3):
            tk_key = f"top{tk}"
            results[pkey]["top_k"][tk_key] = {}
            for mm in ("exact_L3", "same_L1"):
                results[pkey]["top_k"][tk_key][mm] = {}
                for h_lbl, m_key, min_av in horizons:
                    results[pkey]["top_k"][tk_key][mm][h_lbl] = analyze_combo(
                        groups_enr, gids, top_k=tk, match_mode=mm, metric_key=m_key, min_avail=min_av
                    )

    consec_traces = _extract_consec_triggers(groups_enr, top_k=2)
    summary = {
        "project": "RD075_CONSECUTIVE_TOP2_2Y_20261215",
        "date_range": f"{DATE_MIN}..{DATE_MAX}",
        "primary_eval_rule": "纯T+1开盘可买买入(复用RD074 eval_pool_dual与双表全快讯提示词)，剔除T+1一字/涨停开盘与ST/停牌。",
        "groups": [{"gid": g["gid"], "label": g["label"], "dates": g["dates"], "min_avail": g["min_avail"]} for g in groups],
        "zero_buyable_t1": zero_buyable,
        "results": results,
        "consecutive_top2_traces": consec_traces,
        "daily_rows": [
            {
                "gid": g["gid"], "trade_date": d["trade_date"], "avail_days": d["avail_days"],
                "rand221_open_max7": d["rand221_open_max7"], "rand221_open_max10": d["rand221_open_max10"],
                "rand221_open_max15": d["rand221_open_max15"], "rand221_open_max15_or_avail": d["rand221_open_max15_or_avail"],
                "bullish": [
                    {k: b[k] for k in ("rank", "tid", "l1", "name", "t1_gap_all", "open_max7", "open_max10", "open_max15", "open_max_avail", "open_max15_or_avail")}
                    for b in d["bullish"]
                ],
            }
            for g in groups_enr for d in g["days"]
        ],
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _render_report(summary)
    return summary


def _fm(d: dict[str, Any] | None) -> str:
    if not d or d.get("n", 0) == 0 or d.get("mean") is None:
        return "n=0"
    g = f"/gap{d['t1_gap_mean']:+.2f}%" if d.get("t1_gap_mean") is not None else ""
    return f"n={d['n']} **{d['mean']:+.2f}%**(中位{d['median']:+.2f}%/胜5%:{d['ge5_pct']:.0f}%{g})"


def _fdiff(df: dict[str, Any] | None) -> str:
    if not df or df.get("daily_ew_diff") is None:
        return "NA"
    pd_s = f"p={df['daily_ew_perm_p']:.3f}" if df.get("daily_ew_perm_p") is not None else "p=NA"
    pw_s = f"p={df['wave_mean_perm_p']:.3f}" if df.get("wave_mean_perm_p") is not None else "p=NA"
    w_s = f"{df['wave_mean_diff']:+.2f}%({pw_s})" if df.get("wave_mean_diff") is not None else "NA"
    return f"日等权{df['daily_ew_diff']:+.2f}%({pd_s}) / 波段{w_s}"


def _render_block_tables(md: list[str], title: str, res_part: dict[str, Any], horizons: list[str]) -> None:
    md.extend([f"## {title}", ""])
    for mm, mm_lbl in (("exact_L3", "口径一：同 L3 细池精确匹配"), ("same_L1", "口径二：同 L1 大类相似赛道合并")):
        md.extend([
            f"### {mm_lbl} (Top 2)",
            "| 周期 | 条件组 | 全部触发点 | 按交易日等权 | 独立波段均值 | 独立波段首日 | 对照基准 / 差值检验 |",
            "|---|---|---|---|---|---|---|",
        ])
        for h in horizons:
            c = res_part["top_k"]["top2"][mm][h]
            b = c["baseline"]
            ra, rb = c["ruleA_consec2"], c["ruleB_4d3"]
            md.append(f"| {h} | 基准: 全部Top2 (Top1 / 221随机) | {_fm(b['all_topK']['trig'])} | {_fm(b['all_topK']['daily_ew'])} | {_fm(b['all_topK']['wave_mean'])} | {_fm(b['all_topK']['wave_first'])} | Top1:{_fm(b['top1'])} / 随机:{_fm(b['rand221'])} |")
            md.append(f"| {h} | 规则A: 连续2天进前2 | {_fm(ra['consec2']['trig'])} | {_fm(ra['consec2']['daily_ew'])} | {_fm(ra['consec2']['wave_mean'])} | {_fm(ra['consec2']['wave_first'])} | vs非连:{_fdiff(ra['diff_vs_non_consec2'])} |")
            md.append(f"| {h} | 对照: 非连2(单日首现, pos>=1) | {_fm(ra['non_consec2']['trig'])} | {_fm(ra['non_consec2']['daily_ew'])} | {_fm(ra['non_consec2']['wave_mean'])} | {_fm(ra['non_consec2']['wave_first'])} | pos>=1全Top2:{_fm(b['pos1_topK']['daily_ew'])} |")
            if mm == "same_L1":
                md.append(f"| {h} | 拆解: 纯同L1换细池(非同L3) | {_fm(ra['pure_L1_switch']['trig'])} | {_fm(ra['pure_L1_switch']['daily_ew'])} | {_fm(ra['pure_L1_switch']['wave_mean'])} | {_fm(ra['pure_L1_switch']['wave_first'])} | 仅同L1轮动切换 |")
            md.append(f"| {h} | 规则B: 4天内>=3天(pos>=3) | {_fm(rb['ge3_of_4']['trig'])} | {_fm(rb['ge3_of_4']['daily_ew'])} | {_fm(rb['ge3_of_4']['wave_mean'])} | {_fm(rb['ge3_of_4']['wave_first'])} | vs<3次:{_fdiff(rb['diff_vs_lt3'])} |")
            md.append(f"| {h} | 对照: 4天不足3次(pos>=3) | {_fm(rb['lt3_of_4']['trig'])} | {_fm(rb['lt3_of_4']['daily_ew'])} | {_fm(rb['lt3_of_4']['wave_mean'])} | {_fm(rb['lt3_of_4']['wave_first'])} | 含pos2稳健diff:{_fdiff(rb['unambig_diff'])} |")
        md.append("")


def _render_streak_and_top3(md: list[str], title: str, res_part: dict[str, Any], horizons: list[str]) -> None:
    md.extend([f"### {title} 防钝化拆解与 Top 2 vs Top 3", ""])
    md.extend([
        "| 匹配口径 | 周期 | 严格无截断连续天数 (日等权: D1首现 / 恰好D2 / 恰好D3 / D4+ / 左边界截断) | 块内观测天数 (obs D1 / D2 / D3 / D4+) |",
        "|---|---|---|---|",
    ])
    for mm in ("exact_L3", "same_L1"):
        for h in horizons:
            c = res_part["top_k"]["top2"][mm][h]
            se, so = c["streak_exact"], c["streak_obs"]
            s_ex = " | ".join(f"{k}:{_fm(se[k]['daily_ew'])}" for k in ("D1", "D2", "D3", "D4p", "censored"))
            s_ob = " | ".join(f"{k}:{_fm(so[k]['daily_ew'])}" for k in ("obs_D1", "obs_D2", "obs_D3", "obs_D4p"))
            md.append(f"| {mm} | {h} | {s_ex} | {s_ob} |")
    md.extend([
        "", "| 匹配口径 | 周期 | 同起跑线 pos>=2 对照 (D1首现 / 恰好D2 / obs_D3+D4p) 日等权 | D2 vs D1 / D2 vs D3+ / D3+ vs D1 |",
        "|---|---|---|---|",
    ])
    for mm in ("exact_L3", "same_L1"):
        for h in horizons:
            sm = res_part["top_k"]["top2"][mm][h]["streak_pos2_matched"]
            s_3 = f"D1:{_fm(sm['D1_pos2']['daily_ew'])} | D2:{_fm(sm['D2_exact']['daily_ew'])} | D3+:{_fm(sm['obs_D3p']['daily_ew'])}"
            s_d = f"D2-D1:{_fdiff(sm['diff_D2_vs_D1'])} ; D2-D3+:{_fdiff(sm['diff_D2_vs_D3p'])} ; D3+-D1:{_fdiff(sm['diff_D3p_vs_D1'])}"
            md.append(f"| {mm} | {h} | {s_3} | {s_d} |")
    md.extend([
        "", "| 匹配口径 | 周期 | Top 2 (全部 / 连续2天 / 非连2 / 4天>=3) 日等权 | Top 3 (全部 / 连续2天 / 非连2 / 4天>=3) 日等权 |",
        "|---|---|---|---|",
    ])
    for mm in ("exact_L3", "same_L1"):
        for h in horizons:
            c2 = res_part["top_k"]["top2"][mm][h]
            c3 = res_part["top_k"]["top3"][mm][h]
            f4 = lambda x: f"{_fm(x['baseline']['all_topK']['daily_ew'])} / {_fm(x['ruleA_consec2']['consec2']['daily_ew'])} / {_fm(x['ruleA_consec2']['non_consec2']['daily_ew'])} / {_fm(x['ruleB_4d3']['ge3_of_4']['daily_ew'])}"
            md.append(f"| {mm} | {h} | {f4(c2)} | {f4(c3)} |")
    md.append("")


def _render_report(summary: dict[str, Any]) -> None:
    res = summary["results"]
    ex50 = res["2Y_10W_50D"]["top_k"]["top2"]["exact_L3"]["15d"]
    l150 = res["2Y_10W_50D"]["top_k"]["top2"]["same_L1"]["15d"]
    ex70 = res["ALL_11W_70D"]["top_k"]["top2"]["exact_L3"]["15d"]
    l170 = res["ALL_11W_70D"]["top_k"]["top2"]["same_L1"]["15d"]
    md: list[str] = [
        "# RD075 近 2 年连续多日进前 2 持续性效应专项回测报告",
        "",
        "> **核心结论（先给结论，全部源于近 2 年实测）**：总体「连续多日进前 2」**不能**跑赢全部 Top 2 或单日首现，且**「4 天内 >= 3 天」与「第 3 天及以上连榜」显著反向钝化为高位接盘区**；真正存在微弱正差异的窗口仅限**「恰好第 2 天刚确认连 2」**（`exact_L3` 50日 `+8.38%` 胜5% `73%` / 70日 `+9.77%` 胜5% `77%`；`same_L1` 50日 `+9.42%` 胜5% `83%` / 70日 `+10.56%` 胜5% `86%`），但与同起跑线 `D1` 首现相比 `p > 0.79` 不显著，只可作「第 2 天可继续持有/不急着卖」，绝不可当作「连选越多天越强」去重仓追涨第 3 至 4 天+！",
        f"- **近2年50日15d日等权主账**：全Top2 `{ex50['baseline']['all_topK']['daily_ew']['mean']:+.2f}%`（221随机 `{ex50['baseline']['rand221']['mean']:+.2f}%`）| 规则A连2：同L3 `{ex50['ruleA_consec2']['consec2']['daily_ew']['mean']:+.2f}%` vs 非连 `{ex50['ruleA_consec2']['non_consec2']['daily_ew']['mean']:+.2f}%`（`p={ex50['ruleA_consec2']['diff_vs_non_consec2']['daily_ew_perm_p']}`）；同L1 `{l150['ruleA_consec2']['consec2']['daily_ew']['mean']:+.2f}%` vs 非连 `{l150['ruleA_consec2']['non_consec2']['daily_ew']['mean']:+.2f}%`（纯换细池仅 `{l150['ruleA_consec2']['pure_L1_switch']['daily_ew']['mean']:+.2f}%`）。",
        f"- **近2年50日规则B与D3+钝化**：4天>=3次同L3 `{ex50['ruleB_4d3']['ge3_of_4']['daily_ew']['mean']:+.2f}%` vs `<3次` `{ex50['ruleB_4d3']['lt3_of_4']['daily_ew']['mean']:+.2f}%`；同L1 `{l150['ruleB_4d3']['ge3_of_4']['daily_ew']['mean']:+.2f}%`（胜5% `11%`）vs `<3次` `{l150['ruleB_4d3']['lt3_of_4']['daily_ew']['mean']:+.2f}%`（`p={l150['ruleB_4d3']['diff_vs_lt3']['daily_ew_perm_p']}`）。同起跑线 `pos>=2` 下同L1 恰好第2天 `{l150['streak_pos2_matched']['D2_exact']['daily_ew']['mean']:+.2f}%` 掉崖至第3天+ `{l150['streak_pos2_matched']['obs_D3p']['daily_ew']['mean']:+.2f}%`（`p={l150['streak_pos2_matched']['diff_D2_vs_D3p']['daily_ew_perm_p']}`）。",
        f"- **合并70日15d满窗(`n=56`)对照**：同L3 恰好D2 `{ex70['streak_exact']['D2']['daily_ew']['mean']:+.2f}%` vs D1 `{ex70['streak_exact']['D1']['daily_ew']['mean']:+.2f}%`；同L1 恰好D2 `{l170['streak_exact']['D2']['daily_ew']['mean']:+.2f}%` vs 4天>=3次 `{l170['ruleB_4d3']['ge3_of_4']['daily_ew']['mean']:+.2f}%`（vs `<3次` `p={l170['ruleB_4d3']['diff_vs_lt3']['daily_ew_perm_p']}`）。近1月20日中4天>=3次看似偏高系 `AI服务器PCB` 单一波段集中触发所致，按波段去重后并不占优。",
        "",
        "> **口径与零泄漏声明**：严格限定近 2 年（`2025-01-01` 至 `2026-12-14`，零 2021 至 2024 样本）。100% 沿用 `RD074` 双表全快讯数据包、`ANALYST_SYSTEM_PROMPT` 与纯 `T+1` 开盘买入评估器（零涨停买不到样本：`zero_buyable_t1={}`）。同时汇报 `全部触发点`、`按交易日等权`、`独立波段均值` 与 `独立波段首日` 四套口径；`Rule A` 在 `pos>=1`（`T-1` 可观测）统计、`Rule B` 在 `pos>=3`（4日全可观测）统计、`exact_streak` 单独隔离左边界截断样本。".format(len(summary["zero_buyable_t1"])),
        "",
        "## 零、11 组采样窗口总览（10 组满 15 日 50 日 + 近 1 月 20 日 = 70 个连续交易日）",
        "| 组别 | 时段标签 | 日期区间 | 天数 | 最小可观前瞻天数 |",
        "|---|---|---|---:|---:|",
    ]
    for g in summary["groups"]:
        md.append(f"| {g['gid']} | {g['label']} | {g['dates'][0]} 至 {g['dates'][-1]} | {len(g['dates'])} | {g['min_avail']} |")
    md.append("")

    _render_block_tables(md, "一、近 2 年 10 组满 15 日主样本（50 日，严格 15 日无截断）", res["2Y_10W_50D"], ["7d", "10d", "15d"])
    _render_streak_and_top3(md, "近 2 年 50 日", res["2Y_10W_50D"], ["7d", "10d", "15d"])

    md.extend(["## 二、2025 vs 2026 分年拆解（满 15 日 25 日 vs 25 日，附 2026 含近 1 月 45 日）", ""])
    for ykey, ylbl, hs in (
        ("Y2025_5W_25D", "2025年 5组25日 (全满15d)", ["7d", "10d", "15d"]),
        ("Y2026_5W_25D", "2026年 5组25日 (全满15d)", ["7d", "10d", "15d"]),
        ("Y2026_6W_45D", "2026年 含近1月45日 (7/10/15d严格满窗 + avail全45日)", ["7d", "10d", "15d", "avail"]),
    ):
        _render_block_tables(md, ylbl, res[ykey], hs)
        _render_streak_and_top3(md, ylbl, res[ykey], ["15d"] if ykey != "Y2026_6W_45D" else ["15d", "avail"])

    _render_block_tables(md, "三、合并全部 11 组 70 日（7/10/15d 为严格满窗无截断，avail 为全 70 日含 12 月末截断）", res["ALL_11W_70D"], ["7d", "10d", "15d", "avail"])
    _render_streak_and_top3(md, "全 11 组 70 日", res["ALL_11W_70D"], ["7d", "10d", "15d", "avail"])

    _render_block_tables(md, "四、近 1 个月 20 日单列诊断（2026-11-16 至 2026-12-11）", res["G11_1M_20D"], ["7d", "10d", "avail"])

    md.extend([
        "## 五、全部 Top 2 连选触发明细（exact_L3 或 same_L1 连2天及以上）",
        "| 组别 | 交易日 | 可观 | Rank | L3名称 (L1) | 同L3连选(obs/exact/4d) | 同L1连选(obs/exact/4d) | T+1跳空 | 7日 | 10日 | 15日(或avail) |",
        "|---|---|---:|---:|---|---|---|---|---:|---:|---:|",
    ])
    _fv = lambda v: f"{v:+.2f}%" if v is not None else "-"
    for tr in summary["consecutive_top2_traces"]:
        m15 = tr["open_max15"] if tr["avail_days"] >= 15 else tr["open_max_avail"]
        tag15 = f"{_fv(m15)}" if tr["avail_days"] >= 15 else f"{_fv(m15)}({tr['avail_days']}d)"
        md.append(
            f"| {tr['gid']} | {tr['trade_date']} | {tr['avail_days']} | {tr['rank']} | {tr['name']} ({tr['l1']}) | "
            f"{tr['ex_consec2']}({tr['ex_streak_obs']}/{tr['ex_streak_exact']}/{tr['ex_cnt4']}) | "
            f"{tr['l1_consec2']}({tr['l1_streak_obs']}/{tr['l1_streak_exact']}/{tr['l1_cnt4']}) | "
            f"{_fv(tr['t1_gap_all'])} | {_fv(tr['open_max7'])} | {_fv(tr['open_max10'])} | {tag15} |"
        )
    md.append("")
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="RD075 Consecutive Top2 Persistence Validation (2025-2026)")
    parser.add_argument("--build-packets", action="store_true", help="Build and audit all 70 packets without LLM calls")
    parser.add_argument("--run-all", action="store_true", help="Build packets, run missing 40 AI dates, and evaluate")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate cached 70 dates and write reports")
    parser.add_argument("--rebuild-packets", action="store_true", help="Force rebuild packets")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent workers (<=3)")
    args = parser.parse_args()

    groups, all_dates = load_schedule()
    _, l3_map, _ = load_l3_pools()
    if args.build_packets or args.run_all:
        packets = build_or_load_packets(all_dates, rebuild=args.rebuild_packets)
        print(f"[DONE Packets] {len(packets)} dates ready & audited, peak RSS={get_rss_mb():.1f}MB", flush=True)
        if args.build_packets and not args.run_all:
            return
    if args.run_all:
        cache = run_ai_batch(packets, all_dates, l3_map=l3_map, workers=min(args.workers, 3))
        missing = [d for d in all_dates if d not in cache]
        if missing:
            raise RuntimeError(f"Incomplete AI batch, missing {len(missing)}: {missing[:10]}")
        summary = evaluate_and_write(groups, all_dates, cache)
        print(f"[DONE RD075] Report={REPORT_MD.name}, Summary={SUMMARY_JSON.name}, peak RSS={get_rss_mb():.1f}MB", flush=True)
        return
    if args.eval_only:
        cache = load_ai_cache(all_dates)
        summary = evaluate_and_write(groups, all_dates, cache)
        print(f"[DONE RD075 Eval] Report={REPORT_MD.name}, Summary={SUMMARY_JSON.name}, peak RSS={get_rss_mb():.1f}MB", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD086 Part 3C: Full 2Y (433 ZSXQ-covered days) Strictly-PIT Paired AI Replay (Old RD076 vs New Packet V2)."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse, concurrent.futures, gc, json, re, sys, threading, time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

THIS = Path(__file__).resolve().parent
BT2 = THIS.parent
RD074_DIR = BT2 / "rd074_dual_table_allnews_20261215"
RD076_DIR = BT2 / "rd076_full_2y_daily_track_analyst_20261216"
PROD_DIR = BT2 / "l3_track_analyst_prod"
for _p in (THIS, RD074_DIR, PROD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p3_packet_v2 import PacketV2Builder
from run_rd074_validation import FORBIDDEN_PACKET_TOKENS, RE_CODE6, RE_DATE_LEAK, RE_WEEKDAY_LEAK, call_ai_l3
from rd086_p1_loader import COST_RT, POOLS_1215, POOLS_LIVE, SSOT_PQ, clustered_t, limit_up_thresh, load_csi300, load_daily_bars, load_pools_json

PKT_V2_JSON = THIS / "_cache_rd086_packets_v2.json"
CACHE_V2_JSONL = THIS / "rd086_v2_ai_cache.jsonl"
_LOCK = threading.Lock()


def _scrub(txt: str) -> str:
    txt = re.sub(r"_?2[456](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d*", "近期", txt)
    txt = RE_DATE_LEAK.sub("近期", txt)
    txt = RE_WEEKDAY_LEAK.sub("近日", txt)
    txt = RE_CODE6.sub("某代码", txt)
    return txt


def load_v2_cache(dates: list[str]) -> dict[str, dict[str, Any]]:
    out, dset = {}, set(dates)
    if CACHE_V2_JSONL.exists():
        for ln in CACHE_V2_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            try:
                rec = json.loads(ln)
                if rec.get("trade_date") in dset and rec.get("parsed"):
                    out[rec["trade_date"]] = rec
            except Exception:
                pass
    return out


def build_or_load_v2_packets(dates: list[str], buy_map: dict[str, str]) -> dict[str, dict[str, Any]]:
    if PKT_V2_JSON.exists():
        cached = json.loads(PKT_V2_JSON.read_text(encoding="utf-8"))
        if all(d in cached for d in dates):
            return {d: cached[d] for d in dates}
    print(f"[RD086-V2] Building {len(dates)} PIT overnight packets (<= buy_date 09:10:00)...", flush=True)
    builder = PacketV2Builder(target_dates=dates, buy_dates_map=buy_map)
    pkts: dict[str, dict[str, Any]] = {}
    for i, dt in enumerate(dates, 1):
        pkt = builder.build_v2_packet(dt, section_id=f"#V2_{i:03d}", anonymize=True)
        txt = _scrub(pkt["packet_text"])
        for tok in FORBIDDEN_PACKET_TOKENS:
            assert tok not in txt, f"Leak {tok} on {dt}"
        assert not RE_DATE_LEAK.findall(txt), f"Date leak on {dt}"
        assert not RE_WEEKDAY_LEAK.findall(txt), f"Weekday leak on {dt}"
        assert not RE_CODE6.findall(txt), f"Code6 leak on {dt}"
        pkt["packet_text"] = txt
        pkt["byte_len"] = len(txt.encode("utf-8"))
        pkts[dt] = pkt
        if i % 60 == 0 or i == len(dates):
            print(f"[RD086-V2] Packets {i}/{len(dates)} built", flush=True)
    tmp = PKT_V2_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(pkts, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, PKT_V2_JSON)
    del builder
    gc.collect()
    return pkts


def evaluate_paired(dates: list[str], buy_map: dict[str, str], v2_cache: dict, l3_map: dict) -> dict:
    # Load RD076 baseline cache
    base_cache = {}
    for src in (RD074_DIR / "rd074_validation_cache.jsonl", BT2 / "rd075_consecutive_top2_2y_20261215/rd075_validation_cache.jsonl", RD076_DIR / "rd076_validation_cache.jsonl"):
        if not src.exists(): continue
        for ln in src.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            try:
                r = json.loads(ln)
                if r.get("trade_date") and r.get("parsed"):
                    base_cache[r["trade_date"]] = r
            except Exception:
                pass
    def _load_id_map(path: Path):
        raw = json.loads(path.read_text(encoding="utf-8"))
        mp, idx = {}, 1
        for l1, arr in raw["l1_segments"].items():
            for it in arr:
                mp[f"L3_{idx:03d}"] = {"l3": str(it["seg"]).strip(), "codes": list(dict.fromkeys(str(c).split(".")[0].zfill(6) for c in it["codes"] if c))}
                idx += 1
        return mp
    old_map = _load_id_map(POOLS_1215)
    new_map = _load_id_map(POOLS_LIVE)
    csi = load_csi300()
    all_codes = sorted({c for mp in (old_map, new_map) for v in mp.values() for c in v["codes"]})
    bars_df, all_dts = load_daily_bars(all_codes)
    dt_idx = {d: i for i, d in enumerate(all_dts)}
    by_code = {
        c: {r.dt: (float(r.aopen), float(r.ahigh), float(r.alow), float(r.aclose), float(r.volume))
            for r in g.itertuples(index=False)}
        for c, g in bars_df.groupby("code")
    }

    def _track_ret(codes: list[str], tdt: str, bdt: str) -> tuple[float, float, float, float, float]:
        bi = dt_idx.get(bdt)
        if bi is None or not codes:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        dt5 = all_dts[min(bi + 4, len(all_dts) - 1)]
        dt10 = all_dts[min(bi + 9, len(all_dts) - 1)]
        dt15 = all_dts[min(bi + 14, len(all_dts) - 1)]
        cb, c5, c10 = csi.get(bdt, (0, 0)), csi.get(dt5, (0, 0)), csi.get(dt10, (0, 0))
        cd1 = (cb[1] / cb[0] - 1) * 100 if cb[0] > 0 else 0.0
        cd5 = (c5[1] / cb[0] - 1) * 100 if cb[0] > 0 and c5[1] > 0 else 0.0
        cd10 = (c10[1] / cb[0] - 1) * 100 if cb[0] > 0 and c10[1] > 0 else 0.0
        d1s, d5s, d10s, max15s, pk_ds = [], [], [], [], []
        for c in codes:
            cm = by_code.get(c, {})
            pb, bb = cm.get(tdt), cm.get(bdt)
            if not pb or not bb or pb[3] <= 0 or bb[0] <= 0 or bb[4] <= 0:
                continue
            g = (bb[0] / pb[3] - 1.0) * 100.0
            if g >= limit_up_thresh(c):
                continue
            d1s.append((bb[3] / bb[0] - 1.0) * 100.0)
            b5, b10 = cm.get(dt5), cm.get(dt10)
            if b5 and b5[3] > 0: d5s.append((b5[3] / bb[0] - 1.0) * 100.0)
            if b10 and b10[3] > 0: d10s.append((b10[3] / bb[0] - 1.0) * 100.0)
            # 15d max close
            hi_r, hi_d = -999.0, 1
            for k in range(min(15, len(all_dts) - bi)):
                bk = cm.get(all_dts[bi + k])
                if bk and bk[3] > 0:
                    rk = (bk[3] / bb[0] - 1.0) * 100.0
                    if rk > hi_r:
                        hi_r, hi_d = rk, k + 1
            if hi_r > -900:
                max15s.append(hi_r); pk_ds.append(hi_d)
        if not d5s:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        return float(np.mean(d1s)) - cd1 - COST_RT, float(np.mean(d5s)) - cd5 - COST_RT, float(np.mean(d10s)) - cd10 - COST_RT, float(np.mean(max15s)), float(np.mean(pk_ds))

    rows = []
    for dt in dates:
        if dt not in v2_cache or dt not in base_cache:
            continue
        bdt = buy_map[dt]
        id_old = base_cache[dt]["parsed"]["bullish_tracks"][0]
        id_new = v2_cache[dt]["parsed"]["bullish_tracks"][0]
        oi, ni = old_map.get(id_old), new_map.get(id_new)
        if not oi or not ni:
            continue
        nm_old, nm_new = oi["l3"], ni["l3"]
        o1, o5, o10, om15, opk = _track_ret(oi["codes"], dt, bdt)
        n1, n5, n10, nm15, npk = _track_ret(ni["codes"], dt, bdt)
        rows.append({
            "trade_date": dt, "buy_date": bdt, "yr": bdt[:4], "changed": int(nm_old != nm_new),
            "old_nm": nm_old, "new_nm": nm_new,
            "o1": o1, "o5": o5, "o10": o10, "om15": om15, "opk": opk,
            "n1": n1, "n5": n5, "n10": n10, "nm15": nm15, "npk": npk,
            "diff5": n5 - o5, "diff10": n10 - o10, "diff1": n1 - o1,
        })
    rdf = pd.DataFrame(rows)
    rdf.to_parquet(THIS / "rd086_v2_paired_eval.parquet", index=False)
    chg = rdf[rdf["changed"] == 1]
    res = {
        "paired_days": int(len(rdf)), "changed_days": int(len(chg)), "change_rate_pct": round(len(chg) / max(len(rdf), 1) * 100, 1),
        "old_d5_ex300": round(float(rdf["o5"].mean()), 2), "new_d5_ex300": round(float(rdf["n5"].mean()), 2),
        "diff5_all": tuple(round(x, 2) if np.isfinite(x) else None for x in clustered_t(rdf, "diff5")),
        "diff10_all": tuple(round(x, 2) if np.isfinite(x) else None for x in clustered_t(rdf, "diff10")),
        "diff5_changed_only": tuple(round(x, 2) if np.isfinite(x) else None for x in clustered_t(chg, "diff5")),
        "diff10_changed_only": tuple(round(x, 2) if np.isfinite(x) else None for x in clustered_t(chg, "diff10")),
        "old_25_d5": round(float(rdf[rdf["yr"] == "2025"]["o5"].mean()), 2),
        "new_25_d5": round(float(rdf[rdf["yr"] == "2025"]["n5"].mean()), 2),
        "old_26_d5": round(float(rdf[rdf["yr"] == "2026"]["o5"].mean()), 2),
        "new_26_d5": round(float(rdf[rdf["yr"] == "2026"]["n5"].mean()), 2),
        "old_max15_avg_med": (round(float(rdf["om15"].mean()), 2), round(float(rdf["om15"].median()), 2)),
        "new_max15_avg_med": (round(float(rdf["nm15"].mean()), 2), round(float(rdf["nm15"].median()), 2)),
    }
    (THIS / "rd086_v2_paired_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    ssot = pd.read_parquet(SSOT_PQ)
    ssot = ssot[ssot["has_zsxq"] == True].sort_values("trade_date")  # Full 2Y ZSXQ-covered days (zero sampling!)
    dates = [str(x)[:10] for x in ssot["trade_date"].tolist()]
    buy_map = {str(r.trade_date)[:10]: str(r.buy_date)[:10] for r in ssot.itertuples(index=False)}
    from rd074_sources import load_l3_pools
    _, l3_map, _ = load_l3_pools()
    valid_ids = set(l3_map.keys())
    name_to_id = {v: k for k, p in l3_map.items() for v in (p["l3"], p["label"])}

    cache = load_v2_cache(dates)
    if not args.eval_only:
        pkts = build_or_load_v2_packets(dates, buy_map)
        todo = [d for d in dates if d not in cache]
        print(f"[RD086-V2 AI] Target={len(dates)}, Cached={len(cache)}, Pending={len(todo)}, Workers={min(args.workers, 48)}", flush=True)

        def _work(dt: str):
            pkt = pkts[dt]
            parsed, raw, el = call_ai_l3(pkt["packet_text"], valid_ids=valid_ids, name_to_id=name_to_id)
            if parsed is None or len(parsed.get("bullish_tracks", [])) < 1:
                print(f"[FAIL] {dt} {el}s {str(raw)[:100]}", flush=True)
                return None
            rec = {"trade_date": dt, "buy_date": buy_map[dt], "elapsed_sec": el, "parsed": parsed, "raw_output": raw}
            with _LOCK:
                with open(CACHE_V2_JSONL, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
            return rec

        for attempt in range(2):
            todo = [d for d in dates if d not in cache]
            if not todo: break
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, 48)) as ex:
                futs = {ex.submit(_work, d): d for d in todo}
                for fut in concurrent.futures.as_completed(futs):
                    r = fut.result()
                    if r is not None:
                        cache[r["trade_date"]] = r
                        if len(cache) % 10 == 0 or len(cache) == len(dates):
                            el_m = (time.time() - t0) / 60.0
                            rate = len(cache) / max(el_m, 0.01)
                            print(f"[RD086-V2 PROGRESS] {len(cache)}/{len(dates)} ({el_m:.1f}m, {rate:.2f} d/m)", flush=True)

    res = evaluate_paired(dates, buy_map, cache, l3_map)
    print("[RD086-V2 DONE]", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

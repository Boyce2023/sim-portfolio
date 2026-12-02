#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_fetch_30m_cache.py
Build zero-lookahead 30-minute half-day summary cache for all manifest (code, date) pairs.
1. Aggregate covered local 5m bars into exact half-day summary schema.
2. Fetch index & broad ETF 15m/30m bars from Baostock.
3. Fetch Phase 1 (M2 + M3 + S1 + S4 + S3) then Phase 2 (remaining S2) from Baostock
   using optimal gap<=13d date-span clustering and persistent checkpointing.
Strictly Baostock + local 5m parquet only, SQLite ?mode=ro only, RSS < 1800 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import resource
import sqlite3
import sys
import time
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_midday_extension_audit_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
CKPT_DIR = OUT_DIR / "_fetch_ckpt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def summarize_bars(df: pd.DataFrame, source_tag: str) -> pd.DataFrame:
    """Summarize sorted intraday bars per (code, date) into unified half-day & 13:00 execution metrics."""
    if df.empty:
        return pd.DataFrame()
    d = df.sort_values(["code", "date", "hhmm_int"]).reset_index(drop=True)
    am = d[d["hhmm_int"] <= 1130]
    pm = d[d["hhmm_int"] > 1130]
    pm_1330 = d[(d["hhmm_int"] > 1130) & (d["hhmm_int"] <= 1330)]

    am_g = am.groupby(["code", "date"], sort=False).agg(
        o_0930=("open", "first"),
        h_am=("high", "max"),
        l_am=("low", "min"),
        c_1130=("close", "last"),
        vol_am=("volume", "sum"),
        amt_am=("amount", "sum"),
        n_am_bars=("close", "count"),
    )
    pm_g = pm.groupby(["code", "date"], sort=False).agg(
        o_1300=("open", "first"),
        h_pm=("high", "max"),
        l_pm=("low", "min"),
        c_1500=("close", "last"),
        vol_pm=("volume", "sum"),
        amt_pm=("amount", "sum"),
        n_pm_bars=("close", "count"),
    )
    b1330 = pm_1330.groupby(["code", "date"], sort=False).agg(
        h_1330=("high", "max"),
        l_1330=("low", "min"),
        c_1330=("close", "last"),
        amt_1330=("amount", "sum"),
    )
    out = am_g.join(pm_g, how="outer").join(b1330, how="left").reset_index()
    out["vol_day"] = out["vol_am"].fillna(0.0) + out["vol_pm"].fillna(0.0)
    out["amt_day"] = out["amt_am"].fillna(0.0) + out["amt_pm"].fillna(0.0)
    out["source"] = source_tag
    return out


def build_local_cache(manifest: pd.DataFrame) -> pd.DataFrame:
    need = set(zip(manifest["code"].astype(str), manifest["date"].astype(str)))
    parts: list[pd.DataFrame] = []
    seen: set[tuple[str, str]] = set()

    parq_specs = [
        (SIM / "data/all_strategies_5m_complete_pit.parquet", "c6", "date", "local_all5m"),
        (SIM / "backtests_astock2/data_5y/cand_3to4_5m_bars.parquet", "c6", "date", "local_3to4"),
        (SIM / "backtests_astock/ablation_1to2_price60_20261119/gt60_5m_patch.parquet", "c6", "date", "local_gt60"),
        (SIM / "backtests_astock/open_miss_pullback_audit_20261202/baostock_5m_backfill.parquet", "c6", "date", "local_bf5m"),
        (SIM / "backtests_astock2/rd052_leader_limitdown_exit_score_20261127/rd052_5m_bars_cache.parquet", "c6", "dt", "local_rd052"),
        (SIM / "backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet", "c6", "dt", "local_rd053"),
        (SIM / "backtests_astock2/rd039_single_strat_sharpe_lift_20261126/front1_2to3_20cm_cond/_cache_5m_baostock_patch.parquet", "c6", "date", "local_rd039"),
    ]
    for fp, c_col, d_col, tag in parq_specs:
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        df["code"] = df[c_col].astype(str).str.zfill(6)
        df["date"] = df[d_col].astype(str).str[:10]
        df["hhmm_int"] = df["hhmm_int"].astype(int)
        keys = list(zip(df["code"], df["date"]))
        mask = [k in need and k not in seen for k in keys]
        sub = df[mask][["code", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]].copy()
        if not sub.empty:
            for k in zip(sub["code"], sub["date"]):
                seen.add(k)
            parts.append(summarize_bars(sub, tag))

    db_fb = SIM / "backtests_astock2/data_5y/firstboard_5m_5y_pit.db"
    if db_fb.exists():
        con = sqlite3.connect(f"file:{db_fb}?mode=ro", uri=True)
        fb_pairs = [(str(c).zfill(6), str(d)[:10]) for c, d in con.execute("SELECT DISTINCT sec_code, trade_date FROM firstboard_5m_kline").fetchall()]
        take_pairs = [p for p in fb_pairs if p in need and p not in seen]
        if take_pairs:
            need_dates = sorted({d for _, d in take_pairs})
            take_set = set(take_pairs)
            fb_rows = []
            for i0 in range(0, len(need_dates), 200):
                chunk_d = need_dates[i0 : i0 + 200]
                q = f"SELECT sec_code, trade_date, bar_time, open, high, low, close, volume, amount FROM firstboard_5m_kline WHERE trade_date IN ({','.join(['?']*len(chunk_d))})"
                for r in con.execute(q, chunk_d).fetchall():
                    k = (str(r[0]).zfill(6), str(r[1])[:10])
                    if k in take_set:
                        bt_s = str(r[2]).replace(":", "")[:4]
                        fb_rows.append((k[0], k[1], int(bt_s), float(r[3]), float(r[4]), float(r[5]), float(r[6]), float(r[7]), float(r[8])))
            if fb_rows:
                fb_df = pd.DataFrame(fb_rows, columns=["code", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
                for k in zip(fb_df["code"], fb_df["date"]):
                    seen.add(k)
                parts.append(summarize_bars(fb_df, "local_fb5m"))
        con.close()

    res = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    res.to_parquet(OUT_DIR / "cache_30m_local.parquet", index=False)
    print(f"[Local 5m] summarized {len(res)} pairs | RSS={rss_mb()} MB", flush=True)
    return res


def fetch_index_intraday() -> None:
    out_p = OUT_DIR / "cache_index_intraday.parquet"
    if out_p.exists():
        print(f"[Index] cached at {out_p}", flush=True)
        return
    lg = bs.login()
    assert lg.error_code == "0", lg.error_msg
    specs = [
        ("sz.399300", "15", "2023-08-01", "2024-09-30"),
        ("sz.399006", "15", "2023-08-01", "2024-09-30"),
        ("sz.399852", "15", "2023-08-01", "2024-09-30"),
        ("sz.159915", "15", "2023-08-01", "2026-11-27"),
        ("sh.510300", "30", "2026-01-01", "2026-11-27"),
        ("sh.512100", "30", "2026-01-01", "2026-11-27"),
    ]
    all_rows = []
    for code, freq, sd, ed in specs:
        rs = bs.query_history_k_data_plus(code, "date,time,open,high,low,close,volume,amount", start_date=sd, end_date=ed, frequency=freq, adjustflag="3")
        cnt = 0
        while rs.error_code == "0" and rs.next():
            r = rs.get_row_data()
            hh = int(str(r[1])[8:12])
            all_rows.append((code, freq, r[0], hh, float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6] or 0), float(r[7] or 0)))
            cnt += 1
        print(f"[Index] {code} f={freq}: {cnt} bars", flush=True)
    bs.logout()
    df = pd.DataFrame(all_rows, columns=["code", "freq", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
    df.to_parquet(out_p, index=False)


def build_spans(pairs_df: pd.DataFrame, max_gap_days: int = 13) -> list[tuple[str, str, str, list[str]]]:
    """Group (code, date) pairs into contiguous baostock date-range queries (max_gap_days<=13)."""
    if pairs_df.empty:
        return []
    df = pairs_df[["code", "date"]].drop_duplicates().copy()
    df["dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["code", "dt"]).reset_index(drop=True)
    spans: list[tuple[str, str, str, list[str]]] = []
    for c, g in df.groupby("code", sort=True):
        dts = g["dt"].to_numpy()
        d_strs = g["date"].tolist()
        s_i = 0
        for i in range(1, len(dts)):
            gap = int((dts[i] - dts[i - 1]).astype("timedelta64[D]").astype(int))
            if gap > max_gap_days:
                spans.append((str(c), d_strs[s_i], d_strs[i - 1], d_strs[s_i:i]))
                s_i = i
        spans.append((str(c), d_strs[s_i], d_strs[-1], d_strs[s_i:]))
    return spans


def _bs_code(c6: str) -> str:
    return ("sh." if c6.startswith(("6", "9")) else "sz.") + c6


def fetch_spans_phase(phase_name: str, pairs_df: pd.DataFrame, already_have: set[tuple[str, str]]) -> pd.DataFrame:
    out_p = OUT_DIR / f"cache_30m_{phase_name}.parquet"
    if out_p.exists():
        cached = pd.read_parquet(out_p)
        print(f"[{phase_name}] loaded completed cache: {len(cached)} rows", flush=True)
        return cached

    # Load any existing checkpoint parts
    ckpt_parts = sorted(CKPT_DIR.glob(f"{phase_name}_part_*.parquet"))
    done_dfs = [pd.read_parquet(p) for p in ckpt_parts]
    done_keys = set(already_have)
    for cdf in done_dfs:
        for c, d in zip(cdf["code"].astype(str), cdf["date"].astype(str)):
            done_keys.add((c, d))

    miss_p = CKPT_DIR / f"{phase_name}_misses.json"
    missed_pairs: set[tuple[str, str]] = set(tuple(x) for x in json.loads(miss_p.read_text())) if miss_p.exists() else set()
    done_or_miss = done_keys | missed_pairs

    rem_mask = [((str(c), str(d)) not in done_or_miss) for c, d in zip(pairs_df["code"], pairs_df["date"])]
    rem_df = pairs_df[rem_mask]
    spans = build_spans(rem_df, max_gap_days=13)
    print(f"[{phase_name}] remaining pairs={len(rem_df)} -> {len(spans)} spans (already done={len(done_keys)}, misses={len(missed_pairs)})", flush=True)
    if not spans:
        res = pd.concat(done_dfs, ignore_index=True) if done_dfs else pd.DataFrame()
        res.to_parquet(out_p, index=False)
        return res

    lg = bs.login()
    assert lg.error_code == "0", lg.error_msg
    part_idx = len(ckpt_parts)
    buf_rows: list[tuple] = []
    t0 = time.time()

    def _flush(p_idx: int) -> None:
        if buf_rows:
            raw_df = pd.DataFrame(buf_rows, columns=["code", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
            summ = summarize_bars(raw_df, "baostock_30m")
            summ.to_parquet(CKPT_DIR / f"{phase_name}_part_{p_idx:04d}.parquet", index=False)
            done_dfs.append(summ)
            buf_rows.clear()
        miss_p.write_text(json.dumps(sorted(list(missed_pairs))), encoding="utf-8")

    for idx, (c6, sd, ed, target_dates) in enumerate(spans, 1):
        bc = _bs_code(c6)
        tset = set(target_dates)
        got_dates: set[str] = set()
        ok_query = False
        for attempt in range(3):
            try:
                rs = bs.query_history_k_data_plus(
                    bc, "date,time,open,high,low,close,volume,amount",
                    start_date=sd, end_date=ed, frequency="30", adjustflag="3",
                )
                if rs.error_code != "0":
                    raise RuntimeError(f"bs error {rs.error_code}: {rs.error_msg}")
                tmp = []
                while rs.next():
                    r = rs.get_row_data()
                    ds = str(r[0])[:10]
                    if ds in tset and r[2] != "" and r[5] != "":
                        hh = int(str(r[1])[8:12])
                        tmp.append((c6, ds, hh, float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6] or 0.0), float(r[7] or 0.0)))
                        got_dates.add(ds)
                buf_rows.extend(tmp)
                ok_query = True
                break
            except Exception as exc:
                print(f"[{phase_name}] retry {attempt+1}/3 for {bc} {sd}..{ed}: {exc}", flush=True)
                try:
                    bs.logout()
                except Exception:
                    pass
                time.sleep(1.5 * (attempt + 1))
                lg = bs.login()
        if not ok_query:
            print(f"[{phase_name}] FAILED span {bc} {sd}..{ed}", flush=True)
        else:
            for d in target_dates:
                if d not in got_dates:
                    missed_pairs.add((c6, d))

        if idx % 250 == 0:
            _flush(part_idx)
            part_idx += 1
            el = time.time() - t0
            rate = idx / max(el, 1e-6)
            eta_min = (len(spans) - idx) / max(rate, 1e-6) / 60.0
            print(f"[{phase_name}] {idx}/{len(spans)} spans ({idx/len(spans)*100:.1f}%) | elapsed={el/60:.1f}m ETA={eta_min:.1f}m | RSS={rss_mb()} MB", flush=True)

    _flush(part_idx)
    try:
        bs.logout()
    except Exception:
        pass
    res = pd.concat(done_dfs, ignore_index=True).drop_duplicates(["code", "date"]) if done_dfs else pd.DataFrame()
    res.to_parquet(out_p, index=False)
    print(f"[{phase_name}] DONE total={len(res)} rows in {(time.time()-t0)/60:.1f}m | misses={len(missed_pairs)} | RSS={rss_mb()} MB", flush=True)
    return res


def main() -> None:
    manifest = pd.read_parquet(OUT_DIR / "fetch_manifest.parquet")
    local_df = build_local_cache(manifest)
    fetch_index_intraday()

    have_local = set(zip(local_df["code"].astype(str), local_df["date"].astype(str))) if not local_df.empty else set()
    p1_mask = manifest["m2"] | manifest["m3"] | manifest["s1"] | manifest["s4"] | manifest["s3"]
    p1_df = manifest[p1_mask].copy()
    p2_df = manifest[~p1_mask].copy()

    df_p1 = fetch_spans_phase("phase1", p1_df, have_local)
    have_p1 = have_local | (set(zip(df_p1["code"].astype(str), df_p1["date"].astype(str))) if not df_p1.empty else set())
    df_p2 = fetch_spans_phase("phase2", p2_df, have_p1)

    all_dfs = [x for x in (local_df, df_p1, df_p2) if not x.empty]
    merged = pd.concat(all_dfs, ignore_index=True).drop_duplicates(["code", "date"], keep="first").reset_index(drop=True)
    merged.to_parquet(OUT_DIR / "cache_30m_bars.parquet", index=False)
    print(f"[ALL DONE] cache_30m_bars.parquet rows={len(merged)} / manifest={len(manifest)} ({len(merged)/len(manifest)*100:.2f}%) | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()

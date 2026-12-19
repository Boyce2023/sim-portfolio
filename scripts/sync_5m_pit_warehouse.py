#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""sync_5m_pit_warehouse.py — Resumable, atomic, 2-worker Baostock 5m PIT warehouse builder/updater."""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import baostock as bs
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
MAIN_5M_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
COVERAGE_META_JSON = SIM / "data/all_strategies_5m_coverage_meta.json"
DEFAULT_QUEUE_PQ = SIM / "data/wave2_5m_backfill_queue_astock.parquet"
A_DAILY_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
LOCK_PATH = SIM / "data/.locks/sync_5m_pit_warehouse.lock"
CANON_COLS = ["c6", "date", "time", "open", "high", "low", "close", "volume", "amount", "hhmm", "hhmm_int"]

LOCAL_OHLCVA_CACHES = [
    MAIN_5M_PQ,
    SIM / "data/wave2_paofu_20cm_5m_pit.parquet",
    SIM / "data/wave2_astock2_5m_pit.parquet",
    SIM / "data/wave2_core30_dip_5m_pit.parquet",
    SIM / "data/wave2_laiwuying_5m_pit.parquet",
    SIM / "data/wave2_intraday_5m_pit.parquet",
    SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/exit_5m_20cm.parquet",
    SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/intraday_5m_20cm_full.parquet",
    SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/baostock_5m_v231_backfill.parquet",
    SIM / "backtests_astock/rd_zsxq_intraday_5m_scoring_20261204/_cache/intraday_5m_unbiased.parquet",
    SIM / "backtests_astock2/data_5y/cand_3to4_5m_bars.parquet",
    SIM / "backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet",
]


def _normalize_5m_df(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "dt" in d.columns and "date" not in d.columns:
        d = d.rename(columns={"dt": "date"})
    d["c6"] = d["c6"].astype(str).str.zfill(6)
    d["date"] = d["date"].astype(str).str[:10]
    d["hhmm_int"] = pd.to_numeric(d["hhmm_int"], errors="coerce").fillna(0).astype("int64")
    d["hhmm"] = d["hhmm_int"].astype(str).str.zfill(4)
    if "time" not in d.columns:
        d["time"] = d["date"].str.replace("-", "", regex=False) + d["hhmm"] + "00000"
    for col in ("open", "high", "low", "close", "volume", "amount"):
        d[col] = pd.to_numeric(d[col], errors="coerce").astype("float64")
    return d[CANON_COLS]


def _harvest_local(need_pairs: set[tuple[str, str]]) -> pd.DataFrame:
    frames = []
    rem = set(need_pairs)
    for cp in LOCAL_OHLCVA_CACHES:
        if not rem or not cp.exists():
            continue
        try:
            cdf = pd.read_parquet(cp)
            dcol = "date" if "date" in cdf.columns else "dt"
            if not {"c6", dcol, "hhmm_int", "open", "high", "low", "close", "volume", "amount"}.issubset(cdf.columns):
                continue
            cdf["c6"] = cdf["c6"].astype(str).str.zfill(6)
            cdf[dcol] = cdf[dcol].astype(str).str[:10]
            keys = list(zip(cdf["c6"], cdf[dcol]))
            mask = [k in rem for k in keys]
            if any(mask):
                hit = _normalize_5m_df(cdf.loc[mask])
                frames.append(hit)
                found = set(zip(hit["c6"], hit["date"]))
                rem -= found
                print(f"  [local-harvest] {cp.name}: +{len(found):,} pairs ({len(hit):,} rows)", flush=True)
        except Exception as e:
            print(f"  [WARN] skip {cp.name}: {e}", flush=True)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CANON_COLS)


def _build_queries(pairs: list[tuple[str, str]], max_gap: int = 45) -> list[tuple[str, str, str, set[str]]]:
    by_c: dict[str, list[str]] = {}
    for c6, dt in pairs:
        by_c.setdefault(c6, []).append(dt)
    out = []
    for c6, dts in sorted(by_c.items()):
        dts = sorted(set(dts))
        s = e = dts[0]
        bucket = {dts[0]}
        for d in dts[1:]:
            if (datetime.date.fromisoformat(d) - datetime.date.fromisoformat(e)).days <= max_gap:
                e = d
                bucket.add(d)
            else:
                out.append((c6, s, e, bucket))
                s = e = d
                bucket = {d}
        out.append((c6, s, e, bucket))
    return out


def _patch_baostock_recv() -> None:
    """Empty recv() = server closed connection (prevent 100% CPU spin EOF loop, ref cn_price_db_update.py)."""
    import baostock.util.socketutil as S
    cons, context = S.cons, S.context

    def send_msg(msg):
        try:
            s = getattr(context, "default_socket", None)
            if s is None:
                return None
            s.settimeout(12.0)
            s.send(bytes(msg + "\n", encoding="utf-8"))
            receive = b""
            while receive[-13:] != b"<![CDATA[]]>\n":
                r = s.recv(8192)
                if not r:
                    raise ConnectionError("baostock server closed connection (empty recv)")
                receive += r
            head_str = bytes.decode(receive[0:cons.MESSAGE_HEADER_LENGTH])
            head_arr = head_str.split(cons.MESSAGE_SPLIT)
            if head_arr[1] in cons.COMPRESSED_MESSAGE_TYPE_TUPLE:
                n = int(head_arr[2])
                body = receive[cons.MESSAGE_HEADER_LENGTH:cons.MESSAGE_HEADER_LENGTH + n]
                return head_str + bytes.decode(S.zlib.decompress(body))
            return bytes.decode(receive)
        except Exception:
            return None

    S.send_msg = send_msg


def _worker_fetch(args: tuple[int, list[tuple[str, str, str, set[str]]]]) -> tuple[list[tuple], int]:
    wid, q_list = args
    socket.setdefaulttimeout(12.0)
    bs.common.contants.BAOSTOCK_SERVER_IP = "114.94.20.42"
    _patch_baostock_recv()

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"worker {wid} login fail: {lg.error_msg}")
    rows_out: list[tuple] = []
    no_data = 0
    try:
        for c6, s_dt, e_dt, t_dts in q_list:
            bc = f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"
            fetched = []
            for att in range(3):
                try:
                    rs = bs.query_history_k_data_plus(
                        bc, "date,time,open,high,low,close,volume,amount",
                        start_date=s_dt, end_date=e_dt, frequency="5", adjustflag="3",
                    )
                    if rs.error_code == "0":
                        while rs.next():
                            fetched.append(rs.get_row_data())
                        break
                    if "黑名单" in str(rs.error_msg) or "blacklist" in str(rs.error_msg).lower():
                        raise RuntimeError(f"BAOSTOCK_BLACKLISTED: {rs.error_msg}")
                    raise RuntimeError(rs.error_msg)
                except Exception as ex:
                    if "黑名单" in str(ex) or "BAOSTOCK_BLACKLISTED" in str(ex):
                        raise
                    try: bs.logout()
                    except Exception: pass
                    time.sleep(0.5 * (att + 1))
                    lg2 = bs.login()
                    if lg2.error_code != "0":
                        raise RuntimeError(f"worker {wid} relogin fail: {lg2.error_msg}")
            if not fetched:
                no_data += len(t_dts)
            else:
                for rr in fetched:
                    dt_r = str(rr[0])[:10]
                    if dt_r not in t_dts:
                        continue
                    tm_s = str(rr[1])
                    hh_s = tm_s[8:12]
                    rows_out.append((
                        c6, dt_r, tm_s,
                        float(rr[2] or 0.0), float(rr[3] or 0.0), float(rr[4] or 0.0), float(rr[5] or 0.0),
                        float(rr[6] or 0.0), float(rr[7] or 0.0), hh_s, int(hh_s),
                    ))
    finally:
        try: bs.logout()
        except Exception: pass
    return rows_out, no_data


def write_5m_coverage_meta(pq_path: Path = MAIN_5M_PQ, meta_path: Path | None = None) -> dict:
    """按列只读(c6, date)生成 5m PIT 仓库伴生覆盖率元数据 JSON，零全表加载。"""
    mp = meta_path or (COVERAGE_META_JSON if pq_path.resolve() == MAIN_5M_PQ.resolve() else pq_path.with_name(pq_path.stem + "_coverage_meta.json"))
    df = pd.read_parquet(pq_path, columns=["c6", "date"])
    df["c6"] = df["c6"].astype(str).str.zfill(6)
    df["date"] = df["date"].astype(str).str[:10]
    pairs = df.drop_duplicates(["c6", "date"])
    years = sorted(pairs["date"].str[:4].unique().tolist())
    by_year = {}
    for yr in years:
        sub_r = df[df["date"].str[:4] == yr]
        sub_p = pairs[pairs["date"].str[:4] == yr]
        by_year[yr] = {"rows": int(len(sub_r)), "pairs": int(len(sub_p)), "dates": int(sub_p["date"].nunique()), "codes": int(sub_p["c6"].nunique())}
    last5_s = pairs.groupby("date")["c6"].nunique().tail(5)
    meta = {
        "schema_version": "1.0",
        "updated_at_cst": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "parquet_file": str(pq_path),
        "file_bytes": int(pq_path.stat().st_size),
        "total_rows": int(len(df)),
        "unique_codes": int(pairs["c6"].nunique()),
        "unique_dates": int(pairs["date"].nunique()),
        "unique_pairs": int(len(pairs)),
        "min_date": str(pairs["date"].min()) if len(pairs) else "",
        "max_date": str(pairs["date"].max()) if len(pairs) else "",
        "by_year": by_year,
        "last_5_dates_pair_counts": {str(k): int(v) for k, v in last5_s.items()},
    }
    tmp = mp.with_name(f".{mp.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, mp)
    return meta


def _atomic_save(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False, compression="snappy")
    os.replace(tmp, out_path)
    if out_path.resolve() == MAIN_5M_PQ.resolve():
        write_5m_coverage_meta(out_path, COVERAGE_META_JSON)


def _auto_recent_pairs_from_daily(out_path: Path) -> tuple[set[tuple[str, str]], str, list[str]]:
    wh_max = ""
    if out_path.exists():
        wh_dts = pd.read_parquet(out_path, columns=["date"])["date"].dropna().astype(str).str[:10]
        if len(wh_dts):
            wh_max = str(wh_dts.max())
    if not wh_max:
        wh_max = (datetime.date.today() - datetime.timedelta(days=7)).isoformat()
    daily = pd.read_parquet(A_DAILY_PQ, columns=["date", "ticker"])
    daily["dt"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    sub = daily[daily["dt"] > wh_max].copy()
    if sub.empty:
        return set(), wh_max, []
    sub["c6"] = sub["ticker"].astype(str).str[:6].str.zfill(6)
    sub = sub[sub["c6"].str.startswith(("00", "30", "60", "68"))]
    new_dts = sorted(sub["dt"].unique().tolist())
    return set(zip(sub["c6"], sub["dt"])), wh_max, new_dts


def _run_main_locked(args: argparse.Namespace) -> None:
    if args.write_meta_only:
        meta = write_5m_coverage_meta(args.out)
        print(f"[sync_5m META] rows={meta['total_rows']:,} pairs={meta['unique_pairs']:,} codes={meta['unique_codes']:,} range={meta['min_date']}..{meta['max_date']}", flush=True)
        return

    t0 = time.time()
    if args.auto_recent_from_daily or args.queue is None:
        target_pairs, wh_max, new_dts = _auto_recent_pairs_from_daily(args.out)
        print(f"[sync_5m auto-recent] warehouse_max={wh_max} new_dates={new_dts} target_pairs={len(target_pairs):,}", flush=True)
    else:
        qdf = pd.read_parquet(args.queue)
        if "code6" in qdf.columns and "c6" not in qdf.columns:
            qdf = qdf.rename(columns={"code6": "c6"})
        if "buy_date" in qdf.columns and "date" not in qdf.columns:
            qdf = qdf.rename(columns={"buy_date": "date"})
        if "source" in qdf.columns and "pool_tags" not in qdf.columns:
            qdf = qdf.rename(columns={"source": "pool_tags"})
        qdf["c6"] = qdf["c6"].astype(str).str.zfill(6)
        qdf["date"] = qdf["date"].astype(str).str[:10]
        if args.tags:
            pats = [x.strip() for x in args.tags.split(",") if x.strip()]
            m = qdf["pool_tags"].astype(str).apply(lambda s: any(p in s for p in pats))
            qdf = qdf[m].copy()
        target_pairs = set(zip(qdf["c6"], qdf["date"]))

    if args.out.exists():
        have_df = pd.read_parquet(args.out, columns=["c6", "date"])
        have_pairs = set(zip(have_df["c6"].astype(str).str.zfill(6), have_df["date"].astype(str).str[:10])) if len(have_df) else set()
        del have_df
    else:
        have_pairs = set()
    todo = target_pairs - have_pairs
    print(f"[sync_5m] target={len(target_pairs):,} have={len(target_pairs)-len(todo):,} todo={len(todo):,} out={args.out.name}", flush=True)

    if args.dry_run:
        queries = _build_queries(sorted(todo), max_gap=args.max_gap) if todo else []
        print(f"[sync_5m DRY_RUN] todo_pairs={len(todo):,} planned_queries={len(queries):,} workers={max(1, min(int(args.workers), 2))}", flush=True)
        return

    if not todo:
        print(f"[sync_5m DONE] 0 todo remaining in {time.time()-t0:.1f}s", flush=True)
        return

    base_df = pd.read_parquet(args.out) if args.out.exists() else pd.DataFrame(columns=CANON_COLS)

    if args.harvest_local and todo:
        loc = _harvest_local(todo)
        if len(loc):
            base_df = pd.concat([base_df, loc], ignore_index=True).drop_duplicates(["c6", "date", "hhmm_int"], keep="last")
            _atomic_save(base_df, args.out)
            have_pairs |= set(zip(loc["c6"], loc["date"]))
            todo = target_pairs - have_pairs
            print(f"[sync_5m] after local harvest: todo={len(todo):,} rows_now={len(base_df):,}", flush=True)

    if not todo:
        print(f"[sync_5m DONE] 0 todo remaining in {time.time()-t0:.1f}s", flush=True)
        return

    queries = _build_queries(sorted(todo), max_gap=args.max_gap)
    w = max(1, min(int(args.workers), 2))
    print(f"[sync_5m] queries={len(queries):,} workers={w} max_gap={args.max_gap}d", flush=True)
    total_nd = 0
    for bi in range(0, len(queries), args.batch_size):
        batch = queries[bi:bi + args.batch_size]
        if w == 2 and len(batch) >= 2:
            mid = len(batch) // 2
            tasks = [(0, batch[:mid]), (1, batch[mid:])]
        else:
            tasks = [(0, batch)]
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            res = list(ex.map(_worker_fetch, tasks))
        new_rows = []
        for rl, nd in res:
            new_rows.extend(rl)
            total_nd += nd
        if new_rows:
            ndf = pd.DataFrame(new_rows, columns=CANON_COLS)
            base_df = pd.concat([base_df, ndf], ignore_index=True).drop_duplicates(["c6", "date", "hhmm_int"], keep="last")
            _atomic_save(base_df, args.out)
        done_q = min(bi + args.batch_size, len(queries))
        print(f"  [ckpt {done_q}/{len(queries)}] elapsed={time.time()-t0:.1f}s rows={len(base_df):,} no_data={total_nd}", flush=True)

    pairs_fin = base_df[["c6", "date"]].drop_duplicates().shape[0]
    print(f"[sync_5m DONE] rows={len(base_df):,} pairs={pairs_fin:,} max_dt={base_df['date'].max()} no_data={total_nd} elapsed={time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, default=None, help="Explicit queue parquet (defaults to --auto-recent-from-daily when omitted)")
    ap.add_argument("--auto-recent-from-daily", action="store_true", help="Auto-generate (c6, date) pairs from a_daily.parquet for dates > warehouse max_date")
    ap.add_argument("--dry-run", action="store_true", help="Print target/todo/query counts without fetching or writing")
    ap.add_argument("--tags", type=str, default="", help="Comma-separated pool_tags substrings to filter")
    ap.add_argument("--out", type=Path, default=MAIN_5M_PQ)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-gap", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=300)
    ap.add_argument("--harvest-local", action="store_true")
    ap.add_argument("--write-meta-only", action="store_true", help="仅重建伴生 coverage_meta.json，不拉取 Baostock")
    args = ap.parse_args()

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            _run_main_locked(args)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    main()

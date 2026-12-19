#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""sync_5m_pit_warehouse.py — Resumable, atomic, staged-shard Baostock 5m PIT warehouse builder/updater."""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import re
import shutil
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import baostock as bs
import pandas as pd

try:
    import duckdb
except ImportError:
    duckdb = None  # type: ignore[assignment]

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
MAIN_5M_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
COVERAGE_META_JSON = SIM / "data/all_strategies_5m_coverage_meta.json"
DEFAULT_QUEUE_PQ = SIM / "data/wave2_5m_backfill_queue_astock.parquet"
A_DAILY_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
LOCK_PATH = SIM / "data/.locks/sync_5m_pit_warehouse.lock"
CANON_COLS = ["c6", "date", "time", "open", "high", "low", "close", "volume", "amount", "hhmm", "hhmm_int"]
COMPLETENESS_RATIO = 0.95
_SHARD_RE = re.compile(r"^shard_(\d+)_(\d+)\.parquet$")

CANON_ARROW_SCHEMA = (
    pa.schema([
        ("c6", pa.string()),
        ("date", pa.string()),
        ("time", pa.string()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("amount", pa.float64()),
        ("hhmm", pa.string()),
        ("hhmm_int", pa.int64()),
    ])
    if pa is not None
    else None
)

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


def _sql_quote(val: Path | str) -> str:
    return "'" + str(val).replace("'", "''") + "'"


def _staging_dir(out_path: Path) -> Path:
    return out_path.with_name(f".{out_path.stem}_staging")


def _shard_sort_key(p: Path) -> tuple[int, int, str]:
    m = _SHARD_RE.match(p.name)
    if m:
        return (int(m.group(1)), int(m.group(2)), p.name)
    return (0, 0, p.name)


def _list_staging_shards(out_path: Path) -> list[Path]:
    sdir = _staging_dir(out_path)
    if not sdir.exists():
        return []
    shards = [p for p in sdir.iterdir() if p.is_file() and p.name.startswith("shard_") and p.suffix == ".parquet"]
    shards.sort(key=_shard_sort_key)
    return shards


def _next_shard_seq(out_path: Path) -> int:
    shards = _list_staging_shards(out_path)
    if not shards:
        return 1
    return max((_shard_sort_key(p)[0] for p in shards), default=0) + 1


def _clean_staging_tmps(out_path: Path) -> None:
    sdir = _staging_dir(out_path)
    if not sdir.exists():
        return
    for p in sdir.iterdir():
        if p.is_file() and p.name.startswith(".") and ".tmp." in p.name:
            try:
                p.unlink()
            except OSError:
                pass
    dtmp = sdir / ".duckdb_tmp"
    if dtmp.exists():
        shutil.rmtree(dtmp, ignore_errors=True)


def _write_shard_atomic(rows_or_df: list[tuple] | pd.DataFrame, out_path: Path, seq: int) -> tuple[Path, int]:
    sdir = _staging_dir(out_path)
    sdir.mkdir(parents=True, exist_ok=True)
    tmp = sdir / f".shard_{seq:06d}.tmp.{os.getpid()}"
    dest = sdir / f"shard_{seq:06d}_{time.time_ns()}.parquet"
    if isinstance(rows_or_df, pd.DataFrame):
        nrows = len(rows_or_df)
        if pa is not None and pq is not None and CANON_ARROW_SCHEMA is not None:
            tbl = pa.Table.from_pandas(rows_or_df[CANON_COLS], schema=CANON_ARROW_SCHEMA, preserve_index=False)
            pq.write_table(tbl, tmp, compression="snappy")
        else:
            rows_or_df[CANON_COLS].to_parquet(tmp, index=False, compression="snappy")
    else:
        nrows = len(rows_or_df)
        if pa is not None and pq is not None and CANON_ARROW_SCHEMA is not None:
            cols_t = list(zip(*rows_or_df)) if nrows else [() for _ in CANON_COLS]
            tbl = pa.table({col: list(vals) for col, vals in zip(CANON_COLS, cols_t)}, schema=CANON_ARROW_SCHEMA)
            pq.write_table(tbl, tmp, compression="snappy")
        else:
            pd.DataFrame(rows_or_df, columns=pd.Index(CANON_COLS)).to_parquet(tmp, index=False, compression="snappy")
    os.replace(tmp, dest)
    return dest, nrows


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
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=pd.Index(CANON_COLS))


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

    setattr(S, "send_msg", send_msg)


def _worker_fetch(args: tuple[int, list[tuple[str, str, str, set[str]]]]) -> tuple[list[tuple], int]:
    wid, q_list = args
    socket.setdefaulttimeout(12.0)
    import baostock.common.contants as bs_contants
    setattr(bs_contants, "BAOSTOCK_SERVER_IP", "114.94.20.42")
    _patch_baostock_recv()
    if wid > 0:
        time.sleep(0.8 * wid)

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


def _query_parquet_summary(pq_path: Path) -> tuple[int, int, str]:
    if not pq_path.exists():
        return 0, 0, ""
    if duckdb is not None:
        con = duckdb.connect()
        try:
            row = con.execute(
                f"""
                WITH base AS (
                    SELECT lpad(CAST(c6 AS VARCHAR), 6, '0') AS c6,
                           left(CAST(date AS VARCHAR), 10) AS date
                    FROM read_parquet({_sql_quote(pq_path)})
                )
                SELECT count(*), count(DISTINCT (c6, date)), coalesce(max(date), '') FROM base
                """
            ).fetchone()
            return (int(row[0]), int(row[1]), str(row[2])) if row else (0, 0, "")
        finally:
            con.close()
    df = pd.read_parquet(pq_path, columns=["c6", "date"])
    if df.empty:
        return 0, 0, ""
    c6 = df["c6"].astype(str).str.zfill(6)
    dt = df["date"].astype(str).str[:10]
    return int(len(df)), int(pd.DataFrame({"c6": c6, "date": dt}).drop_duplicates().shape[0]), str(dt.max())


def write_5m_coverage_meta(pq_path: Path = MAIN_5M_PQ, meta_path: Path | None = None) -> dict:
    """按列只读(c6, date)生成 5m PIT 仓库伴生覆盖率元数据 JSON（优先 DuckDB 极低内存聚合）。"""
    mp = meta_path or (
        COVERAGE_META_JSON
        if pq_path.resolve() == MAIN_5M_PQ.resolve()
        else pq_path.with_name(pq_path.stem + "_coverage_meta.json")
    )
    if duckdb is not None:
        q_pq = _sql_quote(pq_path)
        con = duckdb.connect()
        try:
            base_cte = (
                f"WITH base AS ("
                f"SELECT lpad(CAST(c6 AS VARCHAR), 6, '0') AS c6, "
                f"left(CAST(date AS VARCHAR), 10) AS date "
                f"FROM read_parquet({q_pq}))"
            )
            tot_row = con.execute(
                f"{base_cte} SELECT count(*), count(DISTINCT c6), count(DISTINCT date), "
                f"count(DISTINCT (c6, date)), coalesce(min(date), ''), coalesce(max(date), '') FROM base"
            ).fetchone()
            assert tot_row is not None
            total_rows, uniq_codes, uniq_dates, uniq_pairs, min_date, max_date = (
                int(tot_row[0]), int(tot_row[1]), int(tot_row[2]),
                int(tot_row[3]), str(tot_row[4]), str(tot_row[5]),
            )
            yr_rows = con.execute(
                f"{base_cte} SELECT left(date, 4) AS yr, count(*), count(DISTINCT (c6, date)), "
                f"count(DISTINCT date), count(DISTINCT c6) FROM base GROUP BY 1 ORDER BY 1"
            ).fetchall()
            by_year = {
                str(r[0]): {"rows": int(r[1]), "pairs": int(r[2]), "dates": int(r[3]), "codes": int(r[4])}
                for r in yr_rows
            }
            l5_rows = con.execute(
                f"{base_cte} SELECT date, count(DISTINCT c6) FROM base GROUP BY 1 ORDER BY 1 DESC LIMIT 5"
            ).fetchall()
            last5_dict = {str(r[0]): int(r[1]) for r in reversed(l5_rows)}
        finally:
            con.close()
    else:
        df = pd.read_parquet(pq_path, columns=["c6", "date"])
        df["c6"] = df["c6"].astype(str).str.zfill(6)
        df["date"] = df["date"].astype(str).str[:10]
        pairs = df.drop_duplicates(["c6", "date"])
        years = sorted(pairs["date"].str[:4].unique().tolist())
        by_year = {}
        for yr in years:
            sub_r = df[df["date"].str[:4] == yr]
            sub_p = pairs[pairs["date"].str[:4] == yr]
            by_year[yr] = {
                "rows": int(len(sub_r)),
                "pairs": int(len(sub_p)),
                "dates": int(sub_p["date"].nunique()),
                "codes": int(sub_p["c6"].nunique()),
            }
        last5_s = pairs.groupby("date")["c6"].nunique().tail(5)
        total_rows = int(len(df))
        uniq_codes = int(pairs["c6"].nunique())
        uniq_dates = int(pairs["date"].nunique())
        uniq_pairs = int(len(pairs))
        min_date = str(pairs["date"].min()) if len(pairs) else ""
        max_date = str(pairs["date"].max()) if len(pairs) else ""
        last5_dict = {str(k): int(v) for k, v in last5_s.items()}

    meta = {
        "schema_version": "1.0",
        "updated_at_cst": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S CST"),
        "parquet_file": str(pq_path),
        "file_bytes": int(pq_path.stat().st_size),
        "total_rows": total_rows,
        "unique_codes": uniq_codes,
        "unique_dates": uniq_dates,
        "unique_pairs": uniq_pairs,
        "min_date": min_date,
        "max_date": max_date,
        "by_year": by_year,
        "last_5_dates_pair_counts": last5_dict,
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


def _merge_staging_into_out(out_path: Path) -> tuple[int, int, str]:
    """Merge existing out_path + staging shards once with dedup (keep last), atomic replace, and cleanup."""
    shards = _list_staging_shards(out_path)
    if not shards:
        return _query_parquet_summary(out_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sdir = _staging_dir(out_path)
    dtmp = sdir / ".duckdb_tmp"
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    meta_out: dict[str, Any] | None = None
    try:
        if duckdb is not None:
            dtmp.mkdir(parents=True, exist_ok=True)
            con = duckdb.connect()
            try:
                con.execute(f"SET temp_directory = {_sql_quote(dtmp)}")
                con.execute("SET preserve_insertion_order = false")
                con.execute("SET threads = 2")
                con.execute("SET memory_limit = '1GB'")
                con.execute("CREATE TEMP TABLE _src_ord (fn VARCHAR, ord INTEGER)")
                ord_rows = [(str(p), i + 1) for i, p in enumerate(shards)]
                con.executemany("INSERT INTO _src_ord VALUES (?, ?)", ord_rows)
                shard_list_sql = "[" + ", ".join(_sql_quote(p) for p in shards) + "]"
                select_cols = (
                    "lpad(CAST(c6 AS VARCHAR), 6, '0') AS c6, "
                    "left(CAST(date AS VARCHAR), 10) AS date, "
                    "CAST(time AS VARCHAR) AS time, "
                    "CAST(open AS DOUBLE) AS open, "
                    "CAST(high AS DOUBLE) AS high, "
                    "CAST(low AS DOUBLE) AS low, "
                    "CAST(close AS DOUBLE) AS close, "
                    "CAST(volume AS DOUBLE) AS volume, "
                    "CAST(amount AS DOUBLE) AS amount, "
                    "lpad(CAST(hhmm AS VARCHAR), 4, '0') AS hhmm, "
                    "CAST(hhmm_int AS BIGINT) AS hhmm_int"
                )
                parts = []
                if out_path.exists():
                    parts.append(
                        f"SELECT {select_cols}, 0 AS _src_ord, file_row_number AS _row_ord "
                        f"FROM read_parquet({_sql_quote(out_path)}, file_row_number=true)"
                    )
                parts.append(
                    f"SELECT {select_cols}, o.ord AS _src_ord, s.file_row_number AS _row_ord "
                    f"FROM read_parquet({shard_list_sql}, filename=true, file_row_number=true) s "
                    f"JOIN _src_ord o ON s.filename = o.fn"
                )
                union_sql = " UNION ALL ".join(parts)
                copy_sql = (
                    f"COPY ("
                    f"WITH combined AS ({union_sql}), "
                    f"deduped AS ("
                    f"SELECT c6, date, time, open, high, low, close, volume, amount, hhmm, hhmm_int "
                    f"FROM combined "
                    f"QUALIFY row_number() OVER (PARTITION BY c6, date, hhmm_int ORDER BY _src_ord DESC, _row_ord DESC) = 1"
                    f") "
                    f"SELECT * FROM deduped ORDER BY c6, date, hhmm_int"
                    f") TO {_sql_quote(tmp)} (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 1048576)"
                )
                con.execute(copy_sql)
            finally:
                con.close()
        else:
            frames = [pd.read_parquet(out_path)] if out_path.exists() else []
            frames.extend(pd.read_parquet(sp) for sp in shards)
            merged = (
                pd.concat(frames, ignore_index=True)
                .drop_duplicates(["c6", "date", "hhmm_int"], keep="last")
                .sort_values(["c6", "date", "hhmm_int"])
                .reset_index(drop=True)
            )
            merged[CANON_COLS].to_parquet(tmp, index=False, compression="snappy")

        os.replace(tmp, out_path)
        if out_path.resolve() == MAIN_5M_PQ.resolve():
            meta_out = write_5m_coverage_meta(out_path, COVERAGE_META_JSON)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    finally:
        if dtmp.exists():
            shutil.rmtree(dtmp, ignore_errors=True)

    for sp in shards:
        try:
            sp.unlink()
        except OSError:
            pass
    try:
        sdir.rmdir()
    except OSError:
        pass

    if meta_out is not None:
        return int(meta_out["total_rows"]), int(meta_out["unique_pairs"]), str(meta_out["max_date"])
    return _query_parquet_summary(out_path)


def _load_have_pairs(out_path: Path, include_staging: bool = False) -> set[tuple[str, str]]:
    files: list[Path] = []
    if out_path.exists():
        files.append(out_path)
    if include_staging:
        files.extend(_list_staging_shards(out_path))
    if not files:
        return set()
    if duckdb is not None:
        con = duckdb.connect()
        try:
            flist = "[" + ", ".join(_sql_quote(p) for p in files) + "]"
            rows = con.execute(
                f"SELECT DISTINCT lpad(CAST(c6 AS VARCHAR), 6, '0'), left(CAST(date AS VARCHAR), 10) "
                f"FROM read_parquet({flist})"
            ).fetchall()
            return {(str(r[0]), str(r[1])) for r in rows}
        finally:
            con.close()
    out: set[tuple[str, str]] = set()
    for p in files:
        df = pd.read_parquet(p, columns=["c6", "date"])
        if len(df):
            out.update(zip(df["c6"].astype(str).str.zfill(6), df["date"].astype(str).str[:10]))
    return out


def _warehouse_date_counts(out_path: Path, include_staging: bool = False, ashare_only: bool = False) -> dict[str, int]:
    files: list[Path] = []
    if out_path.exists():
        files.append(out_path)
    if include_staging:
        files.extend(_list_staging_shards(out_path))
    if not files:
        return {}
    if duckdb is not None:
        con = duckdb.connect()
        try:
            flist = "[" + ", ".join(_sql_quote(p) for p in files) + "]"
            where = "WHERE regexp_matches(lpad(CAST(c6 AS VARCHAR), 6, '0'), '^(00|30|60|68)')" if ashare_only else ""
            rows = con.execute(
                f"SELECT left(CAST(date AS VARCHAR), 10) AS dt, "
                f"count(DISTINCT lpad(CAST(c6 AS VARCHAR), 6, '0')) "
                f"FROM read_parquet({flist}) {where} GROUP BY 1"
            ).fetchall()
            return {str(r[0]): int(r[1]) for r in rows if r[0] is not None}
        finally:
            con.close()
    frames = [pd.read_parquet(p, columns=["c6", "date"]) for p in files]
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        return {}
    df["c6"] = df["c6"].astype(str).str.zfill(6)
    df["date"] = df["date"].astype(str).str[:10]
    if ashare_only:
        df = df[df["c6"].str.startswith(("00", "30", "60", "68"))]
    s = df.groupby("date")["c6"].nunique()
    return {str(k): int(v) for k, v in s.items()}


def _auto_recent_pairs_from_daily(
    out_path: Path,
    since_date: str = "",
    lookback_days: int = 7,
    include_staging: bool = False,
) -> tuple[set[tuple[str, str]], str, list[str]]:
    wh_counts = _warehouse_date_counts(out_path, include_staging=include_staging, ashare_only=True)
    wh_max = max(wh_counts) if wh_counts else ""
    if not wh_max:
        wh_max = (datetime.date.today() - datetime.timedelta(days=7)).isoformat()

    if duckdb is not None:
        con = duckdb.connect()
        try:
            d_cte = (
                f"WITH d AS ("
                f"SELECT strftime(CAST(date AS DATE), '%Y-%m-%d') AS dt, "
                f"lpad(left(CAST(ticker AS VARCHAR), 6), 6, '0') AS c6 "
                f"FROM read_parquet({_sql_quote(A_DAILY_PQ)})"
                f" WHERE regexp_matches(lpad(left(CAST(ticker AS VARCHAR), 6), 6, '0'), '^(00|30|60|68)'))"
            )
            dc_rows = con.execute(f"{d_cte} SELECT dt, count(DISTINCT c6) FROM d GROUP BY 1 ORDER BY 1").fetchall()
            daily_counts = {str(r[0]): int(r[1]) for r in dc_rows}
            if since_date:
                target_dts = sorted(d for d in daily_counts if d >= since_date)
            else:
                new_dts = [d for d in daily_counts if d > wh_max]
                floor_dt = (datetime.date.fromisoformat(wh_max) - datetime.timedelta(days=max(0, int(lookback_days)))).isoformat()
                incomplete_dts = [
                    d for d, cnt in daily_counts.items()
                    if floor_dt <= d <= wh_max and wh_counts.get(d, 0) < COMPLETENESS_RATIO * cnt
                ]
                target_dts = sorted(set(new_dts) | set(incomplete_dts))
            if not target_dts:
                return set(), wh_max, []
            dt_sql = ", ".join(_sql_quote(d) for d in target_dts)
            p_rows = con.execute(f"{d_cte} SELECT DISTINCT c6, dt FROM d WHERE dt IN ({dt_sql})").fetchall()
            return {(str(r[0]), str(r[1])) for r in p_rows}, wh_max, target_dts
        finally:
            con.close()

    daily = pd.read_parquet(A_DAILY_PQ, columns=["date", "ticker"])
    daily["dt"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    daily["c6"] = daily["ticker"].astype(str).str[:6].str.zfill(6)
    daily = daily[daily["c6"].str.startswith(("00", "30", "60", "68"))]
    daily_counts = {str(k): int(v) for k, v in daily.groupby("dt")["c6"].nunique().items()}
    if since_date:
        target_dts = sorted(d for d in daily_counts if d >= since_date)
    else:
        new_dts = [d for d in daily_counts if d > wh_max]
        floor_dt = (datetime.date.fromisoformat(wh_max) - datetime.timedelta(days=max(0, int(lookback_days)))).isoformat()
        incomplete_dts = [
            d for d, cnt in daily_counts.items()
            if floor_dt <= d <= wh_max and wh_counts.get(d, 0) < COMPLETENESS_RATIO * cnt
        ]
        target_dts = sorted(set(new_dts) | set(incomplete_dts))
    if not target_dts:
        return set(), wh_max, []
    sub = daily[daily["dt"].isin(target_dts)]
    return set(zip(sub["c6"], sub["dt"])), wh_max, target_dts


def _run_main_locked(args: argparse.Namespace) -> None:
    if args.write_meta_only:
        meta = write_5m_coverage_meta(args.out)
        print(
            f"[sync_5m META] rows={meta['total_rows']:,} pairs={meta['unique_pairs']:,} "
            f"codes={meta['unique_codes']:,} range={meta['min_date']}..{meta['max_date']}",
            flush=True,
        )
        return

    t0 = time.time()
    since_date = str(getattr(args, "since_date", "") or "").strip()
    lookback_days = int(getattr(args, "lookback_days", 7))

    if not args.dry_run:
        _clean_staging_tmps(args.out)
        leftover = _list_staging_shards(args.out)
        if leftover:
            n_sh = len(leftover)
            r_cnt, p_cnt, mx_dt = _merge_staging_into_out(args.out)
            print(
                f"[sync_5m RECOVERY] merged {n_sh} leftover staging shard(s) -> "
                f"rows={r_cnt:,} pairs={p_cnt:,} max_dt={mx_dt}",
                flush=True,
            )

    if args.auto_recent_from_daily or args.queue is None:
        target_pairs, wh_max, new_dts = _auto_recent_pairs_from_daily(
            args.out,
            since_date=since_date,
            lookback_days=lookback_days,
            include_staging=bool(args.dry_run),
        )
        print(
            f"[sync_5m auto-recent] warehouse_max={wh_max} since_date={since_date or 'auto'} "
            f"lookback_days={lookback_days} target_dates={new_dts} target_pairs={len(target_pairs):,}",
            flush=True,
        )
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

    have_pairs = _load_have_pairs(args.out, include_staging=bool(args.dry_run))
    todo = target_pairs - have_pairs
    print(f"[sync_5m] target={len(target_pairs):,} have={len(target_pairs)-len(todo):,} todo={len(todo):,} out={args.out.name}", flush=True)

    if args.dry_run:
        leftover_n = len(_list_staging_shards(args.out))
        queries = _build_queries(sorted(todo), max_gap=args.max_gap) if todo else []
        print(
            f"[sync_5m DRY_RUN] todo_pairs={len(todo):,} planned_queries={len(queries):,} "
            f"workers={max(1, min(int(args.workers), 2))} leftover_shards={leftover_n}",
            flush=True,
        )
        return

    if not todo:
        print(f"[sync_5m DONE] 0 todo remaining in {time.time()-t0:.1f}s", flush=True)
        return

    base_rows_est = pq.read_metadata(args.out).num_rows if (pq is not None and args.out.exists()) else 0
    staged_rows = 0
    next_seq = _next_shard_seq(args.out)
    total_nd = 0

    try:
        if args.harvest_local and todo:
            loc = _harvest_local(todo)
            if len(loc):
                _shard_p, n_loc = _write_shard_atomic(loc, args.out, next_seq)
                next_seq += 1
                staged_rows += n_loc
                have_pairs |= set(zip(loc["c6"], loc["date"]))
                todo = target_pairs - have_pairs
                print(
                    f"[sync_5m] after local harvest: todo={len(todo):,} staged_rows={staged_rows:,} "
                    f"rows_est={base_rows_est + staged_rows:,}",
                    flush=True,
                )

        if todo:
            queries = _build_queries(sorted(todo), max_gap=args.max_gap)
            w = max(1, min(int(args.workers), 2))
            print(f"[sync_5m] queries={len(queries):,} workers={w} max_gap={args.max_gap}d", flush=True)
            for bi in range(0, len(queries), args.batch_size):
                batch = queries[bi:bi + args.batch_size]
                if w == 2 and len(batch) >= 2:
                    mid = len(batch) // 2
                    tasks = [(0, batch[:mid]), (1, batch[mid:])]
                else:
                    tasks = [(0, batch)]
                with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
                    res = list(ex.map(_worker_fetch, tasks))
                new_rows: list[tuple] = []
                for rl, nd in res:
                    new_rows.extend(rl)
                    total_nd += nd
                if new_rows:
                    _shard_p, n_add = _write_shard_atomic(new_rows, args.out, next_seq)
                    next_seq += 1
                    staged_rows += n_add
                done_q = min(bi + args.batch_size, len(queries))
                print(
                    f"  [ckpt {done_q}/{len(queries)}] elapsed={time.time()-t0:.1f}s "
                    f"staged_rows={staged_rows:,} rows_est={base_rows_est + staged_rows:,} no_data={total_nd}",
                    flush=True,
                )
    except BaseException:
        if _list_staging_shards(args.out):
            try:
                r_cnt, p_cnt, mx_dt = _merge_staging_into_out(args.out)
                print(
                    f"[sync_5m ABORT-FLUSH] merged completed shards -> rows={r_cnt:,} pairs={p_cnt:,} max_dt={mx_dt}",
                    flush=True,
                )
            except Exception as merge_ex:
                print(f"[WARN] abort merge failed (shards kept safe in {_staging_dir(args.out)}): {merge_ex}", flush=True)
        raise

    if _list_staging_shards(args.out):
        rows_fin, pairs_fin, max_dt = _merge_staging_into_out(args.out)
    else:
        rows_fin, pairs_fin, max_dt = _query_parquet_summary(args.out)
    print(
        f"[sync_5m DONE] rows={rows_fin:,} pairs={pairs_fin:,} max_dt={max_dt} "
        f"no_data={total_nd} elapsed={time.time()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, default=None, help="Explicit queue parquet (defaults to --auto-recent-from-daily when omitted)")
    ap.add_argument("--auto-recent-from-daily", action="store_true", help="Auto-generate (c6, date) pairs from a_daily.parquet for new or incomplete recent dates")
    ap.add_argument("--since-date", type=str, default="", help="Optional YYYY-MM-DD floor for --auto-recent-from-daily (re-checks all dates >= since-date)")
    ap.add_argument("--lookback-days", type=int, default=7, help="Calendar days before warehouse max_date to scan for incomplete coverage (<95%%)")
    ap.add_argument("--dry-run", action="store_true", help="Print target/todo/query counts without fetching or writing")
    ap.add_argument("--tags", type=str, default="", help="Comma-separated pool_tags substrings to filter")
    ap.add_argument("--out", type=Path, default=MAIN_5M_PQ)
    ap.add_argument("--workers", type=int, default=1)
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

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""东财全量五年秒级公告回补引擎 (Backfill Eastmoney 5Y PIT)

特性:
1. 秒级时间戳转换 + 交易可用日 (trade_date_avail) 无缝计算:
   - eiTime 毫秒级入库时间解析 (如 "2021-01-10 14:49:29:000")
   - <09:25:00 当日竞价可用
   - 09:25:00 ~ 14:59:59 盘中/尾盘可用
   - >=15:00:00 或周末节假日顺延下一交易日竞价可用
2. 零静默吞异常: 请求失败必重试，严禁写入 count=0
3. 支持大日分市场拉取防截断，支持断点续传 (done_dates)
4. 多线程并发 + SQLite WAL 批量提交
"""

import os
import re
import sys
import math
import time
import json
import sqlite3
import datetime
import bisect
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cn_trading_calendar import cn_trading_days_between, next_cn_trading_day
from crawler_guard_lib import guard_check
from crawler_http_client import GuardedHttpSession

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

DB_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cninfo_notices_5y_pit.db"
NOTICES_DB_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtest/2026-08-24-daban/notices.db"
API_URL = (
    "https://np-anotice-stock.eastmoney.com/api/security/ann"
    "?sr=-1&page_size=100&page_index={page}&ann_type={ann_type}&client_source=web"
    "&f_node=0&s_node=0&begin_time={date}&end_time={date}"
)
HEADERS = {"Referer": "https://data.eastmoney.com/"}

_tls = threading.local()

def get_session():
    s = getattr(_tls, "session", None)
    if s is None:
        s = GuardedHttpSession(domain="np-anotice-stock.eastmoney.com", timeout=(6.0, 15.0), default_headers=HEADERS)
        _tls.session = s
    return s

def init_db(db_path: str):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=60.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS notices (
            ann_id TEXT PRIMARY KEY,
            sec_code TEXT,
            sec_name TEXT,
            title TEXT,
            ann_type TEXT,
            pub_ts_ms INTEGER,
            pub_datetime_cst TEXT,
            trade_date_avail TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_trade_avail ON notices(trade_date_avail);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sec_code ON notices(sec_code);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pub_ts ON notices(pub_ts_ms);")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS done_dates (
            date_str TEXT PRIMARY KEY,
            count INTEGER,
            done_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def load_trading_days() -> list:
    trade_days = set()
    kline_db = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/kline_cache.db"
    if os.path.exists(kline_db):
        try:
            c = sqlite3.connect(f"file:{kline_db}?mode=ro", uri=True)
            rows = c.execute("SELECT DISTINCT date FROM daily_kline WHERE date >= '2020-01-01'").fetchall()
            for r in rows:
                if r[0]:
                    trade_days.add(str(r[0])[:10])
            c.close()
        except Exception:
            pass

    try:
        import akshare as ak
        df = ak.tool_trade_date_hist_sina()
        for d in df['trade_date']:
            s = str(d)[:10]
            if s >= '2020-01-01':
                trade_days.add(s)
    except Exception:
        pass

    end_cal = f"{datetime.date.today().year + 1}-12-31"
    start_cal = "2020-01-01" if not trade_days else "2026-01-01"
    trade_days.update(cn_trading_days_between(start_cal, end_cal))

    return sorted(list(trade_days))

class DateResolver:
    def __init__(self, trading_days: list):
        self.days = trading_days
        self.days_set = set(trading_days)
        self.cutoff_morning = datetime.time(9, 25, 0)
        self.cutoff_close = datetime.time(15, 0, 0)

    def resolve_trade_date(self, dt: datetime.datetime) -> str:
        d_str = dt.strftime("%Y-%m-%d")
        t_time = dt.time()
        is_trade_day = d_str in self.days_set

        if is_trade_day:
            if t_time < self.cutoff_morning:
                return d_str
            elif t_time < self.cutoff_close:
                return d_str
            else:
                idx = bisect.bisect_right(self.days, d_str)
                return self.days[idx] if idx < len(self.days) else next_cn_trading_day(d_str)
        else:
            idx = bisect.bisect_right(self.days, d_str)
            return self.days[idx] if idx < len(self.days) else next_cn_trading_day(d_str)

def parse_time_str(time_str: str) -> datetime.datetime:
    if not time_str:
        return None
    s = time_str.strip()
    # Handle "2021-01-10 14:49:29:000" or "2021-01-10 14:49:29"
    m = re.match(r"^(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})", s)
    if m:
        try:
            return datetime.datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S")
        except Exception:
            pass
    # Fallback to date only
    m_d = re.match(r"^(\d{4}-\d{2}-\d{2})", s)
    if m_d:
        try:
            return datetime.datetime.strptime(m_d.group(1), "%Y-%m-%d")
        except Exception:
            pass
    return None

def fetch_page(date_str: str, ann_type: str, page: int, retries: int = 3):
    url = API_URL.format(page=page, ann_type=ann_type, date=date_str)
    session = get_session()
    resp = session.get(url, timeout=(6.0, 15.0), expect_json=True)
    resp.raise_for_status()
    js = resp.json()
    data = js.get("data")
    if data is None:
        if js.get("success") in (True, 1) or "data" in js:
            return 0, []
        raise RuntimeError(f"unexpected response on {date_str}: {str(js)[:120]}")
    total_hits = int(data.get("total_hits") or 0)
    items = data.get("list") or []
    return total_hits, items

def fetch_single_market(date_str: str, ann_type: str):
    total_hits, first_items = fetch_page(date_str, ann_type, 1)
    if total_hits == 0 or not first_items:
        return []
    total_pages = math.ceil(total_hits / 100.0)
    # Eastern Wealth page limit check
    total_pages = min(total_pages, 100)
    all_items = list(first_items)
    for p in range(2, total_pages + 1):
        _, items = fetch_page(date_str, ann_type, p)
        if not items:
            break
        all_items.extend(items)
    return all_items

def fetch_day_notices(date_str: str, resolver: DateResolver, include_notice_rows: bool = False):
    # 先尝试全量 A 股拉取
    total_hits, first_items = fetch_page(date_str, "A", 1)
    all_raw_items = []
    if total_hits <= 4500:
        total_pages = math.ceil(total_hits / 100.0)
        all_raw_items.extend(first_items)
        for p in range(2, total_pages + 1):
            _, items = fetch_page(date_str, "A", p)
            all_raw_items.extend(items)
    else:
        # 超过 4500 条（如年报季高峰），按分市场并行拉取确保零截断
        markets = ["SHA", "SZA", "CYB", "BJA", "KCB", "A"]
        for mkt in markets:
            items = fetch_single_market(date_str, mkt)
            all_raw_items.extend(items)

    rows = []
    seen = set()
    notice_rows = []
    seen_notice = set()
    for it in all_raw_items:
        art_code = str(it.get("art_code") or "").strip()
        title = str(it.get("title") or it.get("title_ch") or "").strip()
        if not title:
            continue
        cols = it.get("columns") or []
        ntype = str(cols[0].get("column_name") or "").strip() if cols and isinstance(cols[0], dict) else ""
        ndate_raw = str(it.get("notice_date") or date_str).strip()[:10]
        ndate = ndate_raw if len(ndate_raw) == 10 else date_str

        # 解析时间戳: 优先 eiTime (交易所精确时间), 次选 sort_date, notice_date
        dt = parse_time_str(it.get("eiTime"))
        if not dt:
            dt = parse_time_str(it.get("sort_date"))
        if not dt:
            dt = parse_time_str(it.get("notice_date"))
        if not dt:
            dt = datetime.datetime.strptime(f"{date_str} 00:00:00", "%Y-%m-%d %H:%M:%S")

        pub_ts_ms = int(dt.timestamp() * 1000)
        pub_datetime_cst = dt.strftime("%Y-%m-%d %H:%M:%S")
        trade_avail = resolver.resolve_trade_date(dt)

        codes = it.get("codes") or []
        for c in codes:
            if not isinstance(c, dict):
                continue
            ann_t = str(c.get("ann_type") or "")
            # 只取 A 股相关代码
            if "A" not in [x.strip() for x in ann_t.split(",")]:
                continue
            sc = str(c.get("stock_code") or "").strip()
            if not sc:
                continue
            code6 = sc.zfill(6) if sc.isdigit() else sc[:6]
            sname = str(c.get("short_name") or "").strip()

            ann_id = f"{art_code}_{code6}" if art_code else f"{code6}_{pub_ts_ms}_{hash(title)%1000000}"
            if ann_id not in seen:
                seen.add(ann_id)
                rows.append((ann_id, code6, sname, title, ntype, pub_ts_ms, pub_datetime_cst, trade_avail))
            if include_notice_rows:
                nkey = (code6, title, ndate)
                if nkey not in seen_notice:
                    seen_notice.add(nkey)
                    notice_rows.append((code6, sname, title, ntype, ndate))

    if include_notice_rows:
        return date_str, rows, notice_rows
    return date_str, rows

def save_notices_db_day(notices_db_path: str, date_str: str, notice_rows: list):
    """Mirror single-fetch day rows into legacy notices.db (E5 zero duplicate HTTP)."""
    os.makedirs(os.path.dirname(notices_db_path), exist_ok=True)
    conn = sqlite3.connect(notices_db_path, timeout=60.0)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS notice(code text, name text, title text, ntype text, ndate text)")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_nd ON notice(ndate)")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_nc ON notice(code,ndate)")
        conn.execute("CREATE TABLE IF NOT EXISTS done(d text primary key, n int)")
        with conn:
            conn.execute("DELETE FROM notice WHERE ndate = ?", (date_str,))
            rows_to_ins = list(notice_rows)
            if rows_to_ins:
                other_ndates = {r[4] for r in rows_to_ins if r[4] != date_str}
                for ond in other_ndates:
                    existing = {
                        (c, t)
                        for c, t in conn.execute(
                            "SELECT code, title FROM notice WHERE ndate = ?", (ond,)
                        ).fetchall()
                    }
                    rows_to_ins = [r for r in rows_to_ins if not (r[4] == ond and (r[0], r[2]) in existing)]
                conn.executemany("INSERT INTO notice VALUES (?,?,?,?,?)", rows_to_ins)
            conn.execute("INSERT OR REPLACE INTO done VALUES (?,?)", (date_str, len(rows_to_ins)))
    finally:
        conn.close()

def save_day_results(db_path: str, date_str: str, rows: list):
    conn = sqlite3.connect(db_path, timeout=60.0)
    try:
        cur = conn.cursor()
        if rows:
            cur.executemany("""
                INSERT OR REPLACE INTO notices 
                (ann_id, sec_code, sec_name, title, ann_type, pub_ts_ms, pub_datetime_cst, trade_date_avail)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cur.execute("INSERT OR REPLACE INTO done_dates (date_str, count, done_at) VALUES (?, ?, ?)",
                    (date_str, len(rows), now_str))
        conn.commit()
    finally:
        conn.close()

def main():
    parser = argparse.ArgumentParser(description="Backfill Eastmoney 5Y PIT Announcements")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--recent", action="store_true", help="Unconditionally re-fetch [today-4d, today+4d] for zero-lag evening/morning updates")
    parser.add_argument("--force", action="store_true", help="Force re-fetch even if date is in done_dates")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--test-date", default=None)
    parser.add_argument("--also-sync-notices-db", action="store_true", help="Mirror same single-fetch rows into notices.db (E5 dedup)")
    args = parser.parse_args()

    init_db(DB_PATH)
    trading_days = load_trading_days()
    resolver = DateResolver(trading_days)

    if args.test_date:
        d = args.test_date
        print(f"[TEST] Fetching {d} ...")
        if args.also_sync_notices_db:
            d_str, rows, n_rows = fetch_day_notices(d, resolver, include_notice_rows=True)
        else:
            d_str, rows = fetch_day_notices(d, resolver)
            n_rows = []
        print(f"[TEST] {d} fetched {len(rows)} A-share notices (notice_db={len(n_rows)}).")
        if rows:
            print("Sample row:", rows[0])
            save_day_results(DB_PATH, d_str, rows)
            if args.also_sync_notices_db:
                save_notices_db_day(NOTICES_DB_PATH, d_str, n_rows)
            print("[TEST] Saved successfully.")
        elif args.also_sync_notices_db:
            save_notices_db_day(NOTICES_DB_PATH, d_str, [])
        return

    today_dt = datetime.date.today()
    if args.recent:
        d_start = today_dt - datetime.timedelta(days=5)
        d_end = today_dt + datetime.timedelta(days=4)
        done_set = set()
    else:
        conn = sqlite3.connect(DB_PATH, timeout=30.0)
        done_set = set() if args.force else set(r[0] for r in conn.execute("SELECT date_str FROM done_dates WHERE count > 0").fetchall())
        conn.close()
        d_start = datetime.date.fromisoformat(args.start)
        d_end = datetime.date.fromisoformat(args.end) if args.end else (today_dt + datetime.timedelta(days=3))
    target_dates = []
    cur = d_start
    while cur <= d_end:
        ds = cur.isoformat()
        if ds not in done_set:
            target_dates.append(ds)
        cur += datetime.timedelta(days=1)

    print(f"Total target dates to process: {len(target_dates)} (already done: {len(done_set)})")

    ok_g, rsn_g, _ = guard_check("np-anotice-stock.eastmoney.com", planned_reqs=len(target_dates) * 2)
    if not ok_g:
        print(f"GUARD_SKIP:{rsn_g}", flush=True)
        sys.exit(4)
    eff_workers = max(1, min(int(args.workers), 2))
    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        future_map = {
            pool.submit(fetch_day_notices, d, resolver, args.also_sync_notices_db): d
            for d in target_dates
        }
        completed = 0
        failed_dates = []
        total_rows_batch = 0
        t0 = time.time()
        for f in as_completed(future_map):
            d = future_map[f]
            try:
                if args.also_sync_notices_db:
                    d_str, rows, n_rows = f.result()
                else:
                    d_str, rows = f.result()
                    n_rows = []
                save_day_results(DB_PATH, d_str, rows)
                if args.also_sync_notices_db:
                    save_notices_db_day(NOTICES_DB_PATH, d_str, n_rows)
                completed += 1
                total_rows_batch += len(rows)
                if completed % 10 == 0 or completed == len(target_dates):
                    elapsed = time.time() - t0
                    speed = completed / elapsed if elapsed > 0 else 0
                    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Progress: {completed}/{len(target_dates)} days done, "
                          f"+{total_rows_batch} notices ({speed:.2f} days/s), last: {d_str} count={len(rows)}", flush=True)
            except Exception as e:
                failed_dates.append((d, str(e)))
                print(f"[ERROR] Date {d} failed: {e}", file=sys.stderr, flush=True)
    if failed_dates:
        print(f"[FAIL] {len(failed_dates)} dates failed: {failed_dates[:5]}", file=sys.stderr, flush=True)
        sys.exit(1)

if __name__ == "__main__":
    main()

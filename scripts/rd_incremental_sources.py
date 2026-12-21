#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""rd_incremental_sources.py — 五策略底层增量同步组件 (指数/龙虎榜/KPL合并/微观涨停池/调研库)"""
import os, sys, re, json, time, sqlite3, datetime, importlib.util, urllib.request
import ssl, http.client
import pandas as pd, requests
ND_DIR = "/Users/huaichuaibeimeng/claude-projects/news-dashboard"
if ND_DIR not in sys.path: sys.path.insert(0, ND_DIR)
from net_resilience import make_session

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM_DIR = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM_DIR}/data"
IDX_PATH = f"{SIM_DIR}/backtests_astock/sandbox_lab/index_klines_5y_cache.json"
RD049_IDX_PATH = f"{DATA_DIR}/rd049_index_kline_cache.json"
LHB_DIR = f"{SIM_DIR}/backtest/2026-10-20-lhasa"
KPL_V2_PATH = f"{ROOT}/news-dashboard/output/kpl_plates_v2.jsonl"
KPL_MERGED_PATH = f"{DATA_DIR}/kpl_plates_2018_2026_merged.jsonl"
ZT_TAPE_DB = f"{DATA_DIR}/zt_micro_tape_5y_pit.db"
PIT_NOTICES_DB = f"{DATA_DIR}/cninfo_notices_5y_pit.db"
IR_QA_DB = f"{SIM_DIR}/backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db"
THS_DIR = f"{DATA_DIR}/ths_limit_up_daily"
LHB_COLS = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "BUY", "SELL",
            "NET", "EXPLANATION", "CHANGE_TYPE", "CHANGE_RATE", "CLOSE_PRICE", "TRADE_ID"]
from crawler_guard_lib import atomic_write_json, guard_check, record_requests, record_success, trip_circuit
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36", "Referer": "https://data.eastmoney.com/"}

def sync_index_klines_cache(latest_dt: str) -> dict:
    cache = json.load(open(IDX_PATH, "r", encoding="utf-8")) if os.path.exists(IDX_PATH) else {}
    syms = sorted(set(["sh000002", "sz399107", "sh000300", "sh000001", "sz399001", "sz399102", "sh000688"]) | set(cache.keys()))
    for sym in syms:
        mp = cache.get(sym, {})
        url = f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var/CN_MarketDataService.getKLineData?symbol={sym}&scale=240&ma=no&datalen=60"
        try:
            txt = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=6).read().decode("utf-8", "ignore")
            i, j = txt.find("["), txt.rfind("]")
            if i >= 0 and j > i:
                for r in json.loads(txt[i:j + 1]):
                    mp[str(r["day"])[:10]] = float(r["close"])
        except Exception as e:
            print(f"[WARN] sina index kline {sym}: {e}", file=sys.stderr)
        if latest_dt not in mp:
            try:
                raw = urllib.request.urlopen(urllib.request.Request(f"http://qt.gtimg.cn/q={sym}", headers=UA), timeout=5).read().decode("gbk", "ignore")
                f = raw.split("~")
                if len(f) > 30 and float(f[3] or 0) > 0:
                    q_dt = f"{f[30][:4]}-{f[30][4:6]}-{f[30][6:8]}" if len(f[30]) >= 8 else latest_dt
                    mp[q_dt] = float(f[3])
            except Exception as e:
                print(f"[WARN] tencent index fallback {sym}: {e}", file=sys.stderr)
        cache[sym] = dict(sorted(mp.items()))
    atomic_write_json(IDX_PATH, cache, indent=None)
    # 同步刷新 S4.2 海外链滤网依赖的 rd049_index_kline_cache.json (sh000852/sz399303/sh000300)
    rd049 = json.load(open(RD049_IDX_PATH, "r", encoding="utf-8")) if os.path.exists(RD049_IDX_PATH) else {}
    for sym in ("sz399303", "sh000300", "sh000852"):
        mp = rd049.get(sym, {})
        if sym in cache:
            mp.update(cache[sym])
        else:
            url = f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var/CN_MarketDataService.getKLineData?symbol={sym}&scale=240&ma=no&datalen=60"
            try:
                txt = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=6).read().decode("utf-8", "ignore")
                i, j = txt.find("["), txt.rfind("]")
                if i >= 0 and j > i:
                    for r in json.loads(txt[i:j + 1]):
                        mp[str(r["day"])[:10]] = float(r["close"])
            except Exception as e:
                print(f"[WARN] sina rd049 kline {sym}: {e}", file=sys.stderr)
            if latest_dt not in mp:
                try:
                    raw = urllib.request.urlopen(urllib.request.Request(f"http://qt.gtimg.cn/q={sym}", headers=UA), timeout=5).read().decode("gbk", "ignore")
                    f = raw.split("~")
                    if len(f) > 30 and float(f[3] or 0) > 0:
                        q_dt = f"{f[30][:4]}-{f[30][4:6]}-{f[30][6:8]}" if len(f[30]) >= 8 else latest_dt
                        mp[q_dt] = float(f[3])
                except Exception as e:
                    print(f"[WARN] tencent rd049 fallback {sym}: {e}", file=sys.stderr)
        rd049[sym] = dict(sorted(mp.items()))
    atomic_write_json(RD049_IDX_PATH, rd049, indent=None)
    out = {k: max(v.keys()) for k, v in cache.items() if v}
    if rd049.get("sh000852"):
        out["sh000852"] = max(rd049["sh000852"].keys())
    return out

def _parse_high_days_board_count(high_days) -> int:
    s = str(high_days or "").strip()
    if not s or "首板" in s:
        return 1
    m = re.search(r"(\d+)\s*天\s*(\d+)\s*板", s)
    if m:
        return max(1, int(m.group(2)))
    m = re.search(r"(\d+)\s*连板", s)
    if m:
        return max(1, int(m.group(1)))
    m = re.search(r"(\d+)\s*板", s)
    if m:
        return max(1, int(m.group(1)))
    return 1

def _fetch_lhb_page(sess_box: list, params: dict) -> dict:
    ok_g, rsn_g, _ = guard_check("datacenter-web.eastmoney.com", planned_reqs=1)
    if not ok_g:
        raise RuntimeError(f"GUARD_SKIP:{rsn_g}")
    backoff = (2, 6, 12)
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    for att in range(len(backoff) + 1):
        try:
            t_req = time.monotonic()
            record_requests("datacenter-web.eastmoney.com", 1)
            resp = sess_box[0].get(url, params=params, headers=UA, timeout=20)
            if resp.status_code in (401, 403, 429):
                trip_circuit("datacenter-web.eastmoney.com", "RATE_LIMIT_BLOCK", f"HTTP_{resp.status_code}")
                raise RuntimeError(f"RATE_LIMIT_BLOCK:HTTP_{resp.status_code}")
            if resp.status_code in (502, 503, 504):
                raise requests.exceptions.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            payload = resp.json()
            record_success("datacenter-web.eastmoney.com", latency_sec=time.monotonic() - t_req)
            return payload
        except (ssl.SSLError, ConnectionError, TimeoutError, http.client.RemoteDisconnected,
                requests.exceptions.SSLError, requests.exceptions.ConnectionError,
                requests.exceptions.Timeout, requests.exceptions.HTTPError, ValueError) as exc:
            try:
                sess_box[0].close()
            except Exception:
                pass
            sess_box[0] = make_session(True)
            if att >= len(backoff):
                raise
            print(f"[WARN] eastmoney lhb retry {att+1}/{len(backoff)}: {type(exc).__name__}", file=sys.stderr, flush=True)
            time.sleep(backoff[att])

def sync_lhb_parquets(latest_dt: str) -> dict:
    sess_box = [make_session(True)]
    res_max = {}
    for side in ("buy", "sell"):
        pq_path = f"{LHB_DIR}/lhb_{side}.parquet"
        old_df = pd.read_parquet(pq_path)
        max_old = str(old_df["TRADE_DATE"].max())[:10]
        start_dt = (datetime.date.fromisoformat(max_old) - datetime.timedelta(days=2)).isoformat()
        rep = f"RPT_BILLBOARD_DAILYDETAILS{side.upper()}"
        flt = f"(TRADE_DATE>='{start_dt}')(TRADE_DATE<='{latest_dt}')"
        got, pg, pages, fetched_pages, expected_pages = [], 1, 1, 0, None
        while pg <= pages:
            r = _fetch_lhb_page(sess_box, dict(
                reportName=rep, columns=",".join(LHB_COLS), filter=flt, pageNumber=pg, pageSize=500,
                sortColumns="TRADE_DATE,SECURITY_CODE,TRADE_ID", sortTypes="1,1,1", source="WEB", client="WEB"
            ))
            res = r.get("result")
            if not res or not res.get("data"):
                if expected_pages is not None and fetched_pages < expected_pages:
                    raise RuntimeError(f"LHB_{side}_INCOMPLETE_PAGES: fetched={fetched_pages} < expected={expected_pages}")
                break
            pages = int(res.get("pages") or 1)
            expected_pages = pages
            fetched_pages += 1
            got.extend(res["data"])
            pg += 1
        if expected_pages is not None and fetched_pages != expected_pages:
            raise RuntimeError(f"LHB_{side}_PAGE_MISMATCH: fetched={fetched_pages} != expected={expected_pages}")
        if got:
            new_df = pd.DataFrame(got)[LHB_COLS]
            comb = pd.concat([old_df[LHB_COLS], new_df], ignore_index=True)
            comb["_dt10"] = comb["TRADE_DATE"].astype(str).str[:10]
            comb.drop_duplicates(subset=["_dt10", "SECURITY_CODE", "OPERATEDEPT_CODE", "TRADE_ID", "BUY", "SELL"], keep="last", inplace=True)
            comb.drop(columns=["_dt10"], inplace=True)
            comb.sort_values(["TRADE_DATE", "SECURITY_CODE"], inplace=True, kind="mergesort")
            tmp = pq_path + f".tmp.{os.getpid()}"
            comb.to_parquet(tmp, index=False)
            os.replace(tmp, pq_path)
            res_max[side] = str(comb["TRADE_DATE"].max())[:10]
        else:
            res_max[side] = max_old
    return res_max

def sync_ths_kpl_and_micro_tape(trade_dates: list[str]) -> dict:
    latest_dt = trade_dates[-1]
    os.makedirs(THS_DIR, exist_ok=True)
    for dt in trade_dates[-3:]:
        out_p = f"{THS_DIR}/{dt}.json"
        if not os.path.exists(out_p) or dt == latest_dt:
            try:
                ymd = dt.replace("-", "")
                limit = 200
                all_info = []
                seen_codes = set()
                for page in range(1, 16):
                    ok_ths, rsn_ths, _ = guard_check("data.10jqka.com.cn", planned_reqs=1)
                    if not ok_ths:
                        print(f"[WARN] THS guard skip {dt} page {page}: {rsn_ths}", file=sys.stderr)
                        break
                    t_ths = time.monotonic()
                    record_requests("data.10jqka.com.cn", 1)
                    url = (f"https://data.10jqka.com.cn/dataapi/limit_up/limit_up_pool?page={page}&limit={limit}&"
                           f"field=199112,10,9001,330323,330324,330325,9002,330329,133971,133970,1968584,3475914,9003,9004&"
                           f"filter=HS,GEM2STAR&order_field=330324&order_type=0&date={ymd}")
                    payload = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=10).read().decode("utf-8"))
                    record_success("data.10jqka.com.cn", latency_sec=time.monotonic() - t_ths)
                    page_info = (payload.get("data") or {}).get("info") or []
                    if not page_info:
                        break
                    for item in page_info:
                        c = str(item.get("code", ""))
                        if c and c not in seen_codes:
                            seen_codes.add(c)
                            all_info.append(item)
                        elif not c:
                            all_info.append(item)
                    if len(page_info) < limit:
                        break
                if all_info:
                    atomic_write_json(out_p, {"date": dt, "archived_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "total_count": len(all_info), "stocks": all_info}, indent=2)
            except Exception as e:
                print(f"[WARN] THS archive {dt}: {e}", file=sys.stderr)

    merged_dates = set()
    if os.path.exists(KPL_MERGED_PATH):
        with open(KPL_MERGED_PATH, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip(): merged_dates.add(json.loads(ln).get("date"))
    if os.path.exists(KPL_V2_PATH):
        add_lines = []
        with open(KPL_V2_PATH, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    d = json.loads(ln).get("date")
                    if d and d not in merged_dates:
                        merged_dates.add(d); add_lines.append(ln.rstrip("\n"))
        if add_lines:
            with open(KPL_MERGED_PATH, "a", encoding="utf-8") as f:
                for ln in add_lines: f.write(ln + "\n")

    spec = importlib.util.spec_from_file_location("gap5", f"{SIM_DIR}/scripts/backfill_6gaps/backfill_gap5_zt_micro_tape.py")
    gap5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(gap5)
    kpl = gap5.load_kpl_client()
    conn = sqlite3.connect(ZT_TAPE_DB, timeout=30.0)
    done_t = set(r[0] for r in conn.execute("SELECT trade_date FROM crawl_progress WHERE status='OK' AND stock_count > 0").fetchall())
    fallback_t = [r[0] for r in conn.execute("SELECT trade_date FROM crawl_progress WHERE status='FALLBACK_THS'").fetchall()]
    todo_dates = sorted(set([d for d in trade_dates[-10:] if d not in done_t] + [d for d in fallback_t if d not in done_t]))
    for dt in todo_dates:
        recs = gap5.fetch_day_tape(kpl, dt)
        used_ths_fallback = False
        if not recs and os.path.exists(f"{THS_DIR}/{dt}.json"):
            used_ths_fallback = True
            for s in json.load(open(f"{THS_DIR}/{dt}.json", encoding="utf-8")).get("stocks", []):
                c6 = str(s.get("code", ""))[:6]
                fts = int(s.get("first_limit_up_time") or 0)
                fstr = datetime.datetime.fromtimestamp(fts).strftime("%H:%M:%S") if fts > 1000000000 else "09:30:00"
                raw_open_num = s.get("open_num")
                open_cnt_val = int(raw_open_num) if raw_open_num is not None else None
                hd_tag = str(s.get("high_days", ""))
                recs.append({"trade_date": dt, "sec_code": c6, "sec_name": str(s.get("name", "")), "first_seal_time": fstr,
                             "first_seal_ts": fts, "seal_amount": float(s.get("order_amount") or 0), "continuous_plate_tag": hd_tag,
                             "board_count": _parse_high_days_board_count(hd_tag), "open_board_count": open_cnt_val,
                             "plate_name": str(s.get("reason_type", "")).split("+")[0], "reason_desc": str(s.get("reason_type", ""))[:300]})
        if recs:
            if not used_ths_fallback:
                conn.execute("DELETE FROM zt_micro_tape WHERE trade_date = ?", (dt,))
            conn.executemany("INSERT OR REPLACE INTO zt_micro_tape (trade_date,sec_code,sec_name,first_seal_time,first_seal_ts,seal_amount,continuous_plate_tag,board_count,open_board_count,plate_name,reason_desc) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             [(r["trade_date"], r["sec_code"], r["sec_name"], r["first_seal_time"], r["first_seal_ts"], r["seal_amount"], r["continuous_plate_tag"], r["board_count"], r["open_board_count"], r["plate_name"], r["reason_desc"]) for r in recs])
            prog_status = "FALLBACK_THS" if used_ths_fallback else "OK"
            conn.execute("INSERT OR REPLACE INTO crawl_progress (trade_date, stock_count, status, updated_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP)", (dt, len(recs), prog_status))
            conn.commit()
    max_tape = conn.execute("SELECT max(trade_date) FROM zt_micro_tape").fetchone()[0]
    conn.close()
    youzi_max = ""
    try:
        import build_youzi_catalyst_memory_pit as _ycm
        _ys = _ycm.build_all()
        youzi_max = _ys.get("as_of_date", "")
    except Exception as _ye:
        print(f"[WARN] build_youzi_catalyst_memory_pit refresh failed: {_ye}", file=sys.stderr)
    return {"kpl_merged_max": max(merged_dates) if merged_dates else "", "zt_micro_tape_max": max_tape or "", "youzi_catalyst_memory_max": youzi_max}

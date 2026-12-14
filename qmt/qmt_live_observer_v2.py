#encoding:gbk
r"""
中金财富大 QMT 纯只读账户同步与盘后活跃股高频归档器 (qmt_live_observer_v2.2)
================================================================================
硬安全原则:
  1. 零交易权限: 全文不含任何下单/撤单调用, AST 核验为 0
  2. 零读共享盘: 严禁读取/列举 \\tsclient\ 路径, 全程仅纯 "wb" 单向写盘
  3. 尾字节根治: 快照/心跳/完成标志采用单调递增定长空格填充, 彻底消除 RDP 覆写残余尾字节
  4. Python 3.6.8 + GBK 兼容: 零 f-string, 零类型注解, 零 round() 调用
  5. 全市场无漏选 + Q8 底数硬门:
     - 当日(d8==今日): 先用 get_full_tick 1至2秒扫全市场5200+股拿当日涨停/炸板/高波动;
     - 全市场1d预热: 覆盖率<70%的批次自动调 download_history_data2(或非阻塞分批
       download_history_data)仅拉近18天1d日线, 补全昨日涨停与近3个交易日历史回补;
     - Q8 底数保护: 若选出股数<20只则拒绝静默封存、不写 done.flag、不锁死 dumped_dates,
       打告警日志并在冷却后自动重试。
"""
from datetime import datetime, timedelta
import json
import os
import time

ACCOUNT_ID = "18890995"
BRIDGE_DIR = r"\\tsclient\qmt_bridge"
DUMP_DIR = os.path.join(BRIDGE_DIR, "daily_dump")

HEARTBEAT_SEC = 15
SNAP_MIN_PAD = 16384
HB_PAD = 256
FLAG_PAD = 2048

BACKFILL_DAYS = 3
D1_LOOKBACK_CAL_DAYS = 18
TARGET_POOL_SIZE = 220
MAX_POOL_SIZE = 250
MIN_SELECTED_GUARD = 20
MAX_RETRIES_PER_DATE = 5
RETRY_COOLDOWN_SEC = 180.0

BATCH_STOCKS_PER_TICK = 6
SCAN_BATCH_TICK = 500
SCAN_BATCH_1D = 300
D1_BATCH_MIN_COV = 0.70
TICK_TIME_BUDGET_SEC = 2.5

TICK_WINDOWS = (
    ("092500", "094505"),
    ("102500", "103505"),
    ("142500", "150005"),
)

_M1_HEADER = "code,trade_date,time,open,high,low,close,volume,amount\n"
_TK_HEADER = (
    "code,trade_date,time,last,open,high,low,volume,amount,"
    "ask1,ask2,ask3,ask4,ask5,bid1,bid2,bid3,bid4,bid5,"
    "askv1,askv2,askv3,askv4,askv5,bidv1,bidv2,bidv3,bidv4,bidv5\n"
)

_STATE = {
    "last_push_ts": 0.0,
    "last_digest": "",
    "last_err_ts": 0.0,
    "ok_logged": False,
    "snap_pad_len": SNAP_MIN_PAD,
    "live_codes": set(),
    "dumped_dates": set(),
    "retry_after": {},
    "retry_cnt": {},
    "last_plan_check_ts": 0.0,
    "job": None,
    "fm_done": set(),
    "fm_pad_len": 1572864,
    "fm_univ": [],
    "fm_univ_d8": "",
}


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _today_str():
    return datetime.now().strftime("%Y-%m-%d")


def _today8():
    return datetime.now().strftime("%Y%m%d")


def _hhmmss():
    return datetime.now().strftime("%H%M%S")


def _shift_d8(d8, delta_days):
    try:
        dt = datetime.strptime(d8, "%Y%m%d") + timedelta(days=delta_days)
        return dt.strftime("%Y%m%d")
    except Exception:
        return d8


def _log(msg):
    print("[{0}][QMT_OBSERVER_V2] {1}".format(_now_str(), msg))


def _num2(x):
    try:
        return float("{0:.2f}".format(float(x)))
    except Exception:
        return 0.0


def _num4(x):
    try:
        return float("{0:.4f}".format(float(x)))
    except Exception:
        return 0.0


def _f(obj, names, default=0.0):
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            try:
                return float(v)
            except Exception:
                pass
    return float(default)


def _i(obj, names, default=0):
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            try:
                return int(v)
            except Exception:
                pass
    return int(default)


def _s(obj, names, default=""):
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            sv = str(v).strip()
            if sv:
                return sv
    return str(default)


def _norm_code(obj):
    raw = _s(obj, ("m_strInstrumentID",), "")
    ex = _s(obj, ("m_strExchangeID",), "").upper()
    if "." in raw:
        return raw.upper()
    if ex in ("SH", "SZ", "BJ") and raw:
        return "{0}.{1}".format(raw, ex)
    if len(raw) == 6 and raw.isdigit():
        if raw.startswith(("5", "6", "9")):
            return raw + ".SH"
        if raw.startswith(("0", "1", "2", "3")):
            return raw + ".SZ"
        return raw + ".BJ"
    return raw


def _is_std_ashare(code):
    if not code or "." not in code:
        return False
    parts = code.upper().split(".")
    if len(parts) != 2:
        return False
    c6, ex = parts[0], parts[1]
    if len(c6) != 6 or (not c6.isdigit()):
        return False
    if ex == "SH" and c6.startswith(("60", "68")):
        return True
    if ex == "SZ" and c6.startswith(("00", "30")):
        return True
    return False


def _write_chunked(path, data_bytes):
    step = 1048576
    n = len(data_bytes)
    with open(path, "wb") as f:
        pos = 0
        while pos < n:
            f.write(data_bytes[pos:pos + step])
            pos += step


def _wb_write(path, data_bytes, ensure_dump_dir=False):
    try:
        _write_chunked(path, data_bytes)
        return
    except Exception:
        if not ensure_dump_dir:
            raise
    try:
        os.makedirs(DUMP_DIR)
    except Exception:
        pass
    _write_chunked(path, data_bytes)


def _pad_bytes(data_bytes, target_len):
    if len(data_bytes) + 1 >= target_len:
        return data_bytes + b"\n"
    pad_n = target_len - len(data_bytes) - 1
    return data_bytes + (b" " * pad_n) + b"\n"


def _nth_elem(v, idx):
    if v is None:
        return 0.0
    if isinstance(v, (list, tuple)):
        if idx < len(v):
            try:
                return float(v[idx])
            except Exception:
                return 0.0
        return 0.0
    try:
        if hasattr(v, "__len__") and (not isinstance(v, str)):
            if idx < len(v):
                return float(v[idx])
            return 0.0
    except Exception:
        pass
    if idx == 0:
        try:
            return float(v)
        except Exception:
            return 0.0
    return 0.0


def _collect_snapshot():
    accts = get_trade_detail_data(ACCOUNT_ID, "STOCK", "ACCOUNT") or []
    acct_info = {}
    if accts:
        a = accts[0]
        acct_info = {
            "available": _num2(_f(a, ("m_dAvailable",))),
            "balance": _num2(_f(a, ("m_dBalance", "m_dTotalAsset"))),
            "frozen_cash": _num2(_f(a, ("m_dFrozenCash",))),
            "market_value": _num2(_f(a, ("m_dInstrumentValue", "m_dMarketValue"))),
        }

    live_codes = set()
    positions = []
    for p in (get_trade_detail_data(ACCOUNT_ID, "STOCK", "POSITION") or []):
        vol = _i(p, ("m_nVolume",))
        if vol <= 0:
            continue
        code = _norm_code(p)
        if _is_std_ashare(code):
            live_codes.add(code)
        positions.append({
            "code": code,
            "name": _s(p, ("m_strInstrumentName", "m_strOptName"), ""),
            "volume": vol,
            "can_use": _i(p, ("m_nCanUseVolume",)),
            "open_price": _num4(_f(p, ("m_dOpenPrice", "m_dCostPrice"))),
            "market_value": _num2(_f(p, ("m_dMarketValue",))),
            "float_profit": _num2(_f(p, ("m_dFloatProfit", "m_dPositionProfit"))),
        })

    orders = []
    for o in (get_trade_detail_data(ACCOUNT_ID, "STOCK", "ORDER") or []):
        code = _norm_code(o)
        if _is_std_ashare(code):
            live_codes.add(code)
        orders.append({
            "code": code,
            "order_id": _s(o, ("m_strOrderSysID", "m_strOrderID", "m_strOrderRef"), ""),
            "op_type": _i(o, ("m_nOffsetFlag", "m_nOpType", "m_nDirection"), -1),
            "limit_px": _num4(_f(o, ("m_dLimitPrice",))),
            "vol": _i(o, ("m_nVolumeTotalOriginal", "m_nVolume")),
            "traded_vol": _i(o, ("m_nVolumeTraded",)),
            "status": _i(o, ("m_nOrderStatus",), -1),
            "insert_date": _s(o, ("m_strInsertDate",), ""),
            "insert_time": _s(o, ("m_strInsertTime",), ""),
            "remark": _s(o, ("m_strRemark", "m_strOrderRemark"), ""),
        })

    deals = []
    for d in (get_trade_detail_data(ACCOUNT_ID, "STOCK", "DEAL") or []):
        code = _norm_code(d)
        if _is_std_ashare(code):
            live_codes.add(code)
        deals.append({
            "code": code,
            "order_id": _s(d, ("m_strOrderSysID", "m_strOrderID", "m_strOrderRef"), ""),
            "trade_id": _s(d, ("m_strTradeID",), ""),
            "op_type": _i(d, ("m_nOffsetFlag", "m_nOpType", "m_nDirection"), -1),
            "traded_px": _num4(_f(d, ("m_dTradedPrice", "m_dPrice"))),
            "traded_vol": _i(d, ("m_nVolume", "m_nVolumeTraded")),
            "traded_amt": _num2(_f(d, ("m_dTradeAmount",))),
            "trade_time": _s(d, ("m_strTradeTime", "m_strInsertTime"), ""),
            "remark": _s(d, ("m_strRemark", "m_strOrderRemark"), ""),
        })

    _STATE["live_codes"] = live_codes
    return {
        "schema": "qmt_live_observer_v2",
        "updated_at": _now_str(),
        "date": _today_str(),
        "account_id": ACCOUNT_ID,
        "broker_online": bool(accts),
        "account": acct_info,
        "positions": positions,
        "orders": orders,
        "deals": deals,
    }


def _push_once(force=False):
    now_ts = time.time()
    try:
        snap = _collect_snapshot()
    except Exception as e:
        if now_ts - _STATE["last_err_ts"] >= 30.0:
            _STATE["last_err_ts"] = now_ts
            _log("读取账户异常: {0}".format(e))
        return

    digest = json.dumps({
        "a": snap["account"],
        "p": snap["positions"],
        "o": snap["orders"],
        "d": snap["deals"],
    }, ensure_ascii=False, sort_keys=True)

    if (not force) and (digest == _STATE["last_digest"]) and (now_ts - _STATE["last_push_ts"] < HEARTBEAT_SEC):
        return

    try:
        out_json = os.path.join(BRIDGE_DIR, "live_account_snapshot.json")
        out_hb = os.path.join(BRIDGE_DIR, "observer_heartbeat.txt")
        raw_payload = json.dumps(snap, ensure_ascii=False, indent=2).encode("utf-8")
        if len(raw_payload) + 64 > _STATE["snap_pad_len"]:
            _STATE["snap_pad_len"] = len(raw_payload) + 1024
        _wb_write(out_json, _pad_bytes(raw_payload, _STATE["snap_pad_len"]))

        hb_str = "{0} | v2.1 | online={1} | avail={2} | pos={3} | orders={4} | deals={5} | dumped={6}".format(
            snap["updated_at"],
            snap["broker_online"],
            snap["account"].get("available", 0.0),
            len(snap["positions"]),
            len(snap["orders"]),
            len(snap["deals"]),
            len(_STATE["dumped_dates"]),
        )
        _wb_write(out_hb, _pad_bytes(hb_str.encode("utf-8"), HB_PAD))

        _STATE["last_push_ts"] = now_ts
        _STATE["last_digest"] = digest
        if not _STATE["ok_logged"]:
            _STATE["ok_logged"] = True
            _log("已同步至 {0} | avail={1} | 持仓={2}只 | 委托={3} | 成交={4}".format(
                BRIDGE_DIR,
                snap["account"].get("available", 0.0),
                len(snap["positions"]),
                len(snap["orders"]),
                len(snap["deals"]),
            ))
    except Exception as e:
        if now_ts - _STATE["last_err_ts"] >= 30.0:
            _STATE["last_err_ts"] = now_ts
            _log("写入共享目录失败({0}): {1}".format(BRIDGE_DIR, e))


def _get_sector_stocks(ContextInfo):
    fn = getattr(ContextInfo, "get_stock_list_in_sector", None) or globals().get("get_stock_list_in_sector")
    if not callable(fn):
        return []
    raw_list = []
    for sec in ("沪深A股", "沪深京A股"):
        try:
            got = fn(sec) or []
            if len(got) >= 1000:
                raw_list = got
                break
        except Exception:
            pass
    if len(raw_list) < 1000:
        merged = []
        for sec in ("上证A股", "深证A股"):
            try:
                merged.extend(fn(sec) or [])
            except Exception:
                pass
        raw_list = merged
    out = []
    seen = set()
    for c in raw_list:
        cu = str(c).strip().upper()
        if _is_std_ashare(cu) and (cu not in seen):
            seen.add(cu)
            out.append(cu)
    return out


def _get_recent_completed_dates(ContextInfo):
    gm_fn = getattr(ContextInfo, "get_market_data_ex", None)
    if not callable(gm_fn):
        return []
    t8 = _today8()
    hms = _hhmmss()
    dl_fn = getattr(ContextInfo, "download_history_data", None) or globals().get("download_history_data")
    if callable(dl_fn):
        try:
            dl_fn("000001.SH", "1d", _shift_d8(t8, -30), t8)
        except Exception:
            pass
    try:
        res = gm_fn(["close"], ["000001.SH"], period="1d", start_time="",
                    end_time=t8 + "150500", count=BACKFILL_DAYS + 4,
                    dividend_type="none", fill_data=False)
        df = res.get("000001.SH") if isinstance(res, dict) else None
        if df is None or (not hasattr(df, "index")) or int(df.shape[0]) == 0:
            return []
        dates = []
        for idx in df.index:
            s = "".join([ch for ch in str(idx) if ch.isdigit()])[:8]
            if len(s) == 8 and (s not in dates):
                if (s < t8) or (s == t8 and hms >= "150500"):
                    dates.append(s)
        return dates[-BACKFILL_DAYS:]
    except Exception as e:
        _log("获取最近交易日失败: {0}".format(e))
        return []


def _record_max(mp, key, val):
    prev = mp.get(key)
    if prev is None or val > prev:
        mp[key] = val


def _score_1d_batch_result(job, res_dict):
    if not isinstance(res_dict, dict):
        return set()
    d8 = job["d8"]
    hit_codes = set()
    for code, df in res_dict.items():
        if df is None or (not hasattr(df, "shape")) or int(df.shape[0]) < 2:
            continue
        try:
            last_dt = "".join([ch for ch in str(df.index[-1]) if ch.isdigit()])[:8]
            if last_dt != d8:
                continue
            hit_codes.add(code)
            c_t = float(df["close"].iloc[-1])
            h_t = float(df["high"].iloc[-1])
            l_t = float(df["low"].iloc[-1])
            amt_t = float(df["amount"].iloc[-1])
            c_p1 = float(df["close"].iloc[-2])
            if c_p1 <= 0.0 or c_t <= 0.0:
                continue
            is20 = code.startswith(("30", "68"))
            thr = 0.195 if is20 else 0.095
            ret_c = (c_t / c_p1) - 1.0
            ret_h = (h_t / c_p1) - 1.0
            amp = (h_t - l_t) / c_p1

            if (ret_c >= thr) or (ret_h >= thr):
                _record_max(job["zt_today_map"], code, amt_t)
            if int(df.shape[0]) >= 3:
                c_p2 = float(df["close"].iloc[-3])
                if c_p2 > 0.0 and (((c_p1 / c_p2) - 1.0) >= thr):
                    _record_max(job["zt_prev_map"], code, amt_t)
            if amt_t >= 100000000.0 and amp >= 0.05:
                _record_max(job["vol_map"], code, amp * (amt_t / 100000000.0))
        except Exception:
            continue
    return hit_codes


def _maybe_start_dump_job(ContextInfo):
    if _STATE["job"] is not None:
        return
    hms = _hhmmss()
    if ("091000" <= hms) and (hms < "150500"):
        return
    now_ts = time.time()
    if now_ts - _STATE["last_plan_check_ts"] < 30.0:
        return
    _STATE["last_plan_check_ts"] = now_ts

    recent_dates = _get_recent_completed_dates(ContextInfo)
    pending = []
    for d in recent_dates:
        if d in _STATE["dumped_dates"]:
            continue
        if _STATE["retry_cnt"].get(d, 0) >= MAX_RETRIES_PER_DATE:
            continue
        if now_ts < _STATE["retry_after"].get(d, 0.0):
            continue
        pending.append(d)
    if not pending:
        return

    target_d8 = pending[-1]
    universe = _get_sector_stocks(ContextInfo)
    if not universe:
        _log("日期 {0} 获取板块成分股为 0, 稍后重试".format(target_d8))
        return

    _STATE["job"] = {
        "phase": "scan",
        "d8": target_d8,
        "start_d8": _shift_d8(target_d8, -D1_LOOKBACK_CAL_DAYS),
        "universe": universe,
        "tick_done": (target_d8 != _today8()),
        "tick_idx": 0,
        "d1_idx": 0,
        "dl_batch": None,
        "dl_missing": [],
        "dl_sub_idx": 0,
        "covered_tick": 0,
        "covered_1d": 0,
        "dl2_calls": 0,
        "dl1_calls": 0,
        "last_scan_log": 0,
        "zt_today_map": {},
        "zt_prev_map": {},
        "vol_map": {},
        "codes": [],
        "idx": 0,
        "m1_buf": [],
        "tk_buf": [],
        "m1_ok": 0,
        "m1_rows": 0,
        "tk_ok": 0,
        "tk_rows": 0,
        "errs": [],
        "breakdown": {},
        "started_at": _now_str(),
    }
    _log("启动盘后全市场扫描 | date={0} | universe={1} | today_tick={2}".format(
        target_d8, len(universe), (not _STATE["job"]["tick_done"])))


def _step_scan_job(ContextInfo):
    job = _STATE["job"]
    if job is None or job["phase"] != "scan":
        return
    hms = _hhmmss()
    if ("091000" <= hms) and (hms < "150500"):
        return

    step_t0 = time.time()
    univ = job["universe"]
    n_univ = len(univ)
    d8 = job["d8"]
    start_d8 = job["start_d8"]

    # 第一步: 若为当日(d8==today), 优先用 get_full_tick 扫全市场5200+股(不依赖本地1d缓存)
    if not job["tick_done"]:
        gft_fn = getattr(ContextInfo, "get_full_tick", None)
        if not callable(gft_fn):
            job["tick_done"] = True
        else:
            while job["tick_idx"] < n_univ:
                if (job["tick_idx"] > 0) and (time.time() - step_t0 >= TICK_TIME_BUDGET_SEC):
                    return
                batch = univ[job["tick_idx"]:job["tick_idx"] + SCAN_BATCH_TICK]
                job["tick_idx"] += len(batch)
                try:
                    tks = gft_fn(batch) or {}
                except Exception as e:
                    if len(job["errs"]) < 30:
                        job["errs"].append("gft: {0}".format(e))
                    continue
                if not isinstance(tks, dict):
                    continue
                for code, tk in tks.items():
                    if not isinstance(tk, dict):
                        continue
                    try:
                        lp = float(tk.get("lastPrice") or tk.get("close") or 0.0)
                        pc = float(tk.get("lastClose") or tk.get("preClose") or 0.0)
                        hi = float(tk.get("high") or lp)
                        lo = float(tk.get("low") or lp)
                        amt = float(tk.get("amount") or 0.0)
                        vol = float(tk.get("volume") or 0.0)
                        if pc <= 0.0 or lp <= 0.0 or (vol <= 0.0 and amt <= 0.0):
                            continue
                        job["covered_tick"] += 1
                        is20 = code.startswith(("30", "68"))
                        thr = 0.195 if is20 else 0.095
                        ret_c = (lp / pc) - 1.0
                        ret_h = (hi / pc) - 1.0
                        amp = (hi - lo) / pc
                        if (ret_c >= thr) or (ret_h >= thr):
                            _record_max(job["zt_today_map"], code, amt)
                        if amt >= 100000000.0 and amp >= 0.05:
                            _record_max(job["vol_map"], code, amp * (amt / 100000000.0))
                    except Exception:
                        continue
            job["tick_done"] = True
            _log("全市场 get_full_tick 完成 | date={0} | covered_tick={1}/{2} | zt_today={3} | high_vol={4}".format(
                d8, job["covered_tick"], n_univ, len(job["zt_today_map"]), len(job["vol_map"])))

    # 第二步: 非阻塞全市场 1d 预热与扫描(覆盖率不足批次自动拉近18天1d, 补齐昨日涨停与历史回补日)
    gm_fn = getattr(ContextInfo, "get_market_data_ex", None)
    dl2_fn = getattr(ContextInfo, "download_history_data2", None) or globals().get("download_history_data2")
    dl1_fn = getattr(ContextInfo, "download_history_data", None) or globals().get("download_history_data")

    if callable(gm_fn):
        while (job["d1_idx"] < n_univ) or (job["dl_batch"] is not None):
            if time.time() - step_t0 >= TICK_TIME_BUDGET_SEC:
                if job["d1_idx"] - job["last_scan_log"] >= 1500:
                    job["last_scan_log"] = job["d1_idx"]
                    _log("1d预热扫描进度 | date={0} | {1}/{2} | covered_1d={3} | zt_today={4} | zt_prev={5}".format(
                        d8, job["d1_idx"], n_univ, job["covered_1d"],
                        len(job["zt_today_map"]), len(job["zt_prev_map"])))
                return

            # 若正在分步执行单股 download_history_data 兜底
            if job["dl_batch"] is not None:
                miss = job["dl_missing"]
                while job["dl_sub_idx"] < len(miss):
                    if time.time() - step_t0 >= TICK_TIME_BUDGET_SEC:
                        return
                    c = miss[job["dl_sub_idx"]]
                    job["dl_sub_idx"] += 1
                    try:
                        dl1_fn(c, "1d", start_d8, d8)
                        job["dl1_calls"] += 1
                    except Exception:
                        pass
                batch_done = job["dl_batch"]
                job["dl_batch"] = None
                job["dl_missing"] = []
                job["dl_sub_idx"] = 0
                try:
                    res2 = gm_fn(["open", "high", "low", "close", "amount"], batch_done,
                                 period="1d", start_time="", end_time=d8 + "150500",
                                 count=3, dividend_type="none", fill_data=False)
                    hits2 = _score_1d_batch_result(job, res2)
                    job["covered_1d"] += len(hits2)
                except Exception as e:
                    if len(job["errs"]) < 30:
                        job["errs"].append("1d_rescan: {0}".format(e))
                continue

            batch = univ[job["d1_idx"]:job["d1_idx"] + SCAN_BATCH_1D]
            job["d1_idx"] += len(batch)

            res1 = {}
            try:
                res1 = gm_fn(["open", "high", "low", "close", "amount"], batch,
                             period="1d", start_time="", end_time=d8 + "150500",
                             count=3, dividend_type="none", fill_data=False)
            except Exception as e:
                if len(job["errs"]) < 30:
                    job["errs"].append("1d_probe: {0}".format(e))

            hits1 = set()
            if isinstance(res1, dict):
                for code, df in res1.items():
                    if df is not None and hasattr(df, "shape") and int(df.shape[0]) >= 2:
                        try:
                            last_dt = "".join([ch for ch in str(df.index[-1]) if ch.isdigit()])[:8]
                            if last_dt == d8:
                                hits1.add(code)
                        except Exception:
                            pass

            min_need = int(len(batch) * D1_BATCH_MIN_COV)
            if len(hits1) >= min_need:
                scored = _score_1d_batch_result(job, res1)
                job["covered_1d"] += len(scored)
                continue

            missing = [c for c in batch if c not in hits1]
            dl2_ok = False
            if callable(dl2_fn) and missing:
                try:
                    dl2_fn(missing, "1d", start_d8, d8)
                    job["dl2_calls"] += 1
                    dl2_ok = True
                except Exception:
                    dl2_ok = False

            if dl2_ok:
                try:
                    res2 = gm_fn(["open", "high", "low", "close", "amount"], batch,
                                 period="1d", start_time="", end_time=d8 + "150500",
                                 count=3, dividend_type="none", fill_data=False)
                    scored2 = _score_1d_batch_result(job, res2)
                    job["covered_1d"] += len(scored2)
                except Exception as e:
                    if len(job["errs"]) < 30:
                        job["errs"].append("1d_dl2_read: {0}".format(e))
            elif callable(dl1_fn) and missing:
                job["dl_batch"] = batch
                job["dl_missing"] = missing
                job["dl_sub_idx"] = 0
            else:
                scored1 = _score_1d_batch_result(job, res1)
                job["covered_1d"] += len(scored1)

    _finalize_scan_and_guard(job)


def _finalize_scan_and_guard(job):
    d8 = job["d8"]
    live_set = set(_STATE["live_codes"])
    zt_today = sorted([(amt, c) for c, amt in job["zt_today_map"].items()], reverse=True)
    zt_prev = sorted([(amt, c) for c, amt in job["zt_prev_map"].items()], reverse=True)
    vol_cands = sorted([(sc, c) for c, sc in job["vol_map"].items()], reverse=True)

    picked = []
    seen = set()

    def _add(code):
        if code and (code not in seen) and len(picked) < MAX_POOL_SIZE:
            seen.add(code)
            picked.append(code)

    for c in sorted(live_set):
        _add(c)
    for _, c in zt_today:
        _add(c)
    for _, c in zt_prev:
        _add(c)
    for _, c in vol_cands:
        if len(picked) >= TARGET_POOL_SIZE:
            break
        _add(c)

    breakdown = {
        "universe": len(job["universe"]),
        "covered_tick": job["covered_tick"],
        "covered_1d": job["covered_1d"],
        "dl2_calls": job["dl2_calls"],
        "dl1_calls": job["dl1_calls"],
        "live": len(live_set),
        "zt_today": len(zt_today),
        "zt_prev": len(zt_prev),
        "high_vol_cands": len(vol_cands),
        "selected": len(picked),
    }

    # Q8 底数保护硬门: 选出股数<20拒绝静默封存, 允许冷却后重试
    if len(picked) < MIN_SELECTED_GUARD:
        cnt = _STATE["retry_cnt"].get(d8, 0) + 1
        _STATE["retry_cnt"][d8] = cnt
        _STATE["retry_after"][d8] = time.time() + RETRY_COOLDOWN_SEC
        _STATE["job"] = None
        _log("[Q8底数拦截] date={0} 仅选出 {1} 只(<{2}), 拒绝封存(不写done.flag/不锁dumped_dates), 第{3}/{4}次重试将在{5}秒后 | 明细={6}".format(
            d8, len(picked), MIN_SELECTED_GUARD, cnt, MAX_RETRIES_PER_DATE,
            int(RETRY_COOLDOWN_SEC), json.dumps(breakdown, ensure_ascii=False)))
        return

    job["codes"] = picked
    job["breakdown"] = breakdown
    job["phase"] = "dump"
    _log("全市场扫描过关, 进入高频吐盘 | date={0} | 选股={1}只 | 明细={2}".format(
        d8, len(picked), json.dumps(breakdown, ensure_ascii=False)))


def _step_dump_job(ContextInfo):
    job = _STATE["job"]
    if job is None or job["phase"] != "dump":
        return
    hms = _hhmmss()
    if ("091000" <= hms) and (hms < "150500"):
        return

    gm_fn = getattr(ContextInfo, "get_market_data_ex", None)
    dl_fn = getattr(ContextInfo, "download_history_data", None) or globals().get("download_history_data")
    if not callable(gm_fn):
        _STATE["job"] = None
        return

    d8 = job["d8"]
    codes = job["codes"]
    total = len(codes)
    step_t0 = time.time()
    done_in_tick = 0

    while (job["idx"] < total) and (done_in_tick < BATCH_STOCKS_PER_TICK):
        if done_in_tick > 0 and (time.time() - step_t0 >= TICK_TIME_BUDGET_SEC):
            break
        code = codes[job["idx"]]
        job["idx"] += 1
        done_in_tick += 1

        # 1) 全天 1m K线
        try:
            if callable(dl_fn):
                dl_fn(code, "1m", d8, d8)
            res_m1 = gm_fn(["open", "high", "low", "close", "volume", "amount"], [code],
                           period="1m", start_time=d8 + "092500", end_time=d8 + "150500",
                           count=-1, dividend_type="none", fill_data=False)
            df1 = res_m1.get(code) if isinstance(res_m1, dict) else None
            if df1 is not None and hasattr(df1, "shape") and int(df1.shape[0]) > 0:
                job["m1_ok"] += 1
                job["m1_rows"] += int(df1.shape[0])
                for ts, row in df1.iterrows():
                    job["m1_buf"].append(
                        "{0},{1},{2},{3:.4f},{4:.4f},{5:.4f},{6:.4f},{7:.2f},{8:.2f}\n".format(
                            code, d8, str(ts),
                            float(row["open"]), float(row["high"]), float(row["low"]),
                            float(row["close"]), float(row["volume"]), float(row["amount"]),
                        )
                    )
        except Exception as e:
            if len(job["errs"]) < 30:
                job["errs"].append("1m {0}: {1}".format(code, e))

        # 2) 三个关键窗口 3s 五档盘口
        try:
            if callable(dl_fn):
                dl_fn(code, "tick", d8, d8)
            code_tk_cnt = 0
            for ws, we in TICK_WINDOWS:
                res_tk = gm_fn([], [code], period="tick",
                               start_time=d8 + ws, end_time=d8 + we,
                               count=-1, dividend_type="none", fill_data=False)
                df2 = res_tk.get(code) if isinstance(res_tk, dict) else None
                if df2 is None or (not hasattr(df2, "shape")) or int(df2.shape[0]) == 0:
                    continue
                cols = set(df2.columns) if hasattr(df2, "columns") else set()
                has_ap = "askPrice" in cols
                has_bp = "bidPrice" in cols
                has_av = "askVol" in cols
                has_bv = "bidVol" in cols
                for ts, row in df2.iterrows():
                    lp = float(row["lastPrice"]) if "lastPrice" in cols else (float(row["close"]) if "close" in cols else 0.0)
                    op = float(row["open"]) if "open" in cols else 0.0
                    hi = float(row["high"]) if "high" in cols else 0.0
                    lo = float(row["low"]) if "low" in cols else 0.0
                    vo = float(row["volume"]) if "volume" in cols else 0.0
                    am = float(row["amount"]) if "amount" in cols else 0.0
                    ap = row["askPrice"] if has_ap else None
                    bp = row["bidPrice"] if has_bp else None
                    av = row["askVol"] if has_av else None
                    bv = row["bidVol"] if has_bv else None
                    job["tk_buf"].append(
                        "{0},{1},{2},{3:.4f},{4:.4f},{5:.4f},{6:.4f},{7:.2f},{8:.2f},"
                        "{9:.4f},{10:.4f},{11:.4f},{12:.4f},{13:.4f},"
                        "{14:.4f},{15:.4f},{16:.4f},{17:.4f},{18:.4f},"
                        "{19:.0f},{20:.0f},{21:.0f},{22:.0f},{23:.0f},"
                        "{24:.0f},{25:.0f},{26:.0f},{27:.0f},{28:.0f}\n".format(
                            code, d8, str(ts), lp, op, hi, lo, vo, am,
                            _nth_elem(ap, 0), _nth_elem(ap, 1), _nth_elem(ap, 2), _nth_elem(ap, 3), _nth_elem(ap, 4),
                            _nth_elem(bp, 0), _nth_elem(bp, 1), _nth_elem(bp, 2), _nth_elem(bp, 3), _nth_elem(bp, 4),
                            _nth_elem(av, 0), _nth_elem(av, 1), _nth_elem(av, 2), _nth_elem(av, 3), _nth_elem(av, 4),
                            _nth_elem(bv, 0), _nth_elem(bv, 1), _nth_elem(bv, 2), _nth_elem(bv, 3), _nth_elem(bv, 4),
                        )
                    )
                    code_tk_cnt += 1
            if code_tk_cnt > 0:
                job["tk_ok"] += 1
                job["tk_rows"] += code_tk_cnt
        except Exception as e:
            if len(job["errs"]) < 30:
                job["errs"].append("tick {0}: {1}".format(code, e))

    if job["idx"] >= total:
        _finish_dump_job(job)


def _finish_dump_job(job):
    d8 = job["d8"]
    try:
        m1_path = os.path.join(DUMP_DIR, "{0}_m1.csv".format(d8))
        tk_path = os.path.join(DUMP_DIR, "{0}_tick.csv".format(d8))
        flag_path = os.path.join(DUMP_DIR, "{0}_done.flag".format(d8))

        m1_body = (_M1_HEADER + "".join(job["m1_buf"])).encode("utf-8")
        tk_body = (_TK_HEADER + "".join(job["tk_buf"])).encode("utf-8")
        _wb_write(m1_path, m1_body, ensure_dump_dir=True)
        _wb_write(tk_path, tk_body, ensure_dump_dir=True)

        flag_obj = {
            "schema": "qmt_daily_dump_v2.1",
            "trade_date": d8,
            "started_at": job["started_at"],
            "completed_at": _now_str(),
            "stock_count": len(job["codes"]),
            "m1_ok": job["m1_ok"],
            "m1_rows": job["m1_rows"],
            "tk_ok": job["tk_ok"],
            "tk_rows": job["tk_rows"],
            "err_cnt": len(job["errs"]),
            "last_errs": job["errs"][-5:],
            "breakdown": job["breakdown"],
        }
        flag_bytes = json.dumps(flag_obj, ensure_ascii=False, indent=2).encode("utf-8")
        _wb_write(flag_path, _pad_bytes(flag_bytes, FLAG_PAD), ensure_dump_dir=True)

        _STATE["dumped_dates"].add(d8)
        _STATE["job"] = None
        _STATE["last_plan_check_ts"] = 0.0
        _log("盘后吐盘完成 | date={0} | 选股={1} | 1m={2}只/{3}行 | tick={4}只/{5}行 | err={6}".format(
            d8, len(job["codes"]), job["m1_ok"], job["m1_rows"],
            job["tk_ok"], job["tk_rows"], len(job["errs"])))
    except Exception as e:
        _log("吐盘写盘失败({0}): {1}".format(d8, e))
        _STATE["job"] = None



def _fdict(d, key):
    try:
        v = d.get(key)
        return float(v) if v is not None else 0.0
    except Exception:
        return 0.0


def _detect_vol_unit(ratios):
    if not ratios:
        return "lots_100"
    ratios.sort()
    med = ratios[len(ratios) // 2]
    if 50.0 <= med <= 200.0:
        return "lots_100"
    if 0.5 <= med <= 2.0:
        return "shares_1"
    return "unknown_{0:.2f}".format(med)


def _export_full_market_slot(ContextInfo, d8, slot):
    gft_fn = getattr(ContextInfo, "get_full_tick", None)
    if not callable(gft_fn):
        return False
    t0 = time.time()
    if (_STATE["fm_univ_d8"] != d8) or (not _STATE["fm_univ"]):
        univ = _get_sector_stocks(ContextInfo)
        if not univ:
            return False
        _STATE["fm_univ"] = univ
        _STATE["fm_univ_d8"] = d8
    univ = _STATE["fm_univ"]
    stocks = {}
    ratios = []
    idx = 0
    n_univ = len(univ)
    while idx < n_univ:
        batch = univ[idx:idx + SCAN_BATCH_TICK]
        idx += len(batch)
        try:
            tks = gft_fn(batch) or {}
        except Exception:
            continue
        if not isinstance(tks, dict):
            continue
        for code, tk in tks.items():
            if not isinstance(tk, dict):
                continue
            lp = _fdict(tk, "lastPrice") or _fdict(tk, "close")
            op = _fdict(tk, "open")
            pc = _fdict(tk, "lastClose") or _fdict(tk, "preClose")
            amt = _fdict(tk, "amount")
            vol = _fdict(tk, "volume")
            if pc <= 0.0 and lp <= 0.0 and op <= 0.0:
                continue
            bp1 = _nth_elem(tk.get("bidPrice"), 0)
            bv1 = _nth_elem(tk.get("bidVol"), 0)
            ap1 = _nth_elem(tk.get("askPrice"), 0)
            av1 = _nth_elem(tk.get("askVol"), 0)
            if lp > 0.0 and vol > 0.0 and amt > 0.0 and len(ratios) < 200:
                ratios.append(amt / (lp * vol))
            stocks[code] = {
                "open": _num4(op),
                "lastPrice": _num4(lp),
                "lastClose": _num4(pc),
                "amount": _num2(amt),
                "volume": int(vol),
                "bid1_px": _num4(bp1),
                "bid1_vol": int(bv1),
                "ask1_px": _num4(ap1),
                "ask1_vol": int(av1),
            }
    if len(stocks) < 4000:
        _log("[FULL_MARKET] slot={0} date={1} 仅取到 {2} 只(<4000), 跳过写盘稍后重试".format(slot, d8, len(stocks)))
        return False
    vu = _detect_vol_unit(ratios)
    payload = {
        "schema_version": "1.0",
        "source": "qmt_live_observer_v2.2",
        "as_of_date": d8,
        "slot": slot,
        "captured_at": _now_str(),
        "count": len(stocks),
        "vol_unit": vu,
        "stocks": stocks,
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) + 64 > _STATE["fm_pad_len"]:
        _STATE["fm_pad_len"] = len(raw) + 65536
    out_path = os.path.join(BRIDGE_DIR, "full_market_{0}_{1}.json".format(slot, d8))
    _wb_write(out_path, _pad_bytes(raw, _STATE["fm_pad_len"]), ensure_dump_dir=False)
    _log("[FULL_MARKET] slot={0} date={1} count={2} vol_unit={3} bytes={4} elapsed={5:.2f}s".format(
        slot, d8, len(stocks), vu, len(raw), time.time() - t0))
    return True


def _maybe_export_full_market(ContextInfo):
    d8 = _today8()
    hms = _hhmmss()
    slots = []
    if ("092508" <= hms) and (hms <= "092700"):
        slots.append("0925")
    if ("150200" <= hms) and (hms <= "151000"):
        slots.append("1502")
    if ("092508" <= hms) and (hms <= "150500") and (("{0}_live".format(d8)) not in _STATE["fm_done"]):
        slots.append("live")
    for sl in slots:
        key = "{0}_{1}".format(d8, sl)
        if key in _STATE["fm_done"]:
            continue
        try:
            if _export_full_market_slot(ContextInfo, d8, sl):
                _STATE["fm_done"].add(key)
        except Exception as e:
            _log("[FULL_MARKET_ERR] slot={0} err={1}".format(sl, e))


def init(ContextInfo):
    ContextInfo.set_account(ACCOUNT_ID)
    _log("只读账户同步+盘后归档器 v2.2 启动 | ACCOUNT={0} | DIR={1} | 全市场扫盘+Q8保护".format(ACCOUNT_ID, BRIDGE_DIR))
    _push_once(force=True)
    ContextInfo.run_time("on_timer", "5nSecond", "{0} 00:00:00".format(_today_str()))


def on_timer(ContextInfo):
    _push_once(force=False)
    _maybe_export_full_market(ContextInfo)
    if _STATE["job"] is None:
        _maybe_start_dump_job(ContextInfo)
    if _STATE["job"] is not None:
        if _STATE["job"]["phase"] == "scan":
            _step_scan_job(ContextInfo)
        if (_STATE["job"] is not None) and (_STATE["job"]["phase"] == "dump"):
            _step_dump_job(ContextInfo)


def handlebar(ContextInfo):
    pass

# -*- coding: utf-8 -*-
"""
MODULE 02: 时钟防护、涨跌停/价格笼子数学、柜台查询、委托、行情订阅与 [SWAP_MS] 日志
依赖: 01_config_and_state, 01b_v25_autojson
"""
# === MODULE_HEADER_END ===

from datetime import datetime
import json
import math
import os

def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _now_ms_str():
    now = datetime.now()
    ms = int(getattr(now, "microsecond", 0) // 1000)
    return "{0}.{1:03d}".format(now.strftime("%H:%M:%S"), ms)


def _now_epoch_ms():
    try:
        dt = datetime.now()
        return int(dt.timestamp() * 1000.0)
    except Exception:
        try:
            dt = datetime.now()
            return (dt.hour * 3600 + dt.minute * 60 + dt.second) * 1000 + int(getattr(dt, "microsecond", 0) // 1000)
        except Exception:
            return 0


def _swap_delta_ms(st):
    cur_ms = _now_epoch_ms()
    prev_ms = st.get("swap_last_ms_ts")
    st["swap_last_ms_ts"] = cur_ms
    if prev_ms is None or cur_ms < prev_ms:
        return 0
    return int(cur_ms - prev_ms)


def _append_swap_ms_log(event_dict):
    """Exception-safe 1-line JSONL logger for [SWAP_MS] timing events."""
    try:
        if not isinstance(event_dict, dict):
            return
        bdir = str(BRIDGE_DIR or "").strip()
        if not bdir:
            return
        if os.name != "nt" and bdir.startswith("\\\\"):
            return
        now_dt = datetime.now()
        ymd = now_dt.strftime("%Y%m%d")
        ms = int(getattr(now_dt, "microsecond", 0) // 1000)
        ts_cst = "{0}.{1:03d}".format(now_dt.strftime("%Y-%m-%d %H:%M:%S"), ms)
        rec = {
            "ts_cst": str(event_dict.get("ts_cst") or ts_cst),
            "event": str(event_dict.get("event") or ""),
            "code": str(event_dict.get("code") or ""),
            "order_id": str(event_dict.get("order_id") or ""),
            "traded_vol": _safe_int(event_dict.get("traded_vol"), 0),
            "traded_px": _safe_float(event_dict.get("traded_px"), 0.0),
            "available": _safe_float(event_dict.get("available"), 0.0),
            "delta_ms": event_dict.get("delta_ms"),
            "dry_run": bool(event_dict.get("dry_run", DRY_RUN)),
        }
        for ext_k in ("side", "slip_pct", "ref_label", "fill_px", "ref_px", "buy_code", "dist_pct", "warn_pct"):
            if ext_k in event_dict:
                rec[ext_k] = event_dict[ext_k]
        if not os.path.exists(bdir):
            os.makedirs(bdir, exist_ok=True)
        log_p = os.path.join(bdir, "swap_ms_log_{0}.jsonl".format(ymd))
        line_b = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        with open(log_p, "ab") as f:
            f.write(line_b)
    except Exception:
        pass


def _today_str():
    return datetime.now().strftime("%Y-%m-%d")


def _hhmmss_int():
    now = datetime.now()
    return now.hour * 10000 + now.minute * 100 + now.second


def _now_sec():
    now = datetime.now()
    return now.hour * 3600 + now.minute * 60 + now.second


def _to_trading_sec(sec):
    """将午休 11:30:00-13:00:00 (5400秒) 折叠为 0, 防跨午休误判超时撤单"""
    if sec >= 46800:
        return sec - 5400
    if sec > 41400:
        return 41400
    return sec


def _trading_now_sec():
    return _to_trading_sec(_now_sec())


def _elapsed_sec_safe(obj, key, now_tsec):
    ts = int(obj.get(key, 0))
    if ts > 0 and now_tsec < ts:
        obj[key] = now_tsec
        return 0
    return now_tsec - ts


_LOG_RING = []
_LOG_MIRROR_MAX_LINES = 250
_LOG_MIRROR_PAD_LEN = [4096]
_LOG_MIRROR_FAIL_UNTIL = [0]


def _flush_log_mirror():
    """纯wb单向写回Mac日志镜像(带单调递增空格填充防RDP残余尾字节), 严禁threading防大QMT定时器失灵"""
    try:
        if (os.name != "nt") and (not LOG_MIRROR_FORCE_WRITE):
            return
        log_p = str(LOG_MIRROR_PATH or "").strip()
        if not log_p:
            return
        if (not LOG_MIRROR_FORCE_WRITE) and _LOG_MIRROR_FAIL_UNTIL[0] > 0:
            now_s = _now_sec()
            if 0 < (_LOG_MIRROR_FAIL_UNTIL[0] - now_s) <= 120:
                return
            _LOG_MIRROR_FAIL_UNTIL[0] = 0
        raw_b = ("\n".join(_LOG_RING) + "\n").encode("utf-8", "replace")
        if len(raw_b) + 64 > _LOG_MIRROR_PAD_LEN[0]:
            _LOG_MIRROR_PAD_LEN[0] = len(raw_b) + 1024
        target_len = _LOG_MIRROR_PAD_LEN[0]
        if len(raw_b) + 1 < target_len:
            padded_b = raw_b + (b" " * (target_len - len(raw_b) - 1)) + b"\n"
        else:
            padded_b = raw_b
        with open(log_p, "wb") as f:
            f.write(padded_b)
    except Exception:
        if not LOG_MIRROR_FORCE_WRITE:
            _LOG_MIRROR_FAIL_UNTIL[0] = _now_sec() + 60


def _log(msg):
    line = "[{0}][{1}] {2}".format(_now_str(), STRAT_TAG, msg)
    print(line)
    try:
        _LOG_RING.append(line)
        if len(_LOG_RING) > _LOG_MIRROR_MAX_LINES:
            del _LOG_RING[:len(_LOG_RING) - _LOG_MIRROR_MAX_LINES]
        _flush_log_mirror()
    except Exception:
        pass


def _epoch_val_to_date_ts(dt_cls, val):
    """将 13位毫秒或10位秒级 epoch 转为 (YYYY-MM-DD, sec), 不匹配返回 None"""
    if 1e12 <= val < 1e13:
        ts_sec = val / 1000.0
        dt = dt_cls.fromtimestamp(ts_sec)
        return (dt.strftime("%Y-%m-%d"), ts_sec)
    if 1e9 <= val < 1e11:
        dt = dt_cls.fromtimestamp(val)
        return (dt.strftime("%Y-%m-%d"), val)
    return None


def _parse_tick_timestamp(tk):
    """解析 tick 中 timetag/time 字段, 返回 (YYYY-MM-DD日期串或None, epoch秒或None)"""
    if not isinstance(tk, dict):
        return (None, None)
    raw = tk.get("timetag")
    if raw is None or raw == "" or (isinstance(raw, (int, float)) and (not isinstance(raw, bool)) and raw <= 0):
        raw = tk.get("time")
    if raw is None or raw == "" or isinstance(raw, bool):
        return (None, None)
    try:
        dt_cls = type(datetime.now())
    except Exception:
        return (None, None)
    if isinstance(raw, (int, float)):
        val = float(raw)
        if (not math.isfinite(val)) or val <= 0.0:
            return (None, None)
        if (1e12 <= val < 1e13) or (1e9 <= val < 1e11):
            try:
                return _epoch_val_to_date_ts(dt_cls, val)
            except Exception:
                return (None, None)
        if 19900101 <= val <= 20991231:
            s8 = str(int(val))
            return ("{0}-{1}-{2}".format(s8[:4], s8[4:6], s8[6:8]), None)
        if 19900101000000 <= val <= 20991231235959:
            raw = str(int(val))
        else:
            return (None, None)
    s = str(raw).strip()
    if not s:
        return (None, None)
    if s.replace(".", "", 1).isdigit():
        if "." in s:
            head, tail = s.split(".", 1)
            if head.isdigit() and len(head) == 14 and head[:2] in ("19", "20") and tail.isdigit():
                try:
                    us = int((tail + "000000")[:6])
                    dt = dt_cls(int(head[:4]), int(head[4:6]), int(head[6:8]), int(head[8:10]), int(head[10:12]), int(head[12:14]), us)
                    return (dt.strftime("%Y-%m-%d"), dt.timestamp())
                except Exception:
                    return (None, None)
        if s.isdigit() and len(s) == 8 and s[:2] in ("19", "20"):
            try:
                dt_cls(int(s[:4]), int(s[4:6]), int(s[6:8]))
                return ("{0}-{1}-{2}".format(s[:4], s[4:6], s[6:8]), None)
            except Exception:
                return (None, None)
        if s.isdigit() and len(s) == 14 and s[:2] in ("19", "20"):
            try:
                dt = dt_cls(int(s[:4]), int(s[4:6]), int(s[6:8]), int(s[8:10]), int(s[10:12]), int(s[12:14]))
                return (dt.strftime("%Y-%m-%d"), dt.timestamp())
            except Exception:
                return (None, None)
        try:
            res = _epoch_val_to_date_ts(dt_cls, float(s))
            if res is not None:
                return res
        except Exception:
            return (None, None)
        return (None, None)
    s_norm = s.replace("T", " ")
    y = m = d = 0
    rest = ""
    if len(s_norm) >= 8 and s_norm[:8].isdigit() and s_norm[:2] in ("19", "20"):
        y, m, d = int(s_norm[:4]), int(s_norm[4:6]), int(s_norm[6:8])
        rest = s_norm[8:].strip()
    elif (
        len(s_norm) >= 10
        and s_norm[4] in ("-", "/")
        and s_norm[7] in ("-", "/")
        and s_norm[:4].isdigit()
        and s_norm[5:7].isdigit()
        and s_norm[8:10].isdigit()
    ):
        y, m, d = int(s_norm[:4]), int(s_norm[5:7]), int(s_norm[8:10])
        rest = s_norm[10:].strip()
    else:
        return (None, None)
    try:
        dt_cls(y, m, d)
    except Exception:
        return (None, None)
    dstr = "{0:04d}-{1:02d}-{2:02d}".format(y, m, d)
    if (
        len(rest) >= 8
        and rest[2] == ":"
        and rest[5] == ":"
        and rest[:2].isdigit()
        and rest[3:5].isdigit()
        and rest[6:8].isdigit()
    ):
        hh, mm, ss = int(rest[:2]), int(rest[3:5]), int(rest[6:8])
        us = 0
        if len(rest) > 9 and rest[8] == ".":
            frac = ""
            for ch in rest[9:]:
                if ch.isdigit():
                    frac += ch
                else:
                    break
            if frac:
                us = int((frac + "000000")[:6])
        try:
            dt = dt_cls(y, m, d, hh, mm, ss, us)
            return (dstr, dt.timestamp())
        except Exception:
            return (dstr, None)
    if len(rest) == 6 and rest.isdigit():
        try:
            dt = dt_cls(y, m, d, int(rest[:2]), int(rest[2:4]), int(rest[4:6]))
            return (dstr, dt.timestamp())
        except Exception:
            return (dstr, None)
    return (dstr, None)


def _is_tick_fresh_today(tk, trade_date_str):
    """R5-P1-1+R6: 校验行情快照是否为当日行情; 缺timetag/time或1970零值哨兵默认放行兼容"""
    tick_date, _ = _parse_tick_timestamp(tk)
    if tick_date is None or tick_date < "2000-01-01":
        return True
    td = str(trade_date_str or "").strip()
    if not td:
        return True
    return tick_date >= td


def _warn_stale_tick_once(stock_code, tk):
    warned = _G_STATE.setdefault("stale_tick_warned", {})
    if not warned.get(stock_code):
        warned[stock_code] = True
        tt = tk.get("timetag") if isinstance(tk, dict) else None
        if tt is None and isinstance(tk, dict):
            tt = tk.get("time")
        _log("WARN 过滤隔日旧行情快照(拒绝污染intraday_high/触发条件单): {0} timetag={1} < TRADE_DATE={2}".format(
            stock_code, repr(tt), TRADE_DATE))


def _check_clock_drift(tk, trade_date_str):
    """V25.3: 仅在连续竞价09:30:05至11:30:00与13:00:05至14:56:50每60秒核对有符号时差(|drift|>8.0秒告警, 消除3秒行情正常延迟虚警)"""
    hhmmss = _hhmmss_int()
    if not ((93005 <= hhmmss <= 113000) or (130005 <= hhmmss <= 145650)):
        return
    tick_date, tick_ts = _parse_tick_timestamp(tk)
    if tick_ts is None or tick_date != str(trade_date_str or "").strip():
        return
    try:
        local_ts = datetime.now().timestamp()
    except Exception:
        return
    last_chk = _safe_float(_G_STATE.get("last_clock_drift_chk_ts"), 0.0)
    if last_chk > 0.0 and abs(local_ts - last_chk) < 60.0:
        return
    _G_STATE["last_clock_drift_chk_ts"] = local_ts
    signed_drift = float(tick_ts) - float(local_ts)
    _G_STATE["clock_drift_sec"] = _round2(signed_drift)
    if abs(signed_drift) > 8.0:
        if signed_drift > 0.0:
            direction = "本地云服务器时钟偏慢(高危,可能晚触发)"
        else:
            direction = "行情时间戳滞后于本地(本地偏快或封板/冷门无新成交)"
        _log("[CLOCK DRIFT WARNING] clock_drift_sec={0:+.2f}s (>8.0s) | {1} | 请核查Windows NTP校时!".format(
            signed_drift, direction))


def _get_fresh_tick_or_none(ticks, code):
    tk = _get_tick_dict(ticks, code)
    if not tk:
        return None
    if not _is_tick_fresh_today(tk, TRADE_DATE):
        _warn_stale_tick_once(code, tk)
        return None
    _check_clock_drift(tk, TRADE_DATE)
    return tk


def _hms_frac_to_sec_us(hh, mm, ss, frac_digits):
    if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
        us = int((frac_digits + "000000")[:6]) if frac_digits else 0
        return (hh * 3600 + mm * 60 + ss, us)
    return (-1, 0)


def _parse_order_insert_ts(o):
    """解析委托插入日期与时间(兼容 '9:30:05'/'93005'/'09:30:05.5'/'93005123'), 返回 (has_ts, sort_key)"""
    raw_d = str(getattr(o, "m_strInsertDate", "") or "").strip()
    ins_d = "".join(ch for ch in raw_d if ch.isdigit())
    if len(ins_d) >= 8:
        ins_d = ins_d[:8]
    elif not ins_d:
        ins_d = str(TRADE_DATE or "").replace("-", "")
    raw_t = str(getattr(o, "m_strInsertTime", "") or "").strip()
    if " " in raw_t:
        raw_t = raw_t.split()[-1]
    if (not raw_t) or raw_t.startswith("-"):
        return (False, (ins_d, 0, 0))
    sec = -1
    us = 0
    if ":" in raw_t:
        parts = raw_t.split(":")
        if len(parts) >= 3:
            h_d = "".join(ch for ch in parts[0] if ch.isdigit())
            m_d = "".join(ch for ch in parts[1] if ch.isdigit())
            s_raw, f_raw = parts[2].split(".", 1) if "." in parts[2] else (parts[2], "")
            s_d = "".join(ch for ch in s_raw if ch.isdigit())
            f_d = "".join(ch for ch in f_raw if ch.isdigit())
            if h_d and m_d and s_d:
                sec, us = _hms_frac_to_sec_us(int(h_d), int(m_d), int(s_d), f_d)
    else:
        h_raw, f_raw = raw_t.split(".", 1) if "." in raw_t else (raw_t, "")
        dig = "".join(ch for ch in h_raw if ch.isdigit())
        f_d = "".join(ch for ch in f_raw if ch.isdigit())
        if dig:
            if len(dig) <= 6:
                d6 = dig.zfill(6)
                tail_d = f_d
            else:
                d_norm = ("0" + dig) if (len(dig) in (7, 8) and dig[0] != "0" and int(dig[:2]) > 23) else dig
                d6 = d_norm[:6]
                tail_d = d_norm[6:] + f_d
            sec, us = _hms_frac_to_sec_us(int(d6[:2]), int(d6[2:4]), int(d6[4:6]), tail_d)
    if sec < 0:
        return (False, (ins_d, 0, 0))
    return (True, (ins_d, sec, us))


def _norm_cb_date_str(raw_dt):
    s = str(raw_dt or "").strip()
    if not s:
        return ""
    s = s.replace("/", "-")
    if len(s) >= 8 and s[:8].isdigit() and s[:2] in ("19", "20"):
        return "{0}-{1}-{2}".format(s[:4], s[4:6], s[6:8])
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return ""


def _round2(val):
    """标准四舍五入到分, 彻底消除银行家舍入(.xx5)造成的 1 分钱废单误差, 并过滤 NaN/Inf"""
    v = _safe_float(val, None)
    if v is None:
        return 0.0
    if v >= 0.0:
        return math.floor(v * 100.0 + 0.5 + 1e-9) / 100.0
    return -math.floor((-v) * 100.0 + 0.5 + 1e-9) / 100.0


def _is_star_market(stock_code):
    return _code6(stock_code).startswith(("688", "689"))


def _is_20cm(stock_code):
    return _code6(stock_code).startswith(("30", "68"))


def _limit_ratio(stock_code):
    return 0.20 if _is_20cm(stock_code) else 0.10


def _calc_zt_px(stock_code, pre_close):
    pc = _safe_pos_float(pre_close, 0.0)
    if pc <= 0.0:
        return 0.0
    return _round2(pc * (1.0 + _limit_ratio(stock_code)))


def _calc_dt_px(stock_code, pre_close):
    pc = _safe_pos_float(pre_close, 0.0)
    if pc <= 0.0:
        return 0.01
    return max(0.01, _round2(pc * (1.0 - _limit_ratio(stock_code))))


def _resolve_tick_limit_px(tk, keys, pre_close, is_upper=True):
    if not isinstance(tk, dict):
        return 0.0
    pc = _safe_pos_float(pre_close, 0.0)
    for k in keys:
        v = _safe_pos_float(tk.get(k), 0.0)
        if v <= 0.0:
            continue
        if pc > 0.0:
            if is_upper and (not (pc * 1.03 <= v <= pc * 1.35)):
                continue
            if (not is_upper) and (not (pc * 0.65 <= v <= pc * 0.97)):
                continue
        return _round2(v)
    return 0.0


def _resolve_eff_zt_cap(stock_code, limit_px, tk):
    pc_t = _safe_pos_float(tk.get("lastClose"), 0.0) if isinstance(tk, dict) else 0.0
    tk_up = _resolve_tick_limit_px(tk, ("upperLimit", "upStopPrice", "highLimit"), pc_t, is_upper=True)
    if tk_up > 0.0:
        return tk_up
    eff_cap = _safe_pos_float(limit_px, 0.0)
    if eff_cap <= 0.0 and pc_t > 0.0:
        eff_cap = _calc_zt_px(stock_code, pc_t)
    return eff_cap


def _resolve_eff_dt_floor(stock_code, pre_close, tk):
    pc_t = _safe_pos_float(pre_close, 0.0) or (_safe_pos_float(tk.get("lastClose"), 0.0) if isinstance(tk, dict) else 0.0)
    tk_dn = _resolve_tick_limit_px(tk, ("lowerLimit", "downStopPrice", "lowLimit"), pc_t, is_upper=False)
    if tk_dn > 0.0:
        return tk_dn
    return _calc_dt_px(stock_code, pc_t)


def _calc_pre_bury_buy_px(open_ref_px, limit_px, max_chase_pct):
    """09:26 黄金甜点预埋价: min(涨停, max(open*1.015, open+0.06), open*(1+max_chase_pct%))"""
    op = _safe_pos_float(open_ref_px, 0.0)
    if op <= 0.0:
        return 0.0
    gold_px = _round2(max(op * 1.015, op + 0.06))
    mcp = _safe_nonneg_float(max_chase_pct, 0.0)
    max_ok = _round2(op * (1.0 + mcp / 100.0))
    lim_px = min(gold_px, max_ok)
    zt = _safe_pos_float(limit_px, 0.0)
    if zt > 0.0:
        lim_px = min(lim_px, _round2(zt))
    return max(0.01, lim_px)


def _calc_safe_buy_px_from_bench(bench, zt_cap):
    """买笼子安全顶格: 兼顾低价股 max(基准*1.02, 基准+0.10), 保守取 max(1.018, +0.08) 且不超涨停"""
    b = _safe_pos_float(bench, 0.0)
    zc = _safe_pos_float(zt_cap, 0.0)
    if b <= 0.0:
        return _round2(zc) if zc > 0.0 else 0.0
    px = _round2(max(b * 1.018, b + 0.08))
    if zc > 0.0:
        px = min(px, _round2(zc))
    return max(0.01, px)


def _calc_safe_sell_px_from_bench(bench, dt_floor):
    """卖笼子安全底格: 兼顾低价股 min(基准*0.98, 基准-0.10), 保守取 min(0.982, -0.08) 且不破跌停"""
    df = _safe_pos_float(dt_floor, 0.0)
    floor_px = _round2(df) if df > 0.0 else 0.01
    b = _safe_pos_float(bench, 0.0)
    if b <= 0.0:
        return max(0.01, floor_px)
    px = _round2(min(b * 0.982, b - 0.08))
    return max(0.01, max(floor_px, px))


def _calc_yield_20cm_preopen_sell_px(bench, dt_floor):
    """S4.2 20cm 09:25让位清仓预埋卖价: max(dt_floor, _round2(open*0.988)), 留足0.8%卖笼子缓冲防57废单"""
    df = _safe_pos_float(dt_floor, 0.0)
    floor_px = _round2(df) if df > 0.0 else 0.01
    b = _safe_pos_float(bench, 0.0)
    if b <= 0.0:
        return max(0.01, floor_px)
    px = _round2(b * 0.988)
    return max(0.01, max(floor_px, px))


def _first_pos(arr, default=0.0):
    if not isinstance(arr, (list, tuple)) or len(arr) == 0:
        return default
    return _safe_pos_float(arr[0], default)


def _first_vol(arr, default=1.0):
    if not isinstance(arr, (list, tuple)) or len(arr) == 0:
        return default
    v = _safe_nonneg_float(arr[0], None)
    return default if v is None else v


def _calc_cage_buy_px(tick, zt_cap):
    """2% 价格笼子安全买价: 卖一 -> 买一 -> 最新价 -> 今开 -> 昨收 -> 涨停限价"""
    if not isinstance(tick, dict):
        tick = {}
    zc = _safe_pos_float(zt_cap, 0.0)
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    open_px = _safe_pos_float(tick.get("open"), 0.0)
    last_close = _safe_pos_float(tick.get("lastClose"), 0.0)
    ask1 = _first_pos(tick.get("askPrice"), 0.0)
    bid1 = _first_pos(tick.get("bidPrice"), 0.0)
    if ask1 > 0.0:
        return _calc_safe_buy_px_from_bench(ask1, zc)
    bench = bid1 if bid1 > 0.0 else (last_px if last_px > 0.0 else (open_px if open_px > 0.0 else last_close))
    if bench > 0.0:
        return _calc_safe_buy_px_from_bench(bench, zc)
    return _round2(zc) if zc > 0.0 else 0.0


def _calc_cage_sell_px(tick, dt_floor):
    """2% 价格笼子安全卖价: 买一 -> 卖一 -> 最新价 -> 今开 -> 昨收 -> 跌停底价"""
    if not isinstance(tick, dict):
        tick = {}
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    open_px = _safe_pos_float(tick.get("open"), 0.0)
    last_close = _safe_pos_float(tick.get("lastClose"), 0.0)
    bid1 = _first_pos(tick.get("bidPrice"), 0.0)
    ask1 = _first_pos(tick.get("askPrice"), 0.0)
    bench = bid1 if bid1 > 0.0 else (
        ask1 if ask1 > 0.0 else (
            last_px if last_px > 0.0 else (open_px if open_px > 0.0 else last_close)
        )
    )
    return _calc_safe_sell_px_from_bench(bench, dt_floor)


def _calc_sell_order_px(tick, dt_floor, pre_close, hhmmss):
    """14:57 后收盘集合竞价无 2% 笼子直接挂跌停价成交, 此前严格走 2% 笼子底格"""
    pc = _safe_pos_float(pre_close, 0.0)
    df = _safe_pos_float(dt_floor, 0.0)
    if hhmmss >= 145700 and pc > 0.0 and df > 0.0:
        return _round2(df)
    return _calc_cage_sell_px(tick, df)


def _calc_sell_ladder_px(tick, dt_floor, pre_close, hhmmss, level="bid2", zt_px=0.0):
    """V25.3 阶梯卖单取价: 支持 prebury/bid1/bid2/bid3/bid5/cage_floor, 强制 max(hard_cage_floor, min(zt_px, px)) 防57废单"""
    if not isinstance(tick, dict):
        tick = {}
    pc = _safe_pos_float(pre_close, 0.0)
    df = _safe_pos_float(dt_floor, 0.0)
    if hhmmss >= 145700 and pc > 0.0 and df > 0.0:
        return _round2(df)
    hard_cage_floor = _calc_cage_sell_px(tick, df)
    zt_cap = _safe_pos_float(zt_px, 0.0)
    lvl = str(level or "cage_floor").strip().lower()
    if lvl == "cage_floor":
        px = hard_cage_floor
    elif lvl == "prebury":
        bench = _safe_pos_float(tick.get("open"), 0.0) or _safe_pos_float(tick.get("lastPrice"), 0.0) or pc
        if hhmmss < 93000 and bench > 0.0:
            if SELL_STRATEGY == "s_4to5" and pc > 0.0 and bench < pc * 0.96:
                px = max(df if df > 0.0 else 0.01, _round2(bench * 0.985))
            else:
                px = _calc_yield_20cm_preopen_sell_px(bench, df)
            px = max(hard_cage_floor, _round2(px))
        else:
            lvl = "bid2"
            px = 0.0
    else:
        px = 0.0
    depth_map = {"bid1": 0, "bid2": 1, "bid3": 2, "bid5": 4}
    if lvl in depth_map:
        want_idx = depth_map[lvl]
        bids = tick.get("bidPrice")
        found_px = 0.0
        found_idx = -1
        if isinstance(bids, (list, tuple)) and len(bids) > 0:
            max_i = min(want_idx, len(bids) - 1)
            for j in range(max_i, -1, -1):
                cand = _safe_pos_float(bids[j], 0.0)
                if cand > 0.0:
                    found_px = cand
                    found_idx = j
                    break
        if found_px > 0.0:
            if found_idx < want_idx:
                px = _round2(found_px - 0.01 * (want_idx - found_idx))
            else:
                px = _round2(found_px)
        else:
            px = hard_cage_floor
    if px <= 0.0:
        px = hard_cage_floor
    if zt_cap > 0.0:
        px = min(_round2(zt_cap), px)
    px = max(hard_cage_floor, _round2(px))
    if zt_cap > 0.0:
        px = min(_round2(zt_cap), px)
    return max(0.01, _round2(px))


def _check_and_log_fill_slippage(is_buy, code, fill_px, ref_px, ref_label=""):
    """V25.3 成交滑点自动预警: 单边不利滑点超过 0.5% 输出 [SLIPPAGE_WARN] 并记入 SWAP_MS_LOG"""
    fpx = _safe_pos_float(fill_px, 0.0)
    rpx = _safe_pos_float(ref_px, 0.0)
    if fpx <= 0.0 or rpx <= 0.0:
        return 0.0
    slip_pct = (fpx / rpx - 1.0) * 100.0
    adverse = (slip_pct > 0.5) if is_buy else (slip_pct < -0.5)
    if adverse:
        side_cn = "买入" if is_buy else "卖出"
        lbl = str(ref_label or ("触发/开盘价" if is_buy else "开盘/触发价"))
        _log("[SLIPPAGE_WARN] {0} {1} 成交均价相对{2}滑点 {3:+.2f}% (超0.5%阈值)".format(
            side_cn, code, lbl, slip_pct))
        _append_swap_ms_log({
            "event": "slippage_warn",
            "side": "BUY" if is_buy else "SELL",
            "code": str(code or ""),
            "slip_pct": float("{0:.3f}".format(slip_pct)),
            "ref_label": lbl,
            "fill_px": _round2(fpx),
            "ref_px": _round2(rpx),
            "dry_run": DRY_RUN,
        })
    return slip_pct


def _is_sealed_zt(tick, zt_px):
    zp = _safe_pos_float(zt_px, 0.0)
    if (not isinstance(tick, dict)) or zp <= 0.0:
        return False
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    open_px = _safe_pos_float(tick.get("open"), 0.0)
    ref_px = last_px if last_px > 0.0 else open_px
    bid1 = _first_pos(tick.get("bidPrice"), 0.0)
    ask1_vol = _first_vol(tick.get("askVol"), 1.0)
    return (ref_px >= zp - 0.005) and (bid1 >= zp - 0.005) and (ask1_vol <= 0.0)


def _is_sealed_dt(tick, dt_floor):
    """封死跌停判定: 强制核验 ref_px > 0 与 ask1 > 0 防缺口快照误判 (lastPrice=0时回退open)"""
    df = _safe_pos_float(dt_floor, 0.0)
    if (not isinstance(tick, dict)) or df <= 0.0:
        return False
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    open_px = _safe_pos_float(tick.get("open"), 0.0)
    ref_px = last_px if last_px > 0.0 else open_px
    ask1 = _first_pos(tick.get("askPrice"), 0.0)
    bid1_vol = _first_vol(tick.get("bidVol"), 1.0)
    return (
        (ref_px > 0.0)
        and (ref_px <= df + 0.005)
        and (ask1 > 0.0)
        and (ask1 <= df + 0.005)
        and (bid1_vol <= 0.0)
    )


def _calc_vwap(tick, stock_code="", pre_close=0.0):
    """自适应计算当日分时均价线 VWAP (手/股100倍量纲自适应 + 涨跌停物理夹逼校验)"""
    if not isinstance(tick, dict):
        return 0.0
    amt = _safe_pos_float(tick.get("amount"), 0.0)
    vol = _safe_pos_float(tick.get("volume"), 0.0)
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    if amt <= 0.0 or vol <= 0.0 or last_px <= 0.0:
        return 0.0
    ref_pre = _safe_pos_float(pre_close, 0.0) or _safe_pos_float(tick.get("lastClose"), 0.0)
    v1 = amt / vol
    v2 = amt / (vol * 100.0)
    if not (math.isfinite(v1) and math.isfinite(v2)):
        return 0.0
    cand = v2 if abs(v2 / last_px - 1.0) < abs(v1 / last_px - 1.0) else v1
    if not math.isfinite(cand):
        return 0.0
    if ref_pre > 0.0:
        lim = _limit_ratio(stock_code) if stock_code else 0.20
        lo = ref_pre * (1.0 - lim) * 0.99
        hi = ref_pre * (1.0 + lim) * 1.01
        if not (lo <= cand <= hi):
            return 0.0
        if not (0.65 * last_px <= cand <= 1.35 * last_px):
            return 0.0
        return cand
    return cand if (0.78 * last_px <= cand <= 1.22 * last_px) else 0.0


def _calc_buy_shares(stock_code, avail_cash, lim_px, cash_ratio=None, max_cash=None, fixed_shares=None):
    """计算合法买入股数(含科创板>=200/主板100整数倍/0.3%手续费缓冲), 返回 (shares, reason)"""
    if cash_ratio is None:
        cash_ratio = BUY_CASH_RATIO
    if max_cash is None:
        max_cash = BUY_MAX_CASH
    if fixed_shares is None:
        fixed_shares = BUY_FIXED_SHARES

    avail_cash = _safe_pos_float(avail_cash, 0.0)
    lim_px = _round2(_safe_pos_float(lim_px, 0.0))
    cash_ratio = min(1.0, _safe_pos_float(cash_ratio, 0.0))
    max_cash = _safe_nonneg_float(max_cash, 0.0)
    fixed_shares = max(0, _safe_int(fixed_shares, 0))

    if lim_px <= 0.0 or avail_cash <= 0.0 or cash_ratio <= 0.0:
        return (0, "限价或可用资金<=0")

    is_star = _is_star_market(stock_code)
    fee_buffer = max(10.0, avail_cash * 0.003)
    safe_avail = avail_cash - fee_buffer
    if safe_avail <= 0.0:
        return (0, "扣除手续费缓冲后可用资金<=0 (avail={0:.2f})".format(avail_cash))

    if fixed_shares > 0:
        req = int(fixed_shares)
        if is_star:
            if req < 200:
                return (0, "科创板 {0} 指定股数={1}<200股, 拒绝发废单".format(stock_code, req))
        elif req < 100 or (req % 100 != 0):
            return (0, "非科创板 {0} 指定股数={1}非100股整数倍, 拒绝发废单".format(stock_code, req))
        need_cash = req * lim_px
        if need_cash > safe_avail:
            return (0, "{0} 可用={1:.2f}(安全预算={2:.2f})不足以买指定{3}股(需{4:.2f})".format(
                stock_code, avail_cash, safe_avail, req, need_cash))
        if max_cash > 0.0 and need_cash > max_cash + 1e-6:
            return (0, "{0} 指定{1}股需{2:.2f}超过上限BUY_MAX_CASH={3:.2f}".format(
                stock_code, req, need_cash, max_cash))
        return (req, "OK")

    budget = min(avail_cash * cash_ratio, safe_avail)
    if max_cash > 0.0:
        budget = min(budget, max_cash)
    if budget <= 0.0:
        return (0, "可用预算<=0")

    raw_shares = int(budget / lim_px)
    if is_star:
        if raw_shares < 200:
            return (0, "科创板 {0} 预算{1:.2f}按{2:.2f}仅够{3}股<200股门槛, 拒绝发100股废单".format(
                stock_code, budget, lim_px, raw_shares))
        return (max(200, int(raw_shares // 100) * 100), "OK")

    shares = int(raw_shares // 100) * 100
    if shares < 100:
        return (0, "{0} 预算{1:.2f}按{2:.2f}不足1手(100股)".format(stock_code, budget, lim_px))
    return (shares, "OK")


def _calc_order_commit_cash(shares, limit_px):
    gross = float(max(0, _safe_int(shares, 0))) * _round2(limit_px)
    return gross + max(10.0, gross * 0.003)


def _get_ticks_safe(ContextInfo, codes):
    if not codes:
        return {}
    try:
        res = ContextInfo.get_full_tick(codes)
        return res if isinstance(res, dict) else {}
    except Exception as e:
        _log("ERR get_full_tick: {0}".format(e))
        return {}


def _get_tick_dict(ticks, code):
    if not isinstance(ticks, dict):
        return None
    tk = ticks.get(code)
    return tk if isinstance(tk, dict) else None


def _get_avail_and_frozen_safe():
    try:
        accts = get_trade_detail_data(ACCOUNT_ID, "stock", "ACCOUNT")
        if isinstance(accts, (list, tuple)) and len(accts) > 0:
            aid_cfg = str(ACCOUNT_ID or "").strip()
            target = None
            for a in accts:
                aid = str(getattr(a, "m_strAccountID", "") or "").strip()
                if (not aid) or (aid == aid_cfg):
                    target = a
                    break
            if target is None and len(accts) == 1:
                target = accts[0]
            if target is not None:
                av = _safe_nonneg_float(getattr(target, "m_dAvailable", 0.0), 0.0)
                raw_frz = getattr(target, "m_dFrozenCash", None)
                frz = _safe_nonneg_float(raw_frz, None) if raw_frz is not None else None
                return (av, frz, True)
            if not _G_STATE.get("acct_mismatch_warned"):
                _G_STATE["acct_mismatch_warned"] = True
                _log("WARN 柜台返回多账号但未匹配到 ACCOUNT_ID={0}, 可用资金按0保护".format(aid_cfg))
            return (0.0, None, True)
    except Exception as e:
        _log("ERR _get_avail_cash: {0}".format(e))
    return (0.0, None, False)


def _get_avail_cash_safe():
    avail, _frz, ok = _get_avail_and_frozen_safe()
    return (avail, ok)


def _get_avail_cash():
    avail, _ = _get_avail_cash_safe()
    return avail


def _get_pos_volumes_safe(stock_code):
    """安全查询持仓, 返回 (tot_vol, can_vol, query_ok), 防 None/异常/脏数据误判零仓"""
    c6 = _code6(stock_code)
    tot_vol = 0
    can_vol = 0
    try:
        pos_list = get_trade_detail_data(ACCOUNT_ID, "stock", "POSITION")
        if not isinstance(pos_list, (list, tuple)):
            return (0, 0, False)
        for p in pos_list:
            if _code6(getattr(p, "m_strInstrumentID", "")) != c6:
                continue
            iv = _safe_int(getattr(p, "m_nVolume", None), None)
            if iv is None or iv < 0:
                return (0, 0, False)
            ic = _safe_int(getattr(p, "m_nCanUseVolume", 0), 0)
            if iv > 0:
                tot_vol += iv
            if ic > 0:
                can_vol += ic
        return (tot_vol, can_vol, True)
    except Exception as e:
        _log("ERR _get_pos_volumes: {0}".format(e))
        return (0, 0, False)


def _get_pos_volumes(stock_code):
    tot_vol, can_vol, _ = _get_pos_volumes_safe(stock_code)
    return (tot_vol, can_vol)


def _is_broker_account_empty_safe():
    """Fail-closed empty-account check for 14:55 TAIL_DIRECT: requires account online, 0 positions & 0 active orders."""
    if DRY_RUN:
        if SELL_CODE:
            sl_s = _G_STATE.get("sell_single") or {}
            if (not sl_s.get("sell_done")) and (not (sl_s.get("sell_active") and int(sl_s.get("sell_attempts", 0)) >= 1)):
                return (False, "DRY_SELL_PENDING:{0}".format(SELL_CODE))
        for sc in (SELL_BASKET or []):
            if sc:
                sl_b = (_G_STATE.get("sell_basket") or {}).get(sc) or {}
                if (not sl_b.get("sell_done")) and (not (sl_b.get("sell_active") and int(sl_b.get("sell_attempts", 0)) >= 1)):
                    return (False, "DRY_BASKET_SELL_PENDING:{0}".format(sc))
        return (True, "DRY_RUN_EMPTY")
    if not _is_account_online(None):
        return (False, "ACCOUNT_OFFLINE")
    try:
        pos_list = get_trade_detail_data(ACCOUNT_ID, "stock", "POSITION")
        if not isinstance(pos_list, (list, tuple)):
            return (False, "POS_QUERY_FAIL")
        for p in pos_list:
            iv = _safe_int(getattr(p, "m_nVolume", None), None)
            ic = _safe_int(getattr(p, "m_nCanUseVolume", 0), 0)
            if iv is None or iv < 0:
                return (False, "POS_DIRTY_VOL")
            if iv > 0 or ic > 0:
                return (False, "HAS_POS:{0}:{1}".format(_code6(getattr(p, "m_strInstrumentID", "")), iv))
        ord_list = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(ord_list, (list, tuple)):
            return (False, "ORD_QUERY_FAIL")
        for o in ord_list:
            st_v = _safe_int(getattr(o, "m_nOrderStatus", None), None)
            if st_v is None or st_v in _ACTIVE_OR_UNKNOWN_STATUSES:
                return (False, "HAS_ACTIVE_ORD:{0}:{1}".format(_code6(getattr(o, "m_strInstrumentID", "")), st_v))
        return (True, "EMPTY_VERIFIED")
    except Exception as e:
        _log("ERR _is_broker_account_empty_safe: {0}".format(e))
        return (False, "EXC:{0}".format(type(e).__name__))


def _is_broker_ready_for_1454_swap_safe(sell_code):
    """Fail-closed check for 14:54 FORCE_1454_SWAP: online, 0 active orders, single sellable (can_use>0) park holding == sell_code."""
    tgt_c6 = _code6(sell_code)
    if not tgt_c6:
        return (False, "EMPTY_SELL_CODE")
    if DRY_RUN:
        return (True, "DRY_RUN_1454_SWAP_OK")
    if not _is_account_online(None):
        return (False, "ACCOUNT_OFFLINE")
    try:
        pos_list = get_trade_detail_data(ACCOUNT_ID, "stock", "POSITION")
        if not isinstance(pos_list, (list, tuple)):
            return (False, "POS_QUERY_FAIL")
        matched_vol = 0
        matched_can = 0
        for p in pos_list:
            iv = _safe_int(getattr(p, "m_nVolume", None), None)
            ic = _safe_int(getattr(p, "m_nCanUseVolume", 0), 0)
            if iv is None or iv < 0 or ic < 0:
                return (False, "POS_DIRTY_VOL")
            if iv == 0 and ic == 0:
                continue
            pc6 = _code6(getattr(p, "m_strInstrumentID", ""))
            if pc6 == tgt_c6:
                matched_vol += iv
                matched_can += ic
            elif iv >= 100 or ic >= 100:
                return (False, "OTHER_POS:{0}:{1}".format(pc6, iv))
        if matched_vol < 100:
            return (False, "NO_TARGET_POS:{0}:{1}".format(tgt_c6, matched_vol))
        if matched_can <= 0:
            return (False, "T0_CAN_USE_ZERO:{0}".format(tgt_c6))
        if matched_can < (matched_vol // 100) * 100:
            return (False, "T0_PARTIAL_FROZEN:{0}:{1}/{2}".format(tgt_c6, matched_can, matched_vol))
        ord_list = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(ord_list, (list, tuple)):
            return (False, "ORD_QUERY_FAIL")
        for o in ord_list:
            st_v = _safe_int(getattr(o, "m_nOrderStatus", None), None)
            if st_v is None or st_v in _ACTIVE_OR_UNKNOWN_STATUSES:
                return (False, "HAS_ACTIVE_ORD:{0}:{1}".format(_code6(getattr(o, "m_strInstrumentID", "")), st_v))
            op_v = _safe_int(getattr(o, "m_nOpType", None), -1)
            off_v = _safe_int(getattr(o, "m_nOffsetFlag", None), -1)
            rmk_v = str(getattr(o, "m_strRemark", "") or "")
            tr_v = _safe_int(getattr(o, "m_nTradedVolume", 0), 0)
            is_buy_o = (op_v == 23) or (off_v == 48) or (BUY_TAG in rmk_v)
            if is_buy_o and (st_v in _ACTIVE_OR_FILLED_STATUSES or tr_v > 0):
                return (False, "HAS_MORNING_BUY_ORD:{0}:{1}".format(_code6(getattr(o, "m_strInstrumentID", "")), st_v))
        deal_list = get_trade_detail_data(ACCOUNT_ID, "stock", "DEAL")
        if not isinstance(deal_list, (list, tuple)):
            return (False, "DEAL_QUERY_FAIL")
        for d in deal_list:
            op_d = _safe_int(getattr(d, "m_nOpType", None), -1)
            off_d = _safe_int(getattr(d, "m_nOffsetFlag", None), -1)
            rmk_d = str(getattr(d, "m_strRemark", "") or "")
            vol_d = _safe_int(getattr(d, "m_nVolume", 0), 0)
            is_buy_d = (op_d == 23) or (off_d == 48) or (BUY_TAG in rmk_d)
            if is_buy_d and vol_d > 0:
                return (False, "HAS_MORNING_BUY_DEAL:{0}:{1}".format(_code6(getattr(d, "m_strInstrumentID", "")), vol_d))
        return (True, "SWAP_1454_VERIFIED:{0}:{1}".format(tgt_c6, matched_can))
    except Exception as e:
        _log("ERR _is_broker_ready_for_1454_swap_safe: {0}".format(e))
        return (False, "EXC:{0}".format(type(e).__name__))


def _is_account_online(ContextInfo):
    """R5-P0-1: 校验账户是否在线(ACCOUNT列表非空且命中ACCOUNT_ID; DRY_RUN=True豁免)"""
    if DRY_RUN:
        return True
    try:
        accts = get_trade_detail_data(ACCOUNT_ID, "stock", "ACCOUNT")
        if (not isinstance(accts, (list, tuple))) or len(accts) == 0:
            return False
        aid_cfg = str(ACCOUNT_ID or "").strip()
        for a in accts:
            if aid_cfg and str(getattr(a, "m_strAccountID", "") or "").strip() == aid_cfg:
                return True
        return False
    except Exception as e:
        _log("ERR _is_account_online: {0}".format(e))
        return False


def _extract_info_field(info, keys):
    if isinstance(info, dict):
        for k in keys:
            try:
                v = info.get(k)
            except Exception:
                v = None
            if v is not None and v != "":
                return v
    elif info is not None and (not isinstance(info, (str, bytes, int, float, bool))):
        for k in keys:
            try:
                v = getattr(info, k, None)
            except Exception:
                v = None
            if v is not None and v != "":
                return v
    return None


def _norm_err_code6(raw_code):
    s = str(raw_code or "").strip()
    if not s:
        return ""
    if "." in s:
        return _code6(s)
    if len(s) == 8 and s[:2].upper() in ("SH", "SZ", "BJ") and s[2:].isdigit():
        return s[2:]
    return s


def _classify_side_from_fields(remark, opt, side_str, op, off, direction):
    if (BUY_TAG in remark) or ("买" in opt) or (side_str == "BUY"):
        return False
    if (SELL_TAG in remark) or (TP_TAG in remark) or ("卖" in opt) or (side_str == "SELL"):
        return True
    if op == 23:
        return False
    if op == 24:
        return True
    if off == 48:
        return False
    if off == 49:
        return True
    return direction == 49


def _is_sell_row(row):
    remark = str(getattr(row, "m_strRemark", "") or getattr(row, "m_strOrderRemark", "") or "")
    opt = str(getattr(row, "m_strOptName", "") or "")
    return _classify_side_from_fields(
        remark,
        opt,
        "",
        _safe_int(getattr(row, "m_nOpType", None), -1),
        _safe_int(getattr(row, "m_nOffsetFlag", None), -1),
        _safe_int(getattr(row, "m_nDirection", None), -1),
    )


def _is_sell_deal_info(dealInfo):
    if dealInfo is None:
        return False
    remark = str(_extract_info_field(dealInfo, ("m_strRemark", "m_strOrderRemark", "remark", "userOrderId")) or "")
    opt = str(_extract_info_field(dealInfo, ("m_strOptName", "optName", "opt_name")) or "")
    side = str(_extract_info_field(dealInfo, ("side",)) or "").upper()
    return _classify_side_from_fields(
        remark,
        opt,
        side,
        _safe_int(_extract_info_field(dealInfo, ("m_nOpType", "opType", "op_type")), -1),
        _safe_int(_extract_info_field(dealInfo, ("m_nOffsetFlag", "offsetFlag", "m_eOffsetFlag")), -1),
        _safe_int(_extract_info_field(dealInfo, ("m_nDirection", "direction", "m_eDirection")), -1),
    )


def _row_trade_amt(row, vol, px_attr):
    ta = _safe_pos_float(getattr(row, "m_dTradeAmount", 0.0), 0.0)
    if ta > 0.0:
        return ta
    px = _safe_pos_float(getattr(row, px_attr, 0.0), 0.0)
    return float(vol) * px if px > 0.0 else 0.0


def _get_sold_progress_safe(stock_code):
    """查询当日累计卖出成交量与成交额(DEAL与已成/部成ORDER取较大值), 返回 (sold_vol, sold_amt, query_ok)"""
    c6 = _code6(stock_code)
    deal_vol = 0
    deal_amt = 0.0
    ord_vol = 0
    ord_amt = 0.0
    q_ok = False
    try:
        deals = get_trade_detail_data(ACCOUNT_ID, "stock", "DEAL")
        if isinstance(deals, (list, tuple)):
            q_ok = True
            for d in deals:
                if _code6(getattr(d, "m_strInstrumentID", "")) != c6 or (not _is_sell_row(d)):
                    continue
                v = _safe_int(getattr(d, "m_nVolume", 0), 0)
                if v > 0:
                    deal_vol += v
                    deal_amt += _row_trade_amt(d, v, "m_dPrice")
    except Exception as e:
        _log("ERR _get_sold_vol_safe DEAL: {0}".format(e))
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if isinstance(orders, (list, tuple)):
            q_ok = True
            for o in orders:
                if _code6(getattr(o, "m_strInstrumentID", "")) != c6 or (not _is_sell_row(o)):
                    continue
                st = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
                v = 0
                if st == 56:
                    v = max(_safe_int(getattr(o, "m_nVolumeTraded", 0), 0), _safe_int(getattr(o, "m_nVolumeTotalOriginal", 0), 0))
                elif st in (52, 53, 55):
                    v = _safe_int(getattr(o, "m_nVolumeTraded", 0), 0)
                if v > 0:
                    ord_vol += v
                    ord_amt += _row_trade_amt(o, v, "m_dTradedPrice")
    except Exception as e:
        _log("ERR _get_sold_vol_safe ORDER: {0}".format(e))
    return (max(deal_vol, ord_vol), max(deal_amt, ord_amt), q_ok)


def _get_sold_vol_safe(stock_code):
    """查询当日累计卖出成交量(DEAL与已成/部成ORDER取较大值), 返回 (sold_vol, query_ok)"""
    sv, _sa, q_ok = _get_sold_progress_safe(stock_code)
    return (sv, q_ok)


def _get_total_sell_amt_safe():
    tot = 0.0
    ok_any = False
    for sc in _get_all_sell_codes():
        _sv, sa, q_ok = _get_sold_progress_safe(sc)
        if q_ok:
            ok_any = True
            tot += sa
    return (tot, ok_any)


def _confirm_zero_pos(ContextInfo, slot, stock_code, context_label=""):
    """R5-P0-1: 断线重连防误锁 sell_done(需account在线且>=3次确认或DEAL覆盖peak_pos)"""
    if DRY_RUN:
        return True
    if not _is_account_online(ContextInfo):
        slot["zero_pos_streak"] = 0
        if not slot.get("offline_warned"):
            slot["offline_warned"] = True
            _log("WARN 断线/账户未在线(ACCOUNT为空或未命中{0}), 跳过 {1} 持仓归零确认!".format(
                ACCOUNT_ID, stock_code))
        return False
    slot["offline_warned"] = False
    slot["zero_pos_streak"] = int(slot.get("zero_pos_streak", 0)) + 1
    peak = int(slot.get("peak_pos", 0))
    raw_base_sold = slot.get("base_sold_vol", 0)
    deal_covered = False
    if peak > 0 and (raw_base_sold is not None):
        sold_vol, q_ok = _get_sold_vol_safe(stock_code)
        if q_ok and (sold_vol - int(raw_base_sold)) >= peak:
            deal_covered = True
    if deal_covered or slot["zero_pos_streak"] >= 3:
        slot["sell_done"] = True
        slot["sell_attempts"] = 99
        tag_desc = "DEAL成交已覆盖原持仓{0}股".format(peak) if deal_covered else "连续{0}次在线确认持仓归零".format(
            slot["zero_pos_streak"])
        _log("{0} {1} ({2}), 锁定 sell_done=True".format(
            context_label or "卖出守卫持仓归零:", stock_code, tag_desc))
        return True
    if slot["zero_pos_streak"] == 1:
        _log("WARN {0} 持仓首帧读数为0(在线第1/3次确认中, 暂不锁死sell_done防闪断): {1}".format(
            stock_code, context_label or "等待复核"))
    return False


def _order_remark(o):
    rem = str(getattr(o, "m_strRemark", "") or getattr(o, "m_strOrderRemark", "") or "")
    return rem + "|" + str(getattr(o, "m_strOptName", "") or "")


def _order_key(o, idx):
    oid = str(getattr(o, "m_strOrderSysID", "") or getattr(o, "m_strOrderID", "") or "").strip()
    if oid and oid != "0":
        return oid
    c6 = _code6(getattr(o, "m_strInstrumentID", ""))
    oref = str(getattr(o, "m_strOrderRef", "") or "")
    if oref:
        return "REF_{0}_{1}".format(c6, oref)
    ins_dt = str(getattr(o, "m_strInsertDate", "") or "")
    ins_tm = str(getattr(o, "m_strInsertTime", "") or "")
    vol_orig = str(getattr(o, "m_nVolumeTotalOriginal", "") or "")
    px = str(getattr(o, "m_dLimitPrice", "") or "")
    if ins_tm or vol_orig or px:
        return "SIG_{0}_{1}_{2}_{3}_{4}_{5}".format(c6, ins_dt, ins_tm, vol_orig, px, _order_remark(o))
    return "ROW_{0}_{1}".format(idx, c6)


def _has_order_with_statuses_safe(stock_code, tag, statuses):
    c6 = _code6(stock_code)
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (False, False)
        for o in orders:
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            if status in statuses and (tag in _order_remark(o)):
                return (True, True)
        return (False, True)
    except Exception as e:
        _log("ERR _has_order_with_statuses: {0}".format(e))
        return (False, False)


def _has_order_with_statuses(stock_code, tag, statuses):
    found, _ = _has_order_with_statuses_safe(stock_code, tag, statuses)
    return found


def _has_active_or_filled_order(stock_code, tag=STRAT_TAG):
    return _has_order_with_statuses(stock_code, tag, _ACTIVE_OR_FILLED_STATUSES)


def _has_active_order(stock_code, tag=STRAT_TAG):
    return _has_order_with_statuses(stock_code, tag, _ACTIVE_ORDER_STATUSES)


def _inspect_orders(stock_code, tag_filter, handled_oids, include_53_as_can=False):
    """查询某标的+tag下未处理过的委托状态: 返回 (active_or_filled_cnt, rej57_keys, can54_keys)"""
    c6 = _code6(stock_code)
    active_cnt = 0
    rej_keys = []
    can_keys = []
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (0, [], [])
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if tag_filter and (tag_filter not in _order_remark(o)):
                continue
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            okey = _order_key(o, idx)
            if okey in handled_oids:
                continue
            if status == 53 and include_53_as_can:
                can_keys.append(okey)
            elif status in _ACTIVE_OR_FILLED_STATUSES:
                active_cnt += 1
            elif status == 57:
                rej_keys.append(okey)
            elif status == 54:
                can_keys.append(okey)
    except Exception as e:
        _log("ERR _inspect_orders: {0}".format(e))
    return (active_cnt, rej_keys, can_keys)


def _snapshot_terminal_oids(stock_code, handled_oids):
    """启动时快照已终结的历史 53/54/57 委托号, 避免重启后误把旧废单当新废单重发"""
    c6 = _code6(stock_code)
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if _safe_int(getattr(o, "m_nOrderStatus", -1), -1) in (53, 54, 57):
                handled_oids[_order_key(o, idx)] = True
    except Exception:
        pass


def _cancel_orders(ContextInfo, stock_code, tag_filter=None, exclude_tag=None, record_oids=None):
    """撤掉指定股票的可撤委托(48/49/50/55); 14:57-15:00 收盘集合竞价硬禁撤单"""
    hhmmss = _hhmmss_int()
    if 145700 <= hhmmss <= 150030:
        return 0
    c6 = _code6(stock_code)
    cnt = 0
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return 0
        for idx, o in enumerate(orders):
            inst = _code6(getattr(o, "m_strInstrumentID", ""))
            remark = _order_remark(o)
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            oid = str(getattr(o, "m_strOrderSysID", "") or "").strip()
            if inst != c6 or status not in _CANCELABLE_STATUSES:
                continue
            if tag_filter and (tag_filter not in remark):
                continue
            if exclude_tag and (exclude_tag in remark):
                continue
            if (not oid) or oid == "0":
                _log("WARN 委托尚未获得柜台合同号(m_strOrderSysID为空, status={0}), 等待回报后再撤: {1} remark={2}".format(
                    status, stock_code, remark))
                continue
            okey = _order_key(o, idx)
            if DRY_RUN:
                _log("[DRY_RUN演练撤单] {0} oid={1} remark={2}".format(stock_code, oid, remark))
                if isinstance(record_oids, dict):
                    record_oids[okey] = True
                cnt += 1
            else:
                try:
                    cres = cancel(oid, ACCOUNT_ID, "stock", ContextInfo)
                    if cres is False:
                        _log("WARN cancel返回False(未发撤单或不可撤): {0} oid={1} remark={2}".format(
                            stock_code, oid, remark))
                    else:
                        _log("[LIVE已发撤单] {0} oid={1} remark={2}".format(stock_code, oid, remark))
                        if isinstance(record_oids, dict):
                            record_oids[okey] = True
                        cnt += 1
                except Exception as ce:
                    _log("ERR cancel {0} oid={1}: {2}".format(stock_code, oid, ce))
    except Exception as e:
        _log("ERR _cancel_orders: {0}".format(e))
    return cnt


def _send_order(ContextInfo, is_buy, stock_code, limit_px, shares, reason, tag=STRAT_TAG):
    op_type = 23 if is_buy else 24
    side = "BUY" if is_buy else "SELL"
    px = _round2(limit_px)
    if is_buy:
        if _is_star_market(stock_code):
            if shares < 200:
                _log("SKIP BUY {0}: 科创板股数={1}<200 ({2})".format(stock_code, shares, reason))
                return False
        elif shares < 100 or (shares % 100 != 0):
            _log("SKIP BUY {0}: 股数={1} 不符100股整数倍 ({2})".format(stock_code, shares, reason))
            return False
    if shares <= 0 or px <= 0.0:
        _log("SKIP {0} {1}: 股数={2} 限价={3:.2f} 无效 ({4})".format(side, stock_code, shares, px, reason))
        return False
    if DRY_RUN:
        _log("[DRY_RUN演练-未发真单] {0} {1} 股数={2} 限价={3:.2f} 原因={4}".format(
            side, stock_code, shares, px, reason))
        return True
    c6_so = _code6(stock_code)
    try:
        ord_chk = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
    except Exception as e_dup:
        _log("ERR [防双实例重单拦截] 下单前查询委托异常, 拒发防重单: {0} {1}".format(stock_code, e_dup))
        return False
    if not isinstance(ord_chk, (list, tuple)):
        _log("WARN [防双实例重单拦截] 下单前委托查询返回空/非列表(瞬断保护), 暂缓发单: {0}".format(stock_code))
        return False
    match_tag = BUY_TAG if is_buy else (TP_TAG if tag == TP_TAG else SELL_TAG)
    for o_dup in ord_chk:
        if _code6(getattr(o_dup, "m_strInstrumentID", "")) != c6_so:
            continue
        st_dup = _safe_int(getattr(o_dup, "m_nOrderStatus", -1), -1)
        if st_dup in _ACTIVE_OR_UNKNOWN_STATUSES and (match_tag in _order_remark(o_dup)):
            oid_dup = str(getattr(o_dup, "m_strOrderSysID", "") or getattr(o_dup, "m_strOrderID", "") or "")
            _log("!!!!!! [防双实例重单拦截] 账户 {0} 对 {1} 已有同向在途单(tag={2}, oid={3}, status={4}), 疑似双实例运行! 强制拒发!".format(
                ACCOUNT_ID, stock_code, match_tag, oid_dup, st_dup))
            return False
    if is_buy and BUY_FIXED_SHARES > 0 and tag in (BUY_TAG, BUY_CHASE_TAG) and (BUY_MODE != "BASKET"):
        tot_b_now, _, pos_b_ok = _get_pos_volumes_safe(stock_code)
        if pos_b_ok and tot_b_now >= int(BUY_FIXED_SHARES):
            _log("[防双实例重单拦截] {0} 持仓({1}股)已达 BUY_FIXED_SHARES={2}, 拒发重复买单!".format(
                stock_code, tot_b_now, BUY_FIXED_SHARES))
            return False
    _G_STATE["inflight_order"] = {
        "code6": _code6(stock_code),
        "is_buy": bool(is_buy),
        "tag": tag,
        "errored": False,
    }
    try:
        passorder(op_type, 1101, ACCOUNT_ID, stock_code, 11, px, shares, tag, 2, tag, ContextInfo)
        infl = _G_STATE.get("inflight_order")
        if isinstance(infl, dict) and infl.get("errored"):
            _log("[LIVE柜台同步预检拒单拦截] {0} {1} 股数={2} 限价={3:.2f} tag={4}".format(
                side, stock_code, shares, px, tag))
            return False
        _log("[LIVE已发实盘委托] {0} {1} 股数={2} 限价={3:.2f} tag={4} 原因={5}".format(
            side, stock_code, shares, px, tag, reason))
        if (BUY_MODE not in ("NONE", "TAIL_DIRECT") or SELL_1455_MODE == "FORCE_1454_SWAP") and (bool(SELL_CODE) or bool(SELL_BASKET)):
            side_cn = "买单发出" if is_buy else "卖单发出"
            _log("[SWAP_MS] {0}@{1} {2} 股数={3} 限价={4:.2f} tag={5}".format(
                side_cn, _now_ms_str(), stock_code, shares, px, tag))
            _append_swap_ms_log({
                "event": "buy_order_sent" if is_buy else "sell_order_sent",
                "code": stock_code,
                "order_id": tag,
                "traded_vol": shares,
                "traded_px": px,
                "available": _safe_nonneg_float(_G_STATE.get("last_avail_cash"), 0.0),
                "delta_ms": _swap_delta_ms(_G_STATE),
                "dry_run": DRY_RUN,
            })
        return True
    except Exception as e:
        _log("ERR passorder {0} {1}: {2}".format(side, stock_code, e))
        return False
    finally:
        _G_STATE["inflight_order"] = None


def _on_quote_noop(*args, **kwargs):
    """大 QMT subscribe_quote 必填空回调, 防底层 C++ 推送调用 None 报 TypeError"""
    pass


def _call_subscribe_whole_quote(ContextInfo, subs):
    whole_fn = getattr(ContextInfo, "subscribe_whole_quote", None)
    if callable(whole_fn):
        try:
            whole_fn(subs, callback=_on_quote_noop)
        except TypeError:
            try:
                whole_fn(subs, _on_quote_noop)
            except Exception as e2:
                _log("WARN subscribe_whole_quote: {0}".format(e2))
        except Exception as e:
            _log("WARN subscribe_whole_quote: {0}".format(e))


def _subscribe_realtime_quotes(ContextInfo, subs):
    """R5-P1-1+真机实测修补: 主动调用 subscribe_quote 并传 callback=_on_quote_noop 防 NoneType 报错"""
    if not subs:
        return
    sub_fn = getattr(ContextInfo, "subscribe_quote", None)
    if callable(sub_fn):
        ok_any = False
        for c in subs:
            try:
                sub_fn(c, period="tick", callback=_on_quote_noop)
                ok_any = True
            except TypeError:
                try:
                    sub_fn(c, "tick", "", 0, _on_quote_noop)
                    ok_any = True
                except TypeError:
                    try:
                        sub_fn(c, "tick", "", _on_quote_noop)
                        ok_any = True
                    except Exception as e3:
                        _log("WARN subscribe_quote({0}): {1}".format(c, e3))
                except Exception as e2:
                    _log("WARN subscribe_quote({0}): {1}".format(c, e2))
            except Exception as e:
                _log("WARN subscribe_quote({0}): {1}".format(c, e))
        if not ok_any:
            _call_subscribe_whole_quote(ContextInfo, subs)
    else:
        _call_subscribe_whole_quote(ContextInfo, subs)
    try:
        ContextInfo.set_universe(subs)
    except Exception:
        pass

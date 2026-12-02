#encoding:gbk
"""
V23.0 短线策略 中金财富大 QMT 内置 Python 半自动执行器 (v2.3 生产级终极纯净版)
=============================================================================
已完整覆盖 V23.0 全部八策略(一进二/二进三/三进四/四进五/超跌/20cm/高标/反攻) + 独立五板:
  [买入全覆盖]
    1. OPEN_DIRECT 直买: 默认 BUY_OPEN_PRE_BURY=True 于 09:26 按黄金甜点 +1.5%(低价股+0.06) 预埋排队,
       09:30 自带双保险闭环(A: 砸跌撞笼子57废单次秒重发; B: 火箭冲超+1.5%仍在容忍区内 09:30:03 自动撤追一次);
       设为 False 则退回 09:30:00 按实时 ask1 + 2% 笼子下单
    2. BREAKOUT 盘中突破: 2% 笼子顶格穿价(兼顾低价股 max(ask1*1.02, ask1+0.10)), 超时自动撤单
       (BUY_CANCEL_HHMM=0 时按策略自动推导: s_1to2/s_high=1130, s_3to4=1030)
    3. BASKET 多股篮子(V23.0 第8策略反攻): 等权 1/N 并行独立状态机买入, 遇旧仓冲突 09:25 一键全清让路
    4. 科创板 688/689 >=200 股校验 + 手续费缓冲 + 小额试单 BUY_MAX_CASH / BUY_FIXED_SHARES
  [卖出全矩阵]
    5. 09:25 早盘低开斩仓 & 极高开非一字止盈 (未填 SELL_ZT_PX 时自动由昨收精准推导涨停价保护一字板)
    6. 盘前预挂止盈(SELL_PRE_LIMIT_TP_PX): 若高开越过止盈线且未封死涨停, 立即按笼子底格兑现(零漏单)
    7. 一进二 10:30:00-10:30:20 单次 VWAP 快照判定(同步记录 zt_at_1030) + 14:30 炸板抢跑严格校验
    8. 14:55 先撤 TP_TAG 再清仓: 首单不被 14:56:50 卡死, 未解冻继续补撤 TP_TAG, 补齐演练日志
    9. 14:55-14:56:35 持续盯盘真阳免死(细分高标纯真阳/连板真阳/一进二3板+)与超跌-1.5%, 14:56:40才锁定留仓
   10. 卖单 57 废单次秒立刻重发 + 12秒防跳水追卖 + 封死跌停 DtDefer 顺延 + P2.4 无缝换仓资金到账确认
  [环境铁锁]
    - 严格兼容 Python 3.6.8 与 GBK 编码; 零磁盘 IO; 零外网请求; DRY_RUN 默认 True; 日期锁 + 柜台防重单
"""
from datetime import datetime
import math

# ==================== 每日 09:26 只需粘贴操作卡给出的参数区 ====================
DRY_RUN = True                    # 安全铁锁: True=演练只打日志, False=发实盘委托
ACCOUNT_ID = "18890995"           # 中金财富普通股票资金账号 (勿填客户号 23270291)
TRADE_DATE = "2026-12-02"         # 当日交易日锁 (必须等于今天 YYYY-MM-DD, 否则拒单)

# --- [模块 A] 买入任务 (不买则 BUY_MODE = "NONE") ---
BUY_MODE = "NONE"                 # "NONE" | "OPEN_DIRECT"(直买) | "BREAKOUT"(盘中突破) | "BASKET"(反攻篮子)
BUY_STRATEGY = "s_2to3"           # s_1to2|s_2to3|s_3to4|s_4to5|s_high|s_pry|s_20cm|s_5ban|s_fangong
BUY_CODE = ""                     # 单票代码加后缀, 如 "002651.SZ" / "688592.SH"
BUY_TRIGGER_PX = 0.0              # 突破触发价 (BREAKOUT 专用, 现价>=此价瞬间笼子顶格扫入)
BUY_LIMIT_PX = 0.0                # 买单涨停上限价 (直买/突破均填今日涨停价)
BUY_OPEN_REF_PX = 0.0             # 开盘参考价 (09:25正式开盘价; OPEN_DIRECT必填, <=0硬拦截防盲扫涨停)
BUY_OPEN_MAX_CHASE_PCT = 3.5      # 直买最高容忍溢价% (09:30后有效; 5年实证+3.5%最优)
BUY_OPEN_PRE_BURY = True          # True(默认)=09:26黄金+1.5%(+0.06)预埋+09:30双保险A/B; False=09:30实时ask1
BUY_CANCEL_HHMM = 0               # 超时撤单时间 (0=按BUY_STRATEGY自动推导: s_1to2/s_high=1130, s_3to4=1030)
BUY_CASH_RATIO = 0.995            # 单仓资金使用比例 (自动预留手续费缓冲)
BUY_MIN_CASH = 20000.0            # 最低资金门槛(元): 防旧股未回笼前拿零头乱买
BUY_MAX_CASH = 0.0                # 小额试单上限(元): 0=不限按BUY_CASH_RATIO全仓, >0=单笔/总预算上限如5000.0
BUY_FIXED_SHARES = 0              # 强制指定买入股数: 0=按资金算, >0=买指定股数(校验科创板>=200与主板100整数倍)
BUY_BASKET = []                   # 第8策略反攻Top3篮子, 如 ["300085.SZ", "300461.SZ", "688502.SH"]
BUY_BASKET_REF = {}               # 反攻各股参数: {"300085.SZ": {"open": 25.0, "zt": 30.0}, ...}
BUY_BASKET_MAX_CHASE_PCT = 0.5    # 反攻篮子最大容忍追价% (默认+0.5%, 即 min(涨停, open*1.005))

# --- [模块 B] 持仓卖出守卫 (无持仓则 SELL_CODE = "" 且 SELL_BASKET = []) ---
SELL_CODE = ""                    # 单票在持代码加后缀, 如 "600722.SH"
SELL_STRATEGY = "s_2to3"          # s_1to2|s_2to3|s_3to4|s_4to5|s_high|s_pry|s_20cm|s_5ban|s_fangong
SELL_PRE_CLOSE = 0.0              # 昨日收盘价
SELL_ZT_PX = 0.0                  # 今日涨停价 (0且昨收>0时自动按板块10%/20%精准四舍五入推导, 保护一字板)
SELL_0925_CUT_BELOW = 0.0         # 早盘低开破位斩仓线: open<=此价早盘清仓 (0=关, 9999=开盘必清)
SELL_0925_TP_ABOVE = 0.0          # 早盘极高开止盈线: open>=此价且非一字早盘直接止盈 (0=关)
SELL_PRE_LIMIT_TP_PX = 0.0        # 盘前预挂固定限价止盈价 (高开越过此线且未封板立即按笼子底格兑现)
SELL_1030_VWAP_CUT = False        # 一进二专属: 10:30:00-10:30:20单次快照, 未封板且last<VWAP弱斩
SELL_1430_ZHA_BAN_RUN = False     # 一进二专属: 10:30封死涨停, 14:30后炸板抢跑
SELL_1430_REQUIRE_1030_ZT = True  # True=严格校验10:30已封死; False=晚于10:30启动时按high>=zt兼容判定
SELL_GUARD_START_HHMM = 1345      # 护利监控生效时间 (1345; 填0关闭护利监控)
SELL_GUARD_ACTIVATE_PCT = 8.5     # 护利激活线: 日内最高涨幅>=+8.5%
SELL_GUARD_FLOOR_PCT = 6.5        # 护利回落线: 二进三/四进五=6.5, 三进四高风=7.0/低风=5.0
SELL_1455_MODE = "CLOSE_NOT_ZT"   # "NONE" | "CLOSE_NOT_ZT" | "KEEP_TRUE_YANG" | "DROP_1_5"
SELL_1455_YANG_MIN_PCT = 0.0      # KEEP_TRUE_YANG 最小涨幅要求 (二进三/三进四/四进五=0.0; 一进二3板=2.0)
SELL_1455_YANG_SUBMODE = "AUTO"   # "AUTO" | "PURE_YANG"(高标last>open) | "BOARD_YANG" | "PCT_ONLY"
SELL_BASKET = []                  # 第8策略反攻卖出篮子, 如 ["300085.SZ", "300461.SZ", "688502.SH"]
SELL_BASKET_MODE = "OPEN_CLEAR"   # "OPEN_CLEAR"(冲突09:25一键全清让路) | "CLOSE_CLEAR"(第5天14:55尾盘全清)
SELL_BASKET_REF = {}              # 可选各股昨收/涨停价: {"300085.SZ": {"pre_close": 25.0, "zt": 30.0}, ...}
# =================================================================================

STRAT_TAG = "V23_SEMI_AUTO"
BUY_TAG = "V23_SEMI_AUTO_B"
SELL_TAG = "V23_SEMI_AUTO_S"
TP_TAG = "V23_PRE_TP"

_CANCELABLE_STATUSES = (48, 49, 50, 55)
_ACTIVE_ORDER_STATUSES = (48, 49, 50, 51, 52, 55)
_ACTIVE_OR_UNKNOWN_STATUSES = (48, 49, 50, 51, 52, 55, 255)
_CLOSING_HOLD_STATUSES = (50, 55)
_CLOSING_TRANSIT_STATUSES = (48, 49, 51, 52, 255)
_ACTIVE_OR_FILLED_STATUSES = (48, 49, 50, 51, 52, 53, 55, 56, 255)

_VALID_BUY_MODES = ("NONE", "OPEN_DIRECT", "BREAKOUT", "BASKET")
_VALID_STRATEGIES = (
    "s_1to2", "s_2to3", "s_3to4", "s_4to5",
    "s_high", "s_pry", "s_20cm", "s_20cm_deepopen", "s_5ban", "s_fangong",
)
_VALID_1455_MODES = ("NONE", "CLOSE_NOT_ZT", "KEEP_TRUE_YANG", "DROP_1_5")
_VALID_YANG_SUBMODES = ("AUTO", "PURE_YANG", "BOARD_YANG", "PCT_ONLY")
_VALID_SELL_BASKET_MODES = ("OPEN_CLEAR", "CLOSE_CLEAR")


def _new_buy_slot():
    return {
        "sent": False,
        "sent_ts": 0,
        "retry_cnt": 0,
        "send_err_cnt": 0,
        "last_err_ts": 0,
        "canceled": False,
        "done": False,
        "handled_oids": {},
        "ref_warned": False,
        "skip_warned": False,
        "pre_bury_logged": False,
        "retry_exhausted": False,
        "committed_cash": 0.0,
        "pre_buried": False,
        "pre_bury_px": 0.0,
        "pre_bury_shares": 0,
        "pre_bury_budget": 0.0,
        "open_ref_px": 0.0,
        "max_chase_pct": 0.0,
        "limit_px": 0.0,
        "chase_used": False,
        "chase_pending": False,
        "chase_mode": False,
        "chase_ts": 0,
        "chase_cancel_retry": 0,
        "chase_thaw_ts": 0,
        "chase_rem_budget": 0.0,
        "chase_rem_fixed": 0,
        "filled_amt_acc": 0.0,
        "pre_chase_filled": 0,
        "order_error_pending": False,
        "order_error_ts": 0,
        "retry_thaw_need": 0.0,
        "retry_thaw_ts": 0,
        "pre_filled_amt": 0.0,
    }


def _new_sell_slot():
    return {
        "pre_tp_sent": False,
        "pre_tp_sent_ts": 0,
        "pre_tp_retry_cnt": 0,
        "pre_tp_canceled": False,
        "pre_tp_zt_warned": False,
        "pre_tp_error_pending": False,
        "pre_tp_error_ts": 0,
        "pre_tp_send_err_cnt": 0,
        "pre_tp_last_err_ts": 0,
        "sell_active": False,
        "sell_done": False,
        "sell_reason": "",
        "sell_attempts": 0,
        "sell_reject_cnt": 0,
        "sell_send_err_cnt": 0,
        "sell_last_ts": 0,
        "sell_last_send_failed": False,
        "sell_error_pending": False,
        "sell_error_ts": 0,
        "thaw_miss_cnt": 0,
        "guard_armed": False,
        "vwap_checked_1030": False,
        "zt_at_1030": False,
        "tail_watching_logged": False,
        "saw_pos": False,
        "peak_pos": 0,
        "base_sold_vol": 0,
        "zero_pos_streak": 0,
        "offline_warned": False,
        "intraday_high": 0.0,
        "pre_tp_t1_warned": False,
        "guard_ignored_logged": False,
        "closing_nocancel_logged": False,
        "closing_auction_tried": False,
        "handled_oids": {},
    }


def _new_global_state():
    return {
        "date": "",
        "start_hhmmss": 0,
        "config_blocked": False,
        "config_errors": [],
        "date_warned": False,
        "idle_window_logged": False,
        "acct_mismatch_warned": False,
        "wait_cash_logged": False,
        "wait_swap_logged": False,
        "swap_cash_wait_logged": False,
        "swap_offline_warned": False,
        "init_avail_cash": 0.0,
        "swap_saw_old_pos": False,
        "swap_old_est_proceeds": 0.0,
        "swap_cleared_ts": 0,
        "swap_zero_streak": 0,
        "swap_peak_pos": {},
        "swap_base_sold_vol": {},
        "stale_tick_warned": {},
        "last_clock_drift_chk_ts": 0.0,
        "inflight_order": None,
        "basket_total_budget": 0.0,
        "basket_ref_avail": 0.0,
        "buy_single": _new_buy_slot(),
        "buy_basket": {},
        "sell_single": _new_sell_slot(),
        "sell_basket": {},
    }


_G_STATE = _new_global_state()
_CTX_STATES = {}


def _bind_ctx_state(ContextInfo, st):
    if ContextInfo is not None:
        _CTX_STATES[id(ContextInfo)] = st


def _get_ctx_state(ContextInfo):
    if ContextInfo is not None:
        st = _CTX_STATES.get(id(ContextInfo))
        if st is not None:
            return st
    return _G_STATE


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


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


def _log(msg):
    print("[{0}][{1}] {2}".format(_now_str(), STRAT_TAG, msg))


def _safe_float(val, default=0.0):
    if val is None or isinstance(val, bool):
        return default
    try:
        v = float(val)
    except Exception:
        return default
    if not math.isfinite(v):
        return default
    return v


def _safe_pos_float(val, default=0.0):
    v = _safe_float(val, None)
    if v is None or v <= 0.0:
        return default
    return v


def _safe_nonneg_float(val, default=0.0):
    v = _safe_float(val, None)
    if v is None or v < 0.0:
        return default
    return v


def _safe_int(val, default=0):
    if val is None or isinstance(val, bool):
        return default
    try:
        if isinstance(val, int):
            return int(val)
        fv = float(val)
        if not math.isfinite(fv):
            return default
        return int(fv)
    except Exception:
        return default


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
        if 1e12 <= val < 1e13:
            try:
                ts_sec = val / 1000.0
                dt = dt_cls.fromtimestamp(ts_sec)
                return (dt.strftime("%Y-%m-%d"), ts_sec)
            except Exception:
                return (None, None)
        if 1e9 <= val < 1e11:
            try:
                dt = dt_cls.fromtimestamp(val)
                return (dt.strftime("%Y-%m-%d"), val)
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
            fval = float(s)
            if 1e12 <= fval < 1e13:
                ts_sec = fval / 1000.0
                dt = dt_cls.fromtimestamp(ts_sec)
                return (dt.strftime("%Y-%m-%d"), ts_sec)
            if 1e9 <= fval < 1e11:
                dt = dt_cls.fromtimestamp(fval)
                return (dt.strftime("%Y-%m-%d"), fval)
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
    """R5-P1-3+R6: 仅在连续竞价盘中时段每60秒核对本地时钟偏差(>2.0秒告警, 避开09:25/午休静默误报)"""
    hhmmss = _hhmmss_int()
    if not ((93000 <= hhmmss <= 113000) or (130005 <= hhmmss <= 145958)):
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
    drift = abs(float(tick_ts) - float(local_ts))
    if drift > 2.0:
        _log("[CLOCK DRIFT WARNING] 本地时钟与当日行情时间戳偏差={0:.2f}秒(>2.0秒), 请核查Windows NTP校时防撞09:30/14:57!".format(
            drift))


def _round2(val):
    """标准四舍五入到分, 彻底消除银行家舍入(.xx5)造成的 1 分钱废单误差, 并过滤 NaN/Inf"""
    v = _safe_float(val, None)
    if v is None:
        return 0.0
    if v >= 0.0:
        return math.floor(v * 100.0 + 0.5 + 1e-9) / 100.0
    return -math.floor((-v) * 100.0 + 0.5 + 1e-9) / 100.0


def _code6(stock_code):
    return str(stock_code or "").split(".")[0]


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
    raw = max(b * 1.018, b + 0.08)
    px = _round2(raw)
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
    raw = min(b * 0.982, b - 0.08)
    px = _round2(raw)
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
    """封死跌停判定: 强制核验 last_px > 0 与 ask1 > 0 防缺口快照误判"""
    df = _safe_pos_float(dt_floor, 0.0)
    if (not isinstance(tick, dict)) or df <= 0.0:
        return False
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    ask1 = _first_pos(tick.get("askPrice"), 0.0)
    bid1_vol = _first_vol(tick.get("bidVol"), 1.0)
    return (
        (last_px > 0.0)
        and (last_px <= df + 0.005)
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
    """
    计算合法买入股数, 返回 (shares, reason):
      - 科创板 688/689 严格 >=200 股, 仅够 200..299 股时买 200 股, 不足 200 股拒单
      - 主板/创业板严格 >=100 股且 100 股整数倍
      - 预留手续费缓冲防余额擦边废单
      - 支持 BUY_MAX_CASH 与 BUY_FIXED_SHARES
    """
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
        else:
            if req < 100 or (req % 100 != 0):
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
        shares = int(raw_shares // 100) * 100
        if shares < 200:
            shares = 200
        return (shares, "OK")

    shares = int(raw_shares // 100) * 100
    if shares < 100:
        return (0, "{0} 预算{1:.2f}按{2:.2f}不足1手(100股)".format(stock_code, budget, lim_px))
    return (shares, "OK")


def _calc_order_commit_cash(shares, limit_px):
    gross = float(max(0, _safe_int(shares, 0))) * _round2(limit_px)
    return gross + max(10.0, gross * 0.003)


def _get_avail_cash():
    try:
        accts = get_trade_detail_data(ACCOUNT_ID, "stock", "ACCOUNT")
        if isinstance(accts, (list, tuple)) and len(accts) > 0:
            aid_cfg = str(ACCOUNT_ID or "").strip()
            for a in accts:
                aid = str(getattr(a, "m_strAccountID", "") or "").strip()
                if (not aid) or (aid == aid_cfg):
                    return _safe_nonneg_float(getattr(a, "m_dAvailable", 0.0), 0.0)
            if len(accts) == 1:
                return _safe_nonneg_float(getattr(accts[0], "m_dAvailable", 0.0), 0.0)
            if not _G_STATE.get("acct_mismatch_warned"):
                _G_STATE["acct_mismatch_warned"] = True
                _log("WARN 柜台返回多账号但未匹配到 ACCOUNT_ID={0}, 可用资金按0保护".format(aid_cfg))
    except Exception as e:
        _log("ERR _get_avail_cash: {0}".format(e))
    return 0.0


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
            aid = str(getattr(a, "m_strAccountID", "") or "").strip()
            if aid_cfg and aid == aid_cfg:
                return True
        return False
    except Exception as e:
        _log("ERR _is_account_online: {0}".format(e))
        return False


def _is_sell_row(row):
    remark = str(getattr(row, "m_strRemark", "") or getattr(row, "m_strOrderRemark", "") or "")
    opt = str(getattr(row, "m_strOptName", "") or "")
    if (BUY_TAG in remark) or ("买" in opt):
        return False
    if (SELL_TAG in remark) or (TP_TAG in remark) or ("卖" in opt):
        return True
    op = _safe_int(getattr(row, "m_nOpType", None), -1)
    if op == 23:
        return False
    if op == 24:
        return True
    off = _safe_int(getattr(row, "m_nOffsetFlag", None), -1)
    if off == 48:
        return False
    if off == 49:
        return True
    d = _safe_int(getattr(row, "m_nDirection", None), -1)
    return d == 49


def _get_sold_vol_safe(stock_code):
    """查询当日累计卖出成交量(DEAL与已成/部成ORDER取较大值), 返回 (sold_vol, query_ok)"""
    c6 = _code6(stock_code)
    deal_vol = 0
    ord_vol = 0
    q_ok = False
    try:
        deals = get_trade_detail_data(ACCOUNT_ID, "stock", "DEAL")
        if isinstance(deals, (list, tuple)):
            q_ok = True
            for d in deals:
                if _code6(getattr(d, "m_strInstrumentID", "")) != c6:
                    continue
                if not _is_sell_row(d):
                    continue
                v = _safe_int(getattr(d, "m_nVolume", 0), 0)
                if v > 0:
                    deal_vol += v
    except Exception as e:
        _log("ERR _get_sold_vol_safe DEAL: {0}".format(e))
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if isinstance(orders, (list, tuple)):
            q_ok = True
            for o in orders:
                if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                    continue
                if not _is_sell_row(o):
                    continue
                st = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
                if st == 56:
                    vt = _safe_int(getattr(o, "m_nVolumeTraded", 0), 0)
                    vo = _safe_int(getattr(o, "m_nVolumeTotalOriginal", 0), 0)
                    v = max(vt, vo)
                    if v > 0:
                        ord_vol += v
                elif st in (52, 53, 55):
                    vt = _safe_int(getattr(o, "m_nVolumeTraded", 0), 0)
                    if vt > 0:
                        ord_vol += vt
    except Exception as e:
        _log("ERR _get_sold_vol_safe ORDER: {0}".format(e))
    return (max(deal_vol, ord_vol), q_ok)


def _confirm_zero_pos(ContextInfo, slot, stock_code, context_label=""):
    """
    R5-P0-1: 断线重连防误锁 sell_done:
      1) 必须 account_online == True (ACCOUNT 非空且命中 ACCOUNT_ID)
      2) 必须连续 >= 3 次在线秒拍确认 tot==0, 或当日新增卖出成交已覆盖原持仓 peak_pos
    """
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
    oid = str(getattr(o, "m_strOrderSysID", "") or getattr(o, "m_strOrderID", "") or "")
    if oid:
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
            if status not in statuses:
                continue
            if tag in _order_remark(o):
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


def _inspect_buy_filled_progress(stock_code, tag_filter, fallback_px=0.0):
    """查询买单累计已成交股数/金额及全部终结oid, 返回 (ok, filled_shares, filled_amt, terminal_keys)"""
    c6 = _code6(stock_code)
    filled_shares = 0
    filled_amt = 0.0
    term_keys = []
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (False, 0, 0.0, [])
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if tag_filter and (tag_filter not in _order_remark(o)):
                continue
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            if status in (53, 54, 56, 57):
                term_keys.append(_order_key(o, idx))
            if status in (52, 53, 55, 56):
                vt = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
                if vt > 0:
                    filled_shares += vt
                    ta = _safe_pos_float(getattr(o, "m_dTradeAmount", 0.0), 0.0)
                    if ta > 0.0:
                        filled_amt += ta
                    else:
                        tp = (
                            _safe_pos_float(getattr(o, "m_dTradedPrice", 0.0), 0.0)
                            or _safe_pos_float(getattr(o, "m_dLimitPrice", 0.0), 0.0)
                            or _safe_pos_float(fallback_px, 0.0)
                        )
                        filled_amt += float(vt) * tp
        return (True, filled_shares, filled_amt, term_keys)
    except Exception as e:
        _log("ERR _inspect_buy_filled_progress: {0}".format(e))
        return (False, 0, 0.0, [])


def _inspect_live_buy_commit_cash(stock_code, tag_filter):
    """查询柜台现有在途未终结买单的预计占用资金(用于重启接管时对齐 basket_ref_avail)"""
    c6 = _code6(stock_code)
    tot_cash = 0.0
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return 0.0
        for o in orders:
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if tag_filter and (tag_filter not in _order_remark(o)):
                continue
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            if status not in _ACTIVE_OR_UNKNOWN_STATUSES:
                continue
            orig = max(0, _safe_int(getattr(o, "m_nVolumeTotalOriginal", 0), 0))
            traded = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
            rem = max(0, orig - traded)
            lpx = _safe_pos_float(getattr(o, "m_dLimitPrice", 0.0), 0.0)
            if rem > 0 and lpx > 0.0:
                tot_cash += _calc_order_commit_cash(rem, lpx)
    except Exception:
        return 0.0
    return tot_cash


def _snapshot_terminal_oids(stock_code, handled_oids):
    """启动时快照已终结的历史 54/57 委托号, 避免重启后误把旧废单当新废单重发"""
    c6 = _code6(stock_code)
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            if status in (53, 54, 57):
                handled_oids[_order_key(o, idx)] = True
    except Exception:
        pass


def _cancel_orders(ContextInfo, stock_code, tag_filter=None, exclude_tag=None):
    """撤掉指定股票的可撤委托(含 48/49/50/55, 排除待撤51/52与未知255); 14:57-15:00 收盘集合竞价硬禁撤单"""
    hhmmss = _hhmmss_int()
    if 145700 <= hhmmss <= 150030:
        return 0
    c6 = _code6(stock_code)
    cnt = 0
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return 0
        for o in orders:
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
            if not oid:
                _log("WARN 委托尚未获得柜台合同号(m_strOrderSysID为空, status={0}), 等待回报后再撤: {1} remark={2}".format(
                    status, stock_code, remark))
                continue
            if DRY_RUN:
                _log("[DRY_RUN演练撤单] {0} oid={1} remark={2}".format(stock_code, oid, remark))
                cnt += 1
            else:
                try:
                    cres = cancel(oid, ACCOUNT_ID, "stock", ContextInfo)
                    if cres is False:
                        _log("WARN cancel返回False(未发撤单或不可撤): {0} oid={1} remark={2}".format(
                            stock_code, oid, remark))
                    else:
                        _log("[LIVE已发撤单] {0} oid={1} remark={2}".format(stock_code, oid, remark))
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
        else:
            if shares < 100 or (shares % 100 != 0):
                _log("SKIP BUY {0}: 股数={1} 不符100股整数倍 ({2})".format(stock_code, shares, reason))
                return False
    if shares <= 0 or px <= 0.0:
        _log("SKIP {0} {1}: 股数={2} 限价={3:.2f} 无效 ({4})".format(side, stock_code, shares, px, reason))
        return False
    if DRY_RUN:
        _log("[DRY_RUN演练-未发真单] {0} {1} 股数={2} 限价={3:.2f} 原因={4}".format(
            side, stock_code, shares, px, reason))
        return True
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
        return True
    except Exception as e:
        _log("ERR passorder {0} {1}: {2}".format(side, stock_code, e))
        return False
    finally:
        _G_STATE["inflight_order"] = None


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


def orderError_callback(ContextInfo, passorderInfo, msg=""):
    """
    R5-P1-2+R6: 接管大 QMT 柜台本地/网关同步预检废单(不进 ORDER 列表):
      - 100% 异常安全访问 passorderInfo (兼容对象/dict/str/None 与 SH600000/SZ000001 格式)
      - 同步回调标记 inflight_order['errored']=True 阻止误置 sent=True
      - 异步回调仅匹配真正在途未终结槽位并在 2 秒退避上限内受控恢复, 绝不误伤或交叉污染
    """
    global _G_STATE
    try:
        st = _get_ctx_state(ContextInfo)
        _G_STATE = st

        raw_code = _extract_info_field(passorderInfo, ("orderCode", "stockCode", "code", "m_strInstrumentID"))
        raw_op = _extract_info_field(passorderInfo, ("opType", "op_type", "m_nOpType"))
        raw_tag = _extract_info_field(passorderInfo, ("userOrderId", "strategyName", "m_strRemark", "m_strOrderRemark", "tag"))
        try:
            msg_str = str(msg or "")
        except Exception:
            msg_str = ""
        try:
            info_str = passorderInfo if isinstance(passorderInfo, str) else ""
        except Exception:
            info_str = ""
        search_txt = msg_str + " " + info_str

        c6 = _norm_err_code6(raw_code)
        tag_str = str(raw_tag or "")
        op_int = _safe_int(raw_op, -1)

        if not tag_str:
            for tg in (TP_TAG, BUY_TAG, SELL_TAG):
                if tg in search_txt:
                    tag_str = tg
                    break
        if not c6:
            all_cfg_codes = [BUY_CODE] + list(BUY_BASKET or []) + _get_all_sell_codes()
            for cc in all_cfg_codes:
                cc6 = _code6(cc)
                if cc6 and (cc in search_txt or cc6 in search_txt):
                    c6 = cc6
                    break

        infl = st.get("inflight_order")
        is_sync = False
        if isinstance(infl, dict):
            if (not c6) or (c6 == infl.get("code6")):
                is_sync = True
                if not c6:
                    c6 = str(infl.get("code6") or "")
                if not tag_str:
                    tag_str = str(infl.get("tag") or "")
                if op_int not in (23, 24):
                    op_int = 23 if infl.get("is_buy") else 24

        _log("[ORDER_ERROR_CALLBACK] code={0} op={1} tag={2} sync={3} msg={4}".format(
            c6 or "UNKNOWN", op_int, tag_str or "NONE", is_sync, msg_str))

        if is_sync:
            infl["errored"] = True
            return

        now_tsec = _trading_now_sec()
        is_buy = (op_int == 23) or (BUY_TAG in tag_str)
        is_tp = (TP_TAG in tag_str)
        is_sell = (op_int == 24) or (SELL_TAG in tag_str) or is_tp

        buy_match_by_code = (not is_sell) and c6 and (c6 == _code6(BUY_CODE) or any(_code6(x) == c6 for x in (BUY_BASKET or [])))
        sell_match_by_code = (not is_buy) and c6 and any(_code6(x) == c6 for x in _get_all_sell_codes())

        if is_buy or buy_match_by_code or ((not is_sell) and (not c6)):
            matched_buy = []
            if BUY_MODE == "BASKET":
                seen_eb = {}
                for bc in (BUY_BASKET or []):
                    if bc and (bc not in seen_eb) and ((not c6) or _code6(bc) == c6):
                        seen_eb[bc] = True
                        bs = _get_buy_slot(bc, is_basket=True)
                        if bs.get("sent") and (not bs.get("done")) and (not bs.get("canceled")):
                            matched_buy.append((bc, bs))
            elif BUY_CODE and ((not c6) or _code6(BUY_CODE) == c6):
                bs = _get_buy_slot(BUY_CODE, is_basket=False)
                if bs.get("sent") and (not bs.get("done")) and (not bs.get("canceled")):
                    matched_buy.append((BUY_CODE, bs))
            for bc, bs in matched_buy:
                bs["order_error_pending"] = True
                bs["order_error_ts"] = now_tsec
                _record_buy_send_err(bs, bc)
            if is_buy or (buy_match_by_code and len(matched_buy) > 0):
                return

        if is_sell or sell_match_by_code or ((not is_buy) and (not c6)):
            matched_sell = []
            if SELL_CODE and ((not c6) or _code6(SELL_CODE) == c6):
                matched_sell.append((SELL_CODE, _get_sell_slot(SELL_CODE, is_basket=False)))
            seen_es = {}
            for sc in (SELL_BASKET or []):
                if sc and sc != SELL_CODE and (sc not in seen_es) and ((not c6) or _code6(sc) == c6):
                    seen_es[sc] = True
                    matched_sell.append((sc, _get_sell_slot(sc, is_basket=True)))
            for _sc, ss in matched_sell:
                if (is_tp and ss.get("pre_tp_sent") and (not ss.get("pre_tp_canceled"))) or (
                    ss.get("pre_tp_sent") and (not ss.get("sell_active")) and (not ss.get("pre_tp_canceled"))
                ):
                    ss["pre_tp_error_pending"] = True
                    ss["pre_tp_error_ts"] = now_tsec
                    ss["pre_tp_send_err_cnt"] = int(ss.get("pre_tp_send_err_cnt", 0)) + 1
                    ss["pre_tp_last_err_ts"] = now_tsec
                elif ss.get("sell_active") and (not ss.get("sell_done")):
                    ss["sell_error_pending"] = True
                    ss["sell_error_ts"] = now_tsec
                    ss["sell_last_ts"] = now_tsec
                    ss["sell_send_err_cnt"] = int(ss.get("sell_send_err_cnt", 0)) + 1
                    ss["sell_last_send_failed"] = True
    except Exception as e:
        _log("ERR orderError_callback: {0}".format(e))


def _resolve_buy_cancel_hhmm():
    if BUY_CANCEL_HHMM and int(BUY_CANCEL_HHMM) > 0:
        return int(BUY_CANCEL_HHMM)
    if BUY_STRATEGY in ("s_1to2", "s_high"):
        return 1130
    if BUY_STRATEGY == "s_3to4":
        return 1030
    if BUY_MODE == "BASKET" or BUY_STRATEGY == "s_fangong":
        return 1455
    return 1030


def _get_all_sell_codes():
    codes = []
    seen = {}
    if SELL_CODE:
        codes.append(SELL_CODE)
        seen[SELL_CODE] = True
    for c in (SELL_BASKET or []):
        if c and (c not in seen):
            codes.append(c)
            seen[c] = True
    return codes


def _get_sell_slot(code, is_basket=False):
    if not is_basket:
        return _G_STATE["sell_single"]
    if code not in _G_STATE["sell_basket"]:
        _G_STATE["sell_basket"][code] = _new_sell_slot()
    return _G_STATE["sell_basket"][code]


def _get_buy_slot(code, is_basket=False):
    if not is_basket:
        return _G_STATE["buy_single"]
    if code not in _G_STATE["buy_basket"]:
        _G_STATE["buy_basket"][code] = _new_buy_slot()
    return _G_STATE["buy_basket"][code]


def _check_true_yang_exempt(strategy, open_px, last_px, pre_close):
    submode = SELL_1455_YANG_SUBMODE
    if submode == "AUTO":
        if strategy == "s_high":
            submode = "PURE_YANG"
        elif strategy == "s_1to2" and SELL_1455_YANG_MIN_PCT > 0.0:
            submode = "PCT_ONLY"
        else:
            submode = "BOARD_YANG"

    if submode == "PURE_YANG":
        return (open_px > 0.0) and (last_px > open_px)
    if submode == "PCT_ONLY":
        if pre_close <= 0.0:
            return (open_px > 0.0) and (last_px > open_px)
        pct = SELL_1455_YANG_MIN_PCT if SELL_1455_YANG_MIN_PCT > 0.0 else 2.0
        min_px = _round2(pre_close * (1.0 + pct / 100.0))
        return last_px >= min_px
    min_px = _round2(pre_close * (1.0 + SELL_1455_YANG_MIN_PCT / 100.0)) if pre_close > 0.0 else 0.0
    return (open_px > 0.0) and (last_px > open_px) and (last_px >= min_px)


def _dry_sell_shares(stock_code, tot, can_sell):
    if can_sell > 0:
        return (can_sell, False)
    if tot > 0:
        return (0, False)
    sim = 200 if _is_star_market(stock_code) else 100
    return (sim, True)


def _trigger_sell_chase_slot(ContextInfo, slot, stock_code, tk, dt_floor, reason, px_override=None, pre_close=0.0):
    """激活卖出并自带 57废单次秒重发 + 12秒追卖 + 封死跌停DtDefer + 14:57禁撤保护"""
    hhmmss = _hhmmss_int()
    if _is_sealed_dt(tk, dt_floor):
        if not slot["sell_active"]:
            slot["sell_active"] = True
            slot["sell_reason"] = reason
            _log("一字/封死跌停暂缓卖单(DtDefer顺延): {0} ({1})".format(stock_code, reason))
        return

    if slot["pre_tp_sent"] and (not slot["pre_tp_canceled"]):
        if hhmmss >= 145700:
            if DRY_RUN:
                has_tp_hold, ok_tp_h, has_tp_tr, ok_tp_tr = True, True, False, True
            else:
                has_tp_hold, ok_tp_h = _has_order_with_statuses_safe(stock_code, TP_TAG, _CLOSING_HOLD_STATUSES)
                has_tp_tr, ok_tp_tr = _has_order_with_statuses_safe(stock_code, TP_TAG, _CLOSING_TRANSIT_STATUSES)
            if (not DRY_RUN) and ((not ok_tp_h) or (not ok_tp_tr)):
                _log("WARN 14:57查询TP_TAG委托失败, 暂缓操作等待下秒重试: {0}".format(stock_code))
                return
            if has_tp_hold:
                slot["sell_active"] = True
                slot["sell_done"] = True
                slot["sell_attempts"] = 99
                if not slot["closing_nocancel_logged"]:
                    slot["closing_nocancel_logged"] = True
                    _log("14:57收盘集合竞价禁撤期, TP_TAG无法撤销, 停止重复撤单: {0}".format(stock_code))
                return
            if has_tp_tr:
                slot["pre_tp_canceled"] = True
                slot["sell_active"] = True
                slot["sell_reason"] = reason
                slot["sell_last_ts"] = _trading_now_sec()
                _log("14:57收盘集合竞价等待在途TP_TAG确认/解冻: {0}".format(stock_code))
                return
            slot["pre_tp_canceled"] = True
        else:
            c = _cancel_orders(ContextInfo, stock_code, TP_TAG)
            if DRY_RUN and c == 0:
                _log("[DRY_RUN演练撤单] {0} 模拟撤销预挂止盈单 TP_TAG".format(stock_code))
                c = 1
            slot["pre_tp_canceled"] = True
            slot["sell_active"] = True
            slot["sell_reason"] = reason
            slot["sell_last_ts"] = _trading_now_sec()
            _log("已先撤高挂止盈单(撤{0}笔), 2秒解冻后立即按笼子底格卖出 {1}: {2}".format(
                c, stock_code, reason))
            return

    tot, can_sell, pos_ok = _get_pos_volumes_safe(stock_code)
    if (not DRY_RUN) and (not pos_ok):
        _log("WARN 查询持仓失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
        return
    if (not DRY_RUN) and tot > 0:
        slot["saw_pos"] = True
        slot["peak_pos"] = max(int(slot.get("peak_pos", 0)), tot)
        slot["zero_pos_streak"] = 0
        slot["offline_warned"] = False
    if (not DRY_RUN) and tot <= 0:
        _confirm_zero_pos(ContextInfo, slot, stock_code, "触发卖出前持仓归零")
        return

    eff_shares = can_sell
    eff_reason = reason
    if DRY_RUN:
        eff_shares, is_sim = _dry_sell_shares(stock_code, tot, can_sell)
        if is_sim:
            eff_reason = "{0} (DRY_RUN零持仓模拟{1}股)".format(reason, eff_shares)

    if eff_shares <= 0:
        if DRY_RUN:
            slot["sell_active"] = True
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数为0(T+1冻结或无持仓), 停止卖出 {0}".format(stock_code))
            return
        if not _is_account_online(ContextInfo):
            _log("WARN 账户离线/未就绪, 暂缓冻结股数核验等待下秒重试: {0}".format(stock_code))
            return
        if hhmmss >= 145700:
            has_tp_hold, ok_tp1 = _has_order_with_statuses_safe(stock_code, TP_TAG, _CLOSING_HOLD_STATUSES)
            has_sl_hold, ok_sl1 = _has_order_with_statuses_safe(stock_code, SELL_TAG, _CLOSING_HOLD_STATUSES)
            has_tp_tr, ok_tp2 = _has_order_with_statuses_safe(stock_code, TP_TAG, _CLOSING_TRANSIT_STATUSES)
            has_sl_tr, ok_sl2 = _has_order_with_statuses_safe(stock_code, SELL_TAG, _CLOSING_TRANSIT_STATUSES)
            if not (ok_tp1 and ok_sl1 and ok_tp2 and ok_sl2):
                _log("WARN 查询冻结委托状态失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
                return
            if has_tp_hold or has_sl_hold:
                slot["sell_active"] = True
                slot["sell_done"] = True
                slot["sell_attempts"] = 99
                if not slot["closing_nocancel_logged"]:
                    slot["closing_nocancel_logged"] = True
                    _log("14:57收盘集合竞价禁撤期, 维持现有卖单待撮合: {0}".format(stock_code))
                return
            if has_tp_tr or has_sl_tr:
                slot["sell_active"] = True
                slot["sell_reason"] = reason
                slot["sell_last_ts"] = _trading_now_sec()
                _log("14:57收盘集合竞价等待待撤卖单解冻: {0}".format(stock_code))
                return
            slot["sell_active"] = True
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数为0(T+1冻结或无持仓), 停止卖出 {0}".format(stock_code))
            return
        has_tp, ok_tp = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        has_sl, ok_sl = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_tp) or (not ok_sl):
            _log("WARN 查询冻结委托状态失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
            return
        if has_tp or has_sl:
            _cancel_orders(ContextInfo, stock_code, TP_TAG)
            _cancel_orders(ContextInfo, stock_code, SELL_TAG)
            slot["sell_active"] = True
            slot["sell_reason"] = reason
            slot["sell_last_ts"] = _trading_now_sec()
            _log("可卖股数暂为0, 先撤活跃卖单待解冻: {0}".format(stock_code))
        else:
            slot["sell_active"] = True
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数为0(T+1冻结或无持仓), 停止卖出 {0}".format(stock_code))
        return

    sell_px = _round2(px_override) if px_override is not None else _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
    if sell_px <= 0.0:
        sell_px = _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
    if _send_order(ContextInfo, False, stock_code, sell_px, eff_shares, eff_reason, tag=SELL_TAG):
        slot["sell_active"] = True
        slot["sell_reason"] = reason
        slot["sell_attempts"] += 1
        slot["sell_last_ts"] = max(_trading_now_sec(), 9 * 3600 + 30 * 60)
        slot["sell_last_send_failed"] = False
    else:
        slot["sell_active"] = True
        slot["sell_reason"] = reason
        slot["sell_last_ts"] = _trading_now_sec()
        slot["sell_send_err_cnt"] += 1
        slot["sell_last_send_failed"] = True
        if slot["sell_send_err_cnt"] >= 5:
            slot["sell_done"] = True
            _log("ERR 卖单连续5次发单异常/拒单, 停止重试防刷屏: {0}".format(stock_code))
        elif slot["sell_send_err_cnt"] == 1:
            _log("WARN 首次发卖单异常未成, 已激活状态机2秒后自动重试: {0}".format(stock_code))


def _maintain_active_sell_slot(ContextInfo, slot, stock_code, tk, dt_floor, hhmmss, pre_close=0.0):
    """
    维护已激活卖单:
      - P0.3: 首单 sell_attempts==0 不被 14:56:50 卡死; 未解冻持续补撤 TP_TAG; 补齐 DRY_RUN 演练
      - R2: 14:57-15:00 收盘集合竞价硬禁撤单, 若 can_sell>0 则无笼子挂跌停价成交
      - P2.3: 57废单次秒立刻按最新盘口重发, 不等 12 秒
      - P1.2: 12秒未成自动撤旧(含55部成)按最新买一笼子底格重追(最多3次), 午休折叠不误计数
    """
    if slot["sell_done"] or (not slot["sell_active"]) or hhmmss < 93000 or hhmmss >= 145958:
        return

    tot, can_sell, pos_ok = _get_pos_volumes_safe(stock_code)
    if (not DRY_RUN) and (not pos_ok):
        return
    if (not DRY_RUN) and tot > 0:
        slot["saw_pos"] = True
        slot["peak_pos"] = max(int(slot.get("peak_pos", 0)), tot)
        slot["zero_pos_streak"] = 0
        slot["offline_warned"] = False
    if (not DRY_RUN) and tot <= 0:
        _confirm_zero_pos(ContextInfo, slot, stock_code, "卖出完成持仓归零:")
        return

    now_tsec = _trading_now_sec()

    # P2.3: 检测实盘卖单是否遭 57 废单, 废单不卡 12 秒次秒立刻重发
    if (not DRY_RUN) and slot["sell_attempts"] >= 1:
        _unused_act_cnt, rej_keys, _can_keys = _inspect_orders(stock_code, SELL_TAG, slot["handled_oids"])
        if rej_keys and can_sell > 0 and slot["sell_reject_cnt"] < 3:
            has_live_sl_57, ok_live_sl_57 = _has_order_with_statuses_safe(
                stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES
            )
            if ok_live_sl_57 and (not has_live_sl_57) and (now_tsec - slot["sell_last_ts"] >= 1):
                if _is_sealed_dt(tk, dt_floor):
                    return
                for k in rej_keys:
                    slot["handled_oids"][k] = True
                slot["sell_reject_cnt"] += 1
                sell_px = _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
                _log("卖单遭57废单, 次秒立刻重发(#{0}): {1} px={2:.2f}".format(
                    slot["sell_reject_cnt"], stock_code, sell_px))
                if _send_order(ContextInfo, False, stock_code, sell_px, can_sell,
                               "卖单57废单次秒重发#{0} ({1})".format(slot["sell_reject_cnt"], slot["sell_reason"]),
                               tag=SELL_TAG):
                    slot["sell_last_ts"] = now_tsec
                    slot["sell_last_send_failed"] = False
                    slot["sell_error_pending"] = False
                else:
                    if slot["sell_attempts"] > 0:
                        slot["sell_attempts"] -= 1
                    slot["sell_last_ts"] = now_tsec
                    slot["sell_send_err_cnt"] += 1
                    slot["sell_last_send_failed"] = True
                return

    # R5-P1-2: 异步 orderError_callback 预检拒单受控恢复 (严格 >=2秒退避, 上限5次)
    if (not DRY_RUN) and slot.get("sell_error_pending"):
        if slot["sell_send_err_cnt"] >= 5:
            slot["sell_done"] = True
            slot["sell_error_pending"] = False
            _log("ERR 卖单连续5次预检拒单/失败, 停止重试防刷屏: {0}".format(stock_code))
            return
        if now_tsec - int(slot.get("sell_error_ts", 0)) < 2:
            return
        has_sl_err, ok_sl_err = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if not ok_sl_err:
            return
        if (not has_sl_err) and can_sell > 0 and _is_sealed_dt(tk, dt_floor):
            return
        slot["sell_error_pending"] = False
        if (not has_sl_err) and can_sell > 0:
            if slot["sell_attempts"] > 0:
                slot["sell_attempts"] -= 1
            sell_px = _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
            _log("卖单遭预检拒单(orderError), 2秒退避后受控重发(#{0}): {1} px={2:.2f}".format(
                slot["sell_send_err_cnt"], stock_code, sell_px))
            if _send_order(ContextInfo, False, stock_code, sell_px, can_sell,
                           "卖单预检拒单受控重发#{0} ({1})".format(slot["sell_send_err_cnt"], slot["sell_reason"]),
                           tag=SELL_TAG):
                slot["sell_attempts"] += 1
                slot["sell_last_ts"] = now_tsec
                slot["sell_last_send_failed"] = False
            else:
                slot["sell_last_ts"] = now_tsec
                slot["sell_send_err_cnt"] += 1
                slot["sell_last_send_failed"] = True
            return

    if slot["sell_send_err_cnt"] >= 5:
        if not slot["sell_done"]:
            slot["sell_done"] = True
            _log("ERR 卖单连续5次发单失败, 停止重试防刷屏: {0}".format(stock_code))
        return

    # 14:57:00 后沪深收盘集合竞价严禁撤单 (优先级高于14:56:50停撤保护与sell_attempts>=3连续追卖上限, 确保无笼子必可达!)
    if (not DRY_RUN) and hhmmss >= 145700:
        if now_tsec - slot["sell_last_ts"] < 2:
            return
        if _is_sealed_dt(tk, dt_floor):
            return
        if not _is_account_online(ContextInfo):
            slot["thaw_miss_cnt"] = 0
            return
        has_tp_hold, ok_tp1 = _has_order_with_statuses_safe(stock_code, TP_TAG, _CLOSING_HOLD_STATUSES)
        has_sl_hold, ok_sl1 = _has_order_with_statuses_safe(stock_code, SELL_TAG, _CLOSING_HOLD_STATUSES)
        has_tp_tr, ok_tp2 = _has_order_with_statuses_safe(stock_code, TP_TAG, _CLOSING_TRANSIT_STATUSES)
        has_sl_tr, ok_sl2 = _has_order_with_statuses_safe(stock_code, SELL_TAG, _CLOSING_TRANSIT_STATUSES)
        if not (ok_tp1 and ok_sl1 and ok_tp2 and ok_sl2):
            return
        if can_sell == 0:
            if has_tp_hold or has_sl_hold:
                slot["sell_done"] = True
                slot["sell_attempts"] = 99
                if not slot["closing_nocancel_logged"]:
                    slot["closing_nocancel_logged"] = True
                    _log("14:57收盘集合竞价禁撤期, 持仓已挂在途单不再撤单: {0}".format(stock_code))
                return
            if has_tp_tr or has_sl_tr:
                slot["thaw_miss_cnt"] = 0
                slot["sell_last_ts"] = now_tsec
                return
            slot["thaw_miss_cnt"] += 1
            slot["sell_last_ts"] = now_tsec
            if slot["thaw_miss_cnt"] >= 3:
                slot["sell_done"] = True
                slot["sell_attempts"] = 99
                _log("可卖股数持续为0且无活跃挂单(T+1冻结), 停止追卖: {0}".format(stock_code))
            return
        if has_sl_hold:
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            if not slot["closing_nocancel_logged"]:
                slot["closing_nocancel_logged"] = True
                _log("14:57收盘集合竞价禁撤期, 保留既有卖单等待撮合: {0}".format(stock_code))
            return
        if has_tp_tr or has_sl_tr:
            slot["sell_last_ts"] = now_tsec
            return
        if slot["sell_attempts"] >= 3 and slot.get("closing_auction_tried") and (not slot.get("sell_last_send_failed")):
            return
        sell_px = _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
        msg = "14:57收盘集合竞价无笼子卖出 ({0})".format(slot["sell_reason"])
        if _send_order(ContextInfo, False, stock_code, sell_px, can_sell, msg, tag=SELL_TAG):
            slot["sell_attempts"] += 1
            slot["sell_last_ts"] = now_tsec
            slot["sell_last_send_failed"] = False
            slot["closing_auction_tried"] = True
        else:
            slot["sell_last_ts"] = now_tsec
            slot["sell_send_err_cnt"] += 1
            slot["sell_last_send_failed"] = True
        return

    if slot["sell_attempts"] >= 3:
        return

    wait_sec = 2 if (slot["sell_attempts"] == 0 or slot.get("sell_last_send_failed")) else 12
    if now_tsec - slot["sell_last_ts"] < wait_sec:
        return
    if _is_sealed_dt(tk, dt_floor):
        return

    if DRY_RUN:
        if slot["sell_attempts"] >= 1 and hhmmss >= 145650:
            return
        if slot["pre_tp_sent"] and (not slot["pre_tp_canceled"]):
            if hhmmss >= 145700:
                slot["sell_done"] = True
                slot["sell_attempts"] = 99
                if not slot["closing_nocancel_logged"]:
                    slot["closing_nocancel_logged"] = True
                    _log("14:57收盘集合竞价禁撤期, TP_TAG无法撤销, 停止重复撤单: {0}".format(stock_code))
                return
            _log("[DRY_RUN演练撤单] {0} 模拟补撤预挂止盈单 TP_TAG".format(stock_code))
            slot["pre_tp_canceled"] = True
            slot["sell_last_ts"] = now_tsec
            return
        eff_shares, is_sim = _dry_sell_shares(stock_code, tot, can_sell)
        if eff_shares > 0:
            if slot["sell_attempts"] >= 1:
                _log("[DRY_RUN演练撤单] {0} 模拟撤销前序未成卖单准备追卖#{1}".format(
                    stock_code, slot["sell_attempts"] + 1))
            sell_px = _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
            msg = slot["sell_reason"] if slot["sell_attempts"] == 0 else "卖单未成追卖#{0} ({1})".format(
                slot["sell_attempts"] + 1, slot["sell_reason"])
            if is_sim:
                msg = "{0} (DRY_RUN零持仓模拟{1}股)".format(msg, eff_shares)
            if _send_order(ContextInfo, False, stock_code, sell_px, eff_shares, msg, tag=SELL_TAG):
                slot["sell_attempts"] += 1
                slot["sell_last_ts"] = now_tsec
        else:
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("DRY_RUN 可卖股数为0(T+1冻结), 停止卖出: {0}".format(stock_code))
        return

    # 14:56:50-14:56:59 期间禁撤在途 SELL_TAG, 但若已无在途卖单且 can_sell>0 允许立即补发
    if slot["sell_attempts"] >= 1 and hhmmss >= 145650:
        has_sl_pre, ok_sl_pre = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_sl_pre) or has_sl_pre or can_sell == 0:
            return

    recheck_ts = now_tsec if (slot["sell_attempts"] == 0 or slot.get("sell_last_send_failed")) else (now_tsec - 10)

    # 实盘连续竞价: 若可卖股数为 0, 优先重撤 TP_TAG, 再撤 SELL_TAG/旧卖单; 在途待撤(51)/断线/查单失败绝不误杀sell_done
    if can_sell == 0:
        if not _is_account_online(ContextInfo):
            slot["thaw_miss_cnt"] = 0
            return
        c_tp = _cancel_orders(ContextInfo, stock_code, TP_TAG)
        if c_tp > 0:
            slot["sell_last_ts"] = recheck_ts
            slot["thaw_miss_cnt"] = 0
            _log("高挂止盈单股数未解冻, 继续补撤TP_TAG({0}笔): {1}".format(c_tp, stock_code))
            return
        c_st = _cancel_orders(ContextInfo, stock_code, SELL_TAG)
        if c_st == 0:
            c_st = _cancel_orders(ContextInfo, stock_code, STRAT_TAG, exclude_tag=BUY_TAG)
        if c_st > 0:
            slot["sell_last_ts"] = recheck_ts
            slot["thaw_miss_cnt"] = 0
            _log("卖单未成已撤旧重追({0}笔): {1}".format(c_st, stock_code))
            return
        has_tp_act, ok_tp_act = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        has_sl_act, ok_sl_act = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_tp_act) or (not ok_sl_act):
            return
        if has_tp_act or has_sl_act:
            slot["thaw_miss_cnt"] = 0
            slot["sell_last_ts"] = recheck_ts
            return
        slot["thaw_miss_cnt"] += 1
        slot["sell_last_ts"] = recheck_ts
        if slot["thaw_miss_cnt"] >= 3:
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数持续为0且无活跃挂单(T+1冻结), 停止追卖: {0}".format(stock_code))
        return

    # can_sell > 0: 遇未知状态255暂缓等待确权; 若仍有旧单(TP_TAG或SELL_TAG)活跃先撤之, 否则补发新卖单
    has_tp_unk, ok_tp_unk = _has_order_with_statuses_safe(stock_code, TP_TAG, (255,))
    has_sl_unk, ok_sl_unk = _has_order_with_statuses_safe(stock_code, SELL_TAG, (255,))
    if (not ok_tp_unk) or (not ok_sl_unk):
        return
    if has_tp_unk or has_sl_unk:
        slot["sell_last_ts"] = recheck_ts
        return
    has_tp_live, ok_tp = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_ORDER_STATUSES)
    if not ok_tp:
        return
    if has_tp_live:
        c_tp = _cancel_orders(ContextInfo, stock_code, TP_TAG)
        slot["sell_last_ts"] = recheck_ts
        if c_tp > 0:
            _log("尚有活跃TP_TAG止盈单, 补撤({0}笔)等待解冻: {1}".format(c_tp, stock_code))
        return
    has_sl_live, ok_sl = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_ORDER_STATUSES)
    if not ok_sl:
        return
    if has_sl_live:
        c_st = _cancel_orders(ContextInfo, stock_code, SELL_TAG)
        slot["sell_last_ts"] = recheck_ts
        if c_st > 0:
            _log("卖单12秒未成已撤旧重追: {0}".format(stock_code))
        return

    sell_px = _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
    msg = slot["sell_reason"] if slot["sell_attempts"] == 0 else "卖单未成追卖#{0} ({1})".format(
        slot["sell_attempts"] + 1, slot["sell_reason"])
    if _send_order(ContextInfo, False, stock_code, sell_px, can_sell, msg, tag=SELL_TAG):
        slot["sell_attempts"] += 1
        slot["sell_last_ts"] = now_tsec
        slot["sell_last_send_failed"] = False
    else:
        slot["sell_last_ts"] = now_tsec
        slot["sell_send_err_cnt"] += 1
        slot["sell_last_send_failed"] = True


def _check_pre_tp_health(ContextInfo, slot, stock_code, hhmmss):
    """P0.1+R5: 预挂止盈单 2 秒后核查 57/54 或 orderError_callback, 09:30 后自动解锁重挂/兑现"""
    if DRY_RUN or (not slot["pre_tp_sent"]) or slot["pre_tp_canceled"] or slot["sell_active"] or slot["sell_done"]:
        return
    if hhmmss < 93000 or hhmmss >= 145950:
        return
    now_tsec = _trading_now_sec()
    if now_tsec - slot["pre_tp_sent_ts"] < 2:
        return
    tot, can_tp, pos_ok = _get_pos_volumes_safe(stock_code)
    if not pos_ok:
        return
    if tot > 0:
        slot["saw_pos"] = True
        slot["peak_pos"] = max(int(slot.get("peak_pos", 0)), tot)
        slot["zero_pos_streak"] = 0
        slot["offline_warned"] = False
    if tot <= 0:
        _confirm_zero_pos(ContextInfo, slot, stock_code, "预挂止盈守卫持仓归零:")
        return
    has_tp_live, ok_tp_live = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
    if (not ok_tp_live) or has_tp_live:
        return
    _unused_tp_act, rej_keys, can_keys = _inspect_orders(
        stock_code, TP_TAG, slot["handled_oids"], include_53_as_can=(can_tp > 0)
    )
    bad_keys = rej_keys + can_keys
    if not bad_keys:
        if slot.get("pre_tp_error_pending") and (now_tsec - int(slot.get("pre_tp_error_ts", 0)) >= 2):
            slot["pre_tp_error_pending"] = False
            if slot["pre_tp_retry_cnt"] < 2 and int(slot.get("pre_tp_send_err_cnt", 0)) < 5:
                slot["pre_tp_retry_cnt"] += 1
                slot["pre_tp_sent"] = False
                _log("预挂止盈单遭预检拒单(orderError), 2秒退避后第{0}/2次自动补挂: {1}".format(
                    slot["pre_tp_retry_cnt"], stock_code))
            else:
                slot["pre_tp_canceled"] = True
                _log("预挂止盈单异常重试已达上限, 停止补挂: {0}".format(stock_code))
        return
    for k in bad_keys:
        slot["handled_oids"][k] = True
    slot["pre_tp_error_pending"] = False
    if slot["pre_tp_retry_cnt"] < 2:
        slot["pre_tp_retry_cnt"] += 1
        slot["pre_tp_sent"] = False
        kind = "废单57" if rej_keys else "意外撤单54/53"
        _log("预挂止盈单异常({0}), 解锁第{1}/2次自动补挂/兑现: {2}".format(
            kind, slot["pre_tp_retry_cnt"], stock_code))
    else:
        slot["pre_tp_canceled"] = True
        _log("预挂止盈单已达最大重试次数(2次), 停止补挂: {0}".format(stock_code))


def _check_sell_single(ContextInfo, hhmmss):
    if not SELL_CODE:
        return
    slot = _get_sell_slot(SELL_CODE, is_basket=False)
    if slot["sell_done"]:
        return

    if not DRY_RUN:
        tot_pos, _, pos_ok = _get_pos_volumes_safe(SELL_CODE)
        if not pos_ok:
            return
        if tot_pos > 0:
            slot["saw_pos"] = True
            slot["peak_pos"] = max(int(slot.get("peak_pos", 0)), tot_pos)
            slot["zero_pos_streak"] = 0
            slot["offline_warned"] = False
            if slot.get("base_sold_vol") is None:
                sv, sv_ok = _get_sold_vol_safe(SELL_CODE)
                if sv_ok:
                    slot["base_sold_vol"] = sv
        elif tot_pos <= 0:
            if slot["saw_pos"] or slot["pre_tp_sent"] or slot["sell_active"]:
                _confirm_zero_pos(ContextInfo, slot, SELL_CODE, "单票卖出守卫持仓归零:")
                return
            if not _is_account_online(ContextInfo):
                return

    ticks = _get_ticks_safe(ContextInfo, [SELL_CODE])
    tk = _get_tick_dict(ticks, SELL_CODE)
    if not tk:
        return
    if not _is_tick_fresh_today(tk, TRADE_DATE):
        _warn_stale_tick_once(SELL_CODE, tk)
        return
    _check_clock_drift(tk, TRADE_DATE)
    last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
    high_px = _safe_pos_float(tk.get("high"), 0.0)
    open_px = _safe_pos_float(tk.get("open"), 0.0)
    if last_px <= 0.0 and open_px <= 0.0:
        return

    pre_close = SELL_PRE_CLOSE if SELL_PRE_CLOSE > 0.0 else _safe_pos_float(tk.get("lastClose"), 0.0)
    eff_zt = SELL_ZT_PX if SELL_ZT_PX > 0.0 else _calc_zt_px(SELL_CODE, pre_close)
    dt_floor = _calc_dt_px(SELL_CODE, pre_close)
    slot["intraday_high"] = max(slot["intraday_high"], high_px, last_px, open_px)

    if (not DRY_RUN) and (not slot["sell_active"]):
        has_sl_rec, ok_sl_rec = _has_order_with_statuses_safe(SELL_CODE, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if not ok_sl_rec:
            return
        if has_sl_rec:
            slot["sell_active"] = True
            if slot["sell_attempts"] == 0:
                slot["sell_attempts"] = 1
            if slot["sell_last_ts"] == 0:
                slot["sell_last_ts"] = _trading_now_sec()
            if not slot["sell_reason"]:
                slot["sell_reason"] = "重启恢复在途卖单"
            _log("重启恢复在途卖单监控: {0}".format(SELL_CODE))

    # P0.1+R5: 检查预挂止盈单是否 57/54 或 orderError_callback
    _check_pre_tp_health(ContextInfo, slot, SELL_CODE, hhmmss)

    if slot["sell_active"]:
        _maintain_active_sell_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor, hhmmss, pre_close)
        return

    is_zt = _is_sealed_zt(tk, eff_zt)

    # [卖点 1] 09:25 早盘低开破位斩仓 (9999为全天清仓兜底哨兵不受09:35限制)
    ref_cut_px = open_px if open_px > 0.0 else (last_px if SELL_0925_CUT_BELOW >= 9000.0 else 0.0)
    if SELL_0925_CUT_BELOW > 0.0 and ref_cut_px > 0.0 and ref_cut_px <= SELL_0925_CUT_BELOW and (hhmmss <= 93500 or SELL_0925_CUT_BELOW >= 9000.0):
        pre_px = _calc_safe_sell_px_from_bench(ref_cut_px, dt_floor) if hhmmss < 93000 else _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
        _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                 "早盘破位斩仓 open={0:.2f}<={1:.2f}".format(ref_cut_px, SELL_0925_CUT_BELOW), pre_px, pre_close)
        return

    # [卖点 2] 09:25 早盘极高开非一字直接止盈 (自动由 pre_close 推导 eff_zt 保护一字板)
    is_open_zt = (eff_zt > 0.0) and (open_px >= eff_zt - 0.005)
    if SELL_0925_TP_ABOVE > 0.0 and open_px >= SELL_0925_TP_ABOVE and (not is_open_zt) and hhmmss <= 93500:
        pre_px = _calc_safe_sell_px_from_bench(open_px, dt_floor) if hhmmss < 93000 else _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
        _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                 "早盘极高开直接止盈 open={0:.2f}>={1:.2f}".format(open_px, SELL_0925_TP_ABOVE), pre_px, pre_close)
        return

    # [卖点 3] 盘前预挂固定限价止盈单 + P0.2 越过止盈线立即按笼子兑现(封死一字涨停则续抱至开板)
    if SELL_PRE_LIMIT_TP_PX > 0.0 and hhmmss >= 92530 and hhmmss < 145950:
        ref_p = last_px if last_px > 0.0 else open_px
        if ((not slot["pre_tp_sent"]) or slot["pre_tp_canceled"]) and ref_p > 0.0 and ref_p >= SELL_PRE_LIMIT_TP_PX:
            if not is_zt:
                pre_px = _calc_safe_sell_px_from_bench(ref_p, dt_floor) if hhmmss < 93000 else _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
                _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                         "越过止盈线立即兑现 ref={0:.2f}>=TP={1:.2f}".format(ref_p, SELL_PRE_LIMIT_TP_PX),
                                         pre_px, pre_close)
                return
        elif (not slot["pre_tp_sent"]) and hhmmss < 145000:
            tp_px = _round2(SELL_PRE_LIMIT_TP_PX)
            zt_ok = (eff_zt <= 0.0) or (tp_px <= _round2(eff_zt))
            if not zt_ok:
                if not slot["pre_tp_zt_warned"]:
                    slot["pre_tp_zt_warned"] = True
                    _log("WARN 预挂止盈价 {0:.2f} 高于今日涨停价 {1:.2f}, 无法挂单".format(tp_px, eff_zt))
            else:
                has_tp_act, ok_tp_act = _has_order_with_statuses_safe(SELL_CODE, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES) if (not DRY_RUN) else (False, True)
                if (not DRY_RUN) and (not ok_tp_act):
                    return
                if has_tp_act:
                    slot["pre_tp_sent"] = True
                    slot["pre_tp_sent_ts"] = _trading_now_sec()
                else:
                    tot_tp, can_sell, pos_ok = _get_pos_volumes_safe(SELL_CODE)
                    if (not DRY_RUN) and (not pos_ok):
                        return
                    eff_tp_shares = can_sell
                    tp_msg = "预挂守株待兔止盈单 target={0:.2f}".format(tp_px)
                    if DRY_RUN:
                        eff_tp_shares, is_sim = _dry_sell_shares(SELL_CODE, tot_tp, can_sell)
                        if is_sim:
                            tp_msg = "{0} (DRY_RUN零持仓模拟{1}股)".format(tp_msg, eff_tp_shares)
                    tp_err_cnt = int(slot.get("pre_tp_send_err_cnt", 0))
                    tp_backoff = (tp_err_cnt > 0) and (_trading_now_sec() - int(slot.get("pre_tp_last_err_ts", 0)) < 2)
                    if eff_tp_shares <= 0:
                        if (not DRY_RUN) and tot_tp <= 0 and (not _is_account_online(ContextInfo)):
                            return
                        if not slot["pre_tp_t1_warned"]:
                            slot["pre_tp_t1_warned"] = True
                            _log("SKIP 预挂止盈 {0}: 可卖股数为0(T+1冻结)".format(SELL_CODE))
                    elif tp_err_cnt < 5 and (not tp_backoff):
                        if _send_order(ContextInfo, False, SELL_CODE, tp_px, eff_tp_shares, tp_msg, tag=TP_TAG):
                            slot["pre_tp_sent"] = True
                            slot["pre_tp_sent_ts"] = _trading_now_sec()
                        else:
                            slot["pre_tp_send_err_cnt"] = tp_err_cnt + 1
                            slot["pre_tp_last_err_ts"] = _trading_now_sec()

    if hhmmss < 93000 or last_px <= 0.0:
        return

    # [卖点 4] P0.4+P1.1+R3: 10:30:00-10:35:00 首帧单次快照判定 VWAP 并记录 zt_at_1030 (抗跳秒抖动)
    if 103000 <= hhmmss <= 103500 and (not slot["vwap_checked_1030"]):
        slot["vwap_checked_1030"] = True
        slot["zt_at_1030"] = bool(is_zt)
        if SELL_1030_VWAP_CUT and (not is_zt):
            vwap = _calc_vwap(tk, SELL_CODE, pre_close)
            if vwap > 0.0 and last_px < vwap:
                _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                         "一进二10:30单次快照破均线弱斩 last={0:.2f}<vwap={1:.2f}".format(last_px, vwap),
                                         None, pre_close)
                return
            _log("一进二10:30快照通过(last={0:.2f}, vwap={1:.2f}, zt_at_1030={2}), 持有至收盘".format(
                last_px, vwap, slot["zt_at_1030"]))

    # [卖点 5] P1.1: 14:30 后炸板抢跑严格校验 zt_at_1030 == True
    if SELL_1430_ZHA_BAN_RUN and eff_zt > 0.0 and hhmmss >= 143000 and hhmmss < 145958 and (not is_zt):
        if slot["vwap_checked_1030"]:
            zhaban_ok = slot["zt_at_1030"]
        else:
            zhaban_ok = (not SELL_1430_REQUIRE_1030_ZT) and (high_px >= eff_zt - 0.005)
        if zhaban_ok:
            _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                     "一进二14:30炸板抢跑(10:30曾封板) high={0:.2f} last={1:.2f}".format(high_px, last_px),
                                     None, pre_close)
            return

    # [卖点 6] 仅二进三/三进四/四进五启用 13:45 护利线监控 (防默认1345误杀其余6路策略)
    if SELL_GUARD_START_HHMM > 0 and pre_close > 0.0:
        if SELL_STRATEGY in ("s_2to3", "s_3to4", "s_4to5"):
            act_px = _round2(pre_close * (1.0 + SELL_GUARD_ACTIVATE_PCT / 100.0))
            flr_px = _round2(pre_close * (1.0 + SELL_GUARD_FLOOR_PCT / 100.0))
            if slot["intraday_high"] >= act_px and (not slot["guard_armed"]):
                slot["guard_armed"] = True
                _log("护利开关已激活! {0} 日内最高={1:.2f}>={2:.2f}, 护利线={3:.2f}".format(
                    SELL_CODE, slot["intraday_high"], act_px, flr_px))
            if slot["guard_armed"] and hhmmss >= SELL_GUARD_START_HHMM * 100 and hhmmss < 145958:
                if (last_px <= flr_px) and (not is_zt):
                    _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                             "护利线止盈触发 last={0:.2f}<={1:.2f}".format(last_px, flr_px),
                                             None, pre_close)
                    return
        elif not slot["guard_ignored_logged"]:
            slot["guard_ignored_logged"] = True
            _log("策略 {0} 不适用13:45护利规则, 已自动屏蔽默认 SELL_GUARD_START_HHMM={1}".format(
                SELL_STRATEGY, SELL_GUARD_START_HHMM))

    # [卖点 7] P0.4+P1.4: 14:55-14:56:35 持续盯盘真阳免死/超跌-1.5%, 14:56:40 后才最终锁仓留仓
    if SELL_1455_MODE != "NONE" and hhmmss >= 145500 and hhmmss < 145958 and (not is_zt):
        if SELL_1455_MODE == "CLOSE_NOT_ZT":
            _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                     "14:55未封涨停尾盘清仓 last={0:.2f}".format(last_px), None, pre_close)
        elif SELL_1455_MODE == "KEEP_TRUE_YANG":
            is_true_yang = _check_true_yang_exempt(SELL_STRATEGY, open_px, last_px, pre_close)
            if not is_true_yang:
                _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                         "尾盘断板破坏真阳免死清仓 open={0:.2f} last={1:.2f}".format(open_px, last_px),
                                         None, pre_close)
            elif hhmmss < 145640:
                if not slot["tail_watching_logged"]:
                    slot["tail_watching_logged"] = True
                    _log("14:55暂满足真阳免死, 持续盯盘至14:56:35防尾盘跳水: {0}".format(SELL_CODE))
            else:
                slot["sell_active"] = True
                slot["sell_done"] = True
                slot["sell_attempts"] = 99
                _log("14:56:40仍满足真阳免死, 最终锁定留仓! {0} open={1:.2f} last={2:.2f}".format(
                    SELL_CODE, open_px, last_px))
        elif SELL_1455_MODE == "DROP_1_5":
            drop_line = _round2(pre_close * 0.985) if pre_close > 0.0 else 0.0
            if pre_close > 0.0 and last_px <= drop_line:
                _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                         "尾盘超跌较前收跌超1.5%去弱清仓 last={0:.2f}<={1:.2f}".format(last_px, drop_line),
                                         None, pre_close)
            elif hhmmss < 145640:
                if not slot["tail_watching_logged"]:
                    slot["tail_watching_logged"] = True
                    _log("14:55超跌暂未跌超1.5%, 持续盯盘至14:56:35防尾盘跳水: {0}".format(SELL_CODE))
            else:
                slot["sell_active"] = True
                slot["sell_done"] = True
                slot["sell_attempts"] = 99
                _log("14:56:40超跌跌幅仍未超1.5%, 最终锁定留仓博弈次日止盈! {0}".format(SELL_CODE))


def _check_sell_basket(ContextInfo, hhmmss):
    """P0.6: 反攻多股篮子卖出 (OPEN_CLEAR 冲突09:25全清让路 | CLOSE_CLEAR 第5天14:55尾盘全清)"""
    if not SELL_BASKET:
        return
    codes = []
    seen_s = {}
    for c in SELL_BASKET:
        if c and c != SELL_CODE and (c not in seen_s):
            codes.append(c)
            seen_s[c] = True
    if not codes:
        return
    if SELL_BASKET_MODE == "CLOSE_CLEAR" and (hhmmss < 145500 or hhmmss >= 145958):
        return

    ticks = _get_ticks_safe(ContextInfo, codes)
    for code in codes:
        slot = _get_sell_slot(code, is_basket=True)
        if slot["sell_done"]:
            continue
        if not DRY_RUN:
            tot_pos, _, pos_ok = _get_pos_volumes_safe(code)
            if not pos_ok:
                continue
            if tot_pos > 0:
                slot["saw_pos"] = True
                slot["peak_pos"] = max(int(slot.get("peak_pos", 0)), tot_pos)
                slot["zero_pos_streak"] = 0
                slot["offline_warned"] = False
                if slot.get("base_sold_vol") is None:
                    sv, sv_ok = _get_sold_vol_safe(code)
                    if sv_ok:
                        slot["base_sold_vol"] = sv
            elif tot_pos <= 0:
                _confirm_zero_pos(ContextInfo, slot, code, "篮子卖出持仓归零:")
                continue

        tk = _get_tick_dict(ticks, code)
        if not tk:
            continue
        if not _is_tick_fresh_today(tk, TRADE_DATE):
            _warn_stale_tick_once(code, tk)
            continue
        _check_clock_drift(tk, TRADE_DATE)
        last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
        open_px = _safe_pos_float(tk.get("open"), 0.0)
        if last_px <= 0.0 and open_px <= 0.0:
            continue

        ref = SELL_BASKET_REF.get(code) if isinstance(SELL_BASKET_REF, dict) else {}
        if not isinstance(ref, dict):
            ref = {}
        pre_close = _safe_pos_float(ref.get("pre_close"), 0.0) or _safe_pos_float(tk.get("lastClose"), 0.0)
        dt_floor = _calc_dt_px(code, pre_close)

        if (not DRY_RUN) and (not slot["sell_active"]):
            has_bs_rec, ok_bs_rec = _has_order_with_statuses_safe(code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
            if not ok_bs_rec:
                continue
            if has_bs_rec:
                slot["sell_active"] = True
                if slot["sell_attempts"] == 0:
                    slot["sell_attempts"] = 1
                if slot["sell_last_ts"] == 0:
                    slot["sell_last_ts"] = _trading_now_sec()
                if not slot["sell_reason"]:
                    slot["sell_reason"] = "重启恢复篮子在途卖单"

        if slot["sell_active"]:
            _maintain_active_sell_slot(ContextInfo, slot, code, tk, dt_floor, hhmmss, pre_close)
            continue

        if SELL_BASKET_MODE == "OPEN_CLEAR":
            bench = open_px if (hhmmss < 93000 and open_px > 0.0) else (last_px if last_px > 0.0 else open_px)
            pre_px = _calc_safe_sell_px_from_bench(bench, dt_floor) if hhmmss < 93000 else _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
            _trigger_sell_chase_slot(ContextInfo, slot, code, tk, dt_floor,
                                     "反攻冲突09:25一键全清让路 {0}".format(code), pre_px, pre_close)
        elif SELL_BASKET_MODE == "CLOSE_CLEAR" and 145500 <= hhmmss < 145958:
            if last_px <= 0.0:
                continue
            _trigger_sell_chase_slot(ContextInfo, slot, code, tk, dt_floor,
                                     "反攻第5日14:55尾盘全清 {0}".format(code), None, pre_close)


def _is_swap_cleared_and_settled(ContextInfo):
    """
    P1.4 + P2.4 + R3:
      - 覆盖任意有效 SELL_CODE / SELL_BASKET: 只要还有任何旧仓未归零或持仓查询异常, 禁止开新单
      - 旧仓全部归零后, 核对资金真正回笼或满 12秒/2秒结算缓冲, 防微竞态拿零头下单
    """
    sell_codes = _get_all_sell_codes()
    if not sell_codes:
        return True

    if (not DRY_RUN) and (not _is_account_online(ContextInfo)):
        _G_STATE["swap_zero_streak"] = 0
        _G_STATE["swap_cleared_ts"] = 0
        if not _G_STATE.get("swap_offline_warned"):
            _G_STATE["swap_offline_warned"] = True
            _log("WARN 换仓门禁检测到账户断线/未在线(ACCOUNT为空或未命中{0}), 暂缓买入新单".format(ACCOUNT_ID))
        return False
    _G_STATE["swap_offline_warned"] = False

    rem_list = []
    ticks = None
    curr_est = 0.0
    swap_peaks = _G_STATE.setdefault("swap_peak_pos", {})
    for code in sell_codes:
        tot_old, can_old, pos_ok = _get_pos_volumes_safe(code)
        if not pos_ok:
            _G_STATE["swap_zero_streak"] = 0
            _G_STATE["swap_cleared_ts"] = 0
            return False
        if tot_old > 0 or can_old > 0:
            _G_STATE["swap_saw_old_pos"] = True
            if tot_old > int(swap_peaks.get(code, 0)):
                swap_peaks[code] = tot_old
            bmap = _G_STATE.setdefault("swap_base_sold_vol", {})
            if (not DRY_RUN) and (code in bmap) and (bmap[code] is None):
                sv_sw, sv_sw_ok = _get_sold_vol_safe(code)
                if sv_sw_ok:
                    bmap[code] = sv_sw
            rem_list.append("{0}:{1}".format(code, tot_old))
            if ticks is None:
                ticks = _get_ticks_safe(ContextInfo, sell_codes)
            tk = _get_tick_dict(ticks, code)
            if tk and (not _is_tick_fresh_today(tk, TRADE_DATE)):
                tk = None
            tk = tk or {}
            px = (
                _safe_pos_float(tk.get("lastPrice"), 0.0)
                or _safe_pos_float(tk.get("open"), 0.0)
                or _safe_pos_float(tk.get("lastClose"), 0.0)
            )
            if px > 0.0:
                curr_est += tot_old * px
    if curr_est > _G_STATE["swap_old_est_proceeds"]:
        _G_STATE["swap_old_est_proceeds"] = curr_est

    if rem_list:
        _G_STATE["swap_zero_streak"] = 0
        _G_STATE["swap_cleared_ts"] = 0
        if not _G_STATE["wait_swap_logged"]:
            _G_STATE["wait_swap_logged"] = True
            _log("无缝换仓等待中: 旧仓尚余 [{0}] 未清零, 暂缓买入新单".format(", ".join(rem_list)))
        return False

    if DRY_RUN:
        return True

    _G_STATE["swap_zero_streak"] = int(_G_STATE.get("swap_zero_streak", 0)) + 1
    all_deal_covered = False
    if _G_STATE["swap_saw_old_pos"]:
        base_map = _G_STATE.get("swap_base_sold_vol", {})
        has_peak = False
        ok_all = True
        for c in sell_codes:
            pk = int(swap_peaks.get(c, 0))
            if pk > 0:
                has_peak = True
                raw_bv = base_map.get(c, 0)
                if raw_bv is None:
                    ok_all = False
                    break
                sv, q_ok = _get_sold_vol_safe(c)
                if (not q_ok) or ((sv - int(raw_bv)) < pk):
                    ok_all = False
                    break
        if has_peak and ok_all:
            all_deal_covered = True

    if (not all_deal_covered) and _G_STATE["swap_zero_streak"] < 2:
        if _G_STATE["swap_zero_streak"] == 1:
            _log("WARN 换仓门禁旧仓首帧归零(连续1/2次在线确认中, 防闪断单帧误放行)")
        return False

    if not _G_STATE["swap_saw_old_pos"]:
        return True

    now_s = _trading_now_sec()
    if _G_STATE["swap_cleared_ts"] == 0:
        _G_STATE["swap_cleared_ts"] = now_s

    avail = _get_avail_cash()
    expected = _G_STATE["init_avail_cash"] + 0.80 * _G_STATE["swap_old_est_proceeds"]
    cash_arrived = (_G_STATE["swap_old_est_proceeds"] > 0.0) and (avail >= expected)
    need_wait_limit = 12 if expected > (_G_STATE["init_avail_cash"] + 1000.0) else 2
    buf_elapsed = (now_s - _G_STATE["swap_cleared_ts"]) >= need_wait_limit
    if cash_arrived or buf_elapsed:
        return True

    if not _G_STATE["swap_cash_wait_logged"]:
        _G_STATE["swap_cash_wait_logged"] = True
        _log("旧仓刚归零, 等待卖出资金回笼确认(当前={0:.2f}, 预期>={1:.2f}或{2}秒缓冲)".format(
            avail, expected, need_wait_limit))
    return False


def _check_buy_slot_health(ContextInfo, slot, stock_code, hhmmss, cancel_hhmm, tk=None, is_basket=False):
    """P0.1+R2+R4: 买入委托核查57/54重发(保险A) + 09:30:03冲超+1.5%预埋单撤追补单(保险B); 部成55绝不漏撤"""
    if slot["canceled"] or slot["done"]:
        return
    if hhmmss < 93000 or hhmmss >= cancel_hhmm * 100:
        return

    now_tsec = _trading_now_sec()

    # 保险B等待撤单解冻阶段: 确认在线且原预埋单完全离开活跃态(53/54/56), 扣减已成股数/金额且确认资金解冻后再补追
    if slot["chase_pending"]:
        if DRY_RUN:
            slot["chase_pending"] = False
            return
        if not _is_account_online(ContextInfo):
            return
        has_live, ord_ok = _has_order_with_statuses_safe(stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        tot_new, _, pos_ok = _get_pos_volumes_safe(stock_code)
        if (not ord_ok) or (not pos_ok):
            return
        if has_live:
            if (now_tsec - slot["chase_ts"] >= 2) and hhmmss < 145700 and slot["chase_cancel_retry"] < 3:
                has_can_cp, ok_can_cp = _has_order_with_statuses_safe(stock_code, BUY_TAG, _CANCELABLE_STATUSES)
                if ok_can_cp and has_can_cp:
                    _cancel_orders(ContextInfo, stock_code, BUY_TAG)
                    slot["chase_cancel_retry"] += 1
                    slot["chase_ts"] = now_tsec
            return
        ok_p, filled_shares, filled_amt, term_keys = _inspect_buy_filled_progress(
            stock_code, BUY_TAG, slot["pre_bury_px"])
        if not ok_p:
            return
        if (len(term_keys) == 0) and (tot_new == 0):
            return
        if filled_shares == 0 and tot_new > 0:
            filled_shares = tot_new
            filled_amt = float(tot_new) * _safe_pos_float(slot["pre_bury_px"], 0.0)
        elif tot_new > filled_shares:
            filled_amt += float(tot_new - filled_shares) * _safe_pos_float(slot["pre_bury_px"], 0.0)
            filled_shares = tot_new
        if slot["pre_bury_shares"] > 0 and filled_shares >= slot["pre_bury_shares"]:
            for k in term_keys:
                slot["handled_oids"][k] = True
            slot["filled_amt_acc"] = filled_amt
            slot["pre_chase_filled"] = filled_shares
            slot["committed_cash"] = filled_amt
            slot["chase_pending"] = False
            slot["done"] = True
            _log("双保险B撤追期间预埋单已全成({0}股), 无需补追: {1}".format(filled_shares, stock_code))
            return
        rem_budget = max(0.0, slot["pre_bury_budget"] - filled_amt) if slot["pre_bury_budget"] > 0.0 else 0.0
        rem_fixed = 0
        if (not is_basket) and BUY_FIXED_SHARES > 0:
            rem_fixed = max(0, int(BUY_FIXED_SHARES) - int(filled_shares))
            if rem_fixed <= 0:
                for k in term_keys:
                    slot["handled_oids"][k] = True
                slot["filled_amt_acc"] = filled_amt
                slot["pre_chase_filled"] = filled_shares
                slot["committed_cash"] = filled_amt
                slot["chase_pending"] = False
                slot["done"] = True
                return
        elif (is_basket or BUY_FIXED_SHARES == 0) and slot["pre_bury_budget"] > 0.0 and rem_budget <= 0.0:
            for k in term_keys:
                slot["handled_oids"][k] = True
            slot["filled_amt_acc"] = filled_amt
            slot["pre_chase_filled"] = filled_shares
            slot["committed_cash"] = filled_amt
            slot["chase_pending"] = False
            slot["done"] = True
            return

        # 资金解冻微延迟保护: 委托刚变54但m_dAvailable尚未返还时, 最多等待5秒让资金回笼
        min_lot = 200 if _is_star_market(stock_code) else 100
        ref_px = _safe_pos_float(slot.get("pre_bury_px"), 0.0) or _safe_pos_float(slot.get("open_ref_px"), 0.0)
        if isinstance(tk, dict):
            ask1_tk = _first_pos(tk.get("askPrice"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            if ask1_tk > 0.0:
                ref_px = ask1_tk
        need_min_cash = float(min_lot) * ref_px * 1.005 if ref_px > 0.0 else 0.0
        can_theo_lot = (rem_fixed >= min_lot) if ((not is_basket) and BUY_FIXED_SHARES > 0) else (
            (rem_budget <= 0.0) or (rem_budget >= need_min_cash)
        )
        if can_theo_lot and need_min_cash > 0.0:
            target_cash = need_min_cash
            if (not is_basket) and BUY_FIXED_SHARES > 0:
                target_cash = max(need_min_cash, float(rem_fixed) * ref_px * 1.005)
            elif rem_budget > 0.0:
                target_cash = max(need_min_cash, rem_budget * 0.98)
                if is_basket and _G_STATE.get("basket_ref_avail", 0.0) > 0.0:
                    other_c = 0.0
                    for oc, os_slot in _G_STATE.get("buy_basket", {}).items():
                        if oc != stock_code and (os_slot["sent"] or os_slot["chase_pending"] or os_slot["chase_mode"]) and (not os_slot["canceled"]):
                            other_c += _safe_nonneg_float(os_slot.get("committed_cash"), 0.0)
                    exp_b = max(need_min_cash, (_G_STATE["basket_ref_avail"] - other_c) * 0.98)
                    target_cash = min(target_cash, exp_b)
            cur_avail = _get_avail_cash()
            if cur_avail < target_cash:
                if slot.get("chase_thaw_ts", 0) == 0:
                    slot["chase_thaw_ts"] = now_tsec
                    return
                if now_tsec - int(slot.get("chase_thaw_ts", 0)) < 5:
                    return

        for k in term_keys:
            slot["handled_oids"][k] = True
        slot["filled_amt_acc"] = filled_amt
        slot["pre_chase_filled"] = filled_shares
        slot["committed_cash"] = filled_amt
        slot["chase_pending"] = False
        slot["chase_rem_fixed"] = rem_fixed
        slot["chase_rem_budget"] = rem_budget
        slot["chase_mode"] = True
        slot["sent"] = False
        slot["order_error_pending"] = False
        slot["skip_warned"] = False
        _log("双保险B撤单解冻完成(已成{0}股/{1:.2f}元), 立即按实时盘口补追剩余: {2}".format(
            filled_shares, filled_amt, stock_code))
        return

    if not slot["sent"]:
        return

    if DRY_RUN:
        if slot["pre_buried"] and (not slot["chase_used"]) and hhmmss >= 93003 and hhmmss < 145700 and isinstance(tk, dict):
            open_ref = slot["open_ref_px"]
            max_ok = _round2(open_ref * (1.0 + slot["max_chase_pct"] / 100.0)) if open_ref > 0.0 else 0.0
            ask1 = _first_pos(tk.get("askPrice"), 0.0)
            last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
            eff_ask = ask1 if ask1 > 0.0 else last_px
            if slot["pre_bury_px"] > 0.0 and max_ok > slot["pre_bury_px"] and eff_ask > slot["pre_bury_px"] + 0.005 and eff_ask <= max_ok:
                slot["chase_used"] = True
                eff_cap = slot["limit_px"]
                if eff_cap <= 0.0:
                    lc = _safe_pos_float(tk.get("lastClose"), 0.0)
                    if lc > 0.0:
                        eff_cap = _calc_zt_px(stock_code, lc)
                cage_px = min(_calc_cage_buy_px(tk, eff_cap), max_ok)
                if eff_cap > 0.0:
                    cage_px = min(cage_px, _round2(eff_cap))
                _log("[DRY_RUN演练撤单] {0} 触发09:30双保险B: ask1={1:.2f}>预埋{2:.2f}(<=上限{3:.2f}), 模拟撤预埋并改按笼子{4:.2f}补追".format(
                    stock_code, eff_ask, slot["pre_bury_px"], max_ok, cage_px))
        return

    if now_tsec - slot["sent_ts"] < 2:
        return

    has_live, ord_ok = _has_order_with_statuses_safe(stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
    tot_new, _, pos_ok = _get_pos_volumes_safe(stock_code)
    if (not ord_ok) or (not pos_ok):
        return
    if has_live:
        # 保险B: 09:26预埋单在09:30:03仍未成(50/55), 且实时ask1冲超预埋价但仍在容忍区内 -> 最多撤追1次
        if slot["pre_buried"] and (not slot["chase_used"]) and hhmmss >= 93003 and hhmmss < 145700 and isinstance(tk, dict):
            open_ref = slot["open_ref_px"]
            max_ok = _round2(open_ref * (1.0 + slot["max_chase_pct"] / 100.0)) if open_ref > 0.0 else 0.0
            ask1 = _first_pos(tk.get("askPrice"), 0.0)
            last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
            eff_ask = ask1 if ask1 > 0.0 else last_px
            if slot["pre_bury_px"] > 0.0 and max_ok > slot["pre_bury_px"] and eff_ask > slot["pre_bury_px"] + 0.005 and eff_ask <= max_ok:
                has_can, ok_can = _has_order_with_statuses_safe(stock_code, BUY_TAG, _CANCELABLE_STATUSES)
                if ok_can and has_can:
                    _cancel_orders(ContextInfo, stock_code, BUY_TAG)
                    slot["chase_used"] = True
                    slot["chase_pending"] = True
                    slot["chase_ts"] = now_tsec
                    slot["chase_cancel_retry"] = 0
                    _log("触发09:30双保险B! {0} 开盘冲超预埋价({1:.2f}>{2:.2f}, 仍在容忍上限{3:.2f}内), 撤未成单后按实时盘口补追".format(
                        stock_code, eff_ask, slot["pre_bury_px"], max_ok))
        return

    active_cnt, rej_keys, can_keys = _inspect_orders(stock_code, BUY_TAG, slot["handled_oids"])
    if active_cnt > 0:
        has_still_live, ok_sl2 = _has_order_with_statuses_safe(
            stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES
        )
        if ok_sl2 and (not has_still_live):
            slot["done"] = True
            slot["order_error_pending"] = False
        return
    bad_keys = rej_keys + can_keys
    if not bad_keys:
        if (not slot["chase_mode"]) and tot_new > 0:
            slot["done"] = True
            slot["order_error_pending"] = False
        elif slot["chase_mode"] and tot_new > slot["pre_chase_filled"]:
            slot["done"] = True
            slot["order_error_pending"] = False
        elif slot.get("order_error_pending"):
            if now_tsec - int(slot.get("order_error_ts", 0)) < 2:
                return
            slot["order_error_pending"] = False
            prev_c = _safe_nonneg_float(slot.get("committed_cash"), 0.0)
            base_c = slot["filled_amt_acc"] if slot["chase_mode"] else 0.0
            unfreeze_c = max(0.0, prev_c - base_c)
            slot["committed_cash"] = base_c
            if slot["send_err_cnt"] < 5 and (not slot["done"]):
                slot["sent"] = False
                slot["pre_buried"] = False
                if unfreeze_c > 0.0:
                    slot["retry_thaw_need"] = unfreeze_c
                    slot["retry_thaw_ts"] = 0
                _log("买入委托遭柜台预检拒单(orderError), 2秒退避后解锁第{0}/5次受控重发: {1}".format(
                    slot["send_err_cnt"], stock_code))
        return
    for k in bad_keys:
        slot["handled_oids"][k] = True
    prev_c = _safe_nonneg_float(slot.get("committed_cash"), 0.0)
    base_c = slot["filled_amt_acc"] if slot["chase_mode"] else 0.0
    unfreeze_c = max(0.0, prev_c - base_c)
    slot["committed_cash"] = base_c
    if (not slot["chase_mode"]) and tot_new > 0:
        slot["done"] = True
        return
    slot["order_error_pending"] = False
    if slot["retry_cnt"] < 2:
        slot["retry_cnt"] += 1
        slot["sent"] = False
        slot["pre_buried"] = False
        if unfreeze_c > 0.0:
            slot["retry_thaw_need"] = unfreeze_c
            slot["retry_thaw_ts"] = 0
        kind = "废单57" if rej_keys else "意外撤单54"
        _log("买入委托异常({0}), 解锁第{1}/2次按实时盘口重发: {2}".format(
            kind, slot["retry_cnt"], stock_code))
    else:
        slot["done"] = True
        slot["retry_exhausted"] = True
        _log("买入委托异常且已达最大重试次数(2次), 停止重发防死循环: {0}".format(stock_code))


def _record_buy_send_err(slot, stock_code):
    slot["send_err_cnt"] += 1
    slot["last_err_ts"] = _trading_now_sec()
    if slot["send_err_cnt"] >= 5:
        slot["done"] = True
        slot["retry_exhausted"] = True
        _log("ERR 买单连续5次发单异常/失败, 停止重试防刷屏: {0}".format(stock_code))


def _should_stop_chase_on_zero_shares(stock_code, cash_budget, lim_px, max_cash_cap, fixed_shares, theoretical_cap):
    if fixed_shares > 0:
        theo_sh, _ = _calc_buy_shares(stock_code, max(cash_budget, 1e12), lim_px, 1.0, max_cash_cap, fixed_shares)
        return theo_sh <= 0
    theo_avail = _safe_pos_float(theoretical_cap, 0.0)
    if theo_avail > 0.0:
        theo_sh, _ = _calc_buy_shares(stock_code, theo_avail, lim_px, 1.0, max_cash_cap, 0)
        return theo_sh <= 0
    return False


def _execute_open_direct_for_slot(ContextInfo, slot, stock_code, open_ref_px, limit_px, max_chase_pct,
                                  cash_budget, cash_ratio_arg, max_cash_cap, fixed_shares, hhmmss, tk, label,
                                  theoretical_cap=None):
    """共用的直买执行核心: 支持 09:26黄金+1.5%预埋(默认) / 09:30实时 / 保险B补追, 硬拦截 open_ref<=0 与一字涨停"""
    if slot["send_err_cnt"] >= 5:
        return False
    if slot["send_err_cnt"] > 0 and (_trading_now_sec() - slot["last_err_ts"] < 2):
        return False

    open_ref_px = _safe_pos_float(open_ref_px, 0.0)
    limit_px = _safe_pos_float(limit_px, 0.0)
    if open_ref_px <= 0.0:
        if not slot["ref_warned"]:
            slot["ref_warned"] = True
            _log("HARD BLOCK {0}: 漏填开盘参考价(open_ref<=0), 严禁退回按涨停价盲买!".format(stock_code))
        return False

    eff_lim_cap = limit_px
    if eff_lim_cap <= 0.0 and isinstance(tk, dict):
        lc = _safe_pos_float(tk.get("lastClose"), 0.0)
        if lc > 0.0:
            eff_lim_cap = _calc_zt_px(stock_code, lc)

    if eff_lim_cap > 0.0 and open_ref_px >= _round2(eff_lim_cap) - 0.005:
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("SKIP {0} {1}: 开盘即一字涨停(open={2:.2f}>=zt={3:.2f}), 按规则跳过".format(
                label, stock_code, open_ref_px, eff_lim_cap))
        if BUY_MODE == "BASKET":
            slot["done"] = True
        return False

    if hhmmss < 93000:
        if not BUY_OPEN_PRE_BURY:
            if not slot["pre_bury_logged"]:
                slot["pre_bury_logged"] = True
                _log("等待09:30:00开盘按实时ask1下单 (BUY_OPEN_PRE_BURY=False): {0}".format(stock_code))
            return False
        lim_px = _calc_pre_bury_buy_px(open_ref_px, eff_lim_cap, max_chase_pct)
        shares, msg = _calc_buy_shares(stock_code, cash_budget, lim_px, cash_ratio_arg, max_cash_cap, fixed_shares)
        if shares <= 0:
            if not slot["skip_warned"]:
                slot["skip_warned"] = True
                _log("SKIP {0}: {1}".format(label, msg))
            return False
        eff_cr_arg = 1.0 if fixed_shares > 0 else min(1.0, _safe_pos_float(cash_ratio_arg, 1.0))
        eff_budget = _safe_pos_float(cash_budget, 0.0) * eff_cr_arg
        if _safe_pos_float(max_cash_cap, 0.0) > 0.0:
            eff_budget = min(eff_budget, _safe_pos_float(max_cash_cap, 0.0))
        _log("09:26黄金预埋{0} | 可用={1:.2f} 限价={2:.2f}(+1.5%/+0.06甜点) 股数={3}".format(
            label, cash_budget, lim_px, shares))
        if _send_order(ContextInfo, True, stock_code, lim_px, shares, "09:26黄金预埋{0}".format(label), tag=BUY_TAG):
            slot["sent"] = True
            slot["sent_ts"] = _trading_now_sec()
            slot["committed_cash"] = _calc_order_commit_cash(shares, lim_px)
            slot["pre_buried"] = True
            slot["pre_bury_px"] = lim_px
            slot["pre_bury_shares"] = shares
            slot["pre_bury_budget"] = eff_budget
            slot["open_ref_px"] = open_ref_px
            slot["max_chase_pct"] = max_chase_pct
            slot["limit_px"] = eff_lim_cap
            return True
        _record_buy_send_err(slot, stock_code)
        return False

    if not isinstance(tk, dict):
        return False
    last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
    if last_px <= 0.0:
        return False
    eff_lim_cap = limit_px
    if eff_lim_cap <= 0.0:
        lc = _safe_pos_float(tk.get("lastClose"), 0.0)
        if lc > 0.0:
            eff_lim_cap = _calc_zt_px(stock_code, lc)
    if eff_lim_cap > 0.0 and open_ref_px >= _round2(eff_lim_cap) - 0.005:
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("SKIP {0} {1}: 开盘即一字涨停(open={2:.2f}>=zt={3:.2f}), 按规则跳过".format(
                label, stock_code, open_ref_px, eff_lim_cap))
        if BUY_MODE == "BASKET":
            slot["done"] = True
        return False
    max_ok_px = _round2(open_ref_px * (1.0 + max_chase_pct / 100.0))
    ask1 = _first_pos(tk.get("askPrice"), 0.0) or last_px
    if ask1 > max_ok_px:
        lim_px = min(max_ok_px, _round2(eff_lim_cap)) if eff_lim_cap > 0.0 else max_ok_px
        shares, msg = _calc_buy_shares(stock_code, cash_budget, lim_px, cash_ratio_arg, max_cash_cap, fixed_shares)
        if shares <= 0:
            if not slot["skip_warned"]:
                slot["skip_warned"] = True
                _log("SKIP {0}: {1}".format(label, msg))
            if slot["chase_mode"] and _should_stop_chase_on_zero_shares(
                stock_code, cash_budget, lim_px, max_cash_cap, fixed_shares, theoretical_cap
            ):
                slot["done"] = True
            return False
        _log("急拉超+{0:.1f}%({1:.2f}>{2:.2f}), {3}挂上限等回踩 限价={4:.2f} 股数={5}".format(
            max_chase_pct, ask1, max_ok_px, label, lim_px, shares))
        base_c = slot["filled_amt_acc"] if slot["chase_mode"] else 0.0
        if _send_order(ContextInfo, True, stock_code, lim_px, shares,
                       "09:30{0}超容忍挂等回踩(上限+{1:.1f}%)".format(label, max_chase_pct), tag=BUY_TAG):
            slot["sent"] = True
            slot["sent_ts"] = _trading_now_sec()
            slot["committed_cash"] = base_c + _calc_order_commit_cash(shares, lim_px)
            return True
        _record_buy_send_err(slot, stock_code)
        return False

    cage_px = _calc_cage_buy_px(tk, eff_lim_cap)
    lim_px = min(cage_px, max_ok_px)
    if eff_lim_cap > 0.0:
        lim_px = min(lim_px, _round2(eff_lim_cap))
    shares, msg = _calc_buy_shares(stock_code, cash_budget, lim_px, cash_ratio_arg, max_cash_cap, fixed_shares)
    if shares <= 0:
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("SKIP {0}: {1}".format(label, msg))
        if slot["chase_mode"] and _should_stop_chase_on_zero_shares(
            stock_code, cash_budget, lim_px, max_cash_cap, fixed_shares, theoretical_cap
        ):
            slot["done"] = True
        return False
    _log("09:30{0} | ask1={1:.2f}<=上限{2:.2f} | 买入限价={3:.2f} 股数={4}".format(
        label, ask1, max_ok_px, lim_px, shares))
    base_c = slot["filled_amt_acc"] if slot["chase_mode"] else 0.0
    if _send_order(ContextInfo, True, stock_code, lim_px, shares,
                   "09:30{0}笼子顶格扫入(ask1={1:.2f})".format(label, ask1), tag=BUY_TAG):
        slot["sent"] = True
        slot["sent_ts"] = _trading_now_sec()
        slot["committed_cash"] = base_c + _calc_order_commit_cash(shares, lim_px)
        return True
    _record_buy_send_err(slot, stock_code)
    return False


def _effective_min_cash():
    if BUY_FIXED_SHARES > 0:
        return 0.0
    if BUY_MAX_CASH > 0.0:
        return min(BUY_MIN_CASH, BUY_MAX_CASH * 0.5)
    return BUY_MIN_CASH


def _try_cancel_timeout_buy(ContextInfo, slot, code, cancel_hhmm, hhmmss, label):
    """R6-P0-2: 超时买单撤单门禁 : 仅当确认在线且查单成功(无活单或撤单成功)才置 canceled=True, 防断线遗留活单"""
    if DRY_RUN:
        if hhmmss >= 145700:
            _log("14:57收盘集合竞价禁撤期, 跳过买单超时撤单: {0}".format(code))
        elif slot["sent"] or slot["chase_pending"]:
            _log("[DRY_RUN演练超时撤单] {0} 已到{1}截止时间 {2}, 模拟撤单".format(code, label, cancel_hhmm))
        else:
            _log("{0}已过截止时间 {1}, 自动放弃未触发买单 {2}".format(label, cancel_hhmm, code))
        slot["canceled"] = True
        slot["chase_pending"] = False
        return True
    if hhmmss >= 145700:
        _log("14:57收盘集合竞价禁撤期, 跳过买单超时撤单: {0}".format(code))
        slot["canceled"] = True
        slot["chase_pending"] = False
        return True
    if not _is_account_online(ContextInfo):
        return False
    has_live_b, ord_ok = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_ORDER_STATUSES)
    has_unk_b, ord_ok_u = _has_order_with_statuses_safe(code, BUY_TAG, (255,))
    if (not ord_ok) or (not ord_ok_u):
        return False
    if has_live_b:
        c = _cancel_orders(ContextInfo, code, BUY_TAG)
        if c <= 0:
            return False
        _log("已过截止时间 {0} 触发{1}买单超时撤单({2}笔): {3}".format(cancel_hhmm, label, c, code))
        if has_unk_b:
            _log("WARN {0}过截止时间 {1} 遇未知状态255委托, 暂缓放弃等待柜台明确状态: {2}".format(label, cancel_hhmm, code))
            return False
    elif has_unk_b:
        _log("WARN {0}过截止时间 {1} 遇未知状态255委托, 暂缓放弃等待柜台明确状态: {2}".format(label, cancel_hhmm, code))
        return False
    else:
        _log("{0}已过截止时间 {1}, 自动放弃未触发买单 {2}".format(label, cancel_hhmm, code))
    slot["canceled"] = True
    slot["chase_pending"] = False
    return True


def _check_buy_single(ContextInfo, hhmmss, cancel_hhmm):
    slot = _get_buy_slot(BUY_CODE, is_basket=False)
    tk_buy = None
    if BUY_MODE == "OPEN_DIRECT" and hhmmss >= 92530:
        if slot["sent"] or (not slot["done"] and not slot["canceled"] and not slot["chase_pending"]):
            ticks = _get_ticks_safe(ContextInfo, [BUY_CODE])
            tk_buy = _get_tick_dict(ticks, BUY_CODE)
            if tk_buy:
                if not _is_tick_fresh_today(tk_buy, TRADE_DATE):
                    _warn_stale_tick_once(BUY_CODE, tk_buy)
                    tk_buy = None
                else:
                    _check_clock_drift(tk_buy, TRADE_DATE)
    _check_buy_slot_health(ContextInfo, slot, BUY_CODE, hhmmss, cancel_hhmm, tk=tk_buy, is_basket=False)
    if slot["sent"] or slot["done"] or slot["canceled"] or slot["chase_pending"]:
        return
    if hhmmss >= cancel_hhmm * 100:
        _try_cancel_timeout_buy(ContextInfo, slot, BUY_CODE, cancel_hhmm, hhmmss, "买入")
        return
    if not _is_swap_cleared_and_settled(ContextInfo):
        return
    if BUY_MODE == "BREAKOUT" and hhmmss < 93000:
        return

    avail = _get_avail_cash()
    if (not DRY_RUN) and _safe_pos_float(slot.get("retry_thaw_need"), 0.0) > 0.0:
        exp_thaw = slot["retry_thaw_need"]
        if slot["chase_mode"] and slot["chase_rem_budget"] > 0.0:
            exp_thaw = min(exp_thaw, slot["chase_rem_budget"])
        if BUY_MAX_CASH > 0.0:
            exp_thaw = min(exp_thaw, BUY_MAX_CASH)
        eff_cr = BUY_CASH_RATIO if ((not slot["chase_mode"]) and BUY_FIXED_SHARES == 0 and BUY_CASH_RATIO > 0.0) else 1.0
        if avail < (exp_thaw * 0.95) / eff_cr:
            now_tw = _trading_now_sec()
            if int(slot.get("retry_thaw_ts", 0)) == 0:
                slot["retry_thaw_ts"] = now_tw
                return
            if now_tw - int(slot.get("retry_thaw_ts", 0)) < 5:
                return
        slot["retry_thaw_need"] = 0.0
        slot["retry_thaw_ts"] = 0
    if not slot["chase_mode"]:
        min_cash = _effective_min_cash()
        if avail < min_cash:
            if not _G_STATE["wait_cash_logged"]:
                _G_STATE["wait_cash_logged"] = True
                _log("等待资金到位: 可用资金={0:.2f} < 门槛 {1:.2f}, 暂不买入 {2}".format(
                    avail, min_cash, BUY_CODE))
            return

    tot_new, _, pos_ok = _get_pos_volumes_safe(BUY_CODE)
    if (not DRY_RUN):
        has_live_b, ord_ok1 = _has_order_with_statuses_safe(BUY_CODE, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        has_any_b, ord_ok2 = _has_order_with_statuses_safe(BUY_CODE, BUY_TAG, _ACTIVE_OR_FILLED_STATUSES)
        if (not pos_ok) or (not ord_ok1) or (not ord_ok2):
            _log("WARN 查询柜台持仓/委托失败, 暂缓买单防重单: {0}".format(BUY_CODE))
            return
        if has_live_b:
            slot["sent"] = True
            slot["sent_ts"] = _trading_now_sec()
            if slot["committed_cash"] <= 0.0:
                slot["committed_cash"] = _inspect_live_buy_commit_cash(BUY_CODE, BUY_TAG)
            _log("柜台防重单接管在途买单: {0} 已有活跃买入委托, 保留撤单与状态监测".format(BUY_CODE))
            return
        if (not slot["chase_mode"]) and (has_any_b or tot_new > 0):
            slot["sent"] = True
            slot["done"] = True
            _log("柜台防重单拦截: {0} 今日已有买入委托或已持仓".format(BUY_CODE))
            return

    if BUY_MODE == "OPEN_DIRECT":
        if slot["chase_mode"]:
            eff_avail = min(avail, slot["chase_rem_budget"]) if slot["chase_rem_budget"] > 0.0 else avail
            eff_max_c = max(0.0, BUY_MAX_CASH - slot["filled_amt_acc"]) if BUY_MAX_CASH > 0.0 else 0.0
            _execute_open_direct_for_slot(
                ContextInfo, slot, BUY_CODE, BUY_OPEN_REF_PX, BUY_LIMIT_PX,
                BUY_OPEN_MAX_CHASE_PCT, eff_avail, 1.0, eff_max_c, slot["chase_rem_fixed"], hhmmss, tk_buy, "双保险补追",
                theoretical_cap=slot["chase_rem_budget"]
            )
        else:
            _execute_open_direct_for_slot(
                ContextInfo, slot, BUY_CODE, BUY_OPEN_REF_PX, BUY_LIMIT_PX,
                BUY_OPEN_MAX_CHASE_PCT, avail, BUY_CASH_RATIO, BUY_MAX_CASH, BUY_FIXED_SHARES, hhmmss, tk_buy, "直买"
            )
    elif BUY_MODE == "BREAKOUT":
        if slot["send_err_cnt"] >= 5:
            return
        if slot["send_err_cnt"] > 0 and (_trading_now_sec() - slot["last_err_ts"] < 2):
            return
        if BUY_TRIGGER_PX <= 0.0:
            if not slot["ref_warned"]:
                slot["ref_warned"] = True
                _log("SKIP BREAKOUT {0}: BUY_TRIGGER_PX<=0 无效".format(BUY_CODE))
            return
        ticks = _get_ticks_safe(ContextInfo, [BUY_CODE])
        tk = _get_tick_dict(ticks, BUY_CODE)
        if not tk:
            return
        if not _is_tick_fresh_today(tk, TRADE_DATE):
            _warn_stale_tick_once(BUY_CODE, tk)
            return
        _check_clock_drift(tk, TRADE_DATE)
        last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
        if last_px <= 0.0:
            return
        if last_px >= BUY_TRIGGER_PX:
            eff_lim = _safe_pos_float(BUY_LIMIT_PX, 0.0)
            if eff_lim <= 0.0:
                lc = _safe_pos_float(tk.get("lastClose"), 0.0)
                if lc > 0.0:
                    eff_lim = _calc_zt_px(BUY_CODE, lc)
            cage_px = _calc_cage_buy_px(tk, eff_lim)
            shares, msg = _calc_buy_shares(BUY_CODE, avail, cage_px, BUY_CASH_RATIO, BUY_MAX_CASH, BUY_FIXED_SHARES)
            if shares <= 0:
                if not slot["skip_warned"]:
                    slot["skip_warned"] = True
                    _log("SKIP BREAKOUT {0}: {1}".format(BUY_CODE, msg))
                return
            _log("突破触发! {0} last={1:.2f}>={2:.2f} | 可用={3:.2f} 笼子顶格买价={4:.2f} 股数={5}".format(
                BUY_CODE, last_px, BUY_TRIGGER_PX, avail, cage_px, shares))
            if _send_order(ContextInfo, True, BUY_CODE, cage_px, shares,
                           "盘中突破2%笼子顶格扫板 last={0:.2f}>={1:.2f}".format(last_px, BUY_TRIGGER_PX),
                           tag=BUY_TAG):
                slot["sent"] = True
                slot["sent_ts"] = _trading_now_sec()
                slot["committed_cash"] = _calc_order_commit_cash(shares, cage_px)
            else:
                _record_buy_send_err(slot, BUY_CODE)


def _check_buy_basket(ContextInfo, hhmmss, cancel_hhmm):
    """P0.6+R2+R4: V23.0 第8策略反攻 Top 3 等权 1/N 并行独立状态机买入(含09:26预埋/双保险与异步扣减)"""
    codes = []
    seen_b = {}
    for c in (BUY_BASKET or []):
        if c and (c not in seen_b):
            codes.append(c)
            seen_b[c] = True
    if not codes:
        return

    raw_ticks = _get_ticks_safe(ContextInfo, codes) if hhmmss >= 92530 else {}
    ticks = {}
    for code in codes:
        tk_item = _get_tick_dict(raw_ticks, code)
        if tk_item:
            if not _is_tick_fresh_today(tk_item, TRADE_DATE):
                _warn_stale_tick_once(code, tk_item)
            else:
                _check_clock_drift(tk_item, TRADE_DATE)
                ticks[code] = tk_item
    for code in codes:
        slot = _get_buy_slot(code, is_basket=True)
        _check_buy_slot_health(ContextInfo, slot, code, hhmmss, cancel_hhmm, tk=_get_tick_dict(ticks, code), is_basket=True)
        if (not slot["sent"]) and (not slot["chase_pending"]) and (not slot["canceled"]) and (not slot["done"]) and hhmmss >= cancel_hhmm * 100:
            _try_cancel_timeout_buy(ContextInfo, slot, code, cancel_hhmm, hhmmss, "反攻篮子")

    if hhmmss >= cancel_hhmm * 100:
        return
    if not _is_swap_cleared_and_settled(ContextInfo):
        return
    if (not BUY_OPEN_PRE_BURY) and hhmmss < 93000:
        return

    rem_legs = 0
    for code in codes:
        slot = _get_buy_slot(code, is_basket=True)
        if (not DRY_RUN) and (not (slot["sent"] or slot["done"] or slot["canceled"] or slot["chase_pending"])):
            tot_new, _, pos_ok = _get_pos_volumes_safe(code)
            has_live_b, ord_ok1 = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
            has_any_b, ord_ok2 = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_FILLED_STATUSES)
            if (not pos_ok) or (not ord_ok1) or (not ord_ok2):
                _log("WARN 查询柜台持仓/委托失败, 暂缓篮子买入防重单: {0}".format(code))
                return
            if has_live_b:
                slot["sent"] = True
                slot["sent_ts"] = _trading_now_sec()
                if slot["committed_cash"] <= 0.0:
                    slot["committed_cash"] = _inspect_live_buy_commit_cash(code, BUY_TAG)
                ok_pf, _pf_sh, pf_amt, _pf_tks = _inspect_buy_filled_progress(code, BUY_TAG)
                if ok_pf and pf_amt > 0.0:
                    slot["pre_filled_amt"] = pf_amt
                _log("柜台防重单接管篮子在途买单: {0} 已有活跃委托".format(code))
            elif (not slot["chase_mode"]) and (has_any_b or tot_new > 0):
                slot["sent"] = True
                slot["done"] = True
                if has_any_b:
                    ok_pf, _pf_sh, pf_amt, _pf_tks = _inspect_buy_filled_progress(code, BUY_TAG)
                    if ok_pf and pf_amt > 0.0:
                        slot["pre_filled_amt"] = pf_amt
                _log("柜台防重单拦截(篮子): {0} 今日已有买入委托或已持仓".format(code))
        if not (slot["sent"] or slot["done"] or slot["canceled"] or slot["chase_pending"] or slot["chase_mode"]):
            rem_legs += 1

    if (not DRY_RUN) and _G_STATE["basket_ref_avail"] <= 0.0 and rem_legs == 0:
        adopted_commit = 0.0
        any_live_zero = False
        for c in codes:
            sl_a = _get_buy_slot(c, is_basket=True)
            if (sl_a["sent"] or sl_a["chase_pending"] or sl_a["chase_mode"]) and (not sl_a["canceled"]):
                cc_a = _safe_nonneg_float(sl_a.get("committed_cash"), 0.0)
                if cc_a <= 0.0 and (not sl_a["done"]):
                    any_live_zero = True
                adopted_commit += cc_a
        if adopted_commit > 0.0 and (not any_live_zero):
            _G_STATE["basket_ref_avail"] = _get_avail_cash() + adopted_commit

    has_actionable = any(
        not (_get_buy_slot(c, is_basket=True)["sent"] or _get_buy_slot(c, is_basket=True)["done"]
             or _get_buy_slot(c, is_basket=True)["canceled"] or _get_buy_slot(c, is_basket=True)["chase_pending"])
        for c in codes
    )
    if not has_actionable:
        return

    avail = _get_avail_cash()
    min_cash = _effective_min_cash()
    now_tb = _trading_now_sec()
    if _G_STATE["basket_total_budget"] <= 0.0 and rem_legs > 0:
        if not DRY_RUN:
            tot_thaw_need = 0.0
            thaw_slots = []
            for c in codes:
                sl_t = _get_buy_slot(c, is_basket=True)
                if (not sl_t["sent"]) and (not sl_t["done"]) and (not sl_t["canceled"]) and (not sl_t["chase_pending"]):
                    tn = _safe_pos_float(sl_t.get("retry_thaw_need"), 0.0)
                    if tn > 0.0:
                        if BUY_MAX_CASH > 0.0:
                            tn = min(tn, BUY_MAX_CASH / float(len(codes)))
                        tot_thaw_need += tn
                        thaw_slots.append(sl_t)
            if tot_thaw_need > 0.0:
                if avail < tot_thaw_need * 0.95:
                    waiting_any = False
                    for sl_t in thaw_slots:
                        if int(sl_t.get("retry_thaw_ts", 0)) == 0:
                            sl_t["retry_thaw_ts"] = now_tb
                            waiting_any = True
                        elif now_tb - int(sl_t.get("retry_thaw_ts", 0)) < 5:
                            waiting_any = True
                    if waiting_any:
                        return
                for sl_t in thaw_slots:
                    sl_t["retry_thaw_need"] = 0.0
                    sl_t["retry_thaw_ts"] = 0
        eff_min = min_cash * (float(rem_legs) / float(len(codes)))
        if avail < eff_min:
            if not _G_STATE["wait_cash_logged"]:
                _G_STATE["wait_cash_logged"] = True
                _log("反攻篮子等待资金到位: 可用资金={0:.2f} < 门槛 {1:.2f}".format(avail, eff_min))
            return
        already_committed = 0.0
        pre_filled_sum = 0.0
        for os_slot in _G_STATE["buy_basket"].values():
            if (os_slot["sent"] or os_slot["chase_pending"] or os_slot["chase_mode"]) and (not os_slot["canceled"]):
                already_committed += _safe_nonneg_float(os_slot.get("committed_cash"), 0.0)
                pre_filled_sum += _safe_nonneg_float(os_slot.get("pre_filled_amt"), 0.0)
        if _G_STATE["basket_ref_avail"] <= 0.0:
            _G_STATE["basket_ref_avail"] = avail + already_committed
        orig_pool = _G_STATE["basket_ref_avail"] + pre_filled_sum
        target_pool = max(0.0, orig_pool * BUY_CASH_RATIO - already_committed - pre_filled_sum)
        if already_committed > 0.0 or pre_filled_sum > 0.0:
            cap_equal = orig_pool * BUY_CASH_RATIO * (float(rem_legs) / float(len(codes)))
            target_pool = min(target_pool, cap_equal)
        base_budget = min(avail, target_pool)
        if BUY_MAX_CASH > 0.0:
            cap_rem = BUY_MAX_CASH * (float(rem_legs) / float(len(codes)))
            base_budget = min(base_budget, cap_rem)
        _G_STATE["basket_total_budget"] = base_budget * (float(len(codes)) / float(rem_legs))

    slot_budget = _G_STATE["basket_total_budget"] / float(len(codes))

    for code in codes:
        slot = _get_buy_slot(code, is_basket=True)
        if slot["sent"] or slot["done"] or slot["canceled"] or slot["chase_pending"]:
            continue

        cur_avail = _get_avail_cash()
        other_committed = 0.0
        for oc, os_slot in _G_STATE["buy_basket"].items():
            if oc != code and (os_slot["sent"] or os_slot["chase_pending"] or os_slot["chase_mode"]) and (not os_slot["canceled"]):
                other_committed += _safe_nonneg_float(os_slot.get("committed_cash"), 0.0)
        ref_avail = _G_STATE["basket_ref_avail"] if _G_STATE["basket_ref_avail"] > 0.0 else cur_avail
        async_avail = max(0.0, ref_avail - other_committed)
        leg_cap = slot["chase_rem_budget"] if (slot["chase_mode"] and slot["chase_rem_budget"] > 0.0) else slot_budget
        if (not DRY_RUN) and _safe_pos_float(slot.get("retry_thaw_need"), 0.0) > 0.0:
            exp_leg_thaw = min(leg_cap, async_avail, slot["retry_thaw_need"])
            if cur_avail < exp_leg_thaw * 0.95:
                if int(slot.get("retry_thaw_ts", 0)) == 0:
                    slot["retry_thaw_ts"] = now_tb
                    continue
                if now_tb - int(slot.get("retry_thaw_ts", 0)) < 5:
                    continue
            slot["retry_thaw_need"] = 0.0
            slot["retry_thaw_ts"] = 0
        eff_avail = min(cur_avail, async_avail)
        eff_cash = min(leg_cap, eff_avail)

        ref = BUY_BASKET_REF.get(code) if isinstance(BUY_BASKET_REF, dict) else {}
        if not isinstance(ref, dict):
            ref = {}
        open_ref = _safe_pos_float(ref.get("open"), 0.0)
        zt_px = _safe_pos_float(ref.get("zt"), 0.0)
        if zt_px <= 0.0:
            pc_ref = _safe_pos_float(ref.get("pre_close"), 0.0)
            if pc_ref > 0.0:
                zt_px = _calc_zt_px(code, pc_ref)
        tk = _get_tick_dict(ticks, code)
        _execute_open_direct_for_slot(
            ContextInfo, slot, code, open_ref, zt_px, BUY_BASKET_MAX_CHASE_PCT,
            eff_cash, 1.0, leg_cap, 0, hhmmss, tk, "反攻篮子",
            theoretical_cap=leg_cap
        )


def _check_buy(ContextInfo, hhmmss):
    if BUY_MODE == "NONE":
        return
    cancel_hhmm = _resolve_buy_cancel_hhmm()
    if BUY_MODE == "BASKET":
        _check_buy_basket(ContextInfo, hhmmss, cancel_hhmm)
    elif BUY_CODE:
        _check_buy_single(ContextInfo, hhmmss, cancel_hhmm)


def _validate_stock_code(code, field_name):
    if not isinstance(code, str):
        return "{0} 必须为字符串, 当前={1}".format(field_name, repr(code))
    if code != code.strip():
        return "{0}='{1}' 含首尾多余空格, 请清理".format(field_name, code)
    if not code:
        return None
    if "." not in code:
        hint = ".SH" if code.startswith("6") else ".SZ"
        return "{0}='{1}' 缺少交易所后缀, 请补全为 '{1}{2}'".format(field_name, code, hint)
    parts = code.split(".")
    if len(parts) != 2 or len(parts[0]) != 6 or (not parts[0].isdigit()):
        return "{0}='{1}' 格式非法(须为6位数字+.SH或.SZ)".format(field_name, code)
    c6, suf = parts[0], parts[1]
    if suf in ("sh", "sz", "bj", "SH", "SZ", "BJ") and suf != suf.upper():
        return "{0}='{1}' 后缀必须为大写 '{2}.{3}'".format(field_name, code, c6, suf.upper())
    if suf == "BJ":
        return "{0}='{1}' 为北交所标的, V23策略严禁买入".format(field_name, code)
    if suf not in ("SH", "SZ"):
        return "{0}='{1}' 后缀非法(仅支持 .SH / .SZ)".format(field_name, code)
    if c6.startswith("6") and suf != "SH":
        return "{0}='{1}' 交易所后缀错误, 6开头沪市/科创板必须为 '{2}.SH'".format(field_name, code, c6)
    if c6.startswith(("0", "3")) and suf != "SZ":
        return "{0}='{1}' 交易所后缀错误, 0/3开头深市/创业板必须为 '{2}.SZ'".format(field_name, code, c6)
    if not c6.startswith(("0", "3", "6")):
        return "{0}='{1}' 非A股主板/创业板/科创板代码(须以0/3/6开头)".format(field_name, code)
    return None


def _is_valid_hhmm_or_zero(val):
    if (not isinstance(val, int)) or isinstance(val, bool):
        return False
    if val == 0:
        return True
    if val < 930 or val > 1500:
        return False
    return (val % 100) < 60


def _validate_config():
    """R3 防手误护栏: 启动时拦截互斥冲突/代码拼写/策略名拼错/账号错误"""
    errs = []
    warns = []

    if not isinstance(DRY_RUN, bool):
        errs.append("DRY_RUN 必须为布尔值 True 或 False, 当前={0}".format(repr(DRY_RUN)))

    acct = str(ACCOUNT_ID or "").strip() if isinstance(ACCOUNT_ID, str) else ""
    if acct == "23270291":
        errs.append("ACCOUNT_ID='23270291' 是客户号而非资金账号! 请改回普通资金账号 '18890995'")
    elif (not acct) or (not acct.isdigit()):
        errs.append("ACCOUNT_ID={0} 非法, 请填普通股票资金账号 '18890995'".format(repr(ACCOUNT_ID)))

    if (not isinstance(TRADE_DATE, str)) or len(TRADE_DATE) != 10 or TRADE_DATE[4] != "-" or TRADE_DATE[7] != "-":
        errs.append("TRADE_DATE={0} 格式非法(必须为 YYYY-MM-DD)".format(repr(TRADE_DATE)))
    elif not (TRADE_DATE[:4].isdigit() and TRADE_DATE[5:7].isdigit() and TRADE_DATE[8:10].isdigit()):
        errs.append("TRADE_DATE={0} 含非数字日期".format(repr(TRADE_DATE)))

    if BUY_MODE not in _VALID_BUY_MODES:
        errs.append("BUY_MODE={0} 非法, 仅允许 {1}".format(repr(BUY_MODE), _VALID_BUY_MODES))
    if BUY_STRATEGY not in _VALID_STRATEGIES:
        errs.append("BUY_STRATEGY={0} 拼写错误, 仅允许 {1}".format(repr(BUY_STRATEGY), _VALID_STRATEGIES))
    if SELL_STRATEGY not in _VALID_STRATEGIES:
        errs.append("SELL_STRATEGY={0} 拼写错误, 仅允许 {1}".format(repr(SELL_STRATEGY), _VALID_STRATEGIES))
    if SELL_1455_MODE not in _VALID_1455_MODES:
        errs.append("SELL_1455_MODE={0} 非法, 仅允许 {1}".format(repr(SELL_1455_MODE), _VALID_1455_MODES))
    if SELL_1455_YANG_SUBMODE not in _VALID_YANG_SUBMODES:
        errs.append("SELL_1455_YANG_SUBMODE={0} 非法, 仅允许 {1}".format(repr(SELL_1455_YANG_SUBMODE), _VALID_YANG_SUBMODES))
    if SELL_BASKET_MODE not in _VALID_SELL_BASKET_MODES:
        errs.append("SELL_BASKET_MODE={0} 非法, 仅允许 {1}".format(repr(SELL_BASKET_MODE), _VALID_SELL_BASKET_MODES))

    if not _is_valid_hhmm_or_zero(BUY_CANCEL_HHMM):
        errs.append("BUY_CANCEL_HHMM={0} 非法(须为0或4位交易时间如1030/1130, 勿填6位如113000)".format(repr(BUY_CANCEL_HHMM)))
    if not _is_valid_hhmm_or_zero(SELL_GUARD_START_HHMM):
        errs.append("SELL_GUARD_START_HHMM={0} 非法(须为0或4位交易时间如1345, 勿填6位如134500)".format(repr(SELL_GUARD_START_HHMM)))

    if not isinstance(BUY_BASKET, (list, tuple)):
        errs.append("BUY_BASKET 必须为列表 list")
        buy_basket_list = []
    else:
        buy_basket_list = [c for c in BUY_BASKET if c != ""]

    if not isinstance(SELL_BASKET, (list, tuple)):
        errs.append("SELL_BASKET 必须为列表 list")
        sell_basket_list = []
    else:
        sell_basket_list = [c for c in SELL_BASKET if c != ""]

    has_buy_code = bool(BUY_CODE)
    has_buy_basket = len(buy_basket_list) > 0
    has_sell_code = bool(SELL_CODE)
    has_sell_basket = len(sell_basket_list) > 0

    if has_buy_code and has_buy_basket:
        errs.append("参数互斥拦截: 不能同时填写 BUY_CODE({0}) 与 BUY_BASKET({1}), 请清空其一!".format(
            BUY_CODE, buy_basket_list))
    if has_sell_code and has_sell_basket:
        errs.append("参数互斥拦截: 不能同时填写 SELL_CODE({0}) 与 SELL_BASKET({1}), 请清空其一!".format(
            SELL_CODE, sell_basket_list))

    if BUY_MODE in ("OPEN_DIRECT", "BREAKOUT") and (not has_buy_code):
        errs.append("BUY_MODE={0} 但 BUY_CODE 为空, 请填买入代码或改 BUY_MODE='NONE'".format(BUY_MODE))
    if BUY_MODE == "BASKET" and (not has_buy_basket):
        errs.append("BUY_MODE='BASKET' 但 BUY_BASKET 为空, 请填篮子代码列表")
    if BUY_MODE == "NONE" and (has_buy_code or has_buy_basket):
        warns.append("WARN BUY_MODE='NONE' 但仍残留 BUY_CODE/BUY_BASKET, 本次不会执行买入! 如需买入请改 BUY_MODE")

    if has_buy_code:
        ce = _validate_stock_code(BUY_CODE, "BUY_CODE")
        if ce:
            errs.append(ce)
    if has_sell_code:
        ce = _validate_stock_code(SELL_CODE, "SELL_CODE")
        if ce:
            errs.append(ce)
    for idx, bc in enumerate(buy_basket_list):
        ce = _validate_stock_code(bc, "BUY_BASKET[{0}]".format(idx))
        if ce:
            errs.append(ce)
    for idx, sc in enumerate(sell_basket_list):
        ce = _validate_stock_code(sc, "SELL_BASKET[{0}]".format(idx))
        if ce:
            errs.append(ce)
    if not isinstance(BUY_BASKET_REF, dict):
        errs.append("BUY_BASKET_REF 必须为字典 dict")
    else:
        for k in BUY_BASKET_REF.keys():
            ce = _validate_stock_code(k, "BUY_BASKET_REF键")
            if ce:
                errs.append(ce)
    if not isinstance(SELL_BASKET_REF, dict):
        errs.append("SELL_BASKET_REF 必须为字典 dict")
    else:
        for k in SELL_BASKET_REF.keys():
            ce = _validate_stock_code(k, "SELL_BASKET_REF键")
            if ce:
                errs.append(ce)

    for bnm, bval in (
        ("BUY_OPEN_PRE_BURY", BUY_OPEN_PRE_BURY),
        ("SELL_1030_VWAP_CUT", SELL_1030_VWAP_CUT),
        ("SELL_1430_ZHA_BAN_RUN", SELL_1430_ZHA_BAN_RUN),
        ("SELL_1430_REQUIRE_1030_ZT", SELL_1430_REQUIRE_1030_ZT),
    ):
        if not isinstance(bval, bool):
            errs.append("{0}={1} 必须为布尔值 True 或 False".format(bnm, repr(bval)))

    if (not isinstance(BUY_CASH_RATIO, (int, float))) or isinstance(BUY_CASH_RATIO, bool):
        errs.append("BUY_CASH_RATIO={0} 必须为数字".format(repr(BUY_CASH_RATIO)))
    else:
        cr = _safe_float(BUY_CASH_RATIO, -1.0)
        if cr <= 0.0 or cr > 1.0:
            errs.append("BUY_CASH_RATIO={0} 必须在 (0, 1.0] 之间".format(repr(BUY_CASH_RATIO)))
    if (not isinstance(BUY_FIXED_SHARES, int)) or isinstance(BUY_FIXED_SHARES, bool) or BUY_FIXED_SHARES < 0:
        errs.append("BUY_FIXED_SHARES={0} 必须为非负整数".format(repr(BUY_FIXED_SHARES)))
    for nm, val in (
        ("BUY_MIN_CASH", BUY_MIN_CASH),
        ("BUY_MAX_CASH", BUY_MAX_CASH),
        ("BUY_TRIGGER_PX", BUY_TRIGGER_PX),
        ("BUY_LIMIT_PX", BUY_LIMIT_PX),
        ("BUY_OPEN_REF_PX", BUY_OPEN_REF_PX),
        ("BUY_OPEN_MAX_CHASE_PCT", BUY_OPEN_MAX_CHASE_PCT),
        ("BUY_BASKET_MAX_CHASE_PCT", BUY_BASKET_MAX_CHASE_PCT),
        ("SELL_PRE_CLOSE", SELL_PRE_CLOSE),
        ("SELL_ZT_PX", SELL_ZT_PX),
        ("SELL_0925_CUT_BELOW", SELL_0925_CUT_BELOW),
        ("SELL_0925_TP_ABOVE", SELL_0925_TP_ABOVE),
        ("SELL_PRE_LIMIT_TP_PX", SELL_PRE_LIMIT_TP_PX),
        ("SELL_GUARD_ACTIVATE_PCT", SELL_GUARD_ACTIVATE_PCT),
        ("SELL_GUARD_FLOOR_PCT", SELL_GUARD_FLOOR_PCT),
        ("SELL_1455_YANG_MIN_PCT", SELL_1455_YANG_MIN_PCT),
    ):
        if (not isinstance(val, (int, float))) or isinstance(val, bool):
            errs.append("{0}={1} 必须为数值(勿写字符串或None)".format(nm, repr(val)))
            continue
        fv = _safe_float(val, -1.0)
        if fv < 0.0:
            errs.append("{0}={1} 不能为负数或非有限数值".format(nm, repr(val)))

    if BUY_MODE == "BASKET" and _safe_int(BUY_FIXED_SHARES, 0) > 0:
        warns.append("WARN BUY_MODE='BASKET' 忽略 BUY_FIXED_SHARES={0}, 改按资金1/N等权分配".format(BUY_FIXED_SHARES))

    return (errs, warns)


def on_timer(ContextInfo):
    global _G_STATE
    st = _get_ctx_state(ContextInfo)
    _G_STATE = st

    if st.get("config_blocked"):
        return

    try:
        if _today_str() != TRADE_DATE:
            if not st["date_warned"]:
                st["date_warned"] = True
                _log("DATE LOCK 拒单保护: 配置日期={0} != 今天={1}, 自动静默停止!".format(
                    TRADE_DATE, _today_str()))
            return
        hhmmss = _hhmmss_int()
        if hhmmss < 92530 or hhmmss >= 150000 or (113005 < hhmmss < 130000):
            if DRY_RUN and (not st.get("idle_window_logged")) and (hhmmss < 92530 or hhmmss >= 150000):
                st["idle_window_logged"] = True
                _log("[DRY_RUN待机] 当前非交易时段({0}), 参数正常, 将在09:25:30自动激活".format(_now_str()))
            return

        cancel_hhmm = _resolve_buy_cancel_hhmm()
        if BUY_MODE in ("OPEN_DIRECT", "BREAKOUT") and BUY_CODE:
            bslot = _get_buy_slot(BUY_CODE, is_basket=False)
            if (bslot["sent"] or bslot["chase_pending"]) and (not bslot["canceled"]) and (not bslot["done"]) and hhmmss >= cancel_hhmm * 100:
                _try_cancel_timeout_buy(ContextInfo, bslot, BUY_CODE, cancel_hhmm, hhmmss, "买入")
        elif BUY_MODE == "BASKET" and BUY_BASKET:
            seen_bt = {}
            for code in BUY_BASKET:
                if (not code) or (code in seen_bt):
                    continue
                seen_bt[code] = True
                bslot = _get_buy_slot(code, is_basket=True)
                if (bslot["sent"] or bslot["chase_pending"]) and (not bslot["canceled"]) and (not bslot["done"]) and hhmmss >= cancel_hhmm * 100:
                    _try_cancel_timeout_buy(ContextInfo, bslot, code, cancel_hhmm, hhmmss, "反攻篮子")

        if 113000 <= hhmmss <= 113005:
            return

        _check_sell_single(ContextInfo, hhmmss)
        _check_sell_basket(ContextInfo, hhmmss)
        _check_buy(ContextInfo, hhmmss)
    except Exception as e:
        _log("ERR on_timer 异常已捕获(策略未崩溃): {0}".format(e))


def _subscribe_realtime_quotes(ContextInfo, subs):
    """R5-P1-1: 主动调用 subscribe_quote('tick') 建立非主图实时通道, 兼容回退 subscribe_whole_quote 与 set_universe"""
    if not subs:
        return
    sub_fn = getattr(ContextInfo, "subscribe_quote", None)
    if callable(sub_fn):
        ok_any = False
        for c in subs:
            try:
                sub_fn(c, "tick", "", 0)
                ok_any = True
            except TypeError:
                try:
                    sub_fn(c, period="tick")
                    ok_any = True
                except Exception as e2:
                    _log("WARN subscribe_quote({0}): {1}".format(c, e2))
            except Exception as e:
                _log("WARN subscribe_quote({0}): {1}".format(c, e))
        if not ok_any:
            whole_fn = getattr(ContextInfo, "subscribe_whole_quote", None)
            if callable(whole_fn):
                try:
                    whole_fn(subs)
                except Exception as e:
                    _log("WARN subscribe_whole_quote: {0}".format(e))
    else:
        whole_fn = getattr(ContextInfo, "subscribe_whole_quote", None)
        if callable(whole_fn):
            try:
                whole_fn(subs)
            except Exception as e:
                _log("WARN subscribe_whole_quote: {0}".format(e))
    try:
        ContextInfo.set_universe(subs)
    except Exception:
        pass


def init(ContextInfo):
    global _G_STATE
    try:
        ContextInfo.set_account(ACCOUNT_ID)
    except Exception as e:
        _log("WARN set_account: {0}".format(e))

    st = _new_global_state()
    _bind_ctx_state(ContextInfo, st)
    _G_STATE = st

    st["date"] = TRADE_DATE
    st["start_hhmmss"] = _hhmmss_int()
    st["init_avail_cash"] = _get_avail_cash()

    cfg_errs, cfg_warns = _validate_config()
    for w in cfg_warns:
        _log(w)
    if cfg_errs:
        st["config_blocked"] = True
        st["config_errors"] = list(cfg_errs)
        _log("!!!!!! [HARD BLOCK 启动参数校验失败, 全策略已硬拦截拒单] !!!!!!")
        for e in cfg_errs:
            _log("  [参数错误] {0}".format(e))
        _log("请立即核对并修正顶部参数区后重新启动策略!")
        return

    if not DRY_RUN:
        for c in [BUY_CODE] + list(BUY_BASKET or []):
            if c:
                bslot = _get_buy_slot(c, is_basket=(c in (BUY_BASKET or []) and BUY_MODE == "BASKET"))
                _snapshot_terminal_oids(c, bslot["handled_oids"])
        for c in _get_all_sell_codes():
            sslot = _get_sell_slot(c, is_basket=(c != SELL_CODE))
            _snapshot_terminal_oids(c, sslot["handled_oids"])

    for c in _get_all_sell_codes():
        tot, can, pos_ok = _get_pos_volumes_safe(c)
        if not DRY_RUN:
            sv, sv_ok = _get_sold_vol_safe(c)
            base_sv = sv if sv_ok else None
            sslot = _get_sell_slot(c, is_basket=(c != SELL_CODE))
            sslot["base_sold_vol"] = base_sv
            st["swap_base_sold_vol"][c] = base_sv
            if pos_ok and tot > 0:
                sslot["saw_pos"] = True
                sslot["peak_pos"] = max(int(sslot.get("peak_pos", 0)), tot)
        if pos_ok and (tot > 0 or can > 0):
            st["swap_saw_old_pos"] = True
            st["swap_peak_pos"][c] = max(int(st["swap_peak_pos"].get(c, 0)), tot)

    if BUY_MODE != "NONE":
        buy_targets = [c for c in (BUY_BASKET or []) if c] if BUY_MODE == "BASKET" else ([BUY_CODE] if BUY_CODE else [])
        sell_set = set(_get_all_sell_codes())
        for bc in buy_targets:
            if bc in sell_set:
                _log("WARN 买卖标的重叠({0}): 旧仓未清前将自动锁买!".format(bc))

    subs = []
    seen = {}
    for c in [BUY_CODE, SELL_CODE] + list(BUY_BASKET or []) + list(SELL_BASKET or []):
        if c and (c not in seen):
            subs.append(c)
            seen[c] = True
    _subscribe_realtime_quotes(ContextInfo, subs)

    cancel_hhmm = _resolve_buy_cancel_hhmm()
    buy_desc = "{0}:{1}".format(BUY_MODE, ",".join(BUY_BASKET) if BUY_MODE == "BASKET" else (BUY_CODE or "无"))
    sell_desc = "{0}({1})".format(SELL_CODE or "无", SELL_STRATEGY)
    if SELL_BASKET:
        sell_desc = "{0}+BASKET[{1}]({2})".format(sell_desc, ",".join(SELL_BASKET), SELL_BASKET_MODE)
    if SELL_CODE and SELL_1430_ZHA_BAN_RUN and SELL_1430_REQUIRE_1030_ZT and st["start_hhmmss"] > 103500:
        _log("WARN 启动时间晚于10:35且SELL_1430_REQUIRE_1030_ZT=True, 若10:30已封板请改False启用炸板抢跑")
    _log("启动完成(v2.3生产级终极纯净版) | DRY_RUN={0} | DATE={1} | SELL={2} | BUY={3} | PRE_BURY={4} | CANCEL={5}".format(
        DRY_RUN, TRADE_DATE, sell_desc, buy_desc, BUY_OPEN_PRE_BURY, cancel_hhmm))
    ContextInfo.run_time("on_timer", "1nSecond", "{0} 00:00:00".format(_today_str()))


def handlebar(ContextInfo):
    pass

# -*- coding: utf-8 -*-
"""
V24.0 (R31 Modular) 中金财富大 QMT 半自动执行器
=============================================================================
已完整覆盖 V23.0/V2.4 全部八策略(一进二/二进三/三进四/四进五/超跌/20cm/高标/反攻) + 独立五板:
  [买入全覆盖]
    1. OPEN_DIRECT 直买: 默认 BUY_OPEN_PRE_BURY=True 于 09:26 按 +1.5%(低价股+0.06) 预埋排队,
       09:30 自带双保险 A(57/54重发) 与 B(09:30:03冲超上限内单次撤追); False=09:30 实时 ask1
    2. BREAKOUT 盘中突破: 2% 笼子顶格穿价, 发出>=3秒穿价踏空单次补追, 超时自动撤单
    3. BASKET 多股篮子(反攻): 等权 1/N 并行独立状态机买入 + 边卖边买资金守恒滚动追加
    4. 科创板 688/689 >=200 股校验 + 手续费缓冲 + BUY_MAX_CASH / BUY_FIXED_SHARES
  [卖出全矩阵]
    5. 09:25 早盘低开斩仓 & 极高开非一字止盈 (自动推导涨停价保护一字板)
    6. 盘前预挂止盈(SELL_PRE_LIMIT_TP_PX): 越线且未封死立即按笼子底格兑现
    7. 一进二 10:30 单次 VWAP 快照(zt_at_1030) + 14:30 炸板抢跑严格校验
    8. 14:55 先撤 TP_TAG 再清仓 + 14:55-14:56:35 盯盘真阳免死/超跌-1.5%(14:56:40锁留)
    9. 卖单 57 次秒重发 + 12秒追卖 + 跌停 DtDefer 顺延 + 14:57 集合竞价禁撤保护
  [环境铁锁]
    - 严格兼容 Python 3.6.8 与 GBK 编码; 零磁盘 IO; 零外网请求; DRY_RUN 默认 True
"""
# === MODULE_HEADER_END ===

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
BUY_BASKET_MAX_CHASE_PCT = 3.0    # 反攻篮子最大容忍追价% (启用09:26+1.5%预埋+09:30:03保险B上限+3.0%)
BUY_SWAP_INCREMENTAL = True       # True=边卖边买滚动追加换仓; False=旧模式严格等旧仓100%清零且资金回笼再买
BUY_SWAP_MIN_SLICE_CASH = 10000.0 # 边卖边买单次最小触发回笼资金门槛(元), 防碎单多交5元佣金底费
BUY_BREAKOUT_CHASE_ONCE = True    # True=BREAKOUT盘中突破单发出>=3秒仍未全成且穿价踏空时, 撤旧单单次补追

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
BUY_CHASE_TAG = "V23_SEMI_AUTO_B_CH"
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
        "committed_cash_gross": 0.0,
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
        "pre_filled_reconciled": 0.0,
        "sent_limit_px": 0.0,
        "swap_batch_cnt": 0,
        "swap_filled_shares": 0,
        "swap_filled_amt": 0.0,
        "swap_in_progress": False,
        "swap_last_batch_ts": 0,
        "swap_batch_filled_base": 0,
        "swap_batch_amt_base": 0.0,
        "swap_final_sent": False,
        "dry_swap_spent": 0.0,
        "cash_freeze_pending": False,
        "pending_freeze_amt": 0.0,
        "freeze_ref_avail": 0.0,
        "freeze_ref_sold": 0.0,
        "cash_freeze_lag_ticks": 0,
        "cash_freeze_lag_start_dt": None,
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
        "initialized": False,
        "date": "",
        "start_hhmmss": 0,
        "config_blocked": False,
        "config_errors": [],
        "date_warned": False,
        "idle_window_logged": False,
        "acct_mismatch_warned": False,
        "wait_cash_logged": False,
        "wait_swap_logged": False,
        "overlap_warned": False,
        "swap_cash_wait_logged": False,
        "swap_offline_warned": False,
        "init_avail_cash": 0.0,
        "init_prior_sold_amt": 0.0,
        "swap_saw_old_pos": False,
        "swap_old_est_proceeds": 0.0,
        "swap_cleared_ts": 0,
        "swap_zero_streak": 0,
        "swap_prior_sold_today": False,
        "swap_peak_pos": {},
        "swap_base_sold_vol": {},
        "swap_base_sold_amt": {},
        "init_prior_bought_amt": 0.0,
        "init_live_buy_commit": 0.0,
        "basket_roll_last_avail": -1.0,
        "basket_roll_last_sold_tot": -1.0,
        "basket_pending_avail_drop": 0.0,
        "stale_tick_warned": {},
        "last_clock_drift_chk_ts": 0.0,
        "inflight_order": None,
        "in_dispatch": False,
        "pending_fast_dispatch": "",
        "last_avail_cash": 0.0,
        "basket_total_budget": 0.0,
        "basket_ref_avail": 0.0,
        "basket_wave_ref_avail": 0.0,
        "basket_opaque_ext_frozen": 0.0,
        "basket_frz_ref_base": 0.0,
        "basket_frz_ref_pi": 0.0,
        "basket_last_other_ord_frz": 0.0,
        "basket_last_frozen_q": None,
        "basket_last_known_base": 0.0,
        "basket_observed_fee_rate": None,
        "basket_broker_holds_pi": None,
        "basket_opaque_shrink_ticks": 0,
        "basket_opaque_shrink_dt": None,
        "basket_opaque_shrink_max_rem": 0.0,
        "basket_frz_ref_base_map": {},
        "basket_frz_catchup_c6s": set(),
        "basket_pi_false_streak": 0,
        "basket_last_new_pi": 0.0,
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


def _code6(stock_code):
    return str(stock_code or "").split(".")[0]


def _dedup_nonempty_codes(raw_codes, exclude_code=""):
    out = []
    seen = {}
    for c in (raw_codes or []):
        if c and c != exclude_code and (c not in seen):
            out.append(c)
            seen[c] = True
    return out


def _is_buy_slot_busy(slot):
    return bool(slot["sent"] or slot["done"] or slot["canceled"] or slot["chase_pending"])


def _is_buy_slot_committed(slot):
    return bool((slot["sent"] or slot["chase_pending"] or slot["chase_mode"] or slot["done"]) and (not slot["canceled"]))


def _get_all_sell_codes():
    base = [SELL_CODE] if SELL_CODE else []
    return _dedup_nonempty_codes(base + list(SELL_BASKET or []))


def _get_sell_c6_set():
    s = set()
    for c in _get_all_sell_codes():
        c6 = _code6(c)
        if c6:
            s.add(c6)
    return s


def _has_swap_config():
    return (BUY_MODE != "NONE") and (len(_get_all_sell_codes()) > 0)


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


def _has_pending_buy_task():
    if BUY_MODE == "NONE":
        return False
    if BUY_MODE == "BASKET":
        for c in (BUY_BASKET or []):
            if c:
                sl = _get_buy_slot(c, is_basket=True)
                if (not sl["done"]) and (not sl["canceled"]):
                    return True
        return False
    if BUY_CODE:
        sl = _get_buy_slot(BUY_CODE, is_basket=False)
        return (not sl["done"]) and (not sl["canceled"])
    return False


def _effective_min_cash():
    if BUY_FIXED_SHARES > 0:
        return 0.0
    if BUY_MAX_CASH > 0.0:
        return min(BUY_MIN_CASH, BUY_MAX_CASH * 0.5)
    return BUY_MIN_CASH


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

    for nm, val, valid_set, err_fmt in (
        ("BUY_MODE", BUY_MODE, _VALID_BUY_MODES, "BUY_MODE={0} 非法, 仅允许 {1}"),
        ("BUY_STRATEGY", BUY_STRATEGY, _VALID_STRATEGIES, "BUY_STRATEGY={0} 拼写错误, 仅允许 {1}"),
        ("SELL_STRATEGY", SELL_STRATEGY, _VALID_STRATEGIES, "SELL_STRATEGY={0} 拼写错误, 仅允许 {1}"),
        ("SELL_1455_MODE", SELL_1455_MODE, _VALID_1455_MODES, "SELL_1455_MODE={0} 非法, 仅允许 {1}"),
        ("SELL_1455_YANG_SUBMODE", SELL_1455_YANG_SUBMODE, _VALID_YANG_SUBMODES, "SELL_1455_YANG_SUBMODE={0} 非法, 仅允许 {1}"),
        ("SELL_BASKET_MODE", SELL_BASKET_MODE, _VALID_SELL_BASKET_MODES, "SELL_BASKET_MODE={0} 非法, 仅允许 {1}"),
    ):
        if val not in valid_set:
            errs.append(err_fmt.format(repr(val), valid_set))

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
    for ref_nm, ref_val in (("BUY_BASKET_REF", BUY_BASKET_REF), ("SELL_BASKET_REF", SELL_BASKET_REF)):
        if not isinstance(ref_val, dict):
            errs.append("{0} 必须为字典 dict".format(ref_nm))
        else:
            for k in ref_val.keys():
                ce = _validate_stock_code(k, "{0}键".format(ref_nm))
                if ce:
                    errs.append(ce)

    for bnm, bval in (
        ("BUY_OPEN_PRE_BURY", BUY_OPEN_PRE_BURY),
        ("BUY_SWAP_INCREMENTAL", BUY_SWAP_INCREMENTAL),
        ("BUY_BREAKOUT_CHASE_ONCE", BUY_BREAKOUT_CHASE_ONCE),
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
        ("BUY_SWAP_MIN_SLICE_CASH", BUY_SWAP_MIN_SLICE_CASH),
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

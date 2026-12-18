# -*- coding: utf-8 -*-
"""
MODULE 01b: V25.0 AutoJSON 自动读单桥接与 6 重铁锁校验层
依赖: 01_config_and_state (运行期日志延迟调用 02_broker_and_clock._now_str / _log)
"""
# === MODULE_HEADER_END ===

import json
import os

BRIDGE_DIR = r"C:\qmt_state"
AUTO_JSON_STATE_PATH = ""

SYSTEM_VERSION = "S4.0"
DISPLAY_VERSION = "S4.2"
ACCEPTED_SOURCE_VERSIONS = (
    "V23.2_Full", "V25.0", "V25.0_Full", "V25.1", "V25.1_Full", "V25.2", "V25.2_Full", "V25.3", "V25.3_Full", "V25.4", "V25.4_Full",
    "S4", "S4.0", "S4.0_Full", "S4.1", "S4.1_Full", "S4.2", "S4.2_Full", "S6.0", "S6.0_Full", "S6.1", "S6.1_Full", "S6.2", "S6.2_Full",
)
_V25_SCHEMA = "v25_daily_order_signal_v1"

_V25_BUY_FLOAT_KEYS = (
    "BUY_TRIGGER_PX", "BUY_LIMIT_PX", "BUY_OPEN_REF_PX", "BUY_OPEN_MAX_CHASE_PCT",
    "BUY_CASH_RATIO", "BUY_MIN_CASH", "BUY_MAX_CASH", "BUY_BASKET_MAX_CHASE_PCT",
    "BUY_SWAP_MIN_SLICE_CASH",
)
_V25_BUY_INT_KEYS = ("BUY_CANCEL_HHMM", "BUY_FIXED_SHARES")
_V25_BUY_BOOL_KEYS = ("BUY_OPEN_PRE_BURY", "BUY_SWAP_INCREMENTAL", "BUY_BREAKOUT_CHASE_ONCE")
_V25_BUY_STR_KEYS = ("BUY_MODE", "BUY_STRATEGY", "BUY_CODE")

_V25_SELL_FLOAT_KEYS = (
    "SELL_PRE_CLOSE", "SELL_ZT_PX", "SELL_0925_CUT_BELOW", "SELL_0925_TP_ABOVE",
    "SELL_PRE_LIMIT_TP_PX", "SELL_GUARD_ACTIVATE_PCT", "SELL_GUARD_FLOOR_PCT",
    "SELL_1455_YANG_MIN_PCT", "SELL_20CM_TRAIL_ARM_PCT", "SELL_20CM_TRAIL_DD_PP",
    "SELL_2TO3_PM_MAX_PCT", "SELL_LINKED_BO_WARN_PCT",
)
_V25_SELL_INT_KEYS = (
    "SELL_GUARD_START_HHMM", "SELL_3TO4_RISK7_CNT", "SELL_3TO4_REOPEN_START_HHMM",
    "SELL_3TO4_REOPEN_CNT_MIN", "SELL_20CM_TRAIL_START_HHMM", "SELL_2TO3_HOLD_DAY",
    "SELL_2TO3_UNSEAL_HHMM", "SELL_2TO3_UNSEAL_BARS", "SELL_2TO3_PM_HHMM", "SELL_2TO3_PM_BARS",
    "SELL_OPEN_DELAY_SEC", "SELL_OPEN_UPTREND_MAX_SEC", "SELL_CHASE_STEP_SEC", "SELL_HARD_FLOOR_SEC",
)
_V25_SELL_BOOL_KEYS = (
    "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN", "SELL_1430_REQUIRE_1030_ZT",
    "SELL_V232_3TO4_ENABLED", "SELL_V232_20CM_ENABLED", "SELL_V232_DULI_20CM_ENABLED", "SELL_V232_2TO3_ENABLED",
    "SELL_2TO3_BUY_DAY_SEALED",
)
_V25_SELL_STR_KEYS = (
    "SELL_CODE", "SELL_STRATEGY", "SELL_1455_MODE", "SELL_1455_YANG_SUBMODE",
    "SELL_BASKET_MODE", "SELL_OPEN_INIT_LEVEL",
)


def _v25_state_candidates():
    if AUTO_JSON_STATE_PATH:
        return [AUTO_JSON_STATE_PATH]
    if os.name == "nt":
        return [
            r"C:\qmt_state\v25_consumed_signals.json",
            os.path.join(os.path.expanduser(chr(126)), "v25_consumed_signals.json"),
        ]
    return [os.path.join(os.path.expanduser(chr(126)), ".v25_qmt_consumed_signals.json")]


def _v25_read_json_tolerant(path):
    try:
        with open(path, "rb") as f:
            raw_b = f.read()
        raw = raw_b.decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            return (None, "empty_file")
        obj, _ = json.JSONDecoder().raw_decode(raw)
        if not isinstance(obj, dict):
            return (None, "json_root_not_dict")
        return (obj, None)
    except Exception as e:
        return (None, str(e))


def _v25_load_consumed_map():
    merged = {}
    for p in _v25_state_candidates():
        if not p or (not os.path.exists(p)):
            continue
        obj, _err = _v25_read_json_tolerant(p)
        if isinstance(obj, dict) and isinstance(obj.get("consumed"), dict):
            merged.update(obj["consumed"])
    return merged


def _v25_signal_key(sig_id, is_dry):
    return "{0}:{1}".format("DRY" if is_dry else "LIVE", str(sig_id or "").strip())


def _v25_is_signal_consumed(sig_id, is_dry):
    key = _v25_signal_key(sig_id, is_dry)
    consumed = _v25_load_consumed_map()
    return key in consumed


def _v25_mark_signal_consumed(sig_id, trade_date, is_dry, buy_desc):
    consumed = _v25_load_consumed_map()
    key = _v25_signal_key(sig_id, is_dry)
    consumed[key] = {
        "signal_id": str(sig_id or ""),
        "trade_date": str(trade_date or ""),
        "mode": "DRY" if is_dry else "LIVE",
        "buy": str(buy_desc or ""),
        "consumed_at": _now_str(),
    }
    if len(consumed) > 60:
        items = sorted(consumed.items(), key=lambda kv: str((kv[1] or {}).get("consumed_at", "")))
        consumed = dict(items[-60:])
    state_obj = {
        "schema": "v25_consumed_signals_v1",
        "updated_at": _now_str(),
        "consumed": consumed,
    }
    raw_bytes = (json.dumps(state_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    for p in _v25_state_candidates():
        if not p:
            continue
        try:
            parent = os.path.dirname(p)
            if parent and (not os.path.exists(parent)):
                os.makedirs(parent, exist_ok=True)
            tmp_p = p + ".tmp"
            with open(tmp_p, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_p, p)
            return True
        except Exception:
            try:
                with open(p, "wb") as f:
                    f.write(raw_bytes)
                return True
            except Exception:
                continue
    return False


def _v25_parse_gen_cst(gen_str, today_str):
    if not isinstance(gen_str, str):
        return (False, 0)
    s = gen_str.strip()
    if len(s) < 19:
        return (False, 0)
    if s[4] != "-" or s[7] != "-" or (s[10] not in (" ", "T")) or s[13] != ":" or s[16] != ":":
        return (False, 0)
    if s[:10] != today_str:
        return (False, 0)
    hh_s, mm_s, ss_s = s[11:13], s[14:16], s[17:19]
    if not (hh_s.isdigit() and mm_s.isdigit() and ss_s.isdigit()):
        return (False, 0)
    hh, mm, ss = int(hh_s), int(mm_s), int(ss_s)
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return (False, 0)
    hms = hh * 10000 + mm * 100 + ss
    if hms < 92500:
        return (False, hms)
    return (True, hms)


def _v25_is_num(val):
    if isinstance(val, bool) or (not isinstance(val, (int, float))):
        return False
    return _safe_float(val, None) is not None


def _v25_is_int_strict(val):
    return isinstance(val, int) and (not isinstance(val, bool))


def _v25_validate_json_payload(payload, today_str, check_buy=True, check_sell=True):
    if not isinstance(payload, dict):
        return (False, "NOT_DICT", "[AUTO_JSON] 铁锁5校验失败: JSON根节点不是字典")
    if str(payload.get("schema") or "") != _V25_SCHEMA:
        return (False, "BAD_SCHEMA", "[AUTO_JSON] 铁锁5校验失败: schema={0} != {1}".format(
            repr(payload.get("schema")), _V25_SCHEMA))
    td = str(payload.get("trade_date") or "").strip()
    if td != today_str:
        return (False, "DATE_MISMATCH", "[AUTO_JSON] 铁锁1拒读隔日JSON: trade_date={0} != 当日={1}".format(
            td or "空", today_str))
    gen_raw = payload.get("generated_at_cst")
    ok_ts, gen_hms = _v25_parse_gen_cst(gen_raw, today_str)
    if not ok_ts:
        return (False, "TS_TOO_EARLY", "[AUTO_JSON] 铁锁2拒读过早/无效时间戳JSON: generated_at_cst={0} (须当日>=09:25:00)".format(
            repr(gen_raw)))
    sig_id = str(payload.get("signal_id") or "").strip()
    if not sig_id:
        return (False, "NO_SIGNAL_ID", "[AUTO_JSON] 铁锁5校验失败: 缺少 signal_id")
    src_ver = str(payload.get("source_version") or "").strip()
    if src_ver and src_ver not in ACCEPTED_SOURCE_VERSIONS:
        return (False, "BAD_SOURCE_VER", "[AUTO_JSON] 铁锁5校验失败: source_version={0} 不支持".format(repr(src_ver)))
    sys_ver = str(payload.get("system_version") or "").strip()
    if sys_ver and sys_ver not in ACCEPTED_SOURCE_VERSIONS:
        return (False, "BAD_SYS_VER", "[AUTO_JSON] 铁锁5校验失败: system_version={0} 不支持".format(repr(sys_ver)))
    acct = str(payload.get("account_id") or "").strip()
    if acct and acct != str(ACCOUNT_ID or "").strip():
        return (False, "ACCT_MISMATCH", "[AUTO_JSON] 铁锁5校验失败: account_id={0} != {1}".format(acct, ACCOUNT_ID))

    buy_cfg = payload.get("buy")
    if not isinstance(buy_cfg, dict):
        return (False, "BUY_NOT_DICT", "[AUTO_JSON] 铁锁5校验失败: 缺少 buy 字典")
    sell_cfg = payload.get("sell")
    if sell_cfg is None:
        sell_cfg = {}
    if not isinstance(sell_cfg, dict):
        return (False, "SELL_NOT_DICT", "[AUTO_JSON] 铁锁5校验失败: sell 必须为字典")

    if check_buy:
        b_mode = buy_cfg.get("BUY_MODE", "NONE")
        if b_mode not in _VALID_BUY_MODES:
            return (False, "BAD_BUY_MODE", "[AUTO_JSON] 铁锁5校验失败: BUY_MODE={0} 非法".format(repr(b_mode)))
        b_code_val = buy_cfg.get("BUY_CODE", "")
        if b_code_val is None:
            b_code_raw = ""
        elif not isinstance(b_code_val, str):
            return (False, "BAD_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: BUY_CODE 必须为字符串")
        else:
            b_code_raw = b_code_val
            if b_code_raw:
                ce = _validate_stock_code(b_code_raw, "BUY_CODE")
                if ce:
                    return (False, "BAD_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
        b_basket_raw = buy_cfg.get("BUY_BASKET", [])
        b_basket_clean = []
        if b_basket_raw is not None:
            if not isinstance(b_basket_raw, list):
                return (False, "BAD_BASKET", "[AUTO_JSON] 铁锁5校验失败: BUY_BASKET 须为列表")
            for bc in b_basket_raw:
                if (not isinstance(bc, str)) or (not bc.strip()):
                    return (False, "BAD_BASKET_CODE", "[AUTO_JSON] 铁锁5校验失败: BUY_BASKET 含非字符串或空代码")
                ce = _validate_stock_code(bc, "BUY_BASKET")
                if ce:
                    return (False, "BAD_BASKET_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
                b_basket_clean.append(bc)
        if b_code_raw and b_basket_clean:
            return (False, "BAD_BUY_MUTEX", "[AUTO_JSON] 铁锁5校验失败: BUY_CODE 与 BUY_BASKET 互斥")
        if "BUY_BASKET_REF" in buy_cfg and buy_cfg["BUY_BASKET_REF"] is not None:
            b_ref_chk = buy_cfg["BUY_BASKET_REF"]
            if not isinstance(b_ref_chk, dict):
                return (False, "BAD_BASKET_REF", "[AUTO_JSON] 铁锁5校验失败: BUY_BASKET_REF 须为字典")
            for rk in b_ref_chk.keys():
                if (not isinstance(rk, str)) or (not rk.strip()):
                    return (False, "BAD_BASKET_REF_KEY", "[AUTO_JSON] 铁锁5校验失败: BUY_BASKET_REF 含空键")
                ce = _validate_stock_code(rk, "BUY_BASKET_REF键")
                if ce:
                    return (False, "BAD_BASKET_REF_KEY", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
        if "BUY_STRATEGY" in buy_cfg or b_mode != "NONE":
            b_strat = buy_cfg.get("BUY_STRATEGY", "s_2to3")
            if b_mode != "NONE":
                if b_strat not in _VALID_BUY_STRATEGIES:
                    return (False, "BAD_BUY_STRAT", "[AUTO_JSON] 铁锁5校验失败: BUY_STRATEGY={0} 非法或已退役".format(repr(b_strat)))
            elif b_strat not in ("", None) and b_strat not in _VALID_BUY_STRATEGIES:
                return (False, "BAD_BUY_STRAT", "[AUTO_JSON] 铁锁5校验失败: BUY_STRATEGY={0} 非法或已退役".format(repr(b_strat)))
        if b_mode != "NONE":
            if b_mode in ("OPEN_DIRECT", "TAIL_DIRECT"):
                b_code = buy_cfg.get("BUY_CODE", "")
                if not b_code:
                    return (False, "EMPTY_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: {0} 缺少 BUY_CODE".format(b_mode))
                ce = _validate_stock_code(b_code, "BUY_CODE")
                if ce:
                    return (False, "BAD_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
                if b_mode == "TAIL_DIRECT" and buy_cfg.get("BUY_STRATEGY") != "s_duli_4b":
                    return (False, "BAD_TAIL_STRAT", "[AUTO_JSON] 铁锁5校验失败: TAIL_DIRECT 仅允许 BUY_STRATEGY='s_duli_4b'")
                if (not _v25_is_num(buy_cfg.get("BUY_OPEN_REF_PX"))) or _safe_pos_float(buy_cfg.get("BUY_OPEN_REF_PX"), 0.0) <= 0.0:
                    return (False, "BAD_OPEN_REF", "[AUTO_JSON] 铁锁5校验失败: {0} BUY_OPEN_REF_PX 必须>0".format(b_mode))
                if (not _v25_is_num(buy_cfg.get("BUY_LIMIT_PX"))) or _safe_pos_float(buy_cfg.get("BUY_LIMIT_PX"), 0.0) <= 0.0:
                    return (False, "BAD_LIMIT_PX", "[AUTO_JSON] 铁锁5校验失败: {0} BUY_LIMIT_PX 必须>0".format(b_mode))
            elif b_mode == "BREAKOUT":
                b_code = buy_cfg.get("BUY_CODE", "")
                if not b_code:
                    return (False, "EMPTY_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: BREAKOUT 缺少 BUY_CODE")
                ce = _validate_stock_code(b_code, "BUY_CODE")
                if ce:
                    return (False, "BAD_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
                if (not _v25_is_num(buy_cfg.get("BUY_TRIGGER_PX"))) or _safe_pos_float(buy_cfg.get("BUY_TRIGGER_PX"), 0.0) <= 0.0:
                    return (False, "BAD_TRIG_PX", "[AUTO_JSON] 铁锁5校验失败: BREAKOUT BUY_TRIGGER_PX 必须>0")
                if (not _v25_is_num(buy_cfg.get("BUY_LIMIT_PX"))) or _safe_pos_float(buy_cfg.get("BUY_LIMIT_PX"), 0.0) <= 0.0:
                    return (False, "BAD_LIMIT_PX", "[AUTO_JSON] 铁锁5校验失败: BREAKOUT BUY_LIMIT_PX 必须>0")
                if "BUY_OPEN_REF_PX" in buy_cfg:
                    if (not _v25_is_num(buy_cfg.get("BUY_OPEN_REF_PX"))) or _safe_nonneg_float(buy_cfg.get("BUY_OPEN_REF_PX"), -1.0) < 0.0:
                        return (False, "BAD_OPEN_REF", "[AUTO_JSON] 铁锁5校验失败: BREAKOUT BUY_OPEN_REF_PX 非法")
            elif b_mode == "BASKET":
                b_list = buy_cfg.get("BUY_BASKET")
                b_ref = buy_cfg.get("BUY_BASKET_REF")
                if (not isinstance(b_list, list)) or (not b_basket_clean):
                    return (False, "EMPTY_BASKET", "[AUTO_JSON] 铁锁5校验失败: BASKET 缺少 BUY_BASKET")
                if not isinstance(b_ref, dict):
                    return (False, "BAD_BASKET_REF", "[AUTO_JSON] 铁锁5校验失败: BASKET 缺少 BUY_BASKET_REF")
                for bc in b_basket_clean:
                    ce = _validate_stock_code(bc, "BUY_BASKET")
                    if ce:
                        return (False, "BAD_BASKET_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
                    ri = b_ref.get(bc)
                    if not isinstance(ri, dict):
                        return (False, "MISS_BASKET_REF", "[AUTO_JSON] 铁锁5校验失败: BUY_BASKET_REF 缺 {0}".format(bc))
                    if _safe_pos_float(ri.get("open"), 0.0) <= 0.0:
                        return (False, "BAD_BASKET_OPEN", "[AUTO_JSON] 铁锁5校验失败: {0} open<=0".format(bc))
                    if _safe_pos_float(ri.get("zt"), 0.0) <= 0.0 and _safe_pos_float(ri.get("pre_close"), 0.0) <= 0.0:
                        return (False, "BAD_BASKET_ZT", "[AUTO_JSON] 铁锁5校验失败: {0} 缺有效 zt/pre_close".format(bc))
        for bfk in _V25_BUY_FLOAT_KEYS:
            if bfk in buy_cfg and buy_cfg[bfk] is not None:
                if not _v25_is_num(buy_cfg[bfk]):
                    return (False, "BAD_BUY_NUM", "[AUTO_JSON] 铁锁5校验失败: {0} 须为有限数值".format(bfk))
                fv = _safe_float(buy_cfg[bfk], -1.0)
                if bfk == "BUY_CASH_RATIO":
                    if fv <= 0.0 or fv > 1.0:
                        return (False, "BAD_CASH_RATIO", "[AUTO_JSON] 铁锁5校验失败: BUY_CASH_RATIO 须在 (0, 1]")
                elif fv < 0.0:
                    return (False, "BAD_BUY_NEG", "[AUTO_JSON] 铁锁5校验失败: {0} 不能为负".format(bfk))
        for bik in _V25_BUY_INT_KEYS:
            if bik in buy_cfg and buy_cfg[bik] is not None:
                if (not _v25_is_int_strict(buy_cfg[bik])) or buy_cfg[bik] < 0:
                    return (False, "BAD_BUY_INT", "[AUTO_JSON] 铁锁5校验失败: {0} 须为非负整数".format(bik))
                if bik == "BUY_CANCEL_HHMM" and (not _is_valid_hhmm_or_zero(buy_cfg[bik])):
                    return (False, "BAD_BUY_HHMM", "[AUTO_JSON] 铁锁5校验失败: BUY_CANCEL_HHMM 非法")
        for bbk in _V25_BUY_BOOL_KEYS:
            if bbk in buy_cfg and buy_cfg[bbk] is not None and (not isinstance(buy_cfg[bbk], bool)):
                return (False, "BAD_BUY_BOOL", "[AUTO_JSON] 铁锁5校验失败: {0} 须为布尔值".format(bbk))

    if check_sell:
        s_code_val = sell_cfg.get("SELL_CODE", "")
        if s_code_val is None:
            s_code = ""
        elif not isinstance(s_code_val, str):
            return (False, "BAD_SELL_CODE", "[AUTO_JSON] 铁锁5校验失败: SELL_CODE 必须为字符串")
        else:
            s_code = s_code_val
            if s_code:
                ce = _validate_stock_code(s_code, "SELL_CODE")
                if ce:
                    return (False, "BAD_SELL_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
        s_basket = sell_cfg.get("SELL_BASKET", [])
        s_basket_clean = []
        if s_basket is not None:
            if not isinstance(s_basket, list):
                return (False, "BAD_SELL_BASKET", "[AUTO_JSON] 铁锁5校验失败: SELL_BASKET 须为列表")
            for sc in s_basket:
                if (not isinstance(sc, str)) or (not sc.strip()):
                    return (False, "BAD_SELL_BASKET_CODE", "[AUTO_JSON] 铁锁5校验失败: SELL_BASKET 含非字符串或空代码")
                ce = _validate_stock_code(sc, "SELL_BASKET")
                if ce:
                    return (False, "BAD_SELL_BASKET_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
                s_basket_clean.append(sc)
        if s_code and s_basket_clean:
            return (False, "BAD_SELL_MUTEX", "[AUTO_JSON] 铁锁5校验失败: SELL_CODE 与 SELL_BASKET 互斥")
        if "SELL_BASKET_REF" in sell_cfg and sell_cfg["SELL_BASKET_REF"] is not None:
            s_ref_chk = sell_cfg["SELL_BASKET_REF"]
            if not isinstance(s_ref_chk, dict):
                return (False, "BAD_SBASKET_REF", "[AUTO_JSON] 铁锁5校验失败: SELL_BASKET_REF 须为字典")
            for rk in s_ref_chk.keys():
                if (not isinstance(rk, str)) or (not rk.strip()):
                    return (False, "BAD_SBASKET_REF_KEY", "[AUTO_JSON] 铁锁5校验失败: SELL_BASKET_REF 含空键")
                ce = _validate_stock_code(rk, "SELL_BASKET_REF键")
                if ce:
                    return (False, "BAD_SBASKET_REF_KEY", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
        if "SELL_STRATEGY" in sell_cfg:
            s_strat = sell_cfg.get("SELL_STRATEGY")
            if (s_code or s_basket_clean) and s_strat not in _VALID_SELL_STRATEGIES:
                return (False, "BAD_SELL_STRAT", "[AUTO_JSON] 铁锁5校验失败: SELL_STRATEGY 非法")
            if s_strat not in ("", None) and s_strat not in _VALID_SELL_STRATEGIES:
                return (False, "BAD_SELL_STRAT", "[AUTO_JSON] 铁锁5校验失败: SELL_STRATEGY 非法")
        if "SELL_1455_MODE" in sell_cfg and sell_cfg["SELL_1455_MODE"] not in _VALID_1455_MODES:
            return (False, "BAD_1455_MODE", "[AUTO_JSON] 铁锁5校验失败: SELL_1455_MODE 非法")
        if "SELL_1455_YANG_SUBMODE" in sell_cfg and sell_cfg["SELL_1455_YANG_SUBMODE"] not in _VALID_YANG_SUBMODES:
            return (False, "BAD_YANG_SUBMODE", "[AUTO_JSON] 铁锁5校验失败: SELL_1455_YANG_SUBMODE 非法")
        if "SELL_BASKET_MODE" in sell_cfg and sell_cfg["SELL_BASKET_MODE"] not in _VALID_SELL_BASKET_MODES:
            return (False, "BAD_SBASKET_MODE", "[AUTO_JSON] 铁锁5校验失败: SELL_BASKET_MODE 非法")
        if "SELL_OPEN_INIT_LEVEL" in sell_cfg and sell_cfg["SELL_OPEN_INIT_LEVEL"] is not None:
            if sell_cfg["SELL_OPEN_INIT_LEVEL"] not in _VALID_SELL_INIT_LEVELS:
                return (False, "BAD_SELL_INIT_LVL", "[AUTO_JSON] 铁锁5校验失败: SELL_OPEN_INIT_LEVEL 非法")
        for sfk in _V25_SELL_FLOAT_KEYS:
            if sfk in sell_cfg and sell_cfg[sfk] is not None:
                if not _v25_is_num(sell_cfg[sfk]):
                    return (False, "BAD_SELL_NUM", "[AUTO_JSON] 铁锁5校验失败: {0} 须为有限数值".format(sfk))
                fv = _safe_float(sell_cfg[sfk], None)
                if sfk == "SELL_2TO3_PM_MAX_PCT":
                    if fv is None or fv < -20.0 or fv > 20.0:
                        return (False, "BAD_PM_PCT", "[AUTO_JSON] 铁锁5校验失败: SELL_2TO3_PM_MAX_PCT 越界")
                elif sfk == "SELL_LINKED_BO_WARN_PCT":
                    if fv is None or fv < -1.0 or (fv < 0.0 and abs(fv + 1.0) > 1e-6) or fv > 10.0:
                        return (False, "BAD_LINKED_BO", "[AUTO_JSON] 铁锁5校验失败: SELL_LINKED_BO_WARN_PCT 须为 -1.0 或 [0, 10]")
                elif fv is None or fv < 0.0:
                    return (False, "BAD_SELL_NEG", "[AUTO_JSON] 铁锁5校验失败: {0} 不能为负".format(sfk))
        for sik in _V25_SELL_INT_KEYS:
            if sik in sell_cfg and sell_cfg[sik] is not None:
                if not _v25_is_int_strict(sell_cfg[sik]):
                    return (False, "BAD_SELL_INT", "[AUTO_JSON] 铁锁5校验失败: {0} 须为整数".format(sik))
                iv = sell_cfg[sik]
                if sik in ("SELL_GUARD_START_HHMM", "SELL_3TO4_REOPEN_START_HHMM", "SELL_20CM_TRAIL_START_HHMM", "SELL_2TO3_UNSEAL_HHMM", "SELL_2TO3_PM_HHMM"):
                    if not _is_valid_hhmm_or_zero(iv):
                        return (False, "BAD_SELL_HHMM", "[AUTO_JSON] 铁锁5校验失败: {0} 时间格式非法".format(sik))
                elif sik == "SELL_3TO4_RISK7_CNT":
                    if iv < 0:
                        return (False, "BAD_RISK7", "[AUTO_JSON] 铁锁5校验失败: SELL_3TO4_RISK7_CNT 不能为负")
                elif sik == "SELL_OPEN_DELAY_SEC":
                    if iv < 0 or iv > 180:
                        return (False, "BAD_SELL_DELAY", "[AUTO_JSON] 铁锁5校验失败: SELL_OPEN_DELAY_SEC 须在 [0, 180]")
                elif sik == "SELL_OPEN_UPTREND_MAX_SEC":
                    if iv < 0 or iv > 180:
                        return (False, "BAD_SELL_UPTREND_MAX", "[AUTO_JSON] 铁锁5校验失败: SELL_OPEN_UPTREND_MAX_SEC 须在 [0, 180]")
                elif sik == "SELL_CHASE_STEP_SEC":
                    if iv < 2 or iv > 60:
                        return (False, "BAD_SELL_STEP", "[AUTO_JSON] 铁锁5校验失败: SELL_CHASE_STEP_SEC 须在 [2, 60]")
                elif sik == "SELL_HARD_FLOOR_SEC":
                    if iv < 0 or iv > 300:
                        return (False, "BAD_SELL_HFLOOR", "[AUTO_JSON] 铁锁5校验失败: SELL_HARD_FLOOR_SEC 须在 [0, 300]")
                elif iv < 1:
                    return (False, "BAD_SELL_INT_POS", "[AUTO_JSON] 铁锁5校验失败: {0} 须>=1".format(sik))
        for sbk in _V25_SELL_BOOL_KEYS:
            if sbk in sell_cfg and sell_cfg[sbk] is not None and (not isinstance(sell_cfg[sbk], bool)):
                return (False, "BAD_SELL_BOOL", "[AUTO_JSON] 铁锁5校验失败: {0} 须为布尔值".format(sbk))
        eff_delay_v = sell_cfg["SELL_OPEN_DELAY_SEC"] if ("SELL_OPEN_DELAY_SEC" in sell_cfg and sell_cfg["SELL_OPEN_DELAY_SEC"] is not None) else _safe_int(SELL_OPEN_DELAY_SEC, 3)
        eff_up_max_v = sell_cfg["SELL_OPEN_UPTREND_MAX_SEC"] if ("SELL_OPEN_UPTREND_MAX_SEC" in sell_cfg and sell_cfg["SELL_OPEN_UPTREND_MAX_SEC"] is not None) else _safe_int(SELL_OPEN_UPTREND_MAX_SEC, 0)
        eff_init_v = str(sell_cfg["SELL_OPEN_INIT_LEVEL"] if ("SELL_OPEN_INIT_LEVEL" in sell_cfg and sell_cfg["SELL_OPEN_INIT_LEVEL"] is not None) else (SELL_OPEN_INIT_LEVEL or "bid2")).strip().lower()
        if eff_up_max_v > 0 and eff_up_max_v < eff_delay_v:
            return (False, "BAD_SELL_UPTREND_RANGE", "[AUTO_JSON] 铁锁5校验失败: SELL_OPEN_UPTREND_MAX_SEC({0}) 不得小于 SELL_OPEN_DELAY_SEC({1})".format(eff_up_max_v, eff_delay_v))
        if eff_init_v == "prebury" and eff_up_max_v > 0:
            return (False, "BAD_SELL_PREBURY_UPTREND", "[AUTO_JSON] 铁锁5校验失败: SELL_OPEN_INIT_LEVEL='prebury' 禁止开启 SELL_OPEN_UPTREND_MAX_SEC({0})".format(eff_up_max_v))

    return (True, "", "")


def _v25_log_reject_once(st, rej_key, msg):
    if st.get("auto_json_last_rej_key") != rej_key:
        st["auto_json_last_rej_key"] = rej_key
        _log(msg)


def _v25_capture_manual_boot_cfg(st):
    m_buy = bool(str(BUY_CODE or "").strip()) or bool([c for c in (BUY_BASKET or []) if c])
    m_sell = bool(str(SELL_CODE or "").strip()) or bool([c for c in (SELL_BASKET or []) if c])
    st["auto_json_manual_buy"] = m_buy
    st["auto_json_manual_sell"] = m_sell


def _v25_apply_payload_to_globals(today_str, buy_cfg, sell_cfg, inject_buy=True, inject_sell=True, force_buy_none=False, reset_buy_defaults=False, reset_sell_defaults=False):
    g = globals()
    g["TRADE_DATE"] = str(today_str)
    if inject_buy:
        if force_buy_none:
            g["BUY_MODE"] = "NONE"
            g["BUY_CODE"] = ""
            g["BUY_TRIGGER_PX"] = 0.0
            g["BUY_LIMIT_PX"] = 0.0
            g["BUY_OPEN_REF_PX"] = 0.0
            g["BUY_BASKET"] = []
            g["BUY_BASKET_REF"] = {}
        else:
            is_tail_buy = reset_buy_defaults or (str(buy_cfg.get("BUY_MODE") or "") == "TAIL_DIRECT")
            if is_tail_buy:
                g["BUY_CODE"] = ""
                g["BUY_BASKET"] = []
                g["BUY_BASKET_REF"] = {}
                g["BUY_TRIGGER_PX"] = 0.0
                g["BUY_LIMIT_PX"] = 0.0
                g["BUY_OPEN_REF_PX"] = 0.0
                g["BUY_OPEN_MAX_CHASE_PCT"] = 1.5
                g["BUY_CANCEL_HHMM"] = 1500
                g["BUY_FIXED_SHARES"] = 0
                g["BUY_MAX_CASH"] = 0.0
                g["BUY_CASH_RATIO"] = 0.995
                g["BUY_MIN_CASH"] = 5000.0
                g["BUY_OPEN_PRE_BURY"] = False
                g["BUY_SWAP_INCREMENTAL"] = False
                g["BUY_BREAKOUT_CHASE_ONCE"] = False
            for k in _V25_BUY_STR_KEYS:
                if k in buy_cfg and buy_cfg[k] is not None:
                    if k == "BUY_STRATEGY" and (not str(buy_cfg[k]).strip()):
                        continue
                    g[k] = str(buy_cfg[k])
            for k in _V25_BUY_FLOAT_KEYS:
                if k in buy_cfg and buy_cfg[k] is not None:
                    g[k] = float(buy_cfg[k])
            for k in _V25_BUY_INT_KEYS:
                if k in buy_cfg and buy_cfg[k] is not None:
                    g[k] = int(buy_cfg[k])
            for k in _V25_BUY_BOOL_KEYS:
                if k in buy_cfg and buy_cfg[k] is not None:
                    g[k] = bool(buy_cfg[k])
            if "BUY_BASKET" in buy_cfg and isinstance(buy_cfg["BUY_BASKET"], list):
                g["BUY_BASKET"] = [str(x) for x in buy_cfg["BUY_BASKET"] if str(x or "").strip()]
            if "BUY_BASKET_REF" in buy_cfg and isinstance(buy_cfg["BUY_BASKET_REF"], dict):
                g["BUY_BASKET_REF"] = dict(buy_cfg["BUY_BASKET_REF"])
    if inject_sell:
        if reset_sell_defaults:
            g["SELL_CODE"] = ""
            g["SELL_STRATEGY"] = "s_5ban"
            g["SELL_PRE_CLOSE"] = 0.0
            g["SELL_ZT_PX"] = 0.0
            g["SELL_0925_CUT_BELOW"] = 0.0
            g["SELL_0925_TP_ABOVE"] = 0.0
            g["SELL_PRE_LIMIT_TP_PX"] = 0.0
            g["SELL_1030_VWAP_CUT"] = False
            g["SELL_1430_ZHA_BAN_RUN"] = False
            g["SELL_1430_REQUIRE_1030_ZT"] = True
            g["SELL_GUARD_START_HHMM"] = 0
            g["SELL_1455_MODE"] = "NONE"
            g["SELL_BASKET"] = []
            g["SELL_BASKET_REF"] = {}
            g["SELL_OPEN_DELAY_SEC"] = 0
            g["SELL_OPEN_UPTREND_MAX_SEC"] = 0
            g["SELL_OPEN_INIT_LEVEL"] = "bid2"
            g["SELL_CHASE_STEP_SEC"] = 6
            g["SELL_HARD_FLOOR_SEC"] = 12
            g["SELL_LINKED_BO_WARN_PCT"] = -1.0
            g["SELL_V232_3TO4_ENABLED"] = False
            g["SELL_V232_20CM_ENABLED"] = False
            g["SELL_V232_2TO3_ENABLED"] = False
            g["SELL_V232_DULI_20CM_ENABLED"] = False
        for k in _V25_SELL_STR_KEYS:
            if k in sell_cfg and sell_cfg[k] is not None:
                if k == "SELL_STRATEGY" and (not str(sell_cfg[k]).strip()):
                    continue
                g[k] = str(sell_cfg[k])
        for k in _V25_SELL_FLOAT_KEYS:
            if k in sell_cfg and sell_cfg[k] is not None:
                g[k] = float(sell_cfg[k])
        for k in _V25_SELL_INT_KEYS:
            if k in sell_cfg and sell_cfg[k] is not None:
                g[k] = int(sell_cfg[k])
        for k in _V25_SELL_BOOL_KEYS:
            if k in sell_cfg and sell_cfg[k] is not None:
                g[k] = bool(sell_cfg[k])
        if "SELL_BASKET" in sell_cfg and isinstance(sell_cfg["SELL_BASKET"], list):
            g["SELL_BASKET"] = [str(x) for x in sell_cfg["SELL_BASKET"] if str(x or "").strip()]
        if "SELL_BASKET_REF" in sell_cfg and isinstance(sell_cfg["SELL_BASKET_REF"], dict):
            g["SELL_BASKET_REF"] = dict(sell_cfg["SELL_BASKET_REF"])

# -*- coding: utf-8 -*-
"""astock_mac.emitter_config — 策略层级常量、字段规范、默认买卖参数与 Facade 钩子。"""
from __future__ import annotations

import sys

from astock_mac.common import (
    ABN12_ACTIVE_POS_PATH,
    BRIDGE_DIR,
    DEFAULT_ACCOUNT_ID,
    DULI4B_ACTIVE_POS_PATH,
    DULI_KAYIDONG_ACTIVE_POS_PATH,
    FEATURE_TABLE1_PATH,
    LIVE_SNAPSHOT_PATH,
    MANUAL_PARK_KEEP_ZT_20CM_TH,
    MANUAL_PARK_KEEP_ZT_TH,
    MANUAL_PARK_OPEN_BLACKLIST,
    PROD_SIGNAL_PATH,
    ROOT,
    SCRIPTS_DIR,
    SIM_DIR,
    TEST_SIGNAL_PATH,
    TOMORROW_SELL_PLAN_PATH,
    TZ_CST,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

DISPLAY_VERSION = "S6.2"
SYSTEM_VERSION = "V25.4"
SOURCE_VERSION = "V23.2_Full"
SCHEMA_VERSION = "v25_daily_order_signal_v1"
RANGLU_20CM_STRATEGIES = frozenset({"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"})
TIER2_ABN_STRATEGIES = frozenset({"s_abn12"})
TIER2_DULI4B_STRATEGIES = frozenset({"s_duli_4b"})
TIER2_UNCOND_YIELD_STRATEGIES = TIER2_ABN_STRATEGIES | TIER2_DULI4B_STRATEGIES
TIER2_YIELD_STRATEGIES = RANGLU_20CM_STRATEGIES | TIER2_UNCOND_YIELD_STRATEGIES
PRIORITY_S4_STRATEGIES = frozenset({"s_5ban", "s_duli_kayidong", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong"})
PRIORITY_ABOVE_ABN_STRATEGIES = PRIORITY_S4_STRATEGIES | RANGLU_20CM_STRATEGIES | frozenset({"s_20cm"})
PRIORITY_ABOVE_DULI4B_STRATEGIES = PRIORITY_ABOVE_ABN_STRATEGIES | TIER2_ABN_STRATEGIES
ACTIVE_BUY_STRATEGIES = (
    "s_duli_kayidong", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong",
    "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12", "s_duli_4b",
)
TIER0_STRATEGIES = ("duli_5b", "duli_kayidong", "duli_20cm")
RETIRED_BUY_STRATEGIES = frozenset({"s_pry", "pry", "s_fund", "s_20cm_deepopen", "20cm_deepopen"})
RETIRED_STRATEGIES = RETIRED_BUY_STRATEGIES

STRAT_ID_MAP = {
    "1to2": "s_1to2", "2to3": "s_2to3", "3to4": "s_3to4", "4to5": "s_4to5",
    "high": "s_high", "pry": "s_pry", "20cm": "s_20cm_deepopen", "20cm_deepopen": "s_20cm_deepopen",
    "5ban": "s_5ban", "duli_5b": "s_5ban", "s_duli_5b": "s_5ban", "duli5b": "s_5ban",
    "duli_kayidong": "s_duli_kayidong", "s_duli_kayidong": "s_duli_kayidong", "kayidong": "s_duli_kayidong", "独立卡异动": "s_duli_kayidong",
    "duli_20cm": "s_duli_20cm", "s_duli_20cm": "s_duli_20cm", "duli20cm": "s_duli_20cm",
    "fangong": "s_fangong", "s_1to2": "s_1to2", "s_2to3": "s_2to3", "s_3to4": "s_3to4", "s_4to5": "s_4to5",
    "s_high": "s_high", "s_pry": "s_pry", "s_20cm": "s_20cm", "s_20cm_deepopen": "s_20cm_deepopen",
    "s_20cm_l4_v11": "s_20cm_l4_v11", "20cm_l4_v11": "s_20cm_l4_v11", "L4_V11_DeepOpen": "s_20cm_l4_v11",
    "s_20cm_l2_inst": "s_20cm_l2_inst", "20cm_l2_inst": "s_20cm_l2_inst", "L2_Inst": "s_20cm_l2_inst",
    "s_20cm_l1_lowopen": "s_20cm_l1_lowopen", "20cm_l1_lowopen": "s_20cm_l1_lowopen", "L1_LowOpen": "s_20cm_l1_lowopen",
    "s_5ban": "s_5ban", "s_fangong": "s_fangong",
    "s_abn12": "s_abn12", "abn12": "s_abn12", "S4_Pure": "s_abn12", "C3_A14": "s_abn12",
    "s_duli_4b": "s_duli_4b", "duli_4b": "s_duli_4b", "独立四板": "s_duli_4b",
    "s_a2_tech_top2_yield": "s_a2_tech_top2_yield", "a2_tech_top2_yield": "s_a2_tech_top2_yield",
}

V232_SELL_KEYS_3TO4 = (
    "SELL_V232_3TO4_ENABLED", "SELL_3TO4_RISK7_CNT", "SELL_3TO4_REOPEN_START_HHMM", "SELL_3TO4_REOPEN_CNT_MIN",
)
V232_SELL_KEYS_20CM = (
    "SELL_V232_20CM_ENABLED", "SELL_20CM_TRAIL_START_HHMM", "SELL_20CM_TRAIL_ARM_PCT", "SELL_20CM_TRAIL_DD_PP",
)
V232_SELL_KEYS_2TO3 = (
    "SELL_V232_2TO3_ENABLED", "SELL_2TO3_BUY_DAY_SEALED", "SELL_2TO3_HOLD_DAY",
    "SELL_2TO3_UNSEAL_HHMM", "SELL_2TO3_UNSEAL_BARS", "SELL_2TO3_PM_HHMM", "SELL_2TO3_PM_BARS", "SELL_2TO3_PM_MAX_PCT",
)
V232_SELL_BOOL_KEYS = frozenset({
    "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN", "SELL_1430_REQUIRE_1030_ZT",
    "SELL_V232_3TO4_ENABLED", "SELL_V232_20CM_ENABLED", "SELL_V232_2TO3_ENABLED", "SELL_2TO3_BUY_DAY_SEALED",
})
V232_SELL_INT_KEYS = frozenset({
    "SELL_GUARD_START_HHMM", "SELL_3TO4_RISK7_CNT", "SELL_3TO4_REOPEN_START_HHMM",
    "SELL_3TO4_REOPEN_CNT_MIN", "SELL_20CM_TRAIL_START_HHMM", "SELL_2TO3_HOLD_DAY",
    "SELL_2TO3_UNSEAL_HHMM", "SELL_2TO3_UNSEAL_BARS", "SELL_2TO3_PM_HHMM", "SELL_2TO3_PM_BARS",
})
V232_SELL_FLOAT_KEYS = frozenset({
    "SELL_PRE_CLOSE", "SELL_ZT_PX", "SELL_0925_CUT_BELOW", "SELL_0925_TP_ABOVE",
    "SELL_PRE_LIMIT_TP_PX", "SELL_GUARD_ACTIVATE_PCT", "SELL_GUARD_FLOOR_PCT",
    "SELL_1455_YANG_MIN_PCT", "SELL_20CM_TRAIL_ARM_PCT", "SELL_20CM_TRAIL_DD_PP", "SELL_2TO3_PM_MAX_PCT",
})

IDX_5Y_CACHE_PATH = SIM_DIR / "backtests_astock" / "sandbox_lab" / "index_klines_5y_cache.json"
RD049_IDX_CACHE_PATH = SIM_DIR / "data" / "rd049_index_kline_cache.json"
CACHE_1TO2_PATH = SIM_DIR / "data" / "1to2_premarket_cache.json"
CACHE_3TO4_PATH = SIM_DIR / "data" / "3to4_premarket_cache.json"


def _em(attr: str, default=None):
    """Dynamic facade hook so monkeypatches on v231_auto_signal_json_emitter propagate in both import & __main__ modes."""
    mod = sys.modules.get("v231_auto_signal_json_emitter")
    if mod is None:
        main_mod = sys.modules.get("__main__")
        if main_mod is not None and str(getattr(main_mod, "__file__", "")).endswith("v231_auto_signal_json_emitter.py"):
            mod = main_mod
    return getattr(mod, attr, default) if mod is not None else default


def default_buy_params() -> dict:
    return {
        "BUY_MODE": "NONE",
        "BUY_STRATEGY": "s_2to3",
        "BUY_CODE": "",
        "BUY_TRIGGER_PX": 0.0,
        "BUY_LIMIT_PX": 0.0,
        "BUY_OPEN_REF_PX": 0.0,
        "BUY_OPEN_MAX_CHASE_PCT": 3.5,
        "BUY_OPEN_PRE_BURY": True,
        "BUY_CANCEL_HHMM": 0,
        "BUY_CASH_RATIO": 0.995,
        "BUY_MIN_CASH": 20000.0,
        "BUY_MAX_CASH": 0.0,
        "BUY_FIXED_SHARES": 0,
        "BUY_BASKET": [],
        "BUY_BASKET_REF": {},
        "BUY_BASKET_MAX_CHASE_PCT": 3.0,
        "BUY_SWAP_INCREMENTAL": True,
        "BUY_SWAP_MIN_SLICE_CASH": 10000.0,
        "BUY_BREAKOUT_CHASE_ONCE": True,
    }


def default_sell_params() -> dict:
    return {
        "SELL_CODE": "",
        "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 0.0,
        "SELL_ZT_PX": 0.0,
        "SELL_0925_CUT_BELOW": 0.0,
        "SELL_0925_TP_ABOVE": 0.0,
        "SELL_PRE_LIMIT_TP_PX": 0.0,
        "SELL_1030_VWAP_CUT": False,
        "SELL_1430_ZHA_BAN_RUN": False,
        "SELL_1430_REQUIRE_1030_ZT": True,
        "SELL_GUARD_START_HHMM": 1345,
        "SELL_GUARD_ACTIVATE_PCT": 8.5,
        "SELL_GUARD_FLOOR_PCT": 6.5,
        "SELL_1455_MODE": "CLOSE_NOT_ZT",
        "SELL_1455_YANG_MIN_PCT": 0.0,
        "SELL_1455_YANG_SUBMODE": "AUTO",
        "SELL_BASKET": [],
        "SELL_BASKET_MODE": "OPEN_CLEAR",
        "SELL_BASKET_REF": {},
        # V25.4 卖单微结构阶梯、3s bid1上行拐头卖与 BREAKOUT 盘中条件联动字段
        "SELL_OPEN_DELAY_SEC": 3,
        "SELL_OPEN_UPTREND_MAX_SEC": 0,
        "SELL_OPEN_INIT_LEVEL": "bid2",
        "SELL_CHASE_STEP_SEC": 6,
        "SELL_HARD_FLOOR_SEC": 12,
        "SELL_LINKED_BO_WARN_PCT": -1.0,
        # V23.2 盘中分时卖点深化字段 (s_3to4 / s_20cm / s_2to3 严格物理隔离)
        "SELL_V232_3TO4_ENABLED": True,
        "SELL_3TO4_RISK7_CNT": 0,
        "SELL_3TO4_REOPEN_START_HHMM": 1000,
        "SELL_3TO4_REOPEN_CNT_MIN": 2,
        "SELL_V232_20CM_ENABLED": True,
        "SELL_20CM_TRAIL_START_HHMM": 1315,
        "SELL_20CM_TRAIL_ARM_PCT": 8.0,
        "SELL_20CM_TRAIL_DD_PP": 3.5,
        "SELL_V232_2TO3_ENABLED": True,
        "SELL_2TO3_BUY_DAY_SEALED": True,
        "SELL_2TO3_HOLD_DAY": 1,
        "SELL_2TO3_UNSEAL_HHMM": 1030,
        "SELL_2TO3_UNSEAL_BARS": 4,
        "SELL_2TO3_PM_HHMM": 1330,
        "SELL_2TO3_PM_BARS": 3,
        "SELL_2TO3_PM_MAX_PCT": -2.0,
    }

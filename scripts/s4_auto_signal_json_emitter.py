#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s4_auto_signal_json_emitter.py — S4.2 统一命名入口（薄包装直调 v231_auto_signal_json_emitter.py）
============================================================================================
保留 v231_auto_signal_json_emitter.py 为底层实现以 100% 兼容既有调用方与 LaunchAgents，零代码重复；
JSON wire 保持 system_version="V25.0" / source_version="V23.2_Full" 兼容，附 display_version="S4.2"。
"""
from pathlib import Path
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import v231_auto_signal_json_emitter as _impl  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION after imports!"

DISPLAY_VERSION = _impl.DISPLAY_VERSION
SYSTEM_VERSION = _impl.SYSTEM_VERSION
SCHEMA_VERSION = _impl.SCHEMA_VERSION
SOURCE_VERSION = _impl.SOURCE_VERSION
ACTIVE_BUY_STRATEGIES = _impl.ACTIVE_BUY_STRATEGIES
TIER0_STRATEGIES = _impl.TIER0_STRATEGIES
RETIRED_BUY_STRATEGIES = _impl.RETIRED_BUY_STRATEGIES
RETIRED_STRATEGIES = _impl.RETIRED_STRATEGIES
RANGLU_20CM_STRATEGIES = _impl.RANGLU_20CM_STRATEGIES
PRIORITY_S4_STRATEGIES = _impl.PRIORITY_S4_STRATEGIES
apply_0925_conditional_yield = _impl.apply_0925_conditional_yield
emit_daily_signal = _impl.emit_daily_signal
build_buy_params = _impl.build_buy_params
build_sell_params = _impl.build_sell_params
build_l24_overrides_from_payload = _impl.build_l24_overrides_from_payload
main = _impl.main

if __name__ == "__main__":
    sys.exit(main())

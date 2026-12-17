# -*- coding: utf-8 -*-
"""astock_mac — Mac 端 A 股短线信号、盯盘与收盘脚本的模块化核心包。

原则：
  1. 严禁 import yfinance (D12)；严禁修改 QMT 执行器或实盘 JSON；
  2. 保持所有原脚本入口路径、CLI 参数与公开/私有导出符号 100% 向后兼容；
  3. 公共行情、快照、持仓锁、停泊仓与昨涨停口径全端唯一真源。
"""
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

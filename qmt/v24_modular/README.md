# V24.0 中金财富大 QMT 半自动执行器 (模块化工程版)

本目录将原本单文件 5,595+ 行的生产执行器拆分为 6 个严格单向依赖（DAG 零环依赖）的短模块，实现本地可维护开发与一键打包交付大 QMT。

## 目录结构

| 文件 / 目录 | 职责说明 |
|-------------|----------|
| `src/01_config_and_state.py` | 每日 09:26 参数区、标签与状态码常量、槽位与全局状态工厂、`_validate_config` 拦截 |
| `src/02_broker_and_clock.py` | NTP 防回拨时钟、涨跌停与 2% 笼子数学、`ACCOUNT`/`POSITION`/`ORDER`/`DEAL` 查询、11 参 `passorder` 与 `cancel`、行情订阅 |
| `src/03_ledger_and_reconcile.py` | 统一账本与对账层（`DEAL` 累加、重启还原、资金守恒、篮子冻结拆解与基线同步、换仓门禁） |
| `src/04_sell_guard.py` | 全 8 策略与独立五板卖出守卫（09:25 斩仓止盈、预挂 `TP_TAG`、10:30 VWAP、14:30 炸板、13:45 护利、14:55 免死/超跌、14:57 集合竞价） |
| `src/05_buy_engine.py` | 买入引擎（09:26 黄金 `+1.5%` 预埋、双保险 A/B、`BREAKOUT` 3 秒单次补追、单票与滚动篮子边卖边买、超时撤单） |
| `src/06_callbacks_and_main.py` | `orderError_callback`、`deal_callback`、`account_callback`、`on_timer`、`init`、`handlebar` 与重入锁调度 |
| `build_bundle.py` | 一键拼接 `src/01..06` 生成 `dist/v24_bigqmt_bundled_executor.py`，自动执行 5 道内建静态门禁（支持 `--copy` 写入剪贴板） |
| `verify_modular.py` | 零修改动态加载父目录 `test_v23_executor_suite.py` 执行全量等价性回归，支持 `--module` 局部秒级验证 |
| `dist/v24_bigqmt_bundled_executor.py` | 自动打包生成的单文件大 QMT 执行器（严禁手动直接编辑此文件） |

## 日常开发与打包流程

### 1. 修改源码
只编辑 `src/01_*.py` 至 `src/06_*.py` 中对应模块，不要直接改 `dist/v24_bigqmt_bundled_executor.py`。各模块须保持单向依赖（低编号模块不可调用高编号模块函数），严格兼容 Python 3.6.8 语法（禁止 f-string、海象运算符 `:=`、类型注解、内置 `round()`）。

### 2. 一键打包与 5 道门禁自检
```bash
python3 sim-portfolio/qmt/v24_modular/build_bundle.py
```
会自动验证：
1. **Gate 1**：首行为 `#encoding:gbk`，GBK 字节级无损往返，零禁用字符。
2. **Gate 2**：Python 3.6.8 AST 语法纯洁度与零内置 `round()`。
3. **Gate 3**：仅允许导入 `datetime` 与 `math`，零磁盘 IO 与外网请求。
4. **Gate 4**：默认参数安全铁锁检查（`DRY_RUN=True`、`BUY_MODE="NONE"`、目标为空）。
5. **Gate 5**：`py_compile` 编译通过 + `ruff` 零非 QMT 告警。

### 3. 全量等价性回归与局部快测
```bash
# 全量等价性回归（复用父目录 test_v23_executor_suite.py 全部用例）
python3 sim-portfolio/qmt/v24_modular/verify_modular.py

# 局部模块秒级快测（static | sell | buy_single | buy_basket | callbacks）
python3 sim-portfolio/qmt/v24_modular/verify_modular.py --module sell
python3 sim-portfolio/qmt/v24_modular/verify_modular.py --module buy_basket
python3 sim-portfolio/qmt/v24_modular/verify_modular.py --module callbacks
```

### 4. 一键复制到剪贴板贴入大 QMT
```bash
python3 sim-portfolio/qmt/v24_modular/build_bundle.py --copy
```
打包并通过全部 5 道门禁后，自动以 UTF-8 写入 macOS 剪贴板并执行 `pbpaste` 一致性回验。打开大 QMT 策略编辑器全选粘贴保存即可（顶部的参数区位于 `01_config_and_state.py`，打包后仍在文件最顶端）。

# V25.0 中金财富大 QMT AutoJSON 执行器 (独立模块化工程版)

本目录将已收敛定版的 `v25_bigqmt_autojson_executor.py`（6,293 行 / 292,217 字节）按天然边界无损拆分为 7 个职责清晰、单向依赖的短模块，实现本地可独立修改/debug，并通过确定性打包器 100% 字节级无损还原出单文件大 QMT 执行器。

## 目录结构

| 文件 / 目录 | 职责说明 |
|-------------|----------|
| `src/01_config_and_state.py` | 顶部安全开关、L24-L70 手工参数区、策略常量、槽位/全局状态工厂、`_validate_config` 校验 |
| `src/01b_v25_autojson.py` | V25 AutoJSON 桥接读单、6 重铁锁校验、消费态持久化幂等锁、全局变量热注入 |
| `src/02_broker_and_clock.py` | NTP 防回拨时钟、涨跌停与 2% 笼子数学、柜台四表查询、`passorder`/`cancel`、行情订阅与 `[SWAP_MS]` 日志 |
| `src/03_ledger_and_reconcile.py` | 统一账本与对账层（`DEAL` 累加、重启还原、资金守恒、篮子冻结拆解、换仓门禁） |
| `src/04_sell_guard.py` | 全策略卖出守卫（09:25 斩仓止盈、预挂 `TP_TAG`、10:30 VWAP、14:30 炸板、13:45 护利、V23.2 分时卖点、14:55 免死/超跌、篮子清仓） |
| `src/05_buy_engine.py` | 买入引擎（09:26 `+1.5%` 预埋、双保险 A/B、`BREAKOUT` 3 秒补追、单票与反攻篮子边卖边买、超时撤单） |
| `src/06_callbacks_and_main.py` | `orderError_callback`、`deal_callback`、`account_callback`、`on_timer`、AutoJSON 加载调度、`init`、`handlebar` |
| `build_bundle.py` | 一键拼接 `src/*.py` 生成 `dist/v25_bigqmt_autojson_executor.py`，自动执行 5 道静态门禁 + DAG 检查（支持 `--sync-legacy-dist` 与 `--copy`） |
| `verify_modular.py` | 隔离临时目录重打包校验：断言 GBK/LF 往返、Py3.6.8 AST、零 `round()`、`DRY_RUN=True`、100% SHA256 字节对齐基线及 `v24` 冻结零改动 |
| `dist/v25_bigqmt_autojson_executor.py` | 自动打包生成的单文件大 QMT 执行器（严禁手动直接编辑此文件） |

## 日常修改与 Debug 流程

### 1. 只改对应模块源码
定位需要调整或 debug 的模块，只编辑 `src/01_*.py` 至 `src/06_*.py` 中对应文件，**不要直接手改 `dist/v25_bigqmt_autojson_executor.py`**。
硬约束：
- 严格兼容 Python 3.6.8 语法（禁止 f-string、海象运算符 `:=`、类型注解、内置 `round()`）。
- 严格保持 `GBK` 可编码字符集（禁止 `~`、`～`、`—`、`–`）。
- 仅允许导入 `datetime`、`json`、`math`、`os`（禁止外网库及 `eval`/`exec`）。
- 保持默认安全铁锁 `DRY_RUN = True`、`AUTO_JSON_ENABLED = True`、`BUY_MODE = "NONE"`。

### 2. 重新打包并执行 5 道内建门禁
```bash
# 打包到 sim-portfolio/qmt/v25_modular/dist/v25_bigqmt_autojson_executor.py
python3 sim-portfolio/qmt/v25_modular/build_bundle.py

# 若需同时刷新 test_v25_autojson_pipeline.py 所读取的 v24_modular/dist/v25_bigqmt_autojson_executor.py 镜像
python3 sim-portfolio/qmt/v25_modular/build_bundle.py --sync-legacy-dist

# 打包并复制到 macOS 剪贴板（带 pbpaste 一致性回验）
python3 sim-portfolio/qmt/v25_modular/build_bundle.py --copy
```

### 3. 校验与全链路端到端回归
```bash
# 无损基线校验（重打包后必须 100% SHA256 一致）
python3 sim-portfolio/qmt/v25_modular/verify_modular.py

# 若源码已刻意修改 debug，使用 --allow-modified + --run-pipeline 跑全量端到端测试
python3 sim-portfolio/qmt/v25_modular/verify_modular.py --allow-modified --run-pipeline

# 直接运行 32 项 V25 AutoJSON 全链路端到端测试（注意先 --sync-legacy-dist）
python3 sim-portfolio/scripts/test_v25_autojson_pipeline.py
```

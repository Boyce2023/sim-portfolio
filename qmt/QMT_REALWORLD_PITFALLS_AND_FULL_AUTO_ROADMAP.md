# 中金财富大 QMT 实盘踩坑全网核查与全自动量化演进路线图

`总结论：全网实盘案例与讯投官方文档交叉核验后确认，现役 v23_bigqmt_semi_auto_executor.py 虽防住了 2% 笼子、科创板 200 股、部成 55 与 14:57 收盘禁撤等十余项坑，但仍在实盘关键链路上漏掉 3 项 P0 级高危暗雷（passorder 少传第 10 参 userOrderId 致 m_strRemark 实盘全空从而废掉防重/撤单/57 重发、断线重连 POSITION 返回空列表 [] 误判归零永久停卖、ContextInfo._v23_state 受逐 K 线深拷贝回滚风险）以及 4 项 P1 级实战缺口，上线实盘前必须先修补再用几十元 T+0 跨境 ETF（513130.SH 或 513050.SH，须用 0.001 精度专用冒烟脚本）跑通闭环，再分 3 步演进至 100% 无人值守全自动量化。`

> 核查范围：讯投官方知识库（`dict.thinktrader.net`）、GitHub / CSDN / 掘金 / 知乎 / 雪球实盘复盘、沪深交易所 2023 年修订交易规则、`akshare-china` 2026/12/01 收盘实测行情，并逐行比对现役执行器 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`2,095` 行）、只读探针 [ciccwm_bigqmt_smoke_test_readonly.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_bigqmt_smoke_test_readonly.py) 与单测套件 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)。

## 一、总控核查矩阵：V23 已防住 vs 居然漏掉的高危实盘坑

现役 `v23` 通过了 `73/73` 离线单测，原因在于 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py) 的 `MockBroker` 仿真了理想柜台返回结构。对照真实大 QMT 底层 C++ 绑定与柜台异步行为，以下列出完整核对结果。

| 实盘模块与风险域 | 真实 QMT 实盘机制与血泪坑 | V23 现役代码核对结果 | 风险分级 |
|---|---|---|---|
| **1. `passorder` 参数与订单标签映射** | 11 参签名 `userOrderId`（第 10 参，`< 24` 字符）才写入 `m_strRemark`；`m_strOptName` 是系统中文 `"限价买入"` 并非策略名；`MockBroker` 假造了 `m_strRemark=tag` | **漏掉（实盘全线失灵）**：`L713` 仅传 10 参漏传 `userOrderId`，`L555` 用 `tag in _order_remark(o)` 永远为 `False`，废掉防重单、`57` 重发、超时撤单与 `14:55` 先撤 `TP_TAG` | **P0 核弹级** |
| **2. 断线重连 `POSITION` 短暂返空 `[]`** | `get_trade_detail_data` 读本地缓存，闪断重连或盘前同步期会短暂返回合法空列表 `[]` 而非 `None` | **漏掉（误停卖出/误换仓）**：`L531` 把 `[]` 判为 `(0, 0, True)`，触发 `L903` / `L1117` / `L1325` 永久置 `sell_done=True` 并停卖；`L1383` 换仓亦存在瞬态错位风险 | **P0 核弹级** |
| **3. `ContextInfo` 逐 K 线深拷贝回滚** | 挂在 `000300.SH` 主图运行时，每次主图分笔触发 `handlebar` 都会深拷贝并在 K 线未收口时回滚 `ContextInfo` 自定义属性 | **漏掉（回滚覆盖全局状态）**：`L2032` 挂了 `ContextInfo._v23_state`，`L1969` 每秒用它反向覆盖 `_G_STATE`，一旦主图分笔回滚会把 `sent=True` 冲回 `False` | **P0 高危** |
| **4. 非主图 `get_full_tick` 与旧快照** | `set_universe` 官方已不推荐；客户端全推若冷启未就绪或断线重连，非主图股票可能拿空字典或昨日旧快照 | **漏掉（缺订阅与时间校验）**：`L2080` 仅调 `set_universe`；`L237` / `L1123` 未检查 `timetag` / `time` 是否为当日，昨日 `high` 会污染 `intraday_high` | **P1 高危** |
| **5. `cancel()` 签名、返回值与报错回调** | `COrderDetail` 只有 `m_strOrderSysID` 与 `m_strOrderRef`，无 `m_strOrderID`；`48/49` 状态 `m_strOrderSysID` 为空无法撤；`cancel()` 返回 `bool` 且部分预检废单只走 `orderError_callback` | **漏掉（假撤单与漏报错）**：`L668` 回退伪属性 `m_strOrderID`；`L682` 忽略 `cancel()` 返回值假记 `cnt+=1`；未实现 `orderError_callback` 致部分拒单卡死 `sent=True` | **P1 高危** |
| **6. 本地时钟偏差与 `run_time` 起点** | Windows 默认时间同步可能慢 `2` 至 `5` 秒；`run_time` 写远古日期部分版本偶发延迟；`09:30` 与 `14:57` 差 `2` 秒即变废单或禁撤 | **漏掉（无 NTP 校准/旧日期）**：`L162` 至 `L177` 纯信 `datetime.now()`；`L2091` 写死 `"2026-01-01 09:25:30"`；缺少盘前 `timetag` 与本地时钟偏移检查 | **P1 中高危** |
| **7. ETF 精度、笼子与过桥资金并行预埋** | ETF 最小变动价位 `0.001` 元（10 个变动单位为 `0.01` 元）；连续竞价部分板块 ETF 同样受 `2%` 笼子约束；过桥换仓需允许未清旧仓时并行埋买 | **未覆盖（冒烟即拒单）**：`L1827` 拦死 `51/159` 代码；`L255` 固死 `0.01` 精度；`L301` 加 `0.08` 令低价 ETF 飙超涨停；`L1611` 硬锁无法配合过桥资金并行埋单 | **P1 冒烟阻断** |
| **8. `quickTrade=2` 与 `prType=11` 限价笼子** | 定时器内必须传 `quickTrade=2`；`prType=14/42` 在跳价时易撞笼子拒单，`prType=11` 动态笼子价最稳 | **已防住**：`L713` 传 `quickTrade=2` 与 `prType=11`；`L295` 至 `L366` 全盘口退化兜底；`L255` 消除 `.xx5` 银行家舍入误差 | 已安全 |
| **9. 科创板 `>=200` 股与 `0.3%` 冻结缓冲** | `688/689` 买单不足 `200` 股必变 `57` 废单；券商预冻结佣金费率高于 `0.1%` | **已防住**：`L435` 至 `L501` 硬卡科创板 `>=200` 股与 `max(10.0, avail*0.003)` 缓冲 | 已安全 |
| **10. `55` 部成撤单、午休折叠与 `14:57` 禁撤** | 部成 `55` 漏撤会锁死余股；午休 `5400` 秒计入超时会 `13:00` 误撤；`14:57` 后沪深收盘集合竞价禁撤且无 `2%` 笼子 | **已防住**：`L76` 纳入 `48/49/55`；`L180` 折叠午休 `5400` 秒；`L656` 与 `L372` 在 `14:57` 停撤并按 `dt_floor` 报收盘竞价 | 已安全 |
| **11. `09:26` 预埋微跌 `57` 废单与资金号校验** | `09:26` 预埋遇 `09:30` 微跌 `0.2%` 必成 `57` 废单；中金客户号与资金账号混淆直接拒单 | **已防住**：`L39` 默认 `BUY_OPEN_PRE_BURY=False`；`L1855` 硬拦客户号 `23270291`；`L1979` 日期锁 | 已安全 |


## 二、十大 QMT 实盘血泪坑逐项深挖与代码对账

### 1. 非主图股票实时行情订阅坑（`get_full_tick` vs `set_universe` vs `subscribe_quote`）

**实盘真相**：依据讯投官方知识库 `dict.thinktrader.net` 说明，`ContextInfo.get_full_tick(codes)` 读取本地客户端缓存中的全推数据快照，盘中约 `50ms` 刷新一次且不占服务器订阅配额。但社区大量实盘复盘指出两类真实故障：第一，若策略挂在 `000300.SH` 日线主图运行，且客户端开启后未进盘中推送流、或某冷门股未激活全推通道、或券商终端未切到全推通道，直接调 `get_full_tick` 会拿到 `{}` 或上一交易日旧快照；第二，官方已明确不再推荐 `ContextInfo.set_universe()` 用于管理实时行情，主推改用 `subscribe_quote`（针对小数目非主图标的，一般券商默认可订阅 `<= 100` 只）或 `subscribe_whole_quote`（全推回调）。此外，`09:25:00` 至 `09:29:59` 期间交易所五档队列往往清空或未上架，`askPrice` 与 `bidPrice` 首项常为 `0.0`。

**V23 核对与隐患**：
1. [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py#L2078-L2082) 仅调用 `ContextInfo.set_universe(subs)` 且 `except Exception: pass` 吞掉报错，未显式调用 `ContextInfo.subscribe_quote(c, period='tick')` 为 `1` 至 `3` 只目标股建立实时通道保底。
2. [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py#L237-L252) 与 `L1123` 至 `L1136` **完全未检查 `tk.get("timetag")` 或 `tk.get("time")` 是否属于今日**。若早盘 `09:25:30` 客户端刚登录而昨日旧快照残留，昨日的 `lastPrice`、`open`、`high` 会被直接当作今天数据，污染 `slot["intraday_high"]` 甚至错误触发卖出守卫。

### 2. `passorder` 11 参数、`quickTrade`、`prType` 与 `m_strRemark` 核弹级错位坑

**实盘真相**：依据讯投官方 `dict.thinktrader.net` 对 `passorder` 与 `COrderDetail` 的完整定义：
1. **完整 11 参签名**：`passorder(opType, orderType, accountid, orderCode, prType, price, volume, strategyName, quickTrade, userOrderId, ContextInfo)`。
2. **第 8 参与第 10 参去向完全不同**：第 8 参 `strategyName` 仅用于 `get_trade_detail_data(accountID, "STOCK", "ORDER", strategyName)` 的第 4 参过滤，**`COrderDetail` 对象本身没有 `m_strStrategyName` 字段**；第 10 参 `userOrderId`（官方硬性限制 `< 24` 字符，超长会被柜台截断）才会写入 `ORDER` 和 `DEAL` 对象的 **`m_strRemark`**；而 **`m_strOptName` 是系统自动生成的中文买卖标记（如 `"限价买入"`、`"限价卖出"`）**，绝不是 `strategyName`。
3. **`quickTrade` 与 `prType`**：`run_time` 定时器内必须传 `quickTrade=2`（不判断 K 线状态立即报单，传 `0` 或 `1` 会静默丢单）。报价类型上，`prType=14`（对手价）、`42`（上交所最优五档即成剩撤）、`44`（深交所对手方最优）在盘口突变超过 `2%` 笼子或跨市场误填时容易触发柜台拒单；反而是 `prType=11`（指定限价）配合实时算出的合法笼子边界价在实盘中更稳健。

**V23 核对与 P0 级灾难确认**：
1. [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py#L713) 写的是 **10 参调用**：`passorder(op_type, 1101, ACCOUNT_ID, stock_code, 11, px, shares, tag, 2, ContextInfo)`，**漏传了第 10 参 `userOrderId`**！
2. 与此同时，`L555` 至 `L556` 的 `_order_remark(o)` 拼接 `m_strRemark` 与 `m_strOptName`，并在 `L585`（`_has_order_with_statuses_safe`）、`L619`（`_inspect_orders`）、`L671`（`_cancel_orders`）全部靠 `tag in _order_remark(o)` 识别订单。
3. 此前 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py#L159-L160) 的 `MockBroker` 擅自把 10 参里的 `tag` 同时写进了模拟 `m_strRemark` 和 `m_strOptName`，导致单测全绿掩盖了真 BUG。**一上真实中金大 QMT，实盘委托的 `m_strRemark` 为空 `""`、`m_strOptName` 为 `"限价买入"`，导致以下 4 大功能全部静默瘫痪**：
   • `L1627` / `L1724` 柜台重启防重单检测恒为 `False`，可能重复买入；
   • `L913` / `L1085` / `L1448` 全部 `57` 废单与 `54` 意外撤单检测恒返回空，自动解锁重发全部失灵；
   • `L1996` / `L2009` 买入超时自动撤单（`10:30` / `11:30`）撤单数为 `0`；
   • `L820` / `L1020` / `L1045` `14:55` 先撤高挂止盈 `TP_TAG` 再清仓撤不掉止盈单，股票被 `TP_TAG` 锁死冻结直到 `14:57` 无法清仓而违规留仓过夜！

**唯一修法**：将 `L713` 改为标准 11 参：`passorder(op_type, 1101, ACCOUNT_ID, stock_code, 11, px, shares, STRAT_TAG, 2, tag, ContextInfo)`（当前 `BUY_TAG`、`SELL_TAG` 为 `15` 字符、`TP_TAG` 为 `10` 字符，均安全小于 `24` 字符上限，且纯 ASCII 零 GBK 截断风险），并在 `_order_remark` 兼容读取 `m_strRemark` 与 `m_strOrderRemark`。

### 3. `get_trade_detail_data` 实盘字段、异步延迟与断线返回空列表坑

**实盘真相**：
1. **`COrderDetail` 字段实况**：`m_strInstrumentID` 为 `6` 位数字代码（如 `"600000"`），市场在 `m_strExchangeID`（`"SH"` / `"SZ"`）；状态码 `m_nOrderStatus` 精确枚举为 `48` 未报、`49` 待报、`50` 已报、`51` 已报待撤、`52` 部成待撤、`53` 部撤（终态）、`54` 已撤（终态）、`55` 部成（活跃）、`56` 已成（终态）、`57` 废单（终态）、`255` 未知。
2. **局部缓存与闪断空列表**：`get_trade_detail_data` 读客户端内存缓存而非同步查柜台。每次下单后 `ACCOUNT.m_dAvailable` 与 `ORDER` 刷新有几百毫秒至 `6` 秒不等异步延迟；**网络闪断重连瞬间，`POSITION`、`ORDER` 与 `ACCOUNT` 会短暂返回合法的空列表 `[]`**；重连恢复瞬间，若注册了 `order_callback` / `deal_callback` 还会收到历史委托或成交的重复补推。
3. **部分柜台废单只进 `orderError_callback`**：不同券商柜台打包差异下，部分预检类拒单（如资金不足、价格越界）只触发 `orderError_callback(ContextInfo, orderError)`，可能不生成状态 `57` 的 `ORDER` 行或延迟极长。

**V23 核对与隐患**：
1. **闪断 `[]` 误判已清仓（P0）**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py#L530-L544) 中 `_get_pos_volumes_safe` 只判定 `isinstance(pos_list, (list, tuple))`。一旦盘中闪断重连返回 `[]`，它就返回 `(0, 0, True)`。随即 `L903`（`_maintain_active_sell_slot`）、`L1117`（`_check_sell_single`）与 `L1325`（`_check_sell_basket`）**只要看到 1 帧 `tot <= 0` 就直接将 `slot["sell_done"] = True` 和 `slot["sell_attempts"] = 99`**，导致整天卖出守卫永久罢工！同时 `L1383` 的 `_is_swap_cleared_and_settled` 在极端 `ACCOUNT` 先恢复而 `POSITION` 晚 `1` 秒同步的窗口内会误判旧仓已清而抢先买入！
2. **缺少 `255` 未知态保护与 `orderError_callback`**：`_ACTIVE_ORDER_STATUSES`（`L77`）不含 `255`，未知过渡态下重启可能误放行重买；缺少 `orderError_callback` 令同步预检拒单时 `_check_buy_slot_health`（`L1452`）因 `bad_keys=[]` 一直死等而不重试。
3. **已防住的优点**：`_code6()` 兼容 `6` 位与带后缀代码；`55` 部成纳入可撤与活跃集；`R2-P0-4` 与 `R2-P1-4` 已防住《反攻》异步扣款超买及大额换仓 `12` 秒资金延迟。

### 4. `cancel` 撤单函数实盘签名、无效字段与返回值盲区

**实盘真相**：
1. `cancel(orderId, accountId, accountType, ContextInfo)` 返回 `bool`（`True` 仅代表撤单指令发出成功，`False` 表示压根未发出）。
2. `orderId` 必须传入 **`m_strOrderSysID`**（柜台合同编号）。在 `48`（未报）或 `49`（待报）阶段，`m_strOrderSysID` 往往尚未分配而为空 `""`，此时根本无法通过 `cancel` 撤单；而且 `COrderDetail` 完整属性表里仅有 `m_strOrderRef`，并没有 `m_strOrderID`。

**V23 核对与隐患**：
1. [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py#L668) 写 `m_strOrderSysID or m_strOrderID`，在 `48/49` 阶段回退不存在的属性，本身无法生效。
2. `L682` 至 `L684` **完全不检查 `cancel(...)` 返回值**，即使返回 `False` 仍打印 `[LIVE已发撤单]` 并把 `cnt += 1`，令 `L1046` 误以为正在撤单解冻而白白空等一轮。

### 5. `ContextInfo.run_time` 定时器与 `ContextInfo` 状态回滚坑

**实盘真相**：
1. `ContextInfo.run_time` 在回测模式无效，仅在实盘或模拟盘生效；第 3 参 `startTime` 若写成几年前历史日期（如 `"2020-01-01"` 或跨度近一年的 `"2026-01-01"`），在部分 QMT 客户端版本上可能发生定时器偏移或启动延迟，实盘最稳写法是在 `init()` 动态生成当日时间串 `datetime.now().strftime("%Y-%m-%d 09:25:00")`。第 4 参 `market`（如 `"SH"`）在标准 3 参文档中属可选扩展，不传亦能运行，但回调开头必须自行做全时段交易过滤（`v23` `L1986` 已做）。
2. **官方禁令：`ContextInfo` 逐 K 线深拷贝回滚**：当策略挂在 `000300.SH` 日线主图运行时，盘中主图每来一个分笔就会触发 `handlebar(ContextInfo)`，底层会在每次调用前对 `ContextInfo` 做深拷贝并在非收盘分笔结束时**回退自定义属性**。讯投官方文档明确要求：**涉及 `run_time` 或 `quickTrade=2` 的状态必须存于 Python 模块级全局对象中，禁止依赖 `ContextInfo` 自定义属性**。

**V23 核对与隐患**：
1. **R3 留下的回滚风险（P0）**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py#L2032) 在 `init()` 中执行 `ContextInfo._v23_state = st`，并在 `L1969` 至 `L1971`（`on_timer` 每秒入口）执行 `st = getattr(ContextInfo, "_v23_state", None); if st is not None: _G_STATE = st`。虽然是为了兼容单测里多个 mock `ContextInfo` 隔离，但在真实大 QMT 盘中，一旦主图分笔触发 `ContextInfo` 深拷贝或回滚，每秒从 `ContextInfo._v23_state` 反写 `_G_STATE` 就可能把已置位的 `slot["sent"]=True` 或 `sell_attempts` 覆盖回初始态，引发重复报单！**实盘版必须彻底移除 `ContextInfo._v23_state` 读取与反写，纯用模块级 `_G_STATE` 并在 `init()` 中无条件重置。**

### 6. 大 QMT 客户端 Windows 运维与模拟/实盘模式鸿沟

1. **Windows 锁屏、休眠与强行更新惨案**：锁屏或屏幕熄灭后 Windows 节能挂起网卡套接字，或 RDP 远程桌面直接点叉断开会话导致 GUI 线程冻结，策略日志时间定格变“植物人”。实盘机必须关闭睡眠/屏幕关闭/网卡节能、禁掉 Windows Update 自动重启、用任务计划配合常驻桌面会话。
2. **Windows 时钟偏差（NTP 校时坑）**：`v23` 的 `09:30:00` 开关（`L1506`）、`10:30` VWAP 快照（`L1216`）、`14:56:40` 真阳锁仓（`L1272`）与 `14:57:00` 禁撤保护（`L656`）全部依赖本地 `datetime.now()`。Windows 默认一周只对时一次，实盘常见慢 `2` 至 `5` 秒：本地 `14:56:58` 时交易所已 `14:57:01`，调 `cancel()` 必撞禁撤报错；本地 `09:30:00` 时交易所尚在 `09:29:57`，导致非预埋直买误塞进券商预埋队列。必须配置每小时同步国内授时中心或阿里云 NTP，并核对行情 `timetag` 与本地时间差。
3. **大 QMT“模拟模式”无法验证状态机**：在大 QMT「模型交易」选择「模拟」模式运行时，引擎只向界面「交易信号」栏打记录，**绝不向柜台发单，`get_trade_detail_data(..., "ORDER")` 永远返回 `0` 笔**（`v22_bigqmt_sim_verify.py` `L70` 注释已印证），且模拟撮合通常不验 `2%` 笼子、不验科创板 `200` 股、不验 `0.3%` 佣金预冻结。因此“模拟模式跑通”不代表实盘状态机闭环可用，必须经极小额实盘冒烟验收。
4. **内存泄漏与每日重启**：内置 Python 长期不重启会积累缓存碎片，全自动阶段须在每个交易日 `08:35` 前定时强杀重启大 QMT 并自动登录。
5. **中金财富账号类型**：必须填写普通股票资金账号 `18890995`（严禁填客户号 `23270291`），`v23` `L1855` 已做硬拦截。

### 7. `09:25` 至 `09:30` 预埋单、集合竞价与过桥并行预埋冲突

1. **规则与券商行为**：`09:15` 至 `09:25` 开盘集合竞价无 `2%` 笼子限制；`09:25` 至 `09:30` 交易所不接收申报，券商（含中金财富）将委托暂存在本地预埋队列并在 `09:30:00` 集中释放。一旦 `09:26` 按 `open * 1.018` 预埋而 `09:30:00` 首秒卖一微跌 `0.2%`，即超出连续竞价 `1.02 * ask1` 上限秒变 `57` 废单；同时全市场预埋单在 `09:30:00` 集中放闸，存在几十至数百毫秒排队拥堵。
2. **V23 核对与过桥机制冲突**：`v23` 默认 `BUY_OPEN_PRE_BURY = False`（`L39`），躲开了 `09:26` 废单陷阱。但需注意若按 `feedback_bridge_parallel_order_20261126.md` 使用**过桥资金并行预埋**（在 `09:26` 至 `09:29` 同秒预埋旧股卖单与新股买单），当前 `v23` 的 `_is_swap_cleared_and_settled()`（`L1369`、`L1611`）会在旧仓未归零前硬锁禁止发任何买单。未来若需开启过桥并行预埋，必须增加显式开关 `BUY_ALLOW_BRIDGE_PARALLEL = True` 才放行。

### 8. ETF 实盘冒烟测试要点与 `0.001` 元精度陷阱

1. **ETF 交易规则核心差异**：场内 ETF 最小变动价位（`PriceTick`）为 **`0.001` 元（3 位小数）** 而非股票的 `0.01` 元；跨境 QDII ETF（香港/美股标的）与货币 ETF 实行 **`T+0` 当日回转**，当天买入当天即可卖出闭环验单；依据沪深交易所 2023 年交易规则，实行涨跌幅限制的证券（上交所明确覆盖限价涨跌幅证券，深交所覆盖 20% 基金）连续竞价适用 `102% / 98%` 与上下 **`10` 个最小变动单位（ETF 为 `0.010` 元）** 孰高/孰低限制。
2. **V23 直接跑 ETF 必踩三大硬坑**：
   • `L1827` `_validate_stock_code` 硬卡代码须以 `0 / 3 / 6` 开头，所有 `51 / 56 / 58 / 159` 开头 ETF **启动即被 `[HARD BLOCK]` 拦截**；
   • `L255` `_round2` 与 `L695` 把下单价四舍五入到 `0.01` 元，对于 `0.44` 元至 `0.88` 元的低价 ETF，每 `0.01` 元跳动高达 `1.1%` 至 `2.3%`，极易失真或偏离盘口；
   • `L301` `_calc_safe_buy_px_from_bench` 写死 `max(b * 1.018, b + 0.08)`，这是针对股票 `0.10` 元兜底的设计。若用 `0.440` 元的 `513130.SH` 套用 `b + 0.08 = 0.520` 元（涨幅 `+18.2%`），**直接超过 `10%` 涨停价与 `2%` 笼子，百分百触发 `57` 废单**！ETF 必须改用 `3` 位小数 `_round3` 且笼子公式为 `max(b * 1.018, b + 0.008)` 并钳位在涨跌停内。
3. **明日（2026/12/02）几百元实盘冒烟首选标的（已用 `akshare-china` 核查 2026/12/01 收盘实价）**：

| ETF 代码与名称 | 交易所与机制 | 2026/12/01 收盘价 | 1 手（100 份）金额 | 日成交额 | 冒烟测试适用性评估 |
|---|---|---|---|---|---|
| **`513130.SH` 恒生科技ETF华泰柏瑞** | 上交所，`T+0`，`0.001` 精度 | `0.440` 元 | **`44.0` 元** | `1.90` 亿元 | **首选**：单价极低、流动性极佳、盘口价差常仅 `0.001` 元，闭环全额成本不足 `50` 元 |
| **`513180.SH` 恒生科技ETF华夏** | 上交所，`T+0`，`0.001` 精度 | `0.446` 元 | **`44.6` 元** | `2.35` 亿元 | **备选同级**：与 `513130` 几乎等价 |
| **`513050.SH` 中概互联网ETF易方达** | 上交所，`T+0`，`0.001` 精度 | `0.877` 元 | **`87.7` 元** | `2.36` 亿元 | **次选**：单价近 `1` 元，适合验证三小数取整与笼子边界 |
| **`513330.SH` 恒生互联网ETF华夏** | 上交所，`T+0`，`0.001` 精度 | `0.286` 元 | **`28.6` 元** | `1.32` 亿元 | 单手仅 `28.6` 元，注意中金财富若未开通 ETF 免五，来回 `10` 元最低佣金占比较高 |
| `511990.SH` 华宝添益ETF | 上交所，`T+0` 货币，`0.001` 精度 | `100.000` 元 | `10,000.0` 元 | `15.98` 亿元 | 零波动且常免佣，但 1 手需占 `1` 万元资金，超出“几百块”预算 |


## 三、V23 实盘上线前必改的 6 项代码修复清单（P0 到 P1）

在把 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py) 切到 `DRY_RUN=False` 跑股票实盘前，建议按以下清单一次性修补（同步更新 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py) 的 `MockBroker` 使其不再假造 `m_strRemark`）：

1. **修复 P0 `passorder` 11 参传 `userOrderId`（`L713` 与 `L555`）**：改为 `passorder(op_type, 1101, ACCOUNT_ID, stock_code, 11, px, shares, STRAT_TAG, 2, tag, ContextInfo)`；`m_strRemark` 与 `m_strOrderRemark` 作为主键过滤，不再依赖 `m_strOptName`。
2. **修复 P0 断线重连 `POSITION == []` 防误终结（`L530` 至 `L544`、`L903`、`L1117`、`L1325`）**：`_get_pos_volumes_safe` 发现 `pos_list == []` 时必须交叉查询 `ACCOUNT` 表确认账户已连接（`len(accts) > 0` 且 `m_dBalance > 0`）；同时在状态机中要求连续 `>= 3` 秒确认 `tot == 0` 才置 `sell_done = True`（或结合 `DEAL` 当日成交量匹配清仓股数）。
3. **修复 P0 剥离 `ContextInfo._v23_state` 回滚源（`L1968` 至 `L1973`、`L2032`）**：生产模式禁止读写 `ContextInfo._v23_state` 反向覆盖 `_G_STATE`，状态全权托管给模块级 `_G_STATE` 并在 `init()` 内就地重建清空。
4. **修复 P1 非主图订阅与 `timetag` 当日新鲜度门禁（`L2080` 与 `L248`）**：`init()` 内对 `subs` 逐个调用 `ContextInfo.subscribe_quote(c, period='tick')` 保底；`_get_tick_dict` 校验 `timetag` 前 `8` 位日期等于当日 `YYYYMMDD`（若包含该字段），屏蔽昨日残留旧快照。
5. **修复 P1 `cancel()` 签名返回值检查与 `orderError_callback`（`L668`、`L682` 与新增回调）**：仅当 `m_strOrderSysID` 非空时才调用 `cancel()`，并真实读取 `ok = cancel(...)` 返回的 `bool` 值（若 `False` 不计入 `cnt`）；补充 `orderError_callback(ContextInfo, orderError)` 实时捕获无 `ORDER` 记录的同步预检废单并解锁重发队列。
6. **修复 P1 `run_time` 起点日期与本地 NTP 偏移提醒（`L2091`）**：将 `run_time` 第 3 参改为动态生成当日日期 `datetime.now().strftime("%Y-%m-%d 09:25:00")`；并在 `init()` 打印系统时间与最近一次 `tick` `timetag` 偏差警告。


## 四、明日 ETF 实盘冒烟测试专属执行方案

**不要直接拿 V23 股票执行器去跑 ETF**，建议新建独立极简脚本（仅约 `120` 行，严格 `0.001` 精度 `_round3` 与 `+0.008` 笼子），用 **`513130.SH`（恒生科技ETF，约 `44` 元/手）或 `513050.SH`（中概互联ETF，约 `88` 元/手）** 在明日盘中（如 `10:00` 至 `14:30` 流动性充沛时段）一次性验通 6 大实盘环节：

1. **阶段 1（行情与 `timetag` 核验）**：`subscribe_quote(code, period='tick')` + `get_full_tick([code])` 核实实时 `ask1`/`bid1`、3 位小数精度与当日 `timetag`。
2. **阶段 2（故意偏离现价的挂单与 `cancel()` 撤单核验）**：在现价下方 `-1.5%`（`_round3(bid1 * 0.985)`，确保在 `2%` 笼子内且暂不成交）以 11 参 `passorder(..., STRAT_TAG, 2, "SMOKE_CANCEL", ContextInfo)` 挂买 `100` 份 → `2` 秒后查 `ORDER` 核对 **`m_strRemark == "SMOKE_CANCEL"`**、记录 `m_strOrderSysID` 与 `status == 50` → 调 `cancel()` 验证返回 `True` 且状态变为 `54`、资金解冻。
3. **阶段 3（真实买单成交与 `T+0` 持仓验证）**：按 `_round3(min(zt, max(ask1 * 1.01, ask1 + 0.003)))` 挂买 `100` 份 `"SMOKE_BUY"` → 核实 `ORDER` 变 `56`、查 `POSITION` 核实 `m_nVolume == 100` 且 **`m_nCanUseVolume == 100`**（`T+0` 立刻可卖）。
4. **阶段 4（真实 `T+0` 卖平与资金回笼计时）**：按 `_round3(max(dt, min(bid1 * 0.99, bid1 - 0.003)))` 卖出 `100` 份 `"SMOKE_SELL"` → 记录从持仓归零到 `ACCOUNT.m_dAvailable` 真正恢复的毫秒/秒级真实延迟，为 V23 换仓缓冲提供一手实测基准。


## 五、通往「100% 无人值守全自动量化交易」3 步演进路线图

当前中金财富已知实况（[feedback_trading_system.md](file:///Users/huaichuaibeimeng/.claude/projects/-Users-huaichuaibeimeng-claude-projects/memory/feedback_trading_system.md) 与全网检索）：账户资产约 `12` 万级（常规 MiniQMT `xtquant` 在中金财富等头部券商通行门槛为 `30` 万至 `50` 万元以上，且近两年券商对外部文件直连与穿透式监管持续收紧）。因此演进必须采取**先用合规内置路径消除手贴、同步跑通探针验证环境、达标即无缝切入 `xtquant` 独立进程**的 3 步走方案。

```mermaid
flowchart LR
    S1["阶段 1：本周立即落地<br/>修复 V23 P0/P1 + 只读探针 + ETF 冒烟"] --> S2["阶段 2：准全自动（零手贴）<br/>Mac 09:25 产 JSON → 同步盘 → 大 QMT 自动读单 + 飞书告警"]
    S2 --> S3["阶段 3：终极工业级全自动<br/>达标开 MiniQMT xtquant + Windows Server + 守护进程 + 断线重连闭环"]
```

### 第 1 步（本周）：代码防弹 + 通道摸底 + ETF 实盘冒烟

1. **大 QMT 内置沙盒摸底**：立刻在实盘空闲时段跑一次只读脚本 [ciccwm_bigqmt_smoke_test_readonly.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_bigqmt_smoke_test_readonly.py)，实测确认中金财富大 QMT 内置 Python 3.6.8 的 3 个物理事实：① 能否正常读写 `C:\QMT_smoke_test\`（本地信号桥可行性）；② 能否发出外网 HTTPS 请求直连飞书 OpenAPI（实时告警可行性）；③ 是否已附带极速独立交易（MiniQMT）入口。
2. **修复 V23 全部 6 项实盘隐患**：落地第 3 节清单并回归测试通过。
3. **完成 44 元 T+0 ETF 冒烟测试**：真金白银验通 `m_strRemark`、撤单、成交、T+0 卖出与现金回笼秒数。

### 第 2 步（本月）：消除“每日手贴 40 行”，实现 Mac 产信号到 Windows 自动下单

只要第 1 步确认中金财富大 QMT 允许内置 Python 读固定本地目录文件（如 `C:\qmt_signals\today_signal.json`）且不触发违规拦截：
1. **Mac 端信号生产者（`09:25:05` 自动触发）**：Mac 端 `astock` 每日早盘自动采集集合竞价真实开盘价、跑完 V23.0 八策略加五板仲裁、生成标准 `today_signal.json`（含 `trade_date`、战略模式、参数与 SHA256 校验和）。
2. **高可靠文件同步与原子写**：通过 Tailscale / Syncthing 秒级同步至 Windows 交易机临时文件 `today_signal.json.tmp` 后原子重命名为 `today_signal.json`，彻底杜绝大 QMT 读到半截 JSON 报错崩溃。
3. **Windows 大 QMT 常驻读单与异步飞书回执**：大 QMT 策略在 `09:25:10` 至 `09:29:50` 轮询读取当日 `today_signal.json`，校验日期与校验和后自动装配状态机并开跑；委托、成交、废单经由后台线程（`queue.Queue` 解耦，绝对不阻塞 `on_timer` 线程）通过 HTTPS Webhook 实时推送飞书消息回传 Buwen 手机，实现**晨间免手贴半全自动闭环**。
4. **同步对接中金财富客户经理**：明确当前资金账户开通 MiniQMT（`xtquant`）与程序化交易报备的具体资产门槛、L2 权限及合规白名单要求。

### 第 3 步（终极全自动）：独立 Windows 宿主 + MiniQMT (`xtquant`) + 工业级守护进程

当资金量达标并开通中金财富 **MiniQMT (`xtquant`)** 后，彻底淘汰大 QMT 单线程内置沙盒，升级为完全可控的工业级架构：
1. **交易内核切换为外置 Python 3.10+ + `xtquant`**：
   • `XtQuantTrader` + `XtQuantTraderCallback` 原生拥有 `on_disconnected` 断线事件、`on_stock_order` / `on_stock_deal` 异步主推与标准错误回调；
   • 引入本地 SQLite 账本做 `idempotent（幂等）` 去重（记录已处理的 `order_sysid` 与 `traded_id`），彻底免疫重连补偿重推与进程重启丢状态。
2. **Mac 与 Windows 双向协同闭环**：Mac 端研究与策略引擎全自动下发每日目标信号，Windows 端通过本地状态服务将实时资产、持仓、成交价、废单告警与盘后对账流水毫秒级同步回传 Mac 与飞书，做到端到端自动对账。
3. **Windows 无人值守底座与硬风控**：
   • 部署在固定 IP 的 Windows Server 云主机或专用物理机，彻底禁掉休眠/锁屏/网卡节能与 Windows Update；
   • 配置阿里云 / 国家授时中心 NTP 每小时强制校时；
   • Windows 任务计划每日 `08:35` 强杀重启 MiniQMT 清理内存泄漏，配合 `pywinauto` 自动登录与盘前接口心跳自检，盘中连续 3 次资产查询失败触发自动拉起与手机强提醒；
   • 硬编码单日最大亏损熔断、单笔资金上限与异常撤单率保护，同时在中金财富柜台端开启账户级风控阈值兜底。
